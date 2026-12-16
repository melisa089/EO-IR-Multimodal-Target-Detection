import argparse
import copy
import csv
import json
import os
import time
from collections import defaultdict, deque
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision
from scipy.optimize import linear_sum_assignment
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils.ops import scale_boxes

try:
    from ultralytics.utils.nms import non_max_suppression
except ImportError:
    from ultralytics.utils.ops import non_max_suppression

from google import genai
from google.genai import types
from google.genai.errors import ClientError, ServerError


# =====================================================================
# ÖZEL MİMARİ SINIFLARI (AĞIRLIK DOSYASI YÜKLEMEK İÇİN ZORUNLU)
# =====================================================================
class MidFusionBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        in_c = channels * 2
        self.squeeze = nn.AdaptiveAvgPool2d(1)
        self.excitation = nn.Sequential(
            nn.Linear(in_c, in_c // 4, bias=False),
            nn.SiLU(inplace=True),
            nn.Linear(in_c // 4, in_c, bias=False),
            nn.Sigmoid()
        )
        self.proj = nn.Sequential(
            nn.Conv2d(in_c, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True)
        )

    def forward(self, f_rgb, f_ir):
        x = torch.cat([f_rgb, f_ir], dim=1)
        b, c, _, _ = x.shape
        w = self.squeeze(x).view(b, c)
        w = self.excitation(w).view(b, c, 1, 1)
        x = x * w
        return self.proj(x)


class TwoStreamYOLO26MidFusion(DetectionModel):
    def __init__(self, base_yolo_model):
        nn.Module.__init__(self)
        self.yaml = copy.deepcopy(base_yolo_model.yaml)
        self.yaml["ch"] = 6
        self.names = copy.deepcopy(base_yolo_model.names)
        self.nc = base_yolo_model.nc
        self.stride = base_yolo_model.stride.clone()
        self.args = copy.deepcopy(base_yolo_model.args)
        self.inplace = True

        upsample_idx = next(
            i for i, m in enumerate(base_yolo_model.model)
            if "Upsample" in m.__class__.__name__
        )
        backbone_end = upsample_idx

        skip_indices = []
        for i in range(backbone_end, len(base_yolo_model.model) - 1):
            f = base_yolo_model.model[i].f
            if isinstance(f, list):
                for idx in f:
                    if 0 <= idx < backbone_end and idx not in skip_indices:
                        skip_indices.append(idx)

        p5_idx = backbone_end - 1
        skip_indices = sorted([idx for idx in skip_indices if idx != p5_idx])
        self.fuse_indices = tuple(skip_indices + [p5_idx])
        self.backbone_end = backbone_end

        self.model = copy.deepcopy(base_yolo_model.model[backbone_end:])
        self.end2end = getattr(base_yolo_model, "end2end", False)

        self.rgb_backbone = copy.deepcopy(base_yolo_model.model[:backbone_end])
        self.ir_backbone = copy.deepcopy(base_yolo_model.model[:backbone_end])

        with torch.no_grad():
            dummy = torch.zeros(1, 3, 64, 64)
            feats = {}
            h = dummy
            for idx, layer in enumerate(self.rgb_backbone):
                h = layer(h)
                if idx in self.fuse_indices:
                    feats[idx] = h.shape[1]

        c_p3, c_p4, c_p5 = [feats[idx] for idx in self.fuse_indices]
        self.fuse_p3 = MidFusionBlock(c_p3)
        self.fuse_p4 = MidFusionBlock(c_p4)
        self.fuse_p5 = MidFusionBlock(c_p5)

    def _predict_once(self, x, profile=False, visualize=False, embed=None):
        x_rgb = x[:, :3, :, :]
        x_ir = x[:, 3:, :, :]

        idx_p3, idx_p4, idx_p5 = self.fuse_indices

        rgb_feats = {}
        h_rgb = x_rgb
        for idx, layer in enumerate(self.rgb_backbone):
            h_rgb = layer(h_rgb)
            if idx in self.fuse_indices:
                rgb_feats[idx] = h_rgb

        ir_feats = {}
        h_ir = x_ir
        for idx, layer in enumerate(self.ir_backbone):
            h_ir = layer(h_ir)
            if idx in self.fuse_indices:
                ir_feats[idx] = h_ir

        p3 = self.fuse_p3(rgb_feats[idx_p3], ir_feats[idx_p3])
        p4 = self.fuse_p4(rgb_feats[idx_p4], ir_feats[idx_p4])
        p5 = self.fuse_p5(rgb_feats[idx_p5], ir_feats[idx_p5])

        y = {idx_p3: p3, idx_p4: p4, idx_p5: p5}
        h = p5
        for idx, layer in enumerate(self.model, start=self.backbone_end):
            if layer.f != -1:
                h = y[layer.f] if isinstance(layer.f, int) else [h if j == -1 else y[j] for j in layer.f]
            h = layer(h)
            y[idx] = h

        return h


# =====================================================================
# TEŞHİS (İHTİYAÇ HALİNDE AÇILABİLİR)
# =====================================================================
DEBUG_ROI = None
DEBUG_STAGES = False
CURRENT_FRAME = 0


def _dbg(stage, boxes, frame_num, extra=""):
    if DEBUG_ROI is None or not DEBUG_STAGES:
        return
    rx1, ry1, rx2, ry2 = DEBUG_ROI
    for b in boxes:
        cx = (float(b[0]) + float(b[2])) * 0.5
        cy = (float(b[1]) + float(b[3])) * 0.5
        if rx1 <= cx <= rx2 and ry1 <= cy <= ry2:
            conf = float(b[4]) if len(b) > 4 else -1.0
            cls_str = f" cls={int(b[5])}" if len(b) > 5 else ""
            print(f"[f{frame_num}] {stage}{cls_str} {extra} box={[int(v) for v in b[:4]]} conf={conf:.2f}".replace("  ", " "))


# =====================================================================
# AYARLAR
# =====================================================================
WORK_DIR = Path(__file__).resolve().parent

DEFAULT_WEIGHTS = Path(r"C:\Users\melis\Desktop\DilModeliyleRaporlama\best.pt")
if not DEFAULT_WEIGHTS.exists():
    DEFAULT_WEIGHTS = WORK_DIR / "results" / "mid_fusion_yolo26s" / "weights" / "best.pt"

DEFAULT_VIDEO_DIR = Path(r"C:\Users\melis\Desktop\TestVideo\004")
DEFAULT_OUT_DIR = WORK_DIR / "results" / "vtuav_tracking_llm"

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
MODEL_CANDIDATES = ["gemini-3.5-flash-lite", "gemini-2.5-flash-lite", "gemini-3-flash-preview"]

SHOW_LIVE_WINDOW   = True
SAVE_OUTPUT_VIDEO  = True
VIDEO_SPEED_FACTOR = 0.75

# --- YOL BÖLGESİ ÖN GEÇİŞİ ---
ROAD_PREPASS_STEP   = 3
ROAD_OCCUPANCY_FRAC = 0.08
ROAD_DILATE_FRAC    = 0.015
ROAD_MASK           = None

# --- GÖRSEL ---
TOP_BAR            = 28
BOT_BAR            = 44
BAR_COLOR          = (18, 18, 18)
FONT               = cv2.FONT_HERSHEY_SIMPLEX
LABEL_SCALE        = 0.40

# --- ÖN İŞLEME ---
USE_CLAHE_PREPROC  = True
DARK_MEAN_THRES    = 0.35
NIGHT_TARGET_MEAN  = 0.45

# --- TESPİT ---
USE_MULTI_SCALE    = True
USE_FAR_SLICES     = True
FAR_OVERLAP        = 0.25
FAR_LIMIT_FRAC     = 0.85
BATCH_SIZE         = 8
USE_AMP            = True

RAW_CONF_BASE      = 0.14
HIGH_CONF_BASE     = 0.28
RAW_CONF_DARK      = 0.10
HIGH_CONF_DARK     = 0.20
BIRTH_LOW_CONF     = 0.16

AGNOSTIC_IOU_THRES = 0.45
NESTED_IOS_THRES   = 0.70
REMAP_FREIGHT_TO_ROAD = True

MIN_AREA_RATIO     = 0.00020
MAX_AREA_RATIO     = 0.14

# --- BOYUT MODELİ ---
SIZE_FIT_MIN_CONF      = 0.55
SIZE_FIT_MIN_CONF_DARK = 0.35

# --- ARKA PLAN / DOKU / KENAR / MAVİ ÇATI FİLTRELERİ ---
USE_VEGETATION_FILTER = True
GREEN_DROP_RATIO      = 0.30
BLUE_ROOF_DROP_RATIO  = 0.35
MIN_TEXTURE_REL       = 0.20
TEXTURE_CONF_OK       = 0.25
MIN_EDGE_DENSITY      = 0.045
EDGE_FILTER_MIN_CONF  = 0.45

# --- SINIF ---
CLASS_MIN_CONF       = {0: 0.26, 1: 0.36, 2: 0.30, 3: 0.32, 4: 0.65}
CLASS_STABLE_SHARE   = 0.62
LOCK_CONFIRMED_CLASS = True
MERGE_VAN_TO_CAR     = False
UNKNOWN              = -1
UNKNOWN_LABEL        = "arac"
UNKNOWN_COLOR        = (200, 200, 200)

# --- SABİTLİK VE PARK AYARLARI ---
STATIC_DISP_RATIO  = 0.60
STATIC_MAX_AREA    = 0.0055
PARK_DISP_RATIO    = 0.90
PARK_MIN_CONF      = 0.36
PARK_BORDER_CONF   = 0.48

# --- TAKİP VE ÇİFT KUTU BASTIRMA ---
TRACK_IOU_THRES      = 0.10
TRACK_DIST_FACTOR    = 1.20
CLASS_VOTE_DECAY     = 0.95
SCENE_CUT_THRES      = 0.38
BIRTH_DUP_IOU        = 0.25
VISIBLE_DUP_IOU      = 0.25
DUP_CENTER_DIAG_FRAC = 0.45

# --- ONAY ---
CONFIRM_MIN_CONF     = 0.30
CONFIRM_PEAK_CONF    = 0.46
CONFIRM_FAR_CY       = 0.45
CONFIRM_MIN_CONF_FAR = 0.24

# --- SAYIM ---
COUNT_MIN_TRAVEL   = 1.0
COUNT_EXCLUDE_CLS  = {4}

CLASS_NAMES = ["car", "truck", "bus", "van", "freight car"]
COLORS = [
    (50, 220, 50),
    (255, 190, 0),
    (220, 50, 220),
    (0, 230, 255),
    (40, 60, 255),
]

_ORB = cv2.ORB_create(3000)
_BF = cv2.BFMatcher(cv2.NORM_HAMMING)
_SIZE_COEF = None


def build_adaptive_config(src_fps, width, height):
    fps = max(1.0, float(src_fps))
    short = float(min(width, height))
    sec = lambda s: max(1, int(round(s * fps)))
    sahi = int(round(0.50 * short))
    return {
        "STATIC_WINDOW":        max(5, sec(0.8)),
        "TRACK_MAX_AGE":        sec(0.8),
        "COAST_FRAMES":         sec(0.2),
        "CONFIRM_MIN_HITS":     max(3, sec(0.15)),
        "CONFIRM_MIN_HITS_FAR": max(3, sec(0.15)),
        "PARKED_MIN_HITS":      max(4, sec(0.20)),
        "SAHI_SCALES":          [(sahi, 0.30)],
        "FAR_SLICE":            int(round(0.40 * short)),
        "BORDER_IGNORE_PX":     max(6, int(round(0.015 * short))),
        "MATCH_MIN_GATE":       0.031 * short,
        "SLICE_EDGE_MARGIN":    max(2, int(round(0.006 * short))),
    }


CFG = build_adaptive_config(30.0, 640, 584)


# =====================================================================
# YOL BÖLGESİ ÖN GEÇİŞİ (HAREKET ALANI MASKESİ)
# =====================================================================
def build_motion_zone_mask(video_path, width, height, step=ROAD_PREPASS_STEP):
    cap = cv2.VideoCapture(str(video_path))
    mog = cv2.createBackgroundSubtractorMOG2(history=200, varThreshold=16, detectShadows=False)
    half = (max(1, width // 2), max(1, height // 2))
    acc = np.zeros((half[1], half[0]), np.float32)
    i = 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if i % step == 0:
            m = mog.apply(cv2.resize(fr, half))
            acc += (m > 0).astype(np.float32)
        i += 1
    cap.release()
    if acc.max() <= 0:
        return None
    road = (acc >= ROAD_OCCUPANCY_FRAC * acc.max()).astype(np.uint8)
    k = max(3, int(ROAD_DILATE_FRAC * min(width, height) / 2) | 1)
    road = cv2.dilate(road, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    return cv2.resize(road, (width, height), interpolation=cv2.INTER_NEAREST) > 0


def _in_motion_zone(box):
    if ROAD_MASK is None:
        return True
    cx, cy = _center(box)
    h, w = ROAD_MASK.shape
    x = int(np.clip(cx, 0, w - 1))
    y = int(np.clip(cy, 0, h - 1))
    return bool(ROAD_MASK[y, x])


# =====================================================================
# KARE İSTATİSTİĞİ, KADRAJ SINIRLAMA VE ÖN İŞLEME
# =====================================================================
def clip_box(box, w, h):
    x1, y1, x2, y2 = box
    return np.array([
        np.clip(x1, 0, w - 1),
        np.clip(y1, 0, h - 1),
        np.clip(x2, 0, w - 1),
        np.clip(y2, 0, h - 1)
    ], dtype=np.float32)


def frame_params(rgb_bgr):
    lum_255 = float(cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2GRAY).mean())
    m = lum_255 / 255.0
    if m < DARK_MEAN_THRES:
        return {"dark": True, "raw": RAW_CONF_DARK, "high": HIGH_CONF_DARK,
                "size_conf": SIZE_FIT_MIN_CONF_DARK, "lum_255": lum_255}
    return {"dark": False, "raw": RAW_CONF_BASE, "high": HIGH_CONF_BASE,
            "size_conf": SIZE_FIT_MIN_CONF, "lum_255": lum_255}


def adaptive_brighten(img_bgr):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    m = float(gray.mean()) / 255.0
    if m >= DARK_MEAN_THRES:
        return img_bgr
    g = float(np.clip(np.log(NIGHT_TARGET_MEAN) / np.log(max(m, 1e-3)), 0.4, 1.0))
    lut = np.array([((i / 255.0) ** g) * 255 for i in range(256)], dtype=np.uint8)
    return cv2.LUT(img_bgr, lut)


def enhance_rgb_ir(rgb_bgr, ir_bgr):
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    lab = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    rgb_enh = cv2.cvtColor(cv2.merge([clahe.apply(l), a, b]), cv2.COLOR_LAB2BGR)

    ir_gray = cv2.cvtColor(ir_bgr, cv2.COLOR_BGR2GRAY) if ir_bgr.ndim == 3 else ir_bgr
    ir_enh = cv2.cvtColor(clahe.apply(ir_gray), cv2.COLOR_GRAY2BGR)
    return rgb_enh, ir_enh


def letterbox(im, new_shape=(640, 640), color=(114, 114, 114)):
    shape = im.shape[:2]
    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
    dw, dh = (new_shape[1] - new_unpad[0]) / 2, (new_shape[0] - new_unpad[1]) / 2
    if shape[::-1] != new_unpad:
        im = cv2.resize(im, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    return cv2.copyMakeBorder(im, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)


def load_fusion_model(weights_path, device):
    if not weights_path.exists():
        raise FileNotFoundError(f"Füzyon ağırlık dosyası bulunamadı: {weights_path}")
    ckpt = torch.load(str(weights_path), map_location=device, weights_only=False)
    return ckpt["model"].float().to(device).eval()


# =====================================================================
# TESPİT SONRASI FİLTRELER
# =====================================================================
def suppress_nested_boxes(det_tensor, ios_thres=0.70):
    if det_tensor is None or len(det_tensor) <= 1:
        return det_tensor
    order = torch.argsort(det_tensor[:, 4], descending=True)
    det_sorted = det_tensor[order]
    b = det_sorted[:, :4]
    area = (b[:, 2] - b[:, 0]).clamp(min=0) * (b[:, 3] - b[:, 1]).clamp(min=0)
    lt = torch.max(b[:, None, :2], b[None, :, :2])
    rb = torch.min(b[:, None, 2:], b[None, :, 2:])
    inter = (rb - lt).clamp(min=0).prod(dim=2)
    ios = (inter / (torch.minimum(area[:, None], area[None, :]) + 1e-6)).cpu().numpy()

    n = len(det_sorted)
    keep = np.ones(n, dtype=bool)
    for i in range(n):
        if not keep[i]:
            continue
        keep[i + 1:] &= ~(ios[i, i + 1:] > ios_thres)
    return det_sorted[torch.from_numpy(keep).to(det_tensor.device)]


def _update_size_model(det_tensor, img_h, size_conf):
    global _SIZE_COEF
    if det_tensor is None or len(det_tensor) == 0:
        return
    m = ((det_tensor[:, 5] == 0) | (det_tensor[:, 5] == 3)) & (det_tensor[:, 4] >= size_conf)
    if int(m.sum()) < 6:
        return
    d = det_tensor[m].cpu().numpy()
    cy = ((d[:, 1] + d[:, 3]) * 0.5) / float(img_h)
    area = np.maximum((d[:, 2] - d[:, 0]) * (d[:, 3] - d[:, 1]), 1.0)

    edges = np.linspace(0.0, 1.0, 9)
    xs, ys = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (cy >= lo) & (cy < hi)
        if int(sel.sum()) >= 3:
            xs.append((lo + hi) * 0.5)
            ys.append(np.log(np.median(area[sel])))
    if len(xs) < 2:
        return
    b, a = np.polyfit(xs, ys, 1)
    coef = np.array([a, b], dtype=np.float64)
    _SIZE_COEF = coef if _SIZE_COEF is None else 0.8 * _SIZE_COEF + 0.2 * coef


def _size_ratio(area, cy_norm):
    if _SIZE_COEF is None:
        return None
    expected = float(np.exp(_SIZE_COEF[0] + _SIZE_COEF[1] * cy_norm))
    return area / max(expected, 1.0)


def filter_perspective_detections(det_tensor, img_w, img_h, size_conf):
    if det_tensor is None or len(det_tensor) == 0:
        return det_tensor

    _update_size_model(det_tensor, img_h, size_conf)
    img_area = float(img_w * img_h)
    border_px = CFG["BORDER_IGNORE_PX"]
    keep = []

    for idx in range(len(det_tensor)):
        x1, y1, x2, y2, conf, cls_id = det_tensor[idx, :6].tolist()
        bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
        area = bw * bh
        area_ratio = area / img_area
        aspect = max(bw / bh, bh / bw)
        cy = ((y1 + y2) * 0.5) / float(img_h)
        cls_int = int(cls_id)

        touches_edge = (x1 <= border_px) or (y1 <= border_px) or (x2 >= img_w - border_px) or (y2 >= img_h - border_px)
        if touches_edge and conf < 0.42:
            keep.append(False)
            continue

        if area_ratio > MAX_AREA_RATIO * (0.45 + 0.55 * cy) or \
           area_ratio < MIN_AREA_RATIO * (0.60 + 0.80 * cy):
            keep.append(False)
            continue
        if aspect > 4.2 and conf < 0.45:
            keep.append(False)
            continue

        ratio = _size_ratio(area, cy)
        r = ratio if ratio is not None else 1.0

        if REMAP_FREIGHT_TO_ROAD and cls_int == 4:
            if r >= 2.8:
                cls_int = 2 if aspect < 2.3 else 1
            elif r >= 2.0 and aspect >= 2.3:
                cls_int = 1
            else:
                cls_int = 0
            det_tensor[idx, 5] = float(cls_int)

        if cls_int == 1 and ratio is not None and ratio < 1.5 and conf < 0.50:
            cls_int = 0
            det_tensor[idx, 5] = 0.0

        if area_ratio > 0.025 and aspect < 1.18 and conf < 0.65:
            keep.append(False)
            continue

        keep.append(True)

    return det_tensor[torch.tensor(keep, device=det_tensor.device, dtype=torch.bool)]


def filter_visual_background(results, rgb_bgr, ir_bgr):
    if not results or rgb_bgr is None:
        return results

    H, W = rgb_bgr.shape[:2]
    hsv = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2HSV)
    is_daylight = float(hsv[:, :, 2].mean()) >= (DARK_MEAN_THRES * 255.0)

    green_mask = None
    blue_roof_mask = None
    if is_daylight:
        if USE_VEGETATION_FILTER:
            green_mask = (
                (hsv[:, :, 0] >= 28) & (hsv[:, :, 0] <= 92) &
                (hsv[:, :, 1] >= 45) & (hsv[:, :, 2] >= 30)
            ).astype(np.uint8)
        blue_roof_mask = (
            (hsv[:, :, 0] >= 95) & (hsv[:, :, 0] <= 130) &
            (hsv[:, :, 1] >= 80) & (hsv[:, :, 2] >= 90)
        ).astype(np.uint8)

    gray_rgb = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2GRAY)
    gray_ir = cv2.cvtColor(ir_bgr, cv2.COLOR_BGR2GRAY) if (ir_bgr is not None and ir_bgr.ndim == 3) else gray_rgb
    edges_rgb = cv2.Canny(gray_rgb, 60, 150) > 0
    edges_ir = cv2.Canny(gray_ir, 50, 140) > 0
    edges_any = edges_rgb | edges_ir
    frame_std = float(gray_rgb.std()) + 1e-6

    kept = []
    for (x1, y1, x2, y2, conf, cls_id) in results:
        cx1, cy1 = max(0, x1), max(0, y1)
        cx2, cy2 = min(W, x2), min(H, y2)
        bw, bh = cx2 - cx1, cy2 - cy1
        if bw < 5 or bh < 5:
            continue

        if green_mask is not None:
            if float(green_mask[cy1:cy2, cx1:cx2].mean()) > GREEN_DROP_RATIO:
                continue

        if blue_roof_mask is not None:
            if float(blue_roof_mask[cy1:cy2, cx1:cx2].mean()) > BLUE_ROOF_DROP_RATIO:
                continue

        if int(cls_id) not in (1, 2):
            std_rgb = float(gray_rgb[cy1:cy2, cx1:cx2].std())
            std_ir = float(gray_ir[cy1:cy2, cx1:cx2].std())
            rel = max(std_rgb, std_ir) / frame_std
            if rel < MIN_TEXTURE_REL and conf < TEXTURE_CONF_OK:
                continue

            edge_density = float(edges_any[cy1:cy2, cx1:cx2].mean())
            if edge_density < MIN_EDGE_DENSITY and conf < EDGE_FILTER_MIN_CONF:
                continue

        kept.append((cx1, cy1, cx2, cy2, conf, cls_id))
    return kept


# =====================================================================
# ÇIKARIM (BATCH + ÇOK ÖLÇEKLİ DİLİMLER)
# =====================================================================
def _forward_batch(model, rgb_patches, ir_patches, device, raw_thr, img_size=640):
    inps, shapes = [], []
    for rgb_p, ir_p in zip(rgb_patches, ir_patches):
        ph, pw = rgb_p.shape[:2]
        rgb_pad = letterbox(rgb_p, (img_size, img_size))
        ir_pad = letterbox(ir_p, (img_size, img_size))
        six = np.concatenate([rgb_pad[:, :, ::-1], ir_pad[:, :, ::-1]], axis=2)
        inps.append(torch.from_numpy(np.ascontiguousarray(six.transpose(2, 0, 1))).float() / 255.0)
        shapes.append((ph, pw))

    batch = torch.stack(inps).to(device)
    use_amp = USE_AMP and str(device).startswith("cuda")

    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
        raw = model(batch)
    if isinstance(raw, (list, tuple)):
        raw = raw[0]
    raw = raw.float()

    if getattr(model, "end2end", False) and raw.shape[-1] == 6:
        dets_list = [raw[k][raw[k][:, 4] >= raw_thr] for k in range(raw.shape[0])]
    else:
        dets_list = non_max_suppression(raw, conf_thres=raw_thr,
                                        iou_thres=AGNOSTIC_IOU_THRES, agnostic=True)

    outputs = []
    for det, (ph, pw) in zip(dets_list, shapes):
        if det is None or len(det) == 0:
            outputs.append(torch.empty((0, 6), device=device))
            continue
        det = det[:, :6].clone()
        det[:, :4] = scale_boxes((img_size, img_size), det[:, :4], (ph, pw))
        det[:, 0] = det[:, 0].clamp(0, pw - 1)
        det[:, 2] = det[:, 2].clamp(0, pw - 1)
        det[:, 1] = det[:, 1].clamp(0, ph - 1)
        det[:, 3] = det[:, 3].clamp(0, ph - 1)
        outputs.append(det)
    return outputs


def _add_slices(patches, rgb, ir, w, size, overlap, y_limit):
    if size >= min(w, y_limit):
        return
    step = max(1, int(size * (1.0 - overlap)))
    for y in range(0, y_limit, step):
        for x in range(0, w, step):
            x2, y2 = min(w, x + size), min(y_limit, y + size)
            x1, y1 = max(0, x2 - size), max(0, y2 - size)
            patches.append((rgb[y1:y2, x1:x2], ir[y1:y2, x1:x2], x1, y1, x2, y2, True))


def run_multiscale_fusion_inference(model, rgb_bgr, ir_bgr, device, params, raw_rgb=None, raw_ir=None):
    h, w = rgb_bgr.shape[:2]
    slice_margin = CFG["SLICE_EDGE_MARGIN"]

    patches = [(rgb_bgr, ir_bgr, 0, 0, w, h, False)]
    if USE_MULTI_SCALE:
        for slice_size, overlap in CFG["SAHI_SCALES"]:
            _add_slices(patches, rgb_bgr, ir_bgr, w, slice_size, overlap, h)
        if USE_FAR_SLICES:
            _add_slices(patches, rgb_bgr, ir_bgr, w, CFG["FAR_SLICE"], FAR_OVERLAP, int(h * FAR_LIMIT_FRAC))

    all_dets = []
    for start in range(0, len(patches), BATCH_SIZE):
        chunk = patches[start:start + BATCH_SIZE]
        outs = _forward_batch(model, [p[0] for p in chunk], [p[1] for p in chunk],
                              device, params["raw"])

        for det, (_, _, x1, y1, x2, y2, is_slice) in zip(outs, chunk):
            if len(det) == 0:
                continue
            pw, ph = x2 - x1, y2 - y1

            if is_slice:
                areas = (det[:, 2] - det[:, 0]) * (det[:, 3] - det[:, 1])
                det = det[areas < (pw * ph * 0.65)]
                if len(det) > 0 and slice_margin > 0:
                    valid = torch.ones(len(det), dtype=torch.bool, device=det.device)
                    if x1 > 0:
                        valid &= det[:, 0] > slice_margin
                    if x2 < w:
                        valid &= det[:, 2] < (pw - slice_margin)
                    if y1 > 0:
                        valid &= det[:, 1] > slice_margin
                    if y2 < h:
                        valid &= det[:, 3] < (ph - slice_margin)
                    det = det[valid]

            if len(det) > 0:
                det = det.clone()
                det[:, [0, 2]] += x1
                det[:, [1, 3]] += y1
                all_dets.append(det)

    if not all_dets:
        return []

    merged = torch.cat(all_dets, dim=0)
    keep_idx = torchvision.ops.nms(merged[:, :4], merged[:, 4], AGNOSTIC_IOU_THRES)
    nms_det = suppress_nested_boxes(merged[keep_idx], ios_thres=NESTED_IOS_THRES)
    final_det = filter_perspective_detections(nms_det, w, h, params["size_conf"])

    results = []
    if len(final_det) > 0:
        final_det[:, :4] = final_det[:, :4].round()
        for row in final_det.cpu().numpy():
            x1, y1, x2, y2, conf, cls_id = row[:6]
            results.append((int(x1), int(y1), int(x2), int(y2), float(conf), int(cls_id)))

    ref_rgb = raw_rgb if raw_rgb is not None else rgb_bgr
    ref_ir = raw_ir if raw_ir is not None else ir_bgr
    return filter_visual_background(results, ref_rgb, ref_ir)


# =====================================================================
# KAMERA HAREKETİ, GÖRÜNÜM ÖZELLİĞİ, YARDIMCILAR
# =====================================================================
def estimate_camera_motion(prev_gray, cur_gray, prev_dets=None):
    if prev_gray is None:
        return None
    mask = np.full(prev_gray.shape, 255, dtype=np.uint8)
    for d in (prev_dets or []):
        x1, y1, x2, y2 = [int(v) for v in d[:4]]
        cv2.rectangle(mask, (max(0, x1 - 4), max(0, y1 - 4)), (x2 + 4, y2 + 4), 0, -1)
    ka, da = _ORB.detectAndCompute(prev_gray, mask)
    kb, db = _ORB.detectAndCompute(cur_gray, None)
    if da is None or db is None or len(ka) < 20 or len(kb) < 20:
        return None
    good = [pair[0] for pair in _BF.knnMatch(da, db, k=2)
            if len(pair) == 2 and pair[0].distance < 0.8 * pair[1].distance]
    if len(good) < 25:
        return None
    pa = np.float32([ka[g.queryIdx].pt for g in good])
    pb = np.float32([kb[g.trainIdx].pt for g in good])
    M, inl = cv2.estimateAffinePartial2D(pa, pb, method=cv2.RANSAC, ransacReprojThreshold=3.0)
    if M is None or inl is None or int(inl.sum()) < 25:
        return None
    scale = float(np.hypot(M[0, 0], M[1, 0]))
    if not (0.88 <= scale <= 1.15):
        return None
    return M


def is_scene_cut(prev_bgr, cur_bgr):
    if prev_bgr is None:
        return False
    h1 = cv2.calcHist([cv2.cvtColor(prev_bgr, cv2.COLOR_BGR2GRAY)], [0], None, [64], [0, 256])
    h2 = cv2.calcHist([cv2.cvtColor(cur_bgr, cv2.COLOR_BGR2GRAY)], [0], None, [64], [0, 256])
    cv2.normalize(h1, h1, 1, 0, cv2.NORM_L1)
    cv2.normalize(h2, h2, 1, 0, cv2.NORM_L1)
    return cv2.compareHist(h1, h2, cv2.HISTCMP_BHATTACHARYYA) > SCENE_CUT_THRES


def warp_box(box, M):
    x1, y1, x2, y2 = box
    pts = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32)
    w = pts @ M[:, :2].T + M[:, 2]
    return np.array([w[:, 0].min(), w[:, 1].min(), w[:, 0].max(), w[:, 1].max()], dtype=np.float32)


def extract_appearance(rgb_bgr, ir_bgr, box):
    h, w = rgb_bgr.shape[:2]
    x1, y1, x2, y2 = [max(0, min(w if i % 2 == 0 else h, int(round(v)))) for i, v in enumerate(box)]
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None

    hsv = cv2.cvtColor(rgb_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
    hist_h = cv2.calcHist([hsv], [0], None, [16], [0, 180]).flatten()
    hist_s = cv2.calcHist([hsv], [1], None, [8], [0, 256]).flatten()

    ir_crop = ir_bgr[y1:y2, x1:x2]
    ir_gray = cv2.cvtColor(ir_crop, cv2.COLOR_BGR2GRAY) if ir_crop.ndim == 3 else ir_crop
    hist_ir = cv2.calcHist([ir_gray], [0], None, [16], [0, 256]).flatten()

    parts = []
    for hst in (hist_h, hist_s, hist_ir):
        hst = hst / (float(hst.sum()) + 1e-6)
        parts.append(np.sqrt(hst))
    feat = np.concatenate(parts).astype(np.float32)
    return feat / (float(np.linalg.norm(feat)) + 1e-6)


def _iou_matrix(a, b):
    a = np.asarray(a, dtype=np.float32).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float32).reshape(-1, 4)
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-6)


def _center(b):
    return np.array([(b[0] + b[2]) * 0.5, (b[1] + b[3]) * 0.5], dtype=np.float32)


def _box_diag(b):
    return float(np.hypot(max(1.0, float(b[2] - b[0])), max(1.0, float(b[3] - b[1]))))


# =====================================================================
# TRACK
# =====================================================================
class Track:
    def __init__(self, internal_id, box, cls_id, conf, feat, img_shape, frame_num):
        self.internal_id = internal_id
        self.public_id = None
        self.class_locked = False
        self.img_h, self.img_w = float(img_shape[0]), float(img_shape[1])
        self.img_area = max(1.0, self.img_h * self.img_w)

        self.first_frame = frame_num
        self.last_frame = frame_num

        self.box = clip_box(np.asarray(box, dtype=np.float32), self.img_w, self.img_h)
        self.birth_c = _center(self.box)
        self.max_disp = 0.0
        self.hist = deque([_center(self.box)], maxlen=CFG["STATIC_WINDOW"])
        self.vel = np.zeros(4, dtype=np.float32)

        c = int(cls_id)
        self.votes = {c: float(conf)}
        self.cls_sum = {c: float(conf)}
        self.cls_n = {c: 1}
        self.stable_cls = None
        self.last_conf = float(conf)
        self.conf_sum = float(conf)
        self.max_conf = float(conf)
        self.feat = feat
        self.hits = 1
        self.age = 0
        self._refresh_stable_class()

    def diag(self):
        return _box_diag(self.box)

    def center_y_norm(self):
        return float(_center(self.box)[1]) / self.img_h

    @property
    def size_ratio_now(self):
        bw = float(self.box[2] - self.box[0])
        bh = float(self.box[3] - self.box[1])
        return _size_ratio(bw * bh, self.center_y_norm())

    def _disp_from_birth(self):
        return float(np.linalg.norm(_center(self.box) - self.birth_c))

    def _touching_border(self, b):
        m = CFG["BORDER_IGNORE_PX"]
        return (b[0] <= m) or (b[1] <= m) or (b[2] >= self.img_w - m) or (b[3] >= self.img_h - m)

    def predicted(self):
        return clip_box(self.box + self.vel * min(self.age, 4), self.img_w, self.img_h)

    def compensate(self, M):
        if M is None:
            return
        self.box = clip_box(warp_box(self.box, M), self.img_w, self.img_h)
        self.birth_c = (M[:, :2] @ self.birth_c + M[:, 2]).astype(np.float32)
        self.hist = deque([(M[:, :2] @ p + M[:, 2]).astype(np.float32) for p in self.hist],
                          maxlen=CFG["STATIC_WINDOW"])
        v = self.vel.reshape(2, 2)
        self.vel = (v @ M[:, :2].T).reshape(4).astype(np.float32)

    @property
    def is_parked(self):
        if len(self.hist) < CFG["STATIC_WINDOW"] or self.hits < CFG["PARKED_MIN_HITS"]:
            return False
        return self.max_disp < PARK_DISP_RATIO * max(self.diag(), 18.0)

    @property
    def state(self):
        if len(self.hist) < CFG["STATIC_WINDOW"] or self.hits < CFG["PARKED_MIN_HITS"]:
            return "HAREKET"
        return "PARK" if self.is_static else "HAREKET"

    @property
    def is_static(self):
        if len(self.hist) < CFG["STATIC_WINDOW"]:
            return False
        arr = np.asarray(self.hist)
        disp = float(np.linalg.norm(arr[-1] - arr[0]))
        return disp < STATIC_DISP_RATIO * max(self.diag(), 18.0)

    def _valid_offroad_park(self):
        if self.mean_conf < 0.65:
            return False
        r = self.size_ratio_now
        if r is not None and (r > 1.8 or r < 0.45):
            return False
        return True

    @property
    def is_background_structure(self):
        if not self.is_static:
            return False
        if not _in_motion_zone(self.box):
            if not self._valid_offroad_park():
                return True
        bw = max(1.0, float(self.box[2] - self.box[0]))
        bh = max(1.0, float(self.box[3] - self.box[1]))
        area_ratio = (bw * bh) / self.img_area
        dc = self.display_cls
        if area_ratio > STATIC_MAX_AREA and self.mean_conf < 0.78:
            return True
        if dc == 4:
            return True
        if dc is None and self.mean_conf < CONFIRM_MIN_CONF_FAR:
            return True
        return False

    @property
    def cls_id(self):
        if self.stable_cls is not None:
            return self.stable_cls
        return max(self.votes, key=self.votes.get)

    @property
    def display_cls(self):
        c = self.stable_cls
        if c is None:
            return None
        if self.cls_sum[c] / max(1, self.cls_n[c]) < CLASS_MIN_CONF.get(c, 0.5):
            return None
        if MERGE_VAN_TO_CAR and c == 3:
            return 0
        return c

    @property
    def mean_conf(self):
        return self.conf_sum / max(1, self.hits)

    def _refresh_stable_class(self):
        total = sum(self.votes.values()) + 1e-6
        best = max(self.votes, key=self.votes.get)
        share = self.votes[best] / total

        heavy_votes = self.votes.get(1, 0.0) + self.votes.get(2, 0.0)
        heavy_share = heavy_votes / total

        if self.class_locked and self.stable_cls is not None:
            if self.stable_cls in (0, 3) and best in (1, 2) and share >= 0.55:
                self.stable_cls = best
            return

        min_h = CFG["CONFIRM_MIN_HITS"] + (1 if best in (1, 2) else 0)
        if self.hits < min_h:
            return

        if best in (1, 2) and heavy_share >= CLASS_STABLE_SHARE:
            self.stable_cls = 2 if self.votes.get(2, 0.0) >= self.votes.get(1, 0.0) else 1
            return

        if share >= CLASS_STABLE_SHARE or self.stable_cls is None:
            self.stable_cls = best

    def update(self, box, cls_id, conf, frame_num, feat=None):
        box = clip_box(np.asarray(box, dtype=np.float32), self.img_w, self.img_h)
        self.vel = 0.55 * self.vel + 0.45 * (box - self.box)
        self.box = box
        self.last_frame = frame_num
        self.hist.append(_center(box))
        self.max_disp = max(self.max_disp, self._disp_from_birth())

        self.last_conf = float(conf)
        self.conf_sum += float(conf)
        self.max_conf = max(self.max_conf, float(conf))

        c = int(cls_id)
        if not self._touching_border(box) or self.hits < CFG["CONFIRM_MIN_HITS"]:
            for k in self.votes:
                self.votes[k] *= CLASS_VOTE_DECAY
            self.votes[c] = self.votes.get(c, 0.0) + float(conf)
            self.cls_sum[c] = self.cls_sum.get(c, 0.0) + float(conf)
            self.cls_n[c] = self.cls_n.get(c, 0) + 1

        if feat is not None:
            if self.feat is None:
                self.feat = feat
            else:
                blended = 0.8 * self.feat + 0.2 * feat
                self.feat = blended / (float(np.linalg.norm(blended)) + 1e-6)

        self.hits += 1
        self.age = 0
        self._refresh_stable_class()


def _is_confirmed(t):
    far = t.center_y_norm() < CONFIRM_FAR_CY
    hits_need = CFG["CONFIRM_MIN_HITS_FAR"] if far else CFG["CONFIRM_MIN_HITS"]
    conf_need = CONFIRM_MIN_CONF_FAR if far else CONFIRM_MIN_CONF
    if t.hits < hits_need:
        return False
    return t.mean_conf >= conf_need or t.max_conf >= CONFIRM_PEAK_CONF


def _suppress_duplicate_visible(items):
    items = sorted(
        items,
        key=lambda x: (x[0].public_id is not None, x[0].hits, x[0].mean_conf),
        reverse=True,
    )
    keep = []
    for t, b in items:
        cb = _center(b)
        diag_b = _box_diag(b)
        dup = False
        for _, kb in keep:
            if float(_iou_matrix([b], [kb])[0, 0]) > VISIBLE_DUP_IOU:
                dup = True
                break
            dist_thres = DUP_CENTER_DIAG_FRAC * min(diag_b, _box_diag(kb))
            if float(np.linalg.norm(cb - _center(kb))) < dist_thres:
                dup = True
                break
        if not dup:
            keep.append((t, b))
    return keep


# =====================================================================
# TAKİPÇİ
# =====================================================================
class PerspectiveByteTracker:
    def __init__(self):
        self._internal_seq = 1
        self._public_seq = 1
        self.tracks = []
        self.counted = {}
        self.parked_status = {}
        self.class_totals = {i: 0 for i in range(len(CLASS_NAMES))}
        self.class_totals[UNKNOWN] = 0
        self.track_records = {}

    @property
    def unique_count(self):
        return len(self.counted)

    @property
    def parked_count(self):
        return sum(1 for v in self.parked_status.values() if v == "PARK")

    @property
    def moving_count(self):
        return sum(1 for v in self.parked_status.values() if v == "HAREKET")

    def _bump(self, key, delta):
        self.class_totals[key] = max(0, self.class_totals.get(key, 0) + delta)

    def _match_stage(self, track_indices, dets, det_feats, frame_num):
        if not track_indices or not dets:
            return set(), set()

        trks = [self.tracks[i] for i in track_indices]
        preds = np.asarray([t.predicted() for t in trks], dtype=np.float32)
        dboxes = np.asarray([d[:4] for d in dets], dtype=np.float32)

        iou = _iou_matrix(preds, dboxes)
        p_c = np.stack([(preds[:, 0] + preds[:, 2]) / 2, (preds[:, 1] + preds[:, 3]) / 2], axis=1)
        d_c = np.stack([(dboxes[:, 0] + dboxes[:, 2]) / 2, (dboxes[:, 1] + dboxes[:, 3]) / 2], axis=1)
        dist = np.linalg.norm(p_c[:, None, :] - d_c[None, :, :], axis=2)

        diag = np.hypot(preds[:, 2] - preds[:, 0], preds[:, 3] - preds[:, 1])
        gate = np.maximum(CFG["MATCH_MIN_GATE"], diag * TRACK_DIST_FACTOR)[:, None]
        valid = (iou >= TRACK_IOU_THRES) | (dist <= gate)

        sim = np.zeros_like(iou)
        for i, t in enumerate(trks):
            if t.feat is None:
                continue
            for j, f in enumerate(det_feats):
                if f is not None:
                    sim[i, j] = max(0.0, float(np.dot(t.feat, f)))

        score = iou + np.clip((gate - dist) / gate, 0.0, None) * 0.45 + 0.25 * sim
        t_cls = np.array([t.cls_id for t in trks])
        d_cls = np.array([int(d[5]) for d in dets])
        score = np.where(t_cls[:, None] != d_cls[None, :], score * 0.85, score)

        cost = np.where(valid, -score, 1e6)
        rows, cols = linear_sum_assignment(cost)

        used_t, used_d = set(), set()
        for r, c in zip(rows, cols):
            if not valid[r, c]:
                continue
            ti = track_indices[r]
            x1, y1, x2, y2, conf, cls_id = dets[c]
            self.tracks[ti].update((x1, y1, x2, y2), int(cls_id), float(conf),
                                   frame_num=frame_num, feat=det_feats[c])
            used_t.add(ti)
            used_d.add(c)
        return used_t, used_d

    def _is_duplicate_birth(self, box):
        c = _center(box)
        diag_b = _box_diag(box)
        all_boxes = [t.predicted() for t in self.tracks]
        if not all_boxes:
            return False

        if float(_iou_matrix([box], all_boxes).max()) >= BIRTH_DUP_IOU:
            return True

        for ob in all_boxes:
            dist_thres = DUP_CENTER_DIAG_FRAC * min(diag_b, _box_diag(ob))
            if float(np.linalg.norm(c - _center(ob))) < dist_thres:
                return True
        return False

    def update(self, dets, M, reset, img_shape, rgb_feat, ir_feat, params, frame_num):
        if reset:
            self.tracks = []
        else:
            for t in self.tracks:
                t.compensate(M)

        high_thr = params["high"]
        high = [d for d in dets if d[4] >= high_thr]
        low = [d for d in dets if d[4] < high_thr]
        high_f = [extract_appearance(rgb_feat, ir_feat, d[:4]) for d in high]
        low_f = [extract_appearance(rgb_feat, ir_feat, d[:4]) for d in low]

        all_t = list(range(len(self.tracks)))
        used_t1, used_d1 = self._match_stage(all_t, high, high_f, frame_num)

        rem_t = [i for i in all_t if i not in used_t1]
        used_t2, used_d2 = self._match_stage(rem_t, low, low_f, frame_num)
        used_all = used_t1 | used_t2

        still = []
        for i, t in enumerate(self.tracks):
            if i not in used_all:
                t.age += 1
            if t.age <= CFG["TRACK_MAX_AGE"]:
                still.append(t)
        self.tracks = still

        for dj, d in enumerate(high):
            if dj in used_d1:
                continue
            if self._is_duplicate_birth(d[:4]):
                continue
            self.tracks.append(Track(self._internal_seq, d[:4], int(d[5]), float(d[4]),
                                     feat=high_f[dj], img_shape=img_shape, frame_num=frame_num))
            self._internal_seq += 1

        for dj, d in enumerate(low):
            if dj in used_d2:
                continue
            if float(d[4]) < BIRTH_LOW_CONF:
                continue
            if self._is_duplicate_birth(d[:4]):
                continue
            self.tracks.append(Track(self._internal_seq, d[:4], int(d[5]), float(d[4]),
                                     feat=low_f[dj], img_shape=img_shape, frame_num=frame_num))
            self._internal_seq += 1

        for t in self.tracks:
            if t.is_background_structure or not _is_confirmed(t):
                continue
            dc = t.display_cls
            if dc is not None and dc in COUNT_EXCLUDE_CLS:
                continue

            eligible_moving = t.max_disp >= COUNT_MIN_TRAVEL * max(t.diag(), 18.0)
            in_valid_park_area = _in_motion_zone(t.box) or t._valid_offroad_park()
            border_ok = (not t._touching_border(t.box)) or (t.mean_conf >= PARK_BORDER_CONF)
            eligible_parked = (
                border_ok and
                in_valid_park_area and
                (len(t.hist) >= CFG["STATIC_WINDOW"]) and
                (t.hits >= CFG["PARKED_MIN_HITS"]) and
                (t.mean_conf >= PARK_MIN_CONF)
            )
            if t.public_id is None and not (eligible_moving or eligible_parked):
                continue

            key = dc if dc is not None else UNKNOWN
            if t.public_id is None:
                t.public_id = self._public_seq
                self._public_seq += 1
                self.counted[t.public_id] = key
                self._bump(key, +1)
                if LOCK_CONFIRMED_CLASS and dc is not None:
                    t.class_locked = True
            elif self.counted[t.public_id] != key:
                old_key = self.counted[t.public_id]
                if not t.class_locked or (old_key in (0, UNKNOWN) and key in (1, 2)):
                    self._bump(old_key, -1)
                    self.counted[t.public_id] = key
                    self._bump(key, +1)
                    if LOCK_CONFIRMED_CLASS and dc is not None:
                        t.class_locked = True

            if t.public_id is not None:
                cur_st = t.state
                self.parked_status[t.public_id] = cur_st
                final_cls_name = (
                    CLASS_NAMES[self.counted[t.public_id]]
                    if self.counted[t.public_id] != UNKNOWN
                    else UNKNOWN_LABEL
                )
                self.track_records[t.public_id] = {
                    "track_id": t.public_id,
                    "first_frame": t.first_frame,
                    "last_frame": t.last_frame,
                    "hits": t.hits,
                    "mean_conf": round(t.mean_conf, 3),
                    "final_class": final_cls_name,
                    "final_state": cur_st
                }

        visible = []
        for t in self.tracks:
            if t.is_background_structure or t.age > CFG["COAST_FRAMES"]:
                continue
            if t.public_id is None:
                continue
            b = t.box if t.age == 0 else t.predicted()
            visible.append((t, b))
        return _suppress_duplicate_visible(visible)


# =====================================================================
# ÇİZİM
# =====================================================================
def draw_rgb_tracking_frame(rgb_bgr, active_tracks, frame_idx, total_frames, fps_proc, tracker):
    h0, w = rgb_bgr.shape[:2]
    vis = cv2.copyMakeBorder(rgb_bgr, TOP_BAR, BOT_BAR, 0, 0, cv2.BORDER_CONSTANT, value=BAR_COLOR)

    for track, box in active_tracks:
        b_clipped = clip_box(box, w, h0)
        x1, y1, x2, y2 = [int(round(v)) for v in b_clipped]
        if x2 <= x1 or y2 <= y1:
            continue

        vy1, vy2 = y1 + TOP_BAR, y2 + TOP_BAR

        dc = track.display_cls
        name = UNKNOWN_LABEL if dc is None else CLASS_NAMES[dc]
        st = track.state
        color = (0, 165, 255) if st == "PARK" else (UNKNOWN_COLOR if dc is None else COLORS[dc])
        label = f"ID:{track.public_id} {name} [{st}]"

        cv2.rectangle(vis, (x1, vy1), (x2, vy2), color, 2)

        (tw, th), base = cv2.getTextSize(label, FONT, LABEL_SCALE, 1)
        box_h = th + base + 6
        lbl_w = tw + 6
        lx1 = min(max(0, x1), w - lbl_w - 1)
        ly1 = vy1 - box_h if vy1 - box_h >= TOP_BAR else vy1
        ly2 = ly1 + box_h
        txt_y = ly1 + th + 3

        cv2.rectangle(vis, (lx1, ly1), (lx1 + lbl_w, ly2), color, -1)
        cv2.putText(vis, label, (lx1 + 3, txt_y), FONT, LABEL_SCALE, (0, 0, 0), 1, cv2.LINE_AA)

    top_txt = f"Mid-Fusion EO+IR -> RGB | Kare: {frame_idx + 1}/{total_frames} | FPS: {fps_proc:.1f}"
    cv2.putText(vis, top_txt, (8, TOP_BAR - 9), FONT, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

    line1 = (f"Anlik: {len(active_tracks)} | Toplam: {tracker.unique_count} "
             f"(Hareket: {tracker.moving_count}, Park: {tracker.parked_count})")
    cv2.putText(vis, line1, (8, h0 + TOP_BAR + 16), FONT, 0.43, (120, 240, 160), 1, cv2.LINE_AA)

    parts = []
    for i in range(len(CLASS_NAMES)):
        if i in COUNT_EXCLUDE_CLS:
            continue
        parts.append(f"{CLASS_NAMES[i]}: {tracker.class_totals.get(i, 0)}")
    parts.append(f"{UNKNOWN_LABEL}: {tracker.class_totals.get(UNKNOWN, 0)}")
    cv2.putText(vis, " | ".join(parts), (8, h0 + TOP_BAR + BOT_BAR - 10),
                FONT, 0.45, (210, 230, 255), 1, cv2.LINE_AA)

    return vis


# =====================================================================
# GEMINI API İNSAN DİLİNDE ÖZET RAPOR ÜRETİCİ
# =====================================================================
def generate_human_language_video_report(client, telemetry: dict):
    system_instruction = (
        "Sen elektro-optik (EO) ve kızılötesi (IR) hava gözetleme videolarından elde edilen nesne tespit, "
        "sınıflandırma ve çoklu hedef takip sonuçlarını insan dilinde akıcı, metin tabanlı özet raporlara dönüştüren "
        "bir doğal dil üretim uzmanısın. "
        "KESİNLİKLE madde işareti (*, -), numaralı liste (1., 2.), kalın başlık veya JSON anahtar adı kullanma. "
        "Çıktın, bir insan operatörün tek seferde okuyabileceği 1 veya 2 akıcı paragraftan oluşan doğal Türkçe düz metin olmalıdır. "
        "Verilen takip telemetrisindeki video süresini, takip edilen toplam benzersiz araç sayısını, sınıf dağılımını, "
        "hareket halindeki ve park halindeki araç sayılarını, aydınlatma koşulunu ve yalnızca hareketli araçlara "
        "göre belirlenen en yoğun trafik bölgesini doğal Türkçe cümlelerle özetle. "
        "AYRICA 'ir_kaynagi' alanını kontrol et: eğer 'ir_kaynagi' alanında 'IR yok, RGB kopyası kullanıldı' yazıyorsa, "
        "gerçek termal (IR) akış bulunmadığı için analizin yalnızca elektro-optik (RGB) kopyası üzerinden yapıldığını açıkça belirt. "
        "Veride bulunmayan hiçbir sayı, sınıf veya olay uydurma."
    )

    prompt = (
        "Aşağıdaki EO+IR video tespit, sınıflandırma ve çoklu hedef takip telemetrisini insan dilinde akıcı bir "
        "özet rapora dönüştür:\n"
        f"{json.dumps(telemetry, ensure_ascii=False, indent=2)}"
    )

    last_err = None
    for model_id in MODEL_CANDIDATES:
        for attempt in range(3):
            try:
                t0 = time.perf_counter()
                response = client.models.generate_content(
                    model=model_id,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=system_instruction,
                        temperature=0.2,
                        max_output_tokens=420
                    )
                )
                return response.text.strip(), round(time.perf_counter() - t0, 3), model_id
            except (ServerError, ClientError) as e:
                last_err = e
                time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"Gemini API yanıt vermedi. Son hata: {last_err}")


# =====================================================================
# VİDEO ÇİFTİ ÇÖZÜMLEME VE ANA AKIŞ
# =====================================================================
def resolve_video_pair(target_path: Path):
    if target_path.is_file():
        rgb_vid = target_path
        if rgb_vid.stem == "rgb":
            ir_vid = rgb_vid.with_name("ir" + rgb_vid.suffix)
        else:
            ir_vid = Path(str(rgb_vid).replace("_rgb", "_ir"))
        return rgb_vid, ir_vid if ir_vid.exists() else None

    rgb_list = sorted(
        list(target_path.glob("rgb.mp4")) + list(target_path.glob("rgb.avi")) +
        list(target_path.glob("*_rgb.mp4")) + list(target_path.glob("*_rgb.avi"))
    )
    if not rgb_list:
        return None, None

    rgb_vid = rgb_list[0]
    if rgb_vid.stem == "rgb":
        ir_vid = rgb_vid.with_name("ir" + rgb_vid.suffix)
    else:
        ir_vid = Path(str(rgb_vid).replace("_rgb", "_ir"))
    return rgb_vid, ir_vid if ir_vid.exists() else None


def discover_video_targets(root_path: Path):
    if root_path.is_file():
        return [root_path]
    direct_rgb, _ = resolve_video_pair(root_path)
    if direct_rgb is not None:
        return [root_path]
    targets = []
    for sub in sorted(root_path.iterdir()):
        if sub.is_dir():
            r, _ = resolve_video_pair(sub)
            if r is not None:
                targets.append(sub)
    return targets


def process_single_sequence(target_path: Path, model, device, out_dir: Path, client=None):
    global CFG, _SIZE_COEF, ROAD_MASK, CURRENT_FRAME
    _SIZE_COEF = None
    CURRENT_FRAME = 0

    rgb_vid_path, ir_vid_path = resolve_video_pair(target_path)
    if rgb_vid_path is None:
        print(f"[ATLANDI] {target_path} içinde RGB video bulunamadı.")
        return None

    cap_rgb = cv2.VideoCapture(str(rgb_vid_path))
    cap_ir = cv2.VideoCapture(str(ir_vid_path)) if ir_vid_path else None

    total_frames = int(cap_rgb.get(cv2.CAP_PROP_FRAME_COUNT))
    src_fps = cap_rgb.get(cv2.CAP_PROP_FPS) or 15.0
    w0 = int(cap_rgb.get(cv2.CAP_PROP_FRAME_WIDTH))
    h0 = int(cap_rgb.get(cv2.CAP_PROP_FRAME_HEIGHT))

    CFG = build_adaptive_config(src_fps, w0, h0)
    ROAD_MASK = build_motion_zone_mask(rgb_vid_path, w0, h0)
    print(f"Yol bölgesi maskesi: {'hazır' if ROAD_MASK is not None else 'üretilemedi (park kuralı devre dışı)'}")

    out_fps = max(1.0, src_fps * VIDEO_SPEED_FACTOR)

    stem = rgb_vid_path.parent.name if rgb_vid_path.stem == "rgb" else rgb_vid_path.stem.replace("_rgb", "")
    print(f"\n--- Sekans: {stem} ({w0}x{h0} @ {src_fps:.1f} FPS) | IR: {'Var' if ir_vid_path else 'Yok'} ---")

    out_video_path = out_dir / f"{stem}_fusion_rgb_tracking.mp4"
    out_csv_path = out_dir / f"{stem}_tracking_log.csv"
    out_summary_csv = out_dir / f"{stem}_track_summary.csv"

    tracker = PerspectiveByteTracker()
    video_writer = None
    csv_file = open(out_csv_path, "w", newline="", encoding="utf-8-sig")
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow(["frame", "track_id", "class", "state", "conf", "x1", "y1", "x2", "y2"])

    prev_gray, prev_rgb, prev_dets = None, None, []
    frame_idx = 0
    fps_ema = None
    luminances = []
    moving_grid_counts = defaultdict(int)
    t_proc_start = time.perf_counter()

    try:
        while cap_rgb.isOpened():
            t0 = time.time()
            ret_rgb, rgb_frame = cap_rgb.read()
            if not ret_rgb:
                break

            CURRENT_FRAME = frame_idx + 1

            if cap_ir is not None:
                ret_ir, ir_frame = cap_ir.read()
                if not ret_ir:
                    ir_frame = rgb_frame.copy()
                elif ir_frame.shape[:2] != rgb_frame.shape[:2]:
                    ir_frame = cv2.resize(ir_frame, (w0, h0))
            else:
                ir_frame = rgb_frame.copy()

            params = frame_params(rgb_frame)
            luminances.append(params["lum_255"])

            rgb_src = adaptive_brighten(rgb_frame) if params["dark"] else rgb_frame
            rgb_infer, ir_infer = (enhance_rgb_ir(rgb_src, ir_frame)
                                   if USE_CLAHE_PREPROC else (rgb_src, ir_frame))

            dets = run_multiscale_fusion_inference(model, rgb_infer, ir_infer, device, params,
                                                   raw_rgb=rgb_frame, raw_ir=ir_frame)

            cur_gray = cv2.cvtColor(rgb_frame, cv2.COLOR_BGR2GRAY)
            cut = prev_gray is not None and is_scene_cut(prev_rgb, rgb_frame)
            M = None
            if not cut and prev_gray is not None:
                M = estimate_camera_motion(prev_gray, cur_gray, prev_dets)

            active = tracker.update(dets, M, cut, (h0, w0),
                                    rgb_infer, ir_infer, params, frame_num=CURRENT_FRAME)

            for trk, box in active:
                if trk.public_id is None:
                    continue
                b_clipped = clip_box(box, w0, h0)
                x1, y1, x2, y2 = [int(round(v)) for v in b_clipped]

                if trk.state == "HAREKET":
                    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
                    col_idx = min(int(cx / (w0 / 3.0)), 2)
                    row_idx = min(int(cy / (h0 / 3.0)), 2)
                    moving_grid_counts[f"{['Kuzey', 'Merkez', 'Güney'][row_idx]}-{['Batı', 'Orta', 'Doğu'][col_idx]}"] += 1

                dc = trk.display_cls
                cls_name = CLASS_NAMES[dc] if dc is not None else UNKNOWN_LABEL
                csv_writer.writerow([CURRENT_FRAME, trk.public_id, cls_name, trk.state,
                                     f"{trk.last_conf:.3f}", x1, y1, x2, y2])

            fps_inst = 1.0 / max(1e-4, time.time() - t0)
            fps_ema = fps_inst if fps_ema is None else 0.9 * fps_ema + 0.1 * fps_inst

            vis_frame = draw_rgb_tracking_frame(rgb_frame, active, frame_idx,
                                                total_frames, fps_ema, tracker)

            if SAVE_OUTPUT_VIDEO:
                if video_writer is None:
                    vh, vw = vis_frame.shape[:2]
                    video_writer = cv2.VideoWriter(str(out_video_path),
                                                   cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (vw, vh))
                video_writer.write(vis_frame)

            if SHOW_LIVE_WINDOW:
                cv2.imshow("VTUAV Mid-Fusion Tespit & Takip (RGB)", vis_frame)
                if cv2.waitKey(1) & 0xFF == 27:
                    break

            prev_gray, prev_rgb, prev_dets = cur_gray, rgb_frame.copy(), dets
            frame_idx += 1

    finally:
        cap_rgb.release()
        if cap_ir is not None:
            cap_ir.release()
        if video_writer is not None:
            video_writer.release()
        csv_file.close()

    with open(out_summary_csv, "w", newline="", encoding="utf-8-sig") as sf:
        sw = csv.writer(sf)
        sw.writerow(["track_id", "first_frame", "last_frame", "hits", "mean_conf", "final_class", "final_state"])
        for tid in sorted(tracker.track_records.keys()):
            rec = tracker.track_records[tid]
            sw.writerow([rec["track_id"], rec["first_frame"], rec["last_frame"],
                         rec["hits"], rec["mean_conf"], rec["final_class"], rec["final_state"]])

    total_elapsed = time.perf_counter() - t_proc_start
    avg_fps = frame_idx / max(total_elapsed, 1e-4)
    duration_sec = round(frame_idx / src_fps, 1)
    avg_lum = float(np.mean(luminances)) if luminances else 0.0

    is_night = avg_lum < (DARK_MEAN_THRES * 255.0)
    ir_source_str = "gerçek IR videosu" if ir_vid_path is not None else "IR yok, RGB kopyası kullanıldı"

    totals = tracker.class_totals
    class_breakdown = {
        "otomobil (car)": totals.get(0, 0),
        "kamyon (truck)": totals.get(1, 0),
        "otobüs (bus)": totals.get(2, 0),
        "minibüs/van (van)": totals.get(3, 0),
        "tanımlanamayan araç": totals.get(UNKNOWN, 0)
    }

    telemetry = {
        "sekans_adi": stem,
        "video_suresi_saniye": duration_sec,
        "islenen_kare_sayisi": frame_idx,
        "ortalama_islem_hizi_fps": round(avg_fps, 1),
        "ortalama_parlaklik": round(avg_lum, 1),
        "ir_kaynagi": ir_source_str,
        "aydinlatma_ve_sensor_durumu": (
            "Gece (IR termal baskın + adaptif EO)" if is_night
            else ("Gündüz (EO + IR dengeli füzyon, CLAHE)" if ir_vid_path is not None
                  else "Gündüz (Yalnızca EO/RGB görüntüsü, IR akışı mevcut değil)")
        ),
        "toplam_benzersiz_arac_sayisi": tracker.unique_count,
        "hareket_halindeki_arac_sayisi": tracker.moving_count,
        "park_halindeki_arac_sayisi": tracker.parked_count,
        "sinif_bazli_arac_dagilimi": class_breakdown,
        "hareketli_arac_en_yogun_bolge": (
            max(moving_grid_counts.items(), key=lambda x: x[1])[0]
            if moving_grid_counts else "Hareketli araç yoğunluğu saptanmadı"
        )
    }

    print(json.dumps(telemetry, ensure_ascii=False, indent=2))
    print(f"Çıktı Videosu : {out_video_path}")
    print(f"Takip CSV Kaydı: {out_csv_path}")

    if client is not None:
        report_text, lat, used_model = generate_human_language_video_report(client, telemetry)
        print(f"\n--- İNSAN DİLİNDE ÖZET RAPOR ({used_model} | {lat} sn) ---")
        print(report_text)

        out_json = out_dir / f"{stem}_llm_rapor.json"
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump({"telemetry": telemetry, "insan_dili_ozet_rapor": report_text}, f, ensure_ascii=False, indent=2)

        out_txt = out_dir / f"{stem}_llm_rapor.txt"
        with open(out_txt, "w", encoding="utf-8") as f:
            f.write(f"=== Sekans: {stem} ===\n")
            f.write(f"Telemetri:\n{json.dumps(telemetry, ensure_ascii=False, indent=2)}\n\n")
            f.write(f"İnsan Dilinde Özet Rapor:\n{report_text}\n")
    return telemetry


def main():
    parser = argparse.ArgumentParser(description="VTUAV EO+IR Çoklu Hedef Takip ve Doğal Dil Raporlama")
    parser.add_argument("--video_dir", type=Path, default=DEFAULT_VIDEO_DIR,
                        help="Tek bir sekans klasörü, video dosyası veya tüm sekansları içeren ana klasör")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS,
                        help="YOLO26s-MidFusion ağırlık dosyası (.pt)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR,
                        help="Çıktıların kaydedileceği klasör")
    parser.add_argument("--no_show", action="store_true", help="Canlı pencere önizlemesini kapat")
    args = parser.parse_args()

    global SHOW_LIVE_WINDOW
    if args.no_show:
        SHOW_LIVE_WINDOW = False

    args.out.mkdir(parents=True, exist_ok=True)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model = load_fusion_model(args.weights, device)

    targets = discover_video_targets(args.video_dir)
    if not targets:
        raise FileNotFoundError(f"Belirtilen yolda işlenecek video bulunamadı: {args.video_dir}")

    client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None
    if client is None:
        print("[UYARI] Terminalde GEMINI_API_KEY tanımlı değil; yalnızca takip CSV ve videoları üretilecek.")

    try:
        for idx, target in enumerate(targets, start=1):
            print(f"\n[{idx}/{len(targets)}] İşleniyor: {target}")
            process_single_sequence(target, model, device, args.out, client=client)
    finally:
        if SHOW_LIVE_WINDOW:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()