import copy
import csv
import time
import xml.etree.ElementTree as ET
import cv2
import torch
import torch.nn as nn
import torchvision
import numpy as np
from pathlib import Path
from ultralytics import YOLO
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils.ops import scale_boxes

try:
    from ultralytics.utils.nms import non_max_suppression
except ImportError:
    from ultralytics.utils.ops import non_max_suppression


# --- EĞİTİM SIRASINDA KAYDEDİLEN ÖZEL MİMARİ SINIFLARI ---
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
# AYARLAR VE KLASÖR YOLLARI
# =====================================================================
WORK_DIR = Path(__file__).resolve().parent

# Füzyon model ağırlığı (Zorunlu)
FUSION_WEIGHTS_PATH = Path(r"C:\Users\melis\Desktop\DilModeliyleRaporlama\best.pt")
if not FUSION_WEIGHTS_PATH.exists():
    FUSION_WEIGHTS_PATH = WORK_DIR / "results" / "mid_fusion_yolo26s" / "weights" / "best.pt"

# Ayrı eğitilmiş tek-kanallı RGB ve IR ağırlıkları
RGB_WEIGHTS_PATH = Path(r"C:\Users\melis\Desktop\BitirmeModelEgitimleri\YOLOv26s_Baseline\results\baseline_rgb_yolo26s\weights\best.pt")
IR_WEIGHTS_PATH  = Path(r"C:\Users\melis\Desktop\BitirmeModelEgitimleri\YOLOv26s_Baseline\results\baseline_ir_yolo26s\weights\best.pt")

# Test etmek istediğiniz TEK sekans klasörünün yolu:
TARGET_PATH = Path(r"C:\Users\melis\Desktop\DogrulamaTestVideo\009")

# Çıktı klasörü
OUTPUT_DIR = WORK_DIR / "results" / "quad_comparison"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SAVE_VIDEOS        = True
VIDEO_SPEED_FACTOR = 0.50

# --- ETİKET VE ÇIKARIM PARAMETRELERİ ---
EVAL_IOU_THRES     = 0.50
EVAL_BORDER_MARGIN = 20
USE_CLAHE_PREPROC  = True
SAHI_SLICE_SIZE    = 320
SAHI_OVERLAP       = 0.30
SLICE_EDGE_MARGIN  = 4     # Dilim iç kenarında kesilen yarım kutuları elemek için piksel payı

CONF_THRESHOLD     = 0.18
CLASS_CONF_THRES   = {
    0: 0.27,  # car
    1: 0.38,  # truck
    2: 0.30,  # bus
    3: 0.55,  # van
    4: 0.38,  # freight car
}

AGNOSTIC_IOU_THRES = 0.45
NESTED_IOS_THRES   = 0.65
MIN_AREA_RATIO     = 0.0003
MAX_AREA_RATIO     = 0.12

REF_CAR_MIN_CONF   = 0.45
REF_MIN_CARS       = 5
REL_BIG_MIN        = 1.35
USE_ASPECT_UPGRADE = True
REL_NOISE_MIN      = 0.20
CAR_TO_BUS_REL     = 3.0
GREEN_DROP_RATIO   = 0.40
USE_VEGETATION_FILTER = True

CLASS_NAMES = ["car", "truck", "bus", "van", "freight car"]
CLASS_NAME_TO_ID = {
    "car": 0, "truck": 1, "bus": 2, "van": 3,
    "freight car": 4, "freight_car": 4, "feright car": 4, "feright_car": 4,
}
COLORS = [
    (50, 220, 50), (255, 190, 0), (220, 50, 220), (0, 230, 255), (40, 60, 255)
]


# =====================================================================
# YARDIMCI FONKSİYONLAR
# =====================================================================
def parse_label_file(label_path: Path, orig_w: int, orig_h: int):
    if not label_path.exists():
        return []
    boxes = []
    suffix = label_path.suffix.lower()
    if suffix == ".xml":
        tree = ET.parse(str(label_path))
        root = tree.getroot()
        for obj in root.findall("object"):
            name_el = obj.find("name")
            if name_el is None or name_el.text is None:
                continue
            cls_name = name_el.text.strip().lower()
            if cls_name not in CLASS_NAME_TO_ID:
                continue
            cls_id = CLASS_NAME_TO_ID[cls_name]
            bnd = obj.find("bndbox")
            poly = obj.find("polygon")
            if bnd is not None:
                boxes.append((
                    float(bnd.find("xmin").text), float(bnd.find("ymin").text),
                    float(bnd.find("xmax").text), float(bnd.find("ymax").text), cls_id
                ))
            elif poly is not None:
                xs = [float(poly.find(f"x{k}").text) for k in range(1, 5) if poly.find(f"x{k}") is not None]
                ys = [float(poly.find(f"y{k}").text) for k in range(1, 5) if poly.find(f"y{k}") is not None]
                if xs and ys:
                    boxes.append((min(xs), min(ys), max(xs), max(ys), cls_id))
    elif suffix == ".txt":
        with open(label_path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    cls_id = int(float(parts[0]))
                    cx, cy, bw, bh = map(float, parts[1:5])
                    boxes.append((
                        (cx - bw / 2.0) * orig_w, (cy - bh / 2.0) * orig_h,
                        (cx + bw / 2.0) * orig_w, (cy + bh / 2.0) * orig_h, cls_id
                    ))
    return boxes


def load_sequence_ground_truth(labels_dir: Path, was_padded_840x712: bool):
    if not labels_dir.exists():
        return []
    files = sorted(list(labels_dir.glob("*.xml")) + list(labels_dir.glob("*.txt")))
    orig_w, orig_h = (840, 712) if was_padded_840x712 else (640, 512)
    pad = 100 if was_padded_840x712 else 0
    seq_gt = []
    for fpath in files:
        raw_boxes = parse_label_file(fpath, orig_w, orig_h)
        adjusted = []
        for (x1, y1, x2, y2, cls_id) in raw_boxes:
            ax1, ay1 = max(0.0, x1 - pad), max(0.0, y1 - pad)
            ax2, ay2 = max(0.0, x2 - pad), max(0.0, y2 - pad)
            if ax2 > ax1 and ay2 > ay1:
                adjusted.append((ax1, ay1, ax2, ay2, cls_id))
        seq_gt.append(adjusted)
    return seq_gt


def filter_border_boxes(boxes, img_w: int, img_h: int, margin: int = 20):
    if margin <= 0 or not boxes:
        return boxes
    kept = []
    for b in boxes:
        cx = (b[0] + b[2]) * 0.5
        cy = (b[1] + b[3]) * 0.5
        if margin <= cx <= (img_w - margin) and margin <= cy <= (img_h - margin):
            kept.append(b)
    return kept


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


def evaluate_frame_detections(preds, gts, iou_thres=0.50, class_agnostic=False):
    if not gts and not preds:
        return 0, 0, 0
    if not gts:
        return 0, len(preds), 0
    if not preds:
        return 0, 0, len(gts)

    pred_boxes = np.array([p[:4] for p in preds], dtype=np.float32)
    gt_boxes   = np.array([g[:4] for g in gts], dtype=np.float32)
    iou_mat    = _iou_matrix(pred_boxes, gt_boxes)

    matched_gt = set()
    tp = 0
    for pi in np.argsort([-p[4] for p in preds]):
        p_cls = preds[pi][5]
        best_iou, best_gi = 0.0, -1
        for gi in range(len(gts)):
            if gi in matched_gt:
                continue
            cls_ok = True if class_agnostic else (gts[gi][4] == p_cls)
            if cls_ok and iou_mat[pi, gi] >= iou_thres and iou_mat[pi, gi] > best_iou:
                best_iou, best_gi = iou_mat[pi, gi], gi
        if best_gi != -1:
            matched_gt.add(best_gi)
            tp += 1
    return tp, len(preds) - tp, len(gts) - tp


def load_fusion_model(weights_path: Path, device: str):
    if not weights_path.exists():
        raise FileNotFoundError(f"Füzyon ağırlık dosyası bulunamadı: {weights_path}")
    ckpt = torch.load(str(weights_path), map_location=device, weights_only=False)
    return ckpt["model"].float().to(device).eval()


def load_unimodal_model(weights_path, device: str):
    if weights_path is None:
        return None
    p = Path(weights_path)
    if not p.exists():
        print(f"UYARI: Tek-kanallı ağırlık bulunamadı ({p}). Füzyon modeli kanal maskeleme ile kullanılacak.")
        return None
    return YOLO(str(p)).model.float().to(device).eval()


def enhance_for_inference(rgb_bgr: np.ndarray, ir_bgr: np.ndarray):
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    lab = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    rgb_enh = cv2.cvtColor(cv2.merge([clahe.apply(l), a, b]), cv2.COLOR_LAB2BGR)
    if ir_bgr.ndim == 3:
        ir_enh = cv2.cvtColor(clahe.apply(cv2.cvtColor(ir_bgr, cv2.COLOR_BGR2GRAY)), cv2.COLOR_GRAY2BGR)
    else:
        ir_enh = cv2.cvtColor(clahe.apply(ir_bgr), cv2.COLOR_GRAY2BGR)
    return rgb_enh, ir_enh


def remove_white_border_frame(rgb_img, ir_img):
    h, w = rgb_img.shape[:2]
    if (w, h) == (840, 712):
        pad = 100
        return rgb_img[pad:h - pad, pad:w - pad].copy(), ir_img[pad:h - pad, pad:w - pad].copy()
    return rgb_img, ir_img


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


def suppress_nested_boxes(det_tensor: torch.Tensor, ios_thres: float = 0.65) -> torch.Tensor:
    if det_tensor is None or len(det_tensor) <= 1:
        return det_tensor
    order = torch.argsort(det_tensor[:, 4], descending=True)
    det_sorted = det_tensor[order]
    keep = []
    boxes = det_sorted[:, :4]
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    for i in range(len(det_sorted)):
        suppress = False
        for k in keep:
            ix1 = torch.maximum(boxes[i, 0], boxes[k, 0])
            iy1 = torch.maximum(boxes[i, 1], boxes[k, 1])
            ix2 = torch.minimum(boxes[i, 2], boxes[k, 2])
            iy2 = torch.minimum(boxes[i, 3], boxes[k, 3])
            inter = torch.clamp(ix2 - ix1, min=0) * torch.clamp(iy2 - iy1, min=0)
            if (inter / (torch.minimum(areas[i], areas[k]) + 1e-6)) > ios_thres:
                suppress = True
                break
        if not suppress:
            keep.append(i)
    return det_sorted[keep]


def reference_car_area(det_tensor: torch.Tensor):
    cars = det_tensor[(det_tensor[:, 5] == 0) & (det_tensor[:, 4] >= REF_CAR_MIN_CONF)]
    if len(cars) < REF_MIN_CARS:
        return None
    areas = (cars[:, 2] - cars[:, 0]) * (cars[:, 3] - cars[:, 1])
    return float(areas.median())


def filter_false_positives(det_tensor: torch.Tensor, img_w: int, img_h: int) -> torch.Tensor:
    if det_tensor is None or len(det_tensor) == 0:
        return det_tensor
    img_area = float(img_w * img_h)
    ref_area = reference_car_area(det_tensor)
    keep_mask = []
    for idx in range(len(det_tensor)):
        x1, y1, x2, y2, conf, cls_id = det_tensor[idx, :6]
        conf = float(conf)
        bw, bh = max(1.0, float(x2 - x1)), max(1.0, float(y2 - y1))
        area = bw * bh
        area_ratio = area / img_area
        aspect_ratio = max(bw / bh, bh / bw)
        cls_int = int(cls_id)

        if area_ratio > MAX_AREA_RATIO or area_ratio < MIN_AREA_RATIO:
            keep_mask.append(False)
            continue
        if ref_area is not None and area < REL_NOISE_MIN * ref_area:
            keep_mask.append(False)
            continue
        if cls_int in (1, 2, 3, 4):
            too_small = (area < REL_BIG_MIN * ref_area) if ref_area is not None else (area_ratio < 0.004)
            if too_small:
                det_tensor[idx, 5] = 0.0
                cls_int = 0
        if conf < CLASS_CONF_THRES.get(cls_int, 0.27):
            keep_mask.append(False)
            continue
        if cls_int == 0 and aspect_ratio > 2.75 and conf < 0.42:
            keep_mask.append(False)
            continue
        if cls_int == 0 and USE_ASPECT_UPGRADE:
            if aspect_ratio > 3.10 and area_ratio > 0.016:
                det_tensor[idx, 5] = 4.0
                cls_int = 4
            elif aspect_ratio > 2.45 and area_ratio > 0.011:
                det_tensor[idx, 5] = 1.0
                cls_int = 1
        if cls_int == 0 and ref_area is not None and area >= CAR_TO_BUS_REL * ref_area:
            det_tensor[idx, 5] = 2.0

        keep_mask.append(True)
    return det_tensor[torch.tensor(keep_mask, device=det_tensor.device, dtype=torch.bool)]


def filter_vegetation(results, rgb_bgr):
    if not USE_VEGETATION_FILTER or not results or rgb_bgr is None:
        return results
    hsv = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2HSV)
    if float(hsv[:, :, 2].mean()) < 70.0:
        return results
    green = ((hsv[:, :, 0] >= 30) & (hsv[:, :, 0] <= 90) & (hsv[:, :, 1] >= 50) & (hsv[:, :, 2] >= 30)).astype(np.uint8)
    H, W = green.shape
    kept = []
    for (x1, y1, x2, y2, conf, cls_id) in results:
        cx1, cy1, cx2, cy2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
        if cx2 <= cx1 or cy2 <= cy1:
            continue
        if float(green[cy1:cy2, cx1:cx2].mean()) > GREEN_DROP_RATIO:
            continue
        kept.append((x1, y1, x2, y2, conf, cls_id))
    return kept


def _forward_patch(model, patch_a, patch_b, device, img_size=640, is_fusion=True):
    ph, pw = patch_a.shape[:2]
    a_pad = letterbox(patch_a, (img_size, img_size))
    a_tensor = torch.from_numpy(np.ascontiguousarray(a_pad[:, :, ::-1].transpose(2, 0, 1))).float() / 255.0

    if is_fusion:
        b_pad = letterbox(patch_b, (img_size, img_size))
        b_tensor = torch.from_numpy(np.ascontiguousarray(b_pad[:, :, ::-1].transpose(2, 0, 1))).float() / 255.0
        inp = torch.cat([a_tensor, b_tensor], dim=0).unsqueeze(0).to(device)
    else:
        inp = a_tensor.unsqueeze(0).to(device)

    with torch.no_grad():
        raw_out = model(inp)
        if isinstance(raw_out, (list, tuple)):
            raw_out = raw_out[0]
        if getattr(model, "end2end", False) and raw_out.shape[-1] == 6:
            det = raw_out[0]
            det = det[det[:, 4] >= CONF_THRESHOLD]
        else:
            det = non_max_suppression(raw_out, conf_thres=CONF_THRESHOLD, iou_thres=AGNOSTIC_IOU_THRES, agnostic=True)[0]

    if det is None or len(det) == 0:
        return torch.empty((0, 6), device=device)
    det[:, :4] = scale_boxes((img_size, img_size), det[:, :4], (ph, pw))
    det[:, 0].clamp_(0, pw)
    det[:, 2].clamp_(0, pw)
    det[:, 1].clamp_(0, ph)
    det[:, 3].clamp_(0, ph)
    return det[:, :6]


def run_clean_sahi_inference(model, img_a, img_b, device, slice_size=320, overlap=0.30, is_fusion=True, veg_ref_bgr=None):
    h, w = img_a.shape[:2]
    all_dets = []
    full_det = _forward_patch(model, img_a, img_b, device, img_size=640, is_fusion=is_fusion)
    if len(full_det) > 0:
        all_dets.append(full_det)

    step = int(slice_size * (1.0 - overlap))
    for y in range(0, h, step):
        for x in range(0, w, step):
            x2, y2 = min(w, x + slice_size), min(h, y + slice_size)
            x1, y1 = max(0, x2 - slice_size), max(0, y2 - slice_size)
            pw, ph = x2 - x1, y2 - y1
            patch_b = img_b[y1:y2, x1:x2] if (is_fusion and img_b is not None) else None
            det = _forward_patch(model, img_a[y1:y2, x1:x2], patch_b, device, img_size=640, is_fusion=is_fusion)
            if len(det) > 0:
                allowed_slice_cls = (det[:, 5] == 0) | (det[:, 5] == 2)
                det = det[allowed_slice_cls]

                # Dilimin iç sınırında yarıda kesilen kutuların tam araç kutularını ezmesini engelle
                if len(det) > 0 and SLICE_EDGE_MARGIN > 0:
                    valid_slice_box = torch.ones(len(det), dtype=torch.bool, device=det.device)
                    if x1 > 0:
                        valid_slice_box &= (det[:, 0] > SLICE_EDGE_MARGIN)
                    if x2 < w:
                        valid_slice_box &= (det[:, 2] < (pw - SLICE_EDGE_MARGIN))
                    if y1 > 0:
                        valid_slice_box &= (det[:, 1] > SLICE_EDGE_MARGIN)
                    if y2 < h:
                        valid_slice_box &= (det[:, 3] < (ph - SLICE_EDGE_MARGIN))
                    det = det[valid_slice_box]

                if len(det) > 0:
                    det[:, 0] += x1
                    det[:, 2] += x1
                    det[:, 1] += y1
                    det[:, 3] += y1
                    all_dets.append(det)

    if not all_dets:
        return []
    merged = torch.cat(all_dets, dim=0)
    keep_idx = torchvision.ops.nms(merged[:, :4], merged[:, 4], AGNOSTIC_IOU_THRES)
    nms_det = suppress_nested_boxes(merged[keep_idx], ios_thres=NESTED_IOS_THRES)
    final_det = filter_false_positives(nms_det, w, h)

    results = []
    if len(final_det) > 0:
        final_det[:, :4] = final_det[:, :4].round()
        for row in final_det.cpu().numpy():
            x1, y1, x2, y2, conf, cls_id = row[:6]
            results.append((int(x1), int(y1), int(x2), int(y2), float(conf), int(cls_id)))
    return filter_vegetation(results, veg_ref_bgr)


# =====================================================================
# 4 EKRANLI ÇİZİM FONKSİYONLARI (TAKİPSİZ / SADECE SINIF ADI)
# =====================================================================
def draw_panel_header(img, title, subtitle):
    cv2.rectangle(img, (0, 0), (img.shape[1], 32), (20, 20, 20), -1)
    cv2.putText(img, title, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    (sw, _), _ = cv2.getTextSize(subtitle, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
    cv2.putText(img, subtitle, (img.shape[1] - sw - 10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 230, 255), 1, cv2.LINE_AA)


def draw_gt_panel(frame_bgr, gt_boxes, frame_idx, total_gt_instances, title="1. XML GERCEK ETIKET (GT)"):
    vis = frame_bgr.copy()
    h, w = vis.shape[:2]
    for (x1, y1, x2, y2, cls_id) in gt_boxes:
        x1, y1 = max(0, int(round(x1))), max(0, int(round(y1)))
        x2, y2 = min(w - 1, int(round(x2))), min(h - 1, int(round(y2)))
        c_idx = min(int(cls_id), len(CLASS_NAMES) - 1)
        color = COLORS[c_idx % len(COLORS)]
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        label = f"{CLASS_NAMES[c_idx]}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        ty = max(th + 4, y1 - 3)
        cv2.rectangle(vis, (x1, ty - th - 3), (x1 + tw + 4, ty + 2), color, -1)
        cv2.putText(vis, label, (x1 + 2, ty - 1), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)

    draw_panel_header(vis, title, f"Kare:{frame_idx+1} | Anlik:{len(gt_boxes)} | Top.Kutu:{total_gt_instances}")
    return vis


def draw_det_panel(frame_bgr, dets, title, total_det_instances, f1_live):
    vis = frame_bgr.copy()
    h, w = vis.shape[:2]
    for (x1, y1, x2, y2, conf, cls_id) in dets:
        x1, y1 = max(0, int(round(x1))), max(0, int(round(y1)))
        x2, y2 = min(w - 1, int(round(x2))), min(h - 1, int(round(y2)))
        c_idx = min(int(cls_id), len(CLASS_NAMES) - 1)
        color = COLORS[c_idx % len(COLORS)]
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        label = f"{CLASS_NAMES[c_idx]}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        ty = max(th + 4, y1 - 3)
        cv2.rectangle(vis, (x1, ty - th - 3), (x1 + tw + 4, ty + 2), color, -1)
        cv2.putText(vis, label, (x1 + 2, ty - 1), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)

    draw_panel_header(vis, title, f"F1:{f1_live:.3f} | Anlik:{len(dets)} | Top.Kutu:{total_det_instances}")
    return vis


def build_quad_frame(p_gt, p_rgb, p_ir, p_fus):
    top = np.hstack([p_gt, p_rgb])
    bot = np.hstack([p_ir, p_fus])
    grid = np.vstack([top, bot])
    h, w = grid.shape[:2]
    cv2.line(grid, (w // 2, 0), (w // 2, h), (255, 255, 255), 2)
    cv2.line(grid, (0, h // 2), (w, h // 2), (255, 255, 255), 2)
    return grid


# =====================================================================
# 4 EKRANLI VE ÇİFT GT (labels_rgb + labels_ir) DEĞERLENDİRME
# =====================================================================
def calc_metrics(tp, fp, fn):
    p = tp / (tp + fp + 1e-6)
    r = tp / (tp + fn + 1e-6)
    f1 = 2 * p * r / (p + r + 1e-6)
    return p, r, f1


def evaluate_quad_sequence(seq_dir: Path, fusion_model, rgb_model, ir_model, device: str, video_out_path: Path = None):
    rgb_videos = list(seq_dir.glob("*_rgb.mp4"))
    ir_videos  = list(seq_dir.glob("*_ir.mp4"))
    if not rgb_videos or not ir_videos:
        return None

    cap_rgb = cv2.VideoCapture(str(rgb_videos[0]))
    cap_ir  = cv2.VideoCapture(str(ir_videos[0]))
    if not cap_rgb.isOpened():
        return None

    orig_w = int(cap_rgb.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(cap_rgb.get(cv2.CAP_PROP_FRAME_HEIGHT))
    src_fps = cap_rgb.get(cv2.CAP_PROP_FPS) or 10.0
    out_fps = max(1.0, src_fps * VIDEO_SPEED_FACTOR)
    was_padded = (orig_w, orig_h) == (840, 712)

    gt_sources = {}
    seq_gt_rgb = load_sequence_ground_truth(seq_dir / "labels_rgb", was_padded)
    seq_gt_ir  = load_sequence_ground_truth(seq_dir / "labels_ir", was_padded)
    if seq_gt_rgb:
        gt_sources["labels_rgb"] = seq_gt_rgb
    if seq_gt_ir:
        gt_sources["labels_ir"] = seq_gt_ir

    vis_gt_key = "labels_ir" if "labels_ir" in gt_sources else ("labels_rgb" if "labels_rgb" in gt_sources else None)

    modes = ["rgb", "ir", "fusion"]
    stats = {
        gk: {m: {"tp": 0, "fp": 0, "fn": 0, "ltp": 0, "lfp": 0, "lfn": 0} for m in modes}
        for gk in gt_sources
    }
    det_counts = {m: 0 for m in modes}
    gt_counts  = {gk: 0 for gk in gt_sources}
    gt_class_counts = {gk: {CLASS_NAMES[i]: 0 for i in range(len(CLASS_NAMES))} for gk in gt_sources}

    frame_idx = 0
    video_writer = None

    try:
        while cap_rgb.isOpened():
            ret_rgb, rgb_frame = cap_rgb.read()
            if not ret_rgb:
                break
            ret_ir, ir_frame = cap_ir.read()
            if not ret_ir:
                ir_frame = rgb_frame.copy()
            elif ir_frame.shape[:2] != rgb_frame.shape[:2]:
                ir_frame = cv2.resize(ir_frame, (rgb_frame.shape[1], rgb_frame.shape[0]))

            rgb_clean, ir_clean = remove_white_border_frame(rgb_frame, ir_frame)
            rgb_infer, ir_infer = enhance_for_inference(rgb_clean, ir_clean) if USE_CLAHE_PREPROC else (rgb_clean, ir_clean)
            zero_img = np.zeros_like(rgb_infer)

            if rgb_model is not None:
                dets_rgb = run_clean_sahi_inference(rgb_model, rgb_infer, None, device, SAHI_SLICE_SIZE, SAHI_OVERLAP, is_fusion=False, veg_ref_bgr=rgb_clean)
            else:
                dets_rgb = run_clean_sahi_inference(fusion_model, rgb_infer, zero_img, device, SAHI_SLICE_SIZE, SAHI_OVERLAP, is_fusion=True, veg_ref_bgr=rgb_clean)

            if ir_model is not None:
                dets_ir = run_clean_sahi_inference(ir_model, ir_infer, None, device, SAHI_SLICE_SIZE, SAHI_OVERLAP, is_fusion=False, veg_ref_bgr=None)
            else:
                dets_ir = run_clean_sahi_inference(fusion_model, zero_img, ir_infer, device, SAHI_SLICE_SIZE, SAHI_OVERLAP, is_fusion=True, veg_ref_bgr=None)

            dets_fus = run_clean_sahi_inference(fusion_model, rgb_infer, ir_infer, device, SAHI_SLICE_SIZE, SAHI_OVERLAP, is_fusion=True, veg_ref_bgr=rgb_clean)
            dets_by_mode = {"rgb": dets_rgb, "ir": dets_ir, "fusion": dets_fus}

            for m in modes:
                det_counts[m] += len(dets_by_mode[m])

            # Her iki GT kaynağına göre metrik güncelle
            ch, cw = rgb_clean.shape[:2]
            for gk, seq_gt in gt_sources.items():
                if frame_idx < len(seq_gt):
                    raw_gts = seq_gt[frame_idx]
                    gt_counts[gk] += len(raw_gts)
                    for b in raw_gts:
                        c_name = CLASS_NAMES[min(int(b[4]), len(CLASS_NAMES) - 1)]
                        gt_class_counts[gk][c_name] += 1

                    eval_gts = filter_border_boxes(raw_gts, cw, ch, EVAL_BORDER_MARGIN)
                    for m in modes:
                        eval_dets = filter_border_boxes(dets_by_mode[m], cw, ch, EVAL_BORDER_MARGIN)
                        tp, fp, fn = evaluate_frame_detections(eval_dets, eval_gts, EVAL_IOU_THRES, class_agnostic=False)
                        stats[gk][m]["tp"] += tp; stats[gk][m]["fp"] += fp; stats[gk][m]["fn"] += fn
                        ltp, lfp, lfn = evaluate_frame_detections(eval_dets, eval_gts, EVAL_IOU_THRES, class_agnostic=True)
                        stats[gk][m]["ltp"] += ltp; stats[gk][m]["lfp"] += lfp; stats[gk][m]["lfn"] += lfn

            # 4 Ekranlı Video Yazımı
            if SAVE_VIDEOS and video_out_path is not None:
                if vis_gt_key is not None:
                    vis_gt_boxes = gt_sources[vis_gt_key][frame_idx] if frame_idx < len(gt_sources[vis_gt_key]) else []
                    vis_gt_total = gt_counts[vis_gt_key]
                    _, _, f1_rgb = calc_metrics(stats[vis_gt_key]["rgb"]["tp"], stats[vis_gt_key]["rgb"]["fp"], stats[vis_gt_key]["rgb"]["fn"])
                    _, _, f1_ir  = calc_metrics(stats[vis_gt_key]["ir"]["tp"],  stats[vis_gt_key]["ir"]["fp"],  stats[vis_gt_key]["ir"]["fn"])
                    _, _, f1_fus = calc_metrics(stats[vis_gt_key]["fusion"]["tp"], stats[vis_gt_key]["fusion"]["fp"], stats[vis_gt_key]["fusion"]["fn"])
                    gt_title = f"1. XML GT ({vis_gt_key.replace('labels_', '').upper()})"
                else:
                    vis_gt_boxes, vis_gt_total = [], 0
                    f1_rgb = f1_ir = f1_fus = 0.0
                    gt_title = "1. XML GT (YOK)"

                p_gt  = draw_gt_panel(rgb_clean, vis_gt_boxes, frame_idx, vis_gt_total, title=gt_title)
                p_rgb = draw_det_panel(rgb_clean, dets_rgb, "2. RGB TESPIT", det_counts["rgb"], f1_rgb)
                p_ir  = draw_det_panel(ir_clean,  dets_ir,  "3. IR TESPIT",  det_counts["ir"],  f1_ir)
                p_fus = draw_det_panel(rgb_clean, dets_fus, "4. FUZYON (RGB+IR)", det_counts["fusion"], f1_fus)

                quad = build_quad_frame(p_gt, p_rgb, p_ir, p_fus)
                if video_writer is None:
                    qh, qw = quad.shape[:2]
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    video_writer = cv2.VideoWriter(str(video_out_path), fourcc, out_fps, (qw, qh))
                video_writer.write(quad)

            frame_idx += 1
    finally:
        cap_rgb.release()
        cap_ir.release()
        if video_writer is not None:
            video_writer.release()

    all_results = {}
    for gk in gt_sources:
        all_results[gk] = {}
        for m in modes:
            s = stats[gk][m]
            p, r, f1 = calc_metrics(s["tp"], s["fp"], s["fn"])
            lp, lr, lf1 = calc_metrics(s["ltp"], s["lfp"], s["lfn"])
            all_results[gk][m] = {
                "gt_kaynagi": gk,
                "modalite": m.upper(),
                "kare": frame_idx,
                "tp": s["tp"], "fp": s["fp"], "fn": s["fn"],
                "precision": p, "recall": r, "f1": f1,
                "loc_precision": lp, "loc_recall": lr, "loc_f1": lf1,
                "toplam_tahmin_kutu": det_counts[m],
                "toplam_gt_kutu": gt_counts[gk],
            }

    return {
        "sekans": seq_dir.name,
        "kare": frame_idx,
        "results": all_results,
        "gt_sinif": gt_class_counts,
        "video_yolu": str(video_out_path) if (SAVE_VIDEOS and video_out_path is not None) else None,
    }


def main():
    if not TARGET_PATH.exists():
        raise FileNotFoundError(f"Hedef yol bulunamadı: {TARGET_PATH}")
    seq_dir = TARGET_PATH.parent if TARGET_PATH.is_file() else TARGET_PATH

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"Cihaz: {device} | Hedef Sekans: {seq_dir.name}")
    fusion_model = load_fusion_model(FUSION_WEIGHTS_PATH, device)
    rgb_model    = load_unimodal_model(RGB_WEIGHTS_PATH, device)
    ir_model     = load_unimodal_model(IR_WEIGHTS_PATH, device)

    rgb_mode_str = "Ayrı RGB Modeli" if rgb_model is not None else "Füzyon (IR=0 Maskeli)"
    ir_mode_str  = "Ayrı IR Modeli"  if ir_model  is not None else "Füzyon (RGB=0 Maskeli)"

    video_out_path = OUTPUT_DIR / f"{seq_dir.name}_4ekran.mp4" if SAVE_VIDEOS else None
    t_start = time.time()
    out = evaluate_quad_sequence(seq_dir, fusion_model, rgb_model, ir_model, device, video_out_path=video_out_path)
    elapsed = time.time() - t_start

    if out is None:
        print(f"ATLANDI (klasörde *_rgb.mp4 veya *_ir.mp4 bulunamadı): {seq_dir}")
        return

    csv_path = OUTPUT_DIR / f"{seq_dir.name}_karsilastirma_cift_gt.csv"
    txt_path = OUTPUT_DIR / f"{seq_dir.name}_karsilastirma_cift_gt.txt"

    fieldnames = [
        "gt_kaynagi", "modalite", "kare", "tp", "fp", "fn", "precision", "recall", "f1",
        "loc_precision", "loc_recall", "loc_f1", "toplam_tahmin_kutu", "toplam_gt_kutu"
    ]
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for gk, mod_dict in out["results"].items():
            for m in ["rgb", "ir", "fusion"]:
                r = mod_dict[m]
                writer.writerow({k: (f"{r[k]:.4f}" if isinstance(r[k], float) else r[k]) for k in fieldnames})

    lines = [
        "\n==================== 4 EKRANLI ÇİFT-GT KARŞILAŞTIRMA ÖZETİ ====================",
        f"Sekans Adı               : {out['sekans']} ({out['kare']} kare) | Süre: {elapsed:.1f} sn",
        f"Kenar Değerlendirme Payı : {EVAL_BORDER_MARGIN} px | IoU Eşiği: {EVAL_IOU_THRES}",
        f"RGB Kaynağı              : {rgb_mode_str}",
        f"IR Kaynağı               : {ir_mode_str}",
    ]

    for gk, mod_dict in out["results"].items():
        lines.extend([
            "===============================================================================",
            f"DEĞERLENDİRME REFERANSI  : {gk}",
            f"GT Kutu Sayısı (Sınıf)   : {out['gt_sinif'][gk]}",
            "-------------------------------------------------------------------------------",
            f"{'Modalite':<10} | {'TP':>5} {'FP':>5} {'FN':>5} | {'Prec':>7} {'Rec':>7} {'F1':>7} | {'Lok.F1':>7} | {'Kutu(T/GT)':>11}",
            "-------------------------------------------------------------------------------",
        ])
        for m in ["rgb", "ir", "fusion"]:
            r = mod_dict[m]
            lines.append(
                f"{r['modalite']:<10} | {r['tp']:>5} {r['fp']:>5} {r['fn']:>5} | "
                f"{r['precision']:>7.4f} {r['recall']:>7.4f} {r['f1']:>7.4f} | "
                f"{r['loc_f1']:>7.4f} | {r['toplam_tahmin_kutu']:>5}/{r['toplam_gt_kutu']:<5}"
            )

    lines.extend([
        "===============================================================================",
        f"CSV Raporu       : {csv_path}",
        f"TXT Özet         : {txt_path}",
        f"4 Ekranlı Video  : {out['video_yolu']}",
        "===============================================================================\n",
    ])
    summary_text = "\n".join(lines)
    print(summary_text)
    txt_path.write_text(summary_text, encoding="utf-8")


if __name__ == "__main__":
    main()