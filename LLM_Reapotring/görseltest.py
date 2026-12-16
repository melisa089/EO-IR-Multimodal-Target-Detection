import copy
import cv2
import torch
import torch.nn as nn
import torchvision
import numpy as np
import xml.etree.ElementTree as ET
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


# --- AYARLAR ---
WORK_DIR = Path(__file__).resolve().parent
DATASET_DIR = Path(r"C:\Users\melis\Desktop\BitirmeModelEgitimleri\Dataset\Dataset\test")

FUSION_WEIGHTS_PATH = Path(r"C:\Users\melis\Desktop\DilModeliyleRaporlama\best.pt")
if not FUSION_WEIGHTS_PATH.exists():
    FUSION_WEIGHTS_PATH = WORK_DIR / "results" / "mid_fusion_yolo26s" / "weights" / "best.pt"

RGB_WEIGHTS_PATH = Path(r"C:\Users\melis\Desktop\BitirmeModelEgitimleri\YOLOv26s_Baseline\results\baseline_rgb_yolo26s\weights\best.pt")
IR_WEIGHTS_PATH  = Path(r"C:\Users\melis\Desktop\BitirmeModelEgitimleri\YOLOv26s_Baseline\results\baseline_ir_yolo26s\weights\best.pt")

OUTPUT_DIR = WORK_DIR / "results" / "single_image_analysis"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET_IMAGE_NAME = "01666.jpg"       # Boş bırakılırsa klasördeki ilk görüntüyü alır; örn: "00001.jpg"
CONF_THRESHOLD = 0.22
AGNOSTIC_IOU_THRES = 0.45
NESTED_IOS_THRES = 0.65
MAX_BOX_AREA_RATIO = 0.22

CLASS_NAMES = ["car", "truck", "bus", "van", "freight car"]
XML_CLASS_MAP = {
    "car": 0, "truck": 1, "bus": 2, "van": 3,
    "freight car": 4, "feright car": 4, "freight_car": 4
}

COLORS = [
    (50, 220, 50),    # car - Yeşil
    (255, 190, 0),    # truck - Turkuaz/Mavi
    (220, 50, 220),   # bus - Mor
    (0, 230, 255),    # van - Sarı
    (40, 60, 255)     # freight car - Kırmızı
]


def load_fusion_model(weights_path: Path, device: str):
    if not weights_path.exists():
        raise FileNotFoundError(f"Füzyon ağırlık dosyası bulunamadı: {weights_path}")
    ckpt = torch.load(str(weights_path), map_location=device, weights_only=False)
    return ckpt["model"].float().to(device).eval()


def load_unimodal_model(weights_path: Path, device: str):
    if weights_path is None or not weights_path.exists():
        print(f"UYARI: Tek-kanallı ağırlık bulunamadı ({weights_path}). Kanal maskeleme kullanılacak.")
        return None
    return YOLO(str(weights_path)).model.float().to(device).eval()


def remove_white_border(rgb_img, ir_img, gt_boxes):
    h, w = rgb_img.shape[:2]
    if (w, h) == (840, 712):
        pad = 100
        rgb_crop = rgb_img[pad:h - pad, pad:w - pad].copy()
        ir_crop = ir_img[pad:h - pad, pad:w - pad].copy()
        new_w, new_h = w - 2 * pad, h - 2 * pad

        cropped_gt = []
        for (x1, y1, x2, y2, cls_id) in gt_boxes:
            nx1 = max(0, min(new_w, x1 - pad))
            ny1 = max(0, min(new_h, y1 - pad))
            nx2 = max(0, min(new_w, x2 - pad))
            ny2 = max(0, min(new_h, y2 - pad))
            if nx2 > nx1 + 2 and ny2 > ny1 + 2:
                cropped_gt.append((nx1, ny1, nx2, ny2, cls_id))
        return rgb_crop, ir_crop, cropped_gt, True
    return rgb_img, ir_img, gt_boxes, False


def create_rgb_ir_overlay(rgb_bgr: np.ndarray, ir_bgr: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    ir_3ch = cv2.cvtColor(ir_bgr, cv2.COLOR_GRAY2BGR) if ir_bgr.ndim == 2 else ir_bgr
    return cv2.addWeighted(rgb_bgr, alpha, ir_3ch, 1.0 - alpha, 0)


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


def load_gt_boxes(label_dir: Path, stem: str, img_w: int, img_h: int):
    boxes = []
    txt_path = label_dir / f"{stem}.txt"
    xml_path = label_dir / f"{stem}.xml"

    if txt_path.exists():
        with open(txt_path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                cls_id = int(parts[0])
                cx, cy, w, h = map(float, parts[1:5])
                boxes.append((
                    int((cx - w / 2) * img_w), int((cy - h / 2) * img_h),
                    int((cx + w / 2) * img_w), int((cy + h / 2) * img_h), cls_id
                ))
        return boxes

    if xml_path.exists():
        tree = ET.parse(str(xml_path))
        for obj in tree.getroot().findall("object"):
            name_tag = obj.find("name")
            if name_tag is None or name_tag.text is None:
                continue
            cls_name = name_tag.text.strip().lower()
            if cls_name not in XML_CLASS_MAP:
                continue
            cls_id = XML_CLASS_MAP[cls_name]
            bndbox = obj.find("bndbox")
            if bndbox is not None:
                boxes.append((
                    int(float(bndbox.find("xmin").text)), int(float(bndbox.find("ymin").text)),
                    int(float(bndbox.find("xmax").text)), int(float(bndbox.find("ymax").text)), cls_id
                ))
                continue
            polygon = obj.find("polygon")
            if polygon is not None:
                xs = [float(polygon.find(f"x{k}").text) for k in range(1, 5)]
                ys = [float(polygon.find(f"y{k}").text) for k in range(1, 5)]
                boxes.append((int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys)), cls_id))
    return boxes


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
            min_area = torch.minimum(areas[i], areas[k]) + 1e-6
            if (inter / min_area) > ios_thres:
                suppress = True
                break
        if not suppress:
            keep.append(i)

    return det_sorted[keep]


def filter_false_positives(det_tensor: torch.Tensor, img_w: int, img_h: int) -> torch.Tensor:
    if det_tensor is None or len(det_tensor) == 0:
        return det_tensor

    img_area = float(img_w * img_h)
    keep_mask = []
    for row in det_tensor:
        x1, y1, x2, y2, conf, cls_id = row[:6]
        bw = max(1.0, float(x2 - x1))
        bh = max(1.0, float(y2 - y1))
        area_ratio = (bw * bh) / img_area
        aspect_ratio = bw / bh

        if area_ratio > MAX_BOX_AREA_RATIO:
            keep_mask.append(False)
            continue

        if area_ratio > 0.10 and (0.80 <= aspect_ratio <= 1.25) and float(conf) < 0.50:
            keep_mask.append(False)
            continue

        if int(cls_id) in (0, 3) and area_ratio > 0.035:
            keep_mask.append(False)
            continue

        keep_mask.append(True)

    return det_tensor[torch.tensor(keep_mask, device=det_tensor.device, dtype=torch.bool)]


def draw_predictions(img_bgr, preds, title="", show_conf=True):
    canvas = img_bgr.copy()
    h, w = canvas.shape[:2]

    if title:
        header = np.full((34, w, 3), (20, 20, 20), dtype=np.uint8)
        cv2.putText(header, title, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2, cv2.LINE_AA)
        y_offset = 34
        canvas = np.vstack([header, canvas])
    else:
        y_offset = 0

    for (x1, y1, x2, y2, conf, cls_id) in preds:
        cls_id = int(cls_id)
        color = COLORS[cls_id % len(COLORS)]
        label = f"{CLASS_NAMES[cls_id]} {conf:.2f}" if show_conf else f"{CLASS_NAMES[cls_id]}"

        bx1, by1 = x1, y1 + y_offset
        bx2, by2 = x2, y2 + y_offset

        cv2.rectangle(canvas, (bx1, by1), (bx2, by2), color, 2)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 1)
        box_h = th + 5

        if y1 < box_h + 2:
            lbl_y1 = by1
            lbl_y2 = by1 + box_h
            txt_y = by1 + th + 2
        else:
            lbl_y1 = by1 - box_h
            lbl_y2 = by1
            txt_y = by1 - 3

        lbl_x2 = min(w, bx1 + tw + 4)
        cv2.rectangle(canvas, (bx1, lbl_y1), (lbl_x2, lbl_y2), color, -1)
        cv2.putText(canvas, label, (bx1 + 2, txt_y), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (0, 0, 0), 1, cv2.LINE_AA)

    return canvas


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


def run_clean_sahi_inference(model, img_a, img_b, device, slice_size=320, overlap=0.30, is_fusion=True):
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

            patch_b = img_b[y1:y2, x1:x2] if (is_fusion and img_b is not None) else None
            det = _forward_patch(model, img_a[y1:y2, x1:x2], patch_b, device, img_size=640, is_fusion=is_fusion)
            if len(det) > 0:
                small_cls_mask = (det[:, 5] == 0) | (det[:, 5] == 3)
                det = det[small_cls_mask]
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
    return results


def evaluate_single_image(preds, gts, iou_thres=0.50, class_agnostic=False):
    if not gts and not preds:
        return 0, 0, 0, 1.0
    if not gts:
        return 0, len(preds), 0, 0.0
    if not preds:
        return 0, 0, len(gts), 0.0

    matched_gt = set()
    tp = 0
    for (px1, py1, px2, py2, pconf, pcls) in sorted(preds, key=lambda x: -x[4]):
        best_iou, best_gi = 0.0, -1
        p_area = max(0, px2 - px1) * max(0, py2 - py1)
        for gi, (gx1, gy1, gx2, gy2, gcls) in enumerate(gts):
            if gi in matched_gt:
                continue
            if not class_agnostic and gcls != pcls:
                continue
            ix1, iy1 = max(px1, gx1), max(py1, gy1)
            ix2, iy2 = min(px2, gx2), min(py2, gy2)
            inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
            g_area = max(0, gx2 - gx1) * max(0, gy2 - gy1)
            iou = inter / (p_area + g_area - inter + 1e-6)
            if iou >= iou_thres and iou > best_iou:
                best_iou, best_gi = iou, gi
        if best_gi != -1:
            matched_gt.add(best_gi)
            tp += 1

    fp = len(preds) - tp
    fn = len(gts) - tp
    f1 = (2 * tp) / (2 * tp + fp + fn + 1e-6)
    return tp, fp, fn, f1


def main():
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    fusion_model = load_fusion_model(FUSION_WEIGHTS_PATH, device)
    rgb_model = load_unimodal_model(RGB_WEIGHTS_PATH, device)
    ir_model = load_unimodal_model(IR_WEIGHTS_PATH, device)

    # Klasör yapısı: images_rgb, images_ir, labels
    test_rgb_dir = DATASET_DIR / "images_rgb"
    test_ir_dir  = DATASET_DIR / "images_ir"
    test_lbl_dir = DATASET_DIR / "labels"

    rgb_files = sorted([p for p in test_rgb_dir.glob("*.*") if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp")])
    if not rgb_files:
        raise FileNotFoundError(f"{test_rgb_dir} klasöründe hiç görüntü bulunamadı!")

    rgb_path = (test_rgb_dir / TARGET_IMAGE_NAME) if TARGET_IMAGE_NAME else rgb_files[0]
    ir_path = test_ir_dir / rgb_path.name

    rgb_img = cv2.imread(str(rgb_path))
    ir_img = cv2.imread(str(ir_path))
    if ir_img is None:
        ir_img = rgb_img.copy()
    elif ir_img.shape[:2] != rgb_img.shape[:2]:
        ir_img = cv2.resize(ir_img, (rgb_img.shape[1], rgb_img.shape[0]))

    h, w = rgb_img.shape[:2]
    gt_boxes = load_gt_boxes(test_lbl_dir, rgb_path.stem, w, h)

    rgb_clean, ir_clean, gt_clean, _ = remove_white_border(rgb_img, ir_img, gt_boxes)
    ch, cw = rgb_clean.shape[:2]
    fused_vis_clean = create_rgb_ir_overlay(rgb_clean, ir_clean, alpha=0.5)
    zero_img = np.zeros_like(rgb_clean)

    if rgb_model is not None:
        preds_rgb = run_clean_sahi_inference(rgb_model, rgb_clean, None, device, slice_size=320, overlap=0.30, is_fusion=False)
    else:
        preds_rgb = run_clean_sahi_inference(fusion_model, rgb_clean, zero_img, device, slice_size=320, overlap=0.30, is_fusion=True)

    if ir_model is not None:
        preds_ir = run_clean_sahi_inference(ir_model, ir_clean, None, device, slice_size=320, overlap=0.30, is_fusion=False)
    else:
        preds_ir = run_clean_sahi_inference(fusion_model, zero_img, ir_clean, device, slice_size=320, overlap=0.30, is_fusion=True)

    preds_fusion = run_clean_sahi_inference(fusion_model, rgb_clean, ir_clean, device, slice_size=320, overlap=0.30, is_fusion=True)

    tp_rgb, fp_rgb, fn_rgb, f1_rgb = evaluate_single_image(preds_rgb, gt_clean, class_agnostic=False)
    tp_ir,  fp_ir,  fn_ir,  f1_ir  = evaluate_single_image(preds_ir, gt_clean, class_agnostic=False)
    tp_fus, fp_fus, fn_fus, f1_fus = evaluate_single_image(preds_fusion, gt_clean, class_agnostic=False)

    _, _, _, lf1_rgb = evaluate_single_image(preds_rgb, gt_clean, class_agnostic=True)
    _, _, _, lf1_ir  = evaluate_single_image(preds_ir, gt_clean, class_agnostic=True)
    _, _, _, lf1_fus = evaluate_single_image(preds_fusion, gt_clean, class_agnostic=True)

    print(f"\nAnaliz Edilen Görüntü : {rgb_path.name} ({cw}x{ch}) | Etiket Klasörü: {test_lbl_dir}")
    print(f"GT Nesne Sayısı       : {len(gt_clean)}")
    print(f"RGB Modeli            : {len(preds_rgb)} tespit | TP:{tp_rgb} FP:{fp_rgb} FN:{fn_rgb} | F1:{f1_rgb:.3f} | Lok.F1:{lf1_rgb:.3f}")
    print(f"IR Modeli             : {len(preds_ir)} tespit | TP:{tp_ir} FP:{fp_ir} FN:{fn_ir} | F1:{f1_ir:.3f} | Lok.F1:{lf1_ir:.3f}")
    print(f"Mid-Fusion (RGB+IR)   : {len(preds_fusion)} tespit | TP:{tp_fus} FP:{fp_fus} FN:{fn_fus} | F1:{f1_fus:.3f} | Lok.F1:{lf1_fus:.3f}")

    gt_formatted = [(x1, y1, x2, y2, 1.0, cls_id) for (x1, y1, x2, y2, cls_id) in gt_clean]
    vis_gt    = draw_predictions(rgb_clean, gt_formatted, "1. Gercek Etiket (Ground Truth)", show_conf=False)
    vis_rgb   = draw_predictions(rgb_clean, preds_rgb, f"2. RGB Modeli (F1: {f1_rgb:.2f})", show_conf=True)
    vis_ir    = draw_predictions(ir_clean, preds_ir, f"3. IR Modeli (F1: {f1_ir:.2f})", show_conf=True)
    vis_fused = draw_predictions(fused_vis_clean, preds_fusion, f"4. Mid-Fusion RGB+IR (F1: {f1_fus:.2f})", show_conf=True)

    top_row = np.hstack([vis_gt, vis_rgb])
    bot_row = np.hstack([vis_ir, vis_fused])
    grid = np.vstack([top_row, bot_row])

    out_file = OUTPUT_DIR / f"karsilastirma_4panel_{rgb_path.stem}.jpg"
    cv2.imwrite(str(out_file), grid)
    print(f"\n4'lü karşılaştırma görseli kaydedildi: {out_file}")


if __name__ == "__main__":
    main()