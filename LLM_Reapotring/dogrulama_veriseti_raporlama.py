import os
import json
import time
import re
import cv2
import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
from collections import defaultdict
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils.ops import scale_boxes

try:
    from ultralytics.utils.nms import non_max_suppression
except ImportError:
    from ultralytics.utils.ops import non_max_suppression

from google import genai
from google.genai import types
from google.genai.errors import ServerError, ClientError

# ==============================================================================
# 1. DOSYA YOLLARI VE AYARLAR
# ==============================================================================
WEIGHTS_PATH = Path(r"C:\Users\melis\Desktop\DilModeliyleRaporlama\best.pt")
TEST_DIR = Path(r"C:\Users\melis\Desktop\BitirmeModelEgitimleri\Dataset\Dataset_Preprocessed\test")
OUTPUT_DIR = Path(r"C:\Users\melis\Desktop\DilModeliyleRaporlama\Final_Analizler\LLM_Sahne_Raporlari")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
MODEL_CANDIDATES = ["gemini-3.5-flash-lite", "gemini-2.5-flash-lite", "gemini-3-flash-preview"]

SAMPLES_PER_CONDITION = 10  # 10 Gündüz + 10 Gece = 20 bağımsız test görüntüsü
CLASS_NAMES = ["car", "truck", "bus", "van", "freight car"]
CLASS_NAMES_TR = {
    "car": "otomobil",
    "truck": "kamyon",
    "bus": "otobüs",
    "van": "minibüs",
    "freight car": "yük aracı"
}


# ==============================================================================
# 2. TWO-STREAM YOLO26s MID-LEVEL FUSION MİMARİSİ
# ==============================================================================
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


# ==============================================================================
# 3. GÖRÜNTÜ ÖN İŞLEME VE ÇIKARIM YARDIMCILARI
# ==============================================================================
def letterbox_pair(im_rgb, im_ir, new_shape=(640, 640)):
    shape = im_rgb.shape[:2]
    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    new_unpad = (int(round(shape[1] * r)), int(round(shape[0] * r)))
    dw = (new_shape[1] - new_unpad[0]) / 2.0
    dh = (new_shape[0] - new_unpad[1]) / 2.0

    if shape[::-1] != new_unpad:
        im_rgb = cv2.resize(im_rgb, new_unpad, interpolation=cv2.INTER_LINEAR)
        im_ir = cv2.resize(im_ir, new_unpad, interpolation=cv2.INTER_LINEAR)

    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    im_rgb = cv2.copyMakeBorder(im_rgb, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    im_ir = cv2.copyMakeBorder(im_ir, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return im_rgb, im_ir


def extract_detections(preds, conf_thres=0.35, iou_thres=0.55):
    if isinstance(preds, (list, tuple)):
        preds = preds[0]
    if preds.ndim == 3 and preds.shape[-1] == 6:
        det = preds[0]
        return det[det[:, 4] >= conf_thres]
    return non_max_suppression(preds, conf_thres=conf_thres, iou_thres=iou_thres)[0]


def read_ground_truth_count(label_path: Path):
    if not label_path.exists():
        return 0
    lines = [ln.strip() for ln in label_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return len(lines)


# ==============================================================================
# 4. GEMINI API DURUMSAL ANALİZ RAPORLAYICI
# ==============================================================================
def call_gemini_with_retry(client, prompt: str, system_instruction: str):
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
                        temperature=0.1,
                        max_output_tokens=450
                    )
                )
                latency_sec = time.perf_counter() - t0
                return response.text.strip(), round(latency_sec, 3), model_id
            except ServerError as e:
                last_err = e
                time.sleep(2 * (attempt + 1))
            except ClientError as e:
                last_err = e
                if "404" in str(e):
                    break
                time.sleep(2)
    raise RuntimeError(f"Gemini API yanıt vermedi. Son hata: {last_err}")


def generate_and_verify_report(client, telemetry_json: dict):
    system_instruction = (
        "Sen bir İHA EO/IR (Elektro-Optik ve Kızılötesi) Hava Gözetleme Durumsal Analiz Operatörüsün. "
        "Sana tekil bir RGB+IR hava görüntüsünden elde edilen JSON telemetri verisi verilecektir. "
        "Bu verilere KESİNLİKLE sadık kalarak Türkçe bir Durumsal Analiz Raporu oluştur; "
        "JSON içinde geçmeyen hiçbir sayı, araç sınıfı veya olay uydurma. "
        "Rapor şu 4 kısa başlıktan oluşmalıdır: "
        "1) Ortam ve Sensör Durumu, 2) Araç Sayımı ve Sınıf Dağılımı, "
        "3) Trafik Yoğunluğu ve Mekânsal Dağılım, 4) Operatör Değerlendirmesi."
    )

    prompt = f"Aşağıdaki İHA EO/IR sahne telemetrisi için durumsal analiz raporunu oluştur:\n{json.dumps(telemetry_json, ensure_ascii=False, indent=2)}"
    report_text, latency_sec, used_model = call_gemini_with_retry(client, prompt, system_instruction)

    expected_total = telemetry_json["tespit_edilen_toplam_arac"]
    class_counts = telemetry_json["sinif_bazli_sayim"]

    numbers_in_text = [int(n) for n in re.findall(r"\b\d+\b", report_text)]
    total_matched = expected_total in numbers_in_text

    matched_classes = 0
    active_classes = 0
    hallucinated_zero_class = False

    for cls_en, cnt in class_counts.items():
        cls_tr = CLASS_NAMES_TR[cls_en]
        if cnt > 0:
            active_classes += 1
            if str(cnt) in report_text:
                matched_classes += 1
        else:
            pattern = rf"(\b[1-9]\d*\b)\s*(?:adet\s*)?{cls_tr}"
            if re.search(pattern, report_text, flags=re.IGNORECASE):
                hallucinated_zero_class = True

    class_accuracy = (matched_classes / active_classes * 100.0) if active_classes > 0 else 100.0
    return {
        "used_model": used_model,
        "report_text": report_text,
        "latency_sec": latency_sec,
        "total_count_exact_match": total_matched,
        "class_count_accuracy_pct": round(class_accuracy, 1),
        "hallucination_detected": hallucinated_zero_class
    }


# ==============================================================================
# 5. ANA ÇALIŞTIRMA DÖNGÜSÜ (GÜNDÜZ + GECE BAĞIMSIZ TEST GÖRÜNTÜLERİ)
# ==============================================================================
def main():
    if not WEIGHTS_PATH.exists():
        raise FileNotFoundError(f"Model ağırlığı bulunamadı: {WEIGHTS_PATH}")
    if not GEMINI_API_KEY:
        raise EnvironmentError("Terminalde GEMINI_API_KEY ortam değişkeni tanımlı değil.")

    rgb_dir = TEST_DIR / ("images" if (TEST_DIR / "images").exists() else "images_rgb")
    ir_dir = TEST_DIR / "images_ir"
    lbl_dir = TEST_DIR / "labels"

    day_samples, night_samples = [], []
    for p_rgb in sorted(rgb_dir.iterdir()):
        if p_rgb.suffix.lower() not in [".jpg", ".jpeg", ".png"]:
            continue
        im = cv2.imdecode(np.fromfile(str(p_rgb), dtype=np.uint8), cv2.IMREAD_COLOR)
        if im is None:
            continue
        lum = float(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).mean())
        if lum >= 75.0 and len(day_samples) < SAMPLES_PER_CONDITION:
            day_samples.append((p_rgb, lum))
        elif lum < 75.0 and len(night_samples) < SAMPLES_PER_CONDITION:
            night_samples.append((p_rgb, lum))
        if len(day_samples) >= SAMPLES_PER_CONDITION and len(night_samples) >= SAMPLES_PER_CONDITION:
            break

    selected = [("Gündüz", p, lum) for p, lum in day_samples] + [("Gece", p, lum) for p, lum in night_samples]
    print(f"Toplam {len(selected)} bağımsız test görüntüsü ({len(day_samples)} Gündüz + {len(night_samples)} Gece) değerlendiriliyor...")

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(str(WEIGHTS_PATH), map_location=device, weights_only=False)
    model = ckpt["model"].float().eval().to(device)
    if torch.cuda.is_available():
        model = model.half()

    client = genai.Client(api_key=GEMINI_API_KEY)
    results = []

    for cond_label, p_rgb, lum in selected:
        p_ir = ir_dir / p_rgb.name
        p_lbl = lbl_dir / f"{p_rgb.stem}.txt"

        im_rgb = cv2.imdecode(np.fromfile(str(p_rgb), dtype=np.uint8), cv2.IMREAD_COLOR)
        im_ir = cv2.imdecode(np.fromfile(str(p_ir), dtype=np.uint8), cv2.IMREAD_COLOR) if p_ir.exists() else im_rgb.copy()
        h0, w0 = im_rgb.shape[:2]

        lb_rgb, lb_ir = letterbox_pair(im_rgb, im_ir, (640, 640))
        inp = np.concatenate([lb_rgb[:, :, ::-1], lb_ir[:, :, ::-1]], axis=2).transpose(2, 0, 1)
        tensor_in = torch.from_numpy(np.ascontiguousarray(inp)).to(device)
        tensor_in = (tensor_in.half() if torch.cuda.is_available() else tensor_in.float()).unsqueeze(0) / 255.0

        t_det = time.perf_counter()
        with torch.no_grad():
            preds = model(tensor_in)
            det = extract_detections(preds, conf_thres=0.35, iou_thres=0.55)
        det_ms = round((time.perf_counter() - t_det) * 1000.0, 1)

        cls_counts = {c: 0 for c in CLASS_NAMES}
        grid_counts = defaultdict(int)

        if det is not None and len(det) > 0:
            det[:, :4] = scale_boxes((640, 640), det[:, :4], (h0, w0)).round()
            for row in det.cpu().numpy():
                x1, y1, x2, y2 = map(int, row[:4])
                cid = min(max(int(row[5]), 0), len(CLASS_NAMES) - 1)
                cls_name = CLASS_NAMES[cid]
                cls_counts[cls_name] += 1

                cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
                col_idx = min(int(cx / (w0 / 3.0)), 2)
                row_idx = min(int(cy / (h0 / 3.0)), 2)
                grid_counts[f"{['Kuzey', 'Merkez', 'Güney'][row_idx]}-{['Batı', 'Orta', 'Doğu'][col_idx]}"] += 1

        total_det = sum(cls_counts.values())
        gt_count = read_ground_truth_count(p_lbl)
        heavy = cls_counts["truck"] + cls_counts["bus"] + cls_counts["freight car"]
        heavy_ratio = round((heavy / total_det * 100.0), 1) if total_det > 0 else 0.0

        telemetry = {
            "goruntu_id": p_rgb.name,
            "aydinlatma_kosulu": cond_label,
            "ortalama_parlaklik": round(lum, 1),
            "aktif_sensor_modu": "EO + IR Dengeli Füzyon" if cond_label == "Gündüz" else "IR Termal Baskın + EO Destekli Füzyon",
            "algilama_suresi_ms": det_ms,
            "tespit_edilen_toplam_arac": total_det,
            "sinif_bazli_sayim": cls_counts,
            "agir_vasita_orani_yuzde": heavy_ratio,
            "trafik_yogunluk_seviyesi": "Düşük" if total_det <= 10 else ("Orta" if total_det <= 25 else "Yüksek"),
            "en_yogun_bolge": max(grid_counts.items(), key=lambda x: x[1])[0] if grid_counts else "Belirsiz"
        }

        eval_res = generate_and_verify_report(client, telemetry)
        eval_res["ground_truth_count"] = gt_count
        eval_res["telemetry"] = telemetry
        results.append(eval_res)

        print(f"[{len(results):02d}/{len(selected)}] {p_rgb.name} ({cond_label}) | Tespit: {total_det} (GT: {gt_count}) | LLM Süre: {eval_res['latency_sec']}s | Eşleşme: {eval_res['total_count_exact_match']} | Halüsinasyon: {eval_res['hallucination_detected']}")
        time.sleep(0.8)

    out_json = OUTPUT_DIR / "llm_20_scene_benchmark.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    avg_lat = np.mean([r["latency_sec"] for r in results])
    exact_rate = np.mean([100.0 if r["total_count_exact_match"] else 0.0 for r in results])
    cls_acc = np.mean([r["class_count_accuracy_pct"] for r in results])
    halluc_rate = np.mean([100.0 if r["hallucination_detected"] else 0.0 for r in results])

    print("\n================ 20 BAĞIMSIZ SAHNE LLM DOĞRULUK ÖZETİ ================")
    print(f"Değerlendirilen Sahne Sayısı : {len(results)} (10 Gündüz + 10 Gece)")
    print(f"Toplam Araç Sayım Doğruluğu  : %{exact_rate:.1f}")
    print(f"Sınıf Bazlı Sayım Doğruluğu  : %{cls_acc:.1f}")
    print(f"Halüsinasyon Oranı           : %{halluc_rate:.1f}")
    print(f"Ortalama LLM Yanıt Süresi    : {avg_lat:.2f} sn")
    print(f"Detaylı JSON ve Raporlar     : {out_json}")


if __name__ == "__main__":
    main()