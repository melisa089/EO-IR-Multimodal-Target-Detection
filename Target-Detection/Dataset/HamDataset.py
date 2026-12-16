import cv2
import numpy as np
from pathlib import Path

# 1. KLASÖR YOLLARI (Bilgisayarındaki yola göre kontrol et)
SRC_DIR = Path(r"C:\Users\melis\Desktop\BitirmeModelEgitimleri\Dataset\Dataset")
DST_DIR = Path(r"C:\Users\melis\Desktop\BitirmeModelEgitimleri\Ham_Dataset")

# Rapordaki Bölüm 3.1.2 ile birebir aynı kırpma parametreleri
X_MIN, Y_MIN = 100, 100
CROP_W, CROP_H = 640, 512
ORIG_W, ORIG_H = 840, 712

SPLITS = ["train", "val", "test"]

def crop_and_adjust_labels(lbl_in: Path, lbl_out: Path, img_w=ORIG_W, img_h=ORIG_H):
    valid_lines = []
    if not lbl_in.exists():
        return 0
    with open(lbl_in, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            cls_id = int(parts[0])
            xc, yc, wn, hn = map(float, parts[1:])

            # Normalize koordinatları piksel koordinatlarına çevir
            bw = wn * img_w
            bh = hn * img_h
            xmin = (xc * img_w) - (bw / 2.0)
            ymin = (yc * img_h) - (bh / 2.0)
            xmax = xmin + bw
            ymax = ymin + bh

            # Kırpma penceresine (100, 100 -> 740, 612) göre kaydır ve sınırla
            n_xmin = max(0.0, xmin - X_MIN)
            n_ymin = max(0.0, ymin - Y_MIN)
            n_xmax = min(float(CROP_W), xmax - X_MIN)
            n_ymax = min(float(CROP_H), ymax - Y_MIN)

            n_bw = n_xmax - n_xmin
            n_bh = n_ymax - n_ymin

            # Rapordaki kural: sınırda 2 pikselden küçük kalan hedefleri ele
            if n_bw < 2.0 or n_bh < 2.0:
                continue

            n_xc = (n_xmin + n_xmax) / 2.0 / CROP_W
            n_yc = (n_ymin + n_ymax) / 2.0 / CROP_H
            n_wn = n_bw / CROP_W
            n_hn = n_bh / CROP_H

            valid_lines.append(f"{cls_id} {n_xc:.6f} {n_yc:.6f} {n_wn:.6f} {n_hn:.6f}")

    with open(lbl_out, "w", encoding="utf-8") as f:
        if valid_lines:
            f.write("\n".join(valid_lines) + "\n")
    return len(valid_lines)

for split in SPLITS:
    rgb_src = SRC_DIR / split / "images_rgb"
    if not rgb_src.exists():
        rgb_src = SRC_DIR / split / "images"
    ir_src = SRC_DIR / split / "images_ir"
    lbl_src = SRC_DIR / split / "labels"

    # Mevcut eğitim kodunla uyumlu klasör isimleri (images ve images_ir)
    rgb_dst = DST_DIR / split / "images"
    ir_dst = DST_DIR / split / "images_ir"
    lbl_dst = DST_DIR / split / "labels"

    rgb_dst.mkdir(parents=True, exist_ok=True)
    ir_dst.mkdir(parents=True, exist_ok=True)
    lbl_dst.mkdir(parents=True, exist_ok=True)

    img_files = list(rgb_src.iterdir())
    print(f"[{split.upper()}] {len(img_files)} görüntü çifti ön işlemesiz (ham) kırpılıyor...")

    for idx, rgb_path in enumerate(img_files, 1):
        ir_path = ir_src / rgb_path.name
        if not ir_path.exists():
            continue

        # Türkçe karakterli Windows yolları için güvenli okuma
        im_rgb = cv2.imdecode(np.fromfile(str(rgb_path), dtype=np.uint8), cv2.IMREAD_COLOR)
        im_ir = cv2.imdecode(np.fromfile(str(ir_path), dtype=np.uint8), cv2.IMREAD_COLOR)
        if im_rgb is None or im_ir is None:
            continue

        # Sadece 640x512 merkez kırpma (CLAHE veya Unsharp YOK)
        crop_rgb = im_rgb[Y_MIN:Y_MIN + CROP_H, X_MIN:X_MIN + CROP_W]
        crop_ir = im_ir[Y_MIN:Y_MIN + CROP_H, X_MIN:X_MIN + CROP_W]

        # Kaydet
        cv2.imencode(".jpg", crop_rgb)[1].tofile(str(rgb_dst / f"{rgb_path.stem}.jpg"))
        cv2.imencode(".jpg", crop_ir)[1].tofile(str(ir_dst / f"{rgb_path.stem}.jpg"))

        # Etiketleri kırpma boyutuna uyarla
        crop_and_adjust_labels(lbl_src / f"{rgb_path.stem}.txt", lbl_dst / f"{rgb_path.stem}.txt", im_rgb.shape[1], im_rgb.shape[0])

        if idx % 1000 == 0:
            print(f"  -> {idx}/{len(img_files)} tamamlandı...")

print(f"\n[BAŞARILI] Ön işlemesiz (ham) veri seti hazırlandı: {DST_DIR}")