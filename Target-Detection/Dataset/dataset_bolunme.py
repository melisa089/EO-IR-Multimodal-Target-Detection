import os
import shutil
import random
import xml.etree.ElementTree as ET
from pathlib import Path

random.seed(42)

# ANA VERİ SETİ VE YENİ HEDEF KLASÖR
SRC_ROOT = r"C:\Users\Melisa Miray\Desktop\BitirmeProjesi\Dataset"
DST_ROOT = r"C:\Users\Melisa Miray\Desktop\BitirmeProjesi\Dataset_Final_Balanced"

# YAZIM HATASI DÜZELTME HARİTASI
CLASS_MAP = {
    "car": 0,
    "truck": 1,
    "truvk": 1,
    "bus": 2,
    "van": 3,
    "freight car": 4,
    "freight_car": 4,
    "feright_car": 4,
    "feright car": 4,
    "feright": 4,
    "*": None
}

def parse_label_file(lbl_path, img_w=840, img_h=712):
    ext = Path(lbl_path).suffix.lower()
    cleaned_lines = []
    cls_list = []

    if ext == ".xml":
        tree = ET.parse(lbl_path)
        root = tree.getroot()
        size = root.find("size")
        if size is not None:
            img_w = float(size.find("width").text)
            img_h = float(size.find("height").text)

        for obj in root.findall("object"):
            raw_name = obj.find("name").text.strip().lower()
            cls_id = CLASS_MAP.get(raw_name, None)
            if cls_id is None:
                continue

            bndbox = obj.find("bndbox")
            polygon = obj.find("polygon")
            if bndbox is not None:
                xmin, ymin = float(bndbox.find("xmin").text), float(bndbox.find("ymin").text)
                xmax, ymax = float(bndbox.find("xmax").text), float(bndbox.find("ymax").text)
            elif polygon is not None:
                xs = [float(polygon.find(f"x{i}").text) for i in range(1, 5)]
                ys = [float(polygon.find(f"y{i}").text) for i in range(1, 5)]
                xmin, xmax, ymin, ymax = min(xs), max(xs), min(ys), max(ys)
            else:
                continue

            xmin, ymin = max(0.0, xmin), max(0.0, ymin)
            xmax, ymax = min(img_w, xmax), min(img_h, ymax)
            bw, bh = xmax - xmin, ymax - ymin
            if bw <= 1 or bh <= 1:
                continue

            xc = (xmin + xmax) / 2.0 / img_w
            yc = (ymin + ymax) / 2.0 / img_h
            wn, hn = bw / img_w, bh / img_h

            cleaned_lines.append(f"{cls_id} {xc:.6f} {yc:.6f} {wn:.6f} {hn:.6f}")
            cls_list.append(cls_id)

    elif ext == ".txt":
        with open(lbl_path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if not parts:
                    continue
                token = parts[0].lower()
                cls_id = int(token) if token.isdigit() else CLASS_MAP.get(token, None)
                if cls_id not in {0, 1, 2, 3, 4}:
                    continue
                cleaned_lines.append(f"{cls_id} " + " ".join(parts[1:]))
                cls_list.append(cls_id)

    return cleaned_lines, cls_list


def build_balanced_from_main(split_name, car_multiplier=1.5, max_car_in_minority_img=6, keep_all=False):
    rgb_src = os.path.join(SRC_ROOT, split_name, f"{split_name}img")
    ir_src = os.path.join(SRC_ROOT, split_name, f"{split_name}imgr")
    lbl_src = os.path.join(SRC_ROOT, split_name, f"{split_name}labelr")

    rgb_dst = os.path.join(DST_ROOT, split_name, "images_rgb")
    ir_dst = os.path.join(DST_ROOT, split_name, "images_ir")
    lbl_dst = os.path.join(DST_ROOT, split_name, "labels")

    os.makedirs(rgb_dst, exist_ok=True)
    os.makedirs(ir_dst, exist_ok=True)
    os.makedirs(lbl_dst, exist_ok=True)

    # HIZLI İNDEKSLEME: Disk araması yapmamak için dosya isimlerini belleğe al
    rgb_index = {Path(f).stem: f for f in os.listdir(rgb_src)}
    ir_index = {Path(f).stem: f for f in os.listdir(ir_src)}

    records = []
    print(f"[{split_name.upper()}] Etiketler taranıyor ve temizleniyor...")

    for lbl_file in os.listdir(lbl_src):
        file_id = Path(lbl_file).stem
        # Hizalama kontrolü: Hem RGB hem IR klasöründe birebir aynı ID mevcut olmalı
        if file_id not in rgb_index or file_id not in ir_index:
            continue

        lbl_path = os.path.join(lbl_src, lbl_file)
        cleaned_lines, cls_list = parse_label_file(lbl_path)
        if not cleaned_lines:
            continue

        c0 = cls_list.count(0)  # car
        c1 = cls_list.count(1)  # truck
        c2 = cls_list.count(2)  # bus
        c3 = cls_list.count(3)  # van
        c4 = cls_list.count(4)  # freight car

        records.append({
            "id": file_id,
            "lines": cleaned_lines,
            "counts": (c0, c1, c2, c3, c4),
            "rare_sum": c3 + c4,          # van + freight car
            "mid_sum": c1 + c2            # truck + bus
        })

    # Öncelik sıralaması: İçinde van/freight car çok, car sayısı az olan kareler en başa
    records.sort(key=lambda r: (r["rare_sum"] * 15 + r["mid_sum"] * 4 - r["counts"][0] * 2), reverse=True)

    selected = []
    tot = [0, 0, 0, 0, 0]

    for r in records:
        c0, c1, c2, c3, c4 = r["counts"]
        if keep_all:
            selected.append(r)
            for i in range(5): tot[i] += r["counts"][i]
            continue

        # 1. Öncelik: İçinde van (3) veya freight car (4) olan kareler
        if r["rare_sum"] > 0:
            # Eğer otopark gibi aşırı car (örn: 25 car + 1 van) varsa ve car kotası zaten şiştiyse ele
            if c0 > max_car_in_minority_img and tot[0] > (tot[3] + tot[4]) * car_multiplier:
                continue
            selected.append(r)
            for i in range(5): tot[i] += r["counts"][i]

        # 2. Öncelik: İçinde truck (1) veya bus (2) olan kareler (car kotası izin verdiği sürece)
        elif r["mid_sum"] > 0:
            dynamic_car_limit = max(tot[1], tot[2], tot[3], tot[4]) * car_multiplier
            if tot[0] + c0 <= dynamic_car_limit and c0 <= 4:
                selected.append(r)
                for i in range(5): tot[i] += r["counts"][i]

        # 3. Öncelik: Sadece car içeren kareler (sadece diğer sınıfların gerisinde kaldıysa eklenir)
        else:
            dynamic_car_limit = max(tot[1], tot[2], tot[3], tot[4]) * car_multiplier
            if tot[0] + c0 <= dynamic_car_limit and c0 <= 3:
                selected.append(r)
                for i in range(5): tot[i] += r["counts"][i]

    # Seçilen hizalı çiftleri kopyala
    for idx, r in enumerate(selected, 1):
        fid = r["id"]
        shutil.copy2(os.path.join(rgb_src, rgb_index[fid]), os.path.join(rgb_dst, rgb_index[fid]))
        shutil.copy2(os.path.join(ir_src, ir_index[fid]), os.path.join(ir_dst, ir_index[fid]))
        with open(os.path.join(lbl_dst, f"{fid}.txt"), "w", encoding="utf-8") as out_f:
            out_f.write("\n".join(r["lines"]) + "\n")

        if idx % 1000 == 0:
            print(f"  -> {idx}/{len(selected)} çift kopyalandı...")

    names = ["car", "truck", "bus", "van", "freight car"]
    print(f"\n=== {split_name.upper()} TAMAMLANDI ({len(selected)} Hizalı Çift) ===")
    for cid, cname in enumerate(names):
        print(f"  {cid} ({cname:<11}): {tot[cid]} nesne")

# ÇALIŞTIR:
# Train: car sayısını diğer sınıfların max nesne sayısının 1.5 katıyla sınırlar
build_balanced_from_main("train", car_multiplier=1.5, max_car_in_minority_img=5)

# Val: 766 çift olduğu için tamamı temizlenip korunur (dilerseniz keep_all=False yapabilirsiniz)
build_balanced_from_main("val", keep_all=True)

# Test: Orantılı dengeli test seti
build_balanced_from_main("test", car_multiplier=1.5, max_car_in_minority_img=5)