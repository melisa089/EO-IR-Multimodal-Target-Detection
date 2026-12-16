import argparse
import csv
import json
import math
import os
import re
import threading
import time
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from google import genai
from google.genai import types
from google.genai.errors import ClientError, ServerError
from PIL import Image, ImageDraw, ImageFont

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_OUT_DIR = BASE_DIR / "results" / "vtuav_tracking_llm"
DEFAULT_VIDEO = DEFAULT_OUT_DIR / "001_fusion_rgb_tracking.mp4"
DEFAULT_LOG_CSV = DEFAULT_OUT_DIR / "001_tracking_log.csv"
DEFAULT_SUMMARY_CSV = DEFAULT_OUT_DIR / "001_track_summary.csv"

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
MODEL_CANDIDATES = ["gemini-3.5-flash-lite"]

# Görüntü yukarısının pusula yönü (derece, kuzeyden saat yönünde).
# Kamera/drone yönü bilinmiyorsa 0 kalır: "görüntünün üstü = kuzey" varsayımı.
KAMERA_YONU_DERECE = 0.0

SEKTORLER = [
    "Kuzey",
    "Kuzeydoğu",
    "Doğu",
    "Güneydoğu",
    "Güney",
    "Güneybatı",
    "Batı",
    "Kuzeybatı",
]

STATE_HYSTERESIS_FRAMES = 5  # durum değişikliği bu kadar ardışık karede sürmeli
PARK_ESIK_PX = 15.0      # bu kadar az yer değiştirenler park sayılır
BELIRSIZ_ESIK_PX = 30.0  # bunun altındaki hareketlere yön atanmaz

# Tek noktadan sınıf eşleme tablosu
SINIF_ESLEME = {
    "car": "otomobil",
    "truck": "kamyon",
    "bus": "otobüs",
    "van": "minibüs",
    "motorcycle": "motosiklet",
    "bicycle": "bisiklet",
    "arac": "tanımlanamayan araç",
    "araç": "tanımlanamayan araç",
    "vehicle": "tanımlanamayan araç",
    "unknown": "tanımlanamayan araç",
    "": "tanımlanamayan araç",
}

_RATE_LOCK = threading.Lock()
_LAST_CALL_TS = 0.0

PANEL_WIDTH = 440
BG_COLOR = (16, 19, 24)
CARD_COLOR = (26, 31, 39)
BORDER_COLOR = (52, 62, 76)
TEXT_MAIN = (238, 242, 247)
TEXT_MUTED = (156, 168, 184)
ACCENT_CYAN = (70, 195, 235)
ACCENT_GREEN = (130, 225, 90)
ACCENT_ORANGE = (255, 165, 55)
ACCENT_RED = (255, 95, 85)


def cevir_sinif_adi(raw_cls: Optional[str]) -> str:
    key = (raw_cls or "").strip().lower()
    return SINIF_ESLEME.get(key, raw_cls.strip() if raw_cls and raw_cls.strip() else "tanımlanamayan araç")


def normalize_yon_etiketi(raw_dir: Optional[str]) -> str:
    val = (raw_dir or "").strip()
    if not val:
        return "Belirsiz"
    low = val.lower()
    if low in {"park halinde", "park"}:
        return "Park Halinde"
    if low in {"belirsiz", "sabit / belirlenemedi", "sabit", "unknown", "none", "nan"}:
        return "Belirsiz"
    canonical = {
        "kuzey": "Kuzey",
        "kuzeydoğu": "Kuzeydoğu",
        "kuzeydogu": "Kuzeydoğu",
        "doğu": "Doğu",
        "dogu": "Doğu",
        "güneydoğu": "Güneydoğu",
        "guneydogu": "Güneydoğu",
        "güney": "Güney",
        "guney": "Güney",
        "güneybatı": "Güneybatı",
        "guneybati": "Güneybatı",
        "batı": "Batı",
        "bati": "Batı",
        "kuzeybatı": "Kuzeybatı",
        "kuzeybati": "Kuzeybatı",
    }
    return canonical.get(low, val)


def kardinal_yon(dx: float, dy: float, kamera_yonu: float = KAMERA_YONU_DERECE) -> str:
    # Görüntüde y aşağı artar. Doğu = dx, Kuzey = -dy.
    pusula = math.degrees(math.atan2(dx, -dy)) % 360.0
    gercek = (pusula + kamera_yonu) % 360.0
    idx = int(((gercek + 22.5) % 360.0) // 45.0) % 8
    return SEKTORLER[idx]


def _median_xy(pts: list[tuple[float, float]]) -> tuple[float, float]:
    xs = sorted(p[0] for p in pts)
    ys = sorted(p[1] for p in pts)
    m = len(pts)
    if m % 2 == 1:
        return xs[m // 2], ys[m // 2]
    return (xs[m // 2 - 1] + xs[m // 2]) / 2.0, (ys[m // 2 - 1] + ys[m // 2]) / 2.0


def arac_yonu(track_rows_sorted: list[dict], kamera_yonu: float = KAMERA_YONU_DERECE) -> str:
    """Tek bir track_id'ye ait frame sıralı satırlardan genel yönü hesaplar."""
    pts = [
        (float(r["cx"]), float(r["cy"]))
        for r in track_rows_sorted
        if r.get("cx") is not None and r.get("cy") is not None
    ]
    if len(pts) < 2:
        return "Belirsiz"
    n = min(5, len(pts))
    bas_x, bas_y = _median_xy(pts[:n])
    son_x, son_y = _median_xy(pts[-n:])
    dx = son_x - bas_x
    dy = son_y - bas_y
    mesafe = math.hypot(dx, dy)
    if mesafe < PARK_ESIK_PX:
        return "Park Halinde"
    if mesafe < BELIRSIZ_ESIK_PX:
        return "Belirsiz"
    return kardinal_yon(dx, dy, kamera_yonu=kamera_yonu)


def _throttle(min_interval_sec: float):
    global _LAST_CALL_TS
    with _RATE_LOCK:
        now = time.perf_counter()
        wait = min_interval_sec - (now - _LAST_CALL_TS)
        if wait > 0:
            time.sleep(wait)
        _LAST_CALL_TS = time.perf_counter()


def _extract_retry_delay(err_text: str, default_sec: float = 35.0) -> float:
    m = re.search(r"retryDelay['\"]?:\s*['\"]?(\d+(?:\.\d+)?)s", err_text)
    if m:
        return float(m.group(1)) + 2.0
    m2 = re.search(r"retry in (\d+(?:\.\d+)?)s", err_text, re.IGNORECASE)
    if m2:
        return float(m2.group(1)) + 2.0
    return default_sec


def load_tr_font(size: int, font_path: Optional[Path] = None):
    candidates = []
    if font_path:
        candidates.append(str(font_path))
    candidates.extend([
        r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\calibri.ttf",
        r"C:\Windows\Fonts\segoeui.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
    ])
    for p in candidates:
        if p and Path(p).exists():
            try:
                return ImageFont.truetype(p, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def measure_text_px(draw: ImageDraw.ImageDraw, text: str, font) -> float:
    if hasattr(font, "getlength"):
        return float(font.getlength(text))
    bbox = draw.textbbox((0, 0), text, font=font)
    return float(bbox[2] - bbox[0])


def wrap_text_px(draw: ImageDraw.ImageDraw, text: str, font, max_width_px: float) -> list:
    words = (text or "").split()
    if not words:
        return []
    lines = []
    cur = words[0]
    for w in words[1:]:
        trial = f"{cur} {w}"
        if measure_text_px(draw, trial, font) <= max_width_px:
            cur = trial
        else:
            lines.append(cur)
            cur = w
    lines.append(cur)
    return lines


def _parse_float_opt(val):
    if val is None or str(val).strip() == "":
        return None
    try:
        return float(val)
    except ValueError:
        return None


def smooth_states(rows_sorted: list) -> None:
    """Bir track'in durum salınımını (HAREKET<->PARK) bastırır.
    Yeni durum, STATE_HYSTERESIS_FRAMES kadar ardışık karede görülmeden kabul edilmez."""
    if not rows_sorted:
        return
    current = rows_sorted[0]["state"]
    run_state = None
    run_len = 0
    for r in rows_sorted:
        raw = r["state"]
        if raw != current:
            if raw == run_state:
                run_len += 1
            else:
                run_state = raw
                run_len = 1
            if run_len >= STATE_HYSTERESIS_FRAMES:
                current = raw
                run_state = None
                run_len = 0
        else:
            run_state = None
            run_len = 0
        r["state"] = current


def load_tracking_log(
    log_csv_path: Path,
    kamera_yonu: float = KAMERA_YONU_DERECE,
    min_track_frames: int = 10,
    min_mean_conf: float = 0.30,
    exclude_low_conf: bool = True,
):
    raw_by_frame = defaultdict(list)
    rows_by_tid = defaultdict(list)
    max_frame = 0

    with open(log_csv_path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                frame_num = int(row["frame"])
                tid = int(row["track_id"])
            except (KeyError, ValueError):
                continue
            max_frame = max(max_frame, frame_num)

            cx = _parse_float_opt(row.get("cx") or row.get("x_center") or row.get("x"))
            cy = _parse_float_opt(row.get("cy") or row.get("y_center") or row.get("y"))
            if cx is None or cy is None:
                x1 = _parse_float_opt(row.get("x1") or row.get("xmin"))
                y1 = _parse_float_opt(row.get("y1") or row.get("ymin"))
                x2 = _parse_float_opt(row.get("x2") or row.get("xmax"))
                y2 = _parse_float_opt(row.get("y2") or row.get("ymax"))
                if x1 is not None and y1 is not None and x2 is not None and y2 is not None:
                    cx = (x1 + x2) / 2.0
                    cy = (y1 + y2) / 2.0

            rec = {
                "frame": frame_num,
                "track_id": tid,
                "class": cevir_sinif_adi(row.get("class")),
                "state": (row.get("state") or "HAREKET").strip(),
                "direction": normalize_yon_etiketi(row.get("direction")),
                "conf": float(row.get("conf") or 0.0),
                "cx": cx,
                "cy": cy,
            }
            raw_by_frame[frame_num].append(rec)
            rows_by_tid[tid].append(rec)

    for tid in rows_by_tid:
        rows_by_tid[tid].sort(key=lambda r: r["frame"])
        smooth_states(rows_by_tid[tid])
        # Sınıf: izin çoğunluk sınıfı tüm karelere uygulanır (kareden kareye salınımı önler)
        maj_cls = Counter(r["class"] for r in rows_by_tid[tid]).most_common(1)[0][0]
        for r in rows_by_tid[tid]:
            r["class"] = maj_cls

    low_conf_tids = []
    valid_tids = set()
    for tid, t_rows in sorted(rows_by_tid.items()):
        confs = [r["conf"] for r in t_rows]
        mean_c = (sum(confs) / len(confs)) if confs else 0.0
        is_low = (len(t_rows) < min_track_frames) or (mean_c < min_mean_conf)
        if is_low:
            low_conf_tids.append({
                "track_id": tid,
                "kare_sayisi": len(t_rows),
                "ort_guven": round(mean_c, 3),
            })
        if is_low and exclude_low_conf:
            continue
        valid_tids.add(tid)

    tid_direction_map = {}
    for tid in sorted(valid_tids):
        t_rows_sorted = sorted(rows_by_tid[tid], key=lambda r: r["frame"])
        if all(r["state"] == "PARK" for r in t_rows_sorted):
            tid_direction_map[tid] = "Park Halinde"
        else:
            tid_direction_map[tid] = arac_yonu(t_rows_sorted, kamera_yonu=kamera_yonu)

    by_frame = defaultdict(list)
    for f_num, f_rows in raw_by_frame.items():
        for r in f_rows:
            tid = r["track_id"]
            if tid not in valid_tids:
                continue
            r_copy = dict(r)
            if r_copy["state"] == "PARK":
                r_copy["direction"] = "Park Halinde"
            else:
                r_copy["direction"] = tid_direction_map.get(tid, "Belirsiz")
            by_frame[f_num].append(r_copy)

    return by_frame, max_frame, tid_direction_map, low_conf_tids


def load_optional_summary(summary_csv: Optional[Path]):
    summary_map = {}
    if summary_csv and summary_csv.exists():
        with open(summary_csv, "r", encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                try:
                    tid = int(row["track_id"])
                    summary_map[tid] = row
                except (KeyError, ValueError):
                    continue
    return summary_map


def _grid_zone_label(cx: float, cy: float, w: int, h: int) -> str:
    col = 0 if cx < w / 3.0 else (1 if cx < 2.0 * w / 3.0 else 2)
    row = 0 if cy < h / 3.0 else (1 if cy < 2.0 * h / 3.0 else 2)
    names = {
        (0, 0): "Kuzeybatı (Sol-Üst)",
        (1, 0): "Kuzey (Üst-Orta)",
        (2, 0): "Kuzeydoğu (Sağ-Üst)",
        (0, 1): "Batı (Sol-Orta)",
        (1, 1): "Merkez-Orta",
        (2, 1): "Doğu (Sağ-Orta)",
        (0, 2): "Güneybatı (Sol-Alt)",
        (1, 2): "Güney (Alt-Orta)",
        (2, 2): "Güneydoğu (Sağ-Alt)",
    }
    return names[(col, row)]


def get_source_fps(video_path: Path, default_fps: float = 30.0) -> float:
    """Kaynak videonun gerçek FPS'ini OpenCV'den okur. Geçersizse varsayılana döner."""
    cap = cv2.VideoCapture(str(video_path))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    cap.release()
    if not (1.0 <= fps <= 240.0):
        print(f"[UYARI] Geçersiz FPS okundu ({fps}), varsayılan {default_fps} kullanılıyor.")
        return default_fps
    return fps


def derive_video_telemetry(
    video_path: Path,
    by_frame: dict,
    total_frames: int,
    src_fps: float,
    w0: int,
    h0: int,
    seq_name: str,
    kamera_yonu: float = KAMERA_YONU_DERECE,
) -> dict:
    # Süre = kaynak video kare sayısı / kaynak video FPS'i
    sure_sn = round(total_frames / max(src_fps, 1e-6), 1)

    cap = cv2.VideoCapture(str(video_path))
    luma_samples = []
    sample_step = max(1, total_frames // 25)
    idx = 0
    if cap.isOpened():
        while True:
            ok, frm = cap.read()
            if not ok:
                break
            if idx % sample_step == 0:
                gray = cv2.cvtColor(frm, cv2.COLOR_BGR2GRAY)
                luma_samples.append(float(gray.mean()))
            idx += 1
        cap.release()

    mean_luma = (sum(luma_samples) / len(luma_samples)) if luma_samples else 128.0
    isik_durumu = "Gündüz / Aydınlık" if mean_luma >= 85.0 else "Düşük Işık / Gece"
    seq_low = (seq_name + " " + str(video_path)).lower()
    if "fusion" in seq_low or ("eo" in seq_low and "ir" in seq_low):
        sensor_durumu = f"{isik_durumu} (EO ve IR füzyon akışı, ort. parlaklık {mean_luma:.1f})"
    elif "ir" in seq_low or "thermal" in seq_low:
        sensor_durumu = f"{isik_durumu} (IR/Termal akış, ort. parlaklık {mean_luma:.1f})"
    else:
        sensor_durumu = f"{isik_durumu} (Optik/RGB akış, ort. parlaklık {mean_luma:.1f})"

    zirve_kare = 0
    zirve_adet = 0
    zone_counts = defaultdict(int)
    moving_zone_counts = defaultdict(int)

    for f_num, rows in by_frame.items():
        if len(rows) > zirve_adet:
            zirve_adet = len(rows)
            zirve_kare = f_num
        for r in rows:
            cx = r.get("cx")
            cy = r.get("cy")
            if cx is not None and cy is not None and w0 > 0 and h0 > 0:
                z = _grid_zone_label(cx, cy, w0, h0)
                zone_counts[z] += 1
                if r.get("state") == "HAREKET":
                    moving_zone_counts[z] += 1

    if moving_zone_counts:
        en_yogun_bolge = max(moving_zone_counts.items(), key=lambda kv: kv[1])[0]
    elif zone_counts:
        en_yogun_bolge = max(zone_counts.items(), key=lambda kv: kv[1])[0]
    else:
        en_yogun_bolge = "Belirlenemedi"

    return {
        "video_suresi_saniye": sure_sn,
        "kaynak_fps": round(float(src_fps), 3),
        "kamera_yonu_derece": kamera_yonu,
        "aydinlatma_ve_sensor_durumu": sensor_durumu,
        "hareketli_arac_en_yogun_bolge": en_yogun_bolge,
        "bolge_tespit_dagilimi": dict(zone_counts),
        "hareketli_bolge_dagilimi": dict(moving_zone_counts),
        "zirve_anlik_arac": {"kare": zirve_kare, "adet": zirve_adet},
    }


def compute_counts_from_memory(track_memory: dict) -> dict:
    bilinen = len(track_memory)
    hareket = sum(1 for m in track_memory.values() if m["state"] == "HAREKET" and not m.get("gozden_kayip", False))
    park = sum(1 for m in track_memory.values() if m["state"] == "PARK" and not m.get("gozden_kayip", False))
    kayip = sum(1 for m in track_memory.values() if m.get("gozden_kayip", False))
    return {
        "bilinen_arac": bilinen,
        "hareket": hareket,
        "park": park,
        "gozden_kayip": kayip,
    }


def _is_valid_compass_direction(direction: Optional[str]) -> bool:
    return bool(direction) and direction in set(SEKTORLER)


def extract_frame_events(frame_num, rows_in_frame, track_memory, lost_gap_frames):
    events = []
    seen_now = set()

    for r in rows_in_frame:
        tid = r["track_id"]
        cls_name = cevir_sinif_adi(r["class"])
        state = r["state"]
        direction = normalize_yon_etiketi(r["direction"])
        seen_now.add(tid)

        if tid not in track_memory:
            track_memory[tid] = {
                "class": cls_name,
                "state": state,
                "direction": direction,
                "last_seen": frame_num,
                "disappeared_reported": False,
                "gozden_kayip": False,
                "direction_reported": False,
            }
            events.append({
                "frame": frame_num,
                "track_id": tid,
                "class": cls_name,
                "state": state,
                "direction": direction,
                "type": "entered",
            })
            if state == "HAREKET" and _is_valid_compass_direction(direction):
                track_memory[tid]["direction_reported"] = True
                events.append({
                    "frame": frame_num,
                    "track_id": tid,
                    "class": cls_name,
                    "state": state,
                    "direction": direction,
                    "type": "moving",
                })
            continue

        mem = track_memory[tid]
        prev_last_seen = mem["last_seen"]
        was_lost = bool(mem.get("gozden_kayip", False))
        mem["last_seen"] = frame_num
        mem["disappeared_reported"] = False
        mem["gozden_kayip"] = False

        if cls_name and cls_name != "tanımlanamayan araç":
            mem["class"] = cls_name

        if was_lost:
            events.append({
                "frame": frame_num,
                "track_id": tid,
                "class": mem["class"],
                "state": state,
                "direction": direction,
                "type": "reappeared",
                "son_goruldu_kare": prev_last_seen,
                "yeniden_goruldu_kare": frame_num,
            })

        if state != mem["state"]:
            mem["state"] = state
            if state == "PARK":
                mem["direction"] = "Park Halinde"
                events.append({
                    "frame": frame_num,
                    "track_id": tid,
                    "class": mem["class"],
                    "state": state,
                    "direction": "Park Halinde",
                    "type": "parked",
                })
            else:
                yon_etkin = direction if _is_valid_compass_direction(direction) else mem.get("direction", "Belirsiz")
                mem["direction"] = yon_etkin
                if _is_valid_compass_direction(yon_etkin) and (not mem["direction_reported"]):
                    mem["direction_reported"] = True
                    events.append({
                        "frame": frame_num,
                        "track_id": tid,
                        "class": mem["class"],
                        "state": state,
                        "direction": yon_etkin,
                        "type": "moving",
                    })
        elif state == "HAREKET":
            if _is_valid_compass_direction(direction):
                mem["direction"] = direction
                if not mem["direction_reported"]:
                    mem["direction_reported"] = True
                    events.append({
                        "frame": frame_num,
                        "track_id": tid,
                        "class": mem["class"],
                        "state": state,
                        "direction": direction,
                        "type": "moving",
                    })

    for tid, mem in track_memory.items():
        if tid in seen_now:
            continue
        if (not mem["disappeared_reported"]) and (frame_num - mem["last_seen"] >= lost_gap_frames):
            son_goruldu = mem["last_seen"]
            mem["disappeared_reported"] = True
            mem["gozden_kayip"] = True
            events.append({
                "frame": frame_num,
                "track_id": tid,
                "class": mem["class"],
                "state": mem["state"],
                "direction": mem["direction"],
                "type": "disappeared",
                "son_goruldu_kare": son_goruldu,
                "kayip_onay_kare": frame_num,
            })

    return events


def format_event_line(ev):
    tid = ev["track_id"]
    cls_name = cevir_sinif_adi(ev["class"])
    etype = ev["type"]
    if etype == "disappeared":
        son_k = ev.get("son_goruldu_kare", ev["frame"])
        onay_k = ev.get("kayip_onay_kare", ev["frame"])
        return f"ID:{tid} {cls_name} gözden kayboldu (son görüldü: kare {son_k}, kayıp onaylandı: kare {onay_k})"
    if etype == "reappeared":
        son_k = ev.get("son_goruldu_kare", ev["frame"])
        return f"ID:{tid} {cls_name} yeniden göründü (son görüldü: kare {son_k}, yeniden: kare {ev['frame']})"
    if etype == "parked":
        return f"ID:{tid} {cls_name} park durumuna geçti"
    if etype == "moving":
        yon = normalize_yon_etiketi(ev.get("direction", ""))
        if _is_valid_compass_direction(yon):
            return f"ID:{tid} {cls_name} {yon} yönünde hareket halinde"
        return f"ID:{tid} {cls_name} hareket halinde"
    return f"ID:{tid} {cls_name} takibe alındı ({ev.get('state', 'HAREKET')})"


def call_gemini_text(
    client,
    system_instruction: str,
    payload_obj: dict,
    max_tokens: int,
    temperature: float,
    min_interval_sec: float,
    stats: dict,
):
    last_err = None
    for model_id in MODEL_CANDIDATES:
        for attempt in range(3):
            try:
                _throttle(min_interval_sec)
                t0 = time.perf_counter()
                resp = client.models.generate_content(
                    model=model_id,
                    contents=json.dumps(payload_obj, ensure_ascii=False),
                    config=types.GenerateContentConfig(
                        system_instruction=system_instruction,
                        temperature=temperature,
                        max_output_tokens=max_tokens,
                    ),
                )
                lat = round(time.perf_counter() - t0, 3)
                finish_reason = None
                if getattr(resp, "candidates", None) and len(resp.candidates) > 0:
                    finish_reason = str(getattr(resp.candidates[0], "finish_reason", None))

                txt = (getattr(resp, "text", None) or "").strip()
                if txt:
                    return txt, lat, model_id, finish_reason

                stats["empty_responses"] += 1
                print(
                    f"[UYARI] Boş LLM yanıtı | model={model_id} | deneme={attempt + 1} | "
                    f"finish_reason={finish_reason} | süre={lat}s"
                )
            except ClientError as exc:
                last_err = exc
                stats["api_errors"] += 1
                err_str = str(exc)
                print(f"[HATA] İstemci hatası | model={model_id} | deneme={attempt + 1} | {err_str}")
                if "400" in err_str or "INVALID_ARGUMENT" in err_str or "404" in err_str or "NOT_FOUND" in err_str:
                    break
                if "PerDay" in err_str or "per day" in err_str.lower():
                    print(f"[UYARI] {model_id} günlük kotası doldu, sıradaki modele geçiliyor.")
                    break
                if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str:
                    wait_sec = _extract_retry_delay(err_str, 35.0)
                    print(f"[UYARI] Dakikalık kota (429) | {wait_sec:.1f}s bekleniyor...")
                    time.sleep(wait_sec)
                else:
                    time.sleep(2.0 * (attempt + 1))
            except ServerError as exc:
                last_err = exc
                stats["api_errors"] += 1
                print(f"[UYARI] Sunucu hatası | model={model_id} | deneme={attempt + 1} | hata={exc}")
                time.sleep(2.0 * (attempt + 1))

    return None, None, "llm_basarisiz", str(last_err) if last_err else "EMPTY_RESPONSE"


def interpret_window_with_llm(client, seq_name, win_spec, telemetry, min_interval_sec, stats):
    start_frame = win_spec["start_frame"]
    end_frame = win_spec["end_frame"]
    events = win_spec["events"]
    known_snapshot = win_spec["known_snapshot"]
    sayimlar = win_spec["sayimlar"]

    if client is None:
        return "LLM yorumu üretilemedi: GEMINI_API_KEY tanımlı değil.", None, "llm_kapali", "NO_KEY"

    system_instruction = (
        "Sen bir hava gözetleme ve trafik analiz sisteminin canlı doğal dil yorumlama modülüsün. "
        "Verilen kare penceresindeki olayları ve bilinen araç durumlarını kendi ifadelerinle, doğal ve "
        "akıcı bir Türkçe operasyonel yorum haline getir. Türkçe yazım ve noktalama kurallarına uy. "
        "KURALLAR: "
        "1) Madde işareti, numara, başlık veya JSON anahtarı kullanma; 1 veya 2 kısa Türkçe cümle yaz. "
        "2) Kare numaralarını ve sayıları her zaman rakamla yaz (örneğin 228-262, kare 252, 3 araç). "
        "3) 'kumulatif_sayimlar' o ana kadarki toplam durumdur; bunları pencere içinde olmuş gibi yazma. "
        "Pencere içinde olan kayıp ve yeni takip sayılarını 'pencere_ozeti' alanından yaz; değiştirme ve yeni "
        "sayı üretme. Dolgu ifadeler kullanma ('izlenmektedir', 'operasyonel bütünlük' gibi). "
        "4) 'Sistemden çıkış' deme, 'gözden kayboldu' de ve kayıp olaylarında son görüldü ve kayıp "
        "onaylandı kare bilgilerini dikkate al; 'reappeared' için 'yeniden göründü', yeni 'entered' için "
        "'takibe alındı' de. "
        "5) Yönleri yalnızca şu isimlerle yaz: Kuzey, Kuzeydoğu, Doğu, Güneydoğu, Güney, Güneybatı, Batı, "
        "Kuzeybatı, Park Halinde."
    )

    pencere_gozden_kayan = sum(1 for ev in events if ev["type"] == "disappeared")
    pencere_yeni_takip = sum(1 for ev in events if ev["type"] in ("entered", "reappeared"))
    payload = {
        "sekans": seq_name,
        "kare_araligi": f"{start_frame}-{end_frame}",
        "sensor_durumu": telemetry.get("aydinlatma_ve_sensor_durumu", ""),
        "pencere_ozeti": {
            "bu_pencerede_gozden_kayan": pencere_gozden_kayan,
            "bu_pencerede_yeni_takip": pencere_yeni_takip,
        },
        "kumulatif_sayimlar": sayimlar,
        "pencere_sonu_bilinen_araclar": known_snapshot,
        "pencere_olaylari": [
            {
                "kare": ev["frame"],
                "track_id": ev["track_id"],
                "class": cevir_sinif_adi(ev["class"]),
                "olay_turu": ev["type"],
                "direction": normalize_yon_etiketi(ev.get("direction", "")),
                "state": ev.get("state", ""),
                "son_goruldu_kare": ev.get("son_goruldu_kare"),
                "kayip_onay_kare": ev.get("kayip_onay_kare"),
            }
            for ev in events
        ],
    }

    txt, lat, model_id, finish_reason = call_gemini_text(
        client=client,
        system_instruction=system_instruction,
        payload_obj=payload,
        max_tokens=900,
        temperature=0.3,
        min_interval_sec=min_interval_sec,
        stats=stats,
    )
    if txt:
        return txt.replace("\n", " "), lat, model_id, finish_reason
    return f"Kare {start_frame}-{end_frame} aralığı için LLM yorumu üretilemedi.", lat, model_id, finish_reason


def total_frames_ref(by_frame: dict) -> int:
    return max(by_frame.keys()) if by_frame else 0


def hareketli_iz_sayisi_ref(by_frame: dict, all_tids: set) -> int:
    tids = {r["track_id"] for rows in by_frame.values() for r in rows if r["state"] == "HAREKET"}
    return len(tids & all_tids)


def build_exact_final_metrics(
    by_frame: dict,
    summary_map: dict,
    telemetry: dict,
    window_reports: list,
    final_track_memory: dict,
    tid_direction_map: dict,
    low_conf_tids: list[dict],
    filtre_notu: str,
) -> dict:
    all_tids = set(final_track_memory.keys()) | set(tid_direction_map.keys())
    class_by_tid = {tid: cevir_sinif_adi(mem["class"]) for tid, mem in final_track_memory.items()}

    for frame_num in sorted(by_frame.keys()):
        for r in by_frame[frame_num]:
            tid = r["track_id"]
            all_tids.add(tid)
            cls_name = cevir_sinif_adi(r["class"])
            if cls_name and cls_name != "tanımlanamayan araç":
                class_by_tid[tid] = cls_name
            elif tid not in class_by_tid:
                class_by_tid[tid] = cls_name or "tanımlanamayan araç"

    sinif_dagilimi = defaultdict(int)
    for _, cname in class_by_tid.items():
        sinif_dagilimi[cname] += 1

    yon_dagilimi = defaultdict(int)
    for tid in all_tids:
        yon = normalize_yon_etiketi(tid_direction_map.get(tid, "Belirsiz"))
        if yon != "Belirsiz":
            yon_dagilimi[yon] += 1

    final_counts = compute_counts_from_memory(final_track_memory)

    # Hareket izi görülen track kümesi (tek geçişte, O(n))
    hareketli_tids = {
        r["track_id"]
        for rows in by_frame.values()
        for r in rows
        if r["state"] == "HAREKET"
    }
    hareketli_iz_sayisi = len(hareketli_tids & all_tids)

    sinif_str = ", ".join(f"{v} {k}" for k, v in sorted(sinif_dagilimi.items()))
    yon_str = ", ".join(f"{v} {k}" for k, v in sorted(yon_dagilimi.items()))
    zirve = telemetry.get("zirve_anlik_arac", {})
    kesin_cumleler = [
        f"Video süresi {telemetry.get('video_suresi_saniye', '')} saniyedir; {total_frames_ref(by_frame)} kare işlenmiştir.",
        f"Toplam {len(all_tids)} benzersiz araç tespit edilmiştir: {sinif_str}.",
        f"Video boyunca {hareketli_iz_sayisi_ref(by_frame, all_tids)} hareketli iz kaydedilmiştir.",
        f"Video boyunca görülen araçların yön dağılımı: {yon_str}.",
        f"En yoğun hareketli bölge {telemetry.get('hareketli_arac_en_yogun_bolge', '')} olarak belirlenmiştir.",
        f"Zirve anlık araç sayısı {zirve.get('adet', 0)} ile kare {zirve.get('kare', 0)}'de görülmüştür.",
        f"Video sonunda {final_counts['hareket']} araç hareket halinde, {final_counts['park']} araç park halinde ve {final_counts['gozden_kayip']} araç gözden kaybolmuş durumdadır.",
    ]

    return {
        "kesin_cumleler": kesin_cumleler,
        "video_suresi_saniye": telemetry.get("video_suresi_saniye", ""),
        "panel_video_suresi_saniye": telemetry.get("panel_video_suresi_saniye", ""),
        "kaynak_fps": telemetry.get("kaynak_fps", ""),
        "toplam_benzersiz_arac": len(all_tids),
        "video_sonu_hareket": final_counts["hareket"],
        "video_sonu_park": final_counts["park"],
        "video_sonu_gozden_kayip": final_counts["gozden_kayip"],
        "hareketli_iz_sayisi": hareketli_iz_sayisi,
        "sinif_dagilimi": dict(sinif_dagilimi),
        "yon_dagilimi": dict(yon_dagilimi),
        "arac_yonleri": {str(tid): normalize_yon_etiketi(yon) for tid, yon in sorted(tid_direction_map.items())},
        "dusuk_guven_iz": low_conf_tids,
        "dusuk_guven_karari": filtre_notu,
        "en_yogun_bolge": telemetry.get("hareketli_arac_en_yogun_bolge", ""),
        "bolge_tespit_dagilimi": telemetry.get("bolge_tespit_dagilimi", {}),
        "hareketli_bolge_dagilimi": telemetry.get("hareketli_bolge_dagilimi", {}),
        "zirve_anlik_arac": telemetry.get("zirve_anlik_arac", {}),
        "sensor_durumu": telemetry.get("aydinlatma_ve_sensor_durumu", ""),
        "ozet_kayit_sayisi": len(summary_map),
        "pencere_baglam_notlari": [
            {"kare_araligi": f"{wr['start_frame']}-{wr['end_frame']}", "not": wr["llm_interpretation"]}
            for wr in window_reports
        ],
    }


def interpret_final_video_with_llm(client, seq_name, total_processed_frames, exact_metrics, min_interval_sec, stats):
    if client is None:
        return "Genel video sonu LLM yorumu üretilemedi: GEMINI_API_KEY tanımlı değil.", None, "llm_kapali", "NO_KEY"

    system_instruction = (
        "Sen elektro-optik (EO) ve kızılötesi (IR) hava gözetleme videoları için senaryo bazlı "
        "operasyonel genel video sonu yorumu üreten bir uzmansın. Türkçe yazım ve noktalama kurallarına uy. "
        "KURALLAR: "
        "1) 'kesin_cumleler' alanındaki cümleler kesin olgulardır; bunları birebir kullan, sayıları, sınıf "
        "ve bölge adlarını değiştirme, yeni sayı veya bölge üretme. Video süresini yalnızca 'video_suresi_saniye' "
        "değerinden yaz. "
        "2) 'video_sonu_*' alanları videonun son anındaki durumdur; bunları 'operasyon boyunca' diye yazma. "
        "'hareketli_iz_sayisi' alanını video boyunca hareket izi görülen toplam iz sayısı olarak ifade et; "
        "'aynı anda hareket halinde' şeklinde sunma. "
        "3) 'yon_dagilimi', video boyunca görülen araçların yön dağılımıdır, anlık konum değildir; "
        "bu sayıları anlık konumda bulunan araç sayısı gibi yazma. "
        "4) Yönleri yalnızca şu isimlerle yaz: Kuzey, Kuzeydoğu, Doğu, Güneydoğu, Güney, Güneybatı, Batı, "
        "Kuzeybatı, Park Halinde. "
        "5) 'Sistemden çıkış' deme, 'gözden kayboldu' de. "
        "6) 'başarıyla incelenmiştir' gibi dolgu ifadeler kullanma; 2 akıcı Türkçe paragraf yaz; madde "
        "işareti, numara, kalın başlık veya JSON anahtarı kullanma; kare numaralarını ve sayıları rakamla yaz."
    )

    payload = {
        "sekans": seq_name,
        "islenen_kare_sayisi": total_processed_frames,
        "kesin_ozet": {
            k: v for k, v in exact_metrics.items() if k != "pencere_baglam_notlari"
        },
        "pencere_ara_baglami": exact_metrics.get("pencere_baglam_notlari", []),
    }

    txt, lat, model_id, finish_reason = call_gemini_text(
        client=client,
        system_instruction=system_instruction,
        payload_obj=payload,
        max_tokens=1400,
        temperature=0.2,
        min_interval_sec=min_interval_sec,
        stats=stats,
    )
    if txt:
        return txt, lat, model_id, finish_reason
    return "Genel video sonu LLM yorumu üretilemedi.", lat, model_id, finish_reason


def event_color(ev_type):
    if ev_type == "disappeared":
        return ACCENT_RED
    if ev_type == "reappeared":
        return ACCENT_CYAN
    if ev_type == "parked":
        return ACCENT_ORANGE
    if ev_type == "moving":
        return ACCENT_GREEN
    return ACCENT_CYAN


def precompute_windows(by_frame: dict, total_frames: int, window_frames: int, lost_gap: int):
    track_memory = {}
    pending_events = []
    window_specs = []
    window_start = 1

    for frame_num in range(1, total_frames + 1):
        rows_now = by_frame.get(frame_num, [])
        new_events = extract_frame_events(frame_num, rows_now, track_memory, lost_gap)
        pending_events.extend(new_events)

        has_high_priority = any(ev["type"] in ("disappeared", "reappeared", "parked") for ev in pending_events)
        window_reached = (frame_num - window_start + 1) >= window_frames
        is_last_frame = frame_num >= total_frames

        if pending_events and (window_reached or (has_high_priority and len(pending_events) >= 2) or is_last_frame):
            known_snapshot = [
                {
                    "track_id": tid,
                    "class": mem["class"],
                    "state": mem["state"],
                    "direction": mem["direction"],
                    "gozden_kayip": bool(mem.get("gozden_kayip", False)),
                }
                for tid, mem in sorted(track_memory.items())
            ]
            window_specs.append({
                "start_frame": window_start,
                "end_frame": frame_num,
                "active_count": len(rows_now),
                "events": [dict(ev, text=format_event_line(ev)) for ev in pending_events],
                "known_snapshot": known_snapshot,
                "sayimlar": compute_counts_from_memory(track_memory),
            })
            pending_events.clear()
            window_start = frame_num + 1
        elif window_reached:
            window_start = frame_num + 1

    if pending_events:
        known_snapshot = [
            {
                "track_id": tid,
                "class": mem["class"],
                "state": mem["state"],
                "direction": mem["direction"],
                "gozden_kayip": bool(mem.get("gozden_kayip", False)),
            }
            for tid, mem in sorted(track_memory.items())
        ]
        window_specs.append({
            "start_frame": window_start,
            "end_frame": total_frames,
            "active_count": len(by_frame.get(total_frames, [])),
            "events": [dict(ev, text=format_event_line(ev)) for ev in pending_events],
            "known_snapshot": known_snapshot,
            "sayimlar": compute_counts_from_memory(track_memory),
        })

    return window_specs, track_memory


def generate_all_window_reports(client, seq_name, window_specs, telemetry, workers, min_interval_sec, stats):
    if not window_specs:
        return []

    results_by_idx = [None] * len(window_specs)
    max_w = max(1, min(workers, len(window_specs)))

    def _job(idx, spec):
        text_out, lat_sec, used_model, finish_reason = interpret_window_with_llm(
            client=client,
            seq_name=seq_name,
            win_spec=spec,
            telemetry=telemetry,
            min_interval_sec=min_interval_sec,
            stats=stats,
        )
        return idx, {
            "start_frame": spec["start_frame"],
            "end_frame": spec["end_frame"],
            "active_count": spec["active_count"],
            "sayimlar": spec["sayimlar"],
            "events": spec["events"],
            "llm_interpretation": text_out,
            "model": used_model,
            "latency_sec": lat_sec,
            "finish_reason": finish_reason,
        }

    with ThreadPoolExecutor(max_workers=max_w) as pool:
        futs = [pool.submit(_job, i, spec) for i, spec in enumerate(window_specs)]
        for fut in as_completed(futs):
            idx, rec = fut.result()
            results_by_idx[idx] = rec

    return results_by_idx


def compose_side_panel_frame_pil(
    video_frame_bgr,
    frame_num,
    total_frames,
    active_count,
    recent_events,
    active_window_rec,
    scroll_offset,
    fonts,
):
    vh, vw = video_frame_bgr.shape[:2]
    canvas_bgr = cv2.copyMakeBorder(video_frame_bgr, 0, 0, 0, PANEL_WIDTH, cv2.BORDER_CONSTANT, value=BG_COLOR)

    pil_img = Image.fromarray(cv2.cvtColor(canvas_bgr, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_img)

    px0 = vw + 14
    pw = PANEL_WIDTH - 28

    f_title = fonts["title"]
    f_sub = fonts["sub"]
    f_card_hdr = fonts["card_hdr"]
    f_body = fonts["body"]
    f_ev_hdr = fonts["ev_hdr"]
    f_ev = fonts["ev"]

    draw.text((px0, 14), "CANLI LLM TRAFİK YORUMU", font=f_title, fill=ACCENT_CYAN)
    draw.text((px0, 38), f"Kare: {frame_num}/{total_frames} | Aktif: {active_count}", font=f_sub, fill=TEXT_MUTED)
    draw.line([(vw + 10, 60), (vw + PANEL_WIDTH - 10, 60)], fill=BORDER_COLOR, width=1)

    box_top = 70
    box_h = 186
    header_h = 28
    body_top = box_top + header_h + 6
    body_bottom = box_top + box_h - 8
    visible_h = max(24, body_bottom - body_top)
    line_step = 21

    if active_window_rec:
        w_range = f"{active_window_rec['start_frame']}-{active_window_rec['end_frame']}"
        w_model = active_window_rec.get("model", "")
        w_lat = active_window_rec.get("latency_sec")
        meta_str = f"Kare {w_range} | {w_model}" + (f" ({w_lat}s)" if w_lat is not None else "")
        narrative = active_window_rec.get("llm_interpretation", "")
    else:
        meta_str = "beklemede"
        narrative = "Pencere tamamlanması bekleniyor..."

    draw.rectangle([(px0 - 4, box_top), (px0 + pw + 4, box_top + box_h)], fill=CARD_COLOR, outline=BORDER_COLOR, width=1)
    draw.text((px0 + 6, box_top + 6), f"LLM Yorumu ({meta_str})", font=f_card_hdr, fill=ACCENT_GREEN)
    draw.line([(px0, box_top + header_h), (px0 + pw, box_top + header_h)], fill=BORDER_COLOR, width=1)

    wrapped = wrap_text_px(draw, narrative, f_body, pw - 12)
    total_text_h = len(wrapped) * line_step
    overflow = max(0.0, float(total_text_h - visible_h))
    active_scroll = min(float(scroll_offset), overflow)

    for idx, line in enumerate(wrapped):
        y_pos = int(round(body_top + idx * line_step - active_scroll))
        if y_pos < body_top or (y_pos + line_step - 3) > body_bottom:
            continue
        draw.text((px0 + 6, y_pos), line, font=f_body, fill=TEXT_MAIN)

    ev_header_y = box_top + box_h + 16
    draw.text((px0, ev_header_y), "Olay Akışı (Giriş / Yön / Park / Kayıp)", font=f_ev_hdr, fill=ACCENT_CYAN)

    y_ev = ev_header_y + 24
    max_y = vh - 14
    for ev in reversed(list(recent_events)):
        if y_ev + 20 > max_y:
            break
        col = event_color(ev["type"])
        tag = f"[k{ev['frame']}] {ev['text']}"
        for subline in wrap_text_px(draw, tag, f_ev, pw)[:2]:
            if y_ev + 18 > max_y:
                break
            draw.text((px0, y_ev), subline, font=f_ev, fill=col)
            y_ev += 18
        y_ev += 4

    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)


def pick_window_for_frame(frame_num: int, window_reports: list):
    chosen = None
    for wr in window_reports:
        if wr["end_frame"] <= frame_num:
            chosen = wr
        else:
            break
    return chosen


def run_panel_llm(args):
    args.out.mkdir(parents=True, exist_ok=True)
    seq_name = args.video.stem.replace("_fusion_rgb_tracking", "")
    kamera_yonu = float(args.kamera_yonu if args.kamera_yonu is not None else KAMERA_YONU_DERECE)
    exclude_low = not args.include_low_conf
    filtre_notu = (
        f"Ortalama güven < {args.min_mean_conf} veya kare sayısı < {args.min_track_frames} olan izler "
        + ("toplamdan çıkarıldı." if exclude_low else "toplama dahil edildi.")
    )

    by_frame, max_log_frame, tid_direction_map, low_conf_tids = load_tracking_log(
        args.log_csv,
        kamera_yonu=kamera_yonu,
        min_track_frames=args.min_track_frames,
        min_mean_conf=args.min_mean_conf,
        exclude_low_conf=exclude_low,
    )
    summary_map = load_optional_summary(args.summary_csv)

    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise FileNotFoundError(f"Video açılamadı: {args.video}")

    cap_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w0 = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h0 = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    # Kaynak FPS: kaynak videodan okunur. Panel çıktısı için ayrıca --speed uygulanır.
    fps = get_source_fps(args.video)

    if cap_frames > 0 and max_log_frame > 0 and abs(cap_frames - max_log_frame) > 1:
        print(
            f"[UYARI] Kare uyuşmazlığı tespit edildi! Video kare sayısı: {cap_frames}, "
            f"Log maksimum frame: {max_log_frame}. Olay kareleri kaymış olabilir."
        )
    elif cap_frames > 0 and max_log_frame > 0:
        print(f"[BİLGİ] Video karesi ({cap_frames}) ve log maksimum karesi ({max_log_frame}) uyumlu.")

    total_frames = cap_frames if cap_frames > 0 else max(max_log_frame, 1)

    telemetry = derive_video_telemetry(
        video_path=args.video,
        by_frame=by_frame,
        total_frames=total_frames,
        src_fps=fps,
        w0=w0,
        h0=h0,
        seq_name=seq_name,
        kamera_yonu=kamera_yonu,
    )

    # Panel videosunun süresi (oynatma hızına bağlı). --speed 1.0 ise kaynak süresiyle aynıdır.
    panel_fps = max(1.0, fps * args.speed)
    telemetry["kaynak_video_suresi_saniye"] = telemetry["video_suresi_saniye"]
    telemetry["panel_video_suresi_saniye"] = round(total_frames / panel_fps, 1)
    telemetry["panel_oynatma_fps"] = round(panel_fps, 3)

    window_specs, final_track_memory = precompute_windows(by_frame, total_frames, args.window_frames, args.lost_gap)
    client = genai.Client(api_key=GEMINI_API_KEY) if (GEMINI_API_KEY and not args.no_llm) else None
    llm_stats = {"empty_responses": 0, "api_errors": 0}

    window_reports = generate_all_window_reports(
        client=client,
        seq_name=seq_name,
        window_specs=window_specs,
        telemetry=telemetry,
        workers=args.workers,
        min_interval_sec=args.min_interval,
        stats=llm_stats,
    )

    out_video = args.out / f"{seq_name}_panel_llm.mp4"
    out_json = args.out / f"{seq_name}_canli_llm_rapor.json"
    out_txt = args.out / f"{seq_name}_canli_llm_rapor.txt"

    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise FileNotFoundError(f"Video açılamadı: {args.video}")

    writer = None
    if args.save_video:
        writer = cv2.VideoWriter(
            str(out_video),
            cv2.VideoWriter_fourcc(*"mp4v"),
            panel_fps,
            (w0 + PANEL_WIDTH, h0),
        )

    fonts = {
        "title": load_tr_font(17, args.font),
        "sub": load_tr_font(13, args.font),
        "card_hdr": load_tr_font(13, args.font),
        "body": load_tr_font(14, args.font),
        "ev_hdr": load_tr_font(14, args.font),
        "ev": load_tr_font(13, args.font),
    }

    events_by_frame = defaultdict(list)
    for wr in window_reports:
        for ev in wr["events"]:
            events_by_frame[ev["frame"]].append(ev)

    recent_events = deque(maxlen=14)
    prev_win_id = None
    scroll_offset = 0.0
    frame_idx = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_num = frame_idx + 1

            for ev in events_by_frame.get(frame_num, []):
                recent_events.append(ev)

            active_wr = pick_window_for_frame(frame_num, window_reports)
            win_id = (active_wr["start_frame"], active_wr["end_frame"]) if active_wr else None
            if win_id != prev_win_id:
                prev_win_id = win_id
                scroll_offset = 0.0
            elif active_wr:
                win_span = max(1, (active_wr["end_frame"] - active_wr["start_frame"] + 1))
                narrative_len = len(active_wr.get("llm_interpretation", ""))
                est_overflow = max(0.0, (narrative_len / 36.0 - 5.0) * 21.0)
                if est_overflow > 0.0:
                    rate = est_overflow / max(1.0, win_span * 0.80)
                    scroll_offset += max(0.25, rate * args.scroll_rate)

            composed = compose_side_panel_frame_pil(
                video_frame_bgr=frame,
                frame_num=frame_num,
                total_frames=total_frames,
                active_count=len(by_frame.get(frame_num, [])),
                recent_events=recent_events,
                active_window_rec=active_wr,
                scroll_offset=scroll_offset,
                fonts=fonts,
            )

            if writer is not None:
                writer.write(composed)

            if not args.no_show:
                cv2.imshow("Canli LLM Rapor Paneli", composed)
                if cv2.waitKey(1) & 0xFF == 27:
                    break

            frame_idx += 1
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if not args.no_show:
            cv2.destroyAllWindows()

    exact_metrics = build_exact_final_metrics(
        by_frame=by_frame,
        summary_map=summary_map,
        telemetry=telemetry,
        window_reports=window_reports,
        final_track_memory=final_track_memory,
        tid_direction_map=tid_direction_map,
        low_conf_tids=low_conf_tids,
        filtre_notu=filtre_notu,
    )
    final_text, final_lat, final_model, final_finish = interpret_final_video_with_llm(
        client=client,
        seq_name=seq_name,
        total_processed_frames=frame_idx,
        exact_metrics=exact_metrics,
        min_interval_sec=args.min_interval,
        stats=llm_stats,
    )

    yon_notu = "Yön bilgileri görüntü üstünün kuzey olduğu varsayımıyla hesaplanmıştır."
    final_text_with_note = f"{final_text}\n\n{yon_notu} ({filtre_notu})" if final_text else f"{yon_notu} ({filtre_notu})"

    print("\n--- GENEL VIDEO SONU LLM YORUMU ---")
    print(final_text_with_note)

    result_obj = {
        "sekans": seq_name,
        "kaynak_video": str(args.video),
        "kaynak_log_csv": str(args.log_csv),
        "video_kare_sayisi": cap_frames,
        "log_maksimum_kare": max_log_frame,
        "islenen_kare_sayisi": frame_idx,
        "llm_istatistikleri": {
            "bos_yanit_sayisi": llm_stats["empty_responses"],
            "api_hata_sayisi": llm_stats["api_errors"],
        },
        "kesin_ozet": {k: v for k, v in exact_metrics.items() if k != "pencere_baglam_notlari"},
        "pencere_raporlari": window_reports,
        "genel_video_sonu_yorumu": {
            "yorum": final_text_with_note,
            "model": final_model,
            "latency_sec": final_lat,
            "finish_reason": final_finish,
        },
    }

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(result_obj, f, ensure_ascii=False, indent=2)

    with open(out_txt, "w", encoding="utf-8") as f:
        f.write(f"=== {seq_name} Canlı LLM Olay Yorumları ===\n")
        f.write(f"Boş Yanıt: {llm_stats['empty_responses']} | API Hata: {llm_stats['api_errors']}\n\n")
        for wr in window_reports:
            f.write(
                f"[Kare {wr['start_frame']}-{wr['end_frame']} | {wr['model']} | "
                f"finish={wr.get('finish_reason')}]\n"
            )
            f.write(f"{wr['llm_interpretation']}\n")
            for ev in wr["events"]:
                f.write(f"  - k{ev['frame']}: {ev['text']}\n")
            f.write("\n")
        f.write("=== GENEL VIDEO SONU YORUMU ===\n")
        f.write(f"[{final_model} | finish={final_finish}]\n{final_text_with_note}\n")

    print(f"\nPanel Video Kaydedildi : {out_video}")
    print(f"Canlı JSON Kaydedildi : {out_json}")
    print(f"Canlı TXT Kaydedildi  : {out_txt}")


def parse_args():
    p = argparse.ArgumentParser(description="Video ve CSV ile sabit yapıda canlı ve genel video sonu LLM raporlayıcı")
    p.add_argument("--video", type=Path, default=DEFAULT_VIDEO)
    p.add_argument("--log_csv", type=Path, default=DEFAULT_LOG_CSV)
    p.add_argument("--summary_csv", type=Path, default=DEFAULT_SUMMARY_CSV)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--font", type=Path, default=None, help="Özel TTF font yolu (ör. arial.ttf)")
    p.add_argument("--window_frames", type=int, default=55)
    p.add_argument("--lost_gap", type=int, default=24)
    p.add_argument("--kamera_yonu", type=float, default=KAMERA_YONU_DERECE, help="Görüntü yukarısının pusula açısı (derece)")
    p.add_argument("--min_track_frames", type=int, default=10, help="Dahil edilecek minimum iz kare sayısı")
    p.add_argument("--min_mean_conf", type=float, default=0.30, help="Dahil edilecek minimum ortalama güven")
    p.add_argument("--include_low_conf", action="store_true", help="Düşük güvenli/kısa izleri toplamdan çıkarmadan dahil et")
    p.add_argument("--workers", type=int, default=1, help="Paralel pencere LLM işçi sayısı")
    p.add_argument("--min_interval", type=float, default=4.5, help="İstekler arası minimum bekleme süresi (sn)")
    p.add_argument("--speed", type=float, default=1.0,
                   help="Panel video oynatma hız çarpanı (1.0 = kaynak FPS; süre rapor ile eşleşir)")
    p.add_argument("--scroll_rate", type=float, default=1.0, help="Metin taşma kayma hız çarpanı")
    p.add_argument("--save_video", action="store_true", default=True)
    p.add_argument("--no_save_video", action="store_false", dest="save_video")
    p.add_argument("--no_show", action="store_true")
    p.add_argument("--no_llm", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    run_panel_llm(parse_args())