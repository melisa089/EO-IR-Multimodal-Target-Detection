import os
import json
import time
import re
import numpy as np
from pathlib import Path
from google import genai
from google.genai import types
from google.genai.errors import ServerError, ClientError

# ==============================================================================
# 1. DOSYA YOLLARI VE AYARLAR
# ==============================================================================
BENCHMARK_JSON_PATH = Path(r"C:\Users\melis\Desktop\DilModeliyleRaporlama\Final_Analizler\LLM_Sahne_Raporlari\llm_20_scene_benchmark.json")
OUTPUT_DIR = Path(r"C:\Users\melis\Desktop\DilModeliyleRaporlama\Final_Analizler\Insan_Dili_Ozet_Raporlar")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
MODEL_CANDIDATES = ["gemini-3.5-flash-lite", "gemini-2.5-flash-lite", "gemini-3-flash-preview"]

CLASS_NAMES_TR = {
    "car": "otomobil",
    "truck": "kamyon",
    "bus": "otobüs",
    "van": "minibüs",
    "freight car": "yük aracı"
}


# ==============================================================================
# 2. İNSAN DİLİNDE AKICI METİN TABANLI ÖZET RAPOR ÜRETİCİ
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
                        temperature=0.2,
                        max_output_tokens=350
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


def generate_natural_language_summary(client, telemetry: dict):
    system_instruction = (
        "Sen elektro-optik hava gözetleme görüntülerinden elde edilen nesne tespit ve sınıflandırma "
        "sonuçlarını insan dilinde anlaşılır, akıcı metin tabanlı özet raporlara dönüştüren bir "
        "doğal dil üretim asistanısın. "
        "KESİNLİKLE madde işareti (*, -), numaralı liste (1., 2.), kalın başlık veya JSON anahtar adı kullanma. "
        "Çıktın, bir insan operatörün tek seferde okuyabileceği 1 veya 2 akıcı paragraftan oluşan "
        "doğal Türkçe düz metin (nesir) olmalıdır. "
        "Verilen tespit verisindeki toplam araç sayısını, tespit edilen araç sınıflarının adetlerini, "
        "aydınlatma koşulunu ve araçların görüntüdeki yoğunluk bölgesini cümlelerin içine doğal biçimde yerleştir. "
        "Veride bulunmayan hiçbir sayı, araç sınıfı veya olay uydurma."
    )

    prompt = (
        "Aşağıdaki hedef tespit ve sınıflandırma çıktısını insan dilinde akıcı, paragraf formatında "
        "bir özet rapora dönüştür:\n"
        f"{json.dumps(telemetry, ensure_ascii=False, indent=2)}"
    )

    report_text, latency_sec, used_model = call_gemini_with_retry(client, prompt, system_instruction)

    # Sayısal doğruluk, halüsinasyon ve düz metin (liste dışı) format kontrolü
    expected_total = telemetry["tespit_edilen_toplam_arac"]
    class_counts = telemetry["sinif_bazli_sayim"]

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
    is_pure_prose = not bool(re.search(r"^\s*([-*•]|\d+[.)]|#)", report_text, flags=re.MULTILINE))

    return {
        "goruntu_id": telemetry["goruntu_id"],
        "aydinlatma_kosulu": telemetry["aydinlatma_kosulu"],
        "used_model": used_model,
        "insan_dili_ozet_rapor": report_text,
        "latency_sec": latency_sec,
        "total_count_exact_match": total_matched,
        "class_count_accuracy_pct": round(class_accuracy, 1),
        "hallucination_detected": hallucinated_zero_class,
        "pure_prose_format": is_pure_prose
    }


# ==============================================================================
# 3. ANA ÇALIŞTIRMA DÖNGÜSÜ
# ==============================================================================
def main():
    if not BENCHMARK_JSON_PATH.exists():
        raise FileNotFoundError(f"Önceki tespit JSON dosyası bulunamadı: {BENCHMARK_JSON_PATH}")
    if not GEMINI_API_KEY:
        raise EnvironmentError("Terminalde GEMINI_API_KEY ortam değişkeni tanımlı değil.")

    with open(BENCHMARK_JSON_PATH, "r", encoding="utf-8") as f:
        records = json.load(f)

    client = genai.Client(api_key=GEMINI_API_KEY)
    summaries = []

    print(f"Toplam {len(records)} görüntü tespiti için insan dilinde metin tabanlı özet rapor üretiliyor...\n")

    for idx, rec in enumerate(records, start=1):
        telemetry = rec["telemetry"]
        res = generate_natural_language_summary(client, telemetry)
        res["ground_truth_count"] = rec.get("ground_truth_count")
        res["telemetry"] = telemetry
        summaries.append(res)

        print(f"[{idx:02d}/{len(records)}] {res['goruntu_id']} ({res['aydinlatma_kosulu']}) | Süre: {res['latency_sec']}s | Eşleşme: {res['total_count_exact_match']} | Düz Metin: {res['pure_prose_format']}")
        time.sleep(0.8)

    # Tüm raporları hem JSON hem de okunabilir TXT dosyası olarak kaydet
    out_json = OUTPUT_DIR / "insan_dili_ozet_raporlar.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summaries, f, ensure_ascii=False, indent=2)

    out_txt = OUTPUT_DIR / "ornek_insan_dili_raporlar.txt"
    with open(out_txt, "w", encoding="utf-8") as f:
        for s in summaries:
            f.write(f"=== Görüntü: {s['goruntu_id']} ({s['aydinlatma_kosulu']}) ===\n")
            f.write(f"Tespit Verisi: {s['telemetry']['sinif_bazli_sayim']} (Toplam: {s['telemetry']['tespit_edilen_toplam_arac']})\n")
            f.write(f"Özet Rapor:\n{s['insan_dili_ozet_rapor']}\n\n")

    avg_lat = np.mean([r["latency_sec"] for r in summaries])
    exact_rate = np.mean([100.0 if r["total_count_exact_match"] else 0.0 for r in summaries])
    cls_acc = np.mean([r["class_count_accuracy_pct"] for r in summaries])
    halluc_rate = np.mean([100.0 if r["hallucination_detected"] else 0.0 for r in summaries])
    prose_rate = np.mean([100.0 if r["pure_prose_format"] else 0.0 for r in summaries])

    print("\n================ İNSAN DİLİNDE ÖZET RAPORLAMA DOĞRULUK ÖZETİ ================")
    print(f"Değerlendirilen Görüntü Sayısı : {len(summaries)} (10 Gündüz + 10 Gece)")
    print(f"Toplam Hedef Sayım Doğruluğu   : %{exact_rate:.1f}")
    print(f"Sınıf Bazlı Sayım Doğruluğu   : %{cls_acc:.1f}")
    print(f"Halüsinasyon Oranı            : %{halluc_rate:.1f}")
    print(f"Akıcı Düz Metin Format Uyumu  : %{prose_rate:.1f}")
    print(f"Ortalama Üretim Süresi        : {avg_lat:.2f} sn")
    print(f"Okunabilir TXT Rapor Dosyası  : {out_txt}")


if __name__ == "__main__":
    main()