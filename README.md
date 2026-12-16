# 🛰️ Elektro-Optik (EO/IR) Görüntülerde Hedef Tespiti, Sınıflandırma ve Doğal Dil ile Raporlama

### *Electro-Optical (RGB/IR) Target Detection, Classification and Natural Language Reporting*

[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)](https://pytorch.org/)
[![Ultralytics](https://img.shields.io/badge/Ultralytics-YOLO-00FFFF.svg)](https://ultralytics.com/)
[![Transformers](https://img.shields.io/badge/Transformers-RT--DETR-ffcc4d.svg)](https://huggingface.co/)
[![GenAI](https://img.shields.io/badge/GenAI-LLM%20Reporting-4285F4.svg)](https://ai.google.dev/)

Bu çalışma; insansız hava aracı (İHA) platformlarından elde edilen eşzamanlı **Görünür Bant (RGB)** ve **Kızılötesi/Termal (IR)** elektro-optik görüntüler üzerinde **hedef tespiti, araç sınıflandırması** ve tespit/takip çıktılarının **Büyük Dil Modeli (LLM) aracılığıyla yapılandırılmış Türkçe durum raporlarına (SITREP) dönüştürülmesini** kapsayan uçtan uca bir karar destek sistemini sunmaktadır.

---

## 🎬 LLM Tabanlı Otomatik Raporlama ve Canlı Takip Paneli

Geliştirilen sistem, RGB+IR çoklu-modalite hedef tespiti ve takip çıktılarından elde edilen telemetriyi Gemini tabanlı Büyük Dil Modeli (LLM) aracılığıyla Türkçe durum raporlarına dönüştürmektedir.

Aşağıdaki ekran görüntüsü, gerçek zamanlı hedef takibi, araç durumlarının sınıflandırılması ve LLM tarafından oluşturulan doğal dil raporlarının bütünleşik arayüzünü göstermektedir.

<p align="center">
  <img src="LLM_Reapotring/Ekran görüntüsü 2026-12-16 204127.png" width="100%" alt="EO/IR LLM Tabanlı Canlı Takip ve Otomatik Raporlama Paneli">
</p>

**Panel Özellikleri:**
- Gerçek zamanlı araç tespiti ve çoklu nesne takibi.
- Araçların hareket ve park durumlarının belirlenmesi.
- Takip edilen hedeflerin kimlik (ID) bazlı izlenmesi.
- Gemini LLM ile otomatik Türkçe trafik durumu raporlama.
- Olay akışı, hedef kaybı ve yeni hedef takibinin raporlanması.
- Anlık ve toplam araç sayılarının görüntülenmesi.

## 🎯 Sistem Mimarisi ve Uçtan Uca İş Akışı

```text
┌──────────────────────┐      ┌──────────────────────────────────────────┐      ┌────────────────────────────────────────┐
│  1. EO/IR Sensör     │      │  2. Çoklu-Modalite Hedef Tespiti &       │      │  3. Dil Modeli (LLM) Tabanlı           │
│     Veri Girişi      │ ───► │     Sınıflandırma (Two-Stream Fusion)    │ ───► │     Otomatik Raporlama Hattı           │
│                      │      │                                          │      │                                        │
│ • RGB Görüntü (3ch)  │      │ • Orta Seviye Füzyon (YOLO26s-Fusion)    │      │ • JSON Telemetri & Olgu Sabitleme      │
│ • Termal IR (3ch)    │      │ • Çift Yönlü Cross-Attention (CNN / ViT) │      │ • Sınıf Sayımı, Bölge & Olay Özeti     │
│ • 640×512 / 640×640  │      │ • 5 Araç Sınıfı: car, truck, bus, van,   │      │ • Türkçe Durum Raporu (SITREP) Üretimi │
│                      │      │   freight car                            │      │                                        │
└──────────────────────┘      └──────────────────────────────────────────┘      └────────────────────────────────────────┘
```

### Temel Bileşenler

* **Çoklu-Modalite (RGB + IR) Hedef Tespiti ve Sınıflandırma**

  Gündüz/gece ve zorlu çevresel koşullarda tespit başarımını incelemek amacıyla tek modalite (`YOLO26s-RGB`, `YOLO26s-IR`), erken ve CNN orta seviye füzyon (`YOLO26s-EarlyFusion`, `YOLOv8s-Fusion`, `YOLO11s-Fusion`, `YOLO12s-Fusion`, `YOLO26s-Fusion (SE)` ve `No-SE` ablasyonu), çift yönlü çapraz dikkat (`YOLO26s + Cross-Attention`) ve hibrit dönüştürücü (`Swin-Tiny + Cross-Attention + RT-DETR`) mimarileri **1.972 görüntü çiftinden oluşan bağımsız test kümesi** üzerinde değerlendirilmiştir.

* **Büyük Dil Modeli (LLM) ile Otomatik Durum Raporlama**

  Algılama ve yardımcı takip katmanından elde edilen sınıf sayımları, bölge dağılımları ve pencere olayları yapılandırılmış JSON şemasına dönüştürülerek `gemini-3.5-flash-lite` ile Türkçe durum raporlarına çevrilir. Çıktıların biçimsel uyumu ve sayısal/kategorik tutarlılığı (SH, SEH, VHO, AO, BUO), kısıtsız üretimle karşılaştırılmıştır.

---

## 💾 Veri Seti (`Dataset_Preprocessed_Fusion`)

Ön işlenmiş ve uzamsal olarak hizalanmış **7.061 görüntü çiftinden** oluşan füzyon veri setine (`Dataset_Preprocessed_Fusion`) aşağıdaki bağlantı üzerinden erişebilirsiniz.

* **Google Drive İndirme Bağlantısı:** [Dataset_Preprocessed_Fusion](https://drive.google.com/file/d/1AQB63x_YrITa-6gYcpk0obLYU-mF_7bA/view)

---

## 📊 Bağımsız Test Kümesi Karşılaştırma Sonuçları (1.972 Görüntü Çifti)

| Model | Mimari / Füzyon Yaklaşımı | mAP@50 | mAP@50:95 | Kesinlik (P) | Duyarlılık (R) | F1-Skor | FPS (L4, FP16)* | Parametre (M) |
|:---|:---|---:|---:|---:|---:|---:|---:|---:|
| **YOLO26s-RGB** | Tekil Modalite (Görünür RGB) | 0.7257 | 0.4293 | 0.7568 | 0.6773 | 0.7149 | 49.7 | 10.01 |
| **YOLO26s-IR** | Tekil Modalite (Termal IR) | 0.8408 | 0.6100 | 0.8061 | 0.7955 | 0.8007 | 51.5 | 10.01 |
| **YOLOv8s-Fusion** | CNN Orta Seviye Füzyon (SE) | 0.8486 | 0.6213 | 0.7987 | 0.8081 | 0.8034 | 61.7 | 17.62 |
| **YOLO11s-Fusion** | CNN Orta Seviye Füzyon (SE) | 0.8497 | 0.6216 | 0.8088 | 0.8064 | 0.8076 | 45.0 | 16.48 |
| **YOLO12s-Fusion** | CNN Dikkat Tabanlı Füzyon | 0.8298 | 0.6082 | 0.7932 | 0.7991 | 0.7962 | 29.6 | 16.31 |
| **YOLO26s-Fusion (SE)** | **CNN Orta Seviye Füzyon (Önerilen)** | **0.8605** | **0.6295** | **0.8127** | 0.8152 | **0.8139** | 36.3 | 17.03 |
| **YOLO26s + Cross-Attention** | CNN + Çift Yönlü Cross-Attn | 0.8524 | 0.6182 | 0.8031 | 0.8070 | 0.8050 | 33.2 | 19.34 |
| **Swin-Tiny + Cross-Attn + RT-DETR** | İki Akışlı ViT + RT-DETR | 0.8327 | 0.6207 | 0.7911 | **0.8675** | **0.8275** | 31.1 | 81.49 |

**Not:** FPS değerleri NVIDIA L4 (24 GB) üzerinde Batch=1, FP16 saf ileri besleme hızıdır. Swin-Tiny + Cross-Attn + RT-DETR modeli `640×640` giriş ve özel değerlendirme betiğiyle sınanmıştır.

### Öne Çıkan Deneysel Bulgular

* **En Yüksek mAP (`YOLO26s-Fusion (SE)`):** Tekil `YOLO26s-RGB` modeline kıyasla **+0.1348 mAP@50** (**+0.2002 mAP@50:95**) ve en güçlü tekil model olan `YOLO26s-IR` modeline kıyasla **+0.0197 mAP@50** (**+0.0195 mAP@50:95**) artış sağlamıştır.

* **Yüksek Duyarlılık ve F1 (`Swin-Tiny + Cross-Attn + RT-DETR`):** **0.8675 duyarlılık** ve **0.8275 F1-Skor** ile hedef yakalama duyarlılığında öne çıkmıştır.

* **LLM Raporlama ve Olgu Sabitleme:** Yapılandırılmış JSON telemetrisi ve biçim/olgu sabitleme kuralları, biçimsel uyumsuzluğu belirgin biçimde azaltırken olgu sabitlemeli istemlerin sayısal doğruluk üzerindeki etkisini ayrıştırılmış deneylerle incelemiştir.

---

## 🗂️ Depo Dizin Yapısı

```text
EO-IR-Multimodal-Target-Detection/
├── assets/                          # Grafik ve görsel çıktılar
├── configs/                         # Veri seti ve çoklu-modalite model yapılandırmaları
├── LLM_Reapotring/                  # LLM raporlama modülü ve sekans çıktıları/videoları
├── models/                          # Two-Stream CNN, Cross-Attention ve Swin-Tiny RT-DETR mimarileri
├── scripts/                         # Eğitim, bağımsız test değerlendirme ve analiz betikleri
├── requirements.txt                 # Gerekli Python kütüphaneleri
└── README.md
```

---

## 🚀 Kurulum ve Çalıştırma

```bash
# Depoyu klonlayın
git clone https://github.com/melisa089/EO-IR-Multimodal-Target-Detection.git

# Proje dizinine geçin
cd EO-IR-Multimodal-Target-Detection

# Bağımlılıkları yükleyin
pip install -r requirements.txt
```

### Otomatik Raporlama Modülü İçin Ortam Değişkeni

LLM tabanlı raporlama modülünü kullanabilmek için Gemini API anahtarınızı tanımlayın.

```bash
export GEMINI_API_KEY="YOUR_API_KEY"
```

---

## 🎓 Akademik Bağlam

Bu depo, **Elektro-Optik Görüntülerde Hedef Tespiti, Sınıflandırma ve Doğal Dil ile Raporlama** başlıklı mühendislik bitirme tezi kapsamında geliştirilen kodları, deneysel yapılandırmaları ve sonuçları içermektedir.
