# 🛰️ Elektro-Optik (EO/IR) Görüntülerde Hedef Tespiti, Sınıflandırma ve Dil Modeliyle Raporlama
### *Electro-Optical (RGB/IR) Target Detection, Classification & LLM-Based Automated Tactical Reporting*

[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)](https://pytorch.org/)
[![Ultralytics](https://img.shields.io/badge/Ultralytics-YOLO-00FFFF.svg)](https://ultralytics.com/)
[![Transformers](https://img.shields.io/badge/Transformers-RT--DETR-ffcc4d.svg)](https://huggingface.co/)
[![GenAI](https://img.shields.io/badge/GenAI-LLM%20Reporting-4285F4.svg)](https://ai.google.dev/)

Bu çalışma; insansız hava aracı (İHA) platformlarından elde edilen eşzamanlı **Görünür Bant (RGB)** ve **Kızılötesi/Termal (IR)** elektro-optik görüntüler üzerinde **gerçek zamanlı hedef tespiti, araç sınıflandırması** ve tespit çıktılarının **Büyük Dil Modeli (LLM) aracılığıyla yapılandırılmış operasyonel/trafik durum raporlarına dönüştürülmesini** kapsayan uçtan uca bir derin öğrenme ve yapay zekâ sistemini sunmaktadır.

---

## 🎯 Sistem Mimarisi ve Uçtan Uca İş Akışı

```text
┌──────────────────────┐      ┌──────────────────────────────────────────┐      ┌────────────────────────────────────────┐
│  1. EO/IR Sensör     │      │  2. Çoklu-Modalite Hedef Tespiti &       │      │  3. Dil Modeli (LLM) Tabanlı           │
│     Veri Girişi      │ ───► │     Sınıflandırma (Two-Stream Fusion)    │ ───► │     Otomatik Raporlama Hattı           │
│                      │      │                                          │      │                                        │
│ • RGB Görüntü (3ch)  │      │ • Orta Seviye Füzyon (YOLO26s-Fusion)    │      │ • Sınıf Sayımı & Yoğunluk Analizi      │
│ • Termal IR (3ch)    │      │ • Çift Yönlü Cross-Attention (CNN / ViT) │      │ • Konumsal / Bağlamsal Durum Çıkarımı  │
│ • 640×640 Ön İşleme  │      │ • 5 Araç Sınıfı: car, truck, bus, van,   │      │ • Yapılandırılmış Operasyon Raporu     │
│                      │      │   freight car                            │      │                                        │
└──────────────────────┘      └──────────────────────────────────────────┘      └────────────────────────────────────────┘
```

### Temel Bileşenler
1. **Çoklu-Modalite (RGB + IR) Hedef Tespiti ve Sınıflandırma:**
   * Gündüz/gece ve zorlu çevresel koşullarda yüksek tespit başarımı sağlamak amacıyla tekil modalite (`YOLO26s-RGB`, `YOLO26s-IR`), CNN tabanlı orta seviye füzyon (`YOLOv8s-Fusion`, `YOLOv11s-Fusion`, `YOLOv12s-Fusion`, `YOLO26s-Fusion`), çift yönlü çapraz dikkat (`YOLO26s + Cross-Attention`) ve iki akışlı Vision Transformer (`Swin-Tiny + Cross-Attention + RT-DETR`) mimarileri **1.972 görüntülük bağımsız test kümesi** üzerinde birebir eşit deneysel koşullarda (`640×640`, `IoU = 0.55`) değerlendirilmiştir.
2. **Büyük Dil Modeli (LLM) ile Otomatik Sahne ve Operasyon Raporlama:**
   * Dedektör katmanından elde edilen sınır kutuları, sınıf etiketleri, güven skorları ve mekansal dağılım metrikleri yapılandırılmış JSON formatına dönüştürülerek Büyük Dil Modeli (`google-genai`) beslemesine aktarılır; sistem operatörler için anlaşılır trafik yoğunluğu analizleri ve taktik durum özetleri üretir.

---

## 💾 Veri Seti (`Dataset_Preprocessed_Fusion`)

Ön işlenmiş ve uzamsal olarak hizalanmış **7.061 görüntü çiftinden** oluşan füzyon veri setine (`Dataset_Preprocessed_Fusion`) aşağıdaki bağlantı üzerinden erişebilirsiniz:

* **Google Drive İndirme Bağlantısı:** https://drive.google.com/file/d/1AQB63x_YrITa-6gYcpk0obLYU-mF_7bA/view

---

## 📊 Bağımsız Test Kümesi Karşılaştırma Sonuçları (`640×640`)

| Model | Mimari / Füzyon Yaklaşımı | mAP@50 | mAP@50:95 | Kesinlik (P) | Duyarlılık (R) | F1-Skor | Gecikme (ms) | FPS | Parametre (M) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **YOLO26s-RGB** | Tekil Modalite (Görünür RGB) | 0.7257 | 0.4293 | 0.7568 | 0.6773 | 0.7149 | 5.15 | 194.2 | 9.95 |
| **YOLO26s-IR** | Tekil Modalite (Termal IR) | 0.8408 | 0.6100 | 0.8061 | 0.7955 | 0.8007 | 5.02 | 199.2 | 9.95 |
| **YOLOv8s-Fusion** | CNN Orta Seviye Füzyon | 0.8486 | 0.6213 | 0.7987 | 0.8081 | 0.8034 | 8.35 | 119.7 | 17.62 |
| **YOLOv11s-Fusion** | CNN Orta Seviye Füzyon | 0.8497 | 0.6216 | 0.8088 | 0.8064 | 0.8076 | 8.61 | 116.2 | 16.48 |
| **YOLOv12s-Fusion** | CNN Dikkat Tabanlı Füzyon | 0.8298 | 0.6082 | 0.7932 | 0.7991 | 0.7962 | 12.62 | 79.2 | 16.31 |
| **YOLO26s-Fusion** | **CNN Orta Seviye Füzyon** | **0.8605** | **0.6295** | **0.8127** | 0.8152 | **0.8139** | 8.71 | 114.9 | 17.03 |
| **YOLO26s + Cross-Attention** | CNN + Çift Yönlü Cross-Attn | 0.8524 | 0.6182 | 0.8031 | 0.8070 | 0.8050 | 12.72* | 78.6* | 19.34 |
| **Swin-Tiny + Cross-Attn + RT-DETR** | İki Akışlı ViT + Transformer | 0.7738 | 0.5756 | 0.7699 | **0.8476** | 0.8069 | 33.78* | 29.6* | 81.49 |


### Öne Çıkan Deneysel Bulgular
* **En Yüksek Genel Doğruluk (`YOLO26s-Fusion`):** Tekil RGB modeline kıyasla **+13.48 puan** `mAP@50` artışı (`0.7257` → `0.8605`) ve **114.9 FPS** hız ile gerçek zamanlı operasyonlar için en yüksek verimliliği sağlamıştır.
* **Çapraz Dikkat Kazancı (`YOLO26s + Cross-Attention`):** Çift yönlü özellik etkileşimi sayesinde `0.8524 mAP@50` skoruna ulaşarak YOLOv8s, YOLOv11s ve YOLOv12s füzyon modellerini geride bırakmıştır.
* **En Yüksek Nesne Yakalama Duyarlılığı (`Swin-Tiny + Cross-Attn + RT-DETR`):** Vision Transformer tabanlı iki akışlı mimari **0.8476 Recall** ile sahnedeki nesneleri kaçırmama konusunda en yüksek duyarlılığı göstermiştir.

---

## 📈 Görsel Performans Analizi (300 DPI)

### 1. Genel Başarım Metrikleri Karşılaştırması
<p align="center">
  <img src="Compare/grafikler/fig1_genel_metrik_karsilastirma.png" alt="Genel Başarım Karşılaştırması" width="90%">
</p>

### 2. Araç Sınıflarına Göre Tespit Başarımı (`mAP@50`)
<p align="center">
  <img src="Compare/grafikler/fig2_sinif_bazli_karsilastirma.png" alt="Sınıf Bazlı Başarım Karşılaştırması" width="90%">
</p>

### 3. Hız (FPS) – Doğruluk (`mAP@50`) – Model Karmaşıklığı Dengesi
<p align="center">
  <img src="Compare/grafikler/fig3_fps_map_pareto.png" alt="Hız Doğruluk Parametre Dengesi" width="85%">
</p>

### 4. Karşılaştırmalı Makro-Ortalama ROC Eğrileri
<p align="center">
  <img src="Compare/grafikler/fig4_roc_karsilastirmali_8model.png" alt="Makro Ortalama ROC Eğrileri" width="85%">
</p>

---

## 🗂️ Depo Dizin Yapısı

```text
EO-IR-Multimodal-Target-Detection/
├── assets/                          # 300 DPI akademik karşılaştırma grafikleri
├── configs/                         # Veri seti ve çoklu-modalite model yapılandırmaları
├── models/                          # Two-Stream CNN, Cross-Attention ve Swin-Tiny RT-DETR mimarileri
├── reporting/                       # Dil modeli (LLM) tabanlı otomatik sahne/trafik raporlama modülü
├── scripts/                         # Eğitim, bağımsız test değerlendirme ve grafik üretim betikleri
├── requirements.txt                 # Gerekli Python kütüphaneleri
└── README.md
```

---

## 🚀 Kurulum ve Çalıştırma

```bash
# Depoyu klonlayın
git clone [https://github.com/melisa089/EO-IR-Multimodal-Target-Detection.git](https://github.com/melisa089/EO-IR-Multimodal-Target-Detection.git)
cd EO-IR-Multimodal-Target-Detection

# Bağımlılıkları yükleyin
pip install -r requirements.txt
```

### Otomatik Raporlama Modülü İçin Ortam Değişkeni
```bash
export GEMINI_API_KEY="YOUR_API_KEY"
```

---

## 🎓 Akademik Bağlam
Bu depo, **Elektro-Optik Görüntülerde Hedef Tespiti, Sınıflandırma ve Dil Modeliyle Raporlama** başlıklı mühendislik bitirme tezi kapsamında geliştirilen modelleri, değerlendirme protokollerini ve deneysel sonuçları içermektedir.
