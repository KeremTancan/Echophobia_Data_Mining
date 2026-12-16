# Echophobia Data Mining: Oyuncu Telemetrisinden İnsansı Bot Eğitimi

Çok oyunculu asimetrik korku oyunu **Echophobia** (1 Avcı vs. 3 Kaçan) için gerçek oyuncu verilerinden insansı kararlar üreten bot modelleri geliştirdiğim Veri Madenciliği dersi dönem projesi.

Projenin amacı, klasik sabit kurallarla (`if-else`) çalışan botlar yerine, oyunun yayınlanan demosundan 10 Hz frekansla toplanan gerçek oyuncu telemetrisini işleyip **Runner (Kaçan)** ve **Hunter (Avcı)** rolleri için ayrı makine öğrenmesi modelleri eğitmek ve bunları doğrudan **Unity 6** içine entegre etmektir.

---

## Veri Seti ve Ön İşleme

Veriler oyun içindeki `TelemetryRecorder.cs` üzerinden anonim JSON seans dosyaları olarak toplanmıştır:

- **Ham veri:** 154 gerçek maç (111 Runner, 43 Hunter) / **381.275 satır** (~10,6 saat oynanış, 67 ham alan)
- **Temizleme:** Maç başındaki lobi beklemeleri (4.512 satır), 10 sn üzeri AFK aralıkları (38.909 satır) ve Runner için oynanamayan Downed/Echo/Escaped kareleri (22.264 satır) çıkarıldı.
- **Hedef Sızıntısı (Target Leakage) Düzeltmesi:** İlk denemelerde `vel`, `velY`, `ground` ve `isPouncing` değerlerinin kararın sonucu olup sızıntı yarattığı görüldüğü için girdi setinden çıkarıldı.
- **Harita Bağımsız Özellikler:** Dünya koordinatları (`px, py, pz`) yerine 5 yönlü LIDAR engel mesafeleri, ekolokasyon ses yönü/uzaklığı/sahte ses ayrımı, yaralı takım arkadaşı (Revive) ve görev (batarya/sunak/kapı) vektörleri kullanıldı (**Runner: 52 özellik / 6 sınıf**, **Hunter: 42 özellik / 5 sınıf**).

---

## Deney Sonuçları (Sızıntısız Benchmark)

Ders kapsamında işlenen 4 temel algoritma hem standart katmanlı ayrım (%80/%20 Stratified) hem de hiç görülmemiş maçlarda (`GroupShuffleSplit`) karşılaştırıldı:

### Runner (Kaçan) - 206.100 aktif satır
| Model | Stratified Doğruluk | F1 (Ağırlıklı) | F1 (Makro) | Görülmemiş Maç Doğr. |
|---|:---:|:---:|:---:|:---:|
| Decision Tree | %56.89 | 0.6316 | 0.3522 | %56.05 |
| AdaBoost | %60.44 | 0.6669 | 0.3669 | %60.09 |
| Gradient Boosting | %67.89 | 0.7217 | 0.4489 | %68.23 |
| Random Forest (Bagging) | %77.45 | 0.7960 | 0.5736 | %75.53 |
| **Optimize Random Forest (Unity)** | **%85.00** | **0.8529** | **0.6136** | **%80.80** |

- **Interact / Revive (Arkadaş Kurtarma & Sunak):** Precision `0.8066`, Recall `%83.32`, **F1 = `0.8197`**
- **Sprint (Kaçış / Depar):** Recall `%87.16`, F1 = `0.7281`
- **Ability (Sonik Çığlık):** Recall `%67.57`, F1 = `0.6148`

### Hunter (Avcı) - 109.490 aktif satır
| Model | Stratified Doğruluk | F1 (Ağırlıklı) | F1 (Makro) | Görülmemiş Maç Doğr. |
|---|:---:|:---:|:---:|:---:|
| AdaBoost | %38.75 | 0.4156 | 0.2900 | %45.76 |
| Decision Tree | %46.81 | 0.5577 | 0.3434 | %44.16 |
| Gradient Boosting | %60.64 | 0.6547 | 0.4169 | %54.37 |
| Random Forest (Bagging) | %69.93 | 0.7243 | 0.5015 | %60.24 |
| **Optimize Random Forest (Unity)** | **%79.65** | **0.8048** | **0.5446** | **%66.21** |

- **Sprint (Kovalama / Sese Hücum):** Recall `%89.06`, F1 = `0.7138`
- **Attack (Yakın Saldırı / Pounce):** Recall `%65.28`, F1 = `0.4939`

### Oyuncu Kümeleme (K-Means + PCA)
111 Runner oturumu üzerinde yapılan kümelemede aktif oyuncuların **Temkinli / Gizlilik Odaklı (%53,2; ort. 1,67 m/s)** ve **Agresif / Hızlı Kaçıcı (%46,8; ort. 2,83 m/s)** olmak üzere iki ana stile ayrıldığı görüldü.

---

## Unity 6 Entegrasyonu

Scikit-learn `TreeEnsembleClassifier` ONNX düğümleri Unity Sentis tarafından desteklenmediği için, eğitilen 80 ağaçlık Random Forest modelleri özel ikili formata (`.rfbin`) aktarılıp sıfır paket bağımlılığıyla çalışan saf C# çıkarım motoruna (`RandomForestModel.cs`) bağlandı.

- `runner_rf_model.rfbin` (18,20 MB) ve `hunter_rf_model.rfbin` (12,22 MB) -> Python `scikit-learn` çıktılarıyla **%100 karar eşleşmesi** doğrulandı.
- `EchophobiaAIDecisionBridge.cs` her 100 ms'de (10 Hz) sensör vektörünü hesaplayıp mevcut `BotRunnerAI.cs` ve `BotHunterAI.cs` bileşenlerine aktarır (yol bulma A* Pathfinding üzerinde kalır).
- Oyun içinde **`F9`** tuşu ile **Random Forest AI** ve **Eski Kural Tabanlı Bot** arasında canlı geçiş yapılabilir.

---

## Depo Yapısı

```text
Echophobia_Data_Mining/
├── eda_summary.py                        # 154 ham seans üzerinde keşifçi veri analizi
├── player_clustering.py                  # Runner oturumları için K-Means ve PCA profilleme
├── train_final_production_models.py      # Sızıntısız veri üretimi, 4 model benchmark ve .rfbin export
├── build_tubitak_report.py               # TÜBİTAK 2209-A formatında HTML / PDF / DOCX rapor üretici
├── final_results/                        # Benchmark CSV, karmaşıklık matrisleri ve öznitelik önem grafikleri
├── clustering_reports/                   # PCA ve küme taktik grafikleri
├── Literature Reseach/                   # 12 makalelik literatür taraması ve karşılaştırma tablosu
└── reports/                              # Dönem sonu sonuç raporu (PDF, DOCX, HTML)
```

---

## Kurulum ve Çalıştırma

Python 3.11+ ortamında gerekli kütüphaneleri kurun:

```bash
pip install pandas numpy pyarrow scikit-learn matplotlib seaborn python-docx
```

Eğitim, benchmark ve Unity `.rfbin` çıktılarını yeniden üretmek için:

```bash
python eda_summary.py
python player_clustering.py
python train_final_production_models.py
python build_tubitak_report.py
```

---

## Rapor ve Kaynaklar

- **Sonuç Raporu (PDF):** `reports/Echophobia_Veri_Madenciligi_TUBITAK_2209A_Sonuc_Raporu.pdf`
- **Literatür Karşılaştırma Tablosu:** `Literature Reseach/LITERATUR_TARAMASI_VE_KARSILASTIRMA_TABLOSU.md`
- **Öğrenci:** Kerem Tancan (222923103) - Afyon Kocatepe Üniversitesi, Bilgisayar Mühendisliği Bölümü
