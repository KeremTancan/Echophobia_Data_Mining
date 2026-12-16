# ECHOPHOBIA: OYUNCU TELEMETRİSİNDEN İNSANSI NPC BOTU EĞİTİMİ
## Veri Madenciliği Dersi Final Proje Raporu

**Ders:** Veri Madenciliği  
**Öğrenci:** Kerem Tancan (222923103)  
**Veri Seti:** *Echophobia* 10 Hz Çok Oyunculu Canlı Telemetri Logları (154 Maç, 381.275 Ham Satır)  

---

## 1. PROJENİN ÖZETİ VE PROBLEM TANIMI
* **Problem:** Klasik oyun botları (NPC) sabit `if-else` kuralları veya davranış ağaçlarıyla çalışır; bu nedenle ya duvar arkasını gören "hileci" bir yapıya bürünür ya da tekrarlayan, mekanik ve kolay tahmin edilebilir kararlar verirler.
* **Amaç:** *Echophobia* oyunundan gerçek insan oyunculara ait 10 Hz telemetri verilerini toplamak; veri temizleme, öznitelik mühendisliği, gözetimsiz kümeleme (Clustering) ve topluluk öğrenmesi (Ensemble Learning) yöntemleriyle **haritadan bağımsız, sese ve takım arkadaşlarına gerçek bir insan gibi tepki veren Runner ve Hunter yapay zeka botları** eğitip doğrudan Unity oyun motoruna entegre etmektir.

---

## 2. VERİ SETİ VE KEŞİFÇİ VERİ ANALİZİ (EDA)
Canlı oyun demosundan toplanan **154 seanslık** ham JSON veri setinin genel özeti:
* **Toplam Oturum (Maç):** 154 Seans (111 Runner, 43 Hunter — asimetrik 1v3 yapısıyla uyumlu)
* **Toplam Ham Satır (10 Hz Tick):** 381.275 satır (~10.6 saat aktif insan oynanışı)
* **Ortalama Maç Süresi:** 247.6 saniye (~4.1 dakika)
* **Ham Öznitelik Zenginliği:** Her 100 ms karede 67 farklı kinematik, sensörel (LIDAR), akustik (ekolokasyon) ve taktiksel değişken.

---

## 3. VERİ TEMİZLEME, HEDEF SIZINTISI (TARGET LEAKAGE) GİDERİMİ VE ÖZNİTELİK MÜHENDİSLİĞİ
1. **Gürültü ve Ölü Zaman Temizliği:**
   * Maç başındaki hareketsiz lobi hazırlık satırları (**4.512 satır**) temizlendi.
   * 10 saniyeden uzun süren AFK / hareketsiz satırlar (**38.909 satır**) ayıklandı.
   * Runner tarafında yere düşmüş (`Downed`), ölmüş (`Echo`) veya kaçmış (`Escaped`) durumdaki aksiyon alınamayan kareler (**22.264 satır**) çıkarıldı.
   * **Final Eğitim Veri Setleri:** **206.100 temiz Runner satırı** (111 maç) ve **109.490 temiz Hunter satırı** (43 maç).
2. **Hedef Sızıntısının (Target Leakage) Tespiti ve Giderilmesi (Kritik Bulgumuz):**
   * İlk prototip testlerinde `vel` (anlık hız), `velY`, `grounded` ve `isPouncing` değişkenlerinin aksiyonun **nedeni değil sonucu** olduğu tespit edildi (örneğin `Sprint` basıldığında hız $5.3\text{ m/s}$'ye çıktığı için model çevreyi değil kendi hızını ezberliyordu).
   * Bu sızıntı yapan değişkenler girdi uzayından tamamen çıkarıldı; böylece modeller yalnızca **aksiyon öncesi gözlemlenebilir çevresel ve taktiksel sensörlere** bakarak gerçek karar üretir hale getirildi.
3. **Harita Bağımsızlaştırma ve Türetilmiş Stratejik Öznitelikler:**
   * Dünya koordinatları ($X, Y, Z$) yerine 5 yönlü LIDAR ışınları, ekolokasyon mesafe/açı/sahte ses (`noiseIsFake`) verileri, yerdeki arkadaş (`downedDist/Ang`), kurtarma kümesi (`hasRescueCluster`), batarya, sunak ve kapı vektörleri kullanıldı.
   * Türetilen yeni öznitelikler: `min_front_ray`, `abs_threat_ang`, `abs_downed_ang`, `abs_alt_ang`, `can_interact_now`, `real_noise_nearby`.
   * **Sonuç Girdi Uzayı:** Runner için **52**, Hunter için **42** sızıntısız öznitelik.

---

## 4. GÖZETİMSİZ ÖĞRENME: OYUNCU PROFİLLEME VE KÜMELEME (K-MEANS & PCA)
111 Runner oturumu üzerinde standartlaştırma sonrası **K-Means** ve **PCA** uygulanmıştır:
* **Optimal Küme Sayısı:** $k=3$ (Silhouette Skoru: 0.227)
* **Keşfedilen Başlıca Oyun Tarzları:**
  1. **Agresif / Kaçıcı (Runner-Rusher) [%46.8]:** Yüksek ortalama hız ($2.83\text{ m/s}$), yoğun depar (%22.0), sese ve tehdide yakın risk alan oyuncular.
  2. **Temkinli / Hayalet (Stealth-Survivor) [%53.2]:** Düşük hız ($1.67\text{ m/s}$), sesten ve avcıdan uzak durarak gizlilikle hayatta kalmaya çalışan oyuncular.
* Görseller: `clustering_reports/pca_player_clusters.png`, `clustering_reports/cluster_tactics_comparison.png`.

---

## 5. MODELLEME VE ALGORİTMA KARŞILAŞTIRMASI (SIZINTISIZ BENCHMARK)
Müfredattaki 4 temel algoritma, hem **Stratified (%80/%20)** hem de **Hiç Görülmemiş Maçlar (GroupShuffleSplit — Maç Bazlı Ayrım)** üzerinde yarıştırılmıştır:

### 5.1. Runner (Kaçan) Modelleri
| Model | Stratified Doğruluk | F1-Weighted | F1-Macro | Görülmemiş Maç Doğruluğu |
|---|:---:|:---:|:---:|:---:|
| Decision Tree (Karar Ağacı) | %56.89 | 0.6316 | 0.3522 | %56.05 |
| AdaBoost | %60.44 | 0.6669 | 0.3669 | %60.09 |
| Gradient Boosting | %67.89 | 0.7217 | 0.4489 | %68.23 |
| Random Forest (Baseline) | %77.45 | 0.7960 | 0.5736 | %75.53 |
| 🏆 **Optimize Final Random Forest (Unity)** | **%85.00** | **0.8529** | **0.6136** | **%80.80** |

* **Runner Kritik Aksiyon Başarıları (Test Seti):**
  * **Idle/Walk:** F1 = `0.9096`
  * **Sprint (Kaçış/Depar):** Recall = `%87.16` | F1 = `0.7281`
  * **Interact / Revive (Arkadaş Kurtarma & Sunak):** Precision = `%80.66` | Recall = `%83.32` | **F1 = `0.8197`**
  * **Ability (Sonik Çığlık):** Recall = `%67.57` | F1 = `0.6148`
  * **Jump / Throw:** Parkur ve yem fırlatma kararları olasılık tabanlı olarak öğrenildi.

### 5.2. Hunter (Avcı) Modelleri
| Model | Stratified Doğruluk | F1-Weighted | F1-Macro | Görülmemiş Maç Doğruluğu |
|---|:---:|:---:|:---:|:---:|
| AdaBoost | %38.75 | 0.4156 | 0.2900 | %45.76 |
| Decision Tree (Karar Ağacı) | %46.81 | 0.5577 | 0.3434 | %44.16 |
| Gradient Boosting | %60.64 | 0.6547 | 0.4169 | %54.37 |
| Random Forest (Baseline) | %69.93 | 0.7243 | 0.5015 | %60.24 |
| 🏆 **Optimize Final Random Forest (Unity)** | **%79.65** | **0.8048** | **0.5446** | **%66.21** |

* **Hunter Kritik Aksiyon Başarıları (Test Seti):**
  * **Idle/Walk:** F1 = `0.8661`
  * **Sprint (Kovalama / Sese Hücum):** Recall = `%89.06` | F1 = `0.7138`
  * **Attack (Yakın Dövüş / Pounce):** Recall = `%65.28` | **F1 = `0.4939`**
  * **Ability (Sonar):** Precision = `%65.22`

### 5.3. Neden Random Forest Seçildi?
İnsan oyun telemetrisi yüksek boyutlu (42–52 özellik) ve insan refleksleri nedeniyle doğal olarak gürültülüdür. Tek Karar Ağacı aşırı öğrenmeye (overfitting), AdaBoost ise gürültülü anlara aşırı ağırlık vermeye meyilliyken; **Random Forest** (80 ağaç, `max_depth=16`, `min_samples_leaf=4`, yumuşatılmış `sqrt-balanced` sınıf ağırlıkları) Bagging ve rastgele öznitelik örneklemesi sayesinde hem gürültüyü filtrelemiş hem de hiç görülmemiş maçlarda en yüksek genelleme başarısını sağlamıştır.

---

## 6. UNITY OYUN MOTORUNA GERÇEK ZAMANLI ENTEGRASYON (DEPLOYMENT)
Scikit-Learn Random Forest modellerini Unity'de harici bir paket bağımlılığı olmadan (Sentis `TreeEnsembleClassifier` uyumsuzluğu yaşamadan) ve sıfır gecikmeyle çalıştırmak için özel bir **ikili ağaç motoru (RFB1)** geliştirilmiştir:

1. **İkili Model Dışa Aktarımı (`.rfbin`):**
   * `Assets/StreamingAssets/AI/runner_rf_model.rfbin` (18.20 MB, 80 ağaç, 52 özellik, 6 sınıf)
   * `Assets/StreamingAssets/AI/hunter_rf_model.rfbin` (12.22 MB, 80 ağaç, 42 özellik, 5 sınıf)
   * **Scikit-Learn Eşleşme Doğrulaması (Parity Check):** Her iki modelde Python `predict_proba` çıktılarıyla **%100.00 birebir karar eşleşmesi** doğrulanmıştır.
2. **Saf C# Çıkarım Motoru (`Assets/Scripts/AI/RandomForestModel.cs`):**
   * Sıfır GC (çöp toplama) tahsisli ağaç gezintisi ve sahnedeki botlar arasında paylaşılan RAM önbelleği.
3. **Hibrit Motor Bağlantısı (`EchophobiaAIDecisionBridge.cs` ➔ `BotRunnerAI.cs` & `BotHunterAI.cs`):**
   * `GameManager.cs` botları doğurduğunda karar köprüsünü otomatik olarak ekler.
   * Her 100 ms'de (10 Hz) `TelemetryRecorder` ile birebir aynı sensör vektörünü hesaplayıp gerçek Random Forest çıkarımını çalıştırır.
   * **Runner Botu:** Depar/gizli yürüyüş, engel zıplama, Sonik Çığlık yeteneği ve yem fırlatma kararlarını doğrudan Random Forest olasılıklarıyla alır; A* Pathfinding ile haritada takılmadan uygular.
   * **Hunter Botu:** Sese hücum deparı, kovalamaca hızı/stamina yönetimi, Sonar zamanlaması ve yakın dövüş/Pounce saldırı zamanlamasını doğrudan Random Forest olasılıklarıyla yönetir.
4. **Canlı Sunum & A/B Testi (`F9`):**
   * Botların başının üstünde gerçek zamanlı sınıf olasılıkları ve milisaniye cinsinden çıkarım süresi gösterilir.
   * Klavyeden **`F9`** tuşuna basılarak oyun içinde anlık olarak **Veri Madenciliği Random Forest AI** ile **Eski Kural Tabanlı Bot** arasında geçiş yapılabilir.

---

## 7. SONUÇ VE ÜRETİLEN ÇIKTILAR
* **Veri ve Eğitim Boru Hattı:** `train_final_production_models.py`, `player_clustering.py`, `eda_summary.py`
* **Rapor Grafikleri:** `final_results/final_leakfree_benchmark_chart.png`, `final_results/runner_final_confusion_matrix.png`, `final_results/hunter_final_confusion_matrix.png`, `final_results/runner_final_feature_importance.png`, `final_results/hunter_final_feature_importance.png`, `clustering_reports/pca_player_clusters.png`
* **Unity Entegrasyon Dosyaları:** `RandomForestModel.cs`, `EchophobiaAIDecisionBridge.cs`, `BotRunnerAI.cs`, `BotHunterAI.cs`, `GameManager.cs`, `Assets/StreamingAssets/AI/*.rfbin`
