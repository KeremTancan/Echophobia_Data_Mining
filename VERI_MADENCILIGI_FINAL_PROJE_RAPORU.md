# ECHOPHOBIA: OYUNCU TELEMETRİSİNDEN İNSANSI NPC BOTU EĞİTİMİ
## Veri Madenciliği Dersi Proje Final Raporu

**Ders:** Veri Madenciliği  
**Öğrenci:** Kerem Tancan (222923103)  
**Tarih:** 2026-11-19  
**Veri Seti:** *Echophobia* 10 Hz Çok Oyunculu Canlı Telemetri Logları (154 Seans, 381.275 Satır)  

---

## 1. PROJENİN ÖZETİ VE PROBLEM TANIMI
* **Problem:** Geleneksel oyun yapay zekaları (NPC), genellikle kural tabanlı (Behavior Trees / NavMesh) çalışır. Bu botlar ya duvar arkasını hileci gibi görür ya da çok mekanik, tekrarlayan ve tahmin edilebilir hareketler sergiler.
* **Çözüm ve Amaç:** Gerçek oyuncuların oynadığı maçlardan 10 Hz frekansta toplanan yüksek boyutlu telemetri verilerini işlemek; **Gözetimsiz Öğrenme (Clustering)** ile oyuncu tarzlarını profillemek ve **Topluluk Öğrenmesi (Ensemble Learning)** algoritmalarıyla insansı kararlar alan, sese (ekolokasyon) tepki veren yapay zeka botları eğitmektir.

---

## 2. VERİ SETİ VE KEŞİFÇİ VERİ ANALİZİ (EDA)
Canlı oyundan (demo) toplanan 154 oturumluk veri setinin keşif sonuçları:
* **Toplam Oturum / Maç:** 154 Seans
* **Toplam Veri Noktası (10 Hz Tick):** 381.275 satır
* **Toplam Oynanış Süresi:** 10.6 Saat aktif insan oynanışı
* **Rol Dağılımı:** 111 Runner (Kaçan), 43 Hunter (Avcı)
* **Öznitelik Sayısı:** 67 ham öznitelik (LIDAR ışınları, ses mesafesi/açısı, hız, tuş girdileri vb.)

---

## 3. VERİ ÖN İŞLEME VE ÖZNİTELİK MÜHENDİSLİĞİ (FEATURE ENGINEERING)
1. **Gürültü ve Hata Temizliği:**
   * Maçın ilk 3 saniyesindeki hareketsiz hazırlık evresi filtrelendi (4.512 satır silindi).
   * Oyuncuların 10 saniyeden uzun süre hareketsiz kaldığı AFK anları ayıklandı (38.909 satır silindi).
   * **Final Temiz Veri:** **337.854 satır**.
2. **Harita Bağımsızlaştırma (Domain Adaptation):**
   * Botun harita koordinatlarını ($X,Y,Z$) ezberlemesi engellendi.
   * Bunun yerine **5 yönlü sanal LIDAR sensörü** (duvar/engel mesafesi), **ekolokasyon sese olan açı ve uzaklık**, **en yakın hedefe/tehdide olan göreceli yön** çıkarıldı (25 öznitelik).
3. **Hedef Aksiyonlar (Classification Target):**
   * `0: IDLE_WALK` (%76.35)
   * `1: SPRINT` (%17.51)
   * `2: JUMP` (%3.82)
   * `3: INTERACT` (%1.51)
   * `4: ABILITY` (%0.50)
   * `5: ATTACK` (%0.32)

---

## 4. GÖZETİMSİZ ÖĞRENME: OYUNCU PROFİLLEME VE KÜMELEME (CLUSTERING & PCA)
Runner oyuncuları üzerinde **K-Means** ve **Temel Bileşen Analizi (PCA)** uygulanarak oyuncu arketipleri keşfedilmiştir:
* **Optimal Küme:** $k=3$ (Silhouette Skoru: 0.227)
* **Keşfedilen Oyuncu Arketipleri:**
  1. **Agresif / Kaçıcı (Runner-Rusher) [%46.8]:** Ortalama hız $2.83\text{ m/s}$, yüksek depar oranı (%22.0), sese ve tehdide yakın oynayan cesur oyuncular.
  2. **Temkinli / Hayalet (Stealth-Survivor) [%53.2]:** Düşük hız ($1.67\text{ m/s}$), sesten uzak duran, saklanarak oynayan hayatta kalma odaklı oyuncular.
  3. **Hareketsiz / Pusu Odaklılar:** Hareketsiz bekleyip tuzak kuran kitle.
* *Kazanım:* Tek bir standart bot yerine farklı oyun stillerine sahip bot karakterleri eğitmenin zemini oluşturuldu.

---

## 5. MODELLEME VE ALGORİTMA KARŞILAŞTIRMASI (BENCHMARK)
Müfredatta yer alan 4 temel algoritma aynı veri setinde (%80 Train, %20 Test) yarıştırılmıştır:

| Model | Doğruluk (Accuracy) | F1-Score (Ağırlıklı) | Eğitim Süresi | Çıkarım Süresi (Gecikme) |
|---|:---:|:---:|:---:|:---:|
| **Decision Tree (Karar Ağacı)** | %64.00 | 0.7282 | 3.36 sn | 0.0002 ms |
| **Random Forest (Bagging - Baseline)** | %83.17 | 0.8670 | 5.72 sn | 0.0028 ms |
| **AdaBoost** | %62.30 | 0.7157 | 11.64 sn | 0.0016 ms |
| **Gradient Boosting** | %78.68 | 0.8365 | 6.30 sn | 0.0040 ms |
| **Random Forest (GridSearchCV Optimize)** | **%90.90** | **0.9190** | 36.1 sn | **0.0025 ms** |

### Hiperparametre Optimizasyonu (GridSearchCV) ve Sınıf Dengeleme:
* Azınlık sınıfların (Jump, Interact, Attack) yok sayılmasını engellemek için `class_weight='balanced_subsample'`, `max_depth=18`, `min_samples_split=10` parametreleri bulundu.
* Model doğruluğu **%83.17'den %90.90'a**, ağırlıklı $F_1$-Score **0.9190'a** yükseldi.
* **Yakalama Başarısı (Recall):** Etkileşimde `%84.4`, Zıplamada `%77.2`, Saldırıda `%71.8` yakalama oranına ulaşıldı.

---

## 6. ÖZNİTELİK ÖNEM DÜZEYLERİ (FEATURE IMPORTANCE)
Oyuncuların kararlarını en çok etkileyen faktörler:
1. **Anlık Hız (`vel`):** Oyuncunun o anki hareket momentumu.
2. **Ekolokasyon Mesafesi (`noise_dist`):** Sese olan uzaklık (Botun sese tepki vermesini sağlayan ana dinamik).
3. **LIDAR Ön Engel Mesafesi (`ray_front`):** Karakterin önünde duvar olup olmadığı (Zıplama/kaçma tetikleyicisi).
4. **Dayanıklılık (`stam`):** Depar kararlarının sınırlandırıcısı.

---

## 7. OYUN MOTORUNA DAĞITIM (DEPLOYMENT)
* Eğitilen en başarılı model, Unity ile uyumlu **ONNX** formatına aktarıldı: `echophobia_npc_brain.onnx`.
* Model çıkarım süresi **0.0025 milisaniye** olduğundan 60 FPS çalışan bir oyunda frame düşüşüne (lag) neden olmadan gerçek zamanlı insansı kararlar üretebilmektedir.

---

## 8. SONUÇ VE KAZANIMLAR
Bu çalışma ile klasik hileci/kural tabanlı botlar yerine; **337 bin satırlık gerçek insan telemetrisinden öğrenen, oyuncu tarzlarına göre profillenebilen ve %90.9 doğrulukla insansı tepkiler veren** uçtan uca bir yapay zeka sistemi geliştirilmiştir.
