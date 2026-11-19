"""
Echophobia Telemetri - Veri Temizleme ve Özellik Çıkarımı (Feature Engineering) Pipeline
154 Ham Seans JSON'ını işler:
1. Lobi bekleme ve AFK (hareketsiz) satırları temizler.
2. Haritadan bağımsızlaştırılmış göreceli açı ve mesafe özelliklerini çıkarır.
3. Aksiyon etiketini (target) belirler:
   0: IDLE / WALK (Normal hareket / bekleme)
   1: SPRINT (Hızlı koşu)
   2: JUMP (Zıplama)
   3: INTERACT (Sunak/jeneratör tamir, eşya alma)
   4: ABILITY (Karakter yeteneği)
   5: ATTACK (Avcı saldırısı)
4. Runner ve Hunter için ayrı veya birleşik temizlenmiş parquet/csv veri seti üretir.
"""

import os
import glob
import json
import numpy as np
import pandas as pd

RAW_DIR = r"C:\Users\tanca\OneDrive\Belgeler\GitHub\Echophobia_Data_Mining\CodeName_Echo_Telemetry"
PROCESSED_DIR = r"C:\Users\tanca\OneDrive\Belgeler\GitHub\Echophobia_Data_Mining\data\processed"

def process_telemetry():
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    files = glob.glob(os.path.join(RAW_DIR, "**", "*.json"), recursive=True)
    print(f"İşlenecek toplam seans dosyası: {len(files)}")

    processed_rows = []
    dropped_afk = 0
    dropped_early_lobby = 0

    for f_idx, f in enumerate(files):
        try:
            with open(f, 'r', encoding='utf-8-sig') as fp:
                data = json.load(fp)

            role_str = data.get("role", "")
            is_hunter = ("Hunter" in str(role_str)) or ("Hunter" in os.path.basename(f))
            role_id = 1 if is_hunter else 0

            ticks = data.get("ticks", [])
            if len(ticks) < 50:  # Çok kısa veya hatalı oturumları atla
                continue

            # AFK tespiti için art arda hız kontrolü
            consecutive_zero_vel = 0

            for t_idx, t in enumerate(ticks):
                # 1. Lobi Filtresi: Maçın ilk 3 saniyesindeki hareketsiz hazırlık evresi
                time_sec = t.get("t", 0.0)
                vel = t.get("vel", 0.0)

                if time_sec < 3.0 and vel < 0.05:
                    dropped_early_lobby += 1
                    continue

                # 2. AFK Filtresi: 10 saniyeden uzun (100 tick) boyunca sıfır hareket
                if vel < 0.01:
                    consecutive_zero_vel += 1
                else:
                    consecutive_zero_vel = 0

                if consecutive_zero_vel > 100:
                    dropped_afk += 1
                    continue

                # 3. Aksiyon Etiketi (Target - y) Belirleme
                # Öncelik sırası: Attack > Ability > Interact > Jump > Sprint > Idle/Walk
                act_attack = t.get("act", False)
                abil = t.get("abil", False)
                inter = t.get("inter", False)
                jump = t.get("jump", False)
                sprint = t.get("sprint", False)

                if act_attack and is_hunter:
                    action_label = 5  # ATTACK
                elif abil:
                    action_label = 4  # ABILITY
                elif inter:
                    action_label = 3  # INTERACT
                elif jump:
                    action_label = 2  # JUMP
                elif sprint and vel > 1.0:
                    action_label = 1  # SPRINT
                else:
                    action_label = 0  # IDLE_WALK

                # 4. LIDAR Sanal Sensörler (5 Yön Işını)
                rays = t.get("rays", [10.0, 10.0, 10.0, 10.0, 10.0])
                if not isinstance(rays, list) or len(rays) < 5:
                    rays = [10.0, 10.0, 10.0, 10.0, 10.0]

                # 5. Göreceli Taktiksel ve Algısal Öznitelikler (Harita Bağımsız)
                # Mesafeleri makul bir üst sınırla (örneğin 100m) kırpıp normalize ediyoruz
                noise_dist = min(t.get("noiseDist", 999.0), 100.0)
                noise_ang = t.get("noiseAng", 0.0)
                noise_age = min(t.get("noiseAge", 999.0), 60.0)

                # Runner için Tehdit (Hunter) ve Hedef Mesafeleri
                threat_dist = min(t.get("threatDist", 999.0), 100.0)
                threat_ang = t.get("threatAng", 0.0)
                altar_dist = min(t.get("altDist", 999.0), 100.0)
                altar_ang = t.get("altAng", 0.0)
                gate_dist = min(t.get("gateDist", 999.0), 100.0)
                gate_ang = t.get("gateAng", 0.0)

                # Hunter için Av (Runner) Mesafeleri
                prey_dist = min(t.get("preyDist", 999.0), 100.0)
                prey_ang = t.get("preyAng", 0.0)

                # Karakter Durumu
                stam = t.get("stam", 100.0)
                hp_state = t.get("hpState", 0)  # 0: Healthy, 1: Injured, 2: Downed
                grounded = 1.0 if t.get("ground", True) else 0.0
                obs_height = t.get("obsHeight", 0.0)
                can_vault = 1.0 if t.get("canVault", False) else 0.0
                has_item = 1.0 if t.get("hasItem", False) else 0.0

                row = {
                    "role": role_id,               # 0: Runner, 1: Hunter
                    "vel": vel,
                    "vel_y": t.get("velY", 0.0),
                    "stam": stam,
                    "hp_state": hp_state,
                    "grounded": grounded,
                    "obs_height": obs_height,
                    "can_vault": can_vault,
                    "has_item": has_item,
                    # LIDAR Mesafeleri (Sol, Sol-Ön, Ön, Sağ-Ön, Sağ)
                    "ray_left": rays[0],
                    "ray_front_left": rays[1],
                    "ray_front": rays[2],
                    "ray_front_right": rays[3],
                    "ray_right": rays[4],
                    # Akustik / Ekolokasyon
                    "noise_dist": noise_dist,
                    "noise_ang": noise_ang,
                    "noise_age": noise_age,
                    # Göreceli Taktik Mesafeleri
                    "threat_dist": threat_dist,
                    "threat_ang": threat_ang,
                    "altar_dist": altar_dist,
                    "altar_ang": altar_ang,
                    "gate_dist": gate_dist,
                    "gate_ang": gate_ang,
                    "prey_dist": prey_dist,
                    "prey_ang": prey_ang,
                    # Hedef Sınıf (Target)
                    "action_label": action_label
                }
                processed_rows.append(row)

        except Exception as e:
            print(f"Hata ({f}): {e}")

        if (f_idx + 1) % 25 == 0:
            print(f"İşlenen seans: {f_idx + 1}/{len(files)}...")

    df = pd.DataFrame(processed_rows)
    print("\n" + "="*50)
    print("=== TEMİZLEME VE FEATURE PIPELINE SONUCU ===")
    print("="*50)
    print(f"Filtrelenen Erken Lobi Satırı: {dropped_early_lobby:,}")
    print(f"Filtrelenen AFK Satırı: {dropped_afk:,}")
    print(f"Temizlenmiş Final Veri Seti Satır Sayısı: {len(df):,}")
    print("\nAksiyon Sınıfı Dağılımı:")
    action_names = {0: "0: IDLE_WALK", 1: "1: SPRINT", 2: "2: JUMP", 3: "3: INTERACT", 4: "4: ABILITY", 5: "5: ATTACK"}
    for lbl, count in df["action_label"].value_counts().sort_index().items():
        print(f"  {action_names.get(lbl, str(lbl))}: {count:,} satır (%{(count/len(df))*100:.2f})")

    # Parquet ve CSV olarak kaydet
    parquet_path = os.path.join(PROCESSED_DIR, "echophobia_clean_dataset.parquet")
    csv_sample_path = os.path.join(PROCESSED_DIR, "sample_clean_dataset.csv")

    df.to_parquet(parquet_path, index=False)
    df.head(2000).to_csv(csv_sample_path, index=False, encoding="utf-8-sig")

    print(f"\n[BAŞARILI] Temiz veri seti kaydedildi:")
    print(f" -> Parquet (Tam Veri): {parquet_path}")
    print(f" -> CSV Örneklem (Excel İnceleme İçin): {csv_sample_path}")

if __name__ == "__main__":
    process_telemetry()
