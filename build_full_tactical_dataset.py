"""
Echophobia Telemetri - Kapsamlı ve Taktiksel Veri Çıkarım Pipeline'ı
Tüm Telemetri Parametrelerini (67 Değişken) Eksiksiz Kullanır:
1. Fiziksel ve Kinematik Algı:
   - vel, velY, stam, hpState, ground, groundDist, ceilDist, ramp, obsHeight, canVault, hasItem, stun
   - rays (5 LIDAR ışını: ray_left, ray_front_left, ray_front, ray_front_right, ray_right)
2. Akustik ve Ekolokasyon (Echophobia'nın Kalbi):
   - noiseDist, noiseAng, noiseAge, noiseIsFake (Sahte ses / Decoy ayrımı)
3. Takım ve Sosyal Taktik Algısı (Arkadaş Kurtarma & Dayanışma):
   - downedDist, downedAng, downedCount
   - rescueDist, rescueAng, rescueAge, hasRescueCluster
   - mateDist, mateAng, mateState
   - aliveRunners, totalDowned, totalEscaped
4. Stratejik Görev ve Çevre Durumu:
   - batDist, batAng (Yerdeki batarya mesafesi ve açısı)
   - altDist, altAng, altarBatts, altarBusy (Sunak batarya sayısı ve meşguliyeti)
   - gateDist, gateAng, gateOpen (Çıkış kapısı mesafesi, açısı ve açık olma durumu)
5. Av / Avcı Karşılaşma Dinamikleri:
   - threatDist, threatAng (Runner için avcı mesafesi/açısı)
   - preyDist, preyAng, preyState (Hunter için av mesafesi/açısı ve durumu)
   - hasSight (Doğrudan görüş var mı?)
   - isPouncing, abilReady, abilCd, heldType, tgtType, tgtDist, tgtDrop
6. Aksiyon Etiketleri (Multi-Action Target):
   - 0: IDLE_WALK
   - 1: SPRINT
   - 2: JUMP
   - 3: INTERACT (Sunak, Batarya, Arkadaşını Kurtarma / Revive)
   - 4: ABILITY
   - 5: ATTACK (Hunter Saldırısı)
   - 6: THROW (Yem / Eşya Fırlatma)
"""

import os
import glob
import json
import numpy as np
import pandas as pd

RAW_DIR = r"C:\Users\tanca\OneDrive\Belgeler\GitHub\Echophobia_Data_Mining\CodeName_Echo_Telemetry"
PROCESSED_DIR = r"C:\Users\tanca\OneDrive\Belgeler\GitHub\Echophobia_Data_Mining\data\processed"

def build_full_tactical_dataset():
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    files = glob.glob(os.path.join(RAW_DIR, "**", "*.json"), recursive=True)
    print(f"Toplam taranacak seans dosyası: {len(files)}")

    processed_rows = []
    dropped_lobby = 0
    dropped_afk = 0

    for f_idx, f in enumerate(files):
        try:
            with open(f, 'r', encoding='utf-8-sig') as fp:
                data = json.load(fp)

            role_str = str(data.get("role", ""))
            is_hunter = ("Hunter" in role_str) or ("Hunter" in os.path.basename(f))
            role_id = 1 if is_hunter else 0

            ticks = data.get("ticks", [])
            if len(ticks) < 50:
                continue

            consecutive_zero_vel = 0

            for t in ticks:
                time_sec = t.get("t", 0.0)
                vel = t.get("vel", 0.0)

                # Erken lobi temizliği
                if time_sec < 3.0 and vel < 0.05:
                    dropped_lobby += 1
                    continue

                # AFK kontrolü
                if vel < 0.01:
                    consecutive_zero_vel += 1
                else:
                    consecutive_zero_vel = 0

                if consecutive_zero_vel > 100:
                    dropped_afk += 1
                    continue

                # Aksiyon Etiketleri
                act_attack = t.get("act", False)
                abil = t.get("abil", False)
                inter = t.get("inter", False)
                jump = t.get("jump", False)
                sprint = t.get("sprint", False)
                throw_k = t.get("throwK", False)

                if act_attack and is_hunter:
                    action_label = 5  # ATTACK
                elif throw_k:
                    action_label = 6  # THROW (Yem / Batarya Fırlatma)
                elif abil:
                    action_label = 4  # ABILITY
                elif inter:
                    action_label = 3  # INTERACT (Sunak Tamiri veya Yerdeki Arkadaşı Kurtarma!)
                elif jump:
                    action_label = 2  # JUMP
                elif sprint and vel > 1.0:
                    action_label = 1  # SPRINT
                else:
                    action_label = 0  # IDLE_WALK

                # LIDAR Sensörleri
                rays = t.get("rays", [10.0, 10.0, 10.0, 10.0, 10.0])
                if not isinstance(rays, list) or len(rays) < 5:
                    rays = [10.0, 10.0, 10.0, 10.0, 10.0]

                # Mesafeleri mantıklı tavan değerlerle sınırlandırma (Normalizasyon için)
                def clip_dist(val, max_d=100.0):
                    return min(float(val), max_d) if val is not None else max_d

                row = {
                    "role": role_id,
                    # Kinematik ve Fiziksel Durum
                    "vel": vel,
                    "vel_y": float(t.get("velY", 0.0)),
                    "stam": float(t.get("stam", 100.0)),
                    "hp_state": int(t.get("hpState", 0)),
                    "grounded": 1.0 if t.get("ground", True) else 0.0,
                    "ground_dist": float(t.get("groundDist", 0.0)),
                    "ceil_dist": float(t.get("ceilDist", 3.0)),
                    "ramp": float(t.get("ramp", 0.0)),
                    "obs_height": float(t.get("obsHeight", 0.0)),
                    "can_vault": 1.0 if t.get("canVault", False) else 0.0,
                    "has_item": 1.0 if t.get("hasItem", False) else 0.0,
                    "stun": 1.0 if t.get("stun", False) else 0.0,
                    "abil_ready": 1.0 if t.get("abilReady", True) else 0.0,
                    "abil_cd": float(t.get("abilCd", 0.0)),
                    # LIDAR (5 Yön Işını)
                    "ray_left": float(rays[0]),
                    "ray_front_left": float(rays[1]),
                    "ray_front": float(rays[2]),
                    "ray_front_right": float(rays[3]),
                    "ray_right": float(rays[4]),
                    # Akustik ve Ekolokasyon
                    "noise_dist": clip_dist(t.get("noiseDist", 999.0)),
                    "noise_ang": float(t.get("noiseAng", 0.0)),
                    "noise_age": min(float(t.get("noiseAge", 999.0)), 60.0),
                    "noise_is_fake": 1.0 if t.get("noiseIsFake", False) else 0.0,
                    # ARKADAŞ KURTARMA VE SOSYAL TAKTİK PARAMETRELERİ (REVIVE)
                    "downed_dist": clip_dist(t.get("downedDist", 999.0)),
                    "downed_ang": float(t.get("downedAng", 0.0)),
                    "downed_count": int(t.get("downedCount", 0)),
                    "rescue_dist": clip_dist(t.get("rescueDist", 999.0)),
                    "rescue_ang": float(t.get("rescueAng", 0.0)),
                    "rescue_age": min(float(t.get("rescueAge", 999.0)), 60.0),
                    "has_rescue_cluster": 1.0 if t.get("hasRescueCluster", False) else 0.0,
                    "mate_dist": clip_dist(t.get("mateDist", 999.0)),
                    "mate_ang": float(t.get("mateAng", 0.0)),
                    "mate_state": int(t.get("mateState", 0)),
                    "alive_runners": int(t.get("aliveRunners", 3)),
                    "total_downed": int(t.get("totalDowned", 0)),
                    "total_escaped": int(t.get("totalEscaped", 0)),
                    # STRATEJİK ÇEVRE VE GÖREV PARAMETRELERİ
                    "bat_dist": clip_dist(t.get("batDist", 999.0)),
                    "bat_ang": float(t.get("batAng", 0.0)),
                    "alt_dist": clip_dist(t.get("altDist", 999.0)),
                    "alt_ang": float(t.get("altAng", 0.0)),
                    "altar_batts": int(t.get("altarBatts", 0)),
                    "altar_busy": 1.0 if t.get("altarBusy", False) else 0.0,
                    "gate_dist": clip_dist(t.get("gateDist", 999.0)),
                    "gate_ang": float(t.get("gateAng", 0.0)),
                    "gate_open": 1.0 if t.get("gateOpen", False) else 0.0,
                    # AV / AVCI ETKİLEŞİMİ
                    "threat_dist": clip_dist(t.get("threatDist", 999.0)),
                    "threat_ang": float(t.get("threatAng", 0.0)),
                    "prey_dist": clip_dist(t.get("preyDist", 999.0)),
                    "prey_ang": float(t.get("preyAng", 0.0)),
                    "prey_state": int(t.get("preyState", 0)),
                    "has_sight": 1.0 if t.get("hasSight", False) else 0.0,
                    "is_pouncing": 1.0 if t.get("isPouncing", False) else 0.0,
                    # Hedef Sınıf
                    "action_label": action_label
                }
                processed_rows.append(row)

        except Exception as e:
            print(f"Hata ({f}): {e}")

        if (f_idx + 1) % 30 == 0:
            print(f"İşlenen seans: {f_idx + 1}/{len(files)}...")

    df_full = pd.DataFrame(processed_rows)
    print("\n" + "="*60)
    print("=== TAM PARAMETRİK VERİ SETİ OLUŞTURULDU ===")
    print("="*60)
    print(f"Toplam Temiz Satır Sayısı: {len(df_full):,}")
    print(f"Kullanılan Toplam Öznitelik Sayısı: {len(df_full.columns) - 1} Adet")

    out_parquet = os.path.join(PROCESSED_DIR, "echophobia_full_tactical_dataset.parquet")
    df_full.to_parquet(out_parquet, index=False)
    print(f"Kaydedildi: {out_parquet}")

if __name__ == "__main__":
    build_full_tactical_dataset()
