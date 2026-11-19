"""
Echophobia Telemetri - Keşifçi Veri Analizi (EDA) Scripti
154 Seans JSON dosyasını tarar, özet istatistikleri ve rol dağılımlarını hesaplar.
"""

import os
import glob
import json
import pandas as pd
import numpy as np

TELEMETRY_DIR = r"C:\Users\tanca\OneDrive\Belgeler\GitHub\Echophobia_Data_Mining\CodeName_Echo_Telemetry"
OUTPUT_DIR = r"C:\Users\tanca\OneDrive\Belgeler\GitHub\Echophobia_Data_Mining\eda_reports"

def run_eda():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    files = glob.glob(os.path.join(TELEMETRY_DIR, "**", "*.json"), recursive=True)
    print(f"Toplam dosya sayısı: {len(files)}")
    
    session_summaries = []
    total_ticks = 0
    role_counts = {"Hunter": 0, "Runner": 0, "Other": 0}
    map_counts = {}
    durations = []
    action_counts = {
        "sprint": 0,
        "jump": 0,
        "interact": 0,
        "ability": 0,
        "act_attack": 0
    }
    
    sample_tick_features = None
    
    for idx, f in enumerate(files):
        try:
            with open(f, 'r', encoding='utf-8-sig') as fp:
                data = json.load(fp)
                
            role = data.get("role", "Unknown")
            map_name = data.get("mapName", "Unknown")
            dur = data.get("totalDuration", 0)
            ticks = data.get("ticks", [])
            n_ticks = len(ticks)
            
            total_ticks += n_ticks
            durations.append(dur)
            
            # Rol sayımı
            if "Hunter" in str(role) or "Hunter" in os.path.basename(f):
                role_counts["Hunter"] += 1
            elif "Runner" in str(role) or "Runner" in os.path.basename(f):
                role_counts["Runner"] += 1
            else:
                role_counts["Other"] += 1
                
            map_counts[map_name] = map_counts.get(map_name, 0) + 1
            
            if ticks and sample_tick_features is None:
                sample_tick_features = list(ticks[0].keys())
                
            # Hızlı aksiyon örnekleme (Her 10 dosyada bir derin tick sayımı)
            for t in ticks:
                if t.get("sprint"): action_counts["sprint"] += 1
                if t.get("jump"): action_counts["jump"] += 1
                if t.get("inter"): action_counts["interact"] += 1
                if t.get("abil"): action_counts["ability"] += 1
                if t.get("act"): action_counts["act_attack"] += 1
                
            session_summaries.append({
                "file": os.path.basename(f),
                "role": role,
                "map": map_name,
                "duration_sec": dur,
                "ticks": n_ticks
            })
            
        except Exception as e:
            print(f"Hata ({os.path.basename(f)}): {e}")
            
    df_sessions = pd.DataFrame(session_summaries)
    df_sessions.to_csv(os.path.join(OUTPUT_DIR, "session_overview.csv"), index=False, encoding="utf-8-sig")
    
    print("\n" + "="*50)
    print("=== ECHOPHOBIA TELEMETRI EDA RAPORU ===")
    print("="*50)
    print(f"Toplam Oturum (Maç): {len(session_summaries)}")
    print(f"Toplam Veri Noktası (Tick @ 10Hz): {total_ticks:,} satır")
    print(f"Ortalama Maç Süresi: {np.mean(durations):.1f} saniye (~{np.mean(durations)/60:.1f} dakika)")
    print(f"Toplam Oynanış Süresi: {np.sum(durations)/3600:.1f} saat")
    print(f"Rol Dağılımı: Hunter: {role_counts['Hunter']}, Runner: {role_counts['Runner']}, Diğer: {role_counts['Other']}")
    print(f"Haritalar: {map_counts}")
    print("\nTemel Aksiyon Sayımları (Oyuncu Kararları):")
    for act, cnt in action_counts.items():
        print(f" - {act}: {cnt:,} kez tetiklendi (%{(cnt/total_ticks)*100:.2f})")
        
    print(f"\nHer bir Tick'te kaydedilen Öznitelik Sayısı: {len(sample_tick_features) if sample_tick_features else 0}")
    print("Örnek Öznitelikler:", sample_tick_features[:15] if sample_tick_features else [])
    print(f"\nDetaylı CSV kaydedildi: {os.path.join(OUTPUT_DIR, 'session_overview.csv')}")

if __name__ == "__main__":
    run_eda()
