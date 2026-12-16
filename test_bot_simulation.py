"""
Echophobia ONNX Bot Karar Simülatörü ve Test Scripti
Runner ve Hunter modellerini kritik oyun senaryolarına sokup anlık kararlarını test eder.
"""

import os
import numpy as np
import onnxruntime as ort

MODEL_DIR = r"C:\Users\tanca\OneDrive\Belgeler\GitHub\Echophobia_Data_Mining\trained_models"

def test_bot_decisions():
    runner_onnx = os.path.join(MODEL_DIR, "runner_bot_brain.onnx")
    hunter_onnx = os.path.join(MODEL_DIR, "hunter_bot_brain.onnx")

    session_r = ort.InferenceSession(runner_onnx)
    session_h = ort.InferenceSession(hunter_onnx)

    action_names_r = {0: "Idle/Walk (Gezinme)", 1: "Sprint (Hızlı Koşu)", 2: "Jump (Zıplama)", 3: "Interact/Revive (Kurtarma/Tamir)", 4: "Ability (Yetenek)", 6: "Throw (Yem Fırlatma)"}
    action_names_h = {0: "Idle/Walk (Devriye)", 1: "Sprint (Kovalama)", 2: "Jump (Zıplama/Atılma)", 4: "Ability (Canavar Yeteneği)", 5: "Attack (Saldırı / Pençe)"}

    print("="*70)
    print("=== ECHOPHOBIA YAPAY ZEKA BOT KARAR TESTLERİ (SIMULATION) ===")
    print("="*70)

    # -------------------------------------------------------------------------
    # RUNNER SENARYO 1: Yerde Yatan Arkadaşın Yanına Gelindi (Revive Testi)
    # -------------------------------------------------------------------------
    # 47 öznitelik: vel=1.5, stam=80, downed_dist=1.2m, downed_ang=0, threat_dist=45m, bat_dist=30m, alt_dist=40m
    input_r1 = np.zeros((1, 47), dtype=np.float32)
    input_r1[0, 0] = 1.2   # vel
    input_r1[0, 2] = 85.0  # stam
    input_r1[0, 4] = 1.0   # grounded
    input_r1[0, 10] = 5.0  # ray_front
    input_r1[0, 23] = 1.2  # downed_dist (1.2 metre yanındayız!)
    input_r1[0, 24] = 0.0  # downed_ang (tam karşımızda)
    input_r1[0, 25] = 1.0  # downed_count (1 kişi yerde)
    input_r1[0, 45] = 45.0 # threat_dist (avcı uzakta)

    pred_r1 = session_r.run(None, {'float_input': input_r1})[0][0]
    print(f"\n[RUNNER TEST 1] Durum: Yerdeki yaralı arkadaşın yanına ulaşıldı (Mesafe: 1.2m, Avcı Uzakta: 45m)")
    print(f" -> Modelin Kararı: [{pred_r1}] --> {action_names_r.get(pred_r1)}")

    # -------------------------------------------------------------------------
    # RUNNER SENARYO 2: Avcı Arkadan Yaklaşıyor (Kaçış / Evasion Testi)
    # -------------------------------------------------------------------------
    input_r2 = np.zeros((1, 47), dtype=np.float32)
    input_r2[0, 0] = 3.5   # vel
    input_r2[0, 2] = 90.0  # stam
    input_r2[0, 4] = 1.0   # grounded
    input_r2[0, 10] = 8.0  # ray_front
    input_r2[0, 23] = 99.0 # downed_dist (yaralı yok)
    input_r2[0, 45] = 4.0  # threat_dist (Avcı ensemizde! 4 metre!)
    input_r2[0, 46] = 175.0# threat_ang (arkamızdan geliyor)

    pred_r2 = session_r.run(None, {'float_input': input_r2})[0][0]
    print(f"\n[RUNNER TEST 2] Durum: Avcı arkadan yaklaştı (Mesafe: 4m)")
    print(f" -> Modelin Kararı: [{pred_r2}] --> {action_names_r.get(pred_r2)}")

    # -------------------------------------------------------------------------
    # RUNNER SENARYO 3: Önünde Engel Var (Parkur / Zıplama Testi)
    # -------------------------------------------------------------------------
    input_r3 = np.zeros((1, 47), dtype=np.float32)
    input_r3[0, 0] = 3.0   # vel
    input_r3[0, 2] = 60.0  # stam
    input_r3[0, 4] = 1.0   # grounded
    input_r3[0, 9] = 0.4   # obs_height (40 cm engel)
    input_r3[0, 10] = 0.8  # can_vault
    input_r3[0, 16] = 0.9  # ray_front (önünde 0.9 metrede kutu var)

    pred_r3 = session_r.run(None, {'float_input': input_r3})[0][0]
    print(f"\n[RUNNER TEST 3] Durum: Koşarken önünde alçak engel belirdi (Ön Engel: 0.9m)")
    print(f" -> Modelin Kararı: [{pred_r3}] --> {action_names_r.get(pred_r3)}")

    # -------------------------------------------------------------------------
    # HUNTER SENARYO 1: Kaçan Menzile Girdi (Saldırı Testi)
    # -------------------------------------------------------------------------
    # 38 öznitelik: vel=5.0, prey_dist=1.8m, prey_ang=5 derece
    input_h1 = np.zeros((1, 38), dtype=np.float32)
    input_h1[0, 0] = 5.0   # vel
    input_h1[0, 2] = 70.0  # stam
    input_h1[0, 3] = 1.0   # grounded
    input_h1[0, 21] = 1.8  # prey_dist (Av burnumuzun ucunda: 1.8m!)
    input_h1[0, 22] = 5.0  # prey_ang (tam önümüzde)
    input_h1[0, 24] = 1.0  # has_sight (görüyoruz!)

    pred_h1 = session_h.run(None, {'float_input': input_h1})[0][0]
    print(f"\n[HUNTER TEST 1] Durum: Kaçan oyuncu saldırı menziline girdi (Mesafe: 1.8m, Görüş Var)")
    print(f" -> Modelin Kararı: [{pred_h1}] --> {action_names_h.get(pred_h1)}")

    # -------------------------------------------------------------------------
    # HUNTER SENARYO 2: Ekolokasyon Sesi Geldi (Sese Koşma Testi)
    # -------------------------------------------------------------------------
    input_h2 = np.zeros((1, 38), dtype=np.float32)
    input_h2[0, 0] = 1.0   # vel
    input_h2[0, 2] = 100.0 # stam
    input_h2[0, 3] = 1.0   # grounded
    input_h2[0, 17] = 8.5  # noise_dist (8.5m uzakta ses çıktı)
    input_h2[0, 18] = 20.0 # noise_ang (sağ çaprazda)
    input_h2[0, 20] = 0.0  # noise_is_fake (GERÇEK SES, fake değil!)
    input_h2[0, 21] = 40.0 # prey_dist (henüz göremiyoruz)

    pred_h2 = session_h.run(None, {'float_input': input_h2})[0][0]
    print(f"\n[HUNTER TEST 2] Durum: 8.5 metre uzakta ayak sesi dalgası belirdi (noiseIsFake: False)")
    print(f" -> Modelin Kararı: [{pred_h2}] --> {action_names_h.get(pred_h2)}")

    print("\n" + "="*70)
    print("=== SİMÜLASYON BAŞARIYLA TAMAMLANDI ===")
    print("="*70)

if __name__ == "__main__":
    test_bot_decisions()
