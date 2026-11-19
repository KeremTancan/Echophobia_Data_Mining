"""
Echophobia Telemetri - Tam Taktiksel İki Rol Bot Eğitimi ve ONNX Çıktısı
Tüm 53 parametreyi kullanarak:
1. RUNNER BOTU (Takım Kurtarma / Revive & Sunak & Kaçış Odaklı):
   - downed_dist, downed_ang, downed_count, rescue_dist, rescue_ang, has_rescue_cluster,
     mate_dist, mate_ang, mate_state, alive_runners, total_downed,
     alt_dist, alt_ang, altar_batts, altar_busy, bat_dist, bat_ang, gate_dist, gate_ang, gate_open,
     threat_dist, threat_ang, noise_dist, noise_ang, noise_is_fake,
     LIDAR (5 ray), vel, vel_y, stam, hp_state, grounded, can_vault, has_item, stun.
2. HUNTER BOTU (Ekolokasyon Avı, Pusu, Sahte Yem Ayırt Etme, Sıçrama & Saldırı Odaklı):
   - prey_dist, prey_ang, prey_state, has_sight, is_pouncing,
     noise_dist, noise_ang, noise_age, noise_is_fake (Decoy tespiti!),
     alt_dist, alt_ang, altar_busy, downed_dist, downed_count (Yaralılara pusu kurma),
     LIDAR (5 ray), vel, vel_y, stam, obs_height, can_vault, stun, abil_ready, abil_cd.
"""

import os
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, f1_score
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType

DATA_PATH = r"C:\Users\tanca\OneDrive\Belgeler\GitHub\Echophobia_Data_Mining\data\processed\echophobia_full_tactical_dataset.parquet"
OUTPUT_DIR = r"C:\Users\tanca\OneDrive\Belgeler\GitHub\Echophobia_Data_Mining\full_tactical_reports"
MODEL_SAVE_DIR = r"C:\Users\tanca\OneDrive\Belgeler\GitHub\Echophobia_Data_Mining\trained_models"

def train_full_tactical_brains():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(MODEL_SAVE_DIR, exist_ok=True)

    print("=== 1. TAM TAKTİKSEL VERİ SETİ YÜKLENİYOR ===")
    df = pd.read_parquet(DATA_PATH)

    df_runner = df[df["role"] == 0].copy().reset_index(drop=True)
    df_hunter = df[df["role"] == 1].copy().reset_index(drop=True)

    print(f"Runner Satır Sayısı: {len(df_runner):,} | Hunter Satır Sayısı: {len(df_hunter):,}")

    # =========================================================================
    # A) RUNNER BOTU (REVIVE + OBJECTIVE + EVASION)
    # =========================================================================
    print("\n" + "="*70)
    print("=== 2. RUNNER BOTU EĞİTİLİYOR: REVIVE & TAKIM DAYANIŞMASI DAHİL ===")
    print("="*70)

    runner_features = [
        "vel", "vel_y", "stam", "hp_state", "grounded", "ground_dist", "ceil_dist",
        "ramp", "obs_height", "can_vault", "has_item", "stun", "abil_ready", "abil_cd",
        "ray_left", "ray_front_left", "ray_front", "ray_front_right", "ray_right",
        "noise_dist", "noise_ang", "noise_age", "noise_is_fake",
        # SOSYAL VE KURTARMA (REVIVE)
        "downed_dist", "downed_ang", "downed_count",
        "rescue_dist", "rescue_ang", "rescue_age", "has_rescue_cluster",
        "mate_dist", "mate_ang", "mate_state",
        "alive_runners", "total_downed", "total_escaped",
        # GÖREV VE ÇEVRE
        "bat_dist", "bat_ang", "alt_dist", "alt_ang", "altar_batts", "altar_busy",
        "gate_dist", "gate_ang", "gate_open",
        # TEHDİT
        "threat_dist", "threat_ang"
    ]

    print(f"Runner İçin Kullanılan Toplam Taktiksel Öznitelik: {len(runner_features)} Adet")
    
    # Runner'da attack aksiyonu (5) olmaz, varsa 0 yap
    df_runner["action_label"] = df_runner["action_label"].apply(lambda x: 0 if x == 5 else x)

    X_run = df_runner[runner_features]
    y_run = df_runner["action_label"]

    X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(
        X_run, y_run, test_size=0.2, random_state=42, stratify=y_run
    )

    rf_runner = RandomForestClassifier(
        n_estimators=120,
        max_depth=20,
        min_samples_split=8,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=42
    )
    rf_runner.fit(X_train_r, y_train_r)

    y_pred_r = rf_runner.predict(X_test_r)
    acc_r = accuracy_score(y_test_r, y_pred_r)
    f1_r = f1_score(y_test_r, y_pred_r, average="weighted")
    print(f"\n[RUNNER BAŞARIMI] Test Doğruluğu: %{acc_r*100:.2f} | Ağırlıklı F1: {f1_r:.4f}")

    runner_classes = sorted(y_run.unique())
    runner_labels_map = {0: "Idle/Walk", 1: "Sprint", 2: "Jump", 3: "Interact/Revive", 4: "Ability", 6: "Throw"}
    runner_target_names = [runner_labels_map.get(c, str(c)) for c in runner_classes]

    print("\nRunner Detaylı Sınıflandırma Raporu (Interact/Revive Odaklı):")
    print(classification_report(y_test_r, y_pred_r, target_names=runner_target_names, digits=4))

    # Runner Feature Importance
    importances_r = rf_runner.feature_importances_
    idx_r = np.argsort(importances_r)[::-1][:15]

    plt.figure(figsize=(10, 6))
    sns.barplot(x=importances_r[idx_r], y=[runner_features[i] for i in idx_r], palette="mako")
    plt.title("Runner Botu - En Belirleyici İlk 15 Taktik Parametresi", fontsize=12, fontweight="bold")
    plt.xlabel("Göreceli Önem Düzeyi")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "runner_feature_importance.png"), dpi=300)
    plt.close()

    # Runner ONNX Çıktısı
    type_r = [('float_input', FloatTensorType([None, len(runner_features)]))]
    onx_r = convert_sklearn(rf_runner, initial_types=type_r, target_opset=12)
    path_onx_r = os.path.join(MODEL_SAVE_DIR, "runner_bot_brain.onnx")
    with open(path_onx_r, "wb") as f:
        f.write(onx_r.SerializeToString())
    print(f" -> [GÜNCELLENDİ] Runner ONNX Modeli: {path_onx_r}")

    # =========================================================================
    # B) HUNTER BOTU (EKOLOKASYON + PUSU + SALDIRI)
    # =========================================================================
    print("\n" + "="*70)
    print("=== 3. HUNTER BOTU EĞİTİLİYOR: EKOLOKASYON & AVCI STRATEJİLERİ ===")
    print("="*70)

    hunter_features = [
        "vel", "vel_y", "stam", "grounded", "ground_dist", "ceil_dist",
        "ramp", "obs_height", "can_vault", "stun", "abil_ready", "abil_cd",
        "ray_left", "ray_front_left", "ray_front", "ray_front_right", "ray_right",
        # EKOLOKASYON & SES ALGISI
        "noise_dist", "noise_ang", "noise_age", "noise_is_fake",
        # AV DURUMU & PUSU
        "prey_dist", "prey_ang", "prey_state", "has_sight", "is_pouncing",
        "downed_dist", "downed_ang", "downed_count",  # Yerdeki yaralıların yanına pusu kurma taktiği!
        "alt_dist", "alt_ang", "altar_batts", "altar_busy",
        "gate_dist", "gate_ang", "gate_open",
        "alive_runners", "total_downed"
    ]

    print(f"Hunter İçin Kullanılan Toplam Taktiksel Öznitelik: {len(hunter_features)} Adet")

    # Hunter'da interact aksiyonu (3) olmaz, varsa 0 yap
    df_hunter["action_label"] = df_hunter["action_label"].apply(lambda x: 0 if x == 3 else x)

    X_hunt = df_hunter[hunter_features]
    y_hunt = df_hunter["action_label"]

    X_train_h, X_test_h, y_train_h, y_test_h = train_test_split(
        X_hunt, y_hunt, test_size=0.2, random_state=42, stratify=y_hunt
    )

    rf_hunter = RandomForestClassifier(
        n_estimators=120,
        max_depth=18,
        min_samples_split=8,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=42
    )
    rf_hunter.fit(X_train_h, y_train_h)

    y_pred_h = rf_hunter.predict(X_test_h)
    acc_h = accuracy_score(y_test_h, y_pred_h)
    f1_h = f1_score(y_test_h, y_pred_h, average="weighted")
    print(f"\n[HUNTER BAŞARIMI] Test Doğruluğu: %{acc_h*100:.2f} | Ağırlıklı F1: {f1_h:.4f}")

    hunter_classes = sorted(y_hunt.unique())
    hunter_labels_map = {0: "Idle/Walk", 1: "Sprint", 2: "Jump", 4: "Ability", 5: "Attack"}
    hunter_target_names = [hunter_labels_map.get(c, str(c)) for c in hunter_classes]

    print("\nHunter Detaylı Sınıflandırma Raporu (Attack & Pounce Odaklı):")
    print(classification_report(y_test_h, y_pred_h, target_names=hunter_target_names, digits=4))

    # Hunter Feature Importance
    importances_h = rf_hunter.feature_importances_
    idx_h = np.argsort(importances_h)[::-1][:15]

    plt.figure(figsize=(10, 6))
    sns.barplot(x=importances_h[idx_h], y=[hunter_features[i] for i in idx_h], palette="rocket")
    plt.title("Hunter Botu - En Belirleyici İlk 15 Avcı Parametresi", fontsize=12, fontweight="bold")
    plt.xlabel("Göreceli Önem Düzeyi")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "hunter_feature_importance.png"), dpi=300)
    plt.close()

    # Hunter ONNX Çıktısı
    type_h = [('float_input', FloatTensorType([None, len(hunter_features)]))]
    onx_h = convert_sklearn(rf_hunter, initial_types=type_h, target_opset=12)
    path_onx_h = os.path.join(MODEL_SAVE_DIR, "hunter_bot_brain.onnx")
    with open(path_onx_h, "wb") as f:
        f.write(onx_h.SerializeToString())
    print(f" -> [GÜNCELLENDİ] Hunter ONNX Modeli: {path_onx_h}")

    print("\n" + "="*70)
    print("=== TÜM TAKTİKSEL BOT EĞİTİMİ VE ONNX DÖNÜŞÜMÜ TAMAMLANDI! ===")
    print("="*70)

if __name__ == "__main__":
    train_full_tactical_brains()
