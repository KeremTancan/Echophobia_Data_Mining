"""
Echophobia Telemetri - İki Ayrı Bot Beyni Eğitimi ve ONNX Çıktısı Pipeline
1. RUNNER BOTU (Kaçan / Hayatta Kalan):
   - Amacı: Avcıdan kaçmak, sunak/ritüel tamir etmek, sesten saklanmak, engellerden zıplamak.
   - Girdiler: LIDAR, ses mesafesi/açısı, tehdit (avcı) mesafesi/açısı, sunak mesafesi/açısı, kapı mesafesi/açısı, dayanıklılık.
   - Çıktılar: IDLE/WALK, SPRINT, JUMP, INTERACT, ABILITY.

2. HUNTER BOTU (Avcı / Canavar):
   - Amacı: Ses kaynaklarını takip etmek (ekolokasyon avı), kaçanları tespit etmek, pusu kurmak ve saldırmak.
   - Girdiler: LIDAR, ses mesafesi/açısı, av (runner) mesafesi/açısı, hız, saldırı mesafesi.
   - Çıktılar: IDLE/WALK, SPRINT, JUMP, ATTACK, ABILITY.

Her iki rol için ayrı ayrı Random Forest eğitilir, metrikleri çıkarılır ve 2 ayrı ONNX dosyası üretilir:
- runner_bot_brain.onnx
- hunter_bot_brain.onnx
"""

import os
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, f1_score, confusion_matrix
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType

DATA_PATH = r"C:\Users\tanca\OneDrive\Belgeler\GitHub\Echophobia_Data_Mining\data\processed\echophobia_clean_dataset.parquet"
OUTPUT_DIR = r"C:\Users\tanca\OneDrive\Belgeler\GitHub\Echophobia_Data_Mining\dual_roles_reports"
MODEL_SAVE_DIR = r"C:\Users\tanca\OneDrive\Belgeler\GitHub\Echophobia_Data_Mining\trained_models"

def train_dual_role_brains():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(MODEL_SAVE_DIR, exist_ok=True)

    print("=== 1. VERİ SETİ ROL BAZLI AYRILIYOR ===")
    df = pd.read_parquet(DATA_PATH)

    df_runner = df[df["role"] == 0].copy().reset_index(drop=True)
    df_hunter = df[df["role"] == 1].copy().reset_index(drop=True)

    print(f"Runner (Kaçan) Verisi: {len(df_runner):,} satır")
    print(f"Hunter (Avcı) Verisi:   {len(df_hunter):,} satır\n")

    # -------------------------------------------------------------
    # 2. RUNNER BEYNİ (KAÇAN / HAYATTA KALAN)
    # -------------------------------------------------------------
    print("="*60)
    print("=== 2. RUNNER BOTU EĞİTİLİYOR (KAÇMA & GÖREV ODAKLI) ===")
    print("="*60)

    runner_features = [
        "vel", "vel_y", "stam", "hp_state", "grounded", "obs_height", "can_vault", "has_item",
        "ray_left", "ray_front_left", "ray_front", "ray_front_right", "ray_right",
        "noise_dist", "noise_ang", "noise_age",
        "threat_dist", "threat_ang", "altar_dist", "altar_ang", "gate_dist", "gate_ang"
    ]
    # Runner aksiyonları: 0: Walk/Idle, 1: Sprint, 2: Jump, 3: Interact, 4: Ability
    # Eğer yanlışlıkla attack etiketi varsa 0'a çekelim
    df_runner["action_label"] = df_runner["action_label"].apply(lambda x: 0 if x == 5 else x)

    X_run = df_runner[runner_features]
    y_run = df_runner["action_label"]

    X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(
        X_run, y_run, test_size=0.2, random_state=42, stratify=y_run
    )

    rf_runner = RandomForestClassifier(
        n_estimators=100,
        max_depth=18,
        min_samples_split=10,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=42
    )
    rf_runner.fit(X_train_r, y_train_r)

    y_pred_r = rf_runner.predict(X_test_r)
    acc_r = accuracy_score(y_test_r, y_pred_r)
    f1_r = f1_score(y_test_r, y_pred_r, average="weighted")
    print(f"Runner Modeli Test Doğruluğu: %{acc_r*100:.2f} | Ağırlıklı F1: {f1_r:.4f}")

    runner_labels = ["Idle/Walk", "Sprint", "Jump", "Interact", "Ability"]
    print("\nRunner Sınıflandırma Raporu:")
    print(classification_report(y_test_r, y_pred_r, target_names=runner_labels, digits=4))

    # Runner ONNX Çıktısı
    type_r = [('float_input', FloatTensorType([None, len(runner_features)]))]
    onx_r = convert_sklearn(rf_runner, initial_types=type_r, target_opset=12)
    path_onx_r = os.path.join(MODEL_SAVE_DIR, "runner_bot_brain.onnx")
    with open(path_onx_r, "wb") as f:
        f.write(onx_r.SerializeToString())
    print(f" -> Runner ONNX Modeli Kaydedildi: {path_onx_r}\n")

    # -------------------------------------------------------------
    # 3. HUNTER BEYNİ (AVCI / CANAVAR)
    # -------------------------------------------------------------
    print("="*60)
    print("=== 3. HUNTER BOTU EĞİTİLİYOR (EKOLOKASYON & AV ODAKLI) ===")
    print("="*60)

    hunter_features = [
        "vel", "vel_y", "stam", "grounded", "obs_height", "can_vault",
        "ray_left", "ray_front_left", "ray_front", "ray_front_right", "ray_right",
        "noise_dist", "noise_ang", "noise_age",
        "prey_dist", "prey_ang", "altar_dist", "altar_ang"
    ]
    # Hunter aksiyonları: 0: Walk/Idle, 1: Sprint, 2: Jump, 4: Ability, 5: Attack
    # Hunter'da interact olmaz, interact varsa 0 yapalım
    df_hunter["action_label"] = df_hunter["action_label"].apply(lambda x: 0 if x == 3 else x)

    X_hunt = df_hunter[hunter_features]
    y_hunt = df_hunter["action_label"]

    X_train_h, X_test_h, y_train_h, y_test_h = train_test_split(
        X_hunt, y_hunt, test_size=0.2, random_state=42, stratify=y_hunt
    )

    rf_hunter = RandomForestClassifier(
        n_estimators=100,
        max_depth=16,
        min_samples_split=10,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=42
    )
    rf_hunter.fit(X_train_h, y_train_h)

    y_pred_h = rf_hunter.predict(X_test_h)
    acc_h = accuracy_score(y_test_h, y_pred_h)
    f1_h = f1_score(y_test_h, y_pred_h, average="weighted")
    print(f"Hunter Modeli Test Doğruluğu: %{acc_h*100:.2f} | Ağırlıklı F1: {f1_h:.4f}")

    # Hunter aksiyonları (Interact hariç)
    unique_h_classes = sorted(y_hunt.unique())
    hunter_label_map = {0: "Idle/Walk", 1: "Sprint", 2: "Jump", 4: "Ability", 5: "Attack"}
    hunter_target_names = [hunter_label_map[c] for c in unique_h_classes]

    print("\nHunter Sınıflandırma Raporu:")
    print(classification_report(y_test_h, y_pred_h, target_names=hunter_target_names, digits=4))

    # Hunter ONNX Çıktısı
    type_h = [('float_input', FloatTensorType([None, len(hunter_features)]))]
    onx_h = convert_sklearn(rf_hunter, initial_types=type_h, target_opset=12)
    path_onx_h = os.path.join(MODEL_SAVE_DIR, "hunter_bot_brain.onnx")
    with open(path_onx_h, "wb") as f:
        f.write(onx_h.SerializeToString())
    print(f" -> Hunter ONNX Modeli Kaydedildi: {path_onx_h}\n")

    # -------------------------------------------------------------
    # 4. GÖRSEL KARŞILAŞTIRMA GRAFİĞİ (RUNNER VS HUNTER)
    # -------------------------------------------------------------
    plt.figure(figsize=(10, 5))
    metrics_df = pd.DataFrame([
        {"Rol": "Runner (Kaçan)", "Doğruluk (%)": acc_r * 100, "F1-Score (%)": f1_r * 100},
        {"Rol": "Hunter (Avcı)", "Doğruluk (%)": acc_h * 100, "F1-Score (%)": f1_h * 100}
    ])
    
    x = np.arange(2)
    w = 0.35
    plt.bar(x - w/2, metrics_df["Doğruluk (%)"], width=w, label="Doğruluk (Accuracy %)", color="#3498db")
    plt.bar(x + w/2, metrics_df["F1-Score (%)"], width=w, label="Ağırlıklı F1-Score (%)", color="#e74c3c")
    
    plt.xticks(x, metrics_df["Rol"], fontsize=11, fontweight="bold")
    plt.ylabel("Başarım Oranı (%)")
    plt.ylim(0, 105)
    plt.title("Echophobia - İki Ayrı Bot Rolü Başarım Karşılaştırması", fontsize=12, fontweight="bold")
    plt.legend()
    plt.grid(axis="y", linestyle="--", alpha=0.7)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "runner_vs_hunter_performance.png"), dpi=300)
    plt.close()

    print("[BAŞARILI] İki ayrı bot beyni eğitildi, ONNX modelleri ve raporları hazırlandı!")

if __name__ == "__main__":
    train_dual_role_brains()
