"""
Echophobia Telemetri - Model Eğitimi, Benchmark ve Görselleştirme Pipeline
Hocanın Müfredatındaki Modelleri Yarıştırır:
1. Decision Tree (Karar Ağacı)
2. Random Forest (Bagging Topluluğu)
3. AdaBoost (Adaptive Boosting)
4. Gradient Boosting (HistGradientBoosting / Boosting Mantığı)

Metrikler:
- Doğruluk (Accuracy)
- F1-Score (Macro & Weighted)
- Eğitim Süresi (Training Time)
- Çıkarım Süresi (Inference Latency @ ms)
- Öznitelik Önem Düzeyleri (Feature Importance)
"""

import os
import time
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

DATA_PATH = r"C:\Users\tanca\OneDrive\Belgeler\GitHub\Echophobia_Data_Mining\data\processed\echophobia_clean_dataset.parquet"
OUTPUT_DIR = r"C:\Users\tanca\OneDrive\Belgeler\GitHub\Echophobia_Data_Mining\model_results"
MODEL_SAVE_DIR = r"C:\Users\tanca\OneDrive\Belgeler\GitHub\Echophobia_Data_Mining\trained_models"

def run_benchmark():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(MODEL_SAVE_DIR, exist_ok=True)

    print("=== 1. VERİ SETİ YÜKLENİYOR ===")
    df = pd.read_parquet(DATA_PATH)
    print(f"Toplam Satır: {len(df):,}")

    feature_cols = [c for c in df.columns if c != "action_label"]
    X = df[feature_cols]
    y = df["action_label"]

    # Stratified Train-Test Split (%80 Eğitim, %20 Test)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Eğitim Seti: {len(X_train):,} satır | Test Seti: {len(X_test):,} satır\n")

    # Modeller Sözlüğü
    models = {
        "Decision Tree": DecisionTreeClassifier(
            max_depth=12,
            min_samples_split=20,
            class_weight="balanced",
            random_state=42
        ),
        "Random Forest (Bagging)": RandomForestClassifier(
            n_estimators=100,
            max_depth=16,
            min_samples_split=20,
            class_weight="balanced",
            n_jobs=-1,
            random_state=42
        ),
        "AdaBoost": AdaBoostClassifier(
            estimator=DecisionTreeClassifier(max_depth=4, class_weight="balanced"),
            n_estimators=50,
            learning_rate=0.8,
            random_state=42
        ),
        "Gradient Boosting": HistGradientBoostingClassifier(
            max_iter=100,
            max_depth=10,
            learning_rate=0.1,
            class_weight="balanced",
            random_state=42
        )
    }

    benchmark_results = []
    trained_models = {}

    print("=== 2. MODELLERİN EĞİTİMİ VE YARIŞTIRILMASI ===")
    for name, model in models.items():
        print(f"\n---> Model Eğitiliyor: {name} ...")
        t0 = time.time()
        model.fit(X_train, y_train)
        train_time = time.time() - t0

        # Çıkarım (Inference) Testi
        t_inf0 = time.time()
        y_pred = model.predict(X_test)
        inf_time = (time.time() - t_inf0) / len(X_test) * 1000  # ms cinsinden tekil tahmin

        acc = accuracy_score(y_test, y_pred)
        f1_weighted = f1_score(y_test, y_pred, average="weighted")
        f1_macro = f1_score(y_test, y_pred, average="macro")

        print(f"  [Tamamlandı] Süre: {train_time:.2f}s | Doğruluk: %{acc*100:.2f} | F1 (Weighted): {f1_weighted:.4f}")

        benchmark_results.append({
            "Model": name,
            "Accuracy": acc,
            "F1_Weighted": f1_weighted,
            "F1_Macro": f1_macro,
            "Train_Time_sec": train_time,
            "Inference_Latency_ms": inf_time
        })
        trained_models[name] = model

        # Modeli Diske Kaydet
        safe_name = name.lower().replace(" ", "_").replace("(", "").replace(")", "")
        joblib.dump(model, os.path.join(MODEL_SAVE_DIR, f"{safe_name}.pkl"))

    # 3. Sonuç Tablosunu Oluştur
    df_results = pd.DataFrame(benchmark_results)
    df_results.to_csv(os.path.join(OUTPUT_DIR, "model_benchmark_results.csv"), index=False, encoding="utf-8-sig")

    print("\n" + "="*70)
    print("=== MODEL YARIŞMASI (BENCHMARK) SONUÇ TABLOSU ===")
    print("="*70)
    print(df_results.to_string(index=False))

    # 4. Grafikler ve Görselleştirmeler
    print("\n=== 3. HOCA İÇİN GÖRSEL GRAFİKLER ÜRETİLİYOR ===")
    
    # Grafik 1: Model Karşılaştırma Bar Grafiği
    plt.figure(figsize=(10, 5))
    bar_width = 0.35
    x_indices = np.arange(len(df_results))
    
    plt.bar(x_indices - bar_width/2, df_results["Accuracy"] * 100, width=bar_width, label="Accuracy (%)", color="#1f77b4")
    plt.bar(x_indices + bar_width/2, df_results["F1_Weighted"] * 100, width=bar_width, label="F1-Weighted (%)", color="#ff7f0e")
    
    plt.xticks(x_indices, df_results["Model"], rotation=15, ha="right", fontsize=10)
    plt.ylabel("Başarı Oranı (%)")
    plt.title("Echophobia Oyuncu Aksiyon Kestirimi - Model Karşılaştırması", fontsize=12, fontweight="bold")
    plt.ylim(0, 105)
    plt.legend()
    plt.grid(axis="y", linestyle="--", alpha=0.7)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "model_comparison_chart.png"), dpi=300)
    plt.close()
    print(" -> Kaydedildi: model_comparison_chart.png")

    # Grafik 2: Random Forest Öznitelik Önem Düzeyleri (Feature Importances)
    rf_model = trained_models["Random Forest (Bagging)"]
    importances = rf_model.feature_importances_
    indices = np.argsort(importances)[::-1][:15]

    plt.figure(figsize=(10, 6))
    sns.barplot(x=importances[indices], y=[feature_cols[i] for i in indices], palette="viridis")
    plt.title("Random Forest - En Belirleyici İlk 15 Öznitelik (Feature Importance)", fontsize=12, fontweight="bold")
    plt.xlabel("Göreceli Önem Düzeyi")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "feature_importance_rf.png"), dpi=300)
    plt.close()
    print(" -> Kaydedildi: feature_importance_rf.png")

    # Grafik 3: En Başarılı Modelin Karmaşıklık Matrisi (Confusion Matrix)
    best_model_name = df_results.sort_values(by="F1_Weighted", ascending=False).iloc[0]["Model"]
    best_model = trained_models[best_model_name]
    y_pred_best = best_model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred_best, normalize="true")

    action_labels = ["Idle/Walk", "Sprint", "Jump", "Interact", "Ability", "Attack"]
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues", xticklabels=action_labels, yticklabels=action_labels)
    plt.title(f"Normalize Karmaşıklık Matrisi ({best_model_name})", fontsize=12, fontweight="bold")
    plt.xlabel("Tahmin Edilen Aksiyon")
    plt.ylabel("Gerçek İnsan Aksiyonu")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "confusion_matrix.png"), dpi=300)
    plt.close()
    print(" -> Kaydedildi: confusion_matrix.png")

    print("\n[BAŞARILI] Tüm modeller eğitildi, kaydedildi ve görsel raporlar hazırlandı!")

if __name__ == "__main__":
    run_benchmark()
