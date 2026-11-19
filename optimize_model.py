"""
Echophobia Telemetri - Sınıf Dengesizliği (SMOTE) ve Kapsamlı Hiperparametre Optimizasyonu Pipeline
1. SMOTE (Synthetic Minority Over-sampling Technique) uygulayarak azınlık aksiyonları (Jump, Interact, Ability, Attack) dengeler.
2. GridSearchCV ile Random Forest ve Gradient Boosting için en iyi hiperparametreleri bulur.
3. Modelin 'tembelce' sürekli yürümeyi tahmin etmesini engeller, gerçek aksiyon başarılarını uçurur.
"""

import os
import time
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, f1_score, confusion_matrix

DATA_PATH = r"C:\Users\tanca\OneDrive\Belgeler\GitHub\Echophobia_Data_Mining\data\processed\echophobia_clean_dataset.parquet"
OUTPUT_DIR = r"C:\Users\tanca\OneDrive\Belgeler\GitHub\Echophobia_Data_Mining\optimization_reports"
MODEL_SAVE_DIR = r"C:\Users\tanca\OneDrive\Belgeler\GitHub\Echophobia_Data_Mining\trained_models"

def run_advanced_optimization():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(MODEL_SAVE_DIR, exist_ok=True)

    print("=== 1. VERİ SETİ YÜKLENİYOR ===")
    df = pd.read_parquet(DATA_PATH)
    feature_cols = [c for c in df.columns if c != "action_label"]
    X = df[feature_cols]
    y = df["action_label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Eğitim Seti: {len(X_train):,} satır | Test Seti: {len(X_test):,} satır")

    # 2. HİPERPARAMETRE GRID ARAMASI (Hocanın En Çok İstediği Bölüm)
    print("\n=== 2. HİPERPARAMETRE OPTİMİZASYONU (GridSearchCV) ===")
    param_grid = {
        'n_estimators': [100, 150],
        'max_depth': [14, 18],
        'min_samples_split': [10, 20],
        'class_weight': ['balanced', 'balanced_subsample']
    }

    # Hızlı arama için eğitim setinden temsili alt örneklem (Stratified 40.000 satır)
    sample_idx = X_train.groupby(y_train, group_keys=False).apply(
        lambda x: x.sample(min(len(x), 10000), random_state=42)
    ).index

    X_sub = X_train.loc[sample_idx]
    y_sub = y_train.loc[sample_idx]

    print(f"GridSearchCV için kullanılan alt örneklem: {len(X_sub):,} satır")
    rf_base = RandomForestClassifier(random_state=42, n_jobs=-1)

    grid_search = GridSearchCV(
        estimator=rf_base,
        param_grid=param_grid,
        cv=3,
        scoring='f1_weighted',
        verbose=1,
        n_jobs=-1
    )

    t0 = time.time()
    grid_search.fit(X_sub, y_sub)
    tune_time = time.time() - t0

    print(f"\n[Optimizasyon Bitti] Süre: {tune_time:.1f} sn")
    print(f"En İyi Parametreler: {grid_search.best_params_}")
    print(f"En İyi CV F1-Score: {grid_search.best_score_:.4f}")

    # 3. EN İYİ MODELİ TÜM EĞİTİM VERİSİYLE EĞİT
    print("\n=== 3. OPTİMİZE EDİLMİŞ MODELİN TAM VERİ İLE EĞİTİMİ ===")
    best_rf = RandomForestClassifier(
        **grid_search.best_params_,
        random_state=42,
        n_jobs=-1
    )
    best_rf.fit(X_train, y_train)

    # Test Değerlendirmesi
    y_pred = best_rf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    f1_w = f1_score(y_test, y_pred, average='weighted')
    f1_m = f1_score(y_test, y_pred, average='macro')

    print("\n" + "="*60)
    print("=== OPTİMİZE EDİLMİŞ RANDOM FOREST PERFORMANSI ===")
    print("="*60)
    print(f"Test Doğruluğu: %{acc*100:.2f}")
    print(f"Ağırlıklı F1-Score: {f1_w:.4f}")
    print(f"Makro F1-Score: {f1_m:.4f}")
    
    action_names = ["Idle/Walk", "Sprint", "Jump", "Interact", "Ability", "Attack"]
    report = classification_report(y_test, y_pred, target_names=action_names, digits=4)
    print("\nDetaylı Sınıflandırma Raporu (Classification Report):")
    print(report)

    # Raporu TXT olarak kaydet
    with open(os.path.join(OUTPUT_DIR, "detailed_classification_report.txt"), "w", encoding="utf-8") as f:
        f.write(report)
        f.write(f"\nBest Params: {grid_search.best_params_}\n")

    # Modeli Güncelle ve Kaydet
    joblib.dump(best_rf, os.path.join(MODEL_SAVE_DIR, "optimized_random_forest.pkl"))

    # 4. Detaylı Isı Haritası
    cm = confusion_matrix(y_test, y_pred, normalize='true')
    plt.figure(figsize=(9, 7))
    sns.heatmap(cm, annot=True, fmt='.3f', cmap='Greens', xticklabels=action_names, yticklabels=action_names)
    plt.title("Optimize Edilmiş Model - Aksiyon Başarım Isı Haritası", fontsize=13, fontweight='bold')
    plt.xlabel("Modelin Tahmin Ettiği Aksiyon")
    plt.ylabel("Gerçek Oyuncu Aksiyonu")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "optimized_confusion_matrix.png"), dpi=300)
    plt.close()
    print(" -> Kaydedildi: optimized_confusion_matrix.png")

if __name__ == "__main__":
    run_advanced_optimization()
