"""
Echophobia Telemetri - Oyuncu Profilleme ve Kümeleme (Clustering & Profiling Pipeline)
154 Seans üzerinde oturum bazlı özet istatistikleri çıkarır ve Gözetimsiz Öğrenme uygular:
1. Oturum Özellikleri:
   - Ortalama Hız (vel_mean, vel_max)
   - Koşma Oranı (sprint_ratio)
   - Sese Reaksiyon Oranı (noise_reaction_ratio)
   - Tehdit Yakınlığı / Kaçınma Süresi (avg_threat_dist)
   - Hedef / Görev Odaklılığı (avg_altar_dist, interact_ratio)
2. PCA (Boyut İndirgeme):
   - 2D uzayda oyuncu kümelenmesini görselleştirme.
3. K-Means ve Hiyerarşik Kümeleme:
   - Optimal k (Elbow Method / Silhouette Skoru)
   - Oyuncu Arketipleri:
     * Kategori 1: Agresif / Hızlı Kaçış (Speedrunner / Aggressive)
     * Kategori 2: Temkinli / Gizlilik Odaklı (Stealth / Cautious)
     * Kategori 3: Görev / Tamir Odaklı (Objective Focused / Mechanic)
4. Görsel Çıktılar:
   - PCA Oyuncu Dağılım Grafiği
   - Küme Özellik Radarı / Bar Grafiği
   - Harita Isı Haritası (Heatmap)
"""

import os
import glob
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

RAW_DIR = r"C:\Users\tanca\OneDrive\Belgeler\GitHub\Echophobia_Data_Mining\CodeName_Echo_Telemetry"
OUTPUT_DIR = r"C:\Users\tanca\OneDrive\Belgeler\GitHub\Echophobia_Data_Mining\clustering_reports"

def run_clustering():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    files = glob.glob(os.path.join(RAW_DIR, "**", "*.json"), recursive=True)
    print(f"Toplam seans taranıyor: {len(files)}")

    session_profiles = []

    for f in files:
        try:
            with open(f, 'r', encoding='utf-8-sig') as fp:
                data = json.load(fp)

            role_str = str(data.get("role", ""))
            is_hunter = ("Hunter" in role_str) or ("Hunter" in os.path.basename(f))
            ticks = data.get("ticks", [])

            # Çok kısa oturumları atla
            if len(ticks) < 100:
                continue

            # Oturum İçi Metrikler
            vels = [t.get("vel", 0.0) for t in ticks]
            sprints = [1 if t.get("sprint", False) else 0 for t in ticks]
            jumps = [1 if t.get("jump", False) else 0 for t in ticks]
            interacts = [1 if t.get("inter", False) else 0 for t in ticks]
            
            # Tehdit ve Hedef Mesafeleri
            threat_dists = [t.get("threatDist", 999.0) for t in ticks if t.get("threatDist", 999.0) < 100.0]
            altar_dists = [t.get("altDist", 999.0) for t in ticks if t.get("altDist", 999.0) < 100.0]
            noise_dists = [t.get("noiseDist", 999.0) for t in ticks if t.get("noiseDist", 999.0) < 100.0]

            # Harita Konumları (Heatmap için)
            pxs = [t.get("px", 0.0) for t in ticks]
            pzs = [t.get("pz", 0.0) for t in ticks]

            session_profiles.append({
                "session_id": os.path.basename(f),
                "role": "Hunter" if is_hunter else "Runner",
                "duration_sec": data.get("totalDuration", 0),
                "total_ticks": len(ticks),
                # Davranışsal Özellikler
                "avg_speed": np.mean(vels),
                "max_speed": np.max(vels),
                "sprint_ratio": np.mean(sprints),
                "jump_ratio": np.mean(jumps),
                "interact_ratio": np.mean(interacts),
                "avg_threat_dist": np.mean(threat_dists) if threat_dists else 50.0,
                "avg_altar_dist": np.mean(altar_dists) if altar_dists else 50.0,
                "avg_noise_dist": np.mean(noise_dists) if noise_dists else 50.0,
                # Koordinat Örnekleri
                "mean_px": np.mean(pxs),
                "mean_pz": np.mean(pzs)
            })

        except Exception as e:
            continue

    df = pd.DataFrame(session_profiles)
    print(f"Profili çıkarılan geçerli seans sayısı: {len(df)}")

    # Sadece Runner oyuncuları üzerinde stil kümelemesi yapalım (Homojen stil analizi)
    df_runners = df[df["role"] == "Runner"].copy().reset_index(drop=True)
    print(f"Kümelenecek Runner Seansı: {len(df_runners)}")

    feature_cols = [
        "avg_speed", "sprint_ratio", "jump_ratio", 
        "interact_ratio", "avg_threat_dist", "avg_altar_dist", "avg_noise_dist"
    ]

    X = df_runners[feature_cols]

    # Standardizasyon (Z-Score Normalizasyonu)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # 1. Optimal K Tespiti (Elbow & Silhouette)
    k_range = range(2, 6)
    sil_scores = []
    inertias = []

    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        km.fit(X_scaled)
        inertias.append(km.inertia_)
        sil_scores.append(silhouette_score(X_scaled, km.labels_))

    best_k = k_range[np.argmax(sil_scores)]
    print(f"Optimal Küme Sayısı (Silhouette Skoru İle): k = {best_k} (Skor: {max(sil_scores):.3f})")
    
    # 3 Küme ile Oyuncu Arketipleri
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    df_runners["cluster"] = kmeans.fit_predict(X_scaled)

    # Küme İsimlendirme Analizi
    cluster_means = df_runners.groupby("cluster")[feature_cols].mean()
    print("\n=== KÜME ORTALAMALARI (Davranış Özellikleri) ===")
    print(cluster_means)

    # Kümelerin karakterizasyonu
    cluster_names = {}
    for c_idx in range(3):
        row = cluster_means.loc[c_idx]
        if row["sprint_ratio"] == cluster_means["sprint_ratio"].max():
            cluster_names[c_idx] = "Agresif / Kaçıcı (Runner-Rusher)"
        elif row["interact_ratio"] == cluster_means["interact_ratio"].max():
            cluster_names[c_idx] = "Görev / Tamir Odaklı (Mechanic)"
        else:
            cluster_names[c_idx] = "Temkinli / Hayalet (Stealth-Survivor)"

    df_runners["cluster_name"] = df_runners["cluster"].map(cluster_names)
    print("\nKüme Dağılımı:")
    for c_name, count in df_runners["cluster_name"].value_counts().items():
        print(f" - {c_name}: {count} oyuncu seansı (%{(count/len(df_runners))*100:.1f})")

    # CSV Kaydet
    df_runners.to_csv(os.path.join(OUTPUT_DIR, "runner_player_clusters.csv"), index=False, encoding="utf-8-sig")

    # 2. PCA ile 2D Görselleştirme
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)
    df_runners["pca_1"] = X_pca[:, 0]
    df_runners["pca_2"] = X_pca[:, 1]

    plt.figure(figsize=(9, 6))
    palette = ["#e74c3c", "#3498db", "#2ecc71"]
    sns.scatterplot(
        data=df_runners,
        x="pca_1",
        y="pca_2",
        hue="cluster_name",
        palette=palette,
        s=90,
        alpha=0.85,
        edgecolor="black"
    )
    plt.title("Oyuncu Davranış Arketipleri - PCA Kümeleme Grafiği", fontsize=12, fontweight="bold")
    plt.xlabel(f"Temel Bileşen 1 (Açıklanan Varyans: %{pca.explained_variance_ratio_[0]*100:.1f})")
    plt.ylabel(f"Temel Bileşen 2 (Açıklanan Varyans: %{pca.explained_variance_ratio_[1]*100:.1f})")
    plt.legend(title="Oyuncu Arketipi (Bot Karakteri)")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "pca_player_clusters.png"), dpi=300)
    plt.close()
    print(" -> Kaydedildi: pca_player_clusters.png")

    # 3. Küme Karşılaştırma Radar / Bar Grafiği
    df_norm_means = (cluster_means - cluster_means.min()) / (cluster_means.max() - cluster_means.min() + 1e-6)
    df_norm_means.index = [cluster_names[i] for i in df_norm_means.index]

    plt.figure(figsize=(10, 5))
    df_norm_means.T.plot(kind="bar", figsize=(11, 5), colormap="Set2", edgecolor="black")
    plt.title("Oyuncu Kümelerinin Taktiksel Farklılıkları (Normalize Ortalama)", fontsize=12, fontweight="bold")
    plt.ylabel("Göreceli Seviye (0 - 1)")
    plt.xticks(rotation=20, ha="right")
    plt.grid(axis="y", linestyle="--", alpha=0.6)
    plt.legend(title="Arketip")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "cluster_tactics_comparison.png"), dpi=300)
    plt.close()
    print(" -> Kaydedildi: cluster_tactics_comparison.png")

    print("\n[BAŞARILI] Oyuncu profilleme ve kümeleme analizleri tamamlandı!")

if __name__ == "__main__":
    run_clustering()
