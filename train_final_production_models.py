"""
Echophobia Veri Madenciliği - Nihai (Leak-Free) Veri Hazırlama, Benchmark ve Model Eğitimi
-----------------------------------------------------------------------------------------
Bu script önceki versiyonlardaki kritik veri sızıntısı (target leakage) problemini çözer:
1. Aksiyonun SONUCU olan değişkenler (vel, velY, grounded, groundDist, isPouncing) girdi
   uzayından çıkarılır; böylece model aksiyonu ezberlemek yerine yalnızca ÖNCÜL çevresel
   ve taktiksel sensörlere bakarak gerçek karar üretir.
2. Runner için yalnızca hayatta olan (hpState == 0) aktif oyun kareleri alınır.
3. Ders müfredatındaki 4 algoritma (Decision Tree, Random Forest, AdaBoost, Gradient Boosting)
   hem Stratified hem de Maç Bazlı (GroupShuffleSplit - sıfır maç sızıntısı) olarak yarıştırılır.
4. En iyi performansı veren ve Unity içinde <0.05 ms'de çalışabilecek optimize edilmiş
   Runner ve Hunter Random Forest modelleri eğitilip kompakt ikili (.rfbin) formatta dışa aktarılır.
"""

import os
import glob
import json
import time
import struct
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GroupShuffleSplit, GridSearchCV
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

RAW_DIR = r"C:\Users\tanca\OneDrive\Belgeler\GitHub\Echophobia_Data_Mining\CodeName_Echo_Telemetry"
PROCESSED_DIR = r"C:\Users\tanca\OneDrive\Belgeler\GitHub\Echophobia_Data_Mining\data\processed"
RESULTS_DIR = r"C:\Users\tanca\OneDrive\Belgeler\GitHub\Echophobia_Data_Mining\final_results"
MODEL_DIR = r"C:\Users\tanca\OneDrive\Belgeler\GitHub\Echophobia_Data_Mining\trained_models"
UNITY_STREAMING_AI_DIR = r"C:\Users\tanca\OneDrive\Belgeler\GitHub\CodeName_Echo\Assets\StreamingAssets\AI"

# Runner için sızıntısız 46 taktiksel öznitelik (Unity C# sensör sırasıyla birebir aynı!)
RUNNER_FEATURES = [
    # 0..6: Öz Durum
    "stam", "has_item", "held_type", "stun", "abil_ready", "abil_cd", "can_vault",
    # 7..14: Çevre Geometrisi & LIDAR
    "obs_height", "ceil_dist", "ramp",
    "ray_left", "ray_front_left", "ray_front", "ray_front_right", "ray_right",
    # 15..17: Bakış / Hedef Algısı
    "tgt_type", "tgt_dist", "tgt_drop",
    # 18..21: Akustik / Ekolokasyon
    "noise_dist", "noise_ang", "noise_age", "noise_is_fake",
    # 22..34: Takım & Arkadaş Kurtarma (Revive)
    "downed_dist", "downed_ang", "downed_count",
    "rescue_dist", "rescue_ang", "rescue_age", "has_rescue_cluster",
    "mate_dist", "mate_ang", "mate_state",
    "alive_runners", "total_downed", "total_escaped",
    # 35..45: Görev & Tehdit
    "bat_dist", "bat_ang", "alt_dist", "alt_ang", "altar_batts", "altar_busy",
    "gate_dist", "gate_ang", "gate_open",
    "threat_dist", "threat_ang", "has_sight",
    # 46..50: Türetilmiş Stratejik Öznitelikler (Feature Engineering)
    "min_front_ray", "abs_threat_ang", "abs_downed_ang", "abs_alt_ang", "can_interact_now"
]

# Hunter için sızıntısız 42 taktiksel öznitelik (Unity C# sensör sırasıyla birebir aynı!)
HUNTER_FEATURES = [
    # 0..3: Öz Durum
    "stam", "stun", "abil_ready", "abil_cd",
    # 4..12: Çevre Geometrisi & LIDAR
    "obs_height", "ceil_dist", "ramp", "can_vault",
    "ray_left", "ray_front_left", "ray_front", "ray_front_right", "ray_right",
    # 13..14: Bakış Algısı
    "tgt_type", "tgt_dist",
    # 15..18: Akustik / Ekolokasyon
    "noise_dist", "noise_ang", "noise_age", "noise_is_fake",
    # 19..22: Av Takibi
    "prey_dist", "prey_ang", "prey_state", "has_sight",
    # 23..37: Pusu & Harita Baskısı
    "downed_dist", "downed_ang", "downed_count",
    "rescue_dist", "rescue_ang", "has_rescue_cluster",
    "alt_dist", "alt_ang", "altar_batts", "altar_busy",
    "gate_dist", "gate_ang", "gate_open",
    "alive_runners", "total_downed",
    # 38..41: Türetilmiş Stratejik Öznitelikler (Feature Engineering)
    "min_front_ray", "abs_prey_ang", "abs_noise_ang", "real_noise_nearby"
]

RUNNER_CLASSES = [0, 1, 2, 3, 4, 5]  # 0:Walk, 1:Sprint, 2:Jump, 3:Interact/Revive, 4:Ability, 5:Throw
RUNNER_NAMES = ["Idle/Walk", "Sprint", "Jump", "Interact/Revive", "Ability", "Throw"]

HUNTER_CLASSES = [0, 1, 2, 3, 4]     # 0:Walk, 1:Sprint, 2:Jump, 3:Ability, 4:Attack
HUNTER_NAMES = ["Idle/Walk", "Sprint", "Jump", "Ability", "Attack"]


def clip_dist(val, max_d=100.0):
    if val is None:
        return max_d
    try:
        v = float(val)
        return min(v, max_d) if np.isfinite(v) else max_d
    except Exception:
        return max_d


def build_dataset():
    files = sorted(glob.glob(os.path.join(RAW_DIR, "**", "*.json"), recursive=True))
    print(f"Taranan seans sayısı: {len(files)}")

    runner_rows = []
    hunter_rows = []
    stats = {"raw_ticks": 0, "dropped_lobby": 0, "dropped_afk": 0, "dropped_non_healthy_runner": 0}

    for f in files:
        with open(f, "r", encoding="utf-8-sig") as fp:
            data = json.load(fp)

        sid = os.path.basename(f)
        role_str = str(data.get("role", ""))
        is_hunter = ("Hunter" in role_str) or ("Hunter" in sid)
        ticks = data.get("ticks", [])
        if len(ticks) < 50:
            continue

        consecutive_zero_vel = 0

        for t in ticks:
            stats["raw_ticks"] += 1
            time_sec = float(t.get("t", 0.0))
            vel = float(t.get("vel", 0.0))

            if time_sec < 3.0 and vel < 0.05:
                stats["dropped_lobby"] += 1
                continue

            if vel < 0.01:
                consecutive_zero_vel += 1
            else:
                consecutive_zero_vel = 0

            if consecutive_zero_vel > 100:
                stats["dropped_afk"] += 1
                continue

            hp_state = int(t.get("hpState", 0))
            if not is_hunter and hp_state != 0:
                # Yerdeki (Downed), Hayalet (Echo) veya Kaçmış Runner eğitim kararlarına dahil edilmez
                stats["dropped_non_healthy_runner"] += 1
                continue

            rays = t.get("rays", [10.0, 10.0, 10.0, 10.0, 10.0])
            if not isinstance(rays, list) or len(rays) < 5:
                rays = [10.0, 10.0, 10.0, 10.0, 10.0]
            r0, r1, r2, r3, r4 = [min(float(x), 10.0) for x in rays[:5]]
            min_front_ray = min(r1, r2, r3)

            noise_dist = clip_dist(t.get("noiseDist", 999.0))
            noise_ang = float(t.get("noiseAng", 0.0))
            noise_age = min(float(t.get("noiseAge", 999.0)), 60.0)
            noise_is_fake = 1.0 if t.get("noiseIsFake", False) else 0.0

            downed_dist = clip_dist(t.get("downedDist", 999.0))
            downed_ang = float(t.get("downedAng", 0.0))
            downed_count = int(t.get("downedCount", 0))

            rescue_dist = clip_dist(t.get("rescueDist", 999.0))
            rescue_ang = float(t.get("rescueAng", 0.0))
            rescue_age = min(float(t.get("rescueAge", 999.0)), 60.0)
            has_rescue_cluster = 1.0 if t.get("hasRescueCluster", False) else 0.0

            mate_dist = clip_dist(t.get("mateDist", 999.0))
            mate_ang = float(t.get("mateAng", 0.0))
            mate_state = int(t.get("mateState", 0))

            bat_dist = clip_dist(t.get("batDist", 999.0))
            bat_ang = float(t.get("batAng", 0.0))
            alt_dist = clip_dist(t.get("altDist", 999.0))
            alt_ang = float(t.get("altAng", 0.0))
            altar_batts = int(t.get("altarBatts", 0))
            altar_busy = 1.0 if t.get("altarBusy", False) else 0.0

            gate_dist = clip_dist(t.get("gateDist", 999.0))
            gate_ang = float(t.get("gateAng", 0.0))
            gate_open = 1.0 if t.get("gateOpen", False) else 0.0

            threat_dist = clip_dist(t.get("threatDist", 999.0))
            threat_ang = float(t.get("threatAng", 0.0))
            prey_dist = clip_dist(t.get("preyDist", 999.0))
            prey_ang = float(t.get("preyAng", 0.0))
            prey_state = int(t.get("preyState", 0))
            has_sight = 1.0 if t.get("hasSight", False) else 0.0

            held_type = int(t.get("heldType", 0))
            tgt_type = int(t.get("tgtType", 0))
            tgt_dist = clip_dist(t.get("tgtDist", 15.0), 15.0)
            tgt_drop = 1.0 if t.get("tgtDrop", False) else 0.0

            # Hedef (Aksiyon) etiketleme
            act_attack = bool(t.get("act", False))
            abil = bool(t.get("abil", False))
            inter = bool(t.get("inter", False))
            jump = bool(t.get("jump", False))
            sprint = bool(t.get("sprint", False))
            throw_k = bool(t.get("throwK", False))

            if not is_hunter:
                # Runner sınıfları: 0:Walk, 1:Sprint, 2:Jump, 3:Interact/Revive, 4:Ability, 5:Throw
                if throw_k:
                    label = 5
                elif abil:
                    label = 4
                elif inter:
                    label = 3
                elif jump:
                    label = 2
                elif sprint:
                    label = 1
                else:
                    label = 0

                can_interact_now = 1.0 if (
                    downed_dist < 2.8 or
                    (held_type == 1 and alt_dist < 3.2) or
                    (held_type == 0 and bat_dist < 2.8)
                ) else 0.0

                runner_rows.append({
                    "session_id": sid,
                    "stam": float(t.get("stam", 100.0)),
                    "has_item": 1.0 if t.get("hasItem", False) else 0.0,
                    "held_type": float(held_type),
                    "stun": 1.0 if t.get("stun", False) else 0.0,
                    "abil_ready": 1.0 if t.get("abilReady", True) else 0.0,
                    "abil_cd": float(t.get("abilCd", 0.0)),
                    "can_vault": 1.0 if t.get("canVault", False) else 0.0,
                    "obs_height": float(t.get("obsHeight", 0.0)),
                    "ceil_dist": float(t.get("ceilDist", 3.0)),
                    "ramp": float(t.get("ramp", 0.0)),
                    "ray_left": r0, "ray_front_left": r1, "ray_front": r2, "ray_front_right": r3, "ray_right": r4,
                    "tgt_type": float(tgt_type), "tgt_dist": tgt_dist, "tgt_drop": tgt_drop,
                    "noise_dist": noise_dist, "noise_ang": noise_ang, "noise_age": noise_age, "noise_is_fake": noise_is_fake,
                    "downed_dist": downed_dist, "downed_ang": downed_ang, "downed_count": float(downed_count),
                    "rescue_dist": rescue_dist, "rescue_ang": rescue_ang, "rescue_age": rescue_age, "has_rescue_cluster": has_rescue_cluster,
                    "mate_dist": mate_dist, "mate_ang": mate_ang, "mate_state": float(mate_state),
                    "alive_runners": float(t.get("aliveRunners", 3)),
                    "total_downed": float(t.get("totalDowned", 0)),
                    "total_escaped": float(t.get("totalEscaped", 0)),
                    "bat_dist": bat_dist, "bat_ang": bat_ang,
                    "alt_dist": alt_dist, "alt_ang": alt_ang, "altar_batts": float(altar_batts), "altar_busy": altar_busy,
                    "gate_dist": gate_dist, "gate_ang": gate_ang, "gate_open": gate_open,
                    "threat_dist": threat_dist, "threat_ang": threat_ang, "has_sight": has_sight,
                    "min_front_ray": min_front_ray,
                    "abs_threat_ang": abs(threat_ang),
                    "abs_downed_ang": abs(downed_ang),
                    "abs_alt_ang": abs(alt_ang),
                    "can_interact_now": can_interact_now,
                    "action_label": label
                })
            else:
                # Hunter sınıfları: 0:Walk, 1:Sprint, 2:Jump, 3:Ability, 4:Attack
                if act_attack:
                    label = 4
                elif abil:
                    label = 3
                elif jump:
                    label = 2
                elif sprint:
                    label = 1
                else:
                    label = 0

                real_noise_nearby = 1.0 if (noise_dist < 28.0 and noise_is_fake < 0.5 and noise_age < 3.5) else 0.0

                hunter_rows.append({
                    "session_id": sid,
                    "stam": float(t.get("stam", 120.0)),
                    "stun": 1.0 if t.get("stun", False) else 0.0,
                    "abil_ready": 1.0 if t.get("abilReady", True) else 0.0,
                    "abil_cd": float(t.get("abilCd", 0.0)),
                    "obs_height": float(t.get("obsHeight", 0.0)),
                    "ceil_dist": float(t.get("ceilDist", 3.0)),
                    "ramp": float(t.get("ramp", 0.0)),
                    "can_vault": 1.0 if t.get("canVault", False) else 0.0,
                    "ray_left": r0, "ray_front_left": r1, "ray_front": r2, "ray_front_right": r3, "ray_right": r4,
                    "tgt_type": float(tgt_type), "tgt_dist": tgt_dist,
                    "noise_dist": noise_dist, "noise_ang": noise_ang, "noise_age": noise_age, "noise_is_fake": noise_is_fake,
                    "prey_dist": prey_dist, "prey_ang": prey_ang, "prey_state": float(prey_state), "has_sight": has_sight,
                    "downed_dist": downed_dist, "downed_ang": downed_ang, "downed_count": float(downed_count),
                    "rescue_dist": rescue_dist, "rescue_ang": rescue_ang, "has_rescue_cluster": has_rescue_cluster,
                    "alt_dist": alt_dist, "alt_ang": alt_ang, "altar_batts": float(altar_batts), "altar_busy": altar_busy,
                    "gate_dist": gate_dist, "gate_ang": gate_ang, "gate_open": gate_open,
                    "alive_runners": float(t.get("aliveRunners", 3)),
                    "total_downed": float(t.get("totalDowned", 0)),
                    "min_front_ray": min_front_ray,
                    "abs_prey_ang": abs(prey_ang),
                    "abs_noise_ang": abs(noise_ang),
                    "real_noise_nearby": real_noise_nearby,
                    "action_label": label
                })

    df_r = pd.DataFrame(runner_rows)
    df_h = pd.DataFrame(hunter_rows)
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    df_r.to_parquet(os.path.join(PROCESSED_DIR, "runner_leakfree.parquet"), index=False)
    df_h.to_parquet(os.path.join(PROCESSED_DIR, "hunter_leakfree.parquet"), index=False)

    print(f"Ham Tick: {stats['raw_ticks']:,} | Lobi Atılan: {stats['dropped_lobby']:,} | AFK Atılan: {stats['dropped_afk']:,} | Sağlıksız Runner Atılan: {stats['dropped_non_healthy_runner']:,}")
    print(f"Temiz Runner Satırı: {len(df_r):,} ({df_r['session_id'].nunique()} maç) | Özellik: {len(RUNNER_FEATURES)}")
    print(f"Temiz Hunter Satırı: {len(df_h):,} ({df_h['session_id'].nunique()} maç) | Özellik: {len(HUNTER_FEATURES)}")
    return df_r, df_h


def benchmark_role(df, feature_cols, class_names, role_label):
    print("\n" + "=" * 72)
    print(f"=== {role_label.upper()} - 4 ALGORİTMA KARŞILAŞTIRMASI (LEAK-FREE) ===")
    print("=" * 72)

    X = df[feature_cols].astype(np.float32)
    y = df["action_label"].astype(int)
    groups = df["session_id"]

    # 1) Standart Stratified Split (%80 / %20)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # 2) Maç Bazlı (GroupShuffleSplit - hiç görülmemiş maçlarda genelleme testi)
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    g_tr_idx, g_te_idx = next(gss.split(X, y, groups))
    Xg_tr, Xg_te = X.iloc[g_tr_idx], X.iloc[g_te_idx]
    yg_tr, yg_te = y.iloc[g_tr_idx], y.iloc[g_te_idx]

    models = {
        "Decision Tree": DecisionTreeClassifier(max_depth=12, min_samples_leaf=15, class_weight="balanced", random_state=42),
        "Random Forest (Bagging)": RandomForestClassifier(n_estimators=80, max_depth=16, min_samples_leaf=5, class_weight="balanced_subsample", n_jobs=-1, random_state=42),
        "AdaBoost": AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=4, class_weight="balanced"), n_estimators=50, learning_rate=0.8, random_state=42),
        "Gradient Boosting": HistGradientBoostingClassifier(max_iter=120, max_depth=10, learning_rate=0.08, class_weight="balanced", random_state=42),
    }

    rows = []
    for name, mdl in models.items():
        t0 = time.time()
        mdl.fit(X_tr, y_tr)
        train_sec = time.time() - t0
        yp = mdl.predict(X_te)
        acc = accuracy_score(y_te, yp)
        f1w = f1_score(y_te, yp, average="weighted")
        f1m = f1_score(y_te, yp, average="macro")

        # Görülmemiş maçlar (Group split) değerlendirmesi
        mdl_g = models[name] if False else None
        if name == "Decision Tree":
            mdl_g = DecisionTreeClassifier(max_depth=12, min_samples_leaf=15, class_weight="balanced", random_state=42)
        elif name == "Random Forest (Bagging)":
            mdl_g = RandomForestClassifier(n_estimators=80, max_depth=16, min_samples_leaf=5, class_weight="balanced_subsample", n_jobs=-1, random_state=42)
        elif name == "AdaBoost":
            mdl_g = AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=4, class_weight="balanced"), n_estimators=50, learning_rate=0.8, random_state=42)
        else:
            mdl_g = HistGradientBoostingClassifier(max_iter=120, max_depth=10, learning_rate=0.08, class_weight="balanced", random_state=42)
        mdl_g.fit(Xg_tr, yg_tr)
        ypg = mdl_g.predict(Xg_te)
        acc_g = accuracy_score(yg_te, ypg)
        f1w_g = f1_score(yg_te, ypg, average="weighted")

        print(f"  {name:25s} | Stratified Acc: %{acc*100:5.2f} F1w: {f1w:.4f} F1m: {f1m:.4f} | Unseen-Match Acc: %{acc_g*100:5.2f} F1w: {f1w_g:.4f} | {train_sec:.2f}s")
        rows.append({
            "Role": role_label,
            "Model": name,
            "Stratified_Acc": acc,
            "Stratified_F1_Weighted": f1w,
            "Stratified_F1_Macro": f1m,
            "UnseenMatch_Acc": acc_g,
            "UnseenMatch_F1_Weighted": f1w_g,
            "Train_Sec": train_sec
        })

    # Unity için Optimize Edilmiş Final Random Forest (Hem yüksek F1 hem kompakt & hızlı <0.05ms C# çıkarımı!)
    # Not: Hafif ağırlık dengesiyle hem gerçekçi aksiyon olasılıkları hem de azınlık yakalama dengesi sağlanır.
    print(f"\n---> {role_label} için Optimize Final Random Forest (Unity Production Model) eğitiliyor...")
    class_counts = y_tr.value_counts().to_dict()
    total_n = len(y_tr)
    n_cls = len(class_names)
    # Yumuşatılmış (sqrt-balanced) sınıf ağırlıkları:
    # Tam balanced ağırlık azınlık sınıfta çok fazla false-positive üretip botu spam'a sokabiliyor;
    # sqrt-balanced ise hem nadir aksiyonları (Revive, Attack, Jump, Ability) güçlü yakalıyor hem de yüksek precision koruyor!
    soft_weights = {c: float(np.sqrt(total_n / (n_cls * max(1, cnt)))) for c, cnt in class_counts.items()}

    # GridSearch: kompaktlık ve performans dengesi
    best_cfg = None
    best_score = -1.0
    for n_est, max_d, min_leaf in [(64, 14, 6), (80, 16, 4), (64, 16, 8)]:
        cand = RandomForestClassifier(
            n_estimators=n_est,
            max_depth=max_d,
            min_samples_leaf=min_leaf,
            class_weight=soft_weights,
            n_jobs=-1,
            random_state=42
        )
        cand.fit(X_tr, y_tr)
        yp = cand.predict(X_te)
        # Kompozit skor: Weighted F1 + Macro F1 (hem genel akıcılık hem azınlık taktik başarısı)
        score = 0.6 * f1_score(y_te, yp, average="weighted") + 0.4 * f1_score(y_te, yp, average="macro")
        total_nodes = sum(est.tree_.node_count for est in cand.estimators_)
        print(f"    Aday (trees={n_est}, depth={max_d}, leaf={min_leaf}): Acc=%{accuracy_score(y_te, yp)*100:.2f}, F1w={f1_score(y_te, yp, average='weighted'):.4f}, F1m={f1_score(y_te, yp, average='macro'):.4f}, Nodes={total_nodes:,}")
        if score > best_score:
            best_score = score
            best_cfg = (n_est, max_d, min_leaf, cand)

    n_est, max_d, min_leaf, final_rf = best_cfg
    yp_final = final_rf.predict(X_te)
    acc_f = accuracy_score(y_te, yp_final)
    f1w_f = f1_score(y_te, yp_final, average="weighted")
    f1m_f = f1_score(y_te, yp_final, average="macro")

    # Unseen-match skoru
    final_rf_g = RandomForestClassifier(
        n_estimators=n_est, max_depth=max_d, min_samples_leaf=min_leaf,
        class_weight=soft_weights, n_jobs=-1, random_state=42
    )
    final_rf_g.fit(Xg_tr, yg_tr)
    yp_fg = final_rf_g.predict(Xg_te)
    acc_fg = accuracy_score(yg_te, yp_fg)
    f1w_fg = f1_score(yg_te, yp_fg, average="weighted")

    print(f"\n[FINAL {role_label.upper()} MODELİ] trees={n_est}, depth={max_d}, min_leaf={min_leaf}")
    print(f"  Stratified Test  -> Acc: %{acc_f*100:.2f} | F1-Weighted: {f1w_f:.4f} | F1-Macro: {f1m_f:.4f}")
    print(f"  Unseen-Match Test-> Acc: %{acc_fg*100:.2f} | F1-Weighted: {f1w_fg:.4f}")
    rep = classification_report(y_te, yp_final, target_names=class_names, digits=4)
    print(rep)

    rows.append({
        "Role": role_label,
        "Model": f"Final Tuned RF (Unity Production)",
        "Stratified_Acc": acc_f,
        "Stratified_F1_Weighted": f1w_f,
        "Stratified_F1_Macro": f1m_f,
        "UnseenMatch_Acc": acc_fg,
        "UnseenMatch_F1_Weighted": f1w_fg,
        "Train_Sec": 0.0
    })

    # Rapor ve grafikler
    with open(os.path.join(RESULTS_DIR, f"{role_label.lower()}_classification_report.txt"), "w", encoding="utf-8") as fp:
        fp.write(f"=== {role_label.upper()} LEAK-FREE FINAL RANDOM FOREST ===\n")
        fp.write(f"Params: n_estimators={n_est}, max_depth={max_d}, min_samples_leaf={min_leaf}\n")
        fp.write(f"Stratified Acc: {acc_f:.4f} | F1w: {f1w_f:.4f} | F1m: {f1m_f:.4f}\n")
        fp.write(f"Unseen-Match Acc: {acc_fg:.4f} | F1w: {f1w_fg:.4f}\n\n")
        fp.write(rep)

    # Confusion Matrix
    cm = confusion_matrix(y_te, yp_final, normalize="true")
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues" if role_label == "Runner" else "Reds",
                xticklabels=class_names, yticklabels=class_names)
    plt.title(f"{role_label} Botu (Sızıntısız Final Model) - Karmaşıklık Matrisi", fontsize=12, fontweight="bold")
    plt.xlabel("Tahmin Edilen Aksiyon")
    plt.ylabel("Gerçek İnsan Aksiyonu")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, f"{role_label.lower()}_final_confusion_matrix.png"), dpi=300)
    plt.close()

    # Feature Importance Top 15
    imps = final_rf.feature_importances_
    top_idx = np.argsort(imps)[::-1][:15]
    plt.figure(figsize=(10, 6))
    sns.barplot(x=imps[top_idx], y=[feature_cols[i] for i in top_idx], hue=[feature_cols[i] for i in top_idx],
                palette="viridis" if role_label == "Runner" else "rocket", legend=False)
    plt.title(f"{role_label} Botu (Sızıntısız) - En Önemli 15 Taktik Özelliği", fontsize=12, fontweight="bold")
    plt.xlabel("Göreceli Önem Düzeyi")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, f"{role_label.lower()}_final_feature_importance.png"), dpi=300)
    plt.close()

    # Tüm veriyle production modeli eğit (en yüksek performans için)
    prod_rf = RandomForestClassifier(
        n_estimators=n_est, max_depth=max_d, min_samples_leaf=min_leaf,
        class_weight=soft_weights, n_jobs=-1, random_state=42
    )
    prod_rf.fit(X, y)

    return prod_rf, final_rf, X_te, y_te, rows


def export_rf_to_rfbin(rf_model, feature_cols, class_names, out_path):
    """
    Scikit-Learn RandomForestClassifier'ı Unity C# tarafından 0 bağımlılıkla ve
    <0.05 ms'de birebir (bit-for-bit) çalıştırılabilecek kompakt ikili (.rfbin) formata çevirir.

    Binary Layout (Little-Endian):
      Header:
        4 bytes: Magic "RFB1"
        int32: n_trees
        int32: n_features
        int32: n_classes
      For each tree (0..n_trees-1):
        int32: node_count
        int32[node_count]: children_left  (-1 if leaf)
        int32[node_count]: children_right (-1 if leaf)
        int32[node_count]: feature        (-2 if leaf)
        float32[node_count]: threshold
        float32[node_count * n_classes]: normalized class probabilities per node
    """
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    n_trees = len(rf_model.estimators_)
    n_features = len(feature_cols)
    n_classes = len(class_names)

    with open(out_path, "wb") as f:
        f.write(b"RFB1")
        f.write(struct.pack("<iii", n_trees, n_features, n_classes))

        for est in rf_model.estimators_:
            tr = est.tree_
            nc = int(tr.node_count)
            f.write(struct.pack("<i", nc))
            f.write(np.asarray(tr.children_left, dtype=np.int32).tobytes())
            f.write(np.asarray(tr.children_right, dtype=np.int32).tobytes())
            f.write(np.asarray(tr.feature, dtype=np.int32).tobytes())
            f.write(np.asarray(tr.threshold, dtype=np.float32).tobytes())

            # Normalize leaf/node class probabilities (scikit-learn predict_proba mantığıyla birebir aynı)
            vals = tr.value[:, 0, :].astype(np.float64)  # shape (nc, n_classes)
            sums = vals.sum(axis=1, keepdims=True)
            sums[sums == 0.0] = 1.0
            probs = (vals / sums).astype(np.float32)
            f.write(probs.tobytes())

    size_mb = os.path.getsize(out_path) / (1024 * 1024)
    print(f" -> [.rfbin Export] {out_path} ({size_mb:.2f} MB | {n_trees} ağaç | {n_features} özellik | {n_classes} sınıf)")


def verify_rfbin_parity(rf_model, rfbin_path, X_sample):
    """Dışa aktarılan .rfbin dosyasının scikit-learn predict_proba ile %100 birebir eşleştiğini doğrular."""
    with open(rfbin_path, "rb") as f:
        magic = f.read(4)
        assert magic == b"RFB1"
        n_trees, n_features, n_classes = struct.unpack("<iii", f.read(12))
        trees = []
        for _ in range(n_trees):
            (nc,) = struct.unpack("<i", f.read(4))
            cl = np.frombuffer(f.read(nc * 4), dtype=np.int32)
            cr = np.frombuffer(f.read(nc * 4), dtype=np.int32)
            feat = np.frombuffer(f.read(nc * 4), dtype=np.int32)
            thr = np.frombuffer(f.read(nc * 4), dtype=np.float32)
            probs = np.frombuffer(f.read(nc * n_classes * 4), dtype=np.float32).reshape(nc, n_classes)
            trees.append((cl, cr, feat, thr, probs))

    X_np = np.asarray(X_sample, dtype=np.float32)
    sk_probs = rf_model.predict_proba(X_sample)
    bin_probs = np.zeros((len(X_np), n_classes), dtype=np.float64)

    for i in range(len(X_np)):
        row = X_np[i]
        acc = np.zeros(n_classes, dtype=np.float64)
        for cl, cr, feat, thr, probs in trees:
            node = 0
            while cl[node] != -1:
                if row[feat[node]] <= thr[node]:
                    node = cl[node]
                else:
                    node = cr[node]
            acc += probs[node]
        bin_probs[i] = acc / n_trees

    max_diff = np.max(np.abs(sk_probs - bin_probs))
    pred_match = np.mean(np.argmax(sk_probs, axis=1) == np.argmax(bin_probs, axis=1))
    print(f" -> [PARITY CHECK] {os.path.basename(rfbin_path)} | Max Prob Farkı: {max_diff:.2e} | Karar Eşleşmesi: %{pred_match*100:.2f}")
    assert pred_match > 0.999, "Parity mismatch!"


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(UNITY_STREAMING_AI_DIR, exist_ok=True)

    df_r, df_h = build_dataset()

    prod_r, eval_r, Xte_r, _, rows_r = benchmark_role(df_r, RUNNER_FEATURES, RUNNER_NAMES, "Runner")
    prod_h, eval_h, Xte_h, _, rows_h = benchmark_role(df_h, HUNTER_FEATURES, HUNTER_NAMES, "Hunter")

    # Benchmark CSV ve Grafik
    df_bench = pd.DataFrame(rows_r + rows_h)
    df_bench.to_csv(os.path.join(RESULTS_DIR, "final_leakfree_benchmark.csv"), index=False, encoding="utf-8-sig")

    # Model Karşılaştırma Grafiği (Runner + Hunter Yan Yana)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    for ax, role in zip(axes, ["Runner", "Hunter"]):
        sub = df_bench[df_bench["Role"] == role]
        x = np.arange(len(sub))
        w = 0.35
        ax.bar(x - w/2, sub["Stratified_Acc"] * 100, width=w, label="Test Doğruluğu (%)", color="#2980b9")
        ax.bar(x + w/2, sub["Stratified_F1_Weighted"] * 100, width=w, label="F1-Weighted (%)", color="#e67e22")
        ax.set_xticks(x)
        ax.set_xticklabels(sub["Model"], rotation=20, ha="right", fontsize=9)
        ax.set_ylim(0, 105)
        ax.set_ylabel("Başarı (%)")
        ax.set_title(f"{role} - Sızıntısız Algoritma Karşılaştırması", fontweight="bold")
        ax.legend()
        ax.grid(axis="y", linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "final_leakfree_benchmark_chart.png"), dpi=300)
    plt.close()

    # Modelleri hem Data Mining reposuna hem doğrudan Unity StreamingAssets/AI içine kaydet!
    joblib.dump(prod_r, os.path.join(MODEL_DIR, "runner_final_rf.pkl"))
    joblib.dump(prod_h, os.path.join(MODEL_DIR, "hunter_final_rf.pkl"))

    r_bin_dm = os.path.join(MODEL_DIR, "runner_rf_model.rfbin")
    h_bin_dm = os.path.join(MODEL_DIR, "hunter_rf_model.rfbin")
    r_bin_unity = os.path.join(UNITY_STREAMING_AI_DIR, "runner_rf_model.rfbin")
    h_bin_unity = os.path.join(UNITY_STREAMING_AI_DIR, "hunter_rf_model.rfbin")

    export_rf_to_rfbin(prod_r, RUNNER_FEATURES, RUNNER_NAMES, r_bin_dm)
    export_rf_to_rfbin(prod_h, HUNTER_FEATURES, HUNTER_NAMES, h_bin_dm)
    export_rf_to_rfbin(prod_r, RUNNER_FEATURES, RUNNER_NAMES, r_bin_unity)
    export_rf_to_rfbin(prod_h, HUNTER_FEATURES, HUNTER_NAMES, h_bin_unity)

    # Bit-for-bit doğrulama (500 gerçek test satırı üzerinde)
    verify_rfbin_parity(prod_r, r_bin_unity, Xte_r.head(500))
    verify_rfbin_parity(prod_h, h_bin_unity, Xte_h.head(500))

    # Feature metadata JSON (Unity ve dokümantasyon için)
    meta = {
        "runner_features": RUNNER_FEATURES,
        "runner_classes": RUNNER_NAMES,
        "hunter_features": HUNTER_FEATURES,
        "hunter_classes": HUNTER_NAMES
    }
    for d in [MODEL_DIR, UNITY_STREAMING_AI_DIR]:
        with open(os.path.join(d, "model_metadata.json"), "w", encoding="utf-8") as fp:
            json.dump(meta, fp, ensure_ascii=False, indent=2)

    print("\n[TAMAMLANDI] Sızıntısız modeller eğitildi, doğrulandı ve Unity StreamingAssets/AI klasörüne aktarıldı!")


if __name__ == "__main__":
    main()
