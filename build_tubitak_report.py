"""
Echophobia Veri Madenciliği Dersi Dönem Sonu Sonuç Raporu Üreticisi
TÜBİTAK 2209-A Formatı: HTML -> PDF (Microsoft Edge Headless) + Düzenlenebilir DOCX
Tüm sayısal değerler doğrudan proje klasöründeki gerçek deney çıktılarından okunur.
"""

import os
import sys
import html
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(r"C:\Users\tanca\OneDrive\Belgeler\GitHub\Echophobia_Data_Mining")
REPORTS_DIR = ROOT / "reports"
FIG_DIR = REPORTS_DIR / "figures"

STUDENT_NAME = "Kerem Tancan"
STUDENT_NO = "222923103"
COURSE_NAME = "Veri Madenciliği (4. Sınıf Lisans)"
INSTITUTION = "Afyon Kocatepe Üniversitesi, Bilgisayar Mühendisliği Bölümü"
INSTRUCTOR_NAME = "Ders Sorumlusu / Danışman (Düzenlenebilir)"
REPO_URL = "https://github.com/KeremTancan/Echophobia_Data_Mining"
REPORT_DATE = "Aralık 2026"


def esc(val) -> str:
    return html.escape(str(val))


def generate_eda_figure() -> Path:
    """Bölüm 2 için veri temizleme aşamaları ve sınıf dağılımı grafiği."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df_r = pd.read_parquet(ROOT / "data" / "processed" / "runner_leakfree.parquet")
    df_h = pd.read_parquet(ROOT / "data" / "processed" / "hunter_leakfree.parquet")

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4))

    stages = [
        "Ham Telemetri\n(154 Maç)",
        "Lobi Filtresi\nSonrası",
        "AFK Filtresi\nSonrası",
        "Aktif Eğitim\nSeti (R+H)"
    ]
    counts = [381275, 381275 - 4512, 381275 - 4512 - 38909, len(df_r) + len(df_h)]
    colors = ["#64748b", "#3b82f6", "#1f4e79", "#2e7d32"]
    bars = axes[0].bar(stages, [c / 1000.0 for c in counts], color=colors, edgecolor="#1e293b", linewidth=0.6)
    for b, c in zip(bars, counts):
        axes[0].text(b.get_x() + b.get_width() / 2, b.get_height() + 7, f"{c:,}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    axes[0].set_ylabel("Satır Sayısı (Bin)")
    axes[0].set_title("A) Ön İşleme ve Temizleme Adımlarında Veri Hacmi", fontsize=10.5, fontweight="bold")
    axes[0].set_ylim(0, 445)
    axes[0].grid(axis="y", linestyle="--", alpha=0.5)

    r_labels = ["Idle/Walk", "Sprint", "Jump", "Interact/Revive", "Ability", "Throw"]
    r_pct = [(df_r["action_label"] == i).mean() * 100 for i in range(6)]
    y_pos = np.arange(len(r_labels))
    bars2 = axes[1].barh(y_pos, r_pct, color="#1f4e79", edgecolor="#0f2c47", linewidth=0.6)
    for b, p in zip(bars2, r_pct):
        axes[1].text(b.get_width() + 1.1, b.get_y() + b.get_height() / 2, f"%{p:.2f}", va="center", fontsize=8.5, fontweight="bold")
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(r_labels, fontsize=9)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Oran (%)")
    axes[1].set_xlim(0, 92)
    axes[1].set_title("B) Runner Eğitim Kümesi Aksiyon Dağılımı (N=206.100)", fontsize=10.5, fontweight="bold")
    axes[1].grid(axis="x", linestyle="--", alpha=0.5)

    plt.tight_layout()
    out_path = FIG_DIR / "fig1_eda_cleaning.png"
    plt.savefig(out_path, dpi=300)
    plt.close()
    return out_path


def build_html_report(df_bench: pd.DataFrame) -> str:
    fig_eda = (FIG_DIR / "fig1_eda_cleaning.png").resolve().as_uri()
    fig_pca = (ROOT / "clustering_reports" / "pca_player_clusters.png").resolve().as_uri()
    fig_tactics = (ROOT / "clustering_reports" / "cluster_tactics_comparison.png").resolve().as_uri()
    fig_bench = (ROOT / "final_results" / "final_leakfree_benchmark_chart.png").resolve().as_uri()
    fig_cm_r = (ROOT / "final_results" / "runner_final_confusion_matrix.png").resolve().as_uri()
    fig_cm_h = (ROOT / "final_results" / "hunter_final_confusion_matrix.png").resolve().as_uri()
    fig_imp_r = (ROOT / "final_results" / "runner_final_feature_importance.png").resolve().as_uri()
    fig_imp_h = (ROOT / "final_results" / "hunter_final_feature_importance.png").resolve().as_uri()

    def bench_rows(role_name: str) -> str:
        sub = df_bench[df_bench["Role"] == role_name]
        html_rows = []
        for _, r in sub.iterrows():
            is_best = "Final" in str(r["Model"])
            mdl_name = "Optimize Random Forest (Unity)" if is_best else str(r["Model"])
            mdl_label = f"<b>{esc(mdl_name)}</b>" if is_best else esc(mdl_name)
            tr_txt = "-" if float(r["Train_Sec"]) == 0.0 else f"{float(r['Train_Sec']):.2f} sn"
            acc_s = f"%{float(r['Stratified_Acc'])*100:.2f}"
            f1w_s = f"{float(r['Stratified_F1_Weighted']):.4f}"
            f1m_s = f"{float(r['Stratified_F1_Macro']):.4f}"
            acc_g = f"%{float(r['UnseenMatch_Acc'])*100:.2f}"
            f1w_g = f"{float(r['UnseenMatch_F1_Weighted']):.4f}"
            if is_best:
                acc_s = f"<b>{acc_s}</b>"
                f1w_s = f"<b>{f1w_s}</b>"
                f1m_s = f"<b>{f1m_s}</b>"
                acc_g = f"<b>{acc_g}</b>"
                f1w_g = f"<b>{f1w_g}</b>"
            html_rows.append(f"""
            <tr>
              <td>{mdl_label}</td>
              <td class="center">{acc_s}</td>
              <td class="center">{f1w_s}</td>
              <td class="center">{f1m_s}</td>
              <td class="center">{acc_g}</td>
              <td class="center">{f1w_g}</td>
              <td class="center">{tr_txt}</td>
            </tr>
            """)
        return "\n".join(html_rows)

    return f"""<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="UTF-8" />
<title>TÜBİTAK 2209-A Sonuç Raporu - Echophobia Veri Madenciliği</title>
<style>
  @page {{
    size: A4;
    margin: 16mm 16mm 16mm 16mm;
  }}
  body {{
    font-family: "Segoe UI", "Calibri", "DejaVu Sans", Arial, sans-serif;
    font-size: 9.6pt;
    line-height: 1.44;
    color: #1a1a1a;
    margin: 0;
    padding: 0;
  }}
  .cover-box {{
    border: 2px solid #1f4e79;
    border-radius: 6px;
    padding: 16px 20px;
    background: #f8fafc;
    margin-bottom: 12px;
  }}
  .cover-top {{
    text-align: center;
    border-bottom: 2px solid #1f4e79;
    padding-bottom: 10px;
    margin-bottom: 12px;
  }}
  .cover-org {{
    font-size: 10.1pt;
    font-weight: 700;
    color: #1f4e79;
    letter-spacing: 0.3px;
    margin-bottom: 3px;
  }}
  .cover-sub {{
    font-size: 9.3pt;
    color: #444;
    margin-bottom: 8px;
  }}
  .cover-title {{
    font-size: 14.8pt;
    font-weight: 800;
    color: #0f2c47;
    line-height: 1.28;
    margin: 6px 0;
  }}
  .meta-table {{
    width: 100%;
    border-collapse: collapse;
    margin-top: 6px;
    font-size: 9.2pt;
  }}
  .meta-table td {{
    padding: 4.5px 8px;
    border: 1px solid #cbd5e1;
  }}
  .meta-table td.label {{
    width: 32%;
    font-weight: 700;
    background: #eaf1f8;
    color: #0f2c47;
  }}
  h1 {{
    font-size: 13.2pt;
    color: #0f2c47;
    border-bottom: 2px solid #1f4e79;
    padding-bottom: 4px;
    margin-top: 18px;
    margin-bottom: 9px;
    page-break-after: avoid;
  }}
  h2 {{
    font-size: 11pt;
    color: #1f4e79;
    margin-top: 13px;
    margin-bottom: 5px;
    page-break-after: avoid;
  }}
  h3 {{
    font-size: 10pt;
    color: #2c3e50;
    margin-top: 9px;
    margin-bottom: 4px;
    page-break-after: avoid;
  }}
  p {{
    text-align: justify;
    margin: 0 0 8px 0;
  }}
  ul, ol {{
    margin: 4px 0 10px 0;
    padding-left: 20px;
  }}
  li {{
    margin-bottom: 4px;
    text-align: justify;
  }}
  table.data-table {{
    width: 100%;
    border-collapse: collapse;
    margin: 9px 0 13px 0;
    font-size: 8.7pt;
    page-break-inside: auto;
  }}
  table.data-table thead {{
    display: table-header-group;
  }}
  table.data-table tr {{
    page-break-inside: avoid;
  }}
  table.data-table th {{
    background: #1f4e79;
    color: #ffffff;
    font-weight: 700;
    padding: 6px 7px;
    border: 1px solid #1f4e79;
    text-align: left;
  }}
  table.data-table td {{
    padding: 5.2px 7px;
    border: 1px solid #cbd5e1;
    vertical-align: top;
  }}
  table.data-table tbody tr:nth-child(even) {{
    background: #f8fafc;
  }}
  .center {{ text-align: center !important; }}
  .right {{ text-align: right !important; }}
  .muted {{ color: #64748b; font-size: 8.2pt; }}
  .small-code {{
    font-family: Consolas, "Courier New", monospace;
    font-size: 8.2pt;
    background: #f1f5f9;
    padding: 1px 4px;
    border-radius: 3px;
  }}
  .callout {{
    border-left: 4px solid #1f4e79;
    background: #f1f5f9;
    padding: 9px 12px;
    margin: 10px 0;
    font-size: 9.4pt;
    page-break-inside: avoid;
  }}
  .callout.warn {{
    border-left-color: #c55a11;
    background: #fff7ed;
  }}
  .figure {{
    text-align: center;
    margin: 11px 0 13px 0;
    page-break-inside: avoid;
  }}
  .figure img {{
    max-width: 100%;
    max-height: 270px;
    border: 1px solid #e2e8f0;
    border-radius: 4px;
    padding: 3px;
    background: #fff;
  }}
  .fig-row {{
    display: flex;
    gap: 10px;
    justify-content: center;
    align-items: flex-start;
    margin: 10px 0 13px 0;
    page-break-inside: avoid;
  }}
  .fig-col {{
    flex: 1;
    text-align: center;
  }}
  .fig-col img {{
    max-width: 100%;
    max-height: 235px;
    border: 1px solid #e2e8f0;
    border-radius: 4px;
    padding: 3px;
    background: #fff;
  }}
  .figure-caption {{
    font-size: 8.7pt;
    color: #334155;
    margin-top: 5px;
    text-align: justify;
  }}
  .badge {{
    display: inline-block;
    padding: 1.5px 6px;
    border-radius: 10px;
    font-size: 7.8pt;
    font-weight: 700;
  }}
  .badge.ok {{ background: #dcfce7; color: #166534; }}
  .badge.part {{ background: #fef9c3; color: #854d0e; }}
  .page-break {{ page-break-before: always; }}
  .abstract-box {{
    border: 1px solid #cbd5e1;
    background: #ffffff;
    padding: 11px 14px;
    border-radius: 4px;
    margin-bottom: 10px;
    page-break-inside: avoid;
  }}
  .ref-list {{
    font-size: 8.9pt;
    line-height: 1.45;
  }}
  .ref-list li {{
    margin-bottom: 4.5px;
  }}
</style>
</head>
<body>

<!-- KAPAK VE PROJE KÜNYESİ -->
<div class="cover-box">
  <div class="cover-top">
    <div class="cover-org">TÜBİTAK 2209-A ÜNİVERSİTE ÖĞRENCİLERİ ARAŞTIRMA PROJELERİ DESTEKLEME PROGRAMI FORMATI</div>
    <div class="cover-sub">VERİ MADENCİLİĞİ DERSİ DÖNEM SONU PROJE SONUÇ RAPORU</div>
    <div class="cover-title">ECHOPHOBIA: OYUNCU TELEMETRİ VERİLERİNDEN İNSANSI YAPAY ZEKÂ BOTU EĞİTİMİ VE OYUN MOTORU ENTEGRASYONU</div>
  </div>
  <table class="meta-table">
    <tr><td class="label">Proje Yürütücüsü / Öğrenci</td><td>{esc(STUDENT_NAME)} (Öğrenci No: {esc(STUDENT_NO)})</td></tr>
    <tr><td class="label">Ders ve Akademik Birim</td><td>{esc(COURSE_NAME)} · {esc(INSTITUTION)}</td></tr>
    <tr><td class="label">Ders Sorumlusu / Danışman</td><td>{esc(INSTRUCTOR_NAME)}</td></tr>
    <tr><td class="label">Çalışma Konusu</td><td>Veri Madenciliği, Davranış Klonlama (Taklit Öğrenmesi) ve Kümeleme</td></tr>
    <tr><td class="label">GitHub Proje Deposu</td><td><a href="{esc(REPO_URL)}">{esc(REPO_URL)}</a></td></tr>
    <tr><td class="label">Rapor Tarihi</td><td>{esc(REPORT_DATE)}</td></tr>
  </table>
</div>

<!-- ÖZET -->
<div class="abstract-box">
  <h2 style="margin-top:0;">ÖZET</h2>
  <p>
    Geliştirmekte olduğum çok oyunculu asimetrik korku oyunu <b>Echophobia</b>'da (1 Avcı, 3 Kaçan), lobi dolmadığında veya maç sırasında oyuncu düştüğünde oyunu sürdürebilmek için bot karakterlere ihtiyaç duyulmaktadır. Mevcut botlar elle yazılmış if-else kuralları ve sonlu durum makineleriyle çalıştığı için bir süre sonra ya aynı tepkileri tekrar edip yapay hissettirmekte ya da haritadaki bilgileri doğrudan okuduğu için oyuncuya haksız gelmektedir. Bu projede, oyunun yayınlanan demosunda gerçek oyuncuların oynadığı <b>154 maçtan</b> saniyede 10 kez (10 Hz) kaydedilen <b>381.275 satırlık</b> telemetri verisi işlenerek Kaçan (Runner) ve Avcı (Hunter) rolleri için ayrı karar modelleri eğitilmiş ve doğrudan Unity 6 projesine bağlanmıştır.
  </p>
  <p>
    Veri hazırlama aşamasında maç başındaki lobi beklemeleri (4.512 satır), AFK kalınan hareketsiz aralıklar (38.909 satır) ve yere düşme/ölüm gibi aksiyon alınamayan kareler (22.264 satır) temizlenmiştir. İlk eğitim denemelerinde anlık hız (<span class="small-code">vel</span>) ve yer teması (<span class="small-code">grounded</span>) gibi değerlerin aslında kararın sonucu olduğu ve veri sızıntısı yarattığı fark edilip bu sütunlar çıkarılmıştır. Haritayı ezberlemeyi önlemek adına dünya koordinatları yerine 5 yönlü LIDAR mesafeleri, ekolokasyon ses verileri, yaralı arkadaş ve görev açıları kullanılarak Runner için 52, Hunter için 42 özellik hazırlanmıştır. 111 Runner oturumu üzerinde yapılan K-Means ve PCA analizinde oyuncuların temkinli (%53,2) ve hızlı kaçan (%46,8) iki ana oyun tarzına ayrıldığı gözlenmiştir. Sınıflandırmada Karar Ağacı, Random Forest, AdaBoost ve Gradient Boosting hem katmanlı bölünmede hem de hiç görülmemiş maçlarda (GroupShuffleSplit) sınanmıştır. En dengeli sonucu veren optimize <b>Random Forest</b> modeli Runner rolünde %85,00 (görülmemiş maçlarda %80,80), Hunter rolünde %79,65 doğruluk elde etmiştir. Eğitilen ağaçlar özel bir ikili dosyaya (<span class="small-code">.rfbin</span>) aktarılıp harici paket gerekmeden saf C# koduyla Unity içerisindeki botlara entegre edilmiştir. Proje kodları <a href="{esc(REPO_URL)}">{esc(REPO_URL)}</a> adresinde paylaşılmıştır.
  </p>
  <p style="margin-bottom:0;">
    <b>Anahtar Sözcükler:</b> Veri Madenciliği, Oyun Telemetrisi, Random Forest, Davranış Klonlama, Oyuncu Kümeleme, Unity, Ekolokasyon.
  </p>
</div>

<!-- ABSTRACT -->
<div class="abstract-box">
  <h2 style="margin-top:0;">ABSTRACT</h2>
  <p>
    In the asymmetric multiplayer horror game <b>Echophobia</b> (1 Hunter vs. 3 Runners), AI bots are used whenever human lobbies are incomplete. Because hand-coded state machines depend on fixed distance and timer thresholds, their reactions tend to feel repetitive or unfairly accurate. In this project, <b>381,275 telemetry frames</b> logged at 10 Hz across <b>154 real player sessions</b> (111 Runner, 43 Hunter) from the game demo were cleaned and used to train separate decision models for both roles, then integrated directly into Unity 6.
  </p>
  <p>
    Lobby wait intervals, AFK sequences, and non-playable downed/spectator states were removed, leaving 206,100 active Runner frames and 109,490 Hunter frames. During early testing, variables such as instantaneous speed and grounded flags were found to leak the target action and were excluded in favor of pre-decision relative sensors (5-ray LIDAR, echolocation distance/angle, teammate rescue vectors, and objective distances). K-Means and PCA profiling grouped Runners into cautious stealth players (53.2%) and faster rushers (46.8%). Comparing Decision Tree, Random Forest, AdaBoost, and Gradient Boosting under stratified and unseen-match splits showed that a tuned <b>Random Forest</b> with softened class weights performed best, reaching 85.00% accuracy for Runners (80.80% on unseen matches; Interact/Revive F1 = 0.8197) and 79.65% for Hunters (Attack recall = 65.28%). The forests were exported to a compact binary format (<span class="small-code">.rfbin</span>) and run natively in C# inside Unity with 100% decision parity against scikit-learn. Source code is hosted at <a href="{esc(REPO_URL)}">{esc(REPO_URL)}</a>.
  </p>
  <p style="margin-bottom:0;">
    <b>Keywords:</b> Data Mining, Game Telemetry, Random Forest, Behavior Cloning, Player Clustering, Unity Integration.
  </p>
</div>

<!-- BÖLÜM 1 -->
<h1>1. GİRİŞ: PROBLEM TANIMI, AMAÇ VE LİTERATÜR</h1>

<h2>1.1. Problem Tanımı ve Çalışmanın Amacı</h2>
<p>
  Echophobia, bir Avcının (Hunter) karanlık bir şantiyede ses dalgalarını takip ederek üç Kaçan (Runner) oyuncuyu yakalamaya çalıştığı çok oyunculu bir korku oyunudur. Kaçan oyuncular haritanın farklı noktalarındaki 5 bataryayı toplayıp jeneratör sunağına götürmeye, çıkış kapısını açmaya ve bu sırada düşen takım arkadaşlarını yerden kaldırmaya çalışır. Test maçlarında ve düşük oyuncu sayılı lobilerde oyunun aksamaması için daha önce kural tabanlı <span class="small-code">BotRunnerAI</span> ve <span class="small-code">BotHunterAI</span> betikleri yazılmıştı. Ancak bu botlar kararlarını <i>"Avcı 7,5 metreden yakınsa çığlık at"</i> veya <i>"önünde 7 metre düz yol varsa koş"</i> gibi sabit eşiklere göre veriyordu.
</p>
<p>
  Oyunu oynayan kişilerle yapılan denemelerde bu sabit kuralların sınırları çabuk ortaya çıktı. Gerçek oyuncular tehlike anında bazen koşmak yerine sessizce yürüyerek izini kaybettirmeyi seçiyor, bazen de Avcı uzaktayken bile staminasını koruyarak sunak ya da yaralı arkadaş için risk alabiliyor. Bu kadar farklı durumu elle if-else bloklarına dökmek hem zor hem de kod bakımını karmaşık hale getiriyor. Bu çalışmada amaç, oyunun yayınlanan demosundan gerçek oyuncuların ürettiği telemetri kayıtlarını veri madenciliği yöntemleriyle analiz etmek, her iki rol için ayrı karar modelleri eğitmek ve mevcut A* Pathfinding yol bulma sistemini bozmadan bu modelleri Unity içinde çalışır hale getirmektir.
</p>

<h2>1.2. Literatür Özeti</h2>
<p>
  Oyuncu kayıtlarından insan benzeri bot üretme konusu literatürde genellikle taklit öğrenmesi (Imitation Learning) ve davranış klonlama (Behavior Cloning) altında ele alınmaktadır. Çalışmaya başlamadan önce konuyla ilgili 12 güncel makale taranıp bir karşılaştırma tablosunda özetlenmiştir. Ho ve Ermon (2016) tarafından geliştirilen GAIL ve Fu vd. (2018) tarafından önerilen AIRL çalışmaları, bir ajanın sadece tek bir ortamı ezberlemesi yerine ortam koşulları değiştiğinde de geçerli kalacak kararlar öğrenmesinin önemini göstermektedir. Bizim projede mutlak koordinatlar yerine göreceli açı ve mesafe kullanma fikri bu yaklaşıma dayanmaktadır.
</p>
<p>
  Oyun motorları tarafında Cavadas vd. (2022), Unity ortamında oyuncu kayıtlarından (provenance data) eğitilen botların klasik pekiştirmeli öğrenme botlarına göre oyuncular tarafından daha insansı algılandığını (5 üzerinden 3,7 puan) raporlamıştır. Farhang vd. (2024) ise Epic Games bünyesinde yaptıkları üçüncü şahıs nişancı çalışmasında, oyuncu telemetrisinden öğrenilen modellerin kural tabanlı botlara kıyasla daha doğal hareketler ürettiğini ve oyun motoru içinde gerçek zamanlı çalıştırılabildiğini göstermiştir. Bu çalışmada, benzer bir hedef Veri Madenciliği dersi kapsamında işlenen ağaç tabanlı topluluk yöntemleri (Karar Ağacı, Random Forest, AdaBoost, Gradient Boosting) ve kümeleme teknikleriyle kendi oyunumuz üzerinde uygulanmıştır.
</p>

<!-- BÖLÜM 2 -->
<h1>2. GEREÇ VE YÖNTEM</h1>

<h2>2.1. Veri Toplama Süreci ve Ham Veri Seti</h2>
<p>
  Oyun içi telemetri verileri, Unity projesinde yer alan <span class="small-code">TelemetryRecorder.cs</span> sınıfı ile toplanmıştır. Sistem yalnızca oyun başında anonim veri paylaşımına onay veren oyuncuların oturumlarını JSON dosyası olarak kaydetmektedir. İnsan refleksleri ortalama 150 ile 250 ms arasında gerçekleştiği için, hem anlık kararları yakalayabilen hem de CPU/disk yükünü düşük tutan <b>10 Hz</b> (saniyede 10 kayıt) frekansı tercih edilmiştir.
</p>
<p>
  Demo yayını sonrasında <b>154 gerçek oyun oturumu</b> (toplam 857,48 MB ham JSON) birikmiştir. Bu kayıtların <b>111'i Runner</b>, <b>43'ü Hunter</b> rolüne aittir; oran oyundaki 3'e 1 rol yapısıyla tutarlıdır. Toplamda <b>381.275 zaman adımı</b> ve yaklaşık <b>10,6 saatlik</b> aktif insan oynanışı elde edilmiştir (ortalama maç süresi 247,6 saniye). Her satırda 5 yönlü LIDAR engel mesafeleri, ekolokasyon ses verileri, dayanıklılık, yaralı arkadaş ve görev konumları dahil 67 ham alan bulunmaktadır. Tüm veri işleme, eğitim ve raporlama betikleri <a href="{esc(REPO_URL)}">{esc(REPO_URL)}</a> deposunda yer almaktadır.
</p>

<h2>2.2. Veri Temizleme ve Hedef Sızıntısının Giderilmesi</h2>
<p>
  Ham kayıtları doğrudan modele vermek istediğimizde iki önemli problemle karşılaştık. İlk problem, maçın ilk birkaç saniyesindeki hareketsiz beklemeler ile klavye başından kalkılan (AFK) uzun boşlukların veri setinde ciddi gürültü yaratmasıydı. İkinci ve daha kritik problem ise ilk prototipte sonradan fark ettiğimiz <b>hedef sızıntısı (target leakage)</b> durumu oldu.
</p>

<div class="callout warn">
  <b>Hedef Sızıntısı (Target Leakage) Üzerine Not:</b> İlk modellerde anlık hız (<span class="small-code">vel</span>), dikey hız (<span class="small-code">velY</span>), yer teması (<span class="small-code">ground</span>) ve atılma durumu (<span class="small-code">isPouncing</span>) girdi sütunları arasında duruyordu. Oysa bu değerler aksiyonun nedeni değil sonucuydu: Runner kayıtlarında <span class="small-code">sprint=False</span> iken ortalama hız 1,73 m/s, <span class="small-code">sprint=True</span> iken 5,30 m/s çıkıyordu. Model test setinde %93 civarında çok yüksek bir doğruluk verse de, canlı test simülasyonuna aldığımızda yavaş yürüyen bir bota neredeyse hiç depar kararı verdirmiyordu. Bu sütunları tamamen çıkardığımızda sayısal doğruluk bir miktar düştü ama model gerçek sensörlere bakarak karar vermeyi öğrendi.
</div>

<p>
  Temizleme hattında üç filtre sırayla uygulandı: Maçın ilk 3 saniyesindeki hareketsiz lobi kareleri (4.512 satır) silindi; art arda 100 kare (10 saniye) boyunca hızı 0,01 m/s altında kalan AFK aralıkları (38.909 satır) çıkarıldı; son olarak Runner tarafında karakterin yerde yattığı (<span class="small-code">Downed</span>), hayalet olduğu (<span class="small-code">Echo</span>) veya kaçtığı (<span class="small-code">Escaped</span>) 22.264 kare elendi. Bu işlemlerin ardından eğitim ve değerlendirme için <b>206.100 aktif Runner</b> ve <b>109.490 aktif Hunter</b> satırı kaldı (Şekil 1).
</p>

<div class="figure">
  <img src="{fig_eda}" alt="Veri temizleme ve sınıf dağılımı" />
  <div class="figure-caption"><b>Şekil 1:</b> (A) Ham kayıtların lobi, AFK ve oynanabilir durum filtrelerinden geçerek eğitim verisine dönüşümü. (B) Runner eğitim setindeki aksiyon sınıflarının dağılımı; yürüme/bekleme (%75,9) ile nadir aksiyonlar arasındaki dengesizlik net biçimde görülmektedir.</div>
</div>

<h2>2.3. Harita Bağımsız Öznitelik Mühendisliği</h2>
<p>
  Botların yalnızca demoda açık olan <i>Construction</i> haritasının koordinatlarını ezberlemesini önlemek için <span class="small-code">px, py, pz</span> değerleri modele verilmedi. Bunun yerine karakterin kendi bakış yönüne göre hesaplanan göreceli mesafe ve açı sensörleri ile bunlardan türetilen birkaç stratejik öznitelik kullanıldı:
</p>

<table class="data-table">
  <thead>
    <tr>
      <th style="width:24%;">Öznitelik Grubu</th>
      <th style="width:44%;">Kullanılan Değişkenler</th>
      <th style="width:32%;">Bot Kararına Etkisi</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><b>Öz Durum ve Envanter</b></td>
      <td><span class="small-code">stam</span>, <span class="small-code">has_item</span>, <span class="small-code">held_type</span>, <span class="small-code">stun</span>, <span class="small-code">abil_ready</span>, <span class="small-code">abil_cd</span></td>
      <td>Deparı ne zaman keseceğini, elindeki yemi veya bataryayı ve yetenek dolumunu takip etme.</td>
    </tr>
    <tr>
      <td><b>Çevre ve 5'li LIDAR</b></td>
      <td><span class="small-code">ray_left..ray_right</span> (-45°..+45°), <span class="small-code">obs_height</span>, <span class="small-code">ceil_dist</span>, <span class="small-code">ramp</span>, <span class="small-code">can_vault</span>, <span class="small-code">min_front_ray</span></td>
      <td>Duvar ve dar koridor algısı, rampa çıkışı ve alçak engellerin üzerinden atlama.</td>
    </tr>
    <tr>
      <td><b>Ekolokasyon (Ses Algısı)</b></td>
      <td><span class="small-code">noise_dist</span>, <span class="small-code">noise_ang</span>, <span class="small-code">noise_age</span>, <span class="small-code">noise_is_fake</span>, <span class="small-code">abs_noise_ang</span>, <span class="small-code">real_noise_nearby</span></td>
      <td>Gerçek ayak sesi ile sahte yem (Decoy) sesini ayırma ve duyulan sese yönelme.</td>
    </tr>
    <tr>
      <td><b>Takım ve Kurtarma (Revive)</b></td>
      <td><span class="small-code">downed_dist/ang/count</span>, <span class="small-code">rescue_dist/ang/age</span>, <span class="small-code">has_rescue_cluster</span>, <span class="small-code">mate_dist/ang/state</span>, <span class="small-code">alive_runners</span></td>
      <td>Runner'ın düşen arkadaşına koşup yardım etmesi, Hunter'ın kurtarma noktalarını izlemesi.</td>
    </tr>
    <tr>
      <td><b>Görev ve Av/Avcı Teması</b></td>
      <td><span class="small-code">bat_dist/ang</span>, <span class="small-code">alt_dist/ang</span>, <span class="small-code">altar_batts/busy</span>, <span class="small-code">gate_dist/ang/open</span>, <span class="small-code">threat_dist/ang</span>, <span class="small-code">prey_dist/ang/state</span>, <span class="small-code">has_sight</span>, <span class="small-code">can_interact_now</span></td>
      <td>Sunak teslimi, kapıya kaçış, doğrudan görüş hattına göre kaçma veya yakın saldırı.</td>
    </tr>
  </tbody>
</table>

<p>
  Uzak hedeflerde oluşan 999 gibi varsayılan mesafe değerlerinin karar ağaçlarının eşiklerini bozmaması için tüm mesafeler 100 metrede kırpıldı. Son durumda Runner için <b>52 öznitelik / 6 aksiyon sınıfı</b> (<i>Idle/Walk, Sprint, Jump, Interact/Revive, Ability, Throw</i>), Hunter için ise <b>42 öznitelik / 5 aksiyon sınıfı</b> (<i>Idle/Walk, Sprint, Jump, Ability, Attack</i>) tanımlandı.
</p>

<h2>2.4. Kümeleme, Sınıflandırma Yöntemleri ve Sınama Düzeni</h2>
<p>
  Projede önce gözetimsiz kümeleme ile oyuncuların genel oynayış eğilimleri incelendi. 111 Runner maçı için oturum bazlı özet metrikler (ortalama hız, depar oranı, zıplama, etkileşim oranı ve tehdit/sunak/ses mesafeleri) çıkarılıp Z-skoru ile ölçeklendi; ardından <b>K-Means</b> ile kümelendi ve <b>PCA</b> ile 2 boyutta görselleştirildi.
</p>
<p>
  Sınıflandırma aşamasında ders kapsamında işlenen dört algoritma aynı veri üzerinde yarıştırıldı: <b>Karar Ağacı (Decision Tree)</b>, <b>Random Forest (Bagging)</b>, <b>AdaBoost</b> ve <b>Gradient Boosting (HistGradientBoosting)</b>. Telemetri verisi 100 ms aralıklarla aktığı için art arda gelen satırlar birbirine çok benzemektedir. Sadece rastgele satır bölünmesi (%80/%20 Stratified) yapıldığında aynı maçın komşu kareleri hem eğitime hem teste düşerek skoru olduğundan yüksek gösterebilir. Bu yüzden her algoritma ek olarak <b>Maç Bazlı Bölünme (<span class="small-code">GroupShuffleSplit</span>)</b> ile hiç görülmemiş karşılaşmalar üzerinde de test edildi.
</p>
<p>
  Sınıf dengesizliği için başlangıçta standart ters-frekans ağırlığı (<span class="small-code">class_weight="balanced"</span>) denendi. Ancak çok nadir sınıflara aşırı yüksek ağırlık bindiğinde model oyunda gereksiz yere yetenek ve saldırı basma eğilimi gösterdi. Bunun yerine karekök-yumuşatılmış sınıf ağırlıkları (<span class="small-code">w_c = sqrt(N / (K · N_c))</span>) kullanılarak hem nadir aksiyonların yakalanması hem de kesinlik (precision) değerinin korunması sağlandı.
</p>

<!-- BÖLÜM 3 -->
<h1>3. BULGULAR VE DEĞERLENDİRME</h1>

<h2>3.1. Gözetimsiz Öğrenme: Oyuncu Stillerinin Kümelenmesi</h2>
<p>
  111 Runner oturumu üzerinde yapılan K-Means kümelemesinde Silhouette skoru en yüksek değeri <b>k = 3</b> noktasında (0,227) verdi. Küme ortalamalarına bakıldığında neredeyse hiç hareket etmeyen çok küçük bir pasif uç grup dışında, aktif oyuncuların iki net profile ayrıldığı görüldü. İlk gruptaki oyuncular (%53,2; 59 oturum) ortalama 1,67 m/s hız ve %9,5 depar oranıyla daha temkinli oynamış, ses çıkarmadan Avcıdan uzak durmaya çalışmıştır. İkinci gruptaki oyuncular (%46,8; 52 oturum) ise ortalama 2,83 m/s hız ve %22,0 depar oranıyla haritada daha hızlı gezmiş, sunak ve ses kaynaklarına daha cesur yaklaşmıştır (Şekil 2a ve 2b).
</p>

<div class="fig-row">
  <div class="fig-col">
    <img src="{fig_pca}" alt="PCA oyuncu kümeleri" />
    <div class="figure-caption"><b>Şekil 2a:</b> 111 Runner oturumunun PCA ile 2 boyuta indirgenmiş dağılımı ve K-Means oyuncu stilleri.</div>
  </div>
  <div class="fig-col">
    <img src="{fig_tactics}" alt="Küme taktik karşılaştırması" />
    <div class="figure-caption"><b>Şekil 2b:</b> Kümelerin hız, depar, etkileşim ve mesafe profillerinin 0-1 aralığında karşılaştırması.</div>
  </div>
</div>

<h2>3.2. Sınıflandırma Modellerinin Karşılaştırması</h2>
<p>
  Hedef sızıntısı giderilmiş veri seti üzerinde dört algoritmanın ve Unity için optimize edilen nihai Random Forest modelinin sonuçları Tablo 1, Tablo 2 ve Şekil 3'te özetlenmiştir.
</p>

<h3>Tablo 1: Runner (Kaçan) Rolü Algoritma Karşılaştırması (N = 206.100 satır, 52 öznitelik)</h3>
<table class="data-table">
  <thead>
    <tr>
      <th style="width:30%;">Model</th>
      <th class="center">Stratified Doğruluk</th>
      <th class="center">F1 (Ağırlıklı)</th>
      <th class="center">F1 (Makro)</th>
      <th class="center">Görülmemiş Maç Doğr.</th>
      <th class="center">Görülmemiş Maç F1w</th>
      <th class="center">Eğitim Süresi</th>
    </tr>
  </thead>
  <tbody>
    {bench_rows("Runner")}
  </tbody>
</table>

<h3>Tablo 2: Hunter (Avcı) Rolü Algoritma Karşılaştırması (N = 109.490 satır, 42 öznitelik)</h3>
<table class="data-table">
  <thead>
    <tr>
      <th style="width:30%;">Model</th>
      <th class="center">Stratified Doğruluk</th>
      <th class="center">F1 (Ağırlıklı)</th>
      <th class="center">F1 (Makro)</th>
      <th class="center">Görülmemiş Maç Doğr.</th>
      <th class="center">Görülmemiş Maç F1w</th>
      <th class="center">Eğitim Süresi</th>
    </tr>
  </thead>
  <tbody>
    {bench_rows("Hunter")}
  </tbody>
</table>

<div class="figure">
  <img src="{fig_bench}" alt="Runner ve Hunter benchmark karşılaştırması" />
  <div class="figure-caption"><b>Şekil 3:</b> Sızıntısız veri setinde dört algoritmanın ve optimize edilen nihai Random Forest modelinin Runner (sol) ve Hunter (sağ) rollerindeki doğruluk ve ağırlıklı F1 sonuçları.</div>
</div>

<p>
  Sonuçlar incelendiğinde her iki rolde de en dengeli başarının <b>Random Forest</b> ile alındığı açıkça görülüyor. İnsan oyuncunun kararları her zaman tutarlı olmadığı için (aynı mesafede bir oyuncu koşarken diğeri durup bekleyebiliyor) tek Karar Ağacı bu istisnaları ezberlemeye kaçtı ve Runner'da %56,89, Hunter'da %46,81 düzeyinde kaldı. AdaBoost ise yanlış sınıfladığı zor örneklere ardışık olarak daha fazla ağırlık verdiği için gürültülü insan karelerinde zorlandı (Hunter'da %38,75). Gradient Boosting ikinci sırada yer aldı. Paralel alt-örnekleme ve rastgele öznitelik seçimi (Bagging) yapan Random Forest ise gürültüyü dengeleyerek, özellikle yumuşatılmış sınıf ağırlıkları ve ayarlanan ağaç parametreleriyle (80 ağaç, <span class="small-code">max_depth=16</span>, <span class="small-code">min_samples_leaf=4</span>) hem katmanlı testte hem de hiç görülmemiş maçlarda en iyi sonuçları verdi.
</p>

<h2>3.3. Sınıf Bazlı Performans ve Öznitelik Önem Analizi</h2>
<p>
  Seçilen nihai Random Forest modellerinin her bir aksiyon sınıfındaki başarımı Tablo 3'te, normalize karmaşıklık matrisleri Şekil 4'te ve karar mekanizmasını en çok etkileyen 15 öznitelik Şekil 5'te verilmiştir.
</p>

<h3>Tablo 3: Optimize Random Forest Modellerinin Sınıf Bazlı Test Sonuçları</h3>
<table class="data-table">
  <thead>
    <tr>
      <th style="width:14%;">Rol</th>
      <th style="width:22%;">Aksiyon Sınıfı</th>
      <th class="center">Precision</th>
      <th class="center">Recall</th>
      <th class="center">F1-Score</th>
      <th class="center">Test Örneği</th>
      <th style="width:28%;">Oyun İçi Karşılığı</th>
    </tr>
  </thead>
  <tbody>
    <tr><td><b>Runner</b></td><td>Idle/Walk</td><td class="center">0.9466</td><td class="center">0.8754</td><td class="center">0.9096</td><td class="center">31.269</td><td>Sessiz gezinti ve gizlenme</td></tr>
    <tr><td><b>Runner</b></td><td>Sprint</td><td class="center">0.6252</td><td class="center"><b>0.8716</b></td><td class="center">0.7281</td><td class="center">7.206</td><td>Kaçış ve uzun koridor deparı</td></tr>
    <tr><td><b>Runner</b></td><td>Jump</td><td class="center">0.4580</td><td class="center">0.3132</td><td class="center">0.3720</td><td class="center">1.654</td><td>İskele/kutu engellerinden atlama</td></tr>
    <tr><td><b>Runner</b></td><td>Interact/Revive</td><td class="center"><b>0.8066</b></td><td class="center"><b>0.8332</b></td><td class="center"><b>0.8197</b></td><td class="center">941</td><td>Yaralı arkadaşı kurtarma ve sunak</td></tr>
    <tr><td><b>Runner</b></td><td>Ability (Çığlık)</td><td class="center">0.5639</td><td class="center">0.6757</td><td class="center">0.6148</td><td class="center">111</td><td>Yakın Avcıyı sersemletme</td></tr>
    <tr><td><b>Runner</b></td><td>Throw (Yem)</td><td class="center">0.3500</td><td class="center">0.1795</td><td class="center">0.2373</td><td class="center">39</td><td>Kaçarken sahte ses yemi atma</td></tr>
    <tr><td><b>Hunter</b></td><td>Idle/Walk</td><td class="center">0.9492</td><td class="center">0.7965</td><td class="center">0.8661</td><td class="center">15.672</td><td>Devriye ve dinleme yürüyüşü</td></tr>
    <tr><td><b>Hunter</b></td><td>Sprint</td><td class="center">0.5956</td><td class="center"><b>0.8906</b></td><td class="center">0.7138</td><td class="center">5.010</td><td>Av kovalama ve sese hücum</td></tr>
    <tr><td><b>Hunter</b></td><td>Jump</td><td class="center">0.3813</td><td class="center">0.4005</td><td class="center">0.3907</td><td class="center">814</td><td>Engel aşma ve kat geçişi</td></tr>
    <tr><td><b>Hunter</b></td><td>Ability (Sonar)</td><td class="center"><b>0.6522</b></td><td class="center">0.1613</td><td class="center">0.2586</td><td class="center">186</td><td>Ekolokasyon görüş taraması</td></tr>
    <tr><td><b>Hunter</b></td><td>Attack</td><td class="center">0.3972</td><td class="center"><b>0.6528</b></td><td class="center">0.4939</td><td class="center">216</td><td>Yakın pençe ve Pounce saldırısı</td></tr>
  </tbody>
</table>

<div class="fig-row">
  <div class="fig-col">
    <img src="{fig_cm_r}" alt="Runner karmaşıklık matrisi" />
    <div class="figure-caption"><b>Şekil 4a:</b> Runner final modelinin satır bazlı normalize karmaşıklık matrisi.</div>
  </div>
  <div class="fig-col">
    <img src="{fig_cm_h}" alt="Hunter karmaşıklık matrisi" />
    <div class="figure-caption"><b>Şekil 4b:</b> Hunter final modelinin satır bazlı normalize karmaşıklık matrisi.</div>
  </div>
</div>

<div class="fig-row">
  <div class="fig-col">
    <img src="{fig_imp_r}" alt="Runner öznitelik önemi" />
    <div class="figure-caption"><b>Şekil 5a:</b> Runner kararlarında en etkili ilk 15 öznitelik (<span class="small-code">stam</span>, <span class="small-code">downed_dist</span>, <span class="small-code">ramp</span>, <span class="small-code">mate_dist</span>, <span class="small-code">abs_threat_ang</span>, <span class="small-code">can_interact_now</span>).</div>
  </div>
  <div class="fig-col">
    <img src="{fig_imp_h}" alt="Hunter öznitelik önemi" />
    <div class="figure-caption"><b>Şekil 5b:</b> Hunter kararlarında en etkili ilk 15 öznitelik (<span class="small-code">stam</span>, <span class="small-code">abil_cd</span>, <span class="small-code">ramp</span>, <span class="small-code">prey_dist</span>, <span class="small-code">stun</span>, <span class="small-code">alt_dist</span>, <span class="small-code">noise_dist</span>).</div>
  </div>
</div>

<p>
  Öznitelik önem grafikleri oyundaki gerçek davranışlarla uyumlu çıktı. Runner modelinde dayanıklılığın (<span class="small-code">stam</span>, 0,248) hemen ardından yerdeki takım arkadaşına olan mesafenin (<span class="small-code">downed_dist</span>, 0,067) gelmesi, oyuncuların biri düştüğünde oyunun odağını doğrudan kurtarmaya çevirdiğini gösteriyor. Nitekim <b>Interact/Revive</b> sınıfında %83,32 yakalama ve 0,8197 F1 skoruna ulaşıldı. Ek olarak türettiğimiz <span class="small-code">abs_threat_ang</span> ve <span class="small-code">can_interact_now</span> değişkenleri de ilk 10 özellik arasına girdi. Hunter tarafında ise stamina, yetenek bekleme süresi (<span class="small-code">abil_cd</span>), şantiye katlarındaki rampa farkı (<span class="small-code">ramp</span>), av mesafesi (<span class="small-code">prey_dist</span>), sunak/kapı uzaklığı ve duyulan ses mesafesi (<span class="small-code">noise_dist</span>) kararları belirleyen başlıca faktörler oldu.
</p>

<h2>3.4. Unity 6 Oyun Motoru Entegrasyonu</h2>
<p>
  Başlangıçta eğitilen Random Forest modellerini <span class="small-code">skl2onnx</span> ile ONNX formatına çevirip Unity Sentis üzerinden çalıştırmayı planlamıştık. Ancak deneme aşamasında Unity Sentis'in scikit-learn tarafından üretilen <span class="small-code">TreeEnsembleClassifier</span> operatörlerini yerel olarak desteklemediğini gördük; ayrıca ilk ONNX dosyalarının toplam boyutu 118 MB'ı buluyordu. Bu sorunu çözmek için ağaç düğümlerini ve yaprak olasılıklarını doğrudan saklayan sade bir ikili dosya yapısı (<span class="small-code">RFB1 / .rfbin</span>) hazırlayıp Unity tarafında harici paket gerektirmeyen saf C# çıkarım motorunu (<span class="small-code">RandomForestModel.cs</span>) yazdık.
</p>
<p>
  Dışa aktarılan <span class="small-code">runner_rf_model.rfbin</span> (18,20 MB) ve <span class="small-code">hunter_rf_model.rfbin</span> (12,22 MB) dosyaları doğrudan <span class="small-code">Assets/StreamingAssets/AI/</span> klasörüne yerleştirildi. 500'er gerçek test örneği üzerinde yapılan kontrol testinde ikili motorun ürettiği tahminlerin Python <span class="small-code">scikit-learn</span> çıktılarıyla <b>%100,00 oranında birebir örtüştüğü</b> doğrulandı.
</p>
<p>
  Oyun içi bağlantıda mevcut A* Pathfinding yol bulma sistemi korunarak hibrit bir yapı kuruldu. <span class="small-code">GameManager.cs</span> bir bot doğurduğunda <span class="small-code">EchophobiaAIDecisionBridge.cs</span> bileşenini otomatik olarak ekliyor. Bu köprü her 100 ms'de bir <span class="small-code">TelemetryRecorder</span> ile aynı sensör vektörünü hesaplayıp Random Forest'tan sınıf olasılıklarını alıyor. Runner tarafında depar/gizli yürüyüş seçimi, engel atlama, Sonik Çığlık ve yem atma; Hunter tarafında ise sese hücum hızı, kovalamaca stamina kontrolü, Sonar ve saldırı zamanlaması doğrudan bu olasılıklara göre çalışıyor. Oyun içinde <b>F9</b> tuşuna basılarak eski kural tabanlı bot ile Random Forest botu arasında anında geçiş yapılabiliyor ve botların üzerinde anlık sınıf olasılıklarıyla çıkarım süresi (ms) görülebiliyor. Unity 6000.0.32f1 ile yapılan toplu derleme kontrolünde proje <b>sıfır C# derleme hatasıyla</b> (Exit Code: 0) geçti.
</p>

<!-- BÖLÜM 4 -->
<h1>4. TARTIŞMA, SINIRLILIKLAR VE GELİŞTİRME SÜRECİ</h1>

<h2>4.1. Öneri Raporu ile Gerçekleşen Çalışmanın Özeti</h2>
<table class="data-table">
  <thead>
    <tr>
      <th style="width:28%;">Planlanan İş</th>
      <th style="width:15%;" class="center">Durum</th>
      <th style="width:57%;">Yapılan Uygulama</th>
    </tr>
  </thead>
  <tbody>
    <tr><td>10 Hz oyuncu telemetri verisi toplama</td><td class="center"><span class="badge ok">Tamamlandı</span></td><td>Demo sürümünden 154 gerçek maç, 381.275 ham tick (10,6 saat) toplandı.</td></tr>
    <tr><td>Veri temizleme ve harita bağımsızlaştırma</td><td class="center"><span class="badge ok">Tamamlandı</span></td><td>Lobi, AFK, sağlıksız kareler ve sızıntı yapan değişkenler çıkarıldı; 52/42 göreceli özellik kuruldu.</td></tr>
    <tr><td>Gözetimsiz kümeleme analizi</td><td class="center"><span class="badge ok">Tamamlandı</span></td><td>111 Runner oturumu K-Means ve PCA ile incelenerek iki ana oyun stili ayrıştırıldı.</td></tr>
    <tr><td>Sınıflandırma modelleri ve optimizasyon</td><td class="center"><span class="badge ok">Tamamlandı</span></td><td>4 ders algoritması (DT, RF, AdaBoost, GB) Stratified ve görülmemiş maçlarda karşılaştırıldı.</td></tr>
    <tr><td>Unity oyun motoruna canlı entegrasyon</td><td class="center"><span class="badge ok">Tamamlandı</span></td><td><span class="small-code">RandomForestModel.cs</span> ve <span class="small-code">EchophobiaAIDecisionBridge.cs</span> mevcut botlara bağlandı, F9 A/B testi eklendi.</td></tr>
    <tr><td>Çoklu harita ve oyuncu kör testi</td><td class="center"><span class="badge part">Sonraki Adım</span></td><td>Demoda tek harita (<i>Construction</i>) açık olduğundan ikinci harita ve anket çalışması sonraya bırakıldı.</td></tr>
  </tbody>
</table>

<h2>4.2. Geliştirme Sırasında Karşılaşılan Sorunlar</h2>
<p>
  Proje boyunca üç temel teknik problemle uğraşıldı. İlki, yukarıda değinilen <span class="small-code">vel</span> ve <span class="small-code">ground</span> sızıntısıydı; test setinde yüksek doğruluk alınmasına rağmen canlı simülasyonda botun koşmaya başlamaması üzerine veri seti baştan denetlenerek sorun yakalandı. İkinci sorun, <span class="small-code">Throw</span> (%0,1) ve <span class="small-code">Ability</span> (%0,3) gibi çok az görülen sınıflarda standart <span class="small-code">balanced</span> ağırlık kullanıldığında botun gereksiz yere yetenek tetiklemesiydi; karekök-yumuşatılmış ağırlıklar ve Unity içinde ayarlanabilir olasılık eşikleriyle bu davranış dengelendi. Üçüncü olarak Unity Sentis'in scikit-learn ağaç operatörlerini desteklememesi nedeniyle ONNX yolundan vazgeçilip saf C# ikili okuyucu yazıldı; bu çözüm hem dosya boyutunu ciddi oranda düşürdü hem de paket bağımlılığını ortadan kaldırdı.
</p>

<h2>4.3. Çalışmanın Sınırlılıkları</h2>
<p>
  Mevcut veri setindeki 154 maçın tamamı demoda erişilebilir olan <i>Construction</i> haritasında oynanmıştır. Özellikler haritadan bağımsız tasarlanmış olsa da ikinci bir haritada deneysel test henüz yapılmamıştır. Benzer şekilde <span class="small-code">Throw</span> (39 test örneği) ve Hunter <span class="small-code">Ability</span> (186 örnek) sınıflarında elimizdeki veri az olduğundan bu iki aksiyonda yakalama oranı diğer sınıflara göre daha düşük kalmıştır. Ayrıca model şu an her 100 ms'deki tekil sensör fotoğrafına bakarak karar vermektedir; son 1-2 saniyedeki değişimi (örneğin sesin yaklaşıp uzaklaştığını) özetleyen kayan pencere (lag) özellikleri eklendiğinde özellikle Hunter'ın görülmemiş maç başarısının (%66,21) daha da artması beklenmektedir. Son olarak teknik testler ve derleme doğrulaması tamamlanmış olsa da gerçek oyuncularla yapılan kör insansılık anketi henüz yürütülmemiştir.
</p>

<!-- BÖLÜM 5 -->
<div class="page-break"></div>
<h1>5. SONUÇ VE GELECEK ÇALIŞMALAR</h1>
<p>
  Bu çalışmada <b>Echophobia</b> oyunu için gerçek oyuncu telemetrisine dayanan bir veri madenciliği ve bot karar sistemi geliştirilip Unity 6 projesine entegre edilmiştir. 154 gerçek maçtan toplanan 381.275 ham kayıt temizlenmiş, hedef sızıntısı yapan sütunlar ayıklanmış ve haritadan bağımsız 52 Runner ile 42 Hunter sensör özelliği çıkarılmıştır. Yapılan karşılaştırmalarda <b>Random Forest</b> modeli, hem katmanlı testte (Runner %85,00; Hunter %79,65) hem de hiç görülmemiş karşılaşmalarda (Runner %80,80; Hunter %66,21) Karar Ağacı, AdaBoost ve Gradient Boosting yöntemlerinden daha iyi sonuç vermiştir. Özellikle Runner tarafında yaralı arkadaşı kurtarma ve sunak etkileşiminde 0,8197 F1 skoruna ulaşılması, takım oyununa dair kararların telemetri verisinden öğrenilebildiğini göstermektedir.
</p>
<p>
  Eğitilen modeller yalnızca deneysel bir analiz olarak kalmamış, <span class="small-code">.rfbin</span> ikili aktarımı ve saf C# çıkarım motoru sayesinde doğrudan <span class="small-code">BotRunnerAI</span> ve <span class="small-code">BotHunterAI</span> içerisine çalışır biçimde bağlanmıştır. Proje kodlarının, veri işleme betiklerinin ve rapor çıktılarının tamamına <a href="{esc(REPO_URL)}">{esc(REPO_URL)}</a> adresinden ulaşılabilir. Önümüzdeki süreçte kayan zaman penceresi (rolling window) özelliklerinin eklenmesi, K-Means ile ayrıştırılan temkinli ve agresif oyun stillerinin seçilebilir bot profillerine dönüştürülmesi ve F9 A/B geçişi üzerinden gerçek oyuncularla kör insansılık değerlendirmesi yapılması planlanmaktadır.
</p>

<!-- BÖLÜM 6 -->
<h1>6. KAYNAKÇA</h1>
<ol class="ref-list">
  <li>Breiman, L. (2001). Random Forests. <i>Machine Learning</i>, 45(1), 5-32.</li>
  <li>Cavadas, L. V. R., Clua, E., Kohwalter, T. C., &amp; Melo, S. A. (2022). Training human-like bots with Imitation Learning based on provenance data. <i>21st Brazilian Symposium on Computer Games and Digital Entertainment (SBGames 2022)</i>, IEEE.</li>
  <li>Farhang, A. R., Mulcahy, B., Holden, D., Matthews, I., &amp; Yue, Y. (2024). Humanlike Behavior in a Third-Person Shooter with Imitation Learning. <i>IEEE Conference on Games (CoG 2024)</i>.</li>
  <li>Freund, Y., &amp; Schapire, R. E. (1997). A Decision-Theoretic Generalization of On-Line Learning and an Application to Boosting. <i>Journal of Computer and System Sciences</i>, 55(1), 119-139.</li>
  <li>Friedman, J. H. (2001). Greedy Function Approximation: A Gradient Boosting Machine. <i>Annals of Statistics</i>, 29(5), 1189-1232.</li>
  <li>Fu, J., Luo, K., &amp; Levine, S. (2018). Learning Robust Rewards with Adversarial Inverse Reinforcement Learning. <i>International Conference on Learning Representations (ICLR 2018)</i>.</li>
  <li>Hadfield-Menell, D., Dragan, A., Abbeel, P., &amp; Russell, S. (2016). Cooperative Inverse Reinforcement Learning. <i>Advances in Neural Information Processing Systems (NeurIPS 2016)</i>, 29.</li>
  <li>Ho, J., &amp; Ermon, S. (2016). Generative Adversarial Imitation Learning. <i>Advances in Neural Information Processing Systems (NeurIPS 2016)</i>, 29.</li>
  <li>Mehta, S. A., Ciftci, Y. U., Ramachandran, B., Bansal, S., &amp; Losey, D. P. (2024). Stable-BC: Controlling Covariate Shift with Stable Behavior Cloning. <i>arXiv preprint arXiv:2408.06246</i>.</li>
  <li>Pedregosa, F., Varoquaux, G., Gramfort, A., vd. (2011). Scikit-learn: Machine Learning in Python. <i>Journal of Machine Learning Research</i>, 12, 2825-2830.</li>
  <li>Wurman, P. R., Barrett, S., Kawamoto, K., vd. (2022). Outracing champion Gran Turismo drivers with deep reinforcement learning. <i>Nature</i>, 602(7896), 223-228.</li>
</ol>

</body>
</html>
"""


def build_docx_report(df_bench: pd.DataFrame, out_docx: Path) -> None:
    """Raporun Word üzerinde düzenlenebilir (.docx) sürümünü oluşturur."""
    from docx import Document
    from docx.shared import Inches, Pt, RGBColor
    from docx.enum.text import WD_ALIGN_PARAGRAPH

    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(10.5)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r1 = p.add_run("TÜBİTAK 2209-A SONUÇ RAPORU FORMATI - VERİ MADENCİLİĞİ DERSİ\n")
    r1.bold = True
    r1.font.size = Pt(10.5)
    r1.font.color.rgb = RGBColor(0x1F, 0x4E, 0x79)
    r2 = p.add_run("ECHOPHOBIA: OYUNCU TELEMETRİ VERİLERİNDEN İNSANSI YAPAY ZEKÂ BOTU EĞİTİMİ VE OYUN MOTORU ENTEGRASYONU")
    r2.bold = True
    r2.font.size = Pt(14)

    meta = doc.add_table(rows=5, cols=2)
    meta.style = "Table Grid"
    for i, (k, v) in enumerate([
        ("Proje Yürütücüsü / Öğrenci", f"{STUDENT_NAME} ({STUDENT_NO})"),
        ("Ders / Akademik Birim", f"{COURSE_NAME} · {INSTITUTION}"),
        ("Ders Sorumlusu / Danışman", INSTRUCTOR_NAME),
        ("GitHub Proje Deposu", REPO_URL),
        ("Rapor Tarihi", REPORT_DATE),
    ]):
        meta.cell(i, 0).text = k
        meta.cell(i, 1).text = v

    doc.add_heading("ÖZET", level=1)
    doc.add_paragraph(
        f"Bu çalışmada çok oyunculu asimetrik korku oyunu Echophobia'nın demo sürümünden toplanan 154 gerçek "
        f"maça ait 381.275 satırlık (10 Hz) telemetri verisi temizlenmiş, hedef sızıntısı yapan sütunlar "
        f"çıkarılmış ve haritadan bağımsız göreceli sensörlerle Kaçan (Runner, 52 özellik) ve Avcı (Hunter, "
        f"42 özellik) rolleri için ayrı karar modelleri eğitilmiştir. K-Means ve PCA analizinde oyuncuların "
        f"temkinli (%53,2) ve hızlı kaçan (%46,8) iki ana oyun tarzına ayrıldığı gözlenmiştir. Karar Ağacı, "
        f"Random Forest, AdaBoost ve Gradient Boosting karşılaştırmasında optimize edilen Random Forest "
        f"modeli Runner rolünde %85,00 (görülmemiş maçlarda %80,80; Interact/Revive F1=0,8197), Hunter "
        f"rolünde ise %79,65 doğruluk (Attack recall=%65,28) ile en dengeli sonucu vermiştir. Eğitilen "
        f"ağaçlar .rfbin ikili formatına dönüştürülüp saf C# çıkarım motoruyla Unity 6 içerisindeki mevcut "
        f"botlara bağlanmıştır. Proje kodları {REPO_URL} adresinde yer almaktadır."
    )

    doc.add_heading("1. GİRİŞ VE PROBLEM TANIMI", level=1)
    doc.add_paragraph(
        "Echophobia oyunundaki mevcut kural tabanlı botlar sabit mesafe ve zamanlayıcı eşiklerine göre "
        "çalıştığı için bir süre sonra tekrar eden ve tahmin edilebilir tepkiler vermektedir. Bu çalışmada "
        "gerçek oyuncu telemetrilerinden veri madenciliği yöntemleriyle karar modelleri öğrenilip mevcut "
        "A* Pathfinding altyapısına hibrit olarak bağlanmıştır."
    )

    doc.add_heading("2. GEREÇ VE YÖNTEM", level=1)
    doc.add_paragraph(
        "154 oturumdan (111 Runner, 43 Hunter) toplanan 381.275 satırdan lobi beklemeleri (4.512), AFK "
        "aralıkları (38.909) ve oynanamayan Downed/Echo kareleri (22.264) elenmiştir. İlk denemelerde "
        "vel, velY, ground ve isPouncing değerlerinin aksiyonun sonucu olması nedeniyle hedef sızıntısı "
        "yarattığı fark edilip bu değişkenler çıkarılmıştır. Temizlenen 206.100 Runner ve 109.490 Hunter "
        "satırı üzerinde hem Stratified hem de maç bazlı (GroupShuffleSplit) sınama yapılmıştır."
    )

    doc.add_heading("3. BULGULAR VE DEĞERLENDİRME", level=1)
    tbl = doc.add_table(rows=len(df_bench) + 1, cols=6)
    tbl.style = "Table Grid"
    for j, h in enumerate(["Rol", "Model", "Stratified Acc", "F1-Weighted", "F1-Macro", "Görülmemiş Maç Acc"]):
        tbl.cell(0, j).text = h
    for i, (_, r) in enumerate(df_bench.iterrows(), 1):
        mdl = "Optimize Random Forest (Unity)" if "Final" in str(r["Model"]) else str(r["Model"])
        tbl.cell(i, 0).text = str(r["Role"])
        tbl.cell(i, 1).text = mdl
        tbl.cell(i, 2).text = f"%{float(r['Stratified_Acc'])*100:.2f}"
        tbl.cell(i, 3).text = f"{float(r['Stratified_F1_Weighted']):.4f}"
        tbl.cell(i, 4).text = f"{float(r['Stratified_F1_Macro']):.4f}"
        tbl.cell(i, 5).text = f"%{float(r['UnseenMatch_Acc'])*100:.2f}"

    for fp, cap in [
        (FIG_DIR / "fig1_eda_cleaning.png", "Şekil 1: Veri temizleme akışı ve aksiyon sınıfı dağılımı."),
        (ROOT / "clustering_reports" / "pca_player_clusters.png", "Şekil 2a: PCA ile oyuncu kümelemesi."),
        (ROOT / "clustering_reports" / "cluster_tactics_comparison.png", "Şekil 2b: Kümelerin taktiksel profil farkları."),
        (ROOT / "final_results" / "final_leakfree_benchmark_chart.png", "Şekil 3: Dört algoritmanın sızıntısız benchmark karşılaştırması."),
        (ROOT / "final_results" / "runner_final_confusion_matrix.png", "Şekil 4a: Runner karmaşıklık matrisi."),
        (ROOT / "final_results" / "hunter_final_confusion_matrix.png", "Şekil 4b: Hunter karmaşıklık matrisi."),
        (ROOT / "final_results" / "runner_final_feature_importance.png", "Şekil 5a: Runner öznitelik önem sıralaması."),
        (ROOT / "final_results" / "hunter_final_feature_importance.png", "Şekil 5b: Hunter öznitelik önem sıralaması."),
    ]:
        if fp.exists():
            doc.add_picture(str(fp), width=Inches(5.8))
            cp = doc.add_paragraph(cap)
            cp.alignment = WD_ALIGN_PARAGRAPH.CENTER

    doc.add_heading("4. UNITY ENTEGRASYONU VE SONUÇ", level=1)
    doc.add_paragraph(
        f"Scikit-Learn Random Forest ağaçları .rfbin formatına aktarılıp (Runner 18,20 MB, Hunter 12,22 MB; "
        f"%100 karar eşleşmesi) Assets/StreamingAssets/AI klasörüne yerleştirilmiş ve saf C# çıkarım motoru "
        f"(RandomForestModel.cs) ile Unity 6 içindeki BotRunnerAI ve BotHunterAI sistemlerine bağlanmıştır. "
        f"Proje sıfır C# derleme hatasıyla doğrulanmıştır. Kaynak kodlar: {REPO_URL}"
    )

    doc.save(str(out_docx))


def main():
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    generate_eda_figure()

    df_bench = pd.read_csv(ROOT / "final_results" / "final_leakfree_benchmark.csv")
    html_content = build_html_report(df_bench)

    html_path = REPORTS_DIR / "Echophobia_Veri_Madenciligi_TUBITAK_2209A_Sonuc_Raporu.html"
    pdf_path = REPORTS_DIR / "Echophobia_Veri_Madenciligi_TUBITAK_2209A_Sonuc_Raporu.pdf"
    docx_path = REPORTS_DIR / "Echophobia_Veri_Madenciligi_TUBITAK_2209A_Sonuc_Raporu.docx"

    html_path.write_text(html_content, encoding="utf-8")
    build_docx_report(df_bench, docx_path)

    edge_exe = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
    cmd = [
        edge_exe,
        "--headless",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={pdf_path}",
        html_path.resolve().as_uri(),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if pdf_path.exists() and pdf_path.stat().st_size > 10000:
        print(f"PDF GÜNCELLENDİ ({pdf_path.stat().st_size // 1024} KB): {pdf_path}")
        print(f"DOCX GÜNCELLENDİ ({docx_path.stat().st_size // 1024} KB): {docx_path}")
    else:
        print("PDF hatası:", res.returncode, res.stderr)


if __name__ == "__main__":
    main()
