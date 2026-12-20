"""Makale şekilleri (600 dpi, PNG + PDF), İngilizce veya Türkçe etiketlerle.

Kaydedilen tablolardan (outputs/tables) ve seans önbelleğinden üretilir; model eğitimi
gerektiren tek şekil (karışıklık matrisi + ROC) ana deneydeki kişi bazlı bölmeyi ve
CV ile seçilen LogReg ayarını AYNEN yeniden kurar (aynı tohum -> aynı sonuç).

Kullanım:  python -m src.paper_figures --lang en     (veya --lang tr)
"""
from __future__ import annotations

import argparse
import ast

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, roc_curve, auc

from . import config as C
from . import plots  # noqa: F401  (aynı rcParams)
from .models import make_pipeline
from .split import subject_level_split

L = {
    "en": dict(HC="Healthy", H="Hip", K="Knee", A="Ankle", C="Calcaneus",
               stance="Stance phase (%)", fv="Vertical GRF (BW)", fap="Anterior–posterior GRF (BW)",
               macro="Macro-F1", hcf1="Healthy-class F1", own="Own cohort (all test sessions)", same="Own cohort (same subjects, subject level)",
               clean="Clean sessions of the same subjects", trial="Trial-wise", session="Session-wise",
               subject="Subject-wise", auc="AUC (healthy vs. patient)", demo="Demographics only",
               grf="GRF only", rand="Random (unmatched)", matched="Demographically matched",
               pred="Predicted", true="True", fpr="False positive rate", tpr="True positive rate",
               test_ci="Test macro-F1 (95% bootstrap CI)", cv="CV macro-F1",
               coh=["C0\nclean", "C1\n+speeds", "C2\n+orthoses", "C3\nall data"],
               leak_x="Macro-F1 (four patient classes, Random Forest)",
               flow=["GaitRec metadata\n2,295 subjects · 8,971 sessions",
                     "Cohort filters\n(initial session, self-selected speed,\nno orthopaedic shoe/insole)",
                     "Clean cohort C0\n1,855 subjects (1 session each)",
                     "Session-level features\nmean curves (10 signals) →\n120 handcrafted + 2 variability + 210 curve",
                     "Subject-wise split\n80% train / 20% test\n(StratifiedGroupKFold)",
                     "Pipeline fitted on train only\nmedian imputer → scaler → model\n5-fold subject-wise inner CV",
                     "Six models\nLR · KNN · SVM · RF · HistGB · MLP",
                     "Shortcut audit (A–F)\nleakage levels · cohort ablation ·\nconfound decoding · matching"]),
    "tr": dict(HC="Sağlıklı", H="Kalça", K="Diz", A="Ayak bileği", C="Kalkaneus",
               stance="Duruş fazı (%)", fv="Dikey GRF (VA)", fap="Ön-arka GRF (VA)",
               macro="Macro-F1", hcf1="Sağlıklı sınıfı F1", own="Kendi kohortu (tüm test seansları)", same="Kendi kohortu (aynı kişiler, kişi düzeyi)",
               clean="Aynı kişilerin temiz seansları", trial="Deneme bazlı", session="Seans bazlı",
               subject="Kişi bazlı", auc="AUC (sağlıklı vs hasta)", demo="Yalnız demografi",
               grf="Yalnız GRF", rand="Rastgele (eşleştirmesiz)", matched="Demografik eşleştirilmiş",
               pred="Tahmin", true="Gerçek", fpr="Yanlış pozitif oranı", tpr="Doğru pozitif oranı",
               test_ci="Test macro-F1 (%95 bootstrap GA)", cv="CV macro-F1",
               coh=["C0\ntemiz", "C1\n+hızlar", "C2\n+ortezler", "C3\ntüm veri"],
               leak_x="Macro-F1 (dört hasta sınıfı, Random Forest)",
               flow=["GaitRec metadata\n2.295 kişi · 8.971 seans",
                     "Kohort filtreleri\n(ilk seans, kendi hızı,\nortopedik ayakkabı/tabanlık yok)",
                     "Temiz kohort C0\n1.855 kişi (kişi başına 1 seans)",
                     "Seans düzeyi öznitelikler\nortalama eğriler (10 sinyal) →\n120 el yapımı + 2 değişkenlik + 210 eğri",
                     "Kişi bazlı bölme\n%80 train / %20 test\n(StratifiedGroupKFold)",
                     "Pipeline yalnız train ile fit\nmedyan doldurma → ölçekleme → model\n5 katlı kişi bazlı iç CV",
                     "Altı model\nLR · KNN · SVM · RF · HistGB · MLP",
                     "Kısayol denetimi (A–F)\nsızıntı kademeleri · kohort ablasyonu ·\nkarıştırıcı tahmini · eşleştirme"]),
}
BLUE, GREY, RED = "#1f4e79", "#9e9e9e", "#c0504d"


def _save(fig, name, lang):
    C.FIG_DIR.mkdir(parents=True, exist_ok=True)
    stem = C.FIG_DIR / f"paper_{lang}_{name}"
    fig.savefig(f"{stem}.png", dpi=C.FIG_DPI, bbox_inches="tight")
    fig.savefig(f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_flow(lang):
    t = L[lang]["flow"]
    fig, ax = plt.subplots(figsize=(7.0, 5.2))
    ax.axis("off")
    pos = [(0.25, 0.90), (0.25, 0.70), (0.25, 0.50), (0.25, 0.28), (0.75, 0.90), (0.75, 0.70), (0.75, 0.50), (0.75, 0.28)]
    for i, ((x, y), s) in enumerate(zip(pos, t)):
        col = "#e8eef6" if i < 7 else "#fbe9e7"
        ax.add_patch(FancyBboxPatch((x - 0.22, y - 0.075), 0.44, 0.15, boxstyle="round,pad=0.01",
                                    fc=col, ec=BLUE if i < 7 else RED, lw=1))
        ax.text(x, y, s, ha="center", va="center", fontsize=7.5)
    arrows = [(0, 1), (1, 2), (2, 3), (4, 5), (5, 6), (6, 7)]
    for a, b in arrows:
        (x1, y1), (x2, y2) = pos[a], pos[b]
        ax.annotate("", (x2, y2 + 0.078), (x1, y1 - 0.078), arrowprops=dict(arrowstyle="->", lw=1))
    # sol sütunun sonundan sağ sütunun başına: kutuların arasından geçen kırık çizgi
    ax.plot([0.47, 0.50, 0.50], [0.28, 0.28, 0.90], color="k", lw=1)
    ax.annotate("", (0.53, 0.90), (0.50, 0.90), arrowprops=dict(arrowstyle="->", lw=1))
    ax.set_xlim(0, 1); ax.set_ylim(0.17, 1.0)
    _save(fig, "fig1_pipeline", lang)


def fig_curves(lang, X_sess, info, clean):
    l = L[lang]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    x = np.arange(C.N_POINTS)
    cols = {"HC": "k", "H": "#1f77b4", "K": "#2ca02c", "A": "#ff7f0e", "C": "#d62728"}
    # Eğri öznitelikleri her 5. noktada saklı (21 nokta) -> bu şekil için yeterli
    pts = np.arange(0, C.N_POINTS, C.CURVE_STEP)
    for ax, comp, ylab in [(axes[0], "F_V", l["fv"]), (axes[1], "F_AP", l["fap"])]:
        colsel = [f"curve_{comp}_left_{i:03d}" for i in pts]
        for c in C.CLASS_ORDER:
            ids = clean[info.loc[clean, "CLASS_LABEL"] == c]
            m = X_sess.loc[ids, colsel].mean().to_numpy()
            s = X_sess.loc[ids, colsel].std().to_numpy()
            ax.plot(pts, m, color=cols[c], lw=1.2, label=f"{l[c]} (n={len(ids)})")
            ax.fill_between(pts, m - s, m + s, color=cols[c], alpha=0.08)
        ax.set_xlabel(l["stance"]); ax.set_ylabel(ylab); ax.grid(alpha=0.3)
    axes[0].legend(fontsize=6.5, frameon=False)
    fig.tight_layout()
    _save(fig, "fig2_mean_curves", lang)


def fig_models(lang, X_sess, info, clean):
    """(a) model karşılaştırması (table3), (b) CV-en iyi LogReg karışıklık matrisi, (c) ROC."""
    l = L[lang]
    t3 = pd.read_csv(C.TAB_DIR / "table3_model_comparison.csv").sort_values("test_f1_macro")
    y = info.loc[clean, "CLASS_LABEL"].reset_index(drop=True)
    g = info.loc[clean, "SUBJECT_ID"].reset_index(drop=True)
    X = X_sess.loc[clean].reset_index(drop=True)
    tr, te = subject_level_split(y, g)
    params = ast.literal_eval(t3.set_index("model").loc["LogReg", "best_params"].replace("null", "None"))
    est = make_pipeline(LogisticRegression(C=params["model__C"], max_iter=5000, class_weight="balanced"))
    est.fit(X.iloc[tr], y.iloc[tr])                    # fit YALNIZCA train
    pred, proba = est.predict(X.iloc[te]), est.predict_proba(X.iloc[te])
    f1 = f1_score(y.iloc[te], pred, average="macro")
    assert abs(f1 - t3.set_index("model").loc["LogReg", "test_f1_macro"]) < 1e-6, f"Yeniden üretim tutmadı: {f1}"

    fig = plt.figure(figsize=(7.4, 5.6))
    ax1 = fig.add_subplot(2, 1, 1)
    yy = np.arange(len(t3))
    ax1.errorbar(t3["test_f1_macro"], yy, xerr=[t3["test_f1_macro"] - t3["ci_low"], t3["ci_high"] - t3["test_f1_macro"]],
                 fmt="o", color=BLUE, capsize=3, label=l["test_ci"])
    ax1.plot(t3["cv_f1_macro_mean"], yy, "s", color=GREY, ms=5, label=l["cv"])
    ax1.set_yticks(yy, t3["model"]); ax1.set_xlabel(l["macro"]); ax1.grid(axis="x", alpha=0.3)
    ax1.legend(fontsize=7, frameon=False, loc="lower right"); ax1.set_title("(a)", loc="left", fontsize=9)

    ax2 = fig.add_subplot(2, 2, 3)
    cm = confusion_matrix(y.iloc[te], pred, labels=C.CLASS_ORDER, normalize="true")
    ax2.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    names = [l[c] for c in C.CLASS_ORDER]
    ax2.set_xticks(range(5), names, rotation=45, ha="right", fontsize=7); ax2.set_yticks(range(5), names, fontsize=7)
    for i in range(5):
        for j in range(5):
            ax2.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=6.5,
                     color="white" if cm[i, j] > 0.5 else "black")
    ax2.set_xlabel(l["pred"]); ax2.set_ylabel(l["true"]); ax2.set_title("(b) LogReg", loc="left", fontsize=9)

    ax3 = fig.add_subplot(2, 2, 4)
    cols = {"HC": "k", "H": "#1f77b4", "K": "#2ca02c", "A": "#ff7f0e", "C": "#d62728"}
    for k, c in enumerate(est.classes_):
        fpr, tpr, _ = roc_curve(y.iloc[te] == c, proba[:, k])
        ax3.plot(fpr, tpr, color=cols[c], lw=1.1, label=f"{l[c]} ({auc(fpr, tpr):.2f})")
    ax3.plot([0, 1], [0, 1], "--", color="grey", lw=0.8)
    ax3.set_xlabel(l["fpr"]); ax3.set_ylabel(l["tpr"]); ax3.legend(fontsize=6.5, frameon=False)
    ax3.set_title("(c) ROC (one-vs-rest)" if lang == "en" else "(c) ROC (bire karşı hepsi)", loc="left", fontsize=9)
    fig.tight_layout()
    _save(fig, "fig3_models", lang)
    return cm


def fig_leakage(lang):
    l = L[lang]
    lk = pd.read_csv(C.TAB_DIR / "table13_leakage_three_level.csv")
    labels = [l["trial"], l["session"], l["subject"]]
    fig, ax = plt.subplots(figsize=(5.2, 2.4))
    ax.barh(labels[::-1], lk["macro_f1_mean"][::-1], xerr=lk["macro_f1_std"][::-1], capsize=3,
            color=[BLUE, "#4f81bd", RED])
    for i, v in enumerate(lk["macro_f1_mean"][::-1]):
        ax.text(v + 0.012, i, f"{v:.3f}", va="center", fontsize=8)
    ax.set_xlabel(l["leak_x"]); ax.set_xlim(0, 0.85); ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    _save(fig, "fig4_leakage", lang)


def fig_ablation(lang):
    l = L[lang]
    s = pd.read_csv(C.TAB_DIR / "table8_cohort_ablation.csv")
    cohorts = list(dict.fromkeys(s["kohort"]))
    models = ["LogReg", "RandomForest", "MLP"]
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.8), sharey=True)
    x = np.arange(len(cohorts))
    for ax, m in zip(axes, models):
        d = s[s["model"] == m]
        bars = [("kendi kohortu", GREY, l["own"]), ("kendi kohortu (ortak kişiler, kişi düzeyi)", "#9dc3e6", l["same"]), ("temiz test", BLUE, l["clean"])]
        for i, (test, col, lab) in enumerate(bars):
            dd = d[d["test"] == test].set_index("kohort").loc[cohorts]
            ax.bar(x + (i - 1) * 0.27, dd["hc_f1_mean"], 0.27, yerr=dd["hc_f1_std"], capsize=1.5, color=col, label=lab)
        ax.set_xticks(x, l["coh"], fontsize=7); ax.set_title(m, fontsize=9); ax.grid(axis="y", alpha=0.3)
        ax.set_ylim(0, 1)
    axes[0].set_ylabel(l["hcf1"])
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=3, frameon=False, fontsize=7, bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout()
    _save(fig, "fig5_cohort_ablation", lang)


def fig_matched(lang):
    l = L[lang]
    m = pd.read_csv(C.TAB_DIR / "table12_matched_analysis.csv")
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.8), sharey=True)
    for ax, fs, title in zip(axes, ["Yalnız demografi", "Yalnız GRF"], [l["demo"], l["grf"]]):
        d = m[m["öznitelik"] == fs]
        models = list(dict.fromkeys(d["model"]))
        x = np.arange(len(models))
        for i, (smp, col, lab) in enumerate([("Rastgele (eşleştirmesiz)", GREY, l["rand"]),
                                             ("Demografik eşleştirilmiş", BLUE, l["matched"])]):
            dd = d[d["örneklem"] == smp].set_index("model").loc[models]
            ax.bar(x + (i - 0.5) * 0.38, dd["auc_mean"], 0.38, yerr=dd["auc_std"], capsize=3, color=col, label=lab)
        ax.axhline(0.5, ls="--", lw=0.8, color="k"); ax.set_xticks(x, models); ax.set_title(title, fontsize=9)
        ax.set_ylim(0.2, 1.0); ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel(l["auc"]); axes[0].legend(fontsize=7, frameon=False, loc="upper left")
    fig.tight_layout()
    _save(fig, "fig6_matched", lang)


def make_all(lang="en"):
    from .shortcut import build_session_table, define_cohorts
    from .data_loading import load_metadata
    X_sess, info, _ = build_session_table()
    clean = define_cohorts(info, load_metadata())["C0: Temiz kohort"]
    fig_flow(lang)
    fig_curves(lang, X_sess, info, clean)
    fig_models(lang, X_sess, info, clean)
    fig_leakage(lang)
    fig_ablation(lang)
    fig_matched(lang)
    print(f"Makale şekilleri ({lang}) -> {C.FIG_DIR}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", default="en", choices=["en", "tr"])
    make_all(ap.parse_args().lang)
