"""Sonuç şekilleri (600 dpi, PNG + PDF).

Her fonksiyon şekli kaydeder ve Figure nesnesini döndürür (notebook içinde gösterilebilmesi için).
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve
from sklearn.preprocessing import label_binarize

from . import config as C
from .data_loading import curve_columns

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                     "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
COLORS = {"HC": "#4C72B0", "H": "#DD8452", "K": "#55A868", "A": "#C44E52", "C": "#8172B3"}


def _save(fig, name):
    C.FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(C.FIG_DIR / f"{name}.png", dpi=C.FIG_DPI, bbox_inches="tight")
    fig.savefig(C.FIG_DIR / f"{name}.pdf", bbox_inches="tight")
    return fig


def class_distribution(y, name="fig1_class_distribution"):
    counts = pd.Series(y).value_counts().reindex(C.CLASS_ORDER)
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.bar([C.CLASS_NAMES_TR[c] for c in counts.index], counts.values,
           color=[COLORS[c] for c in counts.index])
    for i, v in enumerate(counts.values):
        ax.text(i, v, str(v), ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("Kişi sayısı")
    ax.set_title("Kohorttaki sınıf dağılımı")
    return _save(fig, name)


def mean_curves_by_class(mean_curves: pd.DataFrame, component="F_V", side="left",
                         name="fig2_mean_curves"):
    """Sınıf başına ortalama eğri ± 1 SD (veri keşfi şekli)."""
    cols = curve_columns(component, side)
    x = np.linspace(0, 100, C.N_POINTS)
    fig, ax = plt.subplots(figsize=(6, 3.5))
    for c in C.CLASS_ORDER:
        sub = mean_curves.loc[mean_curves["CLASS_LABEL"] == c, cols]
        if sub.empty:
            continue
        m, s = sub.mean().values, sub.std().values
        ax.plot(x, m, color=COLORS[c], label=C.CLASS_NAMES_TR[c], lw=1.5)
        ax.fill_between(x, m - s, m + s, color=COLORS[c], alpha=0.12)
    ax.set_xlabel("Duruş fazı (%)")
    ax.set_ylabel(f"{component} ({side}) [vücut ağırlığı]" if component.startswith("F") else f"{component} ({side})")
    ax.legend(frameon=False, ncol=5, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.15))
    return _save(fig, f"{name}_{component}_{side}")


def model_comparison(summary: pd.DataFrame, name="fig4_model_comparison"):
    """Test macro-F1 + bootstrap %95 GA hata çubukları."""
    df = summary.sort_values("test_f1_macro")
    err = np.vstack([df["test_f1_macro"] - df["ci_low"], df["ci_high"] - df["test_f1_macro"]])
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    ax.barh(df["model"], df["test_f1_macro"], xerr=err, color="#8C8C8C", capsize=3)
    ax.set_xlabel("Test macro-F1 (%95 bootstrap GA)")
    ax.set_xlim(0, 1)
    return _save(fig, name)


def confusion_heatmap(cm: pd.DataFrame, title: str, name="fig5_confusion_matrix"):
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    im = ax.imshow(cm.values, cmap="Blues", vmin=0, vmax=1)
    labels = [C.CLASS_NAMES_TR[c] for c in cm.index]
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            v = cm.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if v > 0.5 else "black")
    ax.set_xlabel("Tahmin")
    ax.set_ylabel("Gerçek")
    ax.set_title(title, fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.046)
    return _save(fig, name)


def roc_curves(y_true, y_proba, classes, title: str, name="fig6_roc_curves"):
    yb = label_binarize(y_true, classes=list(classes))
    fig, ax = plt.subplots(figsize=(4.5, 4))
    for k, c in enumerate(classes):
        fpr, tpr, _ = roc_curve(yb[:, k], y_proba[:, k])
        ax.plot(fpr, tpr, color=COLORS[c], lw=1.4, label=C.CLASS_NAMES_TR[c])
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set_xlabel("Yanlış pozitif oranı")
    ax.set_ylabel("Doğru pozitif oranı")
    ax.set_title(title, fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    return _save(fig, name)


def ann_results(ann_df: pd.DataFrame, name="fig7_ann_experiments"):
    """Mimariye göre CV macro-F1 (her nokta bir konfigürasyon)."""
    fig, ax = plt.subplots(figsize=(6, 3.2))
    archs = list(dict.fromkeys(ann_df["mimari"]))
    rng = np.random.default_rng(0)          # noktalar üst üste binmesin diye küçük yatay kaydırma
    for i, a in enumerate(archs):
        sub = ann_df[ann_df["mimari"] == a]
        for _, r in sub.iterrows():
            marker = "o" if r["aktivasyon"] == "relu" else "s"
            ax.errorbar(i + rng.uniform(-0.2, 0.2), r["cv_f1_macro_mean"],
                        yerr=r["cv_f1_macro_std"], fmt=marker, ms=4, color="#4C72B0", alpha=0.7, capsize=2)
    ax.set_xticks(range(len(archs)), archs, rotation=15)
    ax.set_ylabel("CV macro-F1")
    ax.set_title("MLP konfigürasyonları (● relu, ■ tanh)", fontsize=10)
    return _save(fig, name)


def mlp_loss_curve(mlp_estimator, name="fig8_mlp_learning_curve"):
    m = mlp_estimator.named_steps["model"]
    fig, ax1 = plt.subplots(figsize=(5, 3))
    ax1.plot(m.loss_curve_, color="#4C72B0", label="Eğitim kaybı")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Kayıp (cross-entropy)")
    if getattr(m, "validation_scores_", None) is not None:
        ax2 = ax1.twinx()
        ax2.plot(m.validation_scores_, color="#C44E52", label="Doğrulama doğruluğu")
        ax2.set_ylabel("Doğrulama doğruluğu")
        ax2.spines["right"].set_visible(True)
    fig.legend(frameon=False, fontsize=8, loc="upper center", ncol=2)
    return _save(fig, name)


def importance_plot(imp: pd.DataFrame, name="fig9_permutation_importance"):
    df = imp.iloc[::-1]
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.barh(df["feature"], df["importance_mean"], xerr=df["importance_std"], color="#55A868", capsize=2)
    ax.set_xlabel("Macro-F1 düşüşü (permutation importance)")
    ax.tick_params(axis="y", labelsize=7)
    return _save(fig, name)


def leakage_plot(leak_df: pd.DataFrame, name="fig10_leakage_experiment"):
    fig, ax = plt.subplots(figsize=(5, 2.6))
    ax.barh(leak_df["bölme"], leak_df["macro_f1_mean"], xerr=leak_df["macro_f1_std"],
            color=["#C44E52", "#55A868"], capsize=3)
    for i, v in enumerate(leak_df["macro_f1_mean"]):
        ax.text(v + 0.01, i, f"{v:.3f}", va="center", fontsize=9)
    ax.set_xlabel("5 katlı CV macro-F1")
    ax.set_xlim(0, 1)
    return _save(fig, name)
