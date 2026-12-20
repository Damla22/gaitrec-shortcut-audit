"""Kısayol analizlerinin şekilleri (ana projedeki stil ve kayıt ayarlarıyla)."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .plots import _save   # aynı rcParams, dpi ve PNG+PDF kaydı

MODEL_ORDER = ["LogReg", "RandomForest", "MLP"]


def ablation_plot(abl_summary: pd.DataFrame, metric="macro_f1", name="fig11_cohort_ablation"):
    """Her kohort için: kendi kohortunda test vs temiz testte skor (modeller ayrı panel)."""
    models = [m for m in MODEL_ORDER if m in abl_summary["model"].unique()]
    cohorts = list(dict.fromkeys(abl_summary["kohort"]))
    fig, axes = plt.subplots(1, len(models), figsize=(3.6 * len(models), 3.4), sharey=True)
    axes = np.atleast_1d(axes)
    x = np.arange(len(cohorts))
    for ax, m in zip(axes, models):
        d = abl_summary[abl_summary["model"] == m]
        tests = [("kendi kohortu", "#9e9e9e"), ("kendi kohortu (ortak kişiler, kişi düzeyi)", "#9dc3e6"), ("temiz test", "#1f4e79")]
        tests = [t for t in tests if t[0] in set(d["test"])]
        w = 0.8 / len(tests)
        for i, (test, color) in enumerate(tests):
            dd = d[d["test"] == test].set_index("kohort").loc[cohorts]
            ax.bar(x + (i - (len(tests) - 1) / 2) * w, dd[f"{metric}_mean"], w, yerr=dd[f"{metric}_std"],
                   capsize=2, color=color, label=test)
        ax.set_xticks(x, [c.split(":")[0] for c in cohorts])
        ax.set_title(m)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel({"macro_f1": "Macro-F1", "hc_f1": "Sağlıklı sınıfı F1"}[metric])
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=len(h), frameon=False, fontsize=7, bbox_to_anchor=(0.5, 1.05))
    fig.tight_layout()
    _save(fig, name)


def demographic_plot(demo_summary: pd.DataFrame, name="fig12_demographic_baseline"):
    tasks = list(dict.fromkeys(demo_summary["görev"]))
    fig, axes = plt.subplots(1, len(tasks), figsize=(4.2 * len(tasks), 3.4), sharey=True)
    for ax, task in zip(np.atleast_1d(axes), tasks):
        d = demo_summary[(demo_summary["görev"] == task) & (demo_summary["model"].isin(["RandomForest", "-"]))]
        labels = d["öznitelik"].tolist()
        ax.bar(range(len(d)), d["macro_f1_mean"], yerr=d["macro_f1_std"], capsize=3,
               color=["#bdbdbd", "#c0504d", "#1f4e79", "#4f81bd"][:len(d)])
        ax.set_xticks(range(len(d)), [l.replace(" ", "\n", 1) for l in labels], fontsize=8)
        ax.set_title(task)
        ax.grid(axis="y", alpha=0.3)
    np.atleast_1d(axes)[0].set_ylabel("Macro-F1 (Random Forest)")
    fig.tight_layout()
    _save(fig, name)


def sex_error_plot(err: pd.DataFrame, name="fig13_error_by_sex"):
    d = err[err["değişken"] == "Cinsiyet"]
    models = [m for m in MODEL_ORDER if m in d["model"].unique()]
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    x = np.arange(len(models))
    for i, (lvl, color) in enumerate([("Kadın", "#c0504d"), ("Erkek", "#1f4e79")]):
        dd = d[d["düzey"] == lvl].set_index("model").loc[models]
        ax.bar(x + (i - 0.5) * 0.38, dd["hasta_HC_oranı"], 0.38, yerr=dd["hasta_HC_oranı_std"],
               capsize=3, color=color, label=f"{lvl} hastalar")
    ax.set_xticks(x, models)
    ax.set_ylabel("Hastaların 'sağlıklı' tahmin edilme oranı")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    _save(fig, name)


def matched_plot(matched: pd.DataFrame, name="fig14_matched_analysis"):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), sharey=True)
    for ax, fs in zip(axes, ["Yalnız demografi", "Yalnız GRF"]):
        d = matched[matched["öznitelik"] == fs]
        models = list(dict.fromkeys(d["model"]))
        x = np.arange(len(models))
        for i, (s, color) in enumerate([("Rastgele (eşleştirmesiz)", "#9e9e9e"),
                                        ("Demografik eşleştirilmiş", "#1f4e79")]):
            dd = d[d["örneklem"] == s].set_index("model").loc[models]
            ax.bar(x + (i - 0.5) * 0.38, dd["auc_mean"], 0.38, yerr=dd["auc_std"], capsize=3, color=color, label=s)
        ax.axhline(0.5, ls="--", lw=0.8, color="k")
        ax.set_xticks(x, models)
        ax.set_title(fs)
        ax.set_ylim(0.2, 1.0)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("AUC (sağlıklı vs hasta)")
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    _save(fig, name)


def leakage3_plot(leak: pd.DataFrame, name="fig15_leakage_three_level"):
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    labels = [b.split(" (")[0] for b in leak["bölme"]]
    ax.barh(labels[::-1], leak["macro_f1_mean"][::-1], xerr=leak["macro_f1_std"][::-1], capsize=3,
            color=["#1f4e79", "#4f81bd", "#c0504d"])
    for i, v in enumerate(leak["macro_f1_mean"][::-1]):
        ax.text(v + 0.01, i, f"{v:.3f}", va="center", fontsize=8)
    ax.set_xlabel("Macro-F1 (4 hasta sınıfı, Random Forest)")
    ax.set_xlim(0, 1)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    _save(fig, name)
