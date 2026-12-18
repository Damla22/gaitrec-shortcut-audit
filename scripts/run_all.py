"""Tüm deneyleri baştan sona çalıştırır ve tablo/şekilleri outputs/ altına yazar.

Kullanım (proje kök klasöründen):
    python scripts/run_all.py                  # gerçek GaitRec verisi (data/raw)
    python scripts/run_all.py --data data/synthetic --quick   # sentetik veriyle hızlı kod testi
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config as C                                         # noqa: E402
from src import plots                                               # noqa: E402
from src.ann_experiments import run_ann_grid                        # noqa: E402
from src.cohort import builtin_split_overlap, confound_check, select_cohort  # noqa: E402
from src.data_loading import load_all_trials, load_metadata         # noqa: E402
from src.evaluate import (bootstrap_ci, confusion, feature_importance,  # noqa: E402
                          leakage_experiment, per_class_report, tune_and_evaluate)
from src.features import build_subject_dataset, build_trial_dataset  # noqa: E402
from src.models import MODEL_FAMILIES, get_models                   # noqa: E402
from src.split import subject_level_split                           # noqa: E402


def main(data_dir: Path, quick: bool):
    C.TAB_DIR.mkdir(parents=True, exist_ok=True)

    print("\n=== 1) Veri ve kohort ===")
    meta = load_metadata(data_dir)
    sessions, flow = select_cohort(meta)
    flow.to_csv(C.TAB_DIR / "table1_cohort_flow.csv", index=False)
    print(flow.to_string(index=False))

    conf = confound_check(sessions)
    conf.to_csv(C.TAB_DIR / "table1b_confounds_after_filter.csv")
    print("\nFiltreden sonra karıştırıcı faktörler:\n", conf.round(2).to_string())
    print("Hazır TRAIN/TEST bölmesinde kişi çakışması:", builtin_split_overlap(meta))

    trials = load_all_trials(data_dir, session_ids=set(sessions["SESSION_ID"]))
    X, y, groups, mean_curves = build_subject_dataset(trials, sessions, feature_set="both")
    assert groups.is_unique, "Bir kişi birden fazla satırda! (kişi başına tek satır olmalı)"
    print(f"X: {X.shape[0]} kişi x {X.shape[1]} öznitelik | sınıflar: {y.value_counts().to_dict()}")
    plots.class_distribution(y)
    for comp in ["F_V", "F_AP"]:
        plots.mean_curves_by_class(mean_curves, component=comp, side="left")

    print("\n=== 2) Kişi bazlı train/test bölmesi ===")
    tr, te = subject_level_split(y, groups)
    X_tr, X_te, y_tr, y_te, g_tr = X.iloc[tr], X.iloc[te], y.iloc[tr], y.iloc[te], groups.iloc[tr]
    split_tab = pd.DataFrame({"train": y_tr.value_counts(), "test": y_te.value_counts()}).reindex(C.CLASS_ORDER)
    split_tab.to_csv(C.TAB_DIR / "table2_split_counts.csv")
    print(split_tab)

    print("\n=== 3) Model karşılaştırması (6 model) ===")
    models = get_models()
    if quick:   # sentetik veriyle kod testi için ızgaraları küçült
        models = {k: (p, {kk: vv[:1] for kk, vv in g.items()}) for k, (p, g) in models.items()}
    results = {}
    for name, (pipe, grid) in models.items():
        results[name] = tune_and_evaluate(name, pipe, grid, X_tr, y_tr, g_tr, X_te, y_te)
    summary = pd.DataFrame([r["summary"] for r in results.values()])
    cis = [bootstrap_ci(y_te, results[m]["y_pred"]) for m in summary["model"]]
    summary["ci_low"], summary["ci_high"] = zip(*cis)
    summary.insert(1, "aile", summary["model"].map(MODEL_FAMILIES))
    summary["best_params"] = summary["best_params"].map(json.dumps)
    summary.sort_values("test_f1_macro", ascending=False).to_csv(C.TAB_DIR / "table3_model_comparison.csv", index=False)
    print(summary[["model", "cv_f1_macro_mean", "test_f1_macro", "ci_low", "ci_high", "test_roc_auc_ovr_macro"]])
    plots.model_comparison(summary)

    # En iyi model: CV skoruna göre seçilir (test skoruna göre seçmek de bir tür sızıntıdır!)
    best_name = summary.loc[summary["cv_f1_macro_mean"].idxmax(), "model"]
    best = results[best_name]
    print(f"\nCV'ye göre en iyi model: {best_name}")
    per_class_report(y_te, best["y_pred"]).to_csv(C.TAB_DIR / "table4_per_class_best.csv")
    plots.confusion_heatmap(confusion(y_te, best["y_pred"]), f"{best_name} – normalize karışıklık matrisi")
    plots.roc_curves(y_te, best["y_proba"], best["classes"], f"{best_name} – ROC (OvR)")
    plots.confusion_heatmap(confusion(y_te, results["MLP"]["y_pred"]), "MLP – normalize karışıklık matrisi",
                            name="fig5b_confusion_matrix_mlp")

    print("\n=== 4) ANN deneyleri ===")
    ann_df = run_ann_grid(X_tr, y_tr, g_tr, max_configs=4 if quick else None)
    ann_df.to_csv(C.TAB_DIR / "table5_ann_experiments.csv", index=False)
    plots.ann_results(ann_df)
    plots.mlp_loss_curve(results["MLP"]["estimator"])

    print("\n=== 5) Öznitelik önemi (en iyi model, test seti) ===")
    imp = feature_importance(best["estimator"], X_te, y_te, n_repeats=5 if quick else 20)
    imp.to_csv(C.TAB_DIR / "table6_permutation_importance.csv", index=False)
    plots.importance_plot(imp)

    print("\n=== 6) Sızıntı deneyi (deneme seviyesi) ===")
    Xt, yt, gt = build_trial_dataset(trials, sessions)
    leak = leakage_experiment(Xt, yt, gt)
    leak.to_csv(C.TAB_DIR / "table7_leakage_experiment.csv", index=False)
    plots.leakage_plot(leak)

    print(f"\nBitti. Tablolar: {C.TAB_DIR}\nŞekiller: {C.FIG_DIR}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=C.DATA_DIR)
    ap.add_argument("--quick", action="store_true", help="Küçük ızgaralar (sadece kod testi için)")
    args = ap.parse_args()
    main(args.data, args.quick)
