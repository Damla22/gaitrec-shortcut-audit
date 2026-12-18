"""Model eğitimi, değerlendirme, güven aralıkları ve sızıntı deneyi."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report,
                             confusion_matrix, f1_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score

from . import config as C
from .models import make_pipeline
from .split import inner_cv


def compute_metrics(y_true, y_pred, y_proba=None, classes=None) -> dict:
    m = {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_acc": balanced_accuracy_score(y_true, y_pred),
        "f1_macro": f1_score(y_true, y_pred, average="macro"),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted"),
    }
    if y_proba is not None:
        m["roc_auc_ovr_macro"] = roc_auc_score(y_true, y_proba, multi_class="ovr",
                                               average="macro", labels=classes)
    return m


def tune_and_evaluate(name, pipe, grid, X_tr, y_tr, g_tr, X_te, y_te) -> dict:
    """1) Train içinde kişi bazlı CV ile ızgara araması (skor: macro-F1)
       2) En iyi ayarla TÜM train'de yeniden eğitim (refit)
       3) Test setinde TEK SEFERLİK değerlendirme
    """
    t0 = time.time()
    search = GridSearchCV(pipe, grid, scoring=C.PRIMARY_SCORING, cv=inner_cv(),
                          refit=True, n_jobs=-1)
    search.fit(X_tr, y_tr, groups=g_tr)          # fit SADECE train verisiyle
    best = search.best_estimator_
    y_pred = best.predict(X_te)
    classes = best.classes_
    y_proba = best.predict_proba(X_te) if hasattr(best, "predict_proba") else None

    i = search.best_index_
    res = {
        "model": name,
        "best_params": search.best_params_,
        "cv_f1_macro_mean": search.cv_results_["mean_test_score"][i],
        "cv_f1_macro_std": search.cv_results_["std_test_score"][i],
        **{f"test_{k}": v for k, v in compute_metrics(y_te, y_pred, y_proba, classes).items()},
        "fit_seconds": time.time() - t0,
    }
    print(f"{name:<13} CV macro-F1={res['cv_f1_macro_mean']:.3f}±{res['cv_f1_macro_std']:.3f} | "
          f"Test macro-F1={res['test_f1_macro']:.3f} | {res['fit_seconds']:.0f} sn")
    return {"summary": res, "estimator": best, "y_pred": y_pred, "y_proba": y_proba,
            "classes": classes, "cv_results": pd.DataFrame(search.cv_results_)}


def bootstrap_ci(y_true, y_pred, metric=lambda a, b: f1_score(a, b, average="macro"),
                 n_boot: int = C.N_BOOTSTRAP, alpha: float = 0.05, random_state: int = C.RANDOM_STATE):
    """Test setinden yerine koyarak örnekleme -> metriğin %95 güven aralığı.
    Her satır bir kişi olduğu için örnekleme zaten kişi bazlıdır."""
    rng = np.random.default_rng(random_state)
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    n = len(y_true)
    scores = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        scores.append(metric(y_true[idx], y_pred[idx]))
    lo, hi = np.percentile(scores, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def per_class_report(y_true, y_pred) -> pd.DataFrame:
    rep = classification_report(y_true, y_pred, labels=C.CLASS_ORDER, output_dict=True, zero_division=0)
    return pd.DataFrame(rep).T.loc[C.CLASS_ORDER, ["precision", "recall", "f1-score", "support"]]


def confusion(y_true, y_pred, normalize="true") -> pd.DataFrame:
    cm = confusion_matrix(y_true, y_pred, labels=C.CLASS_ORDER, normalize=normalize)
    return pd.DataFrame(cm, index=C.CLASS_ORDER, columns=C.CLASS_ORDER)


def feature_importance(estimator, X_te, y_te, n_repeats: int = 20, top: int = 20) -> pd.DataFrame:
    """Permutation importance (TEST setinde): bir özniteliği karıştırınca macro-F1 ne kadar düşüyor?"""
    r = permutation_importance(estimator, X_te, y_te, scoring=C.PRIMARY_SCORING,
                               n_repeats=n_repeats, random_state=C.RANDOM_STATE, n_jobs=-1)
    df = pd.DataFrame({"feature": X_te.columns, "importance_mean": r.importances_mean,
                       "importance_std": r.importances_std})
    return df.sort_values("importance_mean", ascending=False).head(top).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Sızıntı deneyi
# ---------------------------------------------------------------------------
def leakage_experiment(X_trial, y_trial, g_trial, n_splits: int = C.N_CV_SPLITS) -> pd.DataFrame:
    """Aynı model + aynı öznitelikler, iki farklı CV:
        (a) YANLIŞ: denemeler rastgele bölünür -> aynı kişi hem train hem test'te
        (b) DOĞRU : kişi bazlı bölme
    Aradaki fark, sızıntının performansı ne kadar şişirdiğini gösterir.
    """
    model = make_pipeline(RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample",
                                                 n_jobs=-1, random_state=C.RANDOM_STATE))
    rows = []
    for label, cv, groups in [
        ("Deneme bazlı rastgele bölme (sızıntılı)",
         StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=C.RANDOM_STATE), None),
        ("Kişi bazlı bölme (doğru)", inner_cv(), g_trial),
    ]:
        scores = cross_val_score(clone(model), X_trial, y_trial, groups=groups, cv=cv,
                                 scoring=C.PRIMARY_SCORING, n_jobs=-1)
        rows.append({"bölme": label, "macro_f1_mean": scores.mean(), "macro_f1_std": scores.std(),
                     "katman_skorları": np.round(scores, 3).tolist()})
        print(f"{label:<42} macro-F1 = {scores.mean():.3f} ± {scores.std():.3f}")
    return pd.DataFrame(rows)
