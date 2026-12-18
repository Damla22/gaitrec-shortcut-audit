"""ANN (MLP) mimari ve hiperparametre deneyleri.

Her konfigürasyon yalnızca train verisi içinde kişi bazlı 5 katlı CV ile
değerlendirilir. TEST SETİNE DOKUNULMAZ.
"""
from __future__ import annotations

import itertools

import pandas as pd
from sklearn.model_selection import cross_validate

from . import config as C
from .models import get_mlp, make_pipeline
from .split import inner_cv

ARCHITECTURES = {
    "1 katman (64)": (64,),
    "1 katman (256)": (256,),
    "2 katman (128-64)": (128, 64),
    "3 katman (256-128-64)": (256, 128, 64),
}
ACTIVATIONS = ["relu", "tanh"]
ALPHAS = [1e-4, 1e-2]             # L2 düzenlileştirme
LEARNING_RATES = [1e-3, 1e-2]


def run_ann_grid(X_tr, y_tr, g_tr, max_configs: int | None = None) -> pd.DataFrame:
    """4 mimari x 2 aktivasyon x 2 alpha x 2 öğrenme oranı = 32 konfigürasyon.
    max_configs: sadece kod testi için ilk N konfigürasyonla sınırla."""
    rows = []
    configs = list(itertools.product(ARCHITECTURES.items(), ACTIVATIONS, ALPHAS, LEARNING_RATES))
    for (arch_name, arch), act, alpha, lr in configs[:max_configs]:
        pipe = make_pipeline(get_mlp(hidden_layer_sizes=arch, activation=act,
                                     alpha=alpha, learning_rate_init=lr))
        cv = cross_validate(pipe, X_tr, y_tr, groups=g_tr, cv=inner_cv(),
                            scoring=["f1_macro", "balanced_accuracy"],
                            return_train_score=True, return_estimator=True, n_jobs=-1)
        n_params = sum(c.size for c in cv["estimator"][0].named_steps["model"].coefs_) + \
                   sum(b.size for b in cv["estimator"][0].named_steps["model"].intercepts_)
        rows.append({
            "mimari": arch_name, "aktivasyon": act, "alpha": alpha, "lr": lr,
            "parametre_sayısı": n_params,
            "cv_f1_macro_mean": cv["test_f1_macro"].mean(),
            "cv_f1_macro_std": cv["test_f1_macro"].std(),
            "train_f1_macro_mean": cv["train_f1_macro"].mean(),   # aşırı öğrenme göstergesi
            "cv_bal_acc_mean": cv["test_balanced_accuracy"].mean(),
            "ortalama_epoch": sum(e.named_steps["model"].n_iter_ for e in cv["estimator"]) / len(cv["estimator"]),
        })
        print(f"{arch_name:<22} {act:<4} alpha={alpha:<6} lr={lr:<6} "
              f"CV macro-F1={rows[-1]['cv_f1_macro_mean']:.3f}")
    df = pd.DataFrame(rows)
    df["overfit_gap"] = df["train_f1_macro_mean"] - df["cv_f1_macro_mean"]
    return df.sort_values("cv_f1_macro_mean", ascending=False).reset_index(drop=True)
