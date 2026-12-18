"""Öznitelik çıkarma.

İki seviye var:
1) KİŞİ seviyesi (ana analiz): bir kişinin seçilen seansındaki tüm denemelerin
   ortalama eğrisi -> kişi başına TEK satır.
2) DENEME seviyesi (sadece sızıntı deneyi için): her deneme ayrı satır.

ÖNEMLİ (sızıntı açısından): Buradaki her öznitelik SADECE o kişinin/denemenin
kendi verisinden hesaplanır (ortalama, tepe değer, asimetri ...). Başka bir
kişiden veya veri setinin genelinden hiçbir şey öğrenilmez. Bu yüzden bu
adımın train/test bölmesinden önce yapılması sızıntı DEĞİLDİR.
Veri setinden öğrenilen adımlar (ölçekleme, eksik değer doldurma) Pipeline
içindedir ve sadece train verisiyle fit edilir (bkz. models.py).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C
from .data_loading import curve_columns

EPS = 1e-8


# ---------------------------------------------------------------------------
# Eğri başına skaler öznitelikler
# ---------------------------------------------------------------------------
def _scalar_features(arr: np.ndarray, comp: str) -> dict[str, np.ndarray]:
    """arr: (n_satır, 101) tek bir bileşen-taraf eğrisi."""
    feats = {
        "max": arr.max(axis=1),
        "min": arr.min(axis=1),
        "mean": arr.mean(axis=1),           # eğri altındaki alana (impuls) orantılı
        "std": arr.std(axis=1),
        "range": arr.max(axis=1) - arr.min(axis=1),
        "t_max": arr.argmax(axis=1) / (C.N_POINTS - 1),   # tepe zamanı (% duruş)
        "t_min": arr.argmin(axis=1) / (C.N_POINTS - 1),
    }
    if comp == "F_V":
        # Dikey kuvvetin klasik "M" şekli: yüklenme tepesi, vadi, itme tepesi
        feats["peak1"] = arr[:, 0:51].max(axis=1)
        feats["valley"] = arr[:, 25:76].min(axis=1)
        feats["peak2"] = arr[:, 50:101].max(axis=1)
    if comp == "F_AP":
        feats["braking"] = arr[:, 0:51].min(axis=1)       # frenleme (negatif)
        feats["propulsion"] = arr[:, 50:101].max(axis=1)  # itme (pozitif)
    return feats


def handcrafted_features(curves: pd.DataFrame) -> pd.DataFrame:
    """Her satır için (kişi ortalaması ya da tek deneme) el yapımı öznitelikler.

    Ayrıca her skaler için sol-sağ asimetri indeksi: |L - R| / (|L| + |R|).
    Asimetri klinik olarak anlamlıdır (tek taraflı yaralanmalar).
    """
    out = {}
    for comp in C.COMPONENTS:
        per_side = {}
        for side in C.SIDES:
            arr = curves[curve_columns(comp, side)].to_numpy(dtype=float)
            per_side[side] = _scalar_features(arr, comp)
            for name, val in per_side[side].items():
                out[f"{comp}_{side}_{name}"] = val
        for name in per_side["left"]:
            L, R = per_side["left"][name], per_side["right"][name]
            out[f"{comp}_asym_{name}"] = np.abs(L - R) / (np.abs(L) + np.abs(R) + EPS)
    return pd.DataFrame(out, index=curves.index)


def downsampled_curve_features(curves: pd.DataFrame, step: int = C.CURVE_STEP) -> pd.DataFrame:
    """101 noktalık eğriden her `step`. noktayı alır (örn. %0, %5, ..., %100)."""
    keep = []
    for comp in C.COMPONENTS:
        for side in C.SIDES:
            cols = curve_columns(comp, side)
            keep += cols[::step]
    return curves[keep].add_prefix("curve_")


# ---------------------------------------------------------------------------
# Kişi seviyesi veri seti (ana analiz)
# ---------------------------------------------------------------------------
def build_subject_dataset(trials: pd.DataFrame, sessions: pd.DataFrame, feature_set: str = "both"):
    """Kişi başına tek satırlık X, y, groups üretir.

    feature_set: "handcrafted" | "curve" | "both"

    Döndürür: X (DataFrame), y (Series), groups (Series), mean_curves (DataFrame)
    """
    all_curve_cols = [c for comp in C.COMPONENTS for side in C.SIDES for c in curve_columns(comp, side)]
    trials = trials[trials["SESSION_ID"].isin(sessions["SESSION_ID"])]

    # 1) Seans başına deneme sayısı; çok az denemesi olanları çıkar
    n_trials = trials.groupby("SESSION_ID").size().rename("n_trials")
    ok_sessions = n_trials[n_trials >= C.MIN_TRIALS_PER_SIDE].index
    trials = trials[trials["SESSION_ID"].isin(ok_sessions)]

    # 2) Ortalama eğri (kişinin kendi denemelerinin ortalaması)
    mean_curves = trials.groupby("SESSION_ID")[all_curve_cols].mean()

    # 3) Denemeler arası değişkenlik: dikey kuvvet tepe değerinin std'si (taraf başına)
    var_feats = {}
    for side in C.SIDES:
        peak = trials[curve_columns("F_V", side)].max(axis=1)
        var_feats[f"F_V_{side}_peak_trial_std"] = peak.groupby(trials["SESSION_ID"]).std()
    var_df = pd.DataFrame(var_feats)

    # 4) Öznitelik setleri
    parts = []
    if feature_set in ("handcrafted", "both"):
        parts += [handcrafted_features(mean_curves), var_df]
    if feature_set in ("curve", "both"):
        parts.append(downsampled_curve_features(mean_curves))
    X = pd.concat(parts, axis=1)

    info = sessions.set_index("SESSION_ID").loc[X.index]
    y = info["CLASS_LABEL"].rename("y")
    groups = info["SUBJECT_ID"].rename("group")

    X, y, groups = X.reset_index(drop=True), y.reset_index(drop=True), groups.reset_index(drop=True)
    mean_curves = mean_curves.copy().assign(CLASS_LABEL=info["CLASS_LABEL"].values,
                                            n_trials=n_trials.loc[mean_curves.index].values)
    return X, y, groups, mean_curves


# ---------------------------------------------------------------------------
# Deneme seviyesi veri seti (sadece sızıntı deneyi)
# ---------------------------------------------------------------------------
def build_trial_dataset(trials: pd.DataFrame, sessions: pd.DataFrame):
    """Her denemeyi ayrı satır olarak döndürür (aynı kişiden çok satır!)."""
    trials = trials[trials["SESSION_ID"].isin(sessions["SESSION_ID"])].reset_index(drop=True)
    X = handcrafted_features(trials)
    info = sessions.set_index("SESSION_ID").loc[trials["SESSION_ID"]]
    y = pd.Series(info["CLASS_LABEL"].values, name="y")
    groups = pd.Series(info["SUBJECT_ID"].values, name="group")
    return X, y, groups
