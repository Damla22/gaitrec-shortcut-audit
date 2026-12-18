"""Veri sızıntısı kontrolleri için otomatik testler.  Çalıştırma:  pytest -q"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.features import handcrafted_features            # noqa: E402
from src.models import get_models                        # noqa: E402
from src.split import assert_no_subject_overlap, subject_level_split  # noqa: E402
from src import config as C                              # noqa: E402


def _toy(n_subj=100, trials_per=5):
    rng = np.random.default_rng(1)
    groups = np.repeat(np.arange(n_subj), trials_per)
    y = np.repeat(rng.choice(C.CLASS_ORDER, n_subj), trials_per)
    return pd.Series(y), pd.Series(groups)


def test_split_has_no_subject_overlap():
    y, g = _toy()
    tr, te = subject_level_split(y, g)
    assert set(g.iloc[tr]).isdisjoint(set(g.iloc[te]))


def test_overlap_is_detected():
    g = pd.Series([1, 1, 2, 2])
    with pytest.raises(AssertionError):
        assert_no_subject_overlap(g, np.array([0, 2]), np.array([1, 3]))


def test_scaler_is_fit_on_train_only():
    """Pipeline'daki scaler'ın ortalaması TRAIN verisinin ortalamasına eşit olmalı."""
    rng = np.random.default_rng(2)
    X_tr = pd.DataFrame(rng.normal(0, 1, (80, 4)))
    X_te = pd.DataFrame(rng.normal(5, 1, (20, 4)))          # test bilerek farklı dağılımda
    y_tr = np.array(C.CLASS_ORDER * 16)
    pipe, _ = get_models()["LogReg"]
    pipe.fit(X_tr, y_tr)
    pipe.predict(X_te)                                      # predict fit değildir
    np.testing.assert_allclose(pipe.named_steps["scaler"].mean_, X_tr.mean().values)


def test_handcrafted_features_are_row_wise():
    """Bir satırın öznitelikleri diğer satırlardan etkilenmemeli (bölmeden önce hesaplanabilir)."""
    cols = [f"{c}_{s}_{i:03d}" for c in C.COMPONENTS for s in C.SIDES for i in range(101)]
    rng = np.random.default_rng(3)
    df = pd.DataFrame(rng.normal(size=(10, len(cols))), columns=cols)
    full = handcrafted_features(df)
    single = handcrafted_features(df.iloc[[0]])
    pd.testing.assert_series_equal(full.iloc[0], single.iloc[0], check_names=False)
