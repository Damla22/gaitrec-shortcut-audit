"""Kişi bazlı (subject-level) train/test bölmesi.

Kural: bir kişinin verisi ya tamamen train'de ya tamamen test'tedir.
Ana analizde her kişi zaten tek satır; yine de grup mantığını koruyoruz ki
(a) kod deneme seviyesindeki veriyle de doğru çalışsın,
(b) bölmenin kişi bazlı olduğu kod içinde doğrulanabilsin.
"""
from __future__ import annotations

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from . import config as C


def subject_level_split(y, groups, test_size: float = C.TEST_SIZE, random_state: int = C.RANDOM_STATE):
    """Sınıf oranlarını koruyarak (stratified) kişi bazlı tek bir train/test bölmesi.

    StratifiedGroupKFold'u n_splits = 1/test_size ile kurup ilk katmanı test
    olarak alıyoruz: %20 test -> 5 katman.
    """
    n_splits = int(round(1 / test_size))
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    train_idx, test_idx = next(sgkf.split(np.zeros(len(y)), y, groups))
    assert_no_subject_overlap(groups, train_idx, test_idx)
    return train_idx, test_idx


def assert_no_subject_overlap(groups, train_idx, test_idx) -> None:
    """Train ve test'te ortak kişi varsa hata verir; yoksa kişi sayılarını yazdırır."""
    g = np.asarray(groups)
    overlap = set(g[train_idx]) & set(g[test_idx])
    assert not overlap, f"VERİ SIZINTISI: {len(overlap)} kişi hem train hem test'te!"
    print(f"[kontrol] Train: {len(set(g[train_idx]))} kişi, Test: {len(set(g[test_idx]))} kişi, ortak kişi: 0 ✔")


def inner_cv(random_state: int = C.RANDOM_STATE):
    """Train içinde hiperparametre seçimi için kişi bazlı CV."""
    return StratifiedGroupKFold(n_splits=C.N_CV_SPLITS, shuffle=True, random_state=random_state)
