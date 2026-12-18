"""GaitRec CSV dosyalarını okuma.

GaitRec'te her GRF bileşeni (F_V, F_AP, F_ML, COP_AP, COP_ML) ve her taraf
(left/right) ayrı bir CSV dosyasında durur. PRO (işlenmiş) dosyalarda:
    sütun 1-3 : SUBJECT_ID, SESSION_ID, TRIAL_ID
    sütun 4+  : duruş fazının %0-100'üne normalize edilmiş 101 nokta
Her satır bir denemedir (bir adım).

Bu modül SADECE okur ve birleştirir; hiçbir istatistik öğrenmez. Bu yüzden
burada veri sızıntısı riski yoktur.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from . import config as C

ID_COLS = ["SUBJECT_ID", "SESSION_ID", "TRIAL_ID"]


def _find_file(data_dir: Path, *parts: str) -> Path:
    """Dosya adındaki '_' / '-' farkına dayanıklı arama.

    Örn. GRF_F_V_PRO_left.csv veya GRF-F_V-PRO-left.csv ikisi de bulunur.
    """
    candidates = [
        data_dir / ("GRF_" + "_".join(parts) + ".csv"),
        data_dir / ("GRF-" + "-".join(parts) + ".csv"),
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(
        f"{parts} için dosya bulunamadı. Denenenler: {[c.name for c in candidates]}. "
        f"GaitRec CSV'lerini {data_dir} klasörüne koyduğundan emin ol."
    )


def load_metadata(data_dir: Path = C.DATA_DIR) -> pd.DataFrame:
    """GRF_metadata.csv dosyasını okur (seans başına bir satır)."""
    path = _find_file(data_dir, "metadata")
    meta = pd.read_csv(path)
    required = {"SUBJECT_ID", "SESSION_ID", "CLASS_LABEL", "SESSION_TYPE", "SPEED",
                "SHOD_CONDITION", "ORTHOPEDIC_INSOLE"}
    missing = required - set(meta.columns)
    if missing:
        raise ValueError(f"Metadata'da beklenen sütunlar yok: {missing}")
    return meta


def load_component(component: str, side: str, data_dir: Path = C.DATA_DIR) -> pd.DataFrame:
    """Bir bileşen + taraf için PRO dosyasını okur, veri sütunlarını yeniden adlandırır.

    Çıktı sütunları: SUBJECT_ID, SESSION_ID, TRIAL_ID, <comp>_<side>_000 ... _100
    """
    path = _find_file(data_dir, component, "PRO", side)
    df = pd.read_csv(path)
    data_cols = [c for c in df.columns if c not in ID_COLS]
    if len(data_cols) != C.N_POINTS:
        raise ValueError(f"{path.name}: {C.N_POINTS} veri sütunu bekleniyordu, {len(data_cols)} bulundu.")
    df = df.rename(columns={old: f"{component}_{side}_{i:03d}" for i, old in enumerate(data_cols)})
    return df


def load_all_trials(data_dir: Path = C.DATA_DIR, session_ids=None) -> pd.DataFrame:
    """10 dosyayı (5 bileşen x 2 taraf) deneme bazında birleştirir.

    session_ids verilirse sadece o seanslar tutulur (bellek tasarrufu).
    İç birleştirme (inner join) kullanılır: bir denemenin 10 dosyanın hepsinde
    olması gerekir. Birleştirmede düşen satır sayısı ekrana yazılır.
    """
    merged = None
    for comp in C.COMPONENTS:
        for side in C.SIDES:
            df = load_component(comp, side, data_dir)
            if session_ids is not None:
                df = df[df["SESSION_ID"].isin(session_ids)]
            if merged is None:
                merged = df
            else:
                before = len(merged)
                merged = merged.merge(df, on=ID_COLS, how="inner")
                if len(merged) < before:
                    print(f"  [bilgi] {comp}-{side} birleştirmesinde {before - len(merged)} deneme düştü")
    return merged.reset_index(drop=True)


def curve_columns(component: str, side: str) -> list[str]:
    return [f"{component}_{side}_{i:03d}" for i in range(C.N_POINTS)]
