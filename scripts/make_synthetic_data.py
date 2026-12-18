"""GaitRec formatında sentetik veri üretir; yalnızca kodun uçtan uca çalıştığını test etmek içindir.

Bu verinin sonuçlarının bilimsel bir anlamı yoktur.

Kullanım:  python scripts/make_synthetic_data.py --out data/synthetic
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

COMPONENTS = ["F_V", "F_AP", "F_ML", "COP_AP", "COP_ML"]
N_SUBJ = {"HC": 60, "H": 70, "K": 90, "A": 90, "C": 60}
rng = np.random.default_rng(0)
x = np.linspace(0, 1, 101)


def curve(comp, cls_shift, subj_shift):
    if comp == "F_V":   # "M" şekli
        base = 1.1 * np.exp(-((x - 0.25) / 0.1) ** 2) + 1.1 * np.exp(-((x - 0.75) / 0.1) ** 2) + 0.7 * np.sin(np.pi * x)
        base *= 0.6
    elif comp == "F_AP":
        base = -0.2 * np.sin(2 * np.pi * x)
    elif comp == "F_ML":
        base = 0.05 * np.sin(np.pi * x)
    else:
        base = x * 100 if comp == "COP_AP" else 5 * np.sin(np.pi * x)
    scale = 1 + cls_shift + subj_shift
    return base * scale + rng.normal(0, 0.02 * (np.abs(base).max() + 1e-3), 101)


def main(out: Path):
    out.mkdir(parents=True, exist_ok=True)
    meta_rows, data = [], {(c, s): [] for c in COMPONENTS for s in ["left", "right"]}
    sid, sess = 1000, 50000
    for k, (cls, n) in enumerate(N_SUBJ.items()):
        cls_shift = 0.04 * k
        for _ in range(n):
            sid += 1
            subj_shift = rng.normal(0, 0.05)       # kişiye özgü imza (sızıntı deneyi için)
            side_aff = rng.integers(0, 3)
            session_specs = [(1, 2)] if cls != "HC" else [(1, 1), (1, 2), (1, 3)]
            if cls != "HC" and rng.random() < 0.4:
                session_specs.append((2, 2))       # kontrol ölçümü
            for stype, speed in session_specs:
                sess += 1
                shod = 2 if (cls != "HC" and rng.random() < 0.1) else int(rng.integers(0, 2))
                meta_rows.append(dict(SUBJECT_ID=sid, SESSION_ID=sess, CLASS_LABEL=cls,
                                      CLASS_LABEL_DETAILED=f"{cls}_X", SEX=int(rng.integers(0, 2)),
                                      AGE=int(rng.integers(20, 80)), HEIGHT=170, BODY_WEIGHT=700, BODY_MASS=71,
                                      SHOE_SIZE=41, AFFECTED_SIDE=int(side_aff), SHOD_CONDITION=shod,
                                      ORTHOPEDIC_INSOLE=int(rng.random() < 0.05), SPEED=speed, READMISSION=0,
                                      SESSION_TYPE=stype, SESSION_DATE="01-01-2018",
                                      TRAIN=1, TRAIN_BALANCED=0, TEST=0))
                for trial in range(1, int(rng.integers(4, 10)) + 1):
                    for comp in COMPONENTS:
                        for side in ["left", "right"]:
                            aff = 0.05 * k if (side_aff == 2 or ["left", "right"].index(side) == side_aff) else 0
                            data[(comp, side)].append([sid, sess, trial, *curve(comp, cls_shift + aff, subj_shift)])
    pd.DataFrame(meta_rows).to_csv(out / "GRF_metadata.csv", index=False)
    cols = ["SUBJECT_ID", "SESSION_ID", "TRIAL_ID"] + [f"V{i}" for i in range(101)]
    for (comp, side), rows in data.items():
        pd.DataFrame(rows, columns=cols).to_csv(out / f"GRF_{comp}_PRO_{side}.csv", index=False)
    print(f"Sahte veri yazıldı: {out} ({len(meta_rows)} seans)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("data/synthetic"))
    main(ap.parse_args().out)
