"""Kısayol / karıştırıcı analizlerini çalıştırır. Ana deneylerden (run_all.py) bağımsızdır.

Kullanım (proje kök klasöründen):
    python scripts/run_shortcut.py                       # tüm deneyler
    python scripts/run_shortcut.py --only B C D          # seçili deneyler
    python scripts/run_shortcut.py --repeats 1           # hızlı deneme

Deneyler:
    A  Kohort ablasyonu + temiz test transferi   -> table8, table8b, fig11
    B  Demografi referansı (5 ve 4 sınıf)         -> table9, fig12
    C  GRF'den karıştırıcı tahmini                -> table10
    D  Cinsiyete/yaşa göre hata analizi           -> table11, table11b, fig13
    E  Demografik eşleştirme (HC vs hasta)        -> table12, table12b, fig14
    F  3 kademeli sızıntı (deneme/seans/kişi)     -> table13, fig15

İlk çalıştırmada tüm denemeler okunup data/processed/session_table.pkl önbelleğe yazılır.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config as C                       # noqa: E402
from src import plots_shortcut as P               # noqa: E402
from src import shortcut as S                     # noqa: E402
from src.data_loading import load_metadata        # noqa: E402


def main(data_dir: Path, only: set[str], n_repeats: int):
    C.TAB_DIR.mkdir(parents=True, exist_ok=True)
    T = C.TAB_DIR
    X_sess, info, trial_X = S.build_session_table(data_dir)
    meta = load_metadata(data_dir)
    cohorts = S.define_cohorts(info, meta)
    clean = cohorts["C0: Temiz kohort"]
    for k, v in cohorts.items():
        print(f"{k:<45} seans={len(v):5d}  kişi={info.loc[v, 'SUBJECT_ID'].nunique():5d}")
    models = S.get_fixed_models()

    if "A" in only:
        t0 = time.time()
        print("\n=== A) Kohort ablasyonu ===")
        abl = S.cohort_ablation(X_sess, info, cohorts, models, n_repeats=n_repeats)
        abl.to_csv(T / "table8_cohort_ablation_folds.csv", index=False)
        summ = S.summarize(abl, ["kohort", "model", "test"], ["macro_f1", "hc_f1", "hc_auc", "bal_acc"])
        summ.to_csv(T / "table8_cohort_ablation.csv", index=False)
        S.ablation_tests(abl).to_csv(T / "table8b_ablation_tests.csv", index=False)
        print(summ.round(3).to_string(index=False))
        P.ablation_plot(summ, "macro_f1", "fig11_cohort_ablation")
        P.ablation_plot(summ, "hc_f1", "fig11b_cohort_ablation_hc")
        print(f"A bitti ({time.time() - t0:.0f} sn)")

    if "B" in only:
        print("\n=== B) Demografi referansı ===")
        demo = S.demographic_baseline(X_sess, info, clean, models, n_repeats=n_repeats)
        summ = S.summarize(demo, ["görev", "öznitelik", "model"], ["macro_f1", "bal_acc", "hc_auc"])
        summ.to_csv(T / "table9_demographic_baseline.csv", index=False)
        print(summ.round(3).to_string(index=False))
        P.demographic_plot(summ)

    if "C" in only:
        print("\n=== C) GRF'den karıştırıcı tahmini ===")
        dec = S.confound_decodability(X_sess, info, clean, n_repeats=n_repeats)
        dec.to_csv(T / "table10_confound_decodability.csv", index=False)

    if "D" in only:
        print("\n=== D) Hata analizi ===")
        err, tests = S.error_by_demographics(X_sess, info, clean, models, n_repeats=n_repeats)
        err.to_csv(T / "table11_error_by_demographics.csv", index=False)
        tests.to_csv(T / "table11b_error_tests.csv", index=False)
        print(err.round(3).to_string(index=False))
        print(tests.round(4).to_string(index=False))
        P.sex_error_plot(err)

    if "E" in only:
        print("\n=== E) Demografik eşleştirme ===")
        summ, bal = S.matched_analysis(X_sess, info, clean, n_repeats=max(1, n_repeats - 1))
        summ.to_csv(T / "table12_matched_analysis.csv", index=False)
        bal.to_csv(T / "table12b_matching_balance.csv", index=False)
        print(bal.round(3).to_string(index=False))
        print(summ.round(3).to_string(index=False))
        P.matched_plot(summ)

    if "F" in only:
        print("\n=== F) 3 kademeli sızıntı ===")
        leak = S.three_level_leakage(trial_X)
        leak.to_csv(T / "table13_leakage_three_level.csv", index=False)
        P.leakage3_plot(leak)

    print(f"\nBitti. Tablolar: {C.TAB_DIR}  Şekiller: {C.FIG_DIR}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=C.DATA_DIR)
    ap.add_argument("--only", nargs="*", default=list("ABCDEF"))
    ap.add_argument("--repeats", type=int, default=3)
    a = ap.parse_args()
    main(a.data, set(a.only), a.repeats)
