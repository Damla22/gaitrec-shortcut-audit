"""Kısayol (shortcut) ve karıştırıcı (confound) analizleri.

Araştırma sorusu:
    GRF tabanlı sınıflandırıcılar patolojiyi mi öğreniyor, yoksa ölçüm koşullarını
    (yürüme hızı, ortopedik ayakkabı/tabanlık, kontrol seansı) ve demografiyi
    (cinsiyet, yaş, vücut kütlesi) mi?

Bütün deneylerde ortak kurallar:
    - Bölme KİŞİ bazlıdır; aynı kişinin hiçbir satırı hem train hem test'te olmaz.
      Katmanlar kişi tablosu üzerinde kurulur, sonra satırlara yayılır.
    - Her CV, farklı tohumlarla `n_repeats` kez tekrarlanır (ortalama ± std).
    - Ön işleme (imputer + scaler) Pipeline içindedir -> sadece train ile fit.
    - Hiperparametreler ana deneyde (table3) YALNIZCA train verisiyle seçilen
      değerlere SABİTLENİR, burada yeniden ayarlanmaz. Böylece koşullar arasındaki
      fark modelden değil, veriden/protokolden gelir.
    - Karşılaştırmalı deneylerde (ör. kohort ablasyonu) tüm koşullar AYNI kişi
      katmanlarını kullanır -> eşleştirilmiş karşılaştırma ve düzeltilmiş t-testi.
"""
from __future__ import annotations

import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (balanced_accuracy_score, f1_score, mean_absolute_error, r2_score,
                             roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from . import config as C
from .cohort import select_cohort
from .data_loading import ID_COLS, load_metadata
from .features import downsampled_curve_features, handcrafted_features
from .models import get_mlp, make_pipeline

RS = C.RANDOM_STATE
DEMO_COLS = ["AGE", "SEX", "BODY_MASS"]   # HEIGHT ~%36 eksik -> kullanılmıyor (eksiklik deseni de sızabilir)
PATIENT_CLASSES = ["H", "K", "A", "C"]


# ===========================================================================
# 0) Modeller (ana deneyde train-içi CV ile seçilen ayarlara sabitlenmiş)
# ===========================================================================
def get_fixed_models() -> dict:
    return {
        "LogReg": make_pipeline(LogisticRegression(C=0.01, max_iter=5000, class_weight="balanced")),
        "RandomForest": make_pipeline(RandomForestClassifier(
            n_estimators=300, max_depth=15, max_features=0.3, min_samples_leaf=3,
            class_weight="balanced_subsample", n_jobs=-1, random_state=RS)),
        "MLP": make_pipeline(get_mlp(hidden_layer_sizes=(128, 64), alpha=1e-3)),
    }


# ===========================================================================
# 1) Seans düzeyinde öznitelik tablosu (tüm veri, bir kez hesaplanır, önbelleğe alınır)
# ===========================================================================
def build_session_table(data_dir: Path = C.DATA_DIR, cache_dir: Path | None = None,
                        trials_per_session: int = 5):
    """Tüm seanslar için kişi-seviyesi öznitelikler (seans başına bir satır) +
    hasta seanslarından örneklenmiş deneme-seviyesi öznitelikler (3 kademeli sızıntı için).

    Döndürür: X_sess (index=SESSION_ID), info (metadata, aynı index), trial_df
    """
    cache_dir = cache_dir or (C.ROOT / "data" / "processed")
    cache = cache_dir / "session_table.pkl"
    if cache.exists():
        with open(cache, "rb") as f:
            return pickle.load(f)

    t0 = time.time()
    meta = load_metadata(data_dir)
    print("Tüm denemeler dosya dosya okunuyor...")
    mean_curves, var_df, trial_curves = _session_means_lowmem(data_dir, meta, trials_per_session)
    X = pd.concat([handcrafted_features(mean_curves), var_df.loc[mean_curves.index],
                   downsampled_curve_features(mean_curves)], axis=1)
    sess_ids = mean_curves.index.to_numpy()
    X.index = pd.Index(sess_ids, name="SESSION_ID")
    info = meta.set_index("SESSION_ID").loc[sess_ids]

    # Deneme seviyesi (3 kademeli sızıntı): hasta seansları, seans başına en fazla k deneme
    trial_X = handcrafted_features(trial_curves.reset_index(drop=True))
    trial_X["SESSION_ID"] = trial_curves["SESSION_ID"].to_numpy()
    trial_X["SUBJECT_ID"] = trial_curves["SUBJECT_ID"].to_numpy()
    trial_X["CLASS_LABEL"] = info.loc[trial_X["SESSION_ID"], "CLASS_LABEL"].to_numpy()

    out = (X, info, trial_X)
    cache_dir.mkdir(parents=True, exist_ok=True)
    with open(cache, "wb") as f:
        pickle.dump(out, f)
    print(f"Seans tablosu: {X.shape}, deneme tablosu: {trial_X.shape} ({time.time() - t0:.0f} sn)")
    return out


def _read_pro(data_dir: Path, comp: str, side: str) -> pd.DataFrame:
    """Bir PRO dosyasını okur (kimlikler int64, sinyal float64)."""
    path = Path(data_dir) / f"GRF_{comp}_PRO_{side}.csv"
    header = pd.read_csv(path, nrows=0).columns
    # Kimlikler int64 olarak okunmalı: float32 9 haneli SESSION_ID'leri yuvarlar!
    df = pd.read_csv(path, dtype={c: (np.int64 if c in ID_COLS else np.float64) for c in header})
    data_cols = [c for c in df.columns if c not in ID_COLS]
    assert len(data_cols) == C.N_POINTS, f"{path.name}: {len(data_cols)} veri sütunu"
    return df.rename(columns={o: f"{comp}_{side}_{i:03d}" for i, o in enumerate(data_cols)})


def _session_means_lowmem(data_dir, meta, trials_per_session):
    """build_subject_dataset ile AYNI mantık (10 dosyada ortak denemeler, seans başına ≥3 deneme,
    ortalama eğri, F_V tepe değerinin denemeler arası std'si) ama 10 dosyayı birleştirmeden."""
    # 1) 10 dosyanın hepsinde bulunan denemeler (inner join eşdeğeri)
    keys = None
    for comp in C.COMPONENTS:
        for side in C.SIDES:
            k = pd.read_csv(Path(data_dir) / f"GRF_{comp}_PRO_{side}.csv", usecols=ID_COLS)
            k = pd.MultiIndex.from_frame(k)
            keys = k if keys is None else keys.intersection(k)
    keys = keys.to_frame(index=False)
    keys = keys[keys["SESSION_ID"].isin(meta["SESSION_ID"])]
    n_tr = keys.groupby("SESSION_ID").size()
    keys = keys[keys["SESSION_ID"].isin(n_tr[n_tr >= C.MIN_TRIALS_PER_SIDE].index)]
    key_idx = pd.MultiIndex.from_frame(keys)

    # 2) Deneme seviyesi için örneklem: hasta seanslarından en fazla k deneme
    cls = meta.set_index("SESSION_ID")["CLASS_LABEL"]
    pat = keys[keys["SESSION_ID"].map(cls).isin(PATIENT_CLASSES)]
    samp = pat.sample(frac=1.0, random_state=RS).groupby("SESSION_ID").head(trials_per_session)
    samp_idx = pd.MultiIndex.from_frame(samp[ID_COLS])

    means, var_feats, trial_parts = [], {}, []
    for comp in C.COMPONENTS:
        for side in C.SIDES:
            df = _read_pro(data_dir, comp, side).set_index(ID_COLS)
            df = df[df.index.isin(key_idx)]
            means.append(df.groupby(level="SESSION_ID").mean())
            if comp == "F_V":
                peak = df.max(axis=1)
                var_feats[f"F_V_{side}_peak_trial_std"] = peak.groupby(level="SESSION_ID").std()
            trial_parts.append(df[df.index.isin(samp_idx)])
            del df
            print(f"  {comp}-{side} okundu")
    mean_curves = pd.concat(means, axis=1).astype(np.float64)
    trial_curves = pd.concat(trial_parts, axis=1, join="inner").astype(np.float64).reset_index()
    return mean_curves, pd.DataFrame(var_feats), trial_curves


def define_cohorts(info: pd.DataFrame, meta: pd.DataFrame) -> dict[str, pd.Index]:
    """Filtreleri teker teker geri ekleyen iç içe kohortlar (C0 ⊂ ... ⊂ C3 kişi bazında)."""
    clean_sessions, _ = select_cohort(meta)
    avail = info.index
    st1 = info["SESSION_TYPE"] == 1
    no_ortho = info["SHOD_CONDITION"].isin([0, 1]) & (info["ORTHOPEDIC_INSOLE"] == 0)
    return {
        "C0: Temiz kohort": avail.intersection(clean_sessions["SESSION_ID"]),
        "C1: + tüm hızlar": avail[st1 & no_ortho],
        "C2: + ortopedik ayakkabı/tabanlık": avail[st1],
        "C3: + kontrol/tekrar seansları (tüm veri)": avail,
    }


# ===========================================================================
# 2) Yardımcılar: kişi bazlı katmanlar, metrikler, düzeltilmiş t-testi
# ===========================================================================
def subject_folds(subjects: pd.Series, labels: pd.Series, n_splits: int, seed: int):
    """Kişi tablosu üzerinde katmanlı (stratified) KFold. Her eleman: test kişi kümesi."""
    subj_tab = pd.DataFrame({"s": subjects.to_numpy(), "y": labels.to_numpy()}).drop_duplicates("s")
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for _, te in skf.split(subj_tab["s"], subj_tab["y"]):
        yield set(subj_tab["s"].iloc[te])


def multiclass_metrics(y_true, y_pred, proba=None, classes=None) -> dict:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    m = {"macro_f1": f1_score(y_true, y_pred, average="macro"),
         "bal_acc": balanced_accuracy_score(y_true, y_pred)}
    if "HC" in set(y_true):
        m["hc_f1"] = f1_score(y_true == "HC", y_pred == "HC")
        if proba is not None and classes is not None and "HC" in list(classes):
            m["hc_auc"] = roc_auc_score(y_true == "HC", proba[:, list(classes).index("HC")])
    return m


def corrected_ttest(a, b, n_train: int, n_test: int):
    """Nadeau & Bengio (2003) düzeltilmiş yeniden örnekleme t-testi (eşleştirilmiş).
    Tekrarlı CV katmanları bağımsız olmadığından sıradan t-testi fazla iyimserdir."""
    d = np.asarray(a) - np.asarray(b)
    J = len(d)
    var = d.var(ddof=1)
    if var == 0:
        return float(d.mean()), float("nan"), float("nan")
    t = d.mean() / np.sqrt((1 / J + n_test / n_train) * var)
    p = 2 * stats.t.sf(abs(t), df=J - 1)
    return float(d.mean()), float(t), float(p)


def repeated_subject_cv(model, X: pd.DataFrame, y: pd.Series, subjects: pd.Series,
                        n_splits=C.N_CV_SPLITS, n_repeats=3, binary_pos=None):
    """Kişi bazlı tekrarlı CV. Döndürür: katman metrikleri (DataFrame) + her tekrar için OOF tahmin."""
    rows, oof = [], []
    X, y, subjects = X.reset_index(drop=True), y.reset_index(drop=True), subjects.reset_index(drop=True)
    for rep in range(n_repeats):
        pred = pd.Series(index=y.index, dtype=object)
        prob = np.full((len(y), y.nunique()), np.nan)
        for k, te_subj in enumerate(subject_folds(subjects, y, n_splits, RS + rep)):
            te = subjects.isin(te_subj).to_numpy()
            est = clone(model).fit(X[~te], y[~te])
            p = est.predict(X[te])
            pr = est.predict_proba(X[te])
            pred[te] = p
            prob[te] = pr
            if binary_pos is not None:
                score = pr[:, list(est.classes_).index(binary_pos)]
                rows.append({"rep": rep, "fold": k, "auc": roc_auc_score(y[te] == binary_pos, score),
                             "bal_acc": balanced_accuracy_score(y[te], p)})
            else:
                rows.append({"rep": rep, "fold": k, **multiclass_metrics(y[te], p, pr, est.classes_)})
        oof.append(pred)
    return pd.DataFrame(rows), oof


def summarize(df: pd.DataFrame, by: list[str], metrics: list[str]) -> pd.DataFrame:
    g = df.groupby(by, sort=False)[metrics].agg(["mean", "std"])
    g.columns = [f"{m}_{s}" for m, s in g.columns]
    return g.reset_index()


# ===========================================================================
# 3) Deney A — Kohort ablasyonu ve "temiz test" transferi
# ===========================================================================
def cohort_ablation(X_sess, info, cohorts: dict, models: dict, n_splits=C.N_CV_SPLITS, n_repeats=3):
    """Her kohortta aynı kişi katmanlarıyla eğit; iki yerde test et:
        (i)  kendi kohortunun test satırları  -> yayımlanan tipik sonuç
        (ii) test kişilerinin TEMİZ seansları -> modelin gerçekten patolojiyi öğrenip öğrenmediği
        (iii) (i)'in yalnızca temiz testte de bulunan kişilerle sınırlanmış hâli (aynı kişiler)
        (iv) (iii)'ün kişi düzeyi hâli: seans olasılıkları kişi başına ortalanır (her kişi bir kez sayılır)
    Kısayol öğrenen model (i)/(iii)/(iv)'te yüksek, (ii)'de düşük skor alır.
    """
    clean_ids = cohorts["C0: Temiz kohort"]
    all_ids = cohorts["C3: + kontrol/tekrar seansları (tüm veri)"]
    subj = info.loc[all_ids, "SUBJECT_ID"]
    lab = info.loc[all_ids, "CLASS_LABEL"]
    rows = []
    for rep in range(n_repeats):
        for k, te_subj in enumerate(subject_folds(subj, lab, n_splits, RS + rep)):
            te_clean = clean_ids[info.loc[clean_ids, "SUBJECT_ID"].isin(te_subj)]
            clean_subj_te = set(info.loc[te_clean, "SUBJECT_ID"])
            for cname, ids in cohorts.items():
                in_te = info.loc[ids, "SUBJECT_ID"].isin(te_subj).to_numpy()
                tr_ids, te_ids = ids[~in_te], ids[in_te]
                for mname, model in models.items():
                    t0 = time.time()
                    est = clone(model).fit(X_sess.loc[tr_ids], info.loc[tr_ids, "CLASS_LABEL"])
                    # Ortak kişiler: kendi kohortunun test satırlarından yalnızca temiz testte de bulunan kişiler
                    te_common = te_ids[info.loc[te_ids, "SUBJECT_ID"].isin(clean_subj_te).to_numpy()]
                    for test_name, tids in [("kendi kohortu", te_ids), ("temiz test", te_clean),
                                            ("kendi kohortu (ortak kişiler)", te_common)]:
                        p = est.predict(X_sess.loc[tids])
                        pr = est.predict_proba(X_sess.loc[tids])
                        rows.append({"rep": rep, "fold": k, "kohort": cname, "model": mname,
                                     "test": test_name, "n_train": len(tr_ids), "n_test": len(tids),
                                     "n_test_kişi": info.loc[tids, "SUBJECT_ID"].nunique(),
                                     **multiclass_metrics(info.loc[tids, "CLASS_LABEL"], p, pr, est.classes_)})
                    # Kişi düzeyi: ortak kişilerin seans olasılıkları ortalanır -> her kişi bir kez sayılır
                    pr = pd.DataFrame(est.predict_proba(X_sess.loc[te_common]), index=te_common, columns=est.classes_)
                    g = info.loc[te_common, "SUBJECT_ID"].to_numpy()
                    pr_s = pr.groupby(g).mean()
                    y_s = info.loc[te_common, ["SUBJECT_ID", "CLASS_LABEL"]].drop_duplicates("SUBJECT_ID").set_index("SUBJECT_ID").loc[pr_s.index, "CLASS_LABEL"]
                    p_s = pr_s.columns.to_numpy()[pr_s.to_numpy().argmax(1)]
                    rows.append({"rep": rep, "fold": k, "kohort": cname, "model": mname,
                                 "test": "kendi kohortu (ortak kişiler, kişi düzeyi)", "n_train": len(tr_ids),
                                 "n_test": len(pr_s), "n_test_kişi": len(pr_s),
                                 **multiclass_metrics(y_s, p_s, pr_s.to_numpy(), est.classes_)})
                    print(f"  rep{rep} fold{k} {cname[:2]} {mname:<12} {time.time() - t0:5.1f} sn")
    return pd.DataFrame(rows)


def ablation_tests(abl: pd.DataFrame) -> pd.DataFrame:
    """Temiz testte: C0 ile eğitilen model vs. diğer kohortlarla eğitilen model (düzeltilmiş t-testi)."""
    clean = abl[abl["test"] == "temiz test"]
    out = []
    for mname, d in clean.groupby("model"):
        base = d[d["kohort"].str.startswith("C0")].sort_values(["rep", "fold"])
        for cname, dc in d.groupby("kohort"):
            if cname.startswith("C0"):
                continue
            dc = dc.sort_values(["rep", "fold"])
            for metric in ["macro_f1", "hc_f1"]:
                diff, t, p = corrected_ttest(dc[metric].to_numpy(), base[metric].to_numpy(),
                                             n_train=int(dc["n_train"].mean()), n_test=int(dc["n_test"].mean()))
                out.append({"model": mname, "karşılaştırma": f"{cname[:2]} − C0", "metrik": metric,
                            "ortalama_fark": diff, "t": t, "p": p})
    # Aynı kişiler üzerinde: kendi kohortu (kişi düzeyi) − temiz test
    for (mname, cname), d in abl.groupby(["model", "kohort"]):
        if cname.startswith("C0"):
            continue
        a = d[d["test"] == "kendi kohortu (ortak kişiler, kişi düzeyi)"].sort_values(["rep", "fold"])
        b = d[d["test"] == "temiz test"].sort_values(["rep", "fold"])
        for metric in ["macro_f1", "hc_f1"]:
            diff, t, p = corrected_ttest(a[metric].to_numpy(), b[metric].to_numpy(),
                                         n_train=int(b["n_train"].mean()), n_test=int(b["n_test"].mean()))
            out.append({"model": mname, "karşılaştırma": f"{cname[:2]} kendi (ortak kişi, kişi düzeyi) − temiz",
                        "metrik": metric, "ortalama_fark": diff, "t": t, "p": p})
    return pd.DataFrame(out)


# ===========================================================================
# 4) Deney B — Demografi referansı (GRF olmadan etiket ne kadar tahmin edilir?)
# ===========================================================================
def demographic_baseline(X_sess, info, clean_ids, models: dict, n_repeats=3):
    rows = []
    for task, classes in [("5 sınıf (HC dahil)", C.CLASS_ORDER), ("4 sınıf (yalnız hastalar)", PATIENT_CLASSES)]:
        ids = clean_ids[info.loc[clean_ids, "CLASS_LABEL"].isin(classes)]
        y, subj = info.loc[ids, "CLASS_LABEL"], info.loc[ids, "SUBJECT_ID"]
        demo = info.loc[ids, DEMO_COLS].astype(float)
        grf = X_sess.loc[ids]
        sets = {"Yalnız demografi": demo, "Yalnız GRF": grf,
                "GRF + demografi": pd.concat([grf, demo.add_prefix("demo_")], axis=1)}
        runs = [("Şans (stratified dummy)", "-", DummyClassifier(strategy="stratified", random_state=RS), demo)]
        runs += [(fs, m, mdl, Xf) for fs, Xf in sets.items() for m, mdl in models.items()]
        for fs, mname, mdl, Xf in runs:
            df, _ = repeated_subject_cv(mdl, Xf, y, subj, n_repeats=n_repeats)
            df["görev"], df["öznitelik"], df["model"] = task, fs, mname
            rows.append(df)
            print(f"  {task:<26} {fs:<24} {mname:<12} macro-F1={df['macro_f1'].mean():.3f}")
    return pd.concat(rows, ignore_index=True)


# ===========================================================================
# 5) Deney C — GRF karıştırıcıyı kodluyor mu? (cinsiyet, yaş, ayakkabı)
# ===========================================================================
def confound_decodability(X_sess, info, clean_ids, n_repeats=3):
    rf = lambda: make_pipeline(RandomForestClassifier(n_estimators=300, min_samples_leaf=3, n_jobs=-1,
                                                      class_weight="balanced_subsample", random_state=RS))
    lr = lambda: make_pipeline(LogisticRegression(C=0.01, max_iter=5000, class_weight="balanced"))
    rows = []
    for grp_name, grp in [("Yalnız hastalar", PATIENT_CLASSES), ("Yalnız sağlıklılar", ["HC"])]:
        ids = clean_ids[info.loc[clean_ids, "CLASS_LABEL"].isin(grp)]
        X, subj = X_sess.loc[ids], info.loc[ids, "SUBJECT_ID"]
        targets = {"Cinsiyet (SEX)": info.loc[ids, "SEX"].astype(str)}
        shod = info.loc[ids, "SHOD_CONDITION"]
        if shod.value_counts().min() >= 15:
            targets["Ayakkabı (çıplak ayak vs ayakkabılı)"] = shod.astype(str)
        for tname, yt in targets.items():
            pos = sorted(yt.unique())[-1]
            for mname, mdl in [("LogReg", lr()), ("RandomForest", rf())]:
                df, _ = repeated_subject_cv(mdl, X, yt, subj, n_repeats=n_repeats, binary_pos=pos)
                rows.append({"grup": grp_name, "hedef": tname, "model": mname, "n": len(ids),
                             "azınlık_n": int(yt.value_counts().min()),
                             "auc_mean": df["auc"].mean(), "auc_std": df["auc"].std(),
                             "bal_acc_mean": df["bal_acc"].mean()})
                print(f"  {grp_name:<18} {tname:<36} {mname:<12} AUC={df['auc'].mean():.3f}")
        # Yaş: regresyon (kişi bazlı CV)
        age = info.loc[ids, "AGE"].astype(float).reset_index(drop=True)
        Xr, sr = X.reset_index(drop=True), subj.reset_index(drop=True)
        for mname, mdl in [("Ridge", make_pipeline(Ridge(alpha=100.0))),
                           ("RandomForest", make_pipeline(RandomForestRegressor(n_estimators=300, min_samples_leaf=3,
                                                                                n_jobs=-1, random_state=RS)))]:
            r2s, maes = [], []
            for rep in range(n_repeats):
                for te_subj in subject_folds(sr, pd.Series(np.zeros(len(sr))), C.N_CV_SPLITS, RS + rep):
                    te = sr.isin(te_subj).to_numpy()
                    est = clone(mdl).fit(Xr[~te], age[~te])
                    p = est.predict(Xr[te])
                    r2s.append(r2_score(age[te], p))
                    maes.append(mean_absolute_error(age[te], p))
            rows.append({"grup": grp_name, "hedef": "Yaş (regresyon)", "model": mname, "n": len(ids),
                         "r2_mean": np.mean(r2s), "r2_std": np.std(r2s), "mae_mean": np.mean(maes)})
            print(f"  {grp_name:<18} {'Yaş':<36} {mname:<12} R²={np.mean(r2s):.3f} MAE={np.mean(maes):.1f}")
    return pd.DataFrame(rows)


# ===========================================================================
# 6) Deney D — Hata analizi: kadın hastalar daha sık "sağlıklı" mı sanılıyor?
# ===========================================================================
def error_by_demographics(X_sess, info, clean_ids, models: dict, n_repeats=3):
    """5 sınıflı GRF modelinin OOF tahminlerinde:
        - hastaların 'HC' diye yanlış sınıflanma oranı (cinsiyete ve yaş grubuna göre)
        - sağlıklıların doğru tanınma oranı (cinsiyete göre)
    Ki-kare testi her tekrarın sayımları toplanarak (tekrar 0) yapılır."""
    y, subj = info.loc[clean_ids, "CLASS_LABEL"], info.loc[clean_ids, "SUBJECT_ID"]
    sex = info.loc[clean_ids, "SEX"].map({0: "Kadın", 1: "Erkek"}).reset_index(drop=True)
    age = info.loc[clean_ids, "AGE"].reset_index(drop=True)
    age_grp = pd.cut(age, [0, 35, 45, 120], labels=["<35", "35–44", "≥45"], right=False)
    yy = y.reset_index(drop=True)
    rows, tests = [], []
    for mname, mdl in models.items():
        _, oof = repeated_subject_cv(mdl, X_sess.loc[clean_ids], y, subj, n_repeats=n_repeats)
        for rep, pred in enumerate(oof):
            is_pat = yy != "HC"
            for var_name, var in [("Cinsiyet", sex), ("Yaş grubu", age_grp)]:
                for lvl in var.dropna().unique():
                    mp = is_pat & (var == lvl)
                    mh = (~is_pat) & (var == lvl)
                    rows.append({"model": mname, "rep": rep, "değişken": var_name, "düzey": str(lvl),
                                 "hasta_n": int(mp.sum()),
                                 "hasta→HC_oranı": float((pred[mp] == "HC").mean()) if mp.any() else np.nan,
                                 "HC_n": int(mh.sum()),
                                 "HC_duyarlılık": float((pred[mh] == "HC").mean()) if mh.any() else np.nan})
            if rep == 0:
                for var_name, var in [("Cinsiyet", sex), ("Yaş grubu", age_grp)]:
                    tab = pd.crosstab(var[is_pat], pred[is_pat] == "HC")
                    chi2, p, _, _ = stats.chi2_contingency(tab)
                    tests.append({"model": mname, "değişken": var_name, "test": "hasta→HC oranı farkı",
                                  "chi2": chi2, "p": p})
        print(f"  {mname} hata analizi tamam")
    res = (pd.DataFrame(rows).groupby(["model", "değişken", "düzey"], sort=False)
           .agg(hasta_n=("hasta_n", "first"), hasta_HC_oranı=("hasta→HC_oranı", "mean"),
                hasta_HC_oranı_std=("hasta→HC_oranı", "std"), HC_n=("HC_n", "first"),
                HC_duyarlılık=("HC_duyarlılık", "mean")).reset_index())
    return res, pd.DataFrame(tests)


# ===========================================================================
# 7) Deney E — Demografik eşleştirme: HC vs hasta (ikili), eşleştirilmiş vs rastgele
# ===========================================================================
def match_patients(info_clean: pd.DataFrame, ratio=2, age_caliper=3.0, mass_caliper=10.0, seed=0):
    """Her sağlıklı kişiye aynı cinsiyetten, yaşı ±age_caliper ve kütlesi ±mass_caliper içinde
    `ratio` hasta eşler (yerine koymadan, en yakın komşu). Döndürür: seçilen SESSION_ID'ler."""
    rng = np.random.default_rng(seed)
    hc = info_clean[info_clean["CLASS_LABEL"] == "HC"]
    pool = info_clean[info_clean["CLASS_LABEL"] != "HC"].copy()
    chosen_hc, chosen_p = [], []
    for sid in rng.permutation(hc.index.to_numpy()):
        h = hc.loc[sid]
        cand = pool[(pool["SEX"] == h["SEX"]) & ((pool["AGE"] - h["AGE"]).abs() <= age_caliper)
                    & ((pool["BODY_MASS"] - h["BODY_MASS"]).abs() <= mass_caliper)]
        if len(cand) < ratio:
            continue
        dist = ((cand["AGE"] - h["AGE"]) / age_caliper) ** 2 + ((cand["BODY_MASS"] - h["BODY_MASS"]) / mass_caliper) ** 2
        pick = dist.nsmallest(ratio).index
        chosen_hc.append(sid)
        chosen_p.extend(pick)
        pool = pool.drop(pick)
    return pd.Index(chosen_hc + chosen_p)


def smd_table(info_sel: pd.DataFrame) -> dict:
    """Standartlaştırılmış ortalama farkı (|SMD| < 0.1 iyi denge kabul edilir)."""
    hc = info_sel["CLASS_LABEL"] == "HC"
    out = {}
    for c in DEMO_COLS:
        a, b = info_sel.loc[hc, c].astype(float), info_sel.loc[~hc, c].astype(float)
        out[f"SMD_{c}"] = (a.mean() - b.mean()) / np.sqrt((a.var() + b.var()) / 2)
    return out


def matched_analysis(X_sess, info, clean_ids, n_matchings=5, ratio=2, n_repeats=2):
    info_c = info.loc[clean_ids]
    models = {"LogReg": make_pipeline(LogisticRegression(C=0.01, max_iter=5000, class_weight="balanced")),
              "RandomForest": get_fixed_models()["RandomForest"]}
    rows, bal = [], []
    for mseed in range(n_matchings):
        matched = match_patients(info_c, ratio=ratio, seed=mseed)
        n_hc = int((info_c.loc[matched, "CLASS_LABEL"] == "HC").sum())
        rng = np.random.default_rng(100 + mseed)
        rand_hc = info_c.index[info_c["CLASS_LABEL"] == "HC"]
        rand_p = info_c.index[info_c["CLASS_LABEL"] != "HC"]
        random_sel = pd.Index(np.concatenate([rng.choice(rand_hc, n_hc, replace=False),
                                              rng.choice(rand_p, len(matched) - n_hc, replace=False)]))
        for sel_name, sel in [("Demografik eşleştirilmiş", matched), ("Rastgele (eşleştirmesiz)", random_sel)]:
            bal.append({"eşleştirme": mseed, "örneklem": sel_name, "n_HC": n_hc, "n_hasta": len(sel) - n_hc,
                        **smd_table(info_c.loc[sel])})
            yb = (info_c.loc[sel, "CLASS_LABEL"] == "HC").map({True: "HC", False: "Hasta"})
            subj = info_c.loc[sel, "SUBJECT_ID"]
            for fs, Xf in [("Yalnız demografi", info_c.loc[sel, DEMO_COLS].astype(float)),
                           ("Yalnız GRF", X_sess.loc[sel])]:
                for mname, mdl in models.items():
                    df, _ = repeated_subject_cv(mdl, Xf, yb, subj, n_repeats=n_repeats, binary_pos="HC")
                    rows.append({"eşleştirme": mseed, "örneklem": sel_name, "öznitelik": fs, "model": mname,
                                 "auc_mean": df["auc"].mean(), "bal_acc_mean": df["bal_acc"].mean()})
        print(f"  eşleştirme {mseed}: {n_hc} HC + {len(matched) - n_hc} hasta")
    res = pd.DataFrame(rows)
    summ = (res.groupby(["örneklem", "öznitelik", "model"], sort=False)
            .agg(auc_mean=("auc_mean", "mean"), auc_std=("auc_mean", "std"),
                 bal_acc=("bal_acc_mean", "mean")).reset_index())
    bal_s = pd.DataFrame(bal).groupby("örneklem", sort=False).mean(numeric_only=True).drop(columns="eşleştirme")
    return summ, bal_s.reset_index()


# ===========================================================================
# 8) Deney F — 3 kademeli sızıntı (deneme / seans / kişi), yalnız hastalar
# ===========================================================================
def three_level_leakage(trial_X: pd.DataFrame, n_splits=C.N_CV_SPLITS):
    feat_cols = [c for c in trial_X.columns if c not in ("SESSION_ID", "SUBJECT_ID", "CLASS_LABEL")]
    X, y = trial_X[feat_cols], trial_X["CLASS_LABEL"]
    model = make_pipeline(RandomForestClassifier(n_estimators=200, max_features="sqrt", min_samples_leaf=2,
                                                 class_weight="balanced_subsample", n_jobs=-1, random_state=RS))
    schemes = [
        ("Deneme bazlı (rastgele)", StratifiedKFold(n_splits, shuffle=True, random_state=RS), None),
        ("Seans bazlı (aynı kişinin diğer seansları train'de olabilir)",
         StratifiedGroupKFold(n_splits, shuffle=True, random_state=RS), trial_X["SESSION_ID"]),
        ("Kişi bazlı (doğru)", StratifiedGroupKFold(n_splits, shuffle=True, random_state=RS), trial_X["SUBJECT_ID"]),
    ]
    rows = []
    for name, cv, groups in schemes:
        scores, shared = [], []
        for tr, te in cv.split(X, y, groups):
            est = clone(model).fit(X.iloc[tr], y.iloc[tr])
            scores.append(f1_score(y.iloc[te], est.predict(X.iloc[te]), average="macro"))
            shared.append(np.isin(trial_X["SUBJECT_ID"].iloc[te].unique(),
                                  trial_X["SUBJECT_ID"].iloc[tr].unique()).mean())
        rows.append({"bölme": name, "macro_f1_mean": np.mean(scores), "macro_f1_std": np.std(scores),
                     "test_kişilerinin_train'de_görülme_oranı": np.mean(shared),
                     "katman_skorları": np.round(scores, 3).tolist()})
        print(f"  {name:<62} macro-F1={np.mean(scores):.3f}±{np.std(scores):.3f}")
    return pd.DataFrame(rows)
