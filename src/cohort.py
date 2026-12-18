"""Kohort (çalışma örneklemi) seçimi ve karıştırıcı faktör kontrolü.

Neden gerekli?
- Bir hasta birden fazla seansa sahip olabilir (ilk ölçüm, kontrol, tekrar yatış).
  Sadece İLK ölçümü alırsak her kişi tek bir zaman noktasıyla temsil edilir.
- Sağlıklı kontroller 3 hızda yürümüş, hastalar sadece kendi hızlarında.
  Hızı sabitlemezsek model "hastalığı" değil "hızı" öğrenebilir.
- Ortopedik ayakkabı / tabanlık sadece hastalarda var -> aynı kestirme riski.

Bu adımlar da hiçbir istatistik öğrenmez (sadece kural tabanlı filtre),
dolayısıyla bölmeden ÖNCE yapılması sızıntı yaratmaz.
"""
from __future__ import annotations

import pandas as pd

from . import config as C


def select_cohort(meta: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Filtreleri sırayla uygular.

    Döndürür:
        sessions : kişi başına TEK seans (SUBJECT_ID, SESSION_ID, CLASS_LABEL, ...)
        flow     : her adımdan sonra kalan kişi/seans sayısı (kohort akış tablosu)
    """
    steps = []

    def log(name, df):
        steps.append({
            "adım": name,
            "seans": df["SESSION_ID"].nunique(),
            "kişi": df["SUBJECT_ID"].nunique(),
            **{f"kişi_{c}": df.loc[df["CLASS_LABEL"] == c, "SUBJECT_ID"].nunique() for c in C.CLASS_ORDER},
        })

    df = meta.copy()
    log("Tüm metadata", df)

    df = df[df["SESSION_TYPE"] == C.SESSION_TYPE_INITIAL]
    log("Sadece ilk ölçüm seansı (SESSION_TYPE=1)", df)

    df = df[df["SPEED"] == C.SPEED_SELF_SELECTED]
    log("Sadece kendi hızında yürüyüş (SPEED=2)", df)

    df = df[df["SHOD_CONDITION"].isin(C.ALLOWED_SHOD)]
    log("Ortopedik ayakkabı hariç (SHOD_CONDITION ∈ {0,1})", df)

    if C.EXCLUDE_ORTHOPEDIC_INSOLE:
        df = df[df["ORTHOPEDIC_INSOLE"] == 0]
        log("Ortopedik tabanlık hariç", df)

    # Bir kişinin hâlâ birden fazla seansı kaldıysa en küçük SESSION_ID'yi (ilkini) al
    df = df.sort_values(["SUBJECT_ID", "SESSION_ID"]).drop_duplicates("SUBJECT_ID", keep="first")
    log("Kişi başına tek seans", df)

    return df.reset_index(drop=True), pd.DataFrame(steps)


def confound_check(sessions: pd.DataFrame) -> pd.DataFrame:
    """FİLTRELEMEDEN SONRA karıştırıcı faktörler sınıflar arasında nasıl dağılıyor?

    Filtrelerin işe yaradığını göstermek için: hız tek değer olmalı, ayakkabı
    oranları sınıflar arasında çok farklı olmamalı. Yaş farkı da burada görünür
    (yaş öznitelik olarak kullanılmıyor ama yürüyüşü etkileyebilir -> sınırlılık).
    """
    agg = {"kişi": ("SUBJECT_ID", "nunique"),
           "hız_değerleri": ("SPEED", lambda s: sorted(s.dropna().unique().tolist())),
           "ayakkabılı_oranı": ("SHOD_CONDITION", lambda s: (s == 1).mean())}
    if "AGE" in sessions.columns:
        agg["yaş_ort"] = ("AGE", "mean")
        agg["yaş_std"] = ("AGE", "std")
    if "SEX" in sessions.columns:
        agg["SEX_1_oranı"] = ("SEX", "mean")
    return sessions.groupby("CLASS_LABEL").agg(**agg).reindex(C.CLASS_ORDER)


def builtin_split_overlap(meta: pd.DataFrame) -> dict | None:
    """Veri setinin hazır TRAIN/TEST sütunlarında aynı kişi iki tarafta da var mı?

    Hazır bölme analizde kullanılmaz; bu fonksiyon yalnızca iki küme arasındaki
    kişi çakışmasını raporlar.
    """
    if not {"TRAIN", "TEST"}.issubset(meta.columns):
        return None
    tr = set(meta.loc[meta["TRAIN"] == 1, "SUBJECT_ID"])
    te = set(meta.loc[meta["TEST"] == 1, "SUBJECT_ID"])
    return {"train_kişi": len(tr), "test_kişi": len(te), "ortak_kişi": len(tr & te)}
