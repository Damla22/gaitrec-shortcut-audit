"""Modeller ve hiperparametre ızgaraları.

Tüm modeller AYNI ön işleme Pipeline'ını kullanır:
    SimpleImputer(median) -> StandardScaler -> model

Pipeline sayesinde GridSearchCV / cross_validate her katmanda imputer ve
scaler'ı SADECE o katmanın train kısmıyla fit eder; validation/test verisi
hiçbir zaman fit'e girmez. Sızıntıyı önleyen asıl mekanizma budur.

Algoritma aileleri (her model farklı bir algoritma ailesindendir):
    1. Lojistik Regresyon       -> doğrusal model
    2. K-En Yakın Komşu (KNN)   -> örnek tabanlı
    3. Destek Vektör Makinesi   -> çekirdek tabanlı
    4. Random Forest            -> bagging / ağaç topluluğu
    5. Histogram Gradient Boost -> boosting
    6. MLP (Yapay Sinir Ağı)    -> zorunlu ANN
"""
from __future__ import annotations

from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from . import config as C

RS = C.RANDOM_STATE


def make_pipeline(model) -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", model),
    ])


def get_mlp(**kwargs) -> MLPClassifier:
    params = dict(hidden_layer_sizes=(128, 64), activation="relu", solver="adam",
                  alpha=1e-3, learning_rate_init=1e-3, batch_size=64, max_iter=500,
                  early_stopping=True, validation_fraction=0.15, n_iter_no_change=20,
                  random_state=RS)
    params.update(kwargs)
    return MLPClassifier(**params)


def get_models() -> dict[str, tuple[Pipeline, dict]]:
    """isim -> (pipeline, param_grid)."""
    return {
        "LogReg": (
            make_pipeline(LogisticRegression(max_iter=5000, class_weight="balanced")),
            {"model__C": [0.01, 0.1, 1, 10]},
        ),
        "KNN": (
            make_pipeline(KNeighborsClassifier()),
            {"model__n_neighbors": [5, 11, 21, 31], "model__weights": ["uniform", "distance"]},
        ),
        "SVM-RBF": (
            make_pipeline(SVC(kernel="rbf", class_weight="balanced", probability=True, random_state=RS)),
            {"model__C": [0.1, 1, 10], "model__gamma": ["scale", 0.01, 0.001]},
        ),
        "RandomForest": (
            make_pipeline(RandomForestClassifier(n_estimators=500, class_weight="balanced_subsample",
                                                 n_jobs=-1, random_state=RS)),
            {"model__max_depth": [None, 15], "model__min_samples_leaf": [1, 3],
             "model__max_features": ["sqrt", 0.3]},
        ),
        "HistGB": (
            make_pipeline(HistGradientBoostingClassifier(class_weight="balanced", random_state=RS)),
            {"model__learning_rate": [0.05, 0.1], "model__max_depth": [None, 6],
             "model__l2_regularization": [0.0, 1.0]},
        ),
        "MLP": (
            make_pipeline(get_mlp()),
            {"model__hidden_layer_sizes": [(64,), (128, 64), (256, 128, 64)],
             "model__alpha": [1e-4, 1e-3, 1e-2]},
        ),
    }


# Sonuç tablosu için: modelin ailesi
MODEL_FAMILIES = {
    "LogReg": "Doğrusal model",
    "KNN": "Örnek tabanlı",
    "SVM-RBF": "Çekirdek tabanlı",
    "RandomForest": "Bagging (ağaç topluluğu)",
    "HistGB": "Boosting (ağaç topluluğu)",
    "MLP": "Yapay sinir ağı (ANN)",
}
