"""The 17 tabular baselines on the flattened graph features (`graph.flatten`). Settings: `config.BASELINES`.

Scaled models are wrapped in a pipeline with a median imputer and a standard scaler, so every step is fitted
on the training part alone. xgb, lgbm and catboost come with the [baselines] extra.
"""
from __future__ import annotations

import contextlib
import importlib.util
import sys

from . import config

REQUIRES = {"xgb": "xgboost", "lgbm": "lightgbm", "catboost": "catboost"}      # optional packages per model
SCALED = {"logreg", "lin_svm", "rbf_svm", "knn", "mlp", "lda", "qda", "ridge"}


def missing(kind: str) -> str | None:
    """Name of the optional package `kind` needs and that is not installed, else None."""
    pkg = REQUIRES.get(kind)
    return pkg if pkg and importlib.util.find_spec(pkg) is None else None


def baseline_threads():
    """Single-threaded context on macOS (torch and scikit-learn each ship an OpenMP runtime)."""
    if sys.platform != "darwin":
        return contextlib.nullcontext()
    from threadpoolctl import threadpool_limits
    return threadpool_limits(1)


def _estimator(kind: str, params: dict):
    if kind == "rf":
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(**params)
    if kind == "extra":
        from sklearn.ensemble import ExtraTreesClassifier
        return ExtraTreesClassifier(**params)
    if kind == "dt":
        from sklearn.tree import DecisionTreeClassifier
        return DecisionTreeClassifier(**params)
    if kind == "gbdt":
        from sklearn.ensemble import GradientBoostingClassifier
        return GradientBoostingClassifier(**params)
    if kind == "adaboost":
        from sklearn.ensemble import AdaBoostClassifier
        return AdaBoostClassifier(**params)
    if kind == "logreg":
        from sklearn.linear_model import LogisticRegression
        return LogisticRegression(**params)
    if kind == "ridge":
        from sklearn.linear_model import RidgeClassifier
        return RidgeClassifier(**params)
    if kind == "lin_svm":
        from sklearn.svm import LinearSVC
        return LinearSVC(**params)
    if kind == "rbf_svm":
        from sklearn.svm import SVC
        return SVC(kernel="rbf", **params)
    if kind == "knn":
        from sklearn.neighbors import KNeighborsClassifier
        return KNeighborsClassifier(**params)
    if kind == "gnb":
        from sklearn.naive_bayes import GaussianNB
        return GaussianNB(**params)
    if kind == "mlp":
        from sklearn.neural_network import MLPClassifier
        return MLPClassifier(**params)
    if kind == "lda":
        from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
        return LinearDiscriminantAnalysis(**params)
    if kind == "qda":
        from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
        return QuadraticDiscriminantAnalysis(**params)
    if kind == "xgb":
        from xgboost import XGBClassifier
        return XGBClassifier(**params)
    if kind == "lgbm":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(**params)
    if kind == "catboost":
        from catboost import CatBoostClassifier
        return CatBoostClassifier(verbose=0, allow_writing_files=False, **params)
    raise ValueError(f"unknown model {kind!r}; choose from {tuple(config.BASELINES)}")


def baseline(kind: str, params: dict | None = None):
    """Pipeline for one tabular baseline: imputation, optional scaling and the estimator."""
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    p = {**config.BASELINES[kind], **(params or {})}
    steps = [SimpleImputer(strategy="median", keep_empty_features=True)]
    if kind in SCALED:
        steps.append(StandardScaler())
    return make_pipeline(*steps, _estimator(kind, p))
