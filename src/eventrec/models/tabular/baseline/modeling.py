from __future__ import annotations

import argparse

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    from catboost import CatBoostClassifier
except Exception:  # pragma: no cover
    CatBoostClassifier = None


def make_tabular_model(model_name: str, args: argparse.Namespace):
    if model_name == "logreg":
        return Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("model", LogisticRegression(max_iter=1000, class_weight="balanced")),
            ]
        )

    if model_name == "rf":
        return Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=300,
                        max_depth=10,
                        min_samples_leaf=5,
                        n_jobs=-1,
                        class_weight="balanced_subsample",
                        random_state=42,
                    ),
                ),
            ]
        )

    if model_name == "catboost":
        if CatBoostClassifier is None:
            raise RuntimeError("CatBoost is not available in this environment.")
        return CatBoostClassifier(
            iterations=args.iterations,
            depth=args.depth,
            learning_rate=args.learning_rate,
            l2_leaf_reg=getattr(args, "l2_leaf_reg", 3.0),
            eval_metric="AUC",
            loss_function="Logloss",
            random_seed=42,
            verbose=False,
        )

    raise ValueError(f"Unsupported model: {model_name}")
