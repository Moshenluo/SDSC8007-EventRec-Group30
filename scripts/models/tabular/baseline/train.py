from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[4]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from eventrec.data import load_training_bundle
from eventrec.features import build_training_frame
from eventrec.history import build_fold_history_features
from eventrec.metrics import mapk_from_frame
from eventrec.models.tabular.baseline.modeling import make_tabular_model

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a baseline model for event recommendation.")
    parser.add_argument("--folds", type=int, default=5, help="Number of GroupKFold splits.")
    parser.add_argument(
        "--model",
        choices=["logreg", "rf", "catboost"],
        default="logreg",
        help="Baseline model to use.",
    )
    parser.add_argument(
        "--n-neg-samples",
        type=int,
        default=0,
        help="Number of random negative samples per user (augments training data).",
    )
    parser.add_argument(
        "--use-history",
        action="store_true",
        help="Add fold-safe interaction history features built from the training split only.",
    )
    parser.add_argument(
        "--use-topic-pca",
        action="store_true",
        help="Add experimental topic PCA and user-topic similarity features.",
    )
    parser.add_argument(
        "--use-raw-topics",
        action="store_true",
        help="Add raw c_1...c_101 event content columns as numeric features.",
    )
    parser.add_argument(
        "--use-location-features",
        action="store_true",
        help="Add text-based user-location and event-location matching features.",
    )
    parser.add_argument(
        "--use-user-context-features",
        action="store_true",
        help="Add within-user candidate rank and centered context features.",
    )
    parser.add_argument(
        "--neutral-weight",
        type=float,
        default=1.0,
        help="Sample weight for neutral rows where interested=0 and not_interested=0.",
    )
    parser.add_argument("--iterations", type=int, default=400, help="CatBoost iterations.")
    parser.add_argument("--depth", type=int, default=6, help="CatBoost tree depth.")
    parser.add_argument("--learning-rate", type=float, default=0.05, help="CatBoost learning rate.")
    parser.add_argument("--l2-leaf-reg", type=float, default=3.0, help="CatBoost L2 leaf regularization.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    bundle = load_training_bundle(n_neg_samples=args.n_neg_samples)
    frame, base_feature_cols, categorical_cols = build_training_frame(
        bundle,
        include_topic_pca=args.use_topic_pca,
        include_raw_topics=args.use_raw_topics,
        include_location_features=args.use_location_features,
        include_user_context_features=args.use_user_context_features,
    )

    keep_cols = ["user", "event", "label", "user_id_event", "interaction_type"] + base_feature_cols + categorical_cols
    keep_cols = list(dict.fromkeys(keep_cols))
    frame = frame[keep_cols].copy()
    y = frame["label"].astype(int)
    groups = frame["user"]

    splitter = GroupKFold(n_splits=args.folds)
    fold_rows = []

    for fold, (train_idx, valid_idx) in enumerate(splitter.split(frame, y, groups=groups), start=1):
        fold_train = frame.iloc[train_idx].copy()
        fold_valid = frame.iloc[valid_idx].copy()
        y_train = y.iloc[train_idx]
        y_valid = y.iloc[valid_idx]
        sample_weight = fold_train["interaction_type"].map(
            {"positive": 1.0, "negative": 1.0, "neutral": args.neutral_weight}
        ).astype(float).to_numpy()

        feature_cols = list(base_feature_cols)
        if args.use_history:
            fold_train = build_fold_history_features(fold_train, fold_train)
            fold_valid = build_fold_history_features(fold_train, fold_valid)
            history_cols = [
                "event_hist_count",
                "event_hist_pos",
                "event_hist_invited_rate",
                "event_hist_pos_rate",
                "event_hist_pos_rate_smoothed",
                "organizer_hist_count",
                "organizer_hist_pos",
                "organizer_hist_pos_rate",
                "organizer_hist_pos_rate_smoothed",
                "is_known_event",
                "is_known_organizer",
                "event_organizer_rate_gap",
            ]
            feature_cols.extend(history_cols)

        model = make_tabular_model(args.model, args)
        X_train = fold_train[feature_cols + categorical_cols] if args.model == "catboost" else fold_train[feature_cols]
        X_valid = fold_valid[feature_cols + categorical_cols] if args.model == "catboost" else fold_valid[feature_cols]

        if args.model == "catboost":
            cat_indices = [X_train.columns.get_loc(col) for col in categorical_cols]
            model.fit(X_train, y_train, cat_features=cat_indices, sample_weight=sample_weight)
            pred = model.predict_proba(X_valid)[:, 1]
        else:
            model.fit(X_train, y_train, model__sample_weight=sample_weight)
            pred = model.predict_proba(X_valid)[:, 1]

        valid_frame = fold_valid[["user", "event", "label"]].copy()
        valid_frame["score"] = pred

        auc = roc_auc_score(y_valid, pred)
        map200 = mapk_from_frame(valid_frame, label_col="label", score_col="score", k=200)
        fold_rows.append({"fold": fold, "roc_auc": auc, "map@200": map200})
        print(f"Fold {fold}: ROC-AUC={auc:.4f}, MAP@200={map200:.4f}")

    results = pd.DataFrame(fold_rows)
    print("\nMean scores")
    print(results[["roc_auc", "map@200"]].mean().to_string())


if __name__ == "__main__":
    main()
