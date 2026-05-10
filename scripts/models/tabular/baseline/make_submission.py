from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from eventrec.data import load_train_test_bundle
from eventrec.features import build_interaction_frame
from eventrec.models.tabular.baseline.modeling import make_tabular_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train on full data and build a submission-style ranking file.")
    parser.add_argument("--model", choices=["catboost", "logreg", "rf"], default="catboost")
    parser.add_argument("--neutral-weight", type=float, default=1.0)
    parser.add_argument("--iterations", type=int, default=400)
    parser.add_argument("--depth", type=int, default=6)
    parser.add_argument("--learning-rate", type=float, default=0.05)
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
        "--output",
        type=str,
        default=str(ROOT / "outputs" / "submission_best.csv"),
        help="Output CSV path.",
    )
    return parser.parse_args()


def format_event_list(events: list[int]) -> str:
    return "[" + ", ".join(f"{int(event)}L" for event in events) + "]"


def main() -> None:
    args = parse_args()
    bundle = load_train_test_bundle()
    train_frame, feature_cols, categorical_cols = build_interaction_frame(
        bundle,
        interactions_key="train",
        include_topic_pca=args.use_topic_pca,
        include_raw_topics=args.use_raw_topics,
        include_location_features=args.use_location_features,
        include_user_context_features=args.use_user_context_features,
    )

    test_bundle = dict(bundle)
    test_bundle["friend_overlap"] = bundle["test_friend_overlap"]
    test_frame, _, _ = build_interaction_frame(
        test_bundle,
        interactions_key="test",
        include_topic_pca=args.use_topic_pca,
        include_raw_topics=args.use_raw_topics,
        include_location_features=args.use_location_features,
        include_user_context_features=args.use_user_context_features,
    )

    train_keep = ["user", "event", "label", "interaction_type"] + feature_cols + categorical_cols
    test_keep = ["user", "event"] + feature_cols + categorical_cols
    train_keep = list(dict.fromkeys(train_keep))
    test_keep = list(dict.fromkeys(test_keep))
    train_frame = train_frame[train_keep].copy()
    test_frame = test_frame[test_keep].copy()

    sample_weight = train_frame["interaction_type"].map(
        {"positive": 1.0, "negative": 1.0, "neutral": args.neutral_weight}
    ).astype(float).to_numpy()

    X_train = train_frame[feature_cols + categorical_cols] if args.model == "catboost" else train_frame[feature_cols]
    y_train = train_frame["label"].astype(int)
    X_test = test_frame[feature_cols + categorical_cols] if args.model == "catboost" else test_frame[feature_cols]

    model = make_tabular_model(args.model, args)
    if args.model == "catboost":
        cat_indices = [X_train.columns.get_loc(col) for col in categorical_cols]
        model.fit(X_train, y_train, cat_features=cat_indices, sample_weight=sample_weight)
    else:
        model.fit(X_train, y_train, model__sample_weight=sample_weight)

    test_frame["score"] = model.predict_proba(X_test)[:, 1]
    rankings = (
        test_frame.sort_values(["user", "score"], ascending=[True, False])
        .groupby("user")["event"]
        .apply(lambda s: format_event_list(s.tolist()))
        .reset_index()
    )
    rankings.columns = ["User", "Events"]

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rankings.to_csv(output_path, index=False)
    print(output_path)


if __name__ == "__main__":
    main()
