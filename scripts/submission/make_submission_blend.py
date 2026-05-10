"""Generate final submission CSV using tuned CatBoost + LightGBM blend.

Trains on full training data, predicts on test set, outputs ranked event lists.
Blend weights: 0.50 CatBoost(tuned) + 0.50 LightGBM(tuned) — best result from the current 5-fold CV rerun.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import lightgbm as lgb
import pandas as pd

SRC = None
for p in Path(__file__).resolve().parents:
    if (p / "src").is_dir():
        SRC = p / "src"
        break
assert SRC is not None, "Could not find src/ directory"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
ROOT = SRC.parent

from eventrec.data import load_train_test_bundle
from eventrec.features import build_interaction_frame
from eventrec.models.tabular.baseline.modeling import make_tabular_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--neutral-weight", type=float, default=1.0)

    # CatBoost tuned
    parser.add_argument("--cat-iterations", type=int, default=500)
    parser.add_argument("--cat-depth", type=int, default=8)
    parser.add_argument("--cat-lr", type=float, default=0.03)
    parser.add_argument("--cat-l2", type=float, default=3)

    # LightGBM tuned
    parser.add_argument("--lgb-iterations", type=int, default=400)
    parser.add_argument("--lgb-lr", type=float, default=0.01)
    parser.add_argument("--lgb-num-leaves", type=int, default=63)
    parser.add_argument("--lgb-subsample", type=float, default=0.8)
    parser.add_argument("--lgb-colsample-bytree", type=float, default=0.8)

    # Blend
    parser.add_argument("--w-catboost", type=float, default=0.50)
    parser.add_argument("--w-lightgbm", type=float, default=0.50)

    parser.add_argument("--output", type=str, default=str(ROOT / "outputs" / "submission_best.csv"))
    return parser.parse_args()


def format_event_list(events: list[int]) -> str:
    return "[" + ", ".join(f"{int(event)}L" for event in events) + "]"


def main() -> None:
    args = parse_args()
    bundle = load_train_test_bundle()

    # ── Build training features ──
    train_frame, feature_cols, categorical_cols = build_interaction_frame(bundle, interactions_key="train")
    train_keep = ["user", "event", "label", "interaction_type"] + feature_cols + categorical_cols
    train_keep = list(dict.fromkeys(train_keep))
    train_frame = train_frame[train_keep].copy()

    # ── Build test features ──
    test_bundle = dict(bundle)
    test_bundle["friend_overlap"] = bundle["test_friend_overlap"]
    test_frame, _, _ = build_interaction_frame(test_bundle, interactions_key="test")
    test_keep = ["user", "event"] + feature_cols + categorical_cols
    test_keep = list(dict.fromkeys(test_keep))
    test_frame = test_frame[test_keep].copy()

    y_train = train_frame["label"].astype(int)
    sample_weight = train_frame["interaction_type"].map(
        {"positive": 1.0, "negative": 1.0, "neutral": args.neutral_weight}
    ).astype(float).to_numpy()

    # ── Train CatBoost (tuned) ──
    print("Training CatBoost (tuned)...")
    cat_X_tr = train_frame[feature_cols + categorical_cols]
    cat_X_te = test_frame[feature_cols + categorical_cols]
    cat_idx = [cat_X_tr.columns.get_loc(c) for c in categorical_cols]

    cb_args = argparse.Namespace(
        model="catboost", iterations=args.cat_iterations,
        depth=args.cat_depth, learning_rate=args.cat_lr,
        neutral_weight=args.neutral_weight,
    )
    cat_model = make_tabular_model("catboost", cb_args)
    cat_model.set_params(l2_leaf_reg=args.cat_l2)
    cat_model.fit(cat_X_tr, y_train, cat_features=cat_idx, sample_weight=sample_weight)
    test_frame["cat_score"] = cat_model.predict_proba(cat_X_te)[:, 1]

    # ── Train LightGBM (tuned) — numeric features only ──
    print("Training LightGBM (tuned)...")
    lgb_X_tr = train_frame[feature_cols].copy()
    lgb_X_te = test_frame[feature_cols].copy()
    train_data = lgb.Dataset(lgb_X_tr, label=y_train, weight=sample_weight)
    lgb_params = dict(
        objective="binary", metric="auc", boosting_type="gbdt",
        num_leaves=args.lgb_num_leaves, learning_rate=args.lgb_lr,
        subsample=args.lgb_subsample, colsample_bytree=args.lgb_colsample_bytree,
        max_depth=-1, verbosity=-1, seed=42, num_threads=4,
    )
    lgb_model = lgb.train(lgb_params, train_data, num_boost_round=args.lgb_iterations)
    test_frame["lgb_score"] = lgb_model.predict(lgb_X_te)

    # ── Blend ──
    w_cat, w_lgb = args.w_catboost, args.w_lightgbm
    test_frame["score"] = w_cat * test_frame["cat_score"] + w_lgb * test_frame["lgb_score"]
    print(f"Blend applied: w_catboost={w_cat}, w_lightgbm={w_lgb}")

    # ── Rank per user ──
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
    print(f"\nSubmission saved to: {output_path}")
    print(f"  Rows: {len(rankings)} users")
    print(f"  Columns: {list(rankings.columns)}")
    print(f"  Sample:")
    print(rankings.head(3).to_string(index=False))


if __name__ == "__main__":
    main()
