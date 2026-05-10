"""CatBoost hyperparameter search with 3-fold grouped CV."""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[4]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import argparse
import itertools
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from eventrec.data import load_training_bundle
from eventrec.features import build_training_frame
from eventrec.metrics import mapk_from_frame
from eventrec.models.tabular.baseline.modeling import make_tabular_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", type=int, default=3)
    parser.add_argument("--neutral-weight", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    np.random.seed(args.seed)

    bundle = load_training_bundle()
    frame, feature_cols, categorical_cols = build_training_frame(bundle)
    keep_cols = ["user", "event", "label", "interaction_type"] + feature_cols + categorical_cols
    keep_cols = list(dict.fromkeys(keep_cols))
    frame = frame[keep_cols].copy().reset_index(drop=True)
    y = frame["label"].astype(int)
    groups = frame["user"]

    # Param grid: focus on depth and learning_rate first
    depths = [4, 6, 8, 10]
    lrs = [0.01, 0.03, 0.05, 0.1]
    l2s = [3]
    iters_options = [500]

    results = []
    best_map = -1.0
    best_params = {}

    total = len(depths) * len(lrs) * len(l2s) * len(iters_options)
    trial = 0

    for depth, lr, l2, iters in itertools.product(depths, lrs, l2s, iters_options):
        trial += 1
        fold_preds = np.zeros(len(frame))
        splitter = GroupKFold(n_splits=args.folds)

        for fold, (tr_idx, va_idx) in enumerate(
            splitter.split(frame, y, groups=groups), start=1
        ):
            train = frame.iloc[tr_idx]
            test = frame.iloc[va_idx]
            y_train = y.iloc[tr_idx]
            w = train["interaction_type"].map(
                {"positive": 1.0, "negative": 1.0, "neutral": args.neutral_weight}
            ).astype(float).to_numpy()

            cb_args = argparse.Namespace(
                model="catboost", iterations=iters, depth=depth,
                learning_rate=lr, neutral_weight=args.neutral_weight,
            )
            model = make_tabular_model("catboost", cb_args)

            # Set l2_leaf_reg via set_params if the pipeline supports it
            if hasattr(model, "named_steps") and "model" in model.named_steps:
                model.named_steps["model"].set_params(l2_leaf_reg=l2)
            else:
                model.set_params(l2_leaf_reg=l2)

            X_train = train[feature_cols + categorical_cols]
            X_test = test[feature_cols + categorical_cols]
            cat_idx = [X_train.columns.get_loc(c) for c in categorical_cols]
            model.fit(X_train, y_train, cat_features=cat_idx, sample_weight=w)
            fold_preds[va_idx] = model.predict_proba(X_test)[:, 1]

        valid = frame[["user", "event", "label"]].copy()
        valid["score"] = fold_preds
        map200 = mapk_from_frame(valid, label_col="label", score_col="score", k=200)

        results.append({
            "depth": depth, "lr": lr, "l2": l2, "iters": iters, "map@200": map200
        })

        marker = " ★" if map200 > best_map else ""
        if map200 > best_map:
            best_map = map200
            best_params = {"depth": depth, "lr": lr, "l2": l2, "iters": iters}
        print(f"[{trial}/{total}] depth={depth}, lr={lr}, l2={l2}, iters={iters} → MAP@200={map200:.4f}{marker}")

    res_df = pd.DataFrame(results).sort_values("map@200", ascending=False).reset_index(drop=True)
    print("\n=== Top 10 configurations ===")
    print(res_df.head(10).to_string(index=False))
    print(f"\nBest: {best_params} → MAP@200={best_map:.4f}")

    # Print by parameter
    print("\n=== By depth ===")
    print(res_df.groupby("depth")["map@200"].mean().to_string())
    print("\n=== By lr ===")
    print(res_df.groupby("lr")["map@200"].mean().to_string())
    print("\n=== By l2_leaf_reg ===")
    print(res_df.groupby("l2")["map@200"].mean().to_string())
    print("\n=== By iterations ===")
    print(res_df.groupby("iters")["map@200"].mean().to_string())

    # Save results
    output_path = ROOT / "outputs" / "catboost_hparam_search.csv"
    res_df.to_csv(output_path, index=False)
    print(f"\nSaved to: {output_path}")


if __name__ == "__main__":
    main()
