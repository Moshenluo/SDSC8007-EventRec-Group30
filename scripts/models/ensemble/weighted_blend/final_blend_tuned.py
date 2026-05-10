"""Final 5-fold validation: CatBoost(tuned) + LightGBM(tuned) weighted blend.

Uses best found params for both models and searches blend weights.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[4]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from eventrec.data import load_training_bundle
from eventrec.features import build_training_frame
from eventrec.metrics import mapk_from_frame
from eventrec.models.tabular.baseline.modeling import make_tabular_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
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

    parser.add_argument("--blend-step", type=float, default=0.05)
    parser.add_argument("--output", type=Path, default=Path("outputs") / "oof_blend_tuned_v2.csv")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    np.random.seed(seed)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    bundle = load_training_bundle()
    frame, feature_cols, categorical_cols = build_training_frame(bundle)
    keep_cols = ["user", "event", "label", "interaction_type"] + feature_cols + categorical_cols
    keep_cols = list(dict.fromkeys(keep_cols))
    frame = frame[keep_cols].copy().reset_index(drop=True)

    y = frame["label"].astype(int)
    groups = frame["user"]
    splitter = GroupKFold(n_splits=args.folds)

    oof_rows = []
    fold_summary = []

    for fold, (tr_idx, va_idx) in enumerate(splitter.split(frame, y, groups=groups), start=1):
        tr = frame.iloc[tr_idx].copy().reset_index(drop=True)
        va = frame.iloc[va_idx].copy().reset_index(drop=True)

        # ── CatBoost ──
        cat_tr = tr[feature_cols + categorical_cols]
        cat_va = va[feature_cols + categorical_cols]
        y_tr = tr["label"].astype(int)
        w = tr["interaction_type"].map(
            {"positive": 1.0, "negative": 1.0, "neutral": args.neutral_weight}
        ).astype(float).to_numpy()
        cat_idx = [cat_tr.columns.get_loc(c) for c in categorical_cols]

        cb_args = argparse.Namespace(
            model="catboost", iterations=args.cat_iterations,
            depth=args.cat_depth, learning_rate=args.cat_lr,
            neutral_weight=args.neutral_weight,
        )
        cat_model = make_tabular_model("catboost", cb_args)
        cat_model.set_params(l2_leaf_reg=args.cat_l2)
        cat_model.fit(cat_tr, y_tr, cat_features=cat_idx, sample_weight=w)
        cat_pred = cat_model.predict_proba(cat_va)[:, 1]

        # ── LightGBM ──
        lgb_tr = tr[feature_cols].copy()
        lgb_va = va[feature_cols].copy()
        train_data = lgb.Dataset(lgb_tr, label=y_tr, weight=w)
        lgb_params = dict(
            objective="binary", metric="auc", boosting_type="gbdt",
            num_leaves=args.lgb_num_leaves, learning_rate=args.lgb_lr,
            subsample=args.lgb_subsample, colsample_bytree=args.lgb_colsample_bytree,
            max_depth=-1, verbosity=-1, seed=args.seed, num_threads=4,
        )
        lgb_model = lgb.train(lgb_params, train_data, num_boost_round=args.lgb_iterations)
        lgb_pred = lgb_model.predict(lgb_va)

        fold_oof = va[["user", "event", "label"]].copy()
        fold_oof["fold"] = fold
        fold_oof["catboost_score"] = cat_pred
        fold_oof["lightgbm_score"] = lgb_pred
        oof_rows.append(fold_oof)

        def _m(col):
            return mapk_from_frame(
                fold_oof.rename(columns={col: "score"}),
                label_col="label", score_col="score", k=200,
            )
        fs = {"fold": fold, "catboost": _m("catboost_score"), "lightgbm": _m("lightgbm_score")}
        fold_summary.append(fs)
        print(f"Fold {fold}:  CatBoost={fs['catboost']:.4f}  LightGBM={fs['lightgbm']:.4f}  "
              f"max={max(fs['catboost'], fs['lightgbm']):.4f}")

    oof = pd.concat(oof_rows, ignore_index=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    oof.to_csv(args.output, index=False)

    print("\nPer-fold MAP@200")
    print(pd.DataFrame(fold_summary).to_string(index=False))

    # Overall single-model
    for col in ["catboost_score", "lightgbm_score"]:
        m = mapk_from_frame(oof.rename(columns={col: "score"}),
                            label_col="label", score_col="score", k=200)
        a = roc_auc_score(oof["label"], oof[col])
        print(f"  {col}: ROC-AUC={a:.4f}, MAP@200={m:.4f}")

    # Blend grid search
    step = args.blend_step
    weights = np.round(np.arange(0.0, 1.0 + step / 2, step), 10)
    blend_results = []
    cat_s = oof["catboost_score"].to_numpy()
    lgb_s = oof["lightgbm_score"].to_numpy()

    for w_cat in weights:
        w_lgb = np.round(1.0 - w_cat, 10)
        blended = w_cat * cat_s + w_lgb * lgb_s
        m = mapk_from_frame(oof[["user", "event", "label"]].assign(score=blended),
                            label_col="label", score_col="score", k=200)
        blend_results.append({"w_catboost": w_cat, "w_lightgbm": w_lgb,
                              "roc_auc": roc_auc_score(oof["label"], blended),
                              "map@200": m})

    blend_df = pd.DataFrame(blend_results).sort_values("map@200", ascending=False).reset_index(drop=True)
    print("\nTop 10 blend candidates")
    print(blend_df.head(10).to_string(index=False))

    best = blend_df.iloc[0]
    print(f"\nBest blend: w_catboost={best['w_catboost']}, w_lightgbm={best['w_lightgbm']}")
    print(f"  MAP@200={best['map@200']:.4f}, ROC-AUC={best['roc_auc']:.4f}")

    print(f"\nSaved: {args.output}")


if __name__ == "__main__":
    main()
