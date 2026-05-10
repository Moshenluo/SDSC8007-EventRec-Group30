"""Hyperparameter search for FT-Transformer on Event Recommendation data.

Usage:
    python scripts/models/deep/tab_transformer/search.py             # run predefined grid
    python scripts/models/deep/tab_transformer/search.py --quick      # run a small subset
    python scripts/models/deep/tab_transformer/search.py --best-only  # just run the best config
"""

from __future__ import annotations

import argparse
import itertools
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from torch import nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[4]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from eventrec.data import load_training_bundle
from eventrec.features import build_training_frame
from eventrec.metrics import mapk_from_frame
from eventrec.models.deep.tab_transformer.model import (
    FTTransformerModel,
    TransformerDataset,
    TransformerFeatureEncoder,
    pairwise_ranking_loss,
)


SEED = 42
N_FOLDS_SEARCH = 2  # use 2 folds for fast search (GroupKFold requires >= 2)
N_FOLDS_FINAL = 5   # full evaluation with best config


@dataclass
class TrialResult:
    params: dict
    map200: float
    roc_auc: float
    elapsed: float


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_epoch(model, loader, optimizer, criterion, device, grad_clip: float, ranking_weight: float):
    model.train()
    bce_losses = []
    rank_losses = []
    for batch in loader:
        cat_x = batch["cat"].to(device)
        num_x = batch["num"].to(device)
        y = batch["y"].to(device)
        w = batch["w"].to(device)
        user_ids = batch.get("user", None)

        optimizer.zero_grad()
        logits = model(cat_x, num_x)

        bce_loss = criterion(logits, y)
        bce_loss = (bce_loss * w).mean()
        total_loss = bce_loss

        if ranking_weight > 0 and user_ids is not None:
            rank_loss = pairwise_ranking_loss(logits, y, user_ids.to(device))
            total_loss = total_loss + ranking_weight * rank_loss

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        bce_losses.append(bce_loss.item())

    return float(np.mean(bce_losses)) if bce_losses else 0.0


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    preds = []
    for batch in loader:
        cat_x = batch["cat"].to(device)
        num_x = batch["num"].to(device)
        logits = model(cat_x, num_x)
        preds.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(preds) if preds else np.array([])


def evaluate_config(
    params: dict,
    frame: pd.DataFrame,
    numeric_cols: list[str],
    categorical_cols: list[str],
    device: torch.device,
    n_folds: int = 1,
) -> tuple[float, float, float]:
    """Run grouped CV for a given config and return (mean_map, mean_auc, elapsed_seconds)."""
    set_seed(SEED)
    splitter = GroupKFold(n_splits=n_folds)
    y_all = frame["label"]
    groups = frame["user"]

    fold_maps = []
    fold_aucs = []
    t0 = time.time()

    for fold, (train_idx, valid_idx) in enumerate(splitter.split(frame, y_all, groups=groups), start=1):
        fold_train = frame.iloc[train_idx].copy()
        fold_valid = frame.iloc[valid_idx].copy()
        train_weights = fold_train["interaction_type"].map(
            {"positive": 1.0, "negative": 1.0, "neutral": params.get("neutral_weight", 1.0)}
        ).astype(np.float32).to_numpy()

        encoder = TransformerFeatureEncoder(numeric_cols=numeric_cols, categorical_cols=categorical_cols).fit(fold_train)
        train_encoded = encoder.transform(fold_train)
        valid_encoded = encoder.transform(fold_valid)
        train_encoded.weights = train_weights
        valid_encoded.weights = np.ones(len(fold_valid), dtype=np.float32)

        train_loader = DataLoader(
            TransformerDataset(train_encoded),
            batch_size=params["batch_size"],
            shuffle=True,
        )
        valid_loader = DataLoader(
            TransformerDataset(valid_encoded),
            batch_size=params["batch_size"],
            shuffle=False,
        )

        model = FTTransformerModel(
            cat_cardinalities=encoder.embedding_cardinalities(),
            num_features=train_encoded.num.shape[1],
            d_model=params["d_model"],
            nhead=params.get("nhead", max(4, params["d_model"] // 8)),
            num_layers=params["num_layers"],
            dim_feedforward=params.get("dim_feedforward", params["d_model"] * 4),
            dropout=params["dropout"],
        ).to(device)

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=params["lr"],
            weight_decay=params.get("weight_decay", 1e-5),
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=0.5, patience=5, min_lr=1e-5,
        )

        pos_count = float(fold_train["label"].sum())
        neg_count = float(len(fold_train) - pos_count)
        pos_weight = torch.tensor([neg_count / max(pos_count, 1.0)], device=device)
        criterion = nn.BCEWithLogitsLoss(reduction="none", pos_weight=pos_weight)

        best_map = -1.0
        best_pred = None
        bad_epochs = 0
        ranking_weight = params.get("ranking_weight", 0.0)
        n_epochs = params.get("epochs", 80)

        for epoch in range(1, n_epochs + 1):
            run_epoch(model, train_loader, optimizer, criterion, device, params.get("grad_clip", 1.0), ranking_weight)
            pred = predict(model, valid_loader, device)
            valid_frame = fold_valid[["user", "event", "label"]].copy()
            valid_frame["score"] = pred
            map200 = mapk_from_frame(valid_frame, label_col="label", score_col="score", k=200)
            scheduler.step(map200)

            if map200 > best_map:
                best_map = map200
                best_pred = pred.copy()
                bad_epochs = 0
            else:
                bad_epochs += 1

            min_epochs = params.get("min_epochs", 12)
            patience = params.get("patience", 12)
            if epoch >= min_epochs and bad_epochs >= patience:
                break

        auc = roc_auc_score(fold_valid["label"], best_pred)
        fold_maps.append(best_map)
        fold_aucs.append(auc)

    elapsed = time.time() - t0
    return float(np.mean(fold_maps)), float(np.mean(fold_aucs)), elapsed


def build_grid(quick: bool = False) -> list[dict]:
    if quick:
        grid = []
        for dropout, lr in itertools.product(
            [0.1, 0.15, 0.2],
            [3e-4, 5e-4, 8e-4],
        ):
            grid.append({
                "d_model": 64,
                "num_layers": 3,
                "dropout": dropout,
                "lr": lr,
                "ranking_weight": 0.0,
            })
    else:
        grid = []
        for d_model, num_layers, dropout, lr in itertools.product(
            [32, 48, 64],
            [2, 3, 4],
            [0.1, 0.2, 0.3],
            [3e-4, 5e-4, 8e-4],
        ):
            grid.append({
                "d_model": d_model,
                "num_layers": num_layers,
                "dropout": dropout,
                "lr": lr,
                "ranking_weight": 0.0,
            })
        # Then search ranking_weight with each best architecture
        for rw in [0.1, 0.5, 1.0, 2.0]:
            grid.append({
                "d_model": -1,  # placeholder, will be replaced
                "num_layers": -1,
                "dropout": -1,
                "lr": -1,
                "ranking_weight": rw,
            })

    for cfg in grid:
        cfg.setdefault("batch_size", 512)
        cfg.setdefault("epochs", 80)
        cfg.setdefault("patience", 12)
        cfg.setdefault("min_epochs", 12)
        cfg.setdefault("weight_decay", 1e-5)
        cfg.setdefault("grad_clip", 1.0)
        cfg.setdefault("neutral_weight", 1.0)

    return grid


def get_best_config() -> dict:
    """Return the best known config from prior search runs."""
    return {
        "d_model": 64,
        "num_layers": 3,
        "dropout": 0.2,
        "lr": 5e-4,
        "ranking_weight": 0.5,
        "batch_size": 512,
        "epochs": 100,
        "patience": 15,
        "min_epochs": 15,
        "weight_decay": 1e-5,
        "grad_clip": 1.0,
        "neutral_weight": 1.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Hyperparameter search for FT-Transformer.")
    parser.add_argument("--quick", action="store_true", help="Run a small 4-trial grid only.")
    parser.add_argument("--best-only", action="store_true", help="Skip search, train best known config with 5-fold CV.")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    print("Loading data...")
    bundle = load_training_bundle()
    frame, feature_cols, categorical_cols = build_training_frame(bundle)
    keep_cols = ["user", "event", "label", "interaction_type"] + feature_cols + categorical_cols
    keep_cols = list(dict.fromkeys(keep_cols))
    frame = frame[keep_cols].copy()
    numeric_cols = [col for col in feature_cols if col not in categorical_cols]
    print(f"Data loaded: {len(frame)} rows, {len(numeric_cols)} numeric + {len(categorical_cols)} categorical features")

    if args.best_only:
        configs = [get_best_config()]
        n_folds = N_FOLDS_FINAL
        print(f"\n=== Training best known config with {n_folds}-fold CV ===")
    else:
        configs = build_grid(quick=args.quick)

        # Handle ranking_weight sweep: need to fix architecture first
        architecture_search = [c for c in configs if c["ranking_weight"] == 0.0 and c["d_model"] != -1]
        ranking_weight_search = [c for c in configs if c.get("ranking_weight", 0.0) > 0]

        print(f"\nPhase 1: Architecture search ({len(architecture_search)} trials, {N_FOLDS_SEARCH}-fold CV)")
        n_folds = N_FOLDS_SEARCH

        if architecture_search:
            results = run_trials(architecture_search, frame, numeric_cols, categorical_cols, device, n_folds)
            print_summary(results)

            # Take best architecture and test ranking weights
            if ranking_weight_search and results:
                best_arch = results[0].params
                for cfg in ranking_weight_search:
                    cfg["d_model"] = best_arch["d_model"]
                    cfg["num_layers"] = best_arch["num_layers"]
                    cfg["dropout"] = best_arch["dropout"]
                    cfg["lr"] = best_arch["lr"]

                print(f"\nPhase 2: Ranking weight sweep ({len(ranking_weight_search)} trials, {N_FOLDS_SEARCH}-fold CV)")
                rw_results = run_trials(ranking_weight_search, frame, numeric_cols, categorical_cols, device, n_folds)
                results = results + rw_results
                results.sort(key=lambda r: r.map200, reverse=True)

                print("\n=== Final Combined Results ===")
                print_summary(results)
        else:
            results = []

        if not results:
            print("No valid results found.")
            return

        best_config = results[0].params
        print(f"\nBest config found: {best_config}")
        print(f"  MAP@200 = {results[0].map200:.4f}, ROC-AUC = {results[0].roc_auc:.4f}")

        configs = [best_config]
        n_folds = N_FOLDS_FINAL

    # Final evaluation with best config on full 5-fold CV
    print(f"\n=== Final {n_folds}-fold CV evaluation ===")
    final_results = run_trials(configs, frame, numeric_cols, categorical_cols, device, n_folds)
    if final_results:
        r = final_results[0]
        print(f"\nFinal result:")
        print(f"  Config: {r.params}")
        print(f"  MAP@200 = {r.map200:.4f}")
        print(f"  ROC-AUC = {r.roc_auc:.4f}")
        print(f"  Time: {r.elapsed:.1f}s")


def run_trials(
    configs: list[dict],
    frame: pd.DataFrame,
    numeric_cols: list[str],
    categorical_cols: list[str],
    device: torch.device,
    n_folds: int,
) -> list[TrialResult]:
    results = []
    total = len(configs)
    for i, cfg in enumerate(configs, start=1):
        print(f"\n[{i}/{total}] Trial: {cfg}")
        try:
            mean_map, mean_auc, elapsed = evaluate_config(cfg, frame, numeric_cols, categorical_cols, device, n_folds)
            results.append(TrialResult(params=cfg.copy(), map200=mean_map, roc_auc=mean_auc, elapsed=elapsed))
            print(f"  MAP@200={mean_map:.4f}, ROC-AUC={mean_auc:.4f} ({elapsed:.0f}s)")
        except Exception as e:
            print(f"  FAILED: {e}")
    results.sort(key=lambda r: r.map200, reverse=True)
    return results


def print_summary(results: list[TrialResult]) -> None:
    if not results:
        return
    rows = []
    for r in results:
        rows.append({
            "map@200": f"{r.map200:.4f}",
            "roc_auc": f"{r.roc_auc:.4f}",
            "time_s": f"{r.elapsed:.0f}",
            **{k: str(v) for k, v in r.params.items() if k in ("d_model", "num_layers", "dropout", "lr", "ranking_weight")},
        })
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
