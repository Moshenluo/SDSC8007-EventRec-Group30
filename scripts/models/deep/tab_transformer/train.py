from __future__ import annotations

import argparse
import sys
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a lightweight FT-Transformer style event recommender.")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=8e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--neutral-weight", type=float, default=1.0)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--min-epochs", type=int, default=15)
    parser.add_argument("--lr-patience", type=int, default=5)
    parser.add_argument("--lr-factor", type=float, default=0.5)
    parser.add_argument("--min-lr", type=float, default=1e-5)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--ranking-weight",
        type=float,
        default=0.0,
        help="Weight for pairwise ranking loss (0 = pure BCE, 0.5 = balanced hybrid).",
    )
    parser.add_argument(
        "--n-neg-samples",
        type=int,
        default=0,
        help="Number of random negative samples per user (augments training data).",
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
    return parser.parse_args()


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

        optimizer.zero_grad()
        logits = model(cat_x, num_x)

        # Pointwise BCE loss
        bce_loss = criterion(logits, y)
        bce_loss = (bce_loss * w).mean()
        total_loss = bce_loss

        # Pairwise ranking loss
        if ranking_weight > 0 and "user" in batch:
            user_ids = batch["user"].to(device)
            rank_loss = pairwise_ranking_loss(logits, y, user_ids)
            total_loss = total_loss + ranking_weight * rank_loss
            rank_losses.append(rank_loss.item())

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        bce_losses.append(bce_loss.item())

    metrics = {"bce": float(np.mean(bce_losses)) if bce_losses else 0.0}
    if rank_losses:
        metrics["rank"] = float(np.mean(rank_losses))
    return metrics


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


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    bundle = load_training_bundle(n_neg_samples=args.n_neg_samples)
    frame, feature_cols, categorical_cols = build_training_frame(
        bundle,
        include_topic_pca=args.use_topic_pca,
        include_raw_topics=args.use_raw_topics,
        include_location_features=args.use_location_features,
        include_user_context_features=args.use_user_context_features,
    )
    keep_cols = ["user", "event", "label", "interaction_type"] + feature_cols + categorical_cols
    keep_cols = list(dict.fromkeys(keep_cols))
    frame = frame[keep_cols].copy()

    numeric_cols = [col for col in feature_cols if col not in categorical_cols]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    splitter = GroupKFold(n_splits=args.folds)
    fold_rows = []

    for fold, (train_idx, valid_idx) in enumerate(
        splitter.split(frame, frame["label"], groups=frame["user"]),
        start=1,
    ):
        fold_train = frame.iloc[train_idx].copy()
        fold_valid = frame.iloc[valid_idx].copy()
        train_weights = fold_train["interaction_type"].map(
            {"positive": 1.0, "negative": 1.0, "neutral": args.neutral_weight}
        ).astype(np.float32).to_numpy()

        encoder = TransformerFeatureEncoder(numeric_cols=numeric_cols, categorical_cols=categorical_cols).fit(fold_train)
        train_encoded = encoder.transform(fold_train)
        valid_encoded = encoder.transform(fold_valid)
        train_encoded.weights = train_weights
        valid_encoded.weights = np.ones(len(fold_valid), dtype=np.float32)

        train_loader = DataLoader(TransformerDataset(train_encoded), batch_size=args.batch_size, shuffle=True)
        valid_loader = DataLoader(TransformerDataset(valid_encoded), batch_size=args.batch_size, shuffle=False)

        model = FTTransformerModel(
            cat_cardinalities=encoder.embedding_cardinalities(),
            num_features=train_encoded.num.shape[1],
        ).to(device)

        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=args.lr_factor,
            patience=args.lr_patience,
            min_lr=args.min_lr,
        )
        pos_count = float(fold_train["label"].sum())
        neg_count = float(len(fold_train) - pos_count)
        pos_weight = torch.tensor([neg_count / max(pos_count, 1.0)], device=device)
        criterion = nn.BCEWithLogitsLoss(reduction="none", pos_weight=pos_weight)

        best_pred = None
        best_map = -1.0
        bad_epochs = 0
        for epoch in range(1, args.epochs + 1):
            loss_metrics = run_epoch(model, train_loader, optimizer, criterion, device, args.grad_clip, args.ranking_weight)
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

            if epoch >= args.min_epochs and bad_epochs >= args.patience:
                break

        auc = roc_auc_score(fold_valid["label"], best_pred)
        fold_rows.append({"fold": fold, "roc_auc": auc, "map@200": best_map})
        print(f"Fold {fold}: ROC-AUC={auc:.4f}, MAP@200={best_map:.4f}")

    results = pd.DataFrame(fold_rows)
    print("\nMean scores")
    print(results[["roc_auc", "map@200"]].mean().to_string())


if __name__ == "__main__":
    main()
