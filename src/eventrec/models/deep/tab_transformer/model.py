from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset


CAT_COLS = [
    "gender",
    "locale",
    "locale_language",
    "user_country",
    "city",
    "state",
    "country",
]


@dataclass
class TransformerEncodedFrame:
    cat: np.ndarray
    num: np.ndarray
    y: np.ndarray | None
    user_ids: np.ndarray | None = None
    weights: np.ndarray | None = None


class TransformerFeatureEncoder:
    def __init__(self, numeric_cols: Iterable[str], categorical_cols: Iterable[str] = CAT_COLS):
        self.numeric_cols = list(numeric_cols)
        self.categorical_cols = list(categorical_cols)
        self.cat_maps: dict[str, dict[object, int]] = {}
        self.num_means: pd.Series | None = None
        self.num_stds: pd.Series | None = None

    def fit(self, frame: pd.DataFrame) -> "TransformerFeatureEncoder":
        for col in self.categorical_cols:
            values = frame[col].fillna("__missing__").astype(str)
            uniques = pd.Index(values.unique())
            self.cat_maps[col] = {value: idx + 1 for idx, value in enumerate(uniques)}

        numeric = frame[self.numeric_cols].astype(float)
        self.num_means = numeric.mean()
        self.num_stds = numeric.std().replace(0, 1.0).fillna(1.0)
        return self

    def transform(self, frame: pd.DataFrame, label_col: str | None = "label") -> TransformerEncodedFrame:
        cat_arrays = []
        for col in self.categorical_cols:
            mapper = self.cat_maps[col]
            values = frame[col].fillna("__missing__").astype(str).map(lambda x: mapper.get(x, 0))
            cat_arrays.append(values.to_numpy(dtype=np.int64))

        numeric = frame[self.numeric_cols].astype(float)
        numeric = ((numeric - self.num_means) / self.num_stds).fillna(0.0)

        y = None
        if label_col is not None and label_col in frame.columns:
            y = frame[label_col].astype(np.float32).to_numpy()

        return TransformerEncodedFrame(
            cat=np.stack(cat_arrays, axis=1),
            num=numeric.to_numpy(dtype=np.float32),
            y=y,
            user_ids=frame["user"].to_numpy(dtype=np.int64),
        )

    def embedding_cardinalities(self) -> list[int]:
        return [len(self.cat_maps[col]) + 1 for col in self.categorical_cols]


class TransformerDataset(Dataset):
    def __init__(self, encoded: TransformerEncodedFrame):
        self.encoded = encoded

    def __len__(self) -> int:
        return len(self.encoded.cat)

    def __getitem__(self, idx: int):
        item = {
            "cat": torch.tensor(self.encoded.cat[idx], dtype=torch.long),
            "num": torch.tensor(self.encoded.num[idx], dtype=torch.float32),
            "user": torch.tensor(self.encoded.user_ids[idx], dtype=torch.long) if self.encoded.user_ids is not None else torch.tensor(-1, dtype=torch.long),
            "w": torch.tensor(
                self.encoded.weights[idx] if self.encoded.weights is not None else 1.0,
                dtype=torch.float32,
            ),
        }
        if self.encoded.y is not None:
            item["y"] = torch.tensor(self.encoded.y[idx], dtype=torch.float32)
        return item


class NumericalTokenizer(nn.Module):
    def __init__(self, num_features: int, d_model: int):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(num_features, d_model) * 0.02)
        self.bias = nn.Parameter(torch.zeros(num_features, d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.unsqueeze(-1) * self.weight.unsqueeze(0) + self.bias.unsqueeze(0)


class FTTransformerModel(nn.Module):
    def __init__(
        self,
        cat_cardinalities: list[int],
        num_features: int,
        d_model: int = 64,
        nhead: int = 8,
        num_layers: int = 3,
        dim_feedforward: int = 256,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.cat_embeddings = nn.ModuleList([nn.Embedding(card, d_model) for card in cat_cardinalities])
        self.num_tokenizer = NumericalTokenizer(num_features, d_model)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        n_cols = 1 + len(cat_cardinalities) + num_features
        self.col_embedding = nn.Parameter(torch.randn(1, n_cols, d_model) * 0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, cat_x: torch.Tensor, num_x: torch.Tensor) -> torch.Tensor:
        batch_size = cat_x.size(0)
        cat_tokens = [emb(cat_x[:, i]).unsqueeze(1) for i, emb in enumerate(self.cat_embeddings)]
        cat_tokens = torch.cat(cat_tokens, dim=1) if cat_tokens else None
        num_tokens = self.num_tokenizer(num_x)
        cls = self.cls_token.expand(batch_size, -1, -1)

        token_list = [cls]
        if cat_tokens is not None:
            token_list.append(cat_tokens)
        token_list.append(num_tokens)
        x = torch.cat(token_list, dim=1)
        x = x + self.col_embedding[:, : x.size(1), :]
        x = self.encoder(x)
        return self.head(x[:, 0]).squeeze(1)


def pairwise_ranking_loss(
    scores: torch.Tensor,
    labels: torch.Tensor,
    user_ids: torch.Tensor,
    margin: float = 0.0,
) -> torch.Tensor:
    """BPR-style pairwise ranking loss per user.

    For each user, positive items should score higher than negative items.
    Loss = -log(sigmoid(score_pos - score_neg)) summed over all valid pairs.
    Returns a zero tensor on the same device as scores when no valid pairs exist.
    """
    total_loss = torch.tensor(0.0, device=scores.device)
    count = 0
    unique_users = torch.unique(user_ids)

    for uid in unique_users:
        mask = user_ids == uid
        user_scores = scores[mask]
        user_labels = labels[mask]

        pos_scores = user_scores[user_labels == 1]
        neg_scores = user_scores[user_labels == 0]

        if len(pos_scores) == 0 or len(neg_scores) == 0:
            continue

        diff = pos_scores.unsqueeze(1) - neg_scores.unsqueeze(0)
        loss = -torch.log(torch.sigmoid(diff - margin) + 1e-10)
        total_loss = total_loss + loss.mean()
        count += 1

    return total_loss / max(count, 1)
