from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset


EMBED_COLS = [
    "gender",
    "locale",
    "locale_language",
    "user_country",
    "city",
    "state",
    "country",
]


@dataclass
class EncodedFrame:
    cat: np.ndarray
    num: np.ndarray
    y: np.ndarray | None
    users: np.ndarray
    events: np.ndarray
    weights: np.ndarray | None = None


class FeatureEncoder:
    def __init__(self, numeric_cols: Iterable[str], categorical_cols: Iterable[str] = EMBED_COLS):
        self.numeric_cols = list(numeric_cols)
        self.categorical_cols = list(categorical_cols)
        self.cat_maps: dict[str, dict[object, int]] = {}
        self.num_means: pd.Series | None = None
        self.num_stds: pd.Series | None = None

    def fit(self, frame: pd.DataFrame) -> "FeatureEncoder":
        for col in self.categorical_cols:
            values = frame[col].fillna("__missing__").astype(str)
            uniques = pd.Index(values.unique())
            self.cat_maps[col] = {value: idx + 1 for idx, value in enumerate(uniques)}

        numeric = frame[self.numeric_cols].astype(float)
        self.num_means = numeric.mean()
        self.num_stds = numeric.std().replace(0, 1.0).fillna(1.0)
        return self

    def transform(self, frame: pd.DataFrame, label_col: str | None = "label") -> EncodedFrame:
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

        return EncodedFrame(
            cat=np.stack(cat_arrays, axis=1),
            num=numeric.to_numpy(dtype=np.float32),
            y=y,
            users=frame["user"].to_numpy(dtype=np.int64),
            events=frame["event"].to_numpy(dtype=np.int64),
        )

    def embedding_cardinalities(self) -> list[int]:
        return [len(self.cat_maps[col]) + 1 for col in self.categorical_cols]


class EventRecDataset(Dataset):
    def __init__(self, encoded: EncodedFrame):
        self.encoded = encoded

    def __len__(self) -> int:
        return len(self.encoded.cat)

    def __getitem__(self, idx: int):
        item = {
            "cat": torch.tensor(self.encoded.cat[idx], dtype=torch.long),
            "num": torch.tensor(self.encoded.num[idx], dtype=torch.float32),
        }
        if self.encoded.y is not None:
            item["y"] = torch.tensor(self.encoded.y[idx], dtype=torch.float32)
        if self.encoded.weights is not None:
            item["w"] = torch.tensor(self.encoded.weights[idx], dtype=torch.float32)
        else:
            item["w"] = torch.tensor(1.0, dtype=torch.float32)
        return item


class EmbeddingMLP(nn.Module):
    def __init__(self, cat_cardinalities: list[int], num_features: int, hidden_dims: tuple[int, ...] = (256, 128, 64)):
        super().__init__()
        self.embeddings = nn.ModuleList()
        emb_dims = []
        for card in cat_cardinalities:
            dim = min(32, max(4, (card // 2) ** 0.5.__int__() if card > 2 else 4))
            # Simple size heuristic that keeps embeddings compact for this dataset.
            dim = int(min(32, max(4, round(card ** 0.25 * 4))))
            self.embeddings.append(nn.Embedding(card, dim))
            emb_dims.append(dim)

        input_dim = sum(emb_dims) + num_features
        layers = []
        prev = input_dim
        for hidden in hidden_dims:
            layers.extend(
                [
                    nn.Linear(prev, hidden),
                    nn.ReLU(),
                    nn.BatchNorm1d(hidden),
                    nn.Dropout(0.2),
                ]
            )
            prev = hidden
        layers.append(nn.Linear(prev, 1))
        self.mlp = nn.Sequential(*layers)

    def forward(self, cat_x: torch.Tensor, num_x: torch.Tensor) -> torch.Tensor:
        embs = [emb(cat_x[:, i]) for i, emb in enumerate(self.embeddings)]
        x = torch.cat(embs + [num_x], dim=1)
        return self.mlp(x).squeeze(1)
