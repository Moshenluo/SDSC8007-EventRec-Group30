from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset


USER_CAT_COLS = ["gender", "locale", "locale_language", "user_country"]
EVENT_CAT_COLS = ["city", "state", "country"]

USER_NUM_COLS = [
    "user_age_at_interaction",
    "account_age_years",
    "timezone",
    "friend_count",
    "friend_count_log",
    "has_birthyear",
    "has_timezone",
]

EVENT_NUM_COLS = [
    "yes_count",
    "maybe_count",
    "invited_count",
    "no_count",
    "attendee_total",
    "attendee_total_log",
    "positive_ratio",
    "attendee_yes_no_diff",
    "attendee_yes_no_ratio",
    "event_lead_hours",
    "event_weekday",
    "event_hour",
    "is_weekend_event",
    "event_topic_sum",
    "event_topic_sum_log",
    "event_topic_nonzero",
    "has_event_geo",
    "country_match",
]

CROSS_NUM_COLS = [
    "invited",
    "same_user_as_organizer",
    "friend_yes_overlap",
    "friend_maybe_overlap",
    "friend_invited_overlap",
    "friend_no_overlap",
    "friend_yes_rate",
    "friend_maybe_rate",
    "friend_invited_rate",
    "friend_no_rate",
    "has_friend_overlap_signal",
]


@dataclass
class TwoTowerEncodedFrame:
    user_cat: np.ndarray
    event_cat: np.ndarray
    user_num: np.ndarray
    event_num: np.ndarray
    cross_num: np.ndarray
    y: np.ndarray | None
    weights: np.ndarray | None = None


class TwoTowerEncoder:
    def __init__(self):
        self.user_maps: dict[str, dict[object, int]] = {}
        self.event_maps: dict[str, dict[object, int]] = {}
        self.user_means: pd.Series | None = None
        self.user_stds: pd.Series | None = None
        self.event_means: pd.Series | None = None
        self.event_stds: pd.Series | None = None
        self.cross_means: pd.Series | None = None
        self.cross_stds: pd.Series | None = None

    def _fit_cat_maps(self, frame: pd.DataFrame, cols: list[str]) -> dict[str, dict[object, int]]:
        maps = {}
        for col in cols:
            values = frame[col].fillna("__missing__").astype(str)
            uniques = pd.Index(values.unique())
            maps[col] = {value: idx + 1 for idx, value in enumerate(uniques)}
        return maps

    def fit(self, frame: pd.DataFrame) -> "TwoTowerEncoder":
        self.user_maps = self._fit_cat_maps(frame, USER_CAT_COLS)
        self.event_maps = self._fit_cat_maps(frame, EVENT_CAT_COLS)

        user_num = frame[USER_NUM_COLS].astype(float)
        event_num = frame[EVENT_NUM_COLS].astype(float)
        cross_num = frame[CROSS_NUM_COLS].astype(float)

        self.user_means = user_num.mean()
        self.user_stds = user_num.std().replace(0, 1.0).fillna(1.0)
        self.event_means = event_num.mean()
        self.event_stds = event_num.std().replace(0, 1.0).fillna(1.0)
        self.cross_means = cross_num.mean()
        self.cross_stds = cross_num.std().replace(0, 1.0).fillna(1.0)
        return self

    def _transform_cat(self, frame: pd.DataFrame, cols: list[str], maps: dict[str, dict[object, int]]) -> np.ndarray:
        arrays = []
        for col in cols:
            mapper = maps[col]
            values = frame[col].fillna("__missing__").astype(str).map(lambda x: mapper.get(x, 0))
            arrays.append(values.to_numpy(dtype=np.int64))
        return np.stack(arrays, axis=1)

    def _transform_num(self, frame: pd.DataFrame, cols: list[str], means: pd.Series, stds: pd.Series) -> np.ndarray:
        numeric = frame[cols].astype(float)
        numeric = ((numeric - means) / stds).fillna(0.0)
        return numeric.to_numpy(dtype=np.float32)

    def transform(self, frame: pd.DataFrame, label_col: str | None = "label") -> TwoTowerEncodedFrame:
        y = None
        if label_col is not None and label_col in frame.columns:
            y = frame[label_col].astype(np.float32).to_numpy()

        return TwoTowerEncodedFrame(
            user_cat=self._transform_cat(frame, USER_CAT_COLS, self.user_maps),
            event_cat=self._transform_cat(frame, EVENT_CAT_COLS, self.event_maps),
            user_num=self._transform_num(frame, USER_NUM_COLS, self.user_means, self.user_stds),
            event_num=self._transform_num(frame, EVENT_NUM_COLS, self.event_means, self.event_stds),
            cross_num=self._transform_num(frame, CROSS_NUM_COLS, self.cross_means, self.cross_stds),
            y=y,
        )

    def user_cardinalities(self) -> list[int]:
        return [len(self.user_maps[col]) + 1 for col in USER_CAT_COLS]

    def event_cardinalities(self) -> list[int]:
        return [len(self.event_maps[col]) + 1 for col in EVENT_CAT_COLS]


class TwoTowerDataset(Dataset):
    def __init__(self, encoded: TwoTowerEncodedFrame):
        self.encoded = encoded

    def __len__(self) -> int:
        return len(self.encoded.user_cat)

    def __getitem__(self, idx: int):
        item = {
            "user_cat": torch.tensor(self.encoded.user_cat[idx], dtype=torch.long),
            "event_cat": torch.tensor(self.encoded.event_cat[idx], dtype=torch.long),
            "user_num": torch.tensor(self.encoded.user_num[idx], dtype=torch.float32),
            "event_num": torch.tensor(self.encoded.event_num[idx], dtype=torch.float32),
            "cross_num": torch.tensor(self.encoded.cross_num[idx], dtype=torch.float32),
            "w": torch.tensor(
                self.encoded.weights[idx] if self.encoded.weights is not None else 1.0,
                dtype=torch.float32,
            ),
        }
        if self.encoded.y is not None:
            item["y"] = torch.tensor(self.encoded.y[idx], dtype=torch.float32)
        return item


def _emb_dim(cardinality: int) -> int:
    return int(min(32, max(4, round(cardinality ** 0.25 * 4))))


class TwoTowerRerankModel(nn.Module):
    def __init__(
        self,
        user_cards: list[int],
        event_cards: list[int],
        user_num_dim: int,
        event_num_dim: int,
        cross_num_dim: int,
        tower_dim: int = 64,
    ):
        super().__init__()
        self.user_embeddings = nn.ModuleList([nn.Embedding(card, _emb_dim(card)) for card in user_cards])
        self.event_embeddings = nn.ModuleList([nn.Embedding(card, _emb_dim(card)) for card in event_cards])

        user_input = sum(_emb_dim(card) for card in user_cards) + user_num_dim
        event_input = sum(_emb_dim(card) for card in event_cards) + event_num_dim

        self.user_tower = nn.Sequential(
            nn.Linear(user_input, 128),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Dropout(0.2),
            nn.Linear(128, tower_dim),
        )
        self.event_tower = nn.Sequential(
            nn.Linear(event_input, 128),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Dropout(0.2),
            nn.Linear(128, tower_dim),
        )

        rerank_input = tower_dim * 3 + cross_num_dim + 2
        self.reranker = nn.Sequential(
            nn.Linear(rerank_input, 128),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Dropout(0.25),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1),
        )

    def encode_user(self, user_cat: torch.Tensor, user_num: torch.Tensor) -> torch.Tensor:
        user_embs = [emb(user_cat[:, i]) for i, emb in enumerate(self.user_embeddings)]
        return self.user_tower(torch.cat(user_embs + [user_num], dim=1))

    def encode_event(self, event_cat: torch.Tensor, event_num: torch.Tensor) -> torch.Tensor:
        event_embs = [emb(event_cat[:, i]) for i, emb in enumerate(self.event_embeddings)]
        return self.event_tower(torch.cat(event_embs + [event_num], dim=1))

    def forward(
        self,
        user_cat: torch.Tensor,
        event_cat: torch.Tensor,
        user_num: torch.Tensor,
        event_num: torch.Tensor,
        cross_num: torch.Tensor,
    ) -> torch.Tensor:
        user_vec = self.encode_user(user_cat, user_num)
        event_vec = self.encode_event(event_cat, event_num)

        dot_score = (user_vec * event_vec).sum(dim=1, keepdim=True)
        cosine_score = nn.functional.cosine_similarity(user_vec, event_vec, dim=1).unsqueeze(1)
        rerank_features = torch.cat(
            [
                user_vec * event_vec,
                torch.abs(user_vec - event_vec),
                0.5 * (user_vec + event_vec),
                cross_num,
                dot_score,
                cosine_score,
            ],
            dim=1,
        )
        return self.reranker(rerank_features).squeeze(1)
