from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd

from .config import DATA_DIR


def _count_tokens(value: object) -> int:
    if pd.isna(value):
        return 0
    text = str(value).strip()
    return 0 if not text else len(text.split())


def _parse_id_set(value: object) -> set[int]:
    if pd.isna(value):
        return set()
    text = str(value).strip()
    if not text:
        return set()
    return {int(token) for token in text.split() if token}


def load_interactions(kind: str = "train", data_dir: Path = DATA_DIR) -> pd.DataFrame:
    path = data_dir / f"{kind}.csv"
    df = pd.read_csv(path)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    if "interested" in df.columns:
        df["label"] = df["interested"].astype(int)
        df["interaction_type"] = "neutral"
        df.loc[df["interested"] == 1, "interaction_type"] = "positive"
        df.loc[df["not_interested"] == 1, "interaction_type"] = "negative"
    return df


def load_users(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    users = pd.read_csv(data_dir / "users.csv")
    users["joinedAt"] = pd.to_datetime(users["joinedAt"], utc=True, errors="coerce")
    users["birthyear"] = pd.to_numeric(users["birthyear"], errors="coerce")
    users["timezone"] = pd.to_numeric(users["timezone"], errors="coerce")
    return users


def load_attendees(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    attendees = pd.read_csv(data_dir / "event_attendees.csv.gz", compression="gzip")
    for col in ["yes", "maybe", "invited", "no"]:
        attendees[f"{col}_count"] = attendees[col].map(_count_tokens)

    keep_cols = ["event", "yes_count", "maybe_count", "invited_count", "no_count"]
    attendees = attendees[keep_cols].copy()
    attendees["attendee_total"] = attendees[
        ["yes_count", "maybe_count", "invited_count", "no_count"]
    ].sum(axis=1)
    attendees["positive_ratio"] = attendees["yes_count"] / attendees["attendee_total"].replace(0, pd.NA)
    return attendees


def load_friend_counts(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    friends = pd.read_csv(data_dir / "user_friends.csv.gz", compression="gzip")
    friends["friend_count"] = friends["friends"].map(_count_tokens)
    return friends[["user", "friend_count"]]


def load_friend_overlap_features(
    interactions: pd.DataFrame,
    data_dir: Path = DATA_DIR,
) -> pd.DataFrame:
    """Build user-event friend overlap features from friend lists and attendee lists."""
    relevant_users = set(interactions["user"].unique())
    relevant_events = set(interactions["event"].unique())

    friends = pd.read_csv(data_dir / "user_friends.csv.gz", compression="gzip")
    friends = friends[friends["user"].isin(relevant_users)].copy()
    friends["friend_set"] = friends["friends"].map(_parse_id_set)
    friend_map = dict(zip(friends["user"], friends["friend_set"]))

    attendees = pd.read_csv(data_dir / "event_attendees.csv.gz", compression="gzip")
    attendees = attendees[attendees["event"].isin(relevant_events)].copy()
    for col in ["yes", "maybe", "invited", "no"]:
        attendees[f"{col}_set"] = attendees[col].map(_parse_id_set)

    attendee_map = attendees.set_index("event")[[f"{col}_set" for col in ["yes", "maybe", "invited", "no"]]].to_dict("index")

    records = []
    unique_pairs = interactions[["user", "event"]].drop_duplicates()
    for row in unique_pairs.itertuples(index=False):
        friend_set = friend_map.get(row.user, set())
        event_sets = attendee_map.get(row.event, {})
        yes_overlap = len(friend_set & event_sets.get("yes_set", set()))
        maybe_overlap = len(friend_set & event_sets.get("maybe_set", set()))
        invited_overlap = len(friend_set & event_sets.get("invited_set", set()))
        no_overlap = len(friend_set & event_sets.get("no_set", set()))
        denom = len(friend_set) if friend_set else 1
        records.append(
            {
                "user": row.user,
                "event": row.event,
                "friend_yes_overlap": yes_overlap,
                "friend_maybe_overlap": maybe_overlap,
                "friend_invited_overlap": invited_overlap,
                "friend_no_overlap": no_overlap,
                "friend_yes_rate": yes_overlap / denom,
                "friend_maybe_rate": maybe_overlap / denom,
                "friend_invited_rate": invited_overlap / denom,
                "friend_no_rate": no_overlap / denom,
                "has_friend_overlap_signal": float(yes_overlap + maybe_overlap + invited_overlap + no_overlap > 0),
            }
        )

    return pd.DataFrame.from_records(records)


def load_events_subset(event_ids: Iterable[int], data_dir: Path = DATA_DIR) -> pd.DataFrame:
    event_ids = set(int(e) for e in event_ids)
    chunks = []

    for chunk in pd.read_csv(data_dir / "events.csv.gz", compression="gzip", chunksize=200_000):
        filtered = chunk[chunk["event_id"].isin(event_ids)]
        if not filtered.empty:
            chunks.append(filtered)

    if not chunks:
        raise ValueError("No matching events were found in events.csv.gz")

    events = pd.concat(chunks, ignore_index=True)
    events["start_time"] = pd.to_datetime(events["start_time"], utc=True, errors="coerce")
    return events


def _sample_negative_interactions(
    train: pd.DataFrame,
    all_event_ids: set[int],
    n_per_user: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Generate negative sample interaction rows for each user."""
    # Fast path: sample from ALL events, then filter known
    # Collision chance is tiny (3.09M candidates, ~10 known per user)
    all_ids = np.array(list(all_event_ids), dtype=np.int64)
    user_known = train.groupby("user")["event"].apply(set)
    rows = []

    for user, known in user_known.items():
        n = min(n_per_user, len(all_ids))
        sampled = set()
        attempts = 0
        while len(sampled) < n and attempts < 5:
            needed = n - len(sampled)
            batch = rng.choice(all_ids, size=needed * 2, replace=False)
            for eid in batch:
                eid_int = int(eid)
                if eid_int not in known and eid_int not in sampled:
                    sampled.add(eid_int)
                if len(sampled) >= n:
                    break
            attempts += 1

        if not sampled:
            continue

        ref_time = train[train["user"] == user]["timestamp"].median()
        for eid in sampled:
            rows.append({
                "user": user, "event": int(eid), "invited": 0,
                "timestamp": ref_time, "interested": 0, "not_interested": 0,
            })

    neg_df = pd.DataFrame(rows)
    if len(neg_df) > 0:
        neg_df["label"] = 0
        neg_df["interaction_type"] = "neutral"
    return neg_df


def _load_all_event_ids(data_dir: Path = DATA_DIR) -> set[int]:
    """Load ONLY event_id column from all 3.1M events (memory efficient)."""
    id_chunks = []
    for chunk in pd.read_csv(data_dir / "events.csv.gz", compression="gzip", chunksize=500_000, usecols=["event_id"]):
        id_chunks.append(chunk)
    all_ids = pd.concat(id_chunks, ignore_index=True)["event_id"].unique()
    return set(int(x) for x in all_ids)


def load_training_bundle(
    data_dir: Path = DATA_DIR,
    event_ids: Optional[Iterable[int]] = None,
    n_neg_samples: int = 0,
) -> dict[str, pd.DataFrame]:
    train = load_interactions("train", data_dir=data_dir)
    users = load_users(data_dir=data_dir)
    attendees = load_attendees(data_dir=data_dir)
    friends = load_friend_counts(data_dir=data_dir)
    # Compute friend_overlap on ORIGINAL train (fast) — sampled pairs get 0 overlap
    friend_overlap = load_friend_overlap_features(train, data_dir=data_dir)

    # Negative sampling augmentation
    if n_neg_samples > 0:
        print(f"Generating {n_neg_samples} negative samples per user...")
        all_event_ids = _load_all_event_ids(data_dir)
        rng = np.random.default_rng(42)
        neg_df = _sample_negative_interactions(train, all_event_ids, n_neg_samples, rng)
        print(f"  Generated {len(neg_df)} additional rows")
        train = pd.concat([train, neg_df], ignore_index=True)

    events = load_events_subset(event_ids or train["event"].unique(), data_dir=data_dir)

    return {
        "train": train,
        "users": users,
        "attendees": attendees,
        "friends": friends,
        "friend_overlap": friend_overlap,
        "events": events,
    }


def load_train_test_bundle(data_dir: Path = DATA_DIR) -> dict[str, pd.DataFrame]:
    train = load_interactions("train", data_dir=data_dir)
    test = load_interactions("test", data_dir=data_dir)
    users = load_users(data_dir=data_dir)
    attendees = load_attendees(data_dir=data_dir)
    friends = load_friend_counts(data_dir=data_dir)
    train_friend_overlap = load_friend_overlap_features(train, data_dir=data_dir)
    test_friend_overlap = load_friend_overlap_features(test, data_dir=data_dir)
    event_ids = pd.unique(pd.concat([train["event"], test["event"]], ignore_index=True))
    events = load_events_subset(event_ids, data_dir=data_dir)

    return {
        "train": train,
        "test": test,
        "users": users,
        "attendees": attendees,
        "friends": friends,
        "friend_overlap": train_friend_overlap,
        "test_friend_overlap": test_friend_overlap,
        "events": events,
    }
