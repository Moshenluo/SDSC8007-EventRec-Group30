from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import DATA_DIR


USER_COLS = ["user_id", "locale", "birthyear", "gender", "joinedAt", "location", "timezone"]
EVENT_META_COLS = ["event_id", "user_id", "start_time", "city", "state", "country", "lat", "lng"]
ATTENDEE_COLS = ["event", "yes_count", "maybe_count", "invited_count", "no_count", "attendee_total", "positive_ratio"]
FRIEND_COLS = ["user", "friend_count"]

TOPIC_N_COMPONENTS = 16
TOPIC_COLS = [f"topic_pca_{i}" for i in range(TOPIC_N_COMPONENTS)]


def _safe_year_diff(later: pd.Series, earlier: pd.Series) -> pd.Series:
    delta = (later - earlier).dt.total_seconds() / (365.25 * 24 * 3600)
    return delta.replace([np.inf, -np.inf], np.nan)


# ── Topic PCA (fitted once on ALL 3.1M events) ──────────────────────

_TOPIC_PCA_CACHE: tuple | None = None


def _load_all_events() -> pd.DataFrame:
    """Load ALL 3.1M events from disk for PCA fitting."""
    chunks = []
    for chunk in pd.read_csv(DATA_DIR / "events.csv.gz", compression="gzip", chunksize=500_000):
        chunks.append(chunk)
    return pd.concat(chunks, ignore_index=True)


def _get_topic_pca(n_components: int = TOPIC_N_COMPONENTS) -> tuple:
    """Fit PCA on all events' c_ columns.

    Returns (pca_model, pca_features_df) where pca_features_df has event_id
    as index and topic_pca_0..topic_pca_{n-1} as columns.
    """
    global _TOPIC_PCA_CACHE
    if _TOPIC_PCA_CACHE is not None:
        return _TOPIC_PCA_CACHE

    print("Loading all 3.1M events for topic PCA fitting...")
    events_all = _load_all_events()
    category_cols = [c for c in events_all.columns if c.startswith("c_")]
    print(f"Fitting PCA on {len(events_all)} events, {len(category_cols)} topic columns...")

    topic_data = events_all[category_cols].fillna(0).astype(np.float32).to_numpy()

    from sklearn.decomposition import PCA
    pca = PCA(n_components=n_components, svd_solver="randomized", random_state=42)
    pca_features = pca.fit_transform(topic_data)

    pca_df = pd.DataFrame(
        pca_features,
        columns=TOPIC_COLS,
        index=events_all["event_id"],
    )

    evr = pca.explained_variance_ratio_.sum()
    print(f"Topic PCA explained variance ratio: {evr:.4f} ({evr*100:.1f}%)")
    _TOPIC_PCA_CACHE = (pca, pca_df)
    return _TOPIC_PCA_CACHE


def build_interaction_frame(
    bundle: dict[str, pd.DataFrame],
    interactions_key: str = "train",
    include_topic_pca: bool = False,
    include_raw_topics: bool = False,
    include_location_features: bool = False,
    include_user_context_features: bool = False,
) -> pd.DataFrame:
    train = bundle[interactions_key].copy()
    users = bundle["users"][USER_COLS].copy()
    attendees = bundle["attendees"][ATTENDEE_COLS].copy()
    friends = bundle["friends"][FRIEND_COLS].copy()
    friend_overlap = bundle["friend_overlap"].copy()
    events = bundle["events"].copy()

    category_cols = [c for c in events.columns if c.startswith("c_")]
    events["event_topic_sum"] = events[category_cols].sum(axis=1)
    events["event_topic_nonzero"] = (events[category_cols] > 0).sum(axis=1)

    keep_event_cols = EVENT_META_COLS + ["event_topic_sum", "event_topic_nonzero"]
    if include_topic_pca:
        _, topic_pca_df = _get_topic_pca()
        events = events.merge(topic_pca_df, left_on="event_id", right_index=True, how="left")
        keep_event_cols += TOPIC_COLS
    if include_raw_topics:
        keep_event_cols += category_cols
    events = events[keep_event_cols]

    frame = train.merge(users, left_on="user", right_on="user_id", how="left")
    frame = frame.merge(events, left_on="event", right_on="event_id", how="left", suffixes=("", "_event"))
    frame = frame.merge(attendees, on="event", how="left")
    frame = frame.merge(friends, on="user", how="left")
    frame = frame.merge(friend_overlap, on=["user", "event"], how="left")

    frame["user_age_at_interaction"] = frame["timestamp"].dt.year - frame["birthyear"]
    frame["account_age_years"] = _safe_year_diff(frame["timestamp"], frame["joinedAt"])
    frame["event_lead_hours"] = (frame["start_time"] - frame["timestamp"]).dt.total_seconds() / 3600.0
    frame["event_weekday"] = frame["start_time"].dt.weekday
    frame["event_hour"] = frame["start_time"].dt.hour
    frame["is_weekend_event"] = frame["event_weekday"].isin([5, 6]).astype(float)
    frame["same_user_as_organizer"] = (frame["user"] == frame["user_id_event"]).astype(float)

    frame["friend_count"] = frame["friend_count"].fillna(0)
    frame["attendee_total"] = frame["attendee_total"].fillna(0)
    frame["positive_ratio"] = frame["positive_ratio"].fillna(0)
    frame["event_topic_sum"] = frame["event_topic_sum"].fillna(0)
    frame["event_topic_nonzero"] = frame["event_topic_nonzero"].fillna(0)
    frame["attendee_total_log"] = np.log1p(frame["attendee_total"])
    frame["friend_count_log"] = np.log1p(frame["friend_count"])
    frame["attendee_yes_no_diff"] = frame["yes_count"].fillna(0) - frame["no_count"].fillna(0)
    frame["attendee_yes_no_ratio"] = frame["yes_count"].fillna(0) / (frame["no_count"].fillna(0) + 1.0)
    frame["event_topic_sum_log"] = np.log1p(frame["event_topic_sum"])
    friend_overlap_cols = [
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
    frame[friend_overlap_cols] = frame[friend_overlap_cols].fillna(0)

    frame["gender_code"] = frame["gender"].map({"male": 1.0, "female": 0.0})
    frame["has_birthyear"] = frame["birthyear"].notna().astype(float)
    frame["has_timezone"] = frame["timezone"].notna().astype(float)
    frame["has_event_geo"] = frame["lat"].notna().astype(float)
    user_location = frame["location"].fillna("").astype(str).str.lower().str.strip()
    event_city = frame["city"].fillna("").astype(str).str.lower().str.strip()
    event_state = frame["state"].fillna("").astype(str).str.lower().str.strip()
    event_country = frame["country"].fillna("").astype(str).str.lower().str.strip()
    frame["user_country"] = frame["location"].fillna("").astype(str).str.split().str[-1].replace("", pd.NA)
    frame["country_match"] = (frame["user_country"].fillna("").astype(str).str.lower() == event_country).astype(float)
    frame["locale_language"] = frame["locale"].fillna("").astype(str).str.split("_").str[0]

    feature_cols = [
        "invited",
        "user_age_at_interaction",
        "account_age_years",
        "timezone",
        "friend_count",
        "friend_count_log",
        "yes_count",
        "maybe_count",
        "invited_count",
        "no_count",
        "attendee_total",
        "attendee_total_log",
        "positive_ratio",
        "attendee_yes_no_diff",
        "attendee_yes_no_ratio",
        "friend_yes_overlap",
        "friend_maybe_overlap",
        "friend_invited_overlap",
        "friend_no_overlap",
        "friend_yes_rate",
        "friend_maybe_rate",
        "friend_invited_rate",
        "friend_no_rate",
        "has_friend_overlap_signal",
        "event_lead_hours",
        "event_weekday",
        "event_hour",
        "is_weekend_event",
        "same_user_as_organizer",
        "event_topic_sum",
        "event_topic_sum_log",
        "event_topic_nonzero",
        "gender_code",
        "has_birthyear",
        "has_timezone",
        "has_event_geo",
        "country_match",
    ]

    if include_location_features:
        frame["has_user_location"] = (user_location != "").astype(float)
        frame["has_event_location"] = ((event_city != "") | (event_state != "") | (event_country != "")).astype(float)
        frame["location_city_match"] = [
            float(bool(city) and city in location)
            for location, city in zip(user_location, event_city)
        ]
        frame["location_state_match"] = [
            float(bool(state) and state in location)
            for location, state in zip(user_location, event_state)
        ]
        frame["location_country_match_text"] = [
            float(bool(country) and country in location)
            for location, country in zip(user_location, event_country)
        ]
        feature_cols += [
            "has_user_location",
            "has_event_location",
            "location_city_match",
            "location_state_match",
            "location_country_match_text",
        ]

    if include_raw_topics:
        for col in category_cols:
            frame[col] = frame[col].fillna(0.0)
        feature_cols += category_cols

    if include_user_context_features:
        context_base_cols = [
            "attendee_total",
            "yes_count",
            "maybe_count",
            "no_count",
            "positive_ratio",
            "friend_yes_overlap",
            "friend_maybe_overlap",
            "friend_no_overlap",
            "event_lead_hours",
        ]
        context_feature_cols = []
        grouped = frame.groupby("user", sort=False)
        for col in context_base_cols:
            values = frame[col].astype(float)
            group_mean = grouped[col].transform("mean")
            group_std = grouped[col].transform("std").replace(0, np.nan)
            rank_pct = grouped[col].rank(method="average", pct=True)
            frame[f"{col}_user_centered"] = (values - group_mean).fillna(0.0)
            frame[f"{col}_user_z"] = ((values - group_mean) / group_std).replace([np.inf, -np.inf], np.nan).fillna(0.0)
            frame[f"{col}_user_rank_pct"] = rank_pct.fillna(0.5)
            context_feature_cols += [
                f"{col}_user_centered",
                f"{col}_user_z",
                f"{col}_user_rank_pct",
            ]

        frame["is_user_top_attendee_total"] = (
            frame["attendee_total"].astype(float) == grouped["attendee_total"].transform("max")
        ).astype(float)
        frame["is_user_top_friend_yes"] = (
            frame["friend_yes_overlap"].astype(float) == grouped["friend_yes_overlap"].transform("max")
        ).astype(float)
        frame["is_user_earliest_event"] = (
            frame["event_lead_hours"].astype(float) == grouped["event_lead_hours"].transform("min")
        ).astype(float)
        context_feature_cols += [
            "is_user_top_attendee_total",
            "is_user_top_friend_yes",
            "is_user_earliest_event",
        ]
        feature_cols += context_feature_cols

    if include_topic_pca:
        for col in TOPIC_COLS:
            frame[col] = frame[col].fillna(0.0)

        # This experimental feature is disabled by default because it did not
        # improve 5-fold CV and is not part of the final report-facing pipeline.
        user_mean_topic = frame.groupby("user")[TOPIC_COLS].transform("mean")
        eps = 1e-8
        user_norm = np.sqrt((user_mean_topic ** 2).sum(axis=1)) + eps
        event_norm = np.sqrt((frame[TOPIC_COLS] ** 2).sum(axis=1)) + eps
        dot_product = (user_mean_topic * frame[TOPIC_COLS]).sum(axis=1)
        frame["user_topic_sim"] = dot_product / (user_norm * event_norm)
        frame["user_topic_sim"] = frame["user_topic_sim"].fillna(0.0)
        feature_cols += TOPIC_COLS + ["user_topic_sim"]

    frame[feature_cols] = frame[feature_cols].replace([np.inf, -np.inf], np.nan)
    frame[feature_cols] = frame[feature_cols].apply(pd.to_numeric, errors="coerce")
    categorical_cols = [
        "gender",
        "locale",
        "locale_language",
        "user_country",
        "city",
        "state",
        "country",
    ]
    for col in categorical_cols:
        frame[col] = frame[col].fillna("__missing__").astype(str)
    return frame, feature_cols, categorical_cols


def build_training_frame(
    bundle: dict[str, pd.DataFrame],
    include_topic_pca: bool = False,
    include_raw_topics: bool = False,
    include_location_features: bool = False,
    include_user_context_features: bool = False,
) -> pd.DataFrame:
    return build_interaction_frame(
        bundle,
        interactions_key="train",
        include_topic_pca=include_topic_pca,
        include_raw_topics=include_raw_topics,
        include_location_features=include_location_features,
        include_user_context_features=include_user_context_features,
    )
