from __future__ import annotations

import pandas as pd


def _safe_ratio(num: pd.Series, den: pd.Series) -> pd.Series:
    return num / den.replace(0, pd.NA)


def build_fold_history_features(
    train_frame: pd.DataFrame,
    apply_frame: pd.DataFrame,
) -> pd.DataFrame:
    """Create fold-safe interaction history features from train_frame and apply them to apply_frame."""
    out = apply_frame.copy()

    event_stats = train_frame.groupby("event").agg(
        event_hist_count=("label", "size"),
        event_hist_pos=("label", "sum"),
        event_hist_invited_rate=("invited", "mean"),
    )
    organizer_stats = train_frame.groupby("user_id_event").agg(
        organizer_hist_count=("label", "size"),
        organizer_hist_pos=("label", "sum"),
    )
    global_rate = float(train_frame["label"].mean())
    smooth = 10.0
    event_stats["event_hist_pos_rate"] = _safe_ratio(event_stats["event_hist_pos"], event_stats["event_hist_count"])
    event_stats["event_hist_pos_rate_smoothed"] = (
        event_stats["event_hist_pos"] + smooth * global_rate
    ) / (event_stats["event_hist_count"] + smooth)
    organizer_stats["organizer_hist_pos_rate"] = _safe_ratio(organizer_stats["organizer_hist_pos"], organizer_stats["organizer_hist_count"])
    organizer_stats["organizer_hist_pos_rate_smoothed"] = (
        organizer_stats["organizer_hist_pos"] + smooth * global_rate
    ) / (organizer_stats["organizer_hist_count"] + smooth)

    joined = (
        out.merge(event_stats, left_on="event", right_index=True, how="left")
        .merge(organizer_stats, left_on="user_id_event", right_index=True, how="left")
    )

    history_cols = [
        "event_hist_count",
        "event_hist_pos",
        "event_hist_invited_rate",
        "event_hist_pos_rate",
        "event_hist_pos_rate_smoothed",
        "organizer_hist_count",
        "organizer_hist_pos",
        "organizer_hist_pos_rate",
        "organizer_hist_pos_rate_smoothed",
    ]
    joined[history_cols] = joined[history_cols].fillna(0)
    joined["is_known_event"] = (joined["event_hist_count"] > 0).astype(float)
    joined["is_known_organizer"] = (joined["organizer_hist_count"] > 0).astype(float)
    joined["event_organizer_rate_gap"] = (
        joined["event_hist_pos_rate_smoothed"] - joined["organizer_hist_pos_rate_smoothed"]
    )
    return joined
