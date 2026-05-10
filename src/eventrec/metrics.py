from typing import Iterable, Sequence

import numpy as np
import pandas as pd


def apk(actual: Sequence[int], predicted: Sequence[int], k: int = 200) -> float:
    """Average precision at k for a single user."""
    if not actual:
        return 0.0

    predicted = predicted[:k]
    score = 0.0
    hits = 0.0
    actual_set = set(actual)

    for i, pred in enumerate(predicted, start=1):
        if pred in actual_set and pred not in predicted[: i - 1]:
            hits += 1.0
            score += hits / i

    return score / min(len(actual), k)


def mapk(actual: Iterable[Sequence[int]], predicted: Iterable[Sequence[int]], k: int = 200) -> float:
    """Mean average precision at k across users."""
    scores = [apk(a, p, k=k) for a, p in zip(actual, predicted)]
    return float(np.mean(scores)) if scores else 0.0


def mapk_from_frame(
    frame: pd.DataFrame,
    user_col: str = "user",
    event_col: str = "event",
    label_col: str = "label",
    score_col: str = "score",
    k: int = 200,
) -> float:
    """Compute MAP@k from a user-event-score table."""
    actual = []
    predicted = []

    for _, group in frame.groupby(user_col, sort=False):
        positives = group.loc[group[label_col] == 1, event_col].tolist()
        ranking = group.sort_values(score_col, ascending=False)[event_col].tolist()
        actual.append(positives)
        predicted.append(ranking)

    return mapk(actual, predicted, k=k)
