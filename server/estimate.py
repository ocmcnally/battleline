"""Ratings that explain a set of results best, and how sure they are.

Each player has one unknown strength on the Elo scale, and all of them are fitted together
(Bradley-Terry with normal priors). Fitting them together is what keeps the bots' error margins
honest: a hundred games against one person show how far apart the two are, not where both stand.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

import numpy as np

NEWCOMER = (1500.0, 350.0)  # rating and standard deviation before any evidence
_K = np.log(10) / 400
_FIXED = 1e12  # precision given to a rating that must not move

Result = tuple[str, str, float, int]  # player, opponent, points the player scored, games


def fit(
    results: Iterable[Result], priors: Mapping[str, tuple[float, float]]
) -> dict[str, tuple[float, float]]:
    """Rating and standard deviation of everyone in ``priors``; a deviation of 0 fixes a rating.

    Opponents must all be in ``priors``. A player who isn't counts as a newcomer, and is left out
    of the answer.
    """
    names = {name: i for i, name in enumerate(priors)}
    core = len(names)
    rows = [
        (names.setdefault(a, len(names)), names[b], score, games) for a, b, score, games in results
    ]
    a, b = (np.array([r[i] for r in rows], dtype=np.int64) for i in (0, 1))
    score, games = (np.array([r[i] for r in rows], dtype=float) for i in (2, 3))

    start = np.array([*priors.values(), *[NEWCOMER] * (len(names) - core)], dtype=float)
    mean, deviation = start[:, 0], start[:, 1]
    precision = np.where(deviation > 0, 1 / np.maximum(deviation, 1e-6) ** 2, _FIXED)
    inside = a < core  # both in ``priors``; the others only ever meet someone who is
    x = mean.copy()
    for _ in range(100):
        p = 1 / (1 + 10 ** ((x[b] - x[a]) / 400))
        gradient = precision * (mean - x)
        np.add.at(gradient, a, _K * (score - games * p))
        np.add.at(gradient, b, -_K * (score - games * p))
        weight = _K**2 * games * p * (1 - p)
        diagonal = precision.copy()
        np.add.at(diagonal, a, weight)
        np.add.at(diagonal, b, weight)
        h = np.diag(diagonal[:core])
        np.add.at(h, (a[inside], b[inside]), -weight[inside])
        np.add.at(h, (b[inside], a[inside]), -weight[inside])
        # Newcomers never meet each other, so they can be solved for one by one.
        cross = np.zeros((core, len(names) - core))
        np.add.at(cross, (b[~inside], a[~inside] - core), -weight[~inside])
        share = cross / diagonal[core:]
        covariance = np.linalg.inv(h - share @ cross.T)
        step = np.empty_like(x)
        step[:core] = covariance @ (gradient[:core] - share @ gradient[core:])
        step[core:] = (gradient[core:] - cross.T @ step[:core]) / diagonal[core:]
        x += np.clip(step, -200, 200)
        if np.abs(step).max(initial=0) < 1e-3:
            break
    spread = np.sqrt(np.diag(covariance)) * (deviation[:core] > 0)
    return {name: (float(x[i]), float(spread[i])) for i, name in enumerate(priors)}
