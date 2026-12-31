"""A rule-of-thumb player, used as the fixed yardstick for training and as the easy opponent.

It plays the action that most improves its best reachable formations relative to what the
opponent could still build, and it uses the same encoding as the network.
"""

from __future__ import annotations

import numpy as np

from .._jit import njit
from . import features as ft

_AFTER = ft.N_KINDS + ft.N_CARD


@njit(cache=True)
def _flag_score(x):
    if x[1]:
        return 6.0
    if x[2]:
        return -6.0
    best = ready = threat = 0.0
    for c in range(1, 6):
        best += c * x[7 + c]
        ready += c * x[14 + c]
        threat += c * x[31 + c]
    score = 0.35 * (best + x[13]) + 0.5 * (ready + x[20]) - 0.25 * threat
    score += 4.0 * x[46] - 4.0 * x[47] + 0.8 * x[48] + 1.2 * x[49]
    score -= 0.15 * abs(4 * x[5] - 1.5)  # finish what was started before opening new Flags
    if x[5] > 0:
        score += 0.4 * max(x[21], x[22], 0.6 * x[23], 0.4 * x[24])
    return score * (1.0 + 0.5 * max(x[50], x[51]))


@njit(cache=True)
def scores(flags, act, act_flag, out):
    """Heuristic value of each encoded action."""
    for i in range(len(act)):
        row = act[i]
        value = 0.0
        if act_flag[i] >= 0:
            value = _flag_score(row[_AFTER:]) - _flag_score(flags[act_flag[i]])
        if row[ft.K_DRAW_TROOP]:
            value = 0.5
        elif row[ft.K_RETURN]:
            value = -row[ft.N_KINDS + 11] - row[ft.N_KINDS + 14] - row[ft.N_KINDS + 12]
        elif row[ft.K_SCOUT]:
            value = 0.3
        elif row[ft.K_END]:
            value = -1.0
        elif row[ft.K_REDEPLOY] or row[ft.K_TRAITOR]:
            value += 0.2
        out[i] = value


class HeuristicPolicy:
    def logits(self, g, flags, act, act_flag, act_card):
        out = np.zeros(len(act), np.float32)
        scores(flags, act, act_flag, out)
        return out * 4.0


__all__ = ["HeuristicPolicy", "scores"]
