"""Computer opponents of different strengths."""

from __future__ import annotations

import functools
from pathlib import Path

import numpy as np

from ..engine import A_CLAIM, OVER
from .heuristic import HeuristicPolicy
from .net import Observation, PolicyNet
from .search import Search, ValueNet

WEIGHTS = Path(__file__).with_name("policy.npz")
VALUE_WEIGHTS = Path(__file__).with_name("value.npz")

# Temperature 0 always plays the favourite move; higher values wander more.
LEVELS = {
    "recruit": ("heuristic", 1.5),
    "veteran": ("network", 1.0),
    "general": ("network", 0.0),
}


@functools.cache
def _policy(kind: str):
    return PolicyNet.load(WEIGHTS) if kind == "network" else HeuristicPolicy()


@functools.cache
def _value():
    return ValueNet.load(VALUE_WEIGHTS) if VALUE_WEIGHTS.exists() else None


class Bot:
    def __init__(self, level: str = "general", seed: int | None = None):
        kind, self.temperature = LEVELS[level]
        # The strongest level also looks ahead. Without the value weights it plays unaided.
        searches = kind == "network" and self.temperature == 0 and _value() is not None
        self.search = Search(_value(), self.policy, seed=seed) if searches else None
        self.policy = _policy(kind)
        self.observation = Observation()
        self.rng = np.random.default_rng(seed)

    def choose(self, game) -> int:
        """An action for the player to move. Uses only what that player can see."""
        if game.state.phase == OVER:
            raise ValueError("The game is over.")
        legal = game.legal_actions()
        claims = [a for a in legal if A_CLAIM <= a < A_CLAIM + 9]
        if claims:
            return claims[0]
        if len(legal) == 1:
            return legal[0]
        o = self.observation.update(game.state)
        logits = self.policy.logits(o.globals, o.flags, o.act, o.act_flag, o.act_card)
        if self.search:
            return int(o.ids[self.search.choose(game.state, o.ids, logits)])
        if self.temperature > 0:
            logits = logits / self.temperature + self.rng.gumbel(size=len(logits))
        return int(o.ids[int(np.argmax(logits))])
