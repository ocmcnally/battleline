"""The policy network, in plain numpy, so that serving games does not need PyTorch.

``training/model.py`` defines the same network for training; a test keeps the two identical.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .. import engine as e
from . import features as ft


def _relu(x):
    return np.maximum(x, 0.0, out=x)


class PolicyNet:
    def __init__(self, weights: dict[str, np.ndarray]):
        self.w = {k: v.astype(np.float32) for k, v in weights.items()}

    @classmethod
    def load(cls, path: str | Path) -> PolicyNet:
        with np.load(path) as data:
            return cls(dict(data))

    def _linear(self, name, x):
        return x @ self.w[f"{name}.weight"].T + self.w[f"{name}.bias"]

    def logits(self, g, flags, act, act_flag, act_card):
        """Scores for one position's legal actions."""
        flag = _relu(self._linear("flag1", flags))
        flag = _relu(self._linear("flag2", flag))
        ctx = _relu(self._linear("ctx1", np.concatenate([flag.reshape(-1), g])))
        ctx = _relu(self._linear("ctx2", ctx))

        padded = np.concatenate([flag, np.zeros((1, flag.shape[1]), np.float32)])
        before = padded[act_flag]  # -1 selects the zero row
        x = self._linear("act1", np.concatenate([act, before], axis=1))
        x = _relu(x + self._linear("act_ctx", ctx))
        x = _relu(self._linear("act2", x))

        weight = np.exp(np.clip(self._linear("focus", x), -8, 8))
        same = (act_card[:, None] == act_card[None, :]).astype(np.float32)
        same_card = same @ (x * weight) / (same @ weight)
        overall = np.broadcast_to((x * weight).sum(0) / weight.sum(), x.shape)
        x = np.concatenate([x, same_card, overall], axis=1)
        x = _relu(self._linear("out1", x))
        return self._linear("out2", x)[:, 0]


class Observation:
    """Encodes one state for the player to move, reusing its buffers."""

    def __init__(self):
        self._scratch = e.new_states(1)
        self.globals = np.zeros(ft.N_GLOBAL, np.float32)
        self.flags = np.zeros((e.N_FLAGS, ft.N_FLAG), np.float32)
        self._ids = np.zeros(ft.MAX_ACTIONS, np.int32)
        self._act = np.zeros((ft.MAX_ACTIONS, ft.N_ACTION), np.float32)
        self._flag = np.zeros(ft.MAX_ACTIONS, np.int8)
        self._card = np.zeros(ft.MAX_ACTIONS, np.int8)

    def update(self, state):
        ft.observe(state, state.turn, self.globals, self.flags)
        n = ft.encode_actions(state, self._scratch, self._ids, self._act, self._flag, self._card)
        self.ids, self.act = self._ids[:n], self._act[:n]
        self.act_flag, self.act_card = self._flag[:n], self._card[:n]
        return self
