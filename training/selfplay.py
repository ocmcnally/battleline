"""Thousands of games stepped in parallel, with their encodings, in compiled code."""

from __future__ import annotations

import numpy as np

from battleline import engine as e
from battleline._jit import njit, prange
from battleline.ai import features as ft
from battleline.cards import N_CARDS

ADVANCED_SHARE = 0.25  # share of games using the Advanced Rule


@njit(cache=True)
def _new_game(s):
    order = np.arange(N_CARDS)
    for i in range(N_CARDS - 1, 0, -1):
        j = np.random.randint(0, i + 1)
        order[i], order[j] = order[j], order[i]
    e.deal(s, order, np.random.randint(0, 2), 1 if np.random.random() < ADVANCED_SHARE else 0)


@njit(parallel=True, cache=True)
def _seed(seed, n):
    for i in prange(n):
        np.random.seed(seed + i)


@njit(parallel=True, cache=True)
def _reset(states):
    for i in prange(len(states)):
        _new_game(states[i])


@njit(parallel=True, cache=True)
def _encode(states, scratch, g, flags, n_actions, ids, feats, act_flag, act_card):
    for i in prange(len(states)):
        s = states[i]
        for p in range(2):
            ft.observe(s, s.turn if p == 0 else 1 - s.turn, g[p, i], flags[p, i])
        n_actions[i] = ft.encode_actions(
            s, scratch[i : i + 1], ids[i], feats[i], act_flag[i], act_card[i]
        )


@njit(parallel=True, cache=True)
def _pack(n_actions, offsets, feats, act_flag, act_card, out_feats, out_flag, out_card, out_row):
    for i in prange(len(n_actions)):
        o = offsets[i]
        for k in range(n_actions[i]):
            out_feats[o + k] = feats[i, k]
            out_flag[o + k] = act_flag[i, k]
            out_card[o + k] = act_card[i, k]
            out_row[o + k] = i


@njit(cache=True)
def _result(s, me):
    """+1 or -1 for ``me``. A dead draw counts as a loss for whoever caused it.

    A player can fill their hand with Tactics cards they may not play and pass forever. The rules
    leave that game undecided, so with a neutral reward the network learns to stall instead of
    losing. The staller is the one who left more slots empty.
    """
    if s.winner != e.TIED_GAME:
        return 1.0 if s.winner == me else -1.0
    lead = 0
    for f in range(e.N_FLAGS):
        if s.claimed[f] == e.NOBODY:
            lead += s.side_n[me, f] - s.side_n[1 - me, f]
    return float(np.sign(lead))


@njit(parallel=True, cache=True)
def _step(states, actions, rewards, dones):
    for i in prange(len(states)):
        s = states[i]
        me = s.turn
        e.apply(s, actions[i])
        ft.auto_claim(s)
        rewards[i] = 0.0
        dones[i] = 0
        if s.phase == e.OVER:
            dones[i] = 1
            rewards[i] = _result(s, me)
            _new_game(s)


class Batch:
    """One decision per game. Actions are packed end to end; ``row`` says which game each is from.

    Index 0 of ``globals`` and ``flags`` is the player to move, index 1 the opponent, whose
    (hidden) view only the critic uses.
    """

    def __init__(self, turn, g, flags, count, ids, act, act_flag, act_card, row):
        self.turn, self.globals, self.flags = turn, g, flags
        self.count, self.ids = count, ids
        self.act, self.act_flag, self.act_card, self.row = act, act_flag, act_card, row
        self.offset = np.concatenate([[0], np.cumsum(count)[:-1]])


class VectorEnv:
    def __init__(self, n: int, seed: int = 0):
        self.n = n
        self.states = e.new_states(n)
        self._scratch = e.new_states(n)
        self._g = np.zeros((2, n, ft.N_GLOBAL), np.float32)
        self._flags = np.zeros((2, n, e.N_FLAGS, ft.N_FLAG), np.float32)
        self._count = np.zeros(n, np.int64)
        self._ids = np.zeros((n, ft.MAX_ACTIONS), np.int32)
        self._feats = np.zeros((n, ft.MAX_ACTIONS, ft.N_ACTION), np.float32)
        self._act_flag = np.zeros((n, ft.MAX_ACTIONS), np.int8)
        self._act_card = np.zeros((n, ft.MAX_ACTIONS), np.int8)
        _seed(seed, 1024)
        _reset(self.states)

    def encode(self) -> Batch:
        _encode(
            self.states, self._scratch, self._g, self._flags, self._count,
            self._ids, self._feats, self._act_flag, self._act_card,
        )  # fmt: skip
        total = int(self._count.sum())
        offset = np.concatenate([[0], np.cumsum(self._count)[:-1]])
        act = np.empty((total, ft.N_ACTION), np.float32)
        act_flag, act_card = np.empty(total, np.int64), np.empty(total, np.int64)
        row = np.empty(total, np.int64)
        _pack(
            self._count, offset, self._feats, self._act_flag, self._act_card,
            act, act_flag, act_card, row,
        )  # fmt: skip
        return Batch(
            self.states.turn.copy(), self._g.copy(), self._flags.copy(), self._count.copy(),
            self._ids, act, act_flag, act_card, row,
        )  # fmt: skip

    def step(self, choice: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Play the ``choice``-th listed action in each game. Rewards are for the mover."""
        actions = self._ids[np.arange(self.n), choice]
        rewards, dones = np.empty(self.n, np.float32), np.empty(self.n, np.int8)
        _step(self.states, actions, rewards, dones)
        return rewards, dones
