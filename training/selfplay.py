"""Thousands of games stepped in parallel, with their encodings, in compiled code."""

from __future__ import annotations

import numpy as np

from battleline import engine as e
from battleline._jit import njit, prange
from battleline.ai import features as ft
from battleline.ai.search import outcome
from battleline.cards import N_CARDS, N_TROOPS, NO_CARD

ADVANCED_SHARE = 0.25  # share of games using the Advanced Rule
# In eager games, the chance that a player with no Tactics card draws one, in their first turns.
EAGER_TURNS, EAGER_CHANCE = 12, 0.15


@njit(cache=True)
def _hand_out_tactics(s):
    """Swap up to 3 Troops in each hand for Tactics cards, as if they had been drawn early."""
    for p in range(2):
        for _ in range(np.random.randint(0, 4)):
            held = np.flatnonzero(s.hand[p, :N_TROOPS])
            troop = held[np.random.randint(0, len(held))]
            s.hand[p, troop] = 0
            at = np.random.randint(0, s.deck_n[0] + 1)
            s.deck[0, s.deck_n[0]] = s.deck[0, at]
            s.deck[0, at] = troop
            s.deck_n[0] += 1
            s.deck_n[1] -= 1
            s.hand[p, s.deck[1, s.deck_n[1]]] = 1
            s.deck[1, s.deck_n[1]] = NO_CARD


@njit(cache=True)
def _new_game(s, early):
    order = np.arange(N_CARDS)
    for i in range(N_CARDS - 1, 0, -1):
        j = np.random.randint(0, i + 1)
        order[i], order[j] = order[j], order[i]
    e.deal(s, order, np.random.randint(0, 2), 1 if np.random.random() < ADVANCED_SHARE else 0)
    if early > 0 and np.random.random() < early:
        _hand_out_tactics(s)


@njit(parallel=True, cache=True)
def _seed(seed, n):
    for i in prange(n):
        np.random.seed(seed + i)


@njit(parallel=True, cache=True)
def _reset(states, early):
    for i in prange(len(states)):
        _new_game(states[i], early)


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


@njit(parallel=True, cache=True)
def _step(states, actions, rewards, dones, early):
    for i in prange(len(states)):
        s = states[i]
        me = s.turn
        e.apply(s, actions[i])
        ft.auto_claim(s)
        rewards[i] = 0.0
        dones[i] = 0
        if s.phase == e.OVER:
            dones[i] = 1
            rewards[i] = outcome(s, me)
            _new_game(s, early)


@njit(parallel=True, cache=True)
def advance(states, at, actions):
    """Play ``actions[k]`` in game ``at[k]``. Finished games stay finished."""
    for k in prange(len(at)):
        s = states[at[k]]
        e.apply(s, actions[k])
        ft.auto_claim(s)


@njit(cache=True)
def results(states, at, me, out):
    for k in range(len(at)):
        out[k] = outcome(states[at[k]], me[k])


class Batch:
    """One decision per game. Actions are packed end to end; ``row`` says which game each is from.

    Index 0 of ``globals`` and ``flags`` is the player to move, index 1 the opponent, whose
    (hidden) view only the critic uses. ``states`` is the live array, not a copy.
    """

    def __init__(self, states, turn, g, flags, count, ids, act, act_flag, act_card, row):
        self.states = states
        self.turn, self.globals, self.flags = turn, g, flags
        self.count, self.ids = count, ids
        self.act, self.act_flag, self.act_card, self.row = act, act_flag, act_card, row
        self.offset = np.concatenate([[0], np.cumsum(count)[:-1]])


class Encoder:
    """Encodes up to ``n`` states at a time, reusing its buffers."""

    def __init__(self, n: int):
        self._scratch = e.new_states(n)
        self._g = np.zeros((2, n, ft.N_GLOBAL), np.float32)
        self._flags = np.zeros((2, n, e.N_FLAGS, ft.N_FLAG), np.float32)
        self._count = np.zeros(n, np.int64)
        self._ids = np.zeros((n, ft.MAX_ACTIONS), np.int32)
        self._feats = np.zeros((n, ft.MAX_ACTIONS, ft.N_ACTION), np.float32)
        self._act_flag = np.zeros((n, ft.MAX_ACTIONS), np.int8)
        self._act_card = np.zeros((n, ft.MAX_ACTIONS), np.int8)

    def encode(self, states) -> Batch:
        """``ids`` of the result is a view of a buffer that the next call overwrites."""
        n = len(states)
        _encode(
            states, self._scratch[:n], self._g[:, :n], self._flags[:, :n], self._count[:n],
            self._ids[:n], self._feats[:n], self._act_flag[:n], self._act_card[:n],
        )  # fmt: skip
        count = self._count[:n].copy()
        total = int(count.sum())
        offset = np.concatenate([[0], np.cumsum(count)[:-1]])
        act = np.empty((total, ft.N_ACTION), np.float32)
        act_flag, act_card = np.empty(total, np.int64), np.empty(total, np.int64)
        row = np.empty(total, np.int64)
        _pack(
            count, offset, self._feats[:n], self._act_flag[:n], self._act_card[:n],
            act, act_flag, act_card, row,
        )  # fmt: skip
        return Batch(
            states, states.turn.copy(), self._g[:, :n].copy(), self._flags[:, :n].copy(), count,
            self._ids[:n], act, act_flag, act_card, row,
        )  # fmt: skip


class VectorEnv:
    """``early`` is the share of games in which players already hold Tactics cards at the start.

    Good players rarely draw them, so ordinary games teach little about using them. ``eager`` is
    the share in which players are also made to draw one early: see ``early_draws``.
    """

    def __init__(self, n: int, seed: int = 0, early: float = 0.0, eager: float = 0.0):
        self.n, self.early, self.eager = n, early, eager
        self._rng = np.random.default_rng(seed)
        self._is_eager = self._rng.random(n) < eager
        self.states = e.new_states(n)
        self._encoder = Encoder(n)
        _seed(seed, 1024)
        _reset(self.states, early)

    def encode(self) -> Batch:
        return self._encoder.encode(self.states)

    def early_draws(self) -> tuple[np.ndarray, np.ndarray]:
        """Games where the player must now draw a Tactics card, and the place of that action.

        If nobody draws them early, nobody learns to play them early, and then drawing them early
        does not pay. Call it after ``encode``.
        """
        s = self.states
        mover = np.arange(self.n), s.turn
        due = self._is_eager & (s.phase == e.DRAW) & (s.ply < 2 * EAGER_TURNS)
        due &= (s.hand_n[mover] < e.HAND_SIZE) & (s.deck_n[:, 1] > 0)
        due &= ~s.hand[mover][:, N_TROOPS:].any(1)
        games = np.flatnonzero(due & (self._rng.random(self.n) < EAGER_CHANCE))
        return games, (self._encoder._ids[games] == e.A_DECK + 1).argmax(1)

    def step(self, choice: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Play the ``choice``-th listed action in each game. Rewards are for the mover."""
        actions = self._encoder._ids[np.arange(self.n), choice]
        rewards, dones = np.empty(self.n, np.float32), np.empty(self.n, np.int8)
        _step(self.states, actions, rewards, dones, self.early)
        self._is_eager = np.where(dones, self._rng.random(self.n) < self.eager, self._is_eager)
        return rewards, dones
