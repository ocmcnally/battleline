"""Search over the hands and decks the opponent might have.

Nothing here reads the real hidden cards. ``determinize`` first replaces every card the player
cannot see with a random deal that fits what they can see, and only those imagined games are
ever played forward.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from .. import engine as e
from .._jit import JIT, njit
from ..cards import N_CARDS, N_TROOPS, NO_CARD
from . import features as ft
from .net import PolicyNet, _relu
from .rollout import dot, pack, play_one, workspace

UNDECIDED = 2.0
SECONDS = 0.8  # the longest a search may think, give or take one imagined world

# Playing on makes search much stronger but needs compiled code. Without numba the value network
# judges the position straight after the action. That is a rougher answer, so it gets less say
# (TAU) and only decisions the policy is unsure about are searched (FLOOR).
DEPTH, WORLDS, TAU, FLOOR = (12, 32, 0.01, 0.0) if JIT else (0, 16, 0.03, 0.02)


@njit(cache=True)
def determinize(s, me, luck):
    """Redeal, in place, every card ``me`` cannot see.

    Public facts are kept: how many Troops and Tactics the opponent holds, the size of each deck,
    and the cards ``me`` put on top with Scout. The hidden cards are gathered in card order, so
    the outcome depends on ``luck`` (one number in [0, 1) per card) and on what ``me`` can see,
    and on nothing else.
    """
    opp = 1 - me
    pool = np.empty(N_CARDS, dtype=np.int64)
    for d in range(2):
        first, last = (0, N_TROOPS) if d == 0 else (N_TROOPS, N_CARDS)
        hidden = s.deck_n[d] - s.known_top[me, d]
        n = 0
        for card in range(first, last):
            concealed = s.hand[opp, card] == 1
            for i in range(hidden):
                if s.deck[d, i] == card:
                    concealed = True
            if concealed:
                pool[n] = card
                n += 1
            s.hand[opp, card] = 0
        for i in range(n - 1, 0, -1):
            j = int(luck[first + i] * (i + 1))
            pool[i], pool[j] = pool[j], pool[i]
        for i in range(n):
            if i < hidden:
                s.deck[d, i] = pool[i]
            else:
                s.hand[opp, pool[i]] = 1
        for i in range(s.deck_n[d], N_TROOPS):
            s.deck[d, i] = NO_CARD


@njit(cache=True)
def outcome(s, me):
    """+1 or -1 for ``me``. A dead draw counts as a loss for whoever caused it.

    A player can fill their hand with Tactics cards they may not play and pass forever. The rules
    leave that game undecided, so with a neutral reward a network learns to stall instead of
    losing. The staller is the one who left more slots empty.
    """
    if s.winner != e.TIED_GAME:
        return 1.0 if s.winner == me else -1.0
    lead = 0
    for f in range(e.N_FLAGS):
        if s.claimed[f] == e.NOBODY:
            lead += s.side_n[me, f] - s.side_n[1 - me, f]
    return float(np.sign(lead))


class ValueNet:
    """The critic from ``training/model.py`` in plain numpy: who is winning, seeing both hands.

    It is only ever shown imagined hands.
    """

    def __init__(self, weights: dict[str, np.ndarray]):
        # Weight matrices are stored inputs first, as ``dot`` wants them.
        self.w = {k: np.ascontiguousarray(v.astype(np.float32).T) for k, v in weights.items()}

    @classmethod
    def load(cls, path: str | Path) -> ValueNet:
        with np.load(path) as data:
            return cls(dict(data))

    def _linear(self, name, x):
        return dot(x, self.w[f"{name}.weight"]) + self.w[f"{name}.bias"]

    def __call__(self, g, flags):
        """Expected result, -1 to 1, for the player to move. Inputs are ``[mover, opponent]``."""
        n = len(flags[0])
        x = np.concatenate([flags[0], flags[1]], axis=-1).reshape(n * e.N_FLAGS, -1)
        x = _relu(self._linear("flag2", _relu(self._linear("flag1", x))))
        x = np.concatenate([x.reshape(n, -1), g[0], g[1]], axis=1)
        x = _relu(self._linear("body.0", x))
        x = _relu(self._linear("body.2", x))
        return np.tanh(self._linear("body.4", x)[:, 0])


@njit(cache=True)
def _try(net, depth, root, luck, action, state, room, g, flags):
    """Play ``action`` in an imagined world, then let the policy make ``depth`` more decisions.

    Returns the result, or UNDECIDED if play goes on, in which case ``g`` and ``flags`` receive
    both players' views. ``room`` is working space for the policy.
    """
    state[0] = root
    s = state[0]
    determinize(s, root.turn, luck)
    e.apply(s, action)
    ft.auto_claim(s)
    if depth:
        play_one(net, state, 0, depth, room)
    if s.phase == e.OVER:
        return outcome(s, root.turn)
    for p in range(2):
        ft.observe(s, s.turn if p == 0 else 1 - s.turn, g[p], flags[p])
    return UNDECIDED


class Search:
    """Improves a policy's choice by looking at where its favourite actions lead.

    Each candidate is tried in the same imagined worlds, and the value network judges the
    positions that follow. The policy's own preference still counts: ``tau`` sets how much.
    It stops after ``seconds``, however few worlds it has seen by then.
    """

    def __init__(self, value: ValueNet, policy: PolicyNet, *, candidates=4, worlds=WORLDS,
                 depth=DEPTH, tau=TAU, floor=FLOOR, seconds=SECONDS, seed=None):  # fmt: skip
        self.value, self.net = value, pack(policy.w)
        self.candidates, self.worlds, self.depth = candidates, worlds, depth
        self.tau, self.floor, self.seconds = tau, floor, seconds
        self.rng = np.random.default_rng(seed)
        self._state = e.new_states(1)
        self._room = workspace()

    def choose(self, state, ids, logits) -> int:
        """Index into ``ids`` of the action to play."""
        logp = logits - logits.max()
        logp = logp - np.log(np.exp(logp).sum())
        tried = np.argsort(-logits, kind="stable")[: self.candidates]
        tried = tried[np.exp(logp[tried]) > self.floor]
        if len(tried) < 2:
            return int(np.argmax(logits))
        me, k = state.turn, len(tried)
        total, rounds = np.zeros(k), 0
        stop = time.monotonic() + self.seconds
        while rounds < self.worlds and (rounds == 0 or time.monotonic() < stop):
            luck = self.rng.random(N_CARDS)
            g = np.zeros((2, k, ft.N_GLOBAL), np.float32)
            flags = np.zeros((2, k, e.N_FLAGS, ft.N_FLAG), np.float32)
            sign, result = np.ones(k), np.zeros(k)
            for i, a in enumerate(tried):
                result[i] = _try(
                    self.net, self.depth, state, luck, int(ids[a]),
                    self._state, self._room, g[:, i], flags[:, i],
                )  # fmt: skip
                sign[i] = 1.0 if self._state[0].turn == me else -1.0
            total += np.where(result == UNDECIDED, sign * self.value(g, flags), result)
            rounds += 1
        return int(tried[np.argmax(logp[tried] + total / rounds / self.tau)])


__all__ = ["Search", "ValueNet", "determinize", "outcome"]
