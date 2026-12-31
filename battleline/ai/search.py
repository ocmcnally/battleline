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
# The longest a search may think, give or take one imagined world. Only a safety net: a slow or busy
# machine should make the bot slower, not weaker. A decision takes 3 seconds at most on a quiet one.
SECONDS = 20.0

# Playing on makes search much stronger but needs compiled code. Without numba the value network
# judges the position straight after the action. That is a rougher answer, so it gets less say
# (TAU), fewer actions are tried, and those the policy thinks unlikely are left out (FLOOR).
DEPTH, WORLDS, CANDIDATES, TAU, FLOOR = (12, 32, 8, 0.01, 0.0) if JIT else (0, 16, 4, 0.03, 0.02)
# The policy can be all but certain and wrong. So a quick look at everything else adds the EXTRA
# actions that turn out best, its preference counts for LIMIT units of logit at most, and actions
# that are close are tried in up to ROUNDS times as many worlds.
EXTRA, LIMIT, ROUNDS = (4, 3.0, 4) if JIT else (0, np.inf, 1)
LOOKS, LOOK_DEPTH = 6, 2  # imagined worlds for that quick look, and decisions played on in each
CLOSE = 0.004  # results, from -1 to 1, that differ by less than twice this are close at any rate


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
    """Improves a policy's choice by looking at where actions lead.

    Each candidate is tried in the same imagined worlds, and the value network judges the
    positions that follow. The policy's own preference still counts: ``tau`` sets how much.
    It stops after ``seconds``, however few worlds it has seen by then.
    """

    def __init__(self, value: ValueNet, policy: PolicyNet, *, candidates=CANDIDATES, extra=EXTRA,
                 worlds=WORLDS, rounds=ROUNDS, depth=DEPTH, tau=TAU, floor=FLOOR, limit=LIMIT,
                 seconds=SECONDS, seed=None):  # fmt: skip
        self.value, self.net = value, pack(policy.w)
        self.candidates, self.extra, self.worlds, self.rounds = candidates, extra, worlds, rounds
        self.depth, self.tau, self.floor, self.limit = depth, tau, floor, limit
        self.seconds = seconds
        self.rng = np.random.default_rng(seed)
        self._state = e.new_states(1)
        self._room = workspace()

    def choose(self, state, ids, logits) -> int:
        """Index into ``ids`` of the action to play."""
        stop = time.monotonic() + self.seconds
        logp = logits - logits.max()
        logp = logp - np.log(np.exp(logp).sum())
        order = np.argsort(-logits, kind="stable")
        tried, rest = order[: self.candidates], order[self.candidates :]
        tried = tried[np.exp(logp[tried]) > self.floor]
        if self.extra and len(rest):
            looks = self._results(state, ids[rest], LOOKS, min(LOOK_DEPTH, self.depth), stop)
            best = np.argsort(-looks.mean(axis=1), kind="stable")[: self.extra]
            tried = np.concatenate([tried, rest[best]])
        if len(tried) < 2:
            return int(np.argmax(logits))
        prior = self.tau * np.maximum(logp[tried], logp.max() - self.limit)
        close, seen = np.arange(len(tried)), np.empty((len(tried), 0))
        for _ in range(self.rounds):
            new = self._results(state, ids[tried[close]], self.worlds, self.depth, stop)
            seen = np.concatenate([seen, new], axis=1)
            score = seen.mean(axis=1) + prior[close]
            lead = np.argmax(score)
            best = close[lead]
            error = (seen[lead] - seen).std(axis=1) / seen.shape[1] ** 0.5
            still = score[lead] - score <= 2 * np.maximum(error, CLOSE)
            close, seen = close[still], seen[still]
            if len(close) == 1 or time.monotonic() >= stop:
                break
        return int(tried[best])

    def _results(self, state, actions, worlds: int, depth: int, stop: float) -> np.ndarray:
        """How each action turns out for the player to move, in each of the same imagined worlds.

        At least one world is tried, and no more once it is time to ``stop``.
        """
        me, k, columns = state.turn, len(actions), []
        while len(columns) < worlds and (not columns or time.monotonic() < stop):
            luck = self.rng.random(N_CARDS)
            g = np.zeros((2, k, ft.N_GLOBAL), np.float32)
            flags = np.zeros((2, k, e.N_FLAGS, ft.N_FLAG), np.float32)
            sign, result = np.ones(k), np.zeros(k)
            for i, a in enumerate(actions):
                result[i] = _try(
                    self.net, depth, state, luck, int(a),
                    self._state, self._room, g[:, i], flags[:, i],
                )  # fmt: skip
                sign[i] = 1.0 if self._state[0].turn == me else -1.0
            columns.append(np.where(result == UNDECIDED, sign * self.value(g, flags), result))
        return np.stack(columns, axis=1)


__all__ = ["Search", "ValueNet", "determinize", "outcome"]
