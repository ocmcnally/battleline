"""Batched search for self-play and measurement: many positions, many imagined worlds at once.

For each position the policy proposes a few actions. The hidden cards are redealt several times
(``battleline.ai.search.determinize``), every action is tried in the same set of worlds, and the
policy plays on for ``depth`` decisions. Games that end are scored by their result and the rest by
the critic, which may see both hands because neither hand is the real one.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from battleline import engine as e
from battleline._jit import njit, prange
from battleline.ai import features as ft
from battleline.ai.search import determinize
from battleline.cards import N_CARDS
from training.model import Actor, Critic, log_softmax
from training.selfplay import Encoder, advance, results

CHUNK = 1024


@njit(parallel=True, cache=True)
def _imagine(roots, which, worlds, luck, out):
    """``out[c * worlds + w]`` is world ``w`` of the position of candidate ``c``."""
    first = np.zeros(len(roots), np.int64) - 1
    for c in range(len(which)):
        if first[which[c]] < 0:
            first[which[c]] = c
    for r in prange(len(roots)):
        c = first[r]
        if c < 0:
            continue
        for w in range(worlds):
            out[c * worlds + w] = roots[r]
            determinize(out[c * worlds + w], roots[r].turn, luck[r, w])
    for c in prange(len(which)):  # every candidate of a position meets the same worlds
        source = first[which[c]]
        if source != c:
            for w in range(worlds):
                out[c * worlds + w] = out[source * worlds + w]


@njit(parallel=True, cache=True)
def _views(states, at, g, flags):
    for k in prange(len(at)):
        s = states[at[k]]
        for p in range(2):
            ft.observe(s, s.turn if p == 0 else 1 - s.turn, g[p, k], flags[p, k])


@dataclass
class Settings:
    candidates: int = 4
    worlds: int = 16
    depth: int = 4  # policy decisions played after the candidate before the critic judges
    tau: float = 0.1  # trust in the search: smaller follows its values, larger the policy
    floor: float = 0.02  # ignore actions the policy gives less than this probability


class Searcher:
    def __init__(self, actor: Actor, critic: Critic, settings: Settings, seed: int = 0):
        self.actor, self.critic, self.cfg = actor, critic, settings
        self.encoder = Encoder(CHUNK)
        self.rng = np.random.default_rng(seed)
        self.evals = 0

    @torch.no_grad()
    def policy(self, b):
        """Packed log-probabilities."""
        logits = self.actor(
            torch.from_numpy(b.globals[0]), torch.from_numpy(b.flags[0]),
            torch.from_numpy(b.act), torch.from_numpy(b.act_flag),
            torch.from_numpy(b.act_card), torch.from_numpy(b.row),
        )  # fmt: skip
        return log_softmax(logits, torch.from_numpy(b.row), len(b.turn)).numpy()

    def _play_on(self, states):
        live = np.flatnonzero(states.phase != e.OVER)
        for i in range(0, len(live), CHUNK):
            at = live[i : i + CHUNK]
            b = self.encoder.encode(states[at])
            logits = self.policy(b)
            best = np.maximum.reduceat(logits, b.offset)
            hits = np.flatnonzero(logits == best[b.row])[::-1]
            pick = np.empty(len(at), np.int64)
            pick[b.row[hits]] = hits
            advance(states, at, b.ids[np.arange(len(at)), pick - b.offset])
        self.evals += len(live)

    @torch.no_grad()
    def _judge(self, states, me):
        value = np.zeros(len(states), np.float32)
        over = states.phase == e.OVER
        ended = np.flatnonzero(over)
        points = np.empty(len(ended))
        results(states, ended, me[ended], points)
        value[ended] = points
        live = np.flatnonzero(~over)
        g = np.empty((2, len(live), ft.N_GLOBAL), np.float32)
        flags = np.empty((2, len(live), e.N_FLAGS, ft.N_FLAG), np.float32)
        _views(states, live, g, flags)
        v = self.critic(torch.from_numpy(g), torch.from_numpy(flags)).numpy()
        value[live] = np.where(states.turn[live] == me[live], v, -v)
        return value

    def values(self, roots, which, actions):
        """Average outcome of ``actions[c]`` in position ``which[c]``, for the player to move."""
        w = self.cfg.worlds
        states = e.new_states(len(which) * w)
        _imagine(roots, which, w, self.rng.random((len(roots), w, N_CARDS)), states)
        me = np.repeat(roots.turn[which], w)
        advance(states, np.arange(len(states)), np.repeat(actions, w))
        for _ in range(self.cfg.depth):
            self._play_on(states)
        return self._judge(states, me).reshape(-1, w).mean(1)

    def improve(self, roots, b, logp, explore=False):
        """Packed log-probabilities (not normalised) after searching each position in ``b``.

        ``explore`` draws the candidates from the policy instead of taking its favourites.
        """
        order = logp + self.rng.gumbel(size=len(logp)) if explore else logp
        ranked = np.lexsort((-order, b.row))
        rank = np.empty(len(logp), np.int64)
        rank[ranked] = np.arange(len(logp)) - b.offset[b.row]
        top = rank == 0
        keep = (rank < self.cfg.candidates) & (top | (np.exp(logp) > self.cfg.floor))
        contested = np.bincount(b.row[keep], minlength=len(b.turn)) > 1
        keep &= contested[b.row]
        c = np.flatnonzero(keep)
        out = logp.astype(np.float32)
        if len(c):
            which = b.row[c]
            q = self.values(roots, which, b.ids[which, c - b.offset[which]])
            # Actions that were not searched are treated as no better than the policy's average.
            total = np.bincount(which, np.exp(logp[c]) * q, len(b.turn))
            base = total / np.maximum(np.bincount(which, np.exp(logp[c]), len(b.turn)), 1e-9)
            out[c] += (q - base[which]) / self.cfg.tau
        return out


class SearchPlayer:
    """For ``training.evaluate``: the policy improved by search, always playing its first choice."""

    def __init__(self, searcher: Searcher):
        self.searcher = searcher
        self.encoder = Encoder(CHUNK)

    def choose(self, b, games):
        out = []
        for i in range(0, len(games), CHUNK):
            roots = b.states[games[i : i + CHUNK]].view(np.recarray)
            mine = self.encoder.encode(roots)
            score = self.searcher.improve(roots, mine, self.searcher.policy(mine))
            out += [part.argmax() for part in np.split(score, mine.offset[1:])]
        return np.array(out, np.int64)
