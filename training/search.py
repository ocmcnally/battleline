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
from battleline.ai.rollout import pack, play_on
from battleline.ai.search import determinize
from battleline.cards import N_CARDS
from training.model import Actor, Critic, log_softmax
from training.selfplay import Encoder, advance, results

CHUNK = 1024
SCREEN_WORLDS = 4
HOPE = 0.1  # results this far apart in the quick look make a Tactics card e times as likely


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
    screened: int = 0  # more candidates, picked by a quick look at every other action
    tactics: int = 0  # more again, only Tactics cards, mostly those that looked best
    wild: int = 0  # and more again, picked at random
    limit: float = np.inf  # most that the policy's preference may count, in units of logit


def _rank(score, b):
    """0 for the highest ``score`` in each game's packed block, 1 for the next, and so on."""
    rank = np.empty(len(score), np.int64)
    rank[np.lexsort((-score, b.row))] = np.arange(len(score)) - b.offset[b.row]
    return rank


class Searcher:
    def __init__(self, actor: Actor, critic: Critic, settings: Settings, seed: int = 0):
        self.actor, self.critic, self.cfg = actor, critic, settings
        self.rng = np.random.default_rng(seed)

    @torch.no_grad()
    def policy(self, b):
        """Packed log-probabilities."""
        logits = self.actor(
            torch.from_numpy(b.globals[0]), torch.from_numpy(b.flags[0]),
            torch.from_numpy(b.act), torch.from_numpy(b.act_flag),
            torch.from_numpy(b.act_card), torch.from_numpy(b.row),
        )  # fmt: skip
        return log_softmax(logits, torch.from_numpy(b.row), len(b.turn)).numpy()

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

    def values(self, roots, which, actions, worlds=None, depth=None):
        """Average outcome of ``actions[c]`` in position ``which[c]``, for the player to move."""
        w = worlds or self.cfg.worlds
        depth = self.cfg.depth if depth is None else depth
        states = e.new_states(len(which) * w)
        net = pack(self.actor.state_dict())
        _imagine(roots, which, w, self.rng.random((len(roots), w, N_CARDS)), states)
        me = np.repeat(roots.turn[which], w)
        advance(states, np.arange(len(states)), np.repeat(actions, w))
        if depth:
            play_on(net, states, depth)
        return self._judge(states, me).reshape(-1, w).mean(1)

    def improve(self, roots, b, logp):
        """Packed log-probabilities (not normalised) after searching each position in ``b``."""
        rank = _rank(logp, b)
        keep = (rank < self.cfg.candidates) & ((rank == 0) | (np.exp(logp) > self.cfg.floor))
        if self.cfg.screened or self.cfg.tactics:
            # The policy has blind spots, such as Traitor, that it would never put forward itself.
            rest = np.flatnonzero(~keep)
            ids = b.ids[b.row, np.arange(len(b.row)) - b.offset[b.row]]
            if len(rest):
                hope = np.full(len(logp), -np.inf)
                hope[rest] = self.values(roots, b.row[rest], ids[rest], SCREEN_WORLDS, 0)
                keep |= (_rank(hope, b) < self.cfg.screened) & np.isfinite(hope)
                if self.cfg.tactics:
                    # Luck plays a part, because the critic may share the policy's blind spots.
                    luck = hope / HOPE + self.rng.gumbel(size=len(hope))
                    luck[keep | (ids < e.A_TACTIC) | (ids >= e.A_PLACE)] = -np.inf
                    keep |= (_rank(luck, b) < self.cfg.tactics) & np.isfinite(luck)
        if self.cfg.wild:
            luck = np.where(keep, -np.inf, self.rng.random(len(logp)))
            keep |= (_rank(luck, b) < self.cfg.wild) & np.isfinite(luck)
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
            # The policy can be all but certain and wrong, and could then hardly be corrected.
            least = np.maximum.reduceat(logp, b.offset)[which] - self.cfg.limit
            out[c] = np.maximum(logp[c], least) + (q - base[which]) / self.cfg.tau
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
