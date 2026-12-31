"""How good was that move, and how lucky was that card? Chances of winning, a grade for every
decision, and what each draw was worth.

Three questions are kept apart:

* ``chance``: who is winning, with both hands face up? Only the order of the decks is unknown, and
  the player to move begins with the strongest action found, if one is given.
* ``judge``: how much did a move give away, going by what its player could see? The hidden cards
  are imagined afresh many times, as in ``search.py``, so nobody is blamed for bad luck.
* ``luck``: how much better was the card drawn than the average card that could have come?
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .. import engine as e
from .._jit import njit
from ..cards import N_CARDS
from ..game import describe_action
from . import features as ft
from .net import Observation, PolicyNet
from .rollout import pack, play_one, workspace
from .search import DEPTH, UNDECIDED, ValueNet, determinize, outcome

# The least a move must give away, in chance of winning, to earn each grade.
GRADES = ((0.20, "blunder"), (0.10, "mistake"), (0.05, "loose"), (0.02, "fine"), (0.005, "good"))
BEST = "best"

CANDIDATES = 8  # alternatives considered, the network's favourites
# Candidates are tried in this many imagined deals a round, for so many rounds. Those two standard
# errors behind the leader drop out, so that only close decisions take long.
SCREEN, ROUNDS = (32, 4) if DEPTH else (12, 2)
# The best and the move played are then compared, this many deals at a time.
COMPARE, AT_MOST = (100, 800) if DEPTH else (24, 96)
PRECISE = 0.004  # a standard error that tells half a percent from nothing
OPEN_HANDS = 48 if DEPTH else 12  # imagined deals to judge a position with both hands known
FIRST_PLAYER = 0.475  # what the critic gives whoever begins, on average over 20,000 deals
TAU = 0.03  # how far the network's own preference counts when picking the best alternative


@njit(cache=True)
def shuffle_decks(s, luck):
    """Reorder, in place, the part of each deck that neither player has seen."""
    for d in range(2):
        for i in range(s.deck_n[d] - max(s.known_top[0, d], s.known_top[1, d]) - 1, 0, -1):
            j = int(luck[s.deck[d, i]] * (i + 1))
            a, b = s.deck[d, i], s.deck[d, j]
            s.deck[d, i], s.deck[d, j] = b, a


@njit(cache=True, nogil=True)
def _imagine(net, depth, root, face_up, action, luck, state, room, g, flags, result, mover):
    """Play ``action`` (-1 for none) in one imagined game per row of ``luck``.

    Fills in the result for the player to move at ``root``, or UNDECIDED together with both
    players' views, the one to move first, for the critic.
    """
    me = root.turn
    for w in range(len(luck)):
        state[0] = root
        s = state[0]
        if face_up:
            shuffle_decks(s, luck[w])
        else:
            determinize(s, me, luck[w])
        if action >= 0:
            e.apply(s, action)
        ft.auto_claim(s)
        if depth:
            play_one(net, state, 0, depth, room)
        mover[w] = s.turn
        result[w] = UNDECIDED
        if s.phase == e.OVER:
            result[w] = outcome(s, me)
            continue
        for p in range(2):
            ft.observe(s, s.turn if p == 0 else 1 - s.turn, g[p, w], flags[p, w])


def _copy(state):
    s = e.new_states(1)
    s[0] = state
    return s[0]


@njit(cache=True, nogil=True)
def _draw_each(root, action, cards, state, g, flags, result, mover):
    """Take the draw ``action`` once for each of ``cards``, as if that card lay on top."""
    me, d = root.turn, action - e.A_DECK
    for k in range(len(cards)):
        state[0] = root
        s = state[0]
        top = s.deck_n[d] - 1
        for i in range(top):
            if s.deck[d, i] == cards[k]:
                s.deck[d, i] = s.deck[d, top]
        s.deck[d, top] = cards[k]
        e.apply(s, action)
        ft.auto_claim(s)
        mover[k] = s.turn
        result[k] = UNDECIDED
        if s.phase == e.OVER:
            result[k] = outcome(s, me)
            continue
        for p in range(2):
            ft.observe(s, s.turn if p == 0 else 1 - s.turn, g[p, k], flags[p, k])


@dataclass(frozen=True)
class Verdict:
    grade: str
    loss: float  # chance of winning given away, 0 to 1; 0 for the best grade
    better: list[dict]  # what would have been stronger, as described actions; empty if nothing
    best: int  # that action's number; -1 if claiming was all there was to do


class Analyst:
    """Safe to share between threads."""

    def __init__(self, policy: PolicyNet, value: ValueNet, *, depth: int = DEPTH):
        self.policy, self.value, self.net, self.depth = policy, value, pack(policy.w), depth

    def _results(self, state, action, luck, *, face_up=False):
        """Chance of winning for the player to move, in each imagined deal."""
        n, me = len(luck), state.turn
        g = np.zeros((2, n, ft.N_GLOBAL), np.float32)
        flags = np.zeros((2, n, e.N_FLAGS, ft.N_FLAG), np.float32)
        result, mover = np.empty(n), np.empty(n, np.int64)
        _imagine(
            self.net, self.depth, state, face_up, int(action), luck,
            e.new_states(1), workspace(), g, flags, result, mover,
        )  # fmt: skip
        judged = np.where(mover == me, 1.0, -1.0) * self.value(g, flags)
        return 0.5 + 0.5 * np.where(result == UNDECIDED, judged, result)

    def chance(self, state, player: int, seed: int = 0, first: int = -1) -> float:
        """How likely ``player`` is to win from here, with both hands known.

        ``first`` is the action to begin with: ``judge`` knows a good one. By default it is the
        network's favourite, and where that is poor the position looks worse than it is.
        """
        if state.phase == e.OVER:
            return 0.5 + 0.5 * outcome(state, player)
        luck = np.random.default_rng(seed).random((OPEN_HANDS, N_CARDS))
        mine = float(self._results(state, first, luck, face_up=True).mean())
        return mine if state.turn == player else 1 - mine

    def luck(self, state, action: int) -> float | None:
        """What the card drawn by ``action`` was worth to its player, in chance of winning.

        Zero is the average over every card that could have come, so luck evens out in the long
        run. Both hands are known, and the critic judges each case. None if this is no draw.
        """
        if not e.A_DECK <= action < e.A_RETURN:
            return None
        d = action - e.A_DECK
        if state.known_top[:, d].max() > 0:
            return 0.0  # somebody put this card here with Scout
        cards = state.deck[d, : state.deck_n[d]].astype(np.int64)
        n = len(cards)
        g = np.zeros((2, n, ft.N_GLOBAL), np.float32)
        flags = np.zeros((2, n, e.N_FLAGS, ft.N_FLAG), np.float32)
        result, mover = np.empty(n), np.empty(n, np.int64)
        _draw_each(state, int(action), cards, e.new_states(1), g, flags, result, mover)
        judged = np.where(mover == state.turn, 1.0, -1.0) * self.value(g, flags)
        chances = 0.5 + 0.5 * np.where(result == UNDECIDED, judged, result)
        return float(chances[-1] - chances.mean())

    def deal_luck(self, state) -> float:
        """How much the opening hands favor the player to move, next to an average deal."""
        g = np.zeros((2, 1, ft.N_GLOBAL), np.float32)
        flags = np.zeros((2, 1, e.N_FLAGS, ft.N_FLAG), np.float32)
        for p in range(2):
            ft.observe(state, state.turn if p == 0 else 1 - state.turn, g[p, 0], flags[p, 0])
        return float(0.5 + 0.5 * self.value(g, flags)[0]) - FIRST_PLAYER

    def judge(self, state, action: int, seed: int = 0) -> Verdict | None:
        """Grade ``action``. None if there was nothing to decide."""
        if e.A_CLAIM <= action < e.A_END:
            return None
        rng = np.random.default_rng(seed)
        claimed = _copy(state)
        ft.auto_claim(claimed)  # the alternative always claims first
        claims = [
            {"kind": "claim", "flag": f}
            for f in range(e.N_FLAGS)
            if claimed.claimed[f] != state.claimed[f]
        ]
        best = -1  # claiming can end the turn, or the game
        if claimed.phase != e.OVER and claimed.turn == state.turn:
            o = Observation().update(claimed)
            if len(o.ids) < 2 and not claims:
                return None
            logits = self.policy.logits(o.globals, o.flags, o.act, o.act_flag, o.act_card)
            top = np.argsort(-logits, kind="stable")[:CANDIDATES]
            best = int(o.ids[self._pick(claimed, o.ids, logits, top, rng)])
            if best == action and not claims:
                return Verdict(BEST, 0.0, [], action)

        # Compare on new deals: the ones used for choosing flatter whatever was chosen.
        gaps = np.empty(0)
        while len(gaps) < AT_MOST:
            luck = rng.random((COMPARE, N_CARDS))
            gap = self._results(claimed if best >= 0 else state, best, luck)
            gaps = np.append(gaps, gap - self._results(state, action, luck))
            loss, error = float(gaps.mean()), gaps.std() / len(gaps) ** 0.5
            if error <= max(PRECISE, loss / 10) or loss + 2 * error < GRADES[-1][0]:
                break  # known well enough, or surely nothing
        if loss < max(error, GRADES[-1][0]):  # too little to be sure of
            return Verdict(BEST, 0.0, [], best)
        grade = next(name for least, name in GRADES if loss >= least)
        return Verdict(grade, loss, claims + self._line(claimed, best), best)

    def _pick(self, state, ids, logits, tried, rng) -> int:
        """Index into ``ids`` of the strongest of the actions ``tried``."""
        won = np.empty((len(tried), 0))
        for _ in range(ROUNDS):
            luck = rng.random((SCREEN, N_CARDS))
            won = np.hstack([won, [self._results(state, a, luck) for a in ids[tried]]])
            score = won.mean(axis=1) + TAU / 2 * logits[tried]
            lead = np.argmax(score)
            error = (won[lead] - won).std(axis=1) / won.shape[1] ** 0.5
            close = score[lead] - score <= 2 * np.maximum(error, 0.002)
            tried, won, score = tried[close], won[close], score[close]
            if len(tried) == 1:
                break
        return tried[np.argmax(score)]

    def _line(self, state, action) -> list[dict]:
        """``action`` described, together with where a lifted card would go."""
        if action < 0:
            return []
        steps = [describe_action(state, action)]
        s = _copy(state)
        e.apply(s, action)
        if s.phase in (e.REDEPLOY_TO, e.TRAITOR_TO):
            o = Observation().update(s)
            logits = self.policy.logits(o.globals, o.flags, o.act, o.act_flag, o.act_card)
            steps.append(describe_action(s, int(o.ids[np.argmax(logits)])))
        return steps
