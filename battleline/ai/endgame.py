"""The end of the game, counted instead of estimated.

Whether a move wins next turn depends on one reply, so on one card of the opponent's. Trying every
card they could hold, everywhere it could go, splits those cards into the ones that stop the win and
the ones that don't. Every possible hand is then known to stop it or not, and the hands can be
counted exactly. The same goes for the hands that let the opponent win at once.

Nobody is assumed to see a hidden card: my move is the same whatever they hold, and by the time I
make the next one their reply is on the table. The card I draw in between could only help, and is
left out. So the count is a floor: against those hands the win is certain, against the others the
opponent has a reply that prevents it for now, if they find it.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import comb

import numpy as np

from .. import engine as e
from .._jit import njit
from ..cards import FOG, MUD, N_CARDS, N_TROOPS
from ..game import describe_action
from . import features as ft

MANY = 40  # a hand too large to draw, so that turns end without a draw


@njit(cache=True)
def _could_win(s, player, actions):
    """Rule out most positions quickly: an action adds one card at most, and a Flag needs three."""
    total = run = 0
    for f in range(e.N_FLAGS):
        mine = s.claimed[f] == player
        if mine or (s.claimed[f] == e.NOBODY and s.side_n[player, f] >= 3 - actions):
            total += 1
            run += 1
            if run == 3:
                return True
        else:
            run = 0
    return total >= 5


@njit(cache=True)
def win_now(tables, d, player):
    """An action that wins this turn for ``player``, who is to play in ``tables[d]``, and where to
    put the card it lifts, if it lifts one (0 if not).

    -1 if there is none, and -2 if claiming is enough. Uses the two tables after ``d`` as well.
    """
    s = tables[d]
    if not _could_win(s, player, 1):
        return -1, 0
    ft.auto_claim(s)
    if s.phase == e.OVER:
        return (-2 if s.winner == player else -1), 0
    mask = np.empty(e.N_ACTIONS, np.int8)
    e.legal_mask(s, mask)
    for a in range(e.A_CLAIM):
        if mask[a] and a != e.A_SCOUT:
            then = _then(tables, d, a, player)
            if then >= 0:
                return a, then
    return -1, 0


@njit(cache=True)
def _then(tables, d, a, player):
    """Where the card lifted by ``a`` must go for ``player`` to win at once, 0 if none is lifted.

    -1 if ``a`` does not win. ``tables[d + 1]`` or, after lifting, ``tables[d + 2]`` has the end.
    """
    tables[d + 1] = tables[d]
    t = tables[d + 1]
    e.apply(t, a)
    if t.phase != e.REDEPLOY_TO and t.phase != e.TRAITOR_TO:
        ft.auto_claim(t)
        return 0 if t.phase == e.OVER and t.winner == player else -1
    mask = np.empty(e.N_ACTIONS, np.int8)
    e.legal_mask(t, mask)
    for b in range(e.A_PLACE, e.A_DISCARD + 1):
        if not mask[b]:
            continue
        tables[d + 2] = t
        u = tables[d + 2]
        e.apply(u, b)
        ft.auto_claim(u)
        if u.phase == e.OVER and u.winner == player:
            return b
    return -1


@njit(cache=True)
def _only(s, player, card):
    """Give ``player`` this one card (-1 for none) and the turn."""
    for c in range(N_CARDS):
        s.hand[player, c] = 0
    if card >= 0:
        s.hand[player, card] = 1
    s.hand_n[:] = MANY
    s.turn, s.phase, s.passes = player, e.PLAY, 0


@njit(cache=True)
def _still_wins(tables, d, me):
    """``me`` to play in ``tables[d]`` with the hand kept in ``tables[0]``: is there a win?"""
    s = tables[d]
    if s.phase == e.OVER:
        return s.winner == me
    for c in range(N_CARDS):
        s.hand[me, c] = tables[0].hand[me, c]
    s.hand_n[:] = MANY
    s.turn, s.phase, s.passes = me, e.PLAY, 0
    return win_now(tables, d, me)[0] != -1


@njit(cache=True)
def _sort_replies(tables, me, unseen, has_troops, stops, wins):
    """After my move in ``tables[0]``: which cards stop my win next turn, and which win for them?

    Returns whether I win if they play nothing at all, whether they do, and whether playing
    nothing is out of the question.
    """
    opp = 1 - me
    tables[1] = tables[0]
    _only(tables[1], opp, -1)
    ft.auto_claim(tables[1])
    if tables[1].phase == e.OVER:
        return False, True, False
    mine, theirs = _still_wins(tables, 1, me), False
    # Someone with a Troop card to play must play one. That can help me: it may prove a claim.
    forced = False
    for f in range(e.N_FLAGS):
        forced |= has_troops and e.is_open(tables[0], opp, f)
    hopeful = _could_win(tables[0], opp, 1)
    if not mine and not hopeful and not (forced and _could_win(tables[0], me, 1)):
        return mine, theirs, False
    mask = np.empty(e.N_ACTIONS, np.int8)
    for card in range(N_CARDS):
        if not unseen[card]:
            continue
        tables[1] = tables[0]
        _only(tables[1], opp, card)
        e.legal_mask(tables[1], mask)
        for a in range(e.A_CLAIM):
            if not mask[a]:
                continue
            if a == e.A_SCOUT:  # leaves the table as it is, like a pass
                stops[card] = not mine
                continue
            if hopeful and not wins[card] and _then(tables, 1, a, opp) >= 0:
                wins[card] = stops[card] = 1
            if (mine or forced) and not stops[card] and _stops(tables, a, me):
                stops[card] = 1
            if stops[card] and (wins[card] or not hopeful):
                break
    return mine, theirs, forced


@njit(cache=True)
def _stops(tables, a, me):
    """Does the opponent's reply ``a`` in ``tables[1]`` leave me without a win next turn?"""
    tables[2] = tables[1]
    t = tables[2]
    e.apply(t, a)
    if t.phase != e.REDEPLOY_TO and t.phase != e.TRAITOR_TO:
        ft.auto_claim(t)
        return not _still_wins(tables, 2, me)
    mask = np.empty(e.N_ACTIONS, np.int8)
    e.legal_mask(t, mask)
    for b in range(e.A_PLACE, e.A_DISCARD + 1):
        if mask[b]:
            tables[3] = t
            e.apply(tables[3], b)
            ft.auto_claim(tables[3])
            if not _still_wins(tables, 3, me):
                return True
    return False


@dataclass(frozen=True)
class Count:
    """What the next two turns hold, over every hand the opponent could have."""

    hands: int  # possible hands
    wins: int  # hands against which I win next turn, whatever they reply
    loses: int  # hands that let them win at once
    plan: tuple[dict, ...] = ()  # how I win if they leave things alone: a play and the claims

    @property
    def least(self) -> float:
        """My chance of winning is at least this, if every hand is as likely."""
        return self.wins / self.hands

    @property
    def most(self) -> float:
        """And no more than this against someone who sees a win when they have one."""
        return 1 - self.loses / self.hands

    @property
    def certain(self) -> bool:
        return self.wins == self.hands


def near(s, me: int) -> bool:
    """Might ``me``, who is to play, win next turn at the latest?"""
    return _could_win(s, me, 2)


def count(after, me: int) -> Count | None:
    """Count hands after a move by ``me`` led to ``after``. None if nobody is that close."""
    opp = 1 - me
    if after.phase == e.OVER:
        return Count(1, 1, 0) if after.winner == me else None
    if not (_could_win(after, me, 1) or _could_win(after, opp, 1)):
        return None
    known = [int(k) for k in after.known_top[me]]
    unseen = np.ones(N_CARDS, np.int8)
    unseen[after.side[after.side >= 0]] = 0
    unseen[after.discard[: after.discard_n]] = 0
    unseen[after.hand[me] == 1] = 0
    for card, on in ((FOG, after.fog), (MUD, after.mud)):
        if (on != e.NOBODY).any():
            unseen[card] = 0
    for d in range(2):
        top = int(after.deck_n[d])
        unseen[after.deck[d, top - known[d] : top]] = 0
    tables = e.new_states(8)
    tables[0] = after
    stops, wins = np.zeros((2, N_CARDS), np.int8)
    kinds = slice(0, N_TROOPS), slice(N_TROOPS, N_CARDS)
    held = [int(after.hand[opp, k].sum()) for k in kinds]
    pool = [int(unseen[k].sum()) for k in kinds]

    def without(cards) -> int:
        """Possible hands that hold none of these."""
        left = [n - int(cards[k].sum()) for n, k in zip(pool, kinds, strict=True)]
        return comb(left[0], held[0]) * comb(left[1], held[1])

    mine, theirs, forced = _sort_replies(tables, me, unseen, held[0] > 0, stops, wins)
    total = without(np.zeros(N_CARDS, np.int8))
    if theirs:
        return Count(total, 0, total)
    won = without(stops) if mine or (forced and _could_win(after, me, 1)) else 0
    lost = total - without(wins)
    if not won and not lost:
        return None
    return Count(total, won, lost, _plan(after, me) if mine and won else ())


def _plan(after, me: int) -> tuple[dict, ...]:
    """My winning turn if the opponent leaves things alone."""
    tables = e.new_states(8)
    tables[0] = tables[1] = after
    _only(tables[1], 1 - me, -1)
    ft.auto_claim(tables[1])
    tables[1].hand[me] = after.hand[me]
    tables[1].turn = me
    (action, place), end, steps = win_now(tables, 1, me), 1, []
    if action >= 0:
        steps = [describe_action(tables[1], action)]
        _then(tables, 1, action, me)  # leaves the end on the tables
        end = 2
        if place:
            steps.append(describe_action(tables[2], place))
            end = 3
    won = np.flatnonzero((tables[end].claimed == me) & (after.claimed != me))
    return tuple(steps + [{"kind": "claim", "flag": int(f)} for f in won])


__all__ = ["Count", "count", "near", "win_now"]
