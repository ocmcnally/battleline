"""Counts are checked against playing out every hand, every reply and every answer in full."""

import itertools

import numpy as np
import pytest

from battleline import engine as e
from battleline._jit import JIT
from battleline.ai import features as ft
from battleline.ai.bot import Bot, analyst
from battleline.ai.endgame import count
from battleline.cards import N_CARDS, N_TROOPS
from battleline.game import Game
from tests.test_explain import play, table
from tests.test_search import positions


def turns(s, player):
    """Every table that ``player``'s turn can end in, claims being optional."""
    mask = np.zeros(e.N_ACTIONS, np.int8)
    stack, seen = [s], set()
    while stack:
        t = stack.pop()
        if t.phase == e.OVER or t.turn != player:
            yield t
            continue
        e.legal_mask(t, mask)
        for a in np.flatnonzero(mask).tolist():
            u = t.copy()
            e.apply(u, a)
            if u.tobytes() not in seen:
                seen.add(u.tobytes())
                stack.append(u)


def truth(after, me):
    """Hands, hands I beat next turn, and hands that beat me, one hand at a time."""
    opp = 1 - me
    pools = [
        [c for c in range(lo, hi) if after.hand[opp, c] or c in after.deck[d, : after.deck_n[d]]]
        for d, (lo, hi) in enumerate(((0, N_TROOPS), (N_TROOPS, N_CARDS)))
    ]
    held = [int(after.hand[opp, :N_TROOPS].sum()), int(after.hand[opp, N_TROOPS:].sum())]
    hands = wins = loses = 0
    for troops in itertools.combinations(pools[0], held[0]):
        for tactics in itertools.combinations(pools[1], held[1]):
            s = after.copy()
            s.hand[opp] = 0
            s.hand[opp, [*troops, *tactics]] = 1
            s.deck_n[:] = 0  # draws leave the table as it is
            s.turn, s.phase, s.passes = opp, e.PLAY, 0
            ends = list(turns(s, opp))
            hands += 1
            loses += any(t.phase == e.OVER and t.winner == opp for t in ends)
            wins += all(
                t.phase == e.OVER and t.winner == me
                or t.phase != e.OVER and any(u.winner == me for u in turns(t, me))
                for t in ends
            )  # fmt: skip
    return hands, wins, loses


def endings(count, seed):
    """Random tables with two or three cards in each hand and a few more unseen."""
    rng = np.random.default_rng(seed)
    for s in positions(count, seed=seed):
        if s.phase != e.PLAY or s.held >= 0:
            continue
        me = int(s.turn)
        s.known_top[:] = 0
        hidden = [np.flatnonzero(s.hand[p]) for p in range(2)] + [s.deck[s.deck >= 0]]
        hidden = rng.permutation(np.concatenate(hidden))
        troops, tactics = hidden[hidden < N_TROOPS], hidden[hidden >= N_TROOPS]
        if len(troops) < 6 or len(tactics) < 3:
            continue
        s.hand[:], s.deck[:] = 0, -1
        s.hand[me, [*troops[:2], *tactics[:1]]] = 1
        s.hand[1 - me, [troops[2], tactics[1]]] = 1
        s.hand_n[me], s.hand_n[1 - me] = 3, 2
        s.deck[0, :3], s.deck[1, 0] = troops[3:6], tactics[2]
        s.deck_n[:] = 3, 1
        for card in [*troops[6:], *tactics[3:]]:  # the rest lies face up
            s.discard[s.discard_n] = card
            s.discard_n += 1
        # One player has four Flags and the other two together, so that any may end the game.
        s.claimed[:] = [0, 0, -1, 0, 0, -1, 1, 1, -1] if me == 0 else [
            1, 1, -1, 1, 1, -1, 0, 0, -1
        ]  # fmt: skip
        s.tactics_played[:] = rng.integers(0, 2, 2)
        s.leader_played[:] = rng.integers(0, 2, 2)
        ft.auto_claim(s)
        if s.phase == e.PLAY:
            yield s, me


def test_counts_agree_with_playing_out_every_hand():
    near = stopped = lost = 0
    for s, me in endings(500, seed=31):
        found = count(s, me)
        hands, wins, loses = truth(s, me)
        if found is None:
            assert wins == loses == 0
            continue
        assert found.hands == hands
        assert found.loses == loses
        assert found.wins == wins
        near += wins > 0
        stopped += 0 < wins < hands
        lost += loses > 0
    assert near > 3 and stopped > 1 and lost > 3


def one_flag_short():
    """Seat 0 needs Flag 3. A finished Wedge there wins once red 10 can't be with the opponent."""
    s = table(
        {1: "green-8 green-9 green-10", 2: "purple-8 purple-9 purple-10", 3: "red-7 red-8"},
        {3: "red-9 yellow-9", 6: "blue-1 orange-5"},
        "red-6 blue-9 orange-2 orange-3", "blue-2 blue-3 blue-4",
        claimed={1: 0, 2: 0}, last=1, deck=60,
    )  # fmt: skip
    return s


def test_a_win_next_turn_whatever_they_hold_is_certain():
    s = one_flag_short()
    waiting = analyst()._line(s, play("orange-2", 7))[1]
    found = count(waiting, 0)
    assert found.certain and found.least == 1 and found.loses == 0
    assert [step["kind"] for step in found.plan] == ["play", "claim"]
    assert found.plan[-1]["flag"] == 2


def test_the_count_replaces_an_estimate_it_contradicts():
    s = one_flag_short()
    a = analyst()
    sure, spent = play("orange-2", 7), play("red-6", 8)  # the second gives the winning card away
    rng = np.random.default_rng(0)
    verdict = a._verdict(s, {spent: 0.0, sure: 0.3}, spent, 0.7, rng)
    assert verdict.certain and verdict.chance == 1
    assert verdict.loss >= 0.3 - 1e-9
    best = next(o for o in verdict.options if o.loss == 0 and o.why)
    assert best.why[0]["kind"] in ("forced", "wins")


def test_a_certain_win_is_found_among_moves_nobody_considered():
    s = one_flag_short()
    spent = play("blue-9", 3)  # completes Flag 3 with something weaker
    counts = analyst()._counts(s, {spent: 0.0})
    assert any(c.certain for a, c in counts.items() if a != spent)


def test_an_opponent_about_to_win_caps_the_chance():
    s = table({}, {1: "red-8 red-9 red-10", 2: "blue-8 blue-9 blue-10", 3: "green-9 green-10"},
              "orange-1 orange-2", "green-8 yellow-1",
              claimed={1: 1, 2: 1}, last=1, deck=60)  # fmt: skip
    found = count(analyst()._line(s, play("orange-1", 9))[1], 0)
    hidden = 2 + int(s.deck_n[0])
    assert found.hands == hidden * (hidden - 1) // 2
    assert found.wins == 0
    assert found.loses == hidden - 1  # every pair with green 8
    assert found.most == 1 - 2 / hidden


@pytest.mark.skipif(not JIT, reason="bots only count wins with compiled code")
def test_the_strongest_bot_takes_a_certain_win_its_network_never_considers(monkeypatch):
    bot = Bot("general", seed=0)
    s = one_flag_short()
    game = Game()
    game.state = s
    spent = play("blue-9", 3)
    monkeypatch.setattr(bot.search, "choose", lambda state, ids, logits: ids.tolist().index(spent))
    after = analyst()._line(s, bot.choose(game))[1]
    assert (after.phase == e.OVER and after.winner == 0) or count(after, 0).certain
