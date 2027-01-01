"""Explanations must be facts, so each is checked against the rules worked through the long way."""

import itertools

import numpy as np

from battleline import engine as e
from battleline.ai.bot import analyst
from battleline.ai.explain import Move, compare, held_chance, survey
from battleline.cards import N_TROOPS, NO_CARD, parse
from tests.test_search import positions


def table(mine, theirs, hand, opp_hand, *, claimed=(), last=0, deck=()):
    """Seat 0 to play. Sides are ``{flag: "red-1 red-2"}``, with Flags counted from 1."""
    s = e.new_states(1)[0]
    e.deal(s, np.arange(70), 0, 0)
    s.hand[:] = 0
    s.deck[:] = NO_CARD
    for p, sides in enumerate((mine, theirs)):
        for flag, cards in sides.items():
            cards = [parse(c) for c in cards.split()]
            s.side[p, flag - 1, : len(cards)] = cards
            s.side_n[p, flag - 1] = len(cards)
            s.last_card[flag - 1] = last
    for p, cards in enumerate((hand, opp_hand)):
        s.hand[p, [parse(c) for c in cards.split()]] = 1
        s.hand_n[p] = len(cards.split())
    for flag, player in dict(claimed).items():
        s.claimed[flag - 1] = player
    seen = set(np.flatnonzero(s.hand.sum(axis=0))) | set(s.side[s.side >= 0].tolist())
    deck = [c for c in range(N_TROOPS) if c not in seen][: deck or 5]
    s.deck[0, : len(deck)] = deck
    s.deck_n[:] = len(deck), 0
    return s


def play(card, flag):
    return parse(card) * e.N_FLAGS + flag - 1


def explained(s, x, y, **kw):
    me = int(s.turn)
    moves = []
    for loss, action in ((0.0, x), (0.2, y)):
        after = analyst()._line(s, action)[1]
        moves.append(Move(action, after, loss, survey(after, me)))
    return compare(s, survey(s, me), *moves, **kw)


def the_owners_game():
    """Yellow 8 at Flag 3 was far better than purple 2 at Flag 1. Why?"""
    s = table(
        {1: "red-2 blue-2", 2: "purple-4 yellow-4 red-4", 3: "blue-7 purple-7",
         4: "red-10 orange-10", 5: "orange-8 orange-7 orange-6",
         6: "green-9 green-10", 7: "red-7 red-6 red-5",
         8: "green-3 green-1", 9: "orange-5 orange-1"},
        {1: "orange-4 orange-2", 2: "blue-6 blue-10 blue-4", 3: "red-1 purple-1",
         4: "purple-8 purple-10 purple-6", 5: "yellow-6 yellow-5 yellow-7",
         6: "yellow-2 yellow-3 yellow-10", 7: "green-7 green-6 green-8",
         8: "blue-8 red-8", 9: "green-5"},
        "yellow-1 yellow-8 blue-1 blue-9 purple-2 darius shield_bearers",
        "red-3 yellow-9 green-2 green-4 blue-5 purple-5 alexander",
        claimed={2: 0, 5: 0, 4: 1, 7: 1},
    )  # fmt: skip
    s.tactics_played[1] = 1
    return s


def test_the_owners_question_has_an_answer():
    s = the_owners_game()
    assert explained(s, play("yellow-8", 3), play("purple-2", 1)) == [
        {
            "kind": "safe",
            "flag": 2,
            "formation": "Host",
            "held": ["yellow-1", "blue-1"],
            "tactics": 0.0,
        },
        {"kind": "prepares", "flag": 7, "cards": ["purple-2"], "card": "yellow-8"},
    ]  # fmt: skip


def test_a_formation_one_card_beats_names_it_and_how_likely_it_is():
    s = the_owners_game()
    a = survey(analyst()._line(s, play("purple-2", 1))[1], 0)
    assert np.flatnonzero(a.beats[0]).tolist() == [parse("orange-3")]
    assert held_chance(s, 0, np.array([parse("orange-3")])) == 6 / 11


def test_winning_is_all_there_is_to_say():
    s = table({1: "red-8 red-9"}, {1: "blue-1 green-2"}, "red-10 red-1", "blue-2",
              claimed={2: 0, 3: 0})  # fmt: skip
    assert explained(s, play("red-10", 1), play("red-1", 5)) == [{"kind": "wins", "how": "row"}]
    s.claimed[:] = [-1, 0, -1, 0, 0, -1, 0, -1, 1]
    assert explained(s, play("red-10", 1), play("red-1", 6)) == [{"kind": "wins", "how": "five"}]


def _proven(s, player, flag):
    found = np.empty(e.N_FLAGS, np.int8)
    e.claimable(s, player, found)
    return bool(found[flag])


def test_what_is_settled_agrees_with_trying_every_card():
    """A side is safe if they lose with every completion they could have, and lost if we do."""
    safe = lost = 0
    for s in positions(200, seed=21):
        if s.phase == e.OVER or s.held >= 0:
            continue
        me = int(s.turn)
        a = survey(s, me)
        unseen = np.empty(N_TROOPS, np.int8)
        e.unseen_troops(s, unseen)
        for f in np.flatnonzero(s.claimed == e.NOBODY):
            size = int(e.slots(s, f))
            for player, answer in ((me, a.safe[f]), (1 - me, a.lost[f])):
                other = 1 - player
                need = size - int(s.side_n[other, f])
                if s.side_n[player, f] < size or need > 2:
                    continue
                # What I can't have is what I see; what they can't have is also what I hold.
                pool = np.flatnonzero(unseen if other == me else unseen & (s.hand[me, :60] == 0))
                beaten = False
                for cards in itertools.combinations(pool, max(need, 0)):
                    t = s.copy()
                    n = int(t.side_n[other, f])
                    t.side[other, f, n : n + len(cards)] = cards
                    t.side_n[other, f] += len(cards)
                    if cards:
                        t.last_card[f] = other
                    if not _proven(t, player, f):
                        beaten = True
                        break
                assert answer == (not beaten)
                safe += player == me and answer
                lost += player != me and answer
    assert safe > 20 and lost > 20


def test_cards_that_claim_next_turn_are_found_by_playing_them():
    ready = exposed = 0
    for s in positions(60, seed=22):
        if s.phase == e.OVER or s.held >= 0:
            continue
        me = int(s.turn)
        a = survey(s, me)
        unseen = np.empty(N_TROOPS, np.int8)
        e.unseen_troops(s, unseen)
        for player, answer in ((me, a.ready), (1 - me, a.exposed)):
            cards = np.flatnonzero(s.hand[me, :N_TROOPS]) if player == me else [
                c for c in range(N_TROOPS) if unseen[c] and not s.hand[me, c]
            ]  # fmt: skip
            for c in cards:
                for f in np.flatnonzero(s.claimed == e.NOBODY):
                    if s.side_n[player, f] != e.slots(s, f) - 1:
                        continue
                    t = s.copy()
                    t.turn, t.phase = player, e.PLAY
                    if not t.hand[player, c]:
                        t.hand[player, c] = 1
                        t.hand_n[player] += 1
                    e.apply(t, int(c) * e.N_FLAGS + int(f))
                    claims = _proven(t, player, f)
                    if player != me:
                        assert bool(answer[f, c]) == claims
                        exposed += claims
                    elif claims:
                        assert answer[f, c]
                        ready += 1
    assert ready > 20 and exposed > 20


def test_tactics_cards_count_towards_what_the_opponent_could_claim():
    s = table({1: "red-2 blue-2 green-9", 2: "yellow-1"}, {1: "blue-8 red-8", 2: "green-1 green-2"},
              "purple-1 orange-1", "darius purple-4", last=1)  # fmt: skip
    s.deck[1, :3] = [parse(c) for c in ("fog", "deserter", "scout")]
    s.deck_n[1] = 3
    a = survey(s, 0)
    leader = [parse("alexander"), parse("darius")]
    assert a.exposed[0, leader].all()  # a wild card completes their side
    assert not a.exposed[0, parse("scout")]
    assert held_chance(s, 0, np.array(leader[1:])) == 1 / 4  # they hold one of four
    s.tactics_played[1] = 1  # one ahead, so they may not play any
    assert not survey(s, 0).exposed[:, N_TROOPS:].any()


def test_the_chance_of_a_card_counts_hands():
    s = the_owners_game()
    hidden = sorted({*np.flatnonzero(s.hand[1, :N_TROOPS]).tolist(), *s.deck[0, :5].tolist()})
    wanted = np.array([hidden[0], hidden[4]])
    hands = list(itertools.combinations(hidden, int(s.hand[1, :N_TROOPS].sum())))
    share = sum(bool({*wanted.tolist()} & set(h)) for h in hands) / len(hands)
    assert abs(held_chance(s, 0, wanted) - share) < 1e-12
    s.known_top[0, 0] = 1  # I put the top card there, so they can't hold it
    assert held_chance(s, 0, s.deck[0, 4:5]) == 0


def test_breaking_up_a_formation_says_what_is_left_of_it():
    s = table({}, {1: "blue-1 blue-2"}, "deserter green-1", "red-2", last=1)
    desert = e.A_DESERTER + 1  # blue 2, which can never come back
    assert explained(s, desert, play("green-1", 5))[0] == {
        "kind": "weakens", "flag": 0, "best": "Phalanx", "was": "Wedge",
    }  # fmt: skip


def test_counts_are_left_out_at_flags_the_moves_have_nothing_to_do_with():
    s = the_owners_game()
    ends = np.zeros((2, 300, e.N_FLAGS), np.int8)
    ends[1, :, 4] = 1  # Flag 5 is always won after one and never after the other
    assert not explained(s, play("blue-9", 9), play("blue-9", 6), counts=tuple(ends))
    ends[1, :, 8] = 1
    facts = explained(s, play("blue-9", 9), play("blue-9", 6), counts=tuple(ends))
    assert facts == [{"kind": "wins_flag", "flag": 8, "chance": 1.0, "instead": 0.0}]


def test_counts_only_speak_up_when_the_gap_is_large():
    s = the_owners_game()
    x, y = play("blue-9", 9), play("blue-9", 6)
    even = np.full((300, e.N_FLAGS), 1, np.int8)
    assert not any(f["kind"] == "wins_flag" for f in explained(s, x, y, counts=(even, even)))
