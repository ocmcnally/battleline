"""One test per rule, in rulebook order."""

import random

import pytest

from battleline import Game, IllegalAction
from battleline import engine as e
from battleline.cards import N_CARDS


def can_claim(table, flag=0):
    return bool(table.legal("claim", flag=flag))


# ── Preparation and turn order ───────────────────────────────────────────────


def test_deal():
    game = Game()
    view = game.view(0)
    assert len(view["hand"]) == 7
    assert view["opp_hand"] == {"troops": 7, "tactics": 0}  # only Troops are dealt
    assert view["decks"] == {"troops": 46, "tactics": 10}


def test_turn_is_play_then_draw_then_opponent(table):
    table.hand(0, *[f"red-{v}" for v in range(1, 8)])
    table.do("play", card="red-1", flag=0)
    assert table.game.phase == "draw" and table.game.turn == 0
    table.do("draw", deck="tactics")
    assert table.game.turn == 1
    assert table.s.hand_n[0] == 7


def test_play_continues_without_drawing_when_decks_are_empty(table):
    table.hand(0, "red-1", "red-2")
    table.deck("troops")
    table.deck("tactics")
    table.do("play", card="red-1", flag=0)
    assert table.game.turn == 1


def test_three_slots_per_side(table):
    table.lay(0, 0, "red-1", "red-2", "blue-9")
    table.hand(0, "red-5")
    assert not table.legal("play", flag=0)
    assert len(table.legal("play")) == 8


def test_cannot_act_out_of_turn(table):
    with pytest.raises(IllegalAction):
        table.game.play(1, table.game.legal_actions()[0])


# ── Passing ──────────────────────────────────────────────────────────────────


def test_no_passing_with_a_playable_troop(table):
    table.hand(0, "red-1", "fog")
    assert not table.legal("pass")


def test_may_pass_or_play_tactics_with_only_tactics_in_hand(table):
    table.hand(0, "fog", "mud")
    assert table.legal("pass") and table.legal("play", card="fog")


def test_may_pass_when_every_slot_is_full(table):
    deck = [f"{c}-{v}" for c in ("red", "blue", "green") for v in range(1, 10)]
    for f in range(9):
        table.lay(0, f, *deck[f * 3 : f * 3 + 3])
    table.hand(0, "yellow-1")
    assert table.legal("pass") and not table.legal("play")


# ── Claiming Flags ───────────────────────────────────────────────────────────


def test_claiming_is_a_choice_made_before_drawing(table):
    table.lay(0, 0, "red-10", "red-9")
    table.hand(0, "red-8", "blue-1")
    assert not table.legal("claim")
    table.do("play", card="red-8", flag=0)
    assert table.s.claimed[0] == e.NOBODY  # nothing is claimed automatically
    table.do("claim", flag=0)
    assert table.s.claimed[0] == 0
    table.do("draw", deck="troops")


def test_may_claim_before_playing(table):
    table.lay(0, 0, "red-10", "red-9", "red-8")
    table.hand(0, "blue-1")
    assert can_claim(table)


def test_cannot_claim_for_the_opponent(table):
    table.lay(1, 0, "red-10", "red-9", "red-8")
    assert not table.legal("claim")


def test_needs_a_completed_formation(table):
    table.lay(0, 0, "red-10", "red-9")
    table.lay(1, 0, "blue-1", "green-1", "yellow-5")
    assert not can_claim(table)


def test_rulebook_proof_example(table):
    # Red 4-5-3 beats a lone Blue 8 only once Blue 7 and Blue 10 have been played.
    table.lay(0, 0, "red-4", "red-5", "red-3")
    table.lay(1, 0, "blue-8")
    assert not can_claim(table)
    table.lay(1, 3, "blue-7")
    assert not can_claim(table)
    table.lay(1, 4, "blue-10")
    assert can_claim(table)


def test_rulebook_phalanx_example(table):
    table.lay(0, 0, "yellow-2", "red-2", "green-2")
    table.lay(1, 0, "red-7", "green-6")
    assert can_claim(table)


def test_own_hand_proves_nothing(table):
    table.lay(0, 0, "red-4", "red-5", "red-3")
    table.lay(1, 0, "blue-8")
    table.hand(0, "blue-7", "blue-10")
    assert not can_claim(table)


def test_discards_are_open_information(table):
    table.lay(0, 0, "red-4", "red-5", "red-3")
    table.lay(1, 0, "blue-8")
    table.discard("blue-7", "blue-10")
    assert can_claim(table)


def test_unplayed_tactics_cannot_prevent_a_claim(table):
    table.lay(0, 0, "red-4", "red-5", "red-3")
    table.lay(1, 0, "blue-8", "green-7")
    table.hand(1, "alexander", "fog", "mud")
    assert can_claim(table)


def test_wild_cards_already_played_do_count(table):
    table.lay(0, 0, "red-4", "red-5", "red-3")
    table.lay(1, 0, "blue-8", "alexander")
    assert not can_claim(table)


def test_tie_goes_to_whoever_finished_first(table):
    table.lay(0, 0, "yellow-7", "blue-2", "green-1")
    table.lay(1, 0, "yellow-3", "blue-3", "green-4")
    assert can_claim(table)  # seat 1 played the last card and loses the tie
    table.lay(1, 1, "yellow-8", "blue-9", "green-1")
    table.lay(0, 1, "orange-8", "red-9", "purple-1")
    assert not can_claim(table, 1)


def test_incomplete_side_loses_a_possible_tie(table):
    table.lay(0, 0, "red-10", "red-9", "red-8")
    assert can_claim(table)  # Blue 10-9-8 could still tie, but it would finish last


def test_claimed_flags_are_locked(table):
    table.lay(0, 0, "red-10", "red-9", "red-8")
    table.lay(1, 0, "blue-1")
    table.hand(0, "deserter", "traitor", "fog", "blue-2")
    table.do("claim", flag=0)
    for kind in ("play", "deserter", "traitor"):
        assert not table.legal(kind, flag=0)


def test_advanced_rule_claims_only_at_the_start_of_a_turn(advanced_table):
    t = advanced_table
    t.lay(0, 0, "red-10", "red-9")
    t.hand(0, "red-8", "blue-1", "blue-2")
    t.hand(1, "green-1")
    t.do("play", card="red-8", flag=0)
    assert not t.legal("claim")
    t.do("draw", deck="troops")
    t.do("play", card="green-1", flag=5)
    t.do("draw", deck="troops")
    t.do("claim", flag=0)
    assert t.s.claimed[0] == 0 and t.game.phase == "play"


# ── Tactics cards ────────────────────────────────────────────────────────────


def test_never_more_than_one_tactic_ahead(table):
    table.hand(0, "fog", "mud", "red-1")
    table.s.tactics_played[:] = (1, 0)
    assert not table.legal("play", card="fog")
    table.s.tactics_played[:] = (1, 1)
    assert table.legal("play", card="fog")


def test_second_leader_is_unplayable(table):
    table.hand(0, "alexander", "darius", "red-1")
    table.do("play", card="alexander", flag=0)
    table.s.phase, table.s.turn = e.PLAY, 0
    table.s.tactics_played[:] = (1, 1)
    assert not table.legal("play", card="darius")


def test_mud_makes_a_full_side_incomplete(table):
    table.lay(0, 0, "red-10", "red-9", "red-8")
    table.hand(0, "red-7", "blue-1")
    assert can_claim(table)
    table.lay(1, 0, "mud")
    assert not can_claim(table)
    table.do("play", card="red-7", flag=0)
    assert can_claim(table)


def test_fog_compares_totals(table):
    table.lay(0, 0, "red-1", "red-2", "red-3")
    table.lay(1, 0, "blue-10", "green-9", "yellow-4")
    assert can_claim(table)
    table.lay(1, 0, "fog")
    assert not can_claim(table)


def test_scout_draws_three_and_returns_two_to_their_own_decks(table):
    table.hand(0, "scout", *[f"red-{v}" for v in range(1, 7)])
    table.deck("troops", "blue-1", "blue-2")
    table.deck("tactics", "mud", "fog")
    table.do("scout")
    table.do("draw", deck="troops")
    table.do("draw", deck="tactics")
    table.do("draw", deck="troops")
    assert table.s.hand_n[0] == 9
    table.do("return", card="fog")
    table.do("return", card="red-1")  # any two cards from the hand, not just new ones
    view = table.game.view(0)
    assert view["decks"] == {"troops": 1, "tactics": 2}
    assert view["known_top"] == {"troops": ["red-1"], "tactics": ["fog"]}
    assert table.game.view(1)["known_top"] == {"troops": [], "tactics": []}
    assert table.game.turn == 1 and table.s.hand_n[0] == 7  # Scout replaces the normal draw


def test_redeploy_moves_or_discards_an_own_card(table):
    table.lay(0, 0, "red-1", "alexander")
    table.lay(0, 1, "blue-1", "blue-2", "blue-3")
    table.hand(0, "redeploy", "green-1")
    assert {a["target"] for a in table.legal("redeploy", flag=0)} == {"red-1", "alexander"}
    table.do("redeploy", target="alexander", flag=0)
    assert not table.legal("place", flag=0)  # "another" slot
    assert not table.legal("place", flag=1)  # full
    assert table.legal("discard")
    table.do("place", flag=2)
    assert table.game.view(0)["flags"][2]["mine"]["cards"] == ["alexander"]


def test_deserter_discards_onto_the_opponents_side(table):
    table.lay(1, 0, "red-1", "darius")
    table.hand(0, "deserter", "green-1")
    table.do("deserter", target="darius")
    view = table.game.view(0)
    assert view["flags"][0]["theirs"]["cards"] == ["red-1"]
    assert view["discards"] == {"mine": ["deserter"], "theirs": ["darius"]}


def test_guile_cards_can_remove_fog_and_mud(table):
    table.lay(1, 0, "fog")
    table.lay(0, 1, "mud")
    table.hand(0, "deserter", "redeploy", "green-1")
    assert [a["flag"] for a in table.legal("deserter", target="fog")] == [0]
    assert not table.legal("deserter", target="mud")  # it lies on the player's own side
    table.do("redeploy", target="mud")
    table.do("place", flag=4)
    assert table.s.mud[1] == e.NOBODY and table.s.mud[4] == 0


def test_traitor_takes_troops_but_not_tactics(table):
    table.lay(1, 0, "red-1", "darius", "fog")
    table.hand(0, "traitor", "green-1")
    assert [a["target"] for a in table.legal("traitor")] == ["red-1"]
    table.do("traitor", target="red-1")
    table.do("place", flag=0)
    view = table.game.view(0)
    assert view["flags"][0]["mine"]["cards"] == ["red-1"]
    assert view["flags"][0]["theirs"]["cards"] == ["darius"]


def test_best_three_count_when_mud_leaves_four_cards(table):
    table.lay(1, 0, "mud")
    table.lay(0, 0, "red-1", "red-8", "red-9", "red-10")
    table.s.mud[0] = e.NOBODY
    assert table.game.view(0)["flags"][0]["mine"]["formation"] == {"name": "Wedge", "total": 27}
    assert not table.legal("play", flag=0)


# ── Game end ─────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("held", "last", "wins"),
    [((0, 1), 2, True), ((0, 1), 3, False), ((0, 2, 4, 6), 8, True), ((0, 2, 4), 6, False)],
)
def test_breakthrough_and_envelopment(table, held, last, wins):
    table.s.claimed[list(held)] = 0
    table.lay(0, last, "red-10", "red-9", "red-8")
    table.do("claim", flag=last)
    assert table.game.over is wins
    assert table.game.winner == (0 if wins else None)


# ── Whole games ──────────────────────────────────────────────────────────────


@pytest.mark.parametrize("seed", range(12))
def test_random_games_keep_every_card_accounted_for(seed):
    rng = random.Random(seed)
    game = Game(order=rng.sample(range(N_CARDS), N_CARDS), first=seed % 2, advanced=seed % 3 == 0)
    s = game.state
    while not game.over:
        cards = [c for p in (0, 1) for c in range(N_CARDS) if s.hand[p, c]]
        cards += [c for d in (0, 1) for c in s.deck[d, : s.deck_n[d]]]
        cards += [c for p in (0, 1) for f in range(9) for c in s.side[p, f, : s.side_n[p, f]]]
        cards += list(s.discard[: s.discard_n]) + ([s.held] if s.held >= 0 else [])
        cards += [64] * int((s.fog >= 0).sum()) + [65] * int((s.mud >= 0).sum())
        assert sorted(cards) == list(range(N_CARDS))
        assert abs(int(s.tactics_played[0]) - int(s.tactics_played[1])) <= 1
        game.play(game.turn, rng.choice(game.legal_actions()))
    again = Game.from_record(game.record())
    assert again.view(0) == game.view(0) and again.view(1) == game.view(1)


def test_views_hide_what_the_opponent_drew(table):
    table.hand(0, "red-1")
    table.do("play", card="red-1", flag=0)
    drawn = table.do("draw", deck="troops")
    assert "card" in drawn.seen_by(0) and "card" not in drawn.seen_by(1)


# ── Nobody can move ──────────────────────────────────────────────────────────


@pytest.fixture
def last_flag(table):
    """One Flag left. Seat 1 is full there but can't prove it; seat 0 holds only Tactics cards."""
    table.s.claimed[:] = (1, 1, 0, 0, 1, 1, 0, 0, e.NOBODY)
    table.lay(0, 8, "orange-10")
    table.lay(1, 8, "red-1", "blue-2", "green-5")
    table.hand(0, "mud")
    table.hand(1, "yellow-1")
    table.deck("troops")
    table.deck("tactics")
    return table


def test_passing_with_a_playable_tactic_does_not_end_the_game(last_flag):
    last_flag.do("pass")  # allowed: "he may pass or play a Tactics card"
    last_flag.do("pass")
    assert not last_flag.game.over
    last_flag.do("play", card="mud", flag=8)
    assert last_flag.legal("play", card="yellow-1", flag=8)  # and it was worth waiting


def test_dead_draw_when_neither_player_can_ever_do_anything(last_flag):
    last_flag.s.tactics_played[:] = (1, 0)
    last_flag.do("pass")
    assert not last_flag.game.over
    last_flag.do("pass")
    assert last_flag.game.over and last_flag.game.winner is None
    assert last_flag.game.view(0)["drawn_game"]
