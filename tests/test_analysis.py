import itertools

import numpy as np

from battleline import Game
from battleline import engine as e
from battleline.ai.analysis import Analyst, Option, Verdict, shuffle_decks
from battleline.ai.bot import analyst
from battleline.cards import N_CARDS
from tests.test_search import positions, shuffle_hidden


def test_grades_ignore_what_the_player_could_not_see():
    rng = np.random.default_rng(3)
    mask = np.zeros(e.N_ACTIONS, np.int8)
    judged = 0
    for s in positions(12, seed=5):
        e.legal_mask(s, mask)
        action = int(rng.choice(np.flatnonzero(mask)))
        verdict = analyst().judge(s, action, seed=1)
        assert analyst().judge(shuffle_hidden(s, int(s.turn), rng), action, seed=1) == verdict
        judged += verdict is not None
    assert judged > 5


def test_face_up_deals_only_reorder_the_unseen_part_of_the_decks():
    rng = np.random.default_rng(0)
    for s in positions(30, seed=2):
        t = s.copy()
        shuffle_decks(t, rng.random(N_CARDS))
        for d in range(2):
            n = int(s.deck_n[d])
            free = n - int(s.known_top[:, d].max())
            assert sorted(t.deck[d, :free]) == sorted(s.deck[d, :free])
            assert (t.deck[d, free:] == s.deck[d, free:]).all()
        t.deck[:] = s.deck
        assert t.tobytes() == s.tobytes()


def test_both_players_chances_add_up_to_one():
    for s in positions(6, seed=9):
        assert abs(analyst().chance(s, 0) + analyst().chance(s, 1) - 1) < 1e-9


def test_a_finished_game_is_certain():
    game = Game()
    game.forfeit(0)
    assert analyst().chance(game.state, 0) == 0
    assert analyst().chance(game.state, 1) == 1


def test_drawing_instead_of_claiming_the_winning_flag_is_a_blunder():
    game = Game(order=list(range(N_CARDS)))
    s = game.state
    s.claimed[[0, 1]] = 0
    s.claimed[[5, 6]] = 1
    for player, flag, cards in ((0, 2, [57, 58, 59]), (1, 7, [47, 48, 49])):  # both unbeatable
        s.side[player, flag, :3] = cards
        s.side_n[player, flag] = 3
        s.last_card[flag] = player
    s.phase, s.turn = e.DRAW, 0
    hands = [1, 12, 23, 34, 45, 50], [0, 11, 22, 33, 44, 51, 6]
    s.hand[:] = 0
    s.hand[0, hands[0]] = s.hand[1, hands[1]] = 1
    s.hand_n[:] = 6, 7
    used = {*hands[0], *hands[1], 57, 58, 59, 47, 48, 49}
    rest = [card for card in range(60) if card not in used]
    s.deck[0] = -1
    s.deck[0, : len(rest)] = rest
    s.deck_n[0] = len(rest)

    verdict = analyst().judge(s, e.A_DECK)  # the opponent claims Flag 8 next and wins
    assert verdict.grade == "blunder"
    assert verdict.loss == 1
    assert verdict.better == [{"kind": "claim", "flag": 2}]
    assert analyst().judge(s, e.A_CLAIM + 2) is None
    assert analyst().chance(s, 0, first=e.A_CLAIM + 2) == 1


def test_luck_evens_out_over_the_cards_that_could_have_come():
    uneven = 0
    draws = (
        (s, d, int(s.deck_n[d]))
        for s in positions(80, seed=4)
        for d in range(2)
        if s.phase == e.DRAW and 1 < s.deck_n[d] < 30 and not s.known_top[:, d].max()
    )
    for s, d, n in itertools.islice(draws, 6):
        each = []
        for i in range(n):
            t = s.copy()
            t.deck[d, [i, n - 1]] = s.deck[d, [n - 1, i]]
            each.append(analyst().luck(t, e.A_DECK + d))
        assert abs(sum(each)) < 1e-4
        uneven += len(set(each)) > 1
    assert uneven > 3


def test_a_card_put_back_with_scout_is_not_luck():
    s = next(s for s in positions(300, seed=6) if s.known_top[:, 0].max() and s.phase != e.OVER)
    assert analyst().luck(s, e.A_DECK) == 0


def test_only_draws_are_lucky():
    game = Game()
    assert analyst().luck(game.state, game.view(0)["legal"][0]["id"]) is None


def test_options_are_ranked_and_agree_with_the_verdict():
    judged = 0
    mask = np.zeros(e.N_ACTIONS, np.int8)
    for s in positions(6, seed=11):
        e.legal_mask(s, mask)
        verdict = analyst().judge(s, int(np.flatnonzero(mask)[0]), seed=2)
        if not verdict or not verdict.options:
            continue
        judged += 1
        losses = [o.loss for o in verdict.options]
        assert losses == sorted(losses)
        assert losses[0] == 0
        assert [o.loss for o in verdict.options if o.played] == [verdict.loss]
        assert all(len(o.why) <= 2 for o in verdict.options)
        assert 0 <= verdict.chance <= 1
    assert judged > 2


def test_the_only_move_leaves_every_other_far_behind():
    def verdict(*losses, played=0):
        options = tuple(Option([], loss, i == played) for i, loss in enumerate(losses))
        return Verdict(
            "best" if losses[played] == 0 else "mistake", losses[played], [], 0, 0.5, options
        )

    assert verdict(0, 0.1, 0.3).only
    assert not verdict(0, 0.09, 0.3).only
    assert not verdict(0, 0.1, 0.3, played=1).only
    assert not verdict(0).only


def test_a_strong_preference_cannot_hide_a_clearly_better_action(monkeypatch):
    chances = {0: 0.5, 1: 0.53, 2: 0.4}
    monkeypatch.setattr(
        Analyst, "_results", lambda self, state, action, luck: np.full(len(luck), chances[action])
    )
    ids, logits = np.arange(3), np.array([20.0, 0.0, 5.0])
    pick = analyst()._pick(None, ids, logits, ids, np.random.default_rng(0))
    assert pick[0] == 1
    np.testing.assert_allclose(pick[1], [0.03, 0, 0.13])


def test_a_suggestion_names_the_flags_it_wins():
    mask = np.zeros(e.N_ACTIONS, np.int8)
    winning = 0
    for s in positions(150, seed=8):
        if s.phase != e.PLAY:
            continue
        e.legal_mask(s, mask)
        for action in np.flatnonzero(mask[: e.A_TACTIC]):
            t = s.copy()
            e.apply(t, int(action))
            named = [step["flag"] for step in analyst()._line(s, int(action))[0][1:]]
            if t.phase == e.OVER:
                continue
            legal = np.zeros(e.N_ACTIONS, np.int8)
            e.legal_mask(t, legal)
            can_claim = np.flatnonzero(legal[e.A_CLAIM : e.A_CLAIM + e.N_FLAGS]).tolist()
            assert set(named) >= set(can_claim)
            assert bool(named) == bool(can_claim)
            winning += bool(named)
    assert winning > 3
