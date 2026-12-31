import json

import numpy as np
import pytest

from battleline import Game
from battleline import engine as e
from battleline.ai.bot import Bot
from battleline.cards import N_CARDS, TACTICS
from training import gather_statistics as stats


@pytest.fixture(scope="module")
def record():
    game, bot = (
        Game(order=np.random.default_rng(4).permutation(N_CARDS).tolist()),
        Bot("veteran", 4),
    )
    while not game.over:
        game.play(game.turn, bot.choose(game))
    return {"seed": 4, "order": game.order, "actions": game.actions}


def draws(record):
    game = Game(order=record["order"])
    for action in record["actions"]:
        if e.A_DECK <= action < e.A_RETURN and game.phase == "draw":
            yield game.state, action
        game.play(game.turn, action)


def test_imagined_draws_agree_with_the_real_one(record):
    for s, action in list(draws(record))[:10]:
        deck = action - e.A_DECK
        top = int(s.deck[deck, s.deck_n[deck] - 1])
        cards, chances = stats.after_each_draw(s, deck)
        for card in (top, int(cards[0])):
            after = stats.with_draw(s, card)
            assert after.hand[s.turn, card] == 1
            assert sorted([*after.deck[deck, : after.deck_n[deck]], card]) == sorted(cards)
            judged = chances[list(cards).index(card)]
            assert stats.chances([after], int(s.turn))[0] == pytest.approx(judged, abs=1e-5)


def test_a_third_adjacent_flag_wins():
    s = Game().state
    s.claimed[[2, 4]] = 0
    assert stats.chances([stats.with_flag(s, 3, 0)], 0)[0] == 1
    assert stats.with_flag(s, 3, 1).phase != e.OVER
    assert s.claimed[3] == e.NOBODY


def test_what_a_game_adds(record, monkeypatch):
    monkeypatch.setattr(stats, "PLAYOUTS", 2)
    monkeypatch.setattr(stats, "PLAYED_OUT", 1)
    rows = stats.measure(record)["tally"]
    n_draws = rows["took_tactic/all"][1]
    assert 0 < n_draws < len(record["actions"])
    assert rows["critic/deck/all"][1] == n_draws
    assert sum(rows[f"formation_made/{k}"][0] for k in ("Wedge", "Phalanx", "Host")) > 0
    assert sum(rows[f"decided/{k}"][0] for k in ("early", "kind", "total", "tie")) >= 3
    assert sum(rows[f"ending/{k}"][0] for k in ("three", "five", "both")) == 1


def test_cards_too_close_to_call_share_a_rank():
    rng = np.random.default_rng(0)
    worth = {"good": 0.2, "fine": 0.1, "also fine": 0.1, "bad": 0.0}
    parts = [
        {"tally": {f"x/{k}": [v + rng.normal(0, 0.1), 1] for k, v in worth.items()}}
        for _ in range(400)
    ]
    rows = stats.Sums(parts).ranked("x", worth)
    assert [r["rank"] for r in rows] == [1, 2, 2, 4]
    assert rows[0]["error"] == pytest.approx(0.005, rel=0.2)


def test_the_page_has_every_card():
    data = json.loads(stats.OUT.read_text())
    assert {t["id"] for t in data["tactics"]} == set(TACTICS)
    assert [t["rank"] for t in data["tactics"]] == sorted(t["rank"] for t in data["tactics"])
    assert {t["id"] for t in data["troops"]} == set(range(1, 11))
