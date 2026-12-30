"""Helpers for setting up exact positions."""

import asyncio

import numpy as np
import pytest

from battleline import Game
from battleline import engine as e
from battleline.cards import N_CARDS, N_TROOPS, parse


class Table:
    """A game whose position tests can write directly. Seat 0 is to move unless told otherwise."""

    def __init__(self, advanced=False):
        self.game = Game(order=list(range(N_CARDS)), advanced=advanced)
        self.s = self.game.state
        for p in (0, 1):
            self.hand(p)

    def _take(self, card):
        """Remove a card from wherever it currently is."""
        s = self.s
        for p in (0, 1):
            if s.hand[p, card]:
                s.hand[p, card] = 0
                s.hand_n[p] -= 1
        for d in (0, 1):
            cards = [c for c in s.deck[d, : s.deck_n[d]] if c != card]
            s.deck[d] = -1
            s.deck[d, : len(cards)] = cards
            s.deck_n[d] = len(cards)

    def hand(self, player, *names):
        s = self.s
        for c in np.flatnonzero(s.hand[player]):
            s.hand[player, c] = 0
            d = 0 if c < N_TROOPS else 1
            s.deck[d, s.deck_n[d]] = c
            s.deck_n[d] += 1
        for name in names:
            self._take(parse(name))
            s.hand[player, parse(name)] = 1
        s.hand_n[player] = len(names)

    def lay(self, player, flag, *names):
        for name in names:
            card = parse(name)
            self._take(card)
            if name == "fog":
                self.s.fog[flag] = player
            elif name == "mud":
                self.s.mud[flag] = player
            else:
                e._add_to_side(self.s, player, flag, card)

    def discard(self, *names):
        for name in names:
            self._take(parse(name))
            e._discard(self.s, 0, parse(name))

    def deck(self, which, *names):
        """Replace a deck. The last name is the top card."""
        d = ("troops", "tactics").index(which)
        self.s.deck[d] = -1
        for i, name in enumerate(names):
            self.s.deck[d, i] = parse(name)
        self.s.deck_n[d] = len(names)

    def legal(self, kind=None, **match):
        found = [self.game.describe(a) for a in self.game.legal_actions()]
        return [
            a
            for a in found
            if (kind is None or a["kind"] == kind)
            and all(a.get(key) == value for key, value in match.items())
        ]

    def do(self, kind, **match):
        options = self.legal(kind, **match)
        assert len(options) == 1, f"{kind} {match} matched {options}"
        return self.game.play(self.game.turn, options[0]["id"])


@pytest.fixture
def table():
    return Table()


@pytest.fixture
def advanced_table():
    return Table(advanced=True)


@pytest.fixture(autouse=True)
def own_ratings(tmp_path, monkeypatch):
    """Tests must never touch the ratings of whoever runs them."""
    try:
        from server import computer, config
    except ImportError:  # the server's packages aren't installed
        return
    monkeypatch.setattr(config, "DATA_FILE", tmp_path / "ratings.sqlite3")
    monkeypatch.setattr(computer, "_settling", asyncio.Lock())  # each test runs its own loop
