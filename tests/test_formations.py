import itertools
import random

import numpy as np
import pytest

from battleline.cards import N_TROOPS, parse
from battleline.formations import best_strength, describe, fill_pool, strength


def value(*names, fog=False):
    return strength([parse(n) for n in names], len(names), fog)


def name(*names, **kw):
    return describe(value(*names, **kw))


def test_categories_from_the_rulebook():
    assert name("red-4", "red-5", "red-3") == ("Wedge", 12)
    assert name("yellow-8", "red-8", "green-8") == ("Phalanx", 24)
    assert name("blue-2", "blue-7", "blue-4") == ("Battalion Order", 13)
    assert name("yellow-4", "red-6", "green-5") == ("Skirmish Line", 15)
    assert name("yellow-5", "blue-5", "green-3") == ("Host", 13)


def test_category_order():
    ranked = [
        value("yellow-10", "blue-10", "green-9"),
        value("yellow-1", "red-2", "green-3"),
        value("blue-1", "blue-2", "blue-4"),
        value("yellow-1", "red-1", "green-1"),
        value("red-1", "red-2", "red-3"),
    ]
    assert ranked == sorted(ranked) and len(set(ranked)) == 5


def test_same_category_compares_sums_only():
    # Rulebook: Red 4-6-3 beats Blue 7-1-3, although Blue holds the higher single card.
    assert value("red-4", "red-6", "red-3") > value("blue-7", "blue-1", "blue-3")
    # Rulebook: these Hosts are tied.
    assert value("yellow-7", "blue-2", "green-1") == value("yellow-3", "blue-3", "green-4")


def test_fog_counts_totals_only():
    assert value("red-1", "red-2", "red-3", fog=True) < value(
        "red-1", "blue-1", "green-5", fog=True
    )


def test_leader_example_from_the_rulebook():
    for v in (6, 7, 9, 10):
        assert name("blue-8", "alexander", f"blue-{v}")[0] == "Wedge"
    assert name("blue-8", "alexander", "red-8") == ("Phalanx", 24)


def test_cavalry_is_an_eight_of_any_color():
    assert name("companion_cavalry", "red-9", "red-10") == ("Wedge", 27)
    assert name("companion_cavalry", "red-8", "blue-8") == ("Phalanx", 24)
    assert name("companion_cavalry", "red-7", "red-10") == ("Battalion Order", 25)


def test_shield_bearers_are_at_most_three():
    assert name("shield_bearers", "red-4", "red-5") == ("Wedge", 12)
    assert name("shield_bearers", "red-3", "blue-3") == ("Phalanx", 9)
    assert name("shield_bearers", "red-9", "red-10") == ("Battalion Order", 22)
    assert name("shield_bearers", "red-2", "blue-1") == ("Skirmish Line", 6)


def test_mud_expands_formations_to_four():
    assert name("red-1", "red-2", "red-3", "red-4") == ("Wedge", 10)
    assert name("red-6", "blue-6", "green-6", "yellow-6") == ("Phalanx", 24)
    assert name("red-1", "red-2", "red-3", "blue-4") == ("Skirmish Line", 10)


# ── Check the fast search against exhaustive enumeration ─────────────────────


def brute(cards, size, fog, pool):
    wild = {
        "leader": list(range(N_TROOPS)),
        "cavalry": [c for c in range(N_TROOPS) if c % 10 == 7],
        "shield": [c for c in range(N_TROOPS) if c % 10 < 3],
    }
    kinds = {60: "leader", 61: "leader", 62: "cavalry", 63: "shield"}
    fixed = [c for c in cards if c < N_TROOPS]
    options = [wild[kinds[c]] for c in cards if c >= N_TROOPS]
    best = -1
    for extra in itertools.combinations(pool, size - len(cards)):
        for assigned in itertools.product(*options):
            hand = fixed + list(extra) + list(assigned)
            vals = sorted(c % 10 + 1 for c in hand)
            color = len({c // 10 for c in hand}) == 1
            run = all(b - a == 1 for a, b in itertools.pairwise(vals))
            same = len(set(vals)) == 1
            cat = 5 if color and run else 4 if same else 3 if color else 2 if run else 1
            best = max(best, (1 if fog else cat) * 64 + sum(vals))
    return best


@pytest.mark.parametrize("seed", range(150))
def test_best_strength_matches_brute_force(seed):
    rng = random.Random(seed)
    size = rng.choice((3, 3, 4))
    wilds = rng.sample((60, 62, 63), rng.choice((0, 0, 1, 1, 2)))
    n = rng.randint(max(len(wilds), 1), size)
    deck = rng.sample(range(N_TROOPS), N_TROOPS)
    if rng.random() < 0.5:  # cluster the cards so strong formations come up often
        color = deck[0] // 10
        deck.sort(key=lambda c: (c // 10 != color) * rng.random())
    troops = n - len(wilds)
    cards, rest = deck[:troops] + wilds, deck[troops:]
    pool = sorted(rng.sample(rest, rng.randint(0, 14)))
    fog = rng.random() < 0.2

    available = np.zeros(N_TROOPS, dtype=np.int8)
    available[pool] = 1
    colors, counts = np.zeros(6, dtype=np.int64), np.zeros(10, dtype=np.int64)
    fill_pool(available, colors, counts)
    row = np.array(cards + [-1] * (4 - len(cards)), dtype=np.int8)
    assert best_strength(row, len(cards), size, fog, colors, counts) == brute(
        cards, size, fog, pool
    )
