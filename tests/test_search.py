import numpy as np
import pytest

from battleline import Game
from battleline import engine as e
from battleline._jit import JIT
from battleline.ai import bot
from battleline.ai import features as ft
from battleline.ai.net import Observation, PolicyNet
from battleline.ai.search import Search, ValueNet, determinize
from battleline.cards import N_TROOPS


def positions(count=60, seed=0):
    """Positions from random games, stopped at every phase a player can be asked to move in."""
    rng = np.random.default_rng(seed)
    mask = np.zeros(e.N_ACTIONS, np.int8)
    found = []
    while len(found) < count:
        s = e.new_states(1)[0]
        e.deal(s, rng.permutation(70), int(rng.integers(2)), int(rng.integers(2)))
        for _ in range(int(rng.integers(5, 90))):
            e.legal_mask(s, mask)
            legal = np.flatnonzero(mask)
            # Tactics are rare in random play, and Scout is the card that matters most here.
            special = legal[(legal >= e.A_TACTIC) & (legal < e.A_CLAIM)]
            pool = special if len(special) and rng.random() < 0.5 else legal
            before = s.copy()
            e.apply(s, int(rng.choice(pool)))
            if s.phase == e.OVER:
                s = before
                break
        found.append(s)
    return found


def shuffle_hidden(s, me, rng):
    """Another deal of everything ``me`` cannot see, written independently of ``determinize``."""
    t = s.copy()
    opp = 1 - me
    for d, cards in enumerate((range(N_TROOPS), range(N_TROOPS, 70))):
        below = int(t.deck_n[d] - t.known_top[me, d])
        held = [c for c in cards if t.hand[opp, c]]
        pool = rng.permutation(held + t.deck[d, :below].tolist())
        t.hand[opp, held] = 0
        t.hand[opp, pool[: len(held)].astype(int)] = 1
        t.deck[d, :below] = pool[len(held) :]
    return t


def hidden_from(s, me):
    """Every card in the opponent's hand and the decks, sorted."""
    return np.sort(np.concatenate([np.flatnonzero(s.hand[1 - me]), s.deck[s.deck >= 0]]))


def test_imagined_worlds_fit_what_the_player_knows():
    rng = np.random.default_rng(0)
    scouted = 0
    for s in positions():
        me, opp = int(s.turn), 1 - int(s.turn)
        t = s.copy()
        determinize(t, me, rng.random(70))
        for name in e.STATE.names:
            if name not in ("hand", "deck"):
                assert np.array_equal(s[name], t[name]), name
        assert np.array_equal(s.hand[me], t.hand[me])
        assert s.hand[opp, :N_TROOPS].sum() == t.hand[opp, :N_TROOPS].sum()
        assert s.hand[opp, N_TROOPS:].sum() == t.hand[opp, N_TROOPS:].sum()
        for d in range(2):
            n, known = int(s.deck_n[d]), int(s.known_top[me, d])
            scouted += known
            assert np.array_equal(s.deck[d, n - known :], t.deck[d, n - known :])
        assert np.array_equal(hidden_from(s, me), hidden_from(t, me))
    assert scouted  # the case that needs care did come up


def test_imagined_worlds_do_not_depend_on_the_real_hidden_cards():
    rng = np.random.default_rng(1)
    for s in positions():
        me = int(s.turn)
        a, b = s.copy(), shuffle_hidden(s, me, rng)
        luck = rng.random(70)
        for world in (a, b):
            determinize(world, me, luck)
        assert a.tobytes() == b.tobytes()


def test_every_hidden_card_can_turn_up_in_the_opponents_hand():
    s = positions(1, seed=3)[0]
    me, opp = int(s.turn), 1 - int(s.turn)
    held = np.zeros(70)
    rng = np.random.default_rng(0)
    for _ in range(500):
        t = s.copy()
        determinize(t, me, rng.random(70))
        held += t.hand[opp]
    for d, cards in enumerate((slice(0, 60), slice(60, 70))):
        hidden = np.zeros(70, bool)
        hidden[s.deck[d, : s.deck_n[d] - s.known_top[me, d]]] = True
        hidden |= s.hand[opp] == 1
        share = held[cards][hidden[cards]] / 500
        assert np.allclose(share, s.hand[opp, cards].sum() / max(hidden[cards].sum(), 1), atol=0.1)


def random_net(kind, sizes, seed=0):
    """Random weights: its opinions are arbitrary, but they depend on every input."""
    rng = np.random.default_rng(seed)
    weights = {}
    for name, (a, b) in sizes.items():
        weights[f"{name}.weight"] = rng.normal(size=(b, a)) / a**0.5
        weights[f"{name}.bias"] = rng.normal(size=b) * 0.1
    return kind(weights)


def value_net():
    return random_net(ValueNet, {
        "flag1": (2 * ft.N_FLAG, 128), "flag2": (128, 48),
        "body.0": (9 * 48 + 2 * ft.N_GLOBAL, 256), "body.2": (256, 256), "body.4": (256, 1),
    })  # fmt: skip


def policy_net():
    return random_net(PolicyNet, {
        "flag1": (ft.N_FLAG, 96), "flag2": (96, 48),
        "ctx1": (9 * 48 + ft.N_GLOBAL, 192), "ctx2": (192, 192),
        "act1": (ft.N_ACTION + 48, 96), "act_ctx": (192, 96), "act2": (96, 96), "focus": (96, 1),
        "out1": (288, 64), "out2": (64, 1),
    })  # fmt: skip


def choose(s, value, seed, **settings):
    o = Observation().update(s)
    search = Search(value, policy_net(), tau=1e-4, floor=0.0, seconds=np.inf, seed=seed, **settings)
    return int(o.ids[search.choose(s, o.ids, np.zeros(len(o.ids), np.float32))])


@pytest.mark.parametrize("depth", [0, 3])
def test_choice_does_not_depend_on_the_real_hidden_cards(depth):
    rng = np.random.default_rng(2)
    value = value_net()
    seen = different = 0
    for k, s in enumerate(positions(60 if JIT or not depth else 20)):
        if len(Observation().update(s).ids) < 2:
            continue
        other = shuffle_hidden(s, int(s.turn), rng)
        how = {"worlds": 2, "depth": depth}
        assert choose(s, value, k, **how) == choose(other, value, k, **how)
        # The same judge shown the real cards would have told the two games apart.
        views = []
        for real in (s, other):
            g, flags = np.zeros((2, 1, ft.N_GLOBAL), "f4"), np.zeros((2, 1, 9, ft.N_FLAG), "f4")
            for p in range(2):
                ft.observe(real, abs(int(real.turn) - p), g[p, 0], flags[p, 0])
            views.append(value(g, flags)[0])
        different += views[0] != views[1]
        seen += 1
    assert seen > 12 and different > seen / 2


def test_search_leaves_the_game_untouched():
    for k, s in enumerate(positions(10)):
        before = s.tobytes()
        if len(Observation().update(s).ids):
            choose(s, value_net(), k, worlds=1, depth=1)
        assert s.tobytes() == before


def test_a_winning_claim_is_found():
    """With one Flag to go, search must complete the formation that wins it."""
    s = e.new_states(1)[0]
    e.deal(s, np.arange(70), 0, 0)
    s.hand[:] = 0
    s.claimed[:2] = 0
    s.hand[0, [9, 20, 31, 42, 53, 14, 25]] = 1
    s.hand[1, [1, 2, 3, 4, 5, 6, 10]] = 1
    held = np.flatnonzero(s.hand.any(0))
    e._add_to_side(s, 0, 2, 7)
    e._add_to_side(s, 0, 2, 8)
    rest = [c for c in range(60) if c not in held and c not in (7, 8)]
    s.deck[0] = -1
    s.deck[0, : len(rest)] = rest
    s.deck_n[0] = len(rest)
    o = Observation().update(s)
    wins = 9 * 9 + 2  # red 10 completes 8-9-10 at the third Flag
    how = {"depth": 0, "floor": 0.0, "worlds": 1, "seconds": np.inf, "seed": 0}
    logits = np.zeros(len(o.ids), np.float32)
    search = Search(value_net(), policy_net(), candidates=99, **how)
    assert o.ids[search.choose(s, o.ids, logits)] == wins
    # Even if the policy is sure that it is the worst action of all.
    logits[o.ids == wins] = -60
    blind = Search(value_net(), policy_net(), candidates=4, extra=0, **how)
    assert o.ids[blind.choose(s, o.ids, logits)] != wins
    search = Search(value_net(), policy_net(), candidates=4, extra=2, limit=3.0, **how)
    assert o.ids[search.choose(s, o.ids, logits)] == wins


def test_bots_break_an_endless_run_of_passes(table):
    """Both keep passing by choice: allowed by the rules, but bots must not do it forever."""
    s = table.s
    s.claimed[:] = (1, 1, 0, 0, 1, 1, 0, 0, e.NOBODY)
    table.lay(0, 8, "orange-10")
    table.lay(1, 8, "red-1", "blue-2", "green-5")
    table.hand(0, "mud")
    table.hand(1, "yellow-1")
    table.deck("troops")
    table.deck("tactics")
    for turns in range(ft.PATIENCE):
        assert e.A_END in Observation().update(s).ids, turns
        table.do("pass")
    assert Observation().update(s).ids.tolist() == [e.A_TACTIC + 5 * e.N_FLAGS + 8]  # Mud


@pytest.mark.parametrize("weights", [True, False])
def test_the_strongest_bot_plays_with_or_without_the_value_weights(monkeypatch, weights):
    monkeypatch.setattr(bot, "_value", value_net if weights else lambda: None)
    player = bot.Bot("general", seed=0)
    assert bool(player.search) == weights
    assert bot.Bot("veteran").search is None
    game = Game(order=np.random.default_rng(0).permutation(70).tolist())
    for _ in range(12):
        game.play(game.turn, player.choose(game))
