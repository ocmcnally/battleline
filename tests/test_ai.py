import numpy as np
import pytest

from battleline import Game
from battleline import engine as e
from battleline.ai import features as ft
from battleline.ai.net import Observation, PolicyNet

torch = pytest.importorskip("torch")
pytest.importorskip("numba")

from training.model import Actor, log_softmax  # noqa: E402
from training.selfplay import VectorEnv  # noqa: E402
from training.train import Rollout  # noqa: E402


def played(steps, n=64, seed=0):
    env = VectorEnv(n, seed)
    rng = np.random.default_rng(seed)
    for _ in range(steps):
        env.step((rng.random(n) * env.encode().count).astype(int))
    return env


def test_numpy_and_torch_networks_agree():
    actor = Actor()
    net = PolicyNet({k: v.numpy() for k, v in actor.state_dict().items()})
    env = played(41)
    b = env.encode()
    with torch.no_grad():
        packed = actor(
            torch.from_numpy(b.globals[0]), torch.from_numpy(b.flags[0]), torch.from_numpy(b.act),
            torch.from_numpy(b.act_flag), torch.from_numpy(b.act_card), torch.from_numpy(b.row),
        ).numpy()  # fmt: skip
    obs = Observation()
    for i in range(env.n):
        o = obs.update(env.states[i])
        ours = net.logits(o.globals, o.flags, o.act, o.act_flag, o.act_card)
        assert np.allclose(ours, packed[b.offset[i] : b.offset[i] + b.count[i]], atol=1e-4)


def test_policy_never_sees_hidden_cards():
    """Swapping cards between the opponent's hand and the deck must not change the encoding."""
    env = played(30)
    rng = np.random.default_rng(1)
    for i in range(env.n):
        s = env.states[i]
        opp = 1 - s.turn
        before = Observation().update(s)
        g, flags, act = before.globals.copy(), before.flags.copy(), before.act.copy()
        s.known_top[:] = 0
        reference = Observation().update(s)
        g, flags, act = reference.globals.copy(), reference.flags.copy(), reference.act.copy()
        hand = np.flatnonzero(s.hand[opp, :60])
        deck = s.deck[0, : s.deck_n[0]]
        for card in hand:
            j = rng.integers(len(deck))
            s.hand[opp, card], s.hand[opp, deck[j]] = 0, 1
            deck[j] = card
        rng.shuffle(deck)
        after = Observation().update(s)
        assert np.array_equal(g, after.globals)
        assert np.array_equal(flags, after.flags)
        assert np.array_equal(act, after.act)


def test_encoding_ignores_which_color_is_which():
    env = played(30)
    for i in range(env.n):
        s = env.states[i]
        before = Observation().update(s)
        flags, act = before.flags.copy(), np.sort(before.act.sum(1))

        def swap(c):
            return (5 - c // 10) * 10 + c % 10 if 0 <= c < 60 else c

        hands = s.hand.copy()
        for c in range(60):
            s.hand[:, swap(c)] = hands[:, c]
        for name in ("side", "deck", "discard"):
            array = getattr(s, name)
            array[...] = np.vectorize(swap)(array)
        s.held = swap(int(s.held))
        after = Observation().update(s)
        assert np.array_equal(flags, after.flags)
        assert np.allclose(act, np.sort(after.act.sum(1)))


def test_advantages_match_a_direct_calculation():
    rng = np.random.default_rng(0)
    steps, n, lam = 12, 5, 0.9
    env = VectorEnv(n)
    batches = [env.encode() for _ in range(steps)]
    turn = rng.integers(0, 2, (steps + 1, n))
    for t, b in enumerate(batches):
        b.turn = turn[t]
    reward = rng.normal(size=(steps, n)).astype(np.float32)
    done = (rng.random((steps, n)) < 0.2).astype(np.int8)
    value = rng.normal(size=(steps + 1, n)).astype(np.float32)
    zeros = [np.zeros(n, np.int64)] * steps
    logps = [np.zeros(n, np.float32)] * steps
    roll = Rollout(
        batches, zeros, logps, list(value[:-1]), list(reward), list(done),
        value[-1], turn[-1], lam, "cpu",
    )  # fmt: skip
    for i in range(n):
        for t in range(steps):
            # Work in player 0's point of view, where nothing ever changes sign.
            view = np.where(turn[:, i] == 0, 1.0, -1.0)
            total, weight = 0.0, 1.0
            for k in range(t, steps):
                ahead = 0.0 if done[k, i] else view[k + 1] * value[k + 1, i]
                total += weight * (view[k] * reward[k, i] + ahead - view[k] * value[k, i])
                if done[k, i]:
                    break
                weight *= lam
            assert roll.adv[t * n + i].item() == pytest.approx(view[t] * total, abs=1e-4)


def test_log_softmax_normalises_each_game():
    row = torch.tensor([0, 0, 1, 1, 1])
    out = log_softmax(torch.tensor([1.0, 2.0, 0.0, 5.0, -3.0]), row, 2).exp()
    assert torch.allclose(torch.zeros(2).index_add(0, row, out), torch.ones(2))


def test_action_list_is_never_truncated():
    game = Game()
    game.state.hand[0] = 0
    assert ft.MAX_ACTIONS >= 7 * 9 + 9 * 6 * 2 + 9 * 4 + 1
    assert e.N_ACTIONS == 831
