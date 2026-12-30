"""The batched search used in training. Skipped where PyTorch or numba is missing."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("numba")

from battleline import engine as e  # noqa: E402
from battleline.ai.net import Observation  # noqa: E402
from battleline.ai.search import Search, ValueNet  # noqa: E402
from tests.test_search import positions, shuffle_hidden  # noqa: E402
from training.model import Actor, Critic  # noqa: E402
from training.search import Searcher, Settings  # noqa: E402
from training.selfplay import Encoder  # noqa: E402


def stack(records):
    states = e.new_states(len(records))
    for i, s in enumerate(records):
        states[i] = s
    return states


def networks():
    torch.manual_seed(0)
    return Actor(), Critic()


def improved(states, depth, seed=0):
    searcher = Searcher(*networks(), Settings(4, 3, depth, 1e-3, 0.0), seed)
    b = Encoder(len(states)).encode(states)
    return b, searcher.improve(states, b, searcher.policy(b))


@pytest.mark.parametrize("depth", [0, 3])
def test_training_targets_do_not_depend_on_the_real_hidden_cards(depth):
    rng = np.random.default_rng(0)
    real = positions()
    a, score_a = improved(stack(real), depth)
    b, score_b = improved(stack([shuffle_hidden(s, int(s.turn), rng) for s in real]), depth)
    assert np.array_equal(a.act, b.act)
    assert np.array_equal(score_a, score_b)


def test_numpy_and_torch_critics_agree():
    _, critic = networks()
    net = ValueNet({k: v.numpy() for k, v in critic.state_dict().items()})
    b = Encoder(60).encode(stack(positions()))
    with torch.no_grad():
        want = critic(torch.from_numpy(b.globals), torch.from_numpy(b.flags)).numpy()
    assert np.allclose(net(b.globals, b.flags), want, atol=1e-5)


def test_game_search_and_training_search_agree():
    """Given the same imagined worlds, both must pick the same action."""
    actor, critic = networks()
    value = ValueNet({k: v.numpy() for k, v in critic.state_dict().items()})
    for k, s in enumerate(positions(25)):
        states = stack([s])
        b = Encoder(1).encode(states)
        if b.count[0] < 2:
            continue
        searcher = Searcher(actor, critic, Settings(4, 3, 0, 1e-3, 0.0), k)
        logp = searcher.policy(b)
        batched = int(searcher.improve(states, b, logp).argmax())
        search = Search(value, worlds=3, tau=1e-3, floor=0.0, seconds=np.inf, seed=k)
        assert search.choose(s, Observation().update(s).ids, logp) == batched
