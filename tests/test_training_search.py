"""The batched search used in training. Skipped where PyTorch or numba is missing."""

from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("numba")

from battleline import engine as e  # noqa: E402
from battleline.ai import rollout  # noqa: E402
from battleline.ai.net import Observation, PolicyNet  # noqa: E402
from battleline.ai.search import Search, ValueNet  # noqa: E402
from battleline.cards import N_CARDS, N_TROOPS, NO_CARD  # noqa: E402
from tests.test_search import positions, shuffle_hidden  # noqa: E402
from training.evaluate import match  # noqa: E402
from training.model import Actor, Critic  # noqa: E402
from training.search import Searcher, Settings  # noqa: E402
from training.selfplay import Encoder, VectorEnv  # noqa: E402
from training.train import Rollout  # noqa: E402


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


@pytest.mark.parametrize("depth", [0, 4])
def test_game_search_and_training_search_agree(depth):
    """Given the same imagined worlds, both must pick the same action."""
    actor, critic = networks()
    value = ValueNet({k: v.numpy() for k, v in critic.state_dict().items()})
    policy = PolicyNet({k: v.numpy() for k, v in actor.state_dict().items()})
    options = {"worlds": 3, "depth": depth, "tau": 1e-3, "floor": 0.0, "seconds": np.inf}
    # Training searches in the plain way, without what only games have time for.
    options |= {"candidates": 4, "extra": 0, "rounds": 1, "limit": np.inf}
    for k, s in enumerate(positions(25)):
        states = stack([s])
        b = Encoder(1).encode(states)
        if b.count[0] < 2:
            continue
        searcher = Searcher(actor, critic, Settings(4, 3, depth, 1e-3, 0.0), k)
        logp = searcher.policy(b)
        batched = int(searcher.improve(states, b, logp).argmax())
        search = Search(value, policy, **options, seed=k)
        assert search.choose(s, Observation().update(s).ids, logp) == batched


def test_rollout_network_matches_the_readable_one():
    actor, _ = networks()
    torch.nn.init.normal_(actor.out2.weight)
    weights = {k: v.numpy() for k, v in actor.state_dict().items()}
    net, packed = PolicyNet(weights), rollout.pack(weights)
    for s in positions():
        o = Observation().update(s)
        if len(o.ids):
            view = (o.globals, o.flags, o.act, o.act_flag, o.act_card)
            assert np.allclose(net.logits(*view), rollout.logits(packed, *view), atol=1e-3)


def test_matches_end_even_if_both_players_only_want_to_pass():
    class Passer:
        """Passes whenever offered, otherwise plays the last action listed."""

        def choose(self, b, games):
            return b.count[games] - 1  # passing has the highest action number

    result = match(Passer(), Passer(), 40)
    assert result.unfinished == 0
    assert match(Passer(), Passer(), 40, max_turns=5).unfinished == 40


def test_screening_finds_moves_the_policy_would_never_suggest():
    states = stack([s for s in positions(60) if s.phase == e.PLAY][:20])
    b = Encoder(len(states)).encode(states)
    prior = np.full(len(b.act), -20.0, np.float32)
    prior[b.offset] = 0.0  # the policy is certain of the first action everywhere
    plain, screened = (
        Searcher(*networks(), Settings(1, 2, 0, 1e-3, 0.0, screened=n), 0).improve(states, b, prior)
        for n in (0, 3)
    )
    assert np.array_equal(plain, prior)
    changed = np.add.reduceat(screened != prior, b.offset)
    assert np.all(changed[b.count > 4] >= 3) and np.all(changed <= 4)


def test_a_certain_policy_can_still_be_corrected():
    states = stack([s for s in positions(60) if s.phase == e.PLAY][:20])
    b = Encoder(len(states)).encode(states)
    prior = np.full(len(b.act), -60.0, np.float32)
    prior[b.offset] = 0.0
    settings = Settings(1, 2, 0, 0.1, 0.0, wild=2, limit=6)
    target = Searcher(*networks(), settings, 0).improve(states, b, prior)
    tried = target > -40
    assert np.all(np.add.reduceat(tried, b.offset)[b.count > 3] == 3)  # the favourite and two more
    assert np.all(target[tried] > -30) and np.all(target[~tried] == -60)


def test_tactics_cards_are_tried_whenever_they_can_be_played():
    env = VectorEnv(200, 0, early=1.0)
    states = env.states
    b = Encoder(len(states)).encode(states)
    prior = np.full(len(b.act), -60.0, np.float32)
    prior[b.offset] = 0.0
    settings = Settings(1, 2, 0, 0.1, 0.0, tactics=2, limit=6)
    target = Searcher(*networks(), settings, 0).improve(states, b, prior)
    ids = b.ids[b.row, np.arange(len(b.row)) - b.offset[b.row]]
    playable = (ids >= e.A_TACTIC) & (ids < e.A_PLACE)
    tried = np.add.reduceat((target > -40) & playable, b.offset)
    assert np.array_equal(tried, np.minimum(np.add.reduceat(playable, b.offset), 2))
    assert (tried == 2).sum() > 50


def test_deals_with_early_tactics_are_whole():
    states = VectorEnv(300, 1, early=1.0).states
    held = states.hand[:, :, N_TROOPS:].sum(2)
    assert held.max() == 3 and held.min() == 0
    assert np.all(states.hand.sum(2) == e.HAND_SIZE)
    for s in states:
        decks = [s.deck[d, : s.deck_n[d]] for d in range(2)]
        hands = [np.flatnonzero(s.hand[p]) for p in range(2)]
        assert sorted(np.concatenate(decks + hands)) == list(range(N_CARDS))
        assert np.all(decks[0] < N_TROOPS) and np.all(decks[1] >= N_TROOPS)
        assert all(np.all(s.deck[d, s.deck_n[d] :] == NO_CARD) for d in range(2))
    assert VectorEnv(300, 1).states.hand[:, :, N_TROOPS:].sum() == 0


def test_eager_games_draw_tactics_early_and_others_are_left_alone():
    def first_draws(eager):
        env = VectorEnv(200, 3, eager=eager)
        drew = np.zeros(200, bool)
        for _ in range(30):  # ten turns or so, always taking a Troop card when free to choose
            env.encode()
            choice = np.zeros(200, np.int64)
            games, at = env.early_draws()
            assert np.all(env.states.phase[games] == e.DRAW)
            assert np.all(env._encoder._ids[games, at] == e.A_DECK + 1)
            choice[games] = at
            drew[games] = True
            env.step(choice)
        return drew.mean()

    assert first_draws(0.0) == 0
    assert 0.3 < first_draws(0.5) < 0.55
    assert first_draws(1.0) > 0.8


def test_a_forced_action_is_not_credited_to_earlier_decisions():
    b = [SimpleNamespace(turn=np.zeros(1, int), globals=np.zeros((2, 1, 1)), flags=np.zeros((2, 1)),
                         act=np.zeros((1, 1)), act_flag=np.zeros(1), act_card=np.zeros(1),
                         count=np.ones(1, int)) for _ in range(3)]  # fmt: skip
    value = [np.array([v], np.float32) for v in (0.1, 0.2, 0.3)]
    reward = [np.array([r], np.float32) for r in (0, 0, 1)]
    done = [np.array([d]) for d in (0, 0, 1)]
    forced = [np.array([f]) for f in (False, True, False)]
    roll = Rollout(b, [np.zeros(1, int)] * 3, [torch.zeros(1)] * 3, value, reward, done,
                   np.zeros(1, np.float32), np.zeros(1, int), 1.0, "cpu", forced)  # fmt: skip
    assert np.allclose(roll.target.numpy(), [0.2, 0.2, 1.0])
    assert np.allclose(roll.adv.numpy(), [0.1, 0.0, 0.7])
