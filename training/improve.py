"""Expert iteration: teach the networks what search finds.

    python -m training.improve runs/mine/checkpoint.pt --iterations 300 --out runs/improved

Both seats are played by the current network. Two things are learned from each game:

- Most decisions are played quickly, by the policy alone, and train it with PPO as in
  ``training/train.py``. All of them train the critic.
- A random share of decisions is searched (``training/search.py``) and the searched choice is
  played. The policy also learns to imitate those choices. They cost hundreds of times more, so
  they are kept in a replay buffer and used several times.

Strength is judged with search switched on, because that is how the strongest bot plays.
Interrupted runs continue with ``--resume``. Progress is counted in iterations and not in time, so
a run may also be paused, or share the computer, without learning any less.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from battleline import engine as e
from battleline.ai import features as ft
from training.evaluate import HeuristicPlayer, NetPlayer, match
from training.model import Actor, Critic, export, log_softmax
from training.search import Searcher, SearchPlayer, Settings
from training.selfplay import Encoder, VectorEnv
from training.train import PAD, Rollout, act

HELD_OUT = 0.05  # share of games whose searched decisions only measure progress


class Replay:
    """Searched positions with the search's answer. Stored as states and encoded again on use."""

    def __init__(self, size: int):
        self.states = e.new_states(size)
        self.target = np.zeros((size, ft.MAX_ACTIONS), np.float16)
        self.size, self.used, self.next = size, 0, 0

    def add(self, states, target, count):
        """``target`` is packed; ``count`` says how many entries belong to each state."""
        at = (self.next + np.arange(len(states))) % self.size
        self.states[at] = states
        inside = np.arange(ft.MAX_ACTIONS) < count[:, None]
        rows = np.zeros((len(states), ft.MAX_ACTIONS), np.float16)
        rows[inside] = target
        self.target[at] = rows
        self.next = (self.next + len(states)) % self.size
        self.used = min(self.used + len(states), self.size)

    def sample(self, n, rng, encoder):
        at = rng.integers(0, self.used, n)
        b = encoder.encode(self.states[at].view(np.recarray))
        inside = np.arange(ft.MAX_ACTIONS) < b.count[:, None]
        return b, self.target[at][inside].astype(np.float32)


def policy_on(actor, b, device):
    """Packed log-probabilities on ``device``, padded for the GPU as in ``Rollout.actions_of``."""
    spare = PAD - len(b.act) % PAD
    n = len(b.turn)

    def load(x, fill=0):
        tail = np.full((spare, *x.shape[1:]), fill, x.dtype)
        return torch.from_numpy(np.concatenate([x, tail])).to(device)

    row = load(b.row, n)
    g = torch.from_numpy(np.concatenate([b.globals[0], b.globals[0, :1]])).to(device)
    flags = torch.from_numpy(np.concatenate([b.flags[0], b.flags[0, :1]])).to(device)
    logits = actor(g, flags, load(b.act), load(b.act_flag), load(b.act_card), row)
    return log_softmax(logits, row, n + 1)[: len(b.act)]


def imitation(actor, replay, n, rng, encoder, device):
    """KL divergence from the search's answers to the policy, per decision."""
    b, target = replay.sample(n, rng, encoder)
    target = torch.from_numpy(target).to(device)
    return (target * (target.clamp_min(1e-9).log() - policy_on(actor, b, device))).sum() / n


def pick(score, offset, row):
    """The highest entry of each game's packed block, as a packed index."""
    best = np.maximum.reduceat(score, offset)
    hits = np.flatnonzero(score == best[row])[::-1]
    picked = np.empty(len(offset), np.int64)
    picked[row[hits]] = hits
    return picked


def collect(env, searcher, critic, args, replay, held_out, rng):
    """Play ``args.steps`` decisions in every game. Also returns which were played quickly."""
    data = [[] for _ in range(6)]
    fast, forced = [], []
    encoder = Encoder(env.n)
    reserved = int(env.n * HELD_OUT)
    for _ in range(args.steps):
        batch = env.encode()
        choice, logp, value = act(searcher.actor, critic, batch)
        chosen = np.flatnonzero((rng.random(env.n) < args.share) & (batch.count > 1))
        quick = np.ones(env.n, bool)
        if len(chosen):
            roots = env.states[chosen].view(np.recarray)
            b = encoder.encode(roots)
            prior = searcher.policy(b)
            score = searcher.improve(roots, b, prior).astype(np.float32)
            target = log_softmax(
                torch.from_numpy(score), torch.from_numpy(b.row), len(chosen)
            ).numpy()
            picked = pick(target + rng.gumbel(size=len(target)), b.offset, b.row)
            choice[chosen] = picked - b.offset
            quick[chosen] = False
            for store, part in ((held_out, chosen < reserved), (replay, chosen >= reserved)):
                if part.any():
                    store.add(roots[part], np.exp(target[part[b.row]]), b.count[part])
        must_draw, at = env.early_draws()
        choice[must_draw] = at
        quick[must_draw] = False
        forced.append(np.isin(np.arange(env.n), must_draw))
        reward, done = env.step(choice)
        batch.states = None
        for store, item in zip(data, (batch, choice, logp, value, reward, done), strict=True):
            store.append(item)
        fast.append(quick)
    tail = env.encode()
    with torch.no_grad():
        last = critic(torch.from_numpy(tail.globals), torch.from_numpy(tail.flags)).numpy()
    roll = Rollout(*data, last, tail.turn, args.lam, args.device, forced)
    return roll, torch.from_numpy(np.concatenate(fast)).to(args.device)


def update(actor, critic, optimizer, roll, fast, replay, encoder, args, entropy_weight, rng):
    stats = []
    adv = (roll.adv - roll.adv.mean()) / (roll.adv.std() + 1e-8)
    for _ in range(args.epochs):
        order = rng.permutation(len(roll))
        for i in range(0, len(order), args.minibatch):
            rows = order[i : i + args.minibatch]
            index, row, start, padded = roll.actions_of(rows)
            rows_t = padded[:-1]
            value = critic(roll.g[:, rows_t], roll.flags[:, rows_t])
            value_loss = (value - roll.target[rows_t]).pow(2).mean()
            loss = 0.5 * value_loss
            kl = entropy = copy = torch.zeros((), device=args.device)
            if not args.critic_only:
                logits = actor(
                    roll.g[0, padded], roll.flags[0, padded], roll.act[index],
                    roll.act_flag[index], roll.act_card[index], row,
                )  # fmt: skip
                logp_all = log_softmax(logits, row, len(padded))
                logp = logp_all[start + roll.choice[rows_t]]
                entropy = -(logp_all.exp() * logp_all * (row < len(rows))).sum() / len(rows)
                played = fast[rows_t].float()  # searched moves were not the policy's own
                ratio = (logp - roll.logp[rows_t]).exp()
                gain = torch.min(ratio * adv[rows_t], ratio.clamp(0.8, 1.2) * adv[rows_t])
                loss = loss - args.ppo * (gain * played).mean() - entropy_weight * entropy
                if replay.used:
                    copy = imitation(actor, replay, args.imitate, rng, encoder, args.device)
                    loss = loss + args.copy_weight * copy
                with torch.no_grad():
                    kl = ((ratio - 1 - ratio.log()) * played).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            for model in (actor, critic):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            optimizer.step()
            stats.append(torch.stack([x.detach() for x in (kl, entropy, value_loss, copy)]))
    return torch.stack(stats).mean(0).tolist()


def parse():
    parser = argparse.ArgumentParser(description=__doc__)
    add = parser.add_argument
    add("start", type=Path, help="a checkpoint.pt; also the opponent that progress is judged by")
    add("--iterations", type=int, default=300)
    add("--games", type=int, default=1024, help="games played in parallel")
    add("--steps", type=int, default=32, help="decisions per game per update")
    add("--share", type=float, default=0.2, help="share of decisions that are searched")
    add("--epochs", type=int, default=2)
    add("--minibatch", type=int, default=4096)
    add("--imitate", type=int, default=2048, help="replayed decisions per minibatch")
    add("--replay", type=int, default=60_000)
    add("--lr", type=float, default=3e-4)
    add("--critic-lr", type=float, default=0.1, help="critic's learning rate, as a share of --lr")
    add("--lam", type=float, default=0.96)
    add("--ppo", type=float, default=1.0, help="weight of the PPO loss")
    add("--copy-weight", type=float, default=1.0, help="weight of imitating the search")
    add("--entropy", type=float, default=0.005)
    add("--candidates", type=int, default=4)
    add("--screened", type=int, default=4, help="extra candidates found by a quick look at all")
    add("--tactics", type=int, default=2, help="extra candidates that play a Tactics card")
    add("--early", type=float, default=0.3, help="share of games that start with Tactics in hand")
    add("--eager", type=float, default=0.25, help="share of games with forced early Tactics draws")
    add("--wild", type=int, default=1, help="extra candidates picked at random")
    add("--limit", type=float, default=6, help="most the policy's preference counts, in logits")
    add("--worlds", type=int, default=8)
    add("--depth", type=int, default=8, help="decisions played out per world")
    add("--floor", type=float, default=0.0, help="least probability searched")
    add("--tau", type=float, default=0.1)
    add("--critic-width", type=int, default=1, help="multiplies the critic's layers")
    add("--critic-only", action="store_true", help="leave the policy as it is")
    add("--eval-every", type=int, default=50, help="iterations")
    add("--save-every", type=int, default=10, help="iterations")
    add("--eval-games", type=int, default=600)
    add("--threads", type=int, default=4)
    add("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    add("--seed", type=int, default=0)
    add("--resume", action="store_true", help="continue the run in --out")
    add("--out", type=Path, default=Path("runs/improved"))
    return parser.parse_args()


def main():
    args = parse()
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    first = torch.load(args.start, weights_only=True, map_location="cpu")
    # The fixed opponent, and the search both sides use when strength is measured.
    judge = Settings(4, 8, 6, 0.01, 0.0, screened=4, limit=3.0)  # a lighter General
    old = Searcher(Actor(), Critic.fitting(first["critic"]), judge, 1)
    old.actor.load_state_dict(first["actor"])

    kinds = {"actor": Actor, "critic": lambda: Critic(args.critic_width)}
    live = {name: make().to(args.device) for name, make in kinds.items()}
    play = {name: make() for name, make in kinds.items()}
    actor, critic = live["actor"], live["critic"]
    groups = [{"params": actor.parameters()}, {"params": critic.parameters()}]
    optimizer = torch.optim.Adam(groups, lr=args.lr, eps=1e-5)
    iteration = 0
    if args.resume:
        saved = torch.load(args.out / "checkpoint.pt", weights_only=True, map_location=args.device)
        optimizer.load_state_dict(saved["optimizer"])
        iteration = saved["iteration"]
        args.seed += iteration
        actor.load_state_dict(saved["actor"])
        critic.load_state_dict(saved["critic"])
    else:
        actor.load_state_dict(first["actor"])
        if critic.flag1.bias.shape == first["critic"]["flag1.bias"].shape:
            critic.load_state_dict(first["critic"])
    settings = Settings(
        args.candidates,
        args.worlds,
        args.depth,
        args.tau,
        args.floor,
        args.screened,
        args.tactics,
        args.wild,
        args.limit,
    )
    searcher = Searcher(play["actor"], play["critic"], settings, args.seed)
    replay, held_out = Replay(args.replay), Replay(8192)
    encoder = Encoder(max(args.imitate, 2048))
    env = VectorEnv(args.games, args.seed, args.early, args.eager)
    log = (args.out / "log.jsonl").open("a")

    def note(row):
        print(json.dumps(row), flush=True)
        log.write(json.dumps(row) + "\n")
        log.flush()

    started_at = iteration
    while True:
        for name in live:
            play[name].load_state_dict(live[name].state_dict())
        left = max(0.0, 1 - iteration / args.iterations)
        fresh = iteration > started_at
        if fresh and (iteration % args.save_every == 0 or left == 0):
            state = {k: v.state_dict() for k, v in {**live, "optimizer": optimizer}.items()}
            torch.save(state | {"iteration": iteration}, args.out / "checkpoint.tmp")
            (args.out / "checkpoint.tmp").rename(args.out / "checkpoint.pt")
        if fresh and (iteration % args.eval_every == 0 or left == 0):
            export(actor, args.out / f"policy-{iteration:05d}.npz")
            export(critic, args.out / f"value-{iteration:05d}.npz")
            me, them = NetPlayer(play["actor"]), NetPlayer(old.actor)
            mine = Searcher(play["actor"], play["critic"], judge, 2)
            row = {"iteration": iteration}
            for name, a, b, games in (
                ("searching", SearchPlayer(mine), SearchPlayer(old), args.eval_games),
                ("alone", me, them, 2000),
                ("alone_vs_heuristic", me, HeuristicPlayer(), 1000),
            ):
                r = match(a, b, games, seed=iteration)
                row[name] = [round(r.score, 3), round(r.error, 3)]
                if r.unfinished:
                    row[f"{name}_unfinished"] = r.unfinished
            note(row)
        if left == 0:
            break
        for group, scale in zip(optimizer.param_groups, (1.0, args.critic_lr), strict=True):
            group["lr"] = args.lr * scale * max(left, 0.05)
        t0 = time.time()
        roll, fast = collect(env, searcher, play["critic"], args, replay, held_out, rng)
        t1 = time.time()
        stats = update(
            actor, critic, optimizer, roll, fast, replay, encoder, args,
            args.entropy * max(left, 0.1), rng,
        )  # fmt: skip
        iteration += 1
        if iteration % 10 == 0:
            row = {"iteration": iteration}
            row |= zip(
                ("kl", "entropy", "value_loss", "copy"), (round(x, 4) for x in stats), strict=True
            )
            if held_out.used > 1000:
                with torch.no_grad():
                    for name, net in (("held_out", actor), ("held_out_at_start", None)):
                        net = net or old.actor.to(args.device)
                        gap = imitation(
                            net, held_out, 2048, np.random.default_rng(0), encoder, args.device
                        )
                        row[name] = round(gap.item(), 4)
                old.actor.to("cpu")
            row |= {"play_s": round(t1 - t0, 1), "learn_s": round(time.time() - t1, 1)}
            note(row)


if __name__ == "__main__":
    main()
