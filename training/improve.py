"""Expert iteration: teach the network what search would have played.

    python -m training.improve runs/mine/checkpoint.pt --minutes 30 --out runs/improved

Every decision in self-play is searched (``training/search.py``). The policy learns to imitate the
searched choice directly, and the critic learns from the games that the searched policy plays. A
better policy and critic then make the next search better. PPO instead judges a move by how one
game turned out, which is mostly luck of the draw; search compares several moves in the same
imagined worlds, so far less luck is left in the signal.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from training.evaluate import HeuristicPlayer, NetPlayer, match
from training.model import Actor, Critic, export, log_softmax
from training.search import Searcher, Settings
from training.selfplay import VectorEnv
from training.train import Rollout


def collect(env, searcher, critic, steps, lam, keep_random, rng, device):
    """Self-play by the searched policy. Returns the experience and packed target probabilities."""
    data = [[] for _ in range(6)]
    targets = []
    for _ in range(steps):
        batch = env.encode()
        logp = searcher.policy(batch)
        score = searcher.improve(batch.states, batch, logp, explore=True)
        # Repeated imitation sharpens the policy without limit unless some of it is taken back.
        score = np.where(np.isfinite(score), score, -50.0) - keep_random * logp
        row = torch.from_numpy(batch.row)
        target = log_softmax(torch.from_numpy(score), row, env.n).numpy()
        noisy = target + rng.gumbel(size=len(target))
        best = np.maximum.reduceat(noisy, batch.offset)
        hits = np.flatnonzero(noisy == best[batch.row])
        picked = np.empty(env.n, np.int64)
        picked[batch.row[hits]] = hits
        with torch.no_grad():
            value = critic(torch.from_numpy(batch.globals), torch.from_numpy(batch.flags)).numpy()
        choice = picked - batch.offset
        reward, done = env.step(choice)
        batch.states = None
        for store, item in zip(
            data, (batch, choice, target[picked], value, reward, done), strict=True
        ):
            store.append(item)
        targets.append(np.exp(target).astype(np.float32))
    tail = env.encode()
    with torch.no_grad():
        last = critic(torch.from_numpy(tail.globals), torch.from_numpy(tail.flags)).numpy()
    roll = Rollout(*data, last, tail.turn, lam, device)
    return roll, torch.from_numpy(np.concatenate(targets)).to(device)


def update(actor, critic, optimizer, roll, target, *, epochs, minibatch):
    stats = []
    params = [*actor.parameters(), *critic.parameters()]
    for _ in range(epochs):
        order = np.random.permutation(len(roll))
        for i in range(0, len(order), minibatch):
            rows = order[i : i + minibatch]
            index, row, _, padded = roll.actions_of(rows)
            rows_t = padded[:-1]
            logits = actor(
                roll.g[0, padded], roll.flags[0, padded], roll.act[index],
                roll.act_flag[index], roll.act_card[index], row,
            )  # fmt: skip
            logp = log_softmax(logits, row, len(padded))
            wanted = target[index] * (row < len(rows))
            gap = (wanted * (wanted.clamp_min(1e-9).log() - logp)).sum() / len(rows)
            value = critic(roll.g[:, rows_t], roll.flags[:, rows_t])
            value_loss = (value - roll.target[rows_t]).pow(2).mean()
            optimizer.zero_grad(set_to_none=True)
            (gap + 0.5 * value_loss).backward()
            torch.nn.utils.clip_grad_norm_(params, 0.5)
            optimizer.step()
            stats.append(torch.stack([gap.detach(), value_loss.detach()]))
    return torch.stack(stats).mean(0).tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("start", type=Path, help="a checkpoint.pt from training.train")
    parser.add_argument("--minutes", type=float, default=30)
    parser.add_argument("--games", type=int, default=1024, help="games played in parallel")
    parser.add_argument("--steps", type=int, default=16, help="decisions per game per update")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--minibatch", type=int, default=2048)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--lam", type=float, default=0.96)
    parser.add_argument("--candidates", type=int, default=4)
    parser.add_argument("--worlds", type=int, default=4)
    parser.add_argument("--depth", type=int, default=6, help="decisions played out per world")
    parser.add_argument("--floor", type=float, default=0.01, help="least probability searched")
    parser.add_argument("--tau", type=float, default=0.05)
    parser.add_argument("--keep-random", type=float, default=0.05)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("runs/improved"))
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    saved = torch.load(args.start, weights_only=True, map_location="cpu")
    actor, critic = Actor().to(args.device), Critic().to(args.device)
    actor.load_state_dict(saved["actor"])
    critic.load_state_dict(saved["critic"])
    first, play_actor, play_critic = Actor(), Actor(), Critic()
    first.load_state_dict(saved["actor"])
    optimizer = torch.optim.Adam([*actor.parameters(), *critic.parameters()], lr=args.lr, eps=1e-5)
    settings = Settings(args.candidates, args.worlds, args.depth, args.tau, args.floor)
    searcher = Searcher(play_actor, play_critic, settings, args.seed)

    env = VectorEnv(args.games, args.seed)
    log = (args.out / "log.jsonl").open("a")
    begin = time.time()
    next_eval = args.minutes / 10
    iteration = 0
    while True:
        play_actor.load_state_dict(actor.state_dict())
        play_critic.load_state_dict(critic.state_dict())
        elapsed = (time.time() - begin) / 60
        left = max(0.0, 1 - elapsed / args.minutes)
        if elapsed >= next_eval or left == 0:
            export(actor, args.out / f"policy-{iteration:05d}.npz")
            export(critic, args.out / f"value-{iteration:05d}.npz")
            state = {"actor": actor, "critic": critic, "optimizer": optimizer}
            torch.save({k: v.state_dict() for k, v in state.items()}, args.out / "checkpoint.pt")
            me = NetPlayer(play_actor)
            row = {
                "minutes": round(elapsed, 1),
                "iteration": iteration,
                "decisions": iteration * args.games * args.steps,
                "vs_start": [round(x, 3) for x in match(me, NetPlayer(first), 2000, seed=1)],
                "vs_heuristic": [round(x, 3) for x in match(me, HeuristicPlayer(), 1000, seed=2)],
            }
            print(json.dumps(row), flush=True)
            log.write(json.dumps(row) + "\n")
            log.flush()
            next_eval = elapsed + args.minutes / 10
        if left == 0:
            break
        optimizer.param_groups[0]["lr"] = args.lr * max(left, 0.05)
        roll, target = collect(
            env, searcher, play_critic, args.steps, args.lam, args.keep_random, rng, args.device
        )
        gap, value_loss = update(
            actor, critic, optimizer, roll, target, epochs=args.epochs, minibatch=args.minibatch
        )
        iteration += 1
        if iteration % 10 == 0:
            print(f"it {iteration} {elapsed:.1f}m gap {gap:.4f} vloss {value_loss:.3f}", flush=True)


if __name__ == "__main__":
    main()
