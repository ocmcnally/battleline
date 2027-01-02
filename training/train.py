"""Self-play training with PPO.

    python -m training.train --minutes 60

Both seats are played by the current network. The only reward is the result of the game, +1 or -1
(``battleline.ai.search.outcome`` covers stalled games). The critic sees both hands, which removes
much of the noise of hidden cards from the learning signal, while the policy sees only its own.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from training.evaluate import HeuristicPlayer, NetPlayer, RandomPlayer, play_match
from training.model import Actor, Critic, export, log_softmax
from training.selfplay import VectorEnv

PAD = 16384


class Rollout:
    """A window of experience, flattened to (steps * games) rows."""

    def __init__(
        self, batches, choices, logps, values, rewards, dones, last_value, last_turn, lam, device,
        forced=None,
    ):  # fmt: skip
        """``forced[t][i]`` marks actions nobody chose. What follows one says nothing about the
        decisions before it, so those are judged by the value of the position it was made in."""
        steps, n = len(batches), len(choices[0])
        turn = np.stack([b.turn for b in batches] + [last_turn])
        value = np.stack([*values, last_value])
        adv = np.zeros((steps, n), np.float32)
        running = np.zeros(n, np.float32)
        for t in reversed(range(steps)):
            # Values belong to the mover, so they flip sign when the turn passes.
            sign = np.where(turn[t + 1] == turn[t], 1.0, -1.0) * (1.0 - dones[t])
            delta = rewards[t] + sign * value[t + 1] - value[t]
            running = delta + lam * sign * running
            if forced is not None:
                running = np.where(forced[t], 0.0, running).astype(np.float32)
            adv[t] = running

        def load(array):
            return torch.from_numpy(array).to(device)

        self.adv = load(adv.ravel())
        self.target = load((adv + value[:-1]).ravel().astype(np.float32))
        self.logp = load(np.concatenate(logps))
        self.choice = load(np.concatenate(choices))
        self.g = load(np.concatenate([b.globals for b in batches], 1))
        self.flags = load(np.concatenate([b.flags for b in batches], 1))
        self.act = load(np.concatenate([b.act for b in batches]))
        self.act_flag = load(np.concatenate([b.act_flag for b in batches]))
        self.act_card = load(np.concatenate([b.act_card for b in batches]))
        self.count = np.concatenate([b.count for b in batches])
        self.offset = np.concatenate([[0], np.cumsum(self.count)[:-1]])
        self.device = device

    def __len__(self):
        return len(self.adv)

    def actions_of(self, rows):
        """Packed action indices for ``rows``, their new row numbers, and block starts.

        GPU kernels are compiled per tensor shape, so the list is padded to a multiple of
        ``PAD``. Padding belongs to one extra row, a repeat of the first, that callers ignore.
        """
        count = self.count[rows]
        start = np.concatenate([[0], np.cumsum(count)[:-1]])
        row = np.repeat(np.arange(len(rows)), count)
        index = np.arange(count.sum()) - start[row] + self.offset[rows][row]
        spare = PAD - len(index) % PAD
        index = np.concatenate([index, np.full(spare, index[0])])
        row = np.concatenate([row, np.full(spare, len(rows))])
        rows = np.concatenate([rows, rows[:1]])
        return [torch.from_numpy(x).to(self.device) for x in (index, row, start, rows)]


@torch.no_grad()
def act(actor, critic, batch):
    n = len(batch.turn)
    row = torch.from_numpy(batch.row)
    g, flags = torch.from_numpy(batch.globals), torch.from_numpy(batch.flags)
    logits = actor(
        g[0], flags[0], torch.from_numpy(batch.act),
        torch.from_numpy(batch.act_flag), torch.from_numpy(batch.act_card), row,
    )  # fmt: skip
    logp = log_softmax(logits, row, n)
    noisy = (logp - torch.log(-torch.log(torch.rand_like(logp).clamp_min(1e-20)))).numpy()
    best = np.maximum.reduceat(noisy, batch.offset)  # Gumbel-max: one sample per game
    hits = np.flatnonzero(noisy == best[batch.row])
    picked = np.empty(n, np.int64)
    picked[batch.row[hits]] = hits
    return picked - batch.offset, logp.numpy()[picked], critic(g, flags).numpy()


def collect(env, actor, critic, steps, lam, device):
    data = [[] for _ in range(6)]
    for _ in range(steps):
        batch = env.encode()
        choice, logp, value = act(actor, critic, batch)
        reward, done = env.step(choice)
        for store, item in zip(data, (batch, choice, logp, value, reward, done), strict=True):
            store.append(item)
    tail = env.encode()
    with torch.no_grad():
        last = critic(torch.from_numpy(tail.globals), torch.from_numpy(tail.flags)).numpy()
    return Rollout(*data, last, tail.turn, lam, device)


def update(actor, critic, optimizer, roll, *, epochs, minibatch, clip, entropy_weight, target_kl):
    stats = []
    params = [*actor.parameters(), *critic.parameters()]
    adv = (roll.adv - roll.adv.mean()) / (roll.adv.std() + 1e-8)
    for _ in range(epochs):
        order = np.random.permutation(len(roll))
        for i in range(0, len(order), minibatch):
            rows = order[i : i + minibatch]
            index, row, start, padded = roll.actions_of(rows)
            rows_t = padded[:-1]
            logits = actor(
                roll.g[0, padded], roll.flags[0, padded], roll.act[index],
                roll.act_flag[index], roll.act_card[index], row,
            )  # fmt: skip
            logp_all = log_softmax(logits, row, len(padded))
            logp = logp_all[start + roll.choice[rows_t]]
            real = row < len(rows)
            entropy = -(logp_all.exp() * logp_all * real).sum() / len(rows)
            ratio = (logp - roll.logp[rows_t]).exp()
            a = adv[rows_t]
            policy_loss = -torch.min(ratio * a, ratio.clamp(1 - clip, 1 + clip) * a).mean()
            value = critic(roll.g[:, rows_t], roll.flags[:, rows_t])
            value_loss = (value - roll.target[rows_t]).pow(2).mean()
            loss = policy_loss + 0.5 * value_loss - entropy_weight * entropy
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 0.5)
            optimizer.step()
            with torch.no_grad():
                kl = (ratio - 1 - ratio.log()).mean()
            stats.append(torch.stack([kl, entropy.detach(), value_loss.detach()]))
        if stats[-1][0].item() > target_kl:
            break
    return torch.stack(stats).mean(0).tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--minutes", type=float, default=60)
    parser.add_argument("--games", type=int, default=1024, help="games played in parallel")
    parser.add_argument("--steps", type=int, default=32, help="decisions per game per update")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--minibatch", type=int, default=4096)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--entropy", type=float, default=0.02)
    parser.add_argument("--lam", type=float, default=0.96)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--out", type=Path, default=Path("runs/latest"))
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    actor, critic = Actor().to(args.device), Critic().to(args.device)
    # Games are played on the CPU by copies: single small batches do not repay the GPU round trip.
    play_actor, play_critic = Actor(), Critic()
    optimizer = torch.optim.Adam([*actor.parameters(), *critic.parameters()], lr=args.lr, eps=1e-5)
    if args.resume:
        saved = torch.load(args.resume, weights_only=True, map_location=args.device)
        actor.load_state_dict(saved["actor"])
        critic.load_state_dict(saved["critic"])
        optimizer.load_state_dict(saved["optimizer"])

    env = VectorEnv(args.games, args.seed)
    log = (args.out / "log.jsonl").open("a")
    begin = time.time()
    next_eval = 0.0
    iteration = decisions = 0
    while True:
        play_actor.load_state_dict(actor.state_dict())
        play_critic.load_state_dict(critic.state_dict())
        elapsed = (time.time() - begin) / 60
        left = max(0.0, 1 - elapsed / args.minutes)
        if elapsed >= next_eval or left == 0:
            path = args.out / f"policy-{iteration:05d}.npz"
            export(actor, path)
            export(critic, args.out / f"value-{iteration:05d}.npz")
            torch.save(
                {
                    "actor": actor.state_dict(),
                    "critic": critic.state_dict(),
                    "optimizer": optimizer.state_dict(),
                },
                args.out / "checkpoint.pt",
            )
            me = NetPlayer(play_actor)
            row = {
                "minutes": round(elapsed, 1),
                "iteration": iteration,
                "decisions": decisions,
                "vs_random": round(play_match(me, RandomPlayer(), 400, seed=1), 3),
                "vs_heuristic": round(play_match(me, HeuristicPlayer(), 400, seed=2), 3),
            }
            print(json.dumps(row), flush=True)
            log.write(json.dumps(row) + "\n")
            log.flush()
            next_eval = elapsed + args.minutes / 20
        if left == 0:
            break
        optimizer.param_groups[0]["lr"] = args.lr * max(left, 0.05)
        roll = collect(env, play_actor, play_critic, args.steps, args.lam, args.device)
        kl, entropy, value_loss = update(
            actor, critic, optimizer, roll,
            epochs=args.epochs, minibatch=args.minibatch, clip=0.2,
            entropy_weight=args.entropy * max(left, 0.1), target_kl=0.03,
        )  # fmt: skip
        iteration += 1
        decisions += len(roll)
        if iteration % 10 == 0:
            print(
                f"it {iteration} {elapsed:.1f}m dec {decisions / 1e6:.2f}M "
                f"kl {kl:.4f} ent {entropy:.3f} vloss {value_loss:.3f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
