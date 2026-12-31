"""PyTorch networks used in training."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from battleline.ai import features as ft
from battleline.cards import N_CARDS
from battleline.engine import N_FLAGS


class Actor(nn.Module):
    """Scores each legal action. Sees only what the player to move can see."""

    def __init__(self, flag_dim=48, ctx_dim=192, act_dim=96):
        super().__init__()
        self.flag1 = nn.Linear(ft.N_FLAG, 96)
        self.flag2 = nn.Linear(96, flag_dim)
        self.ctx1 = nn.Linear(N_FLAGS * flag_dim + ft.N_GLOBAL, ctx_dim)
        self.ctx2 = nn.Linear(ctx_dim, ctx_dim)
        self.act1 = nn.Linear(ft.N_ACTION + flag_dim, act_dim)
        self.act_ctx = nn.Linear(ctx_dim, act_dim)
        self.act2 = nn.Linear(act_dim, act_dim)
        self.focus = nn.Linear(act_dim, 1)
        self.out1 = nn.Linear(act_dim * 3, 64)
        self.out2 = nn.Linear(64, 1)
        nn.init.orthogonal_(self.out2.weight, 0.01)

    def forward(self, g, flags, act, act_flag, act_card, row):
        """``act*`` and ``row`` are packed over the batch; returns packed logits."""
        n = len(g)
        flag = torch.relu(self.flag2(torch.relu(self.flag1(flags))))
        ctx = torch.relu(self.ctx1(torch.cat([flag.flatten(1), g], 1)))
        ctx = torch.relu(self.ctx2(ctx))

        padded = torch.cat([flag, flag.new_zeros(n, 1, flag.shape[2])], 1).flatten(0, 1)
        where = row * (N_FLAGS + 1) + torch.where(act_flag < 0, N_FLAGS, act_flag)
        x = self.act1(torch.cat([act, padded[where]], 1)) + self.act_ctx(ctx)[row]
        x = torch.relu(self.act2(torch.relu(x)))

        # Let options compare notes: what else could this card do, and what else could I do?
        weight = torch.exp(self.focus(x).clamp(-8, 8))
        same_card = _pool(x, weight, row * (N_CARDS + 1) + act_card, n * (N_CARDS + 1))
        x = torch.cat([x, same_card, _pool(x, weight, row, n)], 1)
        return self.out2(torch.relu(self.out1(x)))[:, 0]


class Critic(nn.Module):
    """Predicts the result from both hands. Only used while training."""

    def __init__(self, width=1):
        super().__init__()
        flag_dim, hidden = 48 * width, 256 * width
        self.flag1 = nn.Linear(ft.N_FLAG * 2, 128 * width)
        self.flag2 = nn.Linear(128 * width, flag_dim)
        self.body = nn.Sequential(
            nn.Linear(N_FLAGS * flag_dim + ft.N_GLOBAL * 2, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    @classmethod
    def fitting(cls, weights) -> Critic:
        """A critic of whatever width ``weights`` (a state dict) came from."""
        critic = cls(len(weights["flag1.bias"]) // 128)
        critic.load_state_dict({k: torch.as_tensor(v).float().cpu() for k, v in weights.items()})
        return critic

    def forward(self, g2, flags2):
        """Inputs are stacked ``[mover, opponent]`` along the first axis."""
        flag = torch.relu(self.flag1(torch.cat([flags2[0], flags2[1]], -1)))
        flag = torch.relu(self.flag2(flag)).flatten(1)
        return torch.tanh(self.body(torch.cat([flag, g2[0], g2[1]], 1))[:, 0])


def _pool(x, weight, group, n):
    """Weighted average of ``x`` within each group, handed back to every member."""
    total = weight.new_zeros(n, 1).index_add(0, group, weight)
    summed = x.new_zeros(n, x.shape[1]).index_add(0, group, x * weight)
    return summed[group] / total[group]


def log_softmax(logits, row, n):
    """Log-probabilities within each game's packed block of actions."""
    top = logits.new_full((n,), -torch.inf).scatter_reduce(0, row, logits.detach(), "amax")
    shifted = logits - top[row]
    total = logits.new_zeros(n).index_add(0, row, shifted.exp())
    return shifted - total.log()[row]


def export(model: nn.Module, path) -> None:
    np.savez_compressed(
        path,
        **{k: v.detach().cpu().numpy().astype(np.float16) for k, v in model.state_dict().items()},
    )
