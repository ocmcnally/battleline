"""The policy playing imagined games forward, compiled as one piece.

``net.py`` is the readable version of the same network. This one exists for speed: with numba a
thread encodes, thinks and moves for one game without leaving machine code. A test keeps the two
identical. Without numba it still runs, too slowly to be useful in a game.
"""

from __future__ import annotations

import numpy as np

from .. import engine as e
from .._jit import JIT, njit, prange
from ..cards import N_CARDS
from . import features as ft

LAYERS = ("flag1", "flag2", "ctx1", "ctx2", "act1", "act_ctx", "act2", "focus", "out1", "out2")


def pack(weights: dict[str, np.ndarray]) -> tuple:
    """Weight matrices (inputs first) and biases, in the order ``logits`` expects."""
    out = []
    for name in LAYERS:
        out.append(np.ascontiguousarray(np.asarray(weights[f"{name}.weight"], np.float32).T))
        out.append(np.ascontiguousarray(np.asarray(weights[f"{name}.bias"], np.float32)))
    return tuple(out)


@njit(cache=True, fastmath=True)
def _sparse_dot(x, w):
    """``x @ w``, skipping zeros: features are mostly one-hot and ReLU silences many units."""
    n, m = w.shape
    y = np.zeros((x.shape[0], m), np.float32)
    used = np.empty(n, np.int64)
    for i in range(x.shape[0]):
        count = 0
        for k in range(n):
            used[count] = k
            count += x[i, k] != 0.0
        row = y[i]
        k = 0
        while k + 4 <= count:  # four at a time, to touch ``row`` less often
            p, q, r, s = used[k], used[k + 1], used[k + 2], used[k + 3]
            a, b, c, d = x[i, p], x[i, q], x[i, r], x[i, s]
            wp, wq, wr, ws = w[p], w[q], w[r], w[s]
            for j in range(m):
                row[j] += a * wp[j] + b * wq[j] + c * wr[j] + d * ws[j]
            k += 4
        while k < count:
            a, wp = x[i, used[k]], w[used[k]]
            for j in range(m):
                row[j] += a * wp[j]
            k += 1
    return y


_dot = _sparse_dot if JIT else np.dot


@njit(cache=True, fastmath=True)
def _layer(x, w, b):
    y = _dot(x, w)
    for i in range(y.shape[0]):
        for j in range(y.shape[1]):
            y[i, j] = max(y[i, j] + b[j], np.float32(0.0))
    return y


@njit(cache=True, fastmath=True)
def logits(net, g, flags, act, act_flag, act_card):
    (f1, f1b, f2, f2b, c1, c1b, c2, c2b, a1, a1b, ac, acb, a2, a2b, fo, fob, o1, o1b, o2, o2b) = net
    n, na, nf = len(act), act.shape[1], f2.shape[1]
    flag = _layer(_layer(flags, f1, f1b), f2, f2b)
    ctx = np.empty((1, c1.shape[0]), np.float32)
    for f in range(e.N_FLAGS):
        for j in range(nf):
            ctx[0, f * nf + j] = flag[f, j]
    for j in range(len(g)):
        ctx[0, e.N_FLAGS * nf + j] = g[j]
    ctx = _dot(_layer(_layer(ctx, c1, c1b), c2, c2b), ac)

    # What a Flag contributes is the same for every action there, so work it out once per Flag;
    # further down, once per card and once for the whole list.
    at_flag = _dot(flag, a1[na:])
    x = _dot(act, a1[:na])
    d = x.shape[1]
    for i in range(n):
        f = act_flag[i]
        for j in range(d):
            x[i, j] += a1b[j] + acb[j] + ctx[0, j]
        if f >= 0:
            for j in range(d):
                x[i, j] += at_flag[f, j]
        for j in range(d):
            x[i, j] = max(x[i, j], np.float32(0.0))
    x = _layer(x, a2, a2b)

    focus = _dot(x, fo)
    slot = np.full(N_CARDS + 1, -1, np.int64)
    pooled = np.zeros((N_CARDS + 2, d), np.float32)  # row 0 pools every action
    total = np.zeros(N_CARDS + 2, np.float32)
    used = 1
    for i in range(n):
        w = np.float32(np.exp(min(max(focus[i, 0] + fob[0], -8.0), 8.0)))
        card = act_card[i]
        if slot[card] < 0:
            slot[card] = used
            used += 1
        k = slot[card]
        total[k] += w
        total[0] += w
        for j in range(d):
            pooled[k, j] += w * x[i, j]
    for k in range(1, used):
        for j in range(d):
            pooled[0, j] += pooled[k, j]
    for k in range(used):
        for j in range(d):
            pooled[k, j] /= total[k]
    whole = _dot(pooled[:1], o1[2 * d :])
    by_card = _dot(pooled[:used], o1[d : 2 * d])
    y = _dot(x, o1[:d])
    for i in range(n):
        k = slot[act_card[i]]
        for j in range(y.shape[1]):
            y[i, j] = max(y[i, j] + by_card[k, j] + whole[0, j] + o1b[j], np.float32(0.0))
    return _dot(y, o2)[:, 0] + o2b[0]


@njit(cache=True)
def workspace():
    """Buffers for ``play_one``."""
    return (
        np.empty(ft.N_GLOBAL, np.float32), np.empty((e.N_FLAGS, ft.N_FLAG), np.float32),
        np.empty(ft.MAX_ACTIONS, np.int32), np.empty((ft.MAX_ACTIONS, ft.N_ACTION), np.float32),
        np.empty(ft.MAX_ACTIONS, np.int8), np.empty(ft.MAX_ACTIONS, np.int8),
    )  # fmt: skip


@njit(cache=True)
def play_one(net, states, i, depth, room):
    """Let the policy make ``depth`` decisions in game ``i``, always playing its first choice."""
    g, flags, ids, feats, act_flag, act_card = room
    s = states[i]
    scratch = states[i : i + 1].copy()
    for _ in range(depth):
        if s.phase == e.OVER:
            return
        n = ft.encode_actions(s, scratch, ids, feats, act_flag, act_card)
        best = 0
        if n > 1:
            ft.observe(s, s.turn, g, flags)
            best = np.argmax(logits(net, g, flags, feats[:n], act_flag[:n], act_card[:n]))
        e.apply(s, ids[best])
        ft.auto_claim(s)


@njit(parallel=True, cache=True)
def play_on(net, states, depth):
    """``play_one`` for every game, across threads."""
    for i in prange(len(states)):
        play_one(net, states, i, depth, workspace())


__all__ = ["logits", "pack", "play_on", "play_one", "workspace"]
