"""Formation strength, for finished and unfinished sides.

Strength is one integer, ``category * 64 + sum of values``, so a plain ``>`` compares two
formations exactly as the rulebook does: category first, then total. Equal integers are a tie.
"""

from __future__ import annotations

import numpy as np

from ._jit import njit
from .cards import CAVALRY, DARIUS, N_COLORS, N_TROOPS, SHIELD

HOST, SKIRMISH, BATTALION, PHALANX, WEDGE = 1, 2, 3, 4, 5
CATEGORY_NAMES = ("", "Host", "Skirmish Line", "Battalion Order", "Phalanx", "Wedge")
IMPOSSIBLE = -1


@njit(cache=True)
def popcount(mask):
    n = 0
    while mask:
        mask &= mask - 1
        n += 1
    return n


@njit(cache=True)
def fill_pool(available, colors, counts):
    """Summarise a boolean card table: a value bitmask per color, and a count per value.

    Bit ``v - 1`` of ``colors[c]`` is set when that Troop card is available.
    """
    for v in range(10):
        counts[v] = 0
    for c in range(N_COLORS):
        mask = 0
        for v in range(10):
            if available[c * 10 + v]:
                mask |= 1 << v
                counts[v] += 1
        colors[c] = mask


@njit(cache=True)
def _run_missing(values, run, pool, leader, cavalry, shield):
    """Troop cards still needed to turn ``values`` into ``run``, or -1 if it can't be done.

    Wild cards cover the gaps that no available Troop card could fill first.
    """
    if values & ~run:
        return -1
    missing = run & ~values
    if cavalry:
        if not missing & 0b10000000:
            return -1
        missing &= ~0b10000000
    if shield:
        low = missing & 0b111
        if not low:
            return -1
        pick = low & ~pool
        if not pick:
            pick = low
        missing &= ~(pick & -pick)
    if leader:
        if not missing:
            return -1
        pick = missing & ~pool
        if not pick:
            pick = missing
        missing &= ~(pick & -pick)
    if missing & ~pool:
        return -1
    return missing


@njit(cache=True)
def _top_of_color(mask, need):
    total = 0
    for v in range(9, -1, -1):
        if need == 0:
            break
        if mask >> v & 1:
            total += v + 1
            need -= 1
    return total if need == 0 else -1


@njit(cache=True)
def _best(cards, n, skip, size, fog, colors, counts):
    values = 0
    total = 0
    color = -1  # shared color of the Troop cards: -1 none yet, -2 mixed
    same_value = 0  # shared value of the Troop cards: 0 none yet, -1 mixed
    repeated = False
    leader = cavalry = shield = False
    used = 0
    for i in range(n):
        if i == skip:
            continue
        card = int(cards[i])  # table cells are 8-bit; the arithmetic below is not
        used += 1
        if card < N_TROOPS:
            v = card % 10 + 1
            c = card // 10
            if values >> (v - 1) & 1:
                repeated = True
            values |= 1 << (v - 1)
            total += v
            color = c if color == -1 or color == c else -2
            same_value = v if same_value == 0 or same_value == v else -1
        elif card <= DARIUS:
            leader = True
        elif card == CAVALRY:
            cavalry = True
        elif card == SHIELD:
            shield = True
    need = size - used
    wild_total = 10 * leader + 8 * cavalry + 3 * shield

    if not fog:
        if not repeated and color != -2:
            best = -1
            for hi in range(10, size - 1, -1):
                run = ((1 << size) - 1) << (hi - size)
                for c in range(N_COLORS):
                    if color >= 0 and c != color:
                        continue
                    if _run_missing(values, run, colors[c], leader, cavalry, shield) >= 0:
                        best = hi
                        break
                if best > 0:
                    return WEDGE * 64 + size * best - size * (size - 1) // 2

        if same_value >= 0:
            for v in range(10, 0, -1):
                if same_value > 0 and v != same_value:
                    continue
                if (cavalry and v != 8) or (shield and v > 3):
                    continue
                if counts[v - 1] >= need:
                    return PHALANX * 64 + size * v

        if color != -2:
            best = -1
            for c in range(N_COLORS):
                if color >= 0 and c != color:
                    continue
                extra = _top_of_color(colors[c], need)
                if extra > best:
                    best = extra
            if best >= 0:
                return BATTALION * 64 + total + wild_total + best

        if not repeated:
            pool = 0
            for v in range(10):
                if counts[v] > 0:
                    pool |= 1 << v
            for hi in range(10, size - 1, -1):
                run = ((1 << size) - 1) << (hi - size)
                if _run_missing(values, run, pool, leader, cavalry, shield) >= 0:
                    return SKIRMISH * 64 + size * hi - size * (size - 1) // 2

    for v in range(10, 0, -1):
        if need == 0:
            break
        take = min(need, counts[v - 1])
        total += take * v
        need -= take
    if need > 0:
        return IMPOSSIBLE
    return HOST * 64 + total + wild_total


@njit(cache=True)
def best_strength(cards, n, size, fog, colors, counts):
    """Best strength ``cards[:n]`` can reach as a ``size``-card formation.

    ``colors`` and ``counts`` describe the Troop cards that may still join (see ``fill_pool``).
    Returns ``IMPOSSIBLE`` when too few remain. If a side holds more cards than it needs, which
    only happens when Mud is moved away, its best ``size`` cards count.
    """
    if n <= size:
        return _best(cards, n, -1, size, fog, colors, counts)
    best = IMPOSSIBLE
    for skip in range(n):
        value = _best(cards, n, skip, size, fog, colors, counts)
        if value > best:
            best = value
    return best


_NO_COLORS = np.zeros(N_COLORS, dtype=np.int64)
_NO_COUNTS = np.zeros(10, dtype=np.int64)


def strength(cards: list[int], size: int = 3, fog: bool = False) -> int:
    """Strength of a finished formation."""
    row = np.array(cards, dtype=np.int8)
    return int(best_strength(row, len(cards), size, fog, _NO_COLORS, _NO_COUNTS))


def describe(value: int) -> tuple[str, int]:
    """``(category name, total)`` for a strength integer."""
    return CATEGORY_NAMES[value // 64], value % 64
