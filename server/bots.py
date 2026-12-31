"""Names for the computer players that change whenever their strength might."""

from __future__ import annotations

import functools
import hashlib
from pathlib import Path

from battleline._jit import JIT
from battleline.ai import bot as ai

FILES = Path(ai.__file__).parent
MEASURED = Path(__file__).with_name("bot_ratings.json")  # written by training.rate_bots


@functools.cache
def identity(level: str) -> str:
    """Such as ``general-1f3a9c20``: a level, and a hash of what decides how well it plays.

    That is its rules of thumb, or its weights and temperature and, if it looks ahead, how far.
    Looking ahead is worth more with numba, so the same weights with and without it are two bots.
    """
    kind, temperature = ai.LEVELS[level]
    settings: dict = {"kind": kind, "temperature": temperature}
    files = ["heuristic.py"] if kind == "heuristic" else ["policy.npz"]
    if search := getattr(ai.Bot(level), "search", None):
        files.append("value.npz")
        settings["numba"] = JIT
        settings["sure_wins"] = JIT  # whether it looks for wins that can be counted
        if JIT:  # without it nothing is played on
            settings["takes_flags"] = True  # imagined players take what the network overlooks
        settings |= {k: v for k, v in vars(search).items() if isinstance(v, int | float)}
    digest = hashlib.sha256(repr(sorted(settings.items())).encode())
    for name in files:
        digest.update((FILES / name).read_bytes())
    return f"{level}-{digest.hexdigest()[:8]}"
