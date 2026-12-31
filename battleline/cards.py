"""Card identities.

Every card is a small integer:

    0-59    Troop cards, ``color * 10 + (value - 1)``
    60-69   Tactics cards, in the order of ``TACTICS``
"""

from __future__ import annotations

COLORS = ("red", "orange", "yellow", "green", "blue", "purple")
TACTICS = (
    "alexander",
    "darius",
    "companion_cavalry",
    "shield_bearers",
    "fog",
    "mud",
    "scout",
    "redeploy",
    "deserter",
    "traitor",
)

N_COLORS = 6
N_TROOPS = 60
N_TACTICS = 10
N_CARDS = N_TROOPS + N_TACTICS
NO_CARD = -1

ALEXANDER, DARIUS, CAVALRY, SHIELD, FOG, MUD, SCOUT, REDEPLOY, DESERTER, TRAITOR = range(60, 70)


def troop(color: str, value: int) -> int:
    if not 1 <= value <= 10:
        raise ValueError(f"Troop value must be 1-10, got {value}")
    return COLORS.index(color) * 10 + value - 1


def tactic(name: str) -> int:
    return N_TROOPS + TACTICS.index(name)


def is_troop(card: int) -> bool:
    return 0 <= card < N_TROOPS


def code(card: int) -> str:
    """Stable text id used on the wire: ``red-7``, ``companion_cavalry``."""
    if is_troop(card):
        return f"{COLORS[card // 10]}-{card % 10 + 1}"
    return TACTICS[card - N_TROOPS]


def parse(text: str) -> int:
    if text in TACTICS:
        return tactic(text)
    color, _, value = text.partition("-")
    if color not in COLORS or not value.isdigit():
        raise ValueError(f"Unknown card {text!r}")
    return troop(color, int(value))
