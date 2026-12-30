"""A single game: dealing, checked moves, player views, and replayable records."""

from __future__ import annotations

import random
from dataclasses import dataclass, field

import numpy as np

from . import engine as e
from .cards import FOG, MUD, N_CARDS, N_TROOPS, code
from .formations import describe, strength


class IllegalAction(ValueError):
    pass


@dataclass
class Event:
    """Something that happened. ``secret`` fields are visible only to ``player``."""

    player: int
    kind: str
    public: dict = field(default_factory=dict)
    secret: dict = field(default_factory=dict)

    def seen_by(self, viewer: int | None) -> dict:
        out = {"player": self.player, "kind": self.kind, **self.public}
        if viewer is None or viewer == self.player:
            out |= self.secret
        return out


class Game:
    """Wraps one engine state. Players are seats 0 and 1."""

    def __init__(
        self, *, first: int = 0, advanced: bool = False, order: list[int] | None = None
    ) -> None:
        if order is None:
            order = list(range(N_CARDS))
            random.SystemRandom().shuffle(order)
        self.first = first
        self.advanced = advanced
        self.order = order
        self.actions: list[int] = []
        self.events: list[Event] = []
        self.resigned: int | None = None
        self.state = e.new_states(1)[0]
        e.deal(self.state, np.array(order, dtype=np.int8), first, int(advanced))

    # ── Status ───────────────────────────────────────────────────────────────

    @property
    def turn(self) -> int:
        return int(self.state.turn)

    @property
    def phase(self) -> str:
        return e.PHASES[self.state.phase]

    @property
    def over(self) -> bool:
        return bool(self.state.phase == e.OVER)

    @property
    def winner(self) -> int | None:
        """The winning seat, or None while playing or if the game was a dead draw."""
        w = int(self.state.winner)
        return w if w in (0, 1) else None

    def flags_won(self, player: int) -> int:
        return int((self.state.claimed == player).sum())

    # ── Playing ──────────────────────────────────────────────────────────────

    def legal_actions(self) -> list[int]:
        mask = np.zeros(e.N_ACTIONS, dtype=np.int8)
        e.legal_mask(self.state, mask)
        return np.flatnonzero(mask).tolist()

    def play(self, player: int, action: int) -> Event:
        if self.over:
            raise IllegalAction("The game is over.")
        if player != self.turn:
            raise IllegalAction("It is not your turn.")
        if action not in self.legal_actions():
            raise IllegalAction("That move is not allowed.")
        event = self._event(player, action)
        e.apply(self.state, action)
        self.actions.append(int(action))
        self.events.append(event)
        return event

    def forfeit(self, player: int, reason: str = "resign") -> None:
        """End the game in the opponent's favour (resignation or a lost clock)."""
        if self.over:
            raise IllegalAction("The game is over.")
        self.resigned = player
        self.state.winner = 1 - player
        self.state.phase = e.OVER
        self.events.append(Event(player, reason))

    # ── Describing actions ───────────────────────────────────────────────────

    def describe(self, action: int) -> dict:
        """An action as the client sees it: an id plus the cards and Flags it involves."""
        out: dict = {"id": int(action)}
        s, me = self.state, self.turn
        if action < e.A_TACTIC:
            card, flag = divmod(action, e.N_FLAGS)
            return out | {"kind": "play", "card": code(card), "flag": flag}
        if action < e.A_SCOUT:
            index, flag = divmod(action - e.A_TACTIC, e.N_FLAGS)
            return out | {"kind": "play", "card": code(N_TROOPS + index), "flag": flag}
        if action == e.A_SCOUT:
            return out | {"kind": "scout"}
        if action < e.A_DESERTER:
            flag, slot = divmod(action - e.A_REDEPLOY, 6)
            return out | {"kind": "redeploy", "target": self._at(me, flag, slot), "flag": flag}
        if action < e.A_TRAITOR:
            flag, slot = divmod(action - e.A_DESERTER, 6)
            return out | {"kind": "deserter", "target": self._at(1 - me, flag, slot), "flag": flag}
        if action < e.A_PLACE:
            flag, slot = divmod(action - e.A_TRAITOR, e.MAX_SLOTS)
            return out | {"kind": "traitor", "target": self._at(1 - me, flag, slot), "flag": flag}
        if action < e.A_DISCARD:
            return out | {"kind": "place", "card": code(s.held), "flag": action - e.A_PLACE}
        if action == e.A_DISCARD:
            return out | {"kind": "discard", "card": code(s.held)}
        if action < e.A_RETURN:
            return out | {"kind": "draw", "deck": ("troops", "tactics")[action - e.A_DECK]}
        if action < e.A_CLAIM:
            return out | {"kind": "return", "card": code(action - e.A_RETURN)}
        if action < e.A_END:
            return out | {"kind": "claim", "flag": action - e.A_CLAIM}
        return out | {"kind": "pass" if s.phase == e.PLAY else "end"}

    def _at(self, player: int, flag: int, slot: int) -> str:
        if slot == e.SLOT_FOG:
            return code(FOG)
        if slot == e.SLOT_MUD:
            return code(MUD)
        return code(self.state.side[player, flag, slot])

    def _event(self, player: int, action: int) -> Event:
        info = self.describe(action)
        del info["id"]
        kind = info.pop("kind")
        secret: dict = {}
        if kind == "draw":
            deck = action - e.A_DECK
            secret["card"] = code(self.state.deck[deck, self.state.deck_n[deck] - 1])
        elif kind == "return":
            card = info.pop("card")
            info["deck"] = "troops" if action - e.A_RETURN < N_TROOPS else "tactics"
            secret["card"] = card
        elif kind in ("place", "discard"):
            info["from"] = int(self.state.held_from)
        return Event(player, kind, info, secret)

    # ── Views ────────────────────────────────────────────────────────────────

    def view(self, viewer: int, *, reveal: bool = False) -> dict:
        """Everything ``viewer`` may see. ``reveal`` also shows the opponent's hand."""
        s, me, opp = self.state, viewer, 1 - viewer
        my_turn = not self.over and self.turn == me

        def who(seat: int) -> str | None:
            return {me: "me", opp: "opp"}.get(int(seat))

        flags = []
        for f in range(e.N_FLAGS):
            flags.append(
                {
                    "needs": int(e.slots(s, f)),
                    "claimed": who(s.claimed[f]),
                    "fog": who(s.fog[f]),
                    "mud": who(s.mud[f]),
                    "mine": self._side(me, f),
                    "theirs": self._side(opp, f),
                }
            )
        view = {
            "phase": self.phase,
            "turn": None if self.over else who(self.turn),
            "winner": who(s.winner) if self.over else None,
            "drawn_game": self.over and self.winner is None,
            "ply": int(s.ply),
            "advanced": self.advanced,
            "flags": flags,
            "hand": self._hand(me),
            "opp_hand": {
                "troops": int(s.hand[opp, :N_TROOPS].sum()),
                "tactics": int(s.hand[opp, N_TROOPS:].sum()),
            },
            "decks": {"troops": int(s.deck_n[0]), "tactics": int(s.deck_n[1])},
            "known_top": {
                name: [code(s.deck[d, s.deck_n[d] - 1 - i]) for i in range(int(s.known_top[me, d]))]
                for d, name in enumerate(("troops", "tactics"))
            },
            "discards": {
                key: [
                    code(s.discard[i]) for i in range(int(s.discard_n)) if s.discard_side[i] == seat
                ]
                for key, seat in (("mine", me), ("theirs", opp))
            },
            "tactics_played": {"me": int(s.tactics_played[me]), "opp": int(s.tactics_played[opp])},
            "held": code(s.held) if s.held >= 0 else None,
            "scout_left": int(s.scout_left),
            "legal": [self.describe(a) for a in self.legal_actions()] if my_turn else [],
        }
        if reveal:
            view["opp_cards"] = self._hand(opp)
        return view

    def _hand(self, player: int) -> list[str]:
        return [code(c) for c in np.flatnonzero(self.state.hand[player])]

    def _side(self, player: int, flag: int) -> dict:
        s = self.state
        cards = s.side[player, flag, : s.side_n[player, flag]].tolist()
        size = int(e.slots(s, flag))
        formation = None
        if len(cards) >= size:
            fog = bool(s.fog[flag] != e.NOBODY)
            name, total = describe(strength(cards, size, fog))
            formation = {"name": "Total" if fog else name, "total": total}
        return {"cards": [code(c) for c in cards], "formation": formation}

    # ── Records ──────────────────────────────────────────────────────────────

    def record(self) -> dict:
        """The smallest description that reproduces this game exactly."""
        return {
            "version": 1,
            "first": self.first,
            "advanced": self.advanced,
            "order": list(self.order),
            "actions": list(self.actions),
            "forfeit": [self.resigned, self.events[-1].kind] if self.resigned is not None else None,
        }

    @classmethod
    def from_record(cls, record: dict, upto: int | None = None) -> Game:
        game = cls(first=record["first"], advanced=record["advanced"], order=record["order"])
        actions = record["actions"]
        for action in actions if upto is None else actions[:upto]:
            game.play(game.turn, action)
        if upto is None and record.get("forfeit"):
            game.forfeit(*record["forfeit"])
        return game
