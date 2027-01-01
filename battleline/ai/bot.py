"""Computer opponents of different strengths."""

from __future__ import annotations

import functools
from pathlib import Path

import numpy as np

from ..cards import N_CARDS
from ..engine import A_CLAIM, A_DECK, OVER
from ..game import Game
from . import endgame, explain
from .analysis import Analyst
from .heuristic import HeuristicPolicy
from .net import Observation, PolicyNet
from .search import DEPTH, Search, ValueNet

WEIGHTS = Path(__file__).with_name("policy.npz")
VALUE_WEIGHTS = Path(__file__).with_name("value.npz")

# Temperature 0 always plays the favourite move; higher values wander more.
LEVELS = {
    "recruit": ("heuristic", 1.5),
    "veteran": ("network", 1.0),
    "general": ("network", 0.0),
}


@functools.cache
def _policy(kind: str):
    return PolicyNet.load(WEIGHTS) if kind == "network" else HeuristicPolicy()


@functools.cache
def _value():
    return ValueNet.load(VALUE_WEIGHTS) if VALUE_WEIGHTS.exists() else None


@functools.cache
def analyst() -> Analyst:
    """Judges positions and moves with the same networks that General plays with."""
    return Analyst(_policy("network"), _value())


class Bot:
    """``depth`` sets how many decisions "general" plays out in each imagined game.

    The default is as deep as is quick enough here: see ``search.DEPTH``.
    """

    def __init__(self, level: str = "general", seed: int | None = None, depth: int | None = None):
        kind, self.temperature = LEVELS[level]
        self.policy = _policy(kind)
        # The strongest level also looks ahead. Without the value weights it plays unaided.
        searches = kind == "network" and self.temperature == 0 and _value() is not None
        self.search = None
        if searches:
            depth = DEPTH if depth is None else depth
            self.search = Search(_value(), self.policy, depth=depth, seed=seed)
        self.observation = Observation()
        self.rng = np.random.default_rng(seed)

    def choose(self, game) -> int:
        """An action for the player to move. Uses only what that player can see."""
        if game.state.phase == OVER:
            raise ValueError("The game is over.")
        legal = game.legal_actions()
        claims = [a for a in legal if A_CLAIM <= a < A_CLAIM + 9]
        if claims:
            return claims[0]
        if len(legal) == 1:
            return legal[0]
        o = self.observation.update(game.state)
        logits = self.policy.logits(o.globals, o.flags, o.act, o.act_flag, o.act_card)
        if self.search:
            # The network can be blind to a win by an unusual move, and then never tries it.
            if DEPTH and (sure := analyst().sure_win(game.state, o.ids.tolist())) is not None:
                return sure
            return int(o.ids[self.search.choose(game.state, o.ids, logits)])
        if self.temperature > 0:
            logits = logits / self.temperature + self.rng.gumbel(size=len(logits))
        return int(o.ids[int(np.argmax(logits))])


def warm_up() -> None:
    """Compile all that bots and the analysis need, which takes about a minute the first time.

    Run ``python -m battleline.ai.bot`` once after installing, so that no player waits for it.
    Later processes load the compiled code from disk. Does nothing useful without numba.
    """
    game = Game(order=list(range(N_CARDS)))
    bots = [Bot(level, seed=0) for level in LEVELS]
    for turn in range(12):
        actions = [bot.choose(game) for bot in bots]
        game.play(game.turn, actions[turn % len(bots)])
    judge = analyst()
    judge.chance(game.state, 0)
    judge.deal_luck(game.state)
    ours = [a for a in game.legal_actions() if a < A_CLAIM]
    judge.judge(game.state, ours[0])
    judge.luck(game.state, A_DECK)
    explain.play_out(judge.net, game.state, ours[0], np.zeros((1, N_CARDS)))
    game.state.claimed[:5] = game.turn  # there is nothing to count unless somebody is close
    endgame.count(game.state, game.turn)


if __name__ == "__main__":
    warm_up()
