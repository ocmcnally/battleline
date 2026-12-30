# The computer player

## Why the first version stalled

- **It trained on information it doesn't have in a game.** Its lookahead copied the real game, so it
  judged moves using the opponent's actual hand and the actual next card in the deck.
- **It imitated itself.** The policy was trained to repeat the moves it had just played.
- **Its goal was hand-tuned.** Win/loss was half of the value target; bonuses for formations and
  penalties for drawing Tactics cards made up the rest.
- **Its inputs hid the structure of the game.** Every (color, value, Flag) combination had its own
  input, so what it learned about red at Flag 2 taught it nothing about blue at Flag 7.

## What it does now

- **Features** (`battleline/ai/features.py`): each Flag is described by the formations each side can
  still reach, how much of them the hand covers, and how many cards would help. Colors are never
  named, and all nine Flags share one encoder. Each legal action is described by the Flag as it
  would look *afterwards*.
- **Network** (`battleline/ai/net.py`): about 200k weights. It scores each legal action, and lets
  actions that use the same card compare notes. Runs in plain numpy.
- **Training** (`training/train.py`): PPO self-play. The only reward is winning. The critic sees
  both hands during training; the player never does, and a test proves it.
- **Stalling**: a player can fill their hand with Tactics cards they may not play and pass forever.
  The rulebook leaves that game undecided. With a neutral reward the network learned to do exactly
  that instead of losing, so in training the player who caused the stall loses.

## Opponents

| Level | Player |
| --- | --- |
| Recruit | Rules of thumb, with some randomness (`heuristic.py`) |
| Veteran | The network, sampling its moves |
| General | The network, always playing its first choice |
