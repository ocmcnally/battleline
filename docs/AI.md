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

- **Endless passing**: the rules let two players who hold playable Tactics cards pass forever. Once
  both have passed twice in a row, `encode_actions` stops offering a bot the pass if it has any
  other move.

## Looking ahead

General does not simply play the network's favourite move (`battleline/ai/search.py`):

1. Take the network's top few actions.
2. Imagine a deal of every card the player cannot see. The sizes of the opponent's hand and the
   decks, and cards the player put back with Scout, stay as they are. The real hidden cards are
   never read; tests reshuffle them and check that the choice stays the same.
3. Try each action in that imagined game and let the network play both sides for 12 more
   decisions (`rollout.py`). The critic from training (`value.npz`) then says who is winning. It
   sees both hands, which is fair because both are imagined or the player's own.
4. Repeat for 32 imagined deals, the same ones for every action, and play the action with the best
   average. The network's own preference counts too.

Playing on needs numba. Without it, General uses 16 deals and asks the critic straight after the
action. Without `value.npz` it plays the network's first choice. `python -m battleline.ai.bot`
compiles everything ahead of time, so that no player has to wait for it.

`policy.npz` and `value.npz` should come from the same training run: `training.train` writes both.

How far to trust the search over the network matters as much as how deep it looks (`TAU` in
`search.py`: the smaller, the more trust). The network is nearly certain of most of its choices, so a
cautious search rarely overruled it. All scores below are over pairs of games on the same deal with the
seats swapped, against the network alone (iteration 441 of the first training run):

| Search, with numba unless noted | Games | Score |
| --- | --- | --- |
| 16 deals, 8 decisions deep, cautious (`TAU` 0.03, unlikely actions skipped) | 1,000 | 61.2% ± 1.3 |
| The same, trusting (`TAU` 0.01, nothing skipped) | 1,000 | 68.4% ± 1.4 |
| Without numba: 16 deals, critic only, cautious | 3,000 | 54.3% ± 0.8 |

General uses the trusting settings with 32 deals and 12 decisions. A decision takes 44 ms on average
and 84 ms at most on one core of an Apple laptop; without numba, 64 ms and 398 ms.

## Judging positions and moves

After a game, the review page shows who was winning at each turn and grades every decision
(`battleline/ai/analysis.py`, run in the background by `server/review.py`). It uses the same parts as
the search above, for three separate questions:

- **Who is winning?** Both hands are taken as they are and only the order of the decks is imagined.
  48 deals are played on for 12 decisions, then judged by the critic.
- **How good was the move?** Only what its player could see counts, so all hidden cards are imagined.
  The network's eight favourite actions are tried in 32 deals and the best three in 96 more. The
  winner is then compared with the move played in *new* deals, because the first ones flatter
  whichever came out on top: 100 at a time, until the standard error is 0.4 points or after 800. Drawing
  with a Flag still to claim is compared with claiming it first.
- **How lucky was the draw?** Both hands are taken as they are. The critic judges the position after the
  card that came and after every other card that could have come; luck is the difference from their
  average. A card returned with Scout is no luck. The opening hands are compared with an average deal.

The difference in winning chance sets the grade: from half a point "good", from 2 points "fine", from 5
"loose", from 10 "mistake" and from 20 "blunder". Anything less, or less than the standard error, is
"best". There are no grades for brilliance, since the analysis cannot find moves that General's network
would not consider.

`python -m training.check_analysis` measures whether this can be trusted. With the first weights:

- **Calibration**, 2,773 positions from 500 games of Veteran against itself: positions given 25% were
  won 23% of the time, 55% won 53%, 75% won 71%, 85% won 77% and 97% won 95%.
- **Grades against the truth**, 24 games between bots. The graded move and the suggested one were
  played out to the end 200 times on new deals, without the critic:

  | Grade | Moves | Loss shown | Loss when played out |
  | --- | --- | --- | --- |
  | Fine (a sample) | 13 | 4.7% | 5.5% ± 1.5 |
  | Loose | 28 | 8.6% | 7.9% ± 0.8 |
  | Mistake | 10 | 14.8% | 17.1% ± 2.3 |
  | Blunder | 10 | 45.8% | 48.0% ± 7.5 |

  The same network plays these games out, so this shows that the numbers are consistent, not that
  the network's idea of good play is right.
- **Players**, 72 games between bots: per turn Recruit gave away 2.1 points on average, Veteran 1.1
  and General 0.1. The summary compares a player with these. General is flattered, as it chooses its
  moves in much the same way. Averages hide a wide spread: half of Veteran's games were under 0.2.
- **Luck**, 400 games of Veteran against itself: each point of luck was worth 1.00 points of winning.
  Players more than 40 points lucky won 91% of their games, those more than 40 unlucky 12%, and
  those within 5 points of even 53%. Half of all games were decided by less than 21 points of luck.

`TYPICAL` in `client/src/game/ReviewPanel.tsx` and `FIRST_PLAYER` in `analysis.py` belong to these
weights and need measuring again when the weights change.

## Opponents

| Level | Player |
| --- | --- |
| Recruit | Rules of thumb, with some randomness (`heuristic.py`) |
| Veteran | The network, sampling its moves |
| General | The network with search |
