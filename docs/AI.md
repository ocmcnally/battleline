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
  48 deals are played on for 12 decisions, then judged by the critic. The player to move begins with
  the strongest action found below. Beginning with the network's favourite made positions look worse
  than they were wherever that was poor.
- **How good was the move?** Only what its player could see counts, so all hidden cards are imagined.
  The network's eight favourite actions are tried in 32 deals at a time, up to 128, and those clearly
  behind drop out. The network's own preference breaks near ties only: at most 1.5 points. The winner is then compared with the move played in *new* deals, because the first
  ones flatter whichever came out on top: 100 at a time, until the standard error is 0.4 points (or a
  tenth of a larger loss) or after 800. Drawing
  with a Flag still to claim is compared with claiming it first.
- **How lucky was the draw?** Both hands are taken as they are. The critic judges the position after the
  card that came and after every other card that could have come; luck is the difference from their
  average. A card returned with Scout is no luck. The opening hands are compared with an average deal.

The difference in winning chance sets the grade: from half a point "good", from 1 point "fine", from 2
"loose", from 10 "mistake" and from 20 "blunder". Anything less, or less than the standard error, is
"best". It is the "only move" if every other action tried gave away 10 points or more. It is a "missed win"
if at least 10 points went and a chance of 75% or more with them. The other actions
are listed with their chances too; those that dropped out early are rougher. There are no grades for brilliance, since the analysis cannot find moves that General's network
would not consider.

### Reasons

Clicking one of the strongest moves shows what sets it apart (`battleline/ai/explain.py`), and so does
the text under the table after a weak or an only move. No language model is involved: the server sends
facts, and `client/src/game/Why.tsx` has one sentence for each kind. The best move is held against the
one played, or else the runner-up, and all others against the best. There are at most two facts, and
none if nothing clear separates the moves. They come from two sources:

- **The rules.** What each move leaves at every Flag, by what its player could see: a side that no unseen
  Troop card beats, a claim that a card in hand would prove next turn, a finished formation that one or
  two cards still beat and how many of the opponent's possible hands have them, a Flag given up or
  reopened. A card on the table can prove a Flag somewhere else, and that is pointed out.
- **Counting.** If a move gave away 5 points or more, or was the only one, both moves are played out to
  the end in the same 200 imagined deals, which adds about a tenth to the analysis. A rule about a Flag
  is only given as the reason if that Flag then does better. If there is room left, the Flag that is won
  much more often is named.

The network's own follow-ups can make a count misleading. In one game yellow 8 at Flag 3 was far better
than purple 2 at Flag 1. Played on by the network, that won Flag 9 39% of the time instead of 15%; with
search on both sides it was 28% and 24%. The real reasons were that Flag 3 could no longer be beaten, and
that yellow 8 was the last 8, so that purple 2 could claim Flag 8. So counts come after the rules, only
for Flags that the moves have to do with, and only from 15 points up. Over 62 pairs of
plausible moves with a clear count, both also played out 8 times with search on both sides: the 34 that
pass this test claimed a gap of 28 points on average and search showed 24 ± 4 (9% went the other way); the
28 left out claimed 17 and showed 12 ± 4 (14% the other way).

`python -m training.check_analysis` measures whether this can be trusted. With the first weights:

- **Calibration**, 4,010 positions from 720 games of Veteran against itself: positions given 7% were
  won 8% of the time, 32% won 30%, 50% won 49%, 69% won 70% and 92% won 90%.
- **Grades against the truth**, 48 games between bots. The graded move and the suggested one were
  played out to the end 200 times on new deals, without the critic. "Fine" then meant 2 to 5 points and
  "loose" 5 to 10:

  | Grade | Moves | Loss shown | Loss when played out |
  | --- | --- | --- | --- |
  | Good (half of them) | 123 | 1.1% | 1.0% ± 0.4 |
  | Fine (half of them) | 111 | 3.2% | 3.4% ± 0.4 |
  | Loose | 66 | 6.7% | 7.2% ± 0.6 |
  | Mistake | 26 | 13.1% | 14.4% ± 1.2 |
  | Blunder | 22 | 40.9% | 42.1% ± 5.5 |

  The same network plays these games out, so this shows that the numbers are consistent, not that
  the network's idea of good play is right. A single small loss can still be wrong: 44% of the "good"
  moves showed no loss when played out, though 200 games are too few to settle one move.
- **Repeatability**: a second analysis with other imagined deals gave the same grade 96% of the time.
- **Players**, the same 48 games: per turn Recruit gave away 2.1% on average, Veteran 1.4% and General
  0.2%. The summary compares a player with these. General is flattered, as it chooses its moves in much
  the same way.
- **Luck**, 720 games of Veteran against itself: each point of luck was worth 0.94 points of winning.
  Players more than 40 points lucky won 84% of their games, those more than 40 unlucky 9%.

`TYPICAL` in `client/src/game/ReviewPanel.tsx` and `FIRST_PLAYER` in `analysis.py` belong to these
weights and need measuring again when the weights change.

## Opponents

| Level | Player |
| --- | --- |
| Recruit | Rules of thumb, with some randomness (`heuristic.py`) |
| Veteran | The network, sampling its moves |
| General | The network with search |
