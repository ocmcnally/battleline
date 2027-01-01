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

1. If some action wins for certain, now or next turn whatever the opponent holds, play it. This counts
   hands instead of guessing (`endgame.py`) and checks every legal action.
2. Otherwise take the network's top eight actions, and the four of the others that do best in a quick
   look: six imagined deals, two decisions deep.
3. Imagine a deal of every card the player cannot see. The sizes of the opponent's hand and the
   decks, and cards the player put back with Scout, stay as they are. The real hidden cards are
   never read; tests reshuffle them and check that the choice stays the same.
4. Try each action in that imagined game and let the network play both sides for 12 more
   decisions (`rollout.py`). The critic from training (`value.npz`) then says who is winning. It
   sees both hands, which is fair because both are imagined or the player's own.
5. Repeat for 32 imagined deals, the same ones for every action. Those clearly behind drop out, and the
   rest go on for up to 128. Play the action with the best average. The network's own preference counts
   too, but for 1.5 points of winning chance at most.

Steps 1 and 2 and the limit in step 5 are there because the network can be all but certain and wrong. In
games against a person, General passed up 9 of 46 certain wins, one of them ranked 20th by the network,
and played a move 5 points worse than one it had tried, since the network's preference outweighed that.

Playing on needs numba. Without it, General uses 16 deals and asks the critic straight after the
action, tries the network's top four only, and skips step 1. Without `value.npz` it plays the network's first choice. `python -m battleline.ai.bot`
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

Since then, General against its previous version, both with the trusting settings, 32 deals and 12 decisions:

| Change | Games | Score |
| --- | --- | --- |
| Eight actions instead of four | 600 | 55.2% ± 1.8 |
| Four more by a quick look, up to 128 deals, preference limited | 400 | 54.2% ± 2.1 |

Both sides took certain wins in the second match. A decision takes about 0.4 seconds on average on a busy
Apple laptop, and without numba 64 ms. A slow or busy machine makes it slower, not weaker: thinking stops
only after 20 seconds. The limit was 2 seconds until a laptop with other heavy work on it was found to
get through a third of the usual playouts in that time. Nothing else about the play changed, so General
kept its measured rating.

## Judging positions and moves

After a game, the review page shows who was winning at each turn and grades every decision
(`battleline/ai/analysis.py`, run in the background by `server/review.py`). That takes a minute or more of
processor time, so the server does it while the game is played, standing still whenever a bot is thinking,
and shows nothing until the game is over. It uses the same parts as the search above, for three separate
questions:

- **Who is winning?** Both hands are taken as they are and only the order of the decks is imagined.
  200 deals are played on for 12 decisions, then judged by the critic. The player to move begins with
  the strongest action found below. Beginning with the network's favourite made positions look worse
  than they were wherever that was poor.
- **How good was the move?** Only what its player could see counts, so all hidden cards are imagined.
  The network's eight favourite actions are tried in 32 deals at a time, up to 128, and those clearly
  behind drop out. The network's own preference breaks near ties only: at most 1.5 points. The winner is then compared with the move played in *new* deals, because the first
  ones flatter whichever came out on top: 100 at a time, until the standard error is 0.4 points (or a
  tenth of a larger loss) or after 800. The chance shown comes from those deals too. Drawing
  with a Flag still to claim is compared with claiming it first. Choosing a deck reveals nothing, so the
  best draw is worth exactly what the card played before it was, and is shown that way.
- **How lucky was the draw?** Both hands are taken as they are. The critic judges the position after the
  card that came and after every other card that could have come; luck is the difference from their
  average. The critic can miss that a card wins the game, so the draw is also played on in 200 deals, once
  with this card and once with one left to chance, and the critic's figure is moved to within two standard
  errors of the result. A card returned with Scout is no luck. The opening hands are compared with an average deal.

The difference in winning chance sets the grade: from half a point "good", from 1 point "fine", from 2
"loose", from 5 "mistake" and from 10 "blunder". Anything less, or less than the standard error, is
"best". It is the "only move" if every other action tried gave away 10 points or more. It is a "missed win"
if at least 10 points went and the lead with them: the best action left its player at 50% or more, and this
one below. The other actions are listed with their chances too; those that dropped out early are rougher. There are no grades for brilliance, since the analysis cannot find moves that General's network
would not consider, apart from certain wins (see below).

### Who plays the imagined games

The network plays both sides, since it is quick, but it overlooks things, above all with Tactics cards. In
one game a player held Traitor and could win with it on the spot. The network ranked that play 8th of 31,
so in no imagined game was it ever made: the chart said 0% one turn and 100% the next. So two rules come
before the network's first choice (`play_one` in `battleline/ai/rollout.py`): win at once if you can, and win
a Flag if you can and the first choice wins none. The network with these rules scored 55.3% ± 0.4 against
the network without them over 10,000 games. The first rule alone scored 53.8% ± 0.2 over 12,000.
General's search uses the same imagined games. There the rules made no measurable difference, 49.0% ± 2.5
over 400 games with a lighter search, so General kept its rating.

### Reasons

Clicking one of the strongest moves shows what sets it apart (`battleline/ai/explain.py`), and so does
the text under the table after a weak or an only move. No language model is involved: the server sends
facts, and `client/src/game/Why.tsx` has one sentence for each kind. The best move is held against the
one played, or else the runner-up, and all others against the best. There are at most two facts, and
none if nothing clear separates the moves. They come from two sources:

- **The rules.** What each move leaves at every Flag, by what its player could see: a side that no unseen
  Troop card beats, a claim that a card in hand would prove next turn, a finished formation that few
  cards still beat, a Flag the opponent could claim next turn, how many of their possible hands have the
  cards for that, Tactics cards included, a Flag given up or
  reopened. A card on the table can prove a Flag somewhere else, and that is pointed out.
- **Counting games.** If a move gave away 5 points or more, or was the only one, both moves are played out to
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

### The end of the game

Solving whole endgames was tried and does not work here. Of 1,181 games of Veteran against itself, 1%
ever emptied the Troop deck, and 30% got it down to five cards, so the opponent's hand is almost never
known. Even with every card face up, a search of 100,000 nodes settled 9 of 10 positions one
turn before the end of a game, 5 of 10 two turns before it and 1 of 9 four turns before it. It would also answer the wrong
question, since it assumes that both players see everything.

One thing can be counted exactly without that assumption (`battleline/ai/endgame.py`): whether a move wins
next turn. In between the opponent plays one card, and every card they could hold is tried everywhere it
could go. A hand stops the win if it has a card that does, so the possible hands can be counted: "This wins
next turn against 111,384 of 148,512 possible hands". My next move is made after seeing their reply, so
nobody is assumed to see a hidden card. The hands that let the opponent win at once are counted the same
way. A test compares both counts with playing out every hand, reply and answer in full.

What the numbers mean:

- Every hand that fits what the player saw counts the same, whatever the opponent's play suggested.
- The card drawn in between is left out, and against the other hands the win is only delayed. So the share
  is the least the chance of winning can be. In the same way the hands that win for the opponent
  cap it. Where an estimate lies outside these limits, the limit replaces it.
- If a move wins against every hand, it is a certain win, and any move without one is graded against that.
  All legal moves are tried for this, not only the network's favorites.

In 25 games (11 against people, 14 of Veteran against itself) some move could win next turn against at
least some hands in 20, and against every hand in 10, leaving out turns where a win was there at once. In
15 games graded in full, 26 of 246 decisions near the end had a certain win, now or next turn, and 7 of
those were missed. It takes about a second of processor time per game.

`python -m training.check_analysis` measures whether this can be trusted. With the first weights:

- **Calibration**, 4,010 positions from 720 games of Veteran against itself: positions given 7% were
  won 8% of the time, 32% won 30%, 50% won 49%, 69% won 70% and 92% won 90%.
- **Grades against the truth**, 48 games between bots. The graded move and the suggested one were
  played out to the end 200 times on new deals, without the critic:

  | Grade | Moves | Loss shown | Loss when played out |
  | --- | --- | --- | --- |
  | Good (half of them) | 59 | 0.7% | 1.3% ± 0.5 |
  | Fine (half of them) | 96 | 1.5% | 1.7% ± 0.4 |
  | Loose | 253 | 3.1% | 2.9% ± 0.3 |
  | Mistake | 117 | 8.7% | 9.3% ± 0.6 |
  | Blunder | 18 | 35.3% | 36.8% ± 4.6 |

  The same network plays these games out, so this shows that the numbers are consistent, not that
  the network's idea of good play is right. A single small loss can still be wrong: 36% of the "good"
  moves showed no loss when played out, though 200 games are too few to settle one move.
- **Repeatability**: a second analysis with other imagined deals gave the same grade 92% of the time.
- **Players**, the same 48 games: per turn Recruit gave away 2.3% on average, Veteran 1.7% and General
  0.1%. The summary compares a player with these. General is flattered, as it chooses its moves in much
  the same way.
- **Luck**, 720 games of Veteran against itself: each point of luck was worth 0.94 points of winning.
  Players more than 40 points lucky won 84% of their games, those more than 40 unlucky 9%.

`TYPICAL` in `client/src/game/ReviewPanel.tsx` and `FIRST_PLAYER` in `analysis.py` belong to these
weights and need measuring again when the weights change.

## General statistics

The Statistics page shows what happens when General plays itself: how good each card is, which deck it
draws from, how games end. `training/gather_statistics.py` plays the games and writes
`client/src/statistics.json`, which records the bot, the number of games and a standard error for
every number. Run it again after the network changes:

```sh
caffeinate -i python -m training.gather_statistics --games 800
```

**The 800 games there now were played by an earlier General**: 8 candidate moves, 32 deals and 12
decisions deep, with no other help (`general-04c3e4f1` in the file, on 2026-12-31). Changes to its
search after that are not in these numbers, and the page says so. When gathering again, remove
`CANDIDATES` from the script if General's own setting should count, and the sentence about the
earlier version from `client/src/pages/Statistics.tsx`.

Playing takes hours. The games are kept in `runs/statistics/`, so that an interrupted run carries on
where it stopped, and a change to what is measured needs no new games.

- **What a card is worth** is measured by results. Which card comes off a deck is chance, so "how did
  whoever drew it do?" is fair to every card; "how did whoever played it do?" is not. Each draw
  compares the card that came with the others still in the deck, and the chance before the draw and
  the luck of later draws are taken off the result, which removes noise and favours no card. Left out
  are cards that Scout had put back, which don't come by chance, and those drawn with Scout, which may
  go back.
- **The network's opinion of cards is not used.** Without looking ahead it misses good moves with
  Redeploy and Traitor. Checked against the results, and next to the average card of the same deck,
  its Tactics numbers were within the error, but it made the difference between good and bad Troop
  cards too small.
- **Tactics against Troop cards** can't be measured by results, since General chooses the deck. The
  critic judges every card that could have come, two draws a game are also played out to the end by the
  network alone, and the average difference is added. This probably undervalues Tactics cards. A real
  check would play on with full search from the same position after either draw; an error of 1.5
  points needs some 1,600 pairs, about three hours.
- **Flags** are also played out by the network alone. General's results after its 5,278 claims fit the
  critic's chances to within 2 points at every distance from the middle. That supports the outer
  Flags being worth least, but can't confirm the order of the others.
- **Going first and first moves** are played out to the end by the network alone, which is quick
  enough for the many games that such small differences need. General's own games, with the luck of
  the draw taken off each result, say 46.8% ± 2.9 for going first, next to 47.8% ± 0.7.
- **Opening hands** are judged by the critic. Playing 20,000 of them out gave the same: the best tenth
  won 13.2 points more than average, and the critic had said 13.1. In General's 800 games good
  hands mattered slightly more than that, 1.3 ± 0.4 times as much, which is within the error.
- **Who has drawn a Tactics card by turn X** counts a player's own turns and every card from the
  Tactics deck, also those drawn with Scout. All 1,600 players count at every turn; after a game ends
  they stay at what they had, so the share never falls.
- **Shares and effects** must not be confused on the page. `charts.tsx` makes every chart say which it
  is: a share is a plain percentage with a range, in gray; an effect is signed, in points of winning
  chance, in blue or red, and says what it is compared with.
- **Ranks**: cards share a rank unless one is better by more than two standard errors.

All this describes General against General. Another player may get more, or less, out of a card.

## Opponents

| Level | Player |
| --- | --- |
| Recruit | Rules of thumb, with some randomness (`heuristic.py`) |
| Veteran | The network, sampling its moves |
| General | The network with search |
