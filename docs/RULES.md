# Rules, and where they live

The engine follows the GMT Games rulebook (© 2000, Reiner Knizia). All of it is in
`battleline/engine.py` and `battleline/formations.py`; `tests/test_rules.py` has a test per rule.

## Summary

- Nine Flags. 60 Troop cards (six colors, 1–10), 10 Tactics cards. Seven Troops are dealt to each player.
- On your turn: play one card, claim any Flags you can prove, draw one card from either deck.
- Formations, high to low: **Wedge** (same color, consecutive), **Phalanx** (same value),
  **Battalion Order** (same color), **Skirmish Line** (consecutive), **Host** (anything else).
  Within a category only the **sum** matters. Equal sums tie.
- A tie is lost by whoever played, or would have to play, the last card.
- To claim, your side must be complete and you must prove from **open information** that no Troop
  cards can beat it. Your own hand is not evidence. Unplayed Tactics cards cannot block a claim.
- Claiming is optional. Nothing is ever claimed automatically.
- Three adjacent Flags (Breakthrough) or any five (Envelopment) win immediately.
- You may never have played more than one Tactics card more than your opponent, or play a second Leader.
- You may pass only when you cannot play any Troop card.
- **Advanced Rule** (optional per game): Flags are claimed only at the start of your turn.
- **Match scoring:** the winner scores 5, the loser scores one per Flag. The winner starts the next game.

## Where the rulebook is silent

These are our readings. Each is one small place in the engine if you prefer another ruling. Only the
row marked **confirmed** has been settled by the project owner; the others are still open.

"Medieval" is GMT's later rulebook for the same game, [Battle Line: Medieval](https://gmtwebsiteassets.s3.us-west-2.amazonaws.com/nnbl/Battle+Line+Medieval_rule+book_WEB.pdf)
(© 2026). It repeats most of the text word for word, so its changes hint at what was meant.

| Situation | What we do | Why |
| --- | --- | --- |
| Deserter or Redeploy on Fog or Mud | Allowed, on cards lying on the matching player's side | The cards say "any one Troop **or Tactics** card … next to an unclaimed Flag". Against it: of Fog and Mud the rulebook also says "Once played, the Tactics cards stay in their position until the end of the game". Medieval drops that sentence |
| Mud leaves a Flag where a side has four cards | All four stay; the best three count | **Confirmed by the project owner.** No rule tells anyone to discard |
| Tie at a Flag that Mud has left | Whoever most recently added a card there loses it, even if that card is the spare fourth or has since been removed | "The player who played … the last card into the formations loses the Flag" |
| Fog and Mud on one Flag | Both apply: highest total of four cards | Neither card excludes the other |
| Your Leader was removed; may you play the other? | No | "A second Leader remains unplayable … until the end of the game" |
| Scout with fewer than three cards left in the decks | Not playable | It must draw "a total of three cards" |
| Scout: choosing decks | One card at a time, seeing each | Cards are physically drawn one by one |
| Claiming after Scout | Allowed | "Before drawing his card" means the draw that ends a turn; Scout's draws are its effect |
| Deserter, Traitor or Redeploy with nothing to act on | Not playable; Traitor also needs an empty slot of your own | Each describes choosing a card and moving it. "May choose" could also be read as optional |
| Discards as proof | They count | They lie face up and "must be clearly visible" |
| Your opponent visibly can't get another Troop card (none in hand, Troop deck empty) | Not accepted as proof | The proof must hold "regardless of what Troop cards the opponent might play" |
| Neither player can ever do anything but pass | Dead draw: each scores one per Flag, and chance decides who starts the next game | The game could never end. No published ruling was found |

Passing while holding a playable Tactics card never ends the game: "he may pass or play a Tactics card".
