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

These are our readings. Each is one small place in the engine if you prefer another ruling.

| Situation | What we do | Why |
| --- | --- | --- |
| Deserter or Redeploy on Fog or Mud | Allowed, on cards lying on the matching player's side | The cards say "any one Troop **or Tactics** card … next to an unclaimed Flag" |
| Mud leaves a Flag where a side has four cards | All four stay; the best three count | No rule tells anyone to discard |
| Fog and Mud on one Flag | Both apply: highest total of four cards | Neither card excludes the other |
| Your Leader was removed; may you play the other? | No | "A second Leader remains unplayable … until the end of the game" |
| Scout with fewer than three cards left in the decks | Not playable | It must draw "a total of three cards" |
| Scout: choosing decks | One card at a time, seeing each | Cards are physically drawn one by one |
| Claiming before playing a card | Allowed | "On his turn and before drawing his card" |
| Both players pass, nothing to draw, no Flag claimable | Dead draw | The game could never end |
