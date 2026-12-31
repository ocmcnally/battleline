import { CardFace, TACTICS } from "../game/cards";
import type { CardId } from "../protocol";
import { Page } from "./Page";

const FORMATIONS: { name: string; text: string; cards: CardId[] }[] = [
  { name: "Wedge", text: "Same color, consecutive values", cards: ["red-3", "red-4", "red-5"] },
  { name: "Phalanx", text: "Same value", cards: ["yellow-8", "red-8", "green-8"] },
  { name: "Battalion Order", text: "Same color", cards: ["blue-2", "blue-4", "blue-7"] },
  { name: "Skirmish Line", text: "Consecutive values", cards: ["yellow-4", "green-5", "red-6"] },
  { name: "Host", text: "Anything else", cards: ["yellow-5", "blue-5", "green-3"] },
];

export function Rules() {
  return (
    <Page title="Rules">
      <p className="lead">
        Win three Flags in a row, or any five. You win a Flag by having the stronger formation of
        three cards beside it.
      </p>

      <h2>Your turn</h2>
      <ol>
        <li><b>Play one card</b> face up on your side of a Flag. Each side holds three cards.</li>
        <li><b>Claim</b> any Flags you have won.</li>
        <li><b>Draw one card</b> from either deck.</li>
      </ol>

      <h2>Formations, strongest first</h2>
      <ul className="formations">
        {FORMATIONS.map((f) => (
          <li key={f.name}>
            <span className="sample">
              {f.cards.map((c) => <span key={c} className="card"><CardFace card={c} /></span>)}
            </span>
            <span><strong>{f.name}</strong>{f.text}</span>
          </li>
        ))}
      </ul>
      <p>
        If both sides have the same kind of formation, the higher total wins. If the totals are also
        equal, whoever played the last card there loses the Flag.
      </p>

      <h2>Claiming Flags</h2>
      <p>
        Your side must be complete. If your opponent's isn't, you can still claim when no Troop card
        they might add could beat you, judging only by cards that are face up on the table. Your own
        hand doesn't count as proof, and unplayed Tactics cards can't stop a claim.
      </p>
      <p>Claiming is up to you: choose a yellow Flag before you draw. A claimed Flag is settled for good.</p>
      <p>
        <b>Advanced Rule:</b> Flags can only be claimed at the start of your turn, which gives your
        opponent one turn to respond.
      </p>

      <h2>Tactics cards</h2>
      <p>
        Play a Tactics card instead of a Troop card. You may never have played more than one Tactics
        card more than your opponent.
      </p>
      <dl className="tactics-list">
        {Object.entries(TACTICS).map(([id, t]) => (
          <div key={id}>
            <span className="card"><CardFace card={id} /></span>
            <div><dt>{t.name}</dt><dd>{t.text}</dd></div>
          </div>
        ))}
      </dl>

      <h2>Passing</h2>
      <p>You can pass only when you have no Troop card you are able to play.</p>

      <h2>Looking back</h2>
      <p>
        The left and right arrow keys step through the turns so far, and so does History. You return
        to the game when something happens, or with Escape.
      </p>

      <h2>Without a mouse</h2>
      <p>
        Press the up or down arrow to start. All four arrows then move between your hand, the Flags
        and the decks. Enter chooses, and Escape puts a card back.
      </p>

      <h2>Playing a match</h2>
      <p>The winner scores five points and the loser one for each Flag claimed. The winner starts the next game.</p>
    </Page>
  );
}
