import type { GameEvent, View } from "../protocol";
import { Card } from "./cards";
import { describeTurn, turnsOf } from "./story";

export function History({
  events, names, view, onClose,
}: {
  events: GameEvent[];
  names: { me: string; opp: string };
  view: View;
  onClose: () => void;
}) {
  const turns = turnsOf(events);
  return (
    <aside className="history" aria-label="History">
      <header>
        <h2>History</h2>
        <button type="button" className="text-button" autoFocus onClick={onClose}>Close</button>
      </header>
      <p>{view.advanced ? "Advanced Rule: Flags are claimed at the start of a turn." : "Standard rules."}</p>
      <p>Tactics cards played: you {view.tactics_played.me}, {names.opp} {view.tactics_played.opp}.</p>
      {(["mine", "theirs"] as const).map((pile) =>
        view.discards[pile].length ? (
          <section key={pile}>
            <h3>{pile === "mine" ? "Your discards" : `${names.opp}'s discards`}</h3>
            <div className="discards">
              {view.discards[pile].map((card) => <Card key={card} card={card} />)}
            </div>
          </section>
        ) : null,
      )}
      <ol reversed>
        {turns
          .map((turn, i) => (
            <li key={i} className={turn[0].by}>
              <strong>{turn[0].by === "me" ? "You" : names.opp}</strong> {describeTurn(turn)}
            </li>
          ))
          .reverse()}
      </ol>
      {turns.length === 0 && <p className="muted">Nothing has been played yet.</p>}
    </aside>
  );
}
