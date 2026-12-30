import type { GameEvent, View } from "../protocol";
import { Card, cardName } from "./cards";

export function describeEvent(e: GameEvent, names: { me: string; opp: string }): string {
  const who = e.by === "me" ? "You" : names.opp;
  const at = e.flag !== undefined ? ` at ${e.flag + 1}` : "";
  const card = e.card && cardName(e.card);
  const target = e.target && cardName(e.target);
  switch (e.kind) {
    case "play": return `${who} played ${card}${at}`;
    case "claim": return `${who} claimed Flag ${e.flag! + 1}`;
    case "draw": return card ? `${who} drew ${card}` : `${who} drew from ${e.deck === "troops" ? "Troops" : "Tactics"}`;
    case "scout": return `${who} sent the Scout`;
    case "return": return card ? `${who} put back ${card}` : `${who} put back a ${e.deck === "troops" ? "Troop" : "Tactics"} card`;
    case "redeploy": return `${who} redeployed ${target} from ${e.flag! + 1}`;
    case "deserter": return `${who} made ${target} desert${at}`;
    case "traitor": return `${who} turned ${target}${at}`;
    case "place": return `${who} placed ${card}${at}`;
    case "discard": return `${who} discarded ${card}`;
    case "pass": return `${who} passed`;
    case "end": return `${who} drew nothing`;
    case "resign": return `${who} resigned`;
    case "timeout": return `${who} ran out of time`;
  }
}

export function History({
  events, names, view, onClose,
}: {
  events: GameEvent[];
  names: { me: string; opp: string };
  view: View;
  onClose: () => void;
}) {
  return (
    <aside className="history" aria-label="History">
      <header>
        <h2>History</h2>
        <button type="button" className="text-button" onClick={onClose}>Close</button>
      </header>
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
        {events.map((e, i) => <li key={i} className={e.by}>{describeEvent(e, names)}</li>).reverse()}
      </ol>
    </aside>
  );
}
