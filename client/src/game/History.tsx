import { useEffect, useRef } from "react";
import type { GameEvent, View } from "../protocol";
import { Card } from "./cards";
import { describeTurn } from "./story";
import type { PastControls } from "./usePast";

export function History({
  turns, names, view, past, onChoose, onClose,
}: {
  turns: GameEvent[][];
  names: { me: string; opp: string };
  view: View;
  past: PastControls;
  onChoose: (turn: number) => void;
  onClose: () => void;
}) {
  const current = useRef<HTMLButtonElement>(null);
  useEffect(() => {
    current.current?.scrollIntoView({ block: "nearest" }); // returns a promise in some browsers
  }, [past.now]);
  const entry = (n: number, content: React.ReactNode) => (
    <li key={n}>
      <button
        type="button"
        ref={past.now === n ? current : undefined}
        aria-current={past.now === n ? "step" : undefined}
        onClick={() => onChoose(n)}
      >
        <span className="number">{n || ""}</span>
        <span>{content}</span>
      </button>
    </li>
  );
  return (
    <aside className="history" aria-label="History">
      <header>
        <h2>History</h2>
        <Steps past={past} last={turns.length} />
        <button type="button" className="text-button" autoFocus onClick={onClose}>Close</button>
      </header>
      <ol reversed>
        {turns
          .map((turn, i) =>
            entry(i + 1, <><strong>{turn[0].by === "me" ? "You" : names.opp}</strong> {describeTurn(turn)}</>),
          )
          .reverse()}
        {entry(0, "The deal")}
      </ol>
      <p>{view.advanced ? "Advanced Rule: Flags are claimed at the start of a turn." : "Standard rules."}</p>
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
    </aside>
  );
}

/** One turn back or forward. The arrow keys do the same. */
export function Steps({ past, last }: { past: PastControls; last: number }) {
  return (
    <span className="steps">
      <button type="button" aria-label="Previous turn" title="Previous turn (←)" disabled={past.now === 0} onClick={() => past.step(-1)}>
        <Arrow d="M15 4 7 12l8 8" />
      </button>
      <button type="button" aria-label="Next turn" title="Next turn (→)" disabled={past.now === last} onClick={() => past.step(1)}>
        <Arrow d="m9 4 8 8-8 8" />
      </button>
    </span>
  );
}

const Arrow = ({ d }: { d: string }) => (
  <svg viewBox="0 0 24 24" aria-hidden="true">
    <path d={d} fill="none" stroke="currentColor" strokeWidth="3.2" />
  </svg>
);
