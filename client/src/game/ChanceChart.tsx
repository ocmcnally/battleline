import type { Review, Side } from "../protocol";
import { GradeMark, isFlaw } from "./grades";
import { byTurn } from "./ReviewPanel";

/** Whole: the chart is only good to a few percent. The moves are compared more closely. */
const percent = (chance: number) => `${Math.round(chance * 100)}%`;

/**
 * Who was winning throughout the game. My share fills up from the bottom, my side of the table,
 * and each player's weak moves are marked on their own edge. It is also the slider that moves
 * through the game.
 */
export function ChanceChart({
  review, names, at, last, onMove,
}: {
  review: Review | null;
  names: Record<Side, string>;
  at: number;
  last: number;
  onMove: (turn: number) => void;
}) {
  const points = (review?.chances ?? []).flatMap((c, i) => (c === null ? [] : [[(i / last) * 100, (1 - c) * 100]]));
  const line = points.map(([x, y]) => `${x} ${y}`).join("L");
  const now = review?.chances[at] ?? null;
  const weak = [...byTurn(review?.moves ?? []).values()].filter((t) => isFlaw(t.loss));
  return (
    <div className="chance">
      <p className="odds" title="Chance of winning, with both hands known">
        {(["opp", "me"] as const).map((side) => (
          <span key={side}>
            <span>{names[side]}</span>{" "}
            <b>{now === null ? "–" : percent(side === "me" ? now : 1 - now)}</b>
          </span>
        ))}
      </p>
      <div className="plot">
        <svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">
          {points.length > 1 && (
            <>
              <path className="mine" d={`M${points[0][0]} 100L${line}L${points.at(-1)![0]} 100z`} />
              <path className="even" d="M0 50H100" />
              <path className="line" d={`M${line}`} />
            </>
          )}
        </svg>
        {weak.map(({ turn, by, grade }) => (
          <span key={turn} className={`spot ${by}`} style={{ left: `${((turn + 1) / last) * 100}%` }}>
            <GradeMark grade={grade} />
          </span>
        ))}
        <input
          type="range"
          min={0}
          max={last}
          value={at}
          aria-label="Turn"
          aria-valuetext={`Turn ${at} of ${last}${now === null ? "" : `, your chance of winning ${percent(now)}`}`}
          onChange={(e) => onMove(Number(e.target.value))}
        />
      </div>
    </div>
  );
}
