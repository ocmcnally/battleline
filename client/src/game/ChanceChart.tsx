import type { Grade, Review, Side } from "../protocol";

/** Moves worth pointing out, mildest first. */
export const FLAWS = ["loose", "mistake", "blunder"] as const;
export type Flaw = (typeof FLAWS)[number];
export const isFlaw = (grade: Grade): grade is Flaw => (FLAWS as readonly Grade[]).includes(grade);

const SHAPES: Record<Flaw, string> = {
  loose: "M6 1.5a4.5 4.5 0 1 0 0 9a4.5 4.5 0 1 0 0-9z",
  mistake: "M6 .5 11.5 6 6 11.5 .5 6z",
  blunder: "M.5 1h11L6 11.5z",
};

export function FlawMark({ grade }: { grade: Flaw }) {
  return (
    <svg className={`flaw ${grade}`} viewBox="0 0 12 12" aria-hidden="true"><path d={SHAPES[grade]} /></svg>
  );
}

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
  const worst = new Map<number, { by: Side; grade: Flaw }>();
  for (const { turn, by, grade } of review?.moves ?? []) {
    if (!isFlaw(grade)) continue;
    const other = worst.get(turn);
    if (!other || FLAWS.indexOf(grade) > FLAWS.indexOf(other.grade)) worst.set(turn, { by, grade });
  }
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
        {[...worst].map(([turn, { by, grade }]) => (
          <span key={turn} className={`spot ${by}`} style={{ left: `${((turn + 1) / last) * 100}%` }}>
            <FlawMark grade={grade} />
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
