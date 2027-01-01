import { useState, type ReactNode } from "react";

/** A number with its standard error, over `n` cases, as `training/gather_statistics.py` writes it. */
export interface Estimate {
  value: number;
  error: number;
  n: number;
}

type Format = (value: number) => string;

/** `23%` */
export const share: Format = (v) => `${Math.round(v * 100)}%`;
/** `47.8%`, where a tenth matters. */
export const exact: Format = (v) => `${(v * 100).toFixed(1)}%`;
export const plain: Format = (v) => v.toFixed(0);
/** `+2.3`, in points of winning chance. */
const points: Format = (v) => {
  const size = Math.abs(v * 100).toFixed(1);
  return `${size === "0.0" ? "" : v > 0 ? "+" : "−"}${size}`;
};

/**
 * What a chart shows. The two kinds must never look alike: a share says how often something
 * happens, an effect says what it does to winning.
 */
export type Kind =
  /** "Share of {of} {that}" */
  | { kind: "share"; of: string; that: string }
  /** "Points of winning chance, compared with {against}" */
  | { kind: "effect"; against: string };

const EFFECT = "points of winning chance";
const caption = (k: Kind) =>
  k.kind === "share" ? `Share of ${k.of} ${k.that}` : `Points of winning chance, compared with ${k.against}`;

/** Two standard errors: the true number lies within this 19 times out of 20. */
const margin = (e: Estimate) => 2 * e.error;
/** Where the margin begins and ends. A share can't leave 0 to 100%. */
function reach(e: Estimate, kind: Kind["kind"]): [number, number] {
  const ends: [number, number] = [e.value - margin(e), e.value + margin(e)];
  return kind === "share" ? [Math.max(0, ends[0]), Math.min(1, ends[1])] : ends;
}
/** `35–41%`. Shares get a range, so that ± only ever stands next to an effect. */
export function range(e: Estimate, format: Format = share): string {
  const unit = format === plain ? "" : "%";
  const scale = unit ? 100 : 1;
  const digits = format === exact || margin(e) * scale < 1 ? 1 : 0;
  const [from, to] = unit ? reach(e, "share") : reach(e, "effect");
  return `${(from * scale).toFixed(digits)}–${(to * scale).toFixed(digits)}${unit}`;
}
const effectMargin = (e: Estimate) => {
  const size = (margin(e) * 100).toFixed(1);
  return `± ${size === "0.0" ? "<0.1" : size}`;
};
const showMargin = (e: Estimate, kind: Kind["kind"]) => (kind === "share" ? range(e) : effectMargin(e));
const show = (e: Estimate, kind: Kind["kind"]) => (kind === "share" ? share : points)(e.value);

export interface Row extends Estimate {
  label: ReactNode;
  note?: ReactNode;
  rank?: number;
  art?: ReactNode;
}

/**
 * Bars, each with its number and margin of error written out. Shares fill a strip that stands for
 * 100%; effects lie on either side of a zero line.
 */
export function Bars({ rows, name, ...what }: { rows: Row[]; name: string } & Kind) {
  const { kind } = what;
  const low = Math.min(0, ...rows.map((r) => reach(r, kind)[0]));
  const high = kind === "share" ? 1 : Math.max(0, ...rows.map((r) => reach(r, kind)[1]));
  const at = (v: number) => ((v - low) / (high - low)) * 100;
  return (
    <>
    <p className="measure">{caption(what)}</p>
    <ol className={`bars ${kind} ${rows[0].art ? "with-art" : ""}`} aria-label={name}>
      {rows.map((r, i) => {
        const [from, to] = reach(r, kind);
        return (
          <li key={i}>
            {r.rank !== undefined && (
              <span className="rank"><span className="sr-only">Rank </span>{r.rank}</span>
            )}
            {r.art}
            <span className="what"><b>{r.label}</b>{r.note && <small>{r.note}</small>}</span>
            <span className="track" aria-hidden="true">
              <i
                className={r.value < 0 ? "bar below" : "bar"}
                style={{ left: `${at(Math.min(0, r.value))}%`, width: `${Math.abs(at(r.value) - at(0))}%` }}
              />
              <i className="zero" style={{ left: `${at(0)}%` }} />
              <i className="whisker" style={{ left: `${at(from)}%`, width: `${at(to) - at(from)}%` }} />
            </span>
            <span className="number"><b>{show(r, kind)}{kind === "effect" && " points"}</b> <small>{showMargin(r, kind)}</small></span>
          </li>
        );
      })}
    </ol>
    </>
  );
}

export interface Column extends Estimate {
  /** What stands under the column, if anything. */
  tick?: ReactNode;
  /** Names the column in the table, and after `unit` in the tooltip. */
  name: string;
  /** One more fact for the tooltip and the table, under `noteTitle` there. */
  note?: string;
}

/**
 * Columns from zero to `top`. Pointing at one shows its number, and the same numbers are in a
 * table underneath. With `labels` each column carries its number instead.
 */
export function Columns({
  columns, title, unit, top, grid = [], labels = false, noteTitle, ...what
}: {
  columns: Column[];
  title: string;
  /** What a column stands for: heads the first column of the table. */
  unit: string;
  top?: number;
  grid?: number[];
  labels?: boolean;
  noteTitle?: string;
} & Kind) {
  const { kind } = what;
  const [over, setOver] = useState<number | null>(null);
  const low = Math.min(0, ...columns.map((c) => reach(c, kind)[0]));
  const high = top ?? Math.max(0, ...columns.map((c) => reach(c, kind)[1]));
  const at = (v: number) => ((Math.min(high, v) - low) / (high - low)) * 100;
  const shown = over === null ? null : columns[over];
  return (
    <figure className={`chart ${kind}`} aria-label={title}>
      <figcaption className="measure">{caption(what)}</figcaption>
      <div className="columns-plot" aria-hidden="true" onPointerLeave={() => setOver(null)}>
        <div className="grid">
          {grid.map((g) => <span key={g} style={{ bottom: `${at(g)}%` }}><small>{(kind === "share" ? share : points)(g)}</small></span>)}
          <span className="base" style={{ bottom: `${at(0)}%` }} />
        </div>
        {columns.map((c, i) => {
          const [from, to] = reach(c, kind);
          return (
            <div key={i} className={`column ${over === i ? "over" : ""}`} onPointerEnter={() => setOver(i)} onPointerDown={() => setOver(i)}>
              <div className="shaft">
                <i
                  className={c.value < 0 ? "bar below" : "bar"}
                  style={{ bottom: `${at(Math.min(0, c.value))}%`, height: `${Math.abs(at(c.value) - at(0))}%` }}
                />
                <i className="whisker" style={{ bottom: `${at(from)}%`, height: `${at(to) - at(from)}%` }} />
                {labels && (
                  <b className="value-label" style={{ bottom: `${at(Math.max(0, to))}%` }}>{show(c, kind)}</b>
                )}
              </div>
              <div className="tick">{c.tick}</div>
            </div>
          );
        })}
        {shown && (
          <div className="tip" style={{ left: `clamp(5.75rem, ${((over! + 0.5) / columns.length) * 100}%, 100% - 5.75rem)` }}>
            <span>{unit} {shown.name}</span>
            <b>{show(shown, kind)}</b> {kind === "share" ? `of ${what.of}` : EFFECT}
            <small>{showMargin(shown, kind)}</small>
            {shown.note && <span>{shown.note} {noteTitle}</span>}
          </div>
        )}
      </div>
      <details>
        <summary className="text-button">Show the numbers</summary>
        <table className="ranking">
          <thead><tr><th scope="col">{unit}</th><th scope="col">{kind === "share" ? `Share of ${what.of}` : "Points of winning chance"}</th><th scope="col">Margin</th>{noteTitle && <th scope="col">{noteTitle}</th>}</tr></thead>
          <tbody>
            {columns.map((c, i) => (
              <tr key={i}><td>{c.name}</td><td>{show(c, kind)}</td><td>{showMargin(c, kind)}</td>{noteTitle && <td>{c.note}</td>}</tr>
            ))}
          </tbody>
        </table>
      </details>
    </figure>
  );
}

/** One number and what it means. Never an effect on winning: those are drawn as charts. */
export function Fact({ estimate, format = share, children }: { estimate: Estimate; format?: Format; children: ReactNode }) {
  return (
    <li>
      <span className="number"><b>{format(estimate.value)}</b> <small>{range(estimate, format)}</small></span>
      <span>{children}</span>
    </li>
  );
}
