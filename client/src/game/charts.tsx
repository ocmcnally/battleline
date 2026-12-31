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
/** `+2.3%`, for a gain or loss in the chance of winning. */
export const change: Format = (v) => {
  const size = Math.abs(v * 100).toFixed(1);
  return `${size === "0.0" ? "" : v > 0 ? "+" : "−"}${size}%`;
};
export const plain: Format = (v) => v.toFixed(0);

/** Two standard errors: the true number lies within this 19 times out of 20. */
export const margin = (e: Estimate) => 2 * e.error;
/** Where the margin begins and ends. A share can't leave 0 to 100%. */
function reach(e: Estimate, format: Format): [number, number] {
  const ends: [number, number] = [e.value - margin(e), e.value + margin(e)];
  return format === share ? [Math.max(0, ends[0]), Math.min(1, ends[1])] : ends;
}
const digits = (format: Format) => (format === change || format === exact ? 1 : 0);
export function showMargin(e: Estimate, format: Format): string {
  const size = margin(e) * (format === plain ? 1 : 100);
  const text = size < 1 ? size.toFixed(1) : size.toFixed(digits(format));
  return `± ${text === "0.0" ? "<0.1" : text}${format === plain ? "" : "%"}`;
}

export interface Row extends Estimate {
  label: ReactNode;
  note?: ReactNode;
  rank?: number;
  art?: ReactNode;
}

/** Bars from a common zero, each with its number and margin of error written out. */
export function Bars({ rows, format, name }: { rows: Row[]; format: Format; name: string }) {
  const low = Math.min(0, ...rows.map((r) => reach(r, format)[0]));
  const high = Math.max(0, ...rows.map((r) => reach(r, format)[1]));
  const at = (v: number) => ((v - low) / (high - low)) * 100;
  return (
    <ol className={`bars ${rows[0].art ? "with-art" : ""}`} aria-label={name}>
      {rows.map((r, i) => {
        const [from, to] = reach(r, format);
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
            <span className="number"><b>{format(r.value)}</b> <small>{showMargin(r, format)}</small></span>
          </li>
        );
      })}
    </ol>
  );
}

export interface Column extends Estimate {
  /** What stands under the column, if anything. */
  tick?: ReactNode;
  /** Names the column in the tooltip and the table. */
  name: string;
}

/**
 * Columns from zero to `top`. Pointing at one shows its number, and the same numbers are in a
 * table underneath. With `labels` each column carries its number instead.
 */
export function Columns({
  columns, format, title, unit, top, grid = [], labels = false,
}: {
  columns: Column[];
  format: Format;
  title: string;
  /** Heads the first column of the table. */
  unit: string;
  top?: number;
  grid?: number[];
  labels?: boolean;
}) {
  const [over, setOver] = useState<number | null>(null);
  const low = Math.min(0, ...columns.map((c) => reach(c, format)[0]));
  const high = top ?? Math.max(0, ...columns.map((c) => reach(c, format)[1]));
  const at = (v: number) => ((Math.min(high, v) - low) / (high - low)) * 100;
  const shown = over === null ? null : columns[over];
  return (
    <figure className="chart">
      <figcaption className="sr-only">{title}</figcaption>
      <div className="columns-plot" aria-hidden="true" onPointerLeave={() => setOver(null)}>
        <div className="grid">
          {grid.map((g) => <span key={g} style={{ bottom: `${at(g)}%` }}><small>{format(g)}</small></span>)}
          <span className="base" style={{ bottom: `${at(0)}%` }} />
        </div>
        {columns.map((c, i) => {
          const [from, to] = reach(c, format);
          return (
            <div key={i} className={`column ${over === i ? "over" : ""}`} onPointerEnter={() => setOver(i)} onPointerDown={() => setOver(i)}>
              <div className="shaft">
                <i
                  className={c.value < 0 ? "bar below" : "bar"}
                  style={{ bottom: `${at(Math.min(0, c.value))}%`, height: `${Math.abs(at(c.value) - at(0))}%` }}
                />
                <i className="whisker" style={{ bottom: `${at(from)}%`, height: `${at(to) - at(from)}%` }} />
                {labels && (
                  <b className="value-label" style={{ bottom: `${at(Math.max(0, to))}%` }}>{format(c.value)}</b>
                )}
              </div>
              <div className="tick">{c.tick}</div>
            </div>
          );
        })}
        {shown && (
          <div className="tip" style={{ left: `clamp(4.5rem, ${((over! + 0.5) / columns.length) * 100}%, 100% - 4.5rem)` }}>
            <b>{format(shown.value)}</b> <small>{showMargin(shown, format)}</small>
            <span>{shown.name}</span>
          </div>
        )}
      </div>
      <details>
        <summary className="text-button">Show the numbers</summary>
        <table className="ranking">
          <thead><tr><th scope="col">{unit}</th><th scope="col">{title}</th><th scope="col">Margin</th></tr></thead>
          <tbody>
            {columns.map((c, i) => (
              <tr key={i}><td>{c.name}</td><td>{format(c.value)}</td><td>{showMargin(c, format)}</td></tr>
            ))}
          </tbody>
        </table>
      </details>
    </figure>
  );
}

/** One number and what it means. */
export function Fact({ estimate, format = share, children }: { estimate: Estimate; format?: Format; children: ReactNode }) {
  return (
    <li>
      <span className="number"><b>{format(estimate.value)}</b> <small>{showMargin(estimate, format)}</small></span>
      <span>{children}</span>
    </li>
  );
}
