import { useState } from "react";
import type { Side, Verdict } from "../protocol";
import { GradeMark, gradeOfOption, percent } from "./grades";
import { describeTurn } from "./story";
import { Why } from "./Why";

const KEY = "battleline.lines";
const MOST = 8;

/** The strongest options at each decision in a turn, best first, with the chance of winning after each. */
export function Lines({ verdicts, names, nothing }: {
  verdicts: Verdict[];
  names: Record<Side, string>;
  /** Why there are no verdicts, if there are none. */
  nothing: string;
}) {
  const [count, setCount] = useState(() => Number(localStorage.getItem(KEY) ?? 3));
  const choices = verdicts.filter((v) => v.options.length > 1);
  return (
    <section className="lines" aria-label="Strongest moves">
      <label>
        <b>Strongest moves</b>
        <input
          type="range"
          min={0}
          max={MOST}
          value={count}
          onChange={(e) => {
            setCount(Number(e.target.value));
            localStorage.setItem(KEY, e.target.value);
          }}
        />
        <output>{count}</output>
      </label>
      {count > 0 && choices.length === 0 && <p>{verdicts.length > 0 ? "There was no choice to make." : nothing}</p>}
      {count > 0 && choices.map((v) => <Choice key={v.event} verdict={v} count={count} names={names} />)}
    </section>
  );
}

/** One decision. A move with something to say for or against it opens when clicked. */
function Choice({ verdict: v, count, names }: { verdict: Verdict; count: number; names: Record<Side, string> }) {
  const [open, setOpen] = useState<number | null>(null);
  return (
    <ol>
      {v.options.map((o, i) => {
        if (i >= count && !o.played) return null; // the one played is listed however far down it was
        const move = (
          <>
            <b>{percent(Math.max(0, v.chance! - o.loss))}</b>
            <GradeMark grade={gradeOfOption(o, v)} />
            <span>
              {describeTurn(o.steps, true)}
              {o.played && <em> (played)</em>}
            </span>
          </>
        );
        return (
          <li key={i} className={o.played ? "played" : ""}>
            {o.why.length === 0 ? (
              <div className="move">{move}</div>
            ) : (
              <button type="button" className="move" aria-expanded={open === i} onClick={() => setOpen(open === i ? null : i)}>
                {move}
                <svg className="more" viewBox="0 0 12 12" aria-hidden="true"><path d="M2 4l4 4 4-4" /></svg>
              </button>
            )}
            {open === i && <p><Why facts={o.why} by={v.by} names={names} /></p>}
          </li>
        );
      })}
    </ol>
  );
}
