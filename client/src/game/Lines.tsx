import { useState } from "react";
import type { Verdict } from "../protocol";
import { GradeMark, gradeOf, percent } from "./grades";
import { describeTurn } from "./story";

const KEY = "battleline.lines";
const MOST = 8;

/** The strongest options at each decision in a turn, best first, with the chance of winning after each. */
export function Lines({ verdicts }: { verdicts: Verdict[] }) {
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
      {count > 0 && choices.length === 0 && <p>{verdicts.length > 0 ? "There was no choice to make." : "Choose a turn to see them."}</p>}
      {count > 0 && choices.map((v) => {
        // The one played is always listed, however far down it was.
        const shown = v.options.filter((o, i) => i < count || o.played);
        return (
          <ol key={v.event}>
            {shown.map((o, i) => (
              <li key={i} className={o.played ? "played" : ""}>
                <b>{percent(Math.max(0, v.chance! - o.loss))}</b>
                <GradeMark grade={gradeOf(o.loss, o.played && v.only)} />
                <span>
                  {describeTurn(o.steps, true)}
                  {o.played && <em> (played)</em>}
                </span>
              </li>
            ))}
          </ol>
        );
      })}
    </section>
  );
}
