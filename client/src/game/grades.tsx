import type { Verdict } from "../protocol";

/** The least a decision or a turn gives away to earn each grade, as in `battleline/ai/analysis.py`. */
export const LIMITS = { best: 0, good: 0.005, fine: 0.01, loose: 0.02, mistake: 0.05, blunder: 0.1 };
export type Grade = "only" | "missed" | keyof typeof LIMITS;
/** Best first. */
export const GRADES: Grade[] = ["only", "best", "good", "fine", "loose", "mistake", "missed", "blunder"];
/** Above this chance of winning a player is ahead. */
export const AHEAD = 0.5;
/** What must hang on a move for it to be the only one, or a missed win. */
export const DECISIVE = 0.1;

/** Goes by the tenth of a percent that is shown, so that 2.0% is never graded as less than 2%. */
const bySize = (loss: number) =>
  (Object.keys(LIMITS) as (keyof typeof LIMITS)[]).filter((g) => Math.round(loss * 1000) >= LIMITS[g] * 1000).at(-1)!;

/** The best move would have put its player ahead, and this one left them behind by a lot. */
const missedWin = ({ chance, loss }: Verdict) =>
  chance !== null && chance >= AHEAD && chance - loss < AHEAD && loss >= DECISIVE;

/** The grade of one or more decisions taken together. */
export function gradeOf(verdicts: Verdict[]): Grade {
  const loss = verdicts.reduce((sum, v) => sum + v.loss, 0);
  if (verdicts.some(missedWin)) return "missed";
  if (loss === 0 && verdicts.some((v) => v.only)) return "only";
  return bySize(loss);
}
export const gradeOfOption = (option: Verdict["options"][number], v: Verdict): Grade =>
  option.played ? gradeOf([v]) : bySize(option.loss);

/** Worth pointing out on the table and the chart. Smaller losses would crowd out the turns that mattered. */
export const isFlaw = (loss: number) => loss >= LIMITS.mistake;

export const GRADE_NAMES: Record<Grade, string> = {
  only: "Only move", best: "Best", good: "Good", fine: "Fine", loose: "Loose", mistake: "Mistake", missed: "Missed win",
  blunder: "Blunder",
};

/** The size of a chance, or of a change in one, to a tenth: the best moves are often that close. */
export const percent = (chance: number) => `${(Math.abs(chance) * 100).toFixed(1)}%`;

const STAR = "M10 3.6l1.9 4.1 4.5.5-3.3 3.1.9 4.4-4-2.2-4 2.2.9-4.4L3.6 8.2l4.5-.5z";
/** Signs that chess players use where there are any; each differs, so color is never the only clue. */
const SIGNS: Record<Grade, { text: string } | { path: string }> = {
  only: { text: "!" },
  best: { path: STAR },
  good: { path: "M5.2 10.4l3.2 3.2 6.4-7" },
  fine: { path: "M6 10h8" },
  loose: { text: "?!" },
  mistake: { text: "?" },
  missed: { path: "M6.4 6.4l7.2 7.2M13.6 6.4l-7.2 7.2" },
  blunder: { text: "??" },
};

export function GradeMark({ grade }: { grade: Grade }) {
  const sign = SIGNS[grade];
  return (
    <svg className={`grade ${grade}`} viewBox="0 0 20 20" aria-hidden="true">
      <circle cx="10" cy="10" r="10" />
      {"text" in sign ? <text x="10" y="14.6" textAnchor="middle">{sign.text}</text> : <path d={sign.path} />}
    </svg>
  );
}
