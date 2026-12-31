import type { Grade } from "../protocol";

/** Best first. */
export const GRADES = ["best", "fine", "loose", "mistake", "blunder"] as const satisfies readonly Grade[];
/** Moves worth pointing out, mildest first. */
export const FLAWS = ["loose", "mistake", "blunder"] as const;
export type Flaw = (typeof FLAWS)[number];
export const isFlaw = (grade: Grade): grade is Flaw => (FLAWS as readonly Grade[]).includes(grade);
export const worse = (a: Grade, b: Grade) => GRADES.indexOf(a) > GRADES.indexOf(b);

export const GRADE_NAMES: Record<Grade, string> = {
  best: "Best", fine: "Fine", loose: "Loose", mistake: "Mistake", blunder: "Blunder",
};

/** Each grade has a shape of its own, so that color is never the only difference. */
const SHAPES: Record<Grade, string> = {
  best: "M1 6.5 4.5 10 11 2.5",
  fine: "M6 4a2 2 0 1 0 0 4a2 2 0 1 0 0-4z",
  loose: "M6 1.5a4.5 4.5 0 1 0 0 9a4.5 4.5 0 1 0 0-9z",
  mistake: "M6 .5 11.5 6 6 11.5 .5 6z",
  blunder: "M.5 1h11L6 11.5z",
};

export function GradeMark({ grade }: { grade: Grade }) {
  return (
    <svg className={`grade ${grade}`} viewBox="0 0 12 12" aria-hidden="true"><path d={SHAPES[grade]} /></svg>
  );
}
