/** The least a decision or a turn gives away to earn each grade, as in `battleline/ai/analysis.py`. */
export const LIMITS = { best: 0, good: 0.005, fine: 0.02, loose: 0.05, mistake: 0.1, blunder: 0.2 };
export type Grade = "only" | keyof typeof LIMITS;
/** Best first. */
export const GRADES = ["only", ...Object.keys(LIMITS)] as Grade[];
/** `only`: nothing was given away, and any other option would have been a mistake. */
export const gradeOf = (loss: number, only = false): Grade =>
  only && loss === 0 ? "only" : (Object.keys(LIMITS) as (keyof typeof LIMITS)[]).filter((g) => loss >= LIMITS[g]).at(-1)!;
/** Worth pointing out. */
export const isFlaw = (loss: number) => loss >= LIMITS.loose;

export const GRADE_NAMES: Record<Grade, string> = {
  only: "Only move", best: "Best", good: "Good", fine: "Fine", loose: "Loose", mistake: "Mistake", blunder: "Blunder",
};

/** A chance of winning: exact when small, since that is where a decimal matters. */
export const percent = (chance: number) => {
  const size = Math.abs(chance) * 100;
  return `${size < 9.95 ? size.toFixed(1) : Math.round(size)}%`;
};

/** Each grade has a shape of its own, so that color is never the only difference. */
const SHAPES: Record<Grade, string> = {
  only: "M6 .4 7.7 4.2 11.8 4.5 8.6 7.1 9.7 11.2 6 8.9 2.3 11.2 3.4 7.1 .2 4.5 4.3 4.2z",
  best: "M1 6.5 4.5 10 11 2.5",
  good: "M6 2.5a3.5 3.5 0 1 0 0 7a3.5 3.5 0 1 0 0-7z",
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
