/** The least a decision or a turn gives away to earn each grade, as in `battleline/ai/analysis.py`. */
export const LIMITS = { best: 0, good: 0.005, fine: 0.02, loose: 0.05, mistake: 0.1, blunder: 0.2 };
export type Grade = keyof typeof LIMITS;
/** Best first. */
export const GRADES = Object.keys(LIMITS) as Grade[];
export const gradeOf = (loss: number) => GRADES.filter((grade) => loss >= LIMITS[grade]).at(-1)!;
/** Worth pointing out. */
export const isFlaw = (loss: number) => loss >= LIMITS.loose;

export const GRADE_NAMES: Record<Grade, string> = {
  best: "Best", good: "Good", fine: "Fine", loose: "Loose", mistake: "Mistake", blunder: "Blunder",
};

/** A chance of winning: exact when small, since that is where a decimal matters. */
export const percent = (chance: number) => {
  const size = Math.abs(chance) * 100;
  return `${size < 9.95 ? size.toFixed(1) : Math.round(size)}%`;
};

/** Each grade has a shape of its own, so that color is never the only difference. */
const SHAPES: Record<Grade, string> = {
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
