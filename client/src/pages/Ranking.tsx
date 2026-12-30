import { useEffect, useState } from "react";
import { CATEGORIES, loadLeaderboard, type Ranked } from "../lib/supabase";
import type { Category } from "../protocol";
import { Page } from "./Page";

export function Ranking() {
  const [category, setCategory] = useState<Category>("blitz");
  const [rows, setRows] = useState<Ranked[] | null>(null);
  const [error, setError] = useState(false);
  useEffect(() => {
    let current = true;
    setRows(null);
    setError(false);
    loadLeaderboard(category).then(
      (r) => current && setRows(r),
      () => current && setError(true),
    );
    return () => {
      current = false;
    };
  }, [category]);
  return (
    <Page title="Ranking">
      <div className="segments">
        {CATEGORIES.map((c) => (
          <button key={c} type="button" aria-pressed={c === category} onClick={() => setCategory(c)}>{c}</button>
        ))}
      </div>
      {error && <p className="error">The ranking could not be loaded.</p>}
      {rows?.length === 0 && <p className="muted">No rated {category} games yet.</p>}
      {rows && rows.length > 0 && (
        <table className="ranking">
          <thead><tr><th>#</th><th>Player</th><th>Rating</th><th>Games</th></tr></thead>
          <tbody>
            {rows.map((r, i) => (
              <tr key={i} className={r.provisional ? "provisional" : ""}>
                <td>{r.provisional ? "" : i + 1}</td>
                <td>{r.name}</td>
                <td>{r.rating}{r.provisional && "?"}</td>
                <td>{r.games}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
      <p className="muted">A question mark means fewer than 10 rated games.</p>
    </Page>
  );
}
