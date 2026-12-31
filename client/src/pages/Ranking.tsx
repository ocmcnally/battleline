import { useEffect, useState } from "react";
import { useApi } from "../lib/api";
import { showRating } from "../lib/rating";
import { CATEGORIES, loadLeaderboard, supabase } from "../lib/supabase";
import type { Category, Ranked } from "../protocol";
import { Page } from "./Page";

type Board = "computer" | Category;
const BOARDS: Board[] = ["computer", ...CATEGORIES];

export function Ranking() {
  const api = useApi();
  const [board, setBoard] = useState<Board>("computer");
  const [rows, setRows] = useState<Ranked[] | null>(null);
  const [error, setError] = useState(false);
  useEffect(() => {
    let current = true;
    setRows(null);
    setError(false);
    (board === "computer" ? api<Ranked[]>("GET", "/api/ranking") : loadLeaderboard(board)).then(
      (r) => current && setRows(r),
      () => current && setError(true),
    );
    return () => {
      current = false;
    };
  }, [api, board]);
  const ranked = rows?.filter((r) => !r.bot && !r.provisional) ?? [];
  return (
    <Page title="Ranking">
      {supabase && (
        <div className="segments">
          {BOARDS.map((b) => (
            <button key={b} type="button" aria-pressed={b === board} onClick={() => setBoard(b)}>{b}</button>
          ))}
        </div>
      )}
      {error && <p className="error">The ranking could not be loaded.</p>}
      {rows?.length === 0 && <p className="muted">No rated {board} games yet.</p>}
      {rows && rows.length > 0 && (
        <table className="ranking">
          <thead><tr><th>#</th><th>Player</th><th>Rating</th><th>Games</th></tr></thead>
          <tbody>
            {rows.map((r, i) => (
              <tr key={i} className={`${r.provisional ? "provisional" : ""} ${r.me ? "me" : ""}`}>
                <td>{ranked.includes(r) ? ranked.indexOf(r) + 1 : ""}</td>
                <td>{r.name}{r.bot && <small> computer</small>}{r.me && <small> you</small>}</td>
                <td>{showRating(r)}</td>
                <td>{r.games}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
      <p className="muted">
        A question mark means fewer than 10 rated games.
        {board === "computer" && (
          <>
            {" "}The computer's ratings are estimates, and the ± is how far off they may be. A game
            against it that you leave for a day is lost.
          </>
        )}
      </p>
    </Page>
  );
}
