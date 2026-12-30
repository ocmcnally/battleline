import { useState } from "react";
import { useApi } from "../lib/api";
import { go } from "../lib/route";
import { useSession } from "../lib/session";
import { Page } from "./Page";

/** Where an invitation link lands. */
export function Join({ roomId }: { roomId: string }) {
  const api = useApi();
  const session = useSession();
  const [error, setError] = useState<string | null>(null);
  return (
    <Page title="You've been invited to a game">
      {!session.signedIn && (
        <label className="field">
          Your name
          <input value={session.name} maxLength={20} onChange={(e) => session.setGuestName(e.target.value)} />
        </label>
      )}
      <button
        type="button"
        className="button"
        onClick={() =>
          void api("POST", `/api/tables/${roomId}/join`).then(
            () => go(`/game/${roomId}`),
            (e: Error) => setError(e.message),
          )
        }
      >
        Join the game
      </button>
      {error && <p className="error" role="alert">{error}</p>}
    </Page>
  );
}
