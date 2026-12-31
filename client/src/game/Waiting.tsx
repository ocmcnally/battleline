import { useState } from "react";
import { useApi } from "../lib/api";
import { go } from "../lib/route";
import type { WaitingRoom } from "../protocol";
import { describeTerms } from "./terms";

export function Waiting({ room }: { room: WaitingRoom }) {
  const api = useApi();
  const [copied, setCopied] = useState(false);
  const link = `${location.origin}${location.pathname}#/join/${room.room}`;
  return (
    <main className="notice">
      <h1>Waiting for an opponent</h1>
      <p>{describeTerms(room.terms)}. Your game is listed for anyone to join, or send this link to a friend.</p>
      <div className="copy">
        <input readOnly value={link} aria-label="Invitation link" onFocus={(e) => e.target.select()} />
        <button
          type="button"
          className="button"
          onClick={() => void navigator.clipboard.writeText(link).then(() => setCopied(true))}
        >
          {copied ? "Copied" : "Copy link"}
        </button>
      </div>
      <button
        type="button"
        className="text-button"
        onClick={() => void api("DELETE", `/api/tables/${room.room}`).finally(() => go("/"))}
      >
        Cancel this game
      </button>
    </main>
  );
}
