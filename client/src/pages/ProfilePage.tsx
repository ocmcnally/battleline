import { useEffect, useState } from "react";
import { useApi } from "../lib/api";
import { showRating } from "../lib/rating";
import { useSession } from "../lib/session";
import { CATEGORIES, saveName, supabase } from "../lib/supabase";
import type { ComputerRating, ComputerRatings } from "../protocol";
import { Page } from "./Page";

export function ProfilePage() {
  const api = useApi();
  const { profile, signedIn, name: guestName, setGuestName, refreshProfile, signOut } = useSession();
  const [name, setName] = useState(profile?.name ?? "");
  const [note, setNote] = useState<string | null>(null);
  const [computer, setComputer] = useState<ComputerRating | null>(null);
  useEffect(() => setName(profile?.name ?? ""), [profile]);
  useEffect(() => {
    api<ComputerRatings>("GET", "/api/ratings").then((r) => setComputer(r.me), () => setComputer(null));
  }, [api, signedIn]);
  if (signedIn && !profile) return <Page title="Profile"><p>Loading…</p></Page>;
  return (
    <Page title={profile?.name ?? "Profile"}>
      {profile ? (
        <form
          className="copy"
          onSubmit={(e) => {
            e.preventDefault();
            saveName(profile.id, name.trim()).then(
              () => refreshProfile().then(() => setNote("Saved.")),
              () => setNote("That name could not be saved."),
            );
          }}
        >
          <label className="field">
            Name
            <input value={name} maxLength={20} onChange={(e) => setName(e.target.value)} />
          </label>
          <button className="button" disabled={!name.trim() || name.trim() === profile.name}>Save</button>
        </form>
      ) : (
        <label className="field">
          Name
          <input value={guestName} maxLength={20} onChange={(e) => setGuestName(e.target.value)} />
        </label>
      )}
      {note && <p role="status">{note}</p>}
      <table className="ranking ratings">
        <thead><tr><th>Games</th><th>Rating</th><th>Played</th></tr></thead>
        <tbody>
          <Row label="Against the computer" rating={computer} />
          {profile && CATEGORIES.map((c) => <Row key={c} label={c} rating={profile.ratings[c]} />)}
        </tbody>
      </table>
      {!signedIn && (
        <p className="muted">
          Your rating belongs to this browser.{supabase && " Sign in to play rated games against people."}
        </p>
      )}
      {signedIn && <button type="button" className="text-button" onClick={() => void signOut()}>Sign out</button>}
    </Page>
  );
}

function Row({ label, rating }: { label: string; rating: ComputerRating | null }) {
  return (
    <tr>
      <td>{label}</td>
      <td>{rating ? showRating(rating) : "–"}</td>
      <td>{rating?.games ?? 0}</td>
    </tr>
  );
}
