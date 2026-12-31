import { useEffect, useState } from "react";
import { useSession } from "../lib/session";
import { CATEGORIES, saveName } from "../lib/supabase";
import { Page } from "./Page";

export function ProfilePage() {
  const { profile, signedIn, refreshProfile, signOut } = useSession();
  const [name, setName] = useState(profile?.name ?? "");
  const [note, setNote] = useState<string | null>(null);
  useEffect(() => setName(profile?.name ?? ""), [profile]);
  if (!signedIn) return <Page title="Profile"><p>Sign in to keep a name and a rating.</p></Page>;
  if (!profile) return <Page title="Profile"><p>Loading…</p></Page>;
  return (
    <Page title={profile.name}>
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
      {note && <p role="status">{note}</p>}
      <table className="ranking">
        <thead><tr><th>Clock</th><th>Rating</th><th>Games</th></tr></thead>
        <tbody>
          {CATEGORIES.map((c) => {
            const r = profile.ratings[c];
            return (
              <tr key={c}>
                <td>{c}</td>
                <td>{r ? `${r.rating}${r.provisional ? "?" : ""}` : "–"}</td>
                <td>{r?.games ?? 0}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
      <button type="button" className="text-button" onClick={() => void signOut()}>Sign out</button>
    </Page>
  );
}
