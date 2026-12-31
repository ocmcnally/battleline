import { createClient, type Session, type SupabaseClient } from "@supabase/supabase-js";
import type { Category, Rating } from "../protocol";

const url = import.meta.env.VITE_SUPABASE_URL as string | undefined;
const key = import.meta.env.VITE_SUPABASE_ANON_KEY as string | undefined;

/** Null when accounts are not configured; the app then offers guest play only. */
export const supabase: SupabaseClient | null = url && key ? createClient(url, key) : null;

export const CATEGORIES: Category[] = ["bullet", "blitz", "rapid"];
const PROVISIONAL_GAMES = 10;

const COLUMNS =
  "id, display_name, username_customized," +
  CATEGORIES.map((c) => `${c}_rating, ${c}_games_played`).join(",");

export interface Profile {
  id: string;
  name: string;
  nameChosen: boolean;
  ratings: Record<Category, (Rating & { games: number }) | null>;
}

type Row = Record<string, unknown>;

function toRating(row: Row, c: Category) {
  const games = (row[`${c}_games_played`] as number | null) ?? 0;
  const rating = row[`${c}_rating`] as number | null;
  if (rating == null || games === 0) return null;
  return { rating: Math.round(rating), provisional: games < PROVISIONAL_GAMES, games };
}

function toProfile(row: Row): Profile {
  return {
    id: row.id as string,
    name: row.display_name as string,
    nameChosen: Boolean(row.username_customized),
    ratings: {
      bullet: toRating(row, "bullet"),
      blitz: toRating(row, "blitz"),
      rapid: toRating(row, "rapid"),
    },
  };
}

/** Load the signed-in player's profile, creating it on first sign-in. */
export async function loadProfile(session: Session): Promise<Profile | null> {
  if (!supabase) return null;
  const read = () =>
    supabase!.from("profiles").select(COLUMNS).eq("id", session.user.id).maybeSingle();
  const { data, error } = await read();
  if (data) return toProfile(data as unknown as Row);
  if (error) throw new Error(error.message);
  const meta = session.user.user_metadata;
  const name = meta?.full_name ?? meta?.name ?? "Player";
  await supabase
    .from("profiles")
    .insert({ id: session.user.id, display_name: name, username_customized: false });
  const again = await read();
  return again.data ? toProfile(again.data as unknown as Row) : null;
}

export async function saveName(id: string, name: string): Promise<void> {
  const { error } = await supabase!
    .from("profiles")
    .update({ display_name: name, username_customized: true })
    .eq("id", id);
  if (error) throw new Error(error.message);
}

export interface Ranked extends Rating {
  name: string;
  games: number;
}

export async function loadLeaderboard(c: Category): Promise<Ranked[]> {
  if (!supabase) return [];
  const { data, error } = await supabase
    .from("profiles")
    .select(`display_name, ${c}_rating, ${c}_games_played`)
    .gt(`${c}_games_played`, 0)
    .order(`${c}_rating`, { ascending: false })
    .limit(100);
  if (error) throw new Error(error.message);
  const rows = (data as unknown as Row[]).map((row) => ({
    name: row.display_name as string,
    ...toRating(row, c)!,
  }));
  return [...rows.filter((r) => !r.provisional), ...rows.filter((r) => r.provisional)];
}
