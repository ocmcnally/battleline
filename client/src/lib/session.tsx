import {
  createContext, useCallback, useContext, useEffect, useMemo, useState, type ReactNode,
} from "react";
import { loadProfile, supabase, type Profile } from "./supabase";

const GUEST_KEY = "battleline.guest";
const NAME_KEY = "battleline.name";

/** Guests are identified by a random secret that never leaves this browser except to our server. */
function guestToken(): string {
  let secret = localStorage.getItem(GUEST_KEY);
  if (!secret) {
    const bytes = crypto.getRandomValues(new Uint8Array(24));
    secret = Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("");
    localStorage.setItem(GUEST_KEY, secret);
  }
  return `guest:${secret}`;
}

interface Session {
  ready: boolean;
  signedIn: boolean;
  name: string;
  profile: Profile | null;
  setGuestName: (name: string) => void;
  refreshProfile: () => Promise<void>;
  signIn: () => Promise<void>;
  signOut: () => Promise<void>;
  getToken: () => Promise<string>;
}

const Context = createContext<Session | null>(null);

export function useSession(): Session {
  const value = useContext(Context);
  if (!value) throw new Error("useSession outside SessionProvider");
  return value;
}

export function SessionProvider({ children }: { children: ReactNode }) {
  const [ready, setReady] = useState(!supabase);
  const [signedIn, setSignedIn] = useState(false);
  const [profile, setProfile] = useState<Profile | null>(null);
  const [guestName, setName] = useState(() => localStorage.getItem(NAME_KEY) ?? "Guest");

  const refreshProfile = useCallback(async () => {
    const session = (await supabase?.auth.getSession())?.data.session;
    setProfile(session ? await loadProfile(session).catch(() => null) : null);
  }, []);

  useEffect(() => {
    if (!supabase) return;
    const { data } = supabase.auth.onAuthStateChange((_event, session) => {
      setSignedIn(Boolean(session));
      setReady(true);
      // Supabase holds a lock during this callback, so queries have to wait until it returns.
      setTimeout(() => void refreshProfile(), 0);
    });
    return () => data.subscription.unsubscribe();
  }, [refreshProfile]);

  const value = useMemo<Session>(
    () => ({
      ready,
      signedIn,
      profile,
      name: signedIn ? (profile?.name ?? "Player") : guestName,
      setGuestName: (name) => {
        localStorage.setItem(NAME_KEY, name);
        setName(name);
      },
      refreshProfile,
      signIn: async () => {
        await supabase?.auth.signInWithOAuth({
          provider: "google",
          options: { redirectTo: location.origin },
        });
      },
      signOut: async () => {
        await supabase?.auth.signOut();
      },
      getToken: async () =>
        (await supabase?.auth.getSession())?.data.session?.access_token ?? guestToken(),
    }),
    [ready, signedIn, profile, guestName, refreshProfile],
  );
  return <Context.Provider value={value}>{children}</Context.Provider>;
}
