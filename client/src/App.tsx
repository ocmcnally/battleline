import { GamePage } from "./game/GamePage";
import { useRoute } from "./lib/route";
import { useSession } from "./lib/session";
import { Home } from "./pages/Home";
import { Join } from "./pages/Join";
import { ProfilePage } from "./pages/ProfilePage";
import { Ranking } from "./pages/Ranking";
import { ReplayPage } from "./pages/ReplayPage";
import { Rules } from "./pages/Rules";
import { Statistics } from "./pages/Statistics";

export function App() {
  const [page, id] = useRoute();
  const { ready } = useSession();
  if (!ready) return null;
  if (page === "game" && id) return <GamePage key={id} roomId={id} />;
  if (page === "join" && id) return <Join roomId={id} />;
  if (page === "replay" && id) return <ReplayPage roomId={id} />;
  if (page === "rules") return <Rules />;
  if (page === "statistics") return <Statistics />;
  if (page === "ranking") return <Ranking />;
  if (page === "profile") return <ProfilePage />;
  return <Home />;
}
