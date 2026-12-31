"""Settings from the environment."""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

SUPABASE_URL = os.getenv("SUPABASE_URL", "").rstrip("/")
SUPABASE_SERVICE_KEY = os.getenv("SUPABASE_SERVICE_KEY", "")
ACCOUNTS_ENABLED = bool(SUPABASE_URL and SUPABASE_SERVICE_KEY)

# Comma-separated origins allowed to call the API from another host. The built client is served
# from this server, so the default is none.
ALLOWED_ORIGINS = [o for o in os.getenv("ALLOWED_ORIGINS", "").split(",") if o]

# Ratings and records of games against the computer, when there is no Supabase to keep them.
DATA_FILE = Path(
    os.getenv("DATA_FILE") or Path(__file__).parent.parent / "data" / "battleline.sqlite3"
)

# How many processors there are to use. A host that rents out part of a machine has to say so,
# because Python counts the whole machine. Render sets the second of these itself.
PROCESSORS = float(os.getenv("PROCESSORS") or os.getenv("RENDER_CPU_COUNT") or os.cpu_count() or 2)
