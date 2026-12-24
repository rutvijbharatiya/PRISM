import os
from pathlib import Path

import pycountry


DB_PATH = str(Path(__file__).resolve().parent / "db" / "screening.db")
VALID_ISO3_CODES = {country.alpha_3.upper() for country in pycountry.countries}
WATCHLIST_API_URL = os.getenv("WATCHLIST_API_URL", "").strip()
WATCHLIST_API_TOKEN = os.getenv("WATCHLIST_API_TOKEN", "").strip()
WATCHLIST_API_TIMEOUT = float(os.getenv("WATCHLIST_API_TIMEOUT", "3"))
