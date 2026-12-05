"""Load optional API settings from the backend `.env` file."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

BACKEND_DIR = Path(__file__).resolve().parents[1]
ENV_PATH = BACKEND_DIR / ".env"


def load_settings() -> None:
    """Load `backend/.env` without overriding variables already set in the process."""
    load_dotenv(ENV_PATH, override=False)


def _setting(name: str) -> str:
    load_settings()
    return os.getenv(name, "").strip().strip('"').strip("'")


def api_football_key() -> str:
    """Return the API-Football key, or an empty string when ESPN should be used."""
    return _setting("API_FOOTBALL_KEY")


def football_data_key() -> str:
    """Return the optional football-data.org token, or an empty string."""
    return _setting("FOOTBALL_DATA_KEY")
