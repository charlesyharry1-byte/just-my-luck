"""SQLite database setup for the sports predictor."""

from collections.abc import Generator
from pathlib import Path

from sqlalchemy import create_engine, text
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

BASE_DIR = Path(__file__).resolve().parent
DATABASE_PATH = BASE_DIR / "sports_predictor.db"
DATABASE_URL = f"sqlite:///{DATABASE_PATH.as_posix()}"

engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False, "timeout": 30},
)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


class Base(DeclarativeBase):
    """Base class for all ORM models."""


def get_db() -> Generator[Session, None, None]:
    """Yield a database session and close it when the request ends."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


# Columns added after the first SQLite file was created. create_all does not alter.
_ADDED_COLUMNS: dict[str, tuple[tuple[str, str], ...]] = {
    "soccer_matches": (
        ("competition", "VARCHAR NOT NULL DEFAULT ''"),
        ("red_cards", "INTEGER NOT NULL DEFAULT 0"),
        ("possession", "FLOAT"),
        ("formation", "VARCHAR"),
        ("missing_regulars", "VARCHAR NOT NULL DEFAULT '[]'"),
        ("starters", "VARCHAR NOT NULL DEFAULT '[]'"),
        ("player_stats", "VARCHAR NOT NULL DEFAULT '[]'"),
        ("kickoff_time", "VARCHAR NOT NULL DEFAULT ''"),
        ("corners", "INTEGER NOT NULL DEFAULT 0"),
    ),
    "predictions": (("competition", "VARCHAR NOT NULL DEFAULT ''"),),
    "nba_player_games": (
        ("steals", "FLOAT NOT NULL DEFAULT 0"),
        ("blocks", "FLOAT NOT NULL DEFAULT 0"),
    ),
    "scheduled_matchups": (
        ("competition", "VARCHAR NOT NULL DEFAULT ''"),
        ("match_status", "VARCHAR NOT NULL DEFAULT 'Scheduled'"),
        ("live_score", "VARCHAR NOT NULL DEFAULT ''"),
        ("live_home_shots", "FLOAT"),
        ("live_away_shots", "FLOAT"),
        ("live_home_fouls", "FLOAT"),
        ("live_away_fouls", "FLOAT"),
        ("live_home_corners", "FLOAT"),
        ("live_away_corners", "FLOAT"),
        ("external_id", "VARCHAR NOT NULL DEFAULT ''"),
        ("kickoff_time", "VARCHAR NOT NULL DEFAULT ''"),
    ),
}


def init_db() -> None:
    """Create tables that do not already exist and add columns from later models."""
    # Imported here so model classes register on Base before create_all.
    import models  # noqa: F401

    Base.metadata.create_all(bind=engine)
    _ensure_columns()


def _ensure_columns() -> None:
    with engine.begin() as connection:
        for table, columns in _ADDED_COLUMNS.items():
            existing = {
                row[1]
                for row in connection.execute(text(f"PRAGMA table_info({table})")).fetchall()
            }
            if not existing:
                continue
            for name, declaration in columns:
                if name not in existing:
                    connection.execute(text(f"ALTER TABLE {table} ADD COLUMN {name} {declaration}"))


def recreate_db() -> None:
    """Delete the SQLite file and create empty tables from the current models."""
    import models  # noqa: F401

    engine.dispose()
    if DATABASE_PATH.exists():
        try:
            DATABASE_PATH.unlink()
        except PermissionError:
            Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
