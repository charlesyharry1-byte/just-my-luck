"""SQLAlchemy tables for NBA games, soccer matches, and stored predictions."""

from __future__ import annotations

from datetime import date, datetime

from sqlalchemy import Boolean, Date, DateTime, Float, Integer, String
from sqlalchemy.orm import Mapped, mapped_column

from database import Base


class NbaGame(Base):
    """One team-game row of NBA box-score context."""

    __tablename__ = "nba_games"

    game_id: Mapped[str] = mapped_column(String, primary_key=True)
    date: Mapped[date] = mapped_column(Date, nullable=False)
    team: Mapped[str] = mapped_column(String, nullable=False)
    opponent: Mapped[str] = mapped_column(String, nullable=False)
    is_home: Mapped[bool] = mapped_column(Boolean, nullable=False)
    minutes: Mapped[float] = mapped_column(Float, nullable=False)
    points: Mapped[float] = mapped_column(Float, nullable=False)
    rebounds: Mapped[float] = mapped_column(Float, nullable=False)
    assists: Mapped[float] = mapped_column(Float, nullable=False)
    pace: Mapped[float] = mapped_column(Float, nullable=False)


class SoccerMatch(Base):
    """One team-match row of soccer match statistics."""

    __tablename__ = "soccer_matches"

    match_id: Mapped[str] = mapped_column(String, primary_key=True)
    date: Mapped[date] = mapped_column(Date, nullable=False)
    team: Mapped[str] = mapped_column(String, nullable=False)
    opponent: Mapped[str] = mapped_column(String, nullable=False)
    is_home: Mapped[bool] = mapped_column(Boolean, nullable=False)
    goals: Mapped[float] = mapped_column(Float, nullable=False)
    shots: Mapped[float] = mapped_column(Float, nullable=False)
    corners: Mapped[int] = mapped_column(Integer, nullable=False, default=0, server_default="0")
    fouls: Mapped[int] = mapped_column(Integer, nullable=False)
    fouled: Mapped[float] = mapped_column(Float, nullable=False)
    shots_on_target: Mapped[float] = mapped_column(Float, nullable=False)
    xg: Mapped[float] = mapped_column(Float, nullable=False)
    referee: Mapped[str] = mapped_column(String, nullable=False)
    competition: Mapped[str] = mapped_column(String, nullable=False, default="", server_default="")
    red_cards: Mapped[int] = mapped_column(Integer, nullable=False, default=0, server_default="0")
    possession: Mapped[float | None] = mapped_column(Float, nullable=True)
    formation: Mapped[str | None] = mapped_column(String, nullable=True)
    missing_regulars: Mapped[str] = mapped_column(String, nullable=False, default="[]", server_default="[]")
    starters: Mapped[str] = mapped_column(String, nullable=False, default="[]", server_default="[]")
    player_stats: Mapped[str] = mapped_column(String, nullable=False, default="[]", server_default="[]")
    kickoff_time: Mapped[str] = mapped_column(String, nullable=False, default="", server_default="")


class Prediction(Base):
    """A stored statistical estimate for a player or team stat."""

    __tablename__ = "predictions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    sport: Mapped[str] = mapped_column(String, nullable=False)
    entity_name: Mapped[str] = mapped_column(String, nullable=False)
    stat_type: Mapped[str] = mapped_column(String, nullable=False)
    game_date: Mapped[date] = mapped_column(Date, nullable=False)
    predicted_value: Mapped[float] = mapped_column(Float, nullable=False)
    confidence_low: Mapped[float] = mapped_column(Float, nullable=False)
    confidence_high: Mapped[float] = mapped_column(Float, nullable=False)
    model_version: Mapped[str] = mapped_column(String, nullable=False)
    competition: Mapped[str] = mapped_column(String, nullable=False, default="", server_default="")


class NbaPlayerGame(Base):
    """One player-game box score used for rolling features and hit rates."""

    __tablename__ = "nba_player_games"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    game_id: Mapped[str] = mapped_column(String, nullable=False, index=True)
    player: Mapped[str] = mapped_column(String, nullable=False, index=True)
    game_date: Mapped[date] = mapped_column(Date, nullable=False, index=True)
    team: Mapped[str] = mapped_column(String, nullable=False)
    opponent: Mapped[str] = mapped_column(String, nullable=False)
    is_home: Mapped[bool] = mapped_column(Boolean, nullable=False)
    minutes: Mapped[float] = mapped_column(Float, nullable=False)
    points: Mapped[float] = mapped_column(Float, nullable=False)
    rebounds: Mapped[float] = mapped_column(Float, nullable=False)
    assists: Mapped[float] = mapped_column(Float, nullable=False)
    threes: Mapped[float] = mapped_column(Float, nullable=False)
    steals: Mapped[float] = mapped_column(Float, nullable=False, default=0.0, server_default="0")
    blocks: Mapped[float] = mapped_column(Float, nullable=False, default=0.0, server_default="0")
    margin: Mapped[float] = mapped_column(Float, nullable=False)
    is_back_to_back: Mapped[bool] = mapped_column(Boolean, nullable=False)
    teammates_out: Mapped[str] = mapped_column(String, nullable=False)


class ScheduledMatchup(Base):
    """A matchup on the calendar that has not been played yet."""

    __tablename__ = "scheduled_matchups"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    sport: Mapped[str] = mapped_column(String, nullable=False)
    game_date: Mapped[date] = mapped_column(Date, nullable=False, index=True)
    home_team: Mapped[str] = mapped_column(String, nullable=False)
    away_team: Mapped[str] = mapped_column(String, nullable=False)
    players: Mapped[str] = mapped_column(String, nullable=False)
    referee: Mapped[str] = mapped_column(String, nullable=False, default="")
    competition: Mapped[str] = mapped_column(String, nullable=False, default="", server_default="")
    match_status: Mapped[str] = mapped_column(String, nullable=False, default="Scheduled", server_default="Scheduled")
    live_score: Mapped[str] = mapped_column(String, nullable=False, default="", server_default="")
    live_home_shots: Mapped[float | None] = mapped_column(Float, nullable=True)
    live_away_shots: Mapped[float | None] = mapped_column(Float, nullable=True)
    live_home_fouls: Mapped[float | None] = mapped_column(Float, nullable=True)
    live_away_fouls: Mapped[float | None] = mapped_column(Float, nullable=True)
    live_home_corners: Mapped[float | None] = mapped_column(Float, nullable=True)
    live_away_corners: Mapped[float | None] = mapped_column(Float, nullable=True)
    external_id: Mapped[str] = mapped_column(String, nullable=False, default="", server_default="")
    kickoff_time: Mapped[str] = mapped_column(String, nullable=False, default="", server_default="")


class NbaInjury(Base):
    """A player on the current NBA injury report."""

    __tablename__ = "nba_injuries"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    team: Mapped[str] = mapped_column(String, nullable=False, index=True)
    player: Mapped[str] = mapped_column(String, nullable=False)
    status: Mapped[str] = mapped_column(String, nullable=False)
    detail: Mapped[str] = mapped_column(String, nullable=False, default="")


class SyncCursor(Base):
    """Remembers when a live feed was last polled and which dates are cached."""

    __tablename__ = "sync_cursors"

    key: Mapped[str] = mapped_column(String, primary_key=True)
    polled_at: Mapped[datetime] = mapped_column(DateTime, nullable=False)
    note: Mapped[str] = mapped_column(String, nullable=False, default="")
