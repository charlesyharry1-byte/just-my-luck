"""Soccer competitions shared by the live connector, API, and competition filter."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Competition:
    """One league, European competition, or domestic cup."""

    slug: str
    name: str
    label: str
    group: str
    api_football_id: int
    history_days: int


COMPETITIONS: tuple[Competition, ...] = (
    Competition("eng.1", "Premier League", "EPL", "league", 39, 24),
    Competition("esp.1", "La Liga", "La Liga", "league", 140, 24),
    Competition("ita.1", "Serie A", "Serie A", "league", 135, 24),
    Competition("ger.1", "Bundesliga", "Bundesliga", "league", 78, 24),
    Competition("fra.1", "Ligue 1", "Ligue 1", "league", 61, 24),
    Competition("uefa.champions", "UEFA Champions League", "UCL", "europe", 2, 21),
    Competition("uefa.europa", "UEFA Europa League", "Europa", "europe", 3, 21),
    Competition("uefa.europa.conf", "UEFA Conference League", "Conference", "europe", 848, 21),
    Competition("uefa.super_cup", "UEFA Super Cup", "UEFA Super Cup", "europe", 531, 21),
    Competition("eng.fa", "FA Cup", "FA Cup", "cup", 45, 18),
    Competition("eng.league_cup", "EFL Cup", "EFL Cup", "cup", 48, 18),
    Competition("fra.coupe_de_france", "Coupe de France", "Coupe de France", "cup", 66, 18),
    Competition("ger.dfb_pokal", "DFB-Pokal", "DFB-Pokal", "cup", 81, 18),
    Competition("ita.coppa_italia", "Coppa Italia", "Coppa Italia", "cup", 137, 18),
    Competition("esp.copa_del_rey", "Copa del Rey", "Copa del Rey", "cup", 143, 18),
    Competition("eng.charity", "Community Shield", "Community Shield", "cup", 528, 18),
    Competition("esp.super_cup", "Supercopa de España", "Supercopa", "cup", 556, 18),
    Competition("ita.super_cup", "Supercoppa Italiana", "Supercoppa", "cup", 547, 18),
    Competition("ger.super_cup", "DFL-Supercup", "DFL-Supercup", "cup", 529, 18),
    Competition("fra.super_cup", "Trophée des Champions", "Trophée des Champions", "cup", 526, 18),
)

BY_SLUG: dict[str, Competition] = {competition.slug: competition for competition in COMPETITIONS}
BY_API_ID: dict[int, Competition] = {competition.api_football_id: competition for competition in COMPETITIONS}

LIVE_POLL_SECONDS = 90


def competition_name(slug: str) -> str:
    """Human name for a competition slug."""
    competition = BY_SLUG.get(slug)
    return competition.name if competition else (slug or "Other")


def competition_label(slug: str) -> str:
    """Short label used by the competition filter."""
    competition = BY_SLUG.get(slug)
    return competition.label if competition else (slug or "Other")


def competition_group(slug: str) -> str:
    """Filter group: league, europe, cup, or other."""
    competition = BY_SLUG.get(slug)
    return competition.group if competition else "other"


def slugify(name: str) -> str:
    """Stable id fragment for a team or player name."""
    cleaned = name.lower().replace("'", "").replace(".", "").replace("&", " and ")
    pieces = []
    for character in cleaned:
        pieces.append(character if character.isalnum() else " ")
    return "-".join(part for part in "".join(pieces).split() if part)
