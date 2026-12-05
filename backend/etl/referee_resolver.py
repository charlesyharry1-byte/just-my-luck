"""Fill referees ESPN left as Unlisted from three public fixture feeds.

Tier 1 asks API-Football for every fixture on a date in one call. Tier 2 asks
football-data.org for that same date range. Tier 3 reads FotMob's public
schedule, matches the fixture, and reads the referee from the match page.
Each tier runs only for dates that are still missing a referee.
"""

from __future__ import annotations

import base64
import hashlib
import json
import re
import unicodedata
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace
from datetime import date, datetime, timezone
from typing import Any, TypeVar

import httpx

from etl.config import api_football_key, football_data_key

API_FOOTBALL_FIXTURES = "https://v3.football.api-sports.io/fixtures"
FOOTBALL_DATA_MATCHES = "https://api.football-data.org/v4/matches"
FOTMOB_ORIGIN = "https://www.fotmob.com"
UNLISTED_REFEREE = "Unlisted"
BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json,text/html;q=0.9",
}

# Club designation tokens, dropped wherever they sit so "Chelsea FC" and
# "AFC Bournemouth" match the short names other feeds publish.
_TEAM_SUFFIXES = frozenset({"fc", "afc", "cf", "sc", "ac", "sv", "tsg", "aj", "vfb", "vfl", "rcd"})
_ALIASES = {
    "man utd": "manchester united",
    "man united": "manchester united",
    "manchester utd": "manchester united",
    "man city": "manchester city",
    "spurs": "tottenham hotspur",
    "tottenham": "tottenham hotspur",
    "wolves": "wolverhampton wanderers",
    "wolverhampton": "wolverhampton wanderers",
    "nottm forest": "nottingham forest",
    "nott m forest": "nottingham forest",
    "west ham": "west ham united",
    "newcastle": "newcastle united",
    "brighton": "brighton and hove albion",
    "brighton hove albion": "brighton and hove albion",
    "inter": "inter",
    "inter milan": "inter",
    "internazionale": "inter",
    "internazionale milano": "inter",
    "ac milan": "milan",
    "milan": "milan",
    "psg": "paris saint germain",
    "paris sg": "paris saint germain",
    "paris saint germain": "paris saint germain",
    "bayern": "bayern munich",
    "bayern munchen": "bayern munich",
    "bayern munich": "bayern munich",
    "dortmund": "borussia dortmund",
    "atletico de madrid": "atletico madrid",
    "athletic club": "athletic bilbao",
    "real betis balompie": "real betis",
    "as roma": "roma",
    "ssc napoli": "napoli",
    "juve": "juventus",
    "barca": "barcelona",
    "leverkusen": "bayer leverkusen",
    "bayer leverkusen": "bayer leverkusen",
    "leipzig": "rb leipzig",
    "rb leipzig": "rb leipzig",
    "monchengladbach": "borussia monchengladbach",
    "gladbach": "borussia monchengladbach",
    "borussia monchengladbach": "borussia monchengladbach",
    "olympique marseille": "marseille",
    "olympique de marseille": "marseille",
    "marseille": "marseille",
    "olympique lyonnais": "lyon",
    "lyon": "lyon",
    "as monaco": "monaco",
    "monaco": "monaco",
    "stade rennais": "rennes",
    "rennes": "rennes",
    "ogc nice": "nice",
    "nice": "nice",
    "dover athletic": "dover",
    "deportivo a coruna": "deportivo",
    "deportivo la coruna": "deportivo",
    "cologne": "koln",
    "koln": "koln",
    "hamburger": "hamburg",
}

# Public signing material from FotMob's site bundle. Refreshed from that
# bundle when a schedule request is rejected, and used as the fallback.
_FOTMOB_FALLBACK = (
    "production:edf0a35fc44505537e6c0141bc19582a03ffb240",
    "1796391363542",
    "b0373f4d0743707732472d658ccc12ff7577eca80b90710e21b9b814883c99ea",
)
_FOTMOB_SIGNING: tuple[str, str, str] | None = None
_APP_SCRIPT = re.compile(r"https://static\.fotmob\.com/_next/static/chunks/pages/_app-[A-Za-z0-9]+\.js")
_FOO = re.compile(r'foo:"(production:[0-9a-f]+)"')
_BUILD = re.compile(r'buildTime:"(\d+)"')
_SECRET = re.compile(r"JSON\.stringify\(n\)\}([0-9a-f]{64})")

_FixtureT = TypeVar("_FixtureT")
_Index = dict[tuple[date, str, str], str]


def normalize_team_name(name: str) -> str:
    """Fold a club name so the same fixture matches across providers.

    Accents are removed, punctuation becomes spaces, and the designation
    tokens FC, AFC, CF, and SC are dropped. Common short names such as
    "Man Utd" land on the same key as "Manchester United".
    """
    folded = unicodedata.normalize("NFKD", name)
    folded = "".join(character for character in folded if not unicodedata.combining(character))
    folded = folded.lower().replace("&", " and ")
    folded = folded.replace("'", "").replace(".", " ")
    folded = re.sub(r"[^a-z0-9]+", " ", folded)
    tokens = [token for token in folded.split() if token not in _TEAM_SUFFIXES and not token.isdigit()]
    key = " ".join(tokens)
    return _ALIASES.get(key, key)


def resolve_missing_referees(
    matches: Sequence[_FixtureT],
    *,
    client: httpx.Client | None = None,
) -> list[_FixtureT]:
    """Replace Unlisted scheduled referees using the three-tier lookup."""
    slate = list(matches)
    pending = [fixture for fixture in slate if _needs_referee(fixture)]
    if not pending:
        return slate
    owns_client = client is None
    http = client or httpx.Client(timeout=30.0, follow_redirects=True, headers=BROWSER_HEADERS)
    try:
        found: _Index = {}
        dates = _pending_dates(pending, found)
        football_key = api_football_key()
        if dates and football_key:
            _merge(found, _lookup_api_football(http, dates, football_key))
        data_key = football_data_key()
        dates = _pending_dates(pending, found)
        if dates and data_key:
            _merge(found, _lookup_football_data(http, dates, data_key))
        dates = _pending_dates(pending, found)
        if dates:
            _merge(found, _lookup_fotmob(http, pending, found))
    finally:
        if owns_client:
            http.close()
    resolved = [_with_referee(fixture, found) for fixture in slate]
    filled = sum(
        1
        for before, after in zip(slate, resolved, strict=True)
        if _needs_referee(before) and not _referee_missing(_text(getattr(after, "referee", "")))
    )
    if pending:
        print(f"Referee lookup filled {filled} of {len(pending)} unlisted fixtures.", flush=True)
    return resolved


def _needs_referee(fixture: Any) -> bool:
    return str(getattr(fixture, "status", "")) == "Scheduled" and _referee_missing(getattr(fixture, "referee", ""))


def _referee_missing(name: object) -> bool:
    text = str(name or "").strip()
    return text == "" or text.casefold() in {UNLISTED_REFEREE.casefold(), "tbd", "n/a", "unknown", "null", "none"}


def _clean_referee(value: object) -> str:
    if isinstance(value, Mapping):
        value = value.get("text") or value.get("name") or ""
    text = str(value or "").split(",", maxsplit=1)[0].strip()
    if _referee_missing(text):
        return ""
    return text


def _pending_dates(fixtures: Iterable[Any], found: _Index) -> list[date]:
    dates: set[date] = set()
    for fixture in fixtures:
        if _lookup(found, fixture):
            continue
        dates.update(day for day in _fixture_dates(fixture) if day != date.min)
    return sorted(dates)


def _fixture_dates(fixture: Any) -> set[date]:
    dates = {getattr(fixture, "game_date", date.min)}
    kickoff = getattr(fixture, "kickoff", None)
    if isinstance(kickoff, datetime):
        moment = kickoff if kickoff.tzinfo else kickoff.replace(tzinfo=timezone.utc)
        dates.add(moment.astimezone(timezone.utc).date())
        dates.add(moment.astimezone().date())
    return dates


def _lookup(found: _Index, fixture: Any) -> str:
    home = normalize_team_name(str(getattr(fixture, "home_team", "")))
    away = normalize_team_name(str(getattr(fixture, "away_team", "")))
    for day in _fixture_dates(fixture):
        name = found.get((day, home, away)) or found.get((day, away, home))
        if name:
            return name
    return ""


def _with_referee(fixture: _FixtureT, found: _Index) -> _FixtureT:
    if not _needs_referee(fixture):
        return fixture
    name = _lookup(found, fixture)
    if not name:
        return fixture
    return replace(fixture, referee=name)


def _merge(found: _Index, incoming: _Index) -> None:
    for key, name in incoming.items():
        found.setdefault(key, name)


def _remember(found: _Index, when: object, home: object, away: object, referee: object) -> None:
    name = _clean_referee(referee)
    home_key = normalize_team_name(str(home or ""))
    away_key = normalize_team_name(str(away or ""))
    if not name or not home_key or not away_key:
        return
    for day in _index_dates(when):
        found.setdefault((day, home_key, away_key), name)
        found.setdefault((day, away_key, home_key), name)


def _index_dates(when: object) -> set[date]:
    """Index a kickoff on both its UTC date and the machine's local date."""
    if isinstance(when, datetime):
        moment = when if when.tzinfo else when.replace(tzinfo=timezone.utc)
        return {moment.astimezone(timezone.utc).date(), moment.astimezone().date()}
    if isinstance(when, date):
        return {when}
    text = str(when or "").strip()
    if not text:
        return set()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        moment = datetime.fromisoformat(text)
    except ValueError:
        try:
            return {datetime.strptime(text[:10], "%Y-%m-%d").date()}
        except ValueError:
            return set()
    if moment.tzinfo is None:
        return {moment.date()}
    return {moment.astimezone(timezone.utc).date(), moment.astimezone().date()}


def _lookup_api_football(client: httpx.Client, dates: Sequence[date], key: str) -> _Index:
    """One `/fixtures?date=` call per date, shared by every match that day."""
    found: _Index = {}
    for day in dates:
        payload = _get_json(client, API_FOOTBALL_FIXTURES, {"date": day.isoformat()}, {"x-apisports-key": key})
        if payload is None:
            continue
        for item in payload.get("response") or []:
            fixture = item.get("fixture") or {}
            teams = item.get("teams") or {}
            _remember(
                found,
                fixture.get("date") or day.isoformat(),
                (teams.get("home") or {}).get("name"),
                (teams.get("away") or {}).get("name"),
                fixture.get("referee"),
            )
        paging = payload.get("paging") or {}
        current = int(paging.get("current") or 1)
        total = int(paging.get("total") or 1)
        for page in range(current + 1, total + 1):
            extra = _get_json(
                client,
                API_FOOTBALL_FIXTURES,
                {"date": day.isoformat(), "page": str(page)},
                {"x-apisports-key": key},
            )
            for item in (extra or {}).get("response") or []:
                fixture = item.get("fixture") or {}
                teams = item.get("teams") or {}
                _remember(
                    found,
                    fixture.get("date") or day.isoformat(),
                    (teams.get("home") or {}).get("name"),
                    (teams.get("away") or {}).get("name"),
                    fixture.get("referee"),
                )
    return found


def _lookup_football_data(client: httpx.Client, dates: Sequence[date], key: str) -> _Index:
    """One football-data.org matches call covering every date still missing."""
    found: _Index = {}
    payload = _get_json(
        client,
        FOOTBALL_DATA_MATCHES,
        {"dateFrom": dates[0].isoformat(), "dateTo": dates[-1].isoformat()},
        {"X-Auth-Token": key},
    )
    if payload is None:
        return found
    for match in payload.get("matches") or []:
        referee = ""
        for official in match.get("referees") or []:
            if str(official.get("type") or "").upper() == "REFEREE":
                referee = str(official.get("name") or "")
                break
        home = match.get("homeTeam") or {}
        away = match.get("awayTeam") or {}
        _remember(
            found,
            match.get("utcDate"),
            home.get("name") or home.get("shortName"),
            away.get("name") or away.get("shortName"),
            referee,
        )
    return found


def _lookup_fotmob(client: httpx.Client, fixtures: Sequence[Any], found: _Index) -> _Index:
    """Match FotMob's schedule, then read each fixture's referee page."""
    resolved: _Index = {}
    needed_by_date: dict[date, list[Any]] = {}
    for fixture in fixtures:
        if _lookup(found, fixture) or _lookup(resolved, fixture):
            continue
        for day in _fixture_dates(fixture):
            if day == date.min:
                continue
            needed_by_date.setdefault(day, []).append(fixture)
    for day, pending in needed_by_date.items():
        schedule = _fotmob_json(client, f"/api/data/matches?date={day.strftime('%Y%m%d')}")
        ids = _fotmob_ids(schedule or {})
        seen: set[str] = set()
        for fixture in pending:
            if _lookup(resolved, fixture):
                continue
            match_id = _fotmob_match_id(ids, fixture)
            if not match_id or match_id in seen:
                continue
            seen.add(match_id)
            detail = _fotmob_json(client, f"/api/data/matchDetails?matchId={match_id}")
            referee = _fotmob_referee(detail or {})
            if not referee:
                continue
            _remember(resolved, day, fixture.home_team, fixture.away_team, referee)
    return resolved


def _fotmob_ids(payload: Mapping[str, Any]) -> list[tuple[str, str, str]]:
    rows: list[tuple[str, str, str]] = []
    leagues = payload.get("leagues") or []
    if isinstance(payload, list):
        leagues = payload
    for league in leagues:
        if not isinstance(league, Mapping):
            continue
        for match in league.get("matches") or []:
            if not isinstance(match, Mapping):
                continue
            match_id = str(match.get("id") or "")
            home = _side_name(match.get("home"))
            away = _side_name(match.get("away"))
            if match_id and home and away:
                rows.append((match_id, home, away))
    return rows


def _fotmob_match_id(rows: Sequence[tuple[str, str, str]], fixture: Any) -> str:
    home = normalize_team_name(str(getattr(fixture, "home_team", "")))
    away = normalize_team_name(str(getattr(fixture, "away_team", "")))
    for match_id, home_name, away_name in rows:
        left = normalize_team_name(home_name)
        right = normalize_team_name(away_name)
        if {left, right} == {home, away}:
            return match_id
    return ""


def _fotmob_referee(payload: Mapping[str, Any]) -> str:
    """Read `content.matchFacts.infoBox.Referee` from a FotMob match page."""
    content = payload.get("content") or {}
    facts = content.get("matchFacts") or {}
    info = facts.get("infoBox") or {}
    if not isinstance(info, Mapping):
        return ""
    return _clean_referee(info.get("Referee"))


def _side_name(side: object) -> str:
    if isinstance(side, Mapping):
        return str(side.get("name") or side.get("shortName") or "")
    return str(side or "")


def _text(value: object) -> str:
    return str(value or "")


def _fotmob_json(client: httpx.Client, path: str) -> dict[str, Any] | None:
    response = _request(client, FOTMOB_ORIGIN + path, None, BROWSER_HEADERS)
    if response is None:
        return None
    if response.status_code in {401, 403}:
        response = _request(client, FOTMOB_ORIGIN + path, None, _fotmob_headers(client, path))
    if response is None or response.status_code != 200:
        return None
    try:
        payload = response.json()
    except ValueError:
        return None
    return payload if isinstance(payload, dict) else None


def _fotmob_headers(client: httpx.Client, path: str) -> dict[str, str]:
    foo, build_time, secret = _fotmob_signing(client)
    body = {
        "url": path,
        "code": int(datetime.now(timezone.utc).timestamp() * 1000),
        "foo": foo,
        "buildTime": build_time,
    }
    signature = hashlib.md5(
        (json.dumps(body, separators=(",", ":")) + secret).encode(),
        usedforsecurity=False,
    ).hexdigest().upper()
    token = json.dumps({"body": body, "signature": signature}, separators=(",", ":"))
    day = datetime.now(timezone.utc).strftime("%Y%m%d")
    client_token = hashlib.md5(f"{day}nnarbfotmob".encode(), usedforsecurity=False).hexdigest().upper()
    return {
        **BROWSER_HEADERS,
        "x-mas": base64.b64encode(token.encode()).decode(),
        "fotmob-client": client_token,
    }


def _fotmob_signing(client: httpx.Client) -> tuple[str, str, str]:
    """Read FotMob's public page bundle, falling back to the last known copy."""
    global _FOTMOB_SIGNING
    if _FOTMOB_SIGNING is not None:
        return _FOTMOB_SIGNING
    try:
        page = _request(client, FOTMOB_ORIGIN + "/", None, {"User-Agent": BROWSER_HEADERS["User-Agent"], "Accept": "text/html"})
        script_url = _APP_SCRIPT.search(page.text) if page is not None and page.status_code == 200 else None
        if script_url is not None:
            script = _request(client, script_url.group(0), None, {"User-Agent": BROWSER_HEADERS["User-Agent"]})
            if script is not None and script.status_code == 200:
                foo = _FOO.search(script.text)
                build = _BUILD.search(script.text)
                secret = _SECRET.search(script.text)
                if foo and build and secret:
                    _FOTMOB_SIGNING = (foo.group(1), build.group(1), secret.group(1))
                    return _FOTMOB_SIGNING
    except httpx.HTTPError:
        pass
    _FOTMOB_SIGNING = _FOTMOB_FALLBACK
    return _FOTMOB_SIGNING


def _get_json(
    client: httpx.Client,
    url: str,
    params: dict[str, str] | None,
    headers: dict[str, str],
) -> dict[str, Any] | None:
    response = _request(client, url, params, headers)
    if response is None or response.status_code != 200:
        return None
    try:
        payload = response.json()
    except ValueError:
        return None
    return payload if isinstance(payload, dict) else None


def _request(
    client: httpx.Client,
    url: str,
    params: dict[str, str] | None,
    headers: dict[str, str] | None,
) -> httpx.Response | None:
    try:
        response = client.get(url, params=params, headers=headers)
    except httpx.HTTPError as exc:
        print(f"Referee source {url} failed: {exc}", flush=True)
        return None
    if response.status_code >= 500:
        print(f"Referee source {url} returned {response.status_code}", flush=True)
        return None
    return response
