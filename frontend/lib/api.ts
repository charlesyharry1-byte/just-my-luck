import type {
  NbaDetail,
  NbaTrackerResponse,
  PlayersResponse,
  SoccerMatchAnalysis,
  SoccerResponse,
  SoccerTrackerDetail,
  SoccerTrackerSlate,
  StatMarket,
} from "./types";

export const API_BASE = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

export type NbaQuery = {
  stat: StatMarket;
  line: number | null;
  lastN: number | null;
  venue: "all" | "home" | "away";
  excludeBlowouts: boolean;
  withoutPlayer: string;
};

async function readError(response: Response): Promise<string> {
  try {
    const body = (await response.json()) as { detail?: unknown };
    if (typeof body.detail === "string") {
      return body.detail;
    }
  } catch {
    /* response body was not JSON */
  }
  return `Request failed (${response.status})`;
}

export async function fetchPlayers(signal?: AbortSignal): Promise<PlayersResponse> {
  const response = await fetch(`${API_BASE}/api/nba/players`, { signal, cache: "no-store" });
  if (!response.ok) {
    throw new Error(await readError(response));
  }
  return response.json() as Promise<PlayersResponse>;
}

export async function fetchPlayerDetail(
  playerId: string,
  query: NbaQuery,
  signal?: AbortSignal,
): Promise<NbaDetail> {
  const params = new URLSearchParams({ stat: query.stat });
  if (query.line !== null && Number.isFinite(query.line)) {
    params.set("line", String(query.line));
  }
  if (query.lastN !== null) {
    params.set("last_n", String(query.lastN));
  }
  if (query.venue === "home") {
    params.set("is_home", "true");
  } else if (query.venue === "away") {
    params.set("is_home", "false");
  }
  if (query.excludeBlowouts) {
    params.set("exclude_blowouts", "true");
  }
  if (query.withoutPlayer) {
    params.set("without_player", query.withoutPlayer);
  }
  const response = await fetch(`${API_BASE}/api/nba/player/${encodeURIComponent(playerId)}?${params}`, {
    signal,
    cache: "no-store",
  });
  if (!response.ok) {
    throw new Error(await readError(response));
  }
  return response.json() as Promise<NbaDetail>;
}

export async function refreshLiveData(sport: "all" | "nba" | "soccer" = "all"): Promise<void> {
  const response = await fetch(`${API_BASE}/api/sync/refresh?sport=${sport}`, {
    method: "POST",
    cache: "no-store",
  });
  if (!response.ok) {
    throw new Error(await readError(response));
  }
}

export async function fetchNbaTracker(signal?: AbortSignal): Promise<NbaTrackerResponse> {
  const response = await fetch(`${API_BASE}/api/tracker/nba`, { signal, cache: "no-store" });
  if (!response.ok) {
    throw new Error(await readError(response));
  }
  return response.json() as Promise<NbaTrackerResponse>;
}

export async function fetchSoccerTrackerSlate(signal?: AbortSignal): Promise<SoccerTrackerSlate> {
  const response = await fetch(`${API_BASE}/api/tracker/soccer`, { signal, cache: "no-store" });
  if (!response.ok) {
    throw new Error(await readError(response));
  }
  return response.json() as Promise<SoccerTrackerSlate>;
}

export async function fetchSoccerTracker(matchId: string, signal?: AbortSignal): Promise<SoccerTrackerDetail> {
  const response = await fetch(`${API_BASE}/api/tracker/soccer/${encodeURIComponent(matchId)}`, {
    signal,
    cache: "no-store",
  });
  if (!response.ok) {
    throw new Error(await readError(response));
  }
  return response.json() as Promise<SoccerTrackerDetail>;
}

export async function fetchSoccerMatchAnalysis(
  matchId: string,
  signal?: AbortSignal,
): Promise<SoccerMatchAnalysis> {
  const response = await fetch(`${API_BASE}/api/soccer/match/${encodeURIComponent(matchId)}/analysis`, {
    signal,
    cache: "no-store",
  });
  if (!response.ok) {
    throw new Error(await readError(response));
  }
  return response.json() as Promise<SoccerMatchAnalysis>;
}

export async function fetchSoccerPredictions(signal?: AbortSignal): Promise<SoccerResponse> {
  const response = await fetch(`${API_BASE}/api/soccer/predictions`, { signal, cache: "no-store" });
  if (!response.ok) {
    throw new Error(await readError(response));
  }
  return response.json() as Promise<SoccerResponse>;
}
