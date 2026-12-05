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

const configuredApiUrl = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";
export const API_BASE = configuredApiUrl.replace(/\/+$/, "");

export type NbaQuery = {
  stat: StatMarket;
  line: number | null;
  lastN: number | null;
  venue: "all" | "home" | "away";
  excludeBlowouts: boolean;
  withoutPlayer: string;
};

async function fetchApi(path: string, init?: RequestInit): Promise<Response> {
  const url = `${API_BASE}${path}`;
  try {
    return await fetch(url, { ...init, cache: "no-store" });
  } catch (error) {
    if (error instanceof Error && error.name === "AbortError") {
      throw error;
    }
    const reason = error instanceof Error ? error.message : "Network error";
    throw new Error(`Network error calling ${url}: ${reason}`);
  }
}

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
  const response = await fetchApi("/api/nba/players", { signal });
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
  const response = await fetchApi(`/api/nba/player/${encodeURIComponent(playerId)}?${params}`, { signal });
  if (!response.ok) {
    throw new Error(await readError(response));
  }
  return response.json() as Promise<NbaDetail>;
}

export type SyncStatus = {
  is_syncing: boolean;
  last_sync: string | null;
  nba_rows: number;
  soccer_rows: number;
};

const SYNC_POLL_MS = 4000;

export async function fetchSyncStatus(signal?: AbortSignal): Promise<SyncStatus> {
  const response = await fetchApi("/api/sync/status", { signal });
  if (!response.ok) {
    throw new Error(await readError(response));
  }
  return response.json() as Promise<SyncStatus>;
}

export async function refreshLiveData(sport: "all" | "nba" | "soccer" = "all"): Promise<void> {
  const response = await fetchApi(`/api/sync/refresh?sport=${sport}`, { method: "POST" });
  if (!response.ok) {
    throw new Error(await readError(response));
  }
  const deadline = Date.now() + 12 * 60 * 1000;
  for (;;) {
    const status = await fetchSyncStatus();
    if (!status.is_syncing) {
      return;
    }
    if (Date.now() >= deadline) {
      throw new Error("Live sync is still running. Refresh again in a moment.");
    }
    await new Promise((resolve) => setTimeout(resolve, SYNC_POLL_MS));
  }
}

export async function fetchNbaTracker(signal?: AbortSignal): Promise<NbaTrackerResponse> {
  const response = await fetchApi("/api/tracker/nba", { signal });
  if (!response.ok) {
    throw new Error(await readError(response));
  }
  return response.json() as Promise<NbaTrackerResponse>;
}

export async function fetchSoccerTrackerSlate(signal?: AbortSignal): Promise<SoccerTrackerSlate> {
  const response = await fetchApi("/api/tracker/soccer", { signal });
  if (!response.ok) {
    throw new Error(await readError(response));
  }
  return response.json() as Promise<SoccerTrackerSlate>;
}

export async function fetchSoccerTracker(matchId: string, signal?: AbortSignal): Promise<SoccerTrackerDetail> {
  const response = await fetchApi(`/api/tracker/soccer/${encodeURIComponent(matchId)}`, { signal });
  if (!response.ok) {
    throw new Error(await readError(response));
  }
  return response.json() as Promise<SoccerTrackerDetail>;
}

export async function fetchSoccerMatchAnalysis(
  matchId: string,
  signal?: AbortSignal,
): Promise<SoccerMatchAnalysis> {
  const response = await fetchApi(`/api/soccer/match/${encodeURIComponent(matchId)}/analysis`, { signal });
  if (!response.ok) {
    throw new Error(await readError(response));
  }
  return response.json() as Promise<SoccerMatchAnalysis>;
}

export async function fetchSoccerPredictions(signal?: AbortSignal): Promise<SoccerResponse> {
  const response = await fetchApi("/api/soccer/predictions", { signal });
  if (!response.ok) {
    throw new Error(await readError(response));
  }
  return response.json() as Promise<SoccerResponse>;
}
