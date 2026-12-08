"use client";

import { useSyncExternalStore } from "react";

export type WatchSport = "soccer" | "nba";

export type WatchStatKey =
  | "combined_corners"
  | "home_corners"
  | "away_corners"
  | "combined_shots"
  | "home_shots"
  | "away_shots"
  | "combined_fouls"
  | "PTS"
  | "REB"
  | "AST"
  | "3PM"
  | "PRA";

export type WatchItem = {
  id: string;
  sport: WatchSport;
  matchId: string;
  title: string;
  statKey: WatchStatKey;
  statLabel: string;
  targetLine: number;
};

export type WatchStatOption = {
  statKey: WatchStatKey;
  statLabel: string;
  defaultLine: number;
};

const STORAGE_KEY = "jml-stat-watchlist";

const EMPTY_WATCHLIST: WatchItem[] = [];
let snapshot: WatchItem[] = EMPTY_WATCHLIST;
let hydrated = false;
const listeners = new Set<() => void>();

function emptyWatchlist(): WatchItem[] {
  return EMPTY_WATCHLIST;
}

function readStorage(): WatchItem[] {
  if (typeof window === "undefined") {
    return [];
  }
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) {
      return [];
    }
    const parsed = JSON.parse(raw) as WatchItem[];
    if (!Array.isArray(parsed)) {
      return [];
    }
    return parsed.filter((item) => Boolean(item?.id && item.statKey && item.matchId && item.sport));
  } catch {
    return [];
  }
}

function hydrate(): void {
  if (hydrated || typeof window === "undefined") {
    return;
  }
  snapshot = readStorage();
  hydrated = true;
  window.addEventListener("storage", (event) => {
    if (event.key === STORAGE_KEY) {
      snapshot = readStorage();
      listeners.forEach((listener) => listener());
    }
  });
}

function persist(next: WatchItem[]): void {
  snapshot = next;
  if (typeof window !== "undefined") {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(next));
  }
  listeners.forEach((listener) => listener());
}

export function watchItemId(sport: WatchSport, matchId: string, statKey: string): string {
  return `${sport}:${matchId}:${statKey}`;
}

export function getWatchlist(): WatchItem[] {
  hydrate();
  return snapshot;
}

function subscribe(listener: () => void): () => void {
  hydrate();
  listeners.add(listener);
  return () => listeners.delete(listener);
}

export function useWatchlist(): WatchItem[] {
  return useSyncExternalStore(subscribe, getWatchlist, emptyWatchlist);
}

export function pinWatchItem(item: Omit<WatchItem, "id"> & { id?: string }): void {
  hydrate();
  const id = item.id ?? watchItemId(item.sport, item.matchId, item.statKey);
  const next = snapshot.filter((row) => row.id !== id);
  const targetLine = Number.isFinite(item.targetLine) ? item.targetLine : 0;
  next.unshift({ ...item, id, targetLine });
  persist(next);
}

export function updateWatchTarget(id: string, targetLine: number): void {
  hydrate();
  if (!Number.isFinite(targetLine)) {
    return;
  }
  persist(snapshot.map((item) => (item.id === id ? { ...item, targetLine } : item)));
}

export function removeWatchItem(id: string): void {
  hydrate();
  persist(snapshot.filter((item) => item.id !== id));
}

export const SOCCER_WATCH_STATS: { statKey: WatchStatKey; statLabel: string; predictionKey: string }[] = [
  { statKey: "combined_corners", statLabel: "Combined Corners", predictionKey: "combined_corners" },
  { statKey: "home_corners", statLabel: "Home Corners", predictionKey: "home_team_corners" },
  { statKey: "away_corners", statLabel: "Away Corners", predictionKey: "away_team_corners" },
  { statKey: "combined_shots", statLabel: "Combined Shots", predictionKey: "combined_shots" },
  { statKey: "home_shots", statLabel: "Home Shots", predictionKey: "home_team_shots" },
  { statKey: "away_shots", statLabel: "Away Shots", predictionKey: "away_team_shots" },
  { statKey: "combined_fouls", statLabel: "Combined Fouls", predictionKey: "combined_fouls" },
];

export const NBA_WATCH_STATS: { statKey: WatchStatKey; statLabel: string }[] = [
  { statKey: "PTS", statLabel: "Points" },
  { statKey: "REB", statLabel: "Rebounds" },
  { statKey: "AST", statLabel: "Assists" },
  { statKey: "3PM", statLabel: "Threes" },
  { statKey: "PRA", statLabel: "Pts + Reb + Ast" },
];
