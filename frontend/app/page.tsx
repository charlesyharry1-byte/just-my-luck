"use client";

import { useState } from "react";

import { Logo } from "@/components/Logo";
import { MatchTracker } from "@/components/match-tracker";
import { NbaBoard } from "@/components/nba-board";
import { SoccerBoard } from "@/components/soccer-board";
import { refreshLiveData } from "@/lib/api";
import { DISCLAIMER } from "@/lib/types";

const TABS = [
  { id: "nba", label: "NBA Player Props" },
  { id: "soccer", label: "Soccer Match Stats" },
  { id: "tracker", label: "Match Tracker" },
] as const;

type TabId = (typeof TABS)[number]["id"];

function AutoRefreshSwitch({
  checked,
  onChange,
}: {
  checked: boolean;
  onChange: (checked: boolean) => void;
}) {
  return (
    <input
      type="checkbox"
      role="switch"
      aria-label="Live Auto-Refresh (60s)"
      checked={checked}
      onChange={(event) => onChange(event.target.checked)}
      className="h-5 w-9 shrink-0 cursor-pointer appearance-none rounded-full bg-white/15 bg-no-repeat transition checked:bg-emerald-400"
      style={{
        backgroundImage: "radial-gradient(circle at center, white 0 7px, transparent 8px)",
        backgroundSize: "1rem 1rem",
        backgroundPosition: checked ? "1.15rem center" : "0.15rem center",
      }}
    />
  );
}

export default function Home() {
  const [tab, setTab] = useState<TabId>("nba");
  const [dataVersion, setDataVersion] = useState(0);
  const [refreshing, setRefreshing] = useState(false);
  const [refreshError, setRefreshError] = useState<string | null>(null);
  const [autoRefresh, setAutoRefresh] = useState(false);

  async function refresh() {
    setRefreshing(true);
    setRefreshError(null);
    try {
      await refreshLiveData("all");
      setDataVersion((current) => current + 1);
    } catch (reason: unknown) {
      setRefreshError(reason instanceof Error ? reason.message : "Could not refresh live data");
    } finally {
      setRefreshing(false);
    }
  }

  return (
    <div className="min-h-full overflow-x-hidden bg-[#070b12] text-zinc-100">
      <header className="border-b border-white/10 bg-[#070b12]/90 backdrop-blur">
        <div className="sm:hidden">
          <div className="flex items-center justify-between gap-2 px-4 py-3">
            <Logo compact />
            <div className="flex min-w-0 items-center gap-2">
              <label className="inline-flex min-h-11 min-w-0 cursor-pointer items-center gap-2 text-xs font-medium text-zinc-300">
                <AutoRefreshSwitch checked={autoRefresh} onChange={setAutoRefresh} />
                <span className="truncate">Live Auto-Refresh (60s)</span>
              </label>
              <button
                type="button"
                onClick={() => void refresh()}
                disabled={refreshing}
                aria-label="Refresh Live Data"
                className="min-h-11 shrink-0 rounded-full bg-emerald-400 px-3 text-sm font-semibold text-zinc-950 disabled:cursor-wait disabled:opacity-70"
              >
                {refreshing ? "…" : "Refresh"}
              </button>
            </div>
          </div>
          <nav className="flex gap-2 overflow-x-auto whitespace-nowrap px-4 pb-3" aria-label="Sports">
            {TABS.map((item) => (
              <button
                key={item.id}
                type="button"
                onClick={() => setTab(item.id)}
                className={`min-h-[44px] shrink-0 rounded-full px-4 text-sm font-semibold ${
                  tab === item.id ? "bg-white text-zinc-950" : "bg-white/5 text-zinc-300 hover:bg-white/10"
                }`}
                aria-current={tab === item.id ? "page" : undefined}
              >
                {item.label}
              </button>
            ))}
          </nav>
        </div>
        <div className="mx-auto hidden max-w-6xl flex-wrap items-center justify-between gap-x-4 gap-y-3 px-4 py-3 sm:flex sm:px-6">
          <Logo />
          <div className="flex flex-wrap items-center gap-2">
            <label className="inline-flex cursor-pointer items-center gap-2 text-xs font-medium text-zinc-300">
              <AutoRefreshSwitch checked={autoRefresh} onChange={setAutoRefresh} />
              Live Auto-Refresh (60s)
            </label>
            <button
              type="button"
              onClick={() => void refresh()}
              disabled={refreshing}
              className="rounded-full bg-emerald-400 px-4 py-2 text-sm font-semibold text-zinc-950 disabled:cursor-wait disabled:opacity-70"
            >
              {refreshing ? "Refreshing…" : "Refresh Live Data"}
            </button>
            <nav className="flex gap-2" aria-label="Sports">
            {TABS.map((item) => (
              <button
                key={item.id}
                type="button"
                onClick={() => setTab(item.id)}
                className={`rounded-full px-4 py-2 text-sm font-semibold ${
                  tab === item.id ? "bg-white text-zinc-950" : "bg-white/5 text-zinc-300 hover:bg-white/10"
                }`}
                aria-current={tab === item.id ? "page" : undefined}
              >
                {item.label}
              </button>
            ))}
            </nav>
          </div>
        </div>
        {refreshError ? (
          <p className="mx-auto max-w-6xl px-4 pb-3 text-sm text-rose-300 sm:px-6">{refreshError}</p>
        ) : null}
        {refreshing ? (
          <p className="mx-auto max-w-6xl px-4 pb-3 text-sm text-zinc-400 sm:px-6">
            Pulling live scores and retraining the models. This can take a minute.
          </p>
        ) : null}
      </header>

      <div className="border-b border-amber-400/20 bg-amber-400/10">
        <p className="mx-auto max-w-6xl px-4 py-2.5 text-xs leading-5 text-amber-100 sm:px-6">{DISCLAIMER}</p>
      </div>

      <main className="mx-auto min-w-0 max-w-6xl px-4 py-6 sm:px-6">
        <div className={tab === "nba" ? undefined : "hidden"}>
          <NbaBoard dataVersion={dataVersion} />
        </div>
        <div className={tab === "soccer" ? undefined : "hidden"}>
          <SoccerBoard dataVersion={dataVersion} />
        </div>
        <div className={tab === "tracker" ? undefined : "hidden"}>
          <MatchTracker autoRefresh={autoRefresh} dataVersion={dataVersion} />
        </div>
      </main>

      <footer className="border-t border-white/10">
        <p className="mx-auto max-w-6xl px-4 py-6 text-xs leading-5 text-zinc-500 sm:px-6">{DISCLAIMER}</p>
      </footer>
    </div>
  );
}
