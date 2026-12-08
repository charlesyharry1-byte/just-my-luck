"use client";

import { useEffect, useState } from "react";

import { SoccerMatchAnalysisModal } from "@/components/SoccerMatchAnalysisModal";
import { TrackStatButton } from "@/components/track-stat-button";
import { fetchSoccerPredictions, refreshLiveData } from "@/lib/api";
import { SOCCER_WATCH_STATS, type WatchStatOption } from "@/lib/watchlist";
import {
  SOCCER_COMPETITIONS,
  type Projection,
  type SoccerCompetitionId,
  type SoccerMatch,
  type SoccerResponse,
  type TeamAverages,
} from "@/lib/types";

function formatNumber(value: number | null | undefined): string {
  if (value === null || value === undefined || Number.isNaN(Number(value))) {
    return "-";
  }
  return Number(value).toFixed(1);
}

function displayText(value: string | null | undefined, fallback = "-"): string {
  const text = value?.trim();
  return text ? text : fallback;
}

function PredictionTile({ projection }: { projection: Projection }) {
  return (
    <div className="rounded-xl border border-white/10 bg-black/25 p-3">
      <p className="text-[11px] font-medium tracking-wide text-zinc-400 uppercase">
        {projection?.label ?? projection?.stat ?? "-"}
      </p>
      <p className="mt-1 text-2xl font-semibold text-zinc-50">{formatNumber(projection?.predicted_value)}</p>
      <p className="mt-1 text-xs text-emerald-300">
        {formatNumber(projection?.confidence_low)} – {formatNumber(projection?.confidence_high)}
      </p>
    </div>
  );
}

function FormBlock({ title, averages }: { title: string; averages?: TeamAverages | null }) {
  const rows = [
    ["Shots", averages?.shots_L5, averages?.shots_L10],
    ["Corners", averages?.corners_L5, averages?.corners_L10],
    ["Fouls", averages?.fouls_L5, averages?.fouls_L10],
  ] as const;
  return (
    <div>
      <p className="text-xs font-semibold tracking-wide text-zinc-300 uppercase">{displayText(title)}</p>
      <table className="mt-2 w-full text-sm">
        <thead>
          <tr className="text-left text-[11px] tracking-wide text-zinc-500 uppercase">
            <th className="py-1 font-medium">Stat</th>
            <th className="py-1 font-medium">L5</th>
            <th className="py-1 font-medium">L10</th>
          </tr>
        </thead>
        <tbody>
          {rows.map(([label, l5, l10]) => (
            <tr key={label} className="border-t border-white/5 text-zinc-200">
              <td className="py-1.5">{label}</td>
              <td className="py-1.5 font-medium">{formatNumber(l5)}</td>
              <td className="py-1.5 font-medium">{formatNumber(l10)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function LiveBadge() {
  return (
    <span className="inline-flex items-center gap-1.5 rounded-full bg-rose-500/15 px-2 py-0.5 text-[11px] font-bold tracking-wide text-rose-300 uppercase">
      <span className="relative flex h-2 w-2">
        <span className="absolute inline-flex h-full w-full animate-ping rounded-full bg-rose-400 opacity-75" />
        <span className="relative inline-flex h-2 w-2 rounded-full bg-rose-400" />
      </span>
      Live
    </span>
  );
}

function LiveCounts({ match }: { match: SoccerMatch }) {
  if ((match?.match_status ?? "Scheduled") === "Scheduled") {
    return null;
  }
  return (
    <div className="mt-3 grid grid-cols-1 gap-2 sm:grid-cols-2">
      <p className="rounded-xl bg-white/5 px-3 py-2 text-sm text-zinc-200">
        <span className="font-medium text-zinc-50">{displayText(match?.home_team)}</span>
        <span className="mx-2 text-zinc-500">·</span>
        {formatNumber(match?.live_home_shots)} shots
        <span className="mx-2 text-zinc-500">·</span>
        {formatNumber(match?.live_home_corners)} corners
        <span className="mx-2 text-zinc-500">·</span>
        {formatNumber(match?.live_home_fouls)} fouls
      </p>
      <p className="rounded-xl bg-white/5 px-3 py-2 text-sm text-zinc-200">
        <span className="font-medium text-zinc-50">{displayText(match?.away_team)}</span>
        <span className="mx-2 text-zinc-500">·</span>
        {formatNumber(match?.live_away_shots)} shots
        <span className="mx-2 text-zinc-500">·</span>
        {formatNumber(match?.live_away_corners)} corners
        <span className="mx-2 text-zinc-500">·</span>
        {formatNumber(match?.live_away_fouls)} fouls
      </p>
    </div>
  );
}

function MatchCard({ match, onOpen }: { match: SoccerMatch; onOpen: () => void }) {
  const predictions = [
    match?.predictions?.combined_shots,
    match?.predictions?.combined_fouls,
    match?.predictions?.home_team_shots,
    match?.predictions?.away_team_shots,
    match?.predictions?.combined_corners,
    match?.predictions?.home_team_corners,
    match?.predictions?.away_team_corners,
  ].filter((projection): projection is Projection => projection != null);
  const watchOptions: WatchStatOption[] = SOCCER_WATCH_STATS.map((stat) => ({
    statKey: stat.statKey,
    statLabel: stat.statLabel,
    defaultLine: Number(match?.predictions?.[stat.predictionKey as keyof NonNullable<SoccerMatch["predictions"]>]?.predicted_value ?? 0),
  }));
  const status = match?.match_status ?? "Scheduled";
  const liveScore = match?.live_score?.trim();
  const showScore = status !== "Scheduled";
  return (
    <article
      className="cursor-pointer rounded-2xl border border-white/10 bg-[#0c1219] p-4 transition hover:border-emerald-400/40 hover:bg-[#101820] sm:p-5"
      onClick={onOpen}
    >
      <header className="flex flex-col gap-3 sm:flex-row sm:flex-wrap sm:items-start sm:justify-between">
        <div>
          <p className="flex flex-wrap items-center gap-2 text-xs tracking-wide text-zinc-500 uppercase">
            <span>{displayText(match?.competition_label || match?.competition_name || match?.competition)}</span>
            <span>{displayText(match?.game_date)}</span>
            {status === "Live" ? <LiveBadge /> : null}
            {status === "Final" ? (
              <span className="rounded-full bg-white/10 px-2 py-0.5 text-[11px] font-bold text-zinc-300">Final</span>
            ) : null}
          </p>
          <h2 className="mt-1 text-xl font-semibold text-zinc-50">
            {displayText(match?.home_team)}
            {showScore ? (
              <span className="mx-2 text-base font-semibold text-zinc-100">{liveScore || "-"}</span>
            ) : (
              <span className="mx-2 text-sm font-medium text-zinc-500">vs</span>
            )}
            {displayText(match?.away_team)}
          </h2>
        </div>
        <div className="rounded-xl bg-white/5 px-3 py-2 text-right">
          <p className="text-[11px] tracking-wide text-zinc-500 uppercase">Referee</p>
          <p className="text-sm font-medium text-zinc-100">{displayText(match?.referee, "Unlisted")}</p>
          <p className="mt-1 text-xs text-zinc-400">
            {formatNumber(match?.referee_averages?.fouls_per_game_L5)} fouls/game L5 ·{" "}
            {formatNumber(match?.referee_averages?.fouls_per_game_L10)} L10
          </p>
        </div>
      </header>

      <LiveCounts match={match} />

      {predictions.length > 0 ? (
        <>
          <p className="mt-4 text-[11px] tracking-wide text-zinc-500 uppercase">Pre-match model projection</p>
          <div className="mt-2 grid grid-cols-1 gap-2 sm:grid-cols-2 xl:grid-cols-4">
            {predictions.map((projection, index) => (
              <PredictionTile key={`${projection?.stat ?? "stat"}-${projection?.label ?? index}`} projection={projection} />
            ))}
          </div>
        </>
      ) : (
        <p className="mt-4 text-sm text-zinc-400">Pre-match projection unavailable for this fixture.</p>
      )}

      <div className="mt-5 grid grid-cols-1 gap-4 sm:grid-cols-2">
        <FormBlock title={match?.home_team ?? "-"} averages={match?.home_averages} />
        <FormBlock title={match?.away_team ?? "-"} averages={match?.away_averages} />
      </div>
      <div className="mt-4 flex flex-col gap-2 sm:flex-row sm:justify-end">
        <TrackStatButton
          sport="soccer"
          matchId={match?.match_id ?? ""}
          title={`${displayText(match?.home_team)} vs ${displayText(match?.away_team)}`}
          options={watchOptions}
        />
        <button
          type="button"
          onClick={(event) => {
            event.stopPropagation();
            onOpen();
          }}
          className="inline-flex min-h-11 w-full items-center justify-center rounded-full bg-emerald-400 px-3 text-sm font-semibold text-zinc-950 hover:bg-emerald-300 sm:min-h-0 sm:w-auto sm:py-1.5"
        >
          Deep Analysis →
        </button>
      </div>
    </article>
  );
}

function kickoffSortKey(match: SoccerMatch): string {
  const kickoff = match?.kickoff_time?.trim();
  if (kickoff) {
    return kickoff;
  }
  return match?.game_date?.trim() || "";
}

function matchesFilter(match: SoccerMatch, competition: SoccerCompetitionId): boolean {
  if (competition === "all") {
    return true;
  }
  if (competition === "cups") {
    return match?.competition_group === "cup";
  }
  return match?.competition === competition;
}

function LoadingState() {
  return (
    <div className="flex items-center gap-3 rounded-2xl border border-white/10 bg-[#0c1219] px-5 py-8" role="status">
      <span className="h-5 w-5 animate-spin rounded-full border-2 border-emerald-400 border-t-transparent" />
      <p className="text-sm text-zinc-300">Loading soccer fixtures…</p>
    </div>
  );
}

function EmptyState({
  label,
  syncing,
  onSync,
}: {
  label: string;
  syncing: boolean;
  onSync: () => void;
}) {
  return (
    <article className="rounded-2xl border border-dashed border-white/15 bg-[#0c1219] px-6 py-10 text-center">
      <h2 className="text-lg font-semibold text-zinc-50">No matches for this competition</h2>
      <p className="mx-auto mt-2 max-w-md text-sm leading-6 text-zinc-400">
        Nothing in {label} is on today&apos;s slate. Sync to pull scheduled, live, and finished matches.
      </p>
      <button
        type="button"
        onClick={onSync}
        disabled={syncing}
        className="mt-5 rounded-full bg-emerald-400 px-4 py-2 text-sm font-semibold text-zinc-950 disabled:cursor-wait disabled:opacity-70"
      >
        {syncing ? "Syncing…" : "Sync Soccer Data"}
      </button>
    </article>
  );
}

export function SoccerBoard({ dataVersion = 0 }: { dataVersion?: number }) {
  const [payload, setPayload] = useState<SoccerResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [syncing, setSyncing] = useState(false);
  const [competition, setCompetition] = useState<SoccerCompetitionId>("all");
  const [selectedMatch, setSelectedMatch] = useState<SoccerMatch | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    setLoading(true);
    fetchSoccerPredictions(controller.signal)
      .then((body) => {
        setPayload(body);
        setError(null);
      })
      .catch((reason: unknown) => {
        if (controller.signal.aborted) {
          return;
        }
        setError(reason instanceof Error ? reason.message : "Could not load soccer predictions");
      })
      .finally(() => {
        if (!controller.signal.aborted) {
          setLoading(false);
        }
      });
    return () => controller.abort();
  }, [dataVersion]);

  async function syncSoccer() {
    setSyncing(true);
    setError(null);
    try {
      await refreshLiveData("soccer");
      const body = await fetchSoccerPredictions();
      setPayload(body);
    } catch (reason: unknown) {
      setError(reason instanceof Error ? reason.message : "Could not sync soccer data");
    } finally {
      setSyncing(false);
    }
  }

  const matches = [...(payload?.matches ?? [])].sort((left, right) => {
    const byKickoff = kickoffSortKey(left).localeCompare(kickoffSortKey(right));
    if (byKickoff !== 0) {
      return byKickoff;
    }
    return (left?.home_team ?? "").localeCompare(right?.home_team ?? "");
  });
  const visible = matches.filter((match) => matchesFilter(match, competition));
  const selected = SOCCER_COMPETITIONS.find((option) => option.id === competition);

  return (
    <div className="space-y-4">
      {error ? (
        <p className="rounded-xl border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-sm text-rose-200" role="alert">
          {error}
        </p>
      ) : null}

      {loading && !payload ? <LoadingState /> : null}

      {payload ? (
        <>
          <div className="flex flex-col gap-3 sm:flex-row sm:flex-wrap sm:items-end sm:justify-between">
            <p className="text-sm text-zinc-400">
              {displayText(payload.game_date)} · {visible.length} of {matches.length} fixtures
              {payload.model_version ? ` · model ${payload.model_version}` : ""}
            </p>
            <label className="flex w-full flex-col gap-1.5 text-xs font-medium tracking-wide text-zinc-400 uppercase sm:w-auto sm:min-w-52">
              Competition
              <select
                value={competition}
                onChange={(event) => setCompetition(event.target.value as SoccerCompetitionId)}
                className="min-h-11 rounded-xl border border-white/10 bg-[#0c1219] px-3 py-2 text-base font-medium tracking-normal text-zinc-100 normal-case sm:min-h-0 sm:text-sm"
              >
                {SOCCER_COMPETITIONS.map((option) => (
                  <option key={option.id} value={option.id}>
                    {option.label}
                  </option>
                ))}
              </select>
            </label>
          </div>
          {visible.length === 0 ? (
            <EmptyState label={selected?.label ?? "this competition"} syncing={syncing} onSync={() => void syncSoccer()} />
          ) : (
            <div className="grid grid-cols-1 gap-4">
              {visible.map((match, index) => (
                <MatchCard
                  key={match?.match_id || `${match?.competition ?? "match"}-${match?.home_team ?? index}-${match?.away_team ?? ""}-${match?.game_date ?? ""}`}
                  match={match}
                  onOpen={() => setSelectedMatch(match)}
                />
              ))}
            </div>
          )}
          {payload.disclaimer ? <p className="text-xs leading-5 text-zinc-500">{payload.disclaimer}</p> : null}
          {selectedMatch ? (
            <SoccerMatchAnalysisModal match={selectedMatch} onClose={() => setSelectedMatch(null)} />
          ) : null}
        </>
      ) : null}

      {!loading && !payload && !error ? (
        <EmptyState label="All Competitions" syncing={syncing} onSync={() => void syncSoccer()} />
      ) : null}
    </div>
  );
}
