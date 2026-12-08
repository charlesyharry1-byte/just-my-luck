"use client";

import { useEffect, useMemo, useState } from "react";

import { fetchSoccerMatchAnalysis } from "@/lib/api";
import { DISCLAIMER, type Projection, type SoccerMatch, type SoccerMatchAnalysis, type SoccerRecentGame, type SoccerTeamAnalysis } from "@/lib/types";

type FormWindow = 5 | 10;
type SideKey = "home" | "away";

function formatNumber(value: number | null | undefined, digits = 1): string {
  if (value === null || value === undefined || Number.isNaN(Number(value))) {
    return "—";
  }
  return Number(value).toFixed(digits);
}

function displayText(value: string | null | undefined, fallback = "—"): string {
  const text = value?.trim();
  return text ? text : fallback;
}

function Possession({ value }: { value: number | null | undefined }) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) {
    return <span>—</span>;
  }
  return <span>{Number(value).toFixed(0)}%</span>;
}

export function SoccerMatchAnalysisModal({
  match,
  onClose,
}: {
  match: SoccerMatch;
  onClose: () => void;
}) {
  const [payload, setPayload] = useState<SoccerMatchAnalysis | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [side, setSide] = useState<SideKey>("home");
  const [windowSize, setWindowSize] = useState<FormWindow>(5);

  useEffect(() => {
    const matchId = match.match_id?.trim();
    if (!matchId) {
      setError("This fixture does not have a match id yet.");
      setLoading(false);
      return;
    }
    const controller = new AbortController();
    setLoading(true);
    fetchSoccerMatchAnalysis(matchId, controller.signal)
      .then((body) => {
        setPayload(body);
        setError(null);
      })
      .catch((reason: unknown) => {
        if (controller.signal.aborted) {
          return;
        }
        setError(reason instanceof Error ? reason.message : "Could not load match analysis");
      })
      .finally(() => {
        if (!controller.signal.aborted) {
          setLoading(false);
        }
      });
    return () => controller.abort();
  }, [match.match_id]);

  useEffect(() => {
    function onKey(event: KeyboardEvent) {
      if (event.key === "Escape") {
        onClose();
      }
    }
    window.addEventListener("keydown", onKey);
    const previous = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    return () => {
      window.removeEventListener("keydown", onKey);
      document.body.style.overflow = previous;
    };
  }, [onClose]);

  const home = payload?.home_team;
  const away = payload?.away_team;
  const selected = side === "home" ? home : away;
  const games = useMemo(() => (selected?.recent_games ?? []).slice(0, windowSize), [selected, windowSize]);
  const predictions = payload?.predictions ?? match.predictions ?? null;
  const projectionTiles = [
    predictions?.combined_shots,
    predictions?.combined_fouls,
    predictions?.home_team_shots,
    predictions?.away_team_shots,
    predictions?.combined_corners,
    predictions?.home_team_corners,
    predictions?.away_team_corners,
  ].filter((item): item is Projection => item != null);

  return (
    <div className="fixed inset-0 z-50 flex items-end justify-center sm:items-stretch sm:justify-end">
      <button
        type="button"
        className="absolute inset-0 bg-black/60"
        aria-label="Close deep analysis"
        onClick={onClose}
      />
      <aside
        role="dialog"
        aria-modal="true"
        aria-labelledby="deep-analysis-title"
        className="relative flex h-[92vh] w-full flex-col overflow-y-auto rounded-t-2xl border border-white/10 bg-[#0c1219] shadow-2xl sm:h-full sm:max-w-3xl sm:rounded-none sm:border-y-0 sm:border-r-0 sm:border-l"
      >
        <header className="sticky top-0 z-10 flex items-start justify-between gap-3 border-b border-white/10 bg-[#0c1219]/95 px-4 py-3 backdrop-blur sm:px-5 sm:py-4">
          <div className="min-w-0">
            <p className="text-[11px] tracking-wide text-zinc-500 uppercase">Deep Match Analysis</p>
            <h2 id="deep-analysis-title" className="mt-1 text-lg font-semibold text-zinc-50 sm:text-xl">
              {displayText(match.home_team)} vs {displayText(match.away_team)}
            </h2>
            <p className="mt-1 text-xs text-zinc-400">
              {displayText(match.competition_label || match.competition_name || match.competition)} ·{" "}
              {displayText(match.game_date)}
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="min-h-11 shrink-0 rounded-full bg-white/10 px-3 text-sm font-semibold text-zinc-100 hover:bg-white/15 sm:min-h-0 sm:py-1.5"
          >
            Close
          </button>
        </header>

        <div className="space-y-6 px-4 py-5 sm:px-5">
          {error ? (
            <p className="rounded-xl border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-sm text-rose-200" role="alert">
              {error}
            </p>
          ) : null}
          {loading ? (
            <div className="flex items-center gap-3 rounded-2xl border border-white/10 px-5 py-8" role="status">
              <span className="h-5 w-5 animate-spin rounded-full border-2 border-emerald-400 border-t-transparent" />
              <p className="text-sm text-zinc-300">Loading injuries, formations, and recent form…</p>
            </div>
          ) : null}

          {!loading ? (
            <>
              <section>
                <h3 className="text-xs font-semibold tracking-wide text-zinc-400 uppercase">Tactical matchup</h3>
                <div className="mt-3 grid grid-cols-1 gap-3 sm:grid-cols-2">
                  <FormationCard team={home} fallbackName={match.home_team} label="Home" />
                  <FormationCard team={away} fallbackName={match.away_team} label="Away" />
                </div>
                {projectionTiles.length > 0 ? (
                  <div className="mt-3 grid grid-cols-1 gap-2 sm:grid-cols-2">
                    {projectionTiles.map((projection) => (
                      <div key={`${projection.stat}-${projection.label}`} className="rounded-xl border border-white/10 bg-black/25 p-3">
                        <p className="text-[11px] tracking-wide text-zinc-500 uppercase">{projection.label ?? projection.stat}</p>
                        <p className="mt-1 text-xl font-semibold text-zinc-50">{formatNumber(projection.predicted_value)}</p>
                        <p className="text-xs text-emerald-300">
                          {formatNumber(projection.confidence_low)} – {formatNumber(projection.confidence_high)}
                        </p>
                      </div>
                    ))}
                  </div>
                ) : null}
              </section>

              <section>
                <h3 className="text-xs font-semibold tracking-wide text-zinc-400 uppercase">Squad availability</h3>
                <div className="mt-3 grid grid-cols-1 gap-3 sm:grid-cols-2">
                  <AvailabilityCard team={home} fallbackName={match.home_team} />
                  <AvailabilityCard team={away} fallbackName={match.away_team} />
                </div>
              </section>

              <section>
                <div className="flex flex-col gap-3 sm:flex-row sm:flex-wrap sm:items-center sm:justify-between">
                  <h3 className="text-xs font-semibold tracking-wide text-zinc-400 uppercase">Team form</h3>
                  <div className="-mx-4 overflow-x-auto px-4 sm:mx-0 sm:overflow-visible sm:px-0">
                    <div className="flex w-max gap-1.5 whitespace-nowrap sm:w-auto sm:flex-wrap sm:whitespace-normal">
                    {(
                      [
                        ["home", match.home_team ?? "Home Team"],
                        ["away", match.away_team ?? "Away Team"],
                      ] as const
                    ).map(([id, label]) => (
                      <button
                        key={id}
                        type="button"
                        onClick={() => setSide(id)}
                        className={`min-h-11 shrink-0 rounded-full px-3 text-xs font-semibold sm:min-h-0 sm:py-1.5 ${
                          side === id ? "bg-white text-zinc-950" : "bg-white/10 text-zinc-300 hover:bg-white/15"
                        }`}
                      >
                        {label}
                      </button>
                    ))}
                    {([5, 10] as const).map((size) => (
                      <button
                        key={size}
                        type="button"
                        onClick={() => setWindowSize(size)}
                        className={`min-h-11 shrink-0 rounded-full px-3 text-xs font-semibold sm:min-h-0 sm:py-1.5 ${
                          windowSize === size ? "bg-emerald-400 text-zinc-950" : "bg-white/10 text-zinc-300 hover:bg-white/15"
                        }`}
                      >
                        Last {size}
                      </button>
                    ))}
                    </div>
                  </div>
                </div>
                <FormTable games={games} />
              </section>
            </>
          ) : null}

          <p className="text-xs leading-5 text-zinc-500">{payload?.disclaimer || DISCLAIMER}</p>
        </div>
      </aside>
    </div>
  );
}

function FormationCard({
  team,
  fallbackName,
  label,
}: {
  team?: SoccerTeamAnalysis;
  fallbackName?: string;
  label: string;
}) {
  return (
    <article className="rounded-2xl border border-white/10 bg-black/20 p-4">
      <p className="text-[11px] tracking-wide text-zinc-500 uppercase">
        {label} · {displayText(team?.team || fallbackName)}
      </p>
      <p className="mt-2 font-mono text-3xl font-semibold tracking-wide text-zinc-50">
        {displayText(team?.formation, "TBD")}
      </p>
      <div className="mt-3 flex flex-wrap gap-1.5">
        {(team?.play_style_tags ?? []).length === 0 ? (
          <span className="rounded-full bg-white/5 px-2 py-0.5 text-[11px] text-zinc-400">Style tags pending</span>
        ) : (
          (team?.play_style_tags ?? []).map((tag) => (
            <span key={tag} className="rounded-full bg-cyan-400/15 px-2 py-0.5 text-[11px] font-semibold text-cyan-200">
              {tag}
            </span>
          ))
        )}
      </div>
    </article>
  );
}

function AvailabilityCard({ team, fallbackName }: { team?: SoccerTeamAnalysis; fallbackName?: string }) {
  const injured = team?.availability?.injured ?? [];
  const suspended = team?.availability?.suspended ?? [];
  const benched = team?.availability?.dropped_to_bench ?? [];
  const empty = injured.length + suspended.length + benched.length === 0;
  return (
    <article className="rounded-2xl border border-white/10 bg-black/20 p-4">
      <p className="text-[11px] tracking-wide text-zinc-500 uppercase">{displayText(team?.team || fallbackName)}</p>
      {empty ? <p className="mt-3 text-sm text-zinc-400">No listed absences or dropped regulars.</p> : null}
      <PillGroup label="Injured" tone="rose" players={injured} />
      <PillGroup label="Suspended" tone="amber" players={suspended} />
      <PillGroup label="Dropped to Bench (Regular Starters)" tone="sky" players={benched} />
    </article>
  );
}

function PillGroup({
  label,
  tone,
  players,
}: {
  label: string;
  tone: "rose" | "amber" | "sky";
  players: { player_name: string; status?: string; reason?: string; shots_l10?: number | null; fouls_l10?: number | null }[];
}) {
  if (players.length === 0) {
    return null;
  }
  const toneClass =
    tone === "rose"
      ? "bg-rose-500/15 text-rose-200 ring-rose-400/30"
      : tone === "amber"
        ? "bg-amber-400/15 text-amber-100 ring-amber-300/30"
        : "bg-sky-400/15 text-sky-100 ring-sky-300/30";
  return (
    <div className="mt-3">
      <p className="text-[11px] font-semibold tracking-wide text-zinc-400 uppercase">{label}</p>
      <div className="mt-1.5 flex flex-wrap gap-1.5">
        {players.map((player) => (
          <span key={`${label}-${player.player_name}`} className={`rounded-full px-2.5 py-1 text-xs ring-1 ${toneClass}`}>
            <span className="font-semibold">{player.player_name}</span>
            {player.status ? <span className="ml-1 opacity-80">{player.status}</span> : null}
            {player.reason ? <span className="ml-1 opacity-70">· {player.reason}</span> : null}
            {player.shots_l10 != null || player.fouls_l10 != null ? (
              <span className="ml-1 opacity-70">
                · {formatNumber(player.shots_l10)} sh / {formatNumber(player.fouls_l10)} fl L10
              </span>
            ) : null}
          </span>
        ))}
      </div>
    </div>
  );
}

function FormTable({ games }: { games: SoccerRecentGame[] }) {
  if (games.length === 0) {
    return <p className="mt-3 text-sm text-zinc-400">No completed matches in this window yet.</p>;
  }
  return (
    <div className="mt-3 overflow-x-auto overscroll-x-contain rounded-2xl border border-white/10">
      <table className="min-w-[640px] text-left text-sm">
        <thead className="bg-white/5 text-[11px] tracking-wide text-zinc-500 uppercase">
          <tr>
            <th className="px-3 py-2 font-medium">Date</th>
            <th className="px-3 py-2 font-medium">Opponent</th>
            <th className="px-3 py-2 font-medium">Score</th>
            <th className="px-3 py-2 font-medium">Shots</th>
            <th className="px-3 py-2 font-medium">SOT</th>
            <th className="px-3 py-2 font-medium">Fouls</th>
            <th className="px-3 py-2 font-medium">Poss%</th>
            <th className="px-3 py-2 font-medium">Notes</th>
          </tr>
        </thead>
        <tbody>
          {games.map((game) => (
            <tr
              key={`${game.date}-${game.opponent}-${game.score}`}
              className={`border-t border-white/5 ${game.below_shot_avg ? "bg-rose-500/10" : ""}`}
            >
              <td className="px-3 py-2 whitespace-nowrap text-zinc-300">{game.date}</td>
              <td className="px-3 py-2 text-zinc-100">
                {game.is_home ? "vs" : "@"} {game.opponent}
              </td>
              <td className="px-3 py-2 font-medium text-zinc-100">{game.score}</td>
              <td className="px-3 py-2 font-medium text-zinc-100">{formatNumber(game.shots, 0)}</td>
              <td className="px-3 py-2 text-zinc-200">{formatNumber(game.shots_on_target, 0)}</td>
              <td className="px-3 py-2 text-zinc-200">{formatNumber(game.fouls, 0)}</td>
              <td className="px-3 py-2 text-zinc-200">
                <Possession value={game.possession} />
              </td>
              <td className="px-3 py-2">
                <div className="flex flex-wrap gap-1">
                  {game.red_cards > 0 ? (
                    <span className="rounded-full bg-rose-500/20 px-2 py-0.5 text-[11px] font-semibold text-rose-100">
                      🟥 Red Card
                    </span>
                  ) : null}
                  {game.missing_regulars.length > 0 && game.below_shot_avg ? (
                    <span className="rounded-full bg-amber-400/20 px-2 py-0.5 text-[11px] font-semibold text-amber-100">
                      ⚠️ Key Starter Out
                    </span>
                  ) : null}
                </div>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
