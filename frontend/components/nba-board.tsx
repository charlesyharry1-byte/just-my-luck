"use client";

import { useEffect, useMemo, useRef, useState } from "react";

import { GameLogChart } from "@/components/game-log-chart";
import { TrackStatButton } from "@/components/track-stat-button";
import { fetchPlayerDetail, fetchPlayers, type NbaQuery } from "@/lib/api";
import { NBA_WATCH_STATS } from "@/lib/watchlist";
import {
  LOOKBACKS,
  STATS,
  type LookbackId,
  type NbaDetail,
  type NbaInjury,
  type NbaPlayer,
  type StatMarket,
  type VenueFilter,
} from "@/lib/types";

function formatNumber(value: number | null | undefined, digits = 1): string {
  if (value === null || value === undefined || Number.isNaN(value)) {
    return "—";
  }
  return value.toFixed(digits);
}

function nearestHalf(value: number): number {
  return Math.round(value * 2) / 2;
}

function hitTone(percent: number | null): string {
  if (percent === null) {
    return "bg-zinc-800 text-zinc-300";
  }
  if (percent >= 60) {
    return "bg-emerald-500/15 text-emerald-300 ring-1 ring-emerald-500/40";
  }
  if (percent >= 45) {
    return "bg-amber-500/15 text-amber-200 ring-1 ring-amber-500/40";
  }
  return "bg-rose-500/15 text-rose-300 ring-1 ring-rose-500/40";
}

export function NbaBoard({ dataVersion = 0 }: { dataVersion?: number }) {
  const [players, setPlayers] = useState<NbaPlayer[]>([]);
  const [injuries, setInjuries] = useState<NbaInjury[]>([]);
  const [playerId, setPlayerId] = useState<string>("");
  const [stat, setStat] = useState<StatMarket>("PTS");
  const [lookback, setLookback] = useState<LookbackId>("L10");
  const [venue, setVenue] = useState<VenueFilter>("all");
  const [excludeBlowouts, setExcludeBlowouts] = useState(false);
  const [withoutPlayer, setWithoutPlayer] = useState("");
  const [line, setLine] = useState<number | null>(null);
  const [detail, setDetail] = useState<NbaDetail | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const manualLine = useRef(false);

  useEffect(() => {
    const controller = new AbortController();
    fetchPlayers(controller.signal)
      .then((body) => {
        setPlayers(body.players);
        setInjuries(body.injuries ?? []);
        setPlayerId((current) => current || body.players[0]?.player_id || "");
      })
      .catch((reason: unknown) => {
        if (controller.signal.aborted) {
          return;
        }
        setError(reason instanceof Error ? reason.message : "Could not load players");
        setLoading(false);
      });
    return () => controller.abort();
  }, [dataVersion]);

  const selected = players.find((player) => player.player_id === playerId) ?? null;
  const teammates = useMemo(
    () =>
      injuries
        .filter((injury) => selected && injury.team === selected.team && injury.player !== selected.player)
        .sort((left, right) => left.player.localeCompare(right.player)),
    [injuries, selected],
  );

  const lastN = LOOKBACKS.find((window) => window.id === lookback)?.lastN ?? null;

  useEffect(() => {
    if (!playerId) {
      return;
    }
    const controller = new AbortController();
    const query: NbaQuery = {
      stat,
      line,
      lastN,
      venue,
      excludeBlowouts,
      withoutPlayer,
    };
    setLoading(true);
    fetchPlayerDetail(playerId, query, controller.signal)
      .then((body) => {
        setDetail(body);
        setError(null);
        if (!manualLine.current) {
          const next = nearestHalf(body.projection.predicted_value);
          setLine((current) => (current === next ? current : next));
        }
      })
      .catch((reason: unknown) => {
        if (controller.signal.aborted) {
          return;
        }
        setError(reason instanceof Error ? reason.message : "Could not load player props");
      })
      .finally(() => {
        if (!controller.signal.aborted) {
          setLoading(false);
        }
      });
    return () => controller.abort();
  }, [playerId, stat, line, lastN, venue, excludeBlowouts, withoutPlayer]);

  function changePlayer(nextId: string) {
    manualLine.current = false;
    setLine(null);
    setWithoutPlayer("");
    setPlayerId(nextId);
  }

  function changeStat(next: StatMarket) {
    manualLine.current = false;
    setLine(null);
    setStat(next);
  }

  function nudgeLine(delta: number) {
    manualLine.current = true;
    setLine((current) => {
      const base = current ?? detail?.projection.predicted_value ?? 0;
      return Math.max(0, Math.round((base + delta) * 2) / 2);
    });
  }

  function editLine(raw: string) {
    manualLine.current = true;
    if (raw.trim() === "") {
      setLine(null);
      return;
    }
    const parsed = Number(raw);
    if (Number.isFinite(parsed)) {
      setLine(parsed);
    }
  }

  const hitLabel =
    detail && detail.hits !== null && detail.hit_rate_percent !== null
      ? `${detail.hits}/${detail.games} • ${Math.round(detail.hit_rate_percent)}%`
      : "—";

  const averages = [
    { label: "L5", value: detail?.rolling_averages.L5 },
    { label: "L10", value: detail?.rolling_averages.L10 },
    { label: "Season", value: detail?.rolling_averages.season },
  ];

  return (
    <div className="space-y-5">
      <section className="rounded-2xl border border-white/10 bg-white/[0.03] p-4">
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:flex xl:items-end xl:justify-between">
          <label className="flex min-w-0 flex-col gap-1.5 text-xs font-medium tracking-wide text-zinc-400 uppercase sm:col-span-2 xl:min-w-56 xl:flex-1">
            Player
            <select
              value={playerId}
              onChange={(event) => changePlayer(event.target.value)}
              className="min-h-11 rounded-xl border border-white/10 bg-[#0c1219] px-3 py-2.5 text-base font-medium tracking-normal text-zinc-100 normal-case sm:min-h-0 sm:text-sm"
            >
              {players.map((player) => (
                <option key={player.player_id} value={player.player_id}>
                  {player.player} · {player.team}
                  {player.opponent ? ` vs ${player.opponent}` : ""}
                </option>
              ))}
            </select>
          </label>

          <div className="flex min-w-0 flex-col gap-1.5 sm:col-span-2">
            <span className="text-xs font-medium tracking-wide text-zinc-400 uppercase">Stat market</span>
            <div className="-mx-4 overflow-x-auto px-4 sm:mx-0 sm:overflow-visible sm:px-0">
              <div className="flex w-max min-w-full gap-1.5 whitespace-nowrap sm:w-auto sm:flex-wrap sm:whitespace-normal">
                {STATS.map((market) => (
                  <button
                    key={market}
                    type="button"
                    onClick={() => changeStat(market)}
                    className={`min-h-11 shrink-0 rounded-full px-3 text-xs font-semibold sm:min-h-0 sm:py-1.5 ${
                      stat === market ? "bg-emerald-400 text-zinc-950" : "bg-white/5 text-zinc-300 hover:bg-white/10"
                    }`}
                  >
                    {market}
                  </button>
                ))}
              </div>
            </div>
          </div>
        </div>

        <div className="mt-4 grid grid-cols-1 gap-3 min-[400px]:grid-cols-2 lg:flex lg:flex-row lg:flex-wrap lg:items-end lg:gap-4">
          <div className="flex flex-col gap-1.5 min-[400px]:col-span-2">
            <span className="text-xs font-medium tracking-wide text-zinc-400 uppercase">Target line</span>
            <div className="flex items-center gap-1.5">
              <button
                type="button"
                onClick={() => nudgeLine(-0.5)}
                className="h-11 w-11 rounded-xl border border-white/10 bg-white/5 text-lg text-zinc-100 hover:bg-white/10 sm:h-10 sm:w-10"
                aria-label="Decrease target line"
              >
                −
              </button>
              <input
                type="number"
                step="0.5"
                min="0"
                value={line ?? ""}
                onChange={(event) => editLine(event.target.value)}
                className="h-11 w-24 rounded-xl border border-white/10 bg-[#0c1219] px-3 text-center text-base font-semibold text-zinc-100 sm:h-10 sm:text-sm"
                aria-label="Target line"
              />
              <button
                type="button"
                onClick={() => nudgeLine(0.5)}
                className="h-11 w-11 rounded-xl border border-white/10 bg-white/5 text-lg text-zinc-100 hover:bg-white/10 sm:h-10 sm:w-10"
                aria-label="Increase target line"
              >
                +
              </button>
            </div>
          </div>

          <div className="flex min-w-0 flex-col gap-1.5 min-[400px]:col-span-2">
            <span className="text-xs font-medium tracking-wide text-zinc-400 uppercase">Lookback</span>
            <div className="-mx-4 overflow-x-auto px-4 lg:mx-0 lg:overflow-visible lg:px-0">
              <div className="flex w-max gap-1.5 whitespace-nowrap lg:w-auto">
                {LOOKBACKS.map((window) => (
                  <button
                    key={window.id}
                    type="button"
                    onClick={() => setLookback(window.id)}
                    className={`min-h-11 shrink-0 rounded-xl px-3 text-xs font-semibold sm:min-h-0 sm:py-2 ${
                      lookback === window.id
                        ? "bg-white text-zinc-950"
                        : "bg-white/5 text-zinc-300 hover:bg-white/10"
                    }`}
                  >
                    {window.label}
                  </button>
                ))}
              </div>
            </div>
          </div>

          <div className="flex flex-col gap-1.5 min-[400px]:col-span-2">
            <span className="text-xs font-medium tracking-wide text-zinc-400 uppercase">Location</span>
            <div className="grid grid-cols-3 gap-1.5 lg:flex">
              {(
                [
                  ["all", "All"],
                  ["home", "Home"],
                  ["away", "Away"],
                ] as const
              ).map(([id, label]) => (
                <button
                  key={id}
                  type="button"
                  onClick={() => setVenue(id)}
                  className={`min-h-11 rounded-xl px-3 text-xs font-semibold sm:min-h-0 sm:py-2 ${
                    venue === id ? "bg-sky-400 text-zinc-950" : "bg-white/5 text-zinc-300 hover:bg-white/10"
                  }`}
                >
                  {label}
                </button>
              ))}
            </div>
          </div>

          <button
            type="button"
            onClick={() => setExcludeBlowouts((current) => !current)}
            className={`min-h-11 rounded-xl px-3 text-xs font-semibold sm:min-h-0 sm:py-2 ${
              excludeBlowouts ? "bg-amber-300 text-zinc-950" : "bg-white/5 text-zinc-300 hover:bg-white/10"
            }`}
            aria-pressed={excludeBlowouts}
          >
            Exclude blowouts
          </button>

          <label className="flex min-w-0 flex-col gap-1.5 text-xs font-medium tracking-wide text-zinc-400 uppercase min-[400px]:col-span-1 lg:min-w-48">
            Without teammate
            <select
              value={withoutPlayer}
              onChange={(event) => setWithoutPlayer(event.target.value)}
              className="min-h-11 rounded-xl border border-white/10 bg-[#0c1219] px-3 py-2 text-base font-medium tracking-normal text-zinc-100 normal-case sm:min-h-0 sm:text-sm"
            >
              <option value="">Any lineup</option>
              {teammates.map((teammate) => (
                <option key={`${teammate.team}-${teammate.player}`} value={teammate.player}>
                  {teammate.player} ({teammate.status})
                </option>
              ))}
            </select>
          </label>
        </div>
      </section>

      {error ? (
        <p className="rounded-xl border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-sm text-rose-200">{error}</p>
      ) : null}

      <section className="grid gap-4 lg:grid-cols-[minmax(0,1fr)_320px]">
        <article className="rounded-2xl border border-white/10 bg-[#0c1219] p-5">
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div>
              <p className="text-xs font-medium tracking-wide text-zinc-500 uppercase">Game log · {stat}</p>
              <h2 className="mt-1 text-xl font-semibold text-zinc-50">
                {detail?.player ?? selected?.player ?? "Player"}
                <span className="ml-2 text-sm font-medium text-zinc-400">
                  {detail?.team ?? selected?.team}
                  {detail?.context.opponent ? ` vs ${detail.context.opponent}` : ""}
                  {detail?.context.is_home ? " · Home" : detail ? " · Away" : ""}
                </span>
              </h2>
            </div>
            <span className={`rounded-full px-3 py-1 text-sm font-semibold ${hitTone(detail?.hit_rate_percent ?? null)}`}>
              {hitLabel}
            </span>
          </div>
          <div className={`mt-4 ${loading ? "opacity-60" : ""}`}>
            <GameLogChart logs={detail?.game_logs ?? []} line={line} stat={stat} />
          </div>
          <p className="mt-2 text-xs text-zinc-500">
            Green bars cleared the target line. Red bars finished below it. The dashed line is the current target.
          </p>
        </article>

        <aside className="space-y-4">
          <article className="rounded-2xl border border-emerald-400/30 bg-emerald-400/10 p-5">
            <div className="flex items-start justify-between gap-3">
              <p className="text-xs font-medium tracking-wide text-emerald-200/80 uppercase">ML projection</p>
              <TrackStatButton
                sport="nba"
                matchId={detail?.player_id ?? selected?.player_id ?? ""}
                title={detail?.player ?? selected?.player ?? "Player"}
                options={NBA_WATCH_STATS.map((market) => ({
                  statKey: market.statKey,
                  statLabel: market.statLabel,
                  defaultLine: market.statKey === stat ? Number(detail?.projection.predicted_value ?? line) : Number(line),
                }))}
              />
            </div>
            <p className="mt-2 text-4xl font-semibold tracking-tight text-white">
              {formatNumber(detail?.projection.predicted_value)}
              <span className="ml-2 text-base font-medium text-emerald-100/80">{stat}</span>
            </p>
            <dl className="mt-4 space-y-2 text-sm">
              <div className="flex justify-between gap-3 text-emerald-50/90">
                <dt>Confidence range</dt>
                <dd className="font-medium">
                  {formatNumber(detail?.projection.confidence_low)} – {formatNumber(detail?.projection.confidence_high)}
                </dd>
              </div>
              <div className="flex justify-between gap-3 text-emerald-50/90">
                <dt>Projected minutes</dt>
                <dd className="font-medium">{formatNumber(detail?.context.projected_minutes)}</dd>
              </div>
            </dl>
          </article>

          <article className="rounded-2xl border border-white/10 bg-white/[0.03] p-5">
            <p className="text-xs font-medium tracking-wide text-zinc-500 uppercase">Rolling averages</p>
            <div className="mt-3 grid grid-cols-3 gap-2">
              {averages.map((item) => (
                <div key={item.label} className="rounded-xl bg-black/30 px-2 py-3 text-center">
                  <p className="text-[11px] tracking-wide text-zinc-500 uppercase">{item.label}</p>
                  <p className="mt-1 text-lg font-semibold text-zinc-50">{formatNumber(item.value)}</p>
                </div>
              ))}
            </div>
            <p className="mt-3 text-xs text-zinc-500">
              Averages use the filtered sample currently on the chart
              {detail ? ` · ${detail.games} games` : ""}.
            </p>
          </article>
        </aside>
      </section>
    </div>
  );
}
