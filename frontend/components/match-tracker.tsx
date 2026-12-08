"use client";

import { useEffect, useMemo, useState } from "react";
import {
  Area,
  AreaChart,
  CartesianGrid,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import { fetchNbaTracker, fetchSoccerTracker, fetchSoccerTrackerSlate } from "@/lib/api";
import { removeWatchItem, updateWatchTarget, useWatchlist, type WatchItem } from "@/lib/watchlist";
import {
  SOCCER_COMPETITIONS,
  TRACKER_MARKETS,
  type NbaTrackerGame,
  type NbaTrackerPlayer,
  type NbaTrackerResponse,
  type SoccerCompetitionId,
  type SoccerTrackerDetail,
  type SoccerTrackerEvent,
  type SoccerTrackerMatch,
  type TrackerMarketId,
  type TrackerStatus,
} from "@/lib/types";

const EVENT_LABELS: Record<SoccerTrackerEvent["event_type"], string> = {
  shot: "Shot",
  shot_on_target: "Shot on target",
  goal: "Goal",
  foul: "Foul",
  card_foul: "Card foul",
  corner: "Corner",
};

function statusFor(current: number, line: number, projected: number): TrackerStatus {
  if (current >= line) {
    return "cleared";
  }
  if (projected >= line) {
    return "on_pace";
  }
  return "behind";
}

function statusClass(status: TrackerStatus): string {
  if (status === "cleared") {
    return "bg-emerald-400 text-zinc-950";
  }
  if (status === "on_pace") {
    return "bg-cyan-400/15 text-cyan-200 ring-1 ring-cyan-300/40";
  }
  return "bg-rose-500/15 text-rose-200 ring-1 ring-rose-400/40";
}

function statusLabel(status: TrackerStatus): string {
  if (status === "cleared") {
    return "Cleared";
  }
  if (status === "on_pace") {
    return "On pace";
  }
  return "Behind";
}

function barClass(status: TrackerStatus): string {
  if (status === "cleared") {
    return "bg-emerald-400";
  }
  if (status === "on_pace") {
    return "bg-cyan-300";
  }
  return "bg-rose-400";
}

function matchesFilter(match: SoccerTrackerMatch, competition: SoccerCompetitionId): boolean {
  if (competition === "all") {
    return true;
  }
  if (competition === "cups") {
    return match.competition_group === "cup";
  }
  return match.competition === competition;
}

function NbaPropRow({
  player,
  marketId,
  line,
  onLine,
}: {
  player: NbaTrackerPlayer;
  marketId: TrackerMarketId;
  line: number;
  onLine: (value: number) => void;
}) {
  const market = player.markets.find((item) => item.stat === marketId) ?? player.markets[0];
  if (!market) {
    return null;
  }
  const status = statusFor(market.current, line, market.projected_final);
  const width = Math.max(0, Math.min(100, (market.current / Math.max(line, 0.5)) * 100));
  return (
    <article className="grid gap-3 rounded-2xl border border-white/10 bg-[#0c1219] p-4 md:grid-cols-[minmax(0,1.3fr)_6.5rem_4.5rem_minmax(9rem,1fr)_auto] md:items-center">
      <div>
        <p className="font-semibold text-zinc-50">{player.player}</p>
        <p className="text-xs text-zinc-500">
          {player.team} · {player.minutes.toFixed(1)} min played
          {player.projected_minutes > 0 ? ` · ${player.projected_minutes.toFixed(1)} projected` : ""}
        </p>
      </div>
      <label className="text-[11px] font-medium tracking-wide text-zinc-500 uppercase">
        Line
        <input
          type="number"
          min={0}
          step={0.5}
          value={Number.isFinite(line) ? line : 0}
          onChange={(event) => {
            const next = Number(event.target.value);
            if (Number.isFinite(next) && next >= 0) {
              onLine(next);
            }
          }}
          className="mt-1 min-h-11 w-full rounded-lg border border-white/10 bg-black/30 px-2 py-1.5 text-base font-semibold tracking-normal text-zinc-50 normal-case sm:min-h-0 sm:text-sm"
          aria-label={`${player.player} ${marketId} line`}
        />
      </label>
      <div>
        <p className="text-[11px] font-medium tracking-wide text-zinc-500 uppercase">Live</p>
        <p className="text-2xl font-semibold text-zinc-50">{market.current.toFixed(marketId === "3PM" ? 0 : 1)}</p>
      </div>
      <div>
        <div className="h-2.5 overflow-hidden rounded-full bg-white/10">
          <div className={`h-full rounded-full transition-all duration-700 ${barClass(status)}`} style={{ width: `${width}%` }} />
        </div>
        <p className="mt-1 text-[11px] text-zinc-500">
          {market.current.toFixed(1)} / {line.toFixed(1)}
        </p>
      </div>
      <span className={`justify-self-start rounded-full px-2.5 py-1 text-[11px] font-bold tracking-wide uppercase ${statusClass(status)}`}>
        {statusLabel(status)} · pace {market.projected_final.toFixed(1)}
      </span>
    </article>
  );
}

function NbaTracker({
  payload,
  error,
  loading,
}: {
  payload: NbaTrackerResponse | null;
  error: string | null;
  loading: boolean;
}) {
  const [gameId, setGameId] = useState("");
  const [marketId, setMarketId] = useState<TrackerMarketId>("PTS");
  const [lines, setLines] = useState<Record<string, number>>({});
  const games = payload?.games ?? [];
  const selected = games.find((game) => game.game_id === gameId) ?? games[0] ?? null;

  useEffect(() => {
    if (!gameId && games[0]) {
      setGameId(games[0].game_id);
    }
  }, [gameId, games]);

  if (loading && !payload) {
    return <p className="text-sm text-zinc-400">Loading the NBA prop tracker…</p>;
  }
  if (error && !payload) {
    return <p className="rounded-xl border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-sm text-rose-200">{error}</p>;
  }
  if (!selected) {
    return <p className="text-sm text-zinc-400">No live or completed NBA games on today&apos;s scoreboard.</p>;
  }

  return (
    <div className="space-y-4">
      <div className="-mx-4 flex gap-2 overflow-x-auto whitespace-nowrap px-4 pb-1 sm:mx-0 sm:px-0" aria-label="NBA games">
        {games.map((game) => (
          <GameChip key={game.game_id} game={game} active={game.game_id === selected.game_id} onSelect={() => setGameId(game.game_id)} />
        ))}
      </div>
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-lg font-semibold text-zinc-50">
            {selected.away_team} {selected.away_score} @ {selected.home_team} {selected.home_score}
          </h2>
          <p className="text-sm text-zinc-400">{selected.status_text}</p>
        </div>
        <div className="flex max-w-full gap-1 overflow-x-auto whitespace-nowrap rounded-full bg-white/5 p-1 sm:flex-wrap sm:overflow-visible sm:whitespace-normal" role="tablist" aria-label="Prop market">
          {TRACKER_MARKETS.map((stat) => (
            <button
              key={stat}
              type="button"
              onClick={() => setMarketId(stat)}
              className={`min-h-11 shrink-0 rounded-full px-3 text-xs font-semibold sm:min-h-0 sm:py-1.5 ${
                marketId === stat ? "bg-white text-zinc-950" : "text-zinc-300 hover:bg-white/10"
              }`}
              aria-pressed={marketId === stat}
            >
              {stat}
            </button>
          ))}
        </div>
      </div>
      {selected.error ? <p className="text-sm text-amber-200">{selected.error}</p> : null}
      {selected.players.length === 0 ? (
        <p className="text-sm text-zinc-400">No tracked rotation players are available for this game yet.</p>
      ) : (
        <div className="space-y-2">
          {selected.players.map((player) => {
            const market = player.markets.find((item) => item.stat === marketId);
            const key = `${player.player_id}:${marketId}`;
            const line = lines[key] ?? market?.line ?? 0;
            return (
              <NbaPropRow
                key={player.player_id}
                player={player}
                marketId={marketId}
                line={line}
                onLine={(value) => setLines((current) => ({ ...current, [key]: value }))}
              />
            );
          })}
        </div>
      )}
    </div>
  );
}

function GameChip({ game, active, onSelect }: { game: NbaTrackerGame; active: boolean; onSelect: () => void }) {
  const live = game.status === "Live";
  return (
    <button
      type="button"
      onClick={onSelect}
      className={`min-h-11 min-w-40 shrink-0 rounded-2xl border px-3 py-2 text-left whitespace-normal ${
        active ? "border-emerald-300/60 bg-emerald-400/10" : "border-white/10 bg-[#0c1219] hover:bg-white/5"
      }`}
      aria-pressed={active}
    >
      <p className="flex items-center justify-between gap-3 text-[11px] font-semibold tracking-wide text-zinc-400 uppercase">
        <span>{game.status_text}</span>
        {live ? <span className="text-rose-300">Live</span> : null}
      </p>
      <p className="mt-1 text-sm font-semibold text-zinc-50">
        {game.away_team} {game.away_score}
      </p>
      <p className="text-sm font-semibold text-zinc-50">
        {game.home_team} {game.home_score}
      </p>
    </button>
  );
}

function starPoints(cx: number, cy: number, outer: number, inner: number): string {
  const points: string[] = [];
  for (let index = 0; index < 10; index += 1) {
    const radius = index % 2 === 0 ? outer : inner;
    const angle = (Math.PI / 5) * index - Math.PI / 2;
    points.push(`${(cx + Math.cos(angle) * radius).toFixed(2)},${(cy + Math.sin(angle) * radius).toFixed(2)}`);
  }
  return points.join(" ");
}

function markerY(event: SoccerTrackerEvent, events: SoccerTrackerEvent[]): number {
  const base = event.team === "home" ? 78 : 156;
  const nearby = events.filter((item) => item.team === event.team && Math.abs(item.chart_minute - event.chart_minute) < 0.8);
  const index = Math.max(0, nearby.findIndex((item) => item.id === event.id));
  const direction = event.team === "home" ? -1 : 1;
  return base + direction * (index % 3) * 14;
}

function EventVisualizer({
  detail,
  activeId,
  onActive,
}: {
  detail: SoccerTrackerDetail;
  activeId: string | null;
  onActive: (id: string | null) => void;
}) {
  const width = 760;
  const height = 248;
  const padLeft = 58;
  const padRight = 18;
  const axisMax = Math.max(90, ...detail.events.map((event) => event.chart_minute), ...detail.series.map((point) => point.minute));
  const xAt = (minute: number) => padLeft + (minute / axisMax) * (width - padLeft - padRight);
  const [pinnedId, setPinnedId] = useState<string | null>(null);
  const [showCorners, setShowCorners] = useState(true);
  const visibleEvents = showCorners ? detail.events : detail.events.filter((event) => event.event_type !== "corner");
  const shownId = pinnedId ?? activeId;
  const active = visibleEvents.find((event) => event.id === shownId) ?? null;
  useEffect(() => {
    setPinnedId(null);
  }, [detail.match_id]);
  const ticks = [0, 15, 30, 45, 60, 75, 90];

  return (
    <div className="relative rounded-2xl border border-white/10 bg-[#0c1219] p-3">
      <div className="mb-2 flex flex-wrap gap-x-3 gap-y-2 px-2 text-[11px] text-zinc-400">
        <span className="font-semibold text-zinc-200">
          {detail.home_team} top · {detail.away_team} bottom
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="h-2.5 w-2.5 rounded-full bg-emerald-400" /> Home shots
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="h-2.5 w-2.5 rounded-full bg-cyan-300" /> Away shots
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="inline-block h-0 w-0 border-x-[5px] border-b-[8px] border-x-transparent border-b-amber-300" /> Fouls
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="inline-block h-0 w-0 border-x-[5px] border-b-[8px] border-x-transparent border-b-rose-400" /> Card fouls
        </span>
        <button
          type="button"
          onClick={() => setShowCorners((current) => !current)}
          className={`inline-flex items-center gap-1.5 rounded-full px-2 py-0.5 ${showCorners ? "bg-cyan-400/15 text-cyan-100" : "text-zinc-500"}`}
          aria-pressed={showCorners}
        >
          <span className="h-2.5 w-2.5 rotate-45 bg-cyan-300" />
          <span className="h-2.5 w-2.5 rotate-45 bg-purple-400" />
          Corners
        </button>
      </div>
      <div className="overflow-x-auto overscroll-x-contain">
      <svg viewBox={`0 0 ${width} ${height}`} className="h-auto min-w-[520px] w-full" role="img" aria-label="Match event timeline from 0 to 90 plus">
        <text x={8} y={82} fill="#a1a1aa" fontSize="11">
          Home
        </text>
        <text x={8} y={160} fill="#a1a1aa" fontSize="11">
          Away
        </text>
        <line x1={padLeft} y1={78} x2={width - padRight} y2={78} stroke="rgba(255,255,255,0.08)" />
        <line x1={padLeft} y1={156} x2={width - padRight} y2={156} stroke="rgba(255,255,255,0.08)" />
        <line x1={xAt(45)} y1={36} x2={xAt(45)} y2={196} stroke="rgba(255,255,255,0.45)" strokeDasharray="4 4" />
        <text x={xAt(45) + 6} y={32} fill="#e4e4e7" fontSize="11">
          45&apos; HT
        </text>
        {ticks.map((tick) => (
          <g key={tick}>
            <line x1={xAt(tick)} y1={198} x2={xAt(tick)} y2={204} stroke="#a1a1aa" />
            <text x={xAt(tick)} y={220} fill="#a1a1aa" fontSize="11" textAnchor="middle">
              {tick === 90 ? "90+'" : `${tick}'`}
            </text>
          </g>
        ))}
        {visibleEvents.map((event) => (
          <EventMarker
            key={event.id}
            event={event}
            x={xAt(event.chart_minute)}
            y={markerY(event, visibleEvents)}
            active={event.id === shownId}
            pinned={event.id === pinnedId}
            onActive={onActive}
            onPin={(id) => setPinnedId((current) => (current === id ? null : id))}
          />
        ))}
      </svg>
      </div>
      {active ? <EventTooltip event={active} /> : null}
      {detail.events.length === 0 ? (
        <p className="px-2 pb-2 text-sm text-zinc-400">
          {detail.state === "pre_match"
            ? "Pre-match. Markers will land on the timeline after kickoff."
            : "No shot, foul, or corner events have been posted for this match yet."}
        </p>
      ) : null}
    </div>
  );
}

function EventMarker({
  event,
  x,
  y,
  active,
  pinned,
  onActive,
  onPin,
}: {
  event: SoccerTrackerEvent;
  x: number;
  y: number;
  active: boolean;
  pinned: boolean;
  onActive: (id: string | null) => void;
  onPin: (id: string) => void;
}) {
  const shot = event.event_type === "shot" || event.event_type === "shot_on_target" || event.event_type === "goal";
  const corner = event.event_type === "corner";
  const home = event.team === "home";
  const shotColor = home ? "#34d399" : "#67e8f9";
  const cornerColor = home ? "#22d3ee" : "#c084fc";
  const foulColor = event.event_type === "card_foul" ? "#fb7185" : "#fbbf24";
  return (
    <g
      tabIndex={0}
      role="button"
      aria-label={`${event.minute_label} ${event.player_name} ${EVENT_LABELS[event.event_type]}`}
      onMouseEnter={() => onActive(event.id)}
      onMouseLeave={() => {
        if (!pinned) {
          onActive(null);
        }
      }}
      onFocus={() => onActive(event.id)}
      onBlur={() => {
        if (!pinned) {
          onActive(null);
        }
      }}
      onClick={() => onPin(event.id)}
      className="cursor-pointer touch-manipulation outline-none"
    >
      <circle cx={x} cy={y} r={16} fill="transparent" />
      {shot && event.event_type === "goal" ? (
        <polygon points={starPoints(x, y, 8, 3.4)} fill={shotColor} stroke={active ? "#ffffff" : "transparent"} strokeWidth={1.2} />
      ) : null}
      {shot && event.event_type !== "goal" ? (
        <>
          {event.event_type === "shot_on_target" ? (
            <circle cx={x} cy={y} r={9} fill="none" stroke={shotColor} strokeWidth={1.4} />
          ) : null}
          <circle cx={x} cy={y} r={5.5} fill={shotColor} stroke={active ? "#ffffff" : "transparent"} strokeWidth={1.4} />
        </>
      ) : null}
      {corner ? (
        <rect
          x={x - 5}
          y={y - 5}
          width={10}
          height={10}
          transform={`rotate(45 ${x} ${y})`}
          fill={cornerColor}
          stroke={active ? "#ffffff" : "transparent"}
          strokeWidth={1.2}
        />
      ) : null}
      {!shot && !corner ? (
        <polygon
          points={home ? `${x},${y - 7} ${x - 6.5},${y + 6} ${x + 6.5},${y + 6}` : `${x},${y + 7} ${x - 6.5},${y - 6} ${x + 6.5},${y - 6}`}
          fill={foulColor}
          stroke={active ? "#ffffff" : "transparent"}
          strokeWidth={1.2}
        />
      ) : null}
    </g>
  );
}

function EventTooltip({ event }: { event: SoccerTrackerEvent }) {
  return (
    <div className="mx-2 mb-2 rounded-xl border border-white/10 bg-[#101820] px-3 py-2 text-xs shadow-xl">
      <p className="font-semibold text-zinc-50">
        {event.minute_label} · {EVENT_LABELS[event.event_type]}
      </p>
      <p className="mt-1 text-zinc-200">
        {event.player_name}
        <span className="text-zinc-500"> · {event.team === "home" ? "Home" : "Away"}</span>
      </p>
      <p className="mt-1 text-zinc-400">{event.description}</p>
      <p className="mt-1 text-zinc-300">
        Shots {event.running.combined_shots} ({event.running.home_shots}-{event.running.away_shots}) · Fouls{" "}
        {event.running.combined_fouls} ({event.running.home_fouls}-{event.running.away_fouls}) · Corners{" "}
        {event.running.combined_corners} ({event.running.home_corners}-{event.running.away_corners})
      </p>
    </div>
  );
}

function SeriesTooltip({
  active,
  payload,
  label,
}: {
  active?: boolean;
  payload?: Array<{ payload: { minute: number; shots: number; fouls: number; corners: number } }>;
  label?: number;
}) {
  if (!active || !payload?.length) {
    return null;
  }
  const row = payload[0].payload;
  return (
    <div className="rounded-xl border border-white/10 bg-[#101820] px-3 py-2 text-xs shadow-xl">
      <p className="font-semibold text-zinc-50">{label ?? row.minute}&apos;</p>
      <p className="mt-1 text-emerald-300">Shots {row.shots}</p>
      <p className="text-amber-200">Fouls {row.fouls}</p>
      <p className="text-cyan-200">Corners {row.corners}</p>
    </div>
  );
}

function ProgressCard({ label, current, projected }: { label: string; current: number; projected: number | null }) {
  const width = projected && projected > 0 ? Math.max(0, Math.min(100, (current / projected) * 100)) : 0;
  return (
    <article className="rounded-2xl border border-white/10 bg-[#0c1219] p-4">
      <p className="text-[11px] font-medium tracking-wide text-zinc-400 uppercase">{label}</p>
      <p className="mt-1 text-2xl font-semibold text-zinc-50">
        {current}
        <span className="ml-2 text-sm font-medium text-zinc-400">/ {projected === null ? "—" : projected.toFixed(1)} proj</span>
      </p>
      <div className="mt-3 h-2 overflow-hidden rounded-full bg-white/10">
        <div className="h-full rounded-full bg-emerald-400 transition-all duration-700" style={{ width: `${width}%` }} />
      </div>
    </article>
  );
}

function SoccerTracker({
  matches,
  detail,
  error,
  loading,
  onSelect,
}: {
  matches: SoccerTrackerMatch[];
  detail: SoccerTrackerDetail | null;
  error: string | null;
  loading: boolean;
  onSelect: (matchId: string) => void;
}) {
  const [competition, setCompetition] = useState<SoccerCompetitionId>("all");
  const [activeId, setActiveId] = useState<string | null>(null);
  const visible = matches.filter((match) => matchesFilter(match, competition));
  const axisMax = detail
    ? Math.max(90, ...detail.series.map((point) => point.minute), ...detail.events.map((event) => Math.ceil(event.chart_minute)))
    : 90;
  const projectedShots = detail?.projections?.combined_shots.predicted_value ?? null;
  const projectedFouls = detail?.projections?.combined_fouls.predicted_value ?? null;

  useEffect(() => {
    setActiveId(null);
  }, [detail?.match_id]);

  if (loading && matches.length === 0) {
    return <p className="text-sm text-zinc-400">Loading soccer matches…</p>;
  }
  if (error && !detail && matches.length === 0) {
    return <p className="rounded-xl border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-sm text-rose-200">{error}</p>;
  }
  if (matches.length === 0) {
    return <p className="text-sm text-zinc-400">No soccer fixtures are on the tracker slate.</p>;
  }

  return (
    <div className="space-y-4">
      <div className="flex flex-col gap-3 sm:flex-row sm:flex-wrap sm:items-end sm:justify-between">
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
        <p className="text-sm text-zinc-400">
          {visible.length} of {matches.length} matches
        </p>
      </div>
      <div className="-mx-4 flex gap-2 overflow-x-auto whitespace-nowrap px-4 pb-1 sm:mx-0 sm:px-0" aria-label="Soccer matches">
        {visible.map((match) => {
          const active = detail?.match_id === match.match_id;
          const minute = active ? detail?.minute_label : null;
          return (
            <button
              key={match.match_id}
              type="button"
              onClick={() => onSelect(match.match_id)}
              className={`min-h-11 min-w-52 shrink-0 rounded-2xl border px-3 py-2 text-left whitespace-normal ${
                active ? "border-emerald-300/60 bg-emerald-400/10" : "border-white/10 bg-[#0c1219] hover:bg-white/5"
              }`}
              aria-pressed={active}
            >
              <p className="text-[11px] font-semibold tracking-wide text-zinc-400 uppercase">
                {match.competition_label} · {minute || match.match_status}
              </p>
              <p className="mt-1 text-sm font-semibold text-zinc-50">
                {match.home_team} {match.live_score && match.match_status !== "Scheduled" ? match.live_score : "vs"} {match.away_team}
              </p>
            </button>
          );
        })}
      </div>
      {visible.length === 0 ? <p className="text-sm text-zinc-400">No fixtures in this competition today.</p> : null}
      {error && !detail ? (
        <p className="rounded-xl border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-sm text-rose-200">{error}</p>
      ) : null}
      {detail ? (
        <>
          <div>
            <h2 className="text-lg font-semibold text-zinc-50">
              {detail.home_team} {detail.live_score ?? "vs"} {detail.away_team}
            </h2>
            <p className="text-sm text-zinc-400">
              {detail.competition_label} · {detail.state === "pre_match" ? "Pre-match" : detail.minute_label} · {detail.status}
            </p>
            {detail.message ? <p className="mt-2 text-sm text-amber-100">{detail.message}</p> : null}
          </div>
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 xl:grid-cols-4">
            <ProgressCard label="Combined Shots" current={detail.combined_shots} projected={detail.projections?.combined_shots.predicted_value ?? null} />
            <ProgressCard label="Combined Fouls" current={detail.combined_fouls} projected={detail.projections?.combined_fouls.predicted_value ?? null} />
            <ProgressCard label="Home Shots" current={detail.home_shots} projected={detail.projections?.home_team_shots.predicted_value ?? null} />
            <ProgressCard label="Away Shots" current={detail.away_shots} projected={detail.projections?.away_team_shots.predicted_value ?? null} />
            <ProgressCard label="Combined Corners" current={detail.combined_corners} projected={detail.projections?.combined_corners?.predicted_value ?? null} />
            <ProgressCard label="Home Corners" current={detail.home_corners} projected={detail.projections?.home_team_corners?.predicted_value ?? null} />
            <ProgressCard label="Away Corners" current={detail.away_corners} projected={detail.projections?.away_team_corners?.predicted_value ?? null} />
          </div>
          <EventVisualizer detail={detail} activeId={activeId} onActive={setActiveId} />
          <div className="h-64 min-w-0 rounded-2xl border border-white/10 bg-[#0c1219] p-3">
            <p className="px-2 text-[11px] font-medium tracking-wide text-zinc-400 uppercase">Cumulative shots, fouls, and corners</p>
            <ResponsiveContainer width="100%" height="90%">
              <AreaChart data={detail.series} margin={{ top: 16, right: 12, left: 0, bottom: 0 }}>
                <CartesianGrid stroke="rgba(255,255,255,0.06)" vertical={false} />
                <XAxis
                  dataKey="minute"
                  type="number"
                  domain={[0, axisMax]}
                  ticks={[0, 15, 30, 45, 60, 75, 90]}
                  stroke="#a1a1aa"
                  fontSize={11}
                  tickFormatter={(value: number) => `${value}'`}
                />
                <YAxis stroke="#a1a1aa" fontSize={11} width={32} allowDecimals={false} />
                <Tooltip content={<SeriesTooltip />} />
                <ReferenceLine x={45} stroke="rgba(255,255,255,0.35)" strokeDasharray="3 3" />
                {projectedShots !== null ? (
                  <ReferenceLine y={projectedShots} stroke="#34d399" strokeDasharray="6 4" ifOverflow="extendDomain" />
                ) : null}
                {projectedFouls !== null ? (
                  <ReferenceLine y={projectedFouls} stroke="#fbbf24" strokeDasharray="6 4" ifOverflow="extendDomain" />
                ) : null}
                <Area type="stepAfter" dataKey="shots" name="Shots" stroke="#34d399" fill="#34d399" fillOpacity={0.16} />
                <Area type="stepAfter" dataKey="fouls" name="Fouls" stroke="#fbbf24" fill="#fbbf24" fillOpacity={0.12} />
                <Area type="stepAfter" dataKey="corners" name="Corners" stroke="#22d3ee" fill="#22d3ee" fillOpacity={0.1} />
              </AreaChart>
            </ResponsiveContainer>
          </div>
          <p className="text-xs leading-5 text-zinc-500">
            Dashed lines are the pre-match model projections. {detail.disclaimer}
          </p>
        </>
      ) : loading ? (
        <p className="text-sm text-zinc-400">Loading the match timeline…</p>
      ) : null}
    </div>
  );
}

function soccerLiveValue(detail: SoccerTrackerDetail, statKey: string): number {
  const values: Record<string, number> = {
    combined_corners: detail.combined_corners,
    home_corners: detail.home_corners,
    away_corners: detail.away_corners,
    combined_shots: detail.combined_shots,
    home_shots: detail.home_shots,
    away_shots: detail.away_shots,
    combined_fouls: detail.combined_fouls,
  };
  return values[statKey] ?? 0;
}

function nbaLiveValue(nba: NbaTrackerResponse | null, item: WatchItem): { current: number; clock: string } {
  if (!nba) {
    return { current: 0, clock: "Waiting for games" };
  }
  for (const game of nba.games) {
    const player = game.players.find((row) => row.player_id === item.matchId || row.player === item.title);
    if (!player) {
      continue;
    }
    const market = player.markets.find((row) => row.stat === item.statKey);
    const clock = [game.status_text, game.game_clock].filter(Boolean).join(" · ");
    return { current: market?.current ?? 0, clock: clock || game.status };
  }
  return { current: 0, clock: "Not in the live slate" };
}

function TrackedWatchlist({ nba, refreshKey }: { nba: NbaTrackerResponse | null; refreshKey: string }) {
  const stored = useWatchlist();
  const [mounted, setMounted] = useState(false);
  useEffect(() => setMounted(true), []);
  const items = mounted ? stored : [];
  const [details, setDetails] = useState<Record<string, SoccerTrackerDetail>>({});
  const soccerKey = items
    .filter((item) => item.sport === "soccer")
    .map((item) => item.matchId)
    .filter((matchId, index, all) => all.indexOf(matchId) === index)
    .join("|");

  useEffect(() => {
    const ids = soccerKey ? soccerKey.split("|") : [];
    if (ids.length === 0) {
      return;
    }
    const controller = new AbortController();
    Promise.all(
      ids.map(async (matchId) => {
        try {
          const detail = await fetchSoccerTracker(matchId, controller.signal);
          return [matchId, detail] as const;
        } catch {
          return null;
        }
      }),
    ).then((rows) => {
      if (controller.signal.aborted) {
        return;
      }
      const next: Record<string, SoccerTrackerDetail> = {};
      for (const row of rows) {
        if (row) {
          next[row[0]] = row[1];
        }
      }
      setDetails(next);
    });
    return () => controller.abort();
  }, [soccerKey, refreshKey]);

  return (
    <section className="rounded-2xl border border-amber-300/20 bg-amber-300/5 p-4">
      <div className="flex items-center justify-between gap-3">
        <h2 className="text-sm font-semibold tracking-wide text-amber-100 uppercase">My Tracked Watchlist</h2>
        <p className="text-xs text-zinc-400">{items.length} pinned</p>
      </div>
      {items.length === 0 ? (
        <p className="mt-3 text-sm text-zinc-400">Pin a stat with ★ Track Stat on a soccer match or NBA player card. Pins stay in this browser.</p>
      ) : (
        <div className="mt-3 grid gap-3 md:grid-cols-2">
          {items.map((item) => {
            const soccer = item.sport === "soccer" ? details[item.matchId] : null;
            const nbaLive = item.sport === "nba" ? nbaLiveValue(nba, item) : null;
            const current = soccer ? soccerLiveValue(soccer, item.statKey) : (nbaLive?.current ?? 0);
            const clock = soccer ? (soccer.state === "pre_match" ? "Pre-match" : soccer.minute_label) : (nbaLive?.clock ?? "—");
            const target = item.targetLine > 0 ? item.targetLine : 0;
            const width = target > 0 ? Math.max(0, Math.min(100, (current / target) * 100)) : 0;
            const cleared = target > 0 && current >= target;
            return (
              <article key={item.id} className="rounded-2xl border border-white/10 bg-[#0c1219] p-3">
                <div className="flex items-start justify-between gap-3">
                  <div>
                    <p className="text-sm font-semibold text-zinc-50">{item.title}</p>
                    <p className="text-xs text-zinc-400">
                      {item.statLabel} · {clock}
                    </p>
                  </div>
                  <button
                    type="button"
                    onClick={() => removeWatchItem(item.id)}
                    className="min-h-11 min-w-11 rounded-full text-sm text-zinc-400 hover:bg-white/10 hover:text-zinc-100"
                    aria-label={`Remove ${item.title} ${item.statLabel}`}
                  >
                    ✕
                  </button>
                </div>
                <p className="mt-2 text-lg font-semibold text-zinc-50">
                  {current}
                  <span className="ml-2 text-sm font-medium text-zinc-400">/ {target.toFixed(1)} target</span>
                </p>
                <div className="mt-2 h-2 overflow-hidden rounded-full bg-white/10">
                  <div
                    className={`h-full rounded-full transition-all duration-700 ${cleared ? "bg-emerald-400" : "bg-amber-400"}`}
                    style={{ width: `${width}%` }}
                  />
                </div>
                <label className="mt-3 flex items-center gap-2 text-xs text-zinc-400">
                  Target
                  <input
                    type="number"
                    inputMode="decimal"
                    step="0.5"
                    min="0"
                    value={item.targetLine}
                    onChange={(event) => updateWatchTarget(item.id, Number(event.target.value))}
                    className="min-h-11 w-24 rounded-xl border border-white/10 bg-black/30 px-2 text-sm text-zinc-50 sm:min-h-0 sm:py-1"
                  />
                </label>
              </article>
            );
          })}
        </div>
      )}
    </section>
  );
}

export function MatchTracker({ autoRefresh = false, dataVersion = 0 }: { autoRefresh?: boolean; dataVersion?: number }) {
  const [sport, setSport] = useState<"nba" | "soccer">("nba");
  const [tick, setTick] = useState(0);
  const [nba, setNba] = useState<NbaTrackerResponse | null>(null);
  const [matches, setMatches] = useState<SoccerTrackerMatch[]>([]);
  const [matchId, setMatchId] = useState("");
  const [detail, setDetail] = useState<SoccerTrackerDetail | null>(null);
  const [nbaError, setNbaError] = useState<string | null>(null);
  const [soccerError, setSoccerError] = useState<string | null>(null);
  const [loadingNba, setLoadingNba] = useState(true);
  const [loadingSoccer, setLoadingSoccer] = useState(true);

  useEffect(() => {
    if (!autoRefresh) {
      return;
    }
    const timer = window.setInterval(() => setTick((current) => current + 1), 60_000);
    return () => window.clearInterval(timer);
  }, [autoRefresh]);

  useEffect(() => {
    const controller = new AbortController();
    fetchNbaTracker(controller.signal)
      .then((body) => {
        setNba(body);
        setNbaError(null);
      })
      .catch((reason: unknown) => {
        if (controller.signal.aborted) {
          return;
        }
        setNbaError(reason instanceof Error ? reason.message : "Could not load the NBA tracker");
      })
      .finally(() => {
        if (!controller.signal.aborted) {
          setLoadingNba(false);
        }
      });
    return () => controller.abort();
  }, [dataVersion, tick]);

  useEffect(() => {
    const controller = new AbortController();
    fetchSoccerTrackerSlate(controller.signal)
      .then((body) => {
        setMatches(body.matches);
        setMatchId((current) => current || body.matches[0]?.match_id || "");
        setSoccerError(null);
      })
      .catch((reason: unknown) => {
        if (controller.signal.aborted) {
          return;
        }
        setSoccerError(reason instanceof Error ? reason.message : "Could not load soccer matches");
      })
      .finally(() => {
        if (!controller.signal.aborted) {
          setLoadingSoccer(false);
        }
      });
    return () => controller.abort();
  }, [dataVersion, tick]);

  useEffect(() => {
    if (!matchId) {
      return;
    }
    const controller = new AbortController();
    fetchSoccerTracker(matchId, controller.signal)
      .then((body) => {
        setDetail(body);
        setSoccerError(null);
      })
      .catch((reason: unknown) => {
        if (controller.signal.aborted) {
          return;
        }
        setSoccerError(reason instanceof Error ? reason.message : "Could not load the match timeline");
      });
    return () => controller.abort();
  }, [matchId, dataVersion, tick]);

  const updatedLabel = useMemo(() => (autoRefresh ? "Auto-refresh is on · every 60s" : "Auto-refresh is off"), [autoRefresh]);

  return (
    <div className="min-w-0 space-y-4">
      <TrackedWatchlist nba={nba} refreshKey={`${dataVersion}-${tick}`} />
      <div className="flex flex-col gap-3 sm:flex-row sm:flex-wrap sm:items-center sm:justify-between">
        <div className="flex gap-1 overflow-x-auto whitespace-nowrap rounded-full bg-white/5 p-1 sm:overflow-visible" role="tablist" aria-label="Tracker sport">
          {(
            [
              ["nba", "NBA Games"],
              ["soccer", "Soccer Shots & Fouls"],
            ] as const
          ).map(([id, label]) => (
            <button
              key={id}
              type="button"
              onClick={() => setSport(id)}
              className={`min-h-11 shrink-0 rounded-full px-3 text-sm font-semibold sm:min-h-0 sm:py-1.5 ${
                sport === id ? "bg-white text-zinc-950" : "text-zinc-300 hover:bg-white/10"
              }`}
              aria-pressed={sport === id}
            >
              {label}
            </button>
          ))}
        </div>
        <p className="text-xs text-zinc-500">{updatedLabel}</p>
      </div>
      {sport === "nba" ? <NbaTracker payload={nba} error={nbaError} loading={loadingNba} /> : null}
      {sport === "soccer" ? (
        <SoccerTracker
          matches={matches}
          detail={detail}
          error={soccerError}
          loading={loadingSoccer}
          onSelect={setMatchId}
        />
      ) : null}
      <p className="text-xs leading-5 text-zinc-500">
        Live pace and hit status are statistical estimates based on current production and the pre-match model. They are not
        financial or betting advice.
      </p>
    </div>
  );
}
