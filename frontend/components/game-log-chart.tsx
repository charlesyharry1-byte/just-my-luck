"use client";

import { useEffect, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import type { GameLog } from "@/lib/types";

function useNarrowScreen(): boolean {
  const [narrow, setNarrow] = useState(false);

  useEffect(() => {
    const media = window.matchMedia("(max-width: 639px)");
    const update = () => setNarrow(media.matches);
    update();
    media.addEventListener("change", update);
    return () => media.removeEventListener("change", update);
  }, []);

  return narrow;
}

type ChartRow = {
  label: string;
  value: number;
  opponent: string;
  game_date: string;
  minutes: number | null;
  is_home: boolean | null;
};

function formatDate(value: string): string {
  const parsed = new Date(`${value}T00:00:00`);
  if (Number.isNaN(parsed.getTime())) {
    return value;
  }
  return parsed.toLocaleDateString(undefined, { month: "short", day: "numeric" });
}

function ChartTooltip({
  active,
  payload,
}: {
  active?: boolean;
  payload?: Array<{ payload: ChartRow }>;
}) {
  if (!active || !payload?.length) {
    return null;
  }
  const row = payload[0].payload;
  const venue = row.is_home === null ? "" : row.is_home ? "Home" : "Away";
  return (
    <div className="rounded-xl border border-white/10 bg-[#101820] px-3 py-2 text-xs shadow-xl">
      <p className="font-semibold text-zinc-50">
        {venue ? `${venue} vs ${row.opponent}` : row.opponent}
      </p>
      <p className="mt-1 text-zinc-400">{formatDate(row.game_date)}</p>
      <p className="mt-1 text-zinc-200">
        {row.value.toFixed(1)} · {row.minutes === null ? "—" : `${row.minutes.toFixed(1)} min`}
      </p>
    </div>
  );
}

export function GameLogChart({ logs, line, stat }: { logs: GameLog[]; line: number | null; stat: string }) {
  const rows: ChartRow[] = logs.map((log) => ({
    label: log.opponent ?? "—",
    value: log.value,
    opponent: log.opponent ?? "Unknown",
    game_date: log.game_date,
    minutes: log.minutes,
    is_home: log.is_home,
  }));

  const narrow = useNarrowScreen();
  const tickInterval = narrow
    ? rows.length > 10
      ? 2
      : rows.length > 6
        ? 1
        : 0
    : rows.length > 16
      ? Math.ceil(rows.length / 12)
      : 0;

  if (rows.length === 0) {
    return (
      <div className="flex h-64 items-center justify-center rounded-2xl border border-dashed border-white/10 text-sm text-zinc-500 sm:h-72">
        No games match these filters.
      </div>
    );
  }

  return (
    <div className="h-64 w-full min-w-0 sm:h-80">
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={rows} margin={{ top: 16, right: 8, left: 0, bottom: narrow ? 12 : 4 }}>
          <CartesianGrid stroke="#1f2937" vertical={false} />
          <XAxis
            dataKey="label"
            tick={{ fill: "#a1a1aa", fontSize: narrow ? 10 : 11 }}
            axisLine={{ stroke: "#27272a" }}
            tickLine={false}
            interval={tickInterval}
            angle={narrow ? -40 : 0}
            textAnchor={narrow ? "end" : "middle"}
            height={narrow ? 58 : 30}
          />
          <YAxis
            tick={{ fill: "#a1a1aa", fontSize: 11 }}
            axisLine={false}
            tickLine={false}
            width={36}
          />
          <Tooltip content={<ChartTooltip />} cursor={{ fill: "rgba(255,255,255,0.04)" }} />
          {line !== null ? (
            <ReferenceLine
              y={line}
              stroke="#e4e4e7"
              strokeDasharray="6 4"
              label={{ value: `${stat} ${line}`, fill: "#e4e4e7", fontSize: 11, position: "insideTopRight" }}
            />
          ) : null}
          <Bar dataKey="value" radius={[4, 4, 0, 0]} maxBarSize={28}>
            {rows.map((row, index) => {
              const cleared = line !== null && row.value >= line;
              const fill = line === null ? "#71717a" : cleared ? "#22c55e" : "#ef4444";
              return <Cell key={`${row.game_date}-${index}`} fill={fill} />;
            })}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}
