"use client";

import { useEffect, useState } from "react";

import { pinWatchItem, type WatchSport, type WatchStatOption } from "@/lib/watchlist";

export function TrackStatButton({
  sport,
  matchId,
  title,
  options,
}: {
  sport: WatchSport;
  matchId: string;
  title: string;
  options: WatchStatOption[];
}) {
  const [open, setOpen] = useState(false);
  const [statKey, setStatKey] = useState(options[0]?.statKey ?? "PTS");
  const selected = options.find((option) => option.statKey === statKey) ?? options[0];
  const selectedDefault = selected?.defaultLine ?? 0;
  const [line, setLine] = useState(String(selectedDefault));

  useEffect(() => {
    setLine(String(selectedDefault));
  }, [statKey, matchId, selectedDefault]);

  if (!selected || !matchId) {
    return null;
  }

  return (
    <div className="relative" onClick={(event) => event.stopPropagation()}>
      <button
        type="button"
        onClick={() => setOpen((current) => !current)}
        className="inline-flex min-h-11 items-center justify-center rounded-full border border-amber-300/40 bg-amber-300/10 px-3 text-sm font-semibold text-amber-100 hover:bg-amber-300/20 sm:min-h-0 sm:py-1.5"
        aria-expanded={open}
      >
        ★ Track Stat
      </button>
      {open ? (
        <div className="absolute right-0 z-20 mt-2 w-64 rounded-2xl border border-white/10 bg-[#101820] p-3 shadow-2xl">
          <p className="text-[11px] font-medium tracking-wide text-zinc-400 uppercase">Pin {title}</p>
          <label className="mt-2 block text-xs text-zinc-300">
            Stat
            <select
              value={selected.statKey}
              onChange={(event) => setStatKey(event.target.value as WatchStatOption["statKey"])}
              className="mt-1 min-h-11 w-full rounded-xl border border-white/10 bg-black/40 px-2 text-sm text-zinc-50 sm:min-h-0 sm:py-2"
            >
              {options.map((option) => (
                <option key={option.statKey} value={option.statKey}>
                  {option.statLabel}
                </option>
              ))}
            </select>
          </label>
          <label className="mt-2 block text-xs text-zinc-300">
            Target line
            <input
              type="number"
              inputMode="decimal"
              step="0.5"
              min="0"
              value={line}
              onChange={(event) => setLine(event.target.value)}
              className="mt-1 min-h-11 w-full rounded-xl border border-white/10 bg-black/40 px-2 text-sm text-zinc-50 sm:min-h-0 sm:py-2"
            />
          </label>
          <button
            type="button"
            onClick={() => {
              const targetLine = Number(line);
              pinWatchItem({
                sport,
                matchId,
                title,
                statKey: selected.statKey,
                statLabel: selected.statLabel,
                targetLine: Number.isFinite(targetLine) ? targetLine : selected.defaultLine,
              });
              setOpen(false);
            }}
            className="mt-3 min-h-11 w-full rounded-full bg-amber-300 text-sm font-semibold text-zinc-950 hover:bg-amber-200 sm:min-h-0 sm:py-1.5"
          >
            Pin to watchlist
          </button>
        </div>
      ) : null}
    </div>
  );
}
