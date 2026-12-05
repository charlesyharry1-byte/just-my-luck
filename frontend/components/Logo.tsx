import { useId } from "react";

type LogoProps = {
  compact?: boolean;
  className?: string;
};

export function Logo({ compact = false, className }: LogoProps) {
  const gradientId = `luck-bars-${useId().replace(/:/g, "")}`;

  return (
    <div className={`flex min-w-0 items-center gap-2.5 ${className ?? ""}`}>
      <svg
        width="32"
        height="32"
        viewBox="0 0 32 32"
        fill="none"
        aria-hidden="true"
        className="shrink-0"
      >
        <rect
          x="0.75"
          y="0.75"
          width="30.5"
          height="30.5"
          rx="8"
          fill="#0F172A"
          stroke="#10B981"
          strokeOpacity="0.3"
        />
        <rect x="6.75" y="26" width="18.5" height="1.15" rx="0.575" fill="#10B981" fillOpacity="0.28" />
        <rect x="6.75" y="18" width="4.25" height="8" rx="2.125" fill={`url(#${gradientId})`} fillOpacity="0.62" />
        <rect x="13.875" y="12.75" width="4.25" height="13.25" rx="2.125" fill={`url(#${gradientId})`} fillOpacity="0.84" />
        <rect x="21" y="7.5" width="4.25" height="18.5" rx="2.125" fill={`url(#${gradientId})`} />
        <path d="M19.55 8.15 20.75 9.35 19.55 10.55 18.35 9.35Z" fill="#34D399" />
        <defs>
          <linearGradient id={gradientId} x1="16" y1="26" x2="16" y2="7" gradientUnits="userSpaceOnUse">
            <stop stopColor="#10B981" />
            <stop offset="1" stopColor="#34D399" />
          </linearGradient>
        </defs>
      </svg>

      {compact ? (
        <span className="sr-only">just my luck analytics</span>
      ) : (
        <>
          <span className="sr-only sm:hidden">just my luck analytics</span>
          <div className="hidden min-w-0 items-center gap-2 sm:flex">
            <p className="truncate text-[15px] leading-none font-medium tracking-[-0.03em] text-zinc-50">
              just my <span className="font-semibold text-[#10B981]">luck</span>
              <span
                className="ml-1 inline-block size-1 translate-y-[-1px] rounded-full bg-[#10B981]"
                aria-hidden="true"
              />
            </p>
            <span className="rounded-full border border-[#10B981]/30 bg-[#10B981]/10 px-1.5 py-0.5 text-[9px] leading-none font-semibold tracking-[0.16em] text-[#34D399]">
              ANALYTICS
            </span>
          </div>
        </>
      )}
    </div>
  );
}
