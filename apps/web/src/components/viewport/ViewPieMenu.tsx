"use client";

import type { ViewPieAction } from "@/lib/viewport";

interface ViewPieMenuProps {
  open: boolean;
  projectionMode: "perspective" | "orthographic";
  onAction: (action: ViewPieAction) => void;
}

interface PieSlot {
  id: string;
  label: string;
  hotkey: string;
  action: ViewPieAction;
  xOffsetPx: number;
  yOffsetPx: number;
}

export function ViewPieMenu({ open, projectionMode, onAction }: ViewPieMenuProps) {
  if (!open) {
    return null;
  }

  const r = 104;
  const diag = Math.round(r * 0.72);
  const slots: PieSlot[] = [
    {
      id: "top",
      label: "Top",
      hotkey: "T",
      action: { type: "preset", preset: "top" },
      xOffsetPx: 0,
      yOffsetPx: -r,
    },
    {
      id: "back",
      label: "Back",
      hotkey: "B",
      action: { type: "preset", preset: "back" },
      xOffsetPx: diag,
      yOffsetPx: -diag,
    },
    {
      id: "right",
      label: "Right",
      hotkey: "R",
      action: { type: "preset", preset: "right" },
      xOffsetPx: r + 14,
      yOffsetPx: 0,
    },
    {
      id: "proj",
      label: projectionMode === "orthographic" ? "Persp" : "Ortho",
      hotkey: "P",
      action: { type: "toggle-projection" },
      xOffsetPx: diag + 8,
      yOffsetPx: diag,
    },
    {
      id: "bottom",
      label: "Bottom",
      hotkey: "O",
      action: { type: "preset", preset: "bottom" },
      xOffsetPx: 0,
      yOffsetPx: r,
    },
    {
      id: "frame",
      label: "Frame All",
      hotkey: "A",
      action: { type: "frame" },
      xOffsetPx: -(diag + 8),
      yOffsetPx: diag,
    },
    {
      id: "left",
      label: "Left",
      hotkey: "L",
      action: { type: "preset", preset: "left" },
      xOffsetPx: -(r + 14),
      yOffsetPx: 0,
    },
    {
      id: "front",
      label: "Front",
      hotkey: "F",
      action: { type: "preset", preset: "front" },
      xOffsetPx: -diag,
      yOffsetPx: -diag,
    },
  ];

  return (
    <div
      role="dialog"
      aria-label="Blender View Pie Menu"
      onClick={() => onAction({ type: "close" })}
      className="fixed inset-0 z-30 flex flex-col items-center justify-center bg-black/25 backdrop-blur-[1px]"
    >
      <div
        onClick={(e) => e.stopPropagation()}
        className="relative flex h-72 w-72 items-center justify-center"
      >
        {/* Center Blender pie disc */}
        <button
          type="button"
          onClick={() => onAction({ type: "close" })}
          title="Close View Pie (Esc)"
          className="flex h-12 w-12 flex-col items-center justify-center rounded-full border border-[#565656] bg-[#1f1f1f]/95 text-[10px] font-semibold text-[#e5e5e5] shadow-xl hover:border-[#4772b3]"
        >
          <span>View</span>
          <span className="font-mono text-[9px] text-[#9e9e9e]">`</span>
        </button>

        {slots.map((slot) => (
          <button
            key={slot.id}
            type="button"
            onClick={() => onAction(slot.action)}
            style={{
              transform: `translate(${slot.xOffsetPx}px, ${slot.yOffsetPx}px)`,
            }}
            className="absolute flex min-w-[82px] items-center justify-between gap-2 rounded-md border border-[#424242] bg-[#1f1f1f]/95 px-2.5 py-1.5 text-[11px] font-medium text-[#e5e5e5] shadow-lg transition hover:border-[#6a95d6] hover:bg-[#4772b3] hover:text-white"
          >
            <span>{slot.label}</span>
            <kbd className="rounded bg-[#141414]/80 px-1 py-0.5 font-mono text-[9px] text-[#bdbdbd]">
              {slot.hotkey}
            </kbd>
          </button>
        ))}
      </div>

      <p className="pointer-events-none mt-2 rounded bg-[#1d1d1d]/90 px-3 py-1 font-mono text-[10px] text-[#b8b8b8] shadow">
        Press key (`+F / `+R / `+L / `+T / `+B / `+O) or click · Esc to close
      </p>
    </div>
  );
}
