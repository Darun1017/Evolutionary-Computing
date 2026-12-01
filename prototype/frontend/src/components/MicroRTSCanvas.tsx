"use client";

import React, { useMemo, useState } from "react";
import type { ArenaState, ArenaUnit } from "@/types/research";

interface MicroRTSCanvasProps {
  state: ArenaState | null;
  interactive?: boolean;
  onSendCommand?: (cmd: string) => void;
}

type PendingTileMode = "none" | "build_barracks" | "build_base" | "move";

const UNIT_BADGE: Record<ArenaUnit["type"], { short: string; radius: number }> = {
  Resource: { short: "R", radius: 0.34 },
  Base: { short: "B", radius: 0.44 },
  Barracks: { short: "K", radius: 0.42 },
  Worker: { short: "W", radius: 0.30 },
  Light: { short: "L", radius: 0.32 },
  Heavy: { short: "H", radius: 0.38 },
  Ranged: { short: "A", radius: 0.30 },
};

export function MicroRTSCanvas({
  state,
  interactive = true,
  onSendCommand,
}: MicroRTSCanvasProps) {
  const [selectedUnitId, setSelectedUnitId] = useState<number | null>(null);
  const [tileMode, setTileMode] = useState<PendingTileMode>("none");

  const selectedUnit = useMemo(
    () => state?.units.find((u) => u.id === selectedUnitId) || null,
    [state, selectedUnitId]
  );

  if (!state) {
    return (
      <div className="flex h-80 items-center justify-center rounded-xl border border-dashed border-slate-300 bg-slate-50 text-sm text-slate-500">
        Launch a match to connect to the live Java microRTS engine.
      </div>
    );
  }

  const w = state.width;
  const h = state.height;
  const pxSize = 448;
  const cell = pxSize / w;

  const p0Units = state.units.filter((u) => u.player === 0);
  const p1Units = state.units.filter((u) => u.player === 1);

  const handleCellClick = (x: number, y: number, e: React.MouseEvent) => {
    e.preventDefault();
    if (!interactive || !onSendCommand) return;

    const unitAt = state.units.find((u) => u.x === x && u.y === y);

    // Right-click shortcut: direct command with selected unit
    if (e.button === 2 && selectedUnit && selectedUnit.player === 0) {
      if (unitAt?.type === "Resource" && selectedUnit.type === "Worker") {
        onSendCommand(`HARVEST ${selectedUnit.id} ${unitAt.id} -1`);
      } else if (unitAt && unitAt.player === 1) {
        onSendCommand(`ATTACK ${selectedUnit.id} ${unitAt.id}`);
      } else if (tileMode === "build_barracks" && selectedUnit.type === "Worker") {
        onSendCommand(`BUILD ${selectedUnit.id} Barracks ${x} ${y}`);
        setTileMode("none");
      } else if (tileMode === "build_base" && selectedUnit.type === "Worker") {
        onSendCommand(`BUILD ${selectedUnit.id} Base ${x} ${y}`);
        setTileMode("none");
      } else {
        onSendCommand(`MOVE ${selectedUnit.id} ${x} ${y}`);
      }
      return;
    }

    // Left-click with active tile action mode
    if (selectedUnit && selectedUnit.player === 0 && tileMode !== "none") {
      if (tileMode === "build_barracks" && selectedUnit.type === "Worker") {
        onSendCommand(`BUILD ${selectedUnit.id} Barracks ${x} ${y}`);
        setTileMode("none");
        return;
      }
      if (tileMode === "build_base" && selectedUnit.type === "Worker") {
        onSendCommand(`BUILD ${selectedUnit.id} Base ${x} ${y}`);
        setTileMode("none");
        return;
      }
      if (tileMode === "move") {
        if (unitAt && unitAt.player === 1) {
          onSendCommand(`ATTACK ${selectedUnit.id} ${unitAt.id}`);
        } else if (unitAt?.type === "Resource" && selectedUnit.type === "Worker") {
          onSendCommand(`HARVEST ${selectedUnit.id} ${unitAt.id} -1`);
        } else {
          onSendCommand(`MOVE ${selectedUnit.id} ${x} ${y}`);
        }
        setTileMode("none");
        return;
      }
    }

    // Select own unit on left click
    if (unitAt && unitAt.player === 0) {
      setSelectedUnitId(unitAt.id);
      setTileMode("none");
      return;
    }

    // Quick context click on enemy or resource if own unit already selected
    if (selectedUnit && selectedUnit.player === 0) {
      if (unitAt && unitAt.player === 1) {
        onSendCommand(`ATTACK ${selectedUnit.id} ${unitAt.id}`);
      } else if (unitAt?.type === "Resource" && selectedUnit.type === "Worker") {
        onSendCommand(`HARVEST ${selectedUnit.id} ${unitAt.id} -1`);
      }
    }
  };

  return (
    <div className="space-y-3">
      {/* Top Status Strip */}
      <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-xs">
        <div className="flex items-center gap-4">
          <span className="font-mono font-bold text-slate-900">Cycle: {state.time}</span>
          <span className="font-mono font-semibold text-sky-700">
            P0 (Blue) Res: {state.p0_resources} · Units: {p0Units.length}
          </span>
          <span className="font-mono font-semibold text-rose-700">
            P1 (Red) Res: {state.p1_resources} · Units: {p1Units.length}
          </span>
        </div>
        {interactive && onSendCommand && (
          <div className="flex flex-wrap items-center gap-1.5">
            <button
              type="button"
              onClick={() => onSendCommand(`PAUSE ${state.paused ? 0 : 1}`)}
              className="rounded border border-slate-300 bg-white px-2 py-1 text-[11px] font-semibold text-slate-700 hover:bg-slate-100"
            >
              {state.paused ? "Resume" : "Pause"}
            </button>
            <button
              type="button"
              onClick={() => onSendCommand(`AUTO_HARVEST ${state.auto_harvest ? 0 : 1}`)}
              className={`rounded border px-2 py-1 text-[11px] font-semibold ${
                state.auto_harvest
                  ? "border-emerald-300 bg-emerald-50 text-emerald-800"
                  : "border-slate-300 bg-white text-slate-600"
              }`}
            >
              Auto-Harvest: {state.auto_harvest ? "ON" : "OFF"}
            </button>
            <select
              value={state.period_ms}
              onChange={(e) => onSendCommand(`SPEED ${e.target.value}`)}
              className="rounded border border-slate-300 bg-white px-1.5 py-1 text-[11px] font-medium text-slate-700"
            >
              <option value={150}>0.6× Slow</option>
              <option value={95}>1.0× Playable</option>
              <option value={45}>2.0× Fast</option>
              <option value={20}>4.5× Turbo</option>
            </select>
          </div>
        )}
      </div>

      <div className="flex flex-col gap-3 md:flex-row">
        {/* Interactive SVG MicroRTS Grid */}
        <div
          className="relative shrink-0 overflow-hidden rounded-xl border border-slate-800 bg-slate-950 p-1.5 shadow-sm"
          onContextMenu={(e) => e.preventDefault()}
        >
          <svg
            width={pxSize}
            height={pxSize}
            viewBox={`0 0 ${pxSize} ${pxSize}`}
            className="block select-none"
          >
            {/* Terrain Grid */}
            {Array.from({ length: h }).map((_, y) =>
              Array.from({ length: w }).map((__, x) => {
                const isWall = state.terrain[y * w + x] === "1";
                return (
                  <rect
                    key={`${x}-${y}`}
                    x={x * cell}
                    y={y * cell}
                    width={cell}
                    height={cell}
                    fill={isWall ? "#475569" : (x + y) % 2 === 0 ? "#0F172A" : "#131C31"}
                    stroke="#1E293B"
                    strokeWidth={0.6}
                    className={interactive ? "cursor-pointer" : ""}
                    onClick={(e) => handleCellClick(x, y, e)}
                    onContextMenu={(e) => handleCellClick(x, y, e)}
                  />
                );
              })
            )}

            {/* Units */}
            {state.units.map((u) => {
              const cx = (u.x + 0.5) * cell;
              const cy = (u.y + 0.5) * cell;
              const badge = UNIT_BADGE[u.type] || { short: "?", radius: 0.3 };
              const r = cell * badge.radius;
              const isSel = u.id === selectedUnitId;
              const fill =
                u.type === "Resource"
                  ? "#10B981"
                  : u.player === 0
                  ? u.type === "Base" || u.type === "Barracks"
                    ? "#2563EB"
                    : "#38BDF8"
                  : u.type === "Base" || u.type === "Barracks"
                  ? "#DC2626"
                  : "#FB7185";
              const isBuilding = u.type === "Base" || u.type === "Barracks" || u.type === "Resource";

              return (
                <g
                  key={u.id}
                  onClick={(e) => handleCellClick(u.x, u.y, e)}
                  onContextMenu={(e) => handleCellClick(u.x, u.y, e)}
                  className={interactive ? "cursor-pointer" : ""}
                >
                  {isSel && (
                    <rect
                      x={u.x * cell + 1.5}
                      y={u.y * cell + 1.5}
                      width={cell - 3}
                      height={cell - 3}
                      fill="none"
                      stroke="#FACC15"
                      strokeWidth={2}
                      rx={3}
                    />
                  )}
                  {isBuilding ? (
                    <rect
                      x={cx - r}
                      y={cy - r}
                      width={r * 2}
                      height={r * 2}
                      rx={u.type === "Resource" ? 2 : 4}
                      fill={fill}
                      stroke="#0F172A"
                      strokeWidth={1.2}
                    />
                  ) : (
                    <circle
                      cx={cx}
                      cy={cy}
                      r={r}
                      fill={fill}
                      stroke="#0F172A"
                      strokeWidth={1.2}
                    />
                  )}
                  <text
                    x={cx}
                    y={cy + 1}
                    textAnchor="middle"
                    dominantBaseline="middle"
                    className="fill-white font-mono font-bold pointer-events-none"
                    style={{ fontSize: Math.max(9, cell * 0.34) }}
                  >
                    {badge.short}
                  </text>
                  {/* Carried resource dot */}
                  {u.res > 0 && u.type !== "Resource" && (
                    <circle cx={cx + r * 0.7} cy={cy - r * 0.7} r={Math.max(2.5, cell * 0.1)} fill="#34D399" />
                  )}
                  {/* HP Bar */}
                  {u.type !== "Resource" && u.hp < u.max_hp && (
                    <g>
                      <rect
                        x={u.x * cell + 3}
                        y={u.y * cell + cell - 5}
                        width={cell - 6}
                        height={3}
                        fill="#1E293B"
                      />
                      <rect
                        x={u.x * cell + 3}
                        y={u.y * cell + cell - 5}
                        width={Math.max(1, ((cell - 6) * u.hp) / Math.max(1, u.max_hp))}
                        height={3}
                        fill="#22C55E"
                      />
                    </g>
                  )}
                </g>
              );
            })}
          </svg>
        </div>

        {/* Interactive Command Palette */}
        {interactive && onSendCommand && (
          <div className="flex-1 space-y-3">
            <div className="rounded-xl border border-slate-200 bg-white p-3 space-y-2">
              <div className="text-xs font-semibold text-slate-800">
                Quick Macro & Army Controls (Player 0 — Blue)
              </div>
              <div className="flex flex-wrap gap-1.5">
                {p0Units
                  .filter((u) => u.type === "Base")
                  .slice(0, 1)
                  .map((base) => (
                    <button
                      key={base.id}
                      type="button"
                      onClick={() => onSendCommand(`TRAIN ${base.id} Worker`)}
                      className="rounded-lg bg-sky-600 px-2.5 py-1.5 text-xs font-semibold text-white hover:bg-sky-700"
                    >
                      + Train Worker (1)
                    </button>
                  ))}
                {p0Units
                  .filter((u) => u.type === "Barracks")
                  .slice(0, 1)
                  .map((bar) => (
                    <React.Fragment key={bar.id}>
                      <button
                        type="button"
                        onClick={() => onSendCommand(`TRAIN ${bar.id} Light`)}
                        className="rounded-lg bg-indigo-600 px-2.5 py-1.5 text-xs font-semibold text-white hover:bg-indigo-700"
                      >
                        + Light (2)
                      </button>
                      <button
                        type="button"
                        onClick={() => onSendCommand(`TRAIN ${bar.id} Heavy`)}
                        className="rounded-lg bg-indigo-600 px-2.5 py-1.5 text-xs font-semibold text-white hover:bg-indigo-700"
                      >
                        + Heavy (2)
                      </button>
                      <button
                        type="button"
                        onClick={() => onSendCommand(`TRAIN ${bar.id} Ranged`)}
                        className="rounded-lg bg-indigo-600 px-2.5 py-1.5 text-xs font-semibold text-white hover:bg-indigo-700"
                      >
                        + Ranged (2)
                      </button>
                    </React.Fragment>
                  ))}
                {p0Units.some((u) => u.type === "Worker") && (
                  <button
                    type="button"
                    onClick={() => {
                      const wk = selectedUnit?.type === "Worker" ? selectedUnit : p0Units.find((u) => u.type === "Worker");
                      if (wk) {
                        setSelectedUnitId(wk.id);
                        setTileMode("build_barracks");
                      }
                    }}
                    className={`rounded-lg border px-2.5 py-1.5 text-xs font-semibold ${
                      tileMode === "build_barracks"
                        ? "border-amber-500 bg-amber-100 text-amber-900"
                        : "border-slate-300 bg-white text-slate-800 hover:bg-slate-50"
                    }`}
                  >
                    Build Barracks (5) → Click Tile
                  </button>
                )}
                <button
                  type="button"
                  onClick={() => onSendCommand("ATTACK_ALL")}
                  className="rounded-lg bg-rose-600 px-2.5 py-1.5 text-xs font-semibold text-white hover:bg-rose-700"
                >
                  Attack All Army
                </button>
                <button
                  type="button"
                  onClick={() => onSendCommand("RETREAT_ALL")}
                  className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs font-semibold text-slate-700 hover:bg-slate-50"
                >
                  Retreat to Base
                </button>
              </div>
            </div>

            {/* Selected Unit Inspector */}
            <div className="rounded-xl border border-slate-200 bg-white p-3 space-y-2">
              <div className="flex items-center justify-between">
                <span className="text-xs font-semibold text-slate-800">
                  {selectedUnit
                    ? `Selected: ${selectedUnit.type} #${selectedUnit.id} at (${selectedUnit.x}, ${selectedUnit.y})`
                    : "Click any Blue unit on the grid to command"}
                </span>
                {selectedUnit && (
                  <span className="font-mono text-[11px] text-slate-500">
                    HP {selectedUnit.hp}/{selectedUnit.max_hp} · {selectedUnit.action}
                  </span>
                )}
              </div>

              {selectedUnit && selectedUnit.player === 0 && (
                <div className="flex flex-wrap gap-1.5">
                  {selectedUnit.type === "Worker" && (
                    <>
                      <button
                        type="button"
                        onClick={() => onSendCommand(`HARVEST ${selectedUnit.id} -1 -1`)}
                        className="rounded border border-emerald-300 bg-emerald-50 px-2 py-1 text-[11px] font-semibold text-emerald-800"
                      >
                        Harvest Nearest
                      </button>
                      <button
                        type="button"
                        onClick={() => setTileMode("build_barracks")}
                        className="rounded border border-amber-300 bg-amber-50 px-2 py-1 text-[11px] font-semibold text-amber-800"
                      >
                        Build Barracks (Click Tile)
                      </button>
                      <button
                        type="button"
                        onClick={() => setTileMode("build_base")}
                        className="rounded border border-amber-300 bg-amber-50 px-2 py-1 text-[11px] font-semibold text-amber-800"
                      >
                        Build 2nd Base (Click Tile)
                      </button>
                    </>
                  )}
                  {(selectedUnit.type === "Worker" ||
                    selectedUnit.type === "Light" ||
                    selectedUnit.type === "Heavy" ||
                    selectedUnit.type === "Ranged") && (
                    <>
                      <button
                        type="button"
                        onClick={() => setTileMode("move")}
                        className={`rounded border px-2 py-1 text-[11px] font-semibold ${
                          tileMode === "move"
                            ? "border-sky-500 bg-sky-100 text-sky-900"
                            : "border-slate-300 bg-white text-slate-700"
                        }`}
                      >
                        Move / Attack Tile
                      </button>
                      <button
                        type="button"
                        onClick={() =>
                          onSendCommand(`ATTACK_POS ${selectedUnit.id} ${w - 2} ${h - 2}`)
                        }
                        className="rounded border border-rose-300 bg-rose-50 px-2 py-1 text-[11px] font-semibold text-rose-800"
                      >
                        Attack Nearest Enemy
                      </button>
                    </>
                  )}
                </div>
              )}
              <p className="text-[11px] text-slate-500">
                Tip: Left-click a Blue unit to select, then click any Red enemy to attack or right-click any tile to move/build.
              </p>
            </div>

            {/* Unit Legend */}
            <div className="flex flex-wrap gap-3 px-1 text-[11px] text-slate-600">
              <span><strong>B</strong> Base (10)</span>
              <span><strong>K</strong> Barracks (5)</span>
              <span><strong>W</strong> Worker (1)</span>
              <span><strong>L</strong> Light (2)</span>
              <span><strong>H</strong> Heavy (2)</span>
              <span><strong>A</strong> Ranged (2)</span>
              <span className="text-emerald-700"><strong>R</strong> Resource</span>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
