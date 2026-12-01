"use client";

import React, { useState } from "react";
import type { GenerationRecord, MapSnapshot } from "@/types/research";
import { DEFAULT_ALGORITHMS, DEFAULT_GENE_METADATA, MACRO_INDICES, MICRO_INDICES } from "@/lib/api";

interface ConvergenceChartProps {
  generations: GenerationRecord[];
  activeKeys: string[];
  selectedGen: number;
  onSelectGen?: (gen: number) => void;
}

export function ConvergenceCharts({
  generations,
  activeKeys,
  selectedGen,
  onSelectGen,
}: ConvergenceChartProps) {
  const [hoverGen, setHoverGen] = useState<number | null>(null);

  if (generations.length === 0) {
    return (
      <div className="rounded-xl border border-slate-200 bg-white p-6 text-center text-sm text-slate-500">
        Waiting for Generation 1 telemetry to render convergence curves...
      </div>
    );
  }

  const renderPanel = (
    title: string,
    subtitle: string,
    yMax: number,
    yFormat: (v: number) => string,
    extractor: (algoData: GenerationRecord["algorithms"][string]) => number
  ) => {
    const W = 520;
    const H = 220;
    const padL = 44;
    const padR = 16;
    const padT = 18;
    const padB = 30;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;

    const maxGen = Math.max(generations.length, 2);
    const xAt = (genIdx: number) =>
      padL + (generations.length <= 1 ? plotW * 0.5 : (genIdx / (maxGen - 1)) * plotW);
    const yAt = (val: number) =>
      padT + plotH - Math.max(0, Math.min(1, val / yMax)) * plotH;

    const yTicks = [0, 0.25, 0.5, 0.75, 1.0].map((t) => t * yMax);
    const activeGen = hoverGen ?? selectedGen;
    const activeIdx = generations.findIndex((g) => g.generation === activeGen);

    return (
      <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs">
        <div className="mb-2 flex items-center justify-between">
          <div>
            <h4 className="text-sm font-semibold text-slate-900">{title}</h4>
            <p className="text-xs text-slate-500">{subtitle}</p>
          </div>
          {activeIdx >= 0 && (
            <span className="rounded-md bg-slate-100 px-2 py-0.5 font-mono text-xs text-slate-700">
              Gen {generations[activeIdx].generation} ({generations[activeIdx].opponent})
            </span>
          )}
        </div>

        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="h-52 w-full select-none"
          onMouseLeave={() => setHoverGen(null)}
        >
          {/* Grid lines */}
          {yTicks.map((tick) => {
            const y = yAt(tick);
            return (
              <g key={tick}>
                <line
                  x1={padL}
                  y1={y}
                  x2={W - padR}
                  y2={y}
                  stroke="#E2E8F0"
                  strokeDasharray="3 3"
                />
                <text
                  x={padL - 6}
                  y={y + 3}
                  textAnchor="end"
                  className="fill-slate-400 font-mono text-[10px]"
                >
                  {yFormat(tick)}
                </text>
              </g>
            );
          })}

          {/* X-axis labels */}
          {generations.map((g, i) => {
            const step = generations.length > 10 ? 2 : 1;
            if (i % step !== 0 && i !== generations.length - 1) return null;
            return (
              <text
                key={g.generation}
                x={xAt(i)}
                y={H - 8}
                textAnchor="middle"
                className="fill-slate-400 font-mono text-[10px]"
              >
                G{g.generation}
              </text>
            );
          })}

          {/* Selected / hovered generation vertical guide */}
          {activeIdx >= 0 && (
            <line
              x1={xAt(activeIdx)}
              y1={padT}
              x2={xAt(activeIdx)}
              y2={padT + plotH}
              stroke="#94A3B8"
              strokeWidth={1.5}
              strokeDasharray="4 2"
            />
          )}

          {/* Lines per algorithm */}
          {activeKeys.map((k) => {
            const color = DEFAULT_ALGORITHMS[k]?.color || "#334155";
            const pts = generations
              .map((g, idx) => {
                const a = g.algorithms[k];
                if (!a) return null;
                return { x: xAt(idx), y: yAt(extractor(a)), gen: g.generation, val: extractor(a) };
              })
              .filter(Boolean) as { x: number; y: number; gen: number; val: number }[];
            if (pts.length === 0) return null;
            const pathD = pts.map((p, i) => `${i === 0 ? "M" : "L"}${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(" ");
            return (
              <g key={k}>
                <path
                  d={pathD}
                  fill="none"
                  stroke={color}
                  strokeWidth={2.4}
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />
                {pts.map((p) => {
                  const isSel = p.gen === activeGen;
                  return (
                    <circle
                      key={p.gen}
                      cx={p.x}
                      cy={p.y}
                      r={isSel ? 4.5 : 2.8}
                      fill={isSel ? "#ffffff" : color}
                      stroke={color}
                      strokeWidth={isSel ? 2.5 : 1}
                    />
                  );
                })}
              </g>
            );
          })}

          {/* Invisible click/hover columns */}
          {generations.map((g, idx) => {
            const colW = plotW / Math.max(1, generations.length);
            return (
              <rect
                key={g.generation}
                x={xAt(idx) - colW / 2}
                y={padT}
                width={colW}
                height={plotH}
                fill="transparent"
                className="cursor-pointer"
                onMouseEnter={() => setHoverGen(g.generation)}
                onClick={() => onSelectGen?.(g.generation)}
              />
            );
          })}
        </svg>

        {/* Legend with values at activeGen */}
        <div className="mt-2 flex flex-wrap gap-3 border-t border-slate-100 pt-2">
          {activeKeys.map((k) => {
            const info = DEFAULT_ALGORITHMS[k];
            const gRec = activeIdx >= 0 ? generations[activeIdx].algorithms[k] : undefined;
            const val = gRec ? yFormat(extractor(gRec)) : "—";
            return (
              <div key={k} className="flex items-center gap-1.5 text-xs">
                <span
                  className="inline-block h-2.5 w-2.5 rounded-full"
                  style={{ backgroundColor: info?.color || "#334155" }}
                />
                <span className="font-medium text-slate-700">{info?.name || k}:</span>
                <span className="font-mono font-semibold text-slate-900">{val}</span>
              </div>
            );
          })}
        </div>
      </div>
    );
  };

  return (
    <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
      {renderPanel(
        "Population Mean Win Rate (%)",
        "Average evaluation win rate across the active population (click a point to scrub)",
        100,
        (v) => (Number.isInteger(v) ? `${v}%` : `${v.toFixed(1)}%`),
        (a) => a.metrics.mean_win_rate
      )}
      {renderPanel(
        "Mean Trajectory Robustness Score (ē_i^t)",
        "Population-average environmental similarity weighted trajectory score",
        1.0,
        (v) => v.toFixed(3),
        (a) => a.metrics.mean_e_i
      )}
    </div>
  );
}

interface RadarProps {
  primary: number[];
  primaryLabel: string;
  primaryColor?: string;
  secondary?: number[] | null;
  secondaryLabel?: string;
  secondaryColor?: string;
}

export function DualMacroMicroRadar({
  primary,
  primaryLabel,
  primaryColor = "#0284C7",
  secondary = null,
  secondaryLabel = "Champion θ*",
  secondaryColor = "#D97706",
}: RadarProps) {
  const renderRadar = (title: string, indices: number[]) => {
    const size = 280;
    const cx = size / 2;
    const cy = size / 2;
    const R = 92;
    const n = indices.length;

    const pt = (idxPos: number, val: number) => {
      const ang = (Math.PI * 2 * idxPos) / n - Math.PI / 2;
      return {
        x: cx + R * val * Math.cos(ang),
        y: cy + R * val * Math.sin(ang),
        lx: cx + (R + 24) * Math.cos(ang),
        ly: cy + (R + 24) * Math.sin(ang),
      };
    };

    const polyPoints = (vec: number[]) =>
      indices
        .map((geneIdx, pos) => {
          const p = pt(pos, Math.max(0.02, Math.min(1, vec[geneIdx] ?? 0)));
          return `${p.x.toFixed(1)},${p.y.toFixed(1)}`;
        })
        .join(" ");

    return (
      <div className="flex flex-col items-center rounded-xl border border-slate-200 bg-white p-3">
        <h5 className="mb-1 text-xs font-semibold uppercase tracking-wider text-slate-600">
          {title}
        </h5>
        <svg viewBox={`0 0 ${size} ${size}`} className="h-64 w-64 overflow-visible">
          {[0.25, 0.5, 0.75, 1.0].map((ring) => (
            <polygon
              key={ring}
              points={indices
                .map((_, pos) => {
                  const p = pt(pos, ring);
                  return `${p.x.toFixed(1)},${p.y.toFixed(1)}`;
                })
                .join(" ")}
              fill="none"
              stroke="#E2E8F0"
              strokeWidth={1}
            />
          ))}
          {indices.map((geneIdx, pos) => {
            const p = pt(pos, 1.0);
            const meta = DEFAULT_GENE_METADATA[geneIdx];
            return (
              <g key={geneIdx}>
                <line x1={cx} y1={cy} x2={p.x} y2={p.y} stroke="#E2E8F0" strokeWidth={1} />
                <text
                  x={p.lx}
                  y={p.ly}
                  textAnchor="middle"
                  dominantBaseline="middle"
                  className="fill-slate-600 text-[9px] font-medium"
                >
                  {meta?.label.replace(" Unit Pref", "").replace(" Ratio", "") || `w${geneIdx}`}
                </text>
              </g>
            );
          })}
          <polygon
            points={polyPoints(primary)}
            fill={primaryColor}
            fillOpacity={0.18}
            stroke={primaryColor}
            strokeWidth={2.2}
          />
          {secondary && (
            <polygon
              points={polyPoints(secondary)}
              fill={secondaryColor}
              fillOpacity={0.18}
              stroke={secondaryColor}
              strokeWidth={2.2}
              strokeDasharray="4 2"
            />
          )}
        </svg>
      </div>
    );
  };

  return (
    <div className="space-y-2">
      <div className="flex flex-wrap items-center gap-4 text-xs">
        <span className="flex items-center gap-1.5 font-medium text-slate-700">
          <span className="inline-block h-2.5 w-2.5 rounded-sm" style={{ backgroundColor: primaryColor }} />
          {primaryLabel}
        </span>
        {secondary && (
          <span className="flex items-center gap-1.5 font-medium text-slate-700">
            <span className="inline-block h-2.5 w-2.5 rounded-sm" style={{ backgroundColor: secondaryColor }} />
            {secondaryLabel}
          </span>
        )}
      </div>
      <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
        {renderRadar("8 Macro-Economy Genes", MACRO_INDICES)}
        {renderRadar("12 Micro-Combat Genes", MICRO_INDICES)}
      </div>
    </div>
  );
}

export function BlockadeMapPreview({ map }: { map: MapSnapshot }) {
  const w = map.width;
  const h = map.height;
  const cellSize = w <= 8 ? 18 : w <= 16 ? 9 : 4.5;
  const pxW = w * cellSize;
  const pxH = h * cellSize;

  return (
    <div className="rounded-xl border border-slate-200 bg-white p-3">
      <div className="mb-2 flex items-center justify-between gap-2">
        <div>
          <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-700">
            Map Topography ({w}×{h})
          </h4>
          <p className="font-mono text-[11px] text-slate-500">
            {map.progressive
              ? `${map.total_walls} walls (+${map.new_terrain} stone, +${map.new_breakable} breakable)`
              : "Standard open layout"}
          </p>
        </div>
        <span
          className={`rounded-full px-2 py-0.5 font-mono text-[10px] font-semibold ${
            map.bfs_reachable
              ? "bg-emerald-50 text-emerald-700 border border-emerald-200"
              : "bg-rose-50 text-rose-700 border border-rose-200"
          }`}
        >
          BFS: {map.bfs_reachable ? "REACHABLE" : "BLOCKED"}
        </span>
      </div>
      <div className="flex justify-center rounded-lg bg-slate-900 p-2">
        <svg width={pxW} height={pxH} viewBox={`0 0 ${w} ${h}`} className="rounded-sm">
          <rect x={0} y={0} width={w} height={h} fill="#0F172A" />
          {/* Resources */}
          <rect x={0} y={0} width={1} height={1} fill="#10B981" />
          <rect x={0} y={1} width={1} height={1} fill="#10B981" />
          <rect x={w - 1} y={h - 1} width={1} height={1} fill="#10B981" />
          <rect x={w - 1} y={h - 2} width={1} height={1} fill="#10B981" />
          {/* Bases */}
          <rect x={2} y={w === 8 ? 1 : 2} width={1} height={1} fill="#38BDF8" />
          <rect x={w - 3} y={w === 8 ? h - 2 : h - 3} width={1} height={1} fill="#F43F5E" />
          {/* Stone walls */}
          {map.terrain_walls.map(([x, y], idx) => (
            <rect key={`t-${idx}`} x={x} y={y} width={1} height={1} fill="#64748B" />
          ))}
          {/* Breakable barriers */}
          {map.breakable_walls.map(([x, y], idx) => (
            <rect key={`b-${idx}`} x={x} y={y} width={1} height={1} fill="#F59E0B" />
          ))}
        </svg>
      </div>
      {map.progressive && (
        <div className="mt-2 flex flex-wrap justify-center gap-3 text-[10px] text-slate-500">
          <span className="flex items-center gap-1"><span className="h-2 w-2 rounded-xs bg-sky-400" /> P0 Base</span>
          <span className="flex items-center gap-1"><span className="h-2 w-2 rounded-xs bg-rose-500" /> P1 Base</span>
          <span className="flex items-center gap-1"><span className="h-2 w-2 rounded-xs bg-slate-500" /> Stone Wall</span>
          <span className="flex items-center gap-1"><span className="h-2 w-2 rounded-xs bg-amber-500" /> Breakable</span>
        </div>
      )}
    </div>
  );
}
