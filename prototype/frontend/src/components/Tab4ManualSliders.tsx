"use client";

import React, { useState } from "react";
import { CheckCircle2, Dices, Play, RotateCcw, Sliders } from "lucide-react";
import {
  ARENA_BOT_OPTIONS,
  DEFAULT_GENE_METADATA,
  MACRO_INDICES,
  MAP_CATALOG_OPTIONS,
  MICRO_INDICES,
} from "@/lib/api";
import { useStrategyContext } from "@/context/StrategyContext";
import type { ExtractedGene, MatchEndPayload } from "@/types/research";
import { DualMacroMicroRadar } from "@/components/Charts";
import { LiveMatchViewer, launchWatchSession } from "@/components/LiveMatchViewer";

function clamp01(val: number): number {
  if (Number.isNaN(val)) return 0.5;
  return Math.round(Math.max(0, Math.min(1, val)) * 100) / 100;
}

export function Tab4ManualSliders() {
  const { setSyncedStrategy, vectorSource } = useStrategyContext();

  const [vector, setVector] = useState<number[]>(() => Array(20).fill(0.5));
  const [opponentBot, setOpponentBot] = useState("LightRush");
  const [mapSize, setMapSize] = useState("16x16");
  const [watchSessionId, setWatchSessionId] = useState<string | null>(null);
  const [isLaunching, setIsLaunching] = useState(false);
  const [lastMatchResult, setLastMatchResult] = useState<MatchEndPayload | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const buildGenesMetadata = (vec: number[]): ExtractedGene[] =>
    DEFAULT_GENE_METADATA.map((g, idx) => ({
      ...g,
      value: vec[idx],
      evidence: `Manual slider value = ${vec[idx].toFixed(2)} (${g.java_rule})`,
    }));

  const updateGene = (idx: number, raw: number) => {
    const nextVal = clamp01(raw);
    setVector((prev) => {
      const next = [...prev];
      next[idx] = nextVal;
      return next;
    });
  };

  const handleReset = () => {
    setVector(Array(20).fill(0.5));
  };

  const handleRandomize = () => {
    setVector(Array.from({ length: 20 }, () => Math.round(Math.random() * 100) / 100));
  };

  const syncNow = (matchEnd?: MatchEndPayload) => {
    const mapInfo = MAP_CATALOG_OPTIONS.find((m) => m.id === mapSize);
    setSyncedStrategy(vector, "Tab 4: Manual 20D Sliders", {
      title: "Manual 20D Strategy Matrix",
      summary: matchEnd
        ? `Manually tuned 20D vector evaluated vs ${opponentBot} on ${mapInfo?.label || mapSize} (${
            matchEnd.winner === 0 ? "WIN" : matchEnd.winner === 1 ? "LOSS" : "DRAW"
          } in ${matchEnd.cycles} cycles).`
        : `Manually configured 20D vector launched vs ${opponentBot} on ${mapInfo?.label || mapSize}.`,
      opponent: opponentBot,
      map: mapSize,
      winner: matchEnd?.winner,
      cycles: matchEnd?.cycles,
      genes: buildGenesMetadata(vector),
    });
  };

  const handleRunOnMap = async () => {
    setErrorMsg(null);
    setIsLaunching(true);
    setLastMatchResult(null);
    try {
      syncNow();
      const res = await launchWatchSession(vector, { bot: opponentBot }, mapSize, "web");
      if (res.session_id) {
        setWatchSessionId(res.session_id);
      }
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to launch manual strategy match");
    } finally {
      setIsLaunching(false);
    }
  };

  const renderSliderGroup = (title: string, subtitle: string, indices: number[], badgeClass: string) => (
    <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs space-y-3">
      <div className="flex items-center justify-between border-b border-slate-100 pb-2.5">
        <div>
          <h3 className="text-sm font-bold text-slate-900">{title}</h3>
          <p className="text-[11px] text-slate-500">{subtitle}</p>
        </div>
        <span className={`rounded-full border px-2.5 py-0.5 font-mono text-[11px] font-semibold ${badgeClass}`}>
          {indices.length} Genes
        </span>
      </div>

      <div className="space-y-3">
        {indices.map((idx) => {
          const meta = DEFAULT_GENE_METADATA[idx];
          const val = vector[idx];
          return (
            <div
              key={meta.name}
              title={`${meta.label} (${meta.name}) — Java: ${meta.java_rule}`}
              className="rounded-lg border border-slate-100 bg-slate-50/70 p-2.5 hover:border-indigo-200 transition-colors"
            >
              <div className="mb-1.5 flex items-center justify-between gap-2">
                <div className="min-w-0">
                  <div className="flex items-center gap-1.5">
                    <span className="font-mono text-[11px] font-bold text-indigo-700">w{idx}</span>
                    <span className="truncate text-xs font-semibold text-slate-800">{meta.label}</span>
                    <span className="hidden sm:inline font-mono text-[10px] text-slate-400">({meta.name})</span>
                  </div>
                  <p className="truncate font-mono text-[10px] text-slate-500" title={meta.java_rule}>
                    {meta.java_rule}
                  </p>
                </div>

                <input
                  type="number"
                  min={0}
                  max={1}
                  step={0.01}
                  value={val.toFixed(2)}
                  onChange={(e) => updateGene(idx, parseFloat(e.target.value))}
                  className="w-16 shrink-0 rounded border border-slate-200 bg-white px-1.5 py-0.5 text-right font-mono text-xs font-bold text-slate-900 focus:border-indigo-500 focus:outline-none"
                />
              </div>

              <input
                type="range"
                min={0}
                max={1}
                step={0.01}
                value={val}
                onChange={(e) => updateGene(idx, parseFloat(e.target.value))}
                className="h-1.5 w-full cursor-pointer accent-indigo-600"
              />
            </div>
          );
        })}
      </div>
    </div>
  );

  return (
    <div className="space-y-5">
      {/* Header & Controls */}
      <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-3">
          <div className="flex items-center gap-2.5">
            <Sliders className="h-5 w-5 text-indigo-600" />
            <div>
              <h2 className="text-base font-bold text-slate-900">
                Tab 4 · Direct 20-Dimensional Strategy Tuning (8 Macro + 12 Micro)
              </h2>
              <p className="text-xs text-slate-500">
                Tune the exact normalized gene vector θ ∈ [0, 1]²⁰ matching{" "}
                <code className="font-mono text-slate-700">Codes/SEM7_ERv2.py</code> &{" "}
                <code className="font-mono text-slate-700">EvolvedBrainAI.java</code>, then execute live on microRTS and auto-sync to Tab 5.
              </p>
            </div>
          </div>

          {vectorSource === "Tab 4: Manual 20D Sliders" && (
            <span className="inline-flex items-center gap-1.5 rounded-full border border-emerald-200 bg-emerald-50 px-3 py-1 text-xs font-semibold text-emerald-800">
              <CheckCircle2 className="h-3.5 w-3.5" />
              Auto-Synced to Tab 5
            </span>
          )}
        </div>

        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-5 items-end">
          <div>
            <label className="mb-1 block text-xs font-semibold text-slate-700">Opponent Bot</label>
            <select
              value={opponentBot}
              onChange={(e) => setOpponentBot(e.target.value)}
              className="w-full rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs text-slate-800"
            >
              {ARENA_BOT_OPTIONS.map((bot) => (
                <option key={bot} value={bot}>
                  {bot}
                </option>
              ))}
            </select>
          </div>

          <div>
            <label className="mb-1 block text-xs font-semibold text-slate-700">Map Selection</label>
            <select
              value={mapSize}
              onChange={(e) => setMapSize(e.target.value)}
              className="w-full rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs text-slate-800"
            >
              {MAP_CATALOG_OPTIONS.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.label}
                </option>
              ))}
            </select>
          </div>

          <button
            type="button"
            onClick={handleReset}
            className="flex items-center justify-center gap-1.5 rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-xs font-semibold text-slate-700 hover:bg-slate-100"
          >
            <RotateCcw className="h-3.5 w-3.5" />
            Reset to 0.50
          </button>

          <button
            type="button"
            onClick={handleRandomize}
            className="flex items-center justify-center gap-1.5 rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-xs font-semibold text-slate-700 hover:bg-slate-100"
          >
            <Dices className="h-3.5 w-3.5" />
            Randomize
          </button>

          <button
            type="button"
            onClick={handleRunOnMap}
            disabled={isLaunching}
            className="flex items-center justify-center gap-1.5 rounded-lg bg-indigo-600 px-4 py-2 text-xs font-semibold text-white shadow-xs hover:bg-indigo-700 disabled:opacity-60"
          >
            <Play className="h-3.5 w-3.5" />
            {isLaunching ? "Launching..." : "Run Strategy on Map & Sync"}
          </button>
        </div>

        {errorMsg && (
          <div className="rounded-lg border border-rose-200 bg-rose-50 px-3 py-2 text-xs text-rose-700">
            {errorMsg}
          </div>
        )}
      </div>

      {/* 8 Macro + 12 Micro Interactive Sliders */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
        <div className="lg:col-span-5">
          {renderSliderGroup(
            "Macro-Economy Parameters",
            "Worker saturation, expansion & production timing (SEM7_ERv2 MACRO_INDICES)",
            MACRO_INDICES,
            "border-indigo-200 bg-indigo-50 text-indigo-700"
          )}
        </div>
        <div className="lg:col-span-7">
          {renderSliderGroup(
            "Micro-Combat Parameters",
            "Unit preferences, aggression, defense perimeter & targeting (MICRO_INDICES)",
            MICRO_INDICES,
            "border-teal-200 bg-teal-50 text-teal-700"
          )}
        </div>
      </div>

      {/* Live Map Execution + Radar Visualization */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
        <div className="lg:col-span-6">
          <LiveMatchViewer
            title={`Live Map Execution (${mapSize})`}
            p0Label="Manual θ (Blue)"
            p1Label={`${opponentBot} (Red)`}
            sessionId={watchSessionId}
            onMatchEnd={(res) => {
              setLastMatchResult(res);
              syncNow(res);
            }}
            onLaunchSwingWindow={() =>
              launchWatchSession(vector, { bot: opponentBot }, mapSize, "gui").then(() => undefined)
            }
          />
        </div>

        <div className="lg:col-span-6 space-y-4">
          <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs space-y-3">
            <div className="flex items-center justify-between">
              <h3 className="text-sm font-bold text-slate-900">Live 20D Fingerprint Preview</h3>
              {lastMatchResult && (
                <span
                  className={`rounded-full px-2.5 py-0.5 text-xs font-bold ${
                    lastMatchResult.winner === 0
                      ? "bg-emerald-50 text-emerald-700 border border-emerald-200"
                      : lastMatchResult.winner === 1
                      ? "bg-rose-50 text-rose-700 border border-rose-200"
                      : "bg-amber-50 text-amber-700 border border-amber-200"
                  }`}
                >
                  {lastMatchResult.winner === 0
                    ? "Manual Strategy Won"
                    : lastMatchResult.winner === 1
                    ? `${opponentBot} Won`
                    : "Draw"}{" "}
                  ({lastMatchResult.cycles} cycles)
                </span>
              )}
            </div>

            <DualMacroMicroRadar
              primary={vector}
              primaryLabel="θ_manual (Current Slider Vector)"
              primaryColor="#4F46E5"
            />

            <div className="rounded-lg bg-slate-50 p-2.5">
              <div className="mb-1 text-[10px] font-semibold uppercase tracking-wider text-slate-500">
                Exact 20D Strategy Array (w0..w19)
              </div>
              <div className="font-mono text-[11px] leading-relaxed text-slate-700 break-all">
                [{vector.map((v) => v.toFixed(2)).join(", ")}]
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
