"use client";

import React, { useEffect, useRef, useState } from "react";
import {
  ArrowRight,
  Check,
  Copy,
  Download,
  Flag,
  Gamepad2,
  Monitor,
  Play,
  Sliders,
  Square,
} from "lucide-react";
import {
  DEFAULT_GENE_METADATA,
  MACRO_INDICES,
  MICRO_INDICES,
  WS_BASE,
  startArenaSession,
  stopArenaSession,
} from "@/lib/api";
import type {
  ArenaState,
  ExtractedStrategy,
  MatchEndPayload,
} from "@/types/research";
import { MicroRTSCanvas } from "@/components/MicroRTSCanvas";
import { DualMacroMicroRadar } from "@/components/Charts";

interface Tab2Props {
  onSendToTab3: (theta: number[], sourceLabel: string) => void;
}

const ARENA_BOTS = [
  "LightRush",
  "WorkerRush",
  "HeavyDefense",
  "RangedRush",
  "EconomyMilitaryRush",
  "EconomyRush",
  "WorkerRushPlusPlus",
];

export function Tab2EvaluatorArena({ onSendToTab3 }: Tab2Props) {
  const [opponentBot, setOpponentBot] = useState("LightRush");
  const [mapSize, setMapSize] = useState<"8x8" | "16x16">("8x8");
  const [playMode, setPlayMode] = useState<"web" | "gui">("web");

  const [sessionId, setSessionId] = useState<string | null>(null);
  const [isPlaying, setIsPlaying] = useState(false);
  const [arenaState, setArenaState] = useState<ArenaState | null>(null);
  const [matchResult, setMatchResult] = useState<MatchEndPayload | null>(null);

  const [extractedVector, setExtractedVector] = useState<number[] | null>(null);
  const [extractedMeta, setExtractedMeta] = useState<ExtractedStrategy | null>(null);
  const [showSliders, setShowSliders] = useState(false);
  const [copied, setCopied] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const wsRef = useRef<WebSocket | null>(null);

  useEffect(() => {
    return () => {
      wsRef.current?.close();
    };
  }, []);

  const handleLaunchMatch = async () => {
    setErrorMsg(null);
    wsRef.current?.close();
    setMatchResult(null);
    setArenaState(null);
    setExtractedVector(null);
    setExtractedMeta(null);
    setIsPlaying(true);

    try {
      const res = await startArenaSession({
        mode: playMode,
        opponent_bot: opponentBot,
        map_size: mapSize,
        max_cycles: 4500,
        period_ms: 95,
      });
      setSessionId(res.session_id);

      const ws = new WebSocket(`${WS_BASE}/ws/arena/${encodeURIComponent(res.session_id)}`);
      wsRef.current = ws;

      ws.onmessage = (ev) => {
        try {
          const msg = JSON.parse(ev.data);
          if (msg.type === "state") {
            const st: ArenaState = msg.data;
            setArenaState(st);
            if (st.theta_preview) {
              setExtractedVector(st.theta_preview);
            }
          } else if (msg.type === "match_end") {
            const endData: MatchEndPayload = msg.data;
            setMatchResult(endData);
            setArenaState(endData.final_state);
            setExtractedMeta(endData.extracted);
            setExtractedVector(endData.extracted.vector);
            setIsPlaying(false);
          } else if (msg.type === "closed") {
            setIsPlaying(false);
          } else if (msg.type === "error") {
            setErrorMsg(msg.message || "Arena bridge error");
            setIsPlaying(false);
          }
        } catch {
          // ignore malformed frames
        }
      };

      ws.onerror = () => {
        setErrorMsg("WebSocket connection failed. Ensure FastAPI backend is running on port 8000.");
        setIsPlaying(false);
      };
    } catch (err) {
      setIsPlaying(false);
      setErrorMsg(err instanceof Error ? err.message : "Failed to launch arena");
    }
  };

  const sendCommand = (cmd: string) => {
    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify({ command: cmd }));
    }
  };

  const handleFinishEarly = () => {
    sendCommand("FINISH");
  };

  const handleForceStop = async () => {
    if (sessionId) {
      await stopArenaSession(sessionId);
    }
    wsRef.current?.close();
    setIsPlaying(false);
  };

  const handleCopyJson = () => {
    if (!extractedVector) return;
    const payload = {
      archetype: extractedMeta?.archetype || arenaState?.archetype_preview || "Human Evaluator",
      opponent_bot: opponentBot,
      map_size: mapSize,
      theta_evaluator: extractedVector,
    };
    navigator.clipboard.writeText(JSON.stringify(payload, null, 2));
    setCopied(true);
    setTimeout(() => setCopied(false), 1800);
  };

  const handleExportJson = () => {
    if (!extractedVector) return;
    const payload = {
      archetype: extractedMeta?.archetype || arenaState?.archetype_preview || "Human Evaluator",
      opponent_bot: opponentBot,
      map_size: mapSize,
      theta_evaluator: extractedVector,
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `evaluator_strategy_${mapSize}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const telem = arenaState?.telemetry;
  const totalMil = (telem?.light_built || 0) + (telem?.heavy_built || 0) + (telem?.ranged_built || 0);
  const pct = (n: number) => (totalMil > 0 ? `${Math.round((n / totalMil) * 100)}%` : "0%");

  return (
    <div className="space-y-5">
      {/* Match Setup Controls */}
      <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-3">
          <div>
            <h2 className="text-base font-bold text-slate-900">
              Evaluator Arena — Invigilator vs. microRTS Bot
            </h2>
            <p className="text-xs text-slate-500">
              Play a quick 60-second match via the interactive 2D grid or native Java Swing GUI. Every action is logged and normalized into θ_evaluator ∈ [0, 1]²⁰.
            </p>
          </div>
          {matchResult && (
            <span
              className={`rounded-full px-3 py-1 font-mono text-xs font-bold ${
                matchResult.winner === 0
                  ? "bg-emerald-100 text-emerald-800"
                  : matchResult.winner === 1
                  ? "bg-rose-100 text-rose-800"
                  : "bg-amber-100 text-amber-800"
              }`}
            >
              {matchResult.winner === 0
                ? "EVALUATOR VICTORY"
                : matchResult.winner === 1
                ? `${opponentBot.toUpperCase()} VICTORY`
                : "MATCH CONCLUDED / DRAW"} ({matchResult.cycles} cycles)
            </span>
          )}
        </div>

        <div className="grid grid-cols-1 gap-3 sm:grid-cols-4 items-end">
          <label className="block space-y-1">
            <span className="text-xs font-semibold text-slate-700">Opponent Bot</span>
            <select
              value={opponentBot}
              onChange={(e) => setOpponentBot(e.target.value)}
              disabled={isPlaying}
              className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-2 text-xs font-medium text-slate-800"
            >
              {ARENA_BOTS.map((b) => (
                <option key={b} value={b}>
                  {b}
                </option>
              ))}
            </select>
          </label>

          <label className="block space-y-1">
            <span className="text-xs font-semibold text-slate-700">Map Size (Quick Match)</span>
            <select
              value={mapSize}
              onChange={(e) => setMapSize(e.target.value as "8x8" | "16x16")}
              disabled={isPlaying}
              className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-2 text-xs font-medium text-slate-800"
            >
              <option value="8x8">8×8 Rapid Skirmish (~45s)</option>
              <option value="16x16">16×16 Tactical Arena (~75s)</option>
            </select>
          </label>

          <div className="space-y-1">
            <span className="block text-xs font-semibold text-slate-700">Play Interface</span>
            <div className="inline-flex w-full rounded-lg border border-slate-300 bg-slate-50 p-0.5 text-xs">
              <button
                type="button"
                disabled={isPlaying}
                onClick={() => setPlayMode("web")}
                className={`flex-1 flex items-center justify-center gap-1 rounded-md py-1.5 font-semibold ${
                  playMode === "web" ? "bg-white text-slate-900 shadow-xs" : "text-slate-600"
                }`}
              >
                <Gamepad2 className="h-3.5 w-3.5" />
                Browser 2D
              </button>
              <button
                type="button"
                disabled={isPlaying}
                onClick={() => setPlayMode("gui")}
                className={`flex-1 flex items-center justify-center gap-1 rounded-md py-1.5 font-semibold ${
                  playMode === "gui" ? "bg-white text-slate-900 shadow-xs" : "text-slate-600"
                }`}
              >
                <Monitor className="h-3.5 w-3.5" />
                Java Swing GUI
              </button>
            </div>
          </div>

          <div className="flex gap-2">
            {!isPlaying ? (
              <button
                type="button"
                onClick={handleLaunchMatch}
                className="flex-1 inline-flex items-center justify-center gap-2 rounded-lg bg-indigo-600 px-4 py-2 text-xs font-semibold text-white hover:bg-indigo-700 shadow-xs"
              >
                <Play className="h-3.5 w-3.5" />
                Launch Match
              </button>
            ) : (
              <>
                <button
                  type="button"
                  onClick={handleFinishEarly}
                  className="flex-1 inline-flex items-center justify-center gap-1.5 rounded-lg bg-emerald-600 px-3 py-2 text-xs font-semibold text-white hover:bg-emerald-700"
                >
                  <Flag className="h-3.5 w-3.5" />
                  Finish & Extract
                </button>
                <button
                  type="button"
                  onClick={handleForceStop}
                  className="inline-flex items-center justify-center rounded-lg bg-rose-600 px-3 py-2 text-xs font-semibold text-white hover:bg-rose-700"
                  title="Stop match"
                >
                  <Square className="h-3.5 w-3.5" />
                </button>
              </>
            )}
          </div>
        </div>

        {errorMsg && (
          <div className="rounded-lg border border-rose-200 bg-rose-50 px-3 py-2 text-xs font-medium text-rose-700">
            {errorMsg}
          </div>
        )}
      </div>

      {/* Arena Board + Live Action Telemetry Feed */}
      <div className="grid grid-cols-1 gap-4 xl:grid-cols-3">
        <div className="xl:col-span-2 rounded-xl border border-slate-200 bg-white p-4 shadow-xs space-y-3">
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-semibold text-slate-900">
              {playMode === "gui" && isPlaying
                ? "Java Swing Window Active (Live Synced Telemetry)"
                : "Playable Java microRTS Arena (Player 0 Blue vs Bot Red)"}
            </h3>
            {arenaState?.archetype_preview && (
              <span className="rounded-full bg-indigo-50 px-2.5 py-0.5 text-[11px] font-semibold text-indigo-700 border border-indigo-200">
                Live Archetype: {arenaState.archetype_preview}
              </span>
            )}
          </div>

          <MicroRTSCanvas
            state={arenaState}
            interactive={playMode === "web" && isPlaying}
            onSendCommand={sendCommand}
          />
        </div>

        {/* Live Action Feed */}
        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs flex flex-col justify-between space-y-3">
          <div className="space-y-3">
            <h3 className="text-sm font-semibold text-slate-900">
              Live Behavior Telemetry Detector
            </h3>

            <div className="grid grid-cols-2 gap-2 text-xs">
              <div className="rounded-lg bg-slate-50 p-2 border border-slate-200">
                <div className="text-[11px] text-slate-500">Workers Built / Peak</div>
                <div className="font-mono text-sm font-bold text-slate-900">
                  {telem?.workers_built ?? 0} / {telem?.peak_workers ?? 1}
                </div>
              </div>
              <div className="rounded-lg bg-slate-50 p-2 border border-slate-200">
                <div className="text-[11px] text-slate-500">Barracks Timing</div>
                <div className="font-mono text-sm font-bold text-slate-900">
                  {telem && telem.first_barracks_cycle >= 0
                    ? `Cycle ${telem.first_barracks_cycle}`
                    : "Not built"}
                </div>
              </div>
              <div className="rounded-lg bg-slate-50 p-2 border border-slate-200">
                <div className="text-[11px] text-slate-500">First Attack Timing</div>
                <div className="font-mono text-sm font-bold text-slate-900">
                  {telem && telem.first_attack_cycle >= 0
                    ? `Cycle ${telem.first_attack_cycle}`
                    : "Pending"}
                </div>
              </div>
              <div className="rounded-lg bg-slate-50 p-2 border border-slate-200">
                <div className="text-[11px] text-slate-500">Army Unit Mix</div>
                <div className="font-mono text-[11px] font-bold text-slate-900">
                  {totalMil > 0
                    ? `${pct(telem?.light_built || 0)} L / ${pct(telem?.heavy_built || 0)} H / ${pct(telem?.ranged_built || 0)} R`
                    : "No mil trained"}
                </div>
              </div>
            </div>

            <div>
              <div className="mb-1 text-xs font-semibold text-slate-700">Detected Action Feed</div>
              <div className="h-60 overflow-y-auto rounded-lg border border-slate-200 bg-slate-950 p-2.5 font-mono text-[11px] text-emerald-300 space-y-1">
                {(!telem || telem.events.length === 0) && (
                  <div className="text-slate-500">Waiting for player actions...</div>
                )}
                {telem?.events
                  .slice()
                  .reverse()
                  .map((ev, i) => (
                    <div key={i} className="leading-snug">
                      {ev}
                    </div>
                  ))}
              </div>
            </div>
          </div>
        </div>
      </div>

      {/* Strategy Vector Extraction Output */}
      {extractedVector && (
        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-100 pb-3">
            <div>
              <div className="flex items-center gap-2">
                <h3 className="text-sm font-bold text-slate-900">
                  Extracted 20-Dimensional Evaluator Strategy Vector (θ_evaluator)
                </h3>
                <span className="rounded-full bg-sky-50 px-2.5 py-0.5 text-xs font-semibold text-sky-800 border border-sky-200">
                  {extractedMeta?.archetype || arenaState?.archetype_preview || "Live Profile"}
                </span>
              </div>
              <p className="text-xs text-slate-500">
                Normalized into [0, 1]²⁰ matching EvolvedBrainAI.java parameter thresholds.
              </p>
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                onClick={() => setShowSliders((s) => !s)}
                className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-semibold text-slate-700 hover:bg-slate-50"
              >
                <Sliders className="h-3.5 w-3.5" />
                {showSliders ? "Hide Fine-Tune Sliders" : "Fine-Tune Genes"}
              </button>
              <button
                type="button"
                onClick={handleCopyJson}
                className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-semibold text-slate-700 hover:bg-slate-50"
              >
                {copied ? <Check className="h-3.5 w-3.5 text-emerald-600" /> : <Copy className="h-3.5 w-3.5" />}
                {copied ? "Copied JSON" : "Copy JSON"}
              </button>
              <button
                type="button"
                onClick={handleExportJson}
                className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-semibold text-slate-700 hover:bg-slate-50"
              >
                <Download className="h-3.5 w-3.5" />
                Export JSON
              </button>
              <button
                type="button"
                onClick={() =>
                  onSendToTab3(
                    extractedVector,
                    `Captured vs ${opponentBot} (${mapSize}) — ${
                      extractedMeta?.archetype || arenaState?.archetype_preview || "Human"
                    }`
                  )
                }
                className="inline-flex items-center gap-2 rounded-lg bg-amber-600 px-4 py-2 text-xs font-bold text-white shadow-xs hover:bg-amber-700 transition"
              >
                Send Strategy to Tab 3 (Train & Battle AI)
                <ArrowRight className="h-3.5 w-3.5" />
              </button>
            </div>
          </div>

          <DualMacroMicroRadar
            primary={extractedVector}
            primaryLabel="Evaluator Strategy (θ_evaluator)"
            primaryColor="#0284C7"
          />

          {/* Numerical 20-Gene Breakdown + Optional Sliders */}
          <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
            {[
              { title: "8 Macro-Economy Genes", indices: MACRO_INDICES },
              { title: "12 Micro-Combat Genes", indices: MICRO_INDICES },
            ].map((grp) => (
              <div key={grp.title} className="rounded-lg border border-slate-200 overflow-hidden">
                <div className="bg-slate-50 px-3 py-2 text-xs font-semibold text-slate-700 border-b border-slate-200">
                  {grp.title}
                </div>
                <div className="divide-y divide-slate-100">
                  {grp.indices.map((idx) => {
                    const meta = DEFAULT_GENE_METADATA[idx];
                    const val = extractedVector[idx] ?? 0;
                    const ev = extractedMeta?.genes?.[idx]?.evidence;
                    return (
                      <div key={idx} className="px-3 py-2 text-xs space-y-1">
                        <div className="flex items-center justify-between gap-2">
                          <div>
                            <span className="font-mono text-[11px] font-bold text-slate-500 mr-1.5">
                              w{idx}
                            </span>
                            <span className="font-semibold text-slate-900">{meta.label}</span>
                            {ev && <span className="ml-2 text-[11px] text-slate-500">({ev})</span>}
                          </div>
                          <span className="font-mono font-bold text-sky-700">{val.toFixed(4)}</span>
                        </div>
                        {showSliders ? (
                          <input
                            type="range"
                            min={0}
                            max={1}
                            step={0.01}
                            value={val}
                            onChange={(e) => {
                              const next = [...extractedVector];
                              next[idx] = Number(e.target.value);
                              setExtractedVector(next);
                            }}
                            className="w-full accent-sky-600"
                          />
                        ) : (
                          <div className="h-1.5 w-full rounded-full bg-slate-100 overflow-hidden">
                            <div
                              className="h-full bg-sky-600 rounded-full"
                              style={{ width: `${Math.round(val * 100)}%` }}
                            />
                          </div>
                        )}
                      </div>
                    );
                  })}
                </div>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
