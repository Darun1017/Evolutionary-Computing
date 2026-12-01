"use client";

import React, { useEffect, useRef, useState } from "react";
import { Activity, CheckCircle2, Flag, Gamepad2, Play, Square } from "lucide-react";
import {
  API_BASE,
  ARENA_BOT_OPTIONS,
  MACRO_INDICES,
  MAP_CATALOG_OPTIONS,
  MICRO_INDICES,
  finishHumanMatch,
  startHumanMatch,
  stopHumanMatch,
} from "@/lib/api";
import { useStrategyContext } from "@/context/StrategyContext";
import type { HumanMatchResult } from "@/types/research";
import { DualMacroMicroRadar } from "@/components/Charts";

interface LiveTick {
  cycle: number;
  p0_res: number;
  workers: number;
  barracks: number;
  light: number;
  heavy: number;
  ranged: number;
}

export function Tab2HumanArena() {
  const { setSyncedStrategy, vectorSource } = useStrategyContext();

  const [opponentBot, setOpponentBot] = useState("LightRush");
  const [mapSize, setMapSize] = useState("16x16");

  const [sessionId, setSessionId] = useState<string | null>(null);
  const [isRunning, setIsRunning] = useState(false);
  const [liveTick, setLiveTick] = useState<LiveTick | null>(null);
  const [matchResult, setMatchResult] = useState<HumanMatchResult | null>(null);
  const [statusMsg, setStatusMsg] = useState(
    "Configure Opponent Bot & Map, then click Launch Interactive Human Match to open the Java HumanRTS Swing Arena."
  );
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const esRef = useRef<EventSource | null>(null);

  useEffect(() => {
    return () => {
      esRef.current?.close();
    };
  }, []);

  const handleLaunchMatch = async () => {
    setErrorMsg(null);
    esRef.current?.close();
    setMatchResult(null);
    setLiveTick(null);
    setIsRunning(true);
    setStatusMsg("Launching Java HumanRTS Swing window...");

    try {
      const res = await startHumanMatch({
        opponent_bot: opponentBot,
        map_size: mapSize,
        max_cycles: 8000,
      });
      setSessionId(res.session_id);

      const es = new EventSource(
        `${API_BASE}/api/human-match/${encodeURIComponent(res.session_id)}/stream`
      );
      esRef.current = es;

      es.addEventListener("ready", () => {
        setStatusMsg(
          `Java HumanRTS window open! Play manually vs ${opponentBot} on ${mapSize}, then click "Finish & Export Strategy" inside the game window.`
        );
      });

      es.addEventListener("tick", (ev) => {
        const tick: LiveTick = JSON.parse((ev as MessageEvent).data);
        setLiveTick(tick);
      });

      es.addEventListener("complete", (ev) => {
        const result: HumanMatchResult = JSON.parse((ev as MessageEvent).data);
        setMatchResult(result);
        setIsRunning(false);
        setStatusMsg(
          `Match complete (${result.cycles} cycles). Extracted 20D strategy vector auto-synced to Tab 5!`
        );
        setSyncedStrategy(result.vector, "Tab 2: Human RTS Gameplay", {
          title: result.archetype,
          opponent: result.opponent,
          map: result.map,
          winner: result.winner,
          cycles: result.cycles,
          genes: result.genes,
        });
        es.close();
      });

      es.addEventListener("closed", () => {
        setIsRunning(false);
        es.close();
      });

      es.addEventListener("error", () => {
        setIsRunning(false);
        es.close();
      });
    } catch (err) {
      setIsRunning(false);
      setErrorMsg(err instanceof Error ? err.message : "Failed to start HumanRTS match");
    }
  };

  const handleFinishRemote = async () => {
    if (!sessionId) return;
    await finishHumanMatch(sessionId);
  };

  const handleStop = async () => {
    if (sessionId) {
      await stopHumanMatch(sessionId);
    }
    esRef.current?.close();
    setIsRunning(false);
    setStatusMsg("Match stopped.");
  };

  return (
    <div className="space-y-5">
      {/* Configuration Header — Strictly NO Presets, NO Macro Toggles, NO Sliders */}
      <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-3">
          <div className="flex items-center gap-2.5">
            <Gamepad2 className="h-5 w-5 text-indigo-600" />
            <div>
              <h2 className="text-base font-bold text-slate-900">
                Tab 2 · Genuine Human RTS Arena (Java Swing GUI)
              </h2>
              <p className="text-xs text-slate-500">
                Play microRTS manually with full RTS controls (drag-box, Shift+click, double-click type select, Ctrl+1..5 groups, queues, rally points, Attack-Move, Hold, Patrol, Pause). Your playstyle is logged and normalized into θ_human ∈ [0, 1]²⁰.
              </p>
            </div>
          </div>
          {vectorSource === "Tab 2: Human RTS Gameplay" && matchResult && (
            <span className="inline-flex items-center gap-1.5 rounded-full border border-emerald-200 bg-emerald-50 px-3 py-1 text-xs font-semibold text-emerald-800">
              <CheckCircle2 className="h-3.5 w-3.5" />
              Auto-Synced to Tab 5
            </span>
          )}
        </div>

        <div className="grid grid-cols-1 gap-3 sm:grid-cols-3 items-end">
          <label className="block space-y-1">
            <span className="text-xs font-semibold text-slate-700">Opponent Bot</span>
            <select
              value={opponentBot}
              onChange={(e) => setOpponentBot(e.target.value)}
              disabled={isRunning}
              className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs font-medium text-slate-800"
            >
              {ARENA_BOT_OPTIONS.map((b) => (
                <option key={b} value={b}>
                  {b}
                </option>
              ))}
            </select>
          </label>

          <label className="block space-y-1">
            <span className="text-xs font-semibold text-slate-700">Map</span>
            <select
              value={mapSize}
              onChange={(e) => setMapSize(e.target.value)}
              disabled={isRunning}
              className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs font-medium text-slate-800"
            >
              {MAP_CATALOG_OPTIONS.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.label}
                </option>
              ))}
            </select>
          </label>

          <div className="flex gap-2">
            {!isRunning ? (
              <button
                type="button"
                onClick={handleLaunchMatch}
                className="flex-1 inline-flex items-center justify-center gap-2 rounded-lg bg-indigo-600 px-4 py-2 text-xs font-bold text-white shadow-xs hover:bg-indigo-700"
              >
                <Play className="h-3.5 w-3.5" />
                Launch Interactive Human Match
              </button>
            ) : (
              <>
                <button
                  type="button"
                  onClick={handleFinishRemote}
                  className="flex-1 inline-flex items-center justify-center gap-1.5 rounded-lg bg-emerald-600 px-3 py-2 text-xs font-bold text-white hover:bg-emerald-700"
                >
                  <Flag className="h-3.5 w-3.5" />
                  Finish & Extract
                </button>
                <button
                  type="button"
                  onClick={handleStop}
                  className="inline-flex items-center justify-center rounded-lg bg-rose-600 px-3 py-2 text-xs font-bold text-white hover:bg-rose-700"
                >
                  <Square className="h-3.5 w-3.5" />
                </button>
              </>
            )}
          </div>
        </div>

        <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-xs">
          <div className="flex items-center gap-2 text-slate-700">
            <Activity className={`h-3.5 w-3.5 ${isRunning ? "animate-pulse text-emerald-600" : "text-slate-400"}`} />
            <span className="font-medium">{statusMsg}</span>
          </div>
          {errorMsg && <span className="font-semibold text-rose-600">{errorMsg}</span>}
        </div>
      </div>

      {/* Live Match Telemetry Monitor & Controls Reference */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs space-y-3">
          <h3 className="text-sm font-semibold text-slate-900">Live Human Match Telemetry</h3>
          <div className="grid grid-cols-3 gap-2 text-xs">
            <div className="rounded-lg border border-slate-200 bg-slate-50 p-2.5">
              <div className="text-[11px] text-slate-500">Cycle</div>
              <div className="font-mono text-lg font-bold text-slate-900">{liveTick?.cycle ?? matchResult?.cycles ?? 0}</div>
            </div>
            <div className="rounded-lg border border-slate-200 bg-slate-50 p-2.5">
              <div className="text-[11px] text-slate-500">Resources</div>
              <div className="font-mono text-lg font-bold text-emerald-700">{liveTick?.p0_res ?? "—"}</div>
            </div>
            <div className="rounded-lg border border-slate-200 bg-slate-50 p-2.5">
              <div className="text-[11px] text-slate-500">Workers / Bar</div>
              <div className="font-mono text-lg font-bold text-slate-900">
                {liveTick ? `${liveTick.workers} / ${liveTick.barracks}` : matchResult ? `${matchResult.summary.workers_built} / ${matchResult.summary.barracks_built}` : "0 / 0"}
              </div>
            </div>
          </div>
          <div className="grid grid-cols-3 gap-2 text-xs">
            <div className="rounded-lg border border-slate-200 bg-slate-50 p-2">
              <span className="text-slate-500">Light Built:</span>{" "}
              <strong className="font-mono">{liveTick?.light ?? matchResult?.summary.unit_mix.Light ?? 0}</strong>
            </div>
            <div className="rounded-lg border border-slate-200 bg-slate-50 p-2">
              <span className="text-slate-500">Heavy Built:</span>{" "}
              <strong className="font-mono">{liveTick?.heavy ?? matchResult?.summary.unit_mix.Heavy ?? 0}</strong>
            </div>
            <div className="rounded-lg border border-slate-200 bg-slate-50 p-2">
              <span className="text-slate-500">Ranged Built:</span>{" "}
              <strong className="font-mono">{liveTick?.ranged ?? matchResult?.summary.unit_mix.Ranged ?? 0}</strong>
            </div>
          </div>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs space-y-2">
          <h3 className="text-sm font-semibold text-slate-900">Java HumanRTS Controls Cheat Sheet</h3>
          <div className="grid grid-cols-2 gap-x-4 gap-y-1 text-xs text-slate-600">
            <div><strong className="text-slate-800">Left-Drag / Click:</strong> Box select / select</div>
            <div><strong className="text-slate-800">Shift + Click:</strong> Toggle unit selection</div>
            <div><strong className="text-slate-800">Double-Click:</strong> Select all of same type</div>
            <div><strong className="text-slate-800">Ctrl+1..5 / 1..5:</strong> Save / recall group</div>
            <div><strong className="text-slate-800">Right-Click:</strong> Move / Attack / Harvest / Rally</div>
            <div><strong className="text-slate-800">A + Click:</strong> Attack-Move (auto-retarget)</div>
            <div><strong className="text-slate-800">B / K + Click:</strong> Build Base (10) / Barracks (5)</div>
            <div><strong className="text-slate-800">W / L / H / R:</strong> Queue unit (up to 5)</div>
            <div><strong className="text-slate-800">P / H / S:</strong> Patrol / Hold / Stop</div>
            <div><strong className="text-slate-800">Space / 0.5x–2x:</strong> Tactical Pause & Speed</div>
          </div>
        </div>
      </div>

      {/* Extracted 20D Strategy Vector Output */}
      {matchResult && (
        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-3">
            <div>
              <div className="flex items-center gap-2">
                <h3 className="text-sm font-bold text-slate-900">
                  Extracted Human 20D Strategy Vector (θ_human ∈ [0, 1]²⁰)
                </h3>
                <span className="rounded-full bg-indigo-50 px-2.5 py-0.5 text-xs font-semibold text-indigo-800 border border-indigo-200">
                  {matchResult.archetype}
                </span>
              </div>
              <p className="text-xs text-slate-500">
                Match vs {matchResult.opponent} ended in {matchResult.cycles} cycles (
                {matchResult.winner === 0 ? "Human Victory" : matchResult.winner === 1 ? "Bot Victory" : "Draw / Exported"}) · Automatically synced to Tab 5.
              </p>
            </div>
          </div>

          <DualMacroMicroRadar
            primary={matchResult.vector}
            primaryLabel={`θ_human (${matchResult.archetype})`}
            primaryColor="#4F46E5"
          />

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
                    const g = matchResult.genes[idx];
                    return (
                      <div key={idx} className="px-3 py-2 text-xs space-y-1">
                        <div className="flex items-center justify-between">
                          <div>
                            <span className="font-mono font-bold text-slate-500 mr-1.5">w{idx}</span>
                            <span className="font-semibold text-slate-900">{g.label}</span>
                            <span className="ml-2 text-[11px] text-slate-500">({g.evidence})</span>
                          </div>
                          <span className="font-mono font-bold text-indigo-700">{g.value.toFixed(4)}</span>
                        </div>
                        <div className="h-1.5 w-full rounded-full bg-slate-100 overflow-hidden">
                          <div className="h-full bg-indigo-600 rounded-full" style={{ width: `${Math.round(g.value * 100)}%` }} />
                        </div>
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
