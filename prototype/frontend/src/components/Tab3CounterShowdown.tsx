"use client";

import React, { useEffect, useRef, useState } from "react";
import {
  Activity,
  Award,
  Eye,
  Monitor,
  Square,
  Swords,
} from "lucide-react";
import {
  API_BASE,
  DEFAULT_ALGORITHMS,
  DEFAULT_GENE_METADATA,
  WS_BASE,
  startCounterEvolution,
  stopArenaSession,
  stopCounterEvolution,
  watchShowdownMatch,
} from "@/lib/api";
import type {
  ArenaState,
  CounterEvolutionDoc,
  CounterGenEntry,
} from "@/types/research";
import { DualMacroMicroRadar } from "@/components/Charts";
import { MicroRTSCanvas } from "@/components/MicroRTSCanvas";

interface Tab3Props {
  evaluatorVector: number[] | null;
  evaluatorSourceLabel: string;
  onUpdateEvaluatorVector: (vec: number[]) => void;
}

const PRESET_VECTORS: Record<string, { label: string; vec: number[] }> = {
  light_rush: {
    label: "Preset: Aggressive Light Rush",
    vec: [0.35, 0.25, 0.80, 0.85, 0.05, 0.10, 0.12, 0.90, 0.20, 0.30, 0.30, 0.55, 0.65, 0.15, 0.75, 0.60, 0.25, 0.25, 0.10, 0.70],
  },
  macro_heavy: {
    label: "Preset: Turtle Heavy Expansion",
    vec: [0.80, 0.75, 0.28, 0.15, 0.65, 0.20, 0.45, 0.30, 0.75, 0.65, 0.70, 0.85, 0.50, 0.45, 0.35, 0.25, 0.85, 0.75, 0.05, 0.65],
  },
};

export function Tab3CounterShowdown({
  evaluatorVector,
  evaluatorSourceLabel,
  onUpdateEvaluatorVector,
}: Tab3Props) {
  const [selectedAlgo, setSelectedAlgo] = useState<"cce" | "td_up" | "ec_sa_up">("ec_sa_up");
  const [generations, setGenerations] = useState(5);
  const [popSize, setPopSize] = useState(8);
  const [mapSize, setMapSize] = useState("16x16");
  const kGames = 2;
  const [h2hGames, setH2hGames] = useState(6);

  const [isTraining, setIsTraining] = useState(false);
  const [counterDoc, setCounterDoc] = useState<CounterEvolutionDoc | null>(null);
  const [statusMsg, setStatusMsg] = useState("Waiting for θ_evaluator strategy vector from Tab 2 (or load a preset).");
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const esRef = useRef<EventSource | null>(null);

  // Visual match viewer state
  const [watchSessionId, setWatchSessionId] = useState<string | null>(null);
  const [watchState, setWatchState] = useState<ArenaState | null>(null);
  const [watchWinner, setWatchWinner] = useState<number | null>(null);
  const [isWatching, setIsWatching] = useState(false);
  const watchWsRef = useRef<WebSocket | null>(null);

  useEffect(() => {
    return () => {
      esRef.current?.close();
      watchWsRef.current?.close();
    };
  }, []);

  const activeEvalVec = evaluatorVector || PRESET_VECTORS.light_rush.vec;

  const handleStartCounter = async () => {
    setErrorMsg(null);
    esRef.current?.close();
    setWatchState(null);
    setWatchWinner(null);
    setIsTraining(true);
    setStatusMsg(`Launching ${DEFAULT_ALGORITHMS[selectedAlgo].name} adversarial training against θ_evaluator...`);

    try {
      const { counter_id } = await startCounterEvolution({
        algorithm: selectedAlgo,
        theta_evaluator: activeEvalVec,
        generations,
        pop_size: popSize,
        map_size: mapSize,
        k_games: kGames,
        h2h_games: h2hGames,
        workers: 8,
      });

      const es = new EventSource(`${API_BASE}/api/counter/${encodeURIComponent(counter_id)}/stream`);
      esRef.current = es;

      es.addEventListener("init", (ev) => {
        const doc: CounterEvolutionDoc = JSON.parse((ev as MessageEvent).data);
        setCounterDoc(doc);
      });

      es.addEventListener("generation", (ev) => {
        const g: CounterGenEntry = JSON.parse((ev as MessageEvent).data);
        setCounterDoc((prev) =>
          prev
            ? { ...prev, generations: [...prev.generations, g] }
            : prev
        );
        setStatusMsg(
          `Adversarial Adaptation Gen ${g.generation}/${generations} — Win Rate vs θ_evaluator: ${g.best_win_rate.toFixed(0)}%, e_i=${g.best_e_i.toFixed(3)}`
        );
      });

      es.addEventListener("complete", (ev) => {
        const finalDoc: CounterEvolutionDoc = JSON.parse((ev as MessageEvent).data);
        setCounterDoc(finalDoc);
        setIsTraining(false);
        setStatusMsg(
          `Adaptation & ${finalDoc.showdown?.total_games}-Game Showdown Complete in ${finalDoc.elapsed_seconds}s`
        );
        es.close();
      });

      es.addEventListener("stopped", (ev) => {
        const stoppedDoc: CounterEvolutionDoc = JSON.parse((ev as MessageEvent).data);
        setCounterDoc(stoppedDoc);
        setIsTraining(false);
        setStatusMsg("Counter-evolution stopped.");
        es.close();
      });

      es.addEventListener("error", (ev) => {
        try {
          const d = JSON.parse((ev as MessageEvent).data);
          setErrorMsg(d.message || "Counter-evolution failed.");
        } catch {
          if (es.readyState === EventSource.CLOSED) return;
        }
        setIsTraining(false);
        es.close();
      });
    } catch (err) {
      setIsTraining(false);
      setErrorMsg(err instanceof Error ? err.message : "Failed to start training");
    }
  };

  const handleStopCounter = async () => {
    if (!counterDoc) return;
    await stopCounterEvolution(counterDoc.counter_id);
  };

  const handleWatchMatch = async (mode: "web" | "gui") => {
    if (!counterDoc?.champion_weights) return;
    setErrorMsg(null);
    if (mode === "gui") {
      try {
        await watchShowdownMatch({
          p0_weights: counterDoc.champion_weights,
          p1_weights: counterDoc.theta_evaluator,
          map_size: mapSize,
          mode: "gui",
        });
        setStatusMsg("Launched native Java Swing DualEvolvedVisualRunner window (P0 Blue = Evolved θ*, P1 Red = θ_evaluator).");
      } catch (err) {
        setErrorMsg(err instanceof Error ? err.message : "Failed to open Java Swing viewer");
      }
      return;
    }

    watchWsRef.current?.close();
    if (watchSessionId) {
      stopArenaSession(watchSessionId).catch(() => {});
    }
    setWatchWinner(null);
    setWatchState(null);
    setIsWatching(true);
    try {
      const res = await watchShowdownMatch({
        p0_weights: counterDoc.champion_weights,
        p1_weights: counterDoc.theta_evaluator,
        map_size: mapSize,
        mode: "web",
        period_ms: 30,
      });
      if (!res.session_id) return;
      setWatchSessionId(res.session_id);
      const ws = new WebSocket(`${WS_BASE}/ws/arena/${encodeURIComponent(res.session_id)}`);
      watchWsRef.current = ws;
      ws.onmessage = (ev) => {
        const msg = JSON.parse(ev.data);
        if (msg.type === "state") {
          setWatchState(msg.data);
        } else if (msg.type === "match_end") {
          setWatchState(msg.data.final_state);
          setWatchWinner(msg.data.winner);
          setIsWatching(false);
        } else if (msg.type === "closed") {
          setIsWatching(false);
        }
      };
    } catch (err) {
      setIsWatching(false);
      setErrorMsg(err instanceof Error ? err.message : "Failed to start visual replay");
    }
  };

  const latestGen = counterDoc?.generations[counterDoc.generations.length - 1];
  const currentChamp = counterDoc?.champion_weights || latestGen?.champion_20d || null;

  return (
    <div className="space-y-5">
      {/* 1. Input Strategy Panel & Algorithm Training Controls */}
      <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-3">
          <div>
            <h2 className="text-base font-bold text-slate-900">
              Counter-Evolution & Final Showdown vs. Evaluator Strategy
            </h2>
            <p className="text-xs text-slate-500">
              Train our selected TD-CCEA algorithm directly against θ_evaluator in microRTS, observe parameter counter-adaptation, and battle head-to-head.
            </p>
          </div>
          <span
            className={`rounded-full px-3 py-1 text-xs font-semibold border ${
              evaluatorVector
                ? "bg-emerald-50 text-emerald-800 border-emerald-200"
                : "bg-amber-50 text-amber-800 border-amber-200"
            }`}
          >
            {evaluatorVector ? `Loaded from Tab 2: ${evaluatorSourceLabel}` : "Using Fallback Preset (Play Tab 2 to Capture Live)"}
          </span>
        </div>

        {/* Preset Loader + 20D Vector Strip */}
        <div className="space-y-2">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="text-xs font-semibold text-slate-700">
              Target Opponent Vector θ_evaluator ∈ [0, 1]²⁰
            </span>
            <div className="flex flex-wrap gap-1.5">
              {Object.entries(PRESET_VECTORS).map(([key, p]) => (
                <button
                  key={key}
                  type="button"
                  disabled={isTraining}
                  onClick={() => onUpdateEvaluatorVector(p.vec)}
                  className="rounded-md border border-slate-200 bg-slate-50 px-2.5 py-1 text-[11px] font-medium text-slate-700 hover:bg-slate-100"
                >
                  {p.label}
                </button>
              ))}
            </div>
          </div>

          <div className="grid grid-cols-4 gap-1.5 sm:grid-cols-10">
            {activeEvalVec.map((val, idx) => (
              <div
                key={idx}
                title={`${DEFAULT_GENE_METADATA[idx].name} (${DEFAULT_GENE_METADATA[idx].group}): ${val.toFixed(4)}`}
                className="rounded-md border border-slate-200 bg-slate-50 px-2 py-1 text-center font-mono text-[11px]"
              >
                <div className="text-[10px] text-slate-500">w{idx}</div>
                <div className="font-bold text-sky-800">{val.toFixed(2)}</div>
              </div>
            ))}
          </div>
        </div>

        {/* Training Hyperparameters */}
        <div className="grid grid-cols-2 gap-3 sm:grid-cols-6 items-end pt-1">
          <label className="col-span-2 block space-y-1">
            <span className="text-xs font-semibold text-slate-700">Counter-Evolving Algorithm</span>
            <select
              value={selectedAlgo}
              onChange={(e) => setSelectedAlgo(e.target.value as typeof selectedAlgo)}
              disabled={isTraining}
              className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-2 text-xs font-semibold text-slate-800"
            >
              <option value="ec_sa_up">EC-SA-TDCCEA-Upgraded (Adaptive Ablation + Cholesky)</option>
              <option value="td_up">TD-CCEA-Upgraded (Multi-Modal OT)</option>
              <option value="cce">CCE-TDCCEA (8D Macro / 12D Micro Split)</option>
            </select>
          </label>

          <label className="block space-y-1">
            <span className="text-xs font-semibold text-slate-700">Train Gens</span>
            <input
              type="number"
              min={1}
              max={20}
              value={generations}
              onChange={(e) => setGenerations(Math.max(1, Math.min(20, Number(e.target.value))))}
              disabled={isTraining}
              className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-2 font-mono text-xs"
            />
          </label>

          <label className="block space-y-1">
            <span className="text-xs font-semibold text-slate-700">Pop Size</span>
            <input
              type="number"
              min={4}
              max={20}
              value={popSize}
              onChange={(e) => setPopSize(Math.max(4, Math.min(20, Number(e.target.value))))}
              disabled={isTraining}
              className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-2 font-mono text-xs"
            />
          </label>

          <label className="block space-y-1">
            <span className="text-xs font-semibold text-slate-700">Map / Showdown</span>
            <div className="flex gap-1.5">
              <select
                value={mapSize}
                onChange={(e) => setMapSize(e.target.value)}
                disabled={isTraining}
                className="w-full rounded-lg border border-slate-300 bg-white px-2 py-2 text-xs"
              >
                <option value="8x8">8×8</option>
                <option value="16x16">16×16</option>
                <option value="32x32_progressive">32×32 Prog</option>
              </select>
              <input
                type="number"
                min={2}
                max={20}
                step={2}
                value={h2hGames}
                onChange={(e) => setH2hGames(Math.max(2, Math.min(20, Number(e.target.value))))}
                disabled={isTraining}
                title="Number of alternating H2H showdown games"
                className="w-16 rounded-lg border border-slate-300 bg-white px-2 py-2 font-mono text-xs"
              />
            </div>
          </label>

          <div>
            {!isTraining ? (
              <button
                type="button"
                onClick={handleStartCounter}
                className="w-full inline-flex items-center justify-center gap-2 rounded-lg bg-amber-600 px-3 py-2 text-xs font-bold text-white shadow-xs hover:bg-amber-700"
              >
                <Swords className="h-3.5 w-3.5" />
                Train & Showdown
              </button>
            ) : (
              <button
                type="button"
                onClick={handleStopCounter}
                className="w-full inline-flex items-center justify-center gap-2 rounded-lg bg-rose-600 px-3 py-2 text-xs font-bold text-white shadow-xs hover:bg-rose-700"
              >
                <Square className="h-3.5 w-3.5" />
                Stop Training
              </button>
            )}
          </div>
        </div>

        <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-xs">
          <div className="flex items-center gap-2 text-slate-700">
            <Activity className={`h-3.5 w-3.5 ${isTraining ? "animate-pulse text-amber-600" : "text-slate-400"}`} />
            <span className="font-medium">{statusMsg}</span>
          </div>
          {errorMsg && <span className="font-semibold text-rose-600">{errorMsg}</span>}
        </div>
      </div>

      {/* 2. Adversarial Adaptation Phase Telemetry */}
      {counterDoc && counterDoc.generations.length > 0 && (
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
          <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs space-y-3">
            <h3 className="text-sm font-semibold text-slate-900">
              Adversarial Adaptation Progress ({counterDoc.algorithm_name})
            </h3>
            <div className="overflow-x-auto rounded-lg border border-slate-200">
              <table className="min-w-full divide-y divide-slate-200 text-xs">
                <thead className="bg-slate-50 text-slate-600">
                  <tr>
                    <th className="px-3 py-2 text-left font-semibold">Gen</th>
                    <th className="px-3 py-2 text-right font-semibold">Best Fitness</th>
                    <th className="px-3 py-2 text-right font-semibold">Win Rate vs θ_eval</th>
                    <th className="px-3 py-2 text-right font-semibold">Traj e_i^t</th>
                    <th className="px-3 py-2 text-right font-semibold">Mean μ_i^t</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 bg-white">
                  {counterDoc.generations.map((g) => (
                    <tr key={g.generation}>
                      <td className="px-3 py-1.5 font-mono font-semibold">Gen {g.generation}</td>
                      <td className="px-3 py-1.5 text-right font-mono">{g.best_fitness.toFixed(3)}</td>
                      <td className="px-3 py-1.5 text-right font-mono font-bold text-amber-700">
                        {g.best_win_rate.toFixed(0)}%
                      </td>
                      <td className="px-3 py-1.5 text-right font-mono">{g.best_e_i.toFixed(3)}</td>
                      <td className="px-3 py-1.5 text-right font-mono text-slate-500">{g.mean_mu_i.toFixed(4)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          {/* Live Parameter Counter-Shifts */}
          {latestGen && (
            <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs space-y-3">
              <div className="flex items-center justify-between">
                <h3 className="text-sm font-semibold text-slate-900">
                  Live Counter-Strategy Gene Shifts (θ*_t − θ_evaluator)
                </h3>
                <span className="font-mono text-xs text-slate-500">Gen {latestGen.generation}</span>
              </div>
              <div className="grid grid-cols-2 gap-1.5 max-h-60 overflow-y-auto pr-1">
                {DEFAULT_GENE_METADATA.map((meta) => {
                  const d = latestGen.counter_deltas[meta.index] ?? 0;
                  return (
                    <div
                      key={meta.index}
                      className="flex items-center justify-between rounded border border-slate-200 bg-slate-50 px-2.5 py-1.5 text-[11px]"
                    >
                      <span className="truncate font-medium text-slate-700">{meta.label}</span>
                      <span
                        className={`font-mono font-bold ${
                          d > 0.05 ? "text-emerald-700" : d < -0.05 ? "text-rose-700" : "text-slate-500"
                        }`}
                      >
                        {d >= 0 ? `+${d.toFixed(2)}` : d.toFixed(2)}
                      </span>
                    </div>
                  );
                })}
              </div>
            </div>
          )}
        </div>
      )}

      {/* 3. Final Showdown Match & Vector Overlay */}
      {counterDoc?.showdown && currentChamp && (
        <div className="space-y-5">
          {/* Scoreboard + Visual Match Trigger */}
          <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-100 pb-3">
              <div className="flex items-center gap-2">
                <Award className="h-5 w-5 text-amber-600" />
                <div>
                  <h3 className="text-base font-bold text-slate-900">
                    Final Showdown Scoreboard ({counterDoc.showdown.total_games} Alternating P0/P1 Games)
                  </h3>
                  <p className="text-xs text-slate-500">
                    {counterDoc.algorithm_name} Champion (θ*) vs. Evaluator Strategy (θ_evaluator) on {counterDoc.showdown.map_size}
                  </p>
                </div>
              </div>
              <div className="flex flex-wrap gap-2">
                <button
                  type="button"
                  onClick={() => handleWatchMatch("web")}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-3.5 py-2 text-xs font-semibold text-white hover:bg-indigo-700 shadow-xs"
                >
                  <Eye className="h-3.5 w-3.5" />
                  Watch Final Match in Browser
                </button>
                <button
                  type="button"
                  onClick={() => handleWatchMatch("gui")}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3.5 py-2 text-xs font-semibold text-slate-800 hover:bg-slate-50"
                >
                  <Monitor className="h-3.5 w-3.5" />
                  Launch Java Swing Viewer
                </button>
              </div>
            </div>

            <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
              <div className="rounded-xl border border-amber-200 bg-amber-50 p-3 text-center">
                <div className="text-xs font-semibold text-amber-800">Evolved AI Wins (θ*)</div>
                <div className="font-mono text-2xl font-extrabold text-amber-950">
                  {counterDoc.showdown.ai_wins}
                </div>
              </div>
              <div className="rounded-xl border border-sky-200 bg-sky-50 p-3 text-center">
                <div className="text-xs font-semibold text-sky-800">Evaluator Wins (θ_eval)</div>
                <div className="font-mono text-2xl font-extrabold text-sky-950">
                  {counterDoc.showdown.evaluator_wins}
                </div>
              </div>
              <div className="rounded-xl border border-slate-200 bg-slate-50 p-3 text-center">
                <div className="text-xs font-semibold text-slate-600">Draws (Cycle Cap)</div>
                <div className="font-mono text-2xl font-extrabold text-slate-900">
                  {counterDoc.showdown.draws}
                </div>
              </div>
              <div className="rounded-xl border border-emerald-200 bg-emerald-50 p-3 text-center">
                <div className="text-xs font-semibold text-emerald-800">Evolved AI Win Rate</div>
                <div className="font-mono text-2xl font-extrabold text-emerald-950">
                  {counterDoc.showdown.ai_win_rate.toFixed(1)}%
                </div>
              </div>
            </div>

            {/* Per-game breakdown */}
            <div className="flex flex-wrap gap-2">
              {counterDoc.showdown.games.map((g) => (
                <div
                  key={g.game}
                  className={`rounded-lg border px-3 py-1.5 font-mono text-xs ${
                    g.winner === "ai"
                      ? "border-amber-200 bg-amber-50 text-amber-900"
                      : g.winner === "evaluator"
                      ? "border-sky-200 bg-sky-50 text-sky-900"
                      : "border-slate-200 bg-slate-50 text-slate-700"
                  }`}
                >
                  Game #{g.game} ({g.ai_side}):{" "}
                  <strong>{g.winner === "ai" ? "AI WON" : g.winner === "evaluator" ? "EVAL WON" : "DRAW"}</strong> ·{" "}
                  {g.cycles}c
                </div>
              ))}
            </div>

            {/* Embedded Visual Match Viewer */}
            {(watchState || isWatching) && (
              <div className="rounded-xl border border-indigo-200 bg-indigo-50/40 p-3 space-y-2">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-bold text-indigo-950">
                    Live microRTS Showdown Stream — P0 Blue (Evolved θ*) vs P1 Red (θ_evaluator)
                  </span>
                  {watchWinner !== null && (
                    <span className="rounded-full bg-slate-900 px-2.5 py-0.5 font-mono text-[11px] font-bold text-white">
                      {watchWinner === 0 ? "Evolved AI (P0) Won" : watchWinner === 1 ? "Evaluator (P1) Won" : "Draw"}
                    </span>
                  )}
                </div>
                <MicroRTSCanvas state={watchState} interactive={false} />
              </div>
            )}
          </div>

          {/* Head-to-Head 20D Overlay & Tactical Edge Breakdown */}
          <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
            <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs space-y-3">
              <h3 className="text-sm font-semibold text-slate-900">
                Head-to-Head 20D Vector Overlay (θ* vs. θ_evaluator)
              </h3>
              <DualMacroMicroRadar
                primary={counterDoc.theta_evaluator}
                primaryLabel="Evaluator Strategy (θ_evaluator)"
                primaryColor="#0284C7"
                secondary={currentChamp}
                secondaryLabel={`Evolved ${counterDoc.algorithm_name} (θ*)`}
                secondaryColor="#D97706"
              />
            </div>

            <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs space-y-3">
              <div>
                <h3 className="text-sm font-semibold text-slate-900">
                  Tactical Edge Breakdown (Largest Parameter Adaptations)
                </h3>
                <p className="text-xs text-slate-500">
                  Ranked by |θ*_j − θ_evaluator,j| showing how Macro & Micro genes countered the evaluator&apos;s playstyle.
                </p>
              </div>
              <div className="max-h-[420px] overflow-y-auto divide-y divide-slate-100 rounded-lg border border-slate-200">
                {counterDoc.showdown.tactical_edges.slice(0, 10).map((edge) => (
                  <div key={edge.index} className="p-2.5 text-xs space-y-1">
                    <div className="flex items-center justify-between gap-2">
                      <div className="flex items-center gap-1.5">
                        <span
                          className={`rounded px-1.5 py-0.5 font-mono text-[10px] font-bold ${
                            edge.group === "Macro"
                              ? "bg-indigo-100 text-indigo-800"
                              : "bg-teal-100 text-teal-800"
                          }`}
                        >
                          {edge.group}
                        </span>
                        <span className="font-semibold text-slate-900">{edge.label}</span>
                      </div>
                      <div className="font-mono text-[11px]">
                        <span className="text-amber-700 font-bold">{edge.ai_value.toFixed(2)}</span>
                        {" vs "}
                        <span className="text-sky-700 font-bold">{edge.evaluator_value.toFixed(2)}</span>
                        <span
                          className={`ml-2 font-bold ${
                            edge.delta >= 0 ? "text-emerald-700" : "text-rose-700"
                          }`}
                        >
                          ({edge.delta >= 0 ? `+${edge.delta.toFixed(2)}` : edge.delta.toFixed(2)})
                        </span>
                      </div>
                    </div>
                    <p className="text-[11px] text-slate-600">{edge.insight}</p>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
