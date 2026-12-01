"use client";

import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  Activity,
  ChevronLeft,
  ChevronRight,
  Database,
  FolderOpen,
  Pause,
  Play,
  Square,
  Zap,
} from "lucide-react";
import {
  API_BASE,
  DEFAULT_ALGORITHMS,
  OPPONENT_OPTIONS,
  listStoredRuns,
  loadStoredRun,
  startLiveRun,
  stopLiveRun,
} from "@/lib/api";
import type { GenerationRecord, RunDocument, RunListItem } from "@/types/research";
import { BlockadeMapPreview, ConvergenceCharts } from "@/components/Charts";
import { VectorMatrix } from "@/components/VectorMatrix";
import { MechanicsInspector } from "@/components/MechanicsInspector";

const SELECTABLE_ALGO_KEYS = ["cce", "td_up", "ec_sa_up", "cce_up", "td", "sa", "ec_sa"];

export function Tab1CoEvolution() {
  const [execMode, setExecMode] = useState<"live" | "replay">("live");

  // Live run configuration
  const [targetOpponent, setTargetOpponent] = useState("LightRush");
  const [generations, setGenerations] = useState(5);
  const [popSize, setPopSize] = useState(8);
  const [mapMode, setMapMode] = useState("16x16");
  const [kGames, setKGames] = useState(2);
  const [valGames, setValGames] = useState(2);
  const [selectedAlgos, setSelectedAlgos] = useState<string[]>(["cce", "td_up", "ec_sa_up"]);

  // Active run & streaming state
  const [runDoc, setRunDoc] = useState<RunDocument | null>(null);
  const [isRunning, setIsRunning] = useState(false);
  const [statusMsg, setStatusMsg] = useState<string>("Ready to launch live Java microRTS evolution or replay a stored benchmark log.");
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const eventSourceRef = useRef<EventSource | null>(null);

  // Stored runs list
  const [storedRuns, setStoredRuns] = useState<RunListItem[]>([]);
  const [selectedStoredId, setSelectedStoredId] = useState<string>("");
  const [loadingStored, setLoadingStored] = useState(false);

  // Scrubber & replay playback
  const [scrubGen, setScrubGen] = useState<number>(1);
  const [autoFollow, setAutoFollow] = useState<boolean>(true);
  const [isPlayingScrub, setIsPlayingScrub] = useState<boolean>(false);

  const refreshStoredRuns = async () => {
    try {
      const items = await listStoredRuns();
      setStoredRuns(items);
      if (items.length > 0 && !selectedStoredId) {
        const preferred = items.find((r) => r.run_id.includes("20gen")) || items[0];
        setSelectedStoredId(preferred.run_id);
      }
    } catch {
      // Backend may still be starting
    }
  };

  useEffect(() => {
    let active = true;
    listStoredRuns()
      .then((items) => {
        if (!active) return;
        setStoredRuns(items);
        if (items.length > 0) {
          const preferred = items.find((r) => r.run_id.includes("20gen")) || items[0];
          setSelectedStoredId((prev) => prev || preferred.run_id);
        }
      })
      .catch(() => {});
    return () => {
      active = false;
      eventSourceRef.current?.close();
    };
  }, []);

  // Auto-playback timer for Stored Log Replay scrubbing
  useEffect(() => {
    if (!isPlayingScrub || !runDoc || runDoc.generations.length === 0) return;
    const maxG = runDoc.generations.length;
    const timer = setInterval(() => {
      setScrubGen((prev) => {
        if (prev >= maxG) {
          setIsPlayingScrub(false);
          return prev;
        }
        return prev + 1;
      });
    }, 900);
    return () => clearInterval(timer);
  }, [isPlayingScrub, runDoc]);

  const toggleAlgo = (k: string) => {
    setSelectedAlgos((prev) => {
      if (prev.includes(k)) {
        return prev.length > 1 ? prev.filter((x) => x !== k) : prev;
      }
      return [...prev, k];
    });
  };

  const handleStartLive = async () => {
    setErrorMsg(null);
    eventSourceRef.current?.close();
    setIsPlayingScrub(false);
    setAutoFollow(true);
    setIsRunning(true);
    setStatusMsg("Starting parallel Java microRTS worker pool...");

    try {
      const { run_id } = await startLiveRun({
        algorithms: selectedAlgos,
        target_opponent: targetOpponent,
        generations,
        pop_size: popSize,
        map_mode: mapMode,
        k_games: kGames,
        val_games: valGames,
        workers: 8,
        seed: 42,
      });

      const es = new EventSource(`${API_BASE}/api/runs/${encodeURIComponent(run_id)}/stream`);
      eventSourceRef.current = es;

      es.addEventListener("init", (ev) => {
        const doc: RunDocument = JSON.parse((ev as MessageEvent).data);
        setRunDoc(doc);
        setScrubGen(1);
        setStatusMsg(`Live run ${run_id} initialized (${doc.config.workers} Java workers)...`);
      });

      es.addEventListener("generation", (ev) => {
        const genRec: GenerationRecord = JSON.parse((ev as MessageEvent).data);
        setRunDoc((prev) => {
          if (!prev) return prev;
          const exists = prev.generations.some((g) => g.generation === genRec.generation);
          const nextGens = exists
            ? prev.generations.map((g) => (g.generation === genRec.generation ? genRec : g))
            : [...prev.generations, genRec];
          return { ...prev, generations: nextGens };
        });
        if (autoFollow) {
          setScrubGen(genRec.generation);
        }
        setStatusMsg(
          `Completed Gen ${genRec.generation}/${generations} vs ${genRec.opponent} · Saved to logs/runs/${run_id}.json`
        );
      });

      es.addEventListener("complete", (ev) => {
        const finalDoc: RunDocument = JSON.parse((ev as MessageEvent).data);
        setRunDoc(finalDoc);
        setScrubGen(finalDoc.generations.length || 1);
        setIsRunning(false);
        setStatusMsg(
          `Run complete in ${finalDoc.elapsed_seconds}s · Persisted to logs/runs/${finalDoc.run_id}.json`
        );
        es.close();
        refreshStoredRuns();
      });

      es.addEventListener("stopped", (ev) => {
        const stoppedDoc: RunDocument = JSON.parse((ev as MessageEvent).data);
        setRunDoc(stoppedDoc);
        setIsRunning(false);
        setStatusMsg(`Run stopped at Gen ${stoppedDoc.generations.length}. Partial log saved.`);
        es.close();
        refreshStoredRuns();
      });

      es.addEventListener("error", (ev) => {
        try {
          const d = JSON.parse((ev as MessageEvent).data);
          setErrorMsg(d.message || "Evolution error occurred.");
        } catch {
          if (es.readyState === EventSource.CLOSED) return;
        }
        setIsRunning(false);
        es.close();
      });
    } catch (err) {
      setIsRunning(false);
      setErrorMsg(err instanceof Error ? err.message : "Failed to start live run");
    }
  };

  const handleStopLive = async () => {
    if (!runDoc) return;
    setStatusMsg("Stopping run and shutting down Java microRTS workers...");
    await stopLiveRun(runDoc.run_id);
  };

  const handleLoadStored = async () => {
    if (!selectedStoredId) return;
    setErrorMsg(null);
    setLoadingStored(true);
    setIsPlayingScrub(false);
    eventSourceRef.current?.close();
    setIsRunning(false);
    try {
      const doc = await loadStoredRun(selectedStoredId);
      setRunDoc(doc);
      setScrubGen(doc.generations.length || 1);
      setStatusMsg(
        `Loaded stored run ${doc.run_id} (${doc.generations.length} generations, ${doc.config.map_mode})`
      );
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to load stored run");
    } finally {
      setLoadingStored(false);
    }
  };

  const gens = useMemo(() => runDoc?.generations || [], [runDoc]);
  const activeKeys = runDoc?.config.algorithms || selectedAlgos;
  const currentGenRecord = useMemo(() => {
    if (gens.length === 0) return null;
    return gens.find((g) => g.generation === scrubGen) || gens[gens.length - 1];
  }, [gens, scrubGen]);

  return (
    <div className="space-y-5">
      {/* Execution Mode & Configuration Header */}
      <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-100 pb-3">
          <div>
            <h2 className="text-base font-bold text-slate-900">
              Multi-Algorithm Trajectory Co-Evolution Visualizer
            </h2>
            <p className="text-xs text-slate-500">
              Compare CCE-TDCCEA (8D/12D split), TD-CCEA-Upgraded (OT modes), and EC-SA-TDCCEA-Upgraded (Adaptive ablation + Cholesky) synchronously.
            </p>
          </div>
          <div className="inline-flex rounded-lg border border-slate-200 bg-slate-100 p-1 text-xs font-semibold">
            <button
              type="button"
              onClick={() => setExecMode("live")}
              className={`flex items-center gap-1.5 rounded-md px-3 py-1.5 transition ${
                execMode === "live"
                  ? "bg-white text-slate-900 shadow-xs"
                  : "text-slate-600 hover:text-slate-900"
              }`}
            >
              <Zap className="h-3.5 w-3.5 text-amber-600" />
              Live Run Mode
            </button>
            <button
              type="button"
              onClick={() => {
                setExecMode("replay");
                refreshStoredRuns();
              }}
              className={`flex items-center gap-1.5 rounded-md px-3 py-1.5 transition ${
                execMode === "replay"
                  ? "bg-white text-slate-900 shadow-xs"
                  : "text-slate-600 hover:text-slate-900"
              }`}
            >
              <Database className="h-3.5 w-3.5 text-indigo-600" />
              Stored Log Replay
            </button>
          </div>
        </div>

        {execMode === "live" ? (
          <div className="space-y-4">
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-5">
              <label className="block space-y-1">
                <span className="text-xs font-semibold text-slate-700">Target Opponent Bot</span>
                <select
                  value={targetOpponent}
                  onChange={(e) => setTargetOpponent(e.target.value)}
                  disabled={isRunning}
                  className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-2 text-xs font-medium text-slate-800"
                >
                  {OPPONENT_OPTIONS.map((o) => (
                    <option key={o.value} value={o.value}>
                      {o.label}
                    </option>
                  ))}
                </select>
              </label>

              <label className="block space-y-1">
                <span className="text-xs font-semibold text-slate-700">Generations (T_max)</span>
                <input
                  type="number"
                  min={1}
                  max={30}
                  value={generations}
                  onChange={(e) => setGenerations(Math.max(1, Math.min(30, Number(e.target.value))))}
                  disabled={isRunning}
                  className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-2 font-mono text-xs text-slate-800"
                />
              </label>

              <label className="block space-y-1">
                <span className="text-xs font-semibold text-slate-700">Population Size (N)</span>
                <input
                  type="number"
                  min={4}
                  max={30}
                  value={popSize}
                  onChange={(e) => setPopSize(Math.max(4, Math.min(30, Number(e.target.value))))}
                  disabled={isRunning}
                  className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-2 font-mono text-xs text-slate-800"
                />
              </label>

              <label className="block space-y-1">
                <span className="text-xs font-semibold text-slate-700">Map / Blockade Schedule</span>
                <select
                  value={mapMode}
                  onChange={(e) => setMapMode(e.target.value)}
                  disabled={isRunning}
                  className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-2 text-xs font-medium text-slate-800"
                >
                  <option value="8x8">8×8 Fast Live Demo</option>
                  <option value="16x16">16×16 Standard Arena</option>
                  <option value="32x32_progressive">32×32 Progressive Blockades (+4/+7/+9)</option>
                </select>
              </label>

              <div className="grid grid-cols-2 gap-2">
                <label className="block space-y-1">
                  <span className="text-xs font-semibold text-slate-700">K_eval</span>
                  <input
                    type="number"
                    min={1}
                    max={10}
                    value={kGames}
                    onChange={(e) => setKGames(Math.max(1, Math.min(10, Number(e.target.value))))}
                    disabled={isRunning}
                    className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-2 font-mono text-xs text-slate-800"
                  />
                </label>
                <label className="block space-y-1">
                  <span className="text-xs font-semibold text-slate-700">Val Games</span>
                  <input
                    type="number"
                    min={0}
                    max={10}
                    value={valGames}
                    onChange={(e) => setValGames(Math.max(0, Math.min(10, Number(e.target.value))))}
                    disabled={isRunning}
                    className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-2 font-mono text-xs text-slate-800"
                  />
                </label>
              </div>
            </div>

            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex flex-wrap items-center gap-2">
                <span className="text-xs font-semibold text-slate-600">Algorithms:</span>
                {SELECTABLE_ALGO_KEYS.map((k) => {
                  const info = DEFAULT_ALGORITHMS[k];
                  const checked = selectedAlgos.includes(k);
                  return (
                    <label
                      key={k}
                      title={info.description}
                      className={`flex cursor-pointer items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-xs font-semibold transition ${
                        checked
                          ? "border-slate-800 bg-slate-900 text-white"
                          : "border-slate-200 bg-slate-50 text-slate-600 hover:bg-slate-100"
                      }`}
                    >
                      <input
                        type="checkbox"
                        checked={checked}
                        disabled={isRunning}
                        onChange={() => toggleAlgo(k)}
                        className="sr-only"
                      />
                      <span
                        className="inline-block h-2 w-2 rounded-full"
                        style={{ backgroundColor: info.color }}
                      />
                      {info.name}
                    </label>
                  );
                })}
              </div>

              <div className="flex items-center gap-2">
                {!isRunning ? (
                  <button
                    type="button"
                    onClick={handleStartLive}
                    className="inline-flex items-center gap-2 rounded-lg bg-indigo-600 px-4 py-2 text-xs font-semibold text-white shadow-xs hover:bg-indigo-700 transition"
                  >
                    <Play className="h-3.5 w-3.5" />
                    Start Live Co-Evolution
                  </button>
                ) : (
                  <button
                    type="button"
                    onClick={handleStopLive}
                    className="inline-flex items-center gap-2 rounded-lg bg-rose-600 px-4 py-2 text-xs font-semibold text-white shadow-xs hover:bg-rose-700 transition"
                  >
                    <Square className="h-3.5 w-3.5" />
                    Stop & Clean Java Workers
                  </button>
                )}
              </div>
            </div>
          </div>
        ) : (
          <div className="flex flex-wrap items-end gap-3">
            <label className="flex-1 min-w-[280px] space-y-1">
              <span className="text-xs font-semibold text-slate-700">
                Select Persisted Evolutionary Log (`logs/runs/`)
              </span>
              <select
                value={selectedStoredId}
                onChange={(e) => setSelectedStoredId(e.target.value)}
                className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 font-mono text-xs text-slate-800"
              >
                {storedRuns.length === 0 && <option value="">No stored runs found</option>}
                {storedRuns.map((r) => (
                  <option key={r.run_id} value={r.run_id}>
                    {r.run_id} · {r.generations_completed} gens · {r.config.map_mode} · {r.config.target_opponent} ({r.created_at})
                  </option>
                ))}
              </select>
            </label>
            <button
              type="button"
              onClick={handleLoadStored}
              disabled={loadingStored || !selectedStoredId}
              className="inline-flex items-center gap-2 rounded-lg bg-slate-900 px-4 py-2 text-xs font-semibold text-white hover:bg-slate-800 disabled:opacity-50"
            >
              <FolderOpen className="h-3.5 w-3.5" />
              {loadingStored ? "Loading..." : "Load Stored Run"}
            </button>
          </div>
        )}

        {/* Live status banner */}
        <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg bg-slate-50 px-3 py-2 text-xs border border-slate-200">
          <div className="flex items-center gap-2 text-slate-700">
            <Activity className={`h-3.5 w-3.5 ${isRunning ? "animate-pulse text-emerald-600" : "text-slate-400"}`} />
            <span className="font-medium">{statusMsg}</span>
          </div>
          {errorMsg && <span className="font-semibold text-rose-600">{errorMsg}</span>}
        </div>
      </div>

      {/* Generation Scrubber & Map Preview */}
      {runDoc && gens.length > 0 && currentGenRecord && (
        <>
          <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
            <div className="lg:col-span-2 rounded-xl border border-slate-200 bg-white p-4 shadow-xs flex flex-col justify-between space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h3 className="text-sm font-semibold text-slate-900">
                    Generation Timeline Scrubber
                  </h3>
                  <p className="text-xs text-slate-500">
                    Inspect population vectors, pruning filters, and fingerprints at any generation
                  </p>
                </div>
                <div className="flex items-center gap-2">
                  <span className="rounded-md bg-slate-900 px-2.5 py-1 font-mono text-xs font-bold text-white">
                    Gen {currentGenRecord.generation} / {gens.length}
                  </span>
                  <span className="rounded-md border border-slate-200 bg-slate-50 px-2.5 py-1 font-mono text-xs text-slate-700">
                    Opponent: {currentGenRecord.opponent}
                  </span>
                </div>
              </div>

              <div className="flex items-center gap-3">
                <button
                  type="button"
                  onClick={() => {
                    setAutoFollow(false);
                    setScrubGen((g) => Math.max(1, g - 1));
                  }}
                  className="rounded-lg border border-slate-200 p-1.5 hover:bg-slate-100"
                >
                  <ChevronLeft className="h-4 w-4 text-slate-700" />
                </button>
                <input
                  type="range"
                  min={1}
                  max={gens.length}
                  value={currentGenRecord.generation}
                  onChange={(e) => {
                    setAutoFollow(false);
                    setIsPlayingScrub(false);
                    setScrubGen(Number(e.target.value));
                  }}
                  className="flex-1 accent-indigo-600"
                />
                <button
                  type="button"
                  onClick={() => {
                    setAutoFollow(false);
                    setScrubGen((g) => Math.min(gens.length, g + 1));
                  }}
                  className="rounded-lg border border-slate-200 p-1.5 hover:bg-slate-100"
                >
                  <ChevronRight className="h-4 w-4 text-slate-700" />
                </button>
                <button
                  type="button"
                  onClick={() => {
                    if (!isPlayingScrub && currentGenRecord.generation >= gens.length) {
                      setScrubGen(1);
                    }
                    setAutoFollow(false);
                    setIsPlayingScrub((p) => !p);
                  }}
                  className="inline-flex items-center gap-1 rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1.5 text-xs font-semibold text-slate-700 hover:bg-slate-100"
                >
                  {isPlayingScrub ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
                  {isPlayingScrub ? "Pause" : "Replay"}
                </button>
              </div>

              {/* Per-algo KPI snapshot at scrubbed gen */}
              <div className="grid grid-cols-1 gap-2 sm:grid-cols-3">
                {activeKeys.map((k) => {
                  const a = currentGenRecord.algorithms[k];
                  const info = DEFAULT_ALGORITHMS[k];
                  if (!a) return null;
                  return (
                    <div
                      key={k}
                      className="rounded-lg border border-slate-200 bg-slate-50/70 p-2.5"
                      style={{ borderLeftWidth: 4, borderLeftColor: info?.color || "#334155" }}
                    >
                      <div className="text-xs font-bold text-slate-900">{a.name}</div>
                      <div className="mt-1 flex items-baseline justify-between font-mono text-xs">
                        <span className="text-slate-600">Mean Win: <strong className="text-slate-900">{a.metrics.mean_win_rate.toFixed(1)}%</strong></span>
                        <span className="text-slate-600">Mean e_i: <strong className="text-slate-900">{a.metrics.mean_e_i.toFixed(3)}</strong></span>
                        <span className="text-slate-600">Mean μ_i: <strong className="text-amber-700">{a.metrics.mean_mu_i.toFixed(3)}</strong></span>
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>

            <BlockadeMapPreview map={currentGenRecord.map} />
          </div>

          {/* Convergence Charts */}
          <ConvergenceCharts
            generations={gens}
            activeKeys={activeKeys}
            selectedGen={currentGenRecord.generation}
            onSelectGen={(g) => {
              setAutoFollow(false);
              setScrubGen(g);
            }}
          />

          {/* 20D Parameter Vector Matrix */}
          <VectorMatrix
            algorithms={currentGenRecord.algorithms}
            activeKeys={activeKeys}
            geneMetadata={runDoc.gene_metadata}
          />

          {/* Evolutionary Mechanics Inspector */}
          <MechanicsInspector
            algorithms={currentGenRecord.algorithms}
            activeKeys={activeKeys}
            generation={currentGenRecord.generation}
          />

          {/* Final 7-Bot Validation Matrix (when available) */}
          {runDoc.validation && Object.keys(runDoc.validation).length > 0 && (
            <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs space-y-3">
              <div>
                <h3 className="text-sm font-semibold text-slate-900">
                  Final Champion Validation Matrix (vs All 7 microRTS Bots)
                </h3>
                <p className="text-xs text-slate-500">
                  Generalization win rates (%) evaluated on the final map state
                </p>
              </div>
              <div className="overflow-x-auto rounded-lg border border-slate-200">
                <table className="min-w-full divide-y divide-slate-200 text-xs">
                  <thead className="bg-slate-50 text-slate-600">
                    <tr>
                      <th className="px-3 py-2 text-left font-semibold">Algorithm</th>
                      <th className="px-3 py-2 text-right font-semibold">Overall WR</th>
                      {Object.keys(Object.values(runDoc.validation)[0].per_opponent || {}).map((bot) => (
                        <th key={bot} className="px-2.5 py-2 text-right font-semibold">
                          {bot}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 bg-white">
                    {Object.entries(runDoc.validation).map(([k, val]) => (
                      <tr key={k}>
                        <td className="px-3 py-2 font-semibold text-slate-900">{val.name}</td>
                        <td className="px-3 py-2 text-right font-mono font-bold text-indigo-700">
                          {val.overall_win_rate.toFixed(1)}%
                        </td>
                        {Object.entries(val.per_opponent).map(([bot, wr]) => (
                          <td key={bot} className="px-2.5 py-2 text-right font-mono text-slate-700">
                            {wr.toFixed(0)}%
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </>
      )}
    </div>
  );
}
