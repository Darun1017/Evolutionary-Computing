"use client";

import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  CheckCircle2,
  Cpu,
  Edit3,
  Eye,
  Monitor,
  Play,
  ShieldAlert,
  Square,
  Swords,
  Trophy,
} from "lucide-react";
import {
  API_BASE,
  DEFAULT_ALGORITHMS,
  DEFAULT_GENE_METADATA,
  MACRO_INDICES,
  MAP_CATALOG_OPTIONS,
  MICRO_INDICES,
  fetchPreEvolvedChampions,
  runDirectChampionship,
  startCounterEvolution,
  stopCounterEvolution,
} from "@/lib/api";
import { useStrategyContext } from "@/context/StrategyContext";
import type {
  ChampionInfo,
  CounterEvolutionDoc,
  CounterGenEntry,
  DirectChampionshipMatchup,
  DirectChampionshipResult,
  TacticalEdge,
} from "@/types/research";
import { DualMacroMicroRadar } from "@/components/Charts";
import { LiveMatchViewer, launchWatchSession } from "@/components/LiveMatchViewer";

type ArenaMode = "counter" | "direct";

const COUNTER_ALGO_OPTIONS = [
  { key: "cce", label: "CCE-TDCCEA (8D Macro / 12D Micro Handshake)" },
  { key: "td_up", label: "TD-CCEA-Upgraded (Optimal Transport 20D)" },
  { key: "ec_sa_up", label: "EC-SA-TDCCEA-Upgraded (Sensitivity-Adaptive)" },
];

export function Tab5FinalShowdown() {
  const {
    evaluatorVector,
    vectorSource,
    sourceMetadata,
    syncTimestamp,
    updateVectorManualOverride,
  } = useStrategyContext();

  const [mode, setMode] = useState<ArenaMode>("counter");
  const [overrideOpen, setOverrideOpen] = useState(false);

  // Fallback only if user explicitly opts to override before visiting Tabs 2/3/4
  const activeVector = useMemo(() => evaluatorVector ?? null, [evaluatorVector]);

  // Counter-Evolve & Battle state
  const [counterAlgo, setCounterAlgo] = useState("cce");
  const [generations, setGenerations] = useState(5);
  const [popSize, setPopSize] = useState(6);
  const [mapSize, setMapSize] = useState("16x16");
  const [kGames, setKGames] = useState(2);
  const [h2hGames, setH2hGames] = useState(4);
  const [counterId, setCounterId] = useState<string | null>(null);
  const [isCounterRunning, setIsCounterRunning] = useState(false);
  const [counterGens, setCounterGens] = useState<CounterGenEntry[]>([]);
  const [counterDoc, setCounterDoc] = useState<CounterEvolutionDoc | null>(null);
  const [counterError, setCounterError] = useState<string | null>(null);
  const esRef = useRef<EventSource | null>(null);

  // Direct Championship state
  const [champions, setChampions] = useState<Record<string, ChampionInfo>>({});
  const [selectedRivals, setSelectedRivals] = useState<string[]>([
    "cce",
    "td_up",
    "ec_sa_up",
    "std_ccea",
  ]);
  const [directMapSize, setDirectMapSize] = useState("16x16");
  const [directGamesPerRival, setDirectGamesPerRival] = useState(2);
  const [isDirectRunning, setIsDirectRunning] = useState(false);
  const [directResult, setDirectResult] = useState<DirectChampionshipResult | null>(null);
  const [featuredRivalKey, setFeaturedRivalKey] = useState<string>("ec_sa_up");
  const [directError, setDirectError] = useState<string | null>(null);

  // Live Match Viewer
  const [watchSessionId, setWatchSessionId] = useState<string | null>(null);
  const [watchLabels, setWatchLabels] = useState<{ p0: string; p1: string }>({
    p0: "Evolved Champion (Blue)",
    p1: "Evaluator θ (Red)",
  });

  useEffect(() => {
    fetchPreEvolvedChampions()
      .then((c) => setChampions(c))
      .catch(() => undefined);
    return () => {
      esRef.current?.close();
    };
  }, []);

  const handleOverrideGene = (idx: number, raw: number) => {
    const base = activeVector ? [...activeVector] : Array(20).fill(0.5);
    const val = Number.isNaN(raw) ? 0.5 : Math.max(0, Math.min(1, Math.round(raw * 100) / 100));
    base[idx] = val;
    updateVectorManualOverride(base);
  };

  const handleLoadNeutralForOverride = () => {
    updateVectorManualOverride(Array(20).fill(0.5));
    setOverrideOpen(true);
  };

  // --- Mode A: Counter-Evolve & Battle ---
  const handleStartCounter = async () => {
    if (!activeVector) return;
    esRef.current?.close();
    setCounterError(null);
    setCounterDoc(null);
    setCounterGens([]);
    setWatchSessionId(null);
    setIsCounterRunning(true);

    try {
      const { counter_id } = await startCounterEvolution({
        algorithm: counterAlgo,
        theta_evaluator: activeVector,
        generations,
        pop_size: popSize,
        map_size: mapSize,
        k_games: kGames,
        h2h_games: h2hGames,
        workers: 6,
      });
      setCounterId(counter_id);

      const es = new EventSource(`${API_BASE}/api/counter/${encodeURIComponent(counter_id)}/stream`);
      esRef.current = es;

      es.addEventListener("generation", (ev) => {
        try {
          const genEntry: CounterGenEntry = JSON.parse(ev.data);
          setCounterGens((prev) => [...prev, genEntry]);
        } catch {
          // ignore
        }
      });

      const finish = (ev: MessageEvent) => {
        try {
          const doc: CounterEvolutionDoc = JSON.parse(ev.data);
          setCounterDoc(doc);
          if (doc.generations?.length) {
            setCounterGens(doc.generations);
          }
        } catch {
          // ignore
        } finally {
          setIsCounterRunning(false);
          es.close();
        }
      };
      es.addEventListener("complete", finish);
      es.addEventListener("stopped", finish);
      es.addEventListener("error", (ev) => {
        try {
          const d = JSON.parse((ev as MessageEvent).data);
          setCounterError(d.message || "Counter-evolution failed");
        } catch {
          // stream closed
        }
        setIsCounterRunning(false);
        es.close();
      });
    } catch (err) {
      setCounterError(err instanceof Error ? err.message : "Failed to start counter-evolution");
      setIsCounterRunning(false);
    }
  };

  const handleStopCounter = async () => {
    if (counterId) {
      await stopCounterEvolution(counterId).catch(() => undefined);
    }
  };

  // --- Mode B: Direct Championship ---
  const toggleRival = (key: string) => {
    setSelectedRivals((prev) =>
      prev.includes(key) ? (prev.length > 1 ? prev.filter((k) => k !== key) : prev) : [...prev, key]
    );
  };

  const handleRunDirectChampionship = async () => {
    if (!activeVector) return;
    setDirectError(null);
    setWatchSessionId(null);
    setIsDirectRunning(true);
    try {
      const res = await runDirectChampionship({
        theta_evaluator: activeVector,
        map_size: directMapSize,
        games_per_rival: directGamesPerRival,
        rival_keys: selectedRivals,
      });
      setDirectResult(res);
      if (res.featured_rival) {
        setFeaturedRivalKey(res.featured_rival.key);
      } else if (res.matchups.length > 0) {
        setFeaturedRivalKey(res.matchups[0].key);
      }
    } catch (err) {
      setDirectError(err instanceof Error ? err.message : "Direct Championship failed");
    } finally {
      setIsDirectRunning(false);
    }
  };

  // --- Watch Helpers ---
  const watchMatchup = async (
    championWeights: number[],
    championLabel: string,
    targetMap: string,
    displayMode: "web" | "gui"
  ) => {
    if (!activeVector) return;
    setWatchLabels({
      p0: `${championLabel} (Blue)`,
      p1: "Evaluator θ (Red)",
    });
    const res = await launchWatchSession(
      championWeights,
      { weights: activeVector },
      targetMap === "32x32_progressive" ? "arena_chambers_32x32" : targetMap,
      displayMode
    );
    if (displayMode === "web" && res.session_id) {
      setWatchSessionId(res.session_id);
    }
  };

  // Determine comparison pair for current mode
  const featuredDirectMatchup: DirectChampionshipMatchup | null = useMemo(() => {
    if (!directResult || directResult.matchups.length === 0) return null;
    return (
      directResult.matchups.find((m) => m.key === featuredRivalKey) ||
      directResult.featured_rival ||
      directResult.matchups[0]
    );
  }, [directResult, featuredRivalKey]);

  const activeComparison = useMemo(() => {
    if (!activeVector) return null;
    if (mode === "counter" && counterDoc?.champion_weights && counterDoc?.showdown) {
      const edges = counterDoc.showdown.tactical_edges || [];
      return {
        label: counterDoc.algorithm_name,
        weights: counterDoc.champion_weights,
        edges,
        mapSize: counterDoc.showdown.map_size || mapSize,
      };
    }
    if (mode === "direct" && featuredDirectMatchup) {
      return {
        label: featuredDirectMatchup.name,
        weights: featuredDirectMatchup.rival_weights,
        edges: featuredDirectMatchup.tactical_edges || [],
        mapSize: directResult?.map_size || directMapSize,
      };
    }
    return null;
  }, [activeVector, mode, counterDoc, mapSize, featuredDirectMatchup, directResult, directMapSize]);

  const renderTop3MacroMicro = (edges: TacticalEdge[], champLabel: string) => {
    const macroEdges = [...edges]
      .filter((e) => e.group === "Macro")
      .sort((a, b) => b.abs_delta - a.abs_delta)
      .slice(0, 3);
    const microEdges = [...edges]
      .filter((e) => e.group === "Micro")
      .sort((a, b) => b.abs_delta - a.abs_delta)
      .slice(0, 3);

    const renderGroup = (title: string, items: TacticalEdge[], pillClass: string) => (
      <div className="rounded-lg border border-slate-200 bg-slate-50/70 p-3 space-y-2">
        <div className="flex items-center justify-between">
          <h4 className="text-xs font-bold uppercase tracking-wider text-slate-700">{title}</h4>
          <span className={`rounded-full px-2 py-0.5 text-[10px] font-semibold ${pillClass}`}>
            Top 3 Shifts
          </span>
        </div>
        {items.map((edge) => (
          <div key={edge.name} className="rounded-md border border-slate-200 bg-white p-2.5 text-xs">
            <div className="flex items-center justify-between gap-2">
              <span className="font-semibold text-slate-900">
                w{edge.index} · {edge.label}
              </span>
              <span
                className={`font-mono font-bold ${
                  edge.delta >= 0 ? "text-indigo-700" : "text-rose-700"
                }`}
              >
                {edge.delta >= 0 ? `+${edge.delta.toFixed(2)}` : edge.delta.toFixed(2)}
              </span>
            </div>
            <div className="mt-1 flex items-center gap-3 font-mono text-[11px] text-slate-500">
              <span>{champLabel}: {edge.ai_value.toFixed(2)}</span>
              <span>vs</span>
              <span>Evaluator: {edge.evaluator_value.toFixed(2)}</span>
            </div>
            <p className="mt-1 text-[11px] text-slate-600">{edge.insight}</p>
          </div>
        ))}
      </div>
    );

    return (
      <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
        {renderGroup("Top 3 Macro-Economy Adaptations", macroEdges, "bg-indigo-100 text-indigo-800")}
        {renderGroup("Top 3 Micro-Combat Adaptations", microEdges, "bg-teal-100 text-teal-800")}
      </div>
    );
  };

  const render20DBarComparison = (champWeights: number[], evalWeights: number[], champLabel: string) => (
    <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs space-y-2">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h4 className="text-xs font-bold uppercase tracking-wider text-slate-700">
          20-Dimensional Vector Bar Comparison ({champLabel} vs Evaluator θ)
        </h4>
        <div className="flex items-center gap-3 text-[11px]">
          <span className="flex items-center gap-1 text-slate-700">
            <span className="inline-block h-2.5 w-2.5 rounded-xs bg-indigo-600" /> {champLabel}
          </span>
          <span className="flex items-center gap-1 text-slate-700">
            <span className="inline-block h-2.5 w-2.5 rounded-xs bg-rose-500" /> Evaluator θ
          </span>
        </div>
      </div>

      <div className="grid grid-cols-1 gap-x-6 gap-y-1.5 md:grid-cols-2 pt-1">
        {DEFAULT_GENE_METADATA.map((g, idx) => {
          const aiVal = champWeights[idx] ?? 0.5;
          const evVal = evalWeights[idx] ?? 0.5;
          return (
            <div key={g.name} className="space-y-0.5 text-[11px]">
              <div className="flex justify-between font-mono text-[10px]">
                <span className="font-semibold text-slate-700">
                  w{idx} {g.label}{" "}
                  <span className={g.group === "Macro" ? "text-indigo-600" : "text-teal-600"}>
                    [{g.group}]
                  </span>
                </span>
                <span className="text-slate-500">
                  {aiVal.toFixed(2)} vs {evVal.toFixed(2)}
                </span>
              </div>
              <div className="space-y-0.5">
                <div className="h-1.5 w-full overflow-hidden rounded-full bg-slate-100">
                  <div
                    className="h-full rounded-full bg-indigo-600"
                    style={{ width: `${Math.round(aiVal * 100)}%` }}
                  />
                </div>
                <div className="h-1.5 w-full overflow-hidden rounded-full bg-slate-100">
                  <div
                    className="h-full rounded-full bg-rose-500"
                    style={{ width: `${Math.round(evVal * 100)}%` }}
                  />
                </div>
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );

  return (
    <div className="space-y-5">
      {/* Global Auto-Synced Evaluator Strategy Banner */}
      <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-100 pb-3">
          <div className="flex items-center gap-2.5">
            <Swords className="h-5 w-5 text-indigo-600" />
            <div>
              <h2 className="text-base font-bold text-slate-900">
                Tab 5 · Final Showdown Arena (Auto-Synced 20D Strategy Challenge)
              </h2>
              <p className="text-xs text-slate-500">
                Automatically receives θ_evaluator from Tab 2 (Human RTS), Tab 3 (Gemini Prompt), or Tab 4 (Manual Sliders) for live Counter-Evolution or Direct Championship battles.
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2">
            {vectorSource ? (
              <span className="inline-flex items-center gap-1.5 rounded-full border border-emerald-200 bg-emerald-50 px-3 py-1 text-xs font-semibold text-emerald-800">
                <CheckCircle2 className="h-3.5 w-3.5" />
                Active Vector Loaded from {vectorSource}
                {syncTimestamp ? ` · ${syncTimestamp}` : ""}
              </span>
            ) : (
              <span className="inline-flex items-center gap-1.5 rounded-full border border-amber-200 bg-amber-50 px-3 py-1 text-xs font-semibold text-amber-800">
                <ShieldAlert className="h-3.5 w-3.5" />
                No Vector Synced Yet
              </span>
            )}

            <button
              type="button"
              onClick={() => setOverrideOpen((v) => !v)}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1.5 text-xs font-semibold text-slate-700 hover:bg-slate-100"
            >
              <Edit3 className="h-3.5 w-3.5" />
              {overrideOpen ? "Close Override" : "Manual Override"}
            </button>
          </div>
        </div>

        {!activeVector ? (
          <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-dashed border-amber-300 bg-amber-50/70 p-4 text-xs text-amber-900">
            <div>
              <p className="font-semibold">Waiting for Evaluator Strategy Vector (θ_evaluator ∈ [0, 1]²⁰)</p>
              <p className="mt-0.5 text-amber-800">
                Complete a human match in <strong>Tab 2</strong>, translate a strategy prompt in <strong>Tab 3</strong>, or run manual sliders in <strong>Tab 4</strong> to auto-sync here—or load a baseline vector for override testing.
              </p>
            </div>
            <button
              type="button"
              onClick={handleLoadNeutralForOverride}
              className="rounded-lg bg-amber-600 px-3 py-1.5 font-semibold text-white hover:bg-amber-700"
            >
              Load Neutral 0.50 Override
            </button>
          </div>
        ) : (
          <div className="space-y-2.5">
            {sourceMetadata && (
              <div className="flex flex-wrap items-center gap-2 text-xs text-slate-600">
                {sourceMetadata.title && (
                  <span className="rounded-md bg-slate-100 px-2 py-0.5 font-semibold text-slate-900">
                    {sourceMetadata.title}
                  </span>
                )}
                {sourceMetadata.summary && <span>{sourceMetadata.summary}</span>}
              </div>
            )}

            <div className="grid grid-cols-2 gap-1.5 sm:grid-cols-5 lg:grid-cols-10">
              {DEFAULT_GENE_METADATA.map((g, idx) => {
                const v = activeVector[idx] ?? 0.5;
                const isMacro = MACRO_INDICES.includes(idx);
                return (
                  <div
                    key={g.name}
                    title={`${g.label} (${g.name}): ${g.java_rule}`}
                    className={`rounded-md border px-2 py-1 text-[10px] ${
                      isMacro ? "border-indigo-200 bg-indigo-50/60" : "border-teal-200 bg-teal-50/60"
                    }`}
                  >
                    <div className="flex items-center justify-between font-mono">
                      <span className="font-bold text-slate-700">w{idx}</span>
                      {overrideOpen ? (
                        <input
                          type="number"
                          min={0}
                          max={1}
                          step={0.01}
                          value={v.toFixed(2)}
                          onChange={(e) => handleOverrideGene(idx, parseFloat(e.target.value))}
                          className="w-12 rounded border border-slate-300 bg-white px-1 text-right font-bold text-slate-900"
                        />
                      ) : (
                        <span className="font-bold text-slate-900">{v.toFixed(2)}</span>
                      )}
                    </div>
                    <div className="truncate text-[9px] text-slate-500">{g.label}</div>
                  </div>
                );
              })}
            </div>
          </div>
        )}
      </div>

      {/* Mode Switcher */}
      <div className="flex flex-wrap items-center gap-2">
        <button
          type="button"
          onClick={() => setMode("counter")}
          className={`flex items-center gap-2 rounded-xl border px-4 py-2.5 text-xs font-semibold transition-all ${
            mode === "counter"
              ? "border-indigo-600 bg-indigo-600 text-white shadow-xs"
              : "border-slate-200 bg-white text-slate-700 hover:bg-slate-50"
          }`}
        >
          <Cpu className="h-4 w-4" />
          Mode A · Counter-Evolve & Battle (Adaptive TD-CCEA)
        </button>

        <button
          type="button"
          onClick={() => setMode("direct")}
          className={`flex items-center gap-2 rounded-xl border px-4 py-2.5 text-xs font-semibold transition-all ${
            mode === "direct"
              ? "border-teal-600 bg-teal-600 text-white shadow-xs"
              : "border-slate-200 bg-white text-slate-700 hover:bg-slate-50"
          }`}
        >
          <Trophy className="h-4 w-4" />
          Mode B · Direct Championship Match (Pre-Evolved Champions)
        </button>
      </div>

      {/* MODE A: COUNTER-EVOLVE & BATTLE */}
      {mode === "counter" && (
        <div className="space-y-5">
          <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs space-y-4">
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-6 items-end">
              <div className="lg:col-span-2">
                <label className="mb-1 block text-xs font-semibold text-slate-700">
                  Counter-Evolution Algorithm
                </label>
                <select
                  value={counterAlgo}
                  onChange={(e) => setCounterAlgo(e.target.value)}
                  disabled={isCounterRunning}
                  className="w-full rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs text-slate-800"
                >
                  {COUNTER_ALGO_OPTIONS.map((a) => (
                    <option key={a.key} value={a.key}>
                      {a.label}
                    </option>
                  ))}
                </select>
              </div>

              <div>
                <label className="mb-1 block text-xs font-semibold text-slate-700">Generations</label>
                <input
                  type="number"
                  min={1}
                  max={25}
                  value={generations}
                  onChange={(e) => setGenerations(Math.max(1, parseInt(e.target.value, 10) || 5))}
                  disabled={isCounterRunning}
                  className="w-full rounded-lg border border-slate-200 px-3 py-2 font-mono text-xs"
                />
              </div>

              <div>
                <label className="mb-1 block text-xs font-semibold text-slate-700">Pop Size</label>
                <input
                  type="number"
                  min={4}
                  max={20}
                  value={popSize}
                  onChange={(e) => setPopSize(Math.max(4, parseInt(e.target.value, 10) || 6))}
                  disabled={isCounterRunning}
                  className="w-full rounded-lg border border-slate-200 px-3 py-2 font-mono text-xs"
                />
              </div>

              <div>
                <label className="mb-1 block text-xs font-semibold text-slate-700">Arena Map</label>
                <select
                  value={mapSize}
                  onChange={(e) => setMapSize(e.target.value)}
                  disabled={isCounterRunning}
                  className="w-full rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs text-slate-800"
                >
                  {MAP_CATALOG_OPTIONS.map((m) => (
                    <option key={m.id} value={m.id}>
                      {m.label}
                    </option>
                  ))}
                  <option value="32x32_progressive">32×32 Progressive Blockades</option>
                </select>
              </div>

              <div>
                <label className="mb-1 block text-xs font-semibold text-slate-700">
                  Showdown Games
                </label>
                <input
                  type="number"
                  min={2}
                  max={20}
                  value={h2hGames}
                  onChange={(e) => setH2hGames(Math.max(2, parseInt(e.target.value, 10) || 4))}
                  disabled={isCounterRunning}
                  className="w-full rounded-lg border border-slate-200 px-3 py-2 font-mono text-xs"
                />
              </div>
            </div>

            <div className="flex flex-wrap items-center gap-3">
              {!isCounterRunning ? (
                <button
                  type="button"
                  disabled={!activeVector}
                  onClick={handleStartCounter}
                  className="flex items-center gap-1.5 rounded-lg bg-indigo-600 px-4 py-2 text-xs font-semibold text-white shadow-xs hover:bg-indigo-700 disabled:opacity-50"
                >
                  <Play className="h-3.5 w-3.5" />
                  Start Counter-Evolution & Final Showdown
                </button>
              ) : (
                <button
                  type="button"
                  onClick={handleStopCounter}
                  className="flex items-center gap-1.5 rounded-lg bg-rose-600 px-4 py-2 text-xs font-semibold text-white hover:bg-rose-700"
                >
                  <Square className="h-3.5 w-3.5" />
                  Stop Evolution
                </button>
              )}

              <div className="flex items-center gap-2 text-xs text-slate-500">
                <span>K_eval per candidate:</span>
                <input
                  type="number"
                  min={1}
                  max={6}
                  value={kGames}
                  onChange={(e) => setKGames(Math.max(1, parseInt(e.target.value, 10) || 2))}
                  disabled={isCounterRunning}
                  className="w-14 rounded border border-slate-200 px-2 py-1 font-mono text-xs"
                />
              </div>
            </div>

            {counterError && (
              <div className="rounded-lg border border-rose-200 bg-rose-50 px-3 py-2 text-xs text-rose-700">
                {counterError}
              </div>
            )}
          </div>

          {/* Live Counter-Evolution Progress Table (Population Mean Metrics) */}
          {counterGens.length > 0 && (
            <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs space-y-3">
              <div className="flex items-center justify-between">
                <h3 className="text-sm font-bold text-slate-900">
                  Live Adaptation Telemetry — Population Mean Performance ({counterGens.length} / {generations} Gens)
                </h3>
                {counterDoc?.elapsed_seconds !== undefined && (
                  <span className="font-mono text-xs text-slate-500">
                    Elapsed: {counterDoc.elapsed_seconds}s
                  </span>
                )}
              </div>

              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead>
                    <tr className="border-b border-slate-200 text-[11px] text-slate-500">
                      <th className="py-1.5 pr-3">Gen</th>
                      <th className="py-1.5 pr-3">Pop Mean Win Rate</th>
                      <th className="py-1.5 pr-3">Pop Mean Trajectory e_i^t</th>
                      <th className="py-1.5 pr-3">Pop Mean Fitness</th>
                      <th className="py-1.5">Mean Mutation μ_i</th>
                    </tr>
                  </thead>
                  <tbody>
                    {counterGens.map((g) => (
                      <tr key={g.generation} className="border-b border-slate-100 font-mono">
                        <td className="py-1.5 pr-3 font-bold text-slate-800">G{g.generation}</td>
                        <td className="py-1.5 pr-3 font-semibold text-indigo-700">
                          {(g.mean_win_rate ?? g.best_win_rate).toFixed(1)}%
                        </td>
                        <td className="py-1.5 pr-3 text-teal-700">
                          {(g.mean_e_i ?? g.best_e_i).toFixed(3)}
                        </td>
                        <td className="py-1.5 pr-3 text-slate-700">
                          {(g.mean_fitness ?? g.best_fitness).toFixed(3)}
                        </td>
                        <td className="py-1.5 text-slate-600">{g.mean_mu_i.toFixed(4)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          {/* Counter-Evolution Showdown Scoreboard */}
          {counterDoc?.showdown && (
            <div className="rounded-xl border border-indigo-200 bg-white p-4 shadow-xs space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div>
                  <h3 className="text-base font-bold text-slate-900">
                    Head-to-Head Showdown Scoreboard ({counterDoc.algorithm_name} vs Evaluator θ)
                  </h3>
                  <p className="text-xs text-slate-500">
                    {counterDoc.showdown.total_games} alternating-side matches on {counterDoc.showdown.map_size}
                  </p>
                </div>

                <div className="flex flex-wrap gap-2">
                  <button
                    type="button"
                    onClick={() =>
                      counterDoc.champion_weights &&
                      watchMatchup(
                        counterDoc.champion_weights,
                        counterDoc.algorithm_name,
                        counterDoc.showdown!.map_size,
                        "web"
                      )
                    }
                    className="flex items-center gap-1.5 rounded-lg bg-slate-900 px-3 py-1.5 text-xs font-semibold text-white hover:bg-slate-800"
                  >
                    <Eye className="h-3.5 w-3.5" />
                    Watch Live Canvas Match
                  </button>
                  <button
                    type="button"
                    onClick={() =>
                      counterDoc.champion_weights &&
                      watchMatchup(
                        counterDoc.champion_weights,
                        counterDoc.algorithm_name,
                        counterDoc.showdown!.map_size,
                        "gui"
                      )
                    }
                    className="flex items-center gap-1.5 rounded-lg border border-slate-200 bg-slate-50 px-3 py-1.5 text-xs font-semibold text-slate-700 hover:bg-slate-100"
                  >
                    <Monitor className="h-3.5 w-3.5" />
                    Launch Swing GUI
                  </button>
                </div>
              </div>

              <div className="grid grid-cols-2 gap-3 sm:grid-cols-4 text-center">
                <div className="rounded-lg border border-indigo-200 bg-indigo-50 p-3">
                  <div className="text-[11px] font-semibold text-indigo-700">Evolved AI Wins</div>
                  <div className="mt-1 font-mono text-2xl font-bold text-indigo-900">
                    {counterDoc.showdown.ai_wins}
                  </div>
                </div>
                <div className="rounded-lg border border-rose-200 bg-rose-50 p-3">
                  <div className="text-[11px] font-semibold text-rose-700">Evaluator Wins</div>
                  <div className="mt-1 font-mono text-2xl font-bold text-rose-900">
                    {counterDoc.showdown.evaluator_wins}
                  </div>
                </div>
                <div className="rounded-lg border border-amber-200 bg-amber-50 p-3">
                  <div className="text-[11px] font-semibold text-amber-700">Draws</div>
                  <div className="mt-1 font-mono text-2xl font-bold text-amber-900">
                    {counterDoc.showdown.draws}
                  </div>
                </div>
                <div className="rounded-lg border border-emerald-200 bg-emerald-50 p-3">
                  <div className="text-[11px] font-semibold text-emerald-700">AI Win Rate</div>
                  <div className="mt-1 font-mono text-2xl font-bold text-emerald-900">
                    {counterDoc.showdown.ai_win_rate.toFixed(1)}%
                  </div>
                </div>
              </div>

              <div className="flex flex-wrap gap-2">
                {counterDoc.showdown.games.map((g) => (
                  <span
                    key={g.game}
                    className={`rounded-md border px-2.5 py-1 font-mono text-[11px] font-semibold ${
                      g.winner === "ai"
                        ? "border-indigo-200 bg-indigo-50 text-indigo-800"
                        : g.winner === "evaluator"
                        ? "border-rose-200 bg-rose-50 text-rose-800"
                        : "border-slate-200 bg-slate-50 text-slate-600"
                    }`}
                  >
                    G{g.game} ({g.ai_side}): {g.winner.toUpperCase()} · {g.cycles}c
                  </span>
                ))}
              </div>
            </div>
          )}
        </div>
      )}

      {/* MODE B: DIRECT CHAMPIONSHIP MATCH */}
      {mode === "direct" && (
        <div className="space-y-5">
          <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs space-y-4">
            <div>
              <h3 className="text-sm font-bold text-slate-900">
                Select Pre-Evolved Championship Rivals
              </h3>
              <p className="text-xs text-slate-500">
                Test θ_evaluator immediately against champions already evolved in the research benchmark without waiting for training.
              </p>
            </div>

            <div className="grid grid-cols-1 gap-2 sm:grid-cols-2 lg:grid-cols-4">
              {["cce", "td_up", "ec_sa_up", "std_ccea"].map((key) => {
                const info = champions[key];
                const label = info?.name || DEFAULT_ALGORITHMS[key]?.name || key;
                const checked = selectedRivals.includes(key);
                return (
                  <label
                    key={key}
                    className={`flex cursor-pointer items-start gap-2.5 rounded-lg border p-3 text-xs transition-colors ${
                      checked
                        ? "border-teal-400 bg-teal-50/70"
                        : "border-slate-200 bg-slate-50/40 hover:bg-slate-50"
                    }`}
                  >
                    <input
                      type="checkbox"
                      checked={checked}
                      onChange={() => toggleRival(key)}
                      className="mt-0.5 accent-teal-600"
                    />
                    <div className="min-w-0">
                      <div className="font-bold text-slate-900">{label}</div>
                      {info && (
                        <div className="mt-0.5 font-mono text-[10px] text-slate-500">
                          Bench WR: {info.overall_winrate.toFixed(1)}% · H2H: {info.h2h_winrate.toFixed(1)}%
                        </div>
                      )}
                    </div>
                  </label>
                );
              })}
            </div>

            <div className="grid grid-cols-1 gap-3 sm:grid-cols-3 items-end">
              <div>
                <label className="mb-1 block text-xs font-semibold text-slate-700">Arena Map</label>
                <select
                  value={directMapSize}
                  onChange={(e) => setDirectMapSize(e.target.value)}
                  className="w-full rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs text-slate-800"
                >
                  {MAP_CATALOG_OPTIONS.map((m) => (
                    <option key={m.id} value={m.id}>
                      {m.label}
                    </option>
                  ))}
                </select>
              </div>

              <div>
                <label className="mb-1 block text-xs font-semibold text-slate-700">
                  Games per Rival
                </label>
                <select
                  value={directGamesPerRival}
                  onChange={(e) => setDirectGamesPerRival(parseInt(e.target.value, 10))}
                  className="w-full rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs text-slate-800"
                >
                  <option value={2}>2 games (P0 + P1 alternating)</option>
                  <option value={4}>4 games (2× P0 + 2× P1)</option>
                  <option value={6}>6 games (3× P0 + 3× P1)</option>
                </select>
              </div>

              <button
                type="button"
                disabled={!activeVector || isDirectRunning}
                onClick={handleRunDirectChampionship}
                className="flex items-center justify-center gap-1.5 rounded-lg bg-teal-600 px-4 py-2 text-xs font-semibold text-white shadow-xs hover:bg-teal-700 disabled:opacity-50"
              >
                <Trophy className="h-3.5 w-3.5" />
                {isDirectRunning ? "Simulating Championship..." : "Run Direct Championship Battle"}
              </button>
            </div>

            {directError && (
              <div className="rounded-lg border border-rose-200 bg-rose-50 px-3 py-2 text-xs text-rose-700">
                {directError}
              </div>
            )}
          </div>

          {/* Direct Championship Scoreboard */}
          {directResult && (
            <div className="rounded-xl border border-teal-200 bg-white p-4 shadow-xs space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h3 className="text-base font-bold text-slate-900">
                    Direct Championship Results ({directResult.total_games} Total Games · {directResult.elapsed_seconds}s)
                  </h3>
                  <p className="text-xs text-slate-500">
                    Click any rival card below to watch its live match and inspect the 20D vector & Macro/Micro breakdown.
                  </p>
                </div>
              </div>

              <div className="grid grid-cols-2 gap-3 sm:grid-cols-4 text-center">
                <div className="rounded-lg border border-teal-200 bg-teal-50 p-3">
                  <div className="text-[11px] font-semibold text-teal-700">Rivals Total Wins</div>
                  <div className="mt-1 font-mono text-2xl font-bold text-teal-900">
                    {directResult.ai_wins}
                  </div>
                </div>
                <div className="rounded-lg border border-rose-200 bg-rose-50 p-3">
                  <div className="text-[11px] font-semibold text-rose-700">Evaluator Wins</div>
                  <div className="mt-1 font-mono text-2xl font-bold text-rose-900">
                    {directResult.evaluator_wins}
                  </div>
                </div>
                <div className="rounded-lg border border-amber-200 bg-amber-50 p-3">
                  <div className="text-[11px] font-semibold text-amber-700">Draws</div>
                  <div className="mt-1 font-mono text-2xl font-bold text-amber-900">
                    {directResult.draws}
                  </div>
                </div>
                <div className="rounded-lg border border-emerald-200 bg-emerald-50 p-3">
                  <div className="text-[11px] font-semibold text-emerald-700">Aggregate Rival WR</div>
                  <div className="mt-1 font-mono text-2xl font-bold text-emerald-900">
                    {directResult.ai_win_rate.toFixed(1)}%
                  </div>
                </div>
              </div>

              <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
                {directResult.matchups.map((m) => {
                  const isFeatured = featuredDirectMatchup?.key === m.key;
                  return (
                    <div
                      key={m.key}
                      onClick={() => setFeaturedRivalKey(m.key)}
                      className={`cursor-pointer rounded-lg border p-3 transition-all ${
                        isFeatured
                          ? "border-teal-500 bg-teal-50/70 ring-1 ring-teal-500"
                          : "border-slate-200 bg-white hover:border-slate-300"
                      }`}
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span className="truncate text-xs font-bold text-slate-900">{m.name}</span>
                        <span className="font-mono text-xs font-bold text-teal-700">
                          {m.ai_win_rate.toFixed(1)}%
                        </span>
                      </div>
                      <div className="mt-1.5 font-mono text-[11px] text-slate-600">
                        W:{m.ai_wins} · L:{m.evaluator_wins} · D:{m.draws}
                      </div>
                      <div className="mt-2.5 flex gap-1.5">
                        <button
                          type="button"
                          onClick={(e) => {
                            e.stopPropagation();
                            setFeaturedRivalKey(m.key);
                            watchMatchup(m.rival_weights, m.name, directResult.map_size, "web");
                          }}
                          className="flex flex-1 items-center justify-center gap-1 rounded bg-slate-900 px-2 py-1 text-[11px] font-semibold text-white hover:bg-slate-800"
                        >
                          <Eye className="h-3 w-3" />
                          Watch Live
                        </button>
                        <button
                          type="button"
                          onClick={(e) => {
                            e.stopPropagation();
                            watchMatchup(m.rival_weights, m.name, directResult.map_size, "gui");
                          }}
                          title="Launch native Java Swing window"
                          className="rounded border border-slate-200 bg-slate-50 px-2 py-1 text-[11px] font-semibold text-slate-700 hover:bg-slate-100"
                        >
                          <Monitor className="h-3 w-3" />
                        </button>
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          )}
        </div>
      )}

      {/* LIVE MATCH VIEWER + 20D OVERLAY + MACRO/MICRO BREAKDOWN */}
      {activeVector && (watchSessionId || activeComparison) && (
        <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
          <div className="lg:col-span-6">
            <LiveMatchViewer
              title={`Showdown Live Match (${activeComparison?.mapSize || mapSize})`}
              p0Label={watchLabels.p0}
              p1Label={watchLabels.p1}
              sessionId={watchSessionId}
              onLaunchSwingWindow={
                activeComparison
                  ? () =>
                      watchMatchup(
                        activeComparison.weights,
                        activeComparison.label,
                        activeComparison.mapSize,
                        "gui"
                      )
                  : undefined
              }
            />
          </div>

          {activeComparison && (
            <div className="lg:col-span-6 rounded-xl border border-slate-200 bg-white p-4 shadow-xs space-y-3">
              <div className="flex items-center justify-between">
                <h3 className="text-sm font-bold text-slate-900">
                  20D Radar Overlay ({activeComparison.label} vs Evaluator θ)
                </h3>
                <span className="font-mono text-[11px] text-slate-500">
                  {MACRO_INDICES.length} Macro + {MICRO_INDICES.length} Micro
                </span>
              </div>
              <DualMacroMicroRadar
                primary={activeComparison.weights}
                primaryLabel={activeComparison.label}
                primaryColor="#4F46E5"
                secondary={activeVector}
                secondaryLabel={`Evaluator θ (${vectorSource || "Override"})`}
                secondaryColor="#E11D48"
              />
            </div>
          )}
        </div>
      )}

      {activeVector && activeComparison && (
        <div className="space-y-5">
          {render20DBarComparison(activeComparison.weights, activeVector, activeComparison.label)}

          <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs space-y-3">
            <div>
              <h3 className="text-sm font-bold text-slate-900">
                Top 3 Macro & Top 3 Micro Tactical Breakdown
              </h3>
              <p className="text-xs text-slate-500">
                Largest gene divergences explaining how {activeComparison.label} adapts to and counters the Evaluator vector.
              </p>
            </div>
            {renderTop3MacroMicro(activeComparison.edges, activeComparison.label)}
          </div>
        </div>
      )}
    </div>
  );
}
