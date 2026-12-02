"use client";

import React, { useState } from "react";
import { CheckCircle2, ChevronDown, ChevronUp, KeyRound, Sparkles } from "lucide-react";
import {
  ARENA_BOT_OPTIONS,
  MACRO_INDICES,
  MAP_CATALOG_OPTIONS,
  MICRO_INDICES,
  translateGeminiStrategy,
} from "@/lib/api";
import { useStrategyContext } from "@/context/StrategyContext";
import type { GeminiTranslationResult } from "@/types/research";
import { DualMacroMicroRadar } from "@/components/Charts";
import { LiveMatchViewer, launchWatchSession } from "@/components/LiveMatchViewer";

const EXAMPLE_PROMPTS = [
  "Aggressive early light-unit rush with minimal workers, immediate barracks, and continuous pressure on enemy harvesters.",
  "Heavy economy boom: build up to 9 workers, expand to a second base, build two barracks, and push late-game with heavy and ranged units.",
  "Balanced turtle defense with wide defense perimeter, strong rush-countering workers, and grouped ranged timing attacks.",
];

export function Tab3GeminiStrategy() {
  const { setSyncedStrategy, vectorSource } = useStrategyContext();

  const [prompt, setPrompt] = useState(EXAMPLE_PROMPTS[0]);
  const [apiKey, setApiKey] = useState("");
  const [showKeyInput, setShowKeyInput] = useState(false);
  const [opponentBot, setOpponentBot] = useState("LightRush");
  const [mapSize, setMapSize] = useState("16x16");

  const [isTranslating, setIsTranslating] = useState(false);
  const [geminiResult, setGeminiResult] = useState<GeminiTranslationResult | null>(null);
  const [watchSessionId, setWatchSessionId] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const handleTranslateAndRun = async () => {
    setErrorMsg(null);
    setIsTranslating(true);
    try {
      const res = await translateGeminiStrategy({
        prompt,
        api_key: apiKey.trim() || undefined,
      });
      setGeminiResult(res);

      // Auto-sync immediately to Tab 5 global state
      setSyncedStrategy(res.vector, "Tab 3: Gemini Prompt Strategy", {
        title: res.strategy_name,
        summary: res.summary,
        prompt: res.prompt,
        opponent: opponentBot,
        map: mapSize,
        genes: res.genes,
      });

      // Immediately execute live visual microRTS match
      const watch = await launchWatchSession(res.vector, { bot: opponentBot }, mapSize, "web");
      if (watch.session_id) {
        setWatchSessionId(watch.session_id);
      }
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to translate strategy");
    } finally {
      setIsTranslating(false);
    }
  };

  return (
    <div className="space-y-5">
      {/* Prompt & Match Configuration */}
      <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-3">
          <div className="flex items-center gap-2.5">
            <Sparkles className="h-5 w-5 text-teal-600" />
            <div>
              <h2 className="text-base font-bold text-slate-900">
                Tab 3 · Natural Language Strategy Prompt (Gemini → 20D → Live Map)
              </h2>
              <p className="text-xs text-slate-500">
                Describe any RTS playstyle in plain English. Gemini translates it into a validated θ_gemini ∈ [0, 1]²⁰ vector, runs it live in microRTS, and auto-syncs to Tab 5.
              </p>
            </div>
          </div>
          {vectorSource === "Tab 3: Gemini Prompt Strategy" && geminiResult && (
            <span className="inline-flex items-center gap-1.5 rounded-full border border-emerald-200 bg-emerald-50 px-3 py-1 text-xs font-semibold text-emerald-800">
              <CheckCircle2 className="h-3.5 w-3.5" />
              Auto-Synced to Tab 5
            </span>
          )}
        </div>

        {/* Example Prompt Chips */}
        <div className="flex flex-wrap gap-1.5">
          {EXAMPLE_PROMPTS.map((ex, idx) => (
            <button
              key={idx}
              type="button"
              onClick={() => setPrompt(ex)}
              className="rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1 text-left text-[11px] font-medium text-slate-700 hover:bg-slate-100"
            >
              Example {idx + 1}: {ex.slice(0, 58)}...
            </button>
          ))}
        </div>

        <textarea
          rows={3}
          value={prompt}
          onChange={(e) => setPrompt(e.target.value)}
          placeholder="Describe your desired RTS economy, expansion, unit composition, and combat micro..."
          className="w-full rounded-lg border border-slate-300 bg-white p-3 text-sm text-slate-900 focus:border-teal-600 focus:outline-none"
        />

        {/* Collapsible API Key Override */}
        <div>
          <button
            type="button"
            onClick={() => setShowKeyInput((s) => !s)}
            className="inline-flex items-center gap-1.5 text-xs font-medium text-slate-600 hover:text-slate-900"
          >
            <KeyRound className="h-3.5 w-3.5" />
            Optional GEMINI_API_KEY override (defaults to backend environment key)
            {showKeyInput ? <ChevronUp className="h-3.5 w-3.5" /> : <ChevronDown className="h-3.5 w-3.5" />}
          </button>
          {showKeyInput && (
            <input
              type="password"
              value={apiKey}
              onChange={(e) => setApiKey(e.target.value)}
              placeholder="AIza... (leave empty to use server GEMINI_API_KEY)"
              className="mt-2 w-full max-w-md rounded-lg border border-slate-300 bg-white px-3 py-1.5 font-mono text-xs"
            />
          )}
        </div>

        <div className="grid grid-cols-1 gap-3 sm:grid-cols-3 items-end">
          <label className="block space-y-1">
            <span className="text-xs font-semibold text-slate-700">Opponent Bot</span>
            <select
              value={opponentBot}
              onChange={(e) => setOpponentBot(e.target.value)}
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
              className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs font-medium text-slate-800"
            >
              {MAP_CATALOG_OPTIONS.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.label}
                </option>
              ))}
            </select>
          </label>

          <button
            type="button"
            disabled={isTranslating || prompt.trim().length < 3}
            onClick={handleTranslateAndRun}
            className="inline-flex items-center justify-center gap-2 rounded-lg bg-teal-600 px-4 py-2 text-xs font-bold text-white shadow-xs hover:bg-teal-700 disabled:opacity-50"
          >
            <Sparkles className="h-3.5 w-3.5" />
            {isTranslating ? "Translating with Gemini..." : "Translate & Run on Map"}
          </button>
        </div>

        {errorMsg && (
          <div className="rounded-lg border border-rose-200 bg-rose-50 px-3 py-2 text-xs font-medium text-rose-700">
            {errorMsg}
          </div>
        )}

        {geminiResult?.fallback_used && (
          <div className="rounded-lg border border-amber-200 bg-amber-50 px-3 py-2 text-xs font-medium text-amber-800">
            Backup 20D Strategy Activated ({geminiResult.model}): {geminiResult.fallback_reason || "Gemini model unavailable"} — simulation and Tab 5 auto-sync are running with this backup vector.
          </div>
        )}
      </div>

      {/* Live Map Simulation + Extracted Gemini 20D Strategy */}
      {geminiResult && (
        <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
          <LiveMatchViewer
            title={`Live Simulation — ${geminiResult.strategy_name}`}
            p0Label={`Gemini (${geminiResult.strategy_name})`}
            p1Label={opponentBot}
            sessionId={watchSessionId}
            onLaunchSwingWindow={() =>
              launchWatchSession(geminiResult.vector, { bot: opponentBot }, mapSize, "gui")
            }
          />

          <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs space-y-3">
            <div>
              <div className="flex items-center justify-between gap-2">
                <h3 className="text-sm font-bold text-slate-900">
                  {geminiResult.strategy_name}
                </h3>
                <span className="rounded bg-slate-100 px-2 py-0.5 font-mono text-[10px] text-slate-600">
                  {geminiResult.model}
                </span>
              </div>
              <p className="mt-1 text-xs text-slate-600">{geminiResult.summary}</p>
            </div>
            <DualMacroMicroRadar
              primary={geminiResult.vector}
              primaryLabel="θ_gemini"
              primaryColor="#0D9488"
            />
          </div>
        </div>
      )}

      {geminiResult && (
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
          {[
            { title: "8 Macro-Economy Parameters", indices: MACRO_INDICES },
            { title: "12 Micro-Combat Parameters", indices: MICRO_INDICES },
          ].map((grp) => (
            <div key={grp.title} className="rounded-xl border border-slate-200 bg-white overflow-hidden shadow-xs">
              <div className="bg-slate-50 px-3 py-2 text-xs font-semibold text-slate-700 border-b border-slate-200">
                {grp.title}
              </div>
              <div className="divide-y divide-slate-100">
                {grp.indices.map((idx) => {
                  const g = geminiResult.genes[idx];
                  return (
                    <div key={idx} className="px-3 py-2 text-xs space-y-0.5">
                      <div className="flex items-center justify-between">
                        <span className="font-semibold text-slate-900">
                          <span className="font-mono text-slate-500 mr-1.5">w{idx}</span>
                          {g.label}
                        </span>
                        <span className="font-mono font-bold text-teal-700">{g.value.toFixed(4)}</span>
                      </div>
                      <p className="text-[11px] text-slate-500">{g.evidence}</p>
                    </div>
                  );
                })}
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
