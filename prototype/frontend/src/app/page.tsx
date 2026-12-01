"use client";

import React, { useEffect, useState } from "react";
import { Cpu, Gamepad2, GitCompareArrows, Swords } from "lucide-react";
import { fetchHealth } from "@/lib/api";
import { Tab1CoEvolution } from "@/components/Tab1CoEvolution";
import { Tab2EvaluatorArena } from "@/components/Tab2EvaluatorArena";
import { Tab3CounterShowdown } from "@/components/Tab3CounterShowdown";

type TabId = "tab1" | "tab2" | "tab3";

export default function HomePage() {
  const [activeTab, setActiveTab] = useState<TabId>("tab1");
  const [backendOnline, setBackendOnline] = useState<boolean | null>(null);

  // Shared state passed from Tab 2 -> Tab 3
  const [evaluatorVector, setEvaluatorVector] = useState<number[] | null>(null);
  const [evaluatorSourceLabel, setEvaluatorSourceLabel] = useState<string>("");

  useEffect(() => {
    let mounted = true;
    const check = async () => {
      try {
        await fetchHealth();
        if (mounted) setBackendOnline(true);
      } catch {
        if (mounted) setBackendOnline(false);
      }
    };
    check();
    const timer = setInterval(check, 8000);
    return () => {
      mounted = false;
      clearInterval(timer);
    };
  }, []);

  const handleSendToTab3 = (theta: number[], label: string) => {
    setEvaluatorVector(theta);
    setEvaluatorSourceLabel(label);
    setActiveTab("tab3");
  };

  return (
    <div className="min-h-screen flex flex-col bg-slate-50">
      {/* Top Research Header */}
      <header className="sticky top-0 z-30 border-b border-slate-200 bg-white/95 backdrop-blur">
        <div className="mx-auto max-w-7xl px-4 py-3 sm:px-6">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-3">
              <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-slate-900 text-white shadow-xs">
                <Cpu className="h-5 w-5" />
              </div>
              <div>
                <h1 className="text-sm font-bold tracking-tight text-slate-900 sm:text-base">
                  Trajectory-Driven Co-Evolutionary RTS Showcase (TD-CCEA)
                </h1>
                <p className="font-mono text-[11px] text-slate-500">
                  θ ∈ [0, 1]²⁰ (8 Macro + 12 Micro) · Engine: Codes/SEM7_ERv2.py × Java microRTS
                </p>
              </div>
            </div>

            <div className="flex items-center gap-2">
              <span
                className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 font-mono text-[11px] font-semibold ${
                  backendOnline === true
                    ? "border-emerald-200 bg-emerald-50 text-emerald-800"
                    : backendOnline === false
                    ? "border-rose-200 bg-rose-50 text-rose-800"
                    : "border-slate-200 bg-slate-100 text-slate-600"
                }`}
              >
                <span
                  className={`h-2 w-2 rounded-full ${
                    backendOnline === true
                      ? "bg-emerald-500"
                      : backendOnline === false
                      ? "bg-rose-500"
                      : "bg-slate-400"
                  }`}
                />
                {backendOnline === true
                  ? "FastAPI + Java microRTS Online"
                  : backendOnline === false
                  ? "Backend Offline (port 8000)"
                  : "Connecting..."}
              </span>
            </div>
          </div>

          {/* 3 Primary Tabs */}
          <nav className="mt-3 flex flex-wrap gap-1.5">
            <button
              type="button"
              onClick={() => setActiveTab("tab1")}
              className={`inline-flex items-center gap-2 rounded-lg border px-3.5 py-2 text-xs font-semibold transition ${
                activeTab === "tab1"
                  ? "border-slate-900 bg-slate-900 text-white shadow-xs"
                  : "border-slate-200 bg-white text-slate-700 hover:bg-slate-100"
              }`}
            >
              <GitCompareArrows className="h-3.5 w-3.5" />
              Tab 1 · Multi-Algorithm Co-Evolution
            </button>
            <button
              type="button"
              onClick={() => setActiveTab("tab2")}
              className={`inline-flex items-center gap-2 rounded-lg border px-3.5 py-2 text-xs font-semibold transition ${
                activeTab === "tab2"
                  ? "border-slate-900 bg-slate-900 text-white shadow-xs"
                  : "border-slate-200 bg-white text-slate-700 hover:bg-slate-100"
              }`}
            >
              <Gamepad2 className="h-3.5 w-3.5" />
              Tab 2 · Evaluator Arena (Human vs. Bot)
            </button>
            <button
              type="button"
              onClick={() => setActiveTab("tab3")}
              className={`inline-flex items-center gap-2 rounded-lg border px-3.5 py-2 text-xs font-semibold transition ${
                activeTab === "tab3"
                  ? "border-slate-900 bg-slate-900 text-white shadow-xs"
                  : "border-slate-200 bg-white text-slate-700 hover:bg-slate-100"
              }`}
            >
              <Swords className="h-3.5 w-3.5" />
              Tab 3 · Counter-Evolution & Showdown
              {evaluatorVector && (
                <span className="rounded-full bg-amber-500 px-1.5 py-0.2 font-mono text-[10px] font-bold text-white">
                  θ_eval ready
                </span>
              )}
            </button>
          </nav>
        </div>
      </header>

      {/* Main Content — All tabs remain mounted to preserve active SSE/WS streams */}
      <main className="mx-auto w-full max-w-7xl flex-1 px-4 py-5 sm:px-6">
        <div className={activeTab === "tab1" ? "block" : "hidden"}>
          <Tab1CoEvolution />
        </div>
        <div className={activeTab === "tab2" ? "block" : "hidden"}>
          <Tab2EvaluatorArena onSendToTab3={handleSendToTab3} />
        </div>
        <div className={activeTab === "tab3" ? "block" : "hidden"}>
          <Tab3CounterShowdown
            evaluatorVector={evaluatorVector}
            evaluatorSourceLabel={evaluatorSourceLabel}
            onUpdateEvaluatorVector={(vec) => {
              setEvaluatorVector(vec);
              setEvaluatorSourceLabel("Manual Preset");
            }}
          />
        </div>
      </main>
    </div>
  );
}
