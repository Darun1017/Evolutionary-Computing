"use client";

import React, { useEffect, useState } from "react";
import {
  Cpu,
  Gamepad2,
  GitCompareArrows,
  Sliders,
  Sparkles,
  Swords,
} from "lucide-react";
import { fetchHealth } from "@/lib/api";
import { StrategyProvider, useStrategyContext } from "@/context/StrategyContext";
import { Tab1CoEvolution } from "@/components/Tab1CoEvolution";
import { Tab2HumanArena } from "@/components/Tab2HumanArena";
import { Tab3GeminiStrategy } from "@/components/Tab3GeminiStrategy";
import { Tab4ManualSliders } from "@/components/Tab4ManualSliders";
import { Tab5FinalShowdown } from "@/components/Tab5FinalShowdown";

type TabId = "tab1" | "tab2" | "tab3" | "tab4" | "tab5";

function ShowcaseShell() {
  const [activeTab, setActiveTab] = useState<TabId>("tab1");
  const [backendOnline, setBackendOnline] = useState<boolean | null>(null);
  const { evaluatorVector, vectorSource } = useStrategyContext();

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

  const tabs: {
    id: TabId;
    label: string;
    icon: React.ReactNode;
    badge?: string;
  }[] = [
    {
      id: "tab1",
      label: "Tab 1 · Multi-Algorithm Co-Evolution",
      icon: <GitCompareArrows className="h-3.5 w-3.5" />,
    },
    {
      id: "tab2",
      label: "Tab 2 · Human RTS Arena",
      icon: <Gamepad2 className="h-3.5 w-3.5" />,
      badge: vectorSource === "Tab 2: Human RTS Gameplay" ? "Synced" : undefined,
    },
    {
      id: "tab3",
      label: "Tab 3 · Gemini Prompt Strategy",
      icon: <Sparkles className="h-3.5 w-3.5" />,
      badge: vectorSource === "Tab 3: Gemini Prompt Strategy" ? "Synced" : undefined,
    },
    {
      id: "tab4",
      label: "Tab 4 · Manual 20D Sliders",
      icon: <Sliders className="h-3.5 w-3.5" />,
      badge: vectorSource === "Tab 4: Manual 20D Sliders" ? "Synced" : undefined,
    },
    {
      id: "tab5",
      label: "Tab 5 · Final Showdown Arena",
      icon: <Swords className="h-3.5 w-3.5" />,
      badge: evaluatorVector ? "θ_eval ready" : undefined,
    },
  ];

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
              {vectorSource && (
                <span className="hidden md:inline-flex items-center gap-1.5 rounded-full border border-indigo-200 bg-indigo-50 px-2.5 py-1 text-[11px] font-semibold text-indigo-800">
                  Synced: {vectorSource}
                </span>
              )}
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

          {/* 5 Primary Tabs */}
          <nav className="mt-3 flex flex-wrap gap-1.5">
            {tabs.map((tab) => {
              const isActive = activeTab === tab.id;
              return (
                <button
                  key={tab.id}
                  type="button"
                  onClick={() => setActiveTab(tab.id)}
                  className={`inline-flex items-center gap-2 rounded-lg border px-3 py-2 text-xs font-semibold transition ${
                    isActive
                      ? "border-slate-900 bg-slate-900 text-white shadow-xs"
                      : "border-slate-200 bg-white text-slate-700 hover:bg-slate-100"
                  }`}
                >
                  {tab.icon}
                  {tab.label}
                  {tab.badge && (
                    <span
                      className={`rounded-full px-1.5 py-0.2 font-mono text-[10px] font-bold ${
                        tab.id === "tab5"
                          ? "bg-amber-500 text-white"
                          : isActive
                          ? "bg-emerald-400 text-slate-900"
                          : "bg-emerald-100 text-emerald-800"
                      }`}
                    >
                      {tab.badge}
                    </span>
                  )}
                </button>
              );
            })}
          </nav>
        </div>
      </header>

      {/* Main Content — All 5 tabs stay mounted to preserve active streams & state */}
      <main className="mx-auto w-full max-w-7xl flex-1 px-4 py-5 sm:px-6">
        <div className={activeTab === "tab1" ? "block" : "hidden"}>
          <Tab1CoEvolution />
        </div>
        <div className={activeTab === "tab2" ? "block" : "hidden"}>
          <Tab2HumanArena />
        </div>
        <div className={activeTab === "tab3" ? "block" : "hidden"}>
          <Tab3GeminiStrategy />
        </div>
        <div className={activeTab === "tab4" ? "block" : "hidden"}>
          <Tab4ManualSliders />
        </div>
        <div className={activeTab === "tab5" ? "block" : "hidden"}>
          <Tab5FinalShowdown />
        </div>
      </main>
    </div>
  );
}

export default function HomePage() {
  return (
    <StrategyProvider>
      <ShowcaseShell />
    </StrategyProvider>
  );
}
