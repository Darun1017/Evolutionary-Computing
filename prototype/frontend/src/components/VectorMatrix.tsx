"use client";

import React, { useState } from "react";
import type { AlgorithmGenTelemetry, GeneMetadata } from "@/types/research";
import { DEFAULT_ALGORITHMS, DEFAULT_GENE_METADATA, MACRO_INDICES, MICRO_INDICES } from "@/lib/api";

interface VectorMatrixProps {
  algorithms: Record<string, AlgorithmGenTelemetry>;
  activeKeys: string[];
  geneMetadata?: GeneMetadata[];
}

function heatBg(v: number): string {
  // Clean light-to-deep blue/indigo gradient readable with dark or white text
  const clamped = Math.max(0, Math.min(1, v));
  const lightness = Math.round(97 - clamped * 47); // 97% -> 50%
  return `hsl(217, 78%, ${lightness}%)`;
}

export function VectorMatrix({
  algorithms,
  activeKeys,
  geneMetadata = DEFAULT_GENE_METADATA,
}: VectorMatrixProps) {
  const [selectedPopAlgo, setSelectedPopAlgo] = useState<string>(activeKeys[0] || "cce");
  const [viewMode, setViewMode] = useState<"champions" | "population">("champions");

  const effectiveAlgo = algorithms[selectedPopAlgo] ? selectedPopAlgo : activeKeys[0];
  const popAlgoData = effectiveAlgo ? algorithms[effectiveAlgo] : undefined;

  const renderGeneGroup = (title: string, badge: string, indices: number[]) => (
    <div className="space-y-2">
      <div className="flex items-center gap-2">
        <span className="rounded-md bg-slate-900 px-2 py-0.5 font-mono text-[11px] font-semibold text-white">
          {badge}
        </span>
        <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-600">{title}</h4>
      </div>
      <div className="overflow-x-auto rounded-lg border border-slate-200">
        {viewMode === "champions" ? (
          <table className="min-w-full divide-y divide-slate-200 text-xs">
            <thead className="bg-slate-50">
              <tr>
                <th className="px-2.5 py-2 text-left font-semibold text-slate-600">Algorithm</th>
                {indices.map((idx) => (
                  <th
                    key={idx}
                    title={geneMetadata[idx]?.java_rule}
                    className="px-2 py-2 text-center font-mono text-[10px] font-semibold text-slate-700"
                  >
                    <div>w{idx}</div>
                    <div className="max-w-[74px] truncate font-sans font-normal text-slate-500">
                      {geneMetadata[idx]?.label}
                    </div>
                  </th>
                ))}
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 bg-white">
              {activeKeys.map((k) => {
                const algo = algorithms[k];
                if (!algo) return null;
                const info = DEFAULT_ALGORITHMS[k];
                return (
                  <tr key={k}>
                    <td className="whitespace-nowrap px-2.5 py-2 font-medium text-slate-900">
                      <div className="flex items-center gap-1.5">
                        <span
                          className="inline-block h-2.5 w-2.5 rounded-full"
                          style={{ backgroundColor: info?.color || "#334155" }}
                        />
                        <span>{algo.name}</span>
                      </div>
                    </td>
                    {indices.map((idx) => {
                      const val = algo.champion_20d[idx] ?? 0;
                      return (
                        <td
                          key={idx}
                          className="px-1.5 py-1.5 text-center font-mono text-[11px] font-semibold"
                          style={{
                            backgroundColor: heatBg(val),
                            color: val > 0.65 ? "#FFFFFF" : "#0F172A",
                          }}
                          title={`${geneMetadata[idx]?.name}: ${val.toFixed(4)} (${geneMetadata[idx]?.java_rule})`}
                        >
                          {val.toFixed(2)}
                        </td>
                      );
                    })}
                  </tr>
                );
              })}
            </tbody>
          </table>
        ) : (
          <table className="min-w-full divide-y divide-slate-200 text-xs">
            <thead className="bg-slate-50">
              <tr>
                <th className="px-2.5 py-2 text-left font-semibold text-slate-600">Rank / Ind</th>
                {indices.map((idx) => (
                  <th
                    key={idx}
                    title={geneMetadata[idx]?.java_rule}
                    className="px-2 py-2 text-center font-mono text-[10px] font-semibold text-slate-700"
                  >
                    <div>w{idx}</div>
                    <div className="max-w-[74px] truncate font-sans font-normal text-slate-500">
                      {geneMetadata[idx]?.label}
                    </div>
                  </th>
                ))}
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 bg-white">
              {(popAlgoData?.population_matrix_20d || []).map((vec, rIdx) => (
                <tr key={rIdx}>
                  <td className="whitespace-nowrap px-2.5 py-1.5 font-mono text-[11px] font-semibold text-slate-700">
                    #{rIdx + 1} {rIdx === 0 ? "★" : ""}
                  </td>
                  {indices.map((idx) => {
                    const val = vec[idx] ?? 0;
                    return (
                      <td
                        key={idx}
                        className="px-1.5 py-1 text-center font-mono text-[11px]"
                        style={{
                          backgroundColor: heatBg(val),
                          color: val > 0.65 ? "#FFFFFF" : "#0F172A",
                        }}
                      >
                        {val.toFixed(2)}
                      </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
    </div>
  );

  return (
    <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <div>
          <h3 className="text-sm font-semibold text-slate-900">
            20-Dimensional Strategy Vector Matrix & Heatmap (θ ∈ [0, 1]²⁰)
          </h3>
          <p className="text-xs text-slate-500">
            Exact split from SEM7_ERv2.py: 8 Macro-Economy genes + 12 Micro-Combat genes
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <div className="inline-flex rounded-lg border border-slate-200 bg-slate-50 p-0.5 text-xs">
            <button
              type="button"
              onClick={() => setViewMode("champions")}
              className={`rounded-md px-2.5 py-1 font-medium transition ${
                viewMode === "champions" ? "bg-white text-slate-900 shadow-xs" : "text-slate-600"
              }`}
            >
              Champions Comparison
            </button>
            <button
              type="button"
              onClick={() => setViewMode("population")}
              className={`rounded-md px-2.5 py-1 font-medium transition ${
                viewMode === "population" ? "bg-white text-slate-900 shadow-xs" : "text-slate-600"
              }`}
            >
              Active Population Matrix
            </button>
          </div>
          {viewMode === "population" && (
            <select
              value={effectiveAlgo}
              onChange={(e) => setSelectedPopAlgo(e.target.value)}
              className="rounded-lg border border-slate-200 bg-white px-2.5 py-1 text-xs font-medium text-slate-700"
            >
              {activeKeys.map((k) => (
                <option key={k} value={k}>
                  {algorithms[k]?.name || k}
                </option>
              ))}
            </select>
          )}
        </div>
      </div>

      <div className="space-y-4">
        {renderGeneGroup("Macro-Economy Parameters (Indices 0,1,2,6,14,15,17,18)", "8D MACRO", MACRO_INDICES)}
        {renderGeneGroup("Micro-Combat Parameters (Indices 3,4,5,7,8,9,10,11,12,13,16,19)", "12D MICRO", MICRO_INDICES)}
      </div>
    </div>
  );
}
