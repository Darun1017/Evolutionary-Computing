"use client";

import React, { useState } from "react";
import type {
  AlgorithmGenTelemetry,
  CandidateStatus,
  CandidateTelemetry,
  MechanicsBlock,
} from "@/types/research";
import { DEFAULT_ALGORITHMS, DEFAULT_GENE_METADATA, MACRO_INDICES, MICRO_INDICES } from "@/lib/api";

interface MechanicsInspectorProps {
  algorithms: Record<string, AlgorithmGenTelemetry>;
  activeKeys: string[];
  generation: number;
}

const STATUS_BADGES: Record<CandidateStatus, { label: string; cls: string }> = {
  elite_archived: {
    label: "Elite Archived (HoF)",
    cls: "bg-emerald-50 text-emerald-700 border-emerald-200",
  },
  failure_pruned: {
    label: "Failure Pruned (δ_f < 0.20)",
    cls: "bg-rose-50 text-rose-700 border-rose-200",
  },
  redundancy_pruned: {
    label: "Diversity Pruned (δ_s > 0.85)",
    cls: "bg-violet-50 text-violet-700 border-violet-200",
  },
  rescued_min_keep: {
    label: "Rescued Elite (min_keep)",
    cls: "bg-amber-50 text-amber-700 border-amber-200",
  },
  survivor: {
    label: "Survivor",
    cls: "bg-sky-50 text-sky-700 border-sky-200",
  },
};

export function MechanicsInspector({
  algorithms,
  activeKeys,
  generation,
}: MechanicsInspectorProps) {
  const [selectedAlgo, setSelectedAlgo] = useState<string>(activeKeys[0] || "cce");
  const [cceSubpop, setCceSubpop] = useState<"macro" | "micro">("macro");
  const [expandedCand, setExpandedCand] = useState<string | null>(null);
  const [subTab, setSubTab] = useState<"candidates" | "offspring" | "archive">("candidates");

  const activeKey = algorithms[selectedAlgo] ? selectedAlgo : activeKeys[0];
  const algo = activeKey ? algorithms[activeKey] : undefined;
  if (!algo) return null;

  let block: MechanicsBlock;
  let geneNamesForBlock: string[];
  if (algo.is_cce && "macro" in algo.mechanics) {
    block = cceSubpop === "macro" ? algo.mechanics.macro : algo.mechanics.micro;
    const indices = cceSubpop === "macro" ? MACRO_INDICES : MICRO_INDICES;
    geneNamesForBlock = indices.map((idx) => DEFAULT_GENE_METADATA[idx]?.name || `w${idx}`);
  } else {
    block = algo.mechanics as MechanicsBlock;
    geneNamesForBlock = DEFAULT_GENE_METADATA.map((g) => g.name);
  }

  const fp = algo.fingerprint;
  const sens = algo.sensitivity;

  return (
    <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs space-y-4">
      {/* Header & Algorithm Selector */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-100 pb-3">
        <div>
          <h3 className="text-sm font-semibold text-slate-900">
            Evolutionary Mechanics Inspector — Gen {generation}
          </h3>
          <p className="text-xs text-slate-500">
            Inspect pruning (δ_s = 0.85, δ_f = 0.20), Hall-of-Fame archiving (A_max = 15), trajectory scoring e_i^t, and adaptive mutation μ_i^t
          </p>
        </div>
        <div className="flex flex-wrap gap-1.5">
          {activeKeys.map((k) => {
            const info = DEFAULT_ALGORITHMS[k];
            const isSel = k === activeKey;
            return (
              <button
                key={k}
                type="button"
                onClick={() => setSelectedAlgo(k)}
                className={`flex items-center gap-1.5 rounded-lg border px-3 py-1.5 text-xs font-semibold transition ${
                  isSel
                    ? "border-slate-900 bg-slate-900 text-white shadow-xs"
                    : "border-slate-200 bg-slate-50 text-slate-700 hover:bg-slate-100"
                }`}
              >
                <span
                  className="inline-block h-2 w-2 rounded-full"
                  style={{ backgroundColor: info?.color || "#64748B" }}
                />
                {algorithms[k]?.name || info?.name || k}
              </button>
            );
          })}
        </div>
      </div>

      {/* CCE Sub-pop Toggle & Handshake */}
      {algo.is_cce && algo.handshake && (
        <div className="rounded-lg border border-indigo-200 bg-indigo-50/50 p-3 space-y-2">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <span className="text-xs font-semibold text-indigo-950">
                Cooperative Co-Evolution Split (8D Macro × 12D Micro) & Top-3 Partner Handshake
              </span>
              <p className="text-[11px] text-indigo-700">
                Each sub-agent is evaluated cooperatively with the Top-3 partners from the complementary sub-population.
              </p>
            </div>
            <div className="inline-flex rounded-lg border border-indigo-200 bg-white p-0.5 text-xs">
              <button
                type="button"
                onClick={() => setCceSubpop("macro")}
                className={`rounded-md px-2.5 py-1 font-semibold ${
                  cceSubpop === "macro" ? "bg-indigo-600 text-white" : "text-slate-700"
                }`}
              >
                Macro Sub-Pop (8D)
              </button>
              <button
                type="button"
                onClick={() => setCceSubpop("micro")}
                className={`rounded-md px-2.5 py-1 font-semibold ${
                  cceSubpop === "micro" ? "bg-indigo-600 text-white" : "text-slate-700"
                }`}
              >
                Micro Sub-Pop (12D)
              </button>
            </div>
          </div>
          <div className="grid grid-cols-1 gap-2 md:grid-cols-2">
            <div className="rounded-md bg-white/90 p-2 border border-indigo-100">
              <div className="text-[11px] font-semibold text-slate-700 mb-1">Top-3 Macro Partners (8D)</div>
              <div className="flex flex-wrap gap-1.5">
                {algo.handshake.top_macro_partners.map((p) => (
                  <span key={p.id} className="rounded bg-indigo-50 px-2 py-0.5 font-mono text-[11px] text-indigo-800 border border-indigo-200">
                    {p.id} (e={p.e_i.toFixed(2)}, sel={p.select_score.toFixed(2)})
                  </span>
                ))}
              </div>
            </div>
            <div className="rounded-md bg-white/90 p-2 border border-indigo-100">
              <div className="text-[11px] font-semibold text-slate-700 mb-1">Top-3 Micro Partners (12D)</div>
              <div className="flex flex-wrap gap-1.5">
                {algo.handshake.top_micro_partners.map((p) => (
                  <span key={p.id} className="rounded bg-indigo-50 px-2 py-0.5 font-mono text-[11px] text-indigo-800 border border-indigo-200">
                    {p.id} (e={p.e_i.toFixed(2)}, sel={p.select_score.toFixed(2)})
                  </span>
                ))}
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Algorithm-Specific Fingerprint & Sensitivity Diagnostics */}
      {(fp?.type === "modes_ot" || sens) && (
        <div className="grid grid-cols-1 gap-3 lg:grid-cols-2">
          {fp?.type === "modes_ot" && (
            <div className="rounded-lg border border-teal-200 bg-teal-50/40 p-3 space-y-2">
              <div className="flex items-center justify-between">
                <span className="text-xs font-semibold text-teal-950">
                  Multi-Modal Optimal Transport Fingerprint (F_t)
                </span>
                <span className="font-mono text-[11px] font-semibold text-teal-800">
                  M={fp.num_modes} modes | D_env={fp.d_env_prev?.toFixed(4) ?? "0.0000"} / D_max={fp.d_max}
                </span>
              </div>
              <div className="flex flex-wrap gap-2">
                {(fp.modes || []).map((m) => (
                  <div
                    key={m.mode_idx}
                    className="rounded-md border border-teal-200 bg-white px-2.5 py-1.5 text-[11px]"
                  >
                    <div className="font-mono font-semibold text-slate-800">
                      Mode #{m.mode_idx} · n={m.count} ({(m.weight * 100).toFixed(0)}%)
                    </div>
                    <div className="font-mono text-slate-500">rep fitness g_m = {m.rep_fitness.toFixed(3)}</div>
                  </div>
                ))}
              </div>
            </div>
          )}

          {sens && (
            <div className="rounded-lg border border-amber-200 bg-amber-50/40 p-3 space-y-2">
              <div className="flex items-center justify-between">
                <span className="text-xs font-semibold text-amber-950">
                  EC-SA Adaptive Ablation & Cholesky Interaction (L)
                </span>
                <span
                  className={`rounded-full px-2 py-0.5 font-mono text-[10px] font-bold ${
                    sens.ablated_this_gen
                      ? "bg-amber-600 text-white"
                      : "bg-white text-amber-800 border border-amber-300"
                  }`}
                >
                  {sens.ablated_this_gen ? "ABLATION CHECKPOINT TRIGGERED" : "CLUSTER MEMORY REUSED"}
                </span>
              </div>
              <div className="flex flex-wrap gap-3 font-mono text-[11px] text-amber-900">
                <span>d_prev={sens.d_prev.toFixed(3)}</span>
                <span>d_last={sens.d_last !== null ? sens.d_last.toFixed(3) : "init"} (τ_E={sens.tau_e})</span>
                <span>R={sens.reservoir_r.toFixed(3)} (τ_R={sens.tau_r})</span>
              </div>
              {sens.top_interactions.length > 0 && (
                <div className="flex flex-wrap gap-1.5">
                  {sens.top_interactions.slice(0, 5).map((pair, i) => (
                    <span
                      key={i}
                      className="rounded bg-white px-2 py-0.5 font-mono text-[10px] text-slate-700 border border-amber-200"
                    >
                      {pair.gene_i} ↔ {pair.gene_j}: {pair.strength.toFixed(2)}
                    </span>
                  ))}
                </div>
              )}
            </div>
          )}
        </div>
      )}

      {/* Mechanics Summary Badges */}
      <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-5">
        <div className="rounded-lg border border-emerald-200 bg-emerald-50/70 p-2.5">
          <div className="text-[11px] font-medium text-emerald-700">Elite Archived</div>
          <div className="font-mono text-lg font-bold text-emerald-900">
            {block.counts.elite_archived}
            <span className="ml-1 text-xs font-normal text-emerald-700">
              (HoF {block.archive_size}/{block.a_max})
            </span>
          </div>
        </div>
        <div className="rounded-lg border border-rose-200 bg-rose-50/70 p-2.5">
          <div className="text-[11px] font-medium text-rose-700">Failure Pruned (δ_f&lt;0.20)</div>
          <div className="font-mono text-lg font-bold text-rose-900">{block.counts.failure_pruned}</div>
        </div>
        <div className="rounded-lg border border-violet-200 bg-violet-50/70 p-2.5">
          <div className="text-[11px] font-medium text-violet-700">Diversity Pruned (δ_s&gt;0.85)</div>
          <div className="font-mono text-lg font-bold text-violet-900">{block.counts.redundancy_pruned}</div>
        </div>
        <div className="rounded-lg border border-sky-200 bg-sky-50/70 p-2.5">
          <div className="text-[11px] font-medium text-sky-700">Other Survivors</div>
          <div className="font-mono text-lg font-bold text-sky-900">
            {block.counts.survivor + block.counts.rescued_min_keep}
          </div>
        </div>
        <div className="rounded-lg border border-slate-200 bg-slate-50 p-2.5">
          <div className="text-[11px] font-medium text-slate-600">Mean μ_i^t / Mean e_i^t</div>
          <div className="font-mono text-sm font-bold text-slate-900 mt-0.5">
            {algo.metrics.mean_mu_i.toFixed(4)} / {algo.metrics.mean_e_i.toFixed(3)}
          </div>
        </div>
      </div>

      {/* Sub-Tabs: Candidates | Offspring Lineage | Hall of Fame */}
      <div className="flex items-center gap-2 border-b border-slate-200 pb-2">
        {[
          { id: "candidates", label: `Evaluated Population (${block.candidates.length})` },
          { id: "offspring", label: `Next-Gen Offspring Shifts (${block.offspring_produced.length})` },
          { id: "archive", label: `Hall of Fame Archive A (${block.archive.length}/${block.a_max})` },
        ].map((t) => (
          <button
            key={t.id}
            type="button"
            onClick={() => setSubTab(t.id as typeof subTab)}
            className={`rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
              subTab === t.id
                ? "bg-slate-900 text-white"
                : "bg-slate-100 text-slate-600 hover:bg-slate-200"
            }`}
          >
            {t.label}
          </button>
        ))}
      </div>

      {/* Sub-Tab 1: Candidates with Pruning Badges */}
      {subTab === "candidates" && (
        <div className="overflow-x-auto rounded-lg border border-slate-200">
          <table className="min-w-full divide-y divide-slate-200 text-xs">
            <thead className="bg-slate-50 text-slate-600">
              <tr>
                <th className="px-3 py-2 text-left font-semibold">Candidate</th>
                <th className="px-3 py-2 text-left font-semibold">Status & Pruning Reason</th>
                <th className="px-3 py-2 text-right font-semibold">Fitness f</th>
                <th className="px-3 py-2 text-right font-semibold">Win %</th>
                <th className="px-3 py-2 text-right font-semibold">Traj e_i^t</th>
                <th className="px-3 py-2 text-right font-semibold">Select Score</th>
                <th className="px-3 py-2 text-right font-semibold">Mutation μ_i^t</th>
                <th className="px-3 py-2 text-left font-semibold">Parent → Shift</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 bg-white">
              {block.candidates.map((c: CandidateTelemetry) => {
                const badge = STATUS_BADGES[c.status];
                const isExp = expandedCand === c.id;
                return (
                  <React.Fragment key={c.id}>
                    <tr
                      onClick={() => setExpandedCand(isExp ? null : c.id)}
                      className="cursor-pointer hover:bg-slate-50 transition"
                    >
                      <td className="whitespace-nowrap px-3 py-2 font-mono font-semibold text-slate-900">
                        #{c.rank} {c.id} {c.is_champion ? "★" : ""}
                      </td>
                      <td className="px-3 py-2">
                        <span className={`inline-block rounded-full border px-2 py-0.5 text-[11px] font-semibold ${badge.cls}`}>
                          {badge.label}
                        </span>
                        <div className="mt-0.5 text-[11px] text-slate-500">{c.prune_reason}</div>
                      </td>
                      <td className="whitespace-nowrap px-3 py-2 text-right font-mono">{c.fitness.toFixed(3)}</td>
                      <td className="whitespace-nowrap px-3 py-2 text-right font-mono">{c.win_rate.toFixed(0)}%</td>
                      <td className="whitespace-nowrap px-3 py-2 text-right font-mono font-semibold text-slate-900">
                        {c.e_i.toFixed(3)}
                      </td>
                      <td className="whitespace-nowrap px-3 py-2 text-right font-mono">{c.select_score.toFixed(3)}</td>
                      <td className="whitespace-nowrap px-3 py-2 text-right font-mono text-amber-700">
                        {c.mu_i.toFixed(4)}
                      </td>
                      <td className="whitespace-nowrap px-3 py-2 font-mono text-[11px] text-slate-600">
                        {c.lineage?.parent_id
                          ? c.lineage.is_elite_copy
                            ? `${c.lineage.parent_id} (elite copy)`
                            : `${c.lineage.parent_id} → Δ=${c.lineage.delta_l2.toFixed(3)}`
                          : "Seed (Gen 0)"}
                      </td>
                    </tr>
                    {isExp && (
                      <tr className="bg-slate-50/80">
                        <td colSpan={8} className="px-4 py-3">
                          <div className="text-[11px] font-semibold text-slate-700 mb-1.5">
                            Gene Values & Shift from Parent ({c.lineage?.parent_id || "Initial Seed"})
                          </div>
                          <div className="grid grid-cols-2 gap-1.5 sm:grid-cols-4 lg:grid-cols-5">
                            {c.params.map((val, j) => {
                              const d = c.lineage?.delta_params?.[j] ?? 0;
                              return (
                                <div key={j} className="rounded border border-slate-200 bg-white px-2 py-1 font-mono text-[10px]">
                                  <div className="truncate text-slate-500">{geneNamesForBlock[j]}</div>
                                  <div className="flex items-center justify-between font-semibold text-slate-900">
                                    <span>{val.toFixed(3)}</span>
                                    {d !== 0 && (
                                      <span className={d > 0 ? "text-emerald-600" : "text-rose-600"}>
                                        {d > 0 ? `+${d.toFixed(3)}` : d.toFixed(3)}
                                      </span>
                                    )}
                                  </div>
                                </div>
                              );
                            })}
                          </div>
                        </td>
                      </tr>
                    )}
                  </React.Fragment>
                );
              })}
            </tbody>
          </table>
        </div>
      )}

      {/* Sub-Tab 2: Parent -> Child Offspring Produced */}
      {subTab === "offspring" && (
        <div className="overflow-x-auto rounded-lg border border-slate-200">
          <table className="min-w-full divide-y divide-slate-200 text-xs">
            <thead className="bg-slate-50 text-slate-600">
              <tr>
                <th className="px-3 py-2 text-left font-semibold">Child ID</th>
                <th className="px-3 py-2 text-left font-semibold">Parent ID</th>
                <th className="px-3 py-2 text-left font-semibold">Reproduction Type</th>
                <th className="px-3 py-2 text-right font-semibold">Parent e_i^t</th>
                <th className="px-3 py-2 text-right font-semibold">Mutation μ_i^t</th>
                <th className="px-3 py-2 text-right font-semibold">Normalized ΔL2</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 bg-white">
              {block.offspring_produced.map((o, i) => (
                <tr key={`${o.child_id}-${i}`}>
                  <td className="px-3 py-2 font-mono font-semibold text-slate-900">{o.child_id}</td>
                  <td className="px-3 py-2 font-mono text-slate-700">{o.parent_id}</td>
                  <td className="px-3 py-2">
                    <span
                      className={`rounded-full px-2 py-0.5 text-[11px] font-semibold ${
                        o.is_elite_copy
                          ? "bg-emerald-50 text-emerald-700 border border-emerald-200"
                          : "bg-sky-50 text-sky-700 border border-sky-200"
                      }`}
                    >
                      {o.is_elite_copy ? "Strict Elite Carryover" : "Tournament Mutated Offspring"}
                    </span>
                  </td>
                  <td className="px-3 py-2 text-right font-mono">{o.parent_e_i.toFixed(3)}</td>
                  <td className="px-3 py-2 text-right font-mono text-amber-700">{o.parent_mu_i.toFixed(4)}</td>
                  <td className="px-3 py-2 text-right font-mono font-semibold">{o.delta_l2.toFixed(4)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {/* Sub-Tab 3: Hall of Fame Archive */}
      {subTab === "archive" && (
        <div className="overflow-x-auto rounded-lg border border-slate-200">
          <table className="min-w-full divide-y divide-slate-200 text-xs">
            <thead className="bg-slate-50 text-slate-600">
              <tr>
                <th className="px-3 py-2 text-left font-semibold">HoF Rank</th>
                <th className="px-3 py-2 text-left font-semibold">Archive Member ID</th>
                <th className="px-3 py-2 text-right font-semibold">Select Score</th>
                <th className="px-3 py-2 text-right font-semibold">Traj e_i</th>
                <th className="px-3 py-2 text-right font-semibold">Fitness f</th>
                <th className="px-3 py-2 text-right font-semibold">Win %</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 bg-white">
              {block.archive.map((a) => (
                <tr key={`${a.id}-${a.rank}`}>
                  <td className="px-3 py-2 font-mono font-semibold text-emerald-700">#{a.rank}</td>
                  <td className="px-3 py-2 font-mono text-slate-900">{a.id}</td>
                  <td className="px-3 py-2 text-right font-mono font-semibold">{a.select_score.toFixed(3)}</td>
                  <td className="px-3 py-2 text-right font-mono">{a.e_i.toFixed(3)}</td>
                  <td className="px-3 py-2 text-right font-mono">{a.fitness.toFixed(3)}</td>
                  <td className="px-3 py-2 text-right font-mono">{a.win_rate.toFixed(0)}%</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
