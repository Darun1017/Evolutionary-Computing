import type {
  AlgorithmInfo,
  ChampionInfo,
  CounterEvolutionDoc,
  DirectChampionshipResult,
  GeminiTranslationResult,
  GeneMetadata,
  MapCatalogItem,
  RunDocument,
  RunListItem,
} from "@/types/research";

export const API_BASE =
  process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000";

export const WS_BASE = API_BASE.replace(/^http/, "ws");

export const MACRO_INDICES = [0, 1, 2, 6, 14, 15, 17, 18];
export const MICRO_INDICES = [3, 4, 5, 7, 8, 9, 10, 11, 12, 13, 16, 19];

export const DEFAULT_GENE_METADATA: GeneMetadata[] = [
  { index: 0, name: "worker_ratio", label: "Worker Ratio", group: "Macro", java_rule: "Post-barracks worker cap = max(1, int(maxWorkers * w0))" },
  { index: 1, name: "max_workers", label: "Max Workers", group: "Macro", java_rule: "Worker cap = 1 + int(w1 * 11) [1..12 workers]" },
  { index: 2, name: "expand_threshold", label: "Expand Threshold", group: "Macro", java_rule: "w2 < 0.5 triggers 2nd Base when nBarracks>0 & nArmy>=2" },
  { index: 3, name: "light_preference", label: "Light Unit Pref", group: "Micro", java_rule: "Light share = w3 / (w3 + w4 + w5)" },
  { index: 4, name: "heavy_preference", label: "Heavy Unit Pref", group: "Micro", java_rule: "Heavy share = w4 / (w3 + w4 + w5)" },
  { index: 5, name: "ranged_preference", label: "Ranged Unit Pref", group: "Micro", java_rule: "Ranged share = w5 / (w3 + w4 + w5)" },
  { index: 6, name: "barracks_timing", label: "Barracks Timing", group: "Macro", java_rule: "Extra resource buffer = int(w6 * 8) before building Barracks" },
  { index: 7, name: "aggression", label: "Aggression", group: "Micro", java_rule: "Offensive attack eagerness & timing" },
  { index: 8, name: "attack_threshold", label: "Attack Threshold", group: "Micro", java_rule: "Min army size before push = 1 + int(w8 * 5) [1..6]" },
  { index: 9, name: "defend_radius", label: "Defend Radius", group: "Micro", java_rule: "Base defense perimeter = 2 + int(w9 * 14) [2..16 tiles]" },
  { index: 10, name: "target_priority", label: "Target Priority", group: "Micro", java_rule: "<0.4 prioritizes workers/bases; >0.6 prioritizes military" },
  { index: 11, name: "defense_trigger", label: "Defense Trigger", group: "Micro", java_rule: "w11 > 0.4 pulls army back to defend when rushed" },
  { index: 12, name: "counter_rush", label: "Counter Rush", group: "Micro", java_rule: "w12 > 0.4 commits workers*w12 to fight early rushes" },
  { index: 13, name: "tech_switch", label: "Tech Switch", group: "Micro", java_rule: "Adapts unit mix across Light/Heavy/Ranged" },
  { index: 14, name: "economy_pressure", label: "Economy Pressure", group: "Macro", java_rule: "w14 > 0.5 adds -20 distance bonus to enemy harvesters/bases" },
  { index: 15, name: "scout_priority", label: "Scout Priority", group: "Macro", java_rule: "w15 > 0.5 dispatches early scout worker (cycle < 100)" },
  { index: 16, name: "group_attack", label: "Group Attack", group: "Micro", java_rule: "w16 > 0.5 holds units near base until attackThreshold reached" },
  { index: 17, name: "second_barracks", label: "Second Barracks", group: "Macro", java_rule: "w17 > 0.4 constructs 2nd Barracks when nArmy >= 2" },
  { index: 18, name: "worker_fight_ratio", label: "Worker Fight Ratio", group: "Macro", java_rule: "Permanent combat workers = int(freeWorkers * w18)" },
  { index: 19, name: "focus_fire", label: "Focus Fire", group: "Micro", java_rule: "w19 > 0.5 concentrates simultaneous attacks on single target" },
];

export const DEFAULT_ALGORITHMS: Record<string, AlgorithmInfo> = {
  cce: {
    key: "cce",
    name: "CCE-TDCCEA",
    family: "CCE-TDCCEA",
    description: "Cooperative Co-Evolution (8D Macro / 12D Micro split, Top-3 partner handshake)",
    color: "#4F46E5",
  },
  td_up: {
    key: "td_up",
    name: "TD-CCEA-Upgraded",
    family: "TD-CCEA",
    description: "Monolithic 20D with Divisive 2-Means multi-modal OT fingerprinting",
    color: "#0D9488",
  },
  ec_sa_up: {
    key: "ec_sa_up",
    name: "EC-SA-TDCCEA-Upgraded",
    family: "SA-TDCCEA",
    description: "Environment-Conditioned Sensitivity-Adaptive with ablation checkpointing & Cholesky covariance",
    color: "#D97706",
  },
  cce_up: {
    key: "cce_up",
    name: "CCE-TDCCEA-Upgraded",
    family: "CCE-TDCCEA",
    description: "Cooperative 8D/12D Co-Evolution with per-subpop OT modes",
    color: "#6366F1",
  },
  td: {
    key: "td",
    name: "TD-CCEA",
    family: "TD-CCEA",
    description: "Classical monolithic 20D centroid TD-CCEA",
    color: "#0284C7",
  },
  sa: {
    key: "sa",
    name: "SA-TDCCEA",
    family: "SA-TDCCEA",
    description: "Static sensitivity-adaptive TD-CCEA",
    color: "#EA580C",
  },
  ec_sa: {
    key: "ec_sa",
    name: "EC-SA-TDCCEA",
    family: "SA-TDCCEA",
    description: "73D Fingerprint EC-SA-TDCCEA",
    color: "#B45309",
  },
};

export const OPPONENT_OPTIONS = [
  { value: "LightRush", label: "LightRush (Fast Infantry)" },
  { value: "WorkerRush", label: "WorkerRush (Early All-In)" },
  { value: "EconomyMilitaryRush", label: "EconomyMilitaryRush (Hybrid)" },
  { value: "HeavyDefense", label: "HeavyDefense (Turtle & Counter)" },
  { value: "RangedRush", label: "RangedRush (Kiting DPS)" },
  { value: "EconomyRush", label: "EconomyRush (Macro Scaling)" },
  { value: "WorkerRushPlusPlus", label: "WorkerRushPlusPlus (Aggressive)" },
  { value: "ROTATING_BOTS", label: "Rotating All 7 Bots (Paper Eval)" },
  { value: "RIVALS", label: "Co-Evolutionary Rivals (Algos vs Algos)" },
];

export async function fetchHealth() {
  const res = await fetch(`${API_BASE}/api/health`);
  if (!res.ok) throw new Error(`Health check failed: ${res.status}`);
  return res.json();
}

export async function listStoredRuns(): Promise<RunListItem[]> {
  const res = await fetch(`${API_BASE}/api/runs`);
  if (!res.ok) throw new Error(`Failed to list runs: ${res.status}`);
  const data = await res.json();
  return data.runs || [];
}

export async function loadStoredRun(runId: string): Promise<RunDocument> {
  const res = await fetch(`${API_BASE}/api/runs/${encodeURIComponent(runId)}`);
  if (!res.ok) throw new Error(`Failed to load run: ${res.status}`);
  return res.json();
}

export async function startLiveRun(payload: {
  algorithms: string[];
  target_opponent: string;
  generations: number;
  pop_size: number;
  map_mode: string;
  k_games: number;
  val_games: number;
  workers: number;
  seed: number;
}): Promise<{ run_id: string }> {
  const res = await fetch(`${API_BASE}/api/runs/start`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) throw new Error(`Failed to start run: ${res.status}`);
  return res.json();
}

export async function stopLiveRun(runId: string): Promise<void> {
  await fetch(`${API_BASE}/api/runs/${encodeURIComponent(runId)}/stop`, {
    method: "POST",
  });
}

export async function startArenaSession(payload: {
  mode: "web" | "gui";
  opponent_bot: string;
  map_size: "8x8" | "16x16";
  max_cycles?: number;
  period_ms?: number;
}): Promise<{ session_id: string; mode: string; opponent_bot: string; map_size: string }> {
  const res = await fetch(`${API_BASE}/api/arena/start`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) throw new Error(`Failed to start arena: ${res.status}`);
  return res.json();
}

export async function sendArenaCommand(sessionId: string, command: string): Promise<void> {
  await fetch(`${API_BASE}/api/arena/${encodeURIComponent(sessionId)}/command`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ command }),
  });
}

export async function stopArenaSession(sessionId: string): Promise<void> {
  await fetch(`${API_BASE}/api/arena/${encodeURIComponent(sessionId)}/stop`, {
    method: "POST",
  });
}

export async function startCounterEvolution(payload: {
  algorithm: string;
  theta_evaluator: number[];
  generations: number;
  pop_size: number;
  map_size: string;
  k_games: number;
  h2h_games: number;
  workers: number;
}): Promise<{ counter_id: string }> {
  const res = await fetch(`${API_BASE}/api/counter/start`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) throw new Error(`Failed to start counter-evolution: ${res.status}`);
  return res.json();
}

export async function stopCounterEvolution(counterId: string): Promise<void> {
  await fetch(`${API_BASE}/api/counter/${encodeURIComponent(counterId)}/stop`, {
    method: "POST",
  });
}

export async function fetchCounterResult(counterId: string): Promise<CounterEvolutionDoc> {
  const res = await fetch(`${API_BASE}/api/counter/${encodeURIComponent(counterId)}`);
  if (!res.ok) throw new Error(`Counter result not ready`);
  return res.json();
}

export const MAP_CATALOG_OPTIONS: MapCatalogItem[] = [
  { id: "16x16", label: "16×16 Standard (basesWorkers16x16)", path: "maps/16x16/basesWorkers16x16.xml", size: "16x16" },
  { id: "arena_chambers_32x32", label: "32×32 Arena Chambers", path: "maps/arena_chambers_32x32.xml", size: "32x32" },
  { id: "chambers32x32", label: "32×32 Chambers", path: "maps/chambers32x32.xml", size: "32x32" },
  { id: "fortress_corridors_32x32", label: "32×32 Fortress Corridors", path: "maps/fortress_corridors_32x32.xml", size: "32x32" },
  { id: "cross_barricade_32x32", label: "32×32 Cross Barricade", path: "maps/cross_barricade_32x32.xml", size: "32x32" },
  { id: "basesWorkers32x32A", label: "32×32 Open Bases", path: "maps/basesWorkers32x32A.xml", size: "32x32" },
];

export const ARENA_BOT_OPTIONS = [
  "LightRush",
  "WorkerRush",
  "EconomyRush",
  "HeavyDefense",
  "RangedRush",
  "EvolvedBrainAI",
  "EconomyMilitaryRush",
  "WorkerRushPlusPlus",
];

export async function watchShowdownMatch(payload: {
  p0_weights: number[];
  p1_weights?: number[];
  p1_bot?: string;
  map_size: string;
  mode: "web" | "gui";
  period_ms?: number;
  max_cycles?: number;
}): Promise<{ mode: string; session_id?: string; pid?: number }> {
  const res = await fetch(`${API_BASE}/api/match/watch`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) throw new Error(`Failed to start visual viewer: ${res.status}`);
  return res.json();
}

export async function startHumanMatch(payload: {
  opponent_bot: string;
  map_size: string;
  max_cycles?: number;
}): Promise<{ session_id: string; opponent_bot: string; map_path: string }> {
  const res = await fetch(`${API_BASE}/api/human-match/start`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) throw new Error(`Failed to launch Human RTS window: ${res.status}`);
  return res.json();
}

export async function finishHumanMatch(sessionId: string): Promise<void> {
  await fetch(`${API_BASE}/api/human-match/${encodeURIComponent(sessionId)}/finish`, {
    method: "POST",
  });
}

export async function stopHumanMatch(sessionId: string): Promise<void> {
  await fetch(`${API_BASE}/api/human-match/${encodeURIComponent(sessionId)}/stop`, {
    method: "POST",
  });
}

export async function translateGeminiStrategy(payload: {
  prompt: string;
  api_key?: string;
}): Promise<GeminiTranslationResult> {
  const res = await fetch(`${API_BASE}/api/gemini/translate`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    let msg = `Gemini API error (${res.status})`;
    try {
      const err = await res.json();
      if (err.detail) msg = err.detail;
    } catch {}
    throw new Error(msg);
  }
  return res.json();
}

export async function fetchPreEvolvedChampions(): Promise<Record<string, ChampionInfo>> {
  const res = await fetch(`${API_BASE}/api/champions`);
  if (!res.ok) throw new Error(`Failed to load champions`);
  const d = await res.json();
  return d.champions || {};
}

export async function runDirectChampionship(payload: {
  theta_evaluator: number[];
  map_size: string;
  games_per_rival: number;
  rival_keys?: string[];
}): Promise<DirectChampionshipResult> {
  const res = await fetch(`${API_BASE}/api/championship/run`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) throw new Error(`Direct Championship failed: ${res.status}`);
  return res.json();
}
