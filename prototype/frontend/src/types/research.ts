export interface GeneMetadata {
  index: number;
  name: string;
  label: string;
  group: "Macro" | "Micro";
  java_rule: string;
}

export interface AlgorithmInfo {
  key: string;
  name: string;
  family: string;
  description: string;
  color: string;
}

export interface MapSnapshot {
  width: number;
  height: number;
  progressive: boolean;
  total_walls: number;
  terrain_count?: number;
  breakable_count?: number;
  new_terrain: number;
  new_breakable: number;
  bfs_reachable: boolean;
  terrain_walls: number[][];
  breakable_walls: number[][];
}

export interface CandidateLineage {
  parent_id: string | null;
  is_elite_copy: boolean;
  delta_l2: number;
  delta_params: number[];
  parent_e_i: number;
  parent_mu_i: number;
}

export type CandidateStatus =
  | "elite_archived"
  | "survivor"
  | "redundancy_pruned"
  | "failure_pruned"
  | "rescued_min_keep";

export interface CandidateTelemetry {
  id: string;
  rank: number;
  is_champion: boolean;
  status: CandidateStatus;
  prune_reason: string;
  matched_survivor_id: string | null;
  similarity: number | null;
  fitness: number;
  win_rate: number;
  e_i: number;
  select_score: number;
  mu_i: number;
  history_len: number;
  params: number[];
  lineage: CandidateLineage | null;
}

export interface ArchiveEntry {
  id: string;
  rank: number;
  fitness: number;
  win_rate: number;
  e_i: number;
  select_score: number;
  mu_i: number;
  params: number[];
}

export interface OffspringRecord {
  child_id: string;
  parent_id: string;
  is_elite_copy: boolean;
  parent_e_i: number;
  parent_mu_i: number;
  delta_l2: number;
  delta_params: number[];
}

export interface MechanicsBlock {
  counts: Record<CandidateStatus, number>;
  archive_size: number;
  a_max: number;
  delta_s: number;
  delta_f: number;
  min_keep: number;
  candidates: CandidateTelemetry[];
  archive: ArchiveEntry[];
  offspring_produced: OffspringRecord[];
}

export interface ModeEntry {
  mode_idx: number;
  count: number;
  weight: number;
  rep_fitness: number;
  theta: number[];
}

export interface FingerprintTelemetry {
  type: "centroid" | "modes_ot" | "fingerprint_73d";
  num_modes?: number;
  dim?: number;
  d_max?: number;
  d_env_prev?: number | null;
  modes?: ModeEntry[];
  macro_centroid?: number[];
  micro_centroid?: number[];
  macro_modes?: FingerprintTelemetry;
  micro_modes?: FingerprintTelemetry;
  centroid?: number[];
}

export interface SensitivityTelemetry {
  ablated_this_gen: boolean;
  d_prev: number;
  d_last: number | null;
  reservoir_r: number;
  tau_e: number;
  tau_r: number;
  b_max: number;
  memory_clusters: number[];
  sensitivity_scores: number[];
  mutation_scales: number[];
  top_interactions: { gene_i: string; gene_j: string; strength: number }[];
}

export interface HandshakePartner {
  id: string;
  e_i: number;
  select_score: number;
  params: number[];
}

export interface AlgorithmGenTelemetry {
  key: string;
  name: string;
  is_cce: boolean;
  elapsed_sec: number;
  metrics: {
    best_fitness: number;
    mean_fitness: number;
    best_win_rate: number;
    mean_win_rate: number;
    best_e_i: number;
    mean_e_i: number;
    best_macro_e_i?: number;
    best_micro_e_i?: number;
    mean_mu_i: number;
  };
  champion_20d: number[];
  hof_champion_20d?: number[];
  population_matrix_20d: number[][];
  fingerprint?: FingerprintTelemetry | null;
  sensitivity?: SensitivityTelemetry | null;
  handshake?: {
    top_macro_partners: HandshakePartner[];
    top_micro_partners: HandshakePartner[];
    best_macro_id: string;
    best_micro_id: string;
  };
  mechanics:
    | MechanicsBlock
    | {
        counts: Record<CandidateStatus, number>;
        macro: MechanicsBlock;
        micro: MechanicsBlock;
      };
}

export interface GenerationRecord {
  generation: number;
  opponent: string;
  map: MapSnapshot;
  algorithms: Record<string, AlgorithmGenTelemetry>;
  timestamp: string;
}

export interface RunDocument {
  run_id: string;
  created_at: string;
  status: string;
  config: {
    algorithms: string[];
    algorithm_names: string[];
    target_opponent: string;
    eval_mode: string;
    generations: number;
    pop_size: number;
    map_mode: string;
    map_width: number;
    map_height: number;
    k_games: number;
    val_games: number;
    workers: number;
    seed: number;
    is_mock: boolean;
  };
  gene_metadata: GeneMetadata[];
  macro_indices: number[];
  micro_indices: number[];
  generations: GenerationRecord[];
  validation: Record<
    string,
    {
      name: string;
      overall_win_rate: number;
      per_opponent: Record<string, number>;
      champion_weights: number[];
    }
  >;
  elapsed_seconds: number;
}

export interface RunListItem {
  run_id: string;
  filename: string;
  created_at: string;
  status: string;
  config: RunDocument["config"];
  generations_completed: number;
  validation: RunDocument["validation"];
  elapsed_seconds: number;
}

export interface ArenaUnit {
  id: number;
  type: "Resource" | "Base" | "Barracks" | "Worker" | "Light" | "Heavy" | "Ranged";
  player: number; // -1 neutral, 0 blue (human/AI), 1 red (bot)
  x: number;
  y: number;
  hp: number;
  max_hp: number;
  res: number;
  action: string;
  producing?: string;
}

export interface ArenaTelemetry {
  workers_built: number;
  peak_workers: number;
  barracks_built: number;
  first_barracks_cycle: number;
  resources_at_first_barracks: number;
  second_barracks_cycle: number;
  second_base_cycle: number;
  light_built: number;
  heavy_built: number;
  ranged_built: number;
  first_attack_cycle: number;
  army_at_first_attack: number;
  total_attack_commands: number;
  attacks_on_economy: number;
  attacks_on_military: number;
  threat_episodes: number;
  defensive_responses: number;
  cycles_played: number;
  events: string[];
}

export interface ArenaState {
  time: number;
  width: number;
  height: number;
  terrain: string;
  p0_resources: number;
  p1_resources: number;
  paused: boolean;
  period_ms: number;
  auto_harvest: boolean;
  units: ArenaUnit[];
  telemetry: ArenaTelemetry;
  theta_preview?: number[];
  archetype_preview?: string;
}

export interface ExtractedGene extends GeneMetadata {
  value: number;
  evidence: string;
}

export interface ExtractedStrategy {
  vector: number[];
  archetype: string;
  genes: ExtractedGene[];
  summary: {
    workers_built: number;
    peak_workers: number;
    barracks_built: number;
    first_barracks_cycle: number;
    first_attack_cycle: number;
    unit_mix: { Light: number; Heavy: number; Ranged: number };
    cycles_played: number;
  };
}

export interface MatchEndPayload {
  winner: number; // 0 P0 win, 1 P1 win, -1 draw
  cycles: number;
  stopped_early: boolean;
  telemetry: ArenaTelemetry;
  extracted: ExtractedStrategy;
  final_state: ArenaState;
}

export interface CounterGenEntry {
  generation: number;
  best_fitness: number;
  mean_fitness?: number;
  best_win_rate: number;
  mean_win_rate?: number;
  best_e_i: number;
  mean_e_i?: number;
  mean_mu_i: number;
  champion_20d: number[];
  counter_deltas: number[];
}

export interface ShowdownGame {
  game: number;
  ai_side: string;
  winner: "ai" | "evaluator" | "draw";
  cycles: number;
}

export interface TacticalEdge {
  index: number;
  name: string;
  label: string;
  group: "Macro" | "Micro";
  ai_value: number;
  evaluator_value: number;
  delta: number;
  abs_delta: number;
  insight: string;
}

export interface CounterEvolutionDoc {
  counter_id: string;
  algorithm: string;
  algorithm_name: string;
  theta_evaluator: number[];
  generations: CounterGenEntry[];
  champion_weights: number[] | null;
  showdown: {
    total_games: number;
    ai_wins: number;
    evaluator_wins: number;
    draws: number;
    ai_win_rate: number;
    games: ShowdownGame[];
    tactical_edges: TacticalEdge[];
    map_size: string;
  } | null;
  status: string;
  elapsed_seconds?: number;
}

export type StrategySource =
  | "Tab 2: Human RTS Gameplay"
  | "Tab 3: Gemini Prompt Strategy"
  | "Tab 4: Manual 20D Sliders";

export interface SyncedStrategyMetadata {
  title?: string;
  summary?: string;
  opponent?: string;
  map?: string;
  winner?: number;
  cycles?: number;
  prompt?: string;
  genes?: ExtractedGene[];
  telemetry?: Record<string, unknown>;
}

export interface MapCatalogItem {
  id: string;
  label: string;
  path: string;
  size: string;
}

export interface HumanMatchResult {
  session_id: string;
  winner: number;
  cycles: number;
  opponent: string;
  map: string;
  vector: number[];
  archetype: string;
  genes: ExtractedGene[];
  telemetry: ArenaTelemetry;
  summary: ExtractedStrategy["summary"];
}

export interface GeminiTranslationResult {
  strategy_name: string;
  summary: string;
  prompt: string;
  vector: number[];
  genes: ExtractedGene[];
  model: string;
  fallback_used?: boolean;
  fallback_reason?: string | null;
}

export interface ChampionInfo {
  key: string;
  name: string;
  family: string;
  overall_winrate: number;
  h2h_winrate: number;
  weights: number[];
}

export interface DirectChampionshipMatchup {
  key: string;
  name: string;
  rival_weights: number[];
  ai_wins: number;
  evaluator_wins: number;
  draws: number;
  ai_win_rate: number;
  games: ShowdownGame[];
  tactical_edges: TacticalEdge[];
}

export interface DirectChampionshipResult {
  map_size: string;
  games_per_rival: number;
  total_games: number;
  ai_wins: number;
  evaluator_wins: number;
  draws: number;
  ai_win_rate: number;
  theta_evaluator: number[];
  matchups: DirectChampionshipMatchup[];
  featured_rival: DirectChampionshipMatchup | null;
  elapsed_seconds: number;
}
