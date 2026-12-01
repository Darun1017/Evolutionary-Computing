"""
engine.py
Exact wrapper around Codes/SEM7_ERv2.py with candidate-level telemetry
instrumentation, dynamic/static map selection, clean Java process management,
and Tab 3 adversarial counter-evolution against theta_evaluator.
"""

import json
import math
import os
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
CODES_DIR = REPO_ROOT / "Codes"
if str(CODES_DIR) not in sys.path:
    sys.path.insert(0, str(CODES_DIR))

import SEM7_ERv2 as sem7  # noqa: E402
from strategy_extractor import GENE_METADATA, MACRO_INDICES, MICRO_INDICES, WEIGHT_NAMES  # noqa: E402


ALGORITHM_INFO: Dict[str, Dict[str, Any]] = {
    "cce": {
        "key": "cce",
        "name": "CCE-TDCCEA",
        "family": "CCE-TDCCEA",
        "description": "Cooperative Co-Evolution (8D Macro / 12D Micro split, Top-3 partner handshake, sub-pop centroid similarity)",
        "color": "#4F46E5",
    },
    "td_up": {
        "key": "td_up",
        "name": "TD-CCEA-Upgraded",
        "family": "TD-CCEA",
        "description": "Monolithic 20D with Divisive 2-Means multi-modal fingerprinting & Hungarian Optimal Transport (D_max=0.40)",
        "color": "#0D9488",
    },
    "ec_sa_up": {
        "key": "ec_sa_up",
        "name": "EC-SA-TDCCEA-Upgraded",
        "family": "SA-TDCCEA",
        "description": "Environment-Conditioned Sensitivity-Adaptive with OT fingerprinting, ablation checkpointing & Cholesky covariance mutation",
        "color": "#D97706",
    },
    "cce_up": {
        "key": "cce_up",
        "name": "CCE-TDCCEA-Upgraded",
        "family": "CCE-TDCCEA",
        "description": "Cooperative 8D/12D Co-Evolution upgraded with per-subpop multi-modal OT fingerprinting",
        "color": "#6366F1",
    },
    "td": {
        "key": "td",
        "name": "TD-CCEA",
        "family": "TD-CCEA",
        "description": "Classical monolithic 20D Trajectory-Driven CCEA with population centroid environment",
        "color": "#0284C7",
    },
    "sa": {
        "key": "sa",
        "name": "SA-TDCCEA",
        "family": "SA-TDCCEA",
        "description": "Static sensitivity-adaptive TD-CCEA using sensitivity_scores.json",
        "color": "#EA580C",
    },
    "ec_sa": {
        "key": "ec_sa",
        "name": "EC-SA-TDCCEA",
        "family": "SA-TDCCEA",
        "description": "73D Fingerprint EC-SA-TDCCEA with dynamic sensitivity clusters & Cholesky covariance",
        "color": "#B45309",
    },
}

DEFAULT_ALGORITHMS = ["cce", "td_up", "ec_sa_up"]
AVAILABLE_OPPONENTS = list(sem7.OPPONENT_ROTATION) + ["HeavyRush", "RandomBiased"]

_ACTIVE_POOLS_LOCK = threading.Lock()
_ACTIVE_POOLS: set = set()


def stop_all_active_pools() -> None:
    with _ACTIVE_POOLS_LOCK:
        pools = list(_ACTIVE_POOLS)
    for pool in pools:
        try:
            pool.stop()
        except Exception:
            pass


class MapAwareGamePool(sem7.ParallelGamePool):
    """
    Extends SEM7_ERv2.ParallelGamePool with explicit per-run map_path
    and win/loss/draw outcome breakdown while keeping exact SEM7_ERv2 Java pipes.
    """

    def __init__(self, n_workers: int, map_path: str, is_mock: bool = False):
        super().__init__(n_workers=n_workers, is_mock=is_mock)
        self.map_path = map_path
        self._stopped = False

    def start(self) -> None:
        super().start()
        with _ACTIVE_POOLS_LOCK:
            _ACTIVE_POOLS.add(self)

    def stop(self) -> None:
        if self._stopped:
            return
        self._stopped = True
        with _ACTIVE_POOLS_LOCK:
            _ACTIVE_POOLS.discard(self)
        # Ensure all servers (both queued and active) are terminated cleanly
        for srv in list(self.servers):
            try:
                srv.stop()
            except Exception:
                pass
        while not self.pool_queue.empty():
            try:
                self.pool_queue.get_nowait()
            except Exception:
                break

    def eval_batch_vs_bot_detailed(
        self, weight_list: List[List[float]], opponent: str, k_games: int
    ) -> Tuple[List[float], List[float]]:
        map_rel = self.map_path

        def _eval_one(w: List[float]) -> Tuple[float, float]:
            s = self.pool_queue.get()
            try:
                score = 0.0
                wins = 0
                for _ in range(k_games):
                    w_res, _ = s.run_game(w, opponent, map_path=map_rel)
                    if w_res == 0:
                        score += 1.0
                        wins += 1
                    elif w_res == -1:
                        score += sem7.DRAW_SCORE
                return score / k_games, (wins / k_games) * 100.0
            finally:
                self.pool_queue.put(s)

        with ThreadPoolExecutor(max_workers=self.n_workers) as ex:
            res = list(ex.map(_eval_one, weight_list))
        return [r[0] for r in res], [r[1] for r in res]

    def eval_batch_vs_bot(self, weight_list, opponent, k_games):
        fits, _ = self.eval_batch_vs_bot_detailed(weight_list, opponent, k_games)
        return fits

    def eval_batch_vs_agents_detailed(
        self, weight_list: List[List[float]], opponent_weights_list: List[List[float]], k_games: int = 1
    ) -> Tuple[List[float], List[float]]:
        map_rel = self.map_path

        def _eval_one(w: List[float]) -> Tuple[float, float]:
            s = self.pool_queue.get()
            try:
                n = len(opponent_weights_list)
                if n == 0:
                    return 0.0, 0.0
                score = 0.0
                wins = 0
                total_g = n * k_games
                for g_idx in range(k_games):
                    for i, opp_w in enumerate(opponent_weights_list):
                        swap = ((i + g_idx) % 2 == 1)
                        if not swap:
                            winner, _ = s.run_game_evolved_vs_evolved(w, opp_w, map_path=map_rel)
                            if winner == 0:
                                score += 1.0
                                wins += 1
                            elif winner == -1:
                                score += sem7.DRAW_SCORE
                        else:
                            winner, _ = s.run_game_evolved_vs_evolved(opp_w, w, map_path=map_rel)
                            if winner == 1:
                                score += 1.0
                                wins += 1
                            elif winner == -1:
                                score += sem7.DRAW_SCORE
                return score / total_g, (wins / total_g) * 100.0
            finally:
                self.pool_queue.put(s)

        with ThreadPoolExecutor(max_workers=self.n_workers) as ex:
            res = list(ex.map(_eval_one, weight_list))
        return [r[0] for r in res], [r[1] for r in res]

    def eval_batch_vs_agents(self, weight_list, opponent_weights_list, k_games=1):
        fits, _ = self.eval_batch_vs_agents_detailed(weight_list, opponent_weights_list, k_games)
        return fits

    def run_h2h_detailed(
        self, p0_weights: List[float], p1_weights: List[float], n_games: int
    ) -> List[Dict[str, Any]]:
        map_rel = self.map_path

        def _run_one(g_idx: int) -> Dict[str, Any]:
            swap = (g_idx % 2 == 1)
            s = self.pool_queue.get()
            try:
                if not swap:
                    raw_winner, cycles = s.run_game_evolved_vs_evolved(p0_weights, p1_weights, map_path=map_rel)
                    winner_label = "ai" if raw_winner == 0 else ("evaluator" if raw_winner == 1 else "draw")
                    ai_side = "P0 (Blue)"
                else:
                    raw_winner, cycles = s.run_game_evolved_vs_evolved(p1_weights, p0_weights, map_path=map_rel)
                    winner_label = "ai" if raw_winner == 1 else ("evaluator" if raw_winner == 0 else "draw")
                    ai_side = "P1 (Red)"
                return {
                    "game": g_idx + 1,
                    "ai_side": ai_side,
                    "winner": winner_label,
                    "cycles": int(cycles),
                }
            finally:
                self.pool_queue.put(s)

        with ThreadPoolExecutor(max_workers=self.n_workers) as ex:
            return list(ex.map(_run_one, range(n_games)))

    def validate_all_bots(self, weights, games_per_bot):
        map_rel = self.map_path

        def _eval_bot(opp):
            s = self.pool_queue.get()
            try:
                wins = 0
                for _ in range(games_per_bot):
                    w_res, _ = s.run_game(weights, opp, map_path=map_rel)
                    if w_res == 0:
                        wins += 1
                return opp, (wins / games_per_bot) * 100.0
            finally:
                self.pool_queue.put(s)

        with ThreadPoolExecutor(max_workers=self.n_workers) as ex:
            futures = [ex.submit(_eval_bot, opp) for opp in sem7.OPPONENT_ROTATION]
            per_opp = {}
            for fut in futures:
                opp, wr = fut.result()
                per_opp[opp] = wr
        overall = sum(per_opp.values()) / len(per_opp)
        return overall, per_opp


def _round_vec(v: List[float], digits: int = 4) -> List[float]:
    return [round(float(x), digits) for x in v]


def _ensure_agent_meta(agent: Any, uid: str, lineage: Optional[Dict[str, Any]] = None) -> None:
    if not hasattr(agent, "uid"):
        agent.uid = uid
    if not hasattr(agent, "lineage"):
        agent.lineage = lineage or {
            "parent_id": None,
            "is_elite_copy": False,
            "delta_l2": 0.0,
            "delta_params": [0.0] * len(agent.params),
            "parent_e_i": 0.0,
            "parent_mu_i": 0.0,
        }
    if not hasattr(agent, "win_rate"):
        agent.win_rate = 0.0


def _snapshot_with_meta(agent: Any) -> Any:
    c = agent.snapshot()
    c.uid = getattr(agent, "uid", "unknown")
    c.win_rate = getattr(agent, "win_rate", 0.0)
    c.lineage = {
        "parent_id": c.uid,
        "is_elite_copy": True,
        "delta_l2": 0.0,
        "delta_params": [0.0] * len(c.params),
        "parent_e_i": round(float(agent.e_i), 4),
        "parent_mu_i": round(float(agent.mu_i), 4),
    }
    return c


def instrumented_select_and_reproduce(
    pop: List[Any],
    archive: List[Any],
    mutate_fn: Callable[[Any], Any],
    target_size: int,
    id_prefix: str,
    gen: int,
    win_rates: List[float],
) -> Tuple[List[Any], List[Any], Dict[str, Any]]:
    """
    Executes the EXACT mathematical selection, redundancy removal (delta_s = 0.85),
    failure pruning (delta_f = 0.20, |H_i| >= 3), Hall-of-Fame archiving (A_max = 15),
    champion elitism, and 3-tournament reproduction of SEM7_ERv2.select_and_reproduce,
    while capturing complete candidate-level telemetry.
    """
    dim = len(pop[0].params)
    sqrt_dim = math.sqrt(dim)
    min_keep = max(1, min(int(sem7.ELITE_RATIO * target_size), target_size // 2))

    for a, wr in zip(pop, win_rates):
        a.win_rate = wr

    ranked = sorted(pop, key=lambda a: getattr(a, "select_score", a.e_i), reverse=True)
    champ = ranked[0]

    survivors: List[Any] = []
    redundancy_info: Dict[int, Tuple[str, float]] = {}
    for a in ranked:
        matched_u = None
        matched_sim = 0.0
        for u in survivors:
            sim = 1.0 - sem7.euclidean_dist(a.params, u.params) / sqrt_dim
            if sim > sem7.DELTA_S:
                matched_u = u
                matched_sim = sim
                break
        if matched_u is None:
            survivors.append(a)
        else:
            redundancy_info[id(a)] = (getattr(matched_u, "uid", "?"), matched_sim)

    final: List[Any] = []
    failure_pruned_ids: set = set()
    for a in survivors:
        if a.e_i < sem7.DELTA_F and len(a.H_i) >= 3:
            failure_pruned_ids.add(id(a))
        else:
            final.append(a)

    rescued_ids: set = set()
    while len(final) < min_keep and len(survivors) > len(final):
        for a in sorted(survivors, key=lambda x: getattr(x, "select_score", x.e_i), reverse=True):
            if a not in final:
                final.append(a)
                rescued_ids.add(id(a))
                break

    top3_to_archive = sorted(final, key=lambda a: getattr(a, "select_score", a.e_i), reverse=True)[:3]
    top3_ids = {id(a) for a in top3_to_archive}
    for top in top3_to_archive:
        archive.append(_snapshot_with_meta(top))
    archive.sort(key=lambda a: getattr(a, "select_score", a.e_i), reverse=True)
    del archive[sem7.A_MAX:]

    pool_ = final + archive

    nxt: List[Any] = [_snapshot_with_meta(champ)]
    for s in final:
        if len(nxt) >= min_keep:
            break
        if s is not champ:
            nxt.append(_snapshot_with_meta(s))

    offspring_records: List[Dict[str, Any]] = []
    for item in nxt:
        offspring_records.append({
            "child_id": item.uid,
            "parent_id": item.uid,
            "is_elite_copy": True,
            "parent_e_i": round(float(item.e_i), 4),
            "parent_mu_i": round(float(item.mu_i), 4),
            "delta_l2": 0.0,
            "delta_params": [0.0] * dim,
        })

    offspring_idx = 0
    while len(nxt) < target_size:
        cands = random.sample(pool_, min(3, len(pool_)))
        winner = max(cands, key=lambda a: getattr(a, "select_score", a.e_i))
        child = mutate_fn(winner)
        child_uid = f"{id_prefix}-g{gen}-o{offspring_idx}"
        offspring_idx += 1
        delta_vec = [round(float(c - p), 4) for c, p in zip(child.params, winner.params)]
        delta_l2 = round(math.sqrt(sum(d * d for d in delta_vec)) / sqrt_dim, 4)
        lineage = {
            "parent_id": getattr(winner, "uid", "archive"),
            "is_elite_copy": False,
            "delta_l2": delta_l2,
            "delta_params": delta_vec,
            "parent_e_i": round(float(winner.e_i), 4),
            "parent_mu_i": round(float(winner.mu_i), 4),
        }
        _ensure_agent_meta(child, child_uid, lineage=lineage)
        nxt.append(child)
        offspring_records.append({
            "child_id": child_uid,
            "parent_id": lineage["parent_id"],
            "is_elite_copy": False,
            "parent_e_i": lineage["parent_e_i"],
            "parent_mu_i": lineage["parent_mu_i"],
            "delta_l2": delta_l2,
            "delta_params": delta_vec,
        })

    candidates_telem: List[Dict[str, Any]] = []
    counts = {
        "elite_archived": 0,
        "survivor": 0,
        "redundancy_pruned": 0,
        "failure_pruned": 0,
        "rescued_min_keep": 0,
    }
    for rank_idx, a in enumerate(ranked, 1):
        aid = id(a)
        if aid in redundancy_info:
            status = "redundancy_pruned"
            matched_uid, sim = redundancy_info[aid]
            reason = f"Similarity {sim * 100:.1f}% > δ_s ({sem7.DELTA_S * 100:.0f}%) to {matched_uid}"
        elif aid in failure_pruned_ids and aid not in rescued_ids:
            status = "failure_pruned"
            matched_uid, sim = None, None
            reason = f"e_i={a.e_i:.3f} < δ_f ({sem7.DELTA_F:.2f}) with |H_i|={len(a.H_i)}"
        elif aid in rescued_ids:
            status = "rescued_min_keep"
            matched_uid, sim = None, None
            reason = f"Rescued to satisfy min_keep={min_keep}"
        elif aid in top3_ids:
            status = "elite_archived"
            matched_uid, sim = None, None
            reason = "Top-3 survivor archived into Hall of Fame"
        else:
            status = "survivor"
            matched_uid, sim = None, None
            reason = "Survived diversity & trajectory filters"

        counts[status] += 1
        candidates_telem.append({
            "id": getattr(a, "uid", f"c{rank_idx}"),
            "rank": rank_idx,
            "is_champion": (a is champ),
            "status": status,
            "prune_reason": reason,
            "matched_survivor_id": matched_uid,
            "similarity": round(float(sim), 4) if sim is not None else None,
            "fitness": round(float(a.last_f), 4),
            "win_rate": round(float(getattr(a, "win_rate", 0.0)), 2),
            "e_i": round(float(a.e_i), 4),
            "select_score": round(float(a.select_score), 4),
            "mu_i": round(float(a.mu_i), 4),
            "history_len": len(a.H_i),
            "params": _round_vec(a.params, 4),
            "lineage": getattr(a, "lineage", None),
        })

    archive_telem = [
        {
            "id": getattr(a, "uid", f"hof-{i}"),
            "rank": i + 1,
            "fitness": round(float(a.last_f), 4),
            "win_rate": round(float(getattr(a, "win_rate", 0.0)), 2),
            "e_i": round(float(a.e_i), 4),
            "select_score": round(float(a.select_score), 4),
            "mu_i": round(float(a.mu_i), 4),
            "params": _round_vec(a.params, 4),
        }
        for i, a in enumerate(archive)
    ]

    mechanics = {
        "counts": counts,
        "archive_size": len(archive),
        "a_max": sem7.A_MAX,
        "delta_s": sem7.DELTA_S,
        "delta_f": sem7.DELTA_F,
        "min_keep": min_keep,
        "candidates": candidates_telem,
        "archive": archive_telem,
        "offspring_produced": offspring_records,
    }
    return nxt, archive, mechanics


def _serialize_modes_fingerprint(F: Dict[str, Any], d_prev: Optional[float] = None) -> Dict[str, Any]:
    return {
        "num_modes": len(F["count"]),
        "dim": int(F.get("dim", sem7.D)),
        "d_max": sem7.D_MAX,
        "d_env_prev": round(float(d_prev), 4) if d_prev is not None else None,
        "modes": [
            {
                "mode_idx": i + 1,
                "count": int(F["count"][i]),
                "weight": round(float(F["w"][i]), 4),
                "rep_fitness": round(float(F["g"][i]), 4),
                "theta": _round_vec(F["theta"][i].tolist(), 4),
            }
            for i in range(len(F["count"]))
        ],
    }


def _configure_map_for_mode(map_mode: str, run_id: str) -> Tuple[str, Optional[Path], int, int, bool]:
    if map_mode == "8x8":
        return "maps/8x8/basesWorkers8x8.xml", None, 8, 8, False
    if map_mode == "16x16":
        return "maps/16x16/basesWorkers16x16.xml", None, 16, 16, False
    static_32_maps = {
        "arena_chambers_32x32": "maps/arena_chambers_32x32.xml",
        "chambers32x32": "maps/chambers32x32.xml",
        "fortress_corridors_32x32": "maps/fortress_corridors_32x32.xml",
        "cross_barricade_32x32": "maps/cross_barricade_32x32.xml",
        "basesWorkers32x32A": "maps/basesWorkers32x32A.xml",
    }
    if map_mode in static_32_maps:
        return static_32_maps[map_mode], None, 32, 32, False
    if map_mode.startswith("maps/") and map_mode.endswith(".xml"):
        dim = 16 if "16x16" in map_mode else (8 if "8x8" in map_mode else 32)
        return map_mode, None, dim, dim, False
    rel = f"maps/temp_proto_{run_id}.xml"
    abs_path = Path(sem7.MICRORTS_DIR) / rel
    return rel, abs_path, 32, 32, True


def _serialize_map_state(
    map_w: int,
    map_h: int,
    terrain_walls: set,
    breakable_positions: set,
    n_terr: int,
    n_brk: int,
    progressive: bool,
) -> Dict[str, Any]:
    if not progressive:
        return {
            "width": map_w,
            "height": map_h,
            "progressive": False,
            "total_walls": 0,
            "new_terrain": 0,
            "new_breakable": 0,
            "bfs_reachable": True,
            "terrain_walls": [],
            "breakable_walls": [],
        }
    base0, base1 = (2, 2), (map_w - 3, map_h - 3)
    reachable = sem7.bfs_reachable(terrain_walls | breakable_positions, base0, base1)
    return {
        "width": map_w,
        "height": map_h,
        "progressive": True,
        "total_walls": len(terrain_walls) + len(breakable_positions),
        "terrain_count": len(terrain_walls),
        "breakable_count": len(breakable_positions),
        "new_terrain": n_terr,
        "new_breakable": n_brk,
        "bfs_reachable": reachable,
        "terrain_walls": sorted([list(p) for p in terrain_walls]),
        "breakable_walls": sorted([list(p) for p in breakable_positions]),
    }


def _top_interactions(I_mat: np.ndarray, top_k: int = 8) -> List[Dict[str, Any]]:
    pairs = []
    for i in range(sem7.D):
        for j in range(i + 1, sem7.D):
            val = float(I_mat[i, j])
            if val > 0.01:
                pairs.append({
                    "gene_i": WEIGHT_NAMES[i],
                    "gene_j": WEIGHT_NAMES[j],
                    "strength": round(val, 4),
                })
    pairs.sort(key=lambda x: x["strength"], reverse=True)
    return pairs[:top_k]


def run_coevolution_experiment(
    run_id: str,
    algorithms: List[str],
    target_opponent: str = "LightRush",
    generations: int = 5,
    pop_size: int = 8,
    map_mode: str = "16x16",
    k_games: int = 2,
    val_games: int = 3,
    n_workers: int = 8,
    seed: int = 42,
    is_mock: bool = False,
    on_event: Optional[Callable[[Dict[str, Any]], None]] = None,
    stop_event: Optional[threading.Event] = None,
) -> Dict[str, Any]:
    """
    Runs synchronous multi-algorithm co-evolution using exact SEM7_ERv2 algorithms,
    streaming generation-by-generation telemetry via on_event(evt).
    """
    active_keys = [k for k in algorithms if k in ALGORITHM_INFO]
    if not active_keys:
        active_keys = list(DEFAULT_ALGORITHMS)

    eval_mode = "rivals" if (target_opponent == "RIVALS" and len(active_keys) >= 2) else "bots"
    random.seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    map_rel, abs_temp_map, map_w, map_h, is_progressive = _configure_map_for_mode(map_mode, run_id)
    terrain_walls: set = set()
    breakable_positions: set = set()
    if is_progressive and abs_temp_map is not None:
        sem7.write_map_xml(terrain_walls, breakable_positions, str(abs_temp_map))

    workers = max(1, min(n_workers, (os.cpu_count() or 6)))
    pool = MapAwareGamePool(workers, map_path=map_rel, is_mock=is_mock)

    run_doc: Dict[str, Any] = {
        "run_id": run_id,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "status": "running",
        "config": {
            "algorithms": active_keys,
            "algorithm_names": [ALGORITHM_INFO[k]["name"] for k in active_keys],
            "target_opponent": target_opponent,
            "eval_mode": eval_mode,
            "generations": generations,
            "pop_size": pop_size,
            "map_mode": map_mode,
            "map_width": map_w,
            "map_height": map_h,
            "k_games": k_games,
            "val_games": val_games,
            "workers": workers,
            "seed": seed,
            "is_mock": is_mock,
            "hyperparams": {
                "A_MAX": sem7.A_MAX,
                "DELTA_S": sem7.DELTA_S,
                "DELTA_F": sem7.DELTA_F,
                "TRAJ_WINDOW": sem7.TRAJ_WINDOW,
                "BETA_FIT": sem7.BETA_FIT,
                "ELITE_RATIO": sem7.ELITE_RATIO,
                "MU_BASE": sem7.MU_BASE,
                "EPS_DYNAMIC": sem7.EPS_DYNAMIC,
                "D_MAX": sem7.D_MAX,
                "TAU0": sem7.TAU0,
                "LAM": sem7.LAM,
                "TAU_E": sem7.TAU_E,
                "TAU_I": sem7.TAU_I,
                "B_MAX": sem7.B_MAX,
                "TAU_R": sem7.TAU_R,
                "RHO": sem7.RHO,
                "ETA": sem7.ETA,
                "I_COUPLING": sem7.I_COUPLING,
            },
        },
        "gene_metadata": GENE_METADATA,
        "macro_indices": MACRO_INDICES,
        "micro_indices": MICRO_INDICES,
        "generations": [],
        "validation": {},
        "elapsed_seconds": 0.0,
    }

    if on_event:
        on_event({"type": "init", "data": run_doc})

    t_start = time.time()
    try:
        pool.start()

        needs_pwm = any(sem7.ALL_VARIANTS[k]["sens_type"] == "static" for k in active_keys)
        pwm = sem7.load_or_run_static_sensitivity(pool) if needs_pwm else None

        dim_macro = len(MACRO_INDICES)
        dim_micro = len(MICRO_INDICES)

        alpha_fns = {
            k: sem7.make_alpha_fn(sem7.ALL_VARIANTS[k])
            for k in active_keys
            if not sem7.ALL_VARIANTS[k]["is_cce"]
        }
        cce_alpha_macro = {
            k: sem7.make_cce_subpop_alpha_fn(sem7.ALL_VARIANTS[k], dim_macro)
            for k in active_keys
            if sem7.ALL_VARIANTS[k]["is_cce"]
        }
        cce_alpha_micro = {
            k: sem7.make_cce_subpop_alpha_fn(sem7.ALL_VARIANTS[k], dim_micro)
            for k in active_keys
            if sem7.ALL_VARIANTS[k]["is_cce"]
        }

        init_params = [[random.random() for _ in range(sem7.D)] for _ in range(pop_size)]
        init_macro = [[random.random() for _ in range(dim_macro)] for _ in range(pop_size)]
        init_micro = [[random.random() for _ in range(dim_micro)] for _ in range(pop_size)]

        populations: Dict[str, List[sem7.Agent]] = {}
        archives: Dict[str, List[Any]] = {k: [] for k in active_keys}
        cce_state: Dict[str, Dict[str, Any]] = {}
        ec_state: Dict[str, Dict[str, Any]] = {}

        for k in active_keys:
            cfg = sem7.ALL_VARIANTS[k]
            if cfg["is_cce"]:
                pop_a = [sem7.SubAgent(dim_macro, p[:], env_offset=0) for p in init_macro]
                pop_b = [sem7.SubAgent(dim_micro, p[:], env_offset=dim_macro) for p in init_micro]
                for i, a in enumerate(pop_a):
                    _ensure_agent_meta(a, f"{k}-M-g0-{i}")
                for i, b in enumerate(pop_b):
                    _ensure_agent_meta(b, f"{k}-m-g0-{i}")
                cce_state[k] = {
                    "pop_a": pop_a,
                    "pop_b": pop_b,
                    "arch_a": [],
                    "arch_b": [],
                    "prev_Fa": None,
                    "prev_Fb": None,
                }
            else:
                p_pwm = pwm if cfg["sens_type"] == "static" else None
                pop = [sem7.Agent(p[:], pwm=p_pwm) for p in init_params]
                for i, a in enumerate(pop):
                    _ensure_agent_meta(a, f"{k}-g0-{i}")
                populations[k] = pop
                if cfg["sens_type"] == "dynamic":
                    ec_state[k] = {
                        "memory": [[] for _ in range(sem7.D)],
                        "I": np.zeros((sem7.D, sem7.D)),
                        "E_prev": None,
                        "E_last": None,
                        "t_last": 0,
                        "R": 0.0,
                        "stats": (0.0, 0.0, 0.0),
                    }
                else:
                    ec_state[k] = {"E_prev": None}

        current_best_weights: Dict[str, List[float]] = {}
        for k in active_keys:
            if sem7.ALL_VARIANTS[k]["is_cce"]:
                current_best_weights[k] = sem7.combine_subagents(
                    cce_state[k]["pop_a"][0], cce_state[k]["pop_b"][0]
                )
            else:
                current_best_weights[k] = populations[k][0].params[:]

        for gen in range(1, generations + 1):
            if stop_event and stop_event.is_set():
                run_doc["status"] = "stopped"
                break

            n_terr, n_brk = 0, 0
            if is_progressive and abs_temp_map is not None:
                terrain_walls, breakable_positions, n_terr, n_brk = sem7.add_walls_for_generation(
                    gen, terrain_walls, breakable_positions
                )
                sem7.write_map_xml(terrain_walls, breakable_positions, str(abs_temp_map))

            map_snapshot = _serialize_map_state(
                map_w, map_h, terrain_walls, breakable_positions, n_terr, n_brk, is_progressive
            )

            if eval_mode == "rivals":
                opp = "RIVALS"
            elif target_opponent == "ROTATING_BOTS":
                opp = sem7.OPPONENT_ROTATION[(gen - 1) % sem7.N_OPP]
            else:
                opp = target_opponent

            gen_algos: Dict[str, Any] = {}
            new_best_weights: Dict[str, List[float]] = {}

            for k in active_keys:
                if stop_event and stop_event.is_set():
                    break

                cfg = sem7.ALL_VARIANTS[k]
                t_algo_0 = time.time()

                if cfg["is_cce"]:
                    st = cce_state[k]
                    pop_a, pop_b = st["pop_a"], st["pop_b"]
                    arch_a, arch_b = st["arch_a"], st["arch_b"]

                    top_a = sorted(pop_a, key=lambda a: getattr(a, "select_score", a.e_i), reverse=True)[:sem7.TOP_PARTNERS]
                    top_b = sorted(pop_b, key=lambda b: getattr(b, "select_score", b.e_i), reverse=True)[:sem7.TOP_PARTNERS]

                    combos_a = [sem7.combine_subagents(a, pb) for a in pop_a for pb in top_b]
                    if eval_mode == "bots":
                        scores_a, wrs_a = pool.eval_batch_vs_bot_detailed(combos_a, opp, k_games)
                    else:
                        rivals = [current_best_weights[o] for o in active_keys if o != k]
                        scores_a, wrs_a = pool.eval_batch_vs_agents_detailed(combos_a, rivals, k_games=k_games)
                    k_b = len(top_b)
                    fits_a = [sum(scores_a[i * k_b : (i + 1) * k_b]) / k_b for i in range(len(pop_a))]
                    win_rates_a = [sum(wrs_a[i * k_b : (i + 1) * k_b]) / k_b for i in range(len(pop_a))]

                    combos_b = [sem7.combine_subagents(pa, b) for b in pop_b for pa in top_a]
                    if eval_mode == "bots":
                        scores_b, wrs_b = pool.eval_batch_vs_bot_detailed(combos_b, opp, k_games)
                    else:
                        rivals = [current_best_weights[o] for o in active_keys if o != k]
                        scores_b, wrs_b = pool.eval_batch_vs_agents_detailed(combos_b, rivals, k_games=k_games)
                    k_a = len(top_a)
                    fits_b = [sum(scores_b[j * k_a : (j + 1) * k_a]) / k_a for j in range(len(pop_b))]
                    win_rates_b = [sum(wrs_b[j * k_a : (j + 1) * k_a]) / k_a for j in range(len(pop_b))]

                    fp_telem = None
                    if cfg["env_type"] == "centroid":
                        ca = [sum(a.params[j] for a in pop_a) / len(pop_a) for j in range(dim_macro)]
                        cb = [sum(b.params[j] for b in pop_b) / len(pop_b) for j in range(dim_micro)]
                        for a, f in zip(pop_a, fits_a):
                            a.update_history(f, ca)
                            a.compute_trajectory(ca, cce_alpha_macro[k])
                            a.compute_mutation()
                        for b, f in zip(pop_b, fits_b):
                            b.update_history(f, cb)
                            b.compute_trajectory(cb, cce_alpha_micro[k])
                            b.compute_mutation()
                        fp_telem = {
                            "type": "centroid",
                            "macro_centroid": _round_vec(ca, 4),
                            "micro_centroid": _round_vec(cb, 4),
                        }
                    else:
                        Fa = sem7.build_subpop_fingerprint([a.params for a in pop_a], fits_a, dim_macro, sem7.TAU0, sem7.LAM)
                        Fb = sem7.build_subpop_fingerprint([b.params for b in pop_b], fits_b, dim_micro, sem7.TAU0, sem7.LAM)
                        da_prev = sem7.d_env_modes(Fa, st["prev_Fa"]) if st["prev_Fa"] is not None else 0.0
                        db_prev = sem7.d_env_modes(Fb, st["prev_Fb"]) if st["prev_Fb"] is not None else 0.0
                        st["prev_Fa"], st["prev_Fb"] = Fa, Fb
                        for a, f in zip(pop_a, fits_a):
                            a.update_history(f, Fa)
                            a.compute_trajectory(Fa, cce_alpha_macro[k])
                            a.compute_mutation()
                        for b, f in zip(pop_b, fits_b):
                            b.update_history(f, Fb)
                            b.compute_trajectory(Fb, cce_alpha_micro[k])
                            b.compute_mutation()
                        fp_telem = {
                            "type": "modes_ot",
                            "macro_modes": _serialize_modes_fingerprint(Fa, da_prev),
                            "micro_modes": _serialize_modes_fingerprint(Fb, db_prev),
                        }

                    best_a = max(pop_a, key=lambda a: getattr(a, "select_score", a.e_i))
                    best_b = max(pop_b, key=lambda b: getattr(b, "select_score", b.e_i))
                    champ_20d = sem7.combine_subagents(best_a, best_b)
                    new_best_weights[k] = champ_20d

                    # Capture handshake matrix between top_a and pop_b / pop_a and top_b
                    handshake = {
                        "top_macro_partners": [
                            {"id": getattr(p, "uid", f"M{idx}"), "e_i": round(float(p.e_i), 4), "select_score": round(float(p.select_score), 4), "params": _round_vec(p.params, 4)}
                            for idx, p in enumerate(top_a)
                        ],
                        "top_micro_partners": [
                            {"id": getattr(p, "uid", f"m{idx}"), "e_i": round(float(p.e_i), 4), "select_score": round(float(p.select_score), 4), "params": _round_vec(p.params, 4)}
                            for idx, p in enumerate(top_b)
                        ],
                        "best_macro_id": getattr(best_a, "uid", "best_a"),
                        "best_micro_id": getattr(best_b, "uid", "best_b"),
                    }

                    st["pop_a"], st["arch_a"], mech_a = instrumented_select_and_reproduce(
                        pop_a, arch_a, lambda parent: parent.mutate(), pop_size, f"{k}-M", gen, win_rates_a
                    )
                    st["pop_b"], st["arch_b"], mech_b = instrumented_select_and_reproduce(
                        pop_b, arch_b, lambda parent: parent.mutate(), pop_size, f"{k}-m", gen, win_rates_b
                    )

                    # Combined 20D population snapshot (pair top_b[0] with macro, or best pair by rank)
                    ranked_a_cands = mech_a["candidates"]
                    ranked_b_cands = mech_b["candidates"]
                    pop_matrix_20d = [
                        _round_vec(sem7.combine_subagents(ranked_a_cands[i]["params"], ranked_b_cands[i]["params"]), 4)
                        for i in range(min(len(ranked_a_cands), len(ranked_b_cands)))
                    ]

                    best_fit = max(max(fits_a), max(fits_b))
                    mean_fit = (sem7.mean(fits_a) + sem7.mean(fits_b)) / 2.0
                    best_wr = max(max(win_rates_a), max(win_rates_b))
                    mean_wr = (sem7.mean(win_rates_a) + sem7.mean(win_rates_b)) / 2.0
                    best_ei = (best_a.e_i + best_b.e_i) / 2.0
                    mean_ei = (sem7.mean([a.e_i for a in pop_a]) + sem7.mean([b.e_i for b in pop_b])) / 2.0
                    mean_mui = (sem7.mean([a.mu_i for a in pop_a]) + sem7.mean([b.mu_i for b in pop_b])) / 2.0

                    combined_counts = {
                        key: mech_a["counts"][key] + mech_b["counts"][key]
                        for key in mech_a["counts"]
                    }

                    gen_algos[k] = {
                        "key": k,
                        "name": cfg["name"],
                        "is_cce": True,
                        "elapsed_sec": round(time.time() - t_algo_0, 2),
                        "metrics": {
                            "best_fitness": round(float(best_fit), 4),
                            "mean_fitness": round(float(mean_fit), 4),
                            "best_win_rate": round(float(best_wr), 2),
                            "mean_win_rate": round(float(mean_wr), 2),
                            "best_e_i": round(float(best_ei), 4),
                            "mean_e_i": round(float(mean_ei), 4),
                            "best_macro_e_i": round(float(best_a.e_i), 4),
                            "best_micro_e_i": round(float(best_b.e_i), 4),
                            "mean_mu_i": round(float(mean_mui), 4),
                        },
                        "champion_20d": _round_vec(champ_20d, 4),
                        "population_matrix_20d": pop_matrix_20d,
                        "fingerprint": fp_telem,
                        "handshake": handshake,
                        "mechanics": {
                            "counts": combined_counts,
                            "macro": mech_a,
                            "micro": mech_b,
                        },
                    }

                else:
                    pop = populations[k]
                    arch = archives[k]
                    params = [a.params for a in pop]

                    if eval_mode == "bots":
                        fits, win_rates = pool.eval_batch_vs_bot_detailed(params, opp, k_games)
                    else:
                        rivals = [current_best_weights[o] for o in active_keys if o != k]
                        fits, win_rates = pool.eval_batch_vs_agents_detailed(params, rivals, k_games=k_games)

                    env_type = cfg["env_type"]
                    fp_telem: Dict[str, Any] = {}
                    if env_type == "centroid":
                        E = sem7.centroid(params)
                        fp_telem = {"type": "centroid", "centroid": _round_vec(E, 4)}
                    elif env_type == "fingerprint_73d":
                        E = sem7.build_fingerprint_73d(gen, opp, pop, arch, ec_state[k]["stats"])
                        fp_telem = {"type": "fingerprint_73d", "dim": len(E), "sample": _round_vec(E[:20], 4)}
                    else:
                        E = sem7.build_fingerprint_modes(params, fits, sem7.TAU0, sem7.LAM)
                        d_prev_mode = sem7.d_env_modes(E, ec_state[k]["E_prev"]) if ec_state[k]["E_prev"] is not None else 0.0
                        if cfg["sens_type"] != "dynamic":
                            ec_state[k]["E_prev"] = E
                        fp_telem = {"type": "modes_ot", **_serialize_modes_fingerprint(E, d_prev_mode)}

                    for a, f in zip(pop, fits):
                        a.update_history(f, E)
                    for a in pop:
                        a.compute_trajectory(E, alpha_fns[k])
                        a.compute_mutation()

                    best_agent = max(pop, key=lambda a: getattr(a, "select_score", a.e_i))

                    scale = np.ones(sem7.D)
                    L = None
                    sens_telem = None

                    if cfg["sens_type"] == "dynamic":
                        st = ec_state[k]
                        st["stats"] = (sem7.mean(fits), max(fits), sem7.std(fits))
                        is_modes = (env_type == "modes_ot")

                        if is_modes:
                            d_prev = 0.0 if st["E_prev"] is None else sem7.d_env_modes(E, st["E_prev"])
                            d_last = float("inf") if st["E_last"] is None else sem7.d_env_modes(E, st["E_last"])
                        else:
                            d_prev = 0.0 if st["E_prev"] is None else (1.0 - sem7.env_sim_73d(E, st["E_prev"]))
                            d_last = float("inf") if st["E_last"] is None else (1.0 - sem7.env_sim_73d(E, st["E_last"]))

                        st["R"] = sem7.RHO * st["R"] + d_prev
                        ablate = (
                            st["E_last"] is None
                            or d_last > sem7.TAU_E
                            or st["R"] > sem7.TAU_R
                            or (gen - st["t_last"]) >= sem7.B_MAX
                        )

                        if ablate:
                            sem7.ablation_update(
                                pool,
                                st["memory"],
                                best_agent.params,
                                opp,
                                E,
                                is_modes=is_modes,
                                eval_mode=eval_mode,
                                rivals=[current_best_weights[o] for o in active_keys if o != k] if eval_mode == "rivals" else None,
                                k_games=1,
                            )
                            st["E_last"] = E
                            st["t_last"] = gen
                            st["R"] = 0.0
                        st["E_prev"] = E

                        S = sem7.retrieve_sensitivity(st["memory"], E, is_modes=is_modes)
                        if S:
                            scale = sem7.sensitivity_to_scale(S)

                        st["I"] = (1.0 - sem7.I_EMA) * st["I"] + sem7.I_EMA * sem7.interaction_observation(params, fits)
                        np.fill_diagonal(st["I"], 0.0)
                        L = sem7.covariance_factor(st["I"])

                        sens_telem = {
                            "ablated_this_gen": bool(ablate),
                            "d_prev": round(float(d_prev), 4),
                            "d_last": round(float(d_last), 4) if d_last != float("inf") else None,
                            "reservoir_r": round(float(st["R"]), 4),
                            "tau_e": sem7.TAU_E,
                            "tau_r": sem7.TAU_R,
                            "b_max": sem7.B_MAX,
                            "memory_clusters": [len(m) for m in st["memory"]],
                            "sensitivity_scores": _round_vec(S, 4) if S else [0.0] * sem7.D,
                            "mutation_scales": _round_vec(scale.tolist(), 4),
                            "top_interactions": _top_interactions(st["I"]),
                        }

                    if cfg["sens_type"] == "none":
                        def mutate_fn(parent):
                            sig = sem7.MU_BASE * (1.0 - parent.e_i) + sem7.EPS_DYNAMIC
                            z = rng.standard_normal(sem7.D)
                            return sem7.Agent(np.asarray(parent.params) + sig * z)
                    elif cfg["sens_type"] == "static":
                        def mutate_fn(parent):
                            sig = np.array([pwm[j] * (1.0 - parent.e_i) + sem7.EPS_STATIC for j in range(sem7.D)])
                            z = rng.standard_normal(sem7.D)
                            return sem7.Agent(np.asarray(parent.params) + sig * z, pwm=pwm)
                    else:
                        def mutate_fn(parent, L=L, scale=scale):
                            sig = (sem7.MU_BASE * (1.0 - parent.e_i) + sem7.EPS_DYNAMIC) * scale
                            z = rng.standard_normal(sem7.D)
                            step = sig * ((L @ z) if L is not None else z)
                            return sem7.Agent(np.asarray(parent.params) + step)

                    populations[k], archives[k], mech = instrumented_select_and_reproduce(
                        pop, arch, mutate_fn, pop_size, k, gen, win_rates
                    )

                    champ_now = max(archives[k], key=lambda a: getattr(a, "select_score", a.e_i)) if archives[k] else best_agent
                    new_best_weights[k] = champ_now.params[:]

                    gen_algos[k] = {
                        "key": k,
                        "name": cfg["name"],
                        "is_cce": False,
                        "elapsed_sec": round(time.time() - t_algo_0, 2),
                        "metrics": {
                            "best_fitness": round(float(max(fits)), 4),
                            "mean_fitness": round(float(sem7.mean(fits)), 4),
                            "best_win_rate": round(float(max(win_rates)), 2),
                            "mean_win_rate": round(float(sem7.mean(win_rates)), 2),
                            "best_e_i": round(float(best_agent.e_i), 4),
                            "mean_e_i": round(float(sem7.mean([a.e_i for a in pop])), 4),
                            "mean_mu_i": round(float(sem7.mean([a.mu_i for a in pop])), 4),
                        },
                        "champion_20d": _round_vec(best_agent.params, 4),
                        "hof_champion_20d": _round_vec(champ_now.params, 4),
                        "population_matrix_20d": [c["params"] for c in mech["candidates"]],
                        "fingerprint": fp_telem,
                        "sensitivity": sens_telem,
                        "mechanics": mech,
                    }

            if stop_event and stop_event.is_set():
                run_doc["status"] = "stopped"
                break

            current_best_weights = new_best_weights
            gen_record = {
                "generation": gen,
                "opponent": opp,
                "map": map_snapshot,
                "algorithms": gen_algos,
                "timestamp": time.strftime("%H:%M:%S"),
            }
            run_doc["generations"].append(gen_record)
            run_doc["elapsed_seconds"] = round(time.time() - t_start, 2)

            if on_event:
                on_event({"type": "generation", "data": gen_record, "run_doc": run_doc})

        if run_doc["status"] == "running":
            # Optional quick final validation vs all 7 bots if val_games > 0
            if val_games > 0 and not (stop_event and stop_event.is_set()):
                validation: Dict[str, Any] = {}
                for k in active_keys:
                    if stop_event and stop_event.is_set():
                        break
                    w = current_best_weights[k]
                    overall_wr, per_opp = pool.validate_all_bots(w, val_games)
                    validation[k] = {
                        "name": ALGORITHM_INFO[k]["name"],
                        "overall_win_rate": round(float(overall_wr), 2),
                        "per_opponent": {o: round(float(v), 2) for o, v in per_opp.items()},
                        "champion_weights": _round_vec(w, 4),
                    }
                run_doc["validation"] = validation
            run_doc["status"] = "complete"
            run_doc["elapsed_seconds"] = round(time.time() - t_start, 2)
            if on_event:
                on_event({"type": "complete", "data": run_doc})
        else:
            run_doc["elapsed_seconds"] = round(time.time() - t_start, 2)
            if on_event:
                on_event({"type": "stopped", "data": run_doc})

    finally:
        pool.stop()
        if abs_temp_map is not None and abs_temp_map.exists():
            try:
                abs_temp_map.unlink()
            except Exception:
                pass

    return run_doc


def run_counter_evolution(
    counter_id: str,
    algorithm: str,
    theta_evaluator: List[float],
    generations: int = 5,
    pop_size: int = 8,
    map_size: str = "16x16",
    k_games: int = 2,
    h2h_games: int = 10,
    n_workers: int = 8,
    seed: int = 101,
    is_mock: bool = False,
    on_event: Optional[Callable[[Dict[str, Any]], None]] = None,
    stop_event: Optional[threading.Event] = None,
) -> Dict[str, Any]:
    """
    Tab 3: Train the chosen algorithm (cce, td_up, or ec_sa_up) directly against
    the evaluator's extracted 20D vector theta_evaluator, then execute an
    alternating-side microRTS Head-to-Head Showdown.
    """
    if algorithm not in ALGORITHM_INFO:
        algorithm = "ec_sa_up"
    theta_eval = [sem7.clamp01(x) for x in theta_evaluator[:sem7.D]]
    if len(theta_eval) < sem7.D:
        theta_eval += [0.5] * (sem7.D - len(theta_eval))

    map_rel, abs_temp_map, map_w, map_h, is_progressive = _configure_map_for_mode(map_size, f"cnt_{counter_id}")
    terrain_walls: set = set()
    breakable_positions: set = set()
    if is_progressive and abs_temp_map is not None:
        sem7.write_map_xml(terrain_walls, breakable_positions, str(abs_temp_map))

    random.seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    workers = max(1, min(n_workers, (os.cpu_count() or 6)))
    pool = MapAwareGamePool(workers, map_path=map_rel, is_mock=is_mock)

    cfg = sem7.ALL_VARIANTS[algorithm]
    result_doc: Dict[str, Any] = {
        "counter_id": counter_id,
        "algorithm": algorithm,
        "algorithm_name": cfg["name"],
        "theta_evaluator": _round_vec(theta_eval, 4),
        "generations": [],
        "champion_weights": None,
        "showdown": None,
        "status": "running",
    }

    if on_event:
        on_event({"type": "init", "data": result_doc})

    t_start = time.time()
    try:
        pool.start()
        dim_macro = len(MACRO_INDICES)
        dim_micro = len(MICRO_INDICES)

        champ_weights = [0.5] * sem7.D
        if cfg["is_cce"]:
            pop_a = [sem7.SubAgent(dim_macro, env_offset=0) for _ in range(pop_size)]
            pop_b = [sem7.SubAgent(dim_micro, env_offset=dim_macro) for _ in range(pop_size)]
            for i, a in enumerate(pop_a):
                _ensure_agent_meta(a, f"{algorithm}-M-g0-{i}")
            for i, b in enumerate(pop_b):
                _ensure_agent_meta(b, f"{algorithm}-m-g0-{i}")
            arch_a: List[Any] = []
            arch_b: List[Any] = []
            alpha_a = sem7.make_cce_subpop_alpha_fn(cfg, dim_macro)
            alpha_b = sem7.make_cce_subpop_alpha_fn(cfg, dim_micro)
        else:
            pop = [sem7.Agent() for _ in range(pop_size)]
            for i, a in enumerate(pop):
                _ensure_agent_meta(a, f"{algorithm}-g0-{i}")
            arch: List[Any] = []
            alpha_fn = sem7.make_alpha_fn(cfg)
            ec_st = {
                "memory": [[] for _ in range(sem7.D)],
                "I": np.zeros((sem7.D, sem7.D)),
                "E_prev": None,
                "E_last": None,
                "t_last": 0,
                "R": 0.0,
                "stats": (0.0, 0.0, 0.0),
            }

        for gen in range(1, generations + 1):
            if stop_event and stop_event.is_set():
                result_doc["status"] = "stopped"
                break

            if is_progressive and abs_temp_map is not None:
                terrain_walls, breakable_positions, _, _ = sem7.add_walls_for_generation(
                    gen, terrain_walls, breakable_positions
                )
                sem7.write_map_xml(terrain_walls, breakable_positions, str(abs_temp_map))

            if cfg["is_cce"]:
                top_a = sorted(pop_a, key=lambda a: getattr(a, "select_score", a.e_i), reverse=True)[:sem7.TOP_PARTNERS]
                top_b = sorted(pop_b, key=lambda b: getattr(b, "select_score", b.e_i), reverse=True)[:sem7.TOP_PARTNERS]

                combos_a = [sem7.combine_subagents(a, pb) for a in pop_a for pb in top_b]
                scores_a, wrs_a = pool.eval_batch_vs_agents_detailed(combos_a, [theta_eval], k_games=k_games)
                k_b = len(top_b)
                fits_a = [sum(scores_a[i * k_b : (i + 1) * k_b]) / k_b for i in range(len(pop_a))]
                win_rates_a = [sum(wrs_a[i * k_b : (i + 1) * k_b]) / k_b for i in range(len(pop_a))]

                combos_b = [sem7.combine_subagents(pa, b) for b in pop_b for pa in top_a]
                scores_b, wrs_b = pool.eval_batch_vs_agents_detailed(combos_b, [theta_eval], k_games=k_games)
                k_a = len(top_a)
                fits_b = [sum(scores_b[j * k_a : (j + 1) * k_a]) / k_a for j in range(len(pop_b))]
                win_rates_b = [sum(wrs_b[j * k_a : (j + 1) * k_a]) / k_a for j in range(len(pop_b))]

                if cfg["env_type"] == "centroid":
                    ca = [sum(a.params[j] for a in pop_a) / len(pop_a) for j in range(dim_macro)]
                    cb = [sum(b.params[j] for b in pop_b) / len(pop_b) for j in range(dim_micro)]
                    for a, f in zip(pop_a, fits_a):
                        a.update_history(f, ca)
                        a.compute_trajectory(ca, alpha_a)
                        a.compute_mutation()
                    for b, f in zip(pop_b, fits_b):
                        b.update_history(f, cb)
                        b.compute_trajectory(cb, alpha_b)
                        b.compute_mutation()
                else:
                    Fa = sem7.build_subpop_fingerprint([a.params for a in pop_a], fits_a, dim_macro, sem7.TAU0, sem7.LAM)
                    Fb = sem7.build_subpop_fingerprint([b.params for b in pop_b], fits_b, dim_micro, sem7.TAU0, sem7.LAM)
                    for a, f in zip(pop_a, fits_a):
                        a.update_history(f, Fa)
                        a.compute_trajectory(Fa, alpha_a)
                        a.compute_mutation()
                    for b, f in zip(pop_b, fits_b):
                        b.update_history(f, Fb)
                        b.compute_trajectory(Fb, alpha_b)
                        b.compute_mutation()

                best_a = max(pop_a, key=lambda a: getattr(a, "select_score", a.e_i))
                best_b = max(pop_b, key=lambda b: getattr(b, "select_score", b.e_i))
                champ_weights = sem7.combine_subagents(best_a, best_b)
                best_fit = max(max(fits_a), max(fits_b))
                mean_fit = (sem7.mean(fits_a) + sem7.mean(fits_b)) / 2.0
                best_wr = max(max(win_rates_a), max(win_rates_b))
                mean_wr = (sem7.mean(win_rates_a) + sem7.mean(win_rates_b)) / 2.0
                best_ei = (best_a.e_i + best_b.e_i) / 2.0
                mean_ei = (sem7.mean([a.e_i for a in pop_a]) + sem7.mean([b.e_i for b in pop_b])) / 2.0
                mean_mui = (sem7.mean([a.mu_i for a in pop_a]) + sem7.mean([b.mu_i for b in pop_b])) / 2.0

                pop_a, arch_a, _ = instrumented_select_and_reproduce(
                    pop_a, arch_a, lambda parent: parent.mutate(), pop_size, f"{algorithm}-M", gen, win_rates_a
                )
                pop_b, arch_b, _ = instrumented_select_and_reproduce(
                    pop_b, arch_b, lambda parent: parent.mutate(), pop_size, f"{algorithm}-m", gen, win_rates_b
                )
            else:
                params = [a.params for a in pop]
                fits, win_rates = pool.eval_batch_vs_agents_detailed(params, [theta_eval], k_games=k_games)

                if cfg["env_type"] == "centroid":
                    E = sem7.centroid(params)
                else:
                    E = sem7.build_fingerprint_modes(params, fits, sem7.TAU0, sem7.LAM)

                for a, f in zip(pop, fits):
                    a.update_history(f, E)
                for a in pop:
                    a.compute_trajectory(E, alpha_fn)
                    a.compute_mutation()

                best_agent = max(pop, key=lambda a: getattr(a, "select_score", a.e_i))
                scale = np.ones(sem7.D)
                L = None

                if cfg["sens_type"] == "dynamic":
                    ec_st["stats"] = (sem7.mean(fits), max(fits), sem7.std(fits))
                    d_prev = 0.0 if ec_st["E_prev"] is None else sem7.d_env_modes(E, ec_st["E_prev"])
                    d_last = float("inf") if ec_st["E_last"] is None else sem7.d_env_modes(E, ec_st["E_last"])
                    ec_st["R"] = sem7.RHO * ec_st["R"] + d_prev
                    ablate = (
                        ec_st["E_last"] is None
                        or d_last > sem7.TAU_E
                        or ec_st["R"] > sem7.TAU_R
                        or (gen - ec_st["t_last"]) >= sem7.B_MAX
                    )
                    if ablate:
                        sem7.ablation_update(
                            pool,
                            ec_st["memory"],
                            best_agent.params,
                            "EVOLVED",
                            E,
                            is_modes=True,
                            eval_mode="rivals",
                            rivals=[theta_eval],
                            k_games=1,
                        )
                        ec_st["E_last"] = E
                        ec_st["t_last"] = gen
                        ec_st["R"] = 0.0
                    ec_st["E_prev"] = E
                    S = sem7.retrieve_sensitivity(ec_st["memory"], E, is_modes=True)
                    if S:
                        scale = sem7.sensitivity_to_scale(S)
                    ec_st["I"] = (1.0 - sem7.I_EMA) * ec_st["I"] + sem7.I_EMA * sem7.interaction_observation(params, fits)
                    np.fill_diagonal(ec_st["I"], 0.0)
                    L = sem7.covariance_factor(ec_st["I"])

                if cfg["sens_type"] == "dynamic":
                    def mutate_fn(parent, L=L, scale=scale):
                        sig = (sem7.MU_BASE * (1.0 - parent.e_i) + sem7.EPS_DYNAMIC) * scale
                        z = rng.standard_normal(sem7.D)
                        return sem7.Agent(np.asarray(parent.params) + sig * (L @ z))
                else:
                    def mutate_fn(parent):
                        sig = sem7.MU_BASE * (1.0 - parent.e_i) + sem7.EPS_DYNAMIC
                        z = rng.standard_normal(sem7.D)
                        return sem7.Agent(np.asarray(parent.params) + sig * z)

                pop, arch, _ = instrumented_select_and_reproduce(
                    pop, arch, mutate_fn, pop_size, algorithm, gen, win_rates
                )
                champ_now = max(arch, key=lambda a: getattr(a, "select_score", a.e_i)) if arch else best_agent
                champ_weights = champ_now.params[:]
                best_fit = max(fits)
                mean_fit = sem7.mean(fits)
                best_wr = max(win_rates)
                mean_wr = sem7.mean(win_rates)
                best_ei = best_agent.e_i
                mean_ei = sem7.mean([a.e_i for a in pop])
                mean_mui = sem7.mean([a.mu_i for a in pop])

            deltas = [round(champ_weights[j] - theta_eval[j], 4) for j in range(sem7.D)]
            gen_entry = {
                "generation": gen,
                "best_fitness": round(float(best_fit), 4),
                "mean_fitness": round(float(mean_fit), 4),
                "best_win_rate": round(float(best_wr), 2),
                "mean_win_rate": round(float(mean_wr), 2),
                "best_e_i": round(float(best_ei), 4),
                "mean_e_i": round(float(mean_ei), 4),
                "mean_mu_i": round(float(mean_mui), 4),
                "champion_20d": _round_vec(champ_weights, 4),
                "counter_deltas": deltas,
            }
            result_doc["generations"].append(gen_entry)
            if on_event:
                on_event({"type": "generation", "data": gen_entry})

        if result_doc["status"] == "running" and not (stop_event and stop_event.is_set()):
            # Select final champion from HoF archive if monolithic/CCE, else last gen champ
            if cfg["is_cce"]:
                ba = max(arch_a, key=lambda a: getattr(a, "select_score", a.e_i)) if arch_a else pop_a[0]
                bb = max(arch_b, key=lambda b: getattr(b, "select_score", b.e_i)) if arch_b else pop_b[0]
                final_champ = sem7.combine_subagents(ba, bb)
            else:
                bc = max(arch, key=lambda a: getattr(a, "select_score", a.e_i)) if arch else pop[0]
                final_champ = bc.params[:]

            result_doc["champion_weights"] = _round_vec(final_champ, 4)

            games = pool.run_h2h_detailed(final_champ, theta_eval, h2h_games)
            ai_wins = sum(1 for g in games if g["winner"] == "ai")
            eval_wins = sum(1 for g in games if g["winner"] == "evaluator")
            draws = sum(1 for g in games if g["winner"] == "draw")

            tactical_edges = _build_tactical_edge_breakdown(final_champ, theta_eval)

            showdown = {
                "total_games": h2h_games,
                "ai_wins": ai_wins,
                "evaluator_wins": eval_wins,
                "draws": draws,
                "ai_win_rate": round((ai_wins / max(1, h2h_games)) * 100.0, 1),
                "games": games,
                "tactical_edges": tactical_edges,
                "map_size": map_size,
            }
            result_doc["showdown"] = showdown
            result_doc["status"] = "complete"
            result_doc["elapsed_seconds"] = round(time.time() - t_start, 2)
            if on_event:
                on_event({"type": "complete", "data": result_doc})
        else:
            result_doc["elapsed_seconds"] = round(time.time() - t_start, 2)
            if on_event:
                on_event({"type": "stopped", "data": result_doc})
    finally:
        pool.stop()
        if abs_temp_map is not None and abs_temp_map.exists():
            try:
                abs_temp_map.unlink()
            except Exception:
                pass

    return result_doc


def _build_tactical_edge_breakdown(ai_w: List[float], eval_w: List[float]) -> List[Dict[str, Any]]:
    """Highlight the largest Macro/Micro gene adaptations that differentiate theta* from theta_evaluator."""
    edges = []
    for meta in GENE_METADATA:
        j = meta["index"]
        diff = ai_w[j] - eval_w[j]
        edges.append({
            "index": j,
            "name": meta["name"],
            "label": meta["label"],
            "group": meta["group"],
            "ai_value": round(float(ai_w[j]), 4),
            "evaluator_value": round(float(eval_w[j]), 4),
            "delta": round(float(diff), 4),
            "abs_delta": round(abs(float(diff)), 4),
            "insight": _interpret_gene_shift(meta["name"], ai_w[j], eval_w[j]),
        })
    edges.sort(key=lambda x: x["abs_delta"], reverse=True)
    return edges


def _interpret_gene_shift(name: str, ai_v: float, ev_v: float) -> str:
    d = ai_v - ev_v
    direction = "higher" if d > 0.05 else ("lower" if d < -0.05 else "matched")
    if direction == "matched":
        return f"Closely mirrors evaluator ({ai_v:.2f} vs {ev_v:.2f})"
    notes = {
        "worker_ratio": ("Prioritizes stronger post-barracks economy scaling" if d > 0 else "Cuts worker production earlier to flood military"),
        "max_workers": (f"Scales higher economy cap ({1+int(ai_v*11)} vs {1+int(ev_v*11)} workers)" if d > 0 else f"Runs leaner worker cap ({1+int(ai_v*11)} vs {1+int(ev_v*11)} workers)"),
        "expand_threshold": ("Holds single base longer before expanding" if d > 0 else "Expands to 2nd base earlier (<0.5 trigger)"),
        "light_preference": ("Trains more fast Light skirmishers" if d > 0 else "Reduces Light infantry share"),
        "heavy_preference": ("Invests more in high-HP Heavy armor" if d > 0 else "Avoids costly Heavy units"),
        "ranged_preference": ("Emphasizes Ranged kiting/DPS support" if d > 0 else "Relies less on fragile Ranged units"),
        "barracks_timing": ("Delays Barracks slightly for eco buffer" if d > 0 else "Drops Barracks faster with minimal reserve"),
        "aggression": ("Applies higher continuous offensive pressure" if d > 0 else "Plays more patiently than evaluator"),
        "attack_threshold": (f"Waits for larger push ({1+int(ai_v*5)} vs {1+int(ev_v*5)} units)" if d > 0 else f"Strikes earlier with smaller squads ({1+int(ai_v*5)} vs {1+int(ev_v*5)})"),
        "defend_radius": (f"Patrols wider defense perimeter ({2+int(ai_v*14)} vs {2+int(ev_v*14)} tiles)" if d > 0 else f"Tightens home defense perimeter ({2+int(ai_v*14)} vs {2+int(ev_v*14)} tiles)"),
        "target_priority": ("Focuses enemy combat units first" if d > 0 else "Snipes enemy workers & bases first"),
        "defense_trigger": ("Pulls army back earlier to defend base" if d > 0 else "Commits less to base pullbacks"),
        "counter_rush": ("Mobilizes workers harder to repel early rushes" if d > 0 else "Keeps workers harvesting during pressure"),
        "tech_switch": ("Adapts unit mix more dynamically" if d > 0 else "Commits to fixed unit composition"),
        "economy_pressure": ("Targets enemy economy/harvesters aggressively" if d > 0 else "Focuses on direct army engagements"),
        "scout_priority": ("Sends early worker scout to track opener" if d > 0 else "Skips early scout for immediate harvest"),
        "group_attack": ("Groups army before marching" if d > 0 else "Streams reinforcements continuously"),
        "second_barracks": ("Builds 2nd Barracks for production spike" if d > 0 else "Stays on 1 Barracks production"),
        "worker_fight_ratio": ("Commits more combat workers" if d > 0 else "Keeps workers dedicated to mining"),
        "focus_fire": ("Concentrates fire on single targets" if d > 0 else "Spreads damage across multiple threats"),
    }
    return notes.get(name, f"Shifted {direction} ({ai_v:.2f} vs {ev_v:.2f})")


def get_pre_evolved_champions() -> Dict[str, Dict[str, Any]]:
    """
    Loads real pre-evolved champion vectors for CCE-TDCCEA, TD-CCEA-Upgraded,
    EC-SA-TDCCEA-Upgraded, and Standard CCEA from 5th Run/SEM7_ERv2_results.json.
    """
    target_keys = ["cce", "td_up", "ec_sa_up", "std_ccea"]
    champions: Dict[str, Dict[str, Any]] = {}
    res_path = REPO_ROOT / "5th Run" / "SEM7_ERv2_results.json"
    if res_path.is_file():
        with open(res_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        for item in data.get("vs_bots", []):
            k = item.get("key")
            if k in target_keys:
                champions[k] = {
                    "key": k,
                    "name": item.get("name", k),
                    "family": item.get("family", ""),
                    "overall_winrate": round(float(item.get("overall_winrate", 0.0)), 1),
                    "h2h_winrate": round(float(item.get("h2h_winrate", 0.0)), 1),
                    "weights": _round_vec(item["weights"], 4),
                }
    return champions


def run_direct_championship(
    theta_evaluator: List[float],
    map_size: str = "16x16",
    games_per_rival: int = 4,
    n_workers: int = 8,
    rival_keys: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Tab 5 Direct Championship Mode: pits theta_evaluator head-to-head against
    pre-evolved champions from CCE-TDCCEA, TD-CCEA-Upgraded, EC-SA-TDCCEA-Upgraded,
    and Standard CCEA on the selected map.
    """
    theta_eval = [sem7.clamp01(x) for x in theta_evaluator[:sem7.D]]
    if len(theta_eval) < sem7.D:
        theta_eval += [0.5] * (sem7.D - len(theta_eval))

    champions = get_pre_evolved_champions()
    selected = [k for k in (rival_keys or ["cce", "td_up", "ec_sa_up", "std_ccea"]) if k in champions]
    map_rel, _, _, _, _ = _configure_map_for_mode(map_size, "champ")

    workers = max(1, min(n_workers, (os.cpu_count() or 6)))
    pool = MapAwareGamePool(workers, map_path=map_rel, is_mock=False)
    matchups: List[Dict[str, Any]] = []
    tot_eval_wins = 0
    tot_ai_wins = 0
    tot_draws = 0

    t0 = time.time()
    try:
        pool.start()
        for k in selected:
            rival = champions[k]
            games = pool.run_h2h_detailed(rival["weights"], theta_eval, games_per_rival)
            ai_w = sum(1 for g in games if g["winner"] == "ai")
            ev_w = sum(1 for g in games if g["winner"] == "evaluator")
            dr = sum(1 for g in games if g["winner"] == "draw")
            tot_ai_wins += ai_w
            tot_eval_wins += ev_w
            tot_draws += dr
            matchups.append({
                "key": k,
                "name": rival["name"],
                "rival_weights": rival["weights"],
                "ai_wins": ai_w,
                "evaluator_wins": ev_w,
                "draws": dr,
                "ai_win_rate": round((ai_w / max(1, len(games))) * 100.0, 1),
                "games": games,
                "tactical_edges": _build_tactical_edge_breakdown(rival["weights"], theta_eval),
            })
    finally:
        pool.stop()

    total_games = tot_ai_wins + tot_eval_wins + tot_draws
    best_rival = max(matchups, key=lambda m: (m["ai_wins"], -m["evaluator_wins"])) if matchups else None

    return {
        "map_size": map_size,
        "games_per_rival": games_per_rival,
        "total_games": total_games,
        "ai_wins": tot_ai_wins,
        "evaluator_wins": tot_eval_wins,
        "draws": tot_draws,
        "ai_win_rate": round((tot_ai_wins / max(1, total_games)) * 100.0, 1),
        "theta_evaluator": _round_vec(theta_eval, 4),
        "matchups": matchups,
        "featured_rival": best_rival,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
