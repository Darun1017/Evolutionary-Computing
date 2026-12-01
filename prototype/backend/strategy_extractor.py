"""
strategy_extractor.py
Maps real-time Java microRTS human gameplay telemetry into the exact
20-dimensional normalized strategy vector theta in [0, 1]^20 used by
EvolvedBrainAI.java and Codes/SEM7_ERv2.py.
"""

import sys
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parents[2]
CODES_DIR = REPO_ROOT / "Codes"
if str(CODES_DIR) not in sys.path:
    sys.path.insert(0, str(CODES_DIR))

import SEM7_ERv2 as sem7  # noqa: E402

WEIGHT_NAMES: List[str] = list(sem7.WEIGHT_NAMES)
MACRO_INDICES: List[int] = list(sem7.MACRO_INDICES)
MICRO_INDICES: List[int] = list(sem7.MICRO_INDICES)

GENE_METADATA: List[Dict[str, Any]] = [
    {"index": 0, "name": "worker_ratio", "label": "Worker Ratio", "group": "Macro", "java_rule": "Post-barracks worker cap = max(1, int(maxWorkers * w0))"},
    {"index": 1, "name": "max_workers", "label": "Max Workers", "group": "Macro", "java_rule": "Worker cap = 1 + int(w1 * 11) [1..12 workers]"},
    {"index": 2, "name": "expand_threshold", "label": "Expand Threshold", "group": "Macro", "java_rule": "w2 < 0.5 triggers 2nd Base when nBarracks>0 & nArmy>=2"},
    {"index": 3, "name": "light_preference", "label": "Light Unit Pref", "group": "Micro", "java_rule": "Light share = w3 / (w3 + w4 + w5)"},
    {"index": 4, "name": "heavy_preference", "label": "Heavy Unit Pref", "group": "Micro", "java_rule": "Heavy share = w4 / (w3 + w4 + w5)"},
    {"index": 5, "name": "ranged_preference", "label": "Ranged Unit Pref", "group": "Micro", "java_rule": "Ranged share = w5 / (w3 + w4 + w5)"},
    {"index": 6, "name": "barracks_timing", "label": "Barracks Timing", "group": "Macro", "java_rule": "Extra resource buffer = int(w6 * 8) before building Barracks"},
    {"index": 7, "name": "aggression", "label": "Aggression", "group": "Micro", "java_rule": "Offensive attack eagerness & timing"},
    {"index": 8, "name": "attack_threshold", "label": "Attack Threshold", "group": "Micro", "java_rule": "Min army size before push = 1 + int(w8 * 5) [1..6]"},
    {"index": 9, "name": "defend_radius", "label": "Defend Radius", "group": "Micro", "java_rule": "Base defense perimeter = 2 + int(w9 * 14) [2..16 tiles]"},
    {"index": 10, "name": "target_priority", "label": "Target Priority", "group": "Micro", "java_rule": "<0.4 prioritizes workers/bases; >0.6 prioritizes military"},
    {"index": 11, "name": "defense_trigger", "label": "Defense Trigger", "group": "Micro", "java_rule": "w11 > 0.4 pulls army back to defend when rushed"},
    {"index": 12, "name": "counter_rush", "label": "Counter Rush", "group": "Micro", "java_rule": "w12 > 0.4 commits workers*w12 to fight early rushes"},
    {"index": 13, "name": "tech_switch", "label": "Tech Switch", "group": "Micro", "java_rule": "Adapts unit mix across Light/Heavy/Ranged"},
    {"index": 14, "name": "economy_pressure", "label": "Economy Pressure", "group": "Macro", "java_rule": "w14 > 0.5 adds -20 distance bonus to enemy harvesters/bases"},
    {"index": 15, "name": "scout_priority", "label": "Scout Priority", "group": "Macro", "java_rule": "w15 > 0.5 dispatches early scout worker (cycle < 100)"},
    {"index": 16, "name": "group_attack", "label": "Group Attack", "group": "Micro", "java_rule": "w16 > 0.5 holds units near base until attackThreshold reached"},
    {"index": 17, "name": "second_barracks", "label": "Second Barracks", "group": "Macro", "java_rule": "w17 > 0.4 constructs 2nd Barracks when nArmy >= 2"},
    {"index": 18, "name": "worker_fight_ratio", "label": "Worker Fight Ratio", "group": "Macro", "java_rule": "Permanent combat workers = int(freeWorkers * w18)"},
    {"index": 19, "name": "focus_fire", "label": "Focus Fire", "group": "Micro", "java_rule": "w19 > 0.5 concentrates simultaneous attacks on single target"},
]


def _clamp01(x: float) -> float:
    return round(max(0.0, min(1.0, float(x))), 4)


def extract_strategy_from_telemetry(t: Dict[str, Any]) -> Dict[str, Any]:
    """
    Convert BehaviorTracker telemetry JSON from InteractiveHumanArenaRunner
    into a normalized 20-D strategy vector theta_human in [0, 1]^20 plus
    per-gene evidence and tactical archetype summary.
    """
    workers_built = int(t.get("workers_built", 0))
    post_bar_workers = int(t.get("post_barracks_workers_built", 0))
    peak_workers = max(1, int(t.get("peak_workers", 1)))
    barracks_built = int(t.get("barracks_built", 0))
    first_bar_cycle = int(t.get("first_barracks_cycle", -1))
    res_at_bar = int(t.get("resources_at_first_barracks", 0))
    second_base_cycle = int(t.get("second_base_cycle", -1))

    light_built = int(t.get("light_built", 0))
    heavy_built = int(t.get("heavy_built", 0))
    ranged_built = int(t.get("ranged_built", 0))
    post_bar_mil = int(t.get("post_barracks_military_built", 0))
    total_mil = light_built + heavy_built + ranged_built

    first_atk_cycle = int(t.get("first_attack_cycle", -1))
    army_at_first_atk = int(t.get("army_at_first_attack", 1))
    total_atk_cmds = int(t.get("total_attack_commands", 0))
    atk_econ = int(t.get("attacks_on_economy", 0))
    atk_mil = int(t.get("attacks_on_military", 0))

    threat_ep = int(t.get("threat_episodes", 0))
    def_resp = int(t.get("defensive_responses", 0))
    def_dist_avg = float(t.get("defense_dist_avg", -1.0))

    rush_workers = int(t.get("rush_threat_workers_max", 0))
    rush_counter = int(t.get("rush_counter_workers_max", 0))

    early_scout = int(t.get("early_scout_max_dist", 0))
    wave_avg = float(t.get("attack_wave_avg_size", 1.0))
    multi_ticks = int(t.get("multi_target_ticks", 0))
    focused_ticks = int(t.get("focused_multi_target_ticks", 0))

    worker_off = int(t.get("worker_offense_cycles", 0))
    worker_harv = int(t.get("worker_harvest_cycles", 0))
    tech_switches = int(t.get("tech_switch_count", 0))
    peak_res = int(t.get("peak_resources", 5))
    map_w = max(8, int(t.get("map_width", 8)))
    cycles_played = max(1, int(t.get("cycles_played", 1)))

    # w0: worker_ratio (economy vs military balance after barracks)
    if barracks_built == 0:
        w0 = _clamp01(min(1.0, (workers_built + 1) / max(2, workers_built + total_mil + 2)))
    else:
        worker_spend = (post_bar_workers + 1) * 1.0
        mil_spend = post_bar_mil * 2.0
        w0 = _clamp01(worker_spend / max(1.0, worker_spend + mil_spend))

    # w1: max_workers -> 1 + int(w1 * 11)
    w1 = _clamp01((min(12, peak_workers) - 1) / 11.0)

    # w2: expand_threshold (< 0.5 triggers 2nd base)
    if second_base_cycle >= 0:
        w2 = _clamp01(0.15 + 0.25 * min(1.0, second_base_cycle / 1800.0))
    else:
        w2 = _clamp01(0.65 + 0.25 * min(1.0, peak_res / 25.0))

    # w3, w4, w5: unit preferences
    if total_mil > 0:
        w3 = _clamp01(light_built / total_mil)
        w4 = _clamp01(heavy_built / total_mil)
        w5 = _clamp01(ranged_built / total_mil)
    else:
        w3, w4, w5 = 0.34, 0.33, 0.33

    # w6: barracks_timing -> int(w6 * 8) extra resources before building barracks
    if first_bar_cycle >= 0:
        extra_res = max(0, res_at_bar - 5)
        w6 = _clamp01(0.55 * min(1.0, extra_res / 8.0) + 0.45 * min(1.0, first_bar_cycle / 800.0))
    else:
        w6 = 0.92 if worker_off > 0 else 0.78

    # w7: aggression
    if first_atk_cycle >= 0:
        earliness = 1.0 - min(1.0, first_atk_cycle / max(600.0, cycles_played * 0.9))
        freq = min(1.0, total_atk_cmds / max(4.0, cycles_played / 60.0))
        w7 = _clamp01(0.60 * earliness + 0.40 * freq)
    else:
        w7 = _clamp01(0.15 + 0.20 * min(1.0, total_atk_cmds / 10.0))

    # w8: attack_threshold -> 1 + int(w8 * 5) [1..6]
    if first_atk_cycle >= 0:
        w8 = _clamp01((min(6, max(1, army_at_first_atk)) - 1) / 5.0)
    else:
        w8 = 0.60

    # w9: defend_radius -> 2 + int(w9 * 14) [2..16]
    if def_dist_avg >= 0:
        w9 = _clamp01((min(16.0, max(2.0, def_dist_avg)) - 2.0) / 14.0)
    else:
        w9 = _clamp01(min(0.6, (map_w * 0.35 - 2.0) / 14.0))

    # w10: target_priority (<0.4 workers/bases, >0.6 military)
    labeled_targets = atk_econ + atk_mil
    if labeled_targets > 0:
        w10 = _clamp01(atk_mil / labeled_targets)
    else:
        w10 = 0.50

    # w11: defense_trigger (>0.4 defends when rushed)
    if threat_ep > 0:
        w11 = _clamp01(def_resp / threat_ep)
    else:
        w11 = 0.50

    # w12: counter_rush (>0.4 workers fight during rush)
    if rush_workers > 0:
        w12 = _clamp01(rush_counter / rush_workers)
    elif worker_off > 0 and threat_ep > 0:
        w12 = 0.45
    else:
        w12 = 0.20

    # w13: tech_switch
    distinct_mil = int(light_built > 0) + int(heavy_built > 0) + int(ranged_built > 0)
    if distinct_mil <= 1:
        w13 = 0.12 if total_mil > 0 else 0.25
    else:
        w13 = _clamp01(0.35 * ((distinct_mil - 1) / 2.0) + 0.65 * min(1.0, tech_switches / 3.0))

    # w14: economy_pressure (>0.5 prioritizes enemy workers/bases)
    if labeled_targets > 0:
        w14 = _clamp01(atk_econ / labeled_targets)
    else:
        w14 = 0.45

    # w15: scout_priority (>0.5 sends early worker scout)
    w15 = _clamp01(early_scout / max(4.0, map_w * 0.65))

    # w16: group_attack (>0.5 waits to group army)
    if total_atk_cmds > 0:
        w16 = _clamp01((max(1.0, wave_avg) - 1.0) / 3.0)
    else:
        w16 = 0.50

    # w17: second_barracks (>0.4 builds 2nd barracks)
    if barracks_built >= 2:
        w17 = 0.82
    elif barracks_built == 1:
        w17 = 0.22
    else:
        w17 = 0.10

    # w18: worker_fight_ratio
    total_worker_ops = worker_off + worker_harv
    if total_worker_ops > 0:
        w18 = _clamp01(worker_off / total_worker_ops)
    else:
        w18 = 0.05

    # w19: focus_fire
    if multi_ticks > 0:
        w19 = _clamp01(focused_ticks / multi_ticks)
    else:
        w19 = 0.50

    vector = [
        w0, w1, w2, w3, w4, w5, w6, w7, w8, w9,
        w10, w11, w12, w13, w14, w15, w16, w17, w18, w19,
    ]

    evidence = [
        f"Post-barracks workers={post_bar_workers}, military={post_bar_mil}",
        f"Peak alive workers={peak_workers} (cap={1 + int(w1 * 11)})",
        f"2nd Base built at cycle {second_base_cycle}" if second_base_cycle >= 0 else "Single-base play",
        f"Light trained={light_built}/{max(1, total_mil)}",
        f"Heavy trained={heavy_built}/{max(1, total_mil)}",
        f"Ranged trained={ranged_built}/{max(1, total_mil)}",
        f"1st Barracks at cycle {first_bar_cycle} (res={res_at_bar})" if first_bar_cycle >= 0 else "No Barracks constructed",
        f"1st offensive push at cycle {first_atk_cycle}, {total_atk_cmds} attacks" if first_atk_cycle >= 0 else "Passive / defensive stance",
        f"Army size at 1st attack={army_at_first_atk}",
        f"Mean defense intercept dist={def_dist_avg:.1f} tiles" if def_dist_avg >= 0 else "No base defense intercepts",
        f"Targets: {atk_mil} military vs {atk_econ} economy",
        f"Defensive responses={def_resp}/{max(1, threat_ep)} threats",
        f"Counter-rush worker defenders={rush_counter}/{max(1, rush_workers)}",
        f"Distinct combat types={distinct_mil}, switches={tech_switches}",
        f"Economy-targeted attacks={atk_econ}/{max(1, labeled_targets)}",
        f"Early scout max excursion={early_scout} tiles",
        f"Mean attack wave size={wave_avg:.2f}",
        f"Barracks constructed={barracks_built}",
        f"Worker combat vs harvest cycles={worker_off}/{max(1, total_worker_ops)}",
        f"Focused multi-unit fire={focused_ticks}/{max(1, multi_ticks)}",
    ]

    archetype = _classify_archetype(vector)

    return {
        "vector": vector,
        "archetype": archetype,
        "genes": [
            {**GENE_METADATA[i], "value": vector[i], "evidence": evidence[i]}
            for i in range(len(WEIGHT_NAMES))
        ],
        "summary": {
            "workers_built": workers_built,
            "peak_workers": peak_workers,
            "barracks_built": barracks_built,
            "first_barracks_cycle": first_bar_cycle,
            "first_attack_cycle": first_atk_cycle,
            "unit_mix": {"Light": light_built, "Heavy": heavy_built, "Ranged": ranged_built},
            "cycles_played": cycles_played,
        },
    }


def _classify_archetype(v: List[float]) -> str:
    if v[18] > 0.35 and v[6] > 0.70:
        return "Worker Rush / Early All-In"
    if v[7] > 0.65 and v[16] < 0.40:
        return "Hyper-Aggressive Early Skirmisher"
    if v[2] < 0.50 or v[1] > 0.50:
        return "Macro Economy Expansionist"
    if v[11] > 0.65 and v[8] > 0.45:
        return "Defensive Timing Push"
    if v[5] > max(v[3], v[4]):
        return "Ranged Kite & Sieger"
    if v[4] > max(v[3], v[5]):
        return "Heavy Armor Brawler"
    return "Balanced Light-Core Tactician"
