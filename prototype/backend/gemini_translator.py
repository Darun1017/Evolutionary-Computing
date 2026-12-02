"""
gemini_translator.py
Translates a natural-language RTS strategy prompt into a validated
20-dimensional normalized vector theta_gemini in [0, 1]^20 matching
Codes/SEM7_ERv2.py and EvolvedBrainAI.java via Gemini Flash models,
with deterministic backup 20D strategy fallback on API/model errors.
"""

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from strategy_extractor import GENE_METADATA, WEIGHT_NAMES


class GeneSetting(BaseModel):
    value: float = Field(..., description="Normalized parameter value strictly in [0.0, 1.0]")
    reason: str = Field(..., description="Short 1-sentence explanation linking this value to the user prompt")


class TwentyDimWeights(BaseModel):
    worker_ratio: GeneSetting
    max_workers: GeneSetting
    expand_threshold: GeneSetting
    light_preference: GeneSetting
    heavy_preference: GeneSetting
    ranged_preference: GeneSetting
    barracks_timing: GeneSetting
    aggression: GeneSetting
    attack_threshold: GeneSetting
    defend_radius: GeneSetting
    target_priority: GeneSetting
    defense_trigger: GeneSetting
    counter_rush: GeneSetting
    tech_switch: GeneSetting
    economy_pressure: GeneSetting
    scout_priority: GeneSetting
    group_attack: GeneSetting
    second_barracks: GeneSetting
    worker_fight_ratio: GeneSetting
    focus_fire: GeneSetting


class GeminiStrategyResponse(BaseModel):
    strategy_name: str = Field(..., description="Concise 3-5 word tactical name for this strategy")
    summary: str = Field(..., description="2-sentence tactical summary of how this strategy plays in microRTS")
    weights: TwentyDimWeights


SYSTEM_PROMPT = """You are an expert RTS strategy architect for microRTS (EvolvedBrainAI.java / SEM7_ERv2.py).
Convert the user's plain-English strategy description into the exact 20 continuous normalized parameters in [0.0, 1.0].

Exact parameter semantics in EvolvedBrainAI.java:
MACRO-ECONOMY (8 genes):
- worker_ratio [w0]: Post-barracks worker cap multiplier = max(1, int(maxWorkers * w0)). High (>0.7) keeps training workers after barracks; low (<0.3) stops worker production to rush army.
- max_workers [w1]: Hard worker cap = 1 + int(w1 * 11) [1..12 workers]. Low (~0.15) = 2-3 workers; high (~0.8) = 9-10 workers.
- expand_threshold [w2]: Values < 0.5 trigger building a 2nd Base near distant resources once Barracks & >=2 army exist. Values >= 0.5 stay on 1 Base.
- barracks_timing [w6]: Resource reserve threshold before building 1st Barracks = int(w6 * 8). Low (0.0-0.2) builds Barracks immediately at 5 res; high (0.7-1.0) waits for eco first.
- economy_pressure [w14]: > 0.5 prioritizes attacking enemy workers and bases over military units.
- scout_priority [w15]: > 0.5 dispatches an early worker scout (cycle < 100) toward enemy / map center.
- second_barracks [w17]: > 0.4 constructs a 2nd Barracks once nArmy >= 2 for double unit production.
- worker_fight_ratio [w18]: Fraction of free workers permanently assigned to fight/rush instead of harvesting (0.0 = pure harvest, 0.8 = worker rush).

MICRO-COMBAT (12 genes):
- light_preference [w3]: Relative training probability weight for fast Light infantry (cost 2, hp 4, range 1).
- heavy_preference [w4]: Relative training probability weight for tanky Heavy infantry (cost 2, dmg 4, slower).
- ranged_preference [w5]: Relative training probability weight for Ranged units (cost 2, range 3, hp 1).
- aggression [w7]: Overall attack eagerness (0.0 = passive turtle, 1.0 = relentless early pressure).
- attack_threshold [w8]: Minimum army size before launching attack wave = 1 + int(w8 * 5) [1..6 units].
- defend_radius [w9]: Base defense perimeter distance = 2 + int(w9 * 14) [2..16 tiles].
- target_priority [w10]: < 0.4 targets workers/bases; > 0.6 targets enemy combat units; 0.5 is balanced.
- defense_trigger [w11]: > 0.4 pulls military back to defend base when an early enemy rush is detected.
- counter_rush [w12]: > 0.4 mobilizes workers (fraction = w12) to fight off early enemy rushes near base.
- tech_switch [w13]: Tendency to adapt and mix unit types vs committing to one unit type.
- group_attack [w16]: > 0.5 holds units near base until attack_threshold is met (timing push); <= 0.5 streams units continuously as they spawn.
- focus_fire [w19]: > 0.5 concentrates attacks on single targets.

Return strict JSON matching the schema. Clamp all values between 0.0 and 1.0."""


# Validated 20D backup vectors aligned strictly with WEIGHT_NAMES[0..19]
BACKUP_ARCHETYPES: List[Tuple[Tuple[str, ...], str, str, List[float]]] = [
    (
        ("worker rush", "worker swarm", "workers fight", "probe rush"),
        "Backup Worker Swarm Rush",
        "Fallback 20D preset emphasizing aggressive early worker mobilization, eco pressure, and immediate skirmishing.",
        [0.95, 0.45, 0.90, 0.60, 0.10, 0.10, 0.90, 0.95, 0.10, 0.20, 0.15, 0.30, 0.80, 0.10, 0.90, 0.75, 0.10, 0.05, 0.85, 0.70],
    ),
    (
        ("light", "rush", "aggressive", "fast", "early", "harass", "pressure"),
        "Backup Light Infantry Rush",
        "Fallback 20D preset prioritizing fast single-barracks Light unit streaming with low worker cap and relentless eco harassment.",
        [0.25, 0.22, 0.78, 0.90, 0.15, 0.25, 0.12, 0.92, 0.20, 0.30, 0.25, 0.55, 0.35, 0.25, 0.75, 0.65, 0.20, 0.30, 0.10, 0.80],
    ),
    (
        ("boom", "economy", "expand", "second base", "heavy", "two barracks", "late"),
        "Backup Macro Boom & Heavy Push",
        "Fallback 20D preset scaling to high worker saturation, rapid second base expansion, dual barracks, and grouped Heavy/Ranged timing attacks.",
        [0.85, 0.75, 0.25, 0.20, 0.65, 0.70, 0.45, 0.40, 0.75, 0.65, 0.60, 0.75, 0.55, 0.60, 0.35, 0.45, 0.85, 0.75, 0.05, 0.75],
    ),
    (
        ("turtle", "defend", "defense", "counter", "ranged", "perimeter", "hold"),
        "Backup Turtle Defense & Ranged",
        "Fallback 20D preset establishing wide perimeter defense, strong counter-rush response, and grouped high-range kiting waves.",
        [0.70, 0.55, 0.55, 0.25, 0.35, 0.85, 0.35, 0.28, 0.65, 0.85, 0.70, 0.90, 0.75, 0.50, 0.30, 0.40, 0.80, 0.55, 0.15, 0.85],
    ),
]

DEFAULT_BACKUP_VECTOR: List[float] = [
    0.65, 0.45, 0.40, 0.65, 0.45, 0.60, 0.25, 0.70, 0.45, 0.55,
    0.50, 0.70, 0.50, 0.50, 0.55, 0.55, 0.60, 0.55, 0.10, 0.75,
]


def _clamp01(x: float) -> float:
    return round(max(0.0, min(1.0, float(x))), 4)


def build_backup_strategy(prompt: str, reason: str) -> Dict[str, Any]:
    low = (prompt or "").lower()
    chosen_name = "Backup Balanced Mixed Tactician"
    chosen_summary = (
        "Default backup 20D strategy balancing steady worker economy, mixed Light/Ranged production, "
        "and grouped timing attacks (applied automatically after Gemini API fallback)."
    )
    chosen_vec = list(DEFAULT_BACKUP_VECTOR)

    best_hits = 0
    for keywords, name, summary, vec in BACKUP_ARCHETYPES:
        hits = sum(1 for kw in keywords if kw in low)
        if hits > best_hits:
            best_hits = hits
            chosen_name = name
            chosen_summary = f"{summary} (Automatic backup after Gemini fallback)."
            chosen_vec = list(vec)

    vector = [_clamp01(v) for v in chosen_vec]
    genes: List[Dict[str, Any]] = []
    for idx, val in enumerate(vector):
        meta = GENE_METADATA[idx]
        genes.append({
            **meta,
            "value": val,
            "evidence": f"Backup archetype value = {val:.2f} ({meta['java_rule']})",
        })

    return {
        "strategy_name": chosen_name,
        "summary": chosen_summary,
        "prompt": (prompt or "").strip(),
        "vector": vector,
        "genes": genes,
        "model": "backup-default-20d",
        "fallback_used": True,
        "fallback_reason": reason[:240],
    }


def _read_dotenv_key() -> str:
    """Read GEMINI_API_KEY from backend/.env, prototype/.env, or repo root .env if present."""
    here = Path(__file__).resolve()
    for candidate in (here.parent / ".env", here.parents[1] / ".env", here.parents[2] / ".env"):
        if candidate.is_file():
            try:
                for line in candidate.read_text(encoding="utf-8").splitlines():
                    stripped = line.strip()
                    if not stripped or stripped.startswith("#") or "=" not in stripped:
                        continue
                    k, v = stripped.split("=", 1)
                    if k.strip() == "GEMINI_API_KEY":
                        return v.strip().strip('"').strip("'")
            except Exception:
                continue
    return ""


def translate_prompt_to_strategy(prompt: str, api_key: Optional[str] = None) -> Dict[str, Any]:
    key = (
        (api_key or "").strip()
        or _read_dotenv_key()
        or os.environ.get("GEMINI_API_KEY", "").strip()
    )
    if not key:
        return build_backup_strategy(
            prompt,
            reason="GEMINI_API_KEY not configured — using default backup 20D vector.",
        )

    client = genai.Client(
        api_key=key,
        http_options=types.HttpOptions(timeout=12000),
    )
    candidate_models = [
        "gemini-3.1-flash-lite-preview",
        "gemini-3-flash-preview",
        "gemini-2.5-flash",
    ]
    response = None
    used_model = candidate_models[0]
    last_err: Optional[Exception] = None
    for model_name in candidate_models:
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=f"User Strategy Description:\n{prompt.strip()}",
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                    response_mime_type="application/json",
                    response_schema=GeminiStrategyResponse,
                    temperature=0.2,
                ),
            )
            used_model = model_name
            break
        except Exception as e:
            last_err = e
            continue

    if response is None:
        return build_backup_strategy(
            prompt,
            reason=f"Gemini model unavailable ({last_err}); using backup 20D vector.",
        )

    try:
        raw_text = response.text
        if not raw_text:
            raise RuntimeError("Gemini returned an empty response.")

        parsed = json.loads(raw_text)
        weights_obj = parsed.get("weights", {})

        vector: List[float] = []
        genes: List[Dict[str, Any]] = []
        for idx, name in enumerate(WEIGHT_NAMES):
            entry = weights_obj.get(name, {})
            val = _clamp01(entry.get("value", 0.5))
            reason = str(entry.get("reason", "Default midpoint"))
            vector.append(val)
            genes.append({
                **GENE_METADATA[idx],
                "value": val,
                "evidence": reason,
            })

        return {
            "strategy_name": str(parsed.get("strategy_name", "Gemini Strategy")),
            "summary": str(parsed.get("summary", "")),
            "prompt": prompt.strip(),
            "vector": vector,
            "genes": genes,
            "model": used_model,
            "fallback_used": False,
            "fallback_reason": None,
        }
    except Exception as e:
        return build_backup_strategy(
            prompt,
            reason=f"Gemini response parse error ({e}); using backup 20D vector.",
        )
