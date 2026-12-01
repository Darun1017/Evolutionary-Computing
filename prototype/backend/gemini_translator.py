"""
gemini_translator.py
Translates a natural-language RTS strategy prompt into a validated
20-dimensional normalized vector theta_gemini in [0, 1]^20 matching
Codes/SEM7_ERv2.py and EvolvedBrainAI.java via Gemini (gemini-2.5-flash).
"""

import json
import os
from typing import Any, Dict, List, Optional

from google import genai
from google.genai import errors as genai_errors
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


def _clamp01(x: float) -> float:
    return round(max(0.0, min(1.0, float(x))), 4)


def translate_prompt_to_strategy(prompt: str, api_key: Optional[str] = None) -> Dict[str, Any]:
    key = (api_key or "").strip() or os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        raise ValueError(
            "GEMINI_API_KEY is not configured. Set the GEMINI_API_KEY environment variable or enter an API key in the UI."
        )

    client = genai.Client(
        api_key=key,
        http_options=types.HttpOptions(timeout=18000),
    )
    candidate_models = [
        "gemini-3.1-flash-lite-preview",
        "gemini-3-flash-preview",
        "gemini-2.5-flash",
        "gemini-flash-latest",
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
        except (genai_errors.ClientError, genai_errors.ServerError) as e:
            if getattr(e, "code", None) in (404, 429, 500, 502, 503, 504):
                last_err = e
                continue
            raise
    if response is None:
        raise last_err or RuntimeError("No supported Gemini Flash model succeeded.")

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
    }
