"""
run_logger.py
Persists and retrieves live and pre-computed evolutionary run telemetry
inside prototype/logs/runs/.
"""

import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

PROTOTYPE_ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = PROTOTYPE_ROOT / "logs" / "runs"
RUNS_DIR.mkdir(parents=True, exist_ok=True)


def make_run_id(prefix: str = "run") -> str:
    ts = time.strftime("%Y%m%d_%H%M%S")
    ms = int((time.time() % 1.0) * 1000)
    return f"{prefix}_{ts}_{ms:03d}"


def save_run_log(run_id: str, payload: Dict[str, Any]) -> Path:
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    target = RUNS_DIR / f"{run_id}.json"
    tmp = RUNS_DIR / f".{run_id}.json.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"))
    os.replace(tmp, target)
    return target


def load_run_log(run_id: str) -> Optional[Dict[str, Any]]:
    safe_id = Path(run_id).name
    target = RUNS_DIR / f"{safe_id}.json"
    if not target.is_file():
        return None
    with open(target, "r", encoding="utf-8") as f:
        return json.load(f)


def list_run_logs() -> List[Dict[str, Any]]:
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    items: List[Dict[str, Any]] = []
    for p in sorted(RUNS_DIR.glob("*.json"), key=lambda x: x.stat().st_mtime, reverse=True):
        if p.name.startswith("."):
            continue
        try:
            with open(p, "r", encoding="utf-8") as f:
                data = json.load(f)
            cfg = data.get("config", {})
            gens = data.get("generations", [])
            items.append({
                "run_id": data.get("run_id", p.stem),
                "filename": p.name,
                "created_at": data.get("created_at", ""),
                "status": data.get("status", "complete"),
                "config": cfg,
                "generations_completed": len(gens),
                "validation": data.get("validation", {}),
                "elapsed_seconds": data.get("elapsed_seconds", 0.0),
            })
        except Exception:
            continue
    return items
