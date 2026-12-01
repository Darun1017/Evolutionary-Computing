"""
human_match_manager.py
Manages Java tests.HumanVsAIRunner subprocesses for Tab 2 (Genuine Human RTS Match),
streaming live ticks and capturing the final HUMAN_STRATEGY_JSON 20D vector.
"""

import asyncio
import json
import os
import subprocess
import threading
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from arena_manager import resolve_map_path
from strategy_extractor import GENE_METADATA, _classify_archetype, extract_strategy_from_telemetry

REPO_ROOT = Path(__file__).resolve().parents[2]
CODES_DIR = REPO_ROOT / "Codes"
MICRORTS_DIR = CODES_DIR / "Simulation" / "microrts"


class HumanMatchSession:
    def __init__(self, session_id: str, opponent_spec: str, opponent_label: str, map_path: str, max_cycles: int = 8000):
        self.session_id = session_id
        self.opponent_spec = opponent_spec
        self.opponent_label = opponent_label
        self.map_path = map_path
        self.max_cycles = max_cycles

        self.process: Optional[subprocess.Popen] = None
        self.subscribers: List[tuple] = []
        self.lock = threading.Lock()
        self.latest_tick: Optional[Dict[str, Any]] = None
        self.final_result: Optional[Dict[str, Any]] = None
        self.closed = False

    def start(self) -> None:
        cp = os.pathsep.join(["lib/*", "bin"])
        cmd = [
            "java",
            "-cp",
            cp,
            "tests.HumanVsAIRunner",
            self.opponent_spec,
            self.map_path,
            str(self.max_cycles),
            "100",
            "--json-stdout",
        ]
        self.process = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            cwd=str(MICRORTS_DIR),
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        threading.Thread(target=self._read_stdout, daemon=True).start()
        threading.Thread(target=self._read_stderr, daemon=True).start()

    def subscribe(self, loop: asyncio.AbstractEventLoop) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue()
        with self.lock:
            self.subscribers.append((loop, q))
            if self.latest_tick is not None:
                loop.call_soon_threadsafe(q.put_nowait, {"type": "tick", "data": self.latest_tick})
            if self.final_result is not None:
                loop.call_soon_threadsafe(q.put_nowait, {"type": "complete", "data": self.final_result})
        return q

    def unsubscribe(self, q: asyncio.Queue) -> None:
        with self.lock:
            self.subscribers = [(lp, sq) for (lp, sq) in self.subscribers if sq is not q]

    def _broadcast(self, evt: Dict[str, Any]) -> None:
        with self.lock:
            subs = list(self.subscribers)
        for loop, q in subs:
            try:
                loop.call_soon_threadsafe(q.put_nowait, evt)
            except Exception:
                pass

    def _read_stderr(self) -> None:
        proc = self.process
        if not proc or not proc.stderr:
            return
        try:
            for _ in proc.stderr:
                pass
        except Exception:
            pass

    def _read_stdout(self) -> None:
        proc = self.process
        if not proc or not proc.stdout:
            return
        try:
            for raw in proc.stdout:
                line = raw.strip()
                if not line:
                    continue
                if line == "HUMAN_READY":
                    self._broadcast({"type": "ready", "data": {"session_id": self.session_id}})
                elif line.startswith("HUMAN_TICK:"):
                    tick = json.loads(line[len("HUMAN_TICK:"):])
                    self.latest_tick = tick
                    self._broadcast({"type": "tick", "data": tick})
                elif line.startswith("HUMAN_STRATEGY_JSON:"):
                    raw_out = json.loads(line[len("HUMAN_STRATEGY_JSON:"):])
                    telem = raw_out.get("telemetry", {})
                    # Enrich using strategy_extractor evidence while preserving Java controller's exact theta_human
                    enriched = extract_strategy_from_telemetry(telem)
                    theta = raw_out.get("theta_human") or enriched["vector"]
                    genes = [
                        {**GENE_METADATA[i], "value": round(float(theta[i]), 4), "evidence": enriched["genes"][i]["evidence"]}
                        for i in range(len(GENE_METADATA))
                    ]
                    payload = {
                        "session_id": self.session_id,
                        "winner": raw_out.get("winner", -1),
                        "cycles": raw_out.get("cycles", 0),
                        "opponent": self.opponent_label,
                        "map": self.map_path,
                        "vector": [round(float(x), 4) for x in theta],
                        "archetype": _classify_archetype(theta),
                        "genes": genes,
                        "telemetry": telem,
                        "summary": enriched["summary"],
                    }
                    self.final_result = payload
                    self._broadcast({"type": "complete", "data": payload})
        except Exception as e:
            self._broadcast({"type": "error", "data": {"message": str(e)}})
        finally:
            self._broadcast({"type": "closed", "data": {"session_id": self.session_id}})

    def finish(self) -> None:
        p = self.process
        if p and p.poll() is None and p.stdin:
            try:
                p.stdin.write("FINISH\n")
                p.stdin.flush()
            except Exception:
                pass

    def stop(self) -> None:
        self.closed = True
        p, self.process = self.process, None
        if p is None:
            return
        try:
            if p.poll() is None and p.stdin:
                p.stdin.write("EXIT\n")
                p.stdin.flush()
                p.wait(timeout=2)
        except Exception:
            pass
        if p.poll() is None:
            try:
                p.kill()
                p.wait(timeout=2)
            except Exception:
                pass
        for stream in (p.stdin, p.stdout, p.stderr):
            try:
                if stream:
                    stream.close()
            except Exception:
                pass


class HumanMatchManager:
    def __init__(self) -> None:
        self.sessions: Dict[str, HumanMatchSession] = {}
        self.lock = threading.Lock()

    def start_match(self, opponent_spec: str, opponent_label: str, map_name: str, max_cycles: int = 8000) -> HumanMatchSession:
        sid = uuid.uuid4().hex[:10]
        resolved_map = resolve_map_path(map_name)
        sess = HumanMatchSession(sid, opponent_spec, opponent_label, resolved_map, max_cycles=max_cycles)
        sess.start()
        with self.lock:
            self.sessions[sid] = sess
        return sess

    def get(self, session_id: str) -> Optional[HumanMatchSession]:
        with self.lock:
            return self.sessions.get(session_id)

    def stop(self, session_id: str) -> bool:
        with self.lock:
            sess = self.sessions.pop(session_id, None)
        if sess:
            sess.stop()
            return True
        return False

    def cleanup_all(self) -> None:
        with self.lock:
            sessions = list(self.sessions.values())
            self.sessions.clear()
        for s in sessions:
            s.stop()
