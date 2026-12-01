"""
arena_manager.py
Manages Java microRTS interactive arena and visual match viewer subprocesses,
streaming GameState JSON + detected behavior telemetry and ensuring clean process termination.
"""

import asyncio
import json
import os
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from strategy_extractor import extract_strategy_from_telemetry

REPO_ROOT = Path(__file__).resolve().parents[2]
CODES_DIR = REPO_ROOT / "Codes"
MICRORTS_DIR = CODES_DIR / "Simulation" / "microrts"
BRIDGE_BIN = Path(__file__).resolve().parents[1] / "java_bridge" / "bin"


def _classpath() -> str:
    return os.pathsep.join(["lib/*", "bin", str(BRIDGE_BIN)])


MAP_CATALOG: List[Dict[str, str]] = [
    {"id": "16x16", "label": "16×16 Standard (basesWorkers16x16)", "path": "maps/16x16/basesWorkers16x16.xml", "size": "16x16"},
    {"id": "arena_chambers_32x32", "label": "32×32 Arena Chambers", "path": "maps/arena_chambers_32x32.xml", "size": "32x32"},
    {"id": "chambers32x32", "label": "32×32 Chambers", "path": "maps/chambers32x32.xml", "size": "32x32"},
    {"id": "fortress_corridors_32x32", "label": "32×32 Fortress Corridors", "path": "maps/fortress_corridors_32x32.xml", "size": "32x32"},
    {"id": "cross_barricade_32x32", "label": "32×32 Cross Barricade", "path": "maps/cross_barricade_32x32.xml", "size": "32x32"},
    {"id": "basesWorkers32x32A", "label": "32×32 Open Bases", "path": "maps/basesWorkers32x32A.xml", "size": "32x32"},
    {"id": "8x8", "label": "8×8 Rapid Skirmish", "path": "maps/8x8/basesWorkers8x8.xml", "size": "8x8"},
]


def resolve_map_path(map_size: str) -> str:
    for item in MAP_CATALOG:
        if map_size == item["id"] or map_size == item["path"]:
            return item["path"]
    if map_size == "32x32":
        return "maps/arena_chambers_32x32.xml"
    return map_size


class ArenaSession:
    def __init__(
        self,
        session_id: str,
        mode: str,
        ai1_spec: str,
        ai2_spec: str,
        map_size: str,
        max_cycles: int = 4500,
        period_ms: int = 90,
    ):
        self.session_id = session_id
        self.mode = mode
        self.ai1_spec = ai1_spec
        self.ai2_spec = ai2_spec
        self.map_path = resolve_map_path(map_size)
        self.map_size = map_size
        self.max_cycles = max_cycles
        self.period_ms = period_ms

        self.process: Optional[subprocess.Popen] = None
        self.subscribers: List[tuple] = []  # (loop, asyncio.Queue)
        self.lock = threading.Lock()
        self.latest_state: Optional[Dict[str, Any]] = None
        self.latest_extracted: Optional[Dict[str, Any]] = None
        self.match_end: Optional[Dict[str, Any]] = None
        self.closed = False

    def start(self) -> None:
        cmd = [
            "java",
            "-cp",
            _classpath(),
            "bridge.InteractiveHumanArenaRunner",
            self.mode,
            self.ai1_spec,
            self.ai2_spec,
            self.map_path,
            str(self.max_cycles),
            str(self.period_ms),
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
            if self.latest_state is not None:
                loop.call_soon_threadsafe(q.put_nowait, {"type": "state", "data": self.latest_state})
            if self.match_end is not None:
                loop.call_soon_threadsafe(q.put_nowait, {"type": "match_end", "data": self.match_end})
        return q

    def unsubscribe(self, q: asyncio.Queue) -> None:
        with self.lock:
            self.subscribers = [(lp, sq) for (lp, sq) in self.subscribers if sq is not q]

    def _broadcast(self, msg: Dict[str, Any]) -> None:
        with self.lock:
            subs = list(self.subscribers)
        for loop, q in subs:
            try:
                loop.call_soon_threadsafe(q.put_nowait, msg)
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
                if line == "READY":
                    self._broadcast({"type": "ready"})
                elif line.startswith("STATE:"):
                    state = json.loads(line[len("STATE:"):])
                    telem = state.get("telemetry", {})
                    extracted = extract_strategy_from_telemetry(telem)
                    state["theta_preview"] = extracted["vector"]
                    state["archetype_preview"] = extracted["archetype"]
                    state["extracted_summary"] = extracted["summary"]
                    self.latest_state = state
                    self.latest_extracted = extracted
                    self._broadcast({"type": "state", "data": state})
                elif line.startswith("MATCH_END:"):
                    end_data = json.loads(line[len("MATCH_END:"):])
                    telem = end_data.get("telemetry", {})
                    extracted = extract_strategy_from_telemetry(telem)
                    end_data["extracted"] = extracted
                    self.match_end = end_data
                    self._broadcast({"type": "match_end", "data": end_data})
        except Exception as e:
            self._broadcast({"type": "error", "message": str(e)})
        finally:
            self._broadcast({"type": "closed"})

    def send_command(self, command: str) -> None:
        if self.closed or self.process is None or self.process.poll() is not None:
            return
        try:
            self.process.stdin.write(command.strip() + "\n")
            self.process.stdin.flush()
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


class ArenaManager:
    def __init__(self) -> None:
        self.sessions: Dict[str, ArenaSession] = {}
        self.visual_procs: List[subprocess.Popen] = []
        self.lock = threading.Lock()

    def create_session(
        self,
        mode: str,
        ai1_spec: str,
        ai2_spec: str,
        map_size: str,
        max_cycles: int = 4500,
        period_ms: int = 90,
    ) -> ArenaSession:
        sid = uuid.uuid4().hex[:12]
        sess = ArenaSession(
            session_id=sid,
            mode=mode,
            ai1_spec=ai1_spec,
            ai2_spec=ai2_spec,
            map_size=map_size,
            max_cycles=max_cycles,
            period_ms=period_ms,
        )
        sess.start()
        with self.lock:
            self.sessions[sid] = sess
        return sess

    def get_session(self, session_id: str) -> Optional[ArenaSession]:
        with self.lock:
            return self.sessions.get(session_id)

    def stop_session(self, session_id: str) -> bool:
        with self.lock:
            sess = self.sessions.pop(session_id, None)
        if sess:
            sess.stop()
            return True
        return False

    def launch_swing_visual(self, p0_weights: List[float], p1_spec: Any, map_size: str, max_cycles: int = 6000) -> int:
        w0 = "EVOLVED:" + ";".join(f"{float(w):.4f}" for w in p0_weights)
        if isinstance(p1_spec, list):
            w1 = "EVOLVED:" + ";".join(f"{float(w):.4f}" for w in p1_spec)
        else:
            w1 = str(p1_spec)
        map_path = resolve_map_path(map_size)
        cmd = [
            "java",
            "-cp",
            os.pathsep.join(["lib/*", "bin"]),
            "tests.EvolvedVisualGameRunner",
            w0,
            w1,
            map_path,
        ]
        proc = subprocess.Popen(
            cmd,
            cwd=str(MICRORTS_DIR),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        with self.lock:
            self.visual_procs = [p for p in self.visual_procs if p.poll() is None]
            self.visual_procs.append(proc)
        return proc.pid

    def cleanup_all(self) -> None:
        with self.lock:
            sessions = list(self.sessions.values())
            self.sessions.clear()
            vprocs = list(self.visual_procs)
            self.visual_procs.clear()
        for s in sessions:
            s.stop()
        for vp in vprocs:
            try:
                if vp.poll() is None:
                    vp.kill()
                    vp.wait(timeout=2)
            except Exception:
                pass
