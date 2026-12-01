"""
main.py
FastAPI backend bridging the 5-Tab Next.js prototype dashboard with
Codes/SEM7_ERv2.py, Gemini API strategy translation, and Java microRTS runners.
"""

import asyncio
import json
import threading
import uuid
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from arena_manager import ArenaManager, MAP_CATALOG
from engine import (
    ALGORITHM_INFO,
    AVAILABLE_OPPONENTS,
    DEFAULT_ALGORITHMS,
    get_pre_evolved_champions,
    run_coevolution_experiment,
    run_counter_evolution,
    run_direct_championship,
    stop_all_active_pools,
)
from gemini_translator import translate_prompt_to_strategy
from human_match_manager import HumanMatchManager
from run_logger import list_run_logs, load_run_log, make_run_id, save_run_log
from strategy_extractor import GENE_METADATA, MACRO_INDICES, MICRO_INDICES, WEIGHT_NAMES


class StartRunRequest(BaseModel):
    algorithms: List[str] = Field(default_factory=lambda: list(DEFAULT_ALGORITHMS))
    target_opponent: str = "LightRush"
    generations: int = Field(default=5, ge=1, le=30)
    pop_size: int = Field(default=8, ge=4, le=30)
    map_mode: str = "16x16"
    k_games: int = Field(default=2, ge=1, le=10)
    val_games: int = Field(default=2, ge=0, le=20)
    workers: int = Field(default=8, ge=1, le=16)
    seed: int = 42
    is_mock: bool = False


class StartHumanMatchRequest(BaseModel):
    opponent_bot: str = "LightRush"
    map_size: str = "16x16"
    max_cycles: int = Field(default=8000, ge=500, le=15000)


class GeminiTranslateRequest(BaseModel):
    prompt: str = Field(..., min_length=3)
    api_key: Optional[str] = None


class StartArenaRequest(BaseModel):
    mode: str = "web"
    opponent_bot: str = "LightRush"
    map_size: str = "8x8"
    max_cycles: int = Field(default=4500, ge=500, le=12000)
    period_ms: int = Field(default=95, ge=15, le=400)


class ArenaCommandRequest(BaseModel):
    command: str


class StartCounterRequest(BaseModel):
    algorithm: str = "ec_sa_up"
    theta_evaluator: List[float] = Field(..., min_length=20, max_length=20)
    generations: int = Field(default=5, ge=1, le=25)
    pop_size: int = Field(default=8, ge=4, le=24)
    map_size: str = "16x16"
    k_games: int = Field(default=2, ge=1, le=8)
    h2h_games: int = Field(default=6, ge=2, le=20)
    workers: int = Field(default=8, ge=1, le=16)
    seed: int = 101
    is_mock: bool = False


class DirectChampionshipRequest(BaseModel):
    theta_evaluator: List[float] = Field(..., min_length=20, max_length=20)
    map_size: str = "16x16"
    games_per_rival: int = Field(default=4, ge=2, le=12)
    rival_keys: Optional[List[str]] = None


class WatchMatchRequest(BaseModel):
    p0_weights: List[float] = Field(..., min_length=20, max_length=20)
    p1_weights: Optional[List[float]] = Field(default=None, min_length=20, max_length=20)
    p1_bot: Optional[str] = None
    map_size: str = "16x16"
    mode: str = "web"
    period_ms: int = Field(default=35, ge=10, le=250)
    max_cycles: int = Field(default=6000, ge=500, le=12000)


class RunJob:
    def __init__(self, job_id: str) -> None:
        self.job_id = job_id
        self.stop_event = threading.Event()
        self.events: List[Dict[str, Any]] = []
        self.subscribers: List[tuple] = []
        self.lock = threading.Lock()
        self.done = False
        self.result: Optional[Dict[str, Any]] = None

    def push_event(self, evt: Dict[str, Any]) -> None:
        with self.lock:
            self.events.append(evt)
            if evt.get("type") in ("complete", "stopped", "error"):
                self.done = True
            subs = list(self.subscribers)
        for loop, q in subs:
            try:
                loop.call_soon_threadsafe(q.put_nowait, evt)
            except Exception:
                pass

    def subscribe(self, loop: asyncio.AbstractEventLoop) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue()
        with self.lock:
            for existing in self.events:
                loop.call_soon_threadsafe(q.put_nowait, existing)
            if not self.done:
                self.subscribers.append((loop, q))
        return q

    def unsubscribe(self, q: asyncio.Queue) -> None:
        with self.lock:
            self.subscribers = [(lp, sq) for (lp, sq) in self.subscribers if sq is not q]


ACTIVE_RUNS: Dict[str, RunJob] = {}
ACTIVE_COUNTERS: Dict[str, RunJob] = {}
JOBS_LOCK = threading.Lock()
ARENA_MANAGER = ArenaManager()
HUMAN_MATCH_MANAGER = HumanMatchManager()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    yield
    with JOBS_LOCK:
        for job in list(ACTIVE_RUNS.values()) + list(ACTIVE_COUNTERS.values()):
            job.stop_event.set()
    stop_all_active_pools()
    ARENA_MANAGER.cleanup_all()
    HUMAN_MATCH_MANAGER.cleanup_all()


app = FastAPI(
    title="TD-CCEA 5-Tab Research Showcase & Human Arena API",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "algorithms": ALGORITHM_INFO,
        "default_algorithms": DEFAULT_ALGORITHMS,
        "opponents": AVAILABLE_OPPONENTS,
        "weight_names": WEIGHT_NAMES,
        "macro_indices": MACRO_INDICES,
        "micro_indices": MICRO_INDICES,
        "gene_metadata": GENE_METADATA,
        "maps": MAP_CATALOG,
        "champions": get_pre_evolved_champions(),
    }


@app.get("/api/maps")
def get_maps() -> Dict[str, Any]:
    return {"maps": MAP_CATALOG}


@app.get("/api/champions")
def get_champions() -> Dict[str, Any]:
    return {"champions": get_pre_evolved_champions()}


# ═══════════════════════════════════════════════════════════════
#  TAB 1: MULTI-ALGORITHM CO-EVOLUTION & LOG REPLAY
# ═══════════════════════════════════════════════════════════════

@app.post("/api/runs/start")
def start_live_run(req: StartRunRequest) -> Dict[str, Any]:
    run_id = make_run_id("live")
    job = RunJob(run_id)
    with JOBS_LOCK:
        ACTIVE_RUNS[run_id] = job

    def _on_event(evt: Dict[str, Any]) -> None:
        etype = evt.get("type")
        if etype == "init":
            save_run_log(run_id, evt["data"])
            job.push_event({"type": "init", "data": evt["data"]})
        elif etype == "generation":
            save_run_log(run_id, evt["run_doc"])
            job.push_event({"type": "generation", "data": evt["data"]})
        elif etype in ("complete", "stopped"):
            save_run_log(run_id, evt["data"])
            job.result = evt["data"]
            job.push_event({"type": etype, "data": evt["data"]})

    def _worker() -> None:
        try:
            run_coevolution_experiment(
                run_id=run_id,
                algorithms=req.algorithms,
                target_opponent=req.target_opponent,
                generations=req.generations,
                pop_size=req.pop_size,
                map_mode=req.map_mode,
                k_games=req.k_games,
                val_games=req.val_games,
                n_workers=req.workers,
                seed=req.seed,
                is_mock=req.is_mock,
                on_event=_on_event,
                stop_event=job.stop_event,
            )
        except Exception as e:
            job.push_event({"type": "error", "message": str(e)})

    threading.Thread(target=_worker, daemon=True).start()
    return {"run_id": run_id}


async def _sse_generator(job: RunJob):
    loop = asyncio.get_running_loop()
    q = job.subscribe(loop)
    try:
        while True:
            try:
                evt = await asyncio.wait_for(q.get(), timeout=15.0)
            except asyncio.TimeoutError:
                yield ": keepalive\n\n"
                if job.done:
                    break
                continue
            etype = evt.get("type", "message")
            payload = evt.get("data", evt)
            yield f"event: {etype}\ndata: {json.dumps(payload)}\n\n"
            if etype in ("complete", "stopped", "error"):
                break
    finally:
        job.unsubscribe(q)


@app.get("/api/runs/{run_id}/stream")
async def stream_run(run_id: str):
    with JOBS_LOCK:
        job = ACTIVE_RUNS.get(run_id)
    if job is None:
        stored = load_run_log(run_id)
        if stored is not None:
            async def _replay_complete():
                yield f"event: complete\ndata: {json.dumps(stored)}\n\n"
            return StreamingResponse(
                _replay_complete(),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )
        raise HTTPException(status_code=404, detail="Run not found")

    return StreamingResponse(
        _sse_generator(job),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/api/runs/{run_id}/stop")
def stop_run(run_id: str) -> Dict[str, Any]:
    with JOBS_LOCK:
        job = ACTIVE_RUNS.get(run_id)
    if not job:
        raise HTTPException(status_code=404, detail="Active run not found")
    job.stop_event.set()
    return {"status": "stopping", "run_id": run_id}


@app.get("/api/runs")
def get_runs() -> Dict[str, Any]:
    return {"runs": list_run_logs()}


@app.get("/api/runs/{run_id}")
def get_run(run_id: str) -> Dict[str, Any]:
    data = load_run_log(run_id)
    if data is None:
        raise HTTPException(status_code=404, detail="Stored run not found")
    return data


# ═══════════════════════════════════════════════════════════════
#  TAB 2: GENUINE HUMAN RTS MATCH (JAVA HumanRTSFrame)
# ═══════════════════════════════════════════════════════════════

def _resolve_opponent_spec(bot_name: str) -> str:
    if bot_name == "EvolvedBrainAI":
        champs = get_pre_evolved_champions()
        champ = champs.get("ec_sa_up") or champs.get("td_up") or champs.get("cce")
        if champ:
            return "EVOLVED:" + ";".join(f"{float(w):.4f}" for w in champ["weights"])
        return "LightRush"
    return bot_name


@app.post("/api/human-match/start")
def start_human_match(req: StartHumanMatchRequest) -> Dict[str, Any]:
    opp_spec = _resolve_opponent_spec(req.opponent_bot)
    sess = HUMAN_MATCH_MANAGER.start_match(
        opponent_spec=opp_spec,
        opponent_label=req.opponent_bot,
        map_name=req.map_size,
        max_cycles=req.max_cycles,
    )
    return {
        "session_id": sess.session_id,
        "opponent_bot": req.opponent_bot,
        "map_path": sess.map_path,
    }


@app.get("/api/human-match/{session_id}/stream")
async def stream_human_match(session_id: str):
    sess = HUMAN_MATCH_MANAGER.get(session_id)
    if not sess:
        raise HTTPException(status_code=404, detail="Human match session not found")

    async def _gen():
        loop = asyncio.get_running_loop()
        q = sess.subscribe(loop)
        try:
            while True:
                try:
                    evt = await asyncio.wait_for(q.get(), timeout=15.0)
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"
                    continue
                etype = evt.get("type", "tick")
                payload = evt.get("data", {})
                yield f"event: {etype}\ndata: {json.dumps(payload)}\n\n"
                if etype in ("complete", "closed", "error"):
                    break
        finally:
            sess.unsubscribe(q)

    return StreamingResponse(
        _gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/api/human-match/{session_id}/finish")
def finish_human_match(session_id: str) -> Dict[str, Any]:
    sess = HUMAN_MATCH_MANAGER.get(session_id)
    if not sess:
        raise HTTPException(status_code=404, detail="Human match session not found")
    sess.finish()
    return {"status": "finishing", "session_id": session_id}


@app.post("/api/human-match/{session_id}/stop")
def stop_human_match(session_id: str) -> Dict[str, Any]:
    stopped = HUMAN_MATCH_MANAGER.stop(session_id)
    if not stopped:
        raise HTTPException(status_code=404, detail="Human match session not found")
    return {"status": "stopped", "session_id": session_id}


# ═══════════════════════════════════════════════════════════════
#  TAB 3: GEMINI NATURAL LANGUAGE STRATEGY TRANSLATOR
# ═══════════════════════════════════════════════════════════════

@app.post("/api/gemini/translate")
def gemini_translate(req: GeminiTranslateRequest) -> Dict[str, Any]:
    try:
        return translate_prompt_to_strategy(req.prompt, api_key=req.api_key)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Gemini translation error: {e}")


# ═══════════════════════════════════════════════════════════════
#  SHARED LIVE MAP SIMULATION & VISUAL VIEWER (TABS 3, 4, 5)
# ═══════════════════════════════════════════════════════════════

@app.post("/api/match/watch")
@app.post("/api/showdown/watch")
def watch_match(req: WatchMatchRequest) -> Dict[str, Any]:
    if req.p1_weights is not None:
        p1_spec: Any = req.p1_weights
        p1_str = "EVOLVED:" + ";".join(f"{float(w):.4f}" for w in req.p1_weights)
    else:
        bot = req.p1_bot or "LightRush"
        p1_spec = _resolve_opponent_spec(bot)
        p1_str = str(p1_spec)

    if req.mode == "gui":
        pid = ARENA_MANAGER.launch_swing_visual(req.p0_weights, p1_spec, req.map_size, max_cycles=req.max_cycles)
        return {"mode": "gui", "pid": pid}

    w0 = "EVOLVED:" + ";".join(f"{float(w):.4f}" for w in req.p0_weights)
    sess = ARENA_MANAGER.create_session(
        mode="watch",
        ai1_spec=w0,
        ai2_spec=p1_str,
        map_size=req.map_size,
        max_cycles=req.max_cycles,
        period_ms=req.period_ms,
    )
    return {"mode": "web", "session_id": sess.session_id, "map_size": req.map_size}


@app.post("/api/arena/start")
def start_arena(req: StartArenaRequest) -> Dict[str, Any]:
    mode = "gui" if req.mode == "gui" else "web"
    sess = ARENA_MANAGER.create_session(
        mode=mode,
        ai1_spec="HUMAN",
        ai2_spec=req.opponent_bot,
        map_size=req.map_size,
        max_cycles=req.max_cycles,
        period_ms=req.period_ms,
    )
    return {
        "session_id": sess.session_id,
        "mode": mode,
        "opponent_bot": req.opponent_bot,
        "map_size": req.map_size,
    }


@app.post("/api/arena/{session_id}/command")
def send_arena_command(session_id: str, req: ArenaCommandRequest) -> Dict[str, Any]:
    sess = ARENA_MANAGER.get_session(session_id)
    if not sess:
        raise HTTPException(status_code=404, detail="Arena session not found")
    sess.send_command(req.command)
    return {"ok": True}


@app.post("/api/arena/{session_id}/stop")
def stop_arena(session_id: str) -> Dict[str, Any]:
    stopped = ARENA_MANAGER.stop_session(session_id)
    if not stopped:
        raise HTTPException(status_code=404, detail="Arena session not found")
    return {"status": "stopped", "session_id": session_id}


@app.websocket("/ws/arena/{session_id}")
async def arena_websocket(websocket: WebSocket, session_id: str):
    sess = ARENA_MANAGER.get_session(session_id)
    if not sess:
        await websocket.close(code=4404)
        return
    await websocket.accept()
    loop = asyncio.get_running_loop()
    q = sess.subscribe(loop)

    async def _sender():
        try:
            while True:
                msg = await q.get()
                await websocket.send_text(json.dumps(msg))
                if msg.get("type") == "closed":
                    break
        except Exception:
            pass

    async def _receiver():
        try:
            while True:
                raw = await websocket.receive_text()
                try:
                    payload = json.loads(raw)
                    cmd = payload.get("command", "")
                except Exception:
                    cmd = raw
                if cmd:
                    sess.send_command(str(cmd))
        except WebSocketDisconnect:
            pass
        except Exception:
            pass

    sender_task = asyncio.create_task(_sender())
    receiver_task = asyncio.create_task(_receiver())
    try:
        done, pending = await asyncio.wait(
            [sender_task, receiver_task], return_when=asyncio.FIRST_COMPLETED
        )
        for p in pending:
            p.cancel()
    finally:
        sess.unsubscribe(q)


# ═══════════════════════════════════════════════════════════════
#  TAB 5: COUNTER-EVOLUTION & DIRECT CHAMPIONSHIP SHOWDOWN
# ═══════════════════════════════════════════════════════════════

@app.post("/api/counter/start")
def start_counter_evolution(req: StartCounterRequest) -> Dict[str, Any]:
    counter_id = uuid.uuid4().hex[:10]
    job = RunJob(counter_id)
    with JOBS_LOCK:
        ACTIVE_COUNTERS[counter_id] = job

    def _on_event(evt: Dict[str, Any]) -> None:
        etype = evt.get("type")
        if etype in ("complete", "stopped"):
            job.result = evt["data"]
        job.push_event(evt)

    def _worker() -> None:
        try:
            run_counter_evolution(
                counter_id=counter_id,
                algorithm=req.algorithm,
                theta_evaluator=req.theta_evaluator,
                generations=req.generations,
                pop_size=req.pop_size,
                map_size=req.map_size,
                k_games=req.k_games,
                h2h_games=req.h2h_games,
                n_workers=req.workers,
                seed=req.seed,
                is_mock=req.is_mock,
                on_event=_on_event,
                stop_event=job.stop_event,
            )
        except Exception as e:
            job.push_event({"type": "error", "message": str(e)})

    threading.Thread(target=_worker, daemon=True).start()
    return {"counter_id": counter_id}


@app.get("/api/counter/{counter_id}/stream")
async def stream_counter(counter_id: str):
    with JOBS_LOCK:
        job = ACTIVE_COUNTERS.get(counter_id)
    if not job:
        raise HTTPException(status_code=404, detail="Counter-evolution job not found")
    return StreamingResponse(
        _sse_generator(job),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/api/counter/{counter_id}/stop")
def stop_counter(counter_id: str) -> Dict[str, Any]:
    with JOBS_LOCK:
        job = ACTIVE_COUNTERS.get(counter_id)
    if not job:
        raise HTTPException(status_code=404, detail="Counter-evolution job not found")
    job.stop_event.set()
    return {"status": "stopping", "counter_id": counter_id}


@app.get("/api/counter/{counter_id}")
def get_counter(counter_id: str) -> Dict[str, Any]:
    with JOBS_LOCK:
        job = ACTIVE_COUNTERS.get(counter_id)
    if not job or job.result is None:
        raise HTTPException(status_code=404, detail="Counter-evolution result not ready")
    return job.result


@app.post("/api/championship/run")
async def run_championship(req: DirectChampionshipRequest) -> Dict[str, Any]:
    return await asyncio.to_thread(
        run_direct_championship,
        req.theta_evaluator,
        req.map_size,
        req.games_per_rival,
        8,
        req.rival_keys,
    )
