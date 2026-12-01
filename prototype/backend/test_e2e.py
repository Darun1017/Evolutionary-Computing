import asyncio
import json
import subprocess
import sys
import time
from pathlib import Path

import requests
import websockets


def main() -> None:
    backend_dir = Path(__file__).resolve().parent
    logs_dir = backend_dir.parent / "logs" / "runs"

    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "main:app", "--host", "127.0.0.1", "--port", "8011"],
        cwd=str(backend_dir),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        for _ in range(30):
            try:
                r = requests.get("http://127.0.0.1:8011/api/health", timeout=1)
                if r.ok:
                    break
            except Exception:
                time.sleep(0.3)
        health = requests.get("http://127.0.0.1:8011/api/health", timeout=5).json()
        assert health["status"] == "ok"
        print("1. Health OK, algos:", list(health["algorithms"].keys()))

        runs = requests.get("http://127.0.0.1:8011/api/runs", timeout=5).json()["runs"]
        assert len(runs) >= 1
        print("2. Stored runs count:", len(runs), "first:", runs[0]["run_id"], "gens:", runs[0]["generations_completed"])

        # Test Tab 1 live SSE run (2 gens 8x8)
        start_res = requests.post(
            "http://127.0.0.1:8011/api/runs/start",
            json={
                "algorithms": ["cce", "td_up", "ec_sa_up"],
                "target_opponent": "LightRush",
                "generations": 2,
                "pop_size": 6,
                "map_mode": "8x8",
                "k_games": 1,
                "val_games": 1,
                "workers": 4,
            },
            timeout=10,
        ).json()
        run_id = start_res["run_id"]
        ev_types = []
        with requests.get(f"http://127.0.0.1:8011/api/runs/{run_id}/stream", stream=True, timeout=60) as resp:
            for line in resp.iter_lines(decode_unicode=True):
                if line and line.startswith("event:"):
                    ev_types.append(line.split(":", 1)[1].strip())
        assert "complete" in ev_types
        print("3. Tab 1 SSE events:", ev_types)
        test_log = logs_dir / f"{run_id}.json"
        if test_log.exists():
            test_log.unlink()

        # Test Tab 2 Arena WS
        arena = requests.post(
            "http://127.0.0.1:8011/api/arena/start",
            json={"mode": "web", "opponent_bot": "WorkerRush", "map_size": "8x8", "period_ms": 30},
            timeout=10,
        ).json()
        sid = arena["session_id"]

        async def test_ws():
            async with websockets.connect(f"ws://127.0.0.1:8011/ws/arena/{sid}") as ws:
                got_state = None
                for _ in range(15):
                    msg = json.loads(await ws.recv())
                    if msg["type"] == "state":
                        got_state = msg["data"]
                        break
                assert got_state is not None
                base = next(u for u in got_state["units"] if u["player"] == 0 and u["type"] == "Base")
                base_id = base["id"]
                await ws.send(json.dumps({"command": f"TRAIN {base_id} Worker"}))
                await asyncio.sleep(0.4)
                await ws.send(json.dumps({"command": "FINISH"}))
                while True:
                    msg = json.loads(await ws.recv())
                    if msg["type"] == "match_end":
                        return msg["data"]

        end_data = asyncio.run(test_ws())
        theta_eval = end_data["extracted"]["vector"]
        assert len(theta_eval) == 20
        print("4. Tab 2 Extracted theta_eval len:", len(theta_eval), "archetype:", end_data["extracted"]["archetype"])

        # Test Tab 3 Counter-Evolution + Showdown + Watch stream
        cnt = requests.post(
            "http://127.0.0.1:8011/api/counter/start",
            json={
                "algorithm": "ec_sa_up",
                "theta_evaluator": theta_eval,
                "generations": 2,
                "pop_size": 6,
                "map_size": "8x8",
                "k_games": 1,
                "h2h_games": 4,
                "workers": 4,
            },
            timeout=10,
        ).json()
        cid = cnt["counter_id"]
        c_ev = []
        with requests.get(f"http://127.0.0.1:8011/api/counter/{cid}/stream", stream=True, timeout=60) as resp:
            for line in resp.iter_lines(decode_unicode=True):
                if line and line.startswith("event:"):
                    c_ev.append(line.split(":", 1)[1].strip())
        assert "complete" in c_ev
        cres = requests.get(f"http://127.0.0.1:8011/api/counter/{cid}", timeout=5).json()
        sd = cres["showdown"]
        print("5. Tab 3 SSE:", c_ev, "Showdown:", f"{sd['ai_wins']}W-{sd['evaluator_wins']}L-{sd['draws']}D")

        # Test Tab 3 Watch stream
        wres = requests.post(
            "http://127.0.0.1:8011/api/showdown/watch",
            json={
                "p0_weights": cres["champion_weights"],
                "p1_weights": theta_eval,
                "map_size": "8x8",
                "mode": "web",
                "period_ms": 25,
            },
            timeout=10,
        ).json()
        wsid = wres["session_id"]

        async def test_watch_ws():
            async with websockets.connect(f"ws://127.0.0.1:8011/ws/arena/{wsid}") as ws:
                for _ in range(10):
                    m = json.loads(await ws.recv())
                    if m["type"] == "state":
                        await ws.send(json.dumps({"command": "FINISH"}))
                        return m["data"]["time"]

        wt = asyncio.run(test_watch_ws())
        print("6. Tab 3 Watch stream OK, initial state cycle:", wt)
        print("ALL E2E BACKEND CHECKS PASSED!")
    finally:
        proc.terminate()
        proc.wait(timeout=5)


if __name__ == "__main__":
    main()
