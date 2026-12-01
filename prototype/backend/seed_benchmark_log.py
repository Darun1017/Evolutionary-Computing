"""
seed_benchmark_log.py
Generates a real 20-generation benchmark run using Codes/SEM7_ERv2.py
and Java microRTS, saved into prototype/logs/runs/.
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from engine import run_coevolution_experiment  # noqa: E402
from run_logger import save_run_log  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", default="benchmark_20gen_32x32_progressive")
    parser.add_argument("--opponent", default="ROTATING_BOTS")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    run_id = args.run_id
    t0 = time.time()

    def on_evt(evt):
        etype = evt.get("type")
        if etype == "generation":
            g = evt["data"]
            save_run_log(run_id, evt["run_doc"])
            summaries = []
            for k, a in g["algorithms"].items():
                m = a["metrics"]
                fail_n = a["mechanics"]["counts"]["failure_pruned"]
                summaries.append(f"{k}:wr={m['best_win_rate']:.0f}%,e={m['best_e_i']:.2f},fail={fail_n}")
            print(f"Gen {g['generation']:2d}/20 | {g['opponent']:<20s} | W={g['map']['total_walls']:3d} | " + " | ".join(summaries), flush=True)
        elif etype in ("complete", "stopped"):
            save_run_log(run_id, evt["data"])

    doc = run_coevolution_experiment(
        run_id=run_id,
        algorithms=["cce", "td_up", "ec_sa_up"],
        target_opponent=args.opponent,
        generations=20,
        pop_size=8,
        map_mode="32x32_progressive",
        k_games=1,
        val_games=3,
        n_workers=8,
        seed=args.seed,
        is_mock=False,
        on_event=on_evt,
    )
    print(f"Done in {time.time() - t0:.1f}s -> status={doc['status']}", flush=True)


if __name__ == "__main__":
    main()
