# TD-CCEA Interactive Research Prototype & Live Arena

Full-stack interactive prototype for **Trajectory-Driven Competitive Co-Evolutionary Algorithm (TD-CCEA)** in microRTS, directly wrapping `Codes/SEM7_ERv2.py` and the Java microRTS engine (`Codes/Simulation/microrts`).

## Folder Layout
- `java_bridge/` — Custom Java microRTS runners (`InteractiveHumanArenaRunner` and `DualEvolvedVisualRunner`) compiled cleanly against `Codes/Simulation/microrts` without modifying the original repo files.
- `backend/` — Python FastAPI backend (`main.py`, `engine.py`, `strategy_extractor.py`, `arena_manager.py`, `run_logger.py`) exposing SSE & WebSocket streaming endpoints.
- `frontend/` — Next.js App Router + TypeScript + Tailwind CSS three-tab dashboard.
- `logs/runs/` — Persisted generation-by-generation JSON run logs (seeded out-of-the-box with `benchmark_20gen_32x32_progressive.json`).

## Running Locally

### Option 1: One-Command Launcher (Windows PowerShell)
```powershell
powershell -ExecutionPolicy Bypass -File .\prototype\start_prototype.ps1
```

### Option 2: Separate Terminals

1. **Start Backend (port 8000):**
   ```powershell
   python -m uvicorn main:app --host 127.0.0.1 --port 8000 --app-dir prototype/backend
   ```

2. **Start Frontend (port 3000 — fast pre-built server):**
   ```powershell
   npm --prefix prototype/frontend run start
   ```
   *(Use `npm --prefix prototype/frontend run dev` only if editing frontend code.)*

Open **http://localhost:3000** in your browser.

## Re-Compiling Java Bridge (if modified)
```powershell
javac -cp "Codes/Simulation/microrts/lib/*;Codes/Simulation/microrts/bin" -d prototype/java_bridge/bin prototype/java_bridge/src/bridge/DualEvolvedVisualRunner.java prototype/java_bridge/src/bridge/InteractiveHumanArenaRunner.java
```
