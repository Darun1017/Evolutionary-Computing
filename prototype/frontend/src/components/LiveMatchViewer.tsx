"use client";

import React, { useEffect, useRef, useState } from "react";
import { Monitor, Pause, Play, Square } from "lucide-react";
import { WS_BASE, stopArenaSession, watchShowdownMatch } from "@/lib/api";
import type { ArenaState, MatchEndPayload } from "@/types/research";

interface LiveMatchViewerProps {
  title: string;
  p0Label: string;
  p1Label: string;
  sessionId: string | null;
  onSessionClosed?: () => void;
  onMatchEnd?: (result: MatchEndPayload) => void;
  onLaunchSwingWindow?: () => void;
}

export function LiveMatchViewer({
  title,
  p0Label,
  p1Label,
  sessionId,
  onSessionClosed,
  onMatchEnd,
  onLaunchSwingWindow,
}: LiveMatchViewerProps) {
  const [state, setState] = useState<ArenaState | null>(null);
  const [matchResultRecord, setMatchResultRecord] = useState<{
    sid: string;
    data: MatchEndPayload;
  } | null>(null);
  const [activeSid, setActiveSid] = useState<string | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const wsRef = useRef<WebSocket | null>(null);

  const matchResult = matchResultRecord?.sid === sessionId ? matchResultRecord.data : null;
  const isActive = Boolean(sessionId && activeSid === sessionId);

  useEffect(() => {
    if (!sessionId) return;
    const ws = new WebSocket(`${WS_BASE}/ws/arena/${encodeURIComponent(sessionId)}`);
    wsRef.current = ws;

    ws.onopen = () => {
      setActiveSid(sessionId);
      setMatchResultRecord(null);
    };

    ws.onmessage = (ev) => {
      try {
        const msg = JSON.parse(ev.data);
        if (msg.type === "state") {
          setActiveSid(sessionId);
          setState(msg.data);
        } else if (msg.type === "match_end") {
          const endData: MatchEndPayload = msg.data;
          setState(endData.final_state);
          setMatchResultRecord({ sid: sessionId, data: endData });
          setActiveSid(null);
          onMatchEnd?.(endData);
        } else if (msg.type === "closed") {
          setActiveSid(null);
          onSessionClosed?.();
        }
      } catch {
        // ignore parse error
      }
    };
    ws.onerror = () => {
      setActiveSid(null);
    };

    return () => {
      ws.close();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [sessionId]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !state) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const w = state.width;
    const h = state.height;
    const size = 480;
    const cell = size / w;

    ctx.fillStyle = "#0B1120";
    ctx.fillRect(0, 0, size, size);

    // Terrain grid
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const isWall = state.terrain[y * w + x] === "1";
        ctx.fillStyle = isWall
          ? "#475569"
          : (x + y) % 2 === 0
          ? "#0F172A"
          : "#131C31";
        ctx.fillRect(x * cell, y * cell, cell, cell);
        ctx.strokeStyle = "#1E293B";
        ctx.lineWidth = 0.6;
        ctx.strokeRect(x * cell, y * cell, cell, cell);
      }
    }

    // Units
    for (const u of state.units) {
      const cx = (u.x + 0.5) * cell;
      const cy = (u.y + 0.5) * cell;
      let fill = "#38BDF8";
      if (u.type === "Resource") fill = "#10B981";
      else if (u.player === 0) {
        fill = u.type === "Base" || u.type === "Barracks" ? "#2563EB" : u.type === "Heavy" ? "#F59E0B" : u.type === "Ranged" ? "#2DD4BF" : "#38BDF8";
      } else {
        fill = u.type === "Base" || u.type === "Barracks" ? "#DC2626" : u.type === "Heavy" ? "#F97316" : u.type === "Ranged" ? "#EC4899" : "#FB7185";
      }

      const isBuilding = u.type === "Base" || u.type === "Barracks" || u.type === "Resource";
      const radius = isBuilding ? cell * 0.42 : u.type === "Worker" ? cell * 0.3 : cell * 0.35;

      ctx.fillStyle = fill;
      ctx.strokeStyle = "#0F172A";
      ctx.lineWidth = 1.2;
      if (isBuilding) {
        ctx.fillRect(cx - radius, cy - radius, radius * 2, radius * 2);
        ctx.strokeRect(cx - radius, cy - radius, radius * 2, radius * 2);
      } else {
        ctx.beginPath();
        ctx.arc(cx, cy, radius, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
      }

      // Label
      const badge = u.type === "Resource" ? "$" : u.type === "Barracks" ? "K" : u.type[0];
      ctx.fillStyle = "#FFFFFF";
      ctx.font = `bold ${Math.max(8, Math.floor(cell * 0.44))}px monospace`;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(badge, cx, cy + 0.5);

      // HP bar
      if (u.type !== "Resource" && u.hp < u.max_hp) {
        const bw = Math.max(4, cell - 4);
        ctx.fillStyle = "#7F1D1D";
        ctx.fillRect(u.x * cell + 2, u.y * cell + 1, bw, 2.5);
        ctx.fillStyle = "#22C55E";
        ctx.fillRect(u.x * cell + 2, u.y * cell + 1, Math.max(1, (bw * u.hp) / Math.max(1, u.max_hp)), 2.5);
      }
    }
  }, [state]);

  const sendCmd = (cmd: string) => {
    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify({ command: cmd }));
    }
  };

  const handleStop = async () => {
    sendCmd("FINISH");
    if (sessionId) {
      await stopArenaSession(sessionId).catch(() => {});
    }
    setActiveSid(null);
  };

  const p0Units = state?.units.filter((u) => u.player === 0).length ?? 0;
  const p1Units = state?.units.filter((u) => u.player === 1).length ?? 0;

  return (
    <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-2.5">
        <div>
          <h4 className="text-sm font-semibold text-slate-900">{title}</h4>
          <p className="font-mono text-xs text-slate-500">
            <span className="font-semibold text-sky-700">P0 Blue: {p0Label}</span>
            {" vs "}
            <span className="font-semibold text-rose-700">P1 Red: {p1Label}</span>
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          {isActive && state && (
            <>
              <button
                type="button"
                onClick={() => sendCmd(`PAUSE ${state.paused ? 0 : 1}`)}
                className="inline-flex items-center gap-1 rounded-lg border border-slate-300 bg-white px-2.5 py-1 text-xs font-semibold text-slate-700 hover:bg-slate-50"
              >
                {state.paused ? <Play className="h-3 w-3" /> : <Pause className="h-3 w-3" />}
                {state.paused ? "Resume" : "Pause"}
              </button>
              <select
                value={state.period_ms}
                onChange={(e) => sendCmd(`SPEED ${e.target.value}`)}
                className="rounded-lg border border-slate-300 bg-white px-2 py-1 text-xs font-medium text-slate-700"
              >
                <option value={80}>0.5× Slow</option>
                <option value={40}>1.0× Live</option>
                <option value={20}>2.0× Fast</option>
                <option value={10}>4.0× Turbo</option>
              </select>
              <button
                type="button"
                onClick={handleStop}
                className="inline-flex items-center gap-1 rounded-lg bg-rose-600 px-2.5 py-1 text-xs font-semibold text-white hover:bg-rose-700"
              >
                <Square className="h-3 w-3" />
                Stop
              </button>
            </>
          )}
          {onLaunchSwingWindow && (
            <button
              type="button"
              onClick={onLaunchSwingWindow}
              className="inline-flex items-center gap-1 rounded-lg border border-slate-300 bg-slate-50 px-2.5 py-1 text-xs font-semibold text-slate-700 hover:bg-slate-100"
            >
              <Monitor className="h-3 w-3" />
              Java Swing Window
            </button>
          )}
        </div>
      </div>

      {/* Live Stats Strip */}
      <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg bg-slate-50 px-3 py-2 font-mono text-xs border border-slate-200">
        <span>Cycle: <strong>{state?.time ?? 0}</strong></span>
        <span className="text-sky-700">P0 Res: <strong>{state?.p0_resources ?? 0}</strong> · Units: <strong>{p0Units}</strong></span>
        <span className="text-rose-700">P1 Res: <strong>{state?.p1_resources ?? 0}</strong> · Units: <strong>{p1Units}</strong></span>
        {matchResult && (
          <span
            className={`rounded-full px-2.5 py-0.5 font-bold ${
              matchResult.winner === 0
                ? "bg-emerald-100 text-emerald-800"
                : matchResult.winner === 1
                ? "bg-rose-100 text-rose-800"
                : "bg-amber-100 text-amber-800"
            }`}
          >
            {matchResult.winner === 0 ? `${p0Label} WON` : matchResult.winner === 1 ? `${p1Label} WON` : "DRAW"} ({matchResult.cycles}c)
          </span>
        )}
      </div>

      <div className="flex justify-center rounded-xl bg-slate-950 p-2 border border-slate-800">
        {state ? (
          <canvas
            ref={canvasRef}
            width={480}
            height={480}
            className="max-w-full rounded-md"
          />
        ) : (
          <div className="flex h-[360px] w-full items-center justify-center text-xs text-slate-400">
            {sessionId ? "Connecting to Java microRTS engine..." : "Run a simulation to watch live map execution."}
          </div>
        )}
      </div>
    </div>
  );
}

export async function launchWatchSession(
  p0Weights: number[],
  opponent: { weights?: number[]; bot?: string },
  mapSize: string,
  mode: "web" | "gui"
) {
  return watchShowdownMatch({
    p0_weights: p0Weights,
    p1_weights: opponent.weights,
    p1_bot: opponent.bot,
    map_size: mapSize,
    mode,
    period_ms: 25,
    max_cycles: 6000,
  });
}
