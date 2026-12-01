"use client";

import React, { createContext, useCallback, useContext, useState } from "react";
import type { StrategySource, SyncedStrategyMetadata } from "@/types/research";

interface StrategyContextValue {
  evaluatorVector: number[] | null;
  vectorSource: StrategySource | null;
  sourceMetadata: SyncedStrategyMetadata | null;
  syncTimestamp: string | null;
  setSyncedStrategy: (
    vector: number[],
    source: StrategySource,
    metadata?: SyncedStrategyMetadata
  ) => void;
  updateVectorManualOverride: (vector: number[]) => void;
}

const StrategyContext = createContext<StrategyContextValue | null>(null);

export function StrategyProvider({ children }: { children: React.ReactNode }) {
  const [evaluatorVector, setEvaluatorVector] = useState<number[] | null>(null);
  const [vectorSource, setVectorSource] = useState<StrategySource | null>(null);
  const [sourceMetadata, setSourceMetadata] = useState<SyncedStrategyMetadata | null>(null);
  const [syncTimestamp, setSyncTimestamp] = useState<string | null>(null);

  const setSyncedStrategy = useCallback(
    (vector: number[], source: StrategySource, metadata?: SyncedStrategyMetadata) => {
      setEvaluatorVector(vector.map((v) => Math.max(0, Math.min(1, Number(v)))));
      setVectorSource(source);
      setSourceMetadata(metadata || null);
      setSyncTimestamp(new Date().toLocaleTimeString());
    },
    []
  );

  const updateVectorManualOverride = useCallback((vector: number[]) => {
    setEvaluatorVector(vector.map((v) => Math.max(0, Math.min(1, Number(v)))));
    setSyncTimestamp(new Date().toLocaleTimeString());
  }, []);

  return (
    <StrategyContext.Provider
      value={{
        evaluatorVector,
        vectorSource,
        sourceMetadata,
        syncTimestamp,
        setSyncedStrategy,
        updateVectorManualOverride,
      }}
    >
      {children}
    </StrategyContext.Provider>
  );
}

export function useStrategyContext() {
  const ctx = useContext(StrategyContext);
  if (!ctx) {
    throw new Error("useStrategyContext must be used inside StrategyProvider");
  }
  return ctx;
}
