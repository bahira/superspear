// Hybrid bridge to the multi-threaded Rust `spear-rs evolve` binary.
// Zero extra dependencies; gracefully falls back to TS when the binary is absent.

import { execFileSync } from "node:child_process";
import { existsSync } from "node:fs";
import { join } from "node:path";
import { parseNode, type NodeOp, type SerializedNode, type SpearNode } from "./engine.js";

export interface RustEvolveRequest {
  variables: string[];
  ops: NodeOp[];
  maxDepth?: number;
  populationSize?: number;
  generations?: number;
  constRange?: [number, number];
  transcendentalCost?: number;
  seed?: number;
  /** Column-major inputs: x[varIndex] has length `y.length`. */
  x: number[][];
  y: number[];
  threads?: number;
}

export interface RustEvolveResult {
  best: SpearNode;
  front: SpearNode[];
  bestFitness: number;
  bestMse: number;
  bestR2: number;
  bestCost: number;
  generationsUsed: number;
  durationMs: number;
  threads: number;
  binaryPath: string;
}

/** Locate compiled `spear-rs` release binary, or return null if unavailable. */
export function findSpearRsBinary(): string | null {
  const here = import.meta.dirname ?? ".";
  const exe = process.platform === "win32" ? "spear.exe" : "spear";
  const candidates = [
    process.env.SPEAR_RS_BIN,
    join(process.cwd(), "spear-rs", "target", "release", exe),
    join(here, "..", "..", "..", "spear-rs", "target", "release", exe),
    join(here, "..", "..", "spear-rs", "target", "release", exe),
    join(here, "..", "spear-rs", "target", "release", exe),
  ].filter((p): p is string => typeof p === "string" && p.length > 0);
  return candidates.find((p) => existsSync(p)) ?? null;
}

/** Run multi-threaded `spear evolve` via JSON stdio. */
export function evolveWithRust(req: RustEvolveRequest, binPath?: string): RustEvolveResult {
  const bin = binPath ?? findSpearRsBinary();
  if (!bin) {
    throw new Error("spear-rs release binary not found (build with: cargo build --release in spear-rs/)");
  }
  const stdout = execFileSync(bin, ["evolve"], {
    input: JSON.stringify(req),
    encoding: "utf8",
    maxBuffer: 32 * 1024 * 1024,
    timeout: 60_000,
    stdio: ["pipe", "pipe", "pipe"],
  });
  const parsed = JSON.parse(stdout) as {
    best: SerializedNode;
    front: SerializedNode[];
    bestFitness: number;
    bestMse: number;
    bestR2: number;
    bestCost: number;
    generationsUsed: number;
    durationMs: number;
    threads: number;
  };
  return {
    best: parseNode(parsed.best),
    front: (parsed.front ?? []).map(parseNode),
    bestFitness: parsed.bestFitness,
    bestMse: parsed.bestMse,
    bestR2: parsed.bestR2,
    bestCost: parsed.bestCost,
    generationsUsed: parsed.generationsUsed,
    durationMs: parsed.durationMs,
    threads: parsed.threads,
    binaryPath: bin,
  };
}

/** Execute `evolve` on Rust when selected/available, else run the TS fallback. */
export function evolveHybrid<T>(
  req: RustEvolveRequest,
  backend: "auto" | "ts" | "rust",
  onRust: (res: RustEvolveResult) => T,
  onTs: () => T,
): { backendUsed: "rust" | "ts"; result: T } {
  if (backend === "ts") {
    return { backendUsed: "ts", result: onTs() };
  }
  const bin = findSpearRsBinary();
  if (!bin) {
    if (backend === "rust") {
      throw new Error("backend='rust' requested, but spear-rs binary was not found");
    }
    return { backendUsed: "ts", result: onTs() };
  }
  try {
    const r = evolveWithRust(req, bin);
    return { backendUsed: "rust", result: onRust(r) };
  } catch (e) {
    if (backend === "rust") throw e;
    return { backendUsed: "ts", result: onTs() };
  }
}
