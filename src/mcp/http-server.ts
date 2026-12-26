// Self-hostable HTTP JSON-RPC 2.0 MCP server for SPEAR (Offer #5).
// Built strictly on Node.js 22 `node:http` — zero new npm dependencies.
//
// Security:
//   - Bearer API keys with per-key quota via `SPEAR_API_KEYS="key1:100,key2:500"`
//   - Open unauthenticated mode ONLY when `SPEAR_ALLOW_UNAUTH=1`
//   - Strict 256 KiB request body limit
//   - Exposes AST-sandboxed tools only (never runs arbitrary user C code)
//
// Usage:
//   SPEAR_API_KEYS="demo:100" PORT=8787 npx tsx src/mcp/http-server.ts

import { createServer, type IncomingMessage, type Server, type ServerResponse } from "node:http";
import { pathToFileURL } from "node:url";
import {
  evaluateScalar,
  nodeToString,
  parseFormula,
  parseNode,
  toMisraC,
  toPython,
} from "../lib/spear/engine.js";
import { loadLedger } from "../lib/spear/ledger.js";
import { discoverBf16, discoverCertifiedBound, discoverLearnedIndex } from "../lib/spear/certified-discovery.js";
import { analyzeSafeRails, toFastC99Stream, toCudaKernel, toBf16x2CudaKernel, toFusedCudaKernel, toPackedDequantCuda, toTritonKernel, toWgslKernel } from "../lib/spear/fast-codegen.js";
import { findSpearRsBinary } from "../lib/spear/rust-bridge.js";
import { toWasmSimd128Bytes } from "../lib/spear/wasm-simd.js";
import { autotuneKernel } from "../lib/spear/usecases.js";

const MAX_BODY_BYTES = 256 * 1024;
const SERVER_VERSION = "1.12.0";

export interface HttpMcpOptions {
  apiKeys?: Record<string, number>;
  allowUnauth?: boolean;
  maxBodyBytes?: number;
}

interface JsonRpcReq {
  jsonrpc?: string;
  id?: string | number | null;
  method?: string;
  params?: Record<string, unknown>;
}

const HTTP_TOOLS = [
  { name: "discover", description: "Evolve a fast algebraic kernel (Rust 4T auto + C99 rerank + WASM SIMD128)" },
  { name: "emit_fast", description: "Emit rail-elided C99 SIMD, 0-import WASM32 SIMD128, CUDA, Triton, WGSL (gpu_runtime: unverified)" },
  { name: "discover_bf16", description: "Exhaustive BF16 kernel discovery + strict C99 RNE kernel" },
  { name: "discover_index", description: "Learned CDF index with exact error window" },
  { name: "discover_bound", description: "Interval-arithmetic certified upper/lower envelope" },
  { name: "list_kernels", description: "List audited hall-of-fame kernels" },
  { name: "get_kernel", description: "Get formula, MISRA-C, and Python export for one kernel" },
  { name: "evaluate_kernel", description: "Evaluate a ledger kernel at numeric inputs" },
];

export function parseApiKeysEnv(raw: string | undefined): Record<string, number> {
  const map: Record<string, number> = {};
  if (!raw) return map;
  for (const part of raw.split(",")) {
    const trimmed = part.trim();
    if (!trimmed) continue;
    const [k, qRaw] = trimmed.split(":");
    if (!k) continue;
    const quota = qRaw ? Math.max(1, Math.floor(Number(qRaw))) : 100;
    map[k.trim()] = Number.isFinite(quota) ? quota : 100;
  }
  return map;
}

function sendJson(res: ServerResponse, status: number, payload: unknown): void {
  const body = JSON.stringify(payload);
  res.writeHead(status, {
    "content-type": "application/json; charset=utf-8",
    "content-length": Buffer.byteLength(body),
  });
  res.end(body);
}

function readBody(req: IncomingMessage, maxBytes: number): Promise<string> {
  return new Promise((resolve, reject) => {
    let total = 0;
    const chunks: Buffer[] = [];
    req.on("data", (chunk: Buffer) => {
      total += chunk.length;
      if (total > maxBytes) {
        reject(new Error("BODY_TOO_LARGE"));
        req.destroy();
        return;
      }
      chunks.push(chunk);
    });
    req.on("end", () => resolve(Buffer.concat(chunks).toString("utf8")));
    req.on("error", reject);
  });
}

function dispatchTool(name: string, args: Record<string, unknown>): unknown {
  if (name === "list_kernels") {
    const led = loadLedger() as Record<string, Record<string, unknown>>;
    return Object.entries(led).map(([id, e]) => ({
      id,
      title: e.title,
      level: e.level,
      metric: e.metric,
      has_fast_slot: !!e.fast,
    }));
  }
  if (name === "get_kernel") {
    const id = String(args.id ?? "");
    const led = loadLedger() as Record<string, Record<string, unknown>>;
    const e = led[id];
    if (!e) throw new Error(`Kernel '${id}' not found`);
    const tree = e.tree ? parseNode(e.tree as never) : null;
    return {
      id,
      title: e.title,
      formula: e.formula,
      metric: e.metric,
      level: e.level,
      misra_c: tree ? toMisraC(tree, `spear_${id}`) : null,
      python: tree ? toPython(tree, `spear_${id}`) : null,
    };
  }
  if (name === "evaluate_kernel") {
    const id = String(args.id ?? "");
    const slot = args.slot === "fast" ? "fast" : "precise";
    const inputs = (args.inputs ?? {}) as Record<string, number>;
    const led = loadLedger() as Record<string, Record<string, unknown>>;
    const e = led[id];
    if (!e) throw new Error(`Kernel '${id}' not found`);
    const fastRec = e.fast as { tree?: unknown; formula?: string } | undefined;
    const rawTree = slot === "fast" && fastRec?.tree ? fastRec.tree : e.tree;
    if (!rawTree) throw new Error(`Kernel '${id}' missing AST`);
    const tree = parseNode(rawTree as never);
    return { id, slot, inputs, value: evaluateScalar(tree, inputs) };
  }
  if (name === "discover") {
    const formula = String(args.formula ?? "x / (1 + exp(-x))");
    const lo = Number(args.lo ?? -6);
    const hi = Number(args.hi ?? 6);
    const res = autotuneKernel(formula, {
      domain: [lo, hi],
      generations: Math.min(100, Math.max(10, Number(args.generations ?? 50))),
      populationSize: Math.min(160, Math.max(30, Number(args.populationSize ?? 100))),
      seed: Number(args.seed ?? 42),
      backend: (args.backend === "ts" || args.backend === "rust") ? args.backend : "auto",
      verifySpeed: args.verifySpeed === true,
      fnName: "spear_http_kernel",
    });
    return {
      backendUsed: res.backendUsed,
      formula: res.formula,
      r2: res.r2,
      mse: res.mse,
      railsElided: `${res.rails.elidedCount}/${res.rails.totalGuardedOps}`,
      c99: res.c99Code,
      xl: res.xlSnippet,
      wasmSimdBytes: res.wasmSimdBytes ? res.wasmSimdBytes.length : 0,
      wallClock: res.wallClock,
    };
  }
  if (name === "emit_fast") {
    const formula = String(args.formula ?? "x * (0.5 + 0.5 * (x / sqrt(4 + x^2)))");
    const lo = Number(args.lo ?? -6);
    const hi = Number(args.hi ?? 6);
    const node = parseFormula(formula);
    const dom = { x: [lo, hi] as [number, number] };
    const rails = analyzeSafeRails([node], dom);
    const c99 = toFastC99Stream(node, { fnName: "spear_fast", domains: dom, rails });
    let wasmBase64: string | null = null;
    try {
      wasmBase64 = Buffer.from(toWasmSimd128Bytes(node, { domains: dom, varOrder: ["x"] })).toString("base64");
    } catch {
      wasmBase64 = null;
    }
    return {
      formula: nodeToString(node),
      railsElided: `${rails.elidedCount}/${rails.totalGuardedOps}`,
      c99: c99.code,
      wasm_imports: 0,
      wasmSimdBase64: wasmBase64,
      cuda: toCudaKernel(node, { fnName: "spear_cuda", domains: dom, rails }).code,
      cuda_gb10: toCudaKernel(node, { fnName: "spear_cuda_gb10", domains: dom, rails, vec4: true, blockSize: 256, targetArch: "sm_121" }).code,
      cuda_bf16: toBf16x2CudaKernel(node, { fnName: "spear_cuda_bf16", domains: dom, rails, blockSize: 256, targetArch: "sm_121" }).code,
      cuda_fused: toFusedCudaKernel(
        Array.isArray(args.formulas) && args.formulas.length > 0
          ? args.formulas.map((f, idx) => ({ name: `out${idx}`, node: parseFormula(String(f)) }))
          : [{ name: "out0", node }],
        { fnName: "spear_cuda_fused", domains: dom, blockSize: 256, targetArch: "sm_121", fastMath: true },
      ).code,
      cuda_dequant4: toPackedDequantCuda(node, { fnName: "spear_cuda_dequant4", varName: "u", blockSize: 256, fastMath: true }).code,
      triton: toTritonKernel(node, { fnName: "spear_triton", domains: dom, rails }).code,
      triton_gb10: toTritonKernel(node, { fnName: "spear_triton_gb10", domains: dom, rails, cse: true, autotune: true, dtype: "bf16" }).code,
      wgsl: toWgslKernel(node, { fnName: "spear_wgsl", domains: dom, rails }).code,
      gpu_runtime: "unverified",
    };
  }
  if (name === "discover_bf16") {
    const formula = String(args.formula ?? "x / (1 + exp(-x))");
    const res = discoverBf16(formula, {
      lo: Number(args.lo ?? -6),
      hi: Number(args.hi ?? 6),
      generations: Math.min(80, Number(args.generations ?? 40)),
      populationSize: Math.min(140, Number(args.populationSize ?? 80)),
      seed: Number(args.seed ?? 17),
    });
    return { formula: res.formula, maxUlp: res.maxUlp, meanUlp: res.meanUlp, domainSize: res.domainSize, cCode: res.cCode };
  }
  if (name === "discover_index") {
    const keys = Array.isArray(args.keys) ? args.keys.map(Number) : Array.from({ length: 256 }, (_, i) => (i / 255) ** 2 * 100);
    const res = discoverLearnedIndex(keys, { generations: 50, populationSize: 80, seed: Number(args.seed ?? 23) });
    return { formula: res.formula, maxError: res.maxError, windowSize: res.windowSize, cCode: res.cCode };
  }
  if (name === "discover_bound") {
    const formula = String(args.formula ?? "exp(-(x^2))");
    const res = discoverCertifiedBound(formula, {
      direction: args.direction === "lower" ? "lower" : "upper",
      lo: Number(args.lo ?? -3),
      hi: Number(args.hi ?? 3),
      generations: 50,
      populationSize: 80,
      seed: Number(args.seed ?? 31),
    });
    return { formula: res.formula, certified: res.certified, minMargin: res.minMargin, pruningRate: res.pruningRate };
  }
  throw new Error(`Unknown tool: ${name}`);
}

export function createSpearHttpServer(opts: HttpMcpOptions = {}): Server {
  const apiKeys = opts.apiKeys ?? parseApiKeysEnv(process.env.SPEAR_API_KEYS);
  const allowUnauth = opts.allowUnauth ?? process.env.SPEAR_ALLOW_UNAUTH === "1";
  const maxBodyBytes = opts.maxBodyBytes ?? MAX_BODY_BYTES;
  const usage = new Map<string, number>();

  const authenticate = (req: IncomingMessage): { ok: true; key: string; quota: number } | { ok: false; status: number; error: string } => {
    const auth = req.headers.authorization ?? "";
    const token = auth.startsWith("Bearer ") ? auth.slice(7).trim() : "";
    if (!token) {
      if (allowUnauth) return { ok: true, key: "__unauth__", quota: 1_000_000 };
      return { ok: false, status: 401, error: "Missing Bearer API key" };
    }
    const quota = apiKeys[token];
    if (quota === undefined) {
      return { ok: false, status: 401, error: "Invalid API key" };
    }
    return { ok: true, key: token, quota };
  };

  return createServer(async (req, res) => {
    const url = (req.url ?? "/").split("?")[0];

    if (req.method === "GET" && url === "/health") {
      sendJson(res, 200, {
        status: "ok",
        version: SERVER_VERSION,
        rustAvailable: findSpearRsBinary() !== null,
        tools: HTTP_TOOLS.map((t) => t.name),
      });
      return;
    }

    if (req.method === "GET" && url === "/usage") {
      const auth = authenticate(req);
      if (!auth.ok) {
        sendJson(res, auth.status, { error: auth.error });
        return;
      }
      const used = usage.get(auth.key) ?? 0;
      sendJson(res, 200, { used, quota: auth.quota, remaining: Math.max(0, auth.quota - used) });
      return;
    }

    if (req.method === "POST" && url === "/mcp") {
      const auth = authenticate(req);
      if (!auth.ok) {
        sendJson(res, auth.status, { error: auth.error });
        return;
      }
      let raw = "";
      try {
        raw = await readBody(req, maxBodyBytes);
      } catch (e) {
        const msg = e instanceof Error && e.message === "BODY_TOO_LARGE" ? "Payload too large (max 256 KiB)" : "Invalid request body";
        sendJson(res, 413, { error: msg });
        return;
      }
      let body: JsonRpcReq;
      try {
        body = JSON.parse(raw) as JsonRpcReq;
      } catch {
        sendJson(res, 400, { jsonrpc: "2.0", id: null, error: { code: -32700, message: "Parse error" } });
        return;
      }
      const id = body.id ?? null;
      if (body.method === "initialize") {
        sendJson(res, 200, {
          jsonrpc: "2.0",
          id,
          result: {
            protocolVersion: "2024-11-05",
            serverInfo: { name: "spear-kernels-http", version: SERVER_VERSION },
            capabilities: { tools: {} },
          },
        });
        return;
      }
      if (body.method === "tools/list") {
        sendJson(res, 200, { jsonrpc: "2.0", id, result: { tools: HTTP_TOOLS } });
        return;
      }
      if (body.method === "tools/call") {
        const used = usage.get(auth.key) ?? 0;
        if (used >= auth.quota) {
          sendJson(res, 429, { jsonrpc: "2.0", id, error: { code: -32000, message: "API quota exceeded" } });
          return;
        }
        usage.set(auth.key, used + 1);
        const params = body.params ?? {};
        const name = String(params.name ?? "");
        const args = (params.arguments ?? {}) as Record<string, unknown>;
        try {
          const out = dispatchTool(name, args);
          sendJson(res, 200, {
            jsonrpc: "2.0",
            id,
            result: { content: [{ type: "text", text: JSON.stringify(out, null, 2) }] },
          });
        } catch (e) {
          sendJson(res, 200, {
            jsonrpc: "2.0",
            id,
            result: {
              isError: true,
              content: [{ type: "text", text: e instanceof Error ? e.message : String(e) }],
            },
          });
        }
        return;
      }
      sendJson(res, 200, { jsonrpc: "2.0", id, error: { code: -32601, message: `Method not found: ${String(body.method)}` } });
      return;
    }

    sendJson(res, 404, { error: "Not found" });
  });
}

const isCli = process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href;
if (isCli) {
  const port = Number(process.env.PORT ?? 8787);
  const host = process.env.HOST ?? "0.0.0.0";
  const srv = createSpearHttpServer();
  srv.listen(port, host, () => {
    console.log(`spear-kernels-http v${SERVER_VERSION} listening on http://${host}:${port} (rust=${findSpearRsBinary() !== null})`);
  });
}
