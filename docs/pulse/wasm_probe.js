/**
 * Live WASM32 runtime verification & Spear micro-kernel lab for Pulse v2.
 * Pure ES module, zero external dependencies, zero build step.
 * Every byte count, import/export count, ABI value, and timing metric is
 * genuinely measured at runtime.
 */

export const EXPECTED_XPV4_ABI = 0x00040101;

export const DEPLOYED_WASM_MODULES = [
  {
    id: "xpv4_olap",
    file: "xpv4_olap.wasm",
    url: "https://bahira.github.io/wasm/xpv4_olap.wasm",
    repo: "xeno-db",
    role: "XPv4 OLAP exact top-k & CRC tiles",
    checkAbi: true,
  },
  {
    id: "xl_kernels",
    file: "xl_kernels.wasm",
    url: "https://bahira.github.io/wasm/xl_kernels.wasm",
    repo: "xeno-lang",
    role: "XL ternlog sweep & HTML shield scan",
    checkAbi: false,
  },
  {
    id: "vaektor",
    file: "vaektor.wasm",
    url: "https://bahira.github.io/wasm/vaektor.wasm",
    repo: "Vaektor",
    role: "SE(3) Lie group exp/log/Jacobian Float64",
    checkAbi: false,
  },
  {
    id: "omega_proof",
    file: "omega_proof.wasm",
    url: "https://bahira.github.io/wasm/omega_proof.wasm",
    repo: "omega-inference",
    role: "Certified CDF integer proof kernel",
    checkAbi: false,
  },
  {
    id: "xib4_xl_simd128",
    file: "xib4_xl_simd128.wasm",
    url: "https://bahira.github.io/wasm/xib4_xl_simd128.wasm",
    repo: "xeno-arch",
    role: "XIB4 XL SIMD128 GELU/GEMV/dual-envelope",
    checkAbi: false,
  },
];

const DOMAIN_HINTS = {
  sigmoid: [-6, 6],
  tanh_sat: [-4, 4],
  gaussian_cdf: [-4, 4],
  damped_oscillation: [0, 6],
  fog_exp2: [0, 4],
  hill: [0, 4],
  uncharted2_tonemap: [0, 4],
  smootherstep: [0, 1],
  back_ease_out: [0, 1],
  fresnel_schlick: [0, 1],
};

function nowMs() {
  return typeof performance !== "undefined" && typeof performance.now === "function"
    ? performance.now()
    : Date.now();
}

/**
 * Abramowitz & Stegun (7.1.26) erf(x) approximation so gaussian_cdf runs cleanly.
 */
function erf(x) {
  if (x === 0) return 0;
  const sign = x < 0 ? -1 : 1;
  const ax = Math.abs(x);
  const p = 0.3275911;
  const a1 = 0.254829592;
  const a2 = -0.284496736;
  const a3 = 1.421413741;
  const a4 = -1.453152027;
  const a5 = 1.061405429;
  const t = 1 / (1 + p * ax);
  const poly = ((((a5 * t + a4) * t + a3) * t + a2) * t + a1) * t;
  return sign * (1 - poly * Math.exp(-ax * ax));
}

const SPEAR_IMPORT_OBJECT = {
  env: {
    cos: Math.cos,
    exp: Math.exp,
    erf,
  },
};

function decodeBase64(b64) {
  const binary = atob(b64);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) {
    bytes[i] = binary.charCodeAt(i);
  }
  return bytes;
}

function getDomainHint(id) {
  const hint = DOMAIN_HINTS[id];
  return hint ? [hint[0], hint[1]] : [0, 1];
}

// Cache instantiated Spear WASM modules keyed by kernel id.
const spearCache = new Map();

function loadSpearEntry(id) {
  if (typeof window === "undefined" || !window.SPEAR_WASM) return null;
  const rawEntry = window.SPEAR_WASM[id];
  if (!rawEntry || typeof rawEntry.b64 !== "string") return null;

  const cached = spearCache.get(id);
  if (cached && cached.b64 === rawEntry.b64) {
    return cached;
  }

  let entry;
  try {
    const rawBytes = decodeBase64(rawEntry.b64);
    const mod = new WebAssembly.Module(rawBytes);
    const rawImports = WebAssembly.Module.imports(mod);
    const imports = rawImports.map((imp) => `${imp.module}.${imp.name}`);
    const hasEnvImports = rawImports.some((imp) => imp.module === "env");
    const instance = new WebAssembly.Instance(
      mod,
      hasEnvImports ? SPEAR_IMPORT_OBJECT : {}
    );
    const fn = typeof instance.exports.spear === "function" ? instance.exports.spear : null;
    const arity = fn ? fn.length : 0;

    entry = {
      id,
      b64: rawEntry.b64,
      bytes: rawBytes.byteLength,
      imports,
      hasEnvImports,
      arity,
      instance,
      fn,
      error: null,
    };
  } catch (err) {
    entry = {
      id,
      b64: rawEntry.b64,
      bytes: 0,
      imports: [],
      hasEnvImports: false,
      arity: 0,
      instance: null,
      fn: null,
      error: err instanceof Error ? err.message : String(err),
    };
  }

  spearCache.set(id, entry);
  return entry;
}

/**
 * Fetches, compiles, inspects imports/exports, instantiates (only if zero-import),
 * and optionally verifies the XPv4 ABI for each deployed WASM32 module.
 */
export async function verifyDeployedWasm(modules = DEPLOYED_WASM_MODULES, onProgress = null) {
  const list = Array.isArray(modules) ? modules : DEPLOYED_WASM_MODULES;
  const total = list.length;

  const tasks = list.map(async (m, idx) => {
    const t0 = nowMs();
    const checkedAt = new Date().toISOString();
    let result;

    try {
      const res = await fetch(m.url, { cache: "no-store" });
      const fetchMs = Math.round((nowMs() - t0) * 100) / 100;
      if (!res.ok) {
        throw new Error(`HTTP ${res.status}`);
      }

      const buf = await res.arrayBuffer();
      const bytes = buf.byteLength;
      const mod = new WebAssembly.Module(buf);

      const rawImports = WebAssembly.Module.imports(mod);
      const importCount = rawImports.length;
      const imports = rawImports.map((imp) => `${imp.module}.${imp.name}`);

      const rawExports = WebAssembly.Module.exports(mod);
      const exportNames = rawExports.map((exp) => exp.name);
      const exportCount = rawExports.length;

      const zeroImportPass = importCount === 0;
      let abiHex = null;
      let abiOk = m.checkAbi ? false : null;

      if (zeroImportPass) {
        const inst = new WebAssembly.Instance(mod, {});
        if (m.checkAbi && typeof inst.exports.wasm_xpv4_abi === "function") {
          const abi = inst.exports.wasm_xpv4_abi() >>> 0;
          abiHex = "0x" + abi.toString(16).padStart(8, "0");
          abiOk = abi === EXPECTED_XPV4_ABI;
        }
      }

      const ok = zeroImportPass && (!m.checkAbi || abiOk === true);

      result = {
        ...m,
        ok,
        zeroImportPass,
        bytes,
        importCount,
        imports,
        exportCount,
        exportNames,
        abiHex,
        abiOk,
        fetchMs,
        error: null,
        checkedAt,
      };
    } catch (err) {
      const fetchMs = Math.round((nowMs() - t0) * 100) / 100;
      result = {
        ...m,
        ok: false,
        zeroImportPass: false,
        bytes: null,
        importCount: null,
        imports: [],
        exportCount: null,
        exportNames: [],
        abiHex: null,
        abiOk: m.checkAbi ? false : null,
        fetchMs,
        error: err instanceof Error ? err.message : String(err),
        checkedAt,
      };
    }

    if (typeof onProgress === "function") {
      try {
        onProgress(result, idx, total);
      } catch {
        // Ignore progress callback failures so verification continues cleanly.
      }
    }

    return result;
  });

  return Promise.all(tasks);
}

/**
 * Safely returns the loaded Spear kernel metadata array from window.SPEAR_KERNELS.
 */
export function getSpearKernels() {
  return typeof window !== "undefined" && Array.isArray(window.SPEAR_KERNELS)
    ? window.SPEAR_KERNELS
    : [];
}

/**
 * Lists metadata for all compiled Spear WASM micro-kernels in window.SPEAR_WASM,
 * cross-referenced against window.SPEAR_KERNELS by id === k.i.
 */
export function getSpearWasmList() {
  if (typeof window === "undefined" || !window.SPEAR_WASM) return [];
  const kernels = getSpearKernels();
  const metaById = new Map();
  for (const k of kernels) {
    if (k && typeof k.i === "string") {
      metaById.set(k.i, k);
    }
  }

  const out = [];
  for (const id of Object.keys(window.SPEAR_WASM)) {
    const entry = loadSpearEntry(id);
    if (!entry) continue;
    out.push({
      id: entry.id,
      bytes: entry.bytes,
      imports: entry.imports.slice(),
      hasEnvImports: entry.hasEnvImports,
      arity: entry.arity,
      domain: getDomainHint(entry.id),
      meta: metaById.get(entry.id) || null,
    });
  }
  return out;
}

/**
 * Evaluates a cached Spear WASM kernel's `spear(x)` export at x.
 */
export function evalSpearWasm(name, x) {
  const entry = loadSpearEntry(name);
  if (!entry || !entry.fn) return NaN;
  try {
    return Number(entry.fn(Number(x)));
  } catch {
    return NaN;
  }
}

/**
 * Runs a warmup + timed loop over varied inputs across the kernel's domain hint
 * to prevent constant-folding, returning real runtime throughput metrics.
 */
export function benchSpearWasm(name, iterations = 100000) {
  const entry = loadSpearEntry(name);
  if (!entry || !entry.fn) {
    return {
      id: name,
      iterations: 0,
      elapsedMs: 0,
      nsPerCall: null,
      mEvalsPerSec: null,
      bytes: entry ? entry.bytes : 0,
      imports: entry ? entry.imports.slice() : [],
      sampleY: NaN,
      error: entry?.error || "Kernel not found",
    };
  }

  const count = Math.max(1, Math.floor(Number(iterations) || 100000));
  const [minX, maxX] = getDomainHint(name);
  const tableSize = 1024;
  const inputs = new Float64Array(tableSize);
  const span = maxX - minX;
  for (let i = 0; i < tableSize; i++) {
    inputs[i] = minX + (span * i) / (tableSize - 1);
  }

  const fn = entry.fn;
  const warmup = Math.min(10000, Math.max(1000, Math.floor(count / 10)));
  let sink = 0;
  for (let i = 0; i < warmup; i++) {
    sink += fn(inputs[i & (tableSize - 1)]);
  }

  const t0 = nowMs();
  for (let i = 0; i < count; i++) {
    sink += fn(inputs[i & (tableSize - 1)]);
  }
  const elapsedMs = nowMs() - t0;

  const midX = (minX + maxX) * 0.5;
  const midY = fn(midX);
  // Keep sink live after the timed loop so optimizing JITs cannot elide calls.
  const sampleY = Number.isFinite(midY) ? midY : Number.isFinite(sink) ? sink / count : null;

  const nsPerCall = elapsedMs > 0 ? (elapsedMs * 1e6) / count : 0;
  const mEvalsPerSec = elapsedMs > 0 ? count / (elapsedMs * 1e3) : 0;

  return {
    id: name,
    iterations: count,
    elapsedMs,
    nsPerCall,
    mEvalsPerSec,
    bytes: entry.bytes,
    imports: entry.imports.slice(),
    sampleY,
  };
}

/**
 * Samples `{ x, y }` points from live WASM execution across `[minX, maxX]`.
 * Non-finite outputs are normalized to `null`.
 */
export function sampleSpearCurve(name, minX = 0, maxX = 1, steps = 120) {
  const entry = loadSpearEntry(name);
  if (!entry || !entry.fn) return [];

  const n = Math.max(1, Math.floor(Number(steps) || 120));
  const lo = Number(minX);
  const hi = Number(maxX);
  const span = hi - lo;
  const fn = entry.fn;

  const points = new Array(n + 1);
  for (let i = 0; i <= n; i++) {
    const x = lo + (span * i) / n;
    let y;
    try {
      const raw = Number(fn(x));
      y = Number.isFinite(raw) ? raw : null;
    } catch {
      y = null;
    }
    points[i] = { x, y };
  }
  return points;
}
