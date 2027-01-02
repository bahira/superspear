// Ecosystem observatory registry, live JSON feed fetcher, HTTP availability probe,
// and claims summary utilities. Zero dependencies, pure ES module.

const CACHE_PREFIX = "pulse_v2_cache:eco_";

export const OBSERVATORY_SITES = [
  {
    id: "bahira.github.io",
    name: "bahira.github.io",
    url: "https://bahira.github.io/",
    repo: "bahira/bahira.github.io",
    group: "Hub",
    desc: "Ecosystem portal and project directory",
  },
  {
    id: "xeno",
    name: "xeno",
    url: "https://bahira.github.io/xeno/",
    repo: "bahira/xeno",
    group: "Core",
    desc: "Bit-exact BF16, FITQ 2.0, GB10 ULTRA-SPEED v2 (1412.9 GB/s, E2E 400.15 tok/s), CSA2 368 B/tok, S1-S4 Q2-H8, DICE/Bole, AnchorKV, FragPack & async L4",
  },
  {
    id: "xeno-lang",
    name: "xeno-lang",
    url: "https://bahira.github.io/xeno-lang/",
    repo: "bahira/xeno-lang",
    group: "Core",
    desc: "XL v2.6.1 C99 / AVX-512 VNNI / 0-import WASM32 SIMD128 / CUDA / WGSL, 11-tool MCP, SE(3) WASM, 97 Lean 4 thms, dice_bole & anchorkv_dp",
  },
  {
    id: "xeno-osfs",
    name: "xeno-osfs",
    url: "https://bahira.github.io/xeno-osfs/",
    repo: "bahira/xeno-osfs",
    group: "Runtime",
    desc: "XVM v3/v4/v6 + XVM-CERT: GB10 zero_copy=0 (Q2-H8 580.2 / XBT1 555.1 eff-GB/s) & 30/30 lazy VFS",
  },
  {
    id: "SpearVM",
    name: "SpearVM",
    url: "https://bahira.github.io/SpearVM/",
    repo: "bahira/SpearVM",
    group: "Runtime",
    desc: "SPUR-64 SIMD, W^X JIT, DFlash2 tree & lossless 2-stage LFlash",
  },
  {
    id: "xeno-browser",
    name: "xeno-browser",
    url: "https://bahira.github.io/xeno-browser/",
    repo: "bahira/xeno-browser",
    group: "Runtime",
    desc: "Browser WASM runtime and sandboxed tooling (v6.7+)",
  },
  {
    id: "kernel-forge",
    name: "kernel-forge",
    url: "https://bahira.github.io/kernel-forge/",
    repo: "bahira/kernel-forge",
    group: "Core",
    desc: "Certified minimax kernels & Lean 4 v4.16.0 -> CUDA C++17 synthesizer",
  },
  {
    id: "xeno-kernel",
    name: "xeno-kernel",
    url: "https://bahira.github.io/xeno-kernel/",
    repo: "bahira/xeno-kernel",
    group: "Core",
    desc: "XENO-BARE-BRAIN Ring-0 UEFI (Ising B&B + OMEGA-BOLTZMANN, QEMU/OVMF)",
  },
  {
    id: "Vaektor",
    name: "Vaektor",
    url: "https://bahira.github.io/Vaektor/",
    repo: "bahira/Vaektor",
    group: "Runtime",
    desc: "SE(3) Lie group & FP64 CUDA kernel (MIT)",
  },
  {
    id: "omega-inference",
    name: "omega-inference",
    url: "https://bahira.github.io/omega-inference/",
    repo: "bahira/omega-inference",
    group: "AI & ML",
    desc: "Exact integer decision certificates and adaptive gating",
  },
  {
    id: "xeno-jepa",
    name: "xeno-jepa",
    url: "https://bahira.github.io/xeno-jepa/",
    repo: "bahira/xeno-jepa",
    group: "AI & ML",
    desc: "World-model & 100K block-SO(3) MPPI CUDA kernel",
  },
  {
    id: "xeno-video",
    name: "xeno-video",
    url: "https://bahira.github.io/xeno-video/",
    repo: "bahira/xeno-video",
    group: "AI & ML",
    desc: "Lossless .xv, XVL1 SSE4.2 CRC32C (6783 MiB/s) & .xsv1 + XVM v5 xl-c99",
  },
  {
    id: "xeno-db",
    name: "xeno-db",
    url: "https://bahira.github.io/xeno-db/",
    repo: "bahira/xeno-db",
    group: "Runtime",
    desc: "S8 PLATO-DB (P8 adjoint, CRC32C) · GB10 mmap 3.65x raw / 16.2x decompress",
  },
  {
    id: "superspear",
    name: "superspear",
    url: "https://bahira.github.io/superspear/",
    repo: "bahira/superspear",
    group: "Core",
    desc: "143 symbolic SPEAR kernels, the bundled spear-mcp server & PULSE v2 live ecosystem observatory",
  },
  {
    id: "experiments",
    name: "experiments",
    url: "https://bahira.github.io/experiments/",
    repo: "bahira/experiments",
    group: "Research",
    desc: "Claims index, papers & P8 Plato 121B<->35B MoE (97.5% Top-1 / 100% Top-5)",
  },
  {
    id: "xeno-showcase",
    name: "xeno-showcase",
    url: "https://bahira.github.io/xeno-showcase/",
    repo: "bahira/xeno-showcase",
    group: "Tooling",
    desc: "Interactive demos and ecosystem gallery",
  },
  {
    id: "xeno-audit-cli",
    name: "xeno-audit-cli",
    url: "https://bahira.github.io/xeno-audit-cli/",
    repo: "bahira/xeno-audit-cli",
    group: "Tooling",
    desc: "Automated verification, receipt-grounding hard-veto & claim audit CLI",
  },
  {
    id: "xeno-arch",
    name: "xeno-arch",
    url: "https://bahira.github.io/xeno-arch/",
    repo: "bahira/xeno-arch",
    group: "AI & ML",
    desc: "XENO-BUCKET-IEEE, Engine v2.1 CUDA Graphs & GB10 sm_121 LFM2/Jeeves benches",
  },
  {
    id: "xeno-olap-wasm",
    name: "xeno-olap-wasm",
    url: "https://bahira.github.io/xeno-olap-wasm/",
    repo: "bahira/xeno-olap-wasm",
    group: "Runtime",
    desc: "Zero-import wasm32 OLAP over compressed FP32 tiles (16/64 GiB, 99.94% pruned)",
  },
  {
    id: "xpv4-quantum-d128",
    name: "xpv4-quantum-d128",
    url: "https://bahira.github.io/xpv4-quantum-d128/",
    repo: "bahira/xpv4-quantum-d128",
    group: "Research",
    desc: "Zero-mat Ising B&B, THERMO_CERTIFIED(eps) & CUDA HYBRID-C2C-QUANTUM-36",
  },
];

export const ECOSYSTEM_URLS = {
  status: "https://bahira.github.io/xeno/data/ecosystem_status.json",
  claims: "https://bahira.github.io/experiments/ecosystem/claims.json",
  manifest: "https://bahira.github.io/experiments/ecosystem/manifest.json",
  feed: "https://bahira.github.io/experiments/feed.json",
  papers: "https://bahira.github.io/experiments/papers.json",
  activity: "https://bahira.github.io/experiments/activity.json",
};

function hasStorage() {
  try {
    return typeof localStorage !== "undefined" && localStorage !== null;
  } catch {
    return false;
  }
}

function readEcoCache(key) {
  if (!hasStorage()) return null;
  try {
    const raw = localStorage.getItem(CACHE_PREFIX + key);
    if (!raw) return null;
    const parsed = JSON.parse(raw);
    return parsed && typeof parsed === "object" ? parsed : null;
  } catch {
    return null;
  }
}

function writeEcoCache(key, data, ts) {
  if (!hasStorage()) return;
  try {
    localStorage.setItem(CACHE_PREFIX + key, JSON.stringify({ data, ts }));
  } catch {
    // Ignore quota or disabled-storage errors.
  }
}

export async function fetchEcosystemData({ force = false } = {}) {
  const entries = Object.entries(ECOSYSTEM_URLS);
  const out = {
    status: null,
    claims: null,
    manifest: null,
    feed: null,
    papers: null,
    activity: null,
    errors: {},
    fetchedAt: null,
    fromCache: false,
  };

  let latestTs = 0;

  const settled = await Promise.allSettled(
    entries.map(async ([key, url]) => {
      const res = await fetch(url, {
        cache: force ? "no-cache" : "default",
      });
      if (!res.ok) {
        throw new Error(`HTTP ${res.status}`);
      }
      const data = await res.json();
      const ts = Date.now();
      writeEcoCache(key, data, ts);
      return { key, data, ts };
    })
  );

  for (let i = 0; i < entries.length; i++) {
    const key = entries[i][0];
    const outcome = settled[i];
    if (outcome.status === "fulfilled") {
      out[key] = outcome.value.data;
      if (outcome.value.ts > latestTs) latestTs = outcome.value.ts;
    } else {
      out.errors[key] = outcome.reason?.message || "Fetch failed";
      const cached = readEcoCache(key);
      if (cached && "data" in cached) {
        out[key] = cached.data;
        out.fromCache = true;
        if (Number.isFinite(cached.ts) && cached.ts > latestTs) {
          latestTs = cached.ts;
        }
      }
    }
  }

  out.fetchedAt = latestTs || Date.now();
  return out;
}

async function probeSingleSite(site) {
  const t0 = performance.now();
  const checkedAt = new Date().toISOString();

  try {
    let res = await fetch(site.url, { method: "HEAD", cache: "no-store" });
    if (res.status === 405 || res.status === 403) {
      res = await fetch(site.url, { method: "GET", cache: "no-store" });
    }
    const rttMs = Math.round(performance.now() - t0);
    const lastModified = res.headers.get("last-modified") || null;
    return {
      ...site,
      state: res.ok ? "ok" : "err",
      status: res.status,
      rttMs,
      lastModified,
      error: res.ok ? null : `HTTP ${res.status}`,
      checkedAt,
    };
  } catch (err) {
    // Retry with no-cors only after a network/CORS failure; label honestly as opaque.
    try {
      await fetch(site.url, { method: "HEAD", mode: "no-cors", cache: "no-store" });
      const rttMs = Math.round(performance.now() - t0);
      return {
        ...site,
        state: "opaque",
        status: null,
        rttMs,
        lastModified: null,
        error: err?.message || "CORS opaque response",
        checkedAt,
      };
    } catch (err2) {
      const rttMs = Math.round(performance.now() - t0);
      return {
        ...site,
        state: "err",
        status: null,
        rttMs,
        lastModified: null,
        error: err2?.message || err?.message || "Network error",
        checkedAt,
      };
    }
  }
}

export async function probeObservatoryPages(sites = OBSERVATORY_SITES, onProgress = null) {
  const list = Array.isArray(sites) ? sites : [];
  const total = list.length;
  const results = new Array(total);
  if (total === 0) return results;

  const concurrency = Math.min(6, total);
  let cursor = 0;

  async function worker() {
    while (cursor < total) {
      const idx = cursor++;
      const res = await probeSingleSite(list[idx]);
      results[idx] = res;
      if (typeof onProgress === "function") {
        onProgress(res, idx, total);
      }
    }
  }

  await Promise.all(Array.from({ length: concurrency }, () => worker()));
  return results;
}

export function getCoreRepoMeta(statusData) {
  return Array.isArray(statusData?.core_repos) ? statusData.core_repos : [];
}

export function summarizeClaims(claims) {
  const verdicts = {
    TRUE: 0,
    MEASURED: 0,
    FALSE: 0,
    UNVERIFIABLE: 0,
  };
  const byRepo = {};

  if (!Array.isArray(claims) || claims.length === 0) {
    return { total: 0, verdicts, byRepo, verifiedRatio: 0 };
  }

  for (const item of claims) {
    if (!item || typeof item !== "object") continue;
    const vKey =
      typeof item.verdict === "string" && item.verdict.trim()
        ? item.verdict.trim().toUpperCase()
        : "UNKNOWN";
    verdicts[vKey] = (verdicts[vKey] || 0) + 1;

    const repoKey =
      typeof item.repo === "string" && item.repo.trim() ? item.repo.trim() : "unknown";
    byRepo[repoKey] = (byRepo[repoKey] || 0) + 1;
  }

  const total = claims.length;
  const verifiedRatio = ((verdicts.TRUE || 0) + (verdicts.MEASURED || 0)) / total;
  return { total, verdicts, byRepo, verifiedRatio };
}
