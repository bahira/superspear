// PULSE v2 — Bahira Ecosystem Observatory application controller.
// Pure ES module, zero external dependencies, zero build step.

import {
  USER,
  API,
  esc,
  safeUrl,
  ago,
  fmtDate,
  fmtNum,
  getToken,
  setToken,
  getRateState,
  fetchAllRepos,
  fetchUserEvents,
  fetchRepoEvents,
  fetchCompare,
  fetchWorkflowRuns,
  loadCachedBootstrap,
  EVENT_LABEL,
  KIND,
  KIND_COLOR,
  KIND_ORDER,
  eventKind,
  eventText,
  mergeEvents,
  computeRepoSpark,
} from "./api.js";

import {
  OBSERVATORY_SITES,
  ECOSYSTEM_URLS,
  fetchEcosystemData,
  probeObservatoryPages,
  getCoreRepoMeta,
  summarizeClaims,
} from "./ecosystem.js";

import {
  DEPLOYED_WASM_MODULES,
  EXPECTED_XPV4_ABI,
  verifyDeployedWasm,
  getSpearKernels,
  getSpearWasmList,
  evalSpearWasm,
  benchSpearWasm,
  sampleSpearCurve,
} from "./wasm_probe.js";

import {
  renderHourlyHeatmap,
  renderActivityPunchcard,
  renderLanguageBar,
  renderConstellationGraph,
  renderKernelCurveCanvas,
  renderParetoScatterCanvas,
} from "./viz.js";

/* ── Constants ───────────────────────────────────────────────────────────── */

const VIEWS = ["pulse", "ecosystem", "observatory", "truth", "kernels"];
const VIEW_META = {
  pulse: { label: "Pulse", key: "1", desc: "Live GitHub event stream & repo catalog" },
  ecosystem: { label: "Ecosystem", key: "2", desc: "Orbital constellation & core repo matrix" },
  observatory: { label: "Observatory", key: "3", desc: "17 Pages probes, 5 WASM32 audits & SPEAR lab" },
  truth: { label: "Truth", key: "4", desc: "Audited claims, research papers & experiments" },
  kernels: { label: "Kernels", key: "5", desc: "SPEAR Pareto accuracy vs. ALU cost frontier" },
};

const TYPE_LABELS = {
  all: "All",
  push: "Push",
  issue: "Issue",
  pr: "PR",
  social: "Social",
  release: "Release",
  other: "Other",
};

const CLAIMS_PAGE_LIMIT = 120;
const FEED_DISPLAY_LIMIT = 150;
const DAY_MS = 86_400_000;
const ZERO_SHA_RE = /^0+$/;

/* ── State ───────────────────────────────────────────────────────────────── */

const state = {
  view: "pulse",
  paused: false,
  repos: [],
  reposTs: null,
  userEvents: [],
  repoEventsMap: {},
  events: [],
  eventsTs: null,
  ecosystem: {
    status: null,
    claims: null,
    manifest: null,
    feed: null,
    papers: null,
    activity: null,
    fetchedAt: null,
    errors: {},
  },
  pagesResults: null,
  pagesProbing: false,
  wasmResults: null,
  wasmVerifying: false,
  autoProbesStarted: false,
  cacheSource: "none", // "none" | "cached" | "live" | "partial"
  filters: {
    type: "all",
    q: "",
    repo: "",
    lang: null,
    repoQuick: "all",
    repoSort: "pushed",
    repoSearch: "",
    claimsVerdict: "ALL",
    claimsRepo: "all",
    claimsSearch: "",
    claimsShowAll: false,
    expDomain: "all",
    expSearch: "",
    kernelFilter: "all",
    kernelSearch: "",
  },
  selectedConstellationId: "xeno",
  selectedKernelId: null,
  selectedSpearWasmId: null,
  spearBench: null,
  drawerRepoFullName: null,
  cmdItems: [],
  cmdActiveIndex: 0,
  feedTimer: null,
  repoTimer: null,
  countdownTimer: null,
  nextFeedAt: 0,
  nextRepoAt: 0,
  feedInFlight: false,
  repoInFlight: false,
  resizeTimer: null,
  expandedCompare: new Map(), // key -> { open, loading, data, error }
  ciCache: new Map(), // repoFullName -> { loading, runs, totalCount, error }
};

/* ── DOM & URL Helpers ───────────────────────────────────────────────────── */

function $(id) {
  return document.getElementById(id);
}

function setText(id, val) {
  const el = $(id);
  if (el) el.textContent = val;
}

function setHtml(id, html) {
  const el = $(id);
  if (el) el.innerHTML = html;
}

function normId(raw) {
  const s = String(raw || "").trim();
  const slash = s.lastIndexOf("/");
  return (slash >= 0 ? s.slice(slash + 1) : s).toLowerCase();
}

function shortName(fullName) {
  const s = String(fullName || "").trim();
  const slash = s.lastIndexOf("/");
  return slash >= 0 ? s.slice(slash + 1) : s;
}

function encodePathSegments(path) {
  return String(path || "")
    .split("/")
    .filter((seg) => seg.length > 0)
    .map((seg) => encodeURIComponent(seg))
    .join("/");
}

function ghRepoUrl(fullName) {
  const name = String(fullName || "").trim();
  if (!name) return safeUrl(`https://github.com/${USER}`);
  return safeUrl(`https://github.com/${encodePathSegments(name)}`);
}

function ghCommitUrl(fullName, sha) {
  if (!fullName || !sha) return "#";
  return safeUrl(`https://github.com/${encodePathSegments(fullName)}/commit/${encodeURIComponent(sha)}`);
}

function ghCompareUrl(fullName, before, head) {
  if (!fullName || !before || !head) return "#";
  return safeUrl(
    `https://github.com/${encodePathSegments(fullName)}/compare/${encodeURIComponent(before)}...${encodeURIComponent(head)}`
  );
}

function ghBlobUrl(repo, file, line) {
  const r = String(repo || "").trim();
  const f = String(file || "").trim().replace(/^\/+/, "");
  if (!r || !f) return safeUrl(`https://github.com/${USER}`);
  const full = r.includes("/") ? r : `${USER}/${r}`;
  const ln = Number.isFinite(Number(line)) && Number(line) > 0 ? `#L${Math.floor(Number(line))}` : "";
  return safeUrl(`https://github.com/${encodePathSegments(full)}/blob/main/${encodePathSegments(f)}${ln}`);
}

function pagesUrlForRepo(repoObj) {
  if (!repoObj || !repoObj.has_pages) return null;
  if (repoObj.homepage && /^https?:\/\//i.test(repoObj.homepage)) {
    return safeUrl(repoObj.homepage);
  }
  const nm = String(repoObj.name || "");
  if (!nm) return null;
  if (nm.toLowerCase() === `${USER}.github.io`) {
    return safeUrl(`https://${USER}.github.io/`);
  }
  return safeUrl(`https://${USER}.github.io/${encodeURIComponent(nm)}/`);
}

function fmtBytes(bytes) {
  if (!Number.isFinite(bytes) || bytes < 0) return "—";
  if (bytes < 1024) return `${bytes} B`;
  const kb = bytes / 1024;
  if (kb < 1024) return `${kb.toFixed(1)} KB`;
  return `${(kb / 1024).toFixed(2)} MB`;
}

function fmtMse(m) {
  if (typeof m !== "number" || !Number.isFinite(m)) return "—";
  if (m === 0) return "0";
  if (m < 1e-3 || m >= 1e4) return m.toExponential(2);
  return m.toPrecision(4).replace(/\.?0+$/, "");
}

function fmtScalar(v) {
  if (typeof v !== "number" || !Number.isFinite(v)) return "NaN";
  const abs = Math.abs(v);
  if (abs === 0) return "0";
  if (abs < 1e-4 || abs >= 1e6) return v.toExponential(4);
  return v.toFixed(6).replace(/\.?0+$/, "");
}

function fmtCountdown(ms) {
  if (!Number.isFinite(ms) || ms <= 0) return "now";
  const sec = Math.ceil(ms / 1000);
  if (sec < 60) return `${sec}s`;
  const m = Math.floor(sec / 60);
  const s = sec % 60;
  return `${m}m ${String(s).padStart(2, "0")}s`;
}

function feedPollMs() {
  return getToken() ? 30_000 : 90_000;
}

function repoPollMs() {
  return getToken() ? 180_000 : 600_000;
}

function getCoreMetaMap() {
  const map = new Map();
  for (const item of getCoreRepoMeta(state.ecosystem.status)) {
    const id = normId(item?.id || item?.repo);
    if (id) map.set(id, item);
  }
  return map;
}

function findRepo(fullNameOrId) {
  const target = String(fullNameOrId || "").trim().toLowerCase();
  const targetShort = normId(fullNameOrId);
  return (
    state.repos.find((r) => (r.full_name || "").toLowerCase() === target) ||
    state.repos.find((r) => normId(r.name || r.full_name) === targetShort) ||
    null
  );
}

function getSpearWasmIdSet() {
  return new Set(getSpearWasmList().map((m) => m.id));
}

function recomputeMergedEvents() {
  const repoFlat = Object.values(state.repoEventsMap).flat();
  state.events = mergeEvents(state.userEvents, repoFlat, 250);
}

/* ── Banner & Status Chrome ──────────────────────────────────────────────── */

function showBanner(msg, level = "err") {
  const el = $("banner");
  if (!el) return;
  if (!msg) {
    el.className = "banner";
    el.innerHTML = "";
    return;
  }
  const cls = level === "warn" ? "banner show warn" : level === "info" ? "banner show info" : "banner show";
  el.className = cls;
  el.innerHTML = `<div style="display:flex;align-items:center;justify-content:space-between;gap:12px;"><span>${esc(msg)}</span><button type="button" class="btn btn-sm" data-dismiss-banner="1" aria-label="Dismiss notice">✕</button></div>`;
}

function clearBanner() {
  showBanner("");
}

function updateLiveStatus(mode, labelOverride = null) {
  const chip = $("liveChip");
  const label = $("liveLabel");
  if (chip) {
    chip.classList.toggle("paused", mode === "paused" || mode === "cached");
    chip.classList.toggle("err", mode === "err" || mode === "offline");
  }
  if (label) {
    if (labelOverride) {
      label.textContent = labelOverride;
    } else if (state.paused) {
      label.textContent = "PAUSED";
    } else if (mode === "live") {
      label.textContent = "LIVE";
    } else if (mode === "cached") {
      label.textContent = "CACHED";
    } else if (mode === "offline" || mode === "err") {
      label.textContent = "OFFLINE";
    } else {
      label.textContent = "CONNECTING";
    }
  }
}

function updateCacheBadge() {
  const el = $("cacheBadge");
  if (!el) return;
  el.classList.remove("ok", "fresh", "warn", "stale");
  if (state.cacheSource === "live") {
    el.textContent = "live";
    el.classList.add("fresh");
  } else if (state.cacheSource === "cached") {
    const ts = state.eventsTs || state.reposTs || state.ecosystem.fetchedAt;
    el.textContent = ts ? `cached · ${ago(ts)}` : "cached";
    el.classList.add("stale");
  } else if (state.cacheSource === "partial") {
    el.textContent = "partial cache";
    el.classList.add("warn");
  } else {
    el.textContent = "cache: —";
  }
}

function updateRateUI() {
  const rs = getRateState();
  const el = $("rateLimit");
  if (!el) return;
  if (rs.remaining !== null && rs.limit !== null) {
    const tag = rs.hasToken ? " PAT" : "";
    el.textContent = `${fmtNum(rs.remaining)}/${fmtNum(rs.limit)} left${tag}`;
  } else if (rs.hasToken) {
    el.textContent = "PAT ready";
  } else {
    el.textContent = "—";
  }

  const patBtn = $("patBtn");
  if (patBtn) {
    patBtn.textContent = rs.hasToken ? "PAT ●" : "PAT";
    patBtn.classList.toggle("btn-teal", rs.hasToken);
  }
}

function updateCountdownUI() {
  const el = $("countdown");
  if (!el) return;
  if (state.paused) {
    el.textContent = "paused";
    return;
  }
  if (document.hidden) {
    el.textContent = "hidden";
    return;
  }
  if (!state.nextFeedAt) {
    el.textContent = "—";
    return;
  }
  el.textContent = fmtCountdown(state.nextFeedAt - Date.now());
}

/* ── URL Sync & View Switching ───────────────────────────────────────────── */

function readInitialUrlParams() {
  try {
    const params = new URLSearchParams(window.location.search);
    const v = params.get("view");
    if (v && VIEWS.includes(v)) state.view = v;
    const t = params.get("type");
    if (t && Object.prototype.hasOwnProperty.call(TYPE_LABELS, t)) state.filters.type = t;
    const q = params.get("q");
    if (q) state.filters.q = q;
    const repo = params.get("repo");
    if (repo) state.filters.repo = repo;
  } catch {
    // Ignore malformed URLs or restricted history environments.
  }
}

function syncUrl() {
  try {
    const url = new URL(window.location.href);
    url.searchParams.set("view", state.view);
    if (state.filters.type && state.filters.type !== "all") {
      url.searchParams.set("type", state.filters.type);
    } else {
      url.searchParams.delete("type");
    }
    if (state.filters.q.trim()) {
      url.searchParams.set("q", state.filters.q.trim());
    } else {
      url.searchParams.delete("q");
    }
    if (state.filters.repo) {
      url.searchParams.set("repo", state.filters.repo);
    } else {
      url.searchParams.delete("repo");
    }
    window.history.replaceState(null, "", url.toString());
  } catch {
    // file:// or sandboxed iframe may block replaceState; ignore cleanly.
  }
}

function renderActiveViewCanvases() {
  if (state.view === "ecosystem") {
    renderEcosystemConstellation();
  } else if (state.view === "observatory") {
    renderSpearLabCanvas();
  } else if (state.view === "kernels") {
    renderParetoCanvas();
  }
}

function switchView(nextView, { sync = true } = {}) {
  if (!VIEWS.includes(nextView)) return;
  state.view = nextView;

  for (const v of VIEWS) {
    const section = $(`view-${v}`);
    const active = v === nextView;
    if (section) {
      section.classList.toggle("active", active);
      section.hidden = !active;
    }
  }

  const tabs = $("viewTabs");
  if (tabs) {
    const buttons = tabs.querySelectorAll(".tab-btn[data-view]");
    for (const btn of buttons) {
      const active = btn.getAttribute("data-view") === nextView;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", active ? "true" : "false");
    }
  }

  if (sync) syncUrl();

  // Hidden canvases measure clientWidth === 0, so draw on the next animation frame.
  requestAnimationFrame(() => {
    renderActiveViewCanvases();
  });
}

/* ── KPI Strip ───────────────────────────────────────────────────────────── */

function updateKPIs() {
  // 1. Repositories
  if (state.repos.length > 0) {
    const pagesCount = state.repos.filter((r) => r.has_pages).length;
    const starsTotal = state.repos.reduce((sum, r) => sum + (Number(r.stargazers_count) || 0), 0);
    setText("kpiRepos", fmtNum(state.repos.length));
    setText("kpiReposSub", `${fmtNum(pagesCount)} pages · ${fmtNum(starsTotal)} ★`);
  } else {
    setText("kpiRepos", "—");
    setText("kpiReposSub", "paginated public repos");
  }

  // 2. Live Events
  const cutoff24h = Date.now() - DAY_MS;
  const recent24h = state.events.filter((ev) => (Date.parse(ev?.created_at || "") || 0) >= cutoff24h);
  if (state.events.length > 0) {
    setText("kpiEvents", fmtNum(state.events.length));
    setText("kpiEventsSub", `${fmtNum(recent24h.length)} in last 24h`);
  } else {
    setText("kpiEvents", "—");
    setText("kpiEventsSub", "last 24h / 90d feed");
  }

  // 3. Most Active Repo (24h, fallback to all merged events)
  const pool = recent24h.length > 0 ? recent24h : state.events;
  const counts = new Map();
  for (const ev of pool) {
    const nm = ev?.repo?.name;
    if (!nm) continue;
    counts.set(nm, (counts.get(nm) || 0) + 1);
  }
  const top = [...counts.entries()].sort((a, b) => b[1] - a[1])[0];
  if (top) {
    setText("kpiTop", shortName(top[0]));
    const scope = recent24h.length > 0 ? "24h" : "feed";
    setText("kpiTopSub", `${fmtNum(top[1])} event${top[1] === 1 ? "" : "s"} (${scope})`);
  } else {
    setText("kpiTop", "—");
    setText("kpiTopSub", "top repository");
  }

  // 4. Live Pages + WASM status
  const wasmPart = (() => {
    if (!state.wasmResults) return state.wasmVerifying ? "WASM probing…" : "WASM pending";
    const okW = state.wasmResults.filter((r) => r.ok).length;
    return `WASM ${okW}/${state.wasmResults.length}`;
  })();

  if (state.pagesResults && state.pagesResults.length > 0) {
    const okPages = state.pagesResults.filter((r) => r && r.state === "ok").length;
    const opaquePages = state.pagesResults.filter((r) => r && r.state === "opaque").length;
    const rtts = state.pagesResults.map((r) => r?.rttMs).filter((n) => Number.isFinite(n));
    const avgRtt = rtts.length > 0 ? Math.round(rtts.reduce((a, b) => a + b, 0) / rtts.length) : null;
    const label = opaquePages > 0 && okPages === 0 ? `${opaquePages}/${state.pagesResults.length}*` : `${okPages}/${state.pagesResults.length}`;
    setText("kpiPages", label);
    setText("kpiPagesSub", `${avgRtt !== null ? `${avgRtt}ms avg · ` : ""}${wasmPart}`);
  } else {
    setText("kpiPages", "—");
    setText("kpiPagesSub", state.pagesProbing ? "probing 17 sites…" : wasmPart);
  }

  // 5. Claims Truth
  const claims = Array.isArray(state.ecosystem.claims) ? state.ecosystem.claims : [];
  if (claims.length > 0) {
    const sum = summarizeClaims(claims);
    const verified = (sum.verdicts.TRUE || 0) + (sum.verdicts.MEASURED || 0);
    const pct = (sum.verifiedRatio * 100).toFixed(1);
    setText("kpiClaims", `${fmtNum(verified)}/${fmtNum(sum.total)}`);
    setText("kpiClaimsSub", `${pct}% verified · ${fmtNum(sum.verdicts.FALSE || 0)} FALSE`);
  } else {
    setText("kpiClaims", "—");
    setText("kpiClaimsSub", "TRUE + MEASURED ratio");
  }

  // 6. SPEAR Kernels
  const kernels = getSpearKernels();
  if (kernels.length > 0) {
    const l5 = kernels.filter((k) => k.l === 5).length;
    const fast = kernels.filter((k) => Boolean(k.ff)).length;
    setText("kpiKernels", fmtNum(kernels.length));
    setText("kpiKernelsSub", `${fmtNum(l5)} L5 · ${fmtNum(fast)} fast slots`);
  } else {
    setText("kpiKernels", "—");
    setText("kpiKernelsSub", "Pareto frontier");
  }
}

/* ── View 1: Pulse ───────────────────────────────────────────────────────── */

function getFilteredEvents() {
  const f = state.filters;
  const q = f.q.trim().toLowerCase();
  return state.events.filter((ev) => {
    if (f.type !== "all" && eventKind(ev.type) !== f.type) return false;
    if (f.repo && ev.repo?.name !== f.repo) return false;
    if (q) {
      const hay = [
        ev.repo?.name || "",
        ev.actor?.login || "",
        ev.type || "",
        EVENT_LABEL[ev.type] || "",
        eventText(ev),
        ev.payload?.ref || "",
      ]
        .join(" ")
        .toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  });
}

function renderBreakdown() {
  const container = $("breakdown");
  if (!container) return;

  const counts = {};
  for (const k of KIND_ORDER) counts[k] = 0;
  for (const ev of state.events) {
    const k = eventKind(ev.type);
    counts[k] = (counts[k] || 0) + 1;
  }

  const chips = KIND_ORDER.map((k) => {
    const active = state.filters.type === k;
    const color = KIND_COLOR[k] || "var(--ink-faint)";
    return `<button type="button" class="bd-item${active ? " chip on" : ""}" data-kind="${esc(k)}" aria-pressed="${active ? "true" : "false"}" style="cursor:pointer;">
      <span class="sw" style="background:${esc(color)}"></span>
      <span>${esc(TYPE_LABELS[k] || k)}</span>
      <b>${fmtNum(counts[k] || 0)}</b>
    </button>`;
  }).join("");

  container.innerHTML = chips;
}

function renderTypeChips() {
  const container = $("typeChips");
  if (!container) return;

  const counts = { all: state.events.length };
  for (const k of KIND_ORDER) counts[k] = 0;
  for (const ev of state.events) {
    const k = eventKind(ev.type);
    counts[k] = (counts[k] || 0) + 1;
  }

  const keys = ["all", ...KIND_ORDER];
  container.innerHTML = keys
    .map((k) => {
      const active = state.filters.type === k;
      return `<button type="button" class="chip${active ? " on" : ""}" data-type="${esc(k)}" aria-pressed="${active ? "true" : "false"}">${esc(TYPE_LABELS[k])} <span class="c">${fmtNum(counts[k] || 0)}</span></button>`;
    })
    .join("");
}

function renderActiveRepoPill() {
  const el = $("activeRepoPill");
  if (!el) return;
  if (!state.filters.repo) {
    el.innerHTML = "";
    return;
  }
  el.innerHTML = `<button type="button" class="chip on" data-clear-repo="1" title="Clear repository filter">repo: ${esc(state.filters.repo)} <span aria-hidden="true">×</span></button>`;
}

function renderPulseTelemetry() {
  renderBreakdown();
  renderHourlyHeatmap($("heatmap"), state.events, KIND_COLOR, eventKind);
  renderActivityPunchcard($("punchcard"), state.events, 14);
  renderLangBarSafe();
}

function renderLangBarSafe() {
  renderLanguageBar($("langBar"), state.repos, state.filters.lang, (nextLang) => {
    state.filters.lang = nextLang;
    renderLangBarSafe();
    renderRepoList();
  });
}

function renderCommitListHtml(fullName, commits) {
  if (!Array.isArray(commits) || commits.length === 0) {
    return `<div class="push-more">No commit details returned.</div>`;
  }
  return commits
    .slice(0, 12)
    .map((c) => {
      const sha = String(c.sha || "");
      const shortSha = sha.slice(0, 7) || "—";
      const msg = String(c.commit?.message || c.message || "").split("\n")[0].trim() || "(no message)";
      const author = c.author?.login || c.commit?.author?.name || c.author?.name || "";
      const href = sha ? ghCommitUrl(fullName, sha) : ghRepoUrl(fullName);
      return `<div class="commit">
        <a class="sha" href="${href}" target="_blank" rel="noopener noreferrer">${esc(shortSha)}</a>
        <a class="msg" href="${href}" target="_blank" rel="noopener noreferrer">${esc(msg)}</a>
        ${author ? `<span class="author">${esc(author)}</span>` : ""}
      </div>`;
    })
    .join("");
}

function renderFeedList() {
  const listEl = $("feedList");
  if (!listEl) return;

  renderTypeChips();
  renderActiveRepoPill();

  const filtered = getFilteredEvents();
  setText("feedCount", `${fmtNum(filtered.length)} / ${fmtNum(state.events.length)}`);

  if (state.events.length === 0) {
    listEl.innerHTML = `<div class="empty">${state.feedInFlight ? "Connecting to GitHub public event stream…" : "No events loaded yet."}</div>`;
    return;
  }

  if (filtered.length === 0) {
    listEl.innerHTML = `<div class="empty">No events match current filters.</div>`;
    return;
  }

  const shown = filtered.slice(0, FEED_DISPLAY_LIMIT);
  const html = shown
    .map((ev) => {
      const fullName = ev.repo?.name || `${USER}/unknown`;
      const actor = ev.actor?.login || USER;
      const kind = eventKind(ev.type);
      const badgeLabel = EVENT_LABEL[ev.type] || ev.type || "Event";
      const kindColor = KIND_COLOR[kind] || "var(--ink-faint)";
      const when = ago(ev.created_at);
      const absDate = fmtDate(ev.created_at);

      if (ev.type === "PushEvent") {
        const p = ev.payload || {};
        const branch = String(p.ref || "").replace(/^refs\/heads\//, "") || "HEAD";
        const before = String(p.before || "");
        const head = String(p.head || "");
        const canCompare = Boolean(before && head && !ZERO_SHA_RE.test(before) && before !== head);
        const cmpKey = `${fullName}:${before}:${head}`;
        const cmpState = state.expandedCompare.get(cmpKey);
        const inlineCommits = Array.isArray(p.commits) ? p.commits : [];

        let bodyHtml = "";
        if (inlineCommits.length > 0) {
          bodyHtml = `<div class="push-commits">${renderCommitListHtml(fullName, inlineCommits)}</div>`;
          const extra = Number(p.size) - inlineCommits.length;
          if (extra > 0) {
            bodyHtml += `<div class="push-more">+${fmtNum(extra)} more commit${extra === 1 ? "" : "s"}</div>`;
          }
        } else {
          bodyHtml = `<div class="ev-text">${esc(eventText(ev))}</div>`;
        }

        if (cmpState?.open) {
          if (cmpState.loading) {
            bodyHtml += `<div class="loaded-commits"><div class="push-more">Loading commits via GitHub compare API…</div></div>`;
          } else if (cmpState.error) {
            bodyHtml += `<div class="loaded-commits"><div class="push-more" style="color:#e68c82">${esc(cmpState.error)}</div></div>`;
          } else if (cmpState.data) {
            const commits = Array.isArray(cmpState.data.commits) ? cmpState.data.commits : [];
            const filesCount = Array.isArray(cmpState.data.files) ? cmpState.data.files.length : 0;
            const summary = `<div class="push-more">${fmtNum(commits.length)} commit${commits.length === 1 ? "" : "s"}${filesCount > 0 ? ` · ${fmtNum(filesCount)} file${filesCount === 1 ? "" : "s"} changed` : ""}</div>`;
            bodyHtml += `<div class="loaded-commits">${summary}${renderCommitListHtml(fullName, commits)}</div>`;
          }
        }

        const compareBtn =
          canCompare && inlineCommits.length === 0
            ? `<button type="button" class="cmp" data-cmp-repo="${esc(fullName)}" data-cmp-before="${esc(before)}" data-cmp-head="${esc(head)}" ${cmpState?.loading ? "disabled" : ""}>${cmpState?.open ? "commits ▴" : "commits ▾"}</button>`
            : "";
        const diffLink = canCompare
          ? `<a class="cmp" href="${ghCompareUrl(fullName, before, head)}" target="_blank" rel="noopener noreferrer">diff ↗</a>`
          : "";

        return `<article class="push">
          <div class="push-head">
            <span class="ev" style="border-color:${esc(kindColor)};color:${esc(kindColor)}">${esc(badgeLabel)}</span>
            <button type="button" class="repo" data-open-repo="${esc(fullName)}" style="all:unset;cursor:pointer;color:var(--amber-hi);font-weight:500;" title="Inspect ${esc(fullName)} (Shift+click to filter feed)">${esc(fullName)}</button>
            <button type="button" class="cmp" data-filter-repo="${esc(fullName)}" title="Filter feed to ${esc(fullName)}" style="padding:1px 5px;font-size:0.62rem;">filter</button>
            <span class="branch">${esc(branch)}</span>
            <span class="actor">@${esc(actor)}</span>
            ${compareBtn}
            ${diffLink}
            <span class="when" title="${esc(absDate)}">${esc(when)}</span>
          </div>
          ${bodyHtml}
        </article>`;
      }

      return `<article class="push">
        <div class="push-head">
          <span class="ev" style="border-color:${esc(kindColor)};color:${esc(kindColor)}">${esc(badgeLabel)}</span>
          <button type="button" class="repo" data-open-repo="${esc(fullName)}" style="all:unset;cursor:pointer;color:var(--amber-hi);font-weight:500;" title="Inspect ${esc(fullName)} (Shift+click to filter feed)">${esc(fullName)}</button>
          <button type="button" class="cmp" data-filter-repo="${esc(fullName)}" title="Filter feed to ${esc(fullName)}" style="padding:1px 5px;font-size:0.62rem;">filter</button>
          <span class="actor">@${esc(actor)}</span>
          <span class="when" title="${esc(absDate)}">${esc(when)}</span>
        </div>
        <div class="ev-text">${esc(eventText(ev))}</div>
      </article>`;
    })
    .join("");

  const tail =
    filtered.length > shown.length
      ? `<div class="empty" style="padding:16px">Showing latest ${fmtNum(shown.length)} of ${fmtNum(filtered.length)} matching events. Export JSON for the full slice.</div>`
      : "";

  listEl.innerHTML = html + tail;
}

function getFilteredRepos() {
  const f = state.filters;
  const coreMap = getCoreMetaMap();
  const q = f.repoSearch.trim().toLowerCase();
  const cutoff7d = Date.now() - 7 * DAY_MS;

  const filtered = state.repos.filter((r) => {
    if (f.lang) {
      const rLang = (r.language || "").trim() || "Other";
      if (rLang !== f.lang) return false;
    }
    if (f.repoQuick === "core") {
      if (!coreMap.has(normId(r.name || r.full_name))) return false;
    } else if (f.repoQuick === "pages") {
      if (!r.has_pages) return false;
    } else if (f.repoQuick === "active7d") {
      const pMs = Date.parse(r.pushed_at || "") || 0;
      if (pMs < cutoff7d) return false;
    }
    if (q) {
      const hay = `${r.name || ""} ${r.full_name || ""} ${r.description || ""} ${r.language || ""}`.toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  });

  filtered.sort((a, b) => {
    switch (f.repoSort) {
      case "stars":
        return (b.stargazers_count || 0) - (a.stargazers_count || 0) || (a.name || "").localeCompare(b.name || "");
      case "name":
        return (a.name || "").localeCompare(b.name || "");
      case "size":
        return (b.size || 0) - (a.size || 0);
      case "issues":
        return (b.open_issues_count || 0) - (a.open_issues_count || 0);
      case "pushed":
      default:
        return (Date.parse(b.pushed_at || "") || 0) - (Date.parse(a.pushed_at || "") || 0);
    }
  });

  return filtered;
}

function renderRepoList() {
  const listEl = $("repoList");
  if (!listEl) return;

  const quickWrap = $("repoQuickFilters");
  if (quickWrap) {
    for (const btn of quickWrap.querySelectorAll(".chip[data-filter]")) {
      btn.classList.toggle("on", btn.getAttribute("data-filter") === state.filters.repoQuick);
    }
  }

  const filtered = getFilteredRepos();
  setText("repoCount", `${fmtNum(filtered.length)} / ${fmtNum(state.repos.length)}`);

  if (state.repos.length === 0) {
    listEl.innerHTML = `<div class="empty">${state.repoInFlight ? "Loading repository index…" : "No repositories loaded."}</div>`;
    return;
  }

  if (filtered.length === 0) {
    listEl.innerHTML = `<div class="empty">No repositories match current filter.</div>`;
    return;
  }

  const coreMap = getCoreMetaMap();

  listEl.innerHTML = filtered
    .map((r) => {
      const fullName = r.full_name || `${USER}/${r.name}`;
      const spark = computeRepoSpark(fullName, state.events, 12);
      const maxSpark = Math.max(1, ...spark);
      const sparkHtml = spark
        .map((c) => {
          const h = c > 0 ? Math.max(25, Math.round((c / maxSpark) * 100)) : 18;
          return `<i class="${c > 0 ? "on" : ""}" style="height:${h}%"></i>`;
        })
        .join("");

      const isCore = coreMap.has(normId(r.name || fullName));
      const isSelected = state.drawerRepoFullName === fullName || state.filters.repo === fullName;
      const badges = [];
      if (r.language) badges.push(`<span class="repo-lang">${esc(r.language)}</span>`);
      if (isCore) badges.push(`<span class="badge badge-core">core</span>`);
      if (r.has_pages) badges.push(`<span class="badge badge-pages">pages</span>`);
      if (r.fork) badges.push(`<span class="badge">fork</span>`);
      if (r.archived) badges.push(`<span class="badge badge-warn">archived</span>`);

      return `<button type="button" class="repo-item${isSelected ? " active" : ""}" data-open-repo="${esc(fullName)}">
        <div class="repo-top">
          <span class="name">${esc(r.name || fullName)}</span>
          <span class="spark" aria-hidden="true">${sparkHtml}</span>
          <span class="meta">★${fmtNum(r.stargazers_count || 0)} · ${esc(ago(r.pushed_at))}</span>
        </div>
        ${r.description ? `<div class="repo-desc">${esc(r.description)}</div>` : ""}
        ${badges.length > 0 ? `<div class="repo-badges">${badges.join("")}</div>` : ""}
      </button>`;
    })
    .join("");
}

function exportFilteredFeedJson() {
  const rows = getFilteredEvents();
  const payload = {
    exported_at: new Date().toISOString(),
    filters: {
      type: state.filters.type,
      repo: state.filters.repo || null,
      q: state.filters.q || null,
    },
    count: rows.length,
    events: rows,
  };
  const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = "pulse-feed-export.json";
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

/* ── View 2: Ecosystem ───────────────────────────────────────────────────── */

function renderConstellationDetail() {
  const el = $("constellationDetail");
  if (!el) return;

  const coreMap = getCoreMetaMap();
  const id = normId(state.selectedConstellationId || "xeno");
  const core = coreMap.get(id) || null;
  const repo = findRepo(core?.repo || id);
  const fullName = repo?.full_name || core?.repo || `${USER}/${id}`;
  const evCount = state.events.filter((e) => normId(e.repo?.name) === id).length;
  const pUrl = pagesUrlForRepo(repo);

  const cm = state.ecosystem.manifest?._cross_mentions || {};
  let mentionsOut = 0;
  let mentionsIn = 0;
  for (const [src, targets] of Object.entries(cm)) {
    if (!targets || typeof targets !== "object") continue;
    for (const [dst, cnt] of Object.entries(targets)) {
      const n = Number(cnt) || 0;
      if (normId(src) === id) mentionsOut += n;
      if (normId(dst) === id) mentionsIn += n;
    }
  }

  const badges = [];
  if (core?.status) badges.push(`<span class="badge badge-ok">${esc(core.status)}</span>`);
  if (core?.synergy_pillar) badges.push(`<span class="badge badge-core">${esc(core.synergy_pillar)}</span>`);
  if (repo?.language || core?.primary_language) {
    badges.push(`<span class="badge badge-pages">${esc(repo?.language || core.primary_language)}</span>`);
  }

  el.innerHTML = `<div style="display:flex;flex-direction:column;gap:12px;">
    <div>
      <div class="card-title" style="font-size:0.96rem;">${esc(fullName)}</div>
      <div class="repo-badges" style="margin-top:8px;">${badges.join("")}</div>
    </div>
    ${core?.role ? `<p style="font-size:0.8rem;color:var(--ink-dim);">${esc(core.role)}</p>` : repo?.description ? `<p style="font-size:0.8rem;color:var(--ink-dim);">${esc(repo.description)}</p>` : ""}
    ${core?.xeno_integration_target ? `<div class="wasm-stats" style="font-size:0.7rem;"><b style="color:var(--amber-hi)">Integration Target:</b> ${esc(core.xeno_integration_target)}</div>` : ""}
    <div class="card-meta" style="font-size:0.72rem;gap:12px;">
      <span>★ <b style="color:var(--ink)">${repo ? fmtNum(repo.stargazers_count) : "—"}</b></span>
      <span>issues <b style="color:var(--ink)">${repo ? fmtNum(repo.open_issues_count) : "—"}</b></span>
      <span>pushed <b style="color:var(--ink)">${repo ? esc(ago(repo.pushed_at)) : "—"}</b></span>
      <span>events <b style="color:var(--ink)">${fmtNum(evCount)}</b></span>
      ${mentionsOut + mentionsIn > 0 ? `<span>mentions <b style="color:var(--teal)">${fmtNum(mentionsOut)}→ / ${fmtNum(mentionsIn)}←</b></span>` : ""}
    </div>
    <div style="display:flex;flex-wrap:wrap;gap:8px;padding-top:4px;">
      <button type="button" class="btn btn-sm btn-primary" data-open-repo="${esc(fullName)}">Inspect Repo</button>
      <button type="button" class="btn btn-sm" data-filter-feed-jump="${esc(fullName)}">Filter Feed</button>
      <a class="btn btn-sm" href="${ghRepoUrl(fullName)}" target="_blank" rel="noopener noreferrer">GitHub ↗</a>
      ${pUrl ? `<a class="btn btn-sm btn-teal" href="${pUrl}" target="_blank" rel="noopener noreferrer">Pages ↗</a>` : ""}
    </div>
  </div>`;
}

function renderEcosystemConstellation() {
  const canvas = $("constellationCanvas");
  if (!canvas) return;
  const coreMeta = getCoreRepoMeta(state.ecosystem.status);
  renderConstellationGraph(canvas, {
    repos: state.repos,
    events: state.events,
    coreMeta,
    manifest: state.ecosystem.manifest,
    selectedId: state.selectedConstellationId,
    onSelect: (node) => {
      state.selectedConstellationId = node.id;
      renderConstellationDetail();
    },
  });
}

function renderEcosystemMatrix() {
  const el = $("ecosystemMatrix");
  if (!el) return;
  const coreMeta = getCoreRepoMeta(state.ecosystem.status);
  if (coreMeta.length === 0) {
    el.innerHTML = `<div class="empty">Loading ecosystem status matrix…</div>`;
    return;
  }

  el.innerHTML = coreMeta
    .map((c) => {
      const repo = findRepo(c.repo || c.id);
      const fullName = repo?.full_name || c.repo || `${USER}/${c.id}`;
      const pUrl = pagesUrlForRepo(repo);
      const evCount = state.events.filter((e) => normId(e.repo?.name) === normId(c.id || c.repo)).length;
      const lang = repo?.language || c.primary_language || "—";
      return `<article class="matrix-card">
        <div class="matrix-card-head">
          <button type="button" data-open-repo="${esc(fullName)}" style="all:unset;cursor:pointer;" class="card-title">${esc(shortName(fullName))}</button>
          ${c.status ? `<span class="badge badge-ok">${esc(c.status)}</span>` : ""}
        </div>
        ${c.synergy_pillar ? `<div><span class="badge badge-core">${esc(c.synergy_pillar)}</span></div>` : ""}
        ${c.role ? `<p style="font-size:0.76rem;color:var(--ink-dim);">${esc(c.role)}</p>` : ""}
        <div class="card-meta" style="margin-top:auto;">
          <span style="color:var(--teal)">${esc(lang)}</span>
          <span>★ ${repo ? fmtNum(repo.stargazers_count) : "—"}</span>
          <span>${repo ? esc(ago(repo.pushed_at)) : "—"}</span>
          <span>${fmtNum(evCount)} ev</span>
        </div>
        <div style="display:flex;gap:6px;flex-wrap:wrap;padding-top:4px;">
          <button type="button" class="btn btn-sm" data-open-repo="${esc(fullName)}">Inspect</button>
          <a class="btn btn-sm" href="${ghRepoUrl(fullName)}" target="_blank" rel="noopener noreferrer">Repo ↗</a>
          ${pUrl ? `<a class="btn btn-sm btn-teal" href="${pUrl}" target="_blank" rel="noopener noreferrer">Pages ↗</a>` : ""}
        </div>
      </article>`;
    })
    .join("");
}

function renderEcosystemView() {
  renderConstellationDetail();
  renderEcosystemMatrix();
  if (state.view === "ecosystem") {
    requestAnimationFrame(renderEcosystemConstellation);
  }
}

/* ── View 3: Observatory & SPEAR WASM Lab ────────────────────────────────── */

function renderPagesGrid() {
  const grid = $("pagesGrid");
  const summary = $("pagesSummary");
  if (!grid || !summary) return;

  const list = state.pagesResults || OBSERVATORY_SITES.map((s) => ({ ...s, state: "pending", status: null, rttMs: null, lastModified: null }));
  if (!state.pagesResults) {
    summary.textContent = state.pagesProbing
      ? `Probing ${OBSERVATORY_SITES.length} GitHub Pages endpoints…`
      : 'Click "Probe 17 Sites" to run live HTTP probes with measured RTT.';
  } else {
    const ok = list.filter((r) => r && r.state === "ok").length;
    const opaque = list.filter((r) => r && r.state === "opaque").length;
    const err = list.filter((r) => r && r.state === "err").length;
    const rtts = list.map((r) => r?.rttMs).filter((n) => Number.isFinite(n));
    const avgRtt = rtts.length > 0 ? Math.round(rtts.reduce((a, b) => a + b, 0) / rtts.length) : null;
    summary.innerHTML = `<span class="badge badge-ok">${fmtNum(ok)} OK</span>${opaque ? `<span class="badge badge-warn">${fmtNum(opaque)} OPAQUE</span>` : ""}${err ? `<span class="badge badge-err">${fmtNum(err)} ERR</span>` : ""}${avgRtt !== null ? `<span>avg RTT: <b style="color:var(--ink)">${avgRtt} ms</b></span>` : ""}`;
  }

  grid.innerHTML = list
    .map((site) => {
      if (!site) return "";
      let badge = `<span class="badge">PENDING</span>`;
      if (site.state === "ok") badge = `<span class="badge badge-ok">${esc(site.status || 200)} OK</span>`;
      else if (site.state === "opaque") badge = `<span class="badge badge-warn">OPAQUE</span>`;
      else if (site.state === "err") badge = `<span class="badge badge-err">${esc(site.error || "ERR")}</span>`;
      else if (state.pagesProbing) badge = `<span class="badge badge-pages">PROBING</span>`;

      const lm = site.lastModified ? fmtDate(site.lastModified) : "—";
      return `<article class="site-card">
        <div class="card-head">
          <a class="card-title" href="${safeUrl(site.url)}" target="_blank" rel="noopener noreferrer">${esc(site.name)}</a>
          ${badge}
        </div>
        <div style="font-size:0.75rem;color:var(--ink-dim);">${esc(site.desc || "")}</div>
        <div class="card-meta" style="margin-top:auto;">
          <span class="badge">${esc(site.group || "Site")}</span>
          <span>RTT: <b style="color:var(--ink)">${Number.isFinite(site.rttMs) ? `${site.rttMs} ms` : "—"}</b></span>
          <span>mod: ${esc(lm)}</span>
        </div>
      </article>`;
    })
    .join("");
}

function renderWasmGrid() {
  const grid = $("wasmGrid");
  const summary = $("wasmSummary");
  if (!grid || !summary) return;

  const list = state.wasmResults || DEPLOYED_WASM_MODULES.map((m) => ({ ...m, pending: true }));
  if (!state.wasmResults) {
    summary.innerHTML = state.wasmVerifying
      ? `Fetching &amp; compiling ${DEPLOYED_WASM_MODULES.length} deployed WASM32 modules…`
      : `Checks real byte size, <code>imports.length === 0</code>, export list, and <code>wasm_xpv4_abi() === 0x${EXPECTED_XPV4_ABI.toString(16).padStart(8, "0")}</code>.`;
  } else {
    const pass = list.filter((r) => r && r.ok).length;
    const totalBytes = list.reduce((sum, r) => sum + (Number.isFinite(r?.bytes) ? r.bytes : 0), 0);
    summary.innerHTML = `<span class="badge ${pass === list.length ? "badge-ok" : "badge-warn"}">${fmtNum(pass)}/${fmtNum(list.length)} PASS</span><span>total size: <b style="color:var(--ink)">${esc(fmtBytes(totalBytes))}</b></span><span>0-import policy verified in browser</span>`;
  }

  grid.innerHTML = list
    .map((m) => {
      if (!m) return "";
      const isPending = Boolean(m.pending);
      const statusBadge = isPending
        ? `<span class="badge">${state.wasmVerifying ? "CHECKING" : "PENDING"}</span>`
        : m.ok
        ? `<span class="badge badge-ok">PASS</span>`
        : `<span class="badge badge-err">${esc(m.error || "FAIL")}</span>`;

      const zeroImpBadge = isPending
        ? ""
        : m.zeroImportPass
        ? `<span class="badge badge-ok">0 imports</span>`
        : `<span class="badge badge-err">${esc(m.importCount ?? "?")} imports</span>`;

      const abiBadge =
        !isPending && m.checkAbi
          ? m.abiOk
            ? `<span class="badge badge-ok">ABI ${esc(m.abiHex)}</span>`
            : `<span class="badge badge-err">ABI ${esc(m.abiHex || "MISSING")}</span>`
          : "";

      const exportPreview =
        Array.isArray(m.exportNames) && m.exportNames.length > 0
          ? `<div class="mono" style="font-size:0.65rem;color:var(--ink-faint);word-break:break-word;">exports: ${esc(m.exportNames.slice(0, 6).join(", "))}${m.exportNames.length > 6 ? ` +${m.exportNames.length - 6}` : ""}</div>`
          : "";

      return `<article class="wasm-card">
        <div class="card-head">
          <a class="card-title" href="${safeUrl(m.url)}" target="_blank" rel="noopener noreferrer">${esc(m.file)}</a>
          ${statusBadge}
        </div>
        <div style="font-size:0.75rem;color:var(--ink-dim);">${esc(m.role || "")}</div>
        <div class="repo-badges" style="margin-top:2px;">
          <span class="badge">${esc(m.repo || "")}</span>
          ${zeroImpBadge}
          ${abiBadge}
        </div>
        <div class="card-meta">
          <span>size: <b style="color:var(--ink)">${esc(fmtBytes(m.bytes))}</b></span>
          <span>exports: <b style="color:var(--ink)">${Number.isFinite(m.exportCount) ? fmtNum(m.exportCount) : "—"}</b></span>
          <span>fetch: <b style="color:var(--ink)">${Number.isFinite(m.fetchMs) ? `${m.fetchMs} ms` : "—"}</b></span>
        </div>
        ${exportPreview}
      </article>`;
    })
    .join("");
}

async function runProbePages() {
  if (state.pagesProbing) return;
  state.pagesProbing = true;
  const btn = $("probePagesBtn");
  if (btn) {
    btn.disabled = true;
    btn.textContent = "Probing…";
  }
  const working = OBSERVATORY_SITES.map((s) => ({ ...s, state: "pending", status: null, rttMs: null, lastModified: null }));
  state.pagesResults = working;
  renderPagesGrid();
  updateKPIs();

  try {
    const results = await probeObservatoryPages(OBSERVATORY_SITES, (res, idx) => {
      working[idx] = res;
      state.pagesResults = working.slice();
      renderPagesGrid();
      updateKPIs();
    });
    state.pagesResults = results;
  } catch (err) {
    showBanner(`Pages probe error: ${err?.message || err}`, "warn");
  } finally {
    state.pagesProbing = false;
    if (btn) {
      btn.disabled = false;
      btn.textContent = "↻ Probe 17 Sites";
    }
    renderPagesGrid();
    updateKPIs();
  }
}

async function runVerifyWasm() {
  if (state.wasmVerifying) return;
  state.wasmVerifying = true;
  const btn = $("verifyWasmBtn");
  if (btn) {
    btn.disabled = true;
    btn.textContent = "Verifying…";
  }
  const working = DEPLOYED_WASM_MODULES.map((m) => ({ ...m, pending: true }));
  state.wasmResults = working;
  renderWasmGrid();
  updateKPIs();

  try {
    const results = await verifyDeployedWasm(DEPLOYED_WASM_MODULES, (res, idx) => {
      working[idx] = res;
      state.wasmResults = working.slice();
      renderWasmGrid();
      updateKPIs();
    });
    state.wasmResults = results;
  } catch (err) {
    showBanner(`WASM verification error: ${err?.message || err}`, "warn");
  } finally {
    state.wasmVerifying = false;
    if (btn) {
      btn.disabled = false;
      btn.textContent = "✓ Verify 5 WASM32 Modules";
    }
    renderWasmGrid();
    updateKPIs();
  }
}

function populateSpearWasmSelect() {
  const select = $("spearWasmSelect");
  if (!select) return;
  const list = getSpearWasmList();
  if (list.length === 0) {
    select.innerHTML = `<option value="">No SPEAR WASM modules loaded</option>`;
    return;
  }
  if (!state.selectedSpearWasmId || !list.some((m) => m.id === state.selectedSpearWasmId)) {
    state.selectedSpearWasmId = list[0].id;
  }
  select.innerHTML = list
    .map((m) => {
      const label = m.meta?.t ? `${m.id} — ${m.meta.t}` : m.id;
      return `<option value="${esc(m.id)}"${m.id === state.selectedSpearWasmId ? " selected" : ""}>${esc(label)}</option>`;
    })
    .join("");
  syncSpearSliderToSelected();
}

function syncSpearSliderToSelected() {
  const list = getSpearWasmList();
  const entry = list.find((m) => m.id === state.selectedSpearWasmId);
  const slider = $("spearWasmX");
  if (!entry || !slider) return;
  const [minX, maxX] = entry.domain || [0, 1];
  const step = (maxX - minX) / 200;
  const mid = (minX + maxX) * 0.5;
  slider.min = String(minX);
  slider.max = String(maxX);
  slider.step = String(Number(step.toPrecision(2)) || 0.01);
  slider.value = String(mid);
  setText("spearWasmXVal", fmtScalar(mid));
}

function renderSpearLabStats() {
  const statsEl = $("spearWasmStats");
  if (!statsEl) return;
  const list = getSpearWasmList();
  const entry = list.find((m) => m.id === state.selectedSpearWasmId);
  if (!entry) {
    statsEl.textContent = "Select a SPEAR WASM module to evaluate live output and run a browser timing benchmark.";
    return;
  }
  const slider = $("spearWasmX");
  const x = slider ? Number(slider.value) : 0.5;
  const y = evalSpearWasm(entry.id, x);
  const meta = entry.meta;
  const impText = entry.imports.length === 0 ? "0 imports (pure)" : entry.imports.join(", ");
  const benchHtml =
    state.spearBench && state.spearBench.id === entry.id
      ? `<div style="margin-top:8px;padding-top:8px;border-top:1px dashed var(--line);color:var(--green);">
          <div>bench (${fmtNum(state.spearBench.iterations)} calls): <b>${state.spearBench.nsPerCall !== null ? state.spearBench.nsPerCall.toFixed(1) : "—"} ns/call</b></div>
          <div>throughput: <b>${state.spearBench.mEvalsPerSec !== null ? state.spearBench.mEvalsPerSec.toFixed(2) : "—"} M eval/s</b> (${state.spearBench.elapsedMs.toFixed(2)} ms)</div>
        </div>`
      : "";

  statsEl.innerHTML = `<div><b style="color:var(--amber-hi)">f(${esc(fmtScalar(x))})</b> = <b style="color:var(--ink)">${esc(fmtScalar(y))}</b></div>
    <div>size: <b>${esc(fmtBytes(entry.bytes))}</b> · arity: <b>${fmtNum(entry.arity)}</b></div>
    <div>imports: <b>${esc(impText)}</b></div>
    ${meta ? `<div>level: <b>L${esc(meta.l ?? "?")}</b> · MSE: <b>${esc(fmtMse(meta.m))}</b></div>` : ""}
    ${meta?.f ? `<div style="margin-top:6px;color:var(--ink-faint);word-break:break-word;font-size:0.66rem;">${esc(meta.f)}</div>` : ""}
    ${benchHtml}`;
}

function renderSpearLabCanvas() {
  const canvas = $("spearWasmCanvas");
  if (!canvas) return;
  const list = getSpearWasmList();
  const entry = list.find((m) => m.id === state.selectedSpearWasmId);
  if (!entry) return;
  const [minX, maxX] = entry.domain || [0, 1];
  const slider = $("spearWasmX");
  const curX = slider ? Number(slider.value) : (minX + maxX) * 0.5;
  const pts = sampleSpearCurve(entry.id, minX, maxX, 160);
  renderKernelCurveCanvas(canvas, pts, curX, { title: entry.id });
}

function selectSpearWasmModule(id, { jumpToView = false } = {}) {
  const list = getSpearWasmList();
  if (!list.some((m) => m.id === id)) return;
  state.selectedSpearWasmId = id;
  state.spearBench = null;
  const sel = $("spearWasmSelect");
  if (sel) sel.value = id;
  syncSpearSliderToSelected();
  renderSpearLabStats();
  if (jumpToView) {
    switchView("observatory");
    const canvas = $("spearWasmCanvas");
    if (canvas) canvas.scrollIntoView({ behavior: "smooth", block: "center" });
  } else if (state.view === "observatory") {
    requestAnimationFrame(renderSpearLabCanvas);
  }
}

/* ── View 4: Truth, Claims, Papers & Experiments ─────────────────────────── */

function renderTruthView() {
  const claims = Array.isArray(state.ecosystem.claims) ? state.ecosystem.claims : [];
  const papers = Array.isArray(state.ecosystem.papers?.papers) ? state.ecosystem.papers.papers : [];
  const experiments = Array.isArray(state.ecosystem.feed?.experiments) ? state.ecosystem.feed.experiments : [];

  // Honesty stacked bar + summary
  const barEl = $("truthHonestyBar");
  const sumEl = $("truthSummary");
  if (barEl && sumEl) {
    if (claims.length === 0) {
      barEl.innerHTML = "";
      sumEl.textContent = "Loading claim verification summary…";
    } else {
      const s = summarizeClaims(claims);
      const t = s.verdicts.TRUE || 0;
      const m = s.verdicts.MEASURED || 0;
      const f = s.verdicts.FALSE || 0;
      const u = s.verdicts.UNVERIFIABLE || 0;
      const segs = [
        { key: "TRUE", n: t, color: "var(--green)" },
        { key: "MEASURED", n: m, color: "var(--teal)" },
        { key: "FALSE", n: f, color: "var(--red)" },
        { key: "UNVERIFIABLE", n: u, color: "var(--amber)" },
      ];
      barEl.innerHTML = `<div style="display:flex;height:12px;gap:2px;border-radius:3px;overflow:hidden;background:var(--panel-2);border:1px solid var(--line);" role="img" aria-label="Claims verification breakdown">
        ${segs
          .filter((sg) => sg.n > 0)
          .map(
            (sg) =>
              `<span title="${esc(sg.key)}: ${fmtNum(sg.n)} (${((sg.n / s.total) * 100).toFixed(1)}%)" style="display:block;height:100%;width:${((sg.n / s.total) * 100).toFixed(2)}%;background:${sg.color};"></span>`
          )
          .join("")}
      </div>`;

      sumEl.innerHTML = `${segs
        .map(
          (sg) =>
            `<span style="display:inline-flex;align-items:center;gap:5px;"><span class="sw" style="background:${sg.color}"></span>${esc(sg.key)} <b style="color:var(--ink)">${fmtNum(sg.n)}</b></span>`
        )
        .join("")}<span>· <b style="color:var(--ink)">${(s.verifiedRatio * 100).toFixed(1)}%</b> verified</span><span>· ${fmtNum(papers.length)} papers · ${fmtNum(experiments.length)} experiments</span>`;
    }
  }

  // Claims verdict tabs & repo selector
  const vTabs = $("claimsVerdictTabs");
  if (vTabs) {
    const s = summarizeClaims(claims);
    const opts = [
      ["ALL", claims.length],
      ["TRUE", s.verdicts.TRUE || 0],
      ["MEASURED", s.verdicts.MEASURED || 0],
      ["FALSE", s.verdicts.FALSE || 0],
      ["UNVERIFIABLE", s.verdicts.UNVERIFIABLE || 0],
    ];
    vTabs.innerHTML = opts
      .map(([k, cnt]) => {
        const active = state.filters.claimsVerdict === k;
        return `<button type="button" class="chip${active ? " on" : ""}" data-verdict="${esc(k)}" aria-pressed="${active ? "true" : "false"}">${esc(k)} <span class="c">${fmtNum(cnt)}</span></button>`;
      })
      .join("");
  }

  const repoSel = $("claimsRepoSelect");
  if (repoSel) {
    const s = summarizeClaims(claims);
    const entries = Object.entries(s.byRepo).sort((a, b) => b[1] - a[1]);
    const current = state.filters.claimsRepo;
    repoSel.innerHTML =
      `<option value="all">All repos (${fmtNum(claims.length)})</option>` +
      entries
        .map(
          ([repo, cnt]) =>
            `<option value="${esc(repo)}"${current === repo ? " selected" : ""}>${esc(repo)} (${fmtNum(cnt)})</option>`
        )
        .join("");
  }

  renderClaimsList();
  renderPapersGrid();
  renderExpDomainTabs();
  renderExpList();
}

function renderClaimsList() {
  const listEl = $("claimsList");
  if (!listEl) return;
  const claims = Array.isArray(state.ecosystem.claims) ? state.ecosystem.claims : [];
  if (claims.length === 0) {
    setText("claimsCount", "");
    listEl.innerHTML = `<div class="empty">Loading audited claims…</div>`;
    return;
  }

  const v = state.filters.claimsVerdict;
  const repoFilter = state.filters.claimsRepo;
  const q = state.filters.claimsSearch.trim().toLowerCase();

  const filtered = claims.filter((c) => {
    const verdict = String(c?.verdict || "").toUpperCase();
    if (v !== "ALL" && verdict !== v) return false;
    if (repoFilter !== "all" && (c?.repo || "") !== repoFilter) return false;
    if (q) {
      const hay = `${c?.repo || ""} ${c?.file || ""} ${c?.text || ""} ${verdict}`.toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  });

  setText("claimsCount", `${fmtNum(filtered.length)} / ${fmtNum(claims.length)}`);

  if (filtered.length === 0) {
    listEl.innerHTML = `<div class="empty">No claims match current filters.</div>`;
    return;
  }

  const limit = state.filters.claimsShowAll ? filtered.length : CLAIMS_PAGE_LIMIT;
  const shown = filtered.slice(0, limit);

  const rowsHtml = shown
    .map((c) => {
      const verdict = String(c?.verdict || "UNKNOWN").toUpperCase();
      const bCls =
        verdict === "TRUE"
          ? "badge-ok"
          : verdict === "MEASURED"
          ? "badge-pages"
          : verdict === "FALSE"
          ? "badge-err"
          : "badge-warn";
      const fileRef = c?.file ? `${c.file}${c.line ? `#L${c.line}` : ""}` : "";
      const href = ghBlobUrl(c?.repo, c?.file, c?.line);
      return `<article class="claim-row">
        <div class="row-head">
          <span class="badge ${bCls}">${esc(verdict)}</span>
          <span class="badge">${esc(c?.repo || "unknown")}</span>
          ${fileRef ? `<a class="mono" style="font-size:0.68rem;color:var(--teal)" href="${href}" target="_blank" rel="noopener noreferrer">${esc(fileRef)} ↗</a>` : ""}
        </div>
        <div style="font-size:0.8rem;color:var(--ink-dim);word-break:break-word;">${esc(c?.text || "")}</div>
      </article>`;
    })
    .join("");

  const moreBtn =
    filtered.length > shown.length
      ? `<div style="padding:14px;text-align:center;"><button type="button" class="btn btn-sm" id="claimsShowAllBtn" data-show-all-claims="1">Show all ${fmtNum(filtered.length)} claims</button></div>`
      : "";

  listEl.innerHTML = rowsHtml + moreBtn;
}

function renderPapersGrid() {
  const grid = $("papersGrid");
  if (!grid) return;
  const papers = Array.isArray(state.ecosystem.papers?.papers) ? state.ecosystem.papers.papers : [];
  if (papers.length === 0) {
    grid.innerHTML = `<div class="empty">Loading research papers…</div>`;
    return;
  }

  grid.innerHTML = papers
    .map((p) => {
      const st = String(p?.status || "unknown").toLowerCase();
      const bCls = st === "measured" ? "badge-ok" : st === "blocked" ? "badge-err" : "badge-warn";
      const rawProg = Number(p?.progress) || 0;
      const pct = Math.max(0, Math.min(100, rawProg <= 1 ? Math.round(rawProg * 100) : Math.round(rawProg)));
      const evs = Array.isArray(p?.evidence) ? p.evidence : [];
      const blockedNote =
        p?.blocked && String(p.blocked).toLowerCase() !== "none" && !String(p.blocked).toLowerCase().startsWith("none ")
          ? `<div class="mono" style="font-size:0.68rem;color:#e68c82;">blocked: ${esc(p.blocked)}</div>`
          : "";
      return `<article class="paper-card">
        <div class="card-head">
          <span class="card-title">${esc(p?.id || "")}${p?.short ? ` · ${esc(p.short)}` : ""}</span>
          <span class="badge ${bCls}">${esc(st)}</span>
        </div>
        <div style="font-size:0.82rem;color:var(--ink);font-weight:500;">${esc(p?.title || "")}</div>
        ${p?.venue ? `<div class="card-meta"><span>${esc(p.venue)}</span><span>${pct}% complete</span></div>` : ""}
        <div style="height:5px;background:var(--bg-2);border:1px solid var(--line);border-radius:2px;overflow:hidden;">
          <span style="display:block;height:100%;width:${pct}%;background:${st === "measured" ? "var(--green)" : st === "blocked" ? "var(--red)" : "var(--amber)"};"></span>
        </div>
        ${evs.length > 0 ? `<ul style="padding-left:16px;font-size:0.74rem;color:var(--ink-dim);display:flex;flex-direction:column;gap:3px;">${evs.slice(0, 4).map((e) => `<li>${esc(typeof e === "string" ? e : JSON.stringify(e))}</li>`).join("")}</ul>` : ""}
        ${blockedNote}
      </article>`;
    })
    .join("");
}

function renderExpDomainTabs() {
  const wrap = $("expDomainTabs");
  if (!wrap) return;
  const experiments = Array.isArray(state.ecosystem.feed?.experiments) ? state.ecosystem.feed.experiments : [];
  const counts = new Map();
  for (const e of experiments) {
    const d = String(e?.domain || "other");
    counts.set(d, (counts.get(d) || 0) + 1);
  }
  const domains = [...counts.entries()].sort((a, b) => b[1] - a[1]);
  const tabs = [["all", experiments.length], ...domains];
  wrap.innerHTML = tabs
    .map(([d, cnt]) => {
      const active = state.filters.expDomain === d;
      return `<button type="button" class="chip${active ? " on" : ""}" data-domain="${esc(d)}" aria-pressed="${active ? "true" : "false"}">${esc(d === "all" ? "All" : d)} <span class="c">${fmtNum(cnt)}</span></button>`;
    })
    .join("");
}

function renderExpList() {
  const el = $("expList");
  if (!el) return;
  const experiments = Array.isArray(state.ecosystem.feed?.experiments) ? state.ecosystem.feed.experiments : [];
  if (experiments.length === 0) {
    el.innerHTML = `<div class="empty">Loading experiment feed…</div>`;
    return;
  }

  const dom = state.filters.expDomain;
  const q = state.filters.expSearch.trim().toLowerCase();
  const filtered = experiments.filter((e) => {
    if (dom !== "all" && (e?.domain || "other") !== dom) return false;
    if (q) {
      const hay = `${e?.id || ""} ${e?.title || ""} ${e?.domain || ""} ${e?.metric || ""} ${e?.detail || ""}`.toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  });

  if (filtered.length === 0) {
    el.innerHTML = `<div class="empty">No experiments match current filters.</div>`;
    return;
  }

  el.innerHTML = filtered
    .slice(0, 120)
    .map((e) => {
      const reportHref = e?.report ? ghBlobUrl("experiments", `docs/${String(e.report).replace(/^docs\//, "")}`, 0) : null;
      return `<article class="exp-row">
        <div class="row-head">
          <span class="mono" style="font-size:0.72rem;color:var(--amber-hi);font-weight:600;">${esc(e?.id || "")}</span>
          <span class="badge badge-pages">${esc(e?.domain || "other")}</span>
          <span class="badge badge-ok">${esc(e?.status || "done")}</span>
          ${e?.date ? `<span class="when">${esc(e.date)}</span>` : ""}
        </div>
        <div style="font-size:0.82rem;color:var(--ink);">${esc(e?.title || "")}</div>
        <div class="card-meta">
          ${e?.metric ? `<span style="color:var(--teal)">${esc(e.metric)}</span>` : ""}
          ${reportHref ? `<a href="${reportHref}" target="_blank" rel="noopener noreferrer">report ↗</a>` : ""}
        </div>
      </article>`;
    })
    .join("");
}

/* ── View 5: SPEAR Pareto Kernels ────────────────────────────────────────── */

function getFilteredKernels() {
  const kernels = getSpearKernels();
  const wasmIds = getSpearWasmIdSet();
  const f = state.filters.kernelFilter;
  const q = state.filters.kernelSearch.trim().toLowerCase();

  return kernels
    .filter((k) => {
      if (f === "l5" && k.l !== 5) return false;
      if (f === "fast" && !k.ff) return false;
      if (f === "wasm" && !wasmIds.has(k.i)) return false;
      if (q) {
        const hay = `${k.i || ""} ${k.t || ""} ${k.f || ""} ${k.ff || ""}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    })
    .sort((a, b) => {
      const ld = (Number(b.l) || 0) - (Number(a.l) || 0);
      if (ld !== 0) return ld;
      const am = Number.isFinite(a.m) ? a.m : Infinity;
      const bm = Number.isFinite(b.m) ? b.m : Infinity;
      return am - bm;
    });
}

function renderKernelFilterTabs() {
  const wrap = $("kernelFilterTabs");
  if (!wrap) return;
  const kernels = getSpearKernels();
  const wasmIds = getSpearWasmIdSet();
  const tabs = [
    ["all", "All", kernels.length],
    ["l5", "L5 Exact", kernels.filter((k) => k.l === 5).length],
    ["fast", "Fast Slot", kernels.filter((k) => Boolean(k.ff)).length],
    ["wasm", "WASM Live", kernels.filter((k) => wasmIds.has(k.i)).length],
  ];
  wrap.innerHTML = tabs
    .map(([key, label, cnt]) => {
      const active = state.filters.kernelFilter === key;
      return `<button type="button" class="chip${active ? " on" : ""}" data-kfilter="${esc(key)}" aria-pressed="${active ? "true" : "false"}">${esc(label)} <span class="c">${fmtNum(cnt)}</span></button>`;
    })
    .join("");
}

function renderKernelTable() {
  const body = $("kernelTableBody");
  if (!body) return;

  renderKernelFilterTabs();
  const filtered = getFilteredKernels();
  const all = getSpearKernels();
  const wasmIds = getSpearWasmIdSet();

  setText("kernelCount", `${fmtNum(filtered.length)} / ${fmtNum(all.length)}`);

  if (all.length === 0) {
    body.innerHTML = `<tr><td colspan="6" class="empty">SPEAR kernel catalog not loaded.</td></tr>`;
    return;
  }

  if (filtered.length === 0) {
    body.innerHTML = `<tr><td colspan="6" class="empty">No kernels match current filter.</td></tr>`;
    return;
  }

  body.innerHTML = filtered
    .map((k) => {
      const lvl = Number(k.l ?? 0);
      const lvlCls = lvl === 5 ? "badge-ok" : lvl >= 3 ? "badge-warn" : "";
      const hasWasm = wasmIds.has(k.i);
      const isSelected = state.selectedKernelId === k.i;
      const fastHtml = k.ff
        ? `<span class="badge badge-core">${k.fs != null ? `${esc(k.fs)} u` : "fast"}</span><div style="font-size:0.65rem;color:var(--ink-faint);margin-top:2px;">MSE ${esc(fmtMse(k.fm))}</div>`
        : `<span style="color:var(--ink-faint)">—</span>`;
      const formula = String(k.f || "");
      const formulaShort = formula.length > 96 ? formula.slice(0, 96) + "…" : formula;

      return `<tr data-kernel-row="${esc(k.i)}" class="${isSelected ? "selected" : ""}">
        <td>
          <div style="color:var(--amber-hi);font-weight:500;">${esc(k.i)}</div>
          <div style="font-size:0.66rem;color:var(--ink-faint);">${esc(k.t || "")}</div>
        </td>
        <td><span class="badge ${lvlCls}">L${esc(lvl)}</span></td>
        <td class="num">${k.fc != null ? `${fmtNum(k.fc)} u` : "—"}</td>
        <td class="num">${esc(fmtMse(k.m))}</td>
        <td>${fastHtml}</td>
        <td>
          <div style="font-size:0.67rem;color:var(--ink-dim);word-break:break-word;margin-bottom:5px;" title="${esc(formula)}">${esc(formulaShort)}</div>
          <div style="display:flex;gap:5px;flex-wrap:wrap;">
            ${formula ? `<button type="button" class="btn btn-sm" data-copy-formula="${esc(k.i)}">Copy</button>` : ""}
            ${hasWasm ? `<button type="button" class="btn btn-sm btn-teal" data-run-wasm="${esc(k.i)}">Run WASM ↗</button>` : ""}
          </div>
        </td>
      </tr>`;
    })
    .join("");
}

function renderParetoCanvas() {
  const canvas = $("paretoCanvas");
  if (!canvas) return;
  const kernels = getFilteredKernels();
  renderParetoScatterCanvas(canvas, kernels, {
    selectedId: state.selectedKernelId,
    onSelect: (k) => {
      state.selectedKernelId = k.i;
      renderKernelTable();
      const row = document.querySelector(`[data-kernel-row="${CSS.escape(k.i)}"]`);
      if (row) row.scrollIntoView({ behavior: "smooth", block: "center" });
    },
  });
}

function renderKernelsView() {
  renderKernelTable();
  if (state.view === "kernels") {
    requestAnimationFrame(renderParetoCanvas);
  }
}

/* ── Repo Inspector Drawer ───────────────────────────────────────────────── */

function openRepoDrawer(fullName) {
  const drawer = $("repoDrawer");
  const backdrop = $("repoDrawerBackdrop");
  if (!drawer || !backdrop) return;

  const repo = findRepo(fullName);
  const resolvedName = repo?.full_name || fullName;
  state.drawerRepoFullName = resolvedName;

  setText("repoDrawerTitle", resolvedName);
  drawer.classList.add("open");
  drawer.setAttribute("aria-hidden", "false");
  backdrop.classList.add("open");
  backdrop.setAttribute("aria-hidden", "false");

  renderRepoDrawerBody(resolvedName, repo);
  renderRepoList();
}

function closeRepoDrawer() {
  const drawer = $("repoDrawer");
  const backdrop = $("repoDrawerBackdrop");
  state.drawerRepoFullName = null;
  if (drawer) {
    drawer.classList.remove("open");
    drawer.setAttribute("aria-hidden", "true");
  }
  if (backdrop) {
    backdrop.classList.remove("open");
    backdrop.setAttribute("aria-hidden", "true");
  }
  renderRepoList();
}

function renderRepoDrawerBody(fullName, repo) {
  const body = $("repoDrawerBody");
  if (!body) return;

  const core = getCoreMetaMap().get(normId(fullName));
  const pUrl = pagesUrlForRepo(repo);
  const topics = Array.isArray(repo?.topics) ? repo.topics : [];
  const recentEvents = state.events.filter((e) => (e.repo?.name || "").toLowerCase() === fullName.toLowerCase()).slice(0, 8);
  const ciState = state.ciCache.get(fullName);

  let ciHtml = `<button type="button" class="btn btn-sm btn-teal" data-load-ci="${esc(fullName)}">↻ Load CI Runs</button>`;
  if (ciState?.loading) {
    ciHtml = `<div class="mono" style="font-size:0.72rem;color:var(--ink-dim);">Fetching GitHub Actions workflow runs…</div>`;
  } else if (ciState?.error) {
    ciHtml = `<div class="mono" style="font-size:0.72rem;color:#e68c82;">${esc(ciState.error)}</div><div style="margin-top:8px;"><button type="button" class="btn btn-sm" data-load-ci="${esc(fullName)}">Retry</button></div>`;
  } else if (ciState && Array.isArray(ciState.runs)) {
    if (ciState.runs.length === 0) {
      ciHtml = `<div class="mono" style="font-size:0.72rem;color:var(--ink-faint);">No workflow runs found for this repository.</div>`;
    } else {
      ciHtml =
        `<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;"><span class="mono" style="font-size:0.68rem;color:var(--ink-faint);">${fmtNum(ciState.runs.length)} of ${fmtNum(ciState.totalCount)} runs</span><button type="button" class="btn btn-sm" data-load-ci="${esc(fullName)}">↻ Refresh</button></div>` +
        ciState.runs
          .map((run) => {
            const conc = run.conclusion || run.status || "unknown";
            const cls = conc === "success" ? "badge-ok" : conc === "failure" || conc === "cancelled" ? "badge-err" : "badge-warn";
            const sha = String(run.head_sha || "").slice(0, 7);
            return `<div class="ci-run">
              <span class="badge ${cls}">${esc(conc)}</span>
              <a href="${safeUrl(run.html_url)}" target="_blank" rel="noopener noreferrer" style="color:var(--ink);overflow:hidden;text-overflow:ellipsis;white-space:nowrap;flex:1;">${esc(run.name || "workflow")}</a>
              <span style="color:var(--teal);">${esc(run.head_branch || "")}</span>
              ${sha ? `<span style="color:var(--ink-faint);">${esc(sha)}</span>` : ""}
              <span style="color:var(--ink-faint);">${esc(ago(run.created_at))}</span>
            </div>`;
          })
          .join("");
    }
  }

  body.innerHTML = `<div class="drawer-section">
      <h3>Overview</h3>
      ${repo?.description ? `<p style="font-size:0.82rem;color:var(--ink-dim);margin-bottom:10px;">${esc(repo.description)}</p>` : ""}
      <div class="card-meta" style="font-size:0.72rem;gap:10px 14px;margin-bottom:10px;">
        <span>lang: <b style="color:var(--teal)">${esc(repo?.language || core?.primary_language || "—")}</b></span>
        <span>★ <b style="color:var(--ink)">${repo ? fmtNum(repo.stargazers_count) : "—"}</b></span>
        <span>forks: <b style="color:var(--ink)">${repo ? fmtNum(repo.forks_count) : "—"}</b></span>
        <span>issues: <b style="color:var(--ink)">${repo ? fmtNum(repo.open_issues_count) : "—"}</b></span>
        <span>size: <b style="color:var(--ink)">${repo ? `${fmtNum(repo.size)} KB` : "—"}</b></span>
        <span>branch: <b style="color:var(--ink)">${esc(repo?.default_branch || "main")}</b></span>
        <span>license: <b style="color:var(--ink)">${esc(repo?.license?.spdx_id || "—")}</b></span>
      </div>
      ${repo ? `<div class="mono" style="font-size:0.68rem;color:var(--ink-faint);margin-bottom:10px;">created ${esc(fmtDate(repo.created_at))} · pushed ${esc(fmtDate(repo.pushed_at))}</div>` : ""}
      ${topics.length > 0 ? `<div class="repo-badges" style="margin-bottom:10px;">${topics.map((t) => `<span class="badge">${esc(t)}</span>`).join("")}</div>` : ""}
      <div style="display:flex;gap:8px;flex-wrap:wrap;">
        <a class="btn btn-sm btn-primary" href="${ghRepoUrl(fullName)}" target="_blank" rel="noopener noreferrer">Open GitHub ↗</a>
        <button type="button" class="btn btn-sm" data-filter-feed-jump="${esc(fullName)}">Filter Feed</button>
        ${pUrl ? `<a class="btn btn-sm btn-teal" href="${pUrl}" target="_blank" rel="noopener noreferrer">Open Pages ↗</a>` : ""}
      </div>
    </div>
    ${
      core
        ? `<div class="drawer-section">
            <h3>Ecosystem Role</h3>
            <div class="repo-badges" style="margin-bottom:8px;">
              ${core.synergy_pillar ? `<span class="badge badge-core">${esc(core.synergy_pillar)}</span>` : ""}
              ${core.status ? `<span class="badge badge-ok">${esc(core.status)}</span>` : ""}
            </div>
            ${core.role ? `<p style="font-size:0.78rem;color:var(--ink-dim);margin-bottom:6px;">${esc(core.role)}</p>` : ""}
            ${core.xeno_integration_target ? `<div class="mono" style="font-size:0.7rem;color:var(--teal);">target: ${esc(core.xeno_integration_target)}</div>` : ""}
          </div>`
        : ""
    }
    <div class="drawer-section">
      <h3>GitHub Actions CI Runs (on-demand)</h3>
      ${ciHtml}
    </div>
    <div class="drawer-section">
      <h3>Recent Feed Events (${fmtNum(recentEvents.length)})</h3>
      ${
        recentEvents.length === 0
          ? `<div class="mono" style="font-size:0.72rem;color:var(--ink-faint);">No cached events for this repository in current stream.</div>`
          : recentEvents
              .map(
                (ev) => `<div class="ci-run">
                  <span class="badge">${esc(EVENT_LABEL[ev.type] || ev.type)}</span>
                  <span style="flex:1;color:var(--ink-dim);overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">${esc(eventText(ev))}</span>
                  <span style="color:var(--ink-faint);">${esc(ago(ev.created_at))}</span>
                </div>`
              )
              .join("")
      }
    </div>`;
}

async function loadCiRunsForDrawer(fullName) {
  state.ciCache.set(fullName, { loading: true, runs: null, totalCount: 0, error: null });
  if (state.drawerRepoFullName === fullName) {
    renderRepoDrawerBody(fullName, findRepo(fullName));
  }
  try {
    const res = await fetchWorkflowRuns(fullName, 8);
    state.ciCache.set(fullName, { loading: false, runs: res.runs, totalCount: res.totalCount, error: null });
    updateRateUI();
  } catch (err) {
    state.ciCache.set(fullName, { loading: false, runs: null, totalCount: 0, error: err?.message || "Failed to load CI runs" });
  }
  if (state.drawerRepoFullName === fullName) {
    renderRepoDrawerBody(fullName, findRepo(fullName));
  }
}

/* ── PAT Modal ───────────────────────────────────────────────────────────── */

function maskToken(tok) {
  if (!tok) return "No token configured (60 req/h unauthenticated).";
  if (tok.length <= 10) return "Token active (stored locally).";
  return `Active: ${tok.slice(0, 6)}…${tok.slice(-4)} (5,000 req/h budget).`;
}

function openPatModal() {
  const modal = $("patModal");
  if (!modal) return;
  modal.classList.add("open");
  modal.setAttribute("aria-hidden", "false");
  const input = $("patInput");
  if (input) {
    input.value = "";
    input.focus();
  }
  setText("patStatus", maskToken(getToken()));
}

function closePatModal() {
  const modal = $("patModal");
  if (!modal) return;
  modal.classList.remove("open");
  modal.setAttribute("aria-hidden", "true");
}

/* ── Command Palette Modal ───────────────────────────────────────────────── */

function buildCommandItems(query) {
  const q = String(query || "").trim().toLowerCase();
  const items = [];

  for (const v of VIEWS) {
    const meta = VIEW_META[v];
    items.push({
      kind: "View",
      title: `Switch to ${meta.label}`,
      sub: meta.desc,
      kbd: meta.key,
      run: () => switchView(v),
    });
  }

  items.push(
    {
      kind: "Action",
      title: "Refresh Feed & Repositories",
      sub: "Force conditional fetch from GitHub API",
      kbd: "r",
      run: () => refreshAll({ force: true }),
    },
    {
      kind: "Action",
      title: state.paused ? "Resume Live Polling" : "Pause Live Polling",
      sub: "Toggle automatic background refresh",
      kbd: "p",
      run: () => togglePause(),
    },
    {
      kind: "Action",
      title: "Probe 17 GitHub Pages Sites",
      sub: "Run live HTTP HEAD/GET availability checks",
      run: () => {
        switchView("observatory");
        runProbePages();
      },
    },
    {
      kind: "Action",
      title: "Verify 5 Deployed WASM32 Modules",
      sub: "Check zero-import & ABI 0x00040101 live",
      run: () => {
        switchView("observatory");
        runVerifyWasm();
      },
    },
    {
      kind: "Action",
      title: "Export Visible Feed as JSON",
      sub: "Download pulse-feed-export.json",
      run: () => exportFilteredFeedJson(),
    },
    {
      kind: "Action",
      title: "Configure GitHub PAT",
      sub: "Optional localStorage token for 5,000 req/h",
      run: () => openPatModal(),
    }
  );

  const coreMap = getCoreMetaMap();
  for (const c of coreMap.values()) {
    const fn = c.repo || `${USER}/${c.id}`;
    items.push({
      kind: "Core",
      title: fn,
      sub: c.role || c.synergy_pillar || "Core repository",
      run: () => openRepoDrawer(fn),
    });
  }

  const coreSet = new Set([...coreMap.values()].map((c) => normId(c.repo || c.id)));
  for (const r of state.repos) {
    if (coreSet.has(normId(r.name || r.full_name))) continue;
    items.push({
      kind: "Repo",
      title: r.full_name || `${USER}/${r.name}`,
      sub: r.description || r.language || "",
      run: () => openRepoDrawer(r.full_name || `${USER}/${r.name}`),
    });
  }

  const wasmIds = getSpearWasmIdSet();
  for (const k of getSpearKernels()) {
    const hasWasm = wasmIds.has(k.i);
    items.push({
      kind: hasWasm ? "WASM" : "Kernel",
      title: k.i,
      sub: k.t || `L${k.l ?? "?"} · MSE ${fmtMse(k.m)}`,
      run: () => {
        if (hasWasm) {
          selectSpearWasmModule(k.i, { jumpToView: true });
        } else {
          state.selectedKernelId = k.i;
          switchView("kernels");
          renderKernelTable();
          setTimeout(() => {
            const row = document.querySelector(`[data-kernel-row="${CSS.escape(k.i)}"]`);
            if (row) row.scrollIntoView({ behavior: "smooth", block: "center" });
          }, 60);
        }
      },
    });
  }

  if (!q) return items.slice(0, 40);

  const scored = [];
  for (const item of items) {
    const hay = `${item.kind} ${item.title} ${item.sub}`.toLowerCase();
    const tLow = item.title.toLowerCase();
    let score = 0;
    if (tLow === q) score = 100;
    else if (tLow.startsWith(q)) score = 70;
    else if (tLow.includes(q)) score = 45;
    else if (hay.includes(q)) score = 20;
    else {
      // Lightweight subsequence fuzzy match against title.
      let ti = 0;
      for (let i = 0; i < q.length; i++) {
        ti = tLow.indexOf(q[i], ti);
        if (ti === -1) {
          ti = -1;
          break;
        }
        ti++;
      }
      if (ti !== -1) score = 10;
    }
    if (score > 0) scored.push({ item, score });
  }

  scored.sort((a, b) => b.score - a.score || a.item.title.localeCompare(b.item.title));
  return scored.slice(0, 40).map((s) => s.item);
}

function renderCmdList() {
  const listEl = $("cmdList");
  if (!listEl) return;
  if (state.cmdItems.length === 0) {
    listEl.innerHTML = `<div class="empty" style="padding:18px;">No matching commands, repos, or kernels.</div>`;
    return;
  }
  state.cmdActiveIndex = Math.max(0, Math.min(state.cmdActiveIndex, state.cmdItems.length - 1));
  listEl.innerHTML = state.cmdItems
    .map((item, idx) => {
      const active = idx === state.cmdActiveIndex;
      return `<button type="button" class="cmd-item${active ? " active" : ""}" role="option" aria-selected="${active ? "true" : "false"}" data-cmd-idx="${idx}">
        <span style="display:flex;align-items:center;gap:8px;min-width:0;overflow:hidden;">
          <span class="badge" style="flex-shrink:0;">${esc(item.kind)}</span>
          <span style="color:var(--ink);white-space:nowrap;">${esc(item.title)}</span>
          ${item.sub ? `<span style="color:var(--ink-faint);font-size:0.68rem;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">${esc(item.sub)}</span>` : ""}
        </span>
        ${item.kbd ? `<kbd style="font-size:0.64rem;padding:1px 5px;border:1px solid var(--line);border-radius:2px;color:var(--ink-faint);">${esc(item.kbd)}</kbd>` : ""}
      </button>`;
    })
    .join("");
  const activeEl = listEl.querySelector(`.cmd-item[data-cmd-idx="${state.cmdActiveIndex}"]`);
  if (activeEl) activeEl.scrollIntoView({ block: "nearest" });
}

function openCmdModal() {
  const modal = $("cmdModal");
  if (!modal) return;
  closePatModal();
  modal.classList.add("open");
  modal.setAttribute("aria-hidden", "false");
  const input = $("cmdInput");
  if (input) {
    input.value = "";
    input.focus();
  }
  state.cmdItems = buildCommandItems("");
  state.cmdActiveIndex = 0;
  renderCmdList();
}

function closeCmdModal() {
  const modal = $("cmdModal");
  if (!modal) return;
  modal.classList.remove("open");
  modal.setAttribute("aria-hidden", "true");
}

function runCmdItem(idx) {
  const item = state.cmdItems[idx];
  if (!item) return;
  closeCmdModal();
  item.run();
}

/* ── Polling & Data Loading ──────────────────────────────────────────────── */

async function loadFeed({ force = false } = {}) {
  if (state.feedInFlight) return;
  state.feedInFlight = true;
  try {
    const res = await fetchUserEvents({ force });
    state.userEvents = res.events;
    state.eventsTs = res.ts;
    if (getToken() && state.repos.length > 0) {
      const repoEv = await fetchRepoEvents(state.repos, { slotCount: 6, force });
      state.repoEventsMap = { ...state.repoEventsMap, ...repoEv.eventsByRepo };
    }
    recomputeMergedEvents();
    if (res.error) {
      state.cacheSource = "partial";
      showBanner(`Using cached event feed: ${res.error}`, "warn");
      updateLiveStatus(state.paused ? "paused" : "cached");
    } else {
      state.cacheSource = res.fromCache && res.notModified ? "live" : res.fromCache ? "cached" : "live";
      clearBanner();
      updateLiveStatus(state.paused ? "paused" : "live");
    }
  } catch (err) {
    if (state.events.length > 0) {
      state.cacheSource = "cached";
      updateLiveStatus(state.paused ? "paused" : "cached");
      showBanner(`Live feed unavailable (showing cached): ${err?.message || err}`, "warn");
    } else {
      updateLiveStatus("offline");
      showBanner(`Failed to fetch GitHub events: ${err?.message || err}`, "err");
    }
  } finally {
    state.feedInFlight = false;
    updateRateUI();
    updateCacheBadge();
    updateKPIs();
    renderPulseTelemetry();
    renderLangBarSafe();
    renderFeedList();
    renderRepoList();
    if (state.view === "ecosystem") renderEcosystemView();
  }
}

async function loadRepos({ force = false } = {}) {
  if (state.repoInFlight) return;
  state.repoInFlight = true;
  try {
    const res = await fetchAllRepos({ force });
    state.repos = res.repos;
    state.reposTs = res.ts;
    if (res.error) {
      showBanner(`Partial repository refresh (using cache): ${res.error}`, "warn");
    } else if (state.cacheSource !== "partial") {
      state.cacheSource = "live";
    }
  } catch (err) {
    if (state.repos.length === 0) {
      showBanner(`Failed to load repositories: ${err?.message || err}`, "err");
    } else {
      showBanner(`Repository refresh failed (showing cache): ${err?.message || err}`, "warn");
    }
  } finally {
    state.repoInFlight = false;
    updateRateUI();
    updateCacheBadge();
    updateKPIs();
    renderLangBarSafe();
    renderRepoList();
    renderEcosystemView();
  }
}

async function loadEcosystem({ force = false } = {}) {
  try {
    const eco = await fetchEcosystemData({ force });
    state.ecosystem = {
      status: eco.status || state.ecosystem.status,
      claims: eco.claims || state.ecosystem.claims,
      manifest: eco.manifest || state.ecosystem.manifest,
      feed: eco.feed || state.ecosystem.feed,
      papers: eco.papers || state.ecosystem.papers,
      activity: eco.activity || state.ecosystem.activity,
      fetchedAt: eco.fetchedAt,
      errors: eco.errors || {},
    };
  } catch {
    // Cached ecosystem data remains intact if fetch fails completely.
  } finally {
    updateKPIs();
    renderRepoList();
    renderEcosystemView();
    renderTruthView();
  }
}

async function refreshAll({ force = false } = {}) {
  const btn = $("refreshBtn");
  if (btn) btn.disabled = true;
  try {
    await Promise.all([loadFeed({ force }), loadRepos({ force }), loadEcosystem({ force })]);
    scheduleNextPolls();
  } finally {
    if (btn) btn.disabled = false;
  }
}

function scheduleNextPolls() {
  clearTimeout(state.feedTimer);
  clearTimeout(state.repoTimer);
  if (state.paused || document.hidden) {
    state.nextFeedAt = 0;
    state.nextRepoAt = 0;
    updateCountdownUI();
    return;
  }
  const fDelay = feedPollMs();
  const rDelay = repoPollMs();
  state.nextFeedAt = Date.now() + fDelay;
  state.nextRepoAt = Date.now() + rDelay;
  state.feedTimer = setTimeout(async () => {
    await loadFeed({ force: false });
    scheduleNextPolls();
  }, fDelay);
  state.repoTimer = setTimeout(async () => {
    await loadRepos({ force: false });
  }, rDelay);
  updateCountdownUI();
}

function togglePause() {
  state.paused = !state.paused;
  const btn = $("pauseBtn");
  if (btn) btn.textContent = state.paused ? "▶ Resume" : "⏸ Pause";
  updateLiveStatus(state.paused ? "paused" : state.cacheSource === "live" ? "live" : "cached");
  scheduleNextPolls();
}

/* ── Event Binding ───────────────────────────────────────────────────────── */

function bindEvents() {
  // View switcher tabs
  const viewTabs = $("viewTabs");
  if (viewTabs) {
    viewTabs.addEventListener("click", (ev) => {
      const btn = ev.target.closest(".tab-btn[data-view]");
      if (!btn) return;
      switchView(btn.getAttribute("data-view"));
    });
  }

  // Clickable KPI cards
  document.addEventListener("click", (ev) => {
    const kpi = ev.target.closest("[data-kpi-view]");
    if (kpi) {
      switchView(kpi.getAttribute("data-kpi-view"));
      return;
    }

    if (ev.target.closest("[data-dismiss-banner]")) {
      clearBanner();
      return;
    }

    const filterJump = ev.target.closest("[data-filter-feed-jump]");
    if (filterJump) {
      const repoName = filterJump.getAttribute("data-filter-feed-jump");
      state.filters.repo = repoName || "";
      closeRepoDrawer();
      switchView("pulse");
      renderFeedList();
      renderRepoList();
      syncUrl();
      return;
    }

    const filterOnly = ev.target.closest("[data-filter-repo]");
    if (filterOnly) {
      const repoName = filterOnly.getAttribute("data-filter-repo");
      state.filters.repo = state.filters.repo === repoName ? "" : repoName;
      renderFeedList();
      renderRepoList();
      syncUrl();
      return;
    }

    if (ev.target.closest("[data-clear-repo]")) {
      state.filters.repo = "";
      renderFeedList();
      renderRepoList();
      syncUrl();
      return;
    }

    const openRepoBtn = ev.target.closest("[data-open-repo]");
    if (openRepoBtn) {
      const repoName = openRepoBtn.getAttribute("data-open-repo");
      if (ev.shiftKey && openRepoBtn.classList.contains("repo")) {
        state.filters.repo = state.filters.repo === repoName ? "" : repoName;
        renderFeedList();
        renderRepoList();
        syncUrl();
      } else if (repoName) {
        openRepoDrawer(repoName);
      }
      return;
    }

    const loadCiBtn = ev.target.closest("[data-load-ci]");
    if (loadCiBtn) {
      const fn = loadCiBtn.getAttribute("data-load-ci");
      if (fn) loadCiRunsForDrawer(fn);
      return;
    }

    const cmpBtn = ev.target.closest("button.cmp[data-cmp-repo]");
    if (cmpBtn) {
      const repo = cmpBtn.getAttribute("data-cmp-repo");
      const before = cmpBtn.getAttribute("data-cmp-before");
      const head = cmpBtn.getAttribute("data-cmp-head");
      const key = `${repo}:${before}:${head}`;
      const existing = state.expandedCompare.get(key);
      if (existing?.open) {
        existing.open = false;
        renderFeedList();
        return;
      }
      if (existing?.data) {
        existing.open = true;
        renderFeedList();
        return;
      }
      state.expandedCompare.set(key, { open: true, loading: true, data: null, error: null });
      renderFeedList();
      fetchCompare(repo, before, head)
        .then((data) => {
          state.expandedCompare.set(key, { open: true, loading: false, data, error: null });
          updateRateUI();
          renderFeedList();
        })
        .catch((err) => {
          state.expandedCompare.set(key, { open: true, loading: false, data: null, error: err?.message || "Compare failed" });
          renderFeedList();
        });
      return;
    }

    if (ev.target.closest("[data-show-all-claims]")) {
      state.filters.claimsShowAll = true;
      renderClaimsList();
      return;
    }

    const copyBtn = ev.target.closest("[data-copy-formula]");
    if (copyBtn) {
      const id = copyBtn.getAttribute("data-copy-formula");
      const k = getSpearKernels().find((item) => item.i === id);
      if (k?.f && navigator.clipboard?.writeText) {
        navigator.clipboard
          .writeText(k.f)
          .then(() => {
            copyBtn.textContent = "Copied";
            setTimeout(() => {
              copyBtn.textContent = "Copy";
            }, 1400);
          })
          .catch(() => {});
      }
      return;
    }

    const runWasmBtn = ev.target.closest("[data-run-wasm]");
    if (runWasmBtn) {
      const id = runWasmBtn.getAttribute("data-run-wasm");
      if (id) selectSpearWasmModule(id, { jumpToView: true });
      return;
    }

    const cmdIdxBtn = ev.target.closest("[data-cmd-idx]");
    if (cmdIdxBtn) {
      runCmdItem(Number(cmdIdxBtn.getAttribute("data-cmd-idx")));
    }
  });

  // Top controls
  $("refreshBtn")?.addEventListener("click", () => refreshAll({ force: true }));
  $("pauseBtn")?.addEventListener("click", togglePause);
  $("patBtn")?.addEventListener("click", openPatModal);
  $("cmdKBtn")?.addEventListener("click", openCmdModal);
  $("exportFeedBtn")?.addEventListener("click", exportFilteredFeedJson);

  // Breakdown chips filter feed by kind
  $("breakdown")?.addEventListener("click", (ev) => {
    const btn = ev.target.closest("[data-kind]");
    if (!btn) return;
    const k = btn.getAttribute("data-kind");
    state.filters.type = state.filters.type === k ? "all" : k;
    renderBreakdown();
    renderFeedList();
    syncUrl();
  });

  // Feed type chips
  $("typeChips")?.addEventListener("click", (ev) => {
    const btn = ev.target.closest("[data-type]");
    if (!btn) return;
    state.filters.type = btn.getAttribute("data-type") || "all";
    renderBreakdown();
    renderFeedList();
    syncUrl();
  });

  // Feed search
  $("feedSearch")?.addEventListener("input", (ev) => {
    state.filters.q = ev.target.value || "";
    renderFeedList();
    syncUrl();
  });

  // Repo filters & sort
  $("repoQuickFilters")?.addEventListener("click", (ev) => {
    const btn = ev.target.closest("[data-filter]");
    if (!btn) return;
    state.filters.repoQuick = btn.getAttribute("data-filter") || "all";
    renderRepoList();
  });
  $("repoSort")?.addEventListener("change", (ev) => {
    state.filters.repoSort = ev.target.value || "pushed";
    renderRepoList();
  });
  $("repoSearch")?.addEventListener("input", (ev) => {
    state.filters.repoSearch = ev.target.value || "";
    renderRepoList();
  });

  // Observatory probes
  $("probePagesBtn")?.addEventListener("click", runProbePages);
  $("verifyWasmBtn")?.addEventListener("click", runVerifyWasm);

  // SPEAR WASM Lab controls
  $("spearWasmSelect")?.addEventListener("change", (ev) => {
    selectSpearWasmModule(ev.target.value);
  });
  $("spearWasmX")?.addEventListener("input", (ev) => {
    const x = Number(ev.target.value);
    setText("spearWasmXVal", fmtScalar(x));
    renderSpearLabStats();
    renderSpearLabCanvas();
  });
  $("spearWasmBenchBtn")?.addEventListener("click", () => {
    if (!state.selectedSpearWasmId) return;
    const btn = $("spearWasmBenchBtn");
    if (btn) btn.disabled = true;
    try {
      state.spearBench = benchSpearWasm(state.selectedSpearWasmId, 100000);
      renderSpearLabStats();
    } finally {
      if (btn) btn.disabled = false;
    }
  });

  // Truth view controls
  $("claimsVerdictTabs")?.addEventListener("click", (ev) => {
    const btn = ev.target.closest("[data-verdict]");
    if (!btn) return;
    state.filters.claimsVerdict = btn.getAttribute("data-verdict") || "ALL";
    state.filters.claimsShowAll = false;
    renderTruthView();
  });
  $("claimsRepoSelect")?.addEventListener("change", (ev) => {
    state.filters.claimsRepo = ev.target.value || "all";
    state.filters.claimsShowAll = false;
    renderClaimsList();
  });
  $("claimsSearch")?.addEventListener("input", (ev) => {
    state.filters.claimsSearch = ev.target.value || "";
    state.filters.claimsShowAll = false;
    renderClaimsList();
  });
  $("expDomainTabs")?.addEventListener("click", (ev) => {
    const btn = ev.target.closest("[data-domain]");
    if (!btn) return;
    state.filters.expDomain = btn.getAttribute("data-domain") || "all";
    renderExpDomainTabs();
    renderExpList();
  });
  $("expSearch")?.addEventListener("input", (ev) => {
    state.filters.expSearch = ev.target.value || "";
    renderExpList();
  });

  // Kernels view controls
  $("kernelFilterTabs")?.addEventListener("click", (ev) => {
    const btn = ev.target.closest("[data-kfilter]");
    if (!btn) return;
    state.filters.kernelFilter = btn.getAttribute("data-kfilter") || "all";
    renderKernelsView();
  });
  $("kernelSearch")?.addEventListener("input", (ev) => {
    state.filters.kernelSearch = ev.target.value || "";
    renderKernelsView();
  });

  // Drawer controls
  $("repoDrawerClose")?.addEventListener("click", closeRepoDrawer);
  $("repoDrawerBackdrop")?.addEventListener("click", closeRepoDrawer);

  // PAT modal controls
  $("patCloseBtn")?.addEventListener("click", closePatModal);
  $("patModal")?.querySelector(".modal-backdrop")?.addEventListener("click", closePatModal);
  $("patSaveBtn")?.addEventListener("click", () => {
    const input = $("patInput");
    const val = input ? input.value.trim() : "";
    if (val) setToken(val);
    setText("patStatus", maskToken(getToken()));
    updateRateUI();
    closePatModal();
    refreshAll({ force: true });
  });
  $("patClearBtn")?.addEventListener("click", () => {
    setToken("");
    const input = $("patInput");
    if (input) input.value = "";
    setText("patStatus", maskToken(""));
    updateRateUI();
    scheduleNextPolls();
  });

  // Command palette modal controls
  $("cmdCloseBtn")?.addEventListener("click", closeCmdModal);
  $("cmdModal")?.querySelector(".modal-backdrop")?.addEventListener("click", closeCmdModal);
  $("cmdInput")?.addEventListener("input", (ev) => {
    state.cmdItems = buildCommandItems(ev.target.value || "");
    state.cmdActiveIndex = 0;
    renderCmdList();
  });
  $("cmdInput")?.addEventListener("keydown", (ev) => {
    if (ev.key === "ArrowDown") {
      ev.preventDefault();
      if (state.cmdItems.length > 0) {
        state.cmdActiveIndex = (state.cmdActiveIndex + 1) % state.cmdItems.length;
        renderCmdList();
      }
    } else if (ev.key === "ArrowUp") {
      ev.preventDefault();
      if (state.cmdItems.length > 0) {
        state.cmdActiveIndex = (state.cmdActiveIndex - 1 + state.cmdItems.length) % state.cmdItems.length;
        renderCmdList();
      }
    } else if (ev.key === "Enter") {
      ev.preventDefault();
      runCmdItem(state.cmdActiveIndex);
    }
  });

  // Global keyboard shortcuts
  document.addEventListener("keydown", (ev) => {
    if ((ev.metaKey || ev.ctrlKey) && ev.key.toLowerCase() === "k") {
      ev.preventDefault();
      const cmdModal = $("cmdModal");
      if (cmdModal?.classList.contains("open")) closeCmdModal();
      else openCmdModal();
      return;
    }

    if (ev.key === "Escape") {
      if ($("cmdModal")?.classList.contains("open")) {
        closeCmdModal();
      } else if ($("patModal")?.classList.contains("open")) {
        closePatModal();
      } else if ($("repoDrawer")?.classList.contains("open")) {
        closeRepoDrawer();
      } else {
        state.filters.type = "all";
        state.filters.q = "";
        state.filters.repo = "";
        const fs = $("feedSearch");
        if (fs) fs.value = "";
        renderBreakdown();
        renderFeedList();
        renderRepoList();
        syncUrl();
      }
      return;
    }

    const tag = (ev.target?.tagName || "").toLowerCase();
    const inField = tag === "input" || tag === "textarea" || tag === "select" || ev.target?.isContentEditable;
    if (inField || ev.metaKey || ev.ctrlKey || ev.altKey) return;

    if (ev.key === "/") {
      ev.preventDefault();
      if (state.view !== "pulse") switchView("pulse");
      $("feedSearch")?.focus();
    } else if (ev.key >= "1" && ev.key <= "5") {
      const idx = Number(ev.key) - 1;
      if (VIEWS[idx]) switchView(VIEWS[idx]);
    } else if (ev.key === "r" || ev.key === "R") {
      refreshAll({ force: true });
    } else if (ev.key === "p" || ev.key === "P") {
      togglePause();
    }
  });

  // Visibility & resize handling
  document.addEventListener("visibilitychange", () => {
    const wasSuspended = state.nextFeedAt === 0;
    scheduleNextPolls();
    if (!document.hidden && !state.paused && wasSuspended) {
      loadFeed({ force: false });
    }
  });

  window.addEventListener("resize", () => {
    clearTimeout(state.resizeTimer);
    state.resizeTimer = setTimeout(() => {
      renderActiveViewCanvases();
    }, 150);
  });
}

/* ── Boot ────────────────────────────────────────────────────────────────── */

function hydrateFromCache() {
  const boot = loadCachedBootstrap();
  let hasCache = false;
  if (boot.repos.length > 0) {
    state.repos = boot.repos;
    state.reposTs = boot.reposTs;
    hasCache = true;
  }
  if (boot.userEvents.length > 0) {
    state.userEvents = boot.userEvents;
    state.eventsTs = boot.eventsTs;
    hasCache = true;
  }
  if (boot.repoEvents && Object.keys(boot.repoEvents).length > 0) {
    state.repoEventsMap = boot.repoEvents;
    hasCache = true;
  }
  if (boot.ecosystem) {
    state.ecosystem = { ...state.ecosystem, ...boot.ecosystem };
    if (boot.ecosystem.fetchedAt) hasCache = true;
  }
  recomputeMergedEvents();
  if (hasCache) {
    state.cacheSource = "cached";
    updateLiveStatus("cached");
  }
}

function startAutoProbesOnce() {
  if (state.autoProbesStarted) return;
  state.autoProbesStarted = true;
  // Neither probe consumes GitHub REST API rate limit quota.
  setTimeout(() => {
    runProbePages();
    runVerifyWasm();
  }, 120);
}

function init() {
  readInitialUrlParams();
  hydrateFromCache();

  // Mirror initial URL filter values into inputs before rendering.
  const fs = $("feedSearch");
  if (fs && state.filters.q) fs.value = state.filters.q;

  populateSpearWasmSelect();
  renderPagesGrid();
  renderWasmGrid();
  renderSpearLabStats();
  renderPulseTelemetry();
  renderLangBarSafe();
  renderFeedList();
  renderRepoList();
  renderEcosystemView();
  renderTruthView();
  renderKernelsView();
  updateKPIs();
  updateRateUI();
  updateCacheBadge();
  bindEvents();

  switchView(state.view, { sync: false });

  state.countdownTimer = setInterval(updateCountdownUI, 1000);

  // Kick off live fetches respecting the GitHub 60 req/h unauthenticated budget.
  const reposAgeMs = state.reposTs ? Date.now() - state.reposTs : Infinity;
  loadEcosystem({ force: false });
  loadFeed({ force: false }).then(() => {
    scheduleNextPolls();
  });
  if (reposAgeMs > repoPollMs() || state.repos.length === 0) {
    loadRepos({ force: false });
  }

  startAutoProbesOnce();
}

if (document.readyState === "loading") {
  document.addEventListener("DOMContentLoaded", init);
} else {
  init();
}
