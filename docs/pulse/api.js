// GitHub API client, ETag cache, event formatters, and strict escaping helpers
// for the bahira ecosystem Pulse observatory. Zero dependencies, pure ES module.

export const USER = "bahira";
export const API = "https://api.github.com";

const TOKEN_KEY = "pulse_v2_gh_pat";
const CACHE_PREFIX = "pulse_v2_cache:";
const ECOSYSTEM_KEYS = ["status", "claims", "manifest", "feed", "papers", "activity"];

const rateState = {
  remaining: null,
  limit: null,
  resetAt: null,
};

const compareCache = new Map();

// --- Storage helpers (safe when localStorage is unavailable or full) ---

function hasStorage() {
  try {
    return typeof localStorage !== "undefined" && localStorage !== null;
  } catch {
    return false;
  }
}

function readCacheEntry(key) {
  if (!hasStorage() || !key) return null;
  try {
    const raw = localStorage.getItem(CACHE_PREFIX + key);
    if (!raw) return null;
    const parsed = JSON.parse(raw);
    return parsed && typeof parsed === "object" ? parsed : null;
  } catch {
    return null;
  }
}

function writeCacheEntry(key, value) {
  if (!hasStorage() || !key) return;
  try {
    localStorage.setItem(CACHE_PREFIX + key, JSON.stringify(value));
  } catch {
    // Quota exceeded or storage disabled; degrade gracefully without failing fetch.
  }
}

// --- XSS & URL safety ---

export function esc(s) {
  if (s === null || s === undefined) return "";
  return String(s).replace(/[&<>"']/g, (ch) => {
    switch (ch) {
      case "&":
        return "&amp;";
      case "<":
        return "&lt;";
      case ">":
        return "&gt;";
      case '"':
        return "&quot;";
      case "'":
        return "&#39;";
      default:
        return ch;
    }
  });
}

export function safeUrl(u) {
  if (typeof u !== "string") return "#";
  const trimmed = u.trim();
  if (!trimmed || /[\u0000-\u001f\u007f]/.test(trimmed)) return "#";
  if (trimmed.startsWith("./")) return trimmed;
  try {
    const parsed = new URL(trimmed);
    if (parsed.protocol === "https:" || parsed.protocol === "http:") {
      return trimmed;
    }
  } catch {
    return "#";
  }
  return "#";
}

// --- Formatting helpers ---

export function ago(iso) {
  if (!iso) return "?";
  const t = typeof iso === "number" ? iso : Date.parse(iso);
  if (!Number.isFinite(t)) return "?";
  const sec = Math.max(0, Math.floor((Date.now() - t) / 1000));
  if (sec < 60) return `${sec}s`;
  const min = Math.floor(sec / 60);
  if (min < 60) return `${min}m`;
  const hr = Math.floor(min / 60);
  if (hr < 24) return `${hr}h`;
  const days = Math.floor(hr / 24);
  if (days < 30) return `${days}d`;
  const months = Math.floor(days / 30);
  if (months < 12) return `${months}mo`;
  return `${Math.floor(days / 365)}y`;
}

export function fmtDate(iso) {
  if (!iso) return "—";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return "—";
  try {
    return d.toLocaleString("en-US", {
      month: "short",
      day: "numeric",
      year: "numeric",
      hour: "2-digit",
      minute: "2-digit",
    });
  } catch {
    return d.toISOString().replace("T", " ").slice(0, 16) + " UTC";
  }
}

export function fmtNum(n) {
  if (n === null || n === undefined || n === "") return "—";
  const v = Number(n);
  if (!Number.isFinite(v)) return "—";
  return Math.round(v).toLocaleString("en-US");
}

// --- Auth token & rate-limit state ---

export function getToken() {
  if (!hasStorage()) return "";
  try {
    const tok = localStorage.getItem(TOKEN_KEY);
    return typeof tok === "string" ? tok.trim() : "";
  } catch {
    return "";
  }
}

export function setToken(tok) {
  const clean = typeof tok === "string" ? tok.trim() : "";
  if (!hasStorage()) return clean;
  try {
    if (!clean) {
      localStorage.removeItem(TOKEN_KEY);
    } else {
      localStorage.setItem(TOKEN_KEY, clean);
    }
  } catch {
    // Ignore storage write errors.
  }
  return clean;
}

export function getRateState() {
  return {
    remaining: rateState.remaining,
    limit: rateState.limit,
    resetAt: rateState.resetAt,
    hasToken: Boolean(getToken()),
  };
}

function updateRateHeaders(headers) {
  const rem = headers.get("x-ratelimit-remaining");
  const lim = headers.get("x-ratelimit-limit");
  const rst = headers.get("x-ratelimit-reset");
  if (rem !== null && rem !== "") {
    const v = Number(rem);
    if (Number.isFinite(v)) rateState.remaining = v;
  }
  if (lim !== null && lim !== "") {
    const v = Number(lim);
    if (Number.isFinite(v)) rateState.limit = v;
  }
  if (rst !== null && rst !== "") {
    const v = Number(rst);
    if (Number.isFinite(v)) rateState.resetAt = v * 1000;
  }
}

// --- Core GitHub fetch with ETag conditional requests ---

function encodeRepoPath(repoFullName) {
  return String(repoFullName || "")
    .split("/")
    .map((seg) => encodeURIComponent(seg))
    .join("/");
}

export async function ghFetch(path, opts = {}) {
  const { etag = null, cacheKey = null, cachedData = null, force = false } = opts;
  const url = path.startsWith("/") ? API + path : path;

  const headers = {
    Accept: "application/vnd.github+json",
  };
  const token = getToken();
  if (token) {
    headers.Authorization = `Bearer ${token}`;
  }
  if (etag && !force) {
    headers["If-None-Match"] = etag;
  }

  const res = await fetch(url, {
    headers,
    cache: force ? "no-cache" : "default",
  });

  updateRateHeaders(res.headers);

  if (res.status === 304) {
    return {
      data: cachedData,
      notModified: true,
      etag,
      status: 304,
      fromCache: true,
    };
  }

  if (res.status === 403 || res.status === 429) {
    const resetHeader = res.headers.get("x-ratelimit-reset");
    const resetMs = resetHeader ? Number(resetHeader) * 1000 : rateState.resetAt;
    let msg = `GitHub API rate limit (HTTP ${res.status})`;
    if (resetMs && Number.isFinite(resetMs)) {
      const resetStr = new Date(resetMs).toLocaleTimeString();
      msg += ` — resets at ${resetStr}`;
    }
    const err = new Error(msg);
    err.status = res.status;
    err.resetAt = resetMs || null;
    throw err;
  }

  if (!res.ok) {
    const err = new Error(`GitHub API HTTP ${res.status}`);
    err.status = res.status;
    throw err;
  }

  const data = await res.json();
  const nextEtag = res.headers.get("etag") || res.headers.get("ETag") || null;

  if (cacheKey) {
    writeCacheEntry(cacheKey, {
      etag: nextEtag,
      data,
      ts: Date.now(),
    });
  }

  return {
    data,
    notModified: false,
    etag: nextEtag,
    status: res.status,
    fromCache: false,
  };
}

// --- Bootstrap cache loader ---

function dedupeAndSortRepos(lists) {
  const byId = new Map();
  for (const list of lists) {
    if (!Array.isArray(list)) continue;
    for (const repo of list) {
      if (!repo || repo.id === undefined || repo.id === null) continue;
      byId.set(repo.id, repo);
    }
  }
  return Array.from(byId.values()).sort((a, b) => {
    const tb = Date.parse(b.pushed_at || "") || 0;
    const ta = Date.parse(a.pushed_at || "") || 0;
    return tb - ta;
  });
}

export function loadCachedBootstrap() {
  const p1 = readCacheEntry("repos_p1");
  const p2 = readCacheEntry("repos_p2");
  const p3 = readCacheEntry("repos_p3");
  const meta = readCacheEntry("repos_meta");
  const repos = dedupeAndSortRepos([p1?.data, p2?.data, p3?.data]);
  const reposTs = meta?.ts || p1?.ts || null;

  const evEntry = readCacheEntry("user_events");
  const userEvents = Array.isArray(evEntry?.data) ? evEntry.data : [];
  const eventsTs = evEntry?.ts || null;

  const repoEvents = {};
  if (hasStorage()) {
    const revPrefix = CACHE_PREFIX + "rev:";
    try {
      for (let i = 0; i < localStorage.length; i++) {
        const k = localStorage.key(i);
        if (!k || !k.startsWith(revPrefix)) continue;
        const repoName = k.slice(revPrefix.length);
        const raw = localStorage.getItem(k);
        if (!raw) continue;
        const entry = JSON.parse(raw);
        if (Array.isArray(entry?.data)) {
          repoEvents[repoName] = entry.data;
        }
      }
    } catch {
      // Ignore malformed cache entries.
    }
  }

  const ecosystem = {
    status: null,
    claims: null,
    manifest: null,
    feed: null,
    papers: null,
    activity: null,
    fetchedAt: null,
  };
  let latestEcoTs = 0;
  for (const key of ECOSYSTEM_KEYS) {
    const entry = readCacheEntry(`eco_${key}`);
    if (entry && "data" in entry) {
      ecosystem[key] = entry.data;
      if (Number.isFinite(entry.ts) && entry.ts > latestEcoTs) {
        latestEcoTs = entry.ts;
      }
    }
  }
  ecosystem.fetchedAt = latestEcoTs || null;

  return {
    repos,
    reposTs,
    userEvents,
    eventsTs,
    repoEvents,
    ecosystem,
  };
}

// --- High-level GitHub fetchers ---

export async function fetchAllRepos({ force = false } = {}) {
  const maxPages = 3;
  const pageLists = [];
  let pagesFetched = 0;
  let allNotModified = true;
  let anyFromCache = false;
  let lastError = null;
  let latestTs = 0;

  for (let page = 1; page <= maxPages; page++) {
    const cacheKey = `repos_p${page}`;
    const cached = readCacheEntry(cacheKey);
    const path = `/users/${USER}/repos?per_page=100&sort=pushed&page=${page}`;
    let pageData = null;

    try {
      const res = await ghFetch(path, {
        etag: cached?.etag || null,
        cacheKey,
        cachedData: cached?.data || null,
        force,
      });
      pagesFetched++;
      if (!res.notModified) allNotModified = false;
      if (res.fromCache) anyFromCache = true;
      pageData = Array.isArray(res.data) ? res.data : [];
      const ts = res.notModified ? cached?.ts || Date.now() : Date.now();
      if (ts > latestTs) latestTs = ts;
    } catch (err) {
      lastError = err;
      if (Array.isArray(cached?.data)) {
        pageData = cached.data;
        allNotModified = false;
        anyFromCache = true;
        if ((cached.ts || 0) > latestTs) latestTs = cached.ts || 0;
      } else if (page === 1) {
        throw err;
      } else {
        break;
      }
    }

    pageLists.push(pageData);
    // Stop once a page has fewer than 100 repositories.
    if (pageData.length < 100) break;
  }

  const repos = dedupeAndSortRepos(pageLists);
  const ts = latestTs || Date.now();

  if (!anyFromCache || !lastError) {
    writeCacheEntry("repos_meta", {
      ts,
      count: repos.length,
      pages: pagesFetched,
    });
  }

  return {
    repos,
    pagesFetched,
    notModified: pagesFetched > 0 && allNotModified,
    fromCache: anyFromCache,
    ts,
    ...(lastError ? { error: lastError.message } : {}),
  };
}

export async function fetchUserEvents({ force = false } = {}) {
  const cacheKey = "user_events";
  const cached = readCacheEntry(cacheKey);
  try {
    const res = await ghFetch(`/users/${USER}/events/public?per_page=100`, {
      etag: cached?.etag || null,
      cacheKey,
      cachedData: cached?.data || null,
      force,
    });
    const events = Array.isArray(res.data) ? res.data : [];
    const ts = res.notModified ? cached?.ts || Date.now() : Date.now();
    return {
      events,
      notModified: res.notModified,
      fromCache: res.fromCache,
      ts,
    };
  } catch (err) {
    if (Array.isArray(cached?.data)) {
      return {
        events: cached.data,
        notModified: false,
        fromCache: true,
        ts: cached.ts || Date.now(),
        error: err.message,
      };
    }
    throw err;
  }
}

export async function fetchRepoEvents(
  repos,
  { slotCount = 8, rotateMs = 1_800_000, force = false } = {}
) {
  if (!Array.isArray(repos) || repos.length === 0) {
    return { eventsByRepo: {}, allEvents: [], polledRepos: [], failedCount: 0 };
  }

  const sorted = repos
    .filter((r) => r && typeof r.full_name === "string" && r.full_name.length > 0)
    .slice()
    .sort((a, b) => (Date.parse(b.pushed_at || "") || 0) - (Date.parse(a.pushed_at || "") || 0));

  if (sorted.length === 0) {
    return { eventsByRepo: {}, allEvents: [], polledRepos: [], failedCount: 0 };
  }

  const cap = Math.max(0, Math.floor(slotCount));
  const topCount = Math.min(4, cap, sorted.length);
  const selected = sorted.slice(0, topCount);

  const remaining = sorted.slice(topCount);
  const rotCount = Math.min(Math.max(0, cap - topCount), remaining.length);
  if (rotCount > 0 && remaining.length > 0) {
    const slot = Math.floor(Date.now() / Math.max(1, rotateMs));
    const start = (slot * rotCount) % remaining.length;
    for (let i = 0; i < rotCount; i++) {
      selected.push(remaining[(start + i) % remaining.length]);
    }
  }

  const polledRepos = selected.map((r) => r.full_name);
  const eventsByRepo = {};
  let failedCount = 0;

  const results = await Promise.allSettled(
    polledRepos.map(async (fullName) => {
      const cacheKey = `rev:${fullName}`;
      const cached = readCacheEntry(cacheKey);
      const res = await ghFetch(`/repos/${encodeRepoPath(fullName)}/events?per_page=30`, {
        etag: cached?.etag || null,
        cacheKey,
        cachedData: cached?.data || null,
        force,
      });
      return { fullName, events: Array.isArray(res.data) ? res.data : [] };
    })
  );

  for (let i = 0; i < results.length; i++) {
    const fullName = polledRepos[i];
    const outcome = results[i];
    if (outcome.status === "fulfilled") {
      eventsByRepo[fullName] = outcome.value.events;
    } else {
      failedCount++;
      const cached = readCacheEntry(`rev:${fullName}`);
      if (Array.isArray(cached?.data)) {
        eventsByRepo[fullName] = cached.data;
      }
    }
  }

  const allEvents = mergeEvents([], Object.values(eventsByRepo).flat(), 500);
  return { eventsByRepo, allEvents, polledRepos, failedCount };
}

export async function fetchCompare(repoFullName, before, head) {
  if (!repoFullName || !before || !head) return null;
  if (/^0+$/.test(String(before))) return null;
  const memKey = `${repoFullName}:${head}`;
  if (compareCache.has(memKey)) {
    return compareCache.get(memKey);
  }
  const path = `/repos/${encodeRepoPath(repoFullName)}/compare/${encodeURIComponent(
    before
  )}...${encodeURIComponent(head)}`;
  const res = await ghFetch(path);
  compareCache.set(memKey, res.data);
  return res.data;
}

export async function fetchWorkflowRuns(repoFullName, perPage = 10) {
  if (!repoFullName) return { runs: [], totalCount: 0 };
  const n = Math.max(1, Math.min(100, Math.floor(Number(perPage) || 10)));
  const res = await ghFetch(`/repos/${encodeRepoPath(repoFullName)}/actions/runs?per_page=${n}`);
  const data = res.data && typeof res.data === "object" ? res.data : {};
  return {
    runs: Array.isArray(data.workflow_runs) ? data.workflow_runs : [],
    totalCount: Number(data.total_count) || 0,
  };
}

// --- Event taxonomy & formatters ---

export const EVENT_LABEL = {
  PushEvent: "Push",
  IssueCommentEvent: "Comment",
  IssuesEvent: "Issue",
  PullRequestEvent: "PR",
  PullRequestReviewEvent: "Review",
  CreateEvent: "Create",
  DeleteEvent: "Delete",
  WatchEvent: "Star",
  ForkEvent: "Fork",
  ReleaseEvent: "Release",
  MemberEvent: "Member",
  PublicEvent: "Public",
  GollumEvent: "Wiki",
  CommitCommentEvent: "Commit note",
};

export const KIND = {
  PushEvent: "push",
  IssueCommentEvent: "issue",
  IssuesEvent: "issue",
  CommitCommentEvent: "issue",
  PullRequestEvent: "pr",
  PullRequestReviewEvent: "pr",
  WatchEvent: "social",
  ForkEvent: "social",
  MemberEvent: "social",
  PublicEvent: "social",
  ReleaseEvent: "release",
  CreateEvent: "other",
  DeleteEvent: "other",
  GollumEvent: "other",
};

export const KIND_COLOR = {
  push: "var(--amber)",
  issue: "var(--teal)",
  pr: "#9c8cf0",
  social: "#e0736b",
  release: "var(--green)",
  other: "var(--ink-faint)",
};

export const KIND_ORDER = ["push", "issue", "pr", "social", "release", "other"];

export function eventKind(type) {
  return KIND[type] || "other";
}

export function eventText(e) {
  if (!e || typeof e !== "object") return "Event";
  const p = e.payload || {};
  switch (e.type) {
    case "PushEvent": {
      const ref = String(p.ref || "").replace(/^refs\/heads\//, "");
      const count =
        Number.isFinite(p.size) && p.size > 0
          ? p.size
          : Array.isArray(p.commits)
          ? p.commits.length
          : 0;
      const headMsg =
        Array.isArray(p.commits) && p.commits[0]?.message
          ? String(p.commits[0].message).split("\n")[0].trim()
          : "";
      const head = count > 0 ? `pushed ${count} commit${count === 1 ? "" : "s"}` : "pushed";
      const branch = ref ? ` to ${ref}` : "";
      return headMsg ? `${head}${branch}: ${headMsg}` : `${head}${branch}`;
    }
    case "IssuesEvent": {
      const num = p.issue?.number ? `#${p.issue.number}` : "";
      const title = p.issue?.title ? `: ${p.issue.title}` : "";
      return `${p.action || "updated"} issue ${num}${title}`.replace(/\s+/g, " ").trim();
    }
    case "IssueCommentEvent": {
      const num = p.issue?.number ? `#${p.issue.number}` : "";
      const title = p.issue?.title ? `: ${p.issue.title}` : "";
      return `commented on ${num}${title}`.replace(/\s+/g, " ").trim();
    }
    case "PullRequestEvent": {
      const num = p.pull_request?.number || p.number;
      const tag = num ? `#${num}` : "";
      const title = p.pull_request?.title ? `: ${p.pull_request.title}` : "";
      return `${p.action || "updated"} PR ${tag}${title}`.replace(/\s+/g, " ").trim();
    }
    case "PullRequestReviewEvent": {
      const num = p.pull_request?.number ? `#${p.pull_request.number}` : "";
      const title = p.pull_request?.title ? `: ${p.pull_request.title}` : "";
      return `reviewed PR ${num}${title}`.replace(/\s+/g, " ").trim();
    }
    case "CreateEvent":
      return `created ${p.ref_type || "ref"}${p.ref ? " " + p.ref : ""}`.trim();
    case "DeleteEvent":
      return `deleted ${p.ref_type || "ref"}${p.ref ? " " + p.ref : ""}`.trim();
    case "WatchEvent":
      return "starred repository";
    case "ForkEvent":
      return p.forkee?.full_name ? `forked to ${p.forkee.full_name}` : "forked repository";
    case "ReleaseEvent": {
      const label = p.release?.tag_name || p.release?.name || "";
      return `${p.action || "published"} release${label ? " " + label : ""}`.trim();
    }
    case "MemberEvent":
      return `${p.action || "updated"} collaborator${
        p.member?.login ? " " + p.member.login : ""
      }`.trim();
    case "PublicEvent":
      return "made repository public";
    case "GollumEvent": {
      const pages = Array.isArray(p.pages) ? p.pages.length : 0;
      return `updated ${pages} wiki page${pages === 1 ? "" : "s"}`;
    }
    case "CommitCommentEvent": {
      const sha = p.comment?.commit_id ? String(p.comment.commit_id).slice(0, 7) : "";
      return sha ? `commented on commit ${sha}` : "commented on commit";
    }
    default:
      return EVENT_LABEL[e.type] || e.type || "Event";
  }
}

export function mergeEvents(ownEvents, repoEvents, max = 250) {
  const byId = new Map();
  const sources = [ownEvents, repoEvents];
  for (const list of sources) {
    if (!Array.isArray(list)) continue;
    for (const ev of list) {
      if (!ev || typeof ev !== "object") continue;
      const key =
        ev.id !== undefined && ev.id !== null
          ? String(ev.id)
          : `${ev.type || ""}:${ev.repo?.name || ""}:${ev.created_at || ""}`;
      if (!byId.has(key)) byId.set(key, ev);
    }
  }
  const merged = Array.from(byId.values()).sort((a, b) => {
    const tb = Date.parse(b.created_at || "") || 0;
    const ta = Date.parse(a.created_at || "") || 0;
    return tb - ta;
  });
  return max > 0 ? merged.slice(0, max) : merged;
}

export function computeRepoSpark(repoFullName, events, days = 12) {
  const len = Math.max(1, Math.floor(Number(days) || 12));
  const counts = new Array(len).fill(0);
  if (!repoFullName || !Array.isArray(events) || events.length === 0) {
    return counts;
  }

  const now = new Date();
  const todayStart = new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime();
  const dayMs = 86_400_000;

  for (const ev of events) {
    if (!ev || ev.repo?.name !== repoFullName || !ev.created_at) continue;
    const d = new Date(ev.created_at);
    if (Number.isNaN(d.getTime())) continue;
    const evDayStart = new Date(d.getFullYear(), d.getMonth(), d.getDate()).getTime();
    // Round handles 23h/25h DST transitions cleanly.
    const diffDays = Math.round((todayStart - evDayStart) / dayMs);
    if (diffDays >= 0 && diffDays < len) {
      counts[len - 1 - diffDays]++;
    }
  }

  return counts;
}
