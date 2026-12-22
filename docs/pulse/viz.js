/**
 * viz.js — Pure ES module visualization engine for the Bahira / XENO Pulse Observatory.
 * Zero external dependencies, zero build step, HiDPI Canvas2D + safe escaped DOM visuals.
 */

const PALETTE = Object.freeze({
  bg: "#0b0d0f",
  panel: "#14181d",
  panel2: "#0f1216",
  line: "#232a31",
  lineHi: "#33404a",
  ink: "#e6e9ec",
  inkDim: "#98a1ab",
  inkFaint: "#5c6670",
  amber: "#e9a23b",
  amberHi: "#f4c170",
  amberDim: "#8a6423",
  teal: "#5fb7b2",
  green: "#6fbf73",
  red: "#c0554a",
  purple: "#9c8cf0",
  muted: "#7a8490",
});

const DEFAULT_KIND_COLORS = Object.freeze({
  push: PALETTE.amber,
  issue: PALETTE.teal,
  pr: PALETTE.purple,
  social: "#e0736b",
  release: PALETTE.green,
  other: PALETTE.inkFaint,
});

const KIND_ORDER = ["push", "issue", "pr", "social", "release", "other"];

const LANG_COLORS = Object.freeze({
  C: "#5b8fd9",
  "C++": "#4c78b8",
  CUDA: "#76b900",
  Python: "#e9a23b",
  TypeScript: "#3b8eea",
  JavaScript: "#f0c75e",
  HTML: "#e0736b",
  CSS: "#9c8cf0",
  Rust: "#d47d54",
  Assembly: "#8fa3b0",
  Shell: "#6fbf73",
  Lean: "#5fb7b2",
  Go: "#4db8c4",
  Markdown: "#6f7a85",
  Other: "#5c6670",
});

const FALLBACK_CORE_IDS = [
  "xeno-osfs",
  "xeno-lang",
  "xeno-db",
  "xeno-arch",
  "xeno-kernel",
  "spearvm",
  "superspear",
  "kernel-forge",
  "omega-inference",
  "vaektor",
];

const MONO_FONT = '"IBM Plex Mono", "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, Consolas, monospace';

/* ── Shared helpers ─────────────────────────────────────────────── */

function esc(value) {
  return String(value ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function normId(raw) {
  const s = String(raw ?? "").trim();
  const slash = s.lastIndexOf("/");
  return (slash >= 0 ? s.slice(slash + 1) : s).toLowerCase();
}

function shortRepoName(raw) {
  const s = String(raw ?? "").trim();
  const slash = s.lastIndexOf("/");
  return slash >= 0 ? s.slice(slash + 1) : s;
}

function safeColor(color, fallback = PALETTE.inkFaint) {
  const c = String(color ?? "").trim();
  if (/^#[0-9a-fA-F]{3,8}$/.test(c)) return c;
  if (/^var\(--[a-zA-Z0-9-_]+\)$/.test(c)) return c;
  if (/^rgba?\(\s*\d+(\.\d+)?\s*,\s*\d+(\.\d+)?\s*,\s*\d+(\.\d+)?(\s*,\s*\d+(\.\d+)?)?\s*\)$/.test(c)) {
    return c;
  }
  return fallback;
}

function resolveKindColor(kind, kindColorMap) {
  const map = kindColorMap && typeof kindColorMap === "object" ? kindColorMap : DEFAULT_KIND_COLORS;
  return safeColor(map[kind] || DEFAULT_KIND_COLORS[kind] || PALETTE.inkFaint);
}

function parseTimestampMs(raw) {
  if (typeof raw === "number" && Number.isFinite(raw)) return raw;
  if (!raw) return NaN;
  const ms = Date.parse(raw);
  return Number.isFinite(ms) ? ms : NaN;
}

function eventTimestampMs(ev) {
  if (!ev || typeof ev !== "object") return NaN;
  return parseTimestampMs(ev.created_at ?? ev.timestamp ?? ev.date);
}

function eventRepoName(ev) {
  if (!ev || typeof ev !== "object") return "";
  if (typeof ev.repo === "string") return ev.repo;
  if (ev.repo && typeof ev.repo.name === "string") return ev.repo.name;
  return "";
}

function defaultEventKind(type) {
  switch (type) {
    case "PushEvent":
      return "push";
    case "IssuesEvent":
    case "IssueCommentEvent":
    case "CommitCommentEvent":
      return "issue";
    case "PullRequestEvent":
    case "PullRequestReviewEvent":
    case "PullRequestReviewCommentEvent":
      return "pr";
    case "WatchEvent":
    case "ForkEvent":
    case "MemberEvent":
      return "social";
    case "ReleaseEvent":
    case "CreateEvent":
    case "PublicEvent":
      return "release";
    default:
      return "other";
  }
}

function fmtNum(n) {
  if (typeof n !== "number" || !Number.isFinite(n)) return "—";
  return Math.round(n).toLocaleString("en-US");
}

function fmtCompact(v) {
  if (typeof v !== "number" || !Number.isFinite(v)) return "—";
  const abs = Math.abs(v);
  if (abs === 0) return "0";
  if (abs < 1e-3 || abs >= 1e5) return v.toExponential(2);
  if (abs < 1) return v.toFixed(4).replace(/0+$/, "").replace(/\.$/, "");
  if (abs < 100) return v.toFixed(3).replace(/0+$/, "").replace(/\.$/, "");
  return v.toFixed(1).replace(/\.0$/, "");
}

function fmtMse(m) {
  if (typeof m !== "number" || !Number.isFinite(m)) return "—";
  if (m === 0) return "0";
  if (m < 1e-2 || m >= 1e4) return m.toExponential(2);
  return m.toPrecision(3);
}

function roundedRectPath(ctx, x, y, w, h, r) {
  const rad = Math.min(r, w / 2, h / 2);
  ctx.beginPath();
  ctx.moveTo(x + rad, y);
  ctx.lineTo(x + w - rad, y);
  ctx.quadraticCurveTo(x + w, y, x + w, y + rad);
  ctx.lineTo(x + w, y + h - rad);
  ctx.quadraticCurveTo(x + w, y + h, x + w - rad, y + h);
  ctx.lineTo(x + rad, y + h);
  ctx.quadraticCurveTo(x, y + h, x, y + h - rad);
  ctx.lineTo(x, y + rad);
  ctx.quadraticCurveTo(x, y, x + rad, y);
  ctx.closePath();
}

function setupHiDPICanvas(canvas, fallbackW = 640, fallbackH = 320) {
  const rect = canvas.getBoundingClientRect ? canvas.getBoundingClientRect() : { width: 0, height: 0 };
  const width = Math.max(120, Math.round(rect.width || canvas.clientWidth || Number(canvas.getAttribute("width")) || fallbackW));
  const height = Math.max(120, Math.round(rect.height || canvas.clientHeight || Number(canvas.getAttribute("height")) || fallbackH));
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const backingW = Math.round(width * dpr);
  const backingH = Math.round(height * dpr);

  if (canvas.width !== backingW || canvas.height !== backingH) {
    canvas.width = backingW;
    canvas.height = backingH;
  }

  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, width, height, dpr };
}

function ensureTooltip(canvas, key = "__vizTooltip") {
  if (typeof document === "undefined" || !document.body) return null;
  let el = canvas[key];
  if (el && el.isConnected) return el;
  el = document.createElement("div");
  el.setAttribute("role", "tooltip");
  el.style.cssText = [
    "position:fixed",
    "z-index:9999",
    "pointer-events:none",
    "display:none",
    "max-width:280px",
    `background:${PALETTE.panel}`,
    `border:1px solid ${PALETTE.lineHi}`,
    "border-radius:4px",
    "padding:7px 10px",
    `color:${PALETTE.ink}`,
    `font:11px/1.45 ${MONO_FONT}`,
    "box-shadow:0 8px 24px rgba(0,0,0,0.55)",
    "white-space:normal",
  ].join(";");
  document.body.appendChild(el);
  canvas[key] = el;
  return el;
}

function showTooltip(el, clientX, clientY, html) {
  if (!el) return;
  el.innerHTML = html;
  el.style.display = "block";
  const pad = 14;
  const vw = window.innerWidth || 1024;
  const vh = window.innerHeight || 768;
  const rect = el.getBoundingClientRect();
  let left = clientX + pad;
  let top = clientY + pad;
  if (left + rect.width > vw - 8) left = Math.max(8, clientX - rect.width - pad);
  if (top + rect.height > vh - 8) top = Math.max(8, clientY - rect.height - pad);
  el.style.left = `${left}px`;
  el.style.top = `${top}px`;
}

function hideTooltip(el) {
  if (el) el.style.display = "none";
}

function truncateText(ctx, text, maxWidth) {
  const s = String(text ?? "");
  if (ctx.measureText(s).width <= maxWidth) return s;
  let out = s;
  while (out.length > 2 && ctx.measureText(out + "…").width > maxWidth) {
    out = out.slice(0, -1);
  }
  return out + "…";
}

function utcDayKey(ms) {
  const d = new Date(ms);
  const y = d.getUTCFullYear();
  const m = String(d.getUTCMonth() + 1).padStart(2, "0");
  const day = String(d.getUTCDate()).padStart(2, "0");
  return `${y}-${m}-${day}`;
}

function shortDayLabel(dayKey) {
  return dayKey.slice(5); // MM-DD
}

/* ── 1. Hourly 24h Stacked Bar Heatmap ──────────────────────────── */

export function renderHourlyHeatmap(container, events, kindColorMap, eventKindFn) {
  if (!container) return;
  const list = Array.isArray(events) ? events : [];
  const getKind = typeof eventKindFn === "function" ? eventKindFn : defaultEventKind;

  const now = Date.now();
  const HOUR_MS = 3_600_000;
  // Align slot 23 to the current clock hour.
  const currentHourStart = Math.floor(now / HOUR_MS) * HOUR_MS;
  const windowStart = currentHourStart - 23 * HOUR_MS;

  const buckets = Array.from({ length: 24 }, (_, idx) => {
    const startMs = windowStart + idx * HOUR_MS;
    const d = new Date(startMs);
    return {
      idx,
      hourLabel: `${String(d.getUTCHours()).padStart(2, "0")}:00`,
      total: 0,
      counts: Object.create(null),
    };
  });

  let totalInWindow = 0;
  for (const ev of list) {
    const ms = eventTimestampMs(ev);
    if (!Number.isFinite(ms)) continue;
    const slot = Math.floor((ms - windowStart) / HOUR_MS);
    if (slot < 0 || slot > 23) continue;
    const kind = KIND_ORDER.includes(getKind(ev?.type)) ? getKind(ev?.type) : "other";
    const b = buckets[slot];
    b.counts[kind] = (b.counts[kind] || 0) + 1;
    b.total += 1;
    totalInWindow += 1;
  }

  const maxTotal = Math.max(1, ...buckets.map((b) => b.total));

  const barsHtml = buckets
    .map((b) => {
      const isCurrent = b.idx === 23;
      const parts = KIND_ORDER.filter((k) => b.counts[k] > 0);
      const breakdown = parts.map((k) => `${k}: ${b.counts[k]}`).join(", ");
      const title = `${b.idx}h${isCurrent ? " (current)" : ""} · ${b.hourLabel} UTC · ${b.total} event${b.total === 1 ? "" : "s"}${breakdown ? ` (${breakdown})` : ""}`;
      const stackHtml = parts
        .slice()
        .reverse()
        .map((k) => {
          const pct = (b.counts[k] / maxTotal) * 100;
          const color = resolveKindColor(k, kindColorMap);
          return `<span style="display:block;width:100%;height:${pct.toFixed(2)}%;min-height:2px;background:${esc(color)};"></span>`;
        })
        .join("");

      const topIndicator = isCurrent
        ? `<span style="position:absolute;top:0;left:50%;transform:translateX(-50%);width:6px;height:3px;border-radius:1px;background:${PALETTE.amberHi};box-shadow:0 0 6px ${PALETTE.amber};"></span>`
        : "";

      const colBg = isCurrent ? "rgba(233,162,59,0.08)" : "rgba(255,255,255,0.015)";
      const baseColor = isCurrent ? PALETTE.amber : PALETTE.line;

      return `<div class="hm-col${isCurrent ? " hm-now" : ""}" title="${esc(title)}" style="position:relative;flex:1;min-width:0;height:100%;display:flex;flex-direction:column;justify-content:flex-end;align-items:stretch;padding-top:7px;background:${colBg};border-bottom:1px solid ${baseColor};border-radius:2px 2px 0 0;">${topIndicator}<div style="width:100%;height:100%;display:flex;flex-direction:column;justify-content:flex-end;gap:1px;overflow:hidden;border-radius:2px 2px 0 0;">${stackHtml}</div></div>`;
    })
    .join("");

  const footNote =
    totalInWindow === 0
      ? `<span style="color:${PALETTE.inkFaint};">No events in last 24h</span>`
      : `<span style="color:${PALETTE.inkDim};"><strong style="color:${PALETTE.ink};">${fmtNum(totalInWindow)}</strong> events · peak <strong style="color:${PALETTE.amberHi};">${fmtNum(maxTotal)}/h</strong></span>`;

  container.innerHTML = [
    `<div class="hm-wrap" style="display:flex;flex-direction:column;gap:6px;font-family:${MONO_FONT};">`,
    `  <div style="display:flex;justify-content:space-between;align-items:center;font-size:10px;color:${PALETTE.inkFaint};">${footNote}<span>UTC</span></div>`,
    `  <div class="hm-bars" style="display:flex;align-items:stretch;gap:2px;height:86px;padding:2px 0 0;">${barsHtml}</div>`,
    `  <div class="hm-axis" style="display:flex;justify-content:space-between;font-size:10px;color:${PALETTE.inkFaint};font-variant-numeric:tabular-nums;">`,
    `    <span>0h (${esc(buckets[0].hourLabel)})</span><span>12h</span><span style="color:${PALETTE.amberHi};">23h · now</span>`,
    `  </div>`,
    `</div>`,
  ].join("\n");
}

/* ── 2. 14-Day × Top-6-Repos Activity Punchcard ─────────────────── */

function punchColor(count, maxCount) {
  if (!count || count <= 0 || maxCount <= 0) return "#111519";
  const t = Math.min(1, count / maxCount);
  if (t <= 0.25) return "#1f4e52";
  if (t <= 0.5) return "#3d8c89";
  if (t <= 0.78) return PALETTE.amberDim;
  if (t < 1) return PALETTE.amber;
  return PALETTE.amberHi;
}

export function renderActivityPunchcard(container, events, days = 14) {
  if (!container) return;
  const list = Array.isArray(events) ? events : [];
  const dayCount = Math.max(1, Math.min(90, Math.floor(Number(days) || 14)));
  const DAY_MS = 86_400_000;
  const todayUtcStart = Math.floor(Date.now() / DAY_MS) * DAY_MS;

  const dayKeys = [];
  const dayIndex = new Map();
  for (let i = dayCount - 1; i >= 0; i--) {
    const key = utcDayKey(todayUtcStart - i * DAY_MS);
    dayIndex.set(key, dayKeys.length);
    dayKeys.push(key);
  }

  const dailyTotals = new Array(dayCount).fill(0);
  const repoTotals = new Map();
  const repoDays = new Map();

  for (const ev of list) {
    const ms = eventTimestampMs(ev);
    if (!Number.isFinite(ms)) continue;
    const key = utcDayKey(ms);
    const idx = dayIndex.get(key);
    if (idx === undefined) continue;
    const repo = shortRepoName(eventRepoName(ev)) || "unknown";
    dailyTotals[idx] += 1;
    repoTotals.set(repo, (repoTotals.get(repo) || 0) + 1);
    let arr = repoDays.get(repo);
    if (!arr) {
      arr = new Array(dayCount).fill(0);
      repoDays.set(repo, arr);
    }
    arr[idx] += 1;
  }

  const topRepos = [...repoTotals.entries()]
    .sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]))
    .slice(0, 6);

  if (topRepos.length === 0) {
    container.innerHTML = `<div class="empty" style="padding:18px 8px;text-align:center;color:${PALETTE.inkFaint};font:11px ${MONO_FONT};">No repository activity in the last ${dayCount} days.</div>`;
    return;
  }

  let maxCell = 1;
  for (const [repo] of topRepos) {
    const arr = repoDays.get(repo);
    for (const c of arr) if (c > maxCell) maxCell = c;
  }
  const maxDaily = Math.max(1, ...dailyTotals);

  const labelColStyle = "width:104px;min-width:84px;max-width:120px;flex-shrink:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;font-size:10.5px;";

  const dailyBarsHtml = dailyTotals
    .map((c, idx) => {
      const pct = c > 0 ? Math.max(14, Math.round((c / maxDaily) * 100)) : 4;
      const bg = c > 0 ? PALETTE.teal : PALETTE.line;
      const title = `All repos · ${dayKeys[idx]} · ${c} event${c === 1 ? "" : "s"}`;
      return `<span title="${esc(title)}" style="flex:1;min-width:0;height:100%;display:flex;align-items:flex-end;"><i style="display:block;width:100%;height:${pct}%;background:${bg};opacity:${c > 0 ? 0.85 : 0.45};border-radius:1px;"></i></span>`;
    })
    .join("");

  const rowsHtml = topRepos
    .map(([repo, total]) => {
      const arr = repoDays.get(repo);
      const cells = arr
        .map((c, idx) => {
          const title = `${repo} · ${dayKeys[idx]} · ${c} event${c === 1 ? "" : "s"}`;
          const bg = punchColor(c, maxCell);
          const border = c > 0 ? "rgba(255,255,255,0.06)" : PALETTE.line;
          return `<span class="pc-cell" title="${esc(title)}" style="flex:1;min-width:0;aspect-ratio:1 / 1;max-height:18px;border-radius:2px;background:${bg};border:1px solid ${border};"></span>`;
        })
        .join("");

      return [
        `<div class="pc-row" style="display:flex;align-items:center;gap:6px;">`,
        `  <span title="${esc(repo)} (${total})" style="${labelColStyle}color:${PALETTE.inkDim};">${esc(repo)}</span>`,
        `  <div style="flex:1;min-width:0;display:flex;gap:3px;align-items:center;">${cells}</div>`,
        `  <span style="width:28px;text-align:right;font-size:10px;color:${PALETTE.inkFaint};font-variant-numeric:tabular-nums;">${fmtNum(total)}</span>`,
        `</div>`,
      ].join("");
    })
    .join("\n");

  const firstLbl = shortDayLabel(dayKeys[0]);
  const midLbl = shortDayLabel(dayKeys[Math.floor((dayCount - 1) / 2)]);
  const lastLbl = shortDayLabel(dayKeys[dayCount - 1]);

  container.innerHTML = [
    `<div class="pc-wrap" style="display:flex;flex-direction:column;gap:5px;font-family:${MONO_FONT};">`,
    `  <div style="display:flex;align-items:center;gap:6px;margin-bottom:2px;">`,
    `    <span style="${labelColStyle}color:${PALETTE.inkFaint};">daily total</span>`,
    `    <div style="flex:1;min-width:0;display:flex;gap:3px;height:20px;">${dailyBarsHtml}</div>`,
    `    <span style="width:28px;text-align:right;font-size:10px;color:${PALETTE.teal};font-variant-numeric:tabular-nums;">${fmtNum(dailyTotals.reduce((a, b) => a + b, 0))}</span>`,
    `  </div>`,
    rowsHtml,
    `  <div style="display:flex;align-items:center;gap:6px;margin-top:3px;font-size:10px;color:${PALETTE.inkFaint};font-variant-numeric:tabular-nums;">`,
    `    <span style="${labelColStyle}"></span>`,
    `    <div style="flex:1;display:flex;justify-content:space-between;"><span>${esc(firstLbl)}</span><span>${esc(midLbl)}</span><span style="color:${PALETTE.amberHi};">${esc(lastLbl)}</span></div>`,
    `    <span style="width:28px;"></span>`,
    `  </div>`,
    `  <div style="display:flex;justify-content:flex-end;align-items:center;gap:4px;font-size:9.5px;color:${PALETTE.inkFaint};">`,
    `    <span>0</span>`,
    `    <i style="width:9px;height:9px;border-radius:2px;background:#111519;border:1px solid ${PALETTE.line};display:inline-block;"></i>`,
    `    <i style="width:9px;height:9px;border-radius:2px;background:#1f4e52;display:inline-block;"></i>`,
    `    <i style="width:9px;height:9px;border-radius:2px;background:#3d8c89;display:inline-block;"></i>`,
    `    <i style="width:9px;height:9px;border-radius:2px;background:${PALETTE.amberDim};display:inline-block;"></i>`,
    `    <i style="width:9px;height:9px;border-radius:2px;background:${PALETTE.amber};display:inline-block;"></i>`,
    `    <i style="width:9px;height:9px;border-radius:2px;background:${PALETTE.amberHi};display:inline-block;"></i>`,
    `    <span>${fmtNum(maxCell)}</span>`,
    `  </div>`,
    `</div>`,
  ].join("\n");
}

/* ── 3. Language Breakdown Bar & Interactive Chips ──────────────── */

function langColor(lang) {
  if (LANG_COLORS[lang]) return LANG_COLORS[lang];
  // Deterministic muted hash fallback for unexpected languages.
  let h = 0;
  for (let i = 0; i < lang.length; i++) h = (h * 31 + lang.charCodeAt(i)) >>> 0;
  const fallbackPalette = ["#7289a8", "#6f9f94", "#a58863", "#8d7fa8", "#6e8e75", "#9f7774"];
  return fallbackPalette[h % fallbackPalette.length];
}

export function renderLanguageBar(container, repos, activeLang, onSelect) {
  if (!container) return;
  const list = Array.isArray(repos) ? repos : [];
  if (list.length === 0) {
    container.innerHTML = `<div class="empty" style="padding:12px 0;color:${PALETTE.inkFaint};font:11px ${MONO_FONT};">No repository language data loaded.</div>`;
    return;
  }

  const counts = new Map();
  for (const r of list) {
    const raw = r && typeof r.language === "string" ? r.language.trim() : "";
    const lang = raw || "Other";
    counts.set(lang, (counts.get(lang) || 0) + 1);
  }

  const sorted = [...counts.entries()].sort((a, b) => {
    if (a[0] === "Other") return 1;
    if (b[0] === "Other") return -1;
    return b[1] - a[1] || a[0].localeCompare(b[0]);
  });

  const maxSlices = 9;
  const entries = [];
  let otherTotal = 0;
  for (let i = 0; i < sorted.length; i++) {
    const [lang, cnt] = sorted[i];
    if (lang === "Other" || i >= maxSlices) {
      otherTotal += cnt;
    } else {
      entries.push([lang, cnt]);
    }
  }
  if (otherTotal > 0) entries.push(["Other", otherTotal]);

  const total = list.length;
  const active = activeLang ? String(activeLang) : null;

  const segmentsHtml = entries
    .map(([lang, cnt]) => {
      const pct = (cnt / total) * 100;
      const color = langColor(lang);
      const isDim = active && active !== lang;
      const title = `${lang}: ${cnt} repo${cnt === 1 ? "" : "s"} (${pct.toFixed(1)}%)`;
      return `<button type="button" data-lang="${esc(lang)}" title="${esc(title)}" style="all:unset;cursor:pointer;display:block;height:100%;width:${pct.toFixed(3)}%;min-width:3px;background:${color};opacity:${isDim ? 0.28 : 1};transition:opacity .15s ease;"></button>`;
    })
    .join("");

  const chipsHtml = entries
    .map(([lang, cnt]) => {
      const pct = ((cnt / total) * 100).toFixed(0);
      const color = langColor(lang);
      const isOn = active === lang;
      return [
        `<button type="button" class="chip${isOn ? " on" : ""}" data-lang="${esc(lang)}" aria-pressed="${isOn ? "true" : "false"}" style="display:inline-flex;align-items:center;gap:5px;cursor:pointer;border:1px solid ${isOn ? PALETTE.amber : PALETTE.line};background:${isOn ? "rgba(233,162,59,0.14)" : PALETTE.panel2};color:${isOn ? PALETTE.amberHi : PALETTE.inkDim};padding:3px 7px;border-radius:3px;font:10.5px/1.2 ${MONO_FONT};">`,
        `  <span class="sw" style="width:7px;height:7px;border-radius:50%;background:${color};display:inline-block;"></span>`,
        `  <span>${esc(lang)}</span>`,
        `  <span class="c" style="color:${isOn ? PALETTE.ink : PALETTE.inkFaint};font-variant-numeric:tabular-nums;">${cnt} · ${pct}%</span>`,
        `</button>`,
      ].join("");
    })
    .join("");

  container.innerHTML = [
    `<div class="lang-wrap" style="display:flex;flex-direction:column;gap:9px;">`,
    `  <div class="lang-track" style="display:flex;gap:2px;height:10px;border-radius:3px;overflow:hidden;background:${PALETTE.panel2};border:1px solid ${PALETTE.line};">${segmentsHtml}</div>`,
    `  <div class="lang-chips" style="display:flex;flex-wrap:wrap;gap:5px;">${chipsHtml}</div>`,
    `</div>`,
  ].join("\n");

  const handler = (ev) => {
    const btn = ev.target.closest("[data-lang]");
    if (!btn || !container.contains(btn)) return;
    if (typeof onSelect !== "function") return;
    const lang = btn.getAttribute("data-lang");
    onSelect(active === lang ? null : lang);
  };

  if (container.__langBarHandler) {
    container.removeEventListener("click", container.__langBarHandler);
  }
  container.__langBarHandler = handler;
  container.addEventListener("click", handler);
}

/* ── 4. Interactive Orbital Constellation Map ───────────────────── */

function buildConstellationModel({ repos, events, coreMeta, manifest }) {
  const repoList = Array.isArray(repos) ? repos : [];
  const evList = Array.isArray(events) ? events : [];
  const coreList = Array.isArray(coreMeta) ? coreMeta : [];

  const repoById = new Map();
  for (const r of repoList) {
    const id = normId(r?.name || r?.full_name);
    if (id && !repoById.has(id)) repoById.set(id, r);
  }

  const coreById = new Map();
  for (const c of coreList) {
    const id = normId(c?.id || c?.repo);
    if (id && !coreById.has(id)) coreById.set(id, c);
  }

  const evStats = new Map();
  for (const ev of evList) {
    const id = normId(eventRepoName(ev));
    if (!id) continue;
    let st = evStats.get(id);
    if (!st) {
      st = { count: 0, latestMs: 0 };
      evStats.set(id, st);
    }
    st.count += 1;
    const ms = eventTimestampMs(ev);
    if (Number.isFinite(ms) && ms > st.latestMs) st.latestMs = ms;
  }

  const now = Date.now();
  const makeNode = (id, tier, fallbackName = "") => {
    const repo = repoById.get(id) || null;
    const core = coreById.get(id) || null;
    const st = evStats.get(id) || { count: 0, latestMs: 0 };
    const pushedMs = parseTimestampMs(repo?.pushed_at);
    const lastActiveMs = Math.max(st.latestMs || 0, Number.isFinite(pushedMs) ? pushedMs : 0);
    const ageMs = lastActiveMs > 0 ? Math.max(0, now - lastActiveMs) : Infinity;
    const name = repo?.name || (core?.repo ? shortRepoName(core.repo) : core?.id) || fallbackName || id;
    const fullName = repo?.full_name || core?.repo || `bahira/${name}`;
    return {
      id,
      name,
      fullName,
      tier, // "hub" | "core" | "outer"
      repo,
      core,
      eventCount: st.count,
      lastActiveMs,
      ageMs,
      recency: ageMs < 86_400_000 ? "hot" : ageMs < 7 * 86_400_000 ? "warm" : "cold",
      x: 0,
      y: 0,
      r: 8,
    };
  };

  const hubId = "xeno";
  const nodes = [makeNode(hubId, "hub", "xeno")];
  const seen = new Set([hubId]);

  const innerCandidates =
    coreList.length > 0
      ? coreList.map((c) => normId(c?.id || c?.repo))
      : FALLBACK_CORE_IDS;

  for (const id of innerCandidates) {
    if (!id || seen.has(id)) continue;
    // Skip fallback IDs missing from repos; keep explicit coreMeta entries.
    if (coreList.length === 0 && !repoById.has(id)) continue;
    seen.add(id);
    nodes.push(makeNode(id, "core"));
    if (nodes.length >= 9) break; // up to 8 inner-ring satellites
  }

  // Outer arc: highest live activity, then most recent push, then stars.
  const outerMaxTotal = 15; // 1 hub + up to 14 satellites
  const outerCandidates = repoList
    .map((r) => {
      const id = normId(r?.name || r?.full_name);
      const st = evStats.get(id) || { count: 0, latestMs: 0 };
      const pushedMs = parseTimestampMs(r?.pushed_at);
      return { id, score: st.count * 1000 + (r?.stargazers_count || 0) * 2, latest: Number.isFinite(pushedMs) ? pushedMs : 0 };
    })
    .filter((item) => item.id && !seen.has(item.id))
    .sort((a, b) => b.score - a.score || b.latest - a.latest);

  for (const item of outerCandidates) {
    if (nodes.length >= outerMaxTotal) break;
    seen.add(item.id);
    nodes.push(makeNode(item.id, "outer"));
  }

  const nodeById = new Map(nodes.map((n) => [n.id, n]));

  // Aggregate real cross-mentions from manifest._cross_mentions.
  const mentionEdges = [];
  const edgeMap = new Map();
  const cm = manifest && typeof manifest._cross_mentions === "object" ? manifest._cross_mentions : null;
  if (cm) {
    for (const [srcRaw, targets] of Object.entries(cm)) {
      if (!targets || typeof targets !== "object") continue;
      const srcId = normId(srcRaw);
      if (!nodeById.has(srcId)) continue;
      for (const [dstRaw, countRaw] of Object.entries(targets)) {
        const dstId = normId(dstRaw);
        const count = Number(countRaw);
        if (!nodeById.has(dstId) || srcId === dstId || !Number.isFinite(count) || count <= 0) continue;
        const [a, b] = srcId < dstId ? [srcId, dstId] : [dstId, srcId];
        const key = `${a}::${b}`;
        let edge = edgeMap.get(key);
        if (!edge) {
          edge = { a, b, total: 0, ab: 0, ba: 0, type: "mention" };
          edgeMap.set(key, edge);
          mentionEdges.push(edge);
        }
        edge.total += count;
        if (srcId === a) edge.ab += count;
        else edge.ba += count;
      }
    }
  }

  // Subtle dashed hub links from xeno to each coreMeta satellite.
  const hubEdges = nodes
    .filter((n) => n.tier === "core")
    .map((n) => ({ a: hubId, b: n.id, total: 1, type: "hub" }));

  return { nodes, nodeById, mentionEdges, hubEdges };
}

function layoutConstellation(nodes, width, height) {
  const cx = width / 2;
  const cy = height / 2;
  const minDim = Math.min(width, height);
  const rInner = Math.max(66, Math.min(165, minDim * 0.25));
  const rOuter = Math.max(rInner + 52, Math.min(245, minDim * 0.41));

  const coreNodes = nodes.filter((n) => n.tier === "core");
  const outerNodes = nodes.filter((n) => n.tier === "outer");

  for (const n of nodes) {
    if (n.tier === "hub") {
      n.x = cx;
      n.y = cy;
      n.r = 16 + Math.min(7, Math.log2(1 + n.eventCount) * 1.8);
    }
  }

  coreNodes.forEach((n, i) => {
    const angle = -Math.PI / 2 + (i * Math.PI * 2) / Math.max(1, coreNodes.length);
    n.x = cx + Math.cos(angle) * rInner;
    n.y = cy + Math.sin(angle) * rInner;
    n.angle = angle;
    n.r = 9 + Math.min(7, Math.log2(1 + n.eventCount) * 1.8);
  });

  const outerOffset = -Math.PI / 2 + Math.PI / Math.max(2, outerNodes.length);
  outerNodes.forEach((n, i) => {
    const angle = outerOffset + (i * Math.PI * 2) / Math.max(1, outerNodes.length);
    n.x = cx + Math.cos(angle) * rOuter;
    n.y = cy + Math.sin(angle) * rOuter;
    n.angle = angle;
    n.r = 7 + Math.min(6, Math.log2(1 + n.eventCount) * 1.6);
  });

  return { cx, cy, rInner, rOuter };
}

function drawConstellation(canvas) {
  const st = canvas.__constellationState;
  if (!st) return;
  const { ctx, width, height } = setupHiDPICanvas(canvas, 760, 480);
  const { nodes, nodeById, mentionEdges, hubEdges } = st.model;
  const { cx, cy, rInner, rOuter } = layoutConstellation(nodes, width, height);
  st.width = width;
  st.height = height;

  // Background fill.
  ctx.fillStyle = PALETTE.bg;
  ctx.fillRect(0, 0, width, height);

  // Subtle radial observatory glow.
  const bgGlow = ctx.createRadialGradient(cx, cy, 12, cx, cy, Math.max(width, height) * 0.55);
  bgGlow.addColorStop(0, "rgba(233,162,59,0.08)");
  bgGlow.addColorStop(0.45, "rgba(95,183,178,0.025)");
  bgGlow.addColorStop(1, "rgba(11,13,15,0)");
  ctx.fillStyle = bgGlow;
  ctx.fillRect(0, 0, width, height);

  // Orbital rings.
  ctx.save();
  ctx.strokeStyle = "rgba(51,64,74,0.45)";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.arc(cx, cy, rInner, 0, Math.PI * 2);
  ctx.stroke();

  if (nodes.some((n) => n.tier === "outer")) {
    ctx.setLineDash([3, 6]);
    ctx.strokeStyle = "rgba(35,42,49,0.85)";
    ctx.beginPath();
    ctx.arc(cx, cy, rOuter, 0, Math.PI * 2);
    ctx.stroke();
  }
  ctx.restore();

  // Subtle cardinal crosshair ticks.
  ctx.save();
  ctx.strokeStyle = "rgba(35,42,49,0.7)";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(cx - rOuter - 12, cy);
  ctx.lineTo(cx - rInner + 20, cy);
  ctx.moveTo(cx + rInner - 20, cy);
  ctx.lineTo(cx + rOuter + 12, cy);
  ctx.moveTo(cx, cy - rOuter - 12);
  ctx.lineTo(cx, cy - rInner + 20);
  ctx.moveTo(cx, cy + rInner - 20);
  ctx.lineTo(cx, cy + rOuter + 12);
  ctx.stroke();
  ctx.restore();

  const focusId = st.hoveredId || st.selectedId || null;

  // Dashed hub links to core satellites.
  ctx.save();
  ctx.setLineDash([4, 5]);
  for (const e of hubEdges) {
    const a = nodeById.get(e.a);
    const b = nodeById.get(e.b);
    if (!a || !b) continue;
    const active = focusId && (focusId === a.id || focusId === b.id);
    ctx.strokeStyle = active ? "rgba(233,162,59,0.55)" : "rgba(92,102,112,0.34)";
    ctx.lineWidth = active ? 1.4 : 1;
    ctx.beginPath();
    ctx.moveTo(a.x, a.y);
    ctx.lineTo(b.x, b.y);
    ctx.stroke();
  }
  ctx.restore();

  // Cross-mention edges scaled by mention count.
  const maxMentions = Math.max(1, ...mentionEdges.map((e) => e.total));
  for (const e of mentionEdges) {
    const a = nodeById.get(e.a);
    const b = nodeById.get(e.b);
    if (!a || !b) continue;
    const active = focusId && (focusId === a.id || focusId === b.id);
    const weight = Math.log2(1 + e.total) / Math.log2(1 + maxMentions);
    const lw = 1 + weight * 3.5;

    // Slight curve away from exact hub center to stay readable.
    const mx = (a.x + b.x) / 2;
    const my = (a.y + b.y) / 2;
    const dx = b.x - a.x;
    const dy = b.y - a.y;
    const len = Math.hypot(dx, dy) || 1;
    const cpx = mx + (-dy / len) * 18;
    const cpy = my + (dx / len) * 18;

    ctx.save();
    ctx.strokeStyle = active
      ? "rgba(244,193,112,0.88)"
      : focusId
        ? "rgba(95,183,178,0.12)"
        : `rgba(95,183,178,${(0.24 + weight * 0.42).toFixed(2)})`;
    ctx.lineWidth = active ? lw + 0.8 : lw;
    ctx.beginPath();
    ctx.moveTo(a.x, a.y);
    ctx.quadraticCurveTo(cpx, cpy, b.x, b.y);
    ctx.stroke();
    ctx.restore();
  }

  // Draw nodes & halos.
  for (const n of nodes) {
    const isSelected = st.selectedId && n.id === st.selectedId;
    const isHovered = st.hoveredId && n.id === st.hoveredId;
    const isDim = focusId && !isSelected && !isHovered && focusId !== n.id &&
      !hubEdges.some((e) => (e.a === focusId && e.b === n.id) || (e.b === focusId && e.a === n.id)) &&
      !mentionEdges.some((e) => (e.a === focusId && e.b === n.id) || (e.b === focusId && e.a === n.id));

    const accent =
      n.recency === "hot"
        ? n.tier === "hub" ? PALETTE.amberHi : PALETTE.green
        : n.recency === "warm"
          ? PALETTE.teal
          : PALETTE.inkFaint;

    ctx.save();
    ctx.globalAlpha = isDim ? 0.35 : 1;

    // Recency glow halo.
    if (n.recency === "hot" || n.tier === "hub" || isHovered || isSelected) {
      const glowR = n.r + (n.recency === "hot" ? 13 : 9);
      const grad = ctx.createRadialGradient(n.x, n.y, n.r * 0.4, n.x, n.y, glowR);
      if (n.recency === "hot") {
        grad.addColorStop(0, n.tier === "hub" ? "rgba(233,162,59,0.45)" : "rgba(111,191,115,0.42)");
        grad.addColorStop(1, "rgba(0,0,0,0)");
      } else if (n.recency === "warm") {
        grad.addColorStop(0, "rgba(95,183,178,0.34)");
        grad.addColorStop(1, "rgba(0,0,0,0)");
      } else {
        grad.addColorStop(0, "rgba(233,162,59,0.25)");
        grad.addColorStop(1, "rgba(0,0,0,0)");
      }
      ctx.fillStyle = grad;
      ctx.beginPath();
      ctx.arc(n.x, n.y, glowR, 0, Math.PI * 2);
      ctx.fill();
    }

    // Pulse ring for <24h active repos.
    if (n.recency === "hot") {
      ctx.strokeStyle = n.tier === "hub" ? "rgba(244,193,112,0.55)" : "rgba(111,191,115,0.55)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.arc(n.x, n.y, n.r + 5, 0, Math.PI * 2);
      ctx.stroke();
    }

    // Selected / hover outer ring.
    if (isSelected || isHovered) {
      ctx.strokeStyle = isSelected ? PALETTE.teal : PALETTE.amberHi;
      ctx.lineWidth = isSelected ? 2.2 : 1.5;
      ctx.beginPath();
      ctx.arc(n.x, n.y, n.r + (n.recency === "hot" ? 8 : 5), 0, Math.PI * 2);
      ctx.stroke();
    }

    // Node body.
    ctx.fillStyle = n.tier === "hub" ? "#1d1710" : PALETTE.panel;
    ctx.strokeStyle = n.tier === "hub" ? PALETTE.amber : accent;
    ctx.lineWidth = n.tier === "hub" ? 2.2 : 1.6;
    ctx.beginPath();
    ctx.arc(n.x, n.y, n.r, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();

    // Inner dot.
    ctx.fillStyle = n.tier === "hub" ? PALETTE.amberHi : accent;
    ctx.beginPath();
    ctx.arc(n.x, n.y, Math.max(2.5, n.r * 0.34), 0, Math.PI * 2);
    ctx.fill();

    // Node label.
    const label = truncateText(ctx, n.name, 108);
    ctx.font = n.tier === "hub" ? `600 11.5px ${MONO_FONT}` : `500 10.5px ${MONO_FONT}`;
    const lx = n.x;
    const ly = n.tier === "hub" ? n.y + n.r + 14 : Math.sin(n.angle) > 0.25 ? n.y + n.r + 13 : n.y - n.r - 7;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";

    const tw = ctx.measureText(label).width;
    ctx.fillStyle = "rgba(11,13,15,0.82)";
    roundedRectPath(ctx, lx - tw / 2 - 4, ly - 7, tw + 8, 14, 3);
    ctx.fill();

    ctx.fillStyle = isSelected || isHovered || n.tier === "hub" ? PALETTE.ink : n.tier === "core" ? PALETTE.inkDim : PALETTE.inkFaint;
    ctx.fillText(label, lx, ly);

    ctx.restore();
  }

  // Bottom-left compact legend.
  const legX = 12;
  const legY = height - 62;
  ctx.save();
  ctx.fillStyle = "rgba(15,18,22,0.86)";
  ctx.strokeStyle = PALETTE.line;
  ctx.lineWidth = 1;
  roundedRectPath(ctx, legX, legY, 178, 50, 4);
  ctx.fill();
  ctx.stroke();

  ctx.font = `10px ${MONO_FONT}`;
  ctx.textBaseline = "middle";
  ctx.textAlign = "left";

  const drawDot = (x, y, c, lbl) => {
    ctx.fillStyle = c;
    ctx.beginPath();
    ctx.arc(x, y, 3.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = PALETTE.inkDim;
    ctx.fillText(lbl, x + 8, y);
  };

  drawDot(legX + 10, legY + 15, PALETTE.green, "<24h");
  drawDot(legX + 62, legY + 15, PALETTE.teal, "<7d");
  drawDot(legX + 110, legY + 15, PALETTE.inkFaint, "older");

  ctx.strokeStyle = "rgba(92,102,112,0.65)";
  ctx.setLineDash([3, 3]);
  ctx.beginPath();
  ctx.moveTo(legX + 7, legY + 35);
  ctx.lineTo(legX + 23, legY + 35);
  ctx.stroke();
  ctx.setLineDash([]);
  ctx.fillStyle = PALETTE.inkDim;
  ctx.fillText("core link", legX + 28, legY + 35);

  ctx.strokeStyle = PALETTE.teal;
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(legX + 94, legY + 35);
  ctx.lineTo(legX + 110, legY + 35);
  ctx.stroke();
  ctx.fillStyle = PALETTE.inkDim;
  ctx.fillText("mention", legX + 115, legY + 35);
  ctx.restore();
}

function findConstellationNode(st, x, y) {
  let hit = null;
  let bestDist = Infinity;
  for (const n of st.model.nodes) {
    const d = Math.hypot(x - n.x, y - n.y);
    const hitR = n.r + 7;
    if (d <= hitR && d < bestDist) {
      bestDist = d;
      hit = n;
    }
  }
  return hit;
}

export function renderConstellationGraph(canvas, opts = {}) {
  if (!canvas || typeof canvas.getContext !== "function") return;
  const { repos = [], events = [], coreMeta = [], manifest = null, selectedId = null, onSelect = null } = opts;

  const prev = canvas.__constellationState;
  const model = buildConstellationModel({ repos, events, coreMeta, manifest });
  const normalizedSelected = selectedId ? normId(selectedId) : null;

  canvas.__constellationState = {
    model,
    selectedId: normalizedSelected,
    hoveredId: prev ? prev.hoveredId : null,
    onSelect: typeof onSelect === "function" ? onSelect : null,
    width: 0,
    height: 0,
  };

  drawConstellation(canvas);

  if (!canvas.__constellationBound) {
    canvas.__constellationBound = true;
    const tip = ensureTooltip(canvas, "__constellationTip");

    canvas.addEventListener("mousemove", (ev) => {
      const st = canvas.__constellationState;
      if (!st) return;
      const rect = canvas.getBoundingClientRect();
      const x = ev.clientX - rect.left;
      const y = ev.clientY - rect.top;
      const hit = findConstellationNode(st, x, y);
      const nextHover = hit ? hit.id : null;

      if (nextHover !== st.hoveredId) {
        st.hoveredId = nextHover;
        drawConstellation(canvas);
      }

      canvas.style.cursor = hit ? "pointer" : "default";
      if (hit) {
        const mentionCount = st.model.mentionEdges
          .filter((e) => e.a === hit.id || e.b === hit.id)
          .reduce((sum, e) => sum + e.total, 0);
        const lang = hit.repo?.language || hit.core?.primary_language || "—";
        const statusLbl = hit.recency === "hot" ? "<24h active" : hit.recency === "warm" ? "<7d active" : "older";
        const role = hit.core?.role ? `<div style="color:${PALETTE.inkDim};margin-top:3px;">${esc(hit.core.role.slice(0, 120))}${hit.core.role.length > 120 ? "…" : ""}</div>` : "";
        showTooltip(
          tip,
          ev.clientX,
          ev.clientY,
          [
            `<div style="color:${PALETTE.amberHi};font-weight:600;">${esc(hit.fullName)}</div>`,
            `<div style="color:${PALETTE.inkDim};margin-top:2px;">${esc(hit.tier)} · ${esc(lang)} · ${esc(statusLbl)}</div>`,
            `<div style="margin-top:3px;">events: <strong>${fmtNum(hit.eventCount)}</strong>${mentionCount > 0 ? ` · mentions: <strong>${fmtNum(mentionCount)}</strong>` : ""}</div>`,
            role,
          ].join(""),
        );
      } else {
        hideTooltip(tip);
      }
    });

    canvas.addEventListener("mouseleave", () => {
      const st = canvas.__constellationState;
      if (!st) return;
      if (st.hoveredId !== null) {
        st.hoveredId = null;
        drawConstellation(canvas);
      }
      canvas.style.cursor = "default";
      hideTooltip(tip);
    });

    canvas.addEventListener("click", (ev) => {
      const st = canvas.__constellationState;
      if (!st) return;
      const rect = canvas.getBoundingClientRect();
      const x = ev.clientX - rect.left;
      const y = ev.clientY - rect.top;
      const hit = findConstellationNode(st, x, y);
      if (!hit) return;
      st.selectedId = hit.id;
      drawConstellation(canvas);
      if (typeof st.onSelect === "function") st.onSelect(hit);
    });
  }
}

/* ── 5. SPEAR WASM Kernel Curve Canvas ──────────────────────────── */

export function renderKernelCurveCanvas(canvas, points, currentX, { title = "", unit = "" } = {}) {
  if (!canvas || typeof canvas.getContext !== "function") return;
  const { ctx, width, height } = setupHiDPICanvas(canvas, 600, 260);

  ctx.fillStyle = PALETTE.bg;
  ctx.fillRect(0, 0, width, height);

  const raw = Array.isArray(points) ? points : [];
  const valid = raw.filter((p) => p && Number.isFinite(p.x) && Number.isFinite(p.y));

  const pad = { top: 28, right: 16, bottom: 26, left: 16 };
  const plotW = Math.max(40, width - pad.left - pad.right);
  const plotH = Math.max(40, height - pad.top - pad.bottom);

  // Subtle background grid.
  ctx.save();
  ctx.strokeStyle = "rgba(35,42,49,0.75)";
  ctx.lineWidth = 1;
  for (let i = 0; i <= 4; i++) {
    const gy = pad.top + (plotH * i) / 4;
    ctx.beginPath();
    ctx.moveTo(pad.left, gy);
    ctx.lineTo(pad.left + plotW, gy);
    ctx.stroke();
  }
  for (let i = 0; i <= 6; i++) {
    const gx = pad.left + (plotW * i) / 6;
    ctx.beginPath();
    ctx.moveTo(gx, pad.top);
    ctx.lineTo(gx, pad.top + plotH);
    ctx.stroke();
  }
  ctx.restore();

  if (valid.length === 0) {
    ctx.fillStyle = PALETTE.inkFaint;
    ctx.font = `11px ${MONO_FONT}`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText("No finite curve samples", width / 2, height / 2);
    return;
  }

  let minX = Infinity;
  let maxX = -Infinity;
  let minY = Infinity;
  let maxY = -Infinity;
  for (const p of valid) {
    if (p.x < minX) minX = p.x;
    if (p.x > maxX) maxX = p.x;
    if (p.y < minY) minY = p.y;
    if (p.y > maxY) maxY = p.y;
  }

  if (minX === maxX) {
    minX -= 1;
    maxX += 1;
  }
  const spanY = maxY - minY;
  const padY = spanY === 0 ? 1 : spanY * 0.12;
  const loY = minY - padY;
  const hiY = maxY + padY;

  const toX = (x) => pad.left + ((x - minX) / (maxX - minX)) * plotW;
  const toY = (y) => pad.top + (1 - (y - loY) / (hiY - loY)) * plotH;

  // Zero axes inside plot.
  ctx.save();
  ctx.strokeStyle = PALETTE.lineHi;
  ctx.lineWidth = 1;
  if (loY <= 0 && hiY >= 0) {
    const y0 = toY(0);
    ctx.beginPath();
    ctx.moveTo(pad.left, y0);
    ctx.lineTo(pad.left + plotW, y0);
    ctx.stroke();
  }
  if (minX <= 0 && maxX >= 0) {
    const x0 = toX(0);
    ctx.beginPath();
    ctx.moveTo(x0, pad.top);
    ctx.lineTo(x0, pad.top + plotH);
    ctx.stroke();
  }
  ctx.restore();

  // Fill gradient under curve down to baseline (0 clamped inside plot).
  const baseY = Math.max(pad.top, Math.min(pad.top + plotH, toY(0)));
  const fillGrad = ctx.createLinearGradient(0, pad.top, 0, pad.top + plotH);
  fillGrad.addColorStop(0, "rgba(233,162,59,0.28)");
  fillGrad.addColorStop(1, "rgba(233,162,59,0.02)");

  const drawSegments = (strokeOnly) => {
    let seg = [];
    const flush = () => {
      if (seg.length === 0) return;
      ctx.beginPath();
      seg.forEach((p, idx) => {
        const px = toX(p.x);
        const py = toY(p.y);
        if (idx === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      if (!strokeOnly && seg.length > 1) {
        ctx.lineTo(toX(seg[seg.length - 1].x), baseY);
        ctx.lineTo(toX(seg[0].x), baseY);
        ctx.closePath();
        ctx.fillStyle = fillGrad;
        ctx.fill();
      } else if (strokeOnly) {
        ctx.stroke();
      }
      seg = [];
    };

    for (const p of raw) {
      if (p && Number.isFinite(p.x) && Number.isFinite(p.y)) seg.push(p);
      else flush();
    }
    flush();
  };

  drawSegments(false);

  // Glowing amber curve stroke.
  ctx.save();
  ctx.strokeStyle = PALETTE.amber;
  ctx.lineWidth = 2;
  ctx.lineJoin = "round";
  ctx.shadowColor = "rgba(233,162,59,0.6)";
  ctx.shadowBlur = 8;
  drawSegments(true);
  ctx.restore();

  // Crosshair at currentX.
  let curY = NaN;
  const cxVal = Number(currentX);
  if (Number.isFinite(cxVal)) {
    const clampedX = Math.max(minX, Math.min(maxX, cxVal));
    // Interpolate between bracketing finite points when available.
    const sorted = valid.slice().sort((a, b) => a.x - b.x);
    let left = sorted[0];
    let right = sorted[sorted.length - 1];
    for (let i = 0; i < sorted.length; i++) {
      if (sorted[i].x <= clampedX) left = sorted[i];
      if (sorted[i].x >= clampedX) {
        right = sorted[i];
        break;
      }
    }
    if (right.x === left.x) {
      curY = left.y;
    } else {
      const t = (clampedX - left.x) / (right.x - left.x);
      curY = left.y + t * (right.y - left.y);
    }

    const px = toX(clampedX);
    const py = toY(curY);

    ctx.save();
    ctx.strokeStyle = "rgba(95,183,178,0.65)";
    ctx.lineWidth = 1;
    ctx.setLineDash([3, 4]);
    ctx.beginPath();
    ctx.moveTo(px, pad.top);
    ctx.lineTo(px, pad.top + plotH);
    ctx.stroke();
    ctx.restore();

    ctx.save();
    ctx.fillStyle = "rgba(244,193,112,0.28)";
    ctx.beginPath();
    ctx.arc(px, py, 9, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle = PALETTE.amberHi;
    ctx.strokeStyle = PALETTE.bg;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(px, py, 4.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
    ctx.restore();
  }

  // Corner readouts.
  const uSuffix = unit ? ` ${unit}` : "";
  ctx.save();
  ctx.font = `10.5px ${MONO_FONT}`;
  ctx.textBaseline = "top";

  ctx.textAlign = "left";
  ctx.fillStyle = PALETTE.inkDim;
  const topLeft = title ? `${title} · max ${fmtCompact(maxY)}${uSuffix}` : `max ${fmtCompact(maxY)}${uSuffix}`;
  ctx.fillText(topLeft, pad.left, 8);

  if (Number.isFinite(cxVal) && Number.isFinite(curY)) {
    ctx.textAlign = "right";
    ctx.fillStyle = PALETTE.amberHi;
    ctx.fillText(`f(${fmtCompact(cxVal)}) = ${fmtCompact(curY)}${uSuffix}`, width - pad.right, 8);
  }

  ctx.textBaseline = "bottom";
  ctx.textAlign = "left";
  ctx.fillStyle = PALETTE.inkFaint;
  ctx.fillText(`min ${fmtCompact(minY)}${uSuffix}`, pad.left, height - 7);

  ctx.textAlign = "right";
  ctx.fillText(`x ∈ [${fmtCompact(minX)}, ${fmtCompact(maxX)}]`, width - pad.right, height - 7);
  ctx.restore();
}

/* ── 6. Pareto Cost vs Accuracy Scatter Plot ────────────────────── */

const LOG_Y_MIN = -36; // 1e-36 (higher accuracy -> UP)
const LOG_Y_MAX = 2;   // 1e+2  (lower accuracy -> DOWN)
const Y_TICKS = [-36, -30, -15, -6, -2, 0, 2];
const X_TICKS_ALL = [1, 2, 5, 10, 20, 50, 100, 300, 1000, 5000, 10000];

function kernelColor(level) {
  if (level === 5) return PALETTE.green;
  if (level >= 3) return PALETTE.amber;
  return PALETTE.muted;
}

function fmtCostTick(v) {
  return v >= 1000 ? `${v / 1000}k` : String(v);
}

function fmtMseTick(exp) {
  if (exp === 0) return "1";
  return `1e${exp}`;
}

function buildParetoModel(kernels, width, height) {
  const list = Array.isArray(kernels) ? kernels : [];
  const pad = { top: 34, right: 24, bottom: 38, left: 56 };
  const plotW = Math.max(80, width - pad.left - pad.right);
  const plotH = Math.max(80, height - pad.top - pad.bottom);

  const valid = [];
  let missingCost = 0;
  let maxFc = 100;

  for (const k of list) {
    if (!k || typeof k !== "object") continue;
    const fc = typeof k.fc === "number" && Number.isFinite(k.fc) && k.fc >= 0 ? k.fc : NaN;
    if (!Number.isFinite(fc)) {
      missingCost += 1;
      continue;
    }
    const rawM = typeof k.m === "number" && Number.isFinite(k.m) ? k.m : 1;
    const logM = Math.log10(Math.max(rawM, 1e-36));
    const clippedHigh = logM > LOG_Y_MAX;
    const clampedLogM = Math.max(LOG_Y_MIN, Math.min(LOG_Y_MAX, logM));
    if (fc > maxFc) maxFc = fc;
    valid.push({ k, fc, rawM, logM, clampedLogM, clippedHigh });
  }

  const minLogX = 0; // log10(1)
  const maxLogX = Math.max(2, Math.ceil(Math.log10(Math.max(10, maxFc)) * 10) / 10);

  const toX = (fc) => {
    const lx = Math.log10(Math.max(1, fc));
    return pad.left + ((lx - minLogX) / (maxLogX - minLogX)) * plotW;
  };
  const toY = (logM) => {
    // Inverted so lower MSE (more negative logM) is UP.
    return pad.top + ((logM - LOG_Y_MIN) / (LOG_Y_MAX - LOG_Y_MIN)) * plotH;
  };

  const points = valid.map((item) => ({
    ...item,
    x: toX(item.fc),
    y: toY(item.clampedLogM),
    r: item.k.ff ? 4.8 : 4,
  }));

  // Compute Pareto frontier (non-dominated: increasing fc, strictly improving m).
  const byCost = points.slice().sort((a, b) => a.fc - b.fc || a.clampedLogM - b.clampedLogM);
  const frontier = [];
  let bestLogM = Infinity;
  for (const pt of byCost) {
    if (pt.clampedLogM < bestLogM) {
      bestLogM = pt.clampedLogM;
      frontier.push(pt);
    }
  }

  return { pad, plotW, plotH, minLogX, maxLogX, toX, toY, points, frontier, missingCost, total: list.length };
}

function drawPareto(canvas) {
  const st = canvas.__paretoState;
  if (!st) return;
  const { ctx, width, height } = setupHiDPICanvas(canvas, 760, 360);
  const model = buildParetoModel(st.kernels, width, height);
  st.model = model;
  const { pad, plotW, plotH, maxLogX, toX, toY, points, frontier, missingCost } = model;

  ctx.fillStyle = PALETTE.bg;
  ctx.fillRect(0, 0, width, height);

  // Subtle grid.
  ctx.save();
  ctx.strokeStyle = "rgba(35,42,49,0.8)";
  ctx.lineWidth = 1;
  ctx.font = `10px ${MONO_FONT}`;

  for (const exp of Y_TICKS) {
    const y = toY(exp);
    ctx.beginPath();
    ctx.moveTo(pad.left, y);
    ctx.lineTo(pad.left + plotW, y);
    ctx.stroke();

    ctx.fillStyle = PALETTE.inkFaint;
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    ctx.fillText(fmtMseTick(exp), pad.left - 8, y);
  }

  const xTicks = X_TICKS_ALL.filter((v) => Math.log10(v) <= maxLogX + 0.01);
  for (const v of xTicks) {
    const x = toX(v);
    ctx.beginPath();
    ctx.moveTo(x, pad.top);
    ctx.lineTo(x, pad.top + plotH);
    ctx.stroke();

    ctx.fillStyle = PALETTE.inkFaint;
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    ctx.fillText(fmtCostTick(v), x, pad.top + plotH + 7);
  }
  ctx.restore();

  // Plot frame.
  ctx.strokeStyle = PALETTE.lineHi;
  ctx.lineWidth = 1;
  ctx.strokeRect(pad.left, pad.top, plotW, plotH);

  // Axis directional label.
  ctx.save();
  ctx.font = `10.5px ${MONO_FONT}`;
  ctx.fillStyle = PALETTE.inkDim;
  ctx.textAlign = "left";
  ctx.textBaseline = "top";
  ctx.fillText("← lower cost · higher accuracy ↑", pad.left, 11);

  ctx.textAlign = "right";
  ctx.fillStyle = PALETTE.inkFaint;
  const note = missingCost > 0
    ? `${points.length} plotted · ${missingCost} no fc`
    : `${points.length} kernels plotted`;
  ctx.fillText(note, pad.left + plotW, 11);

  ctx.textAlign = "center";
  ctx.textBaseline = "bottom";
  ctx.fillStyle = PALETTE.inkFaint;
  ctx.fillText("ALU cost (fc, log scale)", pad.left + plotW / 2, height - 5);
  ctx.restore();

  if (points.length === 0) {
    ctx.fillStyle = PALETTE.inkFaint;
    ctx.font = `11px ${MONO_FONT}`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText("No kernel data available", pad.left + plotW / 2, pad.top + plotH / 2);
    return;
  }

  // Pareto frontier dashed teal step line.
  if (frontier.length > 1) {
    ctx.save();
    ctx.strokeStyle = "rgba(95,183,178,0.48)";
    ctx.lineWidth = 1.4;
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    frontier.forEach((pt, idx) => {
      if (idx === 0) ctx.moveTo(pt.x, pt.y);
      else ctx.lineTo(pt.x, pt.y);
    });
    ctx.stroke();
    ctx.restore();
  }

  // Draw dots.
  for (const pt of points) {
    const isSel = st.selectedId && pt.k.i === st.selectedId;
    const isHov = st.hoveredId && pt.k.i === st.hoveredId;
    const color = kernelColor(pt.k.l);

    ctx.save();
    // Fast-slot gold halo ring.
    if (pt.k.ff) {
      ctx.strokeStyle = PALETTE.amberHi;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.arc(pt.x, pt.y, pt.r + 3.2, 0, Math.PI * 2);
      ctx.stroke();
    }

    // Selected teal outer ring.
    if (isSel) {
      ctx.strokeStyle = PALETTE.teal;
      ctx.lineWidth = 2.4;
      ctx.beginPath();
      ctx.arc(pt.x, pt.y, pt.r + 6.5, 0, Math.PI * 2);
      ctx.stroke();
    } else if (isHov) {
      ctx.strokeStyle = PALETTE.ink;
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.arc(pt.x, pt.y, pt.r + 5, 0, Math.PI * 2);
      ctx.stroke();
    }

    ctx.fillStyle = color;
    ctx.globalAlpha = isSel || isHov ? 1 : 0.88;
    if (pt.clippedHigh) {
      // Honest downward triangle for MSE > 1e+2 clamped to bottom axis.
      const s = pt.r + 0.5;
      ctx.beginPath();
      ctx.moveTo(pt.x - s, pt.y - s * 0.7);
      ctx.lineTo(pt.x + s, pt.y - s * 0.7);
      ctx.lineTo(pt.x, pt.y + s);
      ctx.closePath();
      ctx.fill();
    } else {
      ctx.beginPath();
      ctx.arc(pt.x, pt.y, isSel || isHov ? pt.r + 1.2 : pt.r, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.restore();
  }

  // Callout label for selected kernel.
  if (st.selectedId) {
    const selPt = points.find((p) => p.k.i === st.selectedId);
    if (selPt) {
      ctx.save();
      ctx.font = `600 10.5px ${MONO_FONT}`;
      const label = selPt.k.i;
      const tw = ctx.measureText(label).width;
      let lx = selPt.x + 12;
      let ly = selPt.y - 12;
      if (lx + tw + 12 > pad.left + plotW) lx = selPt.x - tw - 16;
      if (ly < pad.top + 8) ly = selPt.y + 12;
      ctx.fillStyle = "rgba(15,18,22,0.92)";
      ctx.strokeStyle = PALETTE.teal;
      ctx.lineWidth = 1;
      roundedRectPath(ctx, lx - 5, ly - 9, tw + 10, 18, 3);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = PALETTE.ink;
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      ctx.fillText(label, lx, ly);
      ctx.restore();
    }
  }

  // Compact bottom-left legend inside plot.
  const lx = pad.left + 8;
  const ly = pad.top + plotH - 28;
  ctx.save();
  ctx.fillStyle = "rgba(15,18,22,0.84)";
  ctx.strokeStyle = PALETTE.line;
  ctx.lineWidth = 1;
  roundedRectPath(ctx, lx, ly, 232, 22, 3);
  ctx.fill();
  ctx.stroke();

  ctx.font = `9.5px ${MONO_FONT}`;
  ctx.textBaseline = "middle";
  ctx.textAlign = "left";

  const drawItem = (x, color, text, ring = false) => {
    if (ring) {
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.arc(x, ly + 11, 3.8, 0, Math.PI * 2);
      ctx.stroke();
    } else {
      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.arc(x, ly + 11, 3.5, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.fillStyle = PALETTE.inkDim;
    ctx.fillText(text, x + 7, ly + 11);
  };

  drawItem(lx + 10, PALETTE.green, "L5");
  drawItem(lx + 42, PALETTE.amber, "L3–4");
  drawItem(lx + 88, PALETTE.muted, "L0–2");
  drawItem(lx + 134, PALETTE.amberHi, "fast-slot", true);
  ctx.restore();
}

function findParetoPoint(st, x, y) {
  if (!st.model) return null;
  let best = null;
  let bestDist = 14;
  for (const pt of st.model.points) {
    const d = Math.hypot(x - pt.x, y - pt.y);
    if (d <= bestDist) {
      bestDist = d;
      best = pt;
    }
  }
  return best;
}

export function renderParetoScatterCanvas(canvas, kernels, { selectedId = null, onSelect = null } = {}) {
  if (!canvas || typeof canvas.getContext !== "function") return;
  const prev = canvas.__paretoState;

  canvas.__paretoState = {
    kernels: Array.isArray(kernels) ? kernels : [],
    selectedId: selectedId || null,
    hoveredId: prev ? prev.hoveredId : null,
    onSelect: typeof onSelect === "function" ? onSelect : null,
    model: null,
  };

  drawPareto(canvas);

  if (!canvas.__paretoBound) {
    canvas.__paretoBound = true;
    const tip = ensureTooltip(canvas, "__paretoTip");

    canvas.addEventListener("mousemove", (ev) => {
      const st = canvas.__paretoState;
      if (!st) return;
      const rect = canvas.getBoundingClientRect();
      const x = ev.clientX - rect.left;
      const y = ev.clientY - rect.top;
      const hit = findParetoPoint(st, x, y);
      const nextHover = hit ? hit.k.i : null;

      if (nextHover !== st.hoveredId) {
        st.hoveredId = nextHover;
        drawPareto(canvas);
      }

      canvas.style.cursor = hit ? "pointer" : "default";
      if (hit) {
        const k = hit.k;
        const speedStr = k.fvi?.s != null
          ? ` · ×${esc(k.fvi.s)} vs ${esc(k.fvi.l || "ref")}`
          : k.sp != null
            ? ` · ×${esc(k.sp)} vs exact`
            : "";
        const fastRow = k.ff
          ? `<div style="color:${PALETTE.amberHi};margin-top:3px;">fast-slot: ${k.fs != null ? `${esc(k.fs)} u` : "—"} · MSE ${esc(fmtMse(k.fm))}${k.fvi?.s != null ? ` · ×${esc(k.fvi.s)}` : ""}</div>`
          : "";
        showTooltip(
          tip,
          ev.clientX,
          ev.clientY,
          [
            `<div style="color:${PALETTE.ink};font-weight:600;">${esc(k.t || k.i)}</div>`,
            `<div style="color:${PALETTE.teal};font-size:10px;">${esc(k.i)}</div>`,
            `<div style="margin-top:3px;">MSE: <strong>${esc(fmtMse(k.m))}</strong>${hit.clippedHigh ? " (clamped)" : ""}</div>`,
            `<div>Level: <strong>L${esc(k.l ?? "?")}</strong> · cost: <strong>${esc(k.fc)} u</strong>${speedStr}</div>`,
            fastRow,
          ].join(""),
        );
      } else {
        hideTooltip(tip);
      }
    });

    canvas.addEventListener("mouseleave", () => {
      const st = canvas.__paretoState;
      if (!st) return;
      if (st.hoveredId !== null) {
        st.hoveredId = null;
        drawPareto(canvas);
      }
      canvas.style.cursor = "default";
      hideTooltip(tip);
    });

    canvas.addEventListener("click", (ev) => {
      const st = canvas.__paretoState;
      if (!st) return;
      const rect = canvas.getBoundingClientRect();
      const x = ev.clientX - rect.left;
      const y = ev.clientY - rect.top;
      const hit = findParetoPoint(st, x, y);
      if (!hit) return;
      st.selectedId = hit.k.i;
      drawPareto(canvas);
      if (typeof st.onSelect === "function") st.onSelect(hit.k);
    });
  }
}
