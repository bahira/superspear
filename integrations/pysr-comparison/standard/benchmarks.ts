/**
 * Standard symbolic-regression benchmark suite (14 tasks) for the SPEAR vs PySR
 * head-to-head. Definitions come from the canonical benchmark collections:
 *
 *  - Nguyen-1/5/7/9 and Korns-1/4: UDSO DSO `benchmarks.csv`
 *    (brendenpetersen/deep-symbolic-optimization, dso/task/regression/benchmarks.csv)
 *  - Vladislavleva-1/2/6/7: same file (Vladislavleva-B/C/A)
 *  - Feynman I.8.14, I.27.6, I.29.16, II.11.28: AI-Feynman
 *    FeynmanEquations.csv (formula + variable ranges)
 *
 * Datasets are regenerated deterministically from those specs with fixed seeds
 * (DSO does not publish its draw seeds, so the points are not bit-identical to
 * the DSO CSVs; formulas, domains and sample sizes match the published specs).
 *
 * Strogatz ODE right-hand sides are intentionally not included: they need
 * derivative estimation / trajectory integration and are not plain y = f(x)
 * regression tasks. Documented as a residual gap in standard/README.md.
 */

export type Domain = Record<string, [number, number]>;

export type SampleSpec =
  | { mode: "uniform"; rows: number; seed: number; domain?: Domain }
  | { mode: "grid"; perVar: number; domain?: Domain };

export interface StandardBenchmark {
  id: string;
  family: "Nguyen" | "Vladislavleva" | "Korns" | "Feynman";
  name: string;
  source: string;
  formula: string;
  variables: string[];
  /** train sampling domain */
  domain: Domain;
  train: SampleSpec;
  test: SampleSpec;
  fn: (env: Record<string, number>) => number;
}

/** Small deterministic PRNG (mulberry32): identical datasets on every machine. */
function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const DSO = "UDSO DSO benchmarks.csv (brendenpetersen/deep-symbolic-optimization)";
const FEYNMAN = "AI-Feynman FeynmanEquations.csv (SJ001/AI-Feynman)";

export const STANDARD_BENCHMARKS: StandardBenchmark[] = [
  // ---------------------------------------------------------------- Nguyen
  {
    id: "nguyen_1",
    family: "Nguyen",
    name: "Nguyen-1",
    source: `${DSO} — Nguyen-1 (Koza set)`,
    formula: "x1^3 + x1^2 + x1",
    variables: ["x1"],
    domain: { x1: [-1, 1] },
    train: { mode: "uniform", rows: 20, seed: 6201 },
    test: { mode: "grid", perVar: 401 },
    fn: ({ x1 }) => x1 ** 3 + x1 ** 2 + x1,
  },
  {
    id: "nguyen_5",
    family: "Nguyen",
    name: "Nguyen-5",
    source: `${DSO} — Nguyen-5 (Koza set)`,
    formula: "sin(x1^2) * cos(x1) - 1",
    variables: ["x1"],
    domain: { x1: [-1, 1] },
    train: { mode: "uniform", rows: 20, seed: 6205 },
    test: { mode: "grid", perVar: 401 },
    fn: ({ x1 }) => Math.sin(x1 ** 2) * Math.cos(x1) - 1,
  },
  {
    id: "nguyen_7",
    family: "Nguyen",
    name: "Nguyen-7",
    source: `${DSO} — Nguyen-7 (Koza set)`,
    formula: "log(x1 + 1) + log(x1^2 + 1)",
    variables: ["x1"],
    domain: { x1: [0, 2] },
    train: { mode: "uniform", rows: 20, seed: 6207 },
    test: { mode: "grid", perVar: 401 },
    fn: ({ x1 }) => Math.log(x1 + 1) + Math.log(x1 ** 2 + 1),
  },
  {
    id: "nguyen_9",
    family: "Nguyen",
    name: "Nguyen-9",
    source: `${DSO} — Nguyen-9 (Koza set)`,
    formula: "sin(x1) + sin(x2^2)",
    variables: ["x1", "x2"],
    domain: { x1: [0, 1], x2: [0, 1] },
    train: { mode: "uniform", rows: 20, seed: 6209 },
    test: { mode: "grid", perVar: 21 },
    fn: ({ x1, x2 }) => Math.sin(x1) + Math.sin(x2 ** 2),
  },

  // --------------------------------------------------------- Vladislavleva
  {
    id: "vlad_1",
    family: "Vladislavleva",
    name: "Vladislavleva-1",
    source: `${DSO} — Vladislavleva-1 (train U[0.3,4,100]; test box [-0.5,10.5] x [-0.5,10.5])`,
    formula: "exp(-(x1 - 1)^2) / (1.2 + (x2 - 2.5)^2)",
    variables: ["x1", "x2"],
    domain: { x1: [0.3, 4], x2: [0.3, 4] },
    train: { mode: "uniform", rows: 100, seed: 6301 },
    // DSO test grid is 221x221 = 48,841 points; subsampled to 1,000 uniform
    // points over the same test box to bound evaluation cost.
    test: { mode: "uniform", rows: 1000, seed: 6302, domain: { x1: [-0.5, 10.5], x2: [-0.5, 10.5] } },
    fn: ({ x1, x2 }) => Math.exp(-((x1 - 1) ** 2)) / (1.2 + (x2 - 2.5) ** 2),
  },
  {
    id: "vlad_2",
    family: "Vladislavleva",
    name: "Vladislavleva-2",
    source: `${DSO} — Vladislavleva-2 (train E[0.05,10,0.1]; test E[-0.5,10.5,0.05])`,
    formula: "exp(-x1) * x1^3 * cos(x1) * sin(x1) * (cos(x1) * sin(x1)^2 - 1)",
    variables: ["x1"],
    domain: { x1: [0.05, 10] },
    train: { mode: "grid", perVar: 100 },
    test: { mode: "grid", perVar: 221, domain: { x1: [-0.5, 10.5] } },
    fn: ({ x1 }) =>
      Math.exp(-x1) * x1 ** 3 * Math.cos(x1) * Math.sin(x1) * (Math.cos(x1) * Math.sin(x1) ** 2 - 1),
  },
  {
    id: "vlad_6",
    family: "Vladislavleva",
    name: "Vladislavleva-6",
    source: `${DSO} — Vladislavleva-6 (train U[0.1,5.9,30]; test box [-0.05,6.05])`,
    formula: "6 * sin(x1) * cos(x2)",
    variables: ["x1", "x2"],
    domain: { x1: [0.1, 5.9], x2: [0.1, 5.9] },
    train: { mode: "uniform", rows: 30, seed: 6306 },
    // DSO test grid is 306x306 = 93,636 points; subsampled to 1,000 uniform
    // points over the same test box.
    test: { mode: "uniform", rows: 1000, seed: 6307, domain: { x1: [-0.05, 6.05], x2: [-0.05, 6.05] } },
    fn: ({ x1, x2 }) => 6 * Math.sin(x1) * Math.cos(x2),
  },
  {
    id: "vlad_7",
    family: "Vladislavleva",
    name: "Vladislavleva-7",
    source: `${DSO} — Vladislavleva-7 (train U[0.05,6.05,300]; test U[-0.25,6.35,1000])`,
    formula: "(x1 - 3) * (x2 - 3) + 2 * sin(x1 - 4) * (x2 - 4)",
    variables: ["x1", "x2"],
    domain: { x1: [0.05, 6.05], x2: [0.05, 6.05] },
    train: { mode: "uniform", rows: 300, seed: 6308 },
    test: { mode: "uniform", rows: 1000, seed: 6309, domain: { x1: [-0.25, 6.35], x2: [-0.25, 6.35] } },
    fn: ({ x1, x2 }) => (x1 - 3) * (x2 - 3) + 2 * Math.sin(x1 - 4) * (x2 - 4),
  },

  // ---------------------------------------------------------------- Korns
  {
    id: "korns_1",
    family: "Korns",
    name: "Korns-1",
    source: `${DSO} — Korns-1 (5 vars U[-50,50,100] train; test regenerated U[-50,50,500])`,
    formula: "1.57 + 24.3 * x4",
    variables: ["x1", "x2", "x3", "x4", "x5"],
    domain: { x1: [-50, 50], x2: [-50, 50], x3: [-50, 50], x4: [-50, 50], x5: [-50, 50] },
    train: { mode: "uniform", rows: 100, seed: 6401 },
    test: { mode: "uniform", rows: 500, seed: 6402 },
    fn: ({ x4 }) => 1.57 + 24.3 * x4,
  },
  {
    id: "korns_4",
    family: "Korns",
    name: "Korns-4",
    source: `${DSO} — Korns-4 (5 vars U[-50,50,100] train; test regenerated U[-50,50,500])`,
    formula: "0.13 * sin(x3) - 2.3",
    variables: ["x1", "x2", "x3", "x4", "x5"],
    domain: { x1: [-50, 50], x2: [-50, 50], x3: [-50, 50], x4: [-50, 50], x5: [-50, 50] },
    train: { mode: "uniform", rows: 100, seed: 6404 },
    test: { mode: "uniform", rows: 500, seed: 6405 },
    fn: ({ x3 }) => 0.13 * Math.sin(x3) - 2.3,
  },

  // -------------------------------------------------------------- Feynman
  {
    id: "feynman_I_8_14",
    family: "Feynman",
    name: "Feynman I.8.14",
    source: `${FEYNMAN} — I.8.14 (distance; ranges from CSV)`,
    formula: "sqrt((x2 - x1)^2 + (y2 - y1)^2)",
    variables: ["x1", "x2", "y1", "y2"],
    domain: { x1: [1, 5], x2: [1, 5], y1: [1, 5], y2: [1, 5] },
    train: { mode: "uniform", rows: 200, seed: 6501 },
    test: { mode: "uniform", rows: 500, seed: 6502 },
    fn: ({ x1, x2, y1, y2 }) => Math.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2),
  },
  {
    id: "feynman_I_27_6",
    family: "Feynman",
    name: "Feynman I.27.6",
    source: `${FEYNMAN} — I.27.6 (lens maker / series; ranges from CSV)`,
    formula: "1 / (1/d1 + n/d2)",
    variables: ["d1", "d2", "n"],
    domain: { d1: [1, 5], d2: [1, 5], n: [1, 5] },
    train: { mode: "uniform", rows: 200, seed: 6503 },
    test: { mode: "uniform", rows: 500, seed: 6504 },
    fn: ({ d1, d2, n }) => 1 / (1 / d1 + n / d2),
  },
  {
    id: "feynman_I_29_16",
    family: "Feynman",
    name: "Feynman I.29.16",
    source: `${FEYNMAN} — I.29.16 (wave interference; ranges from CSV)`,
    formula: "sqrt(x1^2 + x2^2 - 2*x1*x2*cos(theta1 - theta2))",
    variables: ["x1", "x2", "theta1", "theta2"],
    domain: { x1: [1, 5], x2: [1, 5], theta1: [1, 5], theta2: [1, 5] },
    train: { mode: "uniform", rows: 200, seed: 6505 },
    test: { mode: "uniform", rows: 500, seed: 6506 },
    fn: ({ x1, x2, theta1, theta2 }) =>
      Math.sqrt(Math.max(0, x1 ** 2 + x2 ** 2 - 2 * x1 * x2 * Math.cos(theta1 - theta2))),
  },
  {
    id: "feynman_II_11_28",
    family: "Feynman",
    name: "Feynman II.11.28",
    source: `${FEYNMAN} — II.11.28 (polarizability / Clausius-Mossotti; ranges from CSV n,alpha in [0,1])`,
    formula: "1 + n*alpha / (1 - n*alpha/3)",
    variables: ["n", "alpha"],
    domain: { n: [0, 1], alpha: [0, 1] },
    train: { mode: "uniform", rows: 200, seed: 6507 },
    test: { mode: "uniform", rows: 500, seed: 6508 },
    fn: ({ n, alpha }) => 1 + (n * alpha) / (1 - (n * alpha) / 3),
  },
];

export interface Dataset {
  vars: Record<string, Float64Array>;
  y: Float64Array;
  n: number;
}

export function sampleDataset(spec: StandardBenchmark, split: "train" | "test"): Dataset {
  const s = spec[split];
  const domain = s.domain ?? spec.domain;
  const names = spec.variables;
  const cols: Record<string, number[]> = {};
  for (const v of names) cols[v] = [];

  if (s.mode === "uniform") {
    const rng = mulberry32(s.seed);
    for (let i = 0; i < s.rows; i++) {
      for (const v of names) {
        const [lo, hi] = domain[v];
        cols[v].push(lo + rng() * (hi - lo));
      }
    }
  } else {
    // Full-factorial grid: perVar equally spaced values per variable, inclusive.
    const axes: Record<string, number[]> = {};
    for (const v of names) {
      const [lo, hi] = domain[v];
      const axis: number[] = [];
      for (let k = 0; k < s.perVar; k++) {
        axis.push(s.perVar === 1 ? lo : lo + ((hi - lo) * k) / (s.perVar - 1));
      }
      axes[v] = axis;
    }
    let rows: number[][] = [[]];
    for (const v of names) {
      const next: number[][] = [];
      for (const row of rows) for (const val of axes[v]) next.push([...row, val]);
      rows = next;
    }
    for (const row of rows) {
      for (let k = 0; k < names.length; k++) cols[names[k]].push(row[k]);
    }
  }

  const n = cols[names[0]].length;
  const vars: Record<string, Float64Array> = {};
  for (const v of names) vars[v] = Float64Array.from(cols[v]);
  const y = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const env: Record<string, number> = {};
    for (const v of names) env[v] = vars[v][i];
    const val = spec.fn(env);
    if (!Number.isFinite(val)) throw new Error(`${spec.id} ${split}: non-finite target at row ${i}`);
    y[i] = val;
  }
  return { vars, y, n };
}

export function variance(y: Float64Array): number {
  let mean = 0;
  for (let i = 0; i < y.length; i++) mean += y[i];
  mean /= y.length;
  let v = 0;
  for (let i = 0; i < y.length; i++) v += (y[i] - mean) ** 2;
  return v / y.length;
}

/** Test-solved criterion: NMSE <= 1e-3 on the held-out test set (R^2 >= 0.999). */
export const SUCCESS_NMSE_THRESHOLD = 1e-3;
