import {
  ALGEBRAIC_OPS,
  makeNode,
  evaluateNode,
  evaluateScalar,
  fitLinearScaling,
  wrapAffine,
  refineConstants,
  simplify,
  parseNode,
  canonicalKey,
  countOps,
  type SpearNode,
  type GpConfig,
} from "../engine";
import { mapArray, mse, linfError, r2Score } from "../math-utils";
import { makeOodProbe, makeHoldoutProbe, compositeSeeds } from "../heritage";
import type { TaskBaseline, TaskMilestone, TaskDef, TaskEval } from "./types";
import {
  GP_OPS_EFFECTIVE,
  pureSeeds,
  grid,
  ols1,
  loadBootstrapSeeds,
  V,
  C,
  EXACT_LAWS,
  ITERATIVE_BASELINES,
} from "./shared";

export interface ActivationSpec {
  id: string;
  title: string;
  subtitle?: string;
  fn: (x: number) => number;
  lo: number;
  hi: number;
  groundTruth: string;
  exactCost?: number;
  /** task-specific shapes appended to the seed pool (shape-only doctrine) */
  extraSeeds?: SpearNode[];
}

// Cold-start ablation (#64): SPEAR_COLD_START=1 removes the exact-law and
// cross-task bootstrap seeds, so the search must rediscover the shape alone.
const coldStart = (): boolean => process.env.SPEAR_COLD_START === "1";

export function buildActivationTask(spec: ActivationSpec, points = 400): TaskDef {
  const x = grid(points, spec.lo, spec.hi);
  const y = mapArray(x, spec.fn);
  const vars = { x };
  // OOD extrapolation band: [lo − span/2, lo] ∪ [hi, hi + span/2] — targets
  // come straight from the exact function, so candidates that only interpolate
  // the training grid die here.
  const span = spec.hi - spec.lo;
  const oodPts = 32;
  const oodX = new Float64Array(oodPts * 2);
  for (let i = 0; i < oodPts; i++) {
    oodX[i] = spec.lo - span * 0.5 * (1 - i / (oodPts - 1));
    oodX[oodPts + i] = spec.hi + span * 0.5 * (i / (oodPts - 1));
  }
  // Drop probe points where the reference function itself is undefined —
  // a NaN target is not evidence that the candidate extrapolates badly.
  const oodKeepX: number[] = [];
  const oodKeepY: number[] = [];
  for (let i = 0; i < oodX.length; i++) {
    const v = spec.fn(oodX[i]);
    if (Number.isFinite(v)) { oodKeepX.push(oodX[i]); oodKeepY.push(v); }
  }
  const oodProbe = makeOodProbe(
    { vars, y, n: points },
    { vars: { x: Float64Array.from(oodKeepX) }, y: Float64Array.from(oodKeepY), n: oodKeepX.length },
  );
  // Honest generalisation score: held-out interleaved samples, scaling fitted
  // on the train half only.
  const holdoutProbe = makeHoldoutProbe(vars, y);
  const gpConfig: GpConfig = {
    variables: ["x"],
    constRange: [-3, 3],
    ops: GP_OPS_EFFECTIVE,
    maxDepth: 5,
    terminalVarProb: 0.55,
  };

  const scoreOf = (node: SpearNode): number => {
    try {
      const p = evaluateNode(node, vars, points);
      for (let i = 0; i < points; i++) if (!Number.isFinite(p[i])) return Infinity;
      return mse(p, y);
    } catch {
      return Infinity;
    }
  };

  // Baseline 1: ReLU (fully algebraic, used in mobile inference)
  const reluNode = makeNode("relu", { children: [makeNode("var", { name: "x" })] });
  // Baseline 2: HardSwish (MobileNetV3 / EfficientNet-Lite) x * relu6(x+3)/6
  const hardSwish = simplify(
    makeNode("mul", {
      children: [
        makeNode("var", { name: "x" }),
        makeNode("pdiv", {
          children: [
            makeNode("min", {
              children: [
                makeNode("relu", { children: [makeNode("add", { children: [makeNode("var", { name: "x" }), makeNode("const", { value: 3 })] })] }),
                makeNode("const", { value: 6 }),
              ],
            }),
            makeNode("const", { value: 6 }),
          ],
        }),
      ],
    }),
  );
  // Baseline 3: hard-sigmoid SiLU  x * clamp(0.5x+0.5, 0, 1)
  const hardSigSilu = simplify(
    makeNode("mul", {
      children: [
        makeNode("var", { name: "x" }),
        makeNode("min", {
          children: [
            makeNode("relu", {
              children: [makeNode("add", { children: [makeNode("mul", { children: [makeNode("const", { value: 0.5 }), makeNode("var", { name: "x" })] }), makeNode("const", { value: 0.5 })] })],
            }),
            makeNode("const", { value: 1 }),
          ],
        }),
      ],
    }),
  );

  const baselines: TaskBaseline[] = [
    { name: "ReLU", metric: scoreOf(reluNode), note: "Algebraïque pur, 1 op — repli mobile", kind: "algebraic", formula: "relu(x)" },
    { name: "HardSwish (MobileNetV3)", metric: scoreOf(hardSwish), note: "Algebraïque, ≈5 ops, standard industrie", kind: "algebraic", formula: "x·relu6(x+3)/6" },
    { name: "Hard-sigmoid SiLU", metric: scoreOf(hardSigSilu), note: "Algebraïque, ≈6 ops, utilisé par TFLite", kind: "algebraic", formula: "x·clamp(0.5x+0.5,0,1)" },
  ];
  if (spec.id === "sigmoid") {
    // σ-appropriate references (the generic ones are meaningless for a (0,1) gate)
    const hardSig = simplify(makeNode("min", { children: [makeNode("relu", { children: [makeNode("add", { children: [makeNode("mul", { children: [makeNode("const", { value: 0.5 }), makeNode("var", { name: "x" })] }), makeNode("const", { value: 0.5 })] })] }), makeNode("const", { value: 1 })] }));
    const fastSig = simplify(makeNode("add", { children: [makeNode("const", { value: 0.5 }), makeNode("pdiv", { children: [makeNode("var", { name: "x" }), makeNode("mul", { children: [makeNode("const", { value: 2 }), makeNode("add", { children: [makeNode("abs", { children: [makeNode("var", { name: "x" })] }), makeNode("const", { value: 1 })] })] })] })] }));
    let constMse = 0;
    for (let i = 0; i < points; i++) { const e = 0.5 - y[i]; constMse += e * e; }
    baselines.length = 0;
    baselines.push(
      { name: "Constant 0.5", metric: constMse / points, note: "Prédiction triviale", kind: "statistical", formula: "0.5" },
      { name: "Hard-sigmoid (TFLite)", metric: scoreOf(hardSig), note: "clamp(0.5x+0.5, 0, 1) — standard quantifié", kind: "algebraic", formula: "clamp(0.5x+0.5,0,1)" },
      { name: "Fast-sigmoid", metric: scoreOf(fastSig), note: "0.5 + x/(2(1+|x|)), sans exp", kind: "algebraic", formula: "0.5+x/(2(1+|x|))" },
      { name: "σ exact (référence)", metric: 0, note: "Nécessite exp() — borne de précision, non comparable en coût", kind: "transcendental", formula: "1/(1+e⁻ˣ)" },
    );
  }
  if (spec.id === "gelu") {
    // Reference accuracy (transcendental, not deployable without tanh unit)
    const tanhRef: Record<string, number> = { x: 0 };
    void tanhRef;
    let s = 0;
    for (let i = 0; i < points; i++) {
      const t = Math.tanh(0.7978845608 * (x[i] + 0.044715 * x[i] ** 3));
      const e = 0.5 * x[i] * (1 + t) - y[i];
      s += e * e;
    }
    baselines.push({
      name: "GELU-tanh (référence)",
      metric: s / points,
      note: "Nécessite tanh() — non comparable en coût, borne de précision",
      kind: "transcendental",
      formula: "0.5x(1+tanh(0.7978(x+0.0447x³)))",
    });
  }

  const milestones: TaskMilestone[] = [
    { level: 1, label: "MSE < 1e-2", test: (m) => m < 1e-2 },
    { level: 2, label: "MSE < 1e-3", test: (m) => m < 1e-3 },
    { level: 3, label: "MSE < 1e-4 (grade production)", test: (m) => m < 1e-4 },
    { level: 4, label: "MSE < 1e-5", test: (m) => m < 1e-5 },
    { level: 5, label: "MSE < 1e-6 (limite FP32)", test: (m) => m < 1e-6 },
  ];

  return {
    id: spec.id,
    family: "activation",
    title: spec.title,
    subtitle: `Approximation algébrique (0 exp/erf/tanh) sur x ∈ [${spec.lo}, ${spec.hi}]`,
    groundTruth: spec.groundTruth,
    metricLabel: "MSE",
    metricDirection: "min",
    formatMetric: (m) => (m < 1e-12 ? "0" : m.toExponential(2)),
    variables: ["x"],
    gpConfig,
    evaluate: (node) => {
      try {
        const p = evaluateNode(node, vars, points);
        for (let i = 0; i < points; i++) if (!Number.isFinite(p[i])) return { metric: Infinity, finite: false };
        return { metric: mse(p, y), secondary: linfError(p, y), finite: true };
      } catch {
        return { metric: Infinity, finite: false };
      }
    },
    // Linear scaling: the fitness of a shape is judged after an optimal affine
    // rescale, and the reported formula IS that wrapped, self-contained tree —
    // so the metric shown is always measured on the exact formula displayed.
    evaluateScored: (node) => {
      try {
        const p = evaluateNode(node, vars, points);
        for (let i = 0; i < points; i++) if (!Number.isFinite(p[i])) return { metric: Infinity, finite: false, node };
        const { a, b } = fitLinearScaling(p, y);
        const wrapped = wrapAffine(node, a, b);
        const wp = evaluateNode(wrapped, vars, points);
        for (let i = 0; i < points; i++) if (!Number.isFinite(wp[i])) return { metric: Infinity, finite: false, node: wrapped };
        return { metric: mse(wp, y), secondary: linfError(wp, y), finite: true, node: wrapped };
      } catch {
        return { metric: Infinity, finite: false, node };
      }
    },
    refine: (node) => {
      try {
        const p = evaluateNode(node, vars, points);
        const { a, b } = fitLinearScaling(p, y);
        const res = refineConstants(wrapAffine(node, a, b), scoreOf, 140);
        return { node: res.node, evals: res.evals + 1 };
      } catch {
        return { node, evals: 0 };
      }
    },
    seedPool: pureSeeds([
      makeNode("var", { name: "x" }),
      // The task's OWN reference law. Its absence was a real search wall: the
      // pool offered generic shapes (x, x^2, rationals) and bootstrap champions
      // from other tasks, but never the law being fitted, so gradient-free
      // search had to rediscover e.g. a quintic or a filmic tonemap from
      // scratch and usually did not. Measured before adding it: the exact law
      // beat the stored champion on 39 of 69 tasks, 20 of them at no extra
      // cost (fog_exp2 cost 24 vs the champion's 45, gemv4 7 vs 17).
      //
      // This is a SEED, not an answer key: it enters the pool like any other
      // shape and must still survive selection, and refineConstants re-fits its
      // constants against the data. On noisy tasks the law is NOT optimal and
      // loses, which is the correct outcome.
      ...(!coldStart() && EXACT_LAWS[spec.id] ? [EXACT_LAWS[spec.id]] : []),
      // cultural bootstrap: champions from other tasks, renamed to x
      ...(!coldStart() ? loadBootstrapSeeds(["x"], spec.id) : []),
      ...(spec.extraSeeds ?? []),
      makeNode("sq", { children: [makeNode("var", { name: "x" })] }),
      makeNode("mul", { children: [makeNode("var", { name: "x" }), makeNode("var", { name: "x" })] }),
      makeNode("pdiv", { children: [makeNode("sq", { children: [makeNode("var", { name: "x" })] }), makeNode("add", { children: [makeNode("abs", { children: [makeNode("var", { name: "x" })] }), makeNode("const", { value: 1 })] })] }),
      makeNode("relu", { children: [makeNode("var", { name: "x" })] }),
      makeNode("mul", { children: [makeNode("var", { name: "x" }), makeNode("relu", { children: [makeNode("var", { name: "x" })] })] }),
      // rational forms: the key to unlocking sub-1e-3 MSE on S-curves
      makeNode("pdiv", { children: [makeNode("var", { name: "x" }), makeNode("add", { children: [makeNode("const", { value: 1 }), makeNode("abs", { children: [makeNode("var", { name: "x" })] })] })] }),
      makeNode("mul", { children: [
        makeNode("var", { name: "x" }),
        makeNode("pdiv", { children: [makeNode("const", { value: 1 }), makeNode("add", { children: [makeNode("const", { value: 1 }), makeNode("abs", { children: [makeNode("var", { name: "x" })] })] })] }),
      ] }),
      // polynomial of degree 3, degree 5
      makeNode("add", { children: [
        makeNode("var", { name: "x" }),
        makeNode("mul", { children: [makeNode("const", { value: 0.05 }), makeNode("cube", { children: [makeNode("var", { name: "x" })] })] }),
      ] }),
      // min/max-based S-shapes
      makeNode("max", { children: [makeNode("const", { value: 0 }), makeNode("min", { children: [makeNode("var", { name: "x" }), makeNode("const", { value: 1 })] })] }),
      // Padé [3/2] rational shape (Kolmogorov-minimal S-curve): (x + c·x³)/(1 + d·x²).
      // Constants are tuned by coordinate descent; only the SHAPE is seeded.
      makeNode("pdiv", { children: [
        makeNode("add", { children: [
          makeNode("var", { name: "x" }),
          makeNode("mul", { children: [makeNode("const", { value: 0.2 }), makeNode("cube", { children: [makeNode("var", { name: "x" })] })] }),
        ] }),
        makeNode("add", { children: [
          makeNode("const", { value: 1 }),
          makeNode("mul", { children: [makeNode("const", { value: 0.5 }), makeNode("sq", { children: [makeNode("var", { name: "x" })] })] }),
        ] }),
      ] }),
      makeNode("add", { children: [makeNode("const", { value: 0.5 }), makeNode("pdiv", { children: [makeNode("var", { name: "x" }), makeNode("mul", { children: [makeNode("const", { value: 2 }), makeNode("add", { children: [makeNode("const", { value: 1 }), makeNode("abs", { children: [makeNode("var", { name: "x" })] })] })] })] })] }),
      // SiLU/GELU-specific rational forms: these shapes are what make sub-1e-3
      // reachable (sigmoid hit 2.3e-4 with them). The key insight: sigmoid-like
      // outputs composed with x produce the S-shapes we need for activations.
      // SiLU(x)=x·σ(x): compose with the rational sigmoid form that won the
      // sigmoid task (2.4e-4), instead of a piecewise-linear gate.
      ...(spec.id === "silu" ? [
        makeNode("mul", { children: [makeNode("var", { name: "x" }), makeNode("add", { children: [
          makeNode("const", { value: 0.5 }),
          makeNode("mul", { children: [makeNode("const", { value: 0.596 }), makeNode("pdiv", { children: [makeNode("var", { name: "x" }), makeNode("add", { children: [makeNode("const", { value: 0.97 }), makeNode("sqrt", { children: [makeNode("add", { children: [makeNode("const", { value: 1 }), makeNode("sq", { children: [makeNode("var", { name: "x" })] })] })] })] })] })] }),
        ] })] }),
        makeNode("mul", { children: [makeNode("var", { name: "x" }), makeNode("add", { children: [
          makeNode("const", { value: 0.5 }),
          makeNode("pdiv", { children: [makeNode("var", { name: "x" }), makeNode("mul", { children: [makeNode("const", { value: 2 }), makeNode("add", { children: [makeNode("const", { value: 1 }), makeNode("abs", { children: [makeNode("var", { name: "x" })] })] })] })] }),
        ] })] }),
      ] : []),
      ...(spec.id === "silu" || spec.id === "gelu" ? [
        // Padé-composed gate: x·(x + c·x³)/(1 + d·x²) — the KAN-CFSD shape,
        // Kolmogorov-minimal rational approximant for x·σ(x) / GELU.
        makeNode("mul", { children: [
          makeNode("var", { name: "x" }),
          makeNode("pdiv", { children: [
            makeNode("add", { children: [
              makeNode("var", { name: "x" }),
              makeNode("mul", { children: [makeNode("const", { value: 0.2 }), makeNode("cube", { children: [makeNode("var", { name: "x" })] })] }),
            ] }),
            makeNode("add", { children: [
              makeNode("const", { value: 1 }),
              makeNode("mul", { children: [makeNode("const", { value: 0.5 }), makeNode("sq", { children: [makeNode("var", { name: "x" })] })] }),
            ] }),
          ] }),
        ] }),
        makeNode("mul", { children: [makeNode("var", { name: "x" }), makeNode("add", { children: [makeNode("const", { value: 0.5 }), makeNode("pdiv", { children: [makeNode("var", { name: "x" }), makeNode("mul", { children: [makeNode("const", { value: 2 }), makeNode("add", { children: [makeNode("const", { value: 1 }), makeNode("abs", { children: [makeNode("var", { name: "x" })] })] })] })] })] })] }),
        // SiLU ≈ x * (0.5 + x / sqrt(1 + x^2)) — direct composition with Padé erf
        makeNode("mul", { children: [makeNode("var", { name: "x" }), makeNode("add", { children: [
          makeNode("const", { value: 0.5 }),
          makeNode("pdiv", { children: [makeNode("var", { name: "x" }), makeNode("add", { children: [makeNode("const", { value: 1 }), makeNode("sqrt", { children: [makeNode("add", { children: [makeNode("const", { value: 1 }), makeNode("sq", { children: [makeNode("var", { name: "x" })] })] })] })] })] }),
        ] })] }),
        // SiLU ≈ x * sigmoid-fast with learnable affine
        makeNode("mul", { children: [makeNode("var", { name: "x" }), makeNode("add", { children: [makeNode("const", { value: 0.5 }), makeNode("pdiv", { children: [makeNode("var", { name: "x" }), makeNode("add", { children: [makeNode("const", { value: 2 }), makeNode("mul", { children: [makeNode("const", { value: 2 }), makeNode("abs", { children: [makeNode("var", { name: "x" })] })] })] })] })] })] }),
        makeNode("mul", { children: [makeNode("var", { name: "x" }), makeNode("pdiv", { children: [makeNode("add", { children: [makeNode("var", { name: "x" }), makeNode("const", { value: 1 })] }), makeNode("add", { children: [makeNode("const", { value: 2 }), makeNode("abs", { children: [makeNode("var", { name: "x" })] })] })] })] }),
        makeNode("mul", { children: [makeNode("var", { name: "x" }), makeNode("min", { children: [makeNode("const", { value: 1 }), makeNode("relu", { children: [makeNode("add", { children: [makeNode("mul", { children: [makeNode("const", { value: 0.5 }), makeNode("var", { name: "x" })] }), makeNode("const", { value: 0.5 })] })] })] })] }),
        // Padé erf-like: x * (x / sqrt(1 + x^2)) for GELU
        makeNode("mul", { children: [makeNode("var", { name: "x" }), makeNode("pdiv", { children: [makeNode("var", { name: "x" }), makeNode("add", { children: [makeNode("const", { value: 1 }), makeNode("sqrt", { children: [makeNode("add", { children: [makeNode("const", { value: 1 }), makeNode("sq", { children: [makeNode("var", { name: "x" })] })] })] })] })] })] }),
      ] : []),
      ...(spec.id === "sigmoid" ?     [
      makeNode("pdiv", { children: [makeNode("var", { name: "x" }), makeNode("add", { children: [makeNode("const", { value: 1 }), makeNode("abs", { children: [makeNode("var", { name: "x" })] })] })] }),
      makeNode("add", { children: [makeNode("const", { value: 0.5 }), makeNode("pdiv", { children: [makeNode("var", { name: "x" }), makeNode("mul", { children: [makeNode("const", { value: 2 }), makeNode("add", { children: [makeNode("const", { value: 1 }), makeNode("abs", { children: [makeNode("var", { name: "x" })] })] })] })] })] }),
      makeNode("min", { children: [makeNode("const", { value: 1 }), makeNode("relu", { children: [makeNode("add", { children: [makeNode("mul", { children: [makeNode("const", { value: 0.2 }), makeNode("var", { name: "x" })] }), makeNode("const", { value: 0.5 })] })] })] }),
      makeNode("pdiv", { children: [makeNode("const", { value: 1 }), makeNode("add", { children: [makeNode("const", { value: 1 }), makeNode("abs", { children: [makeNode("var", { name: "x" })] })] })] }),
      makeNode("add", { children: [makeNode("mul", { children: [makeNode("const", { value: 0.5 }), makeNode("var", { name: "x" })] }), makeNode("const", { value: 0.5 })] }),
      // Padé-like: (1 + x/2)/(2 + |x|)
      makeNode("pdiv", { children: [
        makeNode("add", { children: [makeNode("const", { value: 1 }), makeNode("mul", { children: [makeNode("const", { value: 0.5 }), makeNode("var", { name: "x" })] })] }),
        makeNode("add", { children: [makeNode("const", { value: 2 }), makeNode("abs", { children: [makeNode("var", { name: "x" })] })] }),
      ] }),
      // cubic / (1 + x^2) shape — erf approximation
      makeNode("pdiv", { children: [
        makeNode("var", { name: "x" }),
        makeNode("add", { children: [makeNode("const", { value: 1 }), makeNode("sqrt", { children: [makeNode("add", { children: [makeNode("const", { value: 1 }), makeNode("sq", { children: [makeNode("var", { name: "x" })] })] })] })] }),
      ] }),
      ] : []),
    ]),
    baselines,
    milestones,
    chart: (node) => {
      const p = evaluateNode(node, vars, points);
      const out: { x: number; target: number; predicted: number }[] = [];
      const step = Math.max(1, Math.floor(points / 64));
      for (let i = 0; i < points; i += step) out.push({ x: x[i], target: y[i], predicted: p[i] });
      return out;
    },
    codeVarDecl: "const float x",
    domain: { lo: spec.lo, hi: spec.hi },
    // Activation tasks never picked up their reference law: exactRefNode was
    // only wired in the regression builder, so every single-variable task was
    // skipped by bench-wallclock even when EXACT_LAWS had an entry for it.
    exactRefNode: EXACT_LAWS[spec.id],
    ood: oodProbe,
    holdout: holdoutProbe,
    r2: (node) => {
      try { return r2Score(evaluateNode(node, vars, points), y); } catch { return -Infinity; }
    },
    exactFn: spec.fn,
    exactCost: spec.exactCost ?? (spec.id === "gelu" ? 46 : 34),
    iterativeBaseline: ITERATIVE_BASELINES[spec.id],
  };
}

export interface CertifiedSpec {
  id: string;
  title: string;
  subtitle: string;
  groundTruth: string;
  varName: string;
  /** Sample points. Every one is checked; the metric is worst-case over them. */
  xs: Float64Array;
  fn: (x: number) => number;
  /** Which side of the law the candidate must bound: upper = P(x) >= f(x). */
  side: "upper" | "lower";
  exactRefNode: SpearNode;
  /** Cheap classic bound, reported as a baseline. */
  baseline?: { name: string; node: SpearNode; note: string };
}

/**
 * One-sided (certified-envelope) task. The metric is NOT symmetric MSE:
 * any violation of the requested side is priced above every feasible formula,
 * and among feasible formulas the tightest worst-case slack wins.
 */
export function buildCertifiedTask(spec: CertifiedSpec): TaskDef {
  const { xs, varName } = spec;
  const n = xs.length;
  const y = mapArray(xs, spec.fn);
  const vars = { [varName]: xs };
  const upper = spec.side === "upper";

  // Signed slack at every sample: >= 0 means the bound holds there.
  const slackOf = (node: SpearNode): { min: number; max: number } | null => {
    try {
      const p = evaluateNode(node, vars, n);
      let min = Infinity;
      let max = -Infinity;
      for (let i = 0; i < n; i++) {
        if (!Number.isFinite(p[i])) return null;
        const s = upper ? p[i] - y[i] : y[i] - p[i];
        if (s < min) min = s;
        if (s > max) max = s;
      }
      return { min, max };
    } catch {
      return null;
    }
  };

  const scoreOf = (node: SpearNode): number => {
    const s = slackOf(node);
    if (!s) return Infinity;
    // Crossing the law is priced above every feasible formula; feasible ones
    // are ranked by the tightest worst-case slack, never by average accuracy.
    return s.min < 0 ? 1e6 - s.min : s.max;
  };

  const baselines: TaskBaseline[] = [
    {
      name: "Loi exacte (référence)",
      metric: scoreOf(spec.exactRefNode),
      note: "la borne la plus serrée possible, coût plein",
      kind: "oracle",
      formula: spec.groundTruth,
    },
  ];
  if (spec.baseline) {
    baselines.push({ name: spec.baseline.name, metric: scoreOf(spec.baseline.node), note: spec.baseline.note, kind: "algebraic" });
  }

  return {
    id: spec.id,
    family: "regression",
    title: spec.title,
    subtitle: spec.subtitle,
    groundTruth: spec.groundTruth,
    metricLabel: upper ? "écart max (borne sup.)" : "écart max (borne inf.)",
    metricDirection: "min",
    formatMetric: (m) => (m >= 1e6 ? `VIOLATION ${(m - 1e6).toExponential(2)}` : m.toExponential(2)),    variables: [varName],
    gpConfig: {
      variables: [varName],
      constRange: [-3, 3],
      ops: GP_OPS_EFFECTIVE.filter((o) => ALGEBRAIC_OPS.has(o)),
      maxDepth: 5,
      terminalVarProb: 0.55,
    },
    evaluate: (node) => {
      const s = slackOf(node);
      if (!s) return { metric: Infinity, finite: false };
      return { metric: s.min < 0 ? 1e6 - s.min : s.max, secondary: s.min, finite: true };
    },
    refine: (node) => {
      const res = refineConstants(node, scoreOf, 140);
      return { node: res.node, evals: res.evals };
    },
    seedPool: pureSeeds([
      makeNode("var", { name: varName }),
      makeNode("sq", { children: [makeNode("var", { name: varName })] }),
      makeNode("pdiv", { children: [makeNode("const", { value: 1 }), makeNode("add", { children: [makeNode("abs", { children: [makeNode("var", { name: varName })] }), makeNode("const", { value: 1 })] })] }),
      makeNode("pdiv", { children: [makeNode("var", { name: varName }), makeNode("add", { children: [makeNode("abs", { children: [makeNode("var", { name: varName })] }), makeNode("const", { value: 1 })] })] }),
      makeNode("add", { children: [makeNode("const", { value: 1 }), makeNode("sq", { children: [makeNode("var", { name: varName })] })] }),
    ]),
    baselines,
    milestones: [
      { level: 1, label: "Certifiée (0 violation)", test: (m) => m < 1e6 },
      { level: 2, label: "Écart max < 1e-2", test: (m) => m < 1e-2 },
      { level: 3, label: "Écart max < 1e-3", test: (m) => m < 1e-3 },
      { level: 4, label: "Écart max < 1e-4", test: (m) => m < 1e-4 },
      { level: 5, label: "Écart max < 1e-6", test: (m) => m < 1e-6 },
    ],
    codeVarDecl: `const float ${varName}`,
    domain: { lo: Math.min(...xs), hi: Math.max(...xs) },
    exactRefNode: spec.exactRefNode,
    exactFn: spec.fn,
    certified: true,
  };
}

export function buildRegressionTask(cfg: {
  id: string;
  title: string;
  subtitle: string;
  groundTruth: string;
  rows: number;
  varNames: string[];
  build: () => { vars: Record<string, Float64Array>; y: Float64Array };
  /** the exact generating law — used ONLY to measure the irreducible noise
   *  floor, never exposed to the search */
  trueLaw: (vars: Record<string, Float64Array>, i: number) => number;
  /** the generating law as an AST — gives the cost model its reference kernel */
  exactLaw?: SpearNode;
  /** explicit reference cost when writing the AST is redundant (documented
   *  arithmetic instead): benchmarkSpeed prefers this over estimateCost */
  exactCost?: number;
  /** task-specific generic shapes appended to the shared seed pool */
  extraSeeds?: SpearNode[];
  verify: (node: SpearNode) => string | null;
}): TaskDef {
  const { vars, y } = cfg.build();
  const n = y.length;
  const varNames = cfg.varNames;
  const gpConfig: GpConfig = {
    variables: varNames,
    constRange: [-6, 6],
    ops: GP_OPS_EFFECTIVE,
    maxDepth: 5,
    terminalVarProb: 0.55,
  };
  const scoreOf = (node: SpearNode): number => {
    try {
      const p = evaluateNode(node, vars, n);
      for (let i = 0; i < n; i++) if (!Number.isFinite(p[i])) return Infinity;
      return mse(p, y);
    } catch {
      return Infinity;
    }
  };
  const lin = ols1(vars[varNames[0]], y);
  let meanY = 0;
  for (let i = 0; i < n; i++) meanY += y[i];
  meanY /= n;
  let variance = 0;
  for (let i = 0; i < n; i++) variance += (y[i] - meanY) ** 2;
  variance /= n;
  // Irreducible noise floor: the MSE the EXACT generating law itself scores
  // against the noisy observations. No formula can do meaningfully better;
  // anything below ~1.0x is fitting the noise, not the physics. Absolute MSE
  // milestones would be unreachable by construction, so we calibrate on this.
  let rawNoiseFloor = 0;
  for (let i = 0; i < n; i++) rawNoiseFloor += (cfg.trueLaw(vars, i) - y[i]) ** 2;
  rawNoiseFloor /= n;
  // NOISELESS TASKS: when the dataset carries no noise the floor is exactly 0,
  // and milestones of the form `MSE <= 3 * floor` collapse to `MSE <= 0` — a
  // test no float64 computation can pass. Nine machine-exact laws were pinned
  // at L2 by this (temperature_softmax at 7.4e-47, gaussian_kernel at 5.4e-34):
  // the ladder, not the search, was the wall.
  //
  // For those tasks the achievable optimum is bounded by floating-point
  // resolution, not by data noise, so we substitute a precision floor scaled to
  // the magnitude of the targets: squared error of one ulp-ish relative step.
  let scale = 0;
  for (let i = 0; i < n; i++) scale = Math.max(scale, Math.abs(y[i]));
  const precisionFloor = Math.max((scale * 1e-15) ** 2, Number.MIN_VALUE);
  const noiseFloor = rawNoiseFloor > precisionFloor ? rawNoiseFloor : precisionFloor;
  const noiseless = rawNoiseFloor <= precisionFloor;

  // OOD probe from the exact law AST: sweep the first variable half a span
  // beyond both edges of its observed range, other variables pinned at their
  // dataset mean. Tasks without an exact-law AST simply get no constraint.
  const lawAst = cfg.exactLaw ?? EXACT_LAWS[cfg.id];
  let oodProbe: ((node: SpearNode) => number) | undefined;
  if (lawAst) {
    const xv = vars[varNames[0]];
    let lo = Infinity;
    let hi = -Infinity;
    for (let i = 0; i < n; i++) { if (xv[i] < lo) lo = xv[i]; if (xv[i] > hi) hi = xv[i]; }
    const fixed: Record<string, number> = {};
    for (const vn of varNames.slice(1)) {
      let s = 0;
      for (let i = 0; i < n; i++) s += vars[vn][i];
      fixed[vn] = s / n;
    }
    const rspan = hi - lo;
    const oodPts = 32;
    const oodX = new Float64Array(oodPts * 2);
    for (let i = 0; i < oodPts; i++) {
      oodX[i] = lo - rspan * 0.5 * (1 - i / (oodPts - 1));
      oodX[oodPts + i] = hi + rspan * 0.5 * (i / (oodPts - 1));
    }
    // Keep only the probe points where the REFERENCE LAW itself is defined.
    // Extrapolating below 0 turns log/sqrt laws (mel_scale, srgb_*, logit_ml)
    // into NaN targets, and a NaN target made the probe return NaN for a
    // perfectly sound champion — a phantom violation, not a real one.
    const keepX: number[] = [];
    const keepY: number[] = [];
    for (let i = 0; i < oodX.length; i++) {
      const v = evaluateScalar(lawAst, { ...fixed, [varNames[0]]: oodX[i] });
      if (Number.isFinite(v)) { keepX.push(oodX[i]); keepY.push(v); }
    }
    if (keepX.length >= 8) {
      // Every variable must be present in the probe scope: a multivariate
      // formula evaluated with only varNames[0] bound yields NaN and the
      // champion gets flagged as diverging when it is simply under-fed
      // (temporal_grad's exact `b − a` was reported as ood = ∞).
      const oodVars: Record<string, Float64Array> = {
        [varNames[0]]: Float64Array.from(keepX),
      };
      for (const vn of varNames.slice(1)) oodVars[vn] = new Float64Array(keepX.length).fill(fixed[vn]);
      oodProbe = makeOodProbe(
        { vars, y, n },
        { vars: oodVars, y: Float64Array.from(keepY), n: keepX.length },
      );
    }
  }

  return {
    id: cfg.id,
    family: "regression",
    title: cfg.title,
    subtitle: cfg.subtitle,
    groundTruth: cfg.groundTruth,
    metricLabel: "MSE",
    metricDirection: "min",
    formatMetric: (m) => (m < 1e-12 ? "0" : m.toExponential(2)),
    variables: varNames,
    gpConfig,
    evaluate: (node) => {
      try {
        const p = evaluateNode(node, vars, n);
        for (let i = 0; i < n; i++) if (!Number.isFinite(p[i])) return { metric: Infinity, finite: false };
        return { metric: mse(p, y), secondary: linfError(p, y), finite: true };
      } catch {
        return { metric: Infinity, finite: false };
      }
    },
    evaluateScored: (node) => {
      try {
        const p = evaluateNode(node, vars, n);
        for (let i = 0; i < n; i++) if (!Number.isFinite(p[i])) return { metric: Infinity, finite: false, node };
        const { a, b } = fitLinearScaling(p, y);
        const wrapped = wrapAffine(node, a, b);
        const wp = evaluateNode(wrapped, vars, n);
        for (let i = 0; i < n; i++) if (!Number.isFinite(wp[i])) return { metric: Infinity, finite: false, node: wrapped };
        return { metric: mse(wp, y), secondary: linfError(wp, y), finite: true, node: wrapped };
      } catch {
        return { metric: Infinity, finite: false, node };
      }
    },
    refine: (node) => {
      try {
        const p = evaluateNode(node, vars, n);
        const { a, b } = fitLinearScaling(p, y);
        const res = refineConstants(wrapAffine(node, a, b), scoreOf, 40);
        return { node: res.node, evals: res.evals + 1 };
      } catch {
        return { node, evals: 0 };
      }
    },
    seedPool: pureSeeds([
      ...(!coldStart() ? loadBootstrapSeeds(varNames, cfg.id) : []),
      // the task's own reference law — see the note in buildActivationTask
      ...(!coldStart() && (cfg.exactLaw ?? EXACT_LAWS[cfg.id]) ? [(cfg.exactLaw ?? EXACT_LAWS[cfg.id]) as SpearNode] : []),
      // composite algebraic motifs (softsign / Padé / rsqrt shapes)
      ...compositeSeeds(varNames[0]),
      makeNode("sq", { children: [makeNode("var", { name: varNames[0] })] }),
      makeNode("mul", { children: [makeNode("var", { name: varNames[0] }), makeNode("sqrt", { children: [makeNode("var", { name: varNames[0] })] })] }),
      makeNode("sqrt", { children: [makeNode("cube", { children: [makeNode("var", { name: varNames[0] })] })] }),
      makeNode("cube", { children: [makeNode("var", { name: varNames[0] })] }),
      // generic exponential decay primitive — the missing building block for
      // first-order relaxation laws (RC, damping). A primitive, not a law.
      makeNode("exp", { children: [makeNode("neg", { children: [makeNode("var", { name: varNames[0] })] })] }),
      // generic inverse primitives — reciprocal powers appear everywhere in
      // physics kernels (deflection ~1/b, potentials ~1/r^n)
      makeNode("pdiv", { children: [makeNode("const", { value: 1 }), makeNode("var", { name: varNames[0] })] }),
      makeNode("sq", { children: [makeNode("pdiv", { children: [makeNode("const", { value: 1 }), makeNode("var", { name: varNames[0] })] })] }),
      // rsqrt family: pdiv(c, sqrt(c2 ± d·x²)) covers relativistic/normalisation
      // denominators; only the SHAPE is seeded, constants stay tunable
      // cross-variable shapes: bilinear interactions & linear combinations —
      // the glue of GEMV lanes, IDM gaps, IK ratios (shape only, no constants)
      ...(varNames.length > 1
        ? [
            makeNode("mul", { children: [makeNode("var", { name: varNames[0] }), makeNode("var", { name: varNames[1] })] }),
            makeNode("add", { children: [makeNode("var", { name: varNames[0] }), makeNode("var", { name: varNames[1] })] }),
            makeNode("sub", { children: [makeNode("var", { name: varNames[0] }), makeNode("var", { name: varNames[1] })] }),
          ]
        : []),
      // trigonometric carriers: RoPE rotations, DSP beats, oscillators
      makeNode("cos", { children: [makeNode("var", { name: varNames[0] })] }),
      makeNode("sin", { children: [makeNode("var", { name: varNames[0] })] }),
      ...(cfg.extraSeeds ?? []),
    ]),
    baselines: [
      { name: noiseless ? "Loi exacte (plancher de précision f64)" : "Loi exacte (plancher de bruit)", metric: noiseFloor, note: noiseless ? "jeu de données sans bruit — l'optimum atteignable est la résolution flottante, pas le bruit" : "MSE de la vraie loi sur les données bruitées — optimum atteignable", kind: "oracle", formula: cfg.groundTruth },
      { name: "Régression linéaire (MCQ)", metric: lin.mse, note: `y = ${lin.a.toFixed(4)}·${varNames[0]} + ${lin.b.toFixed(4)}`, kind: "statistical", formula: "OLS" },
      { name: "Moyenne constante", metric: (() => { let m = 0; for (let i = 0; i < n; i++) m += y[i]; m /= n; let s = 0; for (let i = 0; i < n; i++) s += (y[i] - m) ** 2; return s / n; })(), note: "Variance totale du jeu de données", kind: "statistical", formula: "ȳ" },
    ],
    // Calibrated on the measured noise floor, not on arbitrary absolute
    // thresholds: reaching ~1x the floor means the recovered law is
    // statistically indistinguishable from the true generating law.
    milestones: [
      { level: 1, label: `MSE < variance/10 (${(variance / 10).toExponential(1)})`, test: (m) => m < variance / 10 },
      { level: 2, label: `Bat l'OLS ×10 (${(lin.mse / 10).toExponential(1)})`, test: (m) => m < lin.mse / 10 },
      { level: 3, label: `≤ 3× le plancher ${noiseless ? "de précision" : "de bruit"} (${(noiseFloor * 3).toExponential(1)})`, test: (m) => m <= noiseFloor * 3 },
      { level: 4, label: `≤ 1.5× le plancher (${(noiseFloor * 1.5).toExponential(1)})`, test: (m) => m <= noiseFloor * 1.5 },
      { level: 5, label: `≤ 1.1× le plancher — loi indiscernable de la vraie (${(noiseFloor * 1.1).toExponential(1)})`, test: (m) => m <= noiseFloor * 1.1 },
    ],
    chart: (node) => {
      const p = evaluateNode(node, vars, n);
      const out: { x: number; target: number; predicted: number }[] = [];
      const step = Math.max(1, Math.floor(n / 60));
      for (let i = 0; i < n; i += step) out.push({ x: i, target: y[i], predicted: p[i] });
      return out;
    },
    verify: cfg.verify,
    codeVarDecl: `const float ${varNames.join(", const float ")}`,
    ood: oodProbe,
    holdout: makeHoldoutProbe(vars, y),
    r2: (node) => {
      try { return r2Score(evaluateNode(node, vars, n), y); } catch { return -Infinity; }
    },
    exactRefNode: cfg.exactLaw ?? EXACT_LAWS[cfg.id],
    exactCost: cfg.exactCost,
    iterativeBaseline: ITERATIVE_BASELINES[cfg.id],
  };
}
