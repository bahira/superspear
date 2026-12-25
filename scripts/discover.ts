// Official one-shot discovery CLI — mirrors the MCP server's `discover` tool.
//
// Usage:
//   npx tsx scripts/discover.ts "<formula>" <lo> <hi> [--alu] [--rows N] [--gens N]
//
//   npx tsx scripts/discover.ts "x^(1/2.2)" 0 1 --alu
//   npx tsx scripts/discover.ts "sin(x) * exp(-x / 3)" -2 8
//
// Prints a JSON report: discovered formula, cost vs target cost, MSE/R²/L∞,
// and the CUDA-C export. Add --alu to ban transcendental ops entirely.
import {
  ALL_OPS,
  ALGEBRAIC_OPS,
  estimateCost,
  evaluateNode,
  nodeToString,
  parseFormula,
  collectVarNames,
  evolve,
  fitLinearScaling,
  makeNode,
  refineConstants,
  simplify,
  toC,
  wrapAffine,
  type SpearNode,
} from "../src/lib/spear/engine";
import { discoverMemoryAware } from "../src/lib/spear/memory";
import { mse, linfError, r2Score } from "../src/lib/spear/math-utils";

function main() {
  const args = process.argv.slice(2);
  const formula = args[0];
  const lo = Number(args[1]);
  const hi = Number(args[2]);
  const alu = args.includes("--alu");
  const memoryMode = args.includes("--memory");
  const rowsIdx = args.indexOf("--rows");
  const rows = rowsIdx !== -1 ? Number(args[rowsIdx + 1]) : 2000;
  const gensIdx = args.indexOf("--gens");
  const generations = gensIdx !== -1 ? Number(args[gensIdx + 1]) : 40;

  if (!formula || !Number.isFinite(lo) || !Number.isFinite(hi)) {
    console.error('usage: npx tsx scripts/discover.ts "<formula>" <lo> <hi> [--alu] [--memory] [--rows N] [--gens N]');
    process.exit(1);
  }

  if (memoryMode) {
    const res = discoverMemoryAware(
      { formula, lo, hi, rows },
      { generations, transcendentals: !alu },
    );
    console.log(JSON.stringify(
      {
        target: formula,
        domain: `[${lo}, ${hi}]`,
        profile: "memory_bound",
        discovered: res.formula,
        cost_units: res.costUnits,
        mse: res.mse,
        r2: res.r2,
        r2_holdout: res.r2Holdout,
        linf: res.linf,
        pure_alu: alu,
        roofline: res.roofline,
        baseline_roofline: res.baselineRoofline,
        vars_dropped: res.varsDropped,
        bytes_saved_pct: +res.bytesSavedPct.toFixed(2),
        duration_ms: res.durationMs,
        stream_c: res.streamC,
      },
      null,
      2,
    ));
    return;
  }

  const target = parseFormula(formula);
  const vars = [...new Set(collectVarNames(target))];
  if (vars.length !== 1) {
    console.error(`une seule variable supportée pour l'instant (trouvé: ${vars.join(", ")})`);
    process.exit(1);
  }
  const vName = vars[0];

  const xs = new Float64Array(rows);
  const ys = new Float64Array(rows);
  for (let i = 0; i < rows; i++) {
    xs[i] = lo + ((hi - lo) * ((i * 0.6180339887) % 1));
    ys[i] = evaluateNode(target, { [vName]: xs }, rows)[i];
  }

  let ySum = 0;
  for (let i = 0; i < rows; i++) ySum += ys[i];
  const yMean = ySum / rows;
  let yVarSum = 0;
  for (let i = 0; i < rows; i++) {
    const d = ys[i] - yMean;
    yVarSum += d * d;
  }
  const yVar = yVarSum / rows;

  const ops = alu ? ALL_OPS.filter((o) => ALGEBRAIC_OPS.has(o)) : ALL_OPS;
  const t0 = Date.now();
  let best: SpearNode;
  if (yVar < 1e-24) {
    best = makeNode("const", { value: yMean });
  } else {
    const yVarSafe = yVar;
    const yStdSafe = Math.sqrt(yVarSafe);
    const scaled = new Float64Array(rows);
    const normLoss = (cand: SpearNode): number => {
      try {
        const pred = evaluateNode(cand, { [vName]: xs }, rows);
        for (let i = 0; i < rows; i++) if (!Number.isFinite(pred[i])) return Infinity;
        const m = mse(pred, ys);
        const li = linfError(pred, ys);
        if (!Number.isFinite(m) || !Number.isFinite(li)) return Infinity;
        return m / yVarSafe + 0.05 * (li / yStdSafe);
      } catch {
        return Infinity;
      }
    };
    const materialize = (cand: SpearNode): SpearNode => {
      const pred = evaluateNode(cand, { [vName]: xs }, rows);
      const { a, b } = fitLinearScaling(pred, ys);
      if (!Number.isFinite(a) || !Number.isFinite(b) || Math.abs(a) < 1e-12) {
        return makeNode("const", { value: Number.isFinite(b) ? b : yMean });
      }
      if (Math.abs(a - 1) > 1e-9 || Math.abs(b) > 1e-9) {
        return wrapAffine(cand, a, b);
      }
      return simplify(cand);
    };

    const result = evolve(
      { variables: [vName], constRange: [-5, 5], ops, maxDepth: 5, populationSize: 120, generations },
      (node) => {
        try {
          const pred = evaluateNode(node, { [vName]: xs }, rows);
          for (let i = 0; i < rows; i++) if (!Number.isFinite(pred[i])) return { fitness: -1e9, size: node.size };
          const { a, b } = fitLinearScaling(pred, ys);
          if (!Number.isFinite(a) || !Number.isFinite(b) || Math.abs(a) > 1e6 || Math.abs(b) > 1e6) {
            return { fitness: -1e9, size: node.size };
          }
          for (let i = 0; i < rows; i++) {
            const sv = a * pred[i] + b;
            if (!Number.isFinite(sv)) return { fitness: -1e9, size: node.size };
            scaled[i] = sv;
          }
          const nmse = mse(scaled, ys) / yVarSafe;
          const nlinf = linfError(scaled, ys) / yStdSafe;
          if (!Number.isFinite(nmse) || !Number.isFinite(nlinf)) return { fitness: -1e9, size: node.size };
          return { fitness: -(nmse + 0.05 * nlinf), size: node.size, extra: nlinf };
        } catch {
          return { fitness: -1e9, size: node.size };
        }
      },
    );

    const cands = [result.best, ...result.front.slice(0, 8)];
    let bestPicked = materialize(result.best);
    let bestLoss = normLoss(bestPicked);
    let bestPickedCost = estimateCost(bestPicked);
    for (const cand of cands) {
      try {
        const wrapped = materialize(cand);
        const refined = refineConstants(wrapped, normLoss, 60);
        const cost = estimateCost(refined.node);
        if (
          refined.score < bestLoss - 1e-12 ||
          (Math.abs(refined.score - bestLoss) <= 1e-12 && cost < bestPickedCost)
        ) {
          bestPicked = refined.node;
          bestLoss = refined.score;
          bestPickedCost = cost;
        }
      } catch {
        continue;
      }
    }
    best = bestPicked;
  }
  const pred = evaluateNode(best, { [vName]: xs }, rows);
  console.log(JSON.stringify(
    {
      target: formula,
      domain: `[${lo}, ${hi}]`,
      discovered: nodeToString(best),
      cost_units: estimateCost(best),
      target_cost_units: estimateCost(target),
      speedup_vs_target: +(estimateCost(target) / Math.max(1, estimateCost(best))).toFixed(2),
      mse: mse(pred, ys),
      r2: r2Score(pred, ys),
      linf: linfError(pred, ys),
      pure_alu: alu,
      duration_ms: Date.now() - t0,
      c_export: toC(best, "spear_discovered", `const float ${vName}`),
    },
    null,
    2,
  ));
}

main();
