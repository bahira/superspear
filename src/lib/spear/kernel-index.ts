// Production glue between the hall-of-fame ledger and the XPv4 signature
// index (src/lib/spear/xpv4-index.ts).
//
// Every ledger kernel is summarised by its prediction vector on the shared
// 64-point probe grid (first variable on the grid, the others fixed at 1 -
// the same convention as scripts/xpv4-index-demo.mjs), then indexed so a
// formula can be matched to its nearest known kernel without a full scan.
// The index is exact (same argmax as brute force), so pruning can never
// silently drop the true nearest neighbour; the open fraction is reported,
// never hidden.

import { evaluateNode, parseNode, type SpearNode, type SerializedNode } from "./engine";
import { Xpv4Index, probeGrid, signatureOf, type Hit, type Signature } from "./xpv4-index";

export interface LedgerLike {
  [id: string]: { tree?: SerializedNode | SpearNode | null } | undefined;
}

export interface KernelIndex {
  index: Xpv4Index;
  ids: string[];
  signatures: Signature[];
  /** Ledger entries skipped because they have no tree or fail evaluation. */
  skipped: number;
}

export interface SimilarKernel extends Hit {
  id: string;
  /** Signatures dotted for this query. */
  dots: number;
  /** Signature count - dots/count is the open fraction, reported as-is. */
  count: number;
}

const GRID = probeGrid();
const N = GRID.length;

function collectVarNames(node: SpearNode, out: string[] = []): string[] {
  if (node.op === "var" && node.name && !out.includes(node.name)) out.push(node.name);
  for (const c of node.children) collectVarNames(c, out);
  return out;
}

/** Signature of a formula tree on the shared probe grid. */
export function signatureForTree(tree: SpearNode): Signature {
  const names = collectVarNames(tree);
  const vars: Record<string, Float64Array> = {};
  names.forEach((nm, i) => {
    vars[nm] = i === 0 ? GRID : new Float64Array(N).fill(1);
  });
  return signatureOf(evaluateNode(tree, vars, N));
}

function asTree(t: SerializedNode | SpearNode): SpearNode {
  return "op" in t ? (t as SpearNode) : parseNode(t as SerializedNode);
}

/** Build the index over every ledger entry that has an evaluable tree. */
export function buildKernelIndex(ledger: LedgerLike): KernelIndex | null {
  const ids: string[] = [];
  const signatures: Signature[] = [];
  let skipped = 0;
  for (const [id, entry] of Object.entries(ledger)) {
    if (!entry?.tree) {
      skipped++;
      continue;
    }
    try {
      const sig = signatureForTree(asTree(entry.tree));
      ids.push(id);
      signatures.push(sig);
    } catch {
      skipped++;
    }
  }
  if (signatures.length === 0) return null;
  return { index: new Xpv4Index(signatures), ids, signatures, skipped };
}

/** Exact k nearest known kernels for a formula, with the work actually done. */
export function similarKernels(ki: KernelIndex, tree: SpearNode, k = 3): SimilarKernel[] {
  const q = signatureForTree(tree);
  const r = ki.index.searchK(q, k);
  return r.hits.map((h) => ({
    ...h,
    id: ki.ids[h.index],
    dots: r.dots,
    count: ki.index.count,
  }));
}

/** Nearest known kernel for a ledger id (empty when the id or index is missing). */
export function similarKernelsById(ledger: LedgerLike, id: string, k = 3): SimilarKernel[] {
  const entry = ledger[id];
  if (!entry?.tree) return [];
  const ki = buildKernelIndex(ledger);
  if (!ki) return [];
  const all = similarKernels(ki, asTree(entry.tree), k + 1);
  // the kernel itself is normally its own nearest neighbour - drop it so the
  // answer is "what resembles this", not "this"
  return all.filter((h) => h.id !== id).slice(0, k);
}
