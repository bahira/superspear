// Island-model population management and lexicographic parsimony selection (#65).
//
// The search itself (loop.ts) keeps its current dynamics: the ledger was built
// on them, so this module is the reusable, tested primitive the loop can adopt
// island by island, not a silent rewrite. Deterministic throughout: the same
// population always partitions and migrates the same way.
//
//   partition(pop, k)        ring of k islands, round-robin by rank
//   migrate(islands, ...)    each island sends its best to the next; the worst
//                            of the receiver are replaced, sizes preserved
//   parsimonySelect(...)     sort by (metric, size), then apply a hard size cap
//   diversity(pop, key)      number of distinct shapes

/** Round-robin partition: island i gets i, i+k, i+2k, ... Sizes differ by <= 1. */
export function partition<T>(population: T[], k: number): T[][] {
  const islands: T[][] = Array.from({ length: Math.max(1, k) }, () => []);
  population.forEach((ind, i) => islands[i % islands.length].push(ind));
  return islands;
}

/**
 * Ring migration. `better(a, b)` is true when a ranks above b.
 * Each island i receives the best `count` of island i-1: they replace the
 * receiver's worst, so every island keeps its size and its own elite is never
 * lost to a worse individual.
 */
export function migrate<T>(islands: T[][], count: number, better: (a: T, b: T) => boolean): T[][] {
  const k = islands.length;
  if (k < 2 || count <= 0) return islands.map((is) => [...is]);
  const best = islands.map((is) => [...is].sort((a, b) => (better(a, b) ? -1 : better(b, a) ? 1 : 0)).slice(0, count));
  return islands.map((is, i) => {
    const incoming = best[(i - 1 + k) % k];
    const out = [...is].sort((a, b) => (better(a, b) ? -1 : better(b, a) ? 1 : 0));
    // drop the worst `count`, then append the migrants
    out.splice(Math.max(0, out.length - incoming.length), incoming.length);
    return out.concat(incoming);
  });
}

export interface ParsimonyResult<T> {
  selected: T[];
  rejectedOversize: number;
}

/**
 * Lexicographic parsimony: among candidates, (metric, size) order decides, and
 * a hard size cap replaces an unbounded depth cap. Oversize candidates are
 * counted, never silently dropped.
 */
export function parsimonySelect<T>(
  candidates: T[],
  n: number,
  metric: (t: T) => number,
  size: (t: T) => number,
  maxSize: number,
): ParsimonyResult<T> {
  let rejectedOversize = 0;
  const eligible: T[] = [];
  for (const c of candidates) {
    if (size(c) > maxSize) rejectedOversize++;
    else eligible.push(c);
  }
  eligible.sort((a, b) => {
    const ma = metric(a);
    const mb = metric(b);
    if (ma !== mb) return ma - mb;
    return size(a) - size(b);
  });
  return { selected: eligible.slice(0, Math.max(0, n)), rejectedOversize };
}

/** Number of distinct shapes - the island model's whole point is keeping it up. */
export function diversity<T>(population: T[], key: (t: T) => string): number {
  return new Set(population.map(key)).size;
}
