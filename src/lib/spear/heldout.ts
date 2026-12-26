// Held-out task split for generalization evidence (#80).
//
// The split is decided BEFORE any search and is family-aware: a whole formula
// family goes to one side, so a held-out task cannot be solved by a champion
// that leaked from its sibling. Ids are hashed with a fixed salt, so the split
// is deterministic forever and can be recomputed by anyone:
//   splitTasks(allIds) -> { train, heldout }
// A search or tuning run must call assertNoLeakage(usedIds, split.heldout)
// before touching the held-out formulas/data - it throws instead of silently
// overfitting.

export interface HeldoutSplit {
  train: Set<string>;
  heldout: Set<string>;
}

export const HOLDOUT_SALT = "spear-heldout-v1";
export const HOLDOUT_FRACTION = 0.2;

/** Family = id prefix before the first underscore ("hh_gate_m" -> "hh"). */
export function familyOf(id: string): string {
  const i = id.indexOf("_");
  return i > 0 ? id.slice(0, i) : id;
}

/** FNV-1a: stable across platforms and Node versions. */
export function fnv1a(s: string): number {
  let h = 0x811c9dc5;
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i);
    h = Math.imul(h, 0x01000193);
  }
  return h >>> 0;
}

export function splitTasks(ids: string[], opts: { frac?: number; salt?: string } = {}): HeldoutSplit {
  const frac = opts.frac ?? HOLDOUT_FRACTION;
  const salt = opts.salt ?? HOLDOUT_SALT;
  const families = new Map<string, string[]>();
  for (const id of [...ids].sort()) {
    const f = familyOf(id);
    const group = families.get(f);
    if (group) group.push(id);
    else families.set(f, [id]);
  }
  const ordered = [...families.keys()].sort((a, b) => fnv1a(salt + a) - fnv1a(salt + b) || a.localeCompare(b));
  const target = Math.max(1, Math.round(ids.length * frac));
  const heldout = new Set<string>();
  const train = new Set<string>();
  for (const f of ordered) {
    const group = families.get(f)!;
    if (heldout.size === 0 || heldout.size + group.length <= target) {
      for (const id of group) heldout.add(id);
    } else {
      for (const id of group) train.add(id);
    }
  }
  // a split must never be empty on the training side
  if (train.size === 0 && heldout.size > 1) {
    const last = [...heldout].sort().pop()!;
    heldout.delete(last);
    train.add(last);
  }
  return { train, heldout };
}

export class HeldoutLeakError extends Error {}

/** Throws if a held-out id is used by the search, tuning or curve fitting. */
export function assertNoLeakage(usedIds: Iterable<string>, heldout: ReadonlySet<string>): void {
  const leaks = [...usedIds].filter((id) => heldout.has(id));
  if (leaks.length > 0) {
    throw new HeldoutLeakError(`held-out tasks used by search/tuning: ${leaks.sort().join(", ")}`);
  }
}
