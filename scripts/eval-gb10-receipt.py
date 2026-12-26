#!/usr/bin/env python3
"""Evaluate a SPEAR DGX Spark (GB10 sm_121) JSON receipt with honest GO / NO-GO verdicts.

Hard-fails on:
  - missing schema fields or non-true `pass`
  - any `mismatches > 0` or `false_neg > 0`
  - non-finite `max_err` / `speedup` / `eff_gbs`

Flags workloads with speedup < 1.05x as `NO-GO` without hiding them.
"""
import json
import math
import sys
from pathlib import Path

REQUIRED_TOP = ("backend", "gpu", "sm", "free_mib", "total_mib", "workloads", "pass")
REQUIRED_ROW = ("name", "status", "base_ms", "opt_ms", "speedup", "eff_gbs", "max_err", "mismatches", "false_neg")


def evaluate(path: Path) -> int:
    data = json.loads(path.read_text(encoding="utf-8"))
    for k in REQUIRED_TOP:
        if k not in data:
            print(f"FAIL: missing top-level field '{k}'", file=sys.stderr)
            return 1

    print(f"=== SPEAR GB10 Receipt: {data['gpu']} ({data['sm']}) | free={data['free_mib']:.1f} / {data['total_mib']:.1f} MiB ===")
    print(f"{'Workload':<30} {'Base ms':>9} {'Opt ms':>9} {'Speedup':>8} {'eff-GB/s':>9} {'%273':>6} {'Err':>9} {'Verdict':>7}")
    print("-" * 96)

    hard_fail = not bool(data["pass"])
    go_count = 0
    nogo_count = 0
    peak = float(data.get("peak_gbs_ref", 273.0))

    for row in data["workloads"]:
        for k in REQUIRED_ROW:
            if k not in row:
                print(f"FAIL: workload missing field '{k}': {row}", file=sys.stderr)
                return 1
        name = str(row["name"])
        base_ms = float(row["base_ms"])
        opt_ms = float(row["opt_ms"])
        sp = float(row["speedup"])
        gbs = float(row["eff_gbs"])
        err = float(row["max_err"])
        mm = int(row["mismatches"])
        fn = int(row["false_neg"])
        pct = (gbs / peak * 100.0) if peak > 0 else 0.0

        finite_ok = all(math.isfinite(v) for v in (base_ms, opt_ms, sp, gbs, err))
        exact_ok = row["status"] == "OK" and finite_ok and mm == 0 and fn == 0
        if not exact_ok:
            verdict = "FAIL"
            hard_fail = True
        elif sp >= 1.05:
            verdict = "GO"
            go_count += 1
        else:
            verdict = "NO-GO"
            nogo_count += 1

        print(f"{name:<30} {base_ms:9.4f} {opt_ms:9.4f} {sp:7.2f}x {gbs:9.2f} {pct:5.1f}% {err:9.2e} {verdict:>7}")

    print("-" * 96)
    print(f"SUMMARY: GO={go_count} NO-GO={nogo_count} FAIL={1 if hard_fail else 0}")
    return 1 if hard_fail else 0


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: python3 scripts/eval-gb10-receipt.py <receipt.json>", file=sys.stderr)
        return 2
    return evaluate(Path(sys.argv[1]))


if __name__ == "__main__":
    raise SystemExit(main())
