"""Command-line interface for tw-balance."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

from .core import balance_split


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Balanced 50/50 A/B covariate split via Bisection SDP + Top-Waterfill")
    ap.add_argument("input_csv", type=Path, help="Numeric CSV of covariates (header optional with --no-header)")
    ap.add_argument("--mode", choices=["hybrid", "rbf", "mahal"], default="hybrid")
    ap.add_argument("--draws", type=int, default=8)
    ap.add_argument("--no-polish", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-header", action="store_true")
    ap.add_argument("--id-col", type=int, default=None, help="0-based column index to treat as unit ID (excluded from covariates)")
    ap.add_argument("--out", type=Path, default=None, help="Output CSV path (unit_index, arm)")
    ap.add_argument("--json", action="store_true", help="Print JSON summary to stdout")
    args = ap.parse_args(argv)

    rows = []
    unit_ids = []
    with args.input_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        if not args.no_header:
            next(reader, None)
        for idx, row in enumerate(reader):
            if not row:
                continue
            if args.id_col is not None:
                unit_ids.append(row[args.id_col])
                vals = [float(v) for j, v in enumerate(row) if j != args.id_col]
            else:
                unit_ids.append(str(idx))
                vals = [float(v) for v in row]
            rows.append(vals)

    X = np.asarray(rows, dtype=np.float64)
    res = balance_split(X, mode=args.mode, n_draws=args.draws, polish=not args.no_polish, seed=args.seed)

    if args.out is not None:
        with args.out.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["unit_id", "arm"])
            for uid, xv in zip(unit_ids, res.x):
                w.writerow([uid, "T" if xv > 0 else "C"])

    summary = {
        "n": int(X.shape[0]),
        "p": int(X.shape[1]),
        "mode": res.mode,
        "d_mahal": round(res.metrics.d_mahal, 5),
        "l2_imbal": round(res.metrics.l2_imbal, 5),
        "max_smd": round(res.metrics.max_smd, 5),
        "mmd2": round(res.metrics.mmd2, 6),
        "ms": round(res.ms, 2),
    }
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(
            f"[tw-balance] n={summary['n']} p={summary['p']} mode={summary['mode']} | "
            f"D_M={summary['d_mahal']:.4f} L2={summary['l2_imbal']:.4f} max|SMD|={summary['max_smd']:.4f} "
            f"MMD^2={summary['mmd2']:.6f} ({summary['ms']:.1f} ms)",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
