"""Command-line interface for tw-balance."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

from .core import balance_multi_arm, balance_split


def _parse_float_or_nan(cell: str) -> float:
    s = cell.strip()
    if s == "" or s.lower() in {"na", "nan", "null", "none"}:
        return float("nan")
    return float(s)


def _is_finite_float(cell: str) -> bool:
    s = cell.strip()
    if not s:
        return False
    try:
        return bool(np.isfinite(float(s)))
    except ValueError:
        return False


def _normalize_col_index(col: int | None, ncols: int, flag: str) -> int | None:
    if col is None:
        return None
    norm = col + ncols if col < 0 else col
    if not (0 <= norm < ncols):
        raise ValueError(f"{flag}={col} is out of bounds for CSV with {ncols} columns")
    return norm


def _read_csv(
    path: Path,
    id_col: int | None,
    strata_col: int | None,
    has_header: bool,
) -> tuple[list[str], list[str], np.ndarray, np.ndarray | None]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f))
    non_empty_rows = [r for r in rows if r and any(c.strip() for c in r)]
    if not non_empty_rows:
        raise ValueError(f"Empty CSV: {path}")

    ncols = len(non_empty_rows[0])
    id_idx = _normalize_col_index(id_col, ncols, "--id-col")
    strata_idx = _normalize_col_index(strata_col, ncols, "--strata-col")
    if id_idx is not None and strata_idx is not None and id_idx == strata_idx:
        raise ValueError("--id-col and --strata-col cannot refer to the same column")

    skip_cols = {c for c in (id_idx, strata_idx) if c is not None}
    if has_header:
        first_row = non_empty_rows[0]
        check_cells = [first_row[j] for j in range(ncols) if j not in skip_cols]
        if check_cells and all(_is_finite_float(c) for c in check_cells):
            raise ValueError(
                f"Row 0 of {path} appears to be numeric data rather than column headers ({first_row!r}). "
                "Pass --no-header if this CSV has no header row, or include a header row."
            )
        header = first_row
        data_rows = non_empty_rows[1:]
    else:
        header = [f"col_{i}" for i in range(ncols)]
        data_rows = non_empty_rows

    if not data_rows:
        raise ValueError(f"CSV has no data rows: {path}")

    ids: list[str] = []
    strata_vals: list[str] = []
    feats: list[list[float]] = []
    for idx, r in enumerate(data_rows):
        if len(r) != ncols:
            raise ValueError(f"Inconsistent column count at data row {idx}: expected {ncols}, got {len(r)}")
        ids.append(r[id_idx] if id_idx is not None else str(idx))
        if strata_idx is not None:
            strata_vals.append(r[strata_idx].strip())
        feats.append([_parse_float_or_nan(c) for j, c in enumerate(r) if j not in skip_cols])

    strata_arr = np.asarray(strata_vals, dtype=object) if strata_idx is not None else None
    return header, ids, np.asarray(feats, dtype=np.float64), strata_arr


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="tw-balance",
        description="Balanced A/B covariate matching via Bisection SDP + Top-Waterfill rounding.",
    )
    parser.add_argument("input_csv", type=Path, help="Input CSV with numeric covariate columns")
    parser.add_argument("--mode", choices=["hybrid", "rbf", "mahal"], default="hybrid")
    parser.add_argument("--treat-frac", type=float, default=0.5, help="Treatment fraction in (0, 1), e.g. 0.5 or 0.2")
    parser.add_argument("--solver", choices=["sdp", "swap"], default="sdp", help="Optimization solver")
    parser.add_argument("--robustness", type=float, default=0.0, help="Spectral robustness knob in [0, 1]")
    parser.add_argument("--arms", type=int, default=2, help="Number of balanced arms (power of 2: 2, 4, 8)")
    parser.add_argument("--draws", type=int, default=8, help="Number of randomized rounding draws")
    parser.add_argument("--polish-passes", type=int, default=25, help="Max 1-swap polish passes")
    parser.add_argument("--no-polish", action="store_true", help="Disable 1-swap local polish")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--no-header", action="store_true", help="CSV has no header row")
    parser.add_argument("--id-col", type=int, default=None, help="0-based ID column index (excluded from covariates)")
    parser.add_argument("--strata-col", type=int, default=None, help="0-based stratum column index for hard blocking")
    parser.add_argument("--weights", type=str, default=None, help="Comma-separated covariate weights (length p)")
    parser.add_argument("--impute", choices=["median"], default=None, help="Median-impute NaNs with missingness flags")
    parser.add_argument("--out", type=Path, default=None, help="Output CSV path (id,arm)")
    parser.add_argument("--json", action="store_true", help="Print JSON summary to stdout")
    args = parser.parse_args(argv)

    _, ids, X, strata = _read_csv(args.input_csv, args.id_col, args.strata_col, has_header=not args.no_header)
    weights = np.asarray([float(v) for v in args.weights.split(",")], dtype=np.float64) if args.weights else None

    if args.arms == 2:
        res = balance_split(
            X,
            mode=args.mode,
            treat_frac=args.treat_frac,
            n_draws=args.draws,
            polish=not args.no_polish,
            polish_passes=args.polish_passes,
            solver=args.solver,
            robustness=args.robustness,
            weights=weights,
            impute=args.impute,
            strata=strata,
            seed=args.seed,
        )
        labels = ["T" if v > 0 else "C" for v in res.x]
        summary = {
            "n": len(ids),
            "n_treat": int(np.sum(res.mask_treat)),
            "n_control": int(np.sum(res.mask_control)),
            "p": int(X.shape[1]),
            "arms": 2,
            "treat_frac": args.treat_frac,
            "mode": res.mode,
            "solver": args.solver,
            "robustness": args.robustness,
            "d_mahal": round(res.metrics.d_mahal, 6),
            "l2_imbal": round(res.metrics.l2_imbal, 6),
            "max_smd": round(res.metrics.max_smd, 6),
            "mmd2": round(res.metrics.mmd2, 8),
            "ms": round(res.ms, 2),
        }
    else:
        if strata is not None:
            raise ValueError("--strata-col is currently supported for --arms 2 only")
        mres = balance_multi_arm(
            X,
            n_arms=args.arms,
            mode=args.mode,
            n_draws=args.draws,
            polish=not args.no_polish,
            polish_passes=args.polish_passes,
            solver=args.solver,
            weights=weights,
            impute=args.impute,
            seed=args.seed,
        )
        labels = [f"arm_{a}" for a in mres.arms]
        summary = {
            "n": len(ids),
            "p": int(X.shape[1]),
            "arms": args.arms,
            "counts": list(mres.counts),
            "mode": mres.mode,
            "solver": args.solver,
            "max_pairwise_dm": round(mres.max_pairwise_dm, 6),
            "max_pairwise_mmd2": round(mres.max_pairwise_mmd2, 8),
            "ms": round(mres.ms, 2),
        }

    if args.out is not None:
        with args.out.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["id", "arm"])
            for uid, lbl in zip(ids, labels):
                w.writerow([uid, lbl])

    if args.json:
        print(json.dumps(summary, indent=2))
    elif args.arms == 2:
        print(
            f"[tw-balance] n={summary['n']} p={summary['p']} mode={summary['mode']} solver={args.solver} | "
            f"D_M={summary['d_mahal']:.4f} L2={summary['l2_imbal']:.4f} "
            f"max|SMD|={summary['max_smd']:.4f} MMD^2={summary['mmd2']:.6f} ({summary['ms']:.1f} ms)"
        )
    else:
        print(
            f"[tw-balance] n={summary['n']} p={summary['p']} arms={args.arms} counts={summary['counts']} | "
            f"max_D_M={summary['max_pairwise_dm']:.4f} max_MMD^2={summary['max_pairwise_mmd2']:.6f} ({summary['ms']:.1f} ms)"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
