#!/usr/bin/env python3
"""Phase-2 mesh-refinement study for the chemical-diffusion sim.

The frozen model fixes the grid spacing at 1.0, so the phase-1 shapes are
different physical domains, not refinements of one domain. This study
therefore refines the `medium` domain (33 x 35 units) itself:

    rung 0: 33 x 35   cells at h = 1     dt = 0.1      40  steps (T = 4)
    rung 1: 66 x 70   cells at h = 0.5   dt = 0.025   160  steps (T = 4)
    rung 2: 132 x 140 cells at h = 0.25  dt = 0.00625 640  steps (T = 4)

dt scales with h^2, so dt*D*(2/h^2) - the five-point periodic linear
stability number - is identical on every rung. The seed rectangles keep
their physical place: their cell thresholds double per refinement (2/1 ->
4/2 -> 8/4). Because seeds align to cell boundaries, their physical width
converges (5.0 -> 4.5 -> 4.25 units) rather than staying fixed; the study
measures scheme and initial-condition discretization together, which is
the honest phase-2 claim.

Fields are compared between rungs at the coarser grid's cell centers.
Under exact doubling those centers sit halfway between the fine grid's
cell centers on both axes, so the comparison value is the plain 2x2 (or
4x4) block average of the finer field.

The binary64 reference here is the same Lie-split process as
`chem_baseline.py` with the seed thresholds as parameters. It is checked
against the independent acceptance reference at the frozen shapes first.

usage:
  converge.py [--case coupled|diffusion] [--rust PATH] [--faber PATH]
"""
from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from pathlib import Path

import numpy as np

REFERENCE = Path(__file__).resolve().parent
SIM = REFERENCE.parent
REPO = SIM.parents[2]
ACCEPTANCE = REPO / "corpus" / "acceptance" / "chemical-diffusion" / "reference"

DU = 0.16
DV = 0.08
FEED = 0.04
KILL = 0.06
LOSS = FEED + KILL
MIN_CONCENTRATION = -1.0e-7

# (rows, cols, steps, dt, center_seed_cells, corner_seed_cells, h, shape name)
LADDER = [
    (33, 35, 40, 0.1, 2, 1, 1.0, "medium"),
    (66, 70, 160, 0.025, 4, 2, 0.5, "refine1"),
    (132, 140, 640, 0.00625, 8, 4, 0.25, "refine2"),
]
TOL_ABS = 2e-5
TOL_REL = 2e-5


def _make_numba_sim():
    from numba import njit

    @njit(cache=False)
    def _simulate(
        u, v, steps, dt, reaction, diffusion, center_cells, corner_cells
    ):
        rows, cols = u.shape
        ru = np.empty((rows, cols), dtype=u.dtype)
        rv = np.empty((rows, cols), dtype=u.dtype)
        center_row = rows // 2
        center_col = cols // 2
        for row in range(rows):
            for col in range(cols):
                d_row = abs(row - center_row)
                if d_row > rows - d_row:
                    d_row = rows - d_row
                d_col = abs(col - center_col)
                if d_col > cols - d_col:
                    d_col = cols - d_col
                d0_row = min(row, rows - row)
                d0_col = min(col, cols - col)
                if (
                    d_row <= center_cells and d_col <= center_cells
                ) or (d0_row <= corner_cells and d0_col <= corner_cells):
                    u[row, col] = 0.5
                    v[row, col] = 0.25
        for _ in range(steps):
            if reaction:
                for row in range(rows):
                    for col in range(cols):
                        uu = u[row, col]
                        vv = v[row, col]
                        uvv = uu * vv * vv
                        ru[row, col] = uu + dt * (-uvv + FEED * (1.0 - uu))
                        rv[row, col] = vv + dt * (uvv - LOSS * vv)
            else:
                ru[:, :] = u
                rv[:, :] = v
            if diffusion:
                for row in range(rows):
                    up = (row - 1) % rows
                    down = (row + 1) % rows
                    for col in range(cols):
                        left = (col - 1) % cols
                        right = (col + 1) % cols
                        lap_u = (
                            ru[up, col] + ru[down, col]
                            + ru[row, left] + ru[row, right] - 4.0 * ru[row, col]
                        )
                        lap_v = (
                            rv[up, col] + rv[down, col]
                            + rv[row, left] + rv[row, right] - 4.0 * rv[row, col]
                        )
                        u[row, col] = ru[row, col] + dt * DU * lap_u
                        v[row, col] = rv[row, col] + dt * DV * lap_v
            else:
                u[:, :] = ru
                v[:, :] = rv
        return u, v

    def simulate(case, rows, cols, steps, dt, center_cells, corner_cells):
        u = np.ones((rows, cols), dtype=np.float64)
        v = np.zeros((rows, cols), dtype=np.float64)
        if case == "reaction":
            u.fill(0.5)
        u, v = _simulate(
            u, v, steps, dt, case != "diffusion", case != "reaction",
            center_cells, corner_cells,
        )
        for name, field in (("u", u), ("v", v)):
            if not np.isfinite(field).all() or (field < MIN_CONCENTRATION).any():
                raise FloatingPointError("nonfinite or negative %s" % name)
        return u, v

    return simulate


def block_average(field: np.ndarray, factor: int) -> np.ndarray:
    """Average `factor`-sized blocks of a periodic field, wrapping at edges."""
    rows, cols = field.shape
    shape = (rows // factor, factor, cols // factor, factor)
    return field.reshape(shape).mean(axis=(1, 3))


def validate_against_acceptance(simulate) -> None:
    sys.path.insert(0, str(ACCEPTANCE))
    import model  # the independent binary64 acceptance reference

    print("== convergence reference vs acceptance reference (frozen shapes) ==")
    worst = 0.0
    for case in ("coupled", "diffusion"):
        for rows, cols in ((17, 19), (33, 35)):
            ru, rv = model.simulate(case=case, rows=rows, cols=cols, steps=40, dt=0.1)
            bu, bv = simulate(case, rows, cols, 40, 0.1, 2, 1)
            ru = np.asarray(ru).reshape(rows, cols)
            rv = np.asarray(rv).reshape(rows, cols)
            worst = max(
                worst,
                float(np.max(np.abs(bu - ru))),
                float(np.max(np.abs(bv - rv))),
            )
    print("  worst max deviation: %.3e (machine-epsilon scale expected)" % worst)


def parse_fab_csv(text: str) -> tuple:
    reader = csv.reader(text.splitlines())
    next(reader)
    cells = {}
    for row in reader:
        cells[(int(row[1]), int(row[2]))] = (float(row[3]), float(row[4]))
    rows = max(r for r, _ in cells) + 1
    cols = max(c for _, c in cells) + 1
    u = np.zeros((rows, cols))
    v = np.zeros((rows, cols))
    for (r, c), (fu, fv) in cells.items():
        u[r, c] = fu
        v[r, c] = fv
    return u, v


def contract_violations(actual: np.ndarray, reference: np.ndarray) -> int:
    return int(
        (
            np.abs(actual - reference)
            > (TOL_ABS + TOL_REL * np.abs(reference))
        ).sum()
    )


def quantization_mask(
    rows: int, cols: int, center_cells: int, corner_cells: int, margin: int
) -> np.ndarray:
    """True where the cell-quantized seed edges make pointwise comparison
    meaningless. The seed rectangles are defined by toroidal cell distance,
    so their physical extent shifts by O(h) between rungs while the seeded
    value jumps 0.5 -> 1.0 at the edge; that O(1) edge difference diffuses
    about a unit by T=4. Cells within `margin` coarse cells of either seed
    threshold are masked out of the scheme-convergence comparison."""
    center = (rows // 2, cols // 2)
    row = np.arange(rows)[:, None]
    col = np.arange(cols)[None, :]
    d_center_row = np.minimum(np.abs(row - center[0]), rows - np.abs(row - center[0]))
    d_center_col = np.minimum(np.abs(col - center[1]), cols - np.abs(col - center[1]))
    d_center = np.maximum(d_center_row, d_center_col)
    d_origin = np.maximum(np.minimum(row, rows - row), np.minimum(col, cols - col))
    return (d_center <= center_cells + margin) | (d_origin <= corner_cells + margin)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--case", default="coupled", choices=("coupled", "diffusion"))
    parser.add_argument("--rust", default=str(SIM / "target" / "release" / "chemical-diffusion"))
    parser.add_argument("--faber", default=str(REPO / "target" / "debug" / "faber"))
    args = parser.parse_args()

    simulate = _make_numba_sim()
    # Warm the JIT once, outside any measurement.
    simulate(args.case, 33, 35, 1, 0.1, 2, 1)

    validate_against_acceptance(simulate)
    print(
        "== ladder: %s, domain 33x35 at h=1 refined to h=0.5 and h=0.25 (T=4) =="
        % args.case
    )

    fields = []
    for index, (rows, cols, steps, dt, center_cells, corner_cells, h, shape) in enumerate(LADDER):
        u, v = simulate(args.case, rows, cols, steps, dt, center_cells, corner_cells)
        fields.append((u, v, rows, cols, h))

        rust = subprocess.run(
            [args.rust, args.case, str(steps), repr(dt), shape],
            capture_output=True, text=True, check=True,
        )
        fu, fv = parse_fab_csv(rust.stdout)
        du = contract_violations(fu, u)
        dv = contract_violations(fv, v)
        worst_u = float(np.max(np.abs(fu - u)))
        worst_v = float(np.max(np.abs(fv - v)))
        print(
            "  rung %d %-7s %3dx%-3d h=%-5g dt=%-8g rust-vs-ref max|du|=%.3e max|dv|=%.3e violations=%d"
            % (index, shape, rows, cols, h, dt, worst_u, worst_v, du + dv)
        )

        runner = subprocess.run(
            [args.faber, "run", "--device", "interpreter", str(SIM), "--",
             args.case, str(steps), repr(dt), shape],
            capture_output=True, text=True, check=True,
        )
        gu, gv = parse_fab_csv(runner.stdout)
        byte_equal = runner.stdout == rust.stdout
        print(
            "           runner-reference vs rust byte-identical: %s; vs ref violations=%d"
            % (byte_equal, contract_violations(gu, u) + contract_violations(gv, v))
        )

    print("== convergence at cell centers (successive refinements) ==")
    (u0, v0, r0, c0, h0), (u1, v1, r1, c1, h1), (u2, v2, _, _, h2) = fields
    # The seeds' cell-quantized edges differ by O(h) physically while their
    # values differ by O(1); the unmasked max-norm therefore carries an
    # IC-quantization floor. Both the unmasked and the masked (scheme-only)
    # differences are reported.
    mask0 = quantization_mask(r0, c0, 2, 1, 3)
    mask1 = quantization_mask(r1, c1, 4, 2, 6)
    def masked_max(coarse, fine_avg, mask):
        difference = np.abs(coarse - fine_avg)
        difference[mask] = 0.0
        return float(np.max(difference))
    d10_u = float(np.max(np.abs(u0 - block_average(u1, 2))))
    d10_v = float(np.max(np.abs(v0 - block_average(v1, 2))))
    d21_u = float(np.max(np.abs(u1 - block_average(u2, 2))))
    d21_v = float(np.max(np.abs(v1 - block_average(v2, 2))))
    d20_u = float(np.max(np.abs(u0 - block_average(u2, 4))))
    m10_u = masked_max(u0, block_average(u1, 2), mask0)
    m10_v = masked_max(v0, block_average(v1, 2), mask0)
    m21_u = masked_max(u1, block_average(u2, 2), mask1)
    m21_v = masked_max(v1, block_average(v2, 2), mask1)
    print("  unmasked |h=1 - avg(h=0.5)|    max|du| = %.3e  max|dv| = %.3e" % (d10_u, d10_v))
    print("  unmasked |h=0.5 - avg(h=0.25)| max|du| = %.3e  max|dv| = %.3e" % (d21_u, d21_v))
    print(
        "  unmasked floor: the seed edges are cell-quantized, so the initial"
        " fields themselves differ by O(1) in an O(h) band; the flat"
        " unmasked difference is that IC floor, not scheme drift."
    )
    print("  masked   |h=1 - avg(h=0.5)|    max|du| = %.3e  max|dv| = %.3e" % (m10_u, m10_v))
    print("  masked   |h=0.5 - avg(h=0.25)| max|du| = %.3e  max|dv| = %.3e" % (m21_u, m21_v))
    if m21_u > 0 and m10_u > 0:
        order_u = np.log2(m10_u / m21_u)
        order_v = np.log2(m10_v / m21_v) if m10_v > 0 and m21_v > 0 else float("nan")
        print(
            "  masked observed order: u %.2f, v %.2f"
            " (O(h^2) expected: five-point stencil with dt scaling as h^2;"
            " Lie splitting adds O(dt) = O(h^2))"
            % (order_u, order_v)
        )
    print(
        "  unmasked |h=1 - avg(h=0.25)| max|du| = %.3e (end-to-end refinement gap)"
        % d20_u
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
