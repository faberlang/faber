#!/usr/bin/env python3
"""Fastest-honest Python-family baseline for the chemical-diffusion sim.

The process is the one frozen in `../SCIENTIFIC_MODEL.md`: Gray–Scott
reaction–diffusion on a periodic rectangular grid, Lie splitting (the reaction
stage computes both outputs from the old pair, the diffusion stage computes
both outputs from the complete reaction stage), forward Euler in both
substeps, five-point periodic Laplacian, frozen rates Du=0.16 Dv=0.08
F=0.04 k=0.06, deterministic seed rectangles, no noise, no clipping.

Two independent implementations of that same process:

- `numpy`: vectorized NumPy. One step is ~10 whole-field vector ops (four
  `np.roll` shifts, the Laplacian, the two reaction updates, the two diffusion
  updates). At the frozen shapes (17x19, 33x35 = 1155 cells) each op is far
  below NumPy's dispatch overhead, so per-step cost is fixed overhead, not
  arithmetic.

- `numba`: one `@njit` (serial, `parallel=False`, plain `range`) function that
  runs the entire time loop over preallocated scratch buffers with explicit
  indices. The whole loop compiles once; there is no per-step dispatch. At
  1155 cells per step this is the fastest honest form: threading cannot pay
  for its own startup at this grain, so `prange` is deliberately not used.
  (Campaign rule: serialism is verified by CPU time vs wall time in the bench
  harness, and `error_model` is irrelevant because the kernels contain no
  division.)

`dtype` selects binary64 (default; mirrors the acceptance reference contract)
or binary32 (the Faber kernels' compute width, for closest-parity agreement
checks). The stencil sums north+south+west+east-4*center in every variant;
association therefore differs from the acceptance reference's x/y-split form,
which is part of the stated agreement tolerance, not a bug.

Validation mirrors the model contract: reject nonfinite values or any value
below -1e-7 after a step; never clip.

Output: the same CSV shape as the Faber program (`case,row,col,u,v`), values
at full float precision. Comparators parse; the byte-level oracle lives in
the smoke package's `+++ text stdout` section, not here.

usage:
  chem_baseline.py [--impl numba|numpy] [--dtype f64|f32]
                   [--case coupled|diffusion|equilibrium|reaction]
                   [--rows 33] [--cols 35] [--steps 40] [--dt 0.1]
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

DU = 0.16
DV = 0.08
FEED = 0.04
KILL = 0.06
LOSS = FEED + KILL  # 0.10; the Faber kernels hard-code this literal
MIN_CONCENTRATION = -1.0e-7
CASES = ("coupled", "diffusion", "equilibrium", "reaction")
DTYPES = {"f64": np.float64, "f32": np.float32}


def initial(case: str, rows: int, cols: int, dtype) -> tuple:
    """The frozen initial fields: background (1, 0) with the two deterministic
    seed rectangles at (0.5, 0.25); reaction case is uniform (0.5, 0)."""
    if case == "equilibrium":
        return np.ones((rows, cols), dtype=dtype), np.zeros((rows, cols), dtype=dtype)
    if case == "reaction":
        return np.full((rows, cols), 0.5, dtype=dtype), np.zeros((rows, cols), dtype=dtype)
    u = np.ones((rows, cols), dtype=dtype)
    v = np.zeros((rows, cols), dtype=dtype)
    center = (rows // 2, cols // 2)
    for row in range(rows):
        for col in range(cols):
            d_row = abs(row - center[0])
            d_row = min(d_row, rows - d_row)
            d_col = abs(col - center[1])
            d_col = min(d_col, cols - d_col)
            d0_row = min(row, rows - row)
            d0_col = min(col, cols - col)
            if (d_row <= 2 and d_col <= 2) or (d0_row <= 1 and d0_col <= 1):
                u[row, col] = 0.5
                v[row, col] = 0.25
    return u, v


def _validate(u: np.ndarray, v: np.ndarray) -> None:
    for name, field in (("u", u), ("v", v)):
        if not np.isfinite(field).all():
            raise FloatingPointError("nonfinite %s concentration" % name)
        if (field < MIN_CONCENTRATION).any():
            raise FloatingPointError("negative %s concentration" % name)


def simulate_numpy(
    case: str,
    rows: int,
    cols: int,
    steps: int,
    dt: float,
    dtype=np.float64,
) -> tuple:
    """Vectorized NumPy form of the same Lie-split process."""
    reaction = case != "diffusion"
    diffusion = case != "reaction"
    u, v = initial(case, rows, cols, dtype)
    for _ in range(steps):
        if reaction:
            uvv = u * v * v
            ru = u + dt * (-uvv + FEED * (1.0 - u))
            rv = v + dt * (uvv - LOSS * v)
        else:
            ru, rv = u, v
        if diffusion:
            lap_u = (
                np.roll(ru, 1, 0) + np.roll(ru, -1, 0)
                + np.roll(ru, 1, 1) + np.roll(ru, -1, 1) - 4.0 * ru
            )
            lap_v = (
                np.roll(rv, 1, 0) + np.roll(rv, -1, 0)
                + np.roll(rv, 1, 1) + np.roll(rv, -1, 1) - 4.0 * rv
            )
            u = ru + (dt * DU) * lap_u
            v = rv + (dt * DV) * lap_v
        else:
            u, v = ru, rv
        _validate(u, v)
    return u, v


def _make_numba_sim():
    from numba import njit

    @njit(cache=False)
    def _simulate(u, v, steps, dt, reaction, diffusion):
        rows, cols = u.shape
        ru = np.empty((rows, cols), dtype=u.dtype)
        rv = np.empty((rows, cols), dtype=u.dtype)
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

    def simulate(case, rows, cols, steps, dt, dtype=np.float64):
        u, v = initial(case, rows, cols, dtype)
        u, v = _simulate(
            u, v, steps, dt, case != "diffusion", case != "reaction"
        )
        _validate(u, v)
        return u, v

    return simulate


_simulators = {"numpy": simulate_numpy}


def simulator(name: str):
    if name not in _simulators:
        _simulators[name] = _make_numba_sim()
    return _simulators[name]


def emit_csv(case: str, u: np.ndarray, v: np.ndarray) -> None:
    rows, cols = u.shape
    out = sys.stdout
    out.write("case,row,col,u,v\n")
    for row in range(rows):
        for col in range(cols):
            out.write(
                "%s,%d,%d,%r,%r\n" % (case, row, col, float(u[row, col]), float(v[row, col]))
            )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--impl", choices=("numba", "numpy"), default="numba")
    parser.add_argument("--dtype", choices=tuple(DTYPES), default="f64")
    parser.add_argument("--case", choices=CASES, default="coupled")
    parser.add_argument("--rows", type=int, default=33)
    parser.add_argument("--cols", type=int, default=35)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--dt", type=float, default=0.1)
    args = parser.parse_args()
    if args.rows * args.cols > 33 * 35:
        parser.error("shape exceeds the reference cell budget")
    if not 0 <= args.steps <= 1000:
        parser.error("steps must be between 0 and 1000")
    if not 0.0 < args.dt <= 0.25:
        parser.error("dt must be finite, positive, and no greater than 0.25")
    u, v = simulator(args.impl)(args.case, args.rows, args.cols, args.steps, args.dt, DTYPES[args.dtype])
    emit_csv(args.case, u, v)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
