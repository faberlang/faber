#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Cell-by-cell comparison of the Faber run against the Python solver (unit 5).

Reads the refcheck package's dump

    faber run corpus/simulations/global-flood/refcheck [--device cpu|reference]

whose "h,r,c,depth" lines hold every interior cell after 20 steps of the
corpus flip, and the independent solver's dump

    python3 reference/flood_reference.py --steps 20 --dump 20 dump.txt

whose "r,c,repr(depth)" lines hold the same cells, and checks them against
each other: every interior depth must agree to 1e-9 m (the rung's oracle;
measured 1.8e-12 m). The refcheck file may be "-" for stdin. The q lines in
the refcheck output are momentum, which the Python dump does not carry, and
are ignored.

usage: python3 reference/refcheck_compare.py <refcheck-output|-> <python-dump>
"""
import math
import sys

LIMIT = 1e-9


def load_faber(path):
    cells = {}
    with sys.stdin if path == "-" else open(path) as f:
        for line in f:
            parts = line.strip().split(",")
            if len(parts) != 4 or parts[0] != "h":
                continue
            cells[(int(parts[1]), int(parts[2]))] = float(parts[3])
    return cells


def load_python(path):
    cells = {}
    with open(path) as f:
        for line in f:
            parts = line.strip().split(",")
            if len(parts) != 3:
                continue
            cells[(int(parts[0]), int(parts[1]))] = float(parts[2])
    return cells


def main():
    if len(sys.argv) != 3:
        print(__doc__)
        return 2
    faber = load_faber(sys.argv[1])
    ref = load_python(sys.argv[2])
    if faber.keys() != ref.keys():
        only_faber = len(faber.keys() - ref.keys())
        only_ref = len(ref.keys() - faber.keys())
        print(f"FAIL: cell sets differ ({len(faber)} faber vs {len(ref)} reference;"
              f" {only_faber} faber-only, {only_ref} reference-only)")
        return 1
    for cell, faber_depth in faber.items():
        reference_depth = ref[cell]
        if not math.isfinite(faber_depth) or not math.isfinite(reference_depth):
            print(f"FAIL: non-finite depth at cell {cell} "
                  f"(faber {faber_depth}, reference {reference_depth})")
            return 1
    worst = max(faber, key=lambda k: abs(faber[k] - ref[k]))
    worst_dh = abs(faber[worst] - ref[worst])
    print(f"refcheck: {len(faber)} interior cells compared after 20 steps of the flip")
    print(f"  worst depth difference: {worst_dh:.3e} m (limit {LIMIT:.0e}) at cell {worst}")
    ok = worst_dh <= LIMIT
    print("PASS: the Faber solver matches the independent Python solver" if ok
          else "FAIL: Faber and Python solvers disagree")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
