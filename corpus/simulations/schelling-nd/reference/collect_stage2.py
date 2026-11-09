#!/usr/bin/env python3
"""Regenerate the SCIENTIFIC_MODEL.md tables from committed transcripts.

Usage: python3 collect_stage2.py [transcript-dir]
Default dir: ../receipts/sweep-transcripts-2026-11-08 relative to this file.
"""
import glob
import os
import re
import sys

root = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
    os.path.dirname(__file__), "..", "receipts", "sweep-transcripts-2026-11-08")

rows = []
for path in sorted(glob.glob(os.path.join(root, "*.txt"))):
    txt = open(path).read()
    if "error,cells" in txt:
        continue
    name = os.path.basename(path)[:-4]
    d, L, seed, mode, radius = (int(x) for x in name.split("_")[:5])

    def g(pat, cast=float):
        m = re.search(pat, txt)
        return cast(m.group(1)) if m else None

    A = g(r"params,\d+,\d+,\d+,(\d+)", int)
    C = g(r"params,\d+,\d+,(\d+)", int)
    OFF = g(r"params,\d+,\d+,\d+,\d+,(\d+)", int)
    k = g(r"calib,(\d+),", int)
    init = g(r"init,(\d+)", int)
    mv = re.search(r"metrics_moves,(\d+),(\d+),(\d+),([0-9.eNaN+-]+)", txt)
    total, ever, mpu = int(mv.group(1)), int(mv.group(3)), float(mv.group(4))
    like = float(re.search(r"metrics_like,([0-9.e-]+),([0-9.e-]+),([0-9.e-]+),", txt).group(3))
    pr = re.search(r"metrics_pairs,(\d+),(\d+)", txt)
    unlike = int(pr.group(1)) / int(pr.group(2))
    cc = re.search(r"metrics_casc,([0-9.eNaN+-]+),(\d+)", txt)
    mcasc, cmax = float(cc.group(1)), int(cc.group(2))
    fl = re.search(r"metrics_flips,([0-9.eNaN+-]+),([0-9.eNaN+-]+)", txt)
    fpm, tipd = float(fl.group(1)), float(fl.group(2))
    f0 = re.search(r"flips,0,(\d+)", txt)
    r0 = re.search(r"round,0,(\d+)", txt)
    early = int(f0.group(1)) / int(r0.group(1)) if (f0 and r0 and int(r0.group(1))) else 0.0
    rounds = g(r"stop,(\d+),", int)
    rows.append(dict(d=d, mode=mode, L=L, seed=seed, C=C, OFF=OFF, k=k or 0, init=init,
                     A=A, mpu=mpu, ever=ever, like=like, unlike=unlike, mcasc=mcasc,
                     cmax=cmax, fpm=fpm, early=early, tipd=tipd, rounds=rounds))


def agg(sel):
    xs = [r for r in rows if sel(r)]
    n = len(xs)
    m = lambda key: sum(x[key] for x in xs) / n
    mx = lambda key: max(x[key] for x in xs)
    return dict(n=n, C=m('C'), OFF=m('OFF'), k=m('k'), init=100 * m('init') / m('A'),
                mpu=m('mpu'), ever=100 * m('ever') / m('A'), like=m('like'),
                unlike=100 * m('unlike'), mcasc=m('mcasc'), cmax=mx('cmax'),
                fpm=m('fpm'), early=m('early'), tipd=m('tipd'), rounds=m('rounds'),
                L=m('L'))


print("=== Moore d=2..6 ===")
print("d  C      OFF  k    init% mv/unh ever% like  unlike% meanCasc maxC flips/mv r0/mv tip  tip/L rounds n")
for d in (2, 3, 4, 5, 6):
    a = agg(lambda r, d=d: r['d'] == d and r['mode'] == 0)
    print("%d  %-6d %-4d %-4d %.1f  %.2f  %.1f  %.3f %.1f   %.2f    %-4d %.2f    %.2f  %.2f %.2f  %d      %d" % (
        d, a['C'], a['OFF'], a['k'], a['init'], a['mpu'], a['ever'], a['like'], a['unlike'],
        a['mcasc'], a['cmax'], a['fpm'], a['early'], a['tipd'], a['tipd'] / a['L'],
        a['rounds'], a['n']))
print()
print("=== Controls (mode 2) ===")
for r in rows:
    if r['mode'] == 2:
        print("L=%d OFF=%d seed%d: mv/unh %.2f ever %.1f%% meanCasc %.2f flips/mv %.2f tip %.2f" % (
            r['L'], r['OFF'], r['seed'], r['mpu'], 100 * r['ever'] / r['A'], r['mcasc'], r['fpm'], r['tipd']))
print()
print("=== von Neumann ===")
for d in (2, 3, 4, 5, 6):
    a = agg(lambda r, d=d: r['d'] == d and r['mode'] == 1)
    print("d=%d OFF=%d: mv/unh %.2f flips/mv %.2f r0 %.2f ever %.1f%% like %.3f meanCasc %.2f" % (
        d, a['OFF'], a['mpu'], a['fpm'], a['early'], a['ever'], a['like'], a['mcasc']))
