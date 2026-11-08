#!/usr/bin/env python3
"""Collect the dimension-sweep numbers from the transcripts in /tmp/sch_sweep."""
import glob
import re
import sys

rows = []
for path in sorted(glob.glob("/tmp/sch_sweep/*.txt")):
    name = path.split("/")[-1].replace(".txt", "")
    if name.startswith(("cpu", "m_")):
        continue
    parts = name.split("_")
    d, L, seed, mode, radius = parts[0], parts[1], parts[2], parts[3], parts[4]
    txt = open(path).read()
    def g(pat, cast=float, default=None):
        m = re.search(pat, txt)
        return cast(m.group(1)) if m else default
    calib = re.search(r"calib,(\d+),(\d+),([0-9.e-]+),([0-9.e-]+),([0-9.e-]+)", txt)
    init = g(r"init,(\d+)", int)
    A = g(r"params,\d+,\d+,\d+,(\d+)", int)
    OFF = g(r"params,\d+,\d+,\d+,\d+,(\d+)", int)
    C = g(r"params,\d+,\d+,(\d+)", int)
    stop = re.search(r"stop,(\d+),(\d+)", txt)
    rounds, cap = (int(stop.group(1)), int(stop.group(2))) if stop else (0, 0)
    mv = re.search(r"metrics_moves,(\d+),(\d+),(\d+),([0-9.eNaN+-]+)", txt)
    total, logged, ever, mpu = (int(mv.group(1)), int(mv.group(2)), int(mv.group(3)), float(mv.group(4))) if mv else (0, 0, 0, 0.0)
    lk = re.search(r"metrics_like,([0-9.e-]+),([0-9.e-]+),([0-9.e-]+),([0-9.eNaN+-]+)", txt)
    like_share = float(lk.group(3)) if lk else 0.0
    mean_block = float(lk.group(4)) if lk else 0.0
    pr = re.search(r"metrics_pairs,(\d+),(\d+)", txt)
    unlike, face = (int(pr.group(1)), int(pr.group(2))) if pr else (0, 0)
    cc = re.search(r"metrics_casc,([0-9.eNaN+-]+),([0-9.eNaN+-]+),(\d+)", txt)
    mcasc, mspread, cmax = (float(cc.group(1)), float(cc.group(2)), int(cc.group(3))) if cc else (0.0, 0.0, 0)
    k1, k2, q = (int(calib.group(1)), int(calib.group(2)), float(calib.group(5))) if calib else (0, 0, 0.0)
    rows.append(dict(name=name, d=int(d), L=int(L), seed=int(seed), mode=int(mode), radius=int(radius),
                     C=C, A=A, OFF=OFF, k1=k1, k2=k2, q=q, init=init, rounds=rounds, cap=cap,
                     total=total, ever=ever, mpu=mpu, like=like_share, mb=mean_block,
                     unlike_frac=(unlike / face if face else 0.0), mcasc=mcasc, mspread=mspread,
                     cmax=cmax, spread_L=(mspread / int(L) if int(L) else 0.0)))

mode_name = {0: "Moore", 1: "vN", 2: "sq2D"}
print("=== Moore sweep (calibrated to ~15% initially unhappy) ===")
print("d  L     C      OFF  k/k+1 (q)        init%  mv/unh  ever%  like   unlike% meanCasc maxC  spread/L rounds")
for r in rows:
    if r["mode"] == 0:
        print("%d  %-4d %-6d %-4d %d/%d(%.2f) %5.1f  %5.2f  %5.1f  %.3f  %.4f  %6.2f  %4d  %6.2f  %d%s" % (
            r["d"], r["L"], r["C"], r["OFF"], r["k1"], r["k2"], r["q"],
            100.0 * r["init"] / r["A"], r["mpu"], 100.0 * r["ever"] / r["A"],
            r["like"], r["unlike_frac"], r["mcasc"], r["cmax"], r["spread_L"],
            r["rounds"], "*" if r["cap"] else ""))
print()
print("=== Controls: equal neighbour counts ===")
for r in rows:
    if r["mode"] == 2:
        print("2D sq r=%d L=%d (OFF=%d) seed %d: init%% %.1f mv/unh %.2f ever%% %.1f like %.3f meanCasc %.2f maxC %d" % (
            r["radius"], r["L"], r["OFF"], r["seed"], 100.0 * r["init"] / r["A"], r["mpu"],
            100.0 * r["ever"] / r["A"], r["like"], r["mcasc"], r["cmax"]))
print()
print("=== von Neumann ===")
for r in rows:
    if r["mode"] == 1:
        print("d=%d L=%d (OFF=%d) seed %d: init%% %.1f mv/unh %.2f ever%% %.1f like %.3f meanCasc %.2f maxC %d" % (
            r["d"], r["L"], r["OFF"], r["seed"], 100.0 * r["init"] / r["A"], r["mpu"],
            100.0 * r["ever"] / r["A"], r["like"], r["mcasc"], r["cmax"]))
