#!/usr/bin/env python3
"""Agreement harness: Python-family baselines versus a Faber magna transcript.

Answers the sim campaign's agreement question: do the baseline and Faber
compute the same physical quantities? Compares a baseline run
(reference/orbit_baseline.py, any variant) against a Faber transcript in the
magna.fab summary/sample format — fixtures/magna-256.expected by default, or
any captured `faber run ... magna.fab` stdout passed with --transcript.

Tolerance statement (binary32 compute on both sides; Faber's default kernel
tier contracts FMA, the Python family does not, so wall-boundary decisions can
fall one step earlier or later on rare particles):

  gate (hard):
    - the five wall-class counts m0..m4 are exact integers;
    - per-sample wall class is exact whenever that sample's step counts
      agree;
    - per-sample step count differs by at most 1;
    - total steps agree within 1e-6 relative (documented FMA boundary flips
      are reported, not gated away silently);
    - per-sample x/y/z/vx/vy/vz agree within 5e-4 absolute whenever the
      sample's step counts agree (the sim's own acceptance law for positions
      at a common step; a step-boundary flip is reported beside its step
      difference instead of being compared against a wrong-time position);
    - max energy drift agrees within 1e-4 absolute (drift magnitudes are of
      order 1e-6..1e-5; the Faber Metal max-reduction NaN-drop footnote is
      reported, not gated).

  reported (never gated): energy_nan_count, per-sample deltas, every
  field that only misses its gate because of a step-boundary flip.

Exit 0 = agreement; exit 1 = a gate violated. Prints one line per field
group. Run outcomes stay out of the repo: redirect output if you want to keep
it.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIXTURE = HERE.parent / "fixtures" / "magna-256.expected"

STEP_ABS = 1
TOTAL_STEPS_REL = 1e-6
POS_ABS = 5e-4
ENERGY_ABS = 1e-4


def parse_transcript(text):
    summary = None
    samples = []
    for line in text.splitlines():
        parts = line.split(",")
        if parts[0] == "summary" and summary is None:
            summary = {
                "first_id": int(parts[1]), "particles": int(parts[2]),
                "m0": int(float(parts[4])), "m1": int(float(parts[5])),
                "m2": int(float(parts[6])), "m3": int(float(parts[7])),
                "m4": int(float(parts[8])),
                "max_energy_drift": float(parts[9]), "total_steps": float(parts[10]),
            }
        elif parts[0] == "sample":
            samples.append({
                "id": int(parts[1]), "wall": float(parts[2]), "steps": float(parts[3]),
                "x": float(parts[4]), "y": float(parts[5]), "z": float(parts[6]),
                "vx": float(parts[7]), "vy": float(parts[8]), "vz": float(parts[9]),
                "energy_error": float(parts[10]),
            })
    if summary is None or not samples:
        raise ValueError("transcript has no summary/sample lines")
    return summary, samples


def run_baseline(mode, particles, first_id, venv_python, single=False, threads=None):
    cmd = [str(venv_python), str(HERE / "orbit_baseline.py"), mode,
           str(particles), str(first_id), "--samples"]
    if single:
        cmd.append("--single")
    if threads:
        cmd += ["--threads", str(threads)]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True)
    record = json.loads(out.stdout.strip().splitlines()[-1])
    return record, " ".join(str(part) for part in cmd)


def compare(label, faber_summary, faber_samples, base_record, problems):
    notes = []
    counts = [("m0", faber_summary["m0"], base_record["m0"]),
              ("m1", faber_summary["m1"], base_record["m1"]),
              ("m2", faber_summary["m2"], base_record["m2"]),
              ("m3", faber_summary["m3"], base_record["m3"]),
              ("m4", faber_summary["m4"], base_record["m4"])]
    for name, a, b in counts:
        if a != b:
            problems.append(f"{label}: wall count {name}: faber {a} != baseline {b}")
    total_a, total_b = faber_summary["total_steps"], base_record["total_steps"]
    rel = abs(total_a - total_b) / max(total_a, 1)
    if rel > TOTAL_STEPS_REL:
        problems.append(f"{label}: total steps {total_a} vs {total_b} (rel {rel:.2e})")
    else:
        notes.append(f"total steps {total_a} vs {total_b} (rel {rel:.2e})")
    drift_a = faber_summary["max_energy_drift"]
    drift_b = base_record["max_energy_drift"]
    if drift_a is not None and drift_b is not None and abs(drift_a - drift_b) > ENERGY_ABS:
        problems.append(
            f"{label}: max energy drift {drift_a} vs {drift_b} (|d| > {ENERGY_ABS})")
    else:
        notes.append(f"max energy drift {drift_a} vs {drift_b}")
    notes.append(f"energy_nan_count baseline {base_record['energy_nan_count']} (reported, not gated)")

    by_id = {s["id"]: s for s in faber_samples}
    pos_fields = ("x", "y", "z", "vx", "vy", "vz")
    worst = {f: 0.0 for f in pos_fields}
    worst["energy_error"] = 0.0
    flipped = 0
    for sample in base_record["samples"]:
        other = by_id.get(sample["id"])
        if other is None:
            problems.append(f"{label}: sample id {sample['id']} absent from faber transcript")
            continue
        step_diff = abs(sample["steps"] - other["steps"])
        if step_diff > STEP_ABS:
            problems.append(
                f"{label}: sample {sample['id']} steps {other['steps']} vs {sample['steps']}")
        same_time = step_diff == 0
        if same_time and int(sample["wall"]) != int(other["wall"]):
            problems.append(
                f"{label}: sample {sample['id']} wall class {other['wall']} vs {sample['wall']}"
                " at equal steps")
        if not same_time:
            flipped += 1
            notes.append(
                f"sample {sample['id']} step-boundary flip (faber {other['steps']}"
                f" vs baseline {sample['steps']}); position compared at unmatched times, reported")
            continue
        for field in (*pos_fields, "energy_error"):
            delta = abs(sample[field] - other[field])
            worst[field] = max(worst[field], delta)
        for field in pos_fields:
            if worst[field] > POS_ABS:
                problems.append(
                    f"{label}: sample {sample['id']} {field} |d|={abs(sample[field] - other[field]):.3e}"
                    f" > {POS_ABS} at equal steps")
        if worst["energy_error"] > ENERGY_ABS:
            problems.append(
                f"{label}: sample {sample['id']} energy_error |d|={worst['energy_error']:.3e}"
                f" > {ENERGY_ABS}")
    notes.append(
        f"samples {len(base_record['samples'])}: max |d| at equal steps "
        + " ".join(f"{f}={worst[f]:.3e}" for f in (*pos_fields, "energy_error"))
        + f"; step-boundary flips {flipped}")
    for note in notes:
        print(f"  {label}: {note}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("particles", type=int)
    ap.add_argument("first_id", type=int)
    ap.add_argument("--transcript", type=Path, default=FIXTURE,
                    help="Faber stdout transcript (default: the 256-particle fixture)")
    ap.add_argument("--python", type=Path, required=True,
                    help="python with numpy/numba (the pinned venv interpreter)")
    ap.add_argument("--variants", default="vector,numba-single,numba-par")
    args = ap.parse_args()

    faber_summary, faber_samples = parse_transcript(
        args.transcript.read_text(encoding="utf-8"))
    if faber_summary["particles"] != args.particles:
        print(f"transcript holds {faber_summary['particles']} particles;"
              f" comparing against a {args.particles}-particle baseline run", file=sys.stderr)

    problems = []
    for variant in args.variants.split(","):
        if variant == "vector":
            record, cmd = run_baseline("vector", args.particles, args.first_id, args.python)
        elif variant == "numba-single":
            record, cmd = run_baseline("numba", args.particles, args.first_id, args.python,
                                       single=True)
        elif variant == "numba-par":
            record, cmd = run_baseline("numba", args.particles, args.first_id, args.python,
                                       threads=8)
        else:
            raise SystemExit(f"unknown variant: {variant}")
        print(f"variant {variant}: {cmd}")
        compare(variant, faber_summary, faber_samples, record, problems)

    if problems:
        print("AGREEMENT: FAILED")
        for problem in problems:
            print(f"  {problem}")
        return 1
    print("AGREEMENT: PASS (all gates inside the stated tolerance)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
