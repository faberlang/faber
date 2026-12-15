#!/usr/bin/env python3
"""Back-to-back process timings for the tensor-lift oracles and nearby tensors.

Pass two faber executables built with the same profile/features. No builds occur
here. Execution uses the exact corpus input, CPU selection and captured output;
exit status and output must match between executables. A refusal is reported as
such rather than mistaken for a faster successful run. Raw samples are JSON.
"""
import argparse
import json
from pathlib import Path
import os
import re
import statistics
import subprocess
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("--repetitions", type=int, default=21)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--phase-probe", action="store_true",
                        help="executables are faber lib-test phase probes")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent.parent
    test = (root / "crates/faber/tests/tensor_lift_jit_test.rs").read_text()
    cases = ["corpus/behavior/tensor-lift/" + name + "/main.fab"
             for name in re.findall(r'^    "([^"]+)",', test, re.M)]
    cases += ["corpus/behavior/tensor/runner-runs-tensor-arithmetic-" + name
              + "-fixture/main.fab" for name in ("elementwise", "matmul")]
    cases += ["corpus/behavior/tensor/runner-runs-tensor-runtime-abi-success-path/main.fab"]
    rows = []
    for case in cases:
        samples = [[], []]
        outputs = [None, None]
        phases = [{key: [] for key in ("front", "jit", "native")} for _ in range(2)]
        for repetition in range(args.repetitions + 2):
            # Reverse alternate pairs to avoid consistent first-run bias.
            for side in ((0, 1) if repetition % 2 == 0 else (1, 0)):
                binary = (args.before, args.after)[side].resolve()
                start = time.perf_counter_ns()
                env = os.environ.copy()
                if args.phase_probe:
                    env["FABER_TENSOR_TIMING_CASE"] = str(root / case)
                    command = [str(binary), "--ignored", "--exact",
                               "package::clif_device::tensor_timing_test::tensor_corpus_phase_probe",
                               "--nocapture"]
                else:
                    command = [str(binary), "run", "--target", "clif-jit", "--device", "cpu", str(root / case)]
                result = subprocess.run(command, cwd=root, env=env,
                                        stdin=subprocess.DEVNULL, capture_output=True, check=False)
                elapsed = (time.perf_counter_ns() - start) / 1e6
                stderr = result.stderr.decode()
                outputs[side] = (result.returncode, result.stdout.decode(),
                                 re.sub(r"tensor_phase[^\n]*\n?", "", stderr))
                if repetition >= 2:
                    samples[side].append(elapsed)
                    for key, value in re.findall(r"(front|jit|native)_ns=(\d+)", stderr):
                        phases[side][key].append(int(value) / 1e6)
        before, after = (statistics.median(values) for values in samples)
        row = dict(case=case, before_ms=before, after_ms=after,
                   delta_percent=100 * (after / before - 1), samples_ms=samples,
                   outputs=outputs, same_output=outputs[0] == outputs[1], phases_ms=phases,
                   phase_medians_ms=[{key: statistics.median(values) if values else None
                                      for key, values in side.items()} for side in phases])
        rows.append(row)
        args.output.write_text(json.dumps(rows, indent=2) + "\n")
        print(f"{case}: {before:.3f} -> {after:.3f} ms ({row['delta_percent']:+.1f}%), "
              f"same output={row['same_output']}, exits={outputs[0][0]}/{outputs[1][0]}, "
              f"phases={row['phase_medians_ms']}", flush=True)


if __name__ == "__main__":
    main()
