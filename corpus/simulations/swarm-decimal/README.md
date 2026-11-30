# Swarm decimal

This is a deterministic, invented ecosystem simulation: 800 prey, 150 predators,
and 50 regrowing food patches interact for 500 ticks. Each tick builds a spatial
index, makes independent per-entity decisions, resolves predator/food conflicts
in stable id order, integrates movement and energy, and performs births, deaths,
and order-preserving compaction. `d64` decimal arithmetic makes every stored
value and every state hash reproducible. The interesting device work is the
divergent neighbor search and decision step, not a regular matrix operation.

`src/` is the host Faber port. `device/` is its kernel variant: the same
simulation phases and outputs, with the prey and predator decisions expressed
as lane kernels. The Python reference, tests, and compact golden outputs are in
`reference/`; focused compiler reproductions are in `repros/`. The small route
smoke is a separate package under `smoke/`, so it checks the device toolchain
without running the full 500-tick simulation.

## Same device source on each route

Every route below runs the same `device/` package and the same 500-tick
simulation. Run the small route smoke first for a fast output check:

```sh
faber check corpus/simulations/swarm-decimal
faber check corpus/simulations/swarm-decimal/device
faber run --device cpu --threads 2 corpus/simulations/swarm-decimal/smoke
```

| Route | Command |
| --- | --- |
| CPU (8 workers) | `faber run --device cpu --threads 8 corpus/simulations/swarm-decimal/device` |
| Metal | `faber run --device metal corpus/simulations/swarm-decimal/device` |
| CUDA (`sm_80+`) | `faber run --device cuda corpus/simulations/swarm-decimal/device` |

`compare.py` can compare each of those routes against the five checked-in
output sections, byte for byte:

```sh
python3 corpus/simulations/swarm-decimal/compare.py \
  --faber /path/to/faber --targets device-reference,device-cpu-8,device-metal
```

**Device routes:** In this checkout, `cargo build -p faber` includes the CPU,
Metal (macOS), and CUDA (`sm_80+`, PTX `d64` decimals) device runtimes; the
public export omits the device runtimes and requires a released `faber` binary.
The checked-in output sections are recorded data (build with `--features
interpreter` if running `--device interpreter`). Both `smoke/` and the full
500-tick `device/` package run end-to-end on `--device cuda`. No partitioned
result is claimed.

## Timing record

Rust-target receipts record release wall times: `--release` passes `--release` to
`faber build -t rust` and reads the binary from the package's `target/release/`
directory (`python3 compare.py --faber /path/to/faber --targets rust --release`),
so the recorded run is never the debug build.

The historical runner baseline was 495 s for 500 ticks (see
`corpus/acceptance/swarm-decimal/GAPS.md`, measured 2026-10-28). A follow-up on
2026-11-24 on `studio-02` (Apple arm64, macOS 27.2.1) used `faber 1.19.1` and
`compare.py --targets runner`: 73.9 s run time for all 500 ticks. The command
reported byte-for-byte matches for hashes, summary, and snapshots 0, 100, and
500. The executable was the installed `faber` selected by `command -v faber`,
not a binary built from this checkout; the receipt is an observed runner run,
not a source-build verification.

| Route | Timing | Date / hardware | Receipt |
| --- | --- | --- | --- |
| Runner (500 ticks) | 495 s before; 73.9 s after | 2026-11-24, studio-02, Apple arm64, macOS 27.2.1 | `compare.py --faber "$(command -v faber)" --targets runner`; `faber 1.19.1`; all five output sections matched |
| Reference | 16.4 s (16.3, 16.6 over 2 runs) | 2026-11-30, Apple M5 Max, macOS 27.2.1 | `python3 reference/swarm.py`, 500 ticks; its 501 hash lines match `reference/golden/hashes.txt` byte for byte |
| CPU device | not reported | — | no retained timing receipt |
| Metal | not reported | — | no retained timing receipt |
| Rust (release) | 9.6 s (9.5, 9.6, 9.9 over 3 runs) | 2026-11-30, Apple M5 Max, macOS 27.2.1; one-minute load not recorded | the release binary `cargo test --locked -p radix-hir-rust swarm_decimal` emits and builds (`compile_emitted_rust_binary_release`, cargo `--release` profile), timed with `/usr/bin/time -p`; all five output sections match the goldens byte for byte. A `faber`-built receipt still uses `compare.py --faber <release faber built with --features hir-rust> --targets rust --release` |

On that host the Rust release run is about 1.7x the Python reference (9.6 s against 16.4 s); the
row is an observation, not a build gate.

The before receipt is in `corpus/acceptance/swarm-decimal/GAPS.md`: a release build of the emitted
Rust ran the 500 ticks in 10.3 s against 17.8 s for the Python reference. The GAPS.md campaign
was measured on 2026-10-28 on the Apple arm64 studio, with a load average of 18 to 30, so its
wall times are upper bounds. The emitting commit is not separately recorded for this receipt. The
9.6 s row above is the after value; its one-minute load was not recorded, so unlike the before leg
it is not qualified as a loaded upper bound. Both rows are observations, not build gates.

The STT E1 mel probe (`exempla/stt-mel-probe`) lives in the external gradus repo
(`peer/stt-e1-mel`), not in this tree, so its Rust-target timing cannot be taken from here.

## Reference tests and output

```sh
python3 -m unittest discover -s corpus/simulations/swarm-decimal/reference
python3 corpus/simulations/swarm-decimal/compare.py \
  --faber /path/to/faber --targets device-reference
```

The output includes the state hash at every tick, summary rows, and snapshots at
ticks 0, 100, and 500. The hash covers every entity's id, state, position,
velocity, and energy. The comparison driver verifies every section without a
tolerance; it also accepts CPU and Metal device labels as shown above. Long-run
benchmark harnesses and measurement notes remain under `corpus/acceptance/`.
