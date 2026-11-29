# H.264 encoder example

This package is an experimental, **CPU-only** H.264/AVC baseline encoder. It
uses Faber's native Rust target to parallelize independent macroblock jobs; it
does not contain device kernels and does not claim GPU acceleration. In this
repository the source build carries the rust target (`cargo build -p faber`;
use the built `target/debug/faber`, not an installed release — an older
installed release may fail to emit this tree's source). The released-binary
requirement applies only to the public export, whose emitter/runtime is not
part of it. No `--device metal` or `--device cuda` route is involved.

The same encoding process also exists as a **serial host path**
(`src/serial.fab`): the per-macroblock slice encoders run in macroblock order
on the calling thread, through the conversation-free stages (`src/intra.fab`,
`src/inter.fab`). Macroblock slices are independent, so the serial path's
bitstream and reconstruction are byte-identical to the native conversation
path at every worker count; the corpus suite exercises the serial path on the
runner.

## Build and run

From the repository root, build the compiler with the Rust emitter feature and use it:

```sh
cargo build -p faber --features hir-rust
target/debug/faber build --target rust --release corpus/simulations/h264-encoder

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
corpus/simulations/h264-encoder/target/release/h264-encoder \
  corpus/simulations/h264-encoder/fixtures/translation-16x16-2.yuv \
  "$work/translation.264" "$work/reconstruction.yuv" \
  16 16 2 28 4
cmp "$work/translation.264" \
  corpus/simulations/h264-encoder/expected/translation-16x16-2.264
cmp "$work/reconstruction.yuv" \
  corpus/simulations/h264-encoder/expected/translation-16x16-2-reconstruction.yuv
```

The checked-in fixture is a deterministic synthetic 16×16 YUV420 clip with two
frames (one I picture and one P picture). The `.264` and reconstruction files
are the expected outputs for QP 28 and four workers. The encoder writes an
encode-only timer to stdout; elapsed time and encode time are distinct.

## Suite smoke

The `smoke/` package is the suite case (`sim/h264-encoder`): a self-contained
seconds-scale encode of the same clip. It generates the checked fixture's
bytes in code — `src/clipgen.fab` is the Faber port of the acceptance fixture
producer's `translation` kind (seed 20261030) — encodes them through the
serial host path, and prints the full Annex-B stream (byte-identical to the
checked `expected/translation-16x16-2.264`), the reconstruction length and
byte sum, and the moving-block count. The oracle in `smoke/src/main.fab`
derives from those checked artifacts, whose decoded pixels FFmpeg matched to
the checked reconstruction (see PROVENANCE.md). Run from the repository root:

```sh
target/debug/faber run corpus/simulations/h264-encoder/smoke
target/debug/faber corpus corpus/simulations --target clif-jit --case h264-encoder/smoke
```

Plain `faber run` runs the serial path on the Cranelift JIT (`clif-jit`); it is
not the native Rust build and its timing is not the encoder's compiled speed. The
`--target rust` build above requires `--features hir-rust` in this repository;
the public export omits that backend and genuinely needs a released binary.
This workload is native CPU work, not a device workload. Its
`workers` argument controls concurrent native conversation jobs; the resulting
bitstream and reconstructed pixels are deterministic across supported worker
counts. The format is a deliberately limited experiment, not an x264
replacement: it implements constrained-baseline syntax, one macroblock per
slice, chroma DC-plus-AC residual coding, integer-pixel P16x16 search, and no
CABAC, B pictures, rate control or fractional motion.

## Reference implementations and benchmark

`reference/` holds the Python-family baseline of the same encode process and
the measurement harness:

- `reference/clipgen.py` — the Python twin of `src/clipgen.fab`; generates the
  checked fixture bytes (SHA-256 matches PROVENANCE).
- `reference/h264_reference.py` — pure-Python port of the encode process.
- `reference/h264_numba.py` — Numba `njit` port on numpy arrays,
  single-threaded by construction (no `parallel`, no `prange`).
- `reference/faber-bench/` — runner-route bench package for the serial path.
- `reference/bench_h264.py` — agreement and timing harness.

The agreement contract is **exact bytes**: at both the corpus fixture
(16×16×2) and the 256×128×12 measurement clip (QP 28), the pure-Python, Numba
and Faber routes produce identical streams and reconstructions; at the
fixture they equal the checked `expected/` artifacts (whose SHA-256 values
are recorded above). Timing numbers are report material only and are never
committed. The Faber runner route is the interpreter executing the serial
path — never quote it as compiled Faber speed; the compiled route is the
`--target rust` build of the package's own conversation path (recipe above),
and the acceptance CPU measurements below are its historical receipt.

## CPU measurements

The table uses the same native encoder source and a generated 256×128,
12-frame translation clip at QP 28. These are local measurements, not a
production-comparison claim. Process FPS includes process startup and file I/O;
encode FPS uses only the encoder's reported encode interval.

| Workers | Process FPS | Encode FPS | Route |
| ---: | ---: | ---: | --- |
| 1 | 18.53 | 19.08 | native CPU |
| 4 | 22.44 | 23.24 | native CPU |
| 18 | 24.90 | 25.87 | native CPU |

The retained source-side receipt is
`corpus/acceptance/h264-encoder/results/2026-10-30-cpu-scaling.json`; methodology and
scope are in `corpus/acceptance/h264-encoder/RESULTS.md`. The small published fixture
was checked with FFmpeg's H.264 decoder: stream dimensions, frame count, I/P
slices and the fixed progressive 30-fps SPS contract passed, and decoded pixels
matched the expected reconstruction exactly. Its hash-bound checker receipt is
`corpus/acceptance/h264-encoder/results/public-fixture-2026-10-30.json` in the full
repository. Acceptance harnesses, large benchmark data and receipts remain in
`corpus/acceptance/` and are not exported with this package.

See [`PROVENANCE.md`](PROVENANCE.md) for the source and fixture review.
