# Four-Way Live, Compact, and BFAB HIR Snapshot Parity Report

Verification report for `#2998` under Epic `#2978` (*Make neutral HIR reusable across targets and incremental builds*), executed after landing the validation, view-qualification, reader-context, tensor-fact, and multi-module reconstruction repairs (`#2987`–`#2996`).

## Environment & Input Revision

- **Input revision:** `a474dad53` (`main`, `faber 1.45.0`, `radix 0.84.0`)
- **Platform:** macOS arm64 (`aarch64-apple-darwin`)
- **Harness:** `tools/resident-spike` (`four-way`, built with `--features four-way --bin four-way`, `FOUR_TIMEOUT_MS=45000`, 8 workers)
- **Commands:**
  ```sh
  bash tools/resident-spike/four-setup
  awk '{print NR-1 "\t" $0}' target/four/list >target/four/jobs
  bash tools/resident-spike/four-mutations target/four/controls
  FOUR_TIMEOUT_MS=45000 bash tools/resident-spike/four-trial target/four/all target/four/jobs 8
  ```
- **Eligible cohort size:** `1,606` single-file console behavior fixtures (`target/four/jobs`, checksum-ordered by `tools/resident-spike/targets/select`, with leaked `kernel`/`comptime` fixtures excluded since `#3404`).
- **Mutation controls (`four-mutations`):** all 14 negative/corruption checks passed (compact/BFAB corruption, digest mismatch, stale source detection under `FOUR_VERIFY_SOURCE=1`, missing snapshot refusal without source fallback).

## Headline Cohort Parity (`1,606` Fixtures × `4` Targets = `6,424` Branches/Mode)

| Mode | Cases | Local Frontend Analyses | Library Analyses | Missing Snapshots | Branches Launched | All-4 Pass | ISA Pass | CLIF Pass | C Pass | Go Pass | Wall Time | Peak RSS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `save` | 1,606 | 1,606 | 0 | **0** | 0 | — | — | — | — | — | 9.98 s | 107.7 MiB |
| `memory` (live) | 1,606 | 1,606 | 0 | — | 6,424 | 556 | 1,287 | 1,591 | 804 | 941 | 72.43 s | 161.2 MiB |
| `compact` (replay) | 1,606 | **0** | **0** | 0 | 6,424 | 556 | 1,287 | 1,591 | 804 | 941 | 68.51 s | 148.7 MiB |
| `bfab` (replay) | 1,606 | **0** | **0** | 0 | 6,424 | 556 | 1,287 | 1,591 | 804 | 941 | 67.68 s | 147.2 MiB |

`compare-snapshots` aggregate summary:

```text
cases=1606 four_pass=[556, 556, 556] built=[855, 1212] codec_deltas=1 any_verdict_deltas=1 source_deltas=0 stdout_deltas=1 missing_writes=0
```

- **Zero missing snapshots:** `1,606 / 1,606` fixtures published both compact canonical HIR and BFAB v1 snapshots with zero validation failures (all five prior `InvalidPresentation` / `MalformedSnapshot` validation failures from `#2987`–`#2991` are resolved).
- **Zero silently dropped rows:** every mode wrote exactly `1,606` ordered rows matching `target/four/jobs` (`6,424` launched branches per mode).
- **Zero source deltas:** `source_deltas = 0` across all `855` emitted C files and `1,212` emitted Go files — emitted target sources are byte-identical across `memory`, `compact`, and `bfab`.
- **Zero replay frontend analyses:** both `compact` and `bfab` recorded `0` local module analyses and `0` library analyses across all `1,606` cases (versus `1,606` cold local analyses in `save` and `memory`).

## Full Per-Target Verdict Breakdown

Every cell below is identical across `memory` and `bfab`, and identical in `compact` except for the single ASLR-dependent C runtime UB row documented in the next section (`exit70` 20→19, `wrong` 20→21):

| Target | `memory` | `compact` | `bfab` |
| --- | --- | --- | --- |
| **ISA** | `pass=1287`, `lir=308`, `exit70=8`, `wrong=2`, `run-signal5=1` | `pass=1287`, `lir=308`, `exit70=8`, `wrong=2`, `run-signal5=1` | `pass=1287`, `lir=308`, `exit70=8`, `wrong=2`, `run-signal5=1` |
| **CLIF** | `pass=1591`, `jit=15` | `pass=1591`, `jit=15` | `pass=1591`, `jit=15` |
| **C** | `pass=804`, `emit=676`, `hir=66`, `exit70=20`, `wrong=20`, `build=9`, `qualify=9`, `exit65=2` | `pass=804`, `emit=676`, `hir=66`, `wrong=21`, `exit70=19`, `build=9`, `qualify=9`, `exit65=2` | `pass=804`, `emit=676`, `hir=66`, `exit70=20`, `wrong=20`, `build=9`, `qualify=9`, `exit65=2` |
| **Go** | `pass=941`, `emit=319`, `build=217`, `hir=66`, `wrong=31`, `exit65=12`, `exit2=9`, `qualify=9`, `exit70=2` | `pass=941`, `emit=319`, `build=217`, `hir=66`, `wrong=31`, `exit65=12`, `exit2=9`, `qualify=9`, `exit70=2` | `pass=941`, `emit=319`, `build=217`, `hir=66`, `wrong=31`, `exit65=12`, `exit2=9`, `qualify=9`, `exit70=2` |

## Remaining Delta Analysis (`1 / 6,424` Branches)

Only **one** row in `matrix.tsv` differed between `memory`, `compact`, and `bfab`:

| ID | Fixture | Stage | `memory` | `compact` | `bfab` | Source Diff |
| ---: | --- | --- | --- | --- | --- | --- |
| 1431 | `corpus/behavior/template-holes/a-repeated-numbered-hole-reads-one-argument/main.fab` | C runtime execution | `pass/pass/exit70/pass` | `pass/pass/wrong/pass` | `pass/pass/exit70/pass` | **None** (`1,421` B byte-identical `c.src.c`) |

**Root cause (not an HIR or codec bug):** `c.src.c` is byte-identical (`cmp` exit 0, `1,421` bytes) across `memory`, `compact`, and `bfab`. In `emitters-rs/c/src/text.rs`, single-character string literals (`"a"`, `"b"`) typed `Ty::Char` are emitted as `const char *` and passed directly to `faber_char_text(faber_a, (uint32_t)(faber_t4))` — casting the ASLR-randomized pointer address to `uint32_t`:

- When the low 32 bits of the literal pointer exceed `0x10FFFF` (`memory` and `bfab`), `faber_char_text` prints `error: invalid Unicode scalar` and exits `70` (`c.out = "her, her, her, and me\n"`).
- When the low 32 bits happen to land within `0..=0x10FFFF` (`compact`), it encodes that random code point (`c.out = "her, her, her, and me\n\U00081110 before \U000810f8\n"`) and exits `0` (`wrong`).

This is a pre-existing C template-hole emission defect (separate from `#3016`, which fixed the sibling conversion path), with **zero** divergence at the HIR, codec, or target-emission boundary.

## Repaired `#2987`–`#2995` & `#2980` Spot-Check Rows

All previously blocked validation, reconstruction, qualification, and cross-target bug fixtures published cleanly and matched identically across `memory`, `compact`, and `bfab`:

| ID | Fixture | Issue(s) | `memory` = `compact` = `bfab` |
| ---: | --- | --- | --- |
| 209 | `corpus/behavior/async-await/carrier-annotations-runtime/main.fab` | `#2987` | `lir/jit/emit/build` |
| 795 | `corpus/behavior/ad-saved-intermediates/main.fab` | `#2988` | `lir/pass/emit/emit` |
| 938 | `corpus/behavior/partial-hole-run/a-tuple-with-a-partial-element-hole-indexes-its-string/main.fab` | `#2989` | `pass/pass/emit/pass` |
| 1123 | `corpus/behavior/map-fields/recursive-sgd/main.fab` | `#2990` | `lir/pass/emit/build` |
| 1307 | `corpus/behavior/never/two-channel-calls/main.fab` | `#2991` | `pass/pass/emit/build` |
| 70 | `corpus/behavior/scaled-contraction/literal-groups-execute/main.fab` | `#2993` | `lir/pass/emit/emit` |
| 4 | `corpus/behavior/byte-slice-view/byte-view-endian-tensor-roundtrip/main.fab` | `#2994` | `lir/pass/qualify/qualify` |
| 704 | `corpus/behavior/ordina-key/sort-method-direction-policy-forward/main.fab` | `#2995` | `pass/pass/emit/emit` |
| 1250 | `corpus/behavior/generic-params/policy-generic-head-via-en/main.fab` | `#2995` | `pass/pass/emit/emit` |
| 517 | `corpus/behavior/empty-dense/empty-vector-and-matrix-run-as-their-typed-zeros/main.fab` | `#2981` | `lir/pass/pass/pass` |
| 1567 | `corpus/behavior/text-get/text-get-is-an-optional-character/main.fab` | `#2982` | `pass/pass/pass/build` |
| 1239 | `corpus/behavior/conversio-runtime/textus-numerus-width-overflow-is-a-catchable-conversio-error/main.fab` | `#2985` | `pass/pass/pass/exit2` |
| 164 | `corpus/behavior/lista-tensor-conversio/columna-return-only-size-caller-mismatch/main.fab` | `#3010` | `pass/pass/pass/pass` |
| 701 | `corpus/behavior/byte-list-ref/list-borrow-tensor-decode/main.fab` | `#3010` | `pass/pass/pass/pass` |
| 214 | `corpus/behavior/tensor-fill-posture/statement-form-mutates-the-receiver/main.fab` | `#3011` | `pass/pass/pass/pass` |
| 1035 | `corpus/behavior/tensor-fill-posture/scalar-fill-rank-one-keeps-bound-result-fresh/main.fab` | `#3011` | `pass/pass/pass/pass` |
| 1152 | `corpus/behavior/async-await/stored-failable-async-ok-err/main.fab` | `#3012` | `pass/pass/emit/build` |
| 95 | `corpus/behavior/optional/list-multiarg-call-result-alias/main.fab` | `#3013` | `pass/pass/pass/pass` |
| 116 | `corpus/behavior/float-bit-patterns/a-non-canonical-f32-pattern-survives-the-byte-round-trip/main.fab` | `#3015` | `pass/pass/pass/pass` |
| 9 | `corpus/behavior/c-hazards/recovery-effects-sequence-with-sibling-argument/main.fab` | `#3016`, `#3017` | `pass/pass/pass/pass` |

## Independent Check: Two Generic-Axis CPU Cases & Five Associated-Size Cases

Because `tools/resident-spike/targets/select` filters `kernel` fixtures out of the `1,606`-case host list, the two generic-axis CPU cases were run independently through `four-trial`:

| ID | Fixture | `memory` | `compact` | `bfab` | Source Diff | Stdout Diff |
| ---: | --- | --- | --- | --- | --- | --- |
| 0 | `corpus/behavior/device-programs/exact-axis-sum/main.fab` | `lir/pass/emit/wrong` | `lir/pass/emit/wrong` | `lir/pass/emit/wrong` | None | None |
| 1 | `corpus/behavior/device-programs/generic-axis-extrema/main.fab` | `lir/pass/emit/pass` | `lir/pass/emit/pass` | `lir/pass/emit/pass` | None | None |

`compare-snapshots` summary: `cases=2 four_pass=[0, 0, 0] built=[0, 2] codec_deltas=0 any_verdict_deltas=0 source_deltas=0 stdout_deltas=0 missing_writes=0` (`save`: `2` local modules; `compact`/`bfab`: `0` local modules, `0` library modules).

The five associated-size projection cases (`projection-infer-explicit-size`, `projection-infer-unique`, `projection-infer-tensor-alias`, `assoc-size-projection-run-static`, `assoc-size-projection-run-runtime`) were also checked across all five modes (`memory`, `carried`, `artifact`, `compact`, `bfab`) under `FOUR_TRACE=1`:

- All five modes produced identical verdicts (`lir/pass/emit/build` for the three `generic-call` fixtures; `lir/pass/emit/emit` for the two `contract-bound` fixtures).
- `memory`, `carried`, and `artifact` each performed `5` local module analyses (`1` per fixture); `compact` and `bfab` performed `0`.

## Codec Size & Replay Telemetry (`1,606` Published Snapshots)

- **Snapshot payload sizes (`write.tsv`):**
  - `compact`: `402,256,495` bytes (`383.6 MiB`)
  - `bfab`: `134,367,765` bytes (`128.1 MiB`, `2.99×` smaller)
  - Shared postcard context: `543,599` bytes (`530.9 KiB`, zero out-of-band contraction/permutation or view-requirement proof maps after `#2993` and `#2994`)
- **Replay read timings (`read.tsv`, debug `four-way` binary, 8 workers):**
  - `compact`: summed `46.11 s`, median total `25.04 ms` (median decode `18.21 ms`, median reconstruct `3.16 ms`)
  - `bfab`: summed `27.02 s`, median total `14.79 ms` (median decode `9.00 ms`, median reconstruct `3.24 ms` — `2.02×` faster median decode)
