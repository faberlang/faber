# Native Frontend Roundtrip Census (`corpus/reference`, Rust Reference Frontend)

This report publishes the **`eligible_green`**, two-replay, content-addressed
Rust reference baseline of single-file `corpus/reference` (`faberlang/faber#4988`,
Phase A of epic `#23`), superseding the prior remediated diagnostic census
(`#5136`, `61f88b797ad366e7e15a5f428f0693c190bbde99`) and the initial A6 census
(`#5078`, `d6c4a5039571092ba0fb129d2c7daa6fabab0798`).

It runs on the verified harness, reference frontend, and corpus expectations at
`b1b97ed8c5d1377fdfcd2a953d422cb807ca735f`, incorporating:

- **Harness & verification remediation (Part 1):**
  - `#5090` — Authoritative diagnostic phase mapping (`catalog_syntax` /
    `catalog_semantic` + verified emit sites), fail-closed unmapped phase
    handling (`TokenMatchStatus::UnmappedPhase`), and volatile diagnostic
    argument stripping (`binding_start`/`binding_end`, `E1792` `reason`).
  - `#5092` — Suite-root containment for `cases_dir`, truthful
    `generator_invoked` / `generator_substituted` instrumentation under
    sentinel probes, fail-closed `BatchReconstructError::MissingEmittedBody`,
    documented full-section canonical formatter contract, and same-input CLI
    parity tests.
  - `#5096` — Full snapshot completeness and reconciliation enforcement,
    per-row `judge_case_outcome` re-derivation during `verify`, exact-buffer
    input SHA-256 enforcement across sequential and sharded workers, and
    pinned `formatter_mode = "in_process"` provenance.
- **Reference compiler, formatter, and phase-table remediation (Part 2):**
  - `#5114` — Skip redundant `RangedFloat` store wrapping on `ConversionAssign`
    in `radix-semantic-typecheck` (`4` cases) and recognize fresh
    list-to-tensor `ConversionAssign` local initializers in
    `radix-semantic-kernel` (`5` cases).
  - `#5117` — Merge checked sibling `FileExportKind::Space` exports in
    `radix-format/src/test_section.rs` (`1` case), renumber
    `RuntimeExtentId` expression `HirId`s in `radix-format/src/meaning.rs`
    (`5` cases), and align `Closure` `Option(Func)` vs `Func` types in
    `meaning.rs` (`2` cases).
  - `#5118` — Peel `ShapedConversion` and `Widen` wrappers for axis `mean`
    sugar (`1` case), preserve empty `{}` on canonical `@ cli` entries
    (`1` case), and guard non-preserve `↤` collapse against inferred
    constructors (`2` cases), `HirConversionRoute::Enum` (`1` case), and
    AIR-lane bodies (`1` case).
  - `#5129` — Correct three swapped lex/parse phase table entries surfaced by
    the fail-closed phase judge (`E0085` → `lex`; `E0396`, `E0404` → `parse`).
- **Per-target authored-form route adjudication (Part 3):**
  - `#5192` — Add symmetric per-target acceptance (`accepts = true`) to
    `[case.targets.<target>]` / `[targets.<target>]` in `faber-corpus` and
    `scripta/check-case-manifests` (failing closed on `accepts + diagnostics`
    conflicts and never leaking across targets), and tag the `38` compiling-target
    / post-authored-form reject fixtures with `[case.targets.faber] accepts = true`
    so `faber` verifies full HIR emission, re-analysis, and byte-for-byte
    canonical formatting on all `38` while every compiling backend retains its
    exact rejection oracle.

Companion machine-readable digest:
[`native-roundtrip-summary.json`](native-roundtrip-summary.json) (all bulky
`manifest.jsonl`, `results.jsonl`, and `blobs/` stay untracked under
`target/native-roundtrip/`).

---

## Status & Phase B Eligibility Verdict

- **Verdict:** **`eligible_green`** (`0` blockers, `0` discrepancies)
- **Byte-for-byte replay stability:** **PASS** (two independent full replays
  produced identical `manifest.jsonl`, `results.jsonl`, `snapshot.json`, and
  all `3,545` content-addressed blobs; zero absolute path leaks; both passed
  online `verify`).
- **Compiler/formatter/judge discrepancies:** **`0` `infrastructure_failure`**,
  **`0` `unexpected_reject`**, **`0` `unexpected_accept`**.
- **Phase B gate (`#4989`):** **ELIGIBLE.** All `2,344` discovered
  `corpus/reference` cases have verified, auditable outcomes (`1,460`
  `emitted` + `884` `expected_reject`). None of the `38` target-bound /
  post-authored-form cases were skipped or removed — all `38` remain in the
  denominator as full `emitted` canonical roundtrip comparison cases.

---

## Pinned Provenance

| Field | Value |
| --- | --- |
| `git_revision` | `b1b97ed8c5d1377fdfcd2a953d422cb807ca735f` |
| `git_dirty` | `false` |
| `suite` | `corpus/reference` |
| `suite_revision` | `83cf3bf98f0007877a9ad698d3282a9776d0bb65` |
| `bootstrap.toml` SHA-256 | `5b9b1e1e257826296681f88dec457e6d83c469a65efa5a467b879be4020088e8` |
| `bootstrap_pin_version` | `1.42.0` |
| `toolchain` | `rustc 1.99.1 (58cf8f9c3 2026-10-13) (Homebrew)` |
| `platform` | `macos` / `aarch64` |
| `cargo_features` | `device`, `device-runtime`, `hir-faber`, `hir-fhir`, `kir`, `mir-clif`, `mir-metal`, `prebuilt-clif-runtime`, `run`, `test-device` |
| `options` | `route = "faber"`, `canonical_style = "canonical"`, `width = null`, `translate = false`, `formatter_mode = "in_process"` |
| `library_home` | `native` |
| `runner_binary_sha256` | `117baaeacfe13e55a8b5b929371c330a2e9c1c26571179d8cb3e02cd7d0d11f0` |
| `formatter_binary_sha256` | `117baaeacfe13e55a8b5b929371c330a2e9c1c26571179d8cb3e02cd7d0d11f0` |
| `locale_content_sha256` | `abed1bc0cc6c1cd0d93f27b4a76eb6ed803e6a0f73ca48c3d17ad1a61bb98e14` |
| `library_content_sha256` | `f76ba0455dfa91ad629a2d08682b4bbc81a6008935e5348843b868ab43b63c32` |
| `manifest_sha256` | `173bab697abb66690a1893534214b6d63d117ec4d5931182a8fd9e9ba524c374` |
| `results_sha256` | `89355e7e43f89fedf62504c6200b7ce8831f1abcb9fb141776f55377c9ee5801` |
| `canonical_corpus_sha256` | `27dcfc82bd1833320567b5aad36d7cd0283d6d3d8a6254b88022becc243dfe32` |
| `unique_blob_count` | `3,545` |

---

## Inventory Reconciliation

| Metric | Count |
| --- | ---: |
| Filesystem `.fab` files | `2,344` |
| Discovered corpus cases | `2,344` |
| Inventoried rows (`manifest.jsonl`) | `2,344` |
| Reconciliation discrepancies | `0` |
| Locale `en` | `2,089` |
| Locale `la` | `255` |
| Cases with `+++ faber test` section | `8` |
| Test-only cases (no program body) | `4` |

---

## Census Counts

### By Outcome

| Outcome | Count | Share |
| --- | ---: | ---: |
| `emitted` | `1,460` | `62.29%` |
| `expected_reject` | `884` | `37.71%` |
| `unexpected_accept` | `0` | `0.00%` |
| `infrastructure_failure` | `0` | `0.00%` |
| `unexpected_reject` | `0` | `0.00%` |
| **Total** | **`2,344`** | **`100.00%`** |

### By Locale × Outcome

| Locale | `emitted` | `expected_reject` | `infrastructure_failure` | `unexpected_accept` | `unexpected_reject` | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `en` | `1,349` | `740` | `0` | `0` | `0` | `2,089` |
| `la` | `111` | `144` | `0` | `0` | `0` | `255` |
| **Total** | **`1,460`** | **`884`** | **`0`** | **`0`** | **`0`** | **`2,344`** |

### By Reference Stage

| Stage | Count | Notes |
| --- | ---: | --- |
| `complete` | `1,456` | All `1,456` program-bearing cases emitted, re-analyzed, and canonicalized cleanly |
| `source_analysis` | `883` | All `883` judged `expected_reject` (`0` unexpected_reject) |
| `test_only` | `4` | All `4` test-only cases emitted and canonicalized cleanly |
| `prepare` | `1` | `reject/importa/import-unknown-norma-module-reject.fab` (`expected_reject`) |

*(Exact accounting: `1,456` + `883` + `4` + `1` = `2,344`. In `emitted`:
`1,456` program-bearing + `4` `test_only` = `1,460`. In `expected_reject`:
`883` `source_analysis` + `1` `prepare` = `884`.)*

### Negative-Corpus Judge Audit (`884` `expected_reject` Cases)

| Metric | A6 (`#5078`, `N = 867`) | Remediated (`#5136`, `N = 884`) | Eligible Green (`#5192`, `N = 884`) |
| --- | ---: | ---: | ---: |
| Required tokens with no inferred phase | `572` | `0` | `0` |
| Required tokens with `unmapped_phase` | — | `0` | `0` |
| Equality keys carrying volatile `binding_start`/`binding_end` offsets | `16` | `0` | `0` |
| Equality keys carrying volatile `E1792` prose `reason` | `3` | `0` | `0` |
| Cases emitting additional source error codes beyond declared tokens | `181` | `192` | `182` |

*(Additional error codes beyond declared tokens are recorded explicitly in
`source_errors` and preserved for Phase B native parity comparison.)*

---

## Replay Stability & Timing

Both replays ran sequentially on a clean tree (`git_dirty: false`) using the
same debug binary (`--jobs 16` deterministic stride sharding across isolated
child processes so process-global library-home state cannot race).

| Check | Result |
| --- | --- |
| Run 1 elapsed (`target/native-roundtrip/census-v3-run-1`) | `58,869 ms` (`58.9 s`) |
| Run 2 elapsed (`target/native-roundtrip/census-v3-run-2`) | `55,616 ms` (`55.6 s`) |
| `verify --baseline census-v3-run-1` (online) | OK (`2,344` cases, `3,545` blobs, `eligibility=eligible_green`) |
| `verify --baseline census-v3-run-2` (online) | OK (`2,344` cases, `3,545` blobs, `eligibility=eligible_green`) |
| `compare --a census-v3-run-1 --b census-v3-run-2` | OK (all metadata + `3,545` blobs byte-identical) |
| `cmp -s manifest.jsonl` | IDENTICAL |
| `cmp -s results.jsonl` | IDENTICAL |
| `cmp -s snapshot.json` | IDENTICAL |
| Absolute path leak scan | `0` hits across `manifest.jsonl`, `results.jsonl`, `snapshot.json` |

---

## Exact Reproduction Instructions

```bash
# 1. Check out the exact immutable commit used for this baseline.
git checkout b1b97ed8c5d1377fdfcd2a953d422cb807ca735f
git status --short  # must be empty (git_dirty: false)

# 2. Ensure Stage-0 generated artifacts are present and build the harness.
./scripta/regen-fab-crates
cargo build --locked -p faber-corpus --example native_roundtrip

BIN=target/debug/examples/native_roundtrip

# 3. Capture two fresh full-suite replays into distinct directories.
$BIN baseline --suite corpus/reference --out target/native-roundtrip/census-v3-run-1 --jobs 16
$BIN baseline --suite corpus/reference --out target/native-roundtrip/census-v3-run-2 --jobs 16

# 4. Verify integrity and live environment provenance on both snapshots.
$BIN verify --baseline target/native-roundtrip/census-v3-run-1
$BIN verify --baseline target/native-roundtrip/census-v3-run-2

# 5. Assert byte-for-byte identity across metadata and all content-addressed blobs.
$BIN compare --a target/native-roundtrip/census-v3-run-1 --b target/native-roundtrip/census-v3-run-2
cmp -s target/native-roundtrip/census-v3-run-1/manifest.jsonl target/native-roundtrip/census-v3-run-2/manifest.jsonl
cmp -s target/native-roundtrip/census-v3-run-1/results.jsonl  target/native-roundtrip/census-v3-run-2/results.jsonl
cmp -s target/native-roundtrip/census-v3-run-1/snapshot.json  target/native-roundtrip/census-v3-run-2/snapshot.json
```

---

## Case-Level Reconciliation (`A6` → `#5136` → `Eligible Green`)

### Aggregate Accounting (`2,338` → `2,342` → `2,344`, zero residual)

| Outcome | A6 (`#5078`, `d6c4a5039`) | Remediated (`#5136`, `61f88b797`) | Eligible Green (`#5192`, `b1b97ed8c`) | Delta vs `#5136` | Exact Accounting |
| --- | ---: | ---: | ---: | ---: | --- |
| `emitted` | `1,392` | `1,420` | `1,460` | `+40` | `+38` target/post-authored-form cases adjudicated via `[case.targets.faber] accepts = true` (`#5192`) + `+2` new `main` fixtures (`space-opt-3-4`, `space-opt-5-5`) |
| `expected_reject` | `867` | `884` | `884` | `0` | Unchanged (`go-import-conversion-required.fab` retains `E0897` `expected_reject`) |
| `infrastructure_failure` | `22` | `0` | `0` | `0` | All `22` resolved in Part 2 (`#5114`, `#5117`, `#5118`) |
| `unexpected_reject` | `19` | `0` | `0` | `0` | `1` `E0578` (`#5117`) + `18` phase mismatches (`#5090`) + `4` lex/parse table fixes (`#5129`) |
| `unexpected_accept` | `38` | `38` | `0` | `-38` | All `38` explicitly marked `[case.targets.faber] accepts = true` (`#5192`) and promoted to full `emitted` canonical roundtrip coverage |
| **Total** | **`2,338`** | **`2,342`** | **`2,344`** | **`+2`** | `2` new corpus cases added on `main` (`#5165`, `#5182`) |

### Corpus Additions Since `#5136` (`61f88b797` → `b1b97ed8c`, `2` Cases)

| `case_id` | Locale | Outcome | Source PR |
| --- | --- | --- | --- |
| `concept/space-opt-3-4/space-opt-3-4.fab` | `en` | `emitted` | `#5165` |
| `concept/space-opt-5-5/space-opt-5-5.fab` | `en` | `emitted` | `#5182` |

---

## Audited `[case.targets.faber] accepts = true` Inventory (`38` Emitted Cases)

All `38` cases below retain their shared compiling-target `diagnostics` for
concrete compiling backends (`clif-jit`, `rust`, `go`, `ts`, `python`, `swift`,
`c`, `roundtrip`) and declare `[case.targets.faber] accepts = true` (`#5192`)
so the authored-form `faber` frontend route verifies full HIR emission,
re-analysis, and byte-for-byte canonical formatting rather than demanding
downstream or target-specific refusals.

### 1. Post-HIR `comptime` Store-Policy Checks (`E1069`) — `21` cases

Shared compiling-target expectation `E1069` (`StoreConstantOutOfRange`), skipped
under `keep_authored_constants = true` because authored `comptime { ... }`
bodies are preserved verbatim:

- `[en]` `reject/const-store-policy/post-eval-assignment.fab`
- `[en]` `reject/const-store-policy/post-eval-binary.fab`
- `[en]` `reject/const-store-policy/post-eval-element.fab`
- `[en]` `reject/const-store-policy/post-eval-field-saturating-fact.fab`
- `[en]` `reject/const-store-policy/post-eval-field-store.fab`
- `[en]` `reject/const-store-policy/post-eval-field.fab`
- `[en]` `reject/const-store-policy/post-eval-import-dependent.fab`
- `[en]` `reject/const-store-policy/post-eval-import-nan.fab`
- `[en]` `reject/const-store-policy/post-eval-import.fab`
- `[en]` `reject/const-store-policy/post-eval-infinity-fact.fab`
- `[en]` `reject/const-store-policy/post-eval-infinity-trapping.fab`
- `[en]` `reject/const-store-policy/post-eval-local.fab`
- `[en]` `reject/const-store-policy/post-eval-nan-saturating.fab`
- `[en]` `reject/const-store-policy/post-eval-nan-trapping.fab`
- `[en]` `reject/const-store-policy/post-eval-ranged-arrow.fab`
- `[en]` `reject/const-store-policy/post-eval-remainder-finite.fab`
- `[en]` `reject/const-store-policy/post-eval-remainder-saturating.fab`
- `[en]` `reject/const-store-policy/post-eval-remainder-trapping.fab`
- `[en]` `reject/const-store-policy/post-eval-saturating-fact.fab`
- `[en]` `reject/const-store-policy/post-eval-trapping-overflow.fab`
- `[en]` `reject/const-store-policy/post-eval-unary.fab`

### 2. Semantic Numeric Specialization Checks — `5` cases

Shared compiling-target expectation emitted by `numeric_specialize`, skipped
under `keeps_authored_form(Target::HirFaber)` (`crates/radix-module/src/driver/qualify.rs:250`)
because polymorphic templates are re-emitted unspecialized:

- `[en]` `reject/bits-param/instance-conversion-width.fab` (`E1347`)
- `[en]` `reject/bits-param/instance-literal-out-of-range.fab` (`E0843`)
- `[en]` `reject/signed-param/instance-constant-out-of-range.fab` (`E1069`)
- `[en]` `reject/conversion-policy-param/en/main.fab` (`E1360`)
- `[la]` `reject/conversion-policy-param/la/main.fab` (`E1360`)

### 3. Target-Bound `[build].target` Refusals — `10` cases

Files pinning a non-`faber` concrete build target (`[build] target = "..."`)
whose shared refusal belongs to that backend (`go-import-conversion-required.fab`
is intentionally NOT in this list and remains `E0897` `expected_reject` on
`faber`):

| `bound_target` | Shared backend code | `case_id` |
| --- | --- | --- |
| `rust` | `E1765` | `[en]` `reject/typed-handled-conversion-refusal/main.fab` |
| `rust` | `E1765` | `[en]` `reject/typed-handled-decimal-conversion-refusal/main.fab` |
| `rust` | `E1761` | `[en]` `reject/typed-handled-decimal-parse-refusal/main.fab` |
| `rust` | `E1761` | `[en]` `reject/typed-handled-parse-refusal/main.fab` |
| `go` | `E1438` | `[en]` `concept/go-import-target-bound/go-import-target-bound.fab` |
| `go` | `E1759` | `[en]` `reject/go-bare-conversio-failable/go-bare-conversio-failable.fab` |
| `go` | `E1760` | `[en]` `reject/go-size-value-unbound/go-size-value-unbound.fab` |
| `clif` | `E0734` | `[en]` `reject/reducta/reducta-lockstep-range-source.fab` |
| `clif` | `E0734` | `[en]` `reject/reducta/reducta-lockstep-unsupported.fab` |
| `ts` | `E1438` | `[en]` `concept/ts-import-target-bound/ts-import-target-bound.fab` |

### 4. Target-Native Import Qualification (`E1438`) — `2` cases

Shared compiling-target expectation `E1438` (`ImportTargetBound`), deferred
under `keeps_authored_form(Target::HirFaber)` (`crates/radix-module/src/driver/qualify.rs:376`)
so target-native imports re-emit verbatim:

- `[en]` `concept/python-import-impossible-coercion/python-import-impossible-coercion.fab`
- `[en]` `concept/ts-import-impossible-coercion/ts-import-impossible-coercion.fab`

---

## Scope Boundary

- This report establishes the **`eligible_green`** Rust reference baseline for
  Phase A (`#4988`), satisfying all Phase A exit evidence requirements and
  unblocking **Phase B (`#4989`)** of epic `#23`.
- All bulk artifacts (`manifest.jsonl`, `results.jsonl`, `snapshot.json`,
  `blobs/sha256/`) remain untracked under `target/native-roundtrip/` and are
  reproducible byte-for-byte from `b1b97ed8c5d1377fdfcd2a953d422cb807ca735f`.

---

## Phase B Batch Comparison Runbook (`#5263`, B5)

All Phase A commands (`inventory`, `reference`, `normalize`, `baseline`,
`verify`, and `compare --a DIR --b DIR` for byte-for-byte snapshot equality)
remain unchanged. Phase B adds four orchestration subcommands in
`crates/faber-corpus/examples/native_roundtrip.rs` and
`crates/faber-corpus/examples/native_roundtrip/`:

| Subcommand | Purpose | Key Outputs |
| --- | --- | --- |
| `requests --baseline DIR --out DIR` | Verifies baseline offline and exports a clean, oracle-free B1 worker workspace (`inputs/`, `context/`, fresh `output/`, `requests.jsonl`). Optional `--control-out DIR` exports independent Rust reference control `responses.jsonl` into a strictly separate directory. | `inputs/`, `context/`, `output/`, `requests.jsonl` (never `corpus.toml`, `results.jsonl`, `snapshot.json`, or `blobs/`) |
| `judge --baseline DIR --responses DIR --out DIR` | Validates B1 response framing/digests, converts responses to B2 `CandidateRecord`s (without oracle/expected data), enforces B2 pre-scoring frozen formatter proof, and retains bounded failure diffs. | `judge_summary.json`, `rows.jsonl`, `diffs/<sanitized_case_id>/` |
| `self-check --baseline DIR --out DIR` | Runs all 10 named B3 controls (`clean`, `changed_value_same_layout`, `header_only_return`, `wrong_diagnostic`, `stale_hash`, `dropped_row`, `extra_row`, `source_echo`, `timeout`, `interrupted`), baseline-fault blocking checks, and the checked HIR mutation probe through live B1 and B2. | `self_check_report.json`, `hir_mutation_probe.json`, `suite/controls.json` |
| `coverage --baseline DIR --out DIR` | Runs B4 observed coverage mapping, deterministic smoke selection, and the six-document Rust source inventory index (`#5264`–`#5269`). Persists explicit `status = "blocked"` on any incomplete evidence or denominator mismatch and exits non-zero. | `coverage.jsonl`, `coverage_summary.json`, `smoke_selection.json`, `source_inventory_index.json` |

### Exact Command Workflow

Run bulk `2,344`-case replays outside PR CI using distinct output directories
under `target/native-roundtrip/` (never commit bulk artifacts to Git):

```bash
# 0. Ensure Stage-0 generated artifacts are present and build the harness once.
./scripta/generate-native radix-target
cargo build --locked -p faber-corpus --example native_roundtrip
BIN=target/debug/examples/native_roundtrip

# 1. Export clean oracle-free B1 worker workspace + separate Rust control responses.
$BIN requests \
  --baseline target/native-roundtrip/census-v3-run-1 \
  --out target/native-roundtrip/b5-workspace \
  --control-out target/native-roundtrip/b5-control

# 2. Judge candidate (or control) responses against the baseline & pinned formatter.
#    Exits non-zero with distinct status on fail, baseline_blocked, baseline_corrupt,
#    stale_or_identity_mismatch, incomplete_transport, or corrupt_transport.
$BIN judge \
  --baseline target/native-roundtrip/census-v3-run-1 \
  --responses target/native-roundtrip/b5-control \
  --requests target/native-roundtrip/b5-workspace/requests.jsonl \
  --out target/native-roundtrip/b5-judge-control

# 3. Run the 10-control B3 self-check matrix + baseline-fault checks + HIR probe.
$BIN self-check \
  --baseline target/native-roundtrip/census-v3-run-1 \
  --out target/native-roundtrip/b5-self-check

# 4. Generate B4 coverage map, smoke selection, and source inventory index.
$BIN coverage \
  --baseline target/native-roundtrip/census-v3-run-1 \
  --out target/native-roundtrip/b5-coverage
```

### Identity & Frozen Formatter Discipline

- `judge` and `self-check` construct `InProcessA3Formatter::from_current_process`
  honestly from the executing binary, `bootstrap.toml`, `locale/`, and effective
  library home. They **never** overwrite snapshot digests, substitute a
  different formatter, or loosen B2 identity checks.
- A baseline captured by the published `b1b97ed8c` binary is therefore reported
  as `baseline_blocked` (`RunnerIdentityMismatch`) if judged by a different
  executable. Both the baseline runner identity and the orchestrator binary
  identity (`judge_binary_sha256`) are recorded in `judge_summary.json`.
- For `--no-default-features --features hir-faber` builds, note that upstream
  `faber-ir-driver` feature gating is tracked separately in `#5056`; use default
  features (`cargo check --locked -p faber-corpus --all-targets`) until `#5056`
  lands.
