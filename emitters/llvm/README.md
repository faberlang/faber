# `emitters/llvm` (`faber-emit-llvm`)

Pure-Faber external emitter plugin targeting textual LLVM 18+ IR (`.ll`) with
opaque pointers (`ptr`) over canonical `+++ sexp lir` (`norma:lir`).

See [`docs/design/llvm-lir-contract.md`](../../docs/design/llvm-lir-contract.md)
for the normative lowering contract and fail-closed refusal taxonomy.

## CLI

```text
faber-emit-llvm capabilities
faber-emit-llvm emit [-o|--output <path>] [--out-dir <dir>] [--arch <triple>] [--target-cpu <cpu>] [--target-features <feats>] [--tune-cpu <cpu>] [--opt <none|basic|O2|O3>] [--emit <ll|bc|o|asm>] [--asm] [--thinlto] [--thinlto-cache-dir <dir>] [--cgu-count <K>] [--cgu-policy <balanced|modulo>] [--llvm-dir <path>] [--clang <path>] [--token-true <s>] [--token-false <s>] [--token-none <s>] [--token-tuple <s>] [path|-]
```

- Default output is textual LLVM IR (`--emit=ll`, `output_extension: "ll"`),
  requiring no host LLVM tools on `PATH`.
- `--emit=o|bc|asm` (and `--asm`, equivalent to `--emit=asm`) invokes
  discovered LLVM 18+ `clang` via `compile.fab` (resolved strictly from
  `--clang <path>` / `--llvm-dir <path>`, `LLVM_HOME`, or sibling-only `PATH`
  search). Missing, Apple/below-18, or version-mismatched toolchains fail closed
  with exit `69` (`llvm_toolchain_missing`,
  `llvm_toolchain_version_unsupported`, `llvm_toolchain_version_mismatch`);
  probe failures, nonzero `clang` exits, spawn failures, and empty binary
  outputs fail closed with exit `70` (`llvm_toolchain_probe_failed`,
  `llvm_toolchain_failed`).
- `--emit=bc --thinlto` emits summary-bearing ThinLTO bitcode
  (`GLOBALVAL_SUMMARY_BLOCK` + `STRTAB_BLOCK`); `--out-dir <dir>` emits
  multi-CGU `.ll` files or compiles parallel `.bc` CGUs with `manifest.json`
  (`--cgu-count`, `--cgu-policy`, `--thinlto-cache-dir`).
- `--target-cpu <cpu>`, `--target-features <feats>`, and `--tune-cpu <cpu>`
  attach matching `attributes #0 = { "target-cpu"="..." "target-features"="..." "tune-cpu"="..." }`
  to emitted function definitions and participate in `cgu_cache_key` (omitted by
  default).
- `--token-true <s>`, `--token-false <s>`, `--token-none <s>`, and
  `--token-tuple <s>` override localized display tokens passed to
  `@__faber_rt_v1_set_display_tokens` in `EntryKind::Main`.
- All errors emit structured protocol-v1 JSON refusals on `stderr` via
  `norma:emitter/protocol` and never publish partial output.

## Pipeline Status

- Protocol-v1 `capabilities` handshake and CLI argument parsing.
- `+++ sexp lir` section extraction (or bare LIR S-expression input).
- `norma:lir/decode` and `norma:lir/validate` ingress with contract refusal
  codes (`llvm_invalid_envelope`, `llvm_unsupported_schema`,
  `llvm_unsupported_format`, `llvm_legacy_target_field`, `llvm_malformed_lir`,
  `llvm_limit_exceeded`, `llvm_missing_feature`, `llvm_validation_failed`).
- Target profile resolution across the five supported 64-bit triples
  (`aarch64-apple-darwin`, `aarch64-unknown-linux-gnu`,
  `riscv64-unknown-linux-gnu`, `x86_64-pc-windows-msvc`,
  `x86_64-unknown-linux-gnu`, or target-neutral preview when `--arch` is
  omitted); refuses `wasm32` (`llvm_narrow_ptr_unsupported`) and unknown
  triples (`llvm_unknown_target`).
- Full schema-1 LIR lowering (all 9 `Ty` variants, 8 `Constant` variants,
  24 `Op` variants, 6 `Term` variants, multi-block CFG and parallel-edge
  splitting, `EntryKind::{Main,Export,Test}` wrappers with reserved-symbol
  guards, `DataObject`, and `Import`), external `clang` compilation
  (`--emit=o|bc|asm` / `--asm`), and multi-CGU ThinLTO bitcode emission
  (`--out-dir`, `--cgu-count`, `--thinlto`, `--thinlto-cache-dir`).

## Verification

```sh
python3 scripta/check-public-emitters
faber check --library-home native --lower emitters/llvm
faber test --library-home native emitters/llvm
```

### Differential & Target Verification Scripts

Run the batched pure-Faber differential execution suite (`-O0` and `-O3` via
`faber build -t llvm` vs `clif` via `faber run` vs `emitters/isa`, plus
low-level LIR edge cases, `volatile` preservation at `-O3`, multithreaded
atomics, `EntryKind::Main` exit-code traps, CLI `--token-*` overrides, and
`PlatformC` C-interop ABI checks):

```sh
fsh --library-home native emitters/llvm/tests/verify.fab [--llvm-dir <bin-dir>] [--faber <path>]
```

Optional flags:

- `--llvm-dir <dir>` — override the LLVM 18+ `bin/` directory (`clang`,
  `llvm-as`, `opt`). Defaults to `$LLVM_HOME/bin`, Homebrew LLVM, or `PATH`.
- `--faber <path>` — override the `faber` CLI binary. Defaults to `$FABER_BIN`,
  `target/debug/faber`, `target/release/faber`, or `faber` on `PATH`.
- `--llvm-plugin <path>` / `--isa-plugin <path>` — reuse prebuilt
  `faber-emit-llvm` / `faber-emit-isa` binaries instead of compiling them once
  at startup.
- `--rt-archive <path>` — override the `libfaber_rt_clif-*.a` runtime archive
  (defaults to `$LLVM_RT_ARCHIVE` or the local `faber` cache).

Companion verification scripts under `emitters/llvm/tests/`:

- `oracle_diff.fab` — Optimizing-oracle differential runner comparing
  `llvm -O0`, `llvm -O3`, `clif` (`faber run`), host `emitters/isa`
  (`--opt none` and `--opt basic`), and optionally `emitters/wasm32`
  (`wasmtime`, when detected on `PATH`) and `radix-lir-oracle` (when
  available). Pre-compiles emitter plugins once in parallel and covers both
  shared fixtures (defaulting to `emitters/isa/tests/fixtures/`) and a built-in
  optimizer-sensitive regression suite (checked overflow/cold traps,
  `SDivFloor`/`SRemFloor` edge values, `FloatToSInt`/`FloatToUInt` rounding and
  traps, wrapping shifts across `i8`–`i128`, `volatile` non-elision under
  `-O3`, escaping stack slots, and `FaberFast` 2-value error propagation):

  ```sh
  fsh --library-home native emitters/llvm/tests/oracle_diff.fab [--fixtures <dir>] [--llvm-dir <bin-dir>] [--faber <path>]
  ```

  Supported flags: `--fixtures <dir>` (repeatable; overrides default
  `emitters/isa/tests/fixtures`), `--no-builtin`, `--llvm-dir <dir>`,
  `--faber <path>`, `--llvm-plugin <path>`, `--isa-plugin <path>`,
  `--wasm32-plugin <path>`, `--rt-archive <path>`, and `--lir-oracle <path>`.
- `verify_scalar.fab` — Phase 1 multi-triple scalar IR verification
  (`llvm-as` + `opt -passes=verify` across all 5 targets) and host `-O0`/`-O3`
  trap-capturing C harness.
- `verify_rt_v1.fab` — Phase 2 end-to-end verification against
  `libfaber_rt_clif.a` for full-LIR Faber programs, traps, atomics, and
  `PlatformC` ABI fixtures.
- `verify_longtail.fab` — Cross-target object, relocation, symbol-visibility,
  and disassembly checks for `riscv64-unknown-linux-gnu` and
  `x86_64-pc-windows-msvc`.
- `verify_thinlto.fab` — Multi-CGU (`K=4`) ThinLTO bitcode emission,
  1-body-edit CGU cache-key isolation, and platform linker ThinLTO cache reuse.
- `verify_dist_thinlto.fab` — 3-step distributed ThinLTO index hygiene
  (`*.thinlto.bc`, `*.imports`, `thinlto.rsp`), cross-directory SHA-256
  identity, host-path leak scan, minimum-input sandboxes, and 1-body-edit churn.
- `polyglot/verify_polyglot_thinlto.fab` — Cross-language ThinLTO importing,
  `-Rpass=inline` backend inlining, `llvm-objdump -dr` zero-call checks, and
  non-LTO runtime parity for Faber ↔ C (and Faber ↔ Rust when host `rustc`
  matches `clang`'s LLVM major).

## Polyglot ThinLTO & Hermetic Build Graphs (Bazel / `hermetic-llvm`)

Run the cross-language ThinLTO verification suite:

```sh
fsh --library-home native emitters/llvm/tests/polyglot/verify_polyglot_thinlto.fab [--llvm-dir <bin-dir>] [--lld-dir <bin-dir>]
```

Bitcode and toolchain contract (`docs/design/llvm-incremental-thinlto.md` §4.3–§4.4):

- **Emission:** `faber-emit-llvm emit --emit=bc --thinlto --opt O3 --arch <triple>`
  emits LLVM 18+ opaque-pointer bitcode with `GLOBALVAL_SUMMARY_BLOCK` and
  `STRTAB_BLOCK` and without host temp paths in `ModuleID` / `source_filename`.
- **ABI & semantics:** Cross-language calls use `ccc` (`extern "C"` /
  `PlatformC` / `CallImport`). Faber omits `nsw`, `nuw`, `exact`, `inbounds`,
  and fast-math flags so strict wrapping, masked shifts, floored signed
  division, and traps survive inlining into `-O3` C callers without flag
  pollution.
- **Single pinned LLVM major:** All producers (`clang`, `rustc
  -Clinker-plugin-lto`, `faber-emit-llvm`), `lld` ThinLink, and distributed
  backend workers must share one pinned LLVM major version (and identical
  `target triple` + `target datalayout`). `verify_polyglot_thinlto.fab` skips
  the live Rust leg gracefully if `rustc`'s LLVM major differs from `clang`'s.
- **Matching `target-cpu`, `target-features`, and `tune-cpu`:** LLVM's
  `areInlineCompatible` rejects cross-language inlining with
  `NeverInline: conflicting target features` when these function attributes
  differ across caller and callee (including `tune-cpu` on LLVM 23!).
  - `clang` always attaches `"target-cpu"` and `"target-features"` (and
    `"tune-cpu"` on defaults such as Apple Silicon LLVM 23 `apple-m5` or
    x86-64 `generic`); pass matching `--target-cpu`, `--target-features`, and
    `--tune-cpu` to `faber-emit-llvm` for C/C++ ↔ Faber ThinLTO.
  - Default `rustc` attaches `"target-cpu"` without explicit
    `"target-features"`, matching `faber-emit-llvm`'s default output directly.
    For three-way C/C++ + Rust + Faber ThinLTO inlining, pin matching
    target-feature sets across all three producers (e.g. via `-C target-feature`
    for `rustc` and `--target-features` for `faber-emit-llvm`).
- **ThinLink hygiene:** Pass lexicographically sorted workspace-relative paths
  with `--thinlto-index-only`, `--thinlto-emit-imports-files`,
  `--thinlto-prefix-replace=bc/;idx/`, and `--threads=1 --thinlto-jobs=1`, and
  omit `--thinlto-object-suffix-replace` when feeding `.bc`-named inputs.
  Inspect unlinked Mach-O call sites with `llvm-objdump -dr` (bare `-d` hides
  target symbols inside `ARM64_RELOC_BRANCH26` relocations).
