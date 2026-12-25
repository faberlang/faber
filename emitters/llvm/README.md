# `emitters/llvm` (`faber-emit-llvm`)

Opt-in pure-Faber external emitter plugin targeting LLVM 18+ (`ptr` opaque
pointers) over canonical `+++ sexp lir` (`norma:lir`). Supports textual `.ll`
emission (zero host LLVM required), compiled bitcode (`.bc`), relocatable
objects (`.o`), assembly (`.s`), multi-CGU incremental ThinLTO, polyglot C/C++ +
Rust + Faber ThinLTO bitcode interop, and five 64-bit targets.

## Positioning & Backend Selection

| Backend | Role | When to choose |
| --- | --- | --- |
| `clif` / `clif-jit` | Default native AOT & JIT | Fastest edit-compile-run dev loop (`2.60 s` `m36`, `3.91 s` `m80` cold; `281–392 MiB` build peak RSS) and default `faber run` / `fsh` engine. |
| `norma:isa` (`isa`, `aarch64`, `x86_64`, `wasm32`) | Zero-LLVM direct machine code & Wasm | Fast single-file builds (`1.21–2.17 s`), compact executables (`12.1–12.3 MiB`), and WebAssembly without external LLVM tools. |
| `llvm` (`faber-emit-llvm`) | **Opt-in** optimizing LLVM 18+ backend | Peak `-O3` runtime speed (`3.07×–3.85×` faster than `clif` on `ovf_hot_cold`, `m36`, `m80`; `29–31%` smaller binaries than `clif`), incremental ThinLTO, polyglot C/Rust bitcode interop, long-tail targets (`riscv64`, Win64), and differential oracle testing. |

Supported 64-bit target profiles (`emitters/llvm/src/target.fab`, accepting common
aliases and versioned Darwin/macOS/MSVC suffixes):

- `aarch64-apple-darwin` (AAPCS64 / LP64 / Mach-O)
- `aarch64-unknown-linux-gnu` (AAPCS64 / LP64 / ELF)
- `riscv64-unknown-linux-gnu` (LP64D / LP64 / ELF)
- `x86_64-pc-windows-msvc` (Win64 / LLP64 / COFF)
- `x86_64-unknown-linux-gnu` (SysV AMD64 / LP64 / ELF)
- Target-neutral preview when `--arch` is omitted (`target triple` and `target datalayout` omitted)

4-byte narrow-pointer targets (`wasm32`, `i686`, `riscv32`, `armv7`, etc.) fail
closed with `llvm_narrow_ptr_unsupported`.

## Prerequisites & Fail-Closed Discovery

- **Textual `.ll` (`faber emit -t llvm` / `--emit=ll`, default):** Requires
  **zero** host LLVM installation.
- **Compiled outputs (`--emit=bc|o|asm`, `--asm`, `faber build -t llvm`):**
  Requires upstream **LLVM 18+** (`clang`; plus `opt`, `ld.lld`/`lld`, and
  `llvm-as` for ThinLTO linking and verification scripts).

Toolchain discovery (`emitters/llvm/src/toolchain.fab`, hardened in `#2655`) is
strict and **never falls back** after a higher-priority locator is selected:

1. `--clang <path>` (CLI flag or `[target.llvm].clang`)
2. `--llvm-dir <path>` (CLI flag or `[target.llvm].llvm_dir`, pointing to LLVM's `bin/` directory)
3. `LLVM_HOME` environment variable (`$LLVM_HOME/bin`) — read directly by
   `faber-emit-llvm` (`faber` intentionally does not forward `[target.llvm]`
   toolchain overrides when `LLVM_HOME` is set). Empty, `~`, `$...`, or
   relative `LLVM_HOME` values fail closed (`llvm_toolchain_missing`, exit `69`)
   rather than falling back to `PATH`.
4. Sibling-only `PATH` search: locates `clang` on `PATH` and resolves companion
   tools (`llvm-as`, `opt`, `lld`) strictly from `clang`'s own `bin/` directory.

Platform notes:

- **Apple Clang rejection:** Apple Xcode `Apple clang` / `Apple LLVM` banners
  fail closed with `llvm_toolchain_version_unsupported` (exit `69`) because
  Apple version numbers do not track upstream LLVM majors. Install upstream or
  Homebrew LLVM 18+ and point `LLVM_HOME`, `--llvm-dir`, or `--clang` at it.
- **Companion version coherence & Ubuntu `lld --version`:** Any companion tool
  (`llvm-as`, `opt`, `lld`) found beside `clang` is probed and must match
  `clang`'s major version (`llvm_toolchain_version_mismatch`, exit `69`). On
  Ubuntu `llvm-18` packages, the generic `lld` symlink to `/usr/bin/ld.lld-18`
  prints `"lld is a generic driver..."` and exits `1` on `lld --version`,
  causing `toolchain.fab` to fail closed (`llvm_toolchain_probe_failed`, exit
  `70`) when `lld` sits next to `clang`. Stage a clean `bin/` directory with
  symlinks for `clang`, `opt`, `llvm-as`, `llc`, and `ld.lld` omitting `lld`
  (as `emitters/llvm/tests/bench.fab` does automatically).

## Usage

### Opt-in `faber` CLI & `[target.llvm]` manifest

```sh
# Textual LLVM 18+ IR (.ll) — zero host LLVM required
faber emit -t llvm path/to/file.fab

# Target assembly (.s) — invokes LLVM 18+ clang via --emit=asm
faber emit -t llvm --asm path/to/file.fab

# Native executable linked against libfaber_rt_clif.a / faber_rt_clif.lib
faber build -t llvm path/to/package_or_file.fab
faber build -t llvm --release path/to/package_or_file.fab   # uses --opt O2
```

Configure optimization, toolchain overrides, linker, and multi-CGU ThinLTO in
`faber.toml` (only valid under `[target.llvm]`):

```toml
[target.llvm]
opt = "O3"                             # "none" | "basic" | "O2" | "O3"
# llvm_dir = "/opt/homebrew/opt/llvm/bin"
# clang = "/opt/homebrew/opt/llvm/bin/clang"
# linker = "/opt/homebrew/opt/llvm/bin/ld.lld"
cgu_count = 4                          # >= 1; enables multi-CGU ThinLTO on build
thinlto = true
```

Notes on `faber build -t llvm`:

- Passing `--release` currently forces `--opt O2`; omit `--release` when using
  `[target.llvm] opt = "O3"` to compile at `-O3`.
- When `cgu_count > 1` or `thinlto = true` is set, `faber build -t llvm`
  automatically runs parent-owned `V2Store` L3 CGU fragment staging
  (`target/faber/ir/v2/llvm-fragments/<emitter_sha256>/` via
  `FABER_LLVM_FRAGMENT_CACHE_DIR`, `FABER_LLVM_FRAGMENT_STAGE_DIR`,
  `FABER_LLVM_FRAGMENT_MAX_STAGE_BYTES`, and `FABER_LLVM_PRODUCER_ID`) and `lld`
  local ThinLTO caching (`target/faber/ir/v2/llvm-thinlto-cache/`), inspected
  and reclaimed by `faber cache doctor`, `faber cache gc`, and `faber cache clean`.
- `faber run -t llvm` is deferred (`supports_run: false`); run the built binary
  directly or use `faber run -t clif` / `isa`.

### Direct `faber-emit-llvm` Plugin CLI

```text
faber-emit-llvm capabilities
faber-emit-llvm emit [-o|--output <path>] [--out-dir <dir>] [--arch <triple>] [--target-cpu <cpu>] [--target-features <feats>] [--tune-cpu <cpu>] [--opt <none|basic|O2|O3>] [--emit <ll|bc|o|asm>] [--asm] [--thinlto] [--thinlto-cache-dir <dir>] [--cgu-count <K>] [--cgu-policy <balanced|modulo>] [--llvm-dir <path>] [--clang <path>] [--token-true <s>] [--token-false <s>] [--token-none <s>] [--token-tuple <s>] [path|-]
```

Common invocations:

```sh
# 1. Textual .ll (no host LLVM needed)
faber emit -t lir --internal-lir-canonical app.fab | \
  faber-emit-llvm emit --arch x86_64-unknown-linux-gnu -o app.ll -

# 2. Monolithic -O3 relocatable object (.o)
faber-emit-llvm emit --emit=o --opt O3 --arch x86_64-unknown-linux-gnu -o app.o app.lir

# 3. Multi-CGU ThinLTO summary bitcode with V2-compatible CGU cache & manifest.json
faber-emit-llvm emit --emit=bc --thinlto --opt O3 \
  --arch x86_64-unknown-linux-gnu \
  --cgu-count 4 --cgu-policy balanced \
  --out-dir build/cgus --thinlto-cache-dir build/bc-cache \
  app.lir
# Emits build/cgus/{cgu-000..cgu-003}.bc, build/cgus/entry.bc, and build/cgus/manifest.json
```

### 4-Way Polyglot ThinLTO (C + Rust + Faber)

Run the end-to-end 4-way cross-language ThinLTO verification suite (C → Faber,
Faber → C, Faber → Rust, and Rust → Faber):

```sh
fsh --library-home native emitters/llvm/tests/polyglot/verify_polyglot_thinlto.fab [--llvm-dir <bin-dir>] [--lld-dir <bin-dir>]
```

Key hermetic/polyglot rules (`docs/design/llvm-incremental-thinlto.md` §4.3–§4.4):

- **Summary bitcode & strict flags:** `--emit=bc --thinlto --opt O3` emits LLVM
  18+ opaque-pointer bitcode with `GLOBALVAL_SUMMARY_BLOCK` and `STRTAB_BLOCK`,
  portable `ModuleID`/`source_filename` (zero host temp paths), and zero `nsw`,
  `nuw`, `exact`, `inbounds`, or fast-math flags so Faber wrapping/traps survive
  inlining into `-O3` C callers.
- **Single pinned LLVM major:** All producers (`clang`, `rustc
  -Clinker-plugin-lto`, `faber-emit-llvm`), `lld` ThinLink, and backend workers
  must share one LLVM major version and matching `target triple` +
  `target datalayout` (`verify_polyglot_thinlto.fab` skips the live Rust leg
  gracefully if `rustc`'s LLVM major differs from `clang`'s).
- **Matching target attributes:** LLVM's `areInlineCompatible` refuses
  cross-language inlining when `"target-cpu"`, `"target-features"`, or
  `"tune-cpu"` differ across caller and callee. Pass matching `--target-cpu`,
  `--target-features`, and `--tune-cpu` to `faber-emit-llvm` for C/C++ ↔ Faber
  (and pin matching `-C target-feature` on `rustc` for three-way C + Rust +
  Faber inlining).
- **Distributed ThinLink hygiene:** Pass lexicographically sorted relative
  `.bc` paths with `--thinlto-index-only`, `--thinlto-emit-imports-files`,
  `--thinlto-prefix-replace=bc/;idx/`, and `--threads=1 --thinlto-jobs=1`, and
  omit `--thinlto-object-suffix-replace` when feeding `.bc`-named inputs. Inspect
  unlinked Mach-O call sites with `llvm-objdump -dr`.

### Benchmarks

Run the Phase 5a reproducible median-of-5 benchmark suite:

```sh
fsh --library-home native emitters/llvm/tests/bench.fab \
  [--llvm-dir <bin-dir>] [--faber <path>] [--llvm-plugin <path>] \
  [--isa-plugin <path>] [--rt-archive <path>] \
  [--iterations <N>] [--filter <csv>] [--backends <csv>] [--out-json <path>]
```

Measured Phase 5a highlights on Linux `x86_64` / LLVM 18.1.3
([`docs/design/llvm-benchmark-report.md`](../../docs/design/llvm-benchmark-report.md)):

- `llvm -O3` runs `ovf_hot_cold` (`5M` checked ops) in **27.9 ms** (**3.07×**
  faster than `clif` at `85.5 ms`), `m36` in **61.8 ms** (**3.85×** faster than
  `clif` at `237.8 ms`), and `m80` in **49.5 ms** (**3.40×** faster than `clif`
  at `168.2 ms`), with **29–31% smaller executables** than `clif`.
- Multi-module ThinLTO (`K=8`) achieves **7/8 (87.5%)** CGU fragment reuse and
  `50–55` LLD LTO cache entries on 1-body edits; see Known Limitations below for
  the monolithic-LIR warm-rebuild bottleneck.

## Verification Suites

Static & unit validation (zero host LLVM required):

```sh
python3 scripta/check-public-emitters
faber check --library-home native --lower emitters/llvm
faber test --library-home native emitters/llvm
```

Companion `fsh` verification scripts under `emitters/llvm/tests/`:

- `verify.fab` — Batched differential execution (`llvm -O0`/`-O3` vs `clif` vs
  `emitters/isa`), `volatile` preservation, multithreaded atomics, `Main`
  exit-code traps, `--token-*` overrides, and `PlatformC` ABI checks
  (`--llvm-dir`, `--faber`, `--llvm-plugin`, `--isa-plugin`, `--rt-archive`).
- `oracle_diff.fab` — Optimizing-oracle differential runner (`llvm -O0`/`-O3`,
  `clif`, `emitters/isa --opt none|basic`, optional `emitters/wasm32` +
  `wasmtime`, optional `radix-lir-oracle`) across `emitters/isa/tests/fixtures`
  and built-in `-O3` regression tests (`--fixtures`, `--no-builtin`,
  `--llvm-dir`, `--faber`, `--llvm-plugin`, `--isa-plugin`, `--wasm32-plugin`,
  `--rt-archive`, `--lir-oracle`).
- `verify_compile.fab` — Live `clang` smoke test for `--emit=o|bc|asm`
  (`--llvm-dir`, `--clang`, `--arch`, `--require-clang`).
- `verify_scalar.fab` — Phase 1 multi-triple `llvm-as` + `opt -passes=verify`
  across all 5 targets and host `-O0`/`-O3` trap-capturing C harness.
- `verify_rt_v1.fab` — Phase 2 full-LIR linkage and parity against
  `libfaber_rt_clif.a`.
- `verify_longtail.fab` — ELF64/COFF object, relocation, visibility, and
  disassembly checks for `riscv64-unknown-linux-gnu` and
  `x86_64-pc-windows-msvc`.
- `verify_thinlto.fab` — Multi-CGU (`K=4`) ThinLTO bitcode emission,
  1-body-edit CGU cache-key isolation, and linker ThinLTO cache reuse.
- `verify_dist_thinlto.fab` — 3-step distributed ThinLTO index hygiene
  (`*.thinlto.bc`, `*.imports`, `thinlto.rsp`), cross-directory SHA-256
  identity, host-path leak scan, minimum-input sandboxes, and 1-body-edit churn.
- `polyglot/verify_polyglot_thinlto.fab` — 4-way C/Rust/Faber ThinLTO import,
  `-Rpass=inline`, `llvm-objdump -dr`, and runtime parity checks.
- `bench.fab` / `bench_per_module_lir.fab` — Phase 5a benchmark suite and Phase
  4d `HostLirCache` empirical gate harness.

## Refusal & Diagnostic Quick Reference

`faber-emit-llvm` reports structured protocol-v1 JSON refusals on `stderr` via
`norma:emitter/protocol` and never publishes partial output:

| Code / Diagnostic | Category | Exit | Trigger |
| --- | --- | :---: | --- |
| `E1765` (`CodegenUnsupportedNotYet`) | Compiler | `65` | Host compiler refusal before/around codegen (e.g. `#2598`) or a protocol-v1 `not_yet` refusal with `issue = "llvm_unsupported"` and exit `2`. |
| `llvm_invalid_envelope`, `llvm_unsupported_schema`, `llvm_unsupported_format`, `llvm_legacy_target_field`, `llvm_malformed_lir` | `schema` | `65` | Missing/duplicate `+++ sexp lir`, schema/format ≠ 1, legacy `(target ...)`, or malformed LIR syntax. |
| `llvm_limit_exceeded` | `schema` | `65` | `norma:lir` resource limits exceeded (`128 MiB` bytes, `4,194,304` nodes/children, `65,536` atom bytes, `128` depth per `#2663`). |
| `llvm_validation_failed` | `validation` | `65` | Any `norma:lir/validate` `ValidationError` (`shape` names the rule). |
| `llvm_unknown_target`, `llvm_narrow_ptr_unsupported` | `capability` | `2` | Unknown `--arch` triple or 4-byte pointer triple (`wasm32`, `i686`, `riscv32`, `armv7`). |
| `llvm_missing_feature`, `llvm_unsupported_section`, `llvm_unsupported_emit_mode` | `capability` | `2` | Required LIR feature unsupported, invalid ELF/Mach-O/COFF section name, or `--emit` outside `ll\|bc\|o\|asm`. |
| `llvm_unsupported_const`, `llvm_unsupported_op`, `llvm_unsupported_cfg` | `not_yet` | `2` | Guarded Phase-1 lowering fallback refusals (unreachable in full-LIR path). |
| `llvm_unsupported_atomic_ordering`, `llvm_duplicate_switch_case`, `llvm_unsupported_mem_len_ty`, `llvm_unsupported_entry_sig`, `llvm_reserved_entry_symbol` | `lowering` | `65` | Illegal atomic ordering (`release`/`acq_rel` load, `acquire`/`acq_rel` store), duplicate `switch` case, `i128` memcpy/memzero len, invalid `Main` signature, or reserved symbol (`main`, `__faber_program_entry_v1`, `__faber_{rt,clif}_v1_*`). |
| `llvm_toolchain_missing`, `llvm_toolchain_version_unsupported`, `llvm_toolchain_version_mismatch` | `toolchain` | `69` | Missing `clang` / invalid `LLVM_HOME`, LLVM `< 18` or Apple Clang/LLVM banner, or companion major mismatch. |
| `llvm_toolchain_probe_failed`, `llvm_toolchain_failed`, `llvm_missing_cache_identity` | `toolchain` | `70` | `--version` probe error/timeout (incl. Ubuntu generic `lld`), nonzero `clang` exit or empty output, or missing producer/LLVM identity for CGU caching. |
| `llvm_invalid_option` / `llvm_io_error` | `usage` / `io` | `64` / `66,73` | Unknown/conflicting CLI flag (`--asm` + `--emit=o`, `--thinlto` without `--emit=bc`) or unreadable input / unwritable output. |
| `llvm_unsupported_host_triple`, `invalid_target_{opt,llvm_dir,clang,cgu_count}` | Host `faber` | `69` / `65` | Host triple outside the 5 supported targets on `faber build -t llvm`, or invalid `[target.llvm]` manifest fields. |

## Known Limitations

- **Narrow `ccc` ABI extensions (`#2596`):** Schema-1 `norma:lir` signatures
  are sign-agnostic, so `emitters/llvm` emits raw `i8`/`i16` (`i32` on RV64) on
  `PlatformC` (`ccc`) without `signext`/`zeroext`. Runtime imports
  (`faber-rt-v1`) pass `0`/`1` boolean `i8` values and work cleanly, whereas
  passing negative `int8_t`/`int16_t` across arbitrary C ABI on caller-extended
  targets (`aarch64-apple-darwin`, `x86_64-unknown-linux-gnu`,
  `riscv64-unknown-linux-gnu`) requires future schema sign metadata or C shims.
- **Exact rationals & `shifted_left` (`supports_rational: false`, `#2598`):**
  Rational carriers are not advertised (`supports_rational: false`), and
  `signed.shifted_left(<dynamic>)` currently triggers `E1765` on `llvm` due to
  type-checker `inf` range injection (`#2598`).
- **Large-package LIR limits (`#2663` / `#2634`):** `#2663` raised the
  `norma:lir` decoder ceiling 16× to `128 MiB` / `4,194,304` nodes (unblocking
  >1,500-function packages); re-running the Phase 4d large-scale study is
  tracked in `#2634`.
- **Monolithic LIR ceiling on warm ThinLTO
  ([`llvm-benchmark-report.md`](../../docs/design/llvm-benchmark-report.md)
  §6.3):** Warm 1-body-edit ThinLTO builds hit `87.5%` (`7/8`) CGU bitcode reuse
  and populate `50–55` LLD ThinLTO cache entries, but warm wall time stays flat
  against cold builds (`9.85 s` vs `9.76 s` on `m36`, `18.92 s` vs `20.19 s` on
  `m80`; `1.15–1.67 GiB` RSS) because `faber build -t llvm` currently runs a
  duplicate frontend preflight and feeds whole-program monolithic LIR
  (`program.lir`) into `faber-emit-llvm`.
- **Long-tail target execution prerequisites
  ([`llvm-lir-contract.md`](../../docs/design/llvm-lir-contract.md) §8):**
  `riscv64-unknown-linux-gnu` and `x86_64-pc-windows-msvc` are verified at the
  ELF64/COFF object, relocation, visibility, and disassembly level; end-to-end
  linking requires target `libfaber_rt_clif` archives, `i128` atomic/division
  support (`-latomic` / `-mcx16` / `__divti3`), and `PlatformC` `v128` (RV64) or
  `i128` (Win64) C-ABI shims.

## Design & Benchmark Documents

- [`docs/design/llvm-lir-contract.md`](../../docs/design/llvm-lir-contract.md) — Normative LIR-to-LLVM IR lowering, ABI notes, refusal taxonomy, and long-tail target verification
- [`docs/design/llvm-cli-integration.md`](../../docs/design/llvm-cli-integration.md) — Opt-in `faber emit`/`build -t llvm` routing, `[target.llvm]` schema, and precedence
- [`docs/design/llvm-incremental-thinlto.md`](../../docs/design/llvm-incremental-thinlto.md) — CGU partitioning, `V2Store` L3 staging, distributed index hygiene, and polyglot ThinLTO contract
- [`docs/design/llvm-per-module-lir-study.md`](../../docs/design/llvm-per-module-lir-study.md) — Phase 4d `HostLirCache` vs per-module LIR empirical gate study (`NO-GO`)
- [`docs/design/llvm-benchmark-report.md`](../../docs/design/llvm-benchmark-report.md) — Phase 5a reproducible compile-time and runtime benchmark report (`#2450`)
