# Opt-in `faber` CLI routing for `-t llvm`

Status: normative design specification for Phase 3b (`faberlang/faber#2440`, part of `#2389` / `#2385`).

Companion contracts:

- Lowering contract: [`llvm-lir-contract.md`](llvm-lir-contract.md) (`#2393`)
- Incremental `-O3`, CGU partitioning, and ThinLTO boundary: [`llvm-incremental-thinlto.md`](llvm-incremental-thinlto.md) (`#2398`)
- LIR wire format: [`lir-wire-v1.md`](lir-wire-v1.md)

This document audits live `faber` CLI external-emitter dispatch and settles the exact routing, manifest schema, precedence, fail-closed error handling, touchpoint checklist, and zero-toolchain unit-test plan so `#2441` (3c) can wire opt-in `-t llvm` support in one focused PR. Nothing in this document modifies production Rust or Faber code on its own.

## 1. Scope and operator-gated boundaries

`-t llvm` is **strictly opt-in**. Phase 3b/3c must leave all of the following unchanged unless separately approved by the operator:

- **Built-in defaults:** `clif` remains the default native build target; `clif-jit` remains the default `faber run` engine; `isa` and `wasm32` routing and behavior are untouched.
- **Built-in target universe & `faber targets`:** Do **not** add an `Llvm` variant to `Target::ALL` (`crates/radix-target/src/lib.rs:395-410`), do **not** add `Llvm` to `FaberCliTarget`, and do **not** promote `llvm` in `faber targets` defaults. `faber-emit-llvm` stays discovered dynamically as an external plugin (`external_plugin_rows()` in `crates/faber/src/commands/targets.rs:233-271`).
- **Release packaging & distribution:** Do not alter release channels, bundled emitter lists, or installer layouts.
- **PR CI:** Do not add LLVM toolchain installs or full-workspace Rust compiles to PR CI workflows. All CLI unit tests in §6 run with mock plugins and zero host LLVM installed.
- **Zero runtime fork:** Native linking for `faber build -t llvm` reuses `runtime/clif` (`libfaber_rt_clif.a` / `faber_rt_clif.lib`) and `crates/faber/src/package/clif_build.rs` unchanged.
- **Zero silent fallback:** Any missing `faber-emit-llvm` binary, unsupported host triple, incompatible descriptor, or plugin refusal fails closed. Never fall back to `clif`, `isa`, or `clif-jit`.

## 2. Live audit of external LIR dispatch sites

### 2.1 Side-by-side comparison (`isa` vs `wasm32` vs `llvm`)

| Property | `isa` (`emitters/isa`) | `wasm32` (`emitters/wasm32`) | `llvm` (`emitters/llvm`) today |
| --- | --- | --- | --- |
| `output_extension` | `"o"` (`emitters/isa/src/protocol.fab:18`) | `"wasm"` (`emitters/wasm32/src/main.fab:55`) | `"ll"` (`emitters/llvm/src/main.fab:54`) |
| `input_tiers` | `lir` (schema 1, format 1) | `lir` (schema 1, format 1) | `lir` (schema 1, format 1) |
| `supports_package` | `true` | `true` | `true` |
| `supports_rational` | `true` | `false` | `false` |
| `supports_build` | `false` (host-linked via `is_host_linked_object_emitter()`) | `true` | `false` |
| `supports_run` | `false` (but `check_host_run()` allows via `is_host_linked_object_emitter()`) | `false` | `false` |
| `distinct_build_verb` | omitted (`false`) | omitted (`false`) | omitted (`false`) |
| `is_host_linked_object_emitter()` | `true` | `false` | **`false`** (blocked by `output_extension == "o"`) |
| Plugin CLI flags accepted | `--asm`, `--arch`, `--opt <none\|basic>`, `--token-{true,false,none,tuple}` (`emitters/isa/src/main.fab:60,150-159`) | plugin-specific | `-o/--output`, `--out-dir`, `--arch`, `--target-cpu`, `--target-features`, `--tune-cpu`, `--opt <none\|basic\|O2\|O3>`, `--emit <ll\|bc\|o\|asm>`, `--asm`, `--thinlto`, `--thinlto-cache-dir`, `--cgu-count`, `--cgu-policy`, `--llvm-dir`, `--clang`, `--token-{true,false,none,tuple}` (`emitters/llvm/src/main.fab:108-371`) |
| In `Target::ALL` | No | No | No |
| In `RunTarget` | Yes (`RunTarget::Isa`, `cli_surface.rs:554`) | No | No |

*(Note: `emitters/llvm/src/main.fab` accepts `--emit` values `ll`, `bc`, `o`, and `asm` as well as `--asm`, `--llvm-dir`, and `--clang` (plus Phase 4 CGU/ThinLTO flags `--out-dir`, `--cgu-count`, `--cgu-policy`, `--thinlto`, `--thinlto-cache-dir`, `--target-cpu`, `--target-features`, `--tune-cpu`). Default `--emit=ll` writes textual `.ll` IR with zero host LLVM toolchain; `--emit=o|bc|asm` and `--asm` invoke discovered LLVM 18+ `clang` via `compile.fab` and fail closed on missing, unsupported, or failing toolchains (`llvm_toolchain_*`, exits `69`/`70`).)*

### 2.2 Live Rust files, symbols, and current behavior

| File & location | Symbol(s) | Current behavior & exact gap for `-t llvm` |
| --- | --- | --- |
| `crates/faber-emitter-protocol/src/discovery.rs:121-141` | `canonical_external_target` | Maps aliases for `stablehlo`, `sexp`, `wgsl`, `wasm`, and `ts`; passes `"isa"`, `"wasm32"`, and `"llvm"` through verbatim. No alias needed for `llvm`. |
| `crates/faber-emitter-protocol/src/lib.rs:986-1005` | `safe_extension`, `Capabilities::build_extension` | Validates `output_extension` as a safe path segment (`"ll"` passes). |
| `crates/faber-emitter-protocol/src/lib.rs:1226-1231` | `Capabilities::is_host_linked_object_emitter` | Returns `self.output_extension == "o" && !self.supports_build && !self.distinct_build_verb && self.input_tiers.iter().any(\|req\| req.tier == Tier::Lir)`. Returns `false` for `llvm` because `llvm` advertises `"output_extension": "ll"`. |
| `crates/faber-emitter-protocol/src/lib.rs:1240-1270` | `Capabilities::check_host_run` | Admits host-managed run when `is_host_linked_object_emitter()` is true even if `supports_run` is `false`; otherwise restricts to `"go" \| "swift" \| "python"` with `distinct_build_verb`. |
| `crates/faber-emitter-protocol/src/lib.rs:1300-1365` | `Capabilities::check_dispatch_negotiated` | For `build: true`, requires `self.supports_build \|\| self.is_host_linked_object_emitter()`. Currently rejects `faber build -t llvm` with `UNAVAILABLE` (`"plugin `llvm` does not support build"`). |
| `crates/faber-emitter-protocol/src/lib.rs:1938-1997` | `unsupported_emission`, `render_plugin_stderr`, `plugin_exit_failure_status` | Renders structured JSON refusal records from plugin stderr and preserves plugin failure exit statuses without fallback. |
| `crates/faber/src/commands/mod.rs:581-656` | `dispatch` (`Command::Build`) | Parses `args.target` via `FaberCliTarget::from_str`; unknown spellings call `emitter_plugin::dispatch_build(&args, ir_cache_mode)`. Implicit manifest-target fallback (`manifest_declared_build_target`) only handles built-in `Target` variants (and `stablehlo`). |
| `crates/faber/src/commands/mod.rs:882` | `dispatch` (`Command::Emit`) | Hard-codes `if args.asm && args.target != "isa"` (exits `USAGE`). Must allow `canonical_external_target(&args.target) == "llvm"` as well. Unknown target spellings route to `emitter_plugin::dispatch_emit(&args, ir_cache_mode)`. |
| `crates/faber/src/commands/emitter_plugin_validate.rs:52-56` | `validate_emit_args` | Refuses `--locale` unless `matches!(canonical_external_target(target), "isa" \| "wasm32")`. Must add `"llvm"`. |
| `crates/faber/src/commands/emitter_plugin_validate.rs:94-156` | `validate_build_args` | Hard-codes `is_isa_build` and `is_lir_wasm_build`. Refuses `--release` and `--linker` unless `is_isa_build`, and refuses `--locale` unless `is_isa_build \|\| is_lir_wasm_build`. Must add `is_llvm_build`. |
| `crates/faber/src/commands/emitter_plugin.rs:138-153` | `document_has_main_entry` | Parses `+++ sexp lir` via `radix_lir::sexp::decode_with_header` and checks `entry.kind == radix_lir::EntryKind::Main`; defaults to `true` when unavailable or unparseable. |
| `crates/faber/src/commands/emitter_plugin.rs:412-436` | `prepare_external_tier` | Special-cases `canonical_external_target(target) == "wasm32" && tier == Tier::Lir` to call `emit_lir::prepare_sealed_lir_program(..., true)` directly; all other targets spawn `faber emit --target lir` via `spawn_prepare`. |
| `crates/faber/src/commands/emitter_plugin.rs:1597-1603` | `emit_with_artifact` (`--asm` guard) | Refuses `asm && (target != "isa" \|\| build_dir.is_some() \|\| cache \|\| with_tests)`. Must allow `target == "llvm"` alongside `"isa"`. |
| `crates/faber/src/commands/emitter_plugin.rs:1657-1677` | `emit_with_artifact` (`host_isa_triple`) | Computes `host_isa_target_triple()` only when `build_dir.is_some() && caps.is_host_linked_object_emitter()`. Never computes `--arch` or `--opt` on `faber emit`. |
| `crates/faber/src/commands/emitter_plugin.rs:1822` | `emit_with_artifact` (`build_output`) | When `host_isa_triple.is_some()`, sets `build_stem` and omits appending `output_extension` to the executable path so `clif_build.rs` owns `{stem}.o`/`.obj` and executable naming. |
| `crates/faber/src/commands/emitter_plugin.rs:2883-2937` | `emit_with_artifact` (subprocess arg building) | Pushes `"--emit=asm"` when `asm` is true for `"llvm"` (bare `"--asm"` only for non-`"llvm"` targets such as `"isa"`). For `"llvm"` when `host_isa_triple.is_some()`, pushes `--emit=o` (or `--emit=bc --thinlto --cgu-count=… --out-dir …`), `--arch <triple>`, `--opt <tier>`, and `--token-{true,false,none,tuple}=…` via `resolve_llvm_display_tokens` (`:1587`, `:2906-2910`); when `host_isa_triple.is_none()` with `[target.llvm]`, forwards configured `arch`/`opt`; when `!llvm_home_set`, forwards `--llvm-dir` / `--clang` (`:2922-2930`). For non-`"llvm"` (`isa`) when `host_isa_triple.is_some()`, pushes `--arch <triple>` and `--opt <basic\|none>` without `--token-*`. |
| `crates/faber/src/commands/emitter_plugin.rs:2898-2936` | `emit_with_artifact` (host linking) | Computes `has_main_entry` from `SealedPreparedIr::Lir(program)` or `document_has_main_entry(&document)`, then calls `faber_cli::package::link_isa_executable_with_entry_and_linker(&stdout, dir, stem, triple, has_main_entry, super::experimental_bfab::isa_linker(input).as_deref())`. |
| `crates/faber/src/commands/emitter_plugin.rs:3245-3246` | `dispatch_build` | Calls `super::experimental_bfab::set_isa_linker(args.linker.as_deref())` before `external_build_with_options`. |
| `crates/faber/src/commands/experimental_bfab.rs:20-31` | `set_isa_linker`, `isa_linker` | Stores CLI `--linker` in process-global `ISA_LINKER_OVERRIDE`; `isa_linker` calls `faber_cli::package::resolve_clif_linker(cli.as_deref(), Path::new(input))`, which checks only `[target.clif] linker`. |
| `crates/faber/src/commands/run.rs:76-84, 160-198` | `cmd_run` | Dispatches external run only for closed `RunTarget` variants: `Go`, `Swift`, `Python`, `Isa`. |
| `crates/faber/src/cli_surface.rs:539-560` | `RunTarget` | Closed clap enum (`Interpreter`, `Go`, `Swift`, `Python`, `Isa`, `ClifJit`). No `Llvm` variant. |
| `crates/faber/src/cli/emit.rs:67-90` | `EmitArgs` | Has `target: String` (`-t`/`--target`) and `asm: bool` (`--asm`); no `--arch`, `--opt`, `--llvm-dir`, or `--clang` flags yet. |
| `crates/faber/src/cli_surface.rs:331-396` | `BuildArgs` | Has `target`, `out_dir`, `release`, `linker`, `source`, `routing`, `library`, `no_ir_cache`; no `--opt`, `--llvm-dir`, or `--clang` flags yet. |
| `crates/faber/src/package/mod.rs:128-137` | `host_target_triple` | Supports 6 triples: `aarch64-apple-darwin`, `x86_64-apple-darwin`, `aarch64-unknown-linux-gnu`, `x86_64-unknown-linux-gnu`, `x86_64-pc-windows-msvc`, `aarch64-pc-windows-msvc`. |
| `crates/faber/src/package/clif_build.rs:207-227` | `ISA_ENTRY_TRAMPOLINE_C`, `ISA_NO_ENTRY_TRAMPOLINE_C` | Minimal C startup trampolines linking `main` to `__faber_program_entry_v1` (or printing error and returning `70`). |
| `crates/faber/src/package/clif_build.rs:230-248` | `NativeLinkRequest` | Carries `object`, `out_dir`, `stem`, `target_triple`, `validate_object`, `entry_trampoline_c`, `runtime_archive_override`, `linker_override`. |
| `crates/faber/src/package/clif_build.rs:324-394` | `select_linker`, `link_args_for_triple_with_trampoline` | Platform linker selection (`cc` on Unix; `link.exe` → `lld-link.exe` → `lld-link` on Windows MSVC) and exact flags (macOS, Linux, Windows). |
| `crates/faber/src/package/clif_build.rs:417-437` | `isa_target_triple_for_host`, `host_isa_target_triple` | Only admits `aarch64-apple-darwin` and `x86_64-unknown-linux-gnu`. Fails closed with `isa_unsupported_host_triple` on `aarch64-unknown-linux-gnu`, `x86_64-pc-windows-msvc`, and `riscv64-unknown-linux-gnu`. |
| `crates/faber/src/package/clif_build.rs:460-559` | `validate_object_for_triple` | Only validates Mach-O ARM64 (`MH_MAGIC_64` / `CPU_TYPE_ARM64` / `MH_OBJECT`) and ELF64 x86-64 (`ELFCLASS64` / `ELFDATA2LSB` / `ET_REL` / `EM_X86_64`). **Gap:** Missing validation arms for `aarch64-unknown-linux-gnu`, `riscv64-unknown-linux-gnu`, and `x86_64-pc-windows-msvc` COFF. |
| `crates/faber/src/package/clif_build.rs:784-925, 1028-1087` | `link_native_object`, `link_isa_executable*` | Stages `libfaber_rt_clif-*.a` / `faber_rt_clif-*.lib` (plus `libfaber_std_clif` when embedded), writes `{stem}.o`/`.obj`, writes temp `.faber-entry-*.c` trampoline, runs linker, returns executable path. |
| `crates/faber/src/package/manifest.rs:1077-1099` | `resolve_clif_linker` | Resolves CLI `--linker` > `[target.clif] linker` > `None`. |
| `crates/faber/src/package/manifest.rs:1443-1522` | `validate_dependencies_and_dispatch` | Rejects `linker` on any target other than `"clif"` with `invalid_target_linker`. |
| `crates/radix-program/src/manifest.rs:267-319` | `ManifestTarget` | `#[derive(Debug, Default, Deserialize)] #[serde(default, deny_unknown_fields)]`. Already has `linker: Option<String>` (`:318`), `arch: Option<String>` (`:314`), `os: Option<String>` (`:310`), `flags: Vec<String>` (`:302`). Has no `opt`, `llvm_dir`, `clang`, `cgu_count`, or `thinlto`. |
| `crates/radix-program/src/manifest.rs:564-582` | `validate_target_tables` | Allows only `"wasm"` and `Target::from_spelling(key).is_some_and(is_manifest_build_target)`. **Gap:** Rejects `[target.llvm]` (and `[target.isa]`, `[target.wasm32]`) with `package_target_table_unknown`. |
| `crates/faber-emitter-api/src/lib.rs:42-112` | `OptMode`, `OutputFormat`, `EmitterOptions` | `OptMode` only has `None` / `Basic`; `OutputFormat` has no `LlvmAsm` / `LlvmObject`; `EmitterOptions` has no display-token or LLVM toolchain fields (only relevant if an in-process LLVM emitter is registered later). |

### 2.3 Key audit findings that shape `#2441` (3c)

1. **`--token-*` forwarding in `emitter_plugin.rs`:** `emitters/isa/src/main.fab` and `emitters/llvm/src/main.fab` both parse `--token-true`, `--token-false`, `--token-none`, and `--token-tuple`. `crates/faber/src/commands/emitter_plugin.rs` forwards `--token-true=…`, `--token-false=…`, `--token-none=…`, and `--token-tuple=…` resolved via `resolve_llvm_display_tokens` (`:1587`, `:2906-2910`) on the host-linked `llvm` object build path (while the non-`llvm` `isa` path still omits `--token-*`).
2. **`output_extension: "ll"` vs `is_host_linked_object_emitter()`.** Because `faber-emit-llvm` must keep `"output_extension": "ll"` so `faber emit -t llvm` outputs textual `.ll` with zero host LLVM toolchain, `is_host_linked_object_emitter()` (`output_extension == "o"`) cannot recognize `llvm` as-is.
3. **`--asm` vs `--emit=asm` in Rust `emitter_plugin.rs`:** `emitter_plugin.rs` forwards `"--emit=asm"` for `llvm` (while `emitters/llvm/src/main.fab` also accepts `--asm` directly as an alias for `--emit=asm`).
4. **`clif_build.rs` object validation covers only 2 of the 5 LLVM triples.** `validate_object_for_triple` and `host_isa_target_triple` do not yet cover `aarch64-unknown-linux-gnu`, `x86_64-pc-windows-msvc`, or `riscv64-unknown-linux-gnu` (even though `emitters/llvm/src/target.fab` and `package::host_target_triple` cover more).
5. **`[target.llvm]` is rejected by `validate_target_tables` today.** `validate_target_tables` must explicitly admit `"llvm"` without adding `Llvm` to `Target::ALL`.
6. **`--llvm-dir` and `--clang` flags in `emitters/llvm/src/main.fab`:** `emitters/llvm/src/main.fab` declares `--llvm-dir <path>` / `--llvm-dir=<path>` and `--clang <path>` / `--clang=<path>` (`parse_toolchain_flag`, wired into `toolchain.DiscoveryConfig` via `compile.fab` for non-`ll` modes and ignored on `--emit=ll`), matching `faber` CLI/`[target.llvm]` forwarding when `LLVM_HOME` is unset.

## 3. Exact `emit` / `build` / `run` routing contract for `-t llvm`

### 3.1 `faber emit -t llvm` (default textual `.ll`, zero host LLVM)

- **Plugin invocation:**
  ```text
  faber-emit-llvm emit [--arch <triple>] [--opt <tier>] [--llvm-dir <dir>] [--clang <path>]
  ```
  The prepared `+++ sexp lir` document (canonical `(format 1) (requires (...))` or legacy `(schema 1)`, matching negotiated `input_tiers`) is streamed on `stdin`. Output bytes go to stdout or `-o <path>`.
- **Default artifact:** Textual LLVM 18+ opaque-pointer `.ll` IR. Honors `"output_extension": "ll"` from capabilities. Requires **zero host LLVM installation**.
- **`--emit` flag omission:** Omitting `--emit` defaults to `--emit=ll` inside `faber-emit-llvm` (`emitters/llvm/src/main.fab:45`).
- **`--arch` forwarding:** Forward `--arch <triple>` only when explicitly requested (or leave omitted for target-neutral preview unless a host/manifest target is configured).
- **`--opt` forwarding:** Forward `--opt <tier>` only when explicitly set by CLI or `[target.llvm].opt` (valid values: `none`, `basic`, `O2`, `O3`). Default `"none"`.
- **`--llvm-dir` / `--clang` forwarding:** Pass through only when resolved via CLI > `[target.llvm]` (note: `LLVM_HOME` is read directly by `faber-emit-llvm/src/toolchain.fab:494` so `faber` does not convert `LLVM_HOME` into an explicit override flag, which would otherwise shadow `override_clang`/`override_bin_dir` semantics — see §4.2). For `--emit=ll`, `faber-emit-llvm` never invokes toolchain discovery, so passing `--llvm-dir`/`--clang` must remain a harmless no-op when emitting `.ll`.
- **Single-file and package inputs:** `supports_package: true` routes whole-program LIR packages through the existing `whole_program_lir_package` path (`emitter_plugin.rs:1862`), identical to `isa` and `wasm32`.
- **`--locale`:** Allowed in `validate_emit_args` for `canonical_external_target(target) == "llvm"`.

### 3.2 `faber emit -t llvm --asm` (assembly text, LLVM 18+)

- **Guards:**
  - `crates/faber/src/commands/mod.rs:882`: allow `matches!(canonical_external_target(&args.target), "isa" | "llvm")`.
  - `crates/faber/src/commands/emitter_plugin.rs:1598`: allow `matches!(target, "isa" | "llvm")` (still forbidding `build_dir.is_some()`, `cache`, `with_tests`, `emit_library`).
- **Flag translation:** For `target == "llvm" && asm`, push `"--emit=asm"` instead of `"--asm"` (preserving `"--asm"` unchanged for `"isa"`).
- **Preconditions:** Produces textual `.s` assembly; requires LLVM 18+ inside `faber-emit-llvm`. If LLVM is absent, below 18, Apple-packaged, or mismatched, `faber-emit-llvm` emits a protocol-v1 JSON refusal on stderr (`llvm_toolchain_missing`, `llvm_toolchain_version_unsupported`, `llvm_toolchain_version_mismatch`, exit `69`) and `faber` propagates it fail-closed with zero fallback.

### 3.3 `faber build -t llvm` (host-linked native executable)

- **Plugin invocation:**
  ```text
  faber-emit-llvm emit --emit=o --arch <triple> --opt <tier> \
    --token-true <t> --token-false <f> --token-none <n> --token-tuple <u> \
    [--llvm-dir <dir>] [--clang <path>]
  ```
  `faber` streams the `+++ sexp lir` document on `stdin` and captures the relocatable object bytes from `stdout`.
- **Interaction between `output_extension: "ll"` and `.o` / `.obj` staging:**
  - `emitters/llvm/src/main.fab` **keeps `"output_extension": "ll"`** so `faber emit -t llvm` and `faber targets` accurately advertise textual `.ll` as the default artifact.
  - Introduce a helper on `emitter_plugin.rs` (or `Capabilities`) separating **host-linked object build eligibility** from `output_extension == "o"`:
    - `isa`: unchanged (`output_extension == "o" && !supports_build && !distinct_build_verb && has_lir_tier`).
    - `llvm`: opt-in route enabled when `canonical_external_target(target) == "llvm" && !distinct_build_verb && input_tiers.iter().any(|r| r.tier == Tier::Lir)`.
    - Note: keeping this predicate scoped avoids bumping protocol version `1` or changing `Capabilities` JSON fields required by existing `faber-emit-llvm` tests (`emitters/llvm/src/main.fab:315-333`).
  - During `build`, because `host_link_triple.is_some()`, `emitter_plugin.rs:1822` sets `build_stem` and does **not** append `.ll` to the final executable name.
  - The raw stdout bytes returned by `faber-emit-llvm emit --emit=o` are passed straight to `clif_build.rs::link_native_object` (`NativeLinkRequest`), which writes them to `{out_dir}/{stem}.o` (Unix) or `{out_dir}/{stem}.obj` (Windows MSVC) via `object_file_name(triple, stem)` (`clif_build.rs:300-307`).
- **Optimization tier mapping on `build`:**
  - Precedence: explicit `--opt` CLI flag (if added in 3c or later) > explicit CLI `--release` (maps to `"O2"`) > `[target.llvm].opt` > default `"none"`.
  - Without `--opt` on `BuildArgs`: passing `--release` selects `"O2"`; omitting `--release` uses `[target.llvm].opt` when set (allowing `"O3"` or `"basic"` via manifest), else `"none"`.
  - Never emit `"O0"` or `"O1"` (rejected by `validate_opt_level` in `emitters/llvm/src/main.fab:65-69`).
- **Display token forwarding (`--token-*`):**
  - Resolve `DisplayTokens` for the input's effective reader locale (`args.source.locale` → manifest `[locale] locale` → source frontmatter → default `"en"`).
  - Always pass `--token-true=<v>`, `--token-false=<v>`, `--token-none=<v>`, `--token-tuple=<v>` (using `=` form so empty `--token-none=` parses cleanly per `emitters/llvm/src/main.fab:158-161` and values starting with `-` are not mistaken for flags).
  - Note: in `emitters/llvm/src/main.fab:134-169`, `--token-*` accepts both space and `=` forms; the `=` form prevents any ambiguity with flag parsing.
- **How `has_main_entry` is determined:**
  - Reuse the exact live mechanism in `emitter_plugin.rs:2898-2913`:
    1. When `sealed_ir` is `Some(SealedPreparedIr::Lir(program))`, check `program.entries.iter().any(|entry| entry.kind == radix_lir::EntryKind::Main)`.
    2. Otherwise, call `document_has_main_entry(&document)` (`emitter_plugin.rs:138-153`), which decodes the `+++ sexp lir` section and checks `EntryKind::Main` (defaulting to `true` only if decode fails).
  - `has_main_entry == true` → `ISA_ENTRY_TRAMPOLINE_C` (`clif_build.rs:207-218`), invoking `__faber_rt_v1_main(argc, argv, __faber_program_entry_v1)`.
  - `has_main_entry == false` → `ISA_NO_ENTRY_TRAMPOLINE_C` (`clif_build.rs:222-227`), printing `"error: no entry function in MIR program\n"` to stderr and returning exit `70`.
  - No runtime fork: `libfaber_rt_clif.a` / `faber_rt_clif.lib` (and `libfaber_std_clif` when embedded for the triple) are staged and linked by `clif_build.rs::link_native_object` unchanged.
- **Host triple selection & platform link flags:**
  - Select the target triple via `package::host_target_triple(ARCH, OS)` (`crates/faber/src/package/mod.rs:128-137`) intersected with the 5 triples supported by `emitters/llvm/src/target.fab` (`aarch64-apple-darwin`, `aarch64-unknown-linux-gnu`, `riscv64-unknown-linux-gnu`, `x86_64-pc-windows-msvc`, `x86_64-unknown-linux-gnu`). Unsupported host triples (e.g. `x86_64-apple-darwin`, `aarch64-pc-windows-msvc`) fail closed with `UNAVAILABLE` and a named issue before spawning the plugin.
  - Extend `clif_build.rs::validate_object_for_triple` (`:460-559`) before enabling Linux ARM64, RV64, or Windows MSVC builds:
    - `aarch64-unknown-linux-gnu`: ELF64 LE `ET_REL`, `EM_AARCH64` (`183`).
    - `riscv64-unknown-linux-gnu`: ELF64 LE `ET_REL`, `EM_RISCV` (`243`).
    - `x86_64-pc-windows-msvc`: COFF `IMAGE_FILE_MACHINE_AMD64` (`0x8664`), non-zero section count, valid header bounds.
  - Platform linker flags already implemented in `clif_build.rs::link_args_for_triple_with_trampoline` (`:346-394`) are reused verbatim:
    - **macOS (`-apple-darwin`):** `<linker>` (default `cc`), `<trampoline.c> <stem>.o <libfaber_rt_clif.a> -Wl,-dead_strip -framework Security -framework CoreFoundation -o <stem>`.
    - **Linux (`-unknown-linux-gnu`):** `<linker>` (default `cc`), `<trampoline.c> <stem>.o <libfaber_rt_clif.a> -Wl,--gc-sections -lm -ldl -lpthread -o <stem>`.
    - **Windows MSVC (`-pc-windows-msvc`):** `<linker>` (default `link.exe`, falling back to `lld-link.exe` / `lld-link` on `PATH`), `/NOLOGO /OPT:REF /SUBSYSTEM:CONSOLE /STACK:16777216 /OUT:<stem>.exe <trampoline.c> <stem>.obj <faber_rt_clif.lib>` + `WINDOWS_MSVC_LINK_LIBS` (`clif_build.rs:256-272`). Output filename gets `.exe` via `executable_file_name(triple, stem)` (`clif_build.rs:309-319`).
  - **Linker override resolution for `llvm`:** `--linker` > `[target.llvm].linker` > `[target.clif].linker` > platform default (see §4.2).
  - **Important note on `link_args_for_triple_with_trampoline` for Windows:** compiling `.faber-entry-*.c` requires a C compiler driver or precompiled trampoline object when invoking `link.exe` / `lld-link` directly (same existing contract as `isa` / `clif_build.rs`; verify on Windows when bringing up Win64 MSVC in Phase 3).
- **Note on `prepare_external_tier`:** `wasm32` uses a direct in-process `emit_lir::prepare_sealed_lir_program` shortcut (`emitter_plugin.rs:418-431`). `llvm` works out of the box via `spawn_prepare` (and can optionally adopt `prepare_sealed_lir_program(..., false)` later for speed if measured worthwhile; `is_narrow_ptr_triple` stays `false` for `llvm`).

### 3.4 `faber run -t llvm` (deferred / refused in Phase 3b–3c)

- **`faber run -t llvm` stays refused** in Phase 3b and 3c:
  - `faber-emit-llvm` keeps `"supports_run": false`.
  - `RunTarget` (`crates/faber/src/cli_surface.rs:539-560`) is **not** expanded with an `Llvm` variant in 3c; clap rejects `faber run -t llvm` with a usage error listing valid run targets (`go`, `swift`, `python`, `isa`, `clif-jit`).
  - **Why not mirror `isa` immediately?** `isa` gets `faber run -t isa` only because `RunTarget::Isa` is compiled into clap AND `check_host_run()` accepts `is_host_linked_object_emitter()`. Keeping `llvm` out of `RunTarget` keeps 3c tightly scoped to `emit` and `build`, avoids changing `faber run` surface before Phase 3 compiled emission (`#2439`) lands and passes end-to-end parity tests, and honors the operator-gated boundary in §1.
- **Future operator-gated enablement:** Once `faber build -t llvm` passes full corpus parity, adding `RunTarget::Llvm` is a 4-line follow-up in `cli_surface.rs`, `commands/run.rs` (match arms), and `emitter_plugin.rs` (`dispatch_external_run` label).

### 3.5 Fail-closed error and refusal behavior

Every failure mode exits cleanly with zero output published and **zero silent fallback** to `clif`, `isa`, or `clif-jit`:

| Failure condition | Exit status | Mechanism |
| --- | --- | --- |
| `faber-emit-llvm` binary absent from `~/.faber/emitters` and `PATH` | `69` (`UNAVAILABLE`) | `emitter_plugin::discover("llvm")` returns error (`emitter_plugin.rs:1604-1605`). |
| Malformed/incompatible `capabilities` JSON or protocol major ≠ 1 | `65` / `78` (`DATA_ERROR` / `CONFIG`) | `emitter_plugin::capabilities` / `Capabilities::validate`. |
| Program requires an LIR `Feature` absent from `input_tiers[0].features` | `2` / `69` (coded diagnostic) | `check_canonical_lir_document_features` (`emitter_plugin.rs:156-195`). |
| `faber-emit-llvm` writes protocol-v1 JSON refusal to stderr and exits nonzero | Preserved plugin exit code (`2`, `64`, `65`, `69`, `70`) | `render_plugin_stderr(&stderr)` + `plugin_exit_failure_status(exit_code)` (`emitter_plugin.rs:2805-2815`). |
| Plugin emits malformed stdout (non-Mach-O/ELF/COFF or wrong arch) on `build` | `65` / coded diagnostic | `clif_build::validate_object_for_triple` rejects bytes **before** writing `{stem}.o` or invoking linker (`clif_build.rs:784-787`). |
| Host triple unsupported for `build -t llvm` | `69` (`UNAVAILABLE`) | Fails before spawning `faber-emit-llvm`. |
| Linker missing or returns nonzero | `65` / `69` (`clif_link_failed`) | Returned directly from `clif_build::link_native_object`. |
| `[target.llvm]` invalid key or invalid `opt` / `cgu_count` / blank path | `65` (`DATA_ERROR`) | Rejected at manifest load/validation in `validate_manifest` / `validate_dependencies_and_dispatch`. |
| `faber emit -t llvm` / `build -t llvm` with unsupported CLI flags (`--format`, `--linter`, `--threads`, `--no-package`, `--safe`, `--deterministic`, etc.) | `64` (`USAGE`) or `69` (`UNAVAILABLE`) | Rejected by `validate_emit_args` / `validate_build_args`. |

## 4. `[target.llvm]` manifest schema and precedence

### 4.1 Schema in `faber.toml`

Add optional LLVM fields to `ManifestTarget` (`crates/radix-program/src/manifest.rs:267-319`, keeping `#[serde(default, deny_unknown_fields)]`):

```toml
[target.llvm]
# Phase 3 active settings:
opt = "O2"                       # "none" | "basic" | "O2" | "O3"
llvm_dir = "/opt/homebrew/opt/llvm/bin"  # optional LLVM bin/ directory override
clang = "/opt/homebrew/opt/llvm/bin/clang" # optional explicit clang override
linker = "/opt/homebrew/opt/llvm/bin/ld.lld" # reuses existing ManifestTarget.linker

# Phase 4 reserved hooks (validated for shape; rejected until Phase 4 unless deferred):
cgu_count = 4                    # positive integer >= 1 (llvm-incremental-thinlto.md §1)
thinlto = true                   # boolean (llvm-incremental-thinlto.md §4)
```

Validation rules:

1. **Admit `"llvm"` in `validate_target_tables`** (`crates/radix-program/src/manifest.rs:564-582`):
   Change the predicate from `*key != "wasm"` to `!matches!(key.as_str(), "wasm" | "llvm")` (and include `llvm` in the `accepted` diagnostic string). Do **not** add `Target::Llvm` to `Target::ALL`.
2. **Restrict LLVM-only keys to `[target.llvm]`** inside `validate_dependencies_and_dispatch` (`crates/faber/src/package/manifest.rs:1443-1531`), matching existing `host` (`target == "rust"`) and `linker` rules:
   - `opt`: if `Some(v)`, must be one of `"none"`, `"basic"`, `"O2"`, `"O3"` (issue `invalid_target_opt`).
   - `llvm_dir`: if `Some(v)`, must be non-blank (issue `invalid_target_llvm_dir`).
   - `clang`: if `Some(v)`, must be non-blank (issue `invalid_target_clang`).
   - `linker`: allow `target == "clif" || target == "llvm"` (update the `if target != "clif"` check at `crates/faber/src/package/manifest.rs:1509`).
   - `cgu_count`: if `Some(n)`, must satisfy `n >= 1` (`u32` or `NonZeroU32`; issue `invalid_target_cgu_count`).
   - `thinlto`: boolean `Option<bool>`.
   - Reject `opt`, `llvm_dir`, `clang`, `cgu_count`, `thinlto` when set on any table other than `[target.llvm]`.
3. **Reserved Phase 4 hook behavior:** In Phase 3c, `cgu_count` and `thinlto` are parsed and validated for type/range only; if a user sets `cgu_count > 1` or `thinlto = true` before Phase 4 implements multi-CGU ThinLTO, emit a fail-closed `not_yet` diagnostic rather than silently ignoring them.

### 4.2 Exact precedence rules

Every setting resolves strictly top-down with **no fallback after a higher-priority source is selected and fails**:

| Setting | Priority 1 (highest) | Priority 2 | Priority 3 | Priority 4 (default) |
| --- | --- | --- | --- | --- |
| Optimization tier (`--opt`) | Explicit CLI `--opt` (when present; else `--release` → `"O2"`) | *(none)* | `[target.llvm].opt` | `"none"` |
| LLVM toolchain location | Explicit CLI `--clang` / `--llvm-dir` (forwarded to plugin) | `LLVM_HOME` env var (read directly by `toolchain.fab`) | `[target.llvm].clang` / `[target.llvm].llvm_dir` (forwarded **only when `LLVM_HOME` is unset**) | Sibling-preferring `PATH` search inside `toolchain.fab` |
| Native linker (`clif_build.rs`) | Explicit CLI `--linker` | *(none)* | `[target.llvm].linker` (then `[target.clif].linker` if unset) | Platform default (`cc` / `link.exe` → `lld-link`) |
| Target triple (`--arch`) | Explicit CLI `--arch` (future) or host triple on `build` | *(none)* | `[target.llvm].arch` | Neutral (no header) on `emit`; `host_target_triple` on `build` |

> **Subtle interaction with `emitters/llvm/src/toolchain.fab:302-328`:** `plan_discovery` enforces `override_clang` → `override_bin_dir` → `LLVM_HOME/bin` → `PATH`. Therefore, if `LLVM_HOME` is present in the environment (even if empty — empty `LLVM_HOME` intentionally fails closed per `toolchain.fab:313`), `faber` **must not** forward `[target.llvm].clang` or `[target.llvm].llvm_dir` as CLI overrides, or the manifest would wrongly beat `LLVM_HOME`! Only forward manifest `clang`/`llvm_dir` when `std::env::var_os("LLVM_HOME").is_none()` and no explicit CLI flag was given.

## 5. Exact touchpoint checklist for `#2441` (3c)

Keep `#2441` minimal and focused — touch only these files:

1. **`emitters/llvm/src/main.fab`** (coordinate with `#2439`):
   - Add `--llvm-dir <dir>` / `--llvm-dir=<dir>` and `--clang <path>` / `--clang=<path>` to `EmitArgs` and `parse_one_emit_arg` (wired into `toolchain.DiscoveryConfig` for non-`ll` modes; ignored on `emit --emit=ll`).
   - Keep `"output_extension": "ll"`, `"supports_build": false`, and `"supports_run": false` unchanged.
2. **`crates/radix-program/src/manifest.rs`**:
   - Add `opt: Option<String>`, `llvm_dir: Option<String>`, `clang: Option<String>`, `cgu_count: Option<u32>`, and `thinlto: Option<bool>` to `ManifestTarget` (`:267-319`).
   - Update `validate_target_tables` (`:564-582`) to accept `"llvm"` alongside `"wasm"`.
3. **`crates/faber/src/package/manifest.rs`**:
   - Add `resolve_llvm_target_config(input_path: &Path)` helper and extend/add `resolve_llvm_linker(cli_linker: Option<&Path>, input_path: &Path)` (`--linker` > `[target.llvm].linker` > `[target.clif].linker`).
   - Update `validate_dependencies_and_dispatch` (`:1443-1531`) to allow `linker` on `"llvm"` and validate `opt`, `llvm_dir`, `clang`, `cgu_count`, `thinlto` exclusively on `[target.llvm]`.
4. **`crates/faber/src/package/clif_build.rs`**:
   - Add `host_llvm_target_triple()` (wrapping `super::host_target_triple` intersected with the 5 LLVM triples, returning `llvm_unsupported_host_triple` otherwise).
   - Extend `validate_object_for_triple` (`:460-559`) for `aarch64-unknown-linux-gnu` (`EM_AARCH64`), `riscv64-unknown-linux-gnu` (`EM_RISCV`), and `x86_64-pc-windows-msvc` (COFF `0x8664`).
   - Leave `ISA_ENTRY_TRAMPOLINE_C`, `ISA_NO_ENTRY_TRAMPOLINE_C`, `NativeLinkRequest`, `link_native_object`, and `link_args_for_triple_with_trampoline` unchanged.
5. **`crates/faber/src/commands/mod.rs`**:
   - Line `:882`: change `if args.asm && args.target != "isa"` to `if args.asm && !matches!(emitter_plugin::canonical_external_target(&args.target), "isa" | "llvm")`.
6. **`crates/faber/src/commands/emitter_plugin_validate.rs`**:
   - Line `:53`: allow `"llvm"` in `--locale` check (`matches!(canonical_external_target(target), "isa" | "wasm32" | "llvm")`).
   - Lines `:104-119`: add `is_llvm_build` alongside `is_isa_build` and `is_lir_wasm_build` so `--release`, `--linker`, and `--locale` are accepted for `build -t llvm`.
7. **`crates/faber/src/commands/emitter_plugin.rs`**:
   - Add a local predicate `is_host_linked_for_target(caps: &Capabilities, target: &str) -> bool` returning `caps.is_host_linked_object_emitter() || (target == "llvm" && !caps.distinct_build_verb && caps.input_tiers.iter().any(|r| r.tier == Tier::Lir))`.
   - Use it in the `build` dispatch gate (or pass `target` into a sibling helper alongside `check_dispatch_negotiated` so `faber-emit-llvm`'s `output_extension: "ll"` is admitted for `build`).
   - Line `:1598`: allow `asm` for `target == "llvm"` alongside `"isa"`.
   - Line `:1657`: resolve `host_llvm_target_triple()` for `build -t llvm` and keep `host_isa_target_triple()` unchanged for `isa`.
   - Lines `:2706-2715`:
     - When `target == "llvm" && asm`: push `"--emit=asm"` (never `"--asm"`).
     - When `target == "llvm" && build_dir.is_some()`: push `"--emit=o"`, `"--arch"`, `<triple>`, `"--opt"`, `<tier>`, and `--token-{true,false,none,tuple}=<value>` resolved from the input's effective locale pack.
     - Forward `--llvm-dir` / `--clang` from `[target.llvm]` only when `std::env::var_os("LLVM_HOME").is_none()`.
   - Line `:2914`: pass `resolve_llvm_linker` when `target == "llvm"`, keeping `isa_linker` unchanged for `"isa"`.
   - Keep `build_dir` executable naming free of `.ll` suffix (already handled when `host_isa_triple.is_some()` at `:1822`).
8. **`crates/faber/src/commands/emitter_plugin_test.rs`** (+ manifest & `clif_build` tests):
   - Add the mock-plugin test suite specified in §6.

Files **explicitly NOT modified** in `#2441`: `crates/radix-target/src/lib.rs`, `crates/faber/src/cli_surface.rs` (`RunTarget`), `crates/faber/src/commands/run.rs`, `crates/faber/src/commands/targets.rs`, `runtime/clif/**`, and `.github/workflows/**`.

## 6. Negative and unit test plan (zero host LLVM required)

All tests reuse the existing mock-plugin harness in `crates/faber/src/commands/emitter_plugin_test.rs` (`install_mock_plugin`, `with_mock_env`, `schema_fixture`, recording `argv` + `stdin` + returning canned bytes). **Zero tests invoke real `clang`, `opt`, `llc`, or `lld`.**

### 6.1 `crates/faber/src/commands/emitter_plugin_test.rs`

1. **`llvm_capabilities_negotiates_textual_ll_default`**: Mock `faber-emit-llvm` advertising `output_extension: "ll"`, `supports_build: false`, `supports_run: false`, `input_tiers: [lir schema 1 format 1]`. Assert `emit` succeeds, receives canonical `(format 1) (requires (...))` LIR on stdin, and writes `.ll` output without requiring LLVM.
2. **`llvm_emit_asm_forwards_emit_equals_asm`**: Drive `emit` with `asm: true` for `"llvm"`. Assert mock plugin receives `emit --emit=asm` (and **never** bare `--asm`). Confirm `"isa"` still receives bare `--asm`.
3. **`llvm_build_forwards_emit_o_arch_opt_and_tokens`**: Drive `build` with mock `faber-emit-llvm` returning a valid minimal Mach-O ARM64 or ELF64 x86-64 object (matching the test host). Assert plugin argv contains `--emit=o`, `--arch <host_triple>`, `--opt <none|O2>`, and all four `--token-{true,false,none,tuple}=<value>` flags, and assert executable staging does **not** append `.ll` to the output binary name.
4. **`llvm_build_non_english_locale_forwards_localized_tokens`**: Drive `build` with a `locale = "la"` fixture and assert `--token-true=verum`, `--token-false=falsum`, `--token-none=nihil`, `--token-tuple=iuncta` (matching `emitters/llvm/src/main.fab:344-354`).
5. **`llvm_build_target_manifest_forwards_opt_and_respects_llvm_home_precedence`**: With a `faber.toml` containing `[target.llvm]` (`opt = "O3"`, `llvm_dir = "/custom/llvm/bin"`, `clang = "/custom/clang"`):
   - When `LLVM_HOME` is unset: mock receives `--opt O3`, `--llvm-dir /custom/llvm/bin`, `--clang /custom/clang`.
   - When `LLVM_HOME` is set (including empty string `""`): mock receives `--opt O3` and **does not** receive `--llvm-dir` or `--clang` (letting `toolchain.fab` honor `LLVM_HOME` fail-closed).
   - When `--release` is set: `--release` overrides manifest `opt` to `"O2"`.
6. **`llvm_build_missing_entry_uses_no_entry_trampoline`**: Verify LIR without `EntryKind::Main` yields `has_main_entry == false` (routing to `ISA_NO_ENTRY_TRAMPOLINE_C`).
7. **`llvm_missing_plugin_fails_closed_without_fallback`**: Run `emit` and `build` with `"llvm"` and an empty `PATH` / `HOME`. Assert `Err(failure)` with `status == faber_cli::exit_status::UNAVAILABLE` and message naming `faber-emit-llvm` — no fallback to `clif` or `isa`.
8. **`llvm_refusal_json_propagates_exit_code_and_message`**: Mock `faber-emit-llvm` emitting a protocol-v1 `llvm_toolchain_missing` JSON refusal on stderr with exit `69` (and a `llvm_narrow_ptr_unsupported` refusal with exit `2`). Assert `Failure.status` matches the plugin exit code and zero output file is created.
9. **`llvm_build_rejects_corrupt_or_wrong_arch_object_before_linking`**: Mock `faber-emit-llvm` returning non-object bytes (or ELF on macOS / Mach-O on Linux). Assert `clif_build::validate_object_for_triple` fails before writing `{stem}.o` or invoking any linker.

### 6.2 Manifest and object-validator unit tests

- `crates/faber/src/package/manifest_test.rs`:
  - `[target.llvm]` parses valid `opt`, `llvm_dir`, `clang`, `linker`, `cgu_count`, `thinlto`.
  - Unknown field under `[target.llvm]` fails closed (`deny_unknown_fields`).
  - Invalid `opt = "O9"`, blank `llvm_dir = "  "`, blank `clang = ""`, or `cgu_count = 0` fails with named issue codes.
  - Setting `opt`, `llvm_dir`, `clang`, `cgu_count`, or `thinlto` under `[target.rust]` or `[target.clif]` fails closed.
  - Setting `linker` under `[target.llvm]` succeeds; setting `linker` under `[target.rust]` still fails.
  - `resolve_llvm_linker` enforces `--linker` > `[target.llvm].linker` > `[target.clif].linker`.
- `crates/faber/src/package/clif_build_test.rs`:
  - Synthetic header tests for `validate_object_for_triple` covering `aarch64-unknown-linux-gnu` (`EM_AARCH64`), `riscv64-unknown-linux-gnu` (`EM_RISCV`), and `x86_64-pc-windows-msvc` (COFF `0x8664`), plus mismatch/truncation rejection.
