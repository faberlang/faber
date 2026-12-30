# `faber-emit-wgsl`

Pure-Faber external emitter plugin for [Faber](https://github.com/faberlang/faber) that consumes canonical `+++ sexp hir` (schema `175`, via `norma:hir/envelope`) and emits standards-compliant WebGPU Shading Language (`.wgsl`) modules.

## Building

```bash
faber check --lower --deny-warnings emitters/wgsl/src/main.fab
faber build --target clif emitters/wgsl/src/main.fab -o build-wgsl
```

Place `faber-emit-wgsl` on `PATH` and verify discovery:

```bash
faber targets | grep wgsl
faber emit --target wgsl path/to/shader.fab
faber emit --target wgsl-text path/to/shader.fab
```

## Supported Subset & Fail-Closed Guarantees (HIR Path)

- Scalar types: `i32`, `u32`, `f32`, `bool`, and `void`.
- User-defined `struct` (`class`) records, module constants, functions, conditionals, guarded `for` loops, and counted `for range` loops.
- Entry block emitted as `@compute @workgroup_size(1) fn main()` when the module defines `main`; helper-only modules (without `main`) emit declarations and helper functions with no `@compute` entry point.
- **Fail-closed on unsupported GPU constructs**: 64-bit integers (`int`, `i64`, `u64`), 64-bit floats (`float`, `f64`), strings, dynamic lists, host I/O, and async constructs fail closed with a structured JSON refusal on stderr and exit code `2`.

## Opt-In KIR Input Contract

This contract defines the smallest additive way to route a WGSL-target KIR document (`+++ sexp kir`, schema `1`) into `faber-emit-wgsl` alongside the existing HIR path without breaking plugin discovery, old callers, helper-only shaders, the `wgsl-text` alias, or host CLI flag meanings.

### Why `capabilities` stays HIR-only

The host external-emitter dispatcher (`crates/faber/src/commands/emitter_plugin.rs`) iterates over every entry in a plugin's advertised `input_tiers` and prepares each tier before invoking the plugin. In addition, `crates/faber-emitter-protocol/src/lib.rs` requires `kir_target` whenever `"kir"` appears in `input_tiers`, and `crates/faber/src/commands/emitter_plugin_validate.rs` rejects host `--kir-target` and `--reflection` overrides on external emit targets.

Advertising `input_tiers: ["hir", "kir"]` would therefore force unnecessary KIR lowering on every `faber emit --target wgsl` / `--target wgsl-text` call and break helper-only or HIR-only shaders that have no kernel entry point. Consequently:

- `faber-emit-wgsl capabilities` **remains unchanged**: `protocol_version: 1`, `target: "wgsl"`, `output_extension: "wgsl"`, `supports_package: false`, `supports_build: false`, `supports_run: false`, `input_tiers: ["hir"]`, `schema_versions: {"hir": 175}` (derived from `norma:hir/envelope.schema_version()`). No `"kir"` entry and no `"kir_target"` field are added to the default descriptor.
- Plugin discovery and alias normalization (`canonical_external_target("wgsl-text") == "wgsl"` in `crates/faber-emitter-protocol/src/discovery.rs`) remain unchanged.
- No target renaming or release changes are introduced.

### Explicit selection without guessing

KIR input and reflection metadata are selected strictly by explicit plugin CLI flags — never by file extension, source syntax, or sniffing `+++ sexp` section headers:

- **`--input-tier <hir|kir>`** (default: `hir`): selects the wire reader explicitly.
  - Omitting the flag or passing `--input-tier hir` consumes canonical `+++ sexp hir` and preserves existing behavior verbatim.
  - Passing `--input-tier kir` consumes canonical `+++ sexp kir` (schema `1`, target descriptor `id == "wgsl"` and `kind == "wgsl"`).
  - `--kir` is intentionally **not** reused for input selection because `faber:emitter/cli` (and the `cuda` and `metal` KIR-only plugins) already define `--kir` to mean "include KIR comments in emitted output".
- **`--json`**: selects machine-readable output containing both emitted WGSL source and dispatch/binding reflection metadata as separate fields (matching the `--json` convention in `faber:emitter/cli`, `emitters/cuda`, and `emitters/metal`). Omitting `--json` keeps stdout as plain `.wgsl` source text.
- Diagnostics and refusals always go to stderr as structured JSON; host `faber emit --target wgsl` continues to reject host `--kir-target` and `--reflection` flags.

### Concrete source-to-artifact commands

Existing HIR route (single-step via host, unchanged):

```bash
faber emit --target wgsl path/to/shader.fab
faber emit --target wgsl-text path/to/shader.fab
faber emit --target hir path/to/shader.fab | faber-emit-wgsl emit -
```

Reproducible two-step KIR route (step 1 works today; step 2 lands incrementally across `#965`–`#982`):

```bash
# Step 1 (works today): export canonical WGSL-target KIR
faber emit --library-home native -t kir --kir-target wgsl kernel.fab > kernel.kir

# Step 2 (opt-in contract target): emit plain WGSL from file or stdin
faber-emit-wgsl emit --input-tier kir kernel.kir
faber emit --library-home native -t kir --kir-target wgsl kernel.fab \
  | faber-emit-wgsl emit --input-tier kir -

# Step 2 with reflection metadata (opt-in contract target, #981-#982)
faber-emit-wgsl emit --input-tier kir --json kernel.kir
```

### File and stdin behavior

- `[path|-]`: omitting the positional path or passing `-` reads the full document from stdin; any other path reads the file verbatim.
- Both file and stdin routes pass the exact same byte buffer through the same section selector, S-expression parser, and validator.
- At most one positional input is accepted; extra positional inputs fail closed with exit code `64`.
- File read failures fail closed with exit code `66` (`wgsl_io_error`) and empty stdout.
- Validation and emission complete in memory before writing output, so a failed invocation never writes partial WGSL to stdout or overwrites a pre-existing output file.

### Entry selection

- **HIR tier (default / `--input-tier hir`)**: emits `@compute @workgroup_size(1) fn main()` only when the HIR module defines a `main` block (`has_entry = !is_nil(entry_node)`). Helper-only modules emit structs, constants, and functions with no `@compute` entry point. An entry block with arguments or `async` fails closed with exit code `2` (`wgsl_target_unsupported_not_yet`, shape `entry with arguments or async`).
- **KIR tier (`--input-tier kir`)**: selects compute entry points strictly from `stages[].work.Kernel` with `domain == "Lane"`. Documents with zero stages, non-`Kernel` or non-`Lane` stages, or unsupported multi-stage graphs fail closed with exit code `2`.

### Refusal behavior & exit codes

Every failure writes a single structured JSON record to stderr and leaves stdout empty:

```json
{"kind":"refusal","category":"...","issue":"...","target":"wgsl","shape":"...","message":"..."}
```

| Exit code | Meaning | Example |
| --- | --- | --- |
| `0` | Success | Valid WGSL text (or JSON envelope with `--json`) on stdout |
| `2` | Target, schema, or contract refusal | Unsupported 64-bit type, wrong KIR target descriptor, non-`Lane` stage, HIR schema mismatch, or unimplemented KIR printer before `#982` |
| `64` | CLI usage error | Unknown subcommand/flag, invalid `--input-tier` value, extra positional input |
| `65` | Wire, section, or S-expression error | Missing/duplicate section, malformed S-expression, or tier mismatch |
| `66` | I/O error | Missing or unreadable input file (`wgsl_io_error`) |

No guessing and no silent fallback:

- Passing a `+++ sexp kir` document to default `faber-emit-wgsl emit` (without `--input-tier kir`) fails closed with exit `65` (`wgsl_section_error`, shape `hir-section`, message `missing IR section`).
- Passing a `+++ sexp hir` document with `--input-tier kir` fails closed with exit `65` (missing KIR section) once `#965` lands.
- Neither the plugin nor the host retries on another IR tier after a refusal.

### Routing Matrix

| Command | Selected tier | Input | Output (stdout) | Failure / status |
| --- | --- | --- | --- | --- |
| `faber-emit-wgsl capabilities` | — | none | HIR-only protocol v1 JSON (`input_tiers: ["hir"]`, `hir: 175`) | Exit `0` |
| `faber emit --target wgsl shader.fab` | HIR (host) | file | Plain WGSL (no `main` for helper-only) | Unchanged host/plugin refusal |
| `faber emit --target wgsl-text shader.fab` | HIR (host alias → `wgsl`) | file | Plain WGSL | Unchanged host/plugin refusal |
| `faber emit --target wgsl - < shader.fab` | HIR (host) | stdin | Plain WGSL | Unchanged host/plugin refusal |
| `faber emit --target hir shader.fab \| faber-emit-wgsl emit -` | HIR (explicit) | stdin | Plain WGSL | Exit `2` / `65` JSON refusal |
| `faber-emit-wgsl emit doc.hir` | HIR (default) | file | Plain WGSL (no `main` for helper-only) | Exit `2` / `65` / `66` JSON refusal |
| `faber-emit-wgsl emit --input-tier hir doc.hir` | HIR (explicit, `#965+`) | file or `-` | Plain WGSL | Exit `2` / `65` / `66` JSON refusal |
| `faber emit --library-home native -t kir --kir-target wgsl kernel.fab` | KIR export (today) | file or `-` | `+++ sexp kir` document (schema `1`, target `wgsl`) | Compiler KIR refusal |
| `faber-emit-wgsl emit --input-tier kir kernel.kir` | KIR (explicit, `#965`–`#982`) | file or `-` | Plain WGSL compute shader | Exit `2` / `65` / `66` JSON refusal |
| `faber-emit-wgsl emit --input-tier kir --json kernel.kir` | KIR (explicit, `#981`–`#982`) | file or `-` | JSON envelope separating WGSL and reflection metadata | Exit `2` / `65` / `66` JSON refusal |
| `faber emit --target wgsl --kir-target wgsl kernel.fab` | Host rejected | file | none | Host usage error (`--kir-target` disallowed on external targets) |
| `faber emit --target wgsl --reflection kernel.fab` | Host rejected | file | none | Host usage error (`--reflection` disallowed on external targets) |
| `faber-emit-wgsl emit kernel.kir` | HIR (default, no guessing) | file or `-` | none | Exit `65` (`wgsl_section_error`, `missing IR section`) |
| `faber-emit-wgsl emit --input-tier kir doc.hir` | KIR (explicit, `#965+`, no guessing) | file or `-` | none | Exit `65` (missing KIR section) |
| `faber-emit-wgsl emit --input-tier <other> ...` | Rejected (`#965+`) | any | none | Exit `64` (usage error) |

### Implementation phasing

- `#964` (this contract): locks the HIR-only `capabilities` invariant, `wgsl-text` alias, helper-only behavior, and explicit `--input-tier` / `--json` contract.
- `#965`: implements `--input-tier <hir|kir>` parsing and bounded canonical KIR decoding (with an unimplemented-printer refusal until printing lands).
- `#966`–`#981`: target/launch checks, deterministic naming, lane codegen, and binding/dispatch reflection serialization.
- `#982`: exposes complete WGSL and `--json` reflection output through the documented two-step route.
- `#3323` / `#4181`: synced the HIR reader and capabilities with `norma:hir/envelope` schema `173` (rejecting stale `169`, bad shapes, and unsupported space/targeted-jump nodes).

## Testing

Run the full verification suite (including HIR plugin checks paired with a schema-175 compiler):

```bash
python3 emitters/wgsl/tests/verify.py
```

Run the co-located pure-Faber contract tests in `src/main.fab`:

```bash
faber test --library-home native emitters/wgsl/src/main.fab
```

Regenerate or check the compiler-produced WGSL-target KIR lane fixtures (`tests/fixtures/kir/`) without sibling checkouts or browser hardware:

```bash
fsh --library-home native emitters/wgsl/tests/generate_kir_fixtures.fab --write
fsh --library-home native emitters/wgsl/tests/generate_kir_fixtures.fab --check
faber test --library-home native emitters/wgsl/tests/generate_kir_fixtures.fab
python3 emitters/wgsl/tests/verify.py --kir-only
```

When `naga` (from `naga-cli`) is installed on `PATH`, `verify.py` validates every emitted `.wgsl` module with `naga`.
