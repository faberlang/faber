# `emitter-shared` (`tools/emitter-shared`)

Shared pure-Faber emitter library providing canonical protocol, CLI, section-framing, and buffered-writer helpers for `faber-emit-*` plugins under `emitters/` — zero Rust or Cargo dependencies.

## Package identity

- Package name: `emitter-shared`
- Library provider: `shared` (matches directory name `tools/emitter-shared/` for `library_home = "tools"` consumers)
- Build kind: `lib` (`targets = ["clif"]`)
- Locale: `en`

## Modules

Each module under `src/` is **self-contained** (imports only `norma:*`, no relative `./` imports) so consumers can import any module directly via `library_home` on `faber 1.40.0-edge` without waiting on multi-file relative-import fixes:

| Module | Import | Purpose |
| --- | --- | --- |
| [`src/protocol.fab`](src/protocol.fab) | `shared:protocol` | Protocol v1 constants, `sysexits.h` exit codes matching `crates/faber-emitter-protocol`, `TierRequest`, `Capabilities`, `Refusal`, deterministic `norma:json` serialization, and stderr refusal reporting |
| [`src/cli.fab`](src/cli.fab) | `shared:cli` | Canonical plugin argv parser (`capabilities`, `emit`, `build`, `build-files`, `--json`, `-o`/`--output`, `--kir`, `--module`, `--library`, `--opt`, `--kir-target`, `--arch`, `--help`, `--version`, positional path or `-`) and stdin/file/stdout I/O helpers |
| [`src/framing.fab`](src/framing.fab) | `shared:framing` | `+++ sexp {hir,air,mir,lir,kir}` extraction (including `sha256:<64 hex>` freshness stamps), raw S-expression pass-through, fail-closed `FrameError` diagnostics, and direct `norma:sexp` parsing (`parse_section`, `parse_section_all`) |
| [`src/writer.fab`](src/writer.fab) | `shared:writer` | Deterministic `IndentWriter` (LF normalization, dedent clamping, `push`, `line`, `blank`, `raw`, `ensure_line_start`, `finish`) plus `sanitize_ident`, `escape_string`, `quote_string`, and hex formatting helpers |

## Consumer example

In `faber.toml`:

```toml
[paths]
source = "src"
entry = "main.fab"
library_home = ".."
```

In `src/main.fab`:

```faber
+++ toml
locale = "en"

+++ faber
import from "shared:protocol" let proto
import from "shared:cli"
import from "shared:framing"
import from "shared:writer"
```

## Verification

```sh
faber format --check tools/emitter-shared
faber check --lower tools/emitter-shared/src/protocol.fab
faber check --lower tools/emitter-shared/src/cli.fab
faber check --lower tools/emitter-shared/src/framing.fab
faber check --lower tools/emitter-shared/src/writer.fab
faber test tools/emitter-shared
fsh tools/emitter-shared/tests/shared_test.fab
```
