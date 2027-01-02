# Native Frontend Candidate (`native/radix-frontend`)

- **Tracking:** Phase C [#4990](https://github.com/faberlang/faber/issues/4990) of Epic [#23](https://github.com/faberlang/faber/issues/23)
- **Status:** **Active B1 batch worker & frontend pipeline.** Implements document peeling (`document.fab`), sealed locale pack selection and cursor smoke scanning (`scan.fab`), validated Schema v1 B1 batch execution (`request.fab`, `response.fab`, `batch.fab`), full parser driver wiring (D10 `#5021` / `#5353`, `parse.fab`), and HIR printer/document reemit (F7 `#5044` / `#5354`, `reemit.fab`).
- **Related docs:** [B6 Input/Diagnostics/Locale/Lexer Inventory](../verification/native-roundtrip/input.md), [HIR Passes Protocol](hir-passes.md), [Native Roundtrip Protocol](../verification/native-roundtrip-protocol.md)

---

## 1. Purpose & Module Layout

`native/radix-frontend/` is the target-neutral candidate executable for the pure-Faber frontend. Executable I/O and CLI dispatch stay in `main.fab`, reusable domain libraries live in sibling `native/radix-*` packages, and `native/radix-frontend/` remains independent of `Cargo.toml`, `scripta/generate-native`, and release workflows.

| File | Responsibility |
| --- | --- |
| `src/main.fab` | CLI parsing (`version`, `help`, `batch`), duplicate-flag rejection, console I/O, exit codes |
| `src/request.fab` | Schema v1 B1 request reader, framing/path/digest/BCP-47 locale validation, null-safe `value` helpers |
| `src/response.fab` | Schema v1 B1 response model, validation (including mixed-section `SourceError`), deterministic LF-only JSONL serializer |
| `src/batch.fab` | Isolated per-case B1 batch worker loop, verified input reads, direct `response.write_batch_responses_file` emission |
| `src/document.fab` | Document section splitter, frontmatter reader, stream normalization, lossy RFC 3629 UTF-8 base64 decoding |
| `src/scan.fab` | Workspace `locale/` and Norma `[[library_members]]` resolution, `FrontmatterError::facts()` and `E0088` `detail` bridging, disjoint per-case `unit_id` allocation, `effective_locale` provenance |
| `src/imports.fab` | Module/import graph helpers |
| `src/parse.fab` | Native parser driver wiring (D10 `#5353`) |
| `src/reemit.fab` | HIR printer families and document reemit (F7 `#5354`) |

---

## 2. Internal Library Boundaries & `--library-home native` Resolution

Unscoped flat library checkouts under `--library-home <dir>` enforce exact equality between the directory name on disk and `[library].provider` in `faber.toml` (`crates/radix-program-core/src/library.rs:927-941`):

```text
<library-home>/<provider>/faber.toml   # requires [build] kind = "lib" and [library] provider = "<provider>"
```

`native/radix-frontend` resolves `native/norma`, `native/radix-diagnostics`, `native/radix-locale`, and `native/radix-lexer` cleanly under `--library-home native`.

---

## 3. CLI Contract

| Invocation | Stream | Output / Behavior | Exit code |
| --- | --- | --- | ---: |
| `version`, `--version`, `-V` | `stdout` | `radix-frontend 0.1.0` | `0` |
| `help`, `--help`, `-h` | `stdout` | `usage: radix-frontend <version \| --version \| -V \| help \| --help \| -h \| batch --workspace <dir> [--requests <path>] [--inputs <dir>] [--responses <path>] [--locale-root <dir>] [--norma-locale-root <dir>] [--lane <name>] [--revision <rev>] [--binary-sha256 <hex>]>` | `0` |
| `batch --workspace <dir> [...]` | file I/O | Processes Schema v1 `requests.jsonl` and writes validated LF-only `responses.jsonl` terminated by `end` | `0` |
| `batch` protocol error | `stderr` | `radix-frontend: protocol error [<kind>]: <message>` | `65` (`EXIT_PROTOCOL_ERROR`) |
| Invalid/missing/duplicate flags or trailing args | `stderr` | `radix-frontend: <reason>` | `64` (`EXIT_USAGE`) |
| No arguments or unknown command | `stderr` | `radix-frontend: <reason>` | `69` (`EXIT_UNAVAILABLE`) |

All `batch` flags (`--workspace`, `--requests`, `--inputs`, `--responses`, `--locale-root`, `--norma-locale-root`, `--lane`, `--revision`, `--binary-sha256`) reject duplicate occurrences with `EXIT_USAGE`. Argument classification (`classify_args`) is pure and unit-tested in the co-located `+++ faber test` section of `src/main.fab`.

### Locale & Norma Resolution Order (`scan.fab`)

1. Explicit `--locale-root` (if provided).
2. `<workspace>/locale` (if directory exists).
3. `<workspace>/context/locale` (if directory exists).
4. Ambient relative `locale` (if directory exists).

Norma `[[library_members]]` packs resolve from explicit `--norma-locale-root`, then `<workspace>/context/norma/locale`, then `infer_norma_root` (checking `native/norma/locale` relative to `locale_root`'s parent, or `native/norma/locale` directly when `locale_root` is relative `"locale"` / `"./locale"`).

---

## 4. Stage-0 Rust Generation Independence

Stage-0 Rust generation (`scripta/generate-native`) remains independent of `native/radix-frontend`. Local checks, tests, and CLIF builds run with the installed `faber` executable (`faber 1.44.0`) using `--library-home native`; always record `faber --version` alongside verification receipts.

---

## 5. Verification Commands

From the repository root:

```sh
faber format --common --check native/radix-frontend/src/{request,response,batch,scan,document,main}.fab
faber check --library-home native --deny W0046 native/radix-frontend/src/main.fab
faber check --library-home native --deny W0046 native/radix-frontend/src/parse.fab
faber check --library-home native --deny W0046 native/radix-frontend/src/reemit.fab
faber test --library-home native native/radix-frontend/src/main.fab
faber build --no-ir-cache --library-home native -t clif -o <out-dir> native/radix-frontend
```

`<out-dir>` must point outside the tracked working tree (for example, a scratch/temp directory); the built executable is written to `<out-dir>/radix-frontend`.
