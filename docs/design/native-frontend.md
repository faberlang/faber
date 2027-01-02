# Native Frontend Candidate (`native/radix-frontend`)

- **Tracking:** Phase C [#4990](https://github.com/faberlang/faber/issues/4990) of Epic [#23](https://github.com/faberlang/faber/issues/23); scaffolded in [#5005](https://github.com/faberlang/faber/issues/5005) (C1)
- **Status:** **Pre-B1 scaffold.** Exposes version/help responses and an explicit unsupported response (`EXIT_UNAVAILABLE = 69`) until [#5006](https://github.com/faberlang/faber/issues/5006) adopts the B1 protocol.
- **Related docs:** [B6 Input/Diagnostics/Locale/Lexer Inventory](../verification/native-roundtrip/input.md), [HIR Passes Protocol](hir-passes.md)

---

## 1. Purpose & Ownership Boundary

`native/radix-frontend/` is the target-neutral candidate executable for the pure-Faber frontend. Its scope is intentionally narrow:

1. **Executable owns CLI and I/O only.** Argument parsing, console output, and process exit codes live in `native/radix-frontend/src/main.fab`.
2. **Libraries own domain types once.** Reusable frontend types (spans, diagnostics, document splitting, lexing, parsing, and semantic models) belong in library modules under `native/` rather than being duplicated in the executable.
3. **No release binary, Cargo build cycle, or new syntax.** `native/radix-frontend/` is not registered in `Cargo.toml`, `scripta/generate-native`, or release workflows. Check, test, and build it directly with the installed `faber` toolchain using `--library-home native` and `-t clif`.
4. **Parallel leaf separation (C1):**

| Leaf | Owned surface |
| --- | --- |
| `#5005` (C1) | `native/radix-frontend/faber.toml`, `native/radix-frontend/src/main.fab`, `docs/design/native-frontend.md` |
| `#5006` | Adopts the B1 protocol in the candidate executable |
| `#5007` (C3) | `diagnostic.fab` and `span.fab` (non-localized catalog identity) |
| `#5008` (C4) | `document.fab` (document splitting and frontmatter reading) |
| `#5011` | Qualification / differential verification |

C1 does not create `diagnostic.fab`, `span.fab`, or `document.fab`, keeping those parallel leaves conflict-free.

---

## 2. Internal Library Boundaries & `--library-home native` Resolution

The intended layout places each internal frontend library at `native/radix-<name>/src` with a matching underscore provider name (for parity with Rust crate/module naming).

### Current compiler constraint (verified against `faber 1.44.0`)

Unscoped flat library checkouts under `--library-home <dir>` strictly enforce **exact equality** between the provider directory name on disk and `[library].provider` in `faber.toml` (`crates/radix-program-core/src/library.rs:927-941`):

```text
<library-home>/<provider>/faber.toml   # requires [build] kind = "lib" and [library] provider = "<provider>"
```

Only scoped installs (`@<owner>/<pkg>`) may declare a short `[library].provider` that differs from the directory name.

Observed behavior for the existing `native/radix-target/` package (directory `radix-target`, manifest `provider = "radix_target"`, `targets = ["rust"]`):

- `import from "radix_target:target"` with `--library-home native` fails with `E0470`: `unknown library provider 'radix_target' ...; expected provider repo at .../native/radix_target`.
- `import from "radix-target:target"` with `--library-home native` fails with `E0470`: `faber.toml library.provider is 'radix_target', expected 'radix-target'`.
- When resolved through a directory whose name matches `provider = "radix_target"` (verified via a temporary symlink pointing to `native/radix-target`), both `faber check --deny W0046` and `faber build --no-ir-cache -t clif` succeed.
- `native/norma/` (`provider = "norma"`) matches its directory name and resolves cleanly with `--library-home native`.

### Implications for `#5006`, `#5007`, `#5008`, and `#5011`

Because of this exact-match rule, `native/radix-frontend/src/main.fab` stays self-contained (importing only `faber:console` and `faber:process`) during C1. When `#5006` and subsequent leaves wire sibling `native/radix-*` libraries under `--library-home native`, either:

1. Align each library's directory name with its `[library].provider` (for example, `native/radix_<name>/` with `provider = "radix_<name>"`, or `native/radix-<name>/` with `provider = "radix-<name>"` — `is_valid_provider_segment` in `library.rs:1202-1207` permits ASCII alphanumerics, `_`, and `-`), or
2. Provide an explicit library-home layout whose entry names match each library's underscore `[library].provider`.

---

## 3. CLI Contract (Pre-B1 Scaffold)

| Invocation | Stream | Output | Exit code |
| --- | --- | --- | ---: |
| `version`, `--version`, `-V` | `stdout` | `radix-frontend 0.1.0` | `0` |
| `help`, `--help`, `-h` | `stdout` | `usage: radix-frontend <version \| --version \| -V \| help \| --help \| -h>` | `0` |
| `version`/`help` with trailing args | `stderr` | `radix-frontend: unexpected argument after <cmd>: <arg>` | `64` (`EXIT_USAGE`) |
| No arguments | `stderr` | `radix-frontend: no command specified; B1 protocol not yet adopted (#5006)` | `69` (`EXIT_UNAVAILABLE`) |
| Any other command or flag | `stderr` | `radix-frontend: unsupported command `<cmd>`; B1 protocol not yet adopted (#5006)` | `69` (`EXIT_UNAVAILABLE`) |

Argument classification (`classify_args`) is pure and unit-tested in the co-located `+++ faber test` section of `native/radix-frontend/src/main.fab`. Only `run_action` and `main` perform console I/O or exit-code dispatch.

---

## 4. Stage-0 Rust Generation Independence

Stage-0 Rust generation (`scripta/generate-native`) emits Rust crates for opted-in native libraries (currently `DEFAULT_CRATES = ("radix-target",)`) using the pinned Stage-0 release recorded in `bootstrap.toml` (`faber-v1.42.0`, commit `99042d2082163fd075693d37988b6843fa24ebf2`).

That Stage-0 Rust generation path remains **independent** of any future standalone `native/radix-frontend` build:

- **Installed toolchain vs. pinned seed:** Local checks and CLIF builds of `native/radix-frontend` run with the installed `faber` executable (`faber 1.44.0` during C1 verification), not the pinned Stage-0 `1.42.0` seed. Always record `faber --version` alongside verification receipts so results distinguish the two compilers.
- **No coupling to Stage-0 generation:** Adding or iterating on `native/radix-frontend` does not modify `bootstrap.toml`, `scripta/generate-native`, or any Cargo crate graph.

---

## 5. Verification Commands

From the repository root:

```sh
faber format --common --write native/radix-frontend/src/main.fab
faber format --common --check native/radix-frontend/src/main.fab
faber check --library-home native --deny W0046 native/radix-frontend/src/main.fab
faber test --library-home native native/radix-frontend/src/main.fab
faber build --no-ir-cache --library-home native -t clif -o <out-dir> native/radix-frontend
```

`<out-dir>` must point outside the tracked working tree (for example, a scratch/temp directory); the built executable is written to `<out-dir>/radix-frontend`.
