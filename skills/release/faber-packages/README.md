# Packages, Manifests & Builds

A single `.fab` file runs directly with `faber run hello.fab` or as a script with `fsh`. Larger projects are **packages**: a directory whose `faber.toml` declares identity, source roots, target settings, and lint/format policies. The compiler discovers the module graph directly from `faber.toml` and `import` statements.

> Individual forms live in Part II (`faber explain import`, `faber explain main`, ...). Run `faber <command> --help` for live options and `faber targets` for the installed target capability matrix.

## The Shape of a Package and `faber.toml`

`faber init demo` creates a runnable package (`faber.toml`, `src/main.fab`, and starter tests); `faber init .` initializes the current directory.

```toml
[package]
name = "demo"
version = "0.1.0"
edition = "balbus"

[paths]
source = "src"
entry = "main.fab"

[build]
kind = "bin"
```

`faber.toml` is strict: an unknown table or key is rejected with exit status `78`. The full set of supported root tables:

| Table | Purpose & key fields |
| --- | --- |
| `[package]` | `name`, `version`, `edition` (`balbus` 1.x default; `hyginus` 2.0) |
| `[paths]` & `[paths.templates]` | `source` (`src` or `.`), `entry`, `library_home`; `[paths.templates]` maps named `§alias/rest` import roots |
| `[library]` | `provider = "name"` for `kind = "lib"` packages |
| `[build]` | `kind` (`"bin"` or `"lib"`), `target` (bin default), `targets` (lib list), `rust_field_names` |
| `[locale]` | `locale` (package code locale, default `"en"`), `pack` (custom pack path) |
| `[device]` | `device` (`cpu`/`metal`/`cuda`/`amd`), `threads`, `safe`, `deterministic`, `providers` (`auto`/`none`), `stream_chunk_bytes`, `cuda_libdevice`, `amd_device_libs`, `inputs` |
| `[target.<name>]` | Per-target settings: LLVM (`opt = "none"|"basic"|"O2"|"O3"`, `cgu_count`, `thinlto`, `llvm_dir`, `clang`, `linker`), CLIF (`linker`), Wasm (`browser`), Rust/Go/etc. (`host`, `bindings`, `dependencies`, `build`, `run`, `compiler_options`, `flags`, `tags`, `os`, `arch`) |
| `[dependencies]` | Scoped `@owner/pkg` pins/aliases (`faber library install`) or lockfile-backed pins (`E0470` if lock missing) |
| `[routes]` | Package-level route prefix aliases mapping bare route prefixes to canonical `@owner/pkg` scopes |
| `[diagnostics]` | Map groups (`deprecated`, `future-incompat`, `perf`, `style`, `all`) or codes to `"allow" | "warn" | "deny"` |
| `[format]` | `style = "preserve" | "canonical" | "compact" | "common"`, `width = N` |
| `[check]` | `complexity-budget`, `kernel-complexity-budget` (`0` disables `W0046`), `header-comment-budget` (`0` disables `W0070`) |
| `[workspace]` | `members = [...]` for multi-package workspaces |
| `[emitter]` / `[lifter]` | Plugin metadata (`target`/`language`, `entry`) for emitter and lifter packages |
| `[product]` | Browser-app packaging recipe (`kind`, `emit`, `out`, `templates`, `styles`, `public`, shaders/wasm) |
| `[dispatch]` | Explicit native host `providers` for Rust target builds |

## Modules, Visibility, and Bare Imports

Every `.fab` file is a module. Top-level declarations are private unless marked `@ public`. Import forms:

- **Implicit namespace (preferred default):** `import from "norma:console"` binds `console`, `import from "./geometry"` binds `geometry`.
- **Renamed namespace:** `import from "./geometry" let geo`.
- **Selective import:** `import from "./geometry" let { Point, origin }` (or `Point as P` to rename; private/missing members fail with `E0578`).

```fab file=src/geometry.fab
@ public
const signed SIDES = 4

@ public
class Point {
    let signed x
    let signed y
}

fn scale_factor() → signed {
    return 2
}

@ public
fn scaled(Point p) → Point {
    return Point { x ← p.x * scale_factor(), y ← p.y * scale_factor() }
}
```

```fab run file=src/main.fab
+++ faber
import from "norma:console"
import from "./geometry"
import from "./geometry" let { Point as P }

main {
    let P corner ← P { x ← 3, y ← 4 }
    let P moved ← geometry.scaled(corner)
    console.out ⇇ "§ § sides=§\n"(moved.x, moved.y, geometry.SIDES)
}

+++ text stdout
6 8 sides=4
```

## Libraries and Providers

A source library sets `kind = "lib"`, `[library] provider = "shapes"`, and `[build] targets = ["clif"]`. Consumers place it under `[paths] library_home` (overridable via `--library-home <DIR>`, verified with `faber doctor`) and import `import from "shapes:area"`. Embedded Norma (`norma:*` / `faber:*`) requires no configuration.

## Scripts (`fsh`), Entry Arguments, and Co-Located Tests

For standalone scripts, invoke `fsh` (`faber shell`) directly on the Cranelift JIT:

- Place `#!/usr/bin/env fsh` on line 1 (before `+++ toml`), `chmod +x script.fab`, and run `./script.fab --flag value` — trailing arguments forward verbatim to `process.argv()`.
- Run inline statements with `fsh -c 'let signed x ← 2 + 2'` or a full snippet with `fsh -e '<program>'`, or run bare `fsh` on a TTY for the interactive paste sandbox.

In package programs, `main args args { ... }` binds user arguments (`args[0]` is the first user argument, not the executable name). Call `process.exit_process(code)` for dynamic exit codes (or `main args args exit 3 { ... }` for a fixed code).

Co-locate unit tests right inside the source file using a `+++ faber test` section (or standalone `.proba` files). A test section compiles as a separate module: it implicitly sees `@ public` items from its own file's `+++ faber` section, while imports of sibling modules must be written inside the test section. `assert` is fatal (not catchable).

```fab file=src/slug.fab
@ public
fn slugify(string title) → string {
    let list<string> words ← title.trim().lowercase().split(" ")
    mut list<string> kept ← empty
    for from words let word {
        if word ≢ "" {
            kept.append(word)
        }
    }
    return kept.join("-")
}
```

```fab file=src/slug_main.fab
+++ faber
import from "norma:console"
import from "norma:process"
import from "./slug" let { slugify }

main args args {
    let string title ← args.get(0) coalesce ""
    if title ≡ "" {
        console.err ⇇ "usage: slug <title>\n"
        process.exit_process(2)
    }
    console.out ⇇ "§\n"(slugify(title))
}

+++ faber test
import from "./slug" let { slugify }

test "collapses runs of spaces" {
    assert slugify("  Hello   Faber World ") ≡ "hello-faber-world"
}

test "an empty title has an empty slug" {
    assert slugify("") ≡ ""
}
```

`faber test` runs each case in its own process on `clif-jit` in parallel (`-j` / `--jobs N`, `--fail-fast`, `--forbid-only`, `--filter`, `--json`).

## Targets, Backends, and the IR Cache

### Built-In vs. Plugin Targets

| Category | Targets | Notes |
| --- | --- | --- |
| **Built-in** | `clif` *(default)*, `metal`, `faber`, `fhir`, plus IR docs (`hir`, `air`, `lir`, `kir`, `ptx-text`) | Compiled into `faber`; `clif` gives fast native executables and `clif-jit` powers `run`/`test`/`fsh` |
| **Native optimizing plugins** | `llvm`, `isa` | `faber build -t llvm` produces ~2.0–3.8× faster binaries (~30% smaller) than `clif`; `-t isa` builds zero-LLVM native objects quickly (`faber run -t isa`; `faber emit -t isa --asm`) |
| **Source / Wasm / GPU plugins** | `rust`, `c`, `ts`, `go`, `swift`, `python`, `wasm`, `wasm32`, `cuda`, `amd`, and pure-Faber emitters | Bundled in-process or discovered as external `faber-emit-<name>` plugins; `faber targets` shows live availability |

> **`-t llvm` optimization caveat:** `faber build -t llvm --release` currently maps to `O2`. To build at `O3`, configure `[target.llvm] opt = "O3"` in `faber.toml` and run `faber build -t llvm` without `--release`. (`faber run -t llvm` is not yet wired; execute the built binary directly.) Pass `--with-tests` on `faber build` or `faber emit` when emitting tests with supporting plugins.

### Default-On IR Cache and Toolchain Commands

Package builds and checks automatically use a local v2 IR cache under `target/faber/ir/v2` (often 7–16× faster on warm runs). Always pass **`--no-ir-cache`** when measuring cold compile times, and inspect or clean the store with `faber cache status|clean|gc|doctor`.

| Command | Purpose |
| --- | --- |
| `faber check [path]` | Full semantic and lint analysis (`--deny W0046`, `--deny-warnings`) |
| `faber run [path] -- args` | Run on `clif-jit` (or `-t isa\|go\|swift\|python`); `--device` picks kernel device |
| `faber test [path] [filter]` | Run `+++ faber test` and `.proba` suites (`-j N`, `--fail-fast`, `--forbid-only`) |
| `faber build [path] [-t target] [-o dir]` | Build native executable (`clif`, `llvm`, `isa`) or emit target bundle (`--with-tests`) |
| `faber emit -t <target> [path]` | Emit IR (`hir`, `air`, `lir`, `kir --kir-target ...`) or target code (`--asm`, `--with-tests`) |
| `faber format [path]` | Report formatting drift (`--common`, `--canonical`, `--compact`, `--write`, `--width N`) |
| `faber convert --to <locale> [path]` | Translate complete source files between reader locales |
| `faber migrate [--list \| --to-edition]` | Apply verified deprecation and edition migrations |
| `faber cost [path]` | Report static runtime-cost classes (`C0`–`C3`, `F`, `U`) over lowered MIR |
| `faber perf [path]` | Run benchmark scenarios/suites (`--compare`, `--report`, `--targets`) |
| `faber ir <export-dual\|strip-dual\|export-standalone>` | Export or strip out-of-place dual/standalone HIR documents |
| `faber cache <status\|clean\|gc\|doctor>` | Inspect, clean, or audit the local IR cache |
| `faber versions` / `faber uninstall` | List installed `faber` versions (`*` marks active) or uninstall product versions |

## Tool Exit Statuses

Tool exit statuses follow `sysexits.h` conventions (program exit statuses from `faber run` pass through untouched):

| Status | Meaning |
| --- | --- |
| `0` | success (warnings alone are success) |
| `1` | general failure, test failure (`faber test`), formatting drift (`faber format`), or update available (`faber update --check`) |
| `2` | update lookup failed (`faber update --check`) |
| `64` | bad command-line arguments (`EX_USAGE`) |
| `65` | source/compile error or target/KIR/device capability refusal (`EX_DATAERR`) |
| `66` | input file or path missing or unreadable (`EX_NOINPUT`) |
| `69` | unavailable feature, runner, target, or device runtime (`EX_UNAVAILABLE`) |
| `70` | internal compiler/serialization failure or runtime trap (`EX_SOFTWARE`) |
| `73` | output file or directory cannot be written (`EX_CANTCREAT`) |
| `78` | invalid `faber.toml` key, malformed manifest, or locale-pack load failure (`EX_CONFIG`) |
