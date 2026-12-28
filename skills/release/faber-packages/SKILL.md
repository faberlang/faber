---
name: faber-packages
description: "Set up packages, faber.toml manifests, fsh scripts, tests, caches, and native/plugin builds."
---

# Packages, scripts, manifests, and builds

`faber init .` initializes the current directory; `faber init my-app` creates a
new package with `faber.toml`, `src/main.fab`, and a starter test. Single-file
scripts also run directly with **`fsh`** (`faber shell`): put `#!/usr/bin/env fsh`
on line 1 (before `+++ toml`), run `fsh script.fab --flag`, or evaluate
snippets with `fsh -c '<stmts>'` / `fsh -e '<program>'` (trailing args pass
verbatim to `process.argv()`).

## Visibility and imports

Top-level declarations are private unless marked `@ public`. Three import forms:
- Bare namespace: `import from "./port"` binds `port` implicitly (`import from "norma:console"` binds `console`).
- Renamed namespace: `import from "./port" let p`.
- Selective: `import from "./port" let { parse_port, Host as H }`.

Do not assume adding `public` before selective `let { … }` or chaining
`facade.port.fn()` re-exports a local module cleanly (`E0578`, `E0543`,
`E0547`): import producers directly.

## Manifest tables (`faber.toml`)

`faber.toml` is strict (unknown keys fail with exit `78`):
- Core: `[package]` (`name`, `version`, `edition`), `[paths]` (`source`, `entry`, `library_home`) + `[paths.templates]` (named `§name/rest` mounts), `[library]` (`provider`), `[build]` (`kind = "bin"|"lib"`, `target`, `targets`), `[locale]` (`locale`, `pack`), `[dependencies]`, `[workspace]` (`members`).
- Policy & tooling: `[check]` (`complexity-budget`, `kernel-complexity-budget`, `header-comment-budget`), `[format]` (`style = "preserve"|"canonical"|"compact"|"common"`, `width`), `[diagnostics]` (`allow`/`warn`/`deny`), `[routes]` (bare prefix → `@owner/pkg` aliases).
- Execution & targets: `[device]` (`device`, `threads`, `safe`, `deterministic`, `providers`, `stream_chunk_bytes`, `cuda_libdevice`, `amd_device_libs`, `inputs`), `[target.<name>]` (e.g. `[target.llvm]` `opt = "O3"`, `cgu_count`, `thinlto`, `llvm_dir`, `clang`, `linker`), `[emitter]`, `[lifter]`, `[product]`, `[dispatch]`.

## Entry, arguments, exit codes, and co-located tests

`main args args { ... }` receives user arguments (`args[0]` is the first user
argument, not the binary name). Set dynamic exit codes with
`process.exit_process(code)` (or fixed `main args args exit 1 { ... }`).

Prefer co-located **`+++ faber test`** sections (or `.proba` files) run with
`faber test` (parallelized via `-j`/`--jobs N`; use `--forbid-only` and
`--fail-fast` in CI). A `+++ faber test` section is a separate module: it sees
`@ public` items from its own file's `+++ faber` section, while imports of
other modules must be written inside the test section.

`src/port.fab`:

```fab file=src/port.fab
@ public
fn parse_port(string raw) → signed ⇥ string {
    let signed port ↤ raw ⊥ (-1)
    throw "invalid port" if port ≼ 0
    return port
}
```

`src/main.fab`:

```fab file=src/main.fab
+++ faber
import from "norma:console"
import from "norma:process"
import from "./port" let { parse_port }

main args args {
    let string raw ← args.get(0) coalesce ""
    mut string err_msg ← ""
    mut signed port ← 0
    do {
        port ← parse_port(raw)
    }
    catch err {
        err_msg ← err
    }
    if err_msg ≢ "" {
        console.err ⇇ "error: §\n"(err_msg)
        process.exit_process(1)
    }
    console.out ⇇ "§\n"(port)
}

+++ faber test
import from "./port" let { parse_port }

test "parses valid port" {
    assert parse_port("8080") ⊥ 0 ≡ 8080
}

test "rejects invalid port" {
    mut bool failed ← false
    do {
        let signed ? ← parse_port("bad")
    }
    catch err {
        failed ← err ≡ "invalid port"
    }
    assert failed
}
```

## Targets, caches, and toolchain commands

- **Built-in targets:** `clif` (default fast native executable; `clif-jit` for
  `run`/`test`/`fsh`), `metal`, `faber`, `fhir`, and IR docs (`hir`, `air`,
  `lir`, `kir`, `ptx-text`).
- **Bundled / plugin targets (`faber targets`):**
  - `-t llvm`: optimizing native executables (~2–3.8× faster than `clif`, ~30%
    smaller binaries). **Caveat:** `--release` maps to `O2`; set
    `[target.llvm] opt = "O3"` (and omit `--release`) for `-O3`. (`faber run -t llvm` is not yet wired.)
  - `-t isa`: fast zero-LLVM native builds (`faber run -t isa`; `faber emit -t isa --asm`).
  - Source/Wasm/GPU plugins: `rust`, `c`, `ts`, `go`, `swift`, `python`, `wasm`, `wasm32`, `cuda`, `amd`. Pass `--with-tests` on `build`/`emit` where supported.
- **IR cache & diagnostics:** the local v2 IR cache is **default-on** (`faber cache status|clean|gc|doctor`); pass **`--no-ir-cache`** for clean cold timings.
- **Companion commands:** `faber format --common --write`, `faber convert --to <locale>`,
  `faber migrate --list|--to-edition`, `faber cost`, `faber perf`, `faber ir`,
  `faber versions`, `faber uninstall`.
