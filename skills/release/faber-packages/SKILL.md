---
name: faber-packages
description: "Set up packages, imports, command-line arguments, tests, and builds."
---

# Packages and programs

`faber init .` initializes the current directory; `faber init my-app` creates
or initializes the named directory. The generated `faber.toml` is the package
authority, with `[package]` name/version/edition, `[paths]` source and entry,
and `[build]` kind. Typical source layout is `src/main.fab` plus sibling
modules.

Mark exported declarations in a sibling module with `@ public`, then import
them with `import from "./port" let { parse_port }`. Do not assume adding
`public` before a selective `let { ... }` makes those members importable from
a facade: the three-module selective case is rejected with `E0578`. A public
namespace import uses `import from "./port" public let port`; it does not make
private declarations public. A consumer of a local facade cannot assume that
`facade.port.parse_port()` resolves: the three-module namespace case currently
rejects with `E0543` and `E0547`. Import the producer directly instead. Unmarked
top-level declarations are private to their file. Use the same locale within
each source file.

## Entry, arguments, exit codes, and tests

`main { ... }` is an entry point. `main args args { ... }` binds the argument
list: **`args[0]` is the first user argument, not the executable name**.
Check `args.length()` or use `args.get(0)` before indexing an optional input.
For a dynamic non-zero exit code (such as CLI argument or I/O errors), call
`process.exit_process(1)` from `norma:process` (`faber doc norma:process`); a
fixed exit code can also be written on the header (`main args args exit 1 { ... }`).

Write `test "description" { assert condition }` in a `+++ faber test` section
beside the program or in a `.proba` / test-only `.fab` file (prefer test
sections for new tests). Test sections (`+++ faber test`) and `.proba` files
are compiled as **separate test modules**: they do **not** inherit imports or
private declarations from the `+++ faber` section above them. Mark any tested
declaration `@ public`; `+++ faber test` implicitly imports `@ public` top-level
declarations from its own file's `+++ faber` section, while imports of other
modules (and all imports in `.proba` files, e.g. `import from "./main" let { helper }`)
must be written explicitly inside the test section or `.proba` file.

This two-file package exports `parse_port` from `src/port.fab`, imports it in
`src/main.fab`, handles `main args` and dynamic `exit_process(1)`, and imports
it again inside `+++ faber test` to test both success and failable errors:

`src/port.fab`:

```fab file=src/port.fab
@ public
fn parse_port(string raw) → signed ⇥ string {
    let signed port ← raw ↦ signed ⊥ (-1)
    if port ≼ 0 {
        throw "invalid port"
    }
    return port
}
```

`src/main.fab`:

```fab file=src/main.fab
+++ faber
import from "norma:console" let console
import from "norma:process" let process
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
        console.print("error: §"(err_msg))
        process.exit_process(1)
    }
    console.print("§"(port))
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

## Testing and building

Run `faber test` from the package root. Test-only files are not importable and
are not program entry files. `assert` is fatal, not a catchable error. Run
`faber check` before `faber build -o dist`; see `faber build --help` for target
options.

