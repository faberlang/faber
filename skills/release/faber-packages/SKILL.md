---
name: faber-packages
description: "Set up packages, imports, command-line arguments, tests, and builds."
---

# Packages and programs

`faber init .` initializes the current directory; `faber init my-app` creates
or initializes the named directory. The generated `faber.toml` is the package
authority, with `[package]` name/version/edition, `[paths]` source and entry,
and `[build]` kind. Typical source layout is `src/main.fab` plus sibling
modules. Import an exported sibling with `import from "./mod" let { a, b }`;
selective imports bind names, while `public` re-exports. Use the same locale
within each source file.

## Entry and arguments

`main { ... }` is an entry point. `main args args { ... }` binds the argument
list: **`args[0]` is the first user argument, not the executable name**.
Check `args.length()` or use `args.get(0)` before indexing an optional input.
This entry prints the raw user arguments:

```fab
import from "norma:console" let console

main args args {
    console.print("§"(args))
}
```

The `exit expr` entry clause, as in `main args args exit 1 { ... }`, supplies a process exit code;
inspect `faber corpus search exitus` for a complete example. `norma:process.argv()`
is another way to obtain arguments; use live `faber doc norma:process`.

## Tests and building

Write `test "description" { assert condition }` in a `+++ faber test` section
beside the program or in a test-only `.fab` file. `.proba` files remain
supported; prefer test sections for new tests. Run `faber test` from the
package. Test-only files are not importable and are not program entry files.
`assert` is fatal, not a catchable error. Run `faber check` before
`faber build -o dist`; see `faber build --help` for target options.

