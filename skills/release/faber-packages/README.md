# Packages, Manifests & Builds

A single `.fab` file is a complete program, and `faber run hello.fab` runs it. Anything larger is a *package*: a directory whose `faber.toml` names the package, says where its sources live, and says what it builds. The compiler discovers the module graph from the manifest and the `import` statements, so there is no build script, no separate lock of source files, and no second language to learn. This chapter covers the manifest, how modules see each other, how a program receives arguments and exits, how tests are written, and how a package becomes a binary or another target.

> Each construct has its own Part II entry (`faber explain import`, `faber explain main`, ...). The compiler is the authority on flags: `faber <command> --help` is live, and this chapter describes the shapes that have stayed stable.

## The Shape of a Package

`faber init demo` creates a directory and a runnable starting point. Run it with no argument to initialize the current directory.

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

The generated tree is `faber.toml`, `src/main.fab` and `src/main.proba` (a starter test). The sections you will touch first:

| Key | Meaning |
| --- | --- |
| `[package] name`, `version` | identity; the name is limited to ASCII letters, digits, `_` and `-` and also names the built binary |
| `[package] edition` | the source edition. `balbus` is the 1.x discovery edition and the default; `hyginus` is the 2.0 stabilized edition, which also retires the old `[reader]` spelling of `[locale]` |
| `[paths] source`, `entry` | the source root (`src` or `.`) and the entry module inside it; required for a `bin` package |
| `[build] kind` | `bin` for a program, `lib` for a source library other packages import |
| `[locale] locale` | the code locale of the package's sources (default `en`) |
| `[device]` | defaults for kernel execution (`device`, `threads`, `safe`, `deterministic`); see the kernels chapter |
| `[paths] library_home` | a directory of library checkouts, for imports that name a provider |
| `[dependencies]` | scoped `@owner/pkg` pins/aliases resolve through the managed library store (`faber library install`); legacy bare version pins require a `faber.lock` (`E0470` if missing) |

The manifest is strict. An unknown key is rejected rather than ignored, and a malformed `faber.toml` stops the tool with exit status `78`. That strictness is the point: a misspelled setting never silently does nothing.

## Modules and Visibility

Every `.fab` file is a module. Top-level declarations are **private to their file** unless they carry `@ public`, and an importer names exactly what it takes. A module can be imported three ways, distinguished by the string:

| Import path | Resolves to |
| --- | --- |
| `"norma:console"` | the standard library, embedded in the binary (see the Norma chapter) |
| `"./geometry"` | a sibling module in the same package, relative to the importing file |
| `"shapes:area"` | module `area` of a library whose provider name is `shapes` |

There are two binding forms. A namespace import binds the module to a name (`import from "./geometry" let geo`, used as `geo.origin()`), and a selective import lists members (`import from "./geometry" let { Point, origin }`, with `Point as P` to rename). Asking for a member the module does not export, including a private one, is `E0578`. The old `* as name` wildcard spelling is retired.

```fab file=src/geometry.fab
@ public
const signed SIDES = 4

@ public
class Point {
    let signed x
    let signed y
}

@ public
fn origin() → Point {
    return Point { x ← 0, y ← 0 }
}

fn scale_factor() → signed {
    return 2
}

@ public
fn scaled(Point p) → Point {
    return Point { x ← p.x * scale_factor(), y ← p.y * scale_factor() }
}
```

`scale_factor` is private: it is an implementation detail that `scaled` uses, and no other module can name it. The compiler helps keep the boundary honest by warning about an unused private function (`W0014`) and suggesting `@ public` if it was meant to be API.

```fab file=src/main.fab
import from "norma:console" let console
import from "./geometry" let geo
import from "./geometry" let { Point as P }

main {
    let P corner ← P { x ← 3, y ← 4 }
    let P moved ← geo.scaled(corner)
    console.print("§ § sides=§"(moved.x, moved.y, geo.SIDES))
}
```

Run from the package root, this prints `6 8 sides=4`. Both imports of `./geometry` are legal: one takes the namespace and one takes a single member under another name. Note that a source file reads in exactly one locale: keywords, types and members all come from the package's pack, and a Latin spelling in an English file is an error (`E0438`), not a fallback.

## Libraries and Providers

A package whose manifest says `kind = "lib"` is a *source library*. It declares a provider name and the targets it supports, and consumers import its modules as `provider:module`:

```toml
# shapes/faber.toml
[package]
name = "shapes"
version = "0.1.0"
edition = "balbus"

[library]
provider = "shapes"

[paths]
source = "src"

[build]
kind = "lib"
targets = ["clif"]
```

```toml
# app/faber.toml
[package]
name = "app"

[paths]
source = "src"
entry = "main.fab"
library_home = "../libs"

[build]
kind = "bin"
```

With `shapes/` placed under `../libs/`, a module `libs/shapes/src/area.fab` that marks `square` as `@ public` is imported in the application as `import from "shapes:area" let { square }`. `--library-home <DIR>` overrides the manifest setting for one command, and `faber doctor` prints the resolved library home and which libraries it found. The standard library is the one provider that needs no setup, because it is embedded in the binary.

## Entry, Arguments and Exit Codes

A program's entry is the block `main { ... }`, not a function. To receive command-line arguments, bind them in the header: `main args args { ... }`. The list holds *user* arguments only, so `args[0]` is the first argument rather than the program name. Treat an argument as optional input: `args.get(0) coalesce ""` is a read that cannot end the run, while `args[0]` ends it when no argument was given.

A program ends with status `0` when `main` finishes. A dynamic status, such as a usage error, comes from `process.exit_process(code)` in `norma:process`, which never returns. A fixed status can also be written in the header (`main args args exit 3 { ... }`).

The next package exercises all of this: a library module with one public function, an entry that validates its argument, and a `+++ faber test` section. The sections are explained in the next part.

```fab file=src/slug.fab
@ public
fn slugify(string title) → string {
    let list<string> words ← title.trim().lowercase().split(" ")
    mut list<string> kept ← []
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
import from "norma:console" let console
import from "norma:process" let process
import from "./slug" let { slugify }

main args args {
    let string title ← args.get(0) coalesce ""
    if title ≡ "" {
        console.print("usage: slug <title>")
        process.exit_process(2)
    }
    console.print(slugify(title))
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

With `entry = "slug_main.fab"`, `faber run . -- "Hello   Faber"` prints `hello-faber`, and running it with no argument prints the usage line and exits with status `2`. Everything after `--` belongs to the program rather than to `faber`.

## Source Sections and Tests

A `.fab` file may begin with a `+++ toml` frontmatter block (for example `locale = "la"`), followed by `+++ faber` for the program text. Expected output and input for corpus-style cases live in the file as `+++ text` sections. A `+++ faber test` section holds test cases:

```
test "description" {
    assert condition
}
```

Three rules cover almost every surprise:

1. **A test section is a separate module.** It does not inherit imports or private declarations from the program section above it. Mark whatever you test `@ public`: `+++ faber test` implicitly sees `@ public` top-level items from its own file's `+++ faber` section, while imports of other modules (such as `./slug` above) — and all imports in `.proba` files — must be written explicitly.
2. **A test-only file is not a program.** A file whose only section is tests (including `src/main.proba`, the file `faber init` creates) is compiled and run by `faber test` alone. Nothing can import it and `faber run` does not use it as an entry.
3. **`assert` is fatal.** A failed assertion fails the test case and is not a catchable error. To test a failure path, capture it with `do { ... } catch` and assert on what was caught.

`faber test` runs every case in its own process on the Cranelift JIT and prints one line per case plus a summary. `faber test . collapses` takes an optional filter and runs only the matching cases.

## Checking, Running and Building

| Command | What it does |
| --- | --- |
| `faber check [path]` | full analysis, no execution; prints `ok` or the diagnostics |
| `faber run [path] -- args` | compile in memory (a JIT) and run; `--device` picks the kernel device |
| `faber test [path] [filter]` | run test cases |
| `faber build [path] -o dist` | write a native executable for the host (the default target, `clif`) |
| `faber build -t <target>` | build/emit for a built-in target (`clif`, `python`, ...) or an installed external `faber-emit-*` plugin (`rust`, `c`, `ts`, `go`, `swift`, `wasm`) |
| `faber targets` | list targets with what each can check, build, run and which host features (`stdio`, `fs`, `tcp`, ...) it supports |
| `faber format [path]` | report formatting drift (writes only with `--write`) |
| `faber doc norma:<module>` | read live standard-library signatures |

Run `faber check` before `faber build`. A target that lacks a host feature your program uses refuses it by name instead of emitting something that fails later (`E1741` names the unsupported route). Warnings do not fail a check, but `--deny-warnings` promotes them for a release build, and a `[diagnostics]` table in the manifest can allow, warn or deny a whole group or one code for every command.

The exit status belongs to the tool, not to the program it runs:

| Status | Meaning |
| --- | --- |
| `0` | success; warnings alone are success |
| `64` | bad command-line arguments |
| `65` | the source has error diagnostics |
| `66` | an input file or path could not be read |
| `69` | a feature, runner or target this binary was not built with |
| `78` | a bad `faber.toml` key or a malformed manifest |

The program's own exit status passes through `faber run` untouched. A script can therefore branch on the tool's status for build problems and on the program's status for run problems.

## Summary

| Question | Faber's answer |
| --- | --- |
| What defines a package? | `faber.toml`: identity, source root, entry, build kind |
| What can another module see? | only declarations marked `@ public`, named in an `import` |
| Where do imports come from? | `norma:` (embedded), `./relative` (same package), `provider:module` (a library) |
| How does a program get arguments? | `main args args`, user arguments only; `process.exit_process` sets a dynamic status |
| Where do tests live? | `+++ faber test` sections or `.proba` files, as modules that import what they test |
| How do I ship it? | `faber check`, then `faber build -o dist`, or `-t <target>` for another language |

See `faber explain import` and `faber explain main` for the grammar, `faber targets` for the live target matrix, and the Norma chapter for what `norma:process` offers beyond `exit_process`.
