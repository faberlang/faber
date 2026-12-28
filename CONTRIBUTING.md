# Contributing to Faber

We welcome issue reports and questions. We currently do not accept outside pull requests.

This guide is for two audiences: people who want to report a problem or ask a
question, and people who want to build the compiler from this checkout, run
its tests, or read its code. Every command below uses only files that ship in
this repository.

## Where to report

| Kind of report | Destination |
| --- | --- |
| Compiler bug, wrong output, crash, or a diagnostic that should not fire | [faberlang/faber issues](https://github.com/faberlang/faber/issues) |
| Question about the language, the standard library, or a command | [faberlang/faber issues](https://github.com/faberlang/faber/issues) |
| Documentation error | [faberlang.org](https://faberlang.org) |
| Missing or broken release asset, installer, Homebrew, npm or PyPI package | [faberlang/releases](https://github.com/faberlang/releases) |
| External emitter plugin (`faber-emit-rust`, `faber-emit-wasm`) | the repository or publisher of that plugin |

A useful compiler report has three parts:

- the output of `faber --version` and the operating system;
- the smallest `.fab` program that shows the problem, pasted as text;
- the command you ran, what you expected, and what happened (stdout, stderr,
  and the exit status).

Faber is experimental through version 1 and breaking changes ship in minor
releases, so say which release you pinned.

## Build from a clean checkout

You need Git, a stable Rust toolchain (1.96 or later), and Python 3 for the
README example check. From the repository root:

```sh
cargo build --release --locked -p faber
```

That produces `target/release/faber-bare`. The default build runs programs with
Cranelift (`clif-jit`). The MIR runner is a source-build feature and is left
out by default:

```sh
cargo build --release --locked -p faber --features interpreter
```

## Quick check

The shipped example `skills/release/faber/hello.fab` prints `hello`. With the
binary built above:

```sh
target/release/faber-bare check skills/release/faber/hello.fab
target/release/faber-bare run skills/release/faber/hello.fab
python3 scripta/check-readme-examples --faber target/release/faber-bare README.md
```

`faber check` exits 0 when the program is well-formed and reports its
diagnostics otherwise; `faber run` prints `hello`. `scripta/check-readme-examples`
runs every `fab` program in `README.md` through `faber check` and exits 0 only
when all of them pass. That is the same example check the public CI runs.

## Tests

Run the checks that cover what you changed. The full set is what CI runs.

```sh
cargo fmt --check
cargo test --locked -p radix-parser          # one crate: name it after -p
cargo test --locked --workspace
```

The corpus is a set of small programs with expected output or an expected
refusal. Each command writes one JSON record per case and a summary; inspect the
summary status and failed count to determine whether all cases passed:

```sh
target/release/faber-bare corpus corpus/reference --target clif-jit
target/release/faber-bare corpus corpus/product --target clif-jit
target/release/faber-bare corpus corpus/reference --target roundtrip
```

With the `interpreter` feature built in, the same suite runs on the MIR runner,
which is the reference every other target is compared against:

```sh
target/release/faber-bare corpus corpus/reference --target interpreter
```

Two repository checks ship as well. The grammar gate fails when the generated
grammar files in `grammar/` no longer match `grammar/sources/source.fg`. The
matrix check fails when the committed measurement matrices are stale:

```sh
scripta/check-grammar
python3 scripta/render-matrices.py --check
```

A case that should be refused carries the diagnostic code it must produce;
assert the code, not the message text. When you add a language construct, add
a corpus case beside the nearest existing one. When you change a diagnostic or
the grammar, the Latin locale pack (`locale/`) changes in the same change.

## External targets and plugins

Two kinds of target exist, and `faber targets` lists exactly what the build
you are running provides.

- **Compiled into this repository's build.** `faber` (canonical Faber for
  `format` and `convert`), `fmir` and `fhir` (artifact formats), `c` (C11),
  and `clif` / `clif-jit` (Cranelift objects and in-memory code for
  `faber run`), plus the `interpreter` runner when built with
  `--features interpreter`.
- **External emitter plugins.** `rust` and `wasm` are served by plugins that
  live outside this repository. Each plugin is a `faber-emit-<target>` program
  in `~/.faber/emitters` or on `PATH`, installed with:

  ```sh
  faber library install @faberlang/faber-emit-rust
  faber library install @faberlang/faber-emit-wasm
  ```

A target that is absent from the build and has no compatible installed plugin
is refused with `PKG001 target_not_in_this_build`. The compiler never falls
back to another target: a target that cannot express a construct rejects it by
name rather than approximating it. A target whose generator ships only in the
official release binary asks you to use that release.

Plugin bugs belong to the plugin's own repository, not to this compiler.

## Continuous integration

Pull requests and pushes to `main` run the `ci` workflow in
`.github/workflows/ci.yml`. It has one job, `build-and-test`, run on two
operating systems. The required checks are therefore:

- `build-and-test (ubuntu-latest)`
- `build-and-test (macos-latest)`

Each run builds `faber`, checks the README examples, runs the workspace tests,
runs `corpus/reference` and `corpus/product` on
`clif-jit`, and round-trips `corpus/reference`. A change is green only when
both checks pass.
