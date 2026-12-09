LLM Guidance:
  0. New to Faber? Start with the "New to Faber?" block at the top of this help:
     `faber skill read faber` plus any task-relevant domain skill (`faber skill list`),
     `faber doc norma` / `faber doc norma:<module>` for live stdlib signatures,
     `faber explain <term|type|glyph|code>` for syntax, type methods, or diagnostics,
     and `faber corpus search <words...>` for verified runnable examples.
  1. Use `faber` for packages and day-to-day workflows; use `faber debug` for
     single-file compiler phase inspection and low-level compiler tooling.
     `faber run` compiles and executes source in memory on the Cranelift JIT
     (`clif-jit`) by default, and refuses interpreter fallback unless
     `--device interpreter` is explicitly requested (in interpreter-enabled
     builds). Compiled standalone artifacts are built with `faber build`.
  2. Package commands (`init`, `check`, `build`, `run`, `test`, `format`,
     `convert`, `doc`, `cost`, `library verify`) default `[PATH]` to `.`
     when omitted. Commands that accept `stdin` (`check`, `emit`, `format`,
     `convert`, `debug <phase>`) require explicit `-`.
  3. Discover commands, stdlib modules, and environment:
     faber --help
     faber <command> --help
     faber skill list
     faber doc norma
     faber doc norma:fs
     faber doctor
     faber library check <name>
     faber library verify [path]
  4. Establish project shape before compiling:
     faber init .                    # initialize a package in the current directory
     faber init my-app               # initialize a package in a new subdirectory
     faber targets
  5. Check and build before run/test on a new package:
     faber check
     faber build
  6. Language reference (glyphs, keywords, grammar terms):
     faber explain --list
     faber explain fn
     faber explain --json fn
     faber explain --list --json
  7. Update this faber installation from the public release or edge channel:
     faber update --check
     faber update
     faber update --edge                # install the latest rolling edge build
     faber update --version <VERSION>   # switch installed versions / roll back
     faber versions

Developer tools (hidden from the main command list):
  faber debug lex <PATH>
  faber debug parse <PATH>
  faber debug hir <PATH> | --load <FILE>
  faber debug mir <PATH>
  faber debug cli-ir <PATH>
  faber debug abi [--format json|rust] [-o PATH]
  faber debug device-kernels [PATH]

Common flows:
  Install or update:
    curl -fsSL https://raw.githubusercontent.com/faberlang/faber/main/install.sh | sh
    faber update --check
    faber update
    faber update --edge

  New package:
    faber init .                    # in the current directory
    faber init hello                # in a new subdirectory
    faber check hello
    faber build hello
    faber run hello
    faber test hello

  Check or build current directory (defaults to `.`):
    faber check
    faber build -o dist/            # native executable via Cranelift (default)
    faber build -t rust -o dist/    # Rust target (needs cargo)
    faber build --release

  Run with arguments forwarded after `--`:
    faber run -- --flag value

  Device execution (CPU / Metal / CUDA / AMD):
    faber run --device metal <device-package>   # Apple Metal
    faber run --device cuda  <device-package>   # NVIDIA CUDA (driver + clang NVPTX)
    faber run --device amd   <device-package>   # AMD ROCm/HIP
    faber run --device auto  <device-package>   # exactly one admitted device
    faber run --device cpu   <input>            # processor cores as one device:
                                                # kernels run on --threads N workers
    faber run --device cpu --partitions 3 --threads 6 <input>
                                                # 3 logical partitions splitting workgroups across one shared pool of 6 workers
    faber run --device interpreter <input>      # sequential MIR interpreter oracle
                                                # (requires interpreter-enabled build)

    `--device` takes auto|interpreter|cpu|metal|cuda|amd. Precedence: `--device` >
    manifest `[device] device` > auto. CPU worker count: `--threads N` > manifest
    `[device] threads = N` > half the cores. Explicit GPU requests never silently
    fall back; failures carry stable codes (`E_DEVICE_UNAVAILABLE`,
    `E_DEVICE_NONE_ADMITTED`, `E_NO_DEVICE_PROGRAM`).

  Test selection (runs on the Cranelift JIT, one process per case):
    faber test
    faber test path/to/file.fab
    faber test --name my_case
    faber test --suite suite/path
    faber test --tag slow
    faber test --json
    faber test --device cpu --threads 4 --partitions 2

  Explain corpus:
    faber explain --list
    faber explain --category keywords
    faber explain --search return
    faber explain ≡
    faber explain --json fn
    faber explain --grammar capta_expr
    faber explain --path path/to/file.fab
    faber explain --path src/ --json
    faber explain --export

  Run single files, packages, or archives:
    faber run corpus/reference/keyword/incipit/salve-munde.fab
    faber run path/to/pkg           # package directory or faber.toml
    faber run --device interpreter app.zip  # source archive (source builds only, see below)
    faber run corpus/reference/existing-home/argumenta/argumenta-raw.fab -- alpha beta

  Snippet runner on the Cranelift JIT (official release binaries):
    fsh -c 'let int n ← 1 + 2'     # statements wrapped in the locale entry block
    fsh -e 'import from "norma:console" let console
main { console.print("hi") }'      # complete program, run verbatim

  Interpreter one-liners and REPL (source builds only):
    faber --device interpreter -c 'import from "norma:console" let console
main { console.print("ok") }'
    faber repl --device interpreter

    `--device interpreter`, `-c` and `faber repl` need a source build with cargo
    feature `interpreter`. Official release binaries omit that runner: these
    commands stop with "this faber build has no interpreter" (exit 69,
    `ENGINE001`). Use `fsh -c` / `fsh -e` above for snippets on a release binary.

  Format and convert complete Faber source units:
    faber format path/to/file.fab           # report drift, writes nothing; exit 1
    faber format path/to/file.fab --write
    faber format path/to/file.fab --stdout
    printf 'main { let int n ← 1 }\n' | faber format -
    faber convert path/to/file.fab --to la --stdout
    faber convert path/to/file.fab --from en --to la --stdout
    printf 'main { let int n ← 1 }\n' | faber convert --to la -

  Inspect standard-library docs, libraries, and resolved library home:
    faber doc norma
    faber doc norma:fs
    faber doctor
    faber library check norma
    faber library verify -t wgsl-text

  Package-aware check/emit (directory or faber.toml):
    faber check path/to/pkg
    faber emit -t rust path/to/pkg
    faber build -t clif path/to/pkg
    faber build -t scena path/to/pkg

  Inspect phases without a package (developer tools):
    faber debug lex corpus/reference/keyword/incipit/salve-munde.fab
    faber debug parse corpus/reference/keyword/incipit/salve-munde.fab

Output contract:
  - `build`: path of written artifact on stdout; diagnostics on stderr
  - `check` / `emit`: compiler diagnostics on stderr; `emit` writes source to stdout or `-o`
  - `run` / `test`: program or test output on stdout (`test --json` for JSON); forwards exit status
  - `init`: manifest path on stdout
  - `explain`: text on stdout; `--json` for one term, `--list`, `--codes`, `--grammar`, or `--path`
  - `debug lex|parse|cli-ir`: JSON on stdout; `debug hir|mir`: canonical S-expression IR
  - `targets`: capability rows on stdout
  - `doctor`: resolved library home and per-library availability as key=value on stdout
  - `library check`: selected home/root as key=value on stdout; diagnostics on stderr
  - `library verify`: verification summary on stdout; diagnostics on stderr
  - `update --check`: current and latest version (or edge build with `--edge`) on stdout; exit 0 current, 1 update available, 2 lookup error
  - `versions`: one installed version per line; `*` marks the active one
  - errors: stderr with hints (e.g. `faber explain --list`)
