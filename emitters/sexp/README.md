# Racket validation emitter

`faber-emit-sexp` produces a single `#lang racket` module. This plugin
advertises protocol 1, HIR schema derived from `norma:hir/envelope` (173),
and self-contained MIR 4. Entry HIR sections (including `sha256:`-framed
headers) are validated through `norma:hir/envelope` against the approved
schema version, shape hash, and payload rules before CLI planning.
Standalone MIR 2 documents from `faber emit -t mir` are also accepted when
arena tables are not required; arena-dependent constructs (integer/decimal
constant assignments, array construction, parameterized receiver writeback,
structs, method calls, and CLI plans) fail closed when `types` or `metadata`
arenas are absent, requiring MIR 4.

## Build and verify

Run from this directory with Faber, Python 3 and Racket on PATH.

```sh
faber build --target clif --out-dir target .
python3 tests/verify.py
```

The suite uses a temporary target name to obtain real compiler documents
without changing the installed target. It executes the generated programs
and checks status codes, output and structured refusals. Set `FABER` to
select the compiler. Set `TEST_SINGLE_MIR=1` to additionally exercise
single-file plugin dispatch on compilers that offer MIR 4 for that route.

## Direct use

```sh
target/faber-emit-sexp capabilities
target/faber-emit-sexp emit < bundle.fab > program.rkt
target/faber-emit-sexp emit package-directory > program.rkt
racket program.rkt --help
```

The input is a compiler-generated bundle or a transport directory containing
`package.json` and module documents. A source file or source package cannot
be used directly. Compilers that reserve the target name `sexp` continue
to use their built-in emitter.

## Coverage

- Integer arithmetic, comparisons, booleans, text literals, branches, loops,
  direct calls, list construction, length, indexing, record updates and
  method writeback through fields and list elements.
- Module-local function and symbol identities. Each imported call uses
  the package link's destination document, definition and function.
  Console sinks use the linked provider's channel to select stdout or stderr.
- Entry HIR supplies command names, aliases, option spellings and operand
  types. Parsed values override only the initial argument record. MIR
  supplies seeded defaults and the exit computation.
- The supported CLI subset covers integer, boolean and text values,
  flags, rest operands, subcommands, help and version. Help formatting is preliminary.
- Advanced collection operations, provider execution beyond console sinks, asynchronous functions, generators,
  mounted commands and the full
  numeric and formatting vocabulary are outside the validated subset. Use trusted,
  compiler-validated documents. The reader checks the structures it uses
  and does not independently validate arbitrary IR.

### Runtime checks

The generated module checks index bounds and numeric stores, carries mutable
arguments back to their callers on successful and failed calls, and implements
list views, maps, sparse tensor indexing and one-dimensional dense tensor
operations. Decimal formatting uses exact scaled integers and ties-to-even
rounding. The executable tests include a failing function with a projected
mutable argument and a narrow floating-point overflow after a successful store.

Decimal multiplication retains the exact product until a store or formatting
operation. Division rounds to the larger operand scale. For example, dividing
one by three at scale eight and multiplying by three gives 0.99999999.
Non-finite input takes the conversion recovery when supplied.
