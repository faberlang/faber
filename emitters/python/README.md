# Python emitter preview

`faber-emit-python` is a pure-Faber protocol 1 plugin. It emits a standalone
Python 3.9+ script for `emit` and `build`. It declares `supports_run: false`.
Installing the preview does not change the compiler's built-in Python route.

## Compatibility

Use a compiler that supplies `norma:hir/envelope`, `norma:ir/document`, `norma:ir/package`,
`norma:ir/package_fs`, and
HIR 176 with shape hash `13998333498519506865`. Inspect the `header` of a
compiler-generated HIR document to check both values. A schema match alone
is insufficient. The reader verifies a SHA-256 annotation when present, then
validates the envelope and payload through `norma:hir/envelope`.
An incompatible header, malformed package graph or unsupported operation
causes a structured `python_unsupported` refusal on stderr with exit 2.
The emitter assembles the script in memory before writing stdout.
The `not_yet` category identifies known backend limitations such as an
unimplemented provider or power operation. Incompatible wire documents
remain separate refusals.

## Tested surface

| Area | Examples |
| --- | --- |
| Values | Integer widening, checked and wrapping stores, saturation, decimal addition and conversion, float-list sorting with signed zero |
| Control flow | Branches, ranges, filtered and guarded loops, lockstep iteration, async functions and awaited bindings |
| Data and calls | Generic functions, closures, mutable arguments, records, classes, tagged unions, pattern matching, error handlers and lazy defaults |
| Input and output | Console sinks, line input, Unicode indexing and slices, text reversal and inclusive scalar filters, boolean flags, text operands, aliases and subcommands |
| Tensors | Static dense/sparse round trips, fixed-shape scalar iteration and indexed stores, f32 elementwise operations, sum, mean and two-dimensional matrix multiplication |

The emitter uses each HIR module's display tokens for formatted values, including
nested values. Stored asynchronous results are scheduled once. Floating-point
power and numeric comparisons use the operand widths from the document.
Integer power, byte-valued CLI arguments, integer CLI operands, size parameters
and tensor conversion assignments remain explicit limitations.

The plugin reads version 1 package graphs, including transitive dependencies,
selective imports, renamed classes, integer literal constants and namespace-qualified function values. It links modules
into a single executable script with separate definition namespaces. The
package filesystem adapter requires a supported Unix host.

## Package files

A host that sees `package_files_v1: true` may invoke
`faber-emit-python build-files <transport-directory>`. Success writes one JSON
object with an `entry` path and a `files` array of objects with `path` and
UTF-8 `text` fields. The entry is `main.py`. Multi-module builds share
`_faber_error.py` for runtime types and emit importable siblings, including
directory modules. The plugin rejects ambiguous module names before writing
stdout. Module paths currently require ASCII names. The host owns validation,
publication, the executable bit and cleanup of previously recorded files.
Older clients can continue using `build` for a linked script.

These examples describe the tested subset. General
provider and device support, dynamic shapes, broadcasting,
other numeric policies and complete diagnostic parity remain outside it.
The NumPy reference backend is separate.

## Build and test

From the workspace root with the matching compiler on PATH, run

```sh
faber build --target clif --out-dir python/target python
python3 python/tests/verify.py
python3 python/tests/values.py
```

With a producer that carries mounted command modules in the entry's CLI
context, run `python3 python/tests/mounted.py` as well. It checks owner
resolution, global text options and linked and multi-file execution.

The test harness accepts `FABER` and `PYTHON_EMITTER` executable paths.
It uses a temporary `pyprobe` target to exercise compiler package transport.

## Install from the workspace

```sh
faber library install "$PWD" --member python --allow-leaves console,crypto,encoding,hir,ir,process,sexp,text,value
faber library list
plugin="$HOME/.faber/emitters/faber-emit-python"
"$plugin" capabilities
faber emit --target hir example.fab > example.hir
"$plugin" emit < example.hir > example.py && python3 example.py
```

The plugin also accepts an HIR file path or a version 1 transport directory
containing `package.json` and compiler-emitted documents. Source directories
must first go through the compiler.
