# `faber-emit-isa`

Pure-Faber direct-ISA emitter for schema-1 `+++ sexp lir` documents. It
produces relocatable x86-64 ELF or AArch64 Mach-O objects and does not accept
HIR or package documents.

The default bundle's `emit-isa` feature builds this emitter as the generated
`faber-gen-isa` provider. See [`emitters-gen/isa`](../../emitters-gen/isa/README.md)
for generation and bundle setup. The commands below build a standalone plugin.

## Calling convention and C compatibility

`cc fast` is the internal calling convention between Faber-emitted functions.
It is not the platform C ABI.

GPR return words are assigned in order. On x86-64 SysV AMD64, `sysv_ret_reg`
maps index 0 to `rax` and index 1 to `rdx`, then index 2 to `rcx` and index 3
to `r8`; on AArch64 the return path assigns `x0`–`x3` in order. An `i128`
result occupies two GPRs, so `(rets i128 i128)` returns four GPRs
(`rax`/`rdx`/`rcx`/`r8` on x86-64, `x0`–`x3` on AArch64) and `(rets i128 i8)`
returns three (`rax`/`rdx`/`rcx` on x86-64, `x0`–`x2` on AArch64).

Returns beyond SysV AMD64's two-GPR return class are **internal-only** and
are **not C-ABI compatible**. Neither SysV AMD64 nor AAPCS64 returns such an
aggregate in those registers from C (SysV uses a hidden return pointer for
aggregates larger than two GPR words; AAPCS64 returns only the first
`x0`/`x1` pair in registers). Explicit `(entry export ...)` symbols with these
signatures are still accepted and globally exported — there is no export-time
refusal — so C code must not call them directly. A C-facing export must return
at most one register class or use an out-pointer wrapper. The Faber verifier
checks the accepted exports and register placement for wide returns on both
architectures.

## Build and verify

```sh
faber build --target clif --out-dir target emitters/isa
faber test emitters/isa
ISA=target/faber-emit-isa fsh emitters/isa/tests/verify.fab
```

Run these commands from the repository root. The standalone verifier checks
object bytes, protocol refusals, entry relocations and wide-return register
disassembly for both architectures; `ISA` selects the plugin. The native
execution suite is opt-in and requires a matching runtime archive, compiler,
plugin directory and host C toolchain. Its setup and command are in
[`tests/NATIVE.md`](tests/NATIVE.md).

The listing verifier takes the pre-#1476 pure-Faber ISA plugin as the
reference and the updated pure-Faber plugin built above as the candidate. It
compares their object bytes, assembles candidate listings, and checks
instruction counts and mnemonic sequences against disassembly:

```sh
fsh emitters/isa/tests/listings.fab /path/to/reference-plugin /path/to/candidate-plugin /path/to/existing-scratch /path/to/clang /path/to/llvm-objdump
```

To exercise host `--asm` forwarding, file output, mixed binary and text
emission, and flag refusals, use an unbundled LIR-enabled compiler:

```sh
fsh emitters/isa/tests/asm_cli.fab /path/to/faber /path/to/plugins
```

The Faber verifier is a staged port; the opt-in native suite covers execution
separately, and some legacy verification contracts remain to be ported.
Assembler acceptance, instruction counts and mnemonic sequences do not prove
operand, relocation, data or execution parity. The scratch directory is
retained for inspection, and the listing verifier overwrites its output files.

## Direct use

```sh
target/faber-emit-isa capabilities
target/faber-emit-isa emit [--asm] [--arch <triple>] [--opt <none|basic>] [--token-true <s>] [--token-false <s>] [--token-none <s>] [--token-tuple <s>] < lir-document > output.o
```

The input may be a standalone LIR S-expression or a document containing one
`+++ sexp lir` section. Unsupported LIR operations are refused with a JSON
diagnostic on stderr rather than being silently lowered.

`--asm` writes assembly text instead of object bytes. `faber emit --target isa
--asm` forwards that choice to the emitter. `faber build --target isa` asks the
emitter for an object and links it on the host; the plugin does not implement a
separate build verb. The CLI-free functions in `src/object.fab` accept a LIR
payload or decoded LIR, architecture, optimization choice, and display tokens;
`emit_assembly_document` also accepts a complete sectioned document.
