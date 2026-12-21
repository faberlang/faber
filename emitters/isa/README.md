# `faber-emit-isa`

Pure-Faber direct-ISA emitter for schema-1 `+++ sexp lir` documents. It
produces relocatable x86-64 ELF or AArch64 Mach-O objects and does not accept
HIR or package documents.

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
at most one register class or use an out-pointer wrapper; see `i128_ovf_sat_c`
in `tests/verify.py`, which wraps the internal `(rets i128 i8)` `i128_ovf_sat`
export as `(rets)` with pointer parameters. `test_cc_fast_wide_register_returns`
in `tests/verify.py` pins the current accepted-export and register-placement
behavior for both architectures.

## Build and verify

```sh
faber build --target clif --out-dir target .
ISA=target/faber-emit-isa python3 tests/verify.py
```

The smoke test feeds a checked schema-1 LIR fixture to the binary and checks
that both supported object formats contain their text section. Set `ISA` to a
different built binary when needed.

## Direct use

```sh
target/faber-emit-isa capabilities
target/faber-emit-isa emit [--arch <triple>] [--opt <none|basic>] [--token-true <s>] [--token-false <s>] [--token-none <s>] [--token-tuple <s>] < lir-document > output.o
```

The input may be a standalone LIR S-expression or a document containing one
`+++ sexp lir` section. Unsupported LIR operations are refused with a JSON
diagnostic on stderr rather than being silently lowered.
