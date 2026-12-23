# Native ISA regression suite

To check a compiler with the ISA emitter bundled in-process, run:

```sh
fsh emitters/isa/tests/bundled_cli.fab /path/to/faber
```

This checks `targets`, object emission, assembly output, and a linked program
that prints `42`. It requires a supported native host and retains its scratch
directory. The compiler must support `faber emit --target isa --asm`.

From the repository root, supply a matching CLIF runtime archive, Faber CLI,
and directory containing `faber-emit-isa`. Put `fsh`, the release `faber`
test runner, and host `cc` on `PATH`:

```sh
fsh emitters/isa/tests/native_suite.fab /path/to/libfaber_rt_clif.a /path/to/faber /path/to/plugins
```

The launcher supports AArch64 macOS and x86-64 Linux. It creates a unique
scratch root, extracts the compiler's `ISA_ENTRY_TRAMPOLINE_C` unchanged,
compiles it and the ABI-only helpers as separate objects, and runs `faber test
emitters/isa --only-in isa_native --forbid-only` from `PATH`. The supplied CLI,
plugin and runtime must match the source and target under test. The launcher
prints and retains the scratch directory. Missing inputs, unsupported hosts,
compiler or linker failures, and test failures cause a nonzero exit.

Native tests use `only_in "isa_native"` and create a fresh directory under
`ISA_REG_DIR` per case and optimization mode. The launcher supplies
`ISA_REG_ARCH`, `ISA_REG_ENTRY`, `ISA_REG_RUNTIME`, `ISA_REG_DIR`, `ISA_REG_CLI`
and `ISA_REG_PLUGIN_DIR`, and prepends the plugin directory to `PATH`. It also
supplies separately compiled ABI support objects:

- `ISA_REG_SUPPORT` and `ISA_REG_FOREIGN`: standalone ABI helpers.
- `ISA_REG_CALLERS`: callback wrappers.
- `ISA_REG_VECTOR_CALLER`: vector callback wrapper.
- `ISA_REG_TOKENS`: display-token observer.
- `ISA_REG_LEGACY`: legacy ABI wrappers.
- `ISA_REG_LEGACY_CALLERS`: legacy mixed vector and scalar caller wrappers.

- `ISA_REG_I128_CALLERS`: i128 ABI caller wrappers.
- `ISA_REG_I128_EDGE_CALLERS`: i128 overflow edge caller wrappers.



Link a support object only in cases defining its referenced callee symbols.
All checks remain in Faber or LIR. Native tests without the required setup must
fail; ordinary package tests do not select the native environment.

On AArch64 macOS the launcher separately selects the Mach-O pointer relocation
case with `--only-in isa_native_macho`. It requires that exact case to pass
once, with no skips. Linux does not execute the Mach-O-only case.

See [REGRESSIONS.md](REGRESSIONS.md) for regression coverage and
[LISTINGS.md](LISTINGS.md) for listing verification.
