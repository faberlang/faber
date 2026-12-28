# faber-emit-c

Standalone Rust C HIR external emitter and builder plugin for Faber over canonical `+++ sexp hir`.

## Plugin protocol

`faber-emit-c` speaks external emitter protocol v1:

- `faber-emit-c capabilities` — emits the JSON capabilities descriptor (`target: "c"`, `input_tiers: ["hir"]`, `supports_package: true`, `supports_build: true`, `distinct_build_verb: true`, `host_float_widen: true`, exact `radix-hir-fhir` HIR schema version).
- `faber-emit-c emit [path|dir|-] [-o path] [--json]` — emits C translation units from a single `+++ sexp hir` document or an `EmitterPackage` v1 transport directory.
- `faber-emit-c build [path|dir|-] [-o path]` — emits C translation units, embeds the header-only C runtime (`runtime/c/faber.h` and companions), compiles each unit with the host C compiler (`cc`, `gcc`, or `clang`), and links a native executable (`-pthread -lm`).

## Architecture

- Depends strictly on the public `faberlang/faber` HIR contract crates (`radix-hir`, `radix-hir-fhir`, `radix-types`, `radix-lexer`, `radix-syntax`, `radix-diagnostics`, `radix-intrinsics`, `radix-target`, `radix-codegen-shared`, `radix-runtime-contract`, `handroll`) with zero compiler-frontend, parser, semantic, MIR, KIR, or device-runtime dependencies.
- Multi-module package coordination resolves local package namespace calls across independent unit arenas, checks export-symbol and translation-unit filename collisions, and enforces package-wide hidden arena ABI agreement across all linked translation units.

## Reference tests

`reference-tests/` preserves historical frontend-dependent tests and copies of some live tests. These files are not compiled; live tests reside under `src/`.
