# faber-emit-swift

Standalone Swift HIR emitter and native binary builder plugin for [Faber](https://github.com/faberlang/faber), implementing version 1 of the external emitter plugin protocol over canonical `+++ sexp hir` documents (`radix-hir-fhir` schema 169, including `HirFunction.is_arena` as a verified cross-target scoping no-op).

## Commands

- `faber-emit-swift capabilities` — prints the JSON capabilities descriptor (`protocol_version = 1`, `target = "swift"`, `supports_package = true`, `supports_build = true`, `distinct_build_verb = true`, `supports_emit_library = true`, `host_float_widen = false`, `schema_versions = { "hir": 169 }`).
- `faber-emit-swift emit [path|dir|-] [-o path] [--json] [--library]` — emits Swift source from a single `+++ sexp hir` document or a multi-module `EmitterPackage` v1 directory.
- `faber-emit-swift build [path|dir|-] [-o path]` — compiles emitted Swift source against the bundled `FaberRuntime` using `swiftc` (targeting macOS 15+ on Apple hosts for `Int128` support) and writes the native binary artifact.

## Compatibility & Tested Pair

- **Plugin version:** `1.41.0` (`faber-emit-swift`)
- **Pinned Faber contract revision:** `faberlang/faber@7cc951e0b450901f70d6dd2bf0904572ada6ea6c` (HIR schema `169`, wire shape hash `0x77da4e2f85cb8f47` / `8636301201451487047`)
- **Tested pair:** `faber-emit-swift 1.41.0` with rolling `faber 1.41.0-danger-zone` (schema `169`) and Apple Swift `6.4.4` (`swiftc -swift-version 6`).
- **Mismatch behavior:** Mismatched hosts (such as `faber 1.39.0` or `faber 1.40.0-edge` at schema `167`) fail fast with `E1933`; mismatched direct HIR inputs fail with exit code `65` and a structured `hir_codec` refusal reporting the expected schema version or wire shape hash.
- Older stable Faber pins (such as `1.38.x` / schema `167`) continue to pair with `faber-emit-swift 1.38.1`.

## Dependencies

All HIR-contract crates are pinned strictly to the public [`faberlang/faber`](https://github.com/faberlang/faber) repository with zero compiler-frontend dependencies.

## Fixture Regeneration

Single-unit `.hir` fixtures are generated from their matching `tests/fixtures/*.fab` sources with a matching schema-169 compiler via `faber emit --target hir <file>.fab`. Package fixtures (`tests/fixtures/package-literal`, `tests/fixtures/package-nominal`) are generated from `tests/fixtures/sources/<package>` via `faber emit --package`.

## Swift 6 `Sendable` Eligibility

`src/sendable.rs` performs a conservative, cycle-safe structural analysis over emitted Swift stored representations and shares it across structural records (`src/types.rs`), value enums, and synthesized tagged union carriers (`src/decl.rs`). No `@unchecked Sendable`, `nonisolated(unsafe)`, or `@MainActor` annotations are emitted, and nominal classes remain reference types.

**Supported shapes (emit explicit `: Sendable`, preserving existing conformances such as `Error` and `CustomStringConvertible`):**
- Named structural records (`public struct __FaberRecordN: Sendable`) whose fields are all eligible and acyclic.
- Non-generic value enums (`public enum Name: Sendable`, or `: Error, Sendable` for error enums), including plain unit enums and enums whose `commune` and variant payload fields are all eligible and acyclic (nested records, enums, tagged unions, tuples, optionals, and value collections).
- Synthesized tagged value-union carriers (`public enum __U_...: CustomStringConvertible, Sendable`) whose member types are all eligible and acyclic.
- Safe scalars, strings, bounded ASCII/bytes/strings, `Date` instants, optional unions (`T?`), non-empty tuples, value collections (`Array`, `Dictionary`, `Set`, ranges), immutable/`own`/`copy` references, and acyclic type aliases.
- Library and package-member exports emit `public` declarations with explicit `: Sendable` inside package namespaces so conformances are visible to separate importing Swift 6 modules.

**Remaining conservative exclusions (omit `: Sendable`):**
- Nominal classes (`Type::Struct`) — mutable reference semantics; never converted to structs.
- Generic enums (any type parameter), `Type::Param`, and generic applications (`Type::Applied`) — no unconditional conformance without generic constraints.
- Unresolved or cross-module `Type::Enum` references absent from the current module's `enum_items`.
- Recursive or cyclic type, alias, and enum graphs (direct `indirect enum`, mutual recursion, and container/record-mediated cycles).
- Protocol existentials (`Type::Interface`, shared-protocol class unions), closures (`Type::Func`), mutable reference boxes (`FaberRef<T>`), arbitrary-precision `Magnus`, `FaberSizedInstans`, `Any?` (`Unknown`), regex/match/JSON/value carriers, tensors/matrices/cursors/promises, empty tuples, tuple hash keys, unnamed records, and inference/error types.

## Verification

```bash
cargo check --locked -p faber-emit-swift --all-targets
cargo test --locked -p faber-emit-swift --lib document::tests
cargo test --locked -p faber-emit-swift --test plugin_cli
cargo test --locked -p faber-emit-swift --test runtime_contract_crosscheck
cargo fmt --check
python3 -m unittest discover -s scripts -p 'test_*.py' -v
```

### Verifying Published Release Artifacts

Once a matching `faber-emit-swift-v<ver>` release is published to `faberlang/releases`:

```bash
# Verify archive checksum and identity metadata
sha256sum -c faber-emit-swift-v<ver>-<target>.tar.gz.sha256
# Confirm schema_versions.hir == 169 in identity JSON and catalog/faber-emit-swift.json
tar -xzf faber-emit-swift-v<ver>-<target>.tar.gz
./bin/faber-emit-swift capabilities
```
