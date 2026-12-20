# `emitter-shared-kir` (`tools/emitter-shared-kir`)

Shared pure-Faber KIR library providing typed IR definitions, canonical `+++ sexp kir` decoding backed by `norma:sexp` / `norma:ir/document` / `norma:kir/*`, `radix-kir-math` classification and ULP bounds metadata, and a declarative `charon-import` boundary manifest (`boundary.json`) — zero Rust or Cargo dependencies.

## Package identity

- Package name: `emitter-shared-kir`
- Library provider: `shared_kir` (stage under `<library_home>/shared_kir` or resolve via `library_home`)
- Build kind: `lib` (`targets = ["clif"]`)
- Locale: `en`

Placed under `tools/emitter-shared-kir/` alongside `tools/emitter-shared/` because `scripta/check-public-emitters` requires every directory under `emitters/` to be a self-contained binary emitter package (`build.kind = "bin"`, `src/main.fab`, `edge-probe.json`).

## Modules

Each module under `src/` is **self-contained** (imports only `norma:*`, no relative `./` imports) so consumers can import any module directly via `library_home`:

| Module | Import | Purpose |
| --- | --- | --- |
| [`src/kir_types.fab`](src/kir_types.fab) | `shared_kir:kir_types` | Typed KIR IR model matching `crates/radix-kir/src/`: `ScalarType`, `VectorWidth`, `AccessWidth`, `KirType`, `RecordLayout`, `PackedType`, `Param`, `Extent`, `Scratch`, `Launch`, `UnaryOp`, `BinaryOp`, `WordOp`, `CompareOp`, `StorePolicy`, `Rounding`, `FloatBits`, `DecimalOp`, `DecimalRounding`, `MathOp`, `TileOp`, `CoopOp`, `AtomicOp`, `FoldOp`, `ScanOp`, `Target`, `Program`, `DecodeError`, fault constants, and size/alignment/classification helpers |
| [`src/kir_decode.fab`](src/kir_decode.fab) | `shared_kir:kir_decode` | Canonical `+++ sexp kir` section extraction (plain, `sha256:<64 hex>` freshness stamps, and raw `(kir ...)` / `(kir-programs ...)` S-expressions), bounded fail-closed envelope/program/body decoding via `norma:kir/*`, target/param/stage summaries (math, decimal, tile, cooperative ops, scalar types), and line/column syntax error reporting |
| [`src/kir_math.fab`](src/kir_math.fab) | `shared_kir:kir_math` | Shared `radix-kir-math` catalog for all 21 `MathFn` ops, the 11 `radix-kir-math` expansions (7 with `f64`), exact CUDA Math API `f32`/`f64` ULP bounds, arity/domain/call validation, `radix_kir_math::ir` metadata, and backend-neutral lowering hints (`metal-precise-fast`, `libdevice`, `ocml`, `wgsl-builtins`, `host-exact`) |

## Boundary manifest

[`boundary.json`](boundary.json) (`format = "charon-import-boundary-v1"`) declaratively maps `radix_kir::*` and `radix_kir_math::*` types, enums, constants, and helper functions to `shared_kir:{kir_types,kir_decode,kir_math}` and their `norma:kir/*` backing modules for downstream emitter migrations (`#664`, `#675`).

## Consumer example

In `faber.toml`:

```toml
[paths]
source = "src"
entry = "main.fab"
library_home = "libhome"
```

In `src/main.fab`:

```faber
+++ toml
locale = "en"

+++ faber
import from "shared_kir:kir_types" let kt
import from "shared_kir:kir_decode" let kd
import from "shared_kir:kir_math" let km
```

## Verification

```sh
faber format --check tools/emitter-shared-kir
faber check --lower tools/emitter-shared-kir/src/kir_types.fab
faber check --lower tools/emitter-shared-kir/src/kir_decode.fab
faber check --lower tools/emitter-shared-kir/src/kir_math.fab
faber test tools/emitter-shared-kir
fsh tools/emitter-shared-kir/tests/shared_kir_test.fab
```
