# Generated ISA provider

The `emit-isa` bundle feature selects the pure-Faber ISA emitter compiled into
Rust. It is enabled by the default bundle features; when its generated source
is present, the bundle registers one `isa` provider.

## Generate and build

Run from the repository root. Choose an installed Stage0 compiler compatible
with this checkout. Stage0 first generates the native target library needed to
build Stage1; stop if any command fails. Generate Norma and ISA with the same
Stage1 and checkout:

```sh
STAGE0="/absolute/path/to/installed/faber"
mkdir -p target/generated-native target/generated-emitters
"$STAGE0" emit --target rust --library native/radix-target > target/generated-native/radix-target.rs
cargo build --locked -p faber-bundle --bin faber-stage1 --no-default-features --features emit-rust
STAGE1="$PWD/target/debug/faber-stage1"
GENERATED="$PWD/target/generated-emitters"
env -u FABER_STAGE1_EXTERNAL_NORMA "$STAGE1" emit -t rust --library --library-home "$PWD/native" --no-ir-cache -o "$GENERATED/norma.rs" native/norma
FABER_STAGE1_EXTERNAL_NORMA=1 "$STAGE1" emit -t rust --library --library-home "$PWD/native" --no-ir-cache -o "$GENERATED/isa.rs" emitters/isa
FABER_GENERATED_EMITTERS_DIR="$GENERATED" cargo build --locked -p faber-bundle --bin faber-all --no-default-features --features emit-isa,prebuilt-clif-runtime
```

`FABER_GENERATED_EMITTERS_DIR` selects the directory shared by both generated
libraries; its default is `target/generated-emitters`. Regenerate both after
changing the compiler, Norma, or ISA emitter. An explicitly selected directory
must contain both files; ISA generation must reference external Norma. Without
an explicit directory or generated ISA source, development builds compile an
unavailable stub but do not register it, allowing discovery of an external
ISA plugin on disk. See
`tools/backend-bench/bootstrap/README.md` for bootstrap verification.

## Interface

The provider accepts `emit` requests with a LIR document or a sealed
`radix_lir::Program`; it produces an object by default or assembly when
requested. It accepts the ISA emitter's supported architecture aliases and
`none` or `basic` optimization. The host owns object linking. The `prebuilt-clif-runtime` feature supplies the runtime needed for host executable builds. It is not needed when only emitting objects. Direct `build`,
`build-files`, and package-directory requests are refused.

For sealed input, the bridge validates the compiler LIR and projects its fields
into the generated Norma LIR types directly, without serializing or parsing an
S-expression. Its canonical header uses the compiler's format version and the
feature tags required by the actual program. Signalling f32 NaNs are refused:
the current generated consumer would otherwise quiet them and change their bits.

Malformed document sections receive a section refusal (status 65); unsupported
LIR or bridge validation failures receive a target refusal (status 2); invalid
options and unsupported verbs or input forms receive a usage refusal (status
64). The generated emitter's capabilities describe the supported LIR features.
