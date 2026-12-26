# Generated AArch64 provider

This crate (`faber-gen-aarch64`) wraps the Stage-1-generated pure-Faber
`emitters/aarch64` emitter into an in-process `InProcessEmitter` provider over
`crates/faber-lir-bridge` and `faber-gen-norma`.

## Generate and build

Run from the repository root. First generate the Stage-0 native target library
and build `faber-stage1`, then generate `norma.rs` and `aarch64.rs` with the
same Stage-1 binary and checkout:

```sh
./scripta/generate-native radix-target
cargo build --locked -p faber-bundle --bin faber-stage1 --no-default-features --features emit-rust
GENERATED="$PWD/target/generated-emitters"
./scripta/generate-fab-emitters --out "$GENERATED" aarch64
FABER_GENERATED_EMITTERS_DIR="$GENERATED" cargo test --locked -p faber-gen-aarch64
```

`FABER_GENERATED_EMITTERS_DIR` selects the directory shared by `norma.rs` and
`aarch64.rs`; its default is `target/generated-emitters`. Without an explicit
directory or generated `aarch64.rs` source, builds compile an unavailable stub
(`is_available() == false`).

## Interface

The provider accepts `emit` requests with a `+++ sexp lir` document or a sealed
`radix_lir::Program`; it produces Mach-O or ELF64 object bytes by default, or
assembly text when `OutputFormat::Asm` is requested. For sealed input,
`faber_lir_bridge::convert` validates the compiler LIR and projects directly
into `faber_gen_norma::lir::decode::DecodedLir` without S-expression
serialization.
