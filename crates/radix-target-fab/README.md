# `radix-target-fab`

Thin Stage-0 build wrapper for the Faber-authored `native/radix-target` core used by `radix-target`.

- **Source:** `native/radix-target/faber.toml`, `native/radix-target/src/leaf.fab`, `native/radix-target/src/target.fab`
- **Generated Rust:** produced outside git at `$FABER_GENERATED_NATIVE_DIR/radix-target.rs` (or `<target-dir>/generated-native/radix-target.rs`) and included from `build.rs` via `OUT_DIR/generated.rs`
- **Runtime dependency:** `faber-rt-rust` with `default-features = false` (`faber = { package = "faber-rt-rust", path = "../../emitters-rs/rust/runtime/rust", default-features = false }`)

## Generating

```bash
./scripta/generate-native radix-target
./scripta/generate-native --check radix-target
```
