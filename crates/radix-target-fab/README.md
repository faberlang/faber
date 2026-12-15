# `radix-target-fab`

Faber-authored target and leaf policy core for `radix-target`.

- **Source:** `fab/faber.toml`, `fab/src/leaf.fab`, `fab/src/target.fab`
- **Generated Rust crate:** `src/lib.rs` (checked in so Cargo builds from a cold checkout without a circular Stage-0 compiler dependency)
- **Runtime dependency:** zero-dependency `faber-rt-core` (`faber = { package = "faber-rt-core", path = "../faber-rt-core" }`)

## Regenerating `src/lib.rs`

```bash
faber check --lower crates/radix-target-fab/fab
faber emit --target rust crates/radix-target-fab/fab > crates/radix-target-fab/src/lib.rs
cargo fmt -p radix-target-fab
```
