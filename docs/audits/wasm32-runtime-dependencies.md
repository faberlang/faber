# LIR → ISA wasm32 runtime dependency inventory

This audit covers the new linked LIR → ISA wasm32 path at `fa07dd04` for #1676. It compares LIR imports with native declarations and identifies the first dependency that blocks cross-compilation.

## Reproduction and first failure

```sh
faber emit -t lir corpus/reference/keyword/itera/lockstep-n2.fab > sample.lir
rg -n -A 3 '__faber_rt_v1_' sample.lir
cargo check --locked -p faber-host-clif --target wasm32-unknown-unknown --lib
```

With the wasm32-unknown-unknown standard library for Rust 1.99.1 available, the first target-specific failure is the compile-time refusal in `getrandom 0.2.17` for this target. The dependency chain is `faber-host-clif → faber-leaf → rustls → ring → getrandom`. This is a compile dependency even for a client that never opens a connection. Isolate host-only dependencies before attempting the shared runtime. A JS entropy provider would introduce a host dependency and is not needed to describe this failure.

Confirm the path with `cargo tree --locked -p faber-host-clif --target wasm32-unknown-unknown -i getrandom@0.2.17`. Missing target libraries (E0463) or a mismatched compiler sysroot (E0514) stop the check earlier and do not identify a runtime dependency.

## Sample imports and ABI control

The sample imports arena allocation, array creation/push/length/get, text concatenation/debug/integer formatting, trap, and sermo open/opener/materialization (`runtime/clif/src/rt_v1*.rs`). Signatures are visible in the emitted LIR, including C calling convention. Pointers denote arena-managed objects; array cells carry i64 payloads rather than native pointers, and handle lifetime is bounded by the arena (`rt_v1.rs`, `arena.rs`). LIR's pointer profile must be narrowed to wasm32 without narrowing i64 cells or lengths. `RtArray` is `repr(C)` and contains host-layout pointers; do not assume native offsets on wasm32.

Signature control: emitted `__faber_rt_v1_set_display_tokens` has **nine** parameters: arena pointer plus four pointer/i64 pairs. Its runtime export at `runtime/clif/src/rt_v1.rs:435` has the same nine. `crates/radix-lir-lower/src/layout.rs:736` lists only eight explicit token arguments because the arena is injected by lowering; comparing that list alone with the Rust signature is a false mismatch. An actual linked object signature comparison remains unverified.

## Dependency boundary

`runtime/clif/Cargo.toml` unconditionally depends on `faber-leaf`, which in turn unconditionally depends on bundled `rusqlite` (`crates/faber-leaf/Cargo.toml`). A dependency in the archive is not evidence that an individual LIR sample calls it. The sample's sermo imports do reach the conversation/provider boundary (`runtime/clif/src/sermo.rs`); the concrete route determines whether leaf I/O or database code executes. SQLite sessions use owner threads (`crates/faber-leaf/src/db.rs`, `db/session.rs`); this must be isolated or supplied for DB routes, not presumed necessary for pure arithmetic.

Generators use `std::thread::Builder` and zero-capacity synchronous channels (`runtime/clif/src/producer.rs:373`); they need a wasm-compatible execution strategy when reachable. Clock routes use `SystemTime`, `Instant`, and sleeping (`crates/faber-leaf/src/clock.rs`); filesystem, process, HTTP and console routes dispatch native I/O through the leaf. Thread-local execution state exists in `runtime/clif/src/arena.rs`, `lib.rs`, `producer.rs`, and `rt_v1_lifecycle.rs`. Target compilation alone would not establish the availability or semantics of these services.

After host dependencies are isolated, repeat the cross-check and inspect a linked object against the sampled signatures. Exercise pure computation, generator, clock and I/O routes separately to verify their distinct requirements.

## Complete sampled import map

Rows below reproduce all 24 imports from the command above. Each name has prefix `__faber_rt_v1_`; all have C calling convention. `P` denotes a target pointer, `I64`/`I32`/`I8` are fixed-width integers, and `–` is no returned value. Signatures shown are the emitted LIR and agree at the source declaration level with the named Rust exports; this is not a linked ABI test. Unless stated otherwise, inputs are borrowed for the call and returned allocations are arena-owned, with no ownership transfer to the caller. Text is a runtime text handle, not a C string. `Present` is the runtime tagged dynamic value; null represents none. Integer cells can encode pointers, making wasm32 pointer-width conversion and provenance explicit concerns.

| Import | LIR signature | Rust export | Ownership and layout |
| --- | --- | --- | --- |
| set_display_tokens | `(P,P,I64,P,I64,P,I64,P,I64)→–` | `rt_v1.rs:435` | Four borrowed byte ranges are copied into arena display state. |
| arena_alloc | `(P,I64,I64)→P` | `rt_v1_collections.rs:68` | Returns arena-owned aligned storage; size and alignment are i64. |
| array_new | `(P,I32)→P` | `rt_v1.rs:1081` | Arena owns wrapper and backing list; kind selects element tag. |
| array_push | `(P,P,I64)→P` | `rt_v1.rs:1095` | Mutates borrowed array and returns same handle; cell interpretation follows its tag. |
| array_length | `(P,P)→I64` | `rt_v1.rs:1111` | Borrows array; returns count. |
| trap | `(P,P,I32)→–` | `rt_v1.rs:467` | Borrows message handle; Rust returns `!`, so never returns normally. |
| array_get | `(P,P,I64)→I64` | `rt_v1.rs:1125` | Borrows array; returns tagged-cell bits, trapping on invalid index. |
| text_concat | `(P,P,P)→P` | `rt_v1.rs:640` | Borrows both texts; result is arena-owned. |
| text_debug | `(P,P)→P` | `rt_v1.rs:704` | Borrows text; result is arena-owned. |
| text_i64 | `(P,I64)→P` | `rt_v1.rs:654` | Formats scalar into arena-owned text. |
| text_wide | `(P,I64,I64,I8)→P` | `rt_v1_collections.rs:975` | Formats low/high limbs with unsigned flag into arena text. |
| sermo_open | `(P,P)→P` | `rt_v1.rs:1252` | Borrows route text; returns opaque channel token, possibly null. |
| valor_text | `(P,P)→P` | `rt_v1.rs:812` | Arena owns `Present`; it stores the borrowed text handle as i64 bits. |
| sermo_set_opener | `(P,P,P)→–` | `rt_v1.rs:1273` | Borrows channel and dynamic payload; converts opener into conversation state. |
| sermo_materialize_valor | `(P,P)→P` | `rt_v1.rs:1292` | Materializes conversation; returns arena-backed dynamic value or null. |
| sermo_failed | `(P,P)→I8` | `rt_v1.rs:1356` | Reads channel status; no transfer. |
| sermo_fault_record | `(P,P)→P` | `rt_v1.rs:1363` | Returns arena-backed fault `Present` or null. |
| valor_get_text_or | `(P,P,P)→P` | `rt_v1.rs:997` | Returns the text handle stored in borrowed `Present`, or the borrowed fallback; no allocation. |
| text_eq | `(P,P,P)→I8` | `rt_v1.rs:584` | Borrows both text handles; returns boolean byte. |
| valor_is | `(P,P,I32,I32)→I8` | `rt_v1.rs:905` | Borrows nullable `Present`; compares class code; origin tag is ignored by this export. |
| valor_nihil | `(P)→P` | `rt_v1.rs:895` | Returns null sentinel; no allocation. |
| map_new | `(P,I32,I32)→P` | `rt_v1.rs:1156` | Arena owns wrapper and map; codes select key/value tags. |
| valor_get_map_or | `(P,P,P)→P` | `rt_v1.rs:1016` | Returns a map wrapper for a matching value or the supplied fallback; inspect its arena lifetime. |
| map_get | `(P,P,I64)→I64` | `rt_v1.rs:1222` | Borrows map; key and result are tagged-cell bits. |

Positive control: the emitted nine-argument `set_display_tokens` signature matches the nine-argument runtime declaration. Negative control: the eight token-only parameters in `layout.rs:736` do **not** match that export if treated as a complete ABI signature; they omit the injected arena. This is a source-level control, not a deliberately linked failing binary.
