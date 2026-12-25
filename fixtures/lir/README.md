# Shared LIR Conformance Fixtures

Canonical schema-1 LIR conformance fixtures and C ABI harnesses extracted from `emitters/isa/tests/{fixtures,foreign}` so `radix-lir-oracle` and target emitters (`aarch64`, `x86_64`, `wasm32`, `llvm`) share one verification corpus.

> **Note:** `emitters/isa/tests/{fixtures,foreign}` remains frozen in place until Wave 5e retirement so existing monolithic `emitters/isa` tests stay green.

## Core `.lir` Fixtures (14)

| Fixture | Module Name | Coverage |
| --- | --- | --- |
| `abi-c-interop.lir` | `abi_c_interop` | Mixed 24-arg C-call import (`c_mixed_sum`) and indirect C call |
| `abi-large-frames.lir` | `abi_large_frames` | 8 KiB, 128 KiB, and 1 MiB stack slots (`cc c`) |
| `abi-spilled-int.lir` | `abi_spilled_int` | 12-arg integer/pointer register and stack spills (`cc fast`) |
| `abi-spilled-mixed.lir` | `abi_spilled_mixed` | Mixed integer/float/pointer spills with hidden out-parameter (`cc fast`) |
| `add-checked.lir` | `add_checked` | Checked `sadd.ovf` with cold `store-overflow` trap block |
| `atomic.lir` | `atomic_matrix` | Relaxed/release/acquire/acqrel/seqcst atomic load, store, RMW add, exchange, CAS, and CAS loop |
| `call-indirect-matrix.lir` | `call_indirect_matrix` | Indirect `cc fast` calls returning pairs, `v128`, and dispatch table loops |
| `float-ops.lir` | `float_ops` | `f32`/`f64` arithmetic, comparisons, select, bitcasts, and signed/unsigned/rounding-mode conversions |
| `fma.lir` | `fma_matrix` | Single-rounding `f32` and `f64` fused multiply-add (`fma`) |
| `func-addr-globals.lir` | `func_addr_globals` | `func.addr`, writable/read-only/BSS globals, and indirect calls |
| `i128-edge-cases.lir` | `i128_edge_cases` | `i128` constants, div/rem, overflow out-params, saturating ops, shifts, comparisons, casts, and spills |
| `i128-ops.lir` | `i128_ops` | Core `i128` arithmetic, overflow/saturating arithmetic, bitwise ops, shifts, comparisons, and conversions |
| `scalar-int-ops.lir` | `scalar_int_ops` | `i8`–`i64` div/rem, overflow ops, saturating ops, shifts, comparisons, switch, memory ops, and fences |
| `v128.lir` | `v128_matrix` | Unaligned `v128` copy, select/swap, register/stack spills, and large frames |

## Native Pthread `.lir` Fixtures (`native/`, 5)

Host-native multithreaded fixtures importing `pthread_create`, `pthread_join`, and `write`:

| Fixture | Module Name | Coverage |
| --- | --- | --- |
| `native/pthread-add.lir` | `pthread_add` | Concurrent `i64`/`i32` acqrel atomic add |
| `native/pthread-cas.lir` | `pthread_add` | Concurrent `i64` CAS-loop atomic counter |
| `native/pthread-message.lir` | `pthread_add` | Producer/consumer acquire-load / release-store message passing |
| `native/pthread-xchg.lir` | `pthread_add` | Spinlock via `i32` acqrel `xchg` and release `store` |
| `native/pthread-xchg-seqcst-i64.lir` | `pthread_xchg_seqcst_i64` | Spinlock via `i64` seqcst `xchg` |

## Foreign C ABI Harnesses (`foreign/`, 8)

Standalone C callers and helpers for native ABI verification (all test assertions live in Faber/Rust harnesses):

| File | Purpose |
| --- | --- |
| `foreign/abi_callers.c` | Mixed 24-arg `cc fast` / `cc c` callers |
| `foreign/abi_helpers.c` | `c_mixed_checksum` and `c_mixed_sum` helpers for `abi-c-interop.lir` |
| `foreign/abi_legacy.c` | Legacy spilled-int, out-param, and large-frame C callers |
| `foreign/abi_legacy_callers.c` | Legacy `v128`, `fma`, `atomic`, and `call_indirect` C callers |
| `foreign/abi_tokens.c` | `__faber_clif_v1_set_display_tokens` length observer |
| `foreign/abi_vector_caller.c` | `v4f32` vector-pair indirect callback wrapper |
| `foreign/legacy_i128_callers.c` | `i128-ops.lir` C ABI adapters |
| `foreign/legacy_i128_edge_callers.c` | `i128-edge-cases.lir` C ABI adapters |

## Consumers

- [`crates/radix-lir-oracle`](../../crates/radix-lir-oracle/src/lib_test.rs): Decodes, validates, round-trips, and executes the core fixtures against the reference LIR interpreter oracle.
