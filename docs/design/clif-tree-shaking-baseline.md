# CLIF Tree-Shaking Baseline (T01)

Baseline measurements for source-level CLIF object emission, MIR retention, in-process CPU CLIF
JIT execution, and separate linked AOT runtime retention.

- **Target:** `Target::MirClif` (`ClifEngine::Object` and `ClifEngine::Jit`)
- **Profile:** Cargo `dev` (debug, `opt-level` default for tests)
- **Host:** `Darwin arm64`, `rustc 1.99.1`
- **Object format:** `macho64` (parsed in-process by `crates/radix-program/src/clif_baseline_object_test.rs`, zero subprocesses)
- **Reusable fixtures:** `crates/radix-program/tests/fixtures/clif-baseline/`

## 1. Source-Level Object, MIR, and In-Process JIT Baseline

Reproduce with:

```sh
cargo test --locked -p radix-program clif_baseline_test -- --nocapture
```

Result on this host: `test result: ok. 3 passed; 0 failed; 0 ignored; 0 measured; 1093 filtered out; finished in 3.38s`

| Fixture | Obj bytes | `__TEXT,__text` | `__TEXT,__const` | Defined syms | Undef syms | Emitted `faber_clif_fn_*` | `sermo` undef | MIR total (local / lib) | Unique literal in obj | JIT status | JIT stdout |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: | --- |
| `empty/main.fab` | 1,240 | 232 | 52 | 8 | 4 | 1 | 0 | 1 (1 / 0) | n/a | 0 | `""` |
| `arithmetic/main.fab` | 2,344 | 792 | 131 | 11 | 8 | 2 | 0 | 2 (2 / 0) | n/a | 42 | `""` |
| `unused-norma-import/main.fab` | 1,240 | 232 | 52 | 8 | 4 | 1 | 0 | 1 (1 / 0) | n/a | 0 | `""` |
| `console-output/main.fab` | 11,208 | 4,824 | 1,011 | 51 | 22 | 7 | 5 | 7 (2 / 5) | `true` | 0 | `"clif-baseline-console\n"` |
| `shared-module/dead_service.fab` | 1,672 | 468 | 97 | 11 | 4 | 2 | 0 | 9 (2 / 7) | `false` | 41 | `""` |
| `shared-module/live_service.fab` | 12,928 | 5,636 | 1,096 | 56 | 29 | 9 | 5 | 9 (2 / 7) | `true` | 42 | `"CLIF_TREE_SHAKE_SERVICE_LITERAL_V1\n"` |
| `shared-module-console/dead_service.fab` | 11,616 | 5,036 | 1,048 | 54 | 22 | 8 | 5 | 9 (2 / 7) | `false` | 41 | `"console-entry\n"` |
| `shared-module-console/live_service.fab` | 13,184 | 5,744 | 1,128 | 57 | 29 | 9 | 5 | 9 (2 / 7) | `true` | 42 | `"console-entry\nCLIF_TREE_SHAKE_CONSOLE_SERVICE_LITERAL_V1\n"` |

All eight in-process JIT runs produced empty `stderr`.

### Diagnostic Controls

- **`unused-norma-import/main.fab`:** Emits `WarnUnusedImport002` (`W0012`) warning with zero errors, zero `sermo`/console undefined symbols, and identical object counts to `empty/main.fab` (1 MIR body, 0 library bodies, 1 emitted `faber_clif_fn_*`).
- **`invalid-unused-body/main.fab`:** Rejected with `output == None` and diagnostics:
  - `ExpressionTypeMismatch` (`E0877`, error)
  - `ReturnTypeMismatch` (`E1040`, error)
  - `WarnUnusedFunction003` (`W0014`, warning)

### Undefined Runtime Symbols Observed

- **Baseline (`empty`, `unused-norma-import`, `shared-module/dead_service`):**
  `__faber_clif_v1_device_finish`, `__faber_clif_v1_main`, `__faber_clif_v1_set_display_tokens`, `__faber_clif_v1_trap`.
- **`arithmetic`:** baseline 4 + `__faber_clif_v1_wide_limbs_{binop,copy,from_i64,to_narrow_store}`.
- **`console-output`, `shared-module-console/dead_service`:** 22 symbols including the 5 `sermo` symbols (`__faber_clif_v1_sermo_{drain,failed,fault_record,open,set_opener_valor}`).
- **`shared-module/live_service`, `shared-module-console/live_service`:** 29 symbols (the 22 console symbols + `__faber_clif_v1_parse_status`, `__faber_clif_v1_trap_conversion_text`, `__faber_clif_v1_wide_limbs_{binop,cmp,copy,from_i64,to_narrow_store}`).

### Key Baseline Observation (MIR vs Object Pruning)

In both shared-module pairs, **MIR lowering currently retains all 9 bodies** (`2` local + `7` library) in both `dead_service` and `live_service`, because `crates/radix-program/src/mir/lower_library_prune.rs` seeds library reachability from every participating package unit's HIR bodies rather than following execution from the entry. **CLIF object emission already performs reachability pruning**:

- In `shared-module/dead_service`, only 2 `faber_clif_fn_*` symbols survive (no `sermo` refs, no `CLIF_TREE_SHAKE_SERVICE_LITERAL_V1`).
- In `shared-module-console/dead_service`, the 5 `sermo` refs remain live via the entry's own console call, while `faber_clif_fn_2` (`service_value`) and `CLIF_TREE_SHAKE_CONSOLE_SERVICE_LITERAL_V1` are omitted (`8` vs `9` emitted functions).

The test suite asserts shrink-safe relational invariants (`live.mir.total >= dead.mir.total`, strict growth in emitted `faber_clif_fn_*` and code bytes, absence/presence of feature references and unique literals) with no universal byte ceilings or raw byte-equality assertions.

## 2. Linked AOT Runtime Retention Measurement (Separate Toolchain Test)

This measurement is separate from the in-process `radix-program` unit tests because it links a
relocatable object against the full `runtime/clif` static archive with `cc` and inspects the
resulting executable with `nm` and `size`.

Command:

```sh
cargo test --locked -p radix-mir-clif --test link_and_run linked_runtime_retention -- --ignored --nocapture
```

Note on harness policy: `crates/radix-mir-clif/tests/link_and_run/retention_test.rs` currently
includes both `"tungstenite"` and `"websocket"` in `ALLOWED_MARKERS` as a shrink-only category
baseline. Observed retention is reported below independently of the harness exit status.

### Observed Output (`Darwin arm64`, `-Wl,-dead_strip`)

**Fixture `control` (empty hand-built MIR entry):**

- `tungstenite retained: true` (11 matching defined symbol lines)
- `websocket retained: true` (28 matching defined symbol lines)
- `sermo` matching defined symbol lines: 15
- `faber_leaf` matching defined symbol lines: 827
- Total printed matching defined symbol lines: 850 (categories overlap)
- `total bytes: 1996232`
- Sections:
  - `Segment __PAGEZERO`: 4,294,967,296 (zero fill)
  - `Segment __TEXT`: 868,352 (`__text`: 607,356; `__stubs`: 840; `__const`: 40,472; `__cstring`: 11,027; `__gcc_except_tab`: 21,984; `__unwind_info`: 27,720; `__eh_frame`: 150,660)
  - `Segment __DATA_CONST`: 32,768 (`__const`: 16,912; `__got`: 576)
  - `Segment __DATA`: 16,384 (`__data`: 3,912; `__thread_vars`: 288; `__thread_data`: 200; `__thread_bss`: 80; `__bss`: 872; `__common`: 72)
  - `Segment __LINKEDIT`: 1,081,344

**Fixture `console` (hand-built MIR entry calling `nota 42`):**

- Did not complete link/inspect; panicked at `crates/radix-mir-clif/tests/link_and_run.rs:505:10`:
  `object emission succeeds: ClifError { message: "clif target declines: sermo opener representation; gaps: sermo opener representation", category: "clif_sermo_opener_representation_not_yet", shape: "sermo opener representation", detail: "sermo opener representation" }`
- Overall harness status: `test result: FAILED. 0 passed; 1 failed; 0 ignored; 0 measured; 59 filtered out; finished in 6.97s`

Even the empty `control` executable retains both `tungstenite` and `websocket` after
`-Wl,-dead_strip`, demonstrating that runtime-side reachability (rather than source-level object
imports) dominates the ~2.0 MB linked binary baseline.
