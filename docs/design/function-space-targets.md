# Finite function-space target admission

Finite function-space declarations describe types and do not by themselves require a target value representation. A count already folded to an ordinary integer is likewise an ordinary target value. Mapping point construction, lookup and application require a target implementation; a target must not narrow an ordinal, allocate a dense table implicitly, or run a CPU fallback to implement them.

The following evidence reflects the current compiler boundary, not hardware execution:

| Path | Erased declaration or folded integer | Live mapping lookup/value | Evidence and limits |
| --- | --- | --- | --- |
| Rust source emitter | A synthetic folded integer emits as Rust. | E1765 names the Rust target and refuses finite function-space values and queries. | The integrated in-process development CLI refused all three authored source probes in each cache configuration described below. |
| C, Go, Python, Swift, TypeScript source emitters | A scalar literal passes the shared admission gate. | E1765 names the target and refuses finite function-space values and queries. | The integrated in-process development CLI refused all three authored source probes for each target in each cache configuration described below. |
| Faber re-emission | The target is not rejected by this gate. | The target is not rejected by this gate. | This preserves authored syntax; it is not an execution claim. |
| Device MIR lookup | No mapping lookup is involved in a folded integer. | E1741 for mapping lookup and application. | The authored `function-space-device-reject` case is refused by Metal emission. The earlier focused lowering test installs mapping metadata on ordinary lookup HIR. |
| KIR Metal and WGSL profiles | Ordinary scalar types pass the mapping-value check. | Mapping-typed values recognized by the profile are refused with `function_space_device_value_not_yet` and target. | The original function is checked against its validated base type table before its projected snapshot is checked. Named mappings remain unknown when the base table also lacks reconstructed metadata; scalar-erased values and nominal structure fields are not identified by this check. |
| CLIF host mapping execution | Exact counts and factored inspection are supported within their separate budgets. | Selection, application, small closure inversion, iteration and reduction execute on the host. | See the integrated snapshot evidence and bounded inverse example in [`docs/verification/space-conformance.md`](../verification/space-conformance.md). |

The source-emitter probes used an integrated development CLI for #4278
with mapping preflight and all six emitters in process. The inputs were the
English reference, a count-only mapping with no closure, and an indexed and
closure-backed comparison without inverse. Each input was tested on all six
targets with `--no-ir-cache` and twice with default cache settings. All 54
probes returned the target-specific E1765 refusal. The repeated default runs
do not establish that an IR cache hit occurred. No emitted target program or
device hardware execution was established by these probes.

The ordinary-space virtual reduction still lowers to KIR and emits Metal text, and the routed tensor contraction MIR-emission control still passes through KIR. These are controls for admission, not evidence that mapping values execute.

---

## Composite mapping host behavior and operation-specific limits (#4417)

For the 32-worker / 224-link domain defined in [`docs/design/structured-point-axes.md`](structured-point-axes.md):

- `Link` has `shape() = [32, 32]`, `capacity() = 1,024`, and `length() = 224`.
- `Topology = Link → Bit` has `2^224` total mappings.
- `Config` carries `axis point<Topology> topology ∈ Topology` and `axis unsigned mode ∈ exclusive 4`, giving `4 × 2^224 = 2^226` total configurations (last legal ordinal `4 × 2^224 - 1`).

Declaring a huge composite mapping domain, holding or applying a selected mapping coordinate, inverting a closure-backed coordinate to its ordinal, and visiting every choice have distinct costs and separate compiler limits:

| Operation | Example | Status on CLIF host | Resource limit / exact refusal |
| --- | --- | --- | --- |
| Declare domain & inspect exact/factored count | `space Topology = Link → Bit`, `Config.capacity()`, `Config.length()`, `faber debug spaces` | **Supported** (zero table allocation) | Exact counts materialize up to the `131,072`-bit numeric budget (`Config` needs `227` bits). Display formatting has an independent `4,096`-byte bound. Larger compositions such as `HyperConfig` stay factored (`32 × (2 ^ ...)`) and report `numeric unavailable (exceeds 131072-bit budget)` under `--numeric`. Constrained outer configs stay `deferred predicate`. |
| Hold, project & call a selected coordinate | `Config[ord]`, `cfg.topology(link)`, `domain.apply_topology(cfg, link)` | **Supported** (ordinal- and proved closure-backed) | Ordinal-backed coordinates accept low (`0`, `1`, `3`), high-bit (`(2^128 + 1) * 4 + 1`, `2^223 * 4 + 2`), and last (`4 * 2^224 - 1`) ordinals with `LastInputFastest` digit order. Proved constant/identity/single-Boolean-branch closures call directly without inversion. |
| Invert a coordinate to its compact ordinal | `Config.ordinal(cfg)`, `cfg.ordinal()`, `ConfigRev.ordinal(crev)` | **Supported for ordinal-backed; bounded for closures** | Ordinal-backed points round-trip across all 224 bits. Closure inversion requires `≤ 256` admitted inputs, `≤ 256` dense positions for nonempty inputs, and `inputs × bit_length(codomain_count) ≤ 4,096`. Because `Link` has `224` admitted inputs (`≤ 256`) but **`1,024` dense positions (`> 256`)**, `Config.ordinal` on a closure-backed `Topology` traps with `mapping ordinal: closure evaluation exceeds the 256 input/dense-position or 4096 result-bit budget, or uses an unsupported domain` even though direct calls `cfg.topology(link)` succeed. |
| Visit every choice (unaddressable domain) | `for from Config let cfg { ... }` | **Deliberately declined** | Refused during MIR lowering with `space traversal on host requires rectangular capacity`. Declaring or counting `2^226` configurations does not make enumeration feasible. |
| Positional indices on wide mapping digit | `Config.indices(cfg)` | **Deliberately declined** | Refused during MIR lowering with `mapping coordinate axis index exceeds host index range`. |
| Filtered composite outer space lookup / query | `FilteredConfig[i]`, `FilteredConfig.ordinal(cfg)` | **Deliberately declined** | Refused during MIR lowering with `filtered space lookup with mapping coordinate axis` / `filtered space point query with mapping coordinate axis`. |

---

## Compact payload bound vs. actual host object layout

The theoretical minimum width of an ordinal is distinct from the host object representation currently emitted on CLIF. The host tuple layout below is an implementation detail of CLIF lowering, not a packed wire ABI:

| Domain | Cardinality | Compact payload bound (ordinal) | Exact count width | Current CLIF host layout |
| --- | --- | --- | --- | --- |
| `Link` | `224` admitted (`1,024` dense) | `8` bits (`1` byte) compact; `10` bits dense | `8` bits (`224`) / `11` bits (`1,024`) | Pair of `point<Worker>` coordinates |
| `Topology = Link → Bit` | `2^224` | `224` bits (`28` bytes) | `225` bits | `Rep::Tuple` of `[i64 tag, inf payload]`: tag `0` = ordinal table, `1` = identity closure, `2` = constant closure, `3 + axis` = single-axis Boolean branch closure; `inf` (`Magnus`) is heap-backed arbitrary precision when exceeding inline machine width |
| `Config` (`Topology × exclusive 4`) | `4 × 2^224 = 2^226` | `226` bits (`29` bytes) | `227` bits | Nested `point<Topology>` tuple alongside the `mode` scalar |

---

## Device pre-lowering classification and verified Track 7 admission boundary (`#4455`, `#4401`, `#4463`)

Before device lowering, `crates/radix-types/src/space_mapping_device.rs` classifies finite mapping spaces without allocating lookup tables or materializing oversized powers. See [`docs/design/domain-indexed-fields.md`](domain-indexed-fields.md) for the field layout contract, [`docs/verification/automaton-ring-oracle.md`](../verification/automaton-ring-oracle.md) for the host oracle, and [`docs/verification/track7-metal-qualification.md`](../verification/track7-metal-qualification.md) for executed **real Metal (`Apple M5 Max`)** and **CPU KIR** counts, transfers, KIR/MSL inspection, and discrepancies (`0`).

| Classification | Condition | Example | Per-surface status: authored source / MIR lowering / KIR profile (`#4463`, `#4565`) |
| --- | --- | --- | --- |
| `BoundedOrdinalTable` (`u8`/`u16`/`u32`/`u64`) | Concrete `|domain| ≥ 1`, `|codomain| ≥ 2`, `|codomain|^|domain| ≤ 2^64` (`LastInputFastest`) | `Cell8 → Bit` (`2^8 = 256`, `u8`) | **Authored source:** Non-lane authored kernel lookup/application remains refused with `E1741` ([`function-space-device-reject/main.fab`](../../corpus/behavior/function-space-device-reject/main.fab)); authored `corpus/device/automaton-ring-kir` passes on CPU (`11` launches) and is refused by Metal target-width admission (`ring_init`: `i64` has no native Metal lane). **MIR lowering:** Internal test harness ([`profile_mapping_device_test.rs`](../../crates/radix-kir-lower/src/profile_mapping_device_test.rs)) admits direct in-kernel bounded locals through MIR. **KIR profile & dispatch:** Profile guard rejects recognized mapping-typed values on Metal/WGSL with `function_space_device_value_not_yet` ([`profile_mapping_test.rs`](../../crates/radix-kir-lower/src/profile_mapping_test.rs)); internal bounded kernels execute on `radix_kir_oracle` and `radix_kir_clif`; `SessionKernelDispatcher::dispatch_field_kir` is verified on CPU KIR and real Metal (`Apple M5 Max`) for compact `u8` transition fields (`65,536` gen-1 / gen-128 / gen-256, `0` doubling transfers, `0` discrepancies). **CUDA, WGSL, and AMD are NOT qualified.** |
| `Singleton` | `|domain| = 0` or `|codomain| = 1` (ordinal `0`) | `Bit → Unit`, `Empty → Bit` | **Authored source:** Classified; non-lane authored kernel lookup/application remains refused with `E1741` ([`function-space-device-reject/main.fab`](../../corpus/behavior/function-space-device-reject/main.fab)). **MIR lowering:** Internal tests ([`profile_mapping_device_test.rs`](../../crates/radix-kir-lower/src/profile_mapping_device_test.rs), `device_mapping_singleton_empty_and_oversized_behave_faithfully`) admit direct in-kernel `Bit → Unit` lookup/apply and `Empty → Bit` lookup/ordinal locals through MIR; `Empty → Bit` `LookupAndApply` refuses with `"empty mapping domain"`. **KIR profile:** Profile guard refuses recognized mapping-typed values on Metal/WGSL ([`profile_mapping_test.rs`](../../crates/radix-kir-lower/src/profile_mapping_test.rs)); internal `Bit → Unit` and `Empty → Bit` ordinal kernels execute on `radix_kir_oracle` and `radix_kir_clif` (ordinal `0` succeeds, out-of-range ordinals/inputs fault). |
| `Empty` | `|domain| > 0` and `|codomain| = 0` | `Bit → Empty`, `Worker → Empty` | **Authored source:** Classified; non-lane authored kernel lookup/application remains refused with `E1741` ([`function-space-device-reject/main.fab`](../../corpus/behavior/function-space-device-reject/main.fab)). **MIR lowering:** Internal test ([`profile_mapping_device_test.rs`](../../crates/radix-kir-lower/src/profile_mapping_device_test.rs), `device_mapping_singleton_empty_and_oversized_behave_faithfully`) admits direct `Bit → Empty` `LookupOnly` through MIR and refuses `LookupAndApply` with `"empty mapping domain"`. **KIR profile:** Profile guard refuses recognized mapping-typed values on Metal/WGSL ([`profile_mapping_test.rs`](../../crates/radix-kir-lower/src/profile_mapping_test.rs)); internal `Bit → Empty` `LookupOnly` lowers as a trap that faults on both `radix_kir_oracle` and `radix_kir_clif`. |
| `OversizedCarrier` | Cardinality `> 2^64` | `Topology = Link → Bit` (`2^224`), `Cell65 → Bit` (`2^65`) | Refused (`ScalarFieldViewError::OversizedMappingCarrier` / `oversized mapping carrier`) |
| `UnknownExtent` | Symbolic, unresolved, or deferred predicate extent | `Generic<N> → Bit` | Refused with `(unknown mapping extent)` |
| `ClosureBacked` | Closure-defined mapping value | `fn (point<Link> ?) ∴ Bit[1]` | Refused (`ScalarFieldViewError::ClosureMappingRefused` / `closure-backed mapping`) |
| `UnresolvedOperands` | Unresolved operands or scoped refinements | Refined specialization | Refused with `(unresolved mapping operands)` |

Additional verified Track 7 refusals and boundaries:

- **Mapping-domain keys & packed-word writes:** `ScalarFieldViewDescriptor::from_mapping_point_domain` rejects a mapping-valued key domain (`ScalarFieldViewError::MappingDomain`), and `lower_scalar_field_binding` rejects writable packed-word carriers such as `u4`.
- **Filtered nested `argmax` winners (`#4461`):** Verified on both **real Metal (`Apple M5 Max`)** and **CPU KIR** through `VirtualPointResult::reconstruct_checked` (`0` discrepancies across unique, tied first-admitted, and hole-dominated score tables).
- **Source emitters (`c`, `go`, `python`, `rust`, `swift`, `ts`):** `E1765` on live mapping values and queries (re-verified on `corpus/behavior/composite-mapping-config/main.fab` with `--no-ir-cache`).
- **Non-lane device MIR emission (`metal` and `check --device cpu`):** `E1741` pinned by [`corpus/behavior/function-space-device-reject/main.fab`](../../corpus/behavior/function-space-device-reject/main.fab).
- **Unqualified backends:** CUDA, WGSL, and AMD remain unqualified by `#4463`.

---

## Linked corpus fixtures and verification coverage

| Fixture | Locale / kind | What it pins | Stated support level |
| --- | --- | --- | --- |
| [`automaton-ring-kir`](../../corpus/device/automaton-ring-kir/src/main.fab) | `en` device package | Complete `256 × 256` `u8` transition field, 8 doubling rounds, gen-1 snapshot, partial-tile `250/256` cover | CPU KIR `exit 0` (`65536 65536 35190 32640 250`, `11` launches). Authored `ring_init` refused on Metal (`i64` lane index); KIR-level `u8`/`u32` transition kernels verified on **real Metal (`Apple M5 Max`)** and **CPU KIR** in [`track7-metal-qualification.md`](../verification/track7-metal-qualification.md). |
| [`virtual-space-parity`](../../corpus/device/virtual-space-parity/src/main.fab) | `en` device package | Virtual writes, nested row sums, generic kernels, direct/grouped arg-extrema, winning points | CPU KIR `exit 0` (`22` launches, `0` refusals); `metal_refused_kernels = []`. Filtered nested `Link` `argmax` winner verified on **real Metal** and **CPU KIR** in [`track7-metal-qualification.md`](../verification/track7-metal-qualification.md). |
| [`composite-mapping-config`](../../corpus/behavior/composite-mapping-config/main.fab) | `en` behavior | 224-link `Topology` inside `Config` & `ConfigRev`: counts, low/high-bit/last ordinals, direct projection & call, direct-call-only closure | CLIF host `exit 0`; `E1765` on `c`, `go`, `python`, `rust`, `swift`, `ts` |
| [`composite-mapping-config-la`](../../corpus/behavior/composite-mapping-config-la/main.fab) | `la` behavior | Latin counterpart of `composite-mapping-config` | CLIF host `exit 0`; `E1765` on `c`, `go`, `python`, `rust`, `swift`, `ts` |
| [`composite-mapping-inverse-budget`](../../corpus/behavior/composite-mapping-inverse-budget/main.fab) | `en` behavior | `Config.ordinal` on closure-backed `Topology` (`224 ≤ 256` admitted inputs, `1,024 > 256` dense positions) | CLIF host `exit 70` (`mapping ordinal: closure evaluation exceeds`); `E1765` on source emitters |
| [`composite-mapping-import`](../../corpus/product/composite-mapping-import/main.fab) ([`domain.fab`](../../corpus/product/composite-mapping-import/domain.fab)) | `en` product package | Cross-module `Topology` & `Config` export, `domain.apply_topology` call (ordinal & exported direct-call closure `domain.constant_one_topology`), high-bit/last round-trips | CLIF host `exit 0`; `E1765` on source emitters. Note: writing a qualified codomain lookup `domain.Bit[1]` directly inside a closure body currently fails `E2040` because [`crates/radix-hir/src/mapping_closure.rs`](../../crates/radix-hir/src/mapping_closure.rs) requires a bare `E::Path(space)` receiver. |
| [`space-axis-implied-ranges`](../../corpus/behavior/space-axis-implied-ranges/main.fab) / [`-la`](../../corpus/behavior/space-axis-implied-ranges-la/main.fab) | `en` / `la` behavior | Implied zero-start axis ranges (`exclusive` / `ante`) used in `Worker` & `Config` | CLIF host `exit 0`; `E1765` on source emitters |
| [`function-space-wide`](../../corpus/behavior/function-space-wide/main.fab) | `en` behavior | `1,024`-input binary register (`2^1024`) wide counts & ordinal round-trip | CLIF host `exit 0`; `E1765` on source emitters |
| [`function-space-direct-only`](../../corpus/behavior/function-space-direct-only/main.fab) | `en` behavior | Direct call on 300-input closure without inversion | CLIF host `exit 0`; `E1765` on source emitters |
| [`function-space-inverse-budget`](../../corpus/behavior/function-space-inverse-budget/main.fab) | `en` behavior | 300-input closure ordinal traps at inverse budget | CLIF host `exit 70`; `E1765` on source emitters |
| [`function-space-import`](../../corpus/product/function-space-import/main.fab) | `en` product package | Cross-module simple `Bit → Bit` import & call | CLIF host `exit 0`; `E1765` on source emitters |
| [`function-space-device-reject`](../../corpus/behavior/function-space-device-reject/main.fab) | `en` behavior | Device lookup & application refusal (`E1741`) | Check-only refusal on `metal` and `clif-jit` kernel |

Metadata persistence and invalidation across imports and v2 IR caches for mapping-valued axes are exercised by `radix-module` and `radix-program` (`persisted_mapping_valued_axis_reconstructs_and_refuses_corrupt_provider`). Erasure/inspection of exact, symbolic, factored, and deferred configuration counts is exercised by `reports_configuration_counts_with_mapping_axes` in [`crates/faber/src/commands/space_inspect_test.rs`](../../crates/faber/src/commands/space_inspect_test.rs).

---

## First-delivery explicit rule-table and query target status (#4933, #4986)

At revision `e611d8f56` (`faber 1.46.0`, built with `--features emit-rust,emit-metal`),
the explicit host-side rule-table workaround and query target boundaries are
measured directly in [`docs/verification/space-conformance.md`](../verification/space-conformance.md#first-delivery-query-host-and-device-evidence-matrix-4933-4986):

- **Explicit rule-table materialization (`#4970`):** [`corpus/behavior/function-space-rule-table/main.fab`](../../corpus/behavior/function-space-rule-table/main.fab) evaluates a bounded `Features → Bit` mapping on the host, writes its four truth values into `tensor<u32, [4]>`, and reads that table inside a guarded `thread lane` kernel. It passes `clif-jit`, `roundtrip`, `emit -t metal` (`1,149 B`, `1` kernel), CPU KIR (`1` CPU launch, `80 B` peak), and live Apple Metal GPU (`1` GPU launch, `kir_k3`, `80 B` peak, `48 B` H2D / `32 B` D2H) with exact stdout parity.
- **Refused targets (live-verified):** `faber build -t rust` refuses both [`corpus/product/query-observations`](../../corpus/product/query-observations/main.fab) and [`corpus/behavior/function-space-rule-table/main.fab`](../../corpus/behavior/function-space-rule-table/main.fab) with `E1765` (`exit 65`). `faber emit -t metal` refuses [`corpus/behavior/function-space-device-reject/main.fab`](../../corpus/behavior/function-space-device-reject/main.fab) with `E1741` (`exit 65`) at lookup and application. Thirteen query/rule-table corpus manifests also pin `[case.targets.{c,go,python,rust,swift,ts}] = ["E1765"]`; `c`, `go`, `python`, `swift`, `ts`, `cuda`, `amd`, and `wgsl` are not compiled into this verification build, and CUDA/AMD/WGSL GPU execution remains unverified on this macOS host.
- **Outside first delivery (`#4933`):** General, lazy, and device-native function-space representations (`#4967`–`#4969`), non-host and automatic rule tabulation (`#4972`–`#4973`), additional sort orderings/collation (`#4984`), and broader device-native maps/extrema (`#4987`) remain deferred.
