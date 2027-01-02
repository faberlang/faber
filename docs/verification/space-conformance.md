# Space conformance evidence

> **Current evidence vs. target specification:** This page records **measured** conformance on the **first-delivery query host and device evidence matrix** (`#4933` / `#4986`), implemented ordinary spaces (`#3064`), finite function spaces (`#4278`), **repeated-domain structured point axes** (`#4395` / `#4411`: Rulings 1–7 on the CLIF host), and the **independent finite observation and horizon oracle** (`#4673`). Qualification of numeric and finite endomap powers in both superscript and `.power(n)` spellings (`#4691`, P5 of `#4656`) lives in [`docs/verification/finite-power-qualification.md`](./finite-power-qualification.md). The design contract for Rulings 2–5 lives in [`docs/design/structured-point-axes.md`](../design/structured-point-axes.md); source emitters (`c`, `go`, `python`, `rust`, `swift`, `ts`) and device lanes/kernels remain explicitly refused where documented below.

## First-delivery query host and device evidence matrix (#4933, #4986)

This matrix publishes the measured final qualification for Epic `#4933` at
revision `e611d8f56` (`e611d8f567f34d4f74422cfaa009c59b4a2eb9d7`). Only active
first-delivery paths are counted; deferred or parked follow-ups are listed
separately below.

### Compiler identity and verification environment

- **Revision:** `e611d8f56` (`e611d8f567f34d4f74422cfaa009c59b4a2eb9d7`)
- **Version:** `faber 1.46.0` (built from this revision with
  `cargo build --locked -p faber-bundle --bin faber-thin --no-default-features --features emit-rust,emit-metal`;
  canonical `faber ...` commands are shown below)
- **Host / GPU:** macOS `arm64` with `Apple M5 Max` (`Metal` memory budget
  `115,448,725,504` bytes)
- **`faber targets` (compiled into this verification binary):**
  - `faber` (`available=yes check=yes build=yes run=no package=no`)
  - `metal` (`available=yes check=yes build=yes run=yes package=yes`)
  - `fhir` (`available=yes check=yes build=yes run=no package=yes`)
  - `clif` (`available=yes check=yes build=yes run=no package=yes`)
  - `rust` (`available=yes check=no build=yes run=no package=yes`)
- **Backends not compiled in or unavailable on this host:** source emitters
  `c`, `go`, `python`, `swift`, `ts`, and GPU backends `cuda`, `amd` (ROCm),
  and `wgsl` (WebGPU) are absent from this build. CUDA, AMD/ROCm, and WGSL
  hardware execution remain **unverified** on this macOS host.

### 1. Parse / Check and formatting

| Command | Scope | Observed result |
| --- | --- | --- |
| `faber check --library-home native --deny W0046 corpus/product/query-observations` | Integrated host query package (`#4985`) | Pass (`ok`) |
| `faber format --common --check corpus/product/query-observations` | `domain.fab` and `main.fab` | Pass (`2 files already formatted`) |

### 2. Host execution (`clif-jit`)

| Command | Scope | Observed summary |
| --- | --- | --- |
| `faber corpus corpus/product/query-observations --target clif-jit` | `#4985` integrated package | `1 case(s): 1 passed, 0 refused (0 designed, 0 not-yet, 0 never), 0 not-applicable, failed: 0 [pass]` |
| `faber run --library-home native --device cpu corpus/product/query-observations` | `#4985` direct stdout check | `links=3 pairs=2 x_links=2 x_objs=1 untagged=C \| present=4 hole_len=4 \| containment=ok active_pubs=2 \| groups=5 filtered=4 multikey=6 pos=2 \| field_groups=2 labeled=5 \| p1=[103,106,105,104] p2=[102,101,108,107] price_sum=120 nulls=2` |
| `faber corpus corpus/behavior --filter query- --target clif-jit` | Absence predicates, labeled `at`, fresh `per`, named axis/record/multikey grouping, grouped aggregates, tuple composition, `query-roundtrip` | `56 case(s): 15 passed, 41 refused (41 designed, 0 not-yet, 0 never), 0 not-applicable, failed: 0 [pass]` |
| `faber corpus corpus/behavior --filter membership-glyph --target clif-jit` | `∈`/`∉`/`∋`/`∌` collections, ranges, spaces, literal substring containment | `22 case(s): 16 passed, 6 refused (6 designed, 0 not-yet, 0 never), 0 not-applicable, failed: 0 [pass]` |
| `faber corpus corpus/behavior --filter sort-triangle --target clif-jit` | Triangle sort keys `▲`/`▼`/`△`/`▽` and trailing `range`/`exclusive`/`inclusive` | `16 case(s): 7 passed, 9 refused (9 designed, 0 not-yet, 0 never), 0 not-applicable, failed: 0 [pass]` |
| `faber corpus corpus/behavior --filter function-space-rule-table --target clif-jit` | `#4970` explicit host rule-table lookup | `1 case(s): 1 passed, 0 refused (0 designed, 0 not-yet, 0 never), 0 not-applicable, failed: 0 [pass]` |
| `faber corpus corpus/reference --filter reducta-pro --target clif-jit` | `reducta-pro*` `en`/`la` reference concepts + multikey reject | `6 case(s): 5 passed, 1 refused (1 designed, 0 not-yet, 0 never), 0 not-applicable, failed: 0 [pass]` |
| `faber corpus corpus/device --filter grouped-record --target clif-jit` | `#4952`, `#4955`, and `grouped-record-sum-bad-layout` (`exit 65` match) | `3 case(s): 3 passed, 0 refused (0 designed, 0 not-yet, 0 never), 0 not-applicable, failed: 0 [pass]` |
| `faber corpus corpus/device --filter grouped-runtime-key --target clif-jit` | `#4953` plus `-neg` and `-high` (`exit 70` traps) | `3 case(s): 3 passed, 0 refused (0 designed, 0 not-yet, 0 never), 0 not-applicable, failed: 0 [pass]` |
| `faber corpus corpus/device --filter virtual-grouped --target clif-jit` | `#4954` (`virtual-grouped-named-axis`) | `1 case(s): 1 passed, 0 refused (0 designed, 0 not-yet, 0 never), 0 not-applicable, failed: 0 [pass]` |

### 3. Emit / reload (`roundtrip`, `convert`, and `ir export-dual`)

| Command | Scope | Observed result |
| --- | --- | --- |
| `faber corpus corpus/behavior --filter query- --target roundtrip` | Includes `query-roundtrip/en/main.fab` and `query-roundtrip/la/main.fab` (`#4950`) | `56 cases: 15 passed, 41 refused (41 designed, 0 not-yet, 0 never), 0 failed [pass]` |
| `faber corpus corpus/behavior --filter membership-glyph --target roundtrip` | Reverse & substring containment round-trip | `22 cases: 16 passed, 6 refused (6 designed, 0 not-yet, 0 never), 0 failed [pass]` |
| `faber corpus corpus/behavior --filter sort-triangle --target roundtrip` | Triangle sort & trailing range round-trip | `16 cases: 7 passed, 9 refused (9 designed, 0 not-yet, 0 never), 0 failed [pass]` |
| `faber corpus corpus/behavior --filter function-space-rule-table --target roundtrip` | `#4970` rule-table fixture round-trip | `1 case: 1 passed, 0 refused, 0 failed [pass]` |
| `faber corpus corpus/reference --filter reducta-pro --target roundtrip` | `reducta-pro*` concepts + `E1011` reject | `6 cases: 5 passed, 1 refused (1 designed, E1011), 0 failed [pass]` |
| `faber convert --to la` / `--to en` + `check` + `run` | `corpus/behavior/query-roundtrip/{en,la}/main.fab` (frontmatter reduced to `locale` only) | Both check `ok` and execute on `clif-jit` with exact stdout: `omitted=7,7`, `labeled=4027,4035`, `multi=3,5,8`, `mixed=11,5`, `legacy=[8.0, 0.0, 13.0]` |
| `faber ir export-dual` | `corpus/behavior/query-roundtrip/{en,la}/main.fab` | Refused in this build session with `non-neutral policy refused for dual export: active session, document frontmatter, or request violates neutral dual-cache policy` (both with corpus `[case.*]` frontmatter and with frontmatter reduced to `locale` only) |

### 4 & 5. CPU KIR (`--device cpu`) and live Apple Metal GPU (`--device metal`)

Every fixture below was run through all three commands at `e611d8f56`:

```sh
faber emit -t metal --library-home native <src>
faber run --library-home native --device cpu --stats-file <cpu.json> <src>
faber run --library-home native --device metal --stats-file <metal.json> <src>
```

CPU KIR and Metal GPU produced **byte-identical program stdout** on all six
fixtures, with `cpu_launch_count = 0` and `gpu_launch_count > 0` on every
Metal run.

| Fixture (origin) | `emit -t metal` | CPU KIR launches (`cpu` / `gpu`) | CPU peak bytes | Metal launches (`cpu` / `gpu` / distinct entries) | Metal peak bytes | H2D / D2H bytes | CPU ≡ Metal stdout |
| --- | --- | --- | ---: | --- | ---: | --- | --- |
| [`corpus/device/grouped-record-sum/src/main.fab`](../../corpus/device/grouped-record-sum/src/main.fab) (`#4952`) | `ok`, `58,751 B`, `15` kernels | `15 / 0` (`15` KIR stages) | `1,008` | `0 / 15` (`15` entries: `kir_k{0,3,6,9,12}_{init,chunks,combine}`) | `4,195,312` | `768 / 120` | Exact (`numeric: [3, 0, 9]`, `record: [3, 0, 9]`, `padded: [3, 0, 9]`, `numeric-wide: [3, 0, 9]`, `padded-wide: [3, 0, 9]`) |
| [`corpus/device/grouped-runtime-key-sum/src/main.fab`](../../corpus/device/grouped-runtime-key-sum/src/main.fab) (`#4953`) | `ok`, `30,133 B`, `9` kernels | `15 / 0` (`15` KIR stages) | `252` | `0 / 15` (`9` entries: `kir_k0_*` × 3, `kir_k6_*` × 1, `kir_k10_*` × 1) | `4,194,556` | `60 / 120` | Exact (`runtime: [3, 0, 9]`, `dyn: [3, 0, 9]`, `first: [12, 0, 0]`, `last: [0, 0, 12]`, `pos: [4, 3, 5]`) |
| [`corpus/device/virtual-grouped-named-axis/src/main.fab`](../../corpus/device/virtual-grouped-named-axis/src/main.fab) (`#4954`) | `ok`, `66,070 B`, `42` kernels | `42 / 0` (`42` KIR stages) | `528` | `0 / 42` (`42` entries: `virtual_group_{init,chunks,combine}` + `virtual_terms` where needed) | `4,194,832` | `8 / 152` | Exact (`masked_omit/label/expl: 30.0 20.0 30.0`, `filtered_omit/label: 1.0 0.0 1.0`, `presence_sum/expl: 0.0 0.0 3.0`, `presence_cnt: 2.0 0.0 1.0`, `equal_omit: 4023.0 4053.0`, `equal_label: 4024.0 4056.0`, `equal_split: 0.0 4055.0`, `multi: 7.0 5.0 0.0 5.0`, `reord: 7.0 0.0 5.0 5.0`) |
| [`corpus/device/virtual-grouped-sum/src/main.fab`](../../corpus/device/virtual-grouped-sum/src/main.fab) (baseline control) | `ok`, `31,707 B`, `19` kernels | `19 / 0` (`19` KIR stages) | `308` | `0 / 19` (`19` entries: `kir_k{0,5,10,14,19,24}_*` + `kir_k19_virtual_terms`) | `4,194,612` | `20 / 88` | Exact (`glyph: 7.0 5.0 0.0 5.0`, `word: 7.0 5.0 0.0 5.0`, `rows: 12.0 5.0`, `indexed: 70.0 50.0 0.0 50.0`, `masked: 30.0 30.0 0.0 30.0`, `wide: 300.0 276.0 0.0 276.0`) |
| [`corpus/device/grouped-record-shorthand/src/main.fab`](../../corpus/device/grouped-record-shorthand/src/main.fab) (`#4955`) | `ok`, `41,896 B`, `12` kernels | `12 / 0` (`12` KIR stages) | `340` | `0 / 12` (`12` entries: `kir_k{3,11,13,15}_{init,chunks,combine}`) | `4,194,644` | `196 / 72` | Exact (`shuf: 2010=3 2012=9`, `moved: 2010=3 2011=4 2012=5`, `zero: 2015=0 present=true`, `empty: 0 filtered: 0`, `numeric: [3, 0, 9]`) |
| [`corpus/behavior/function-space-rule-table/main.fab`](../../corpus/behavior/function-space-rule-table/main.fab) (`#4970`) | `ok`, `1,149 B`, `1` kernel | `1 / 0` (`1` KIR stage) | `80` | `0 / 1` (`1` entry: `kir_k3`) | `80` | `48 / 32` | Exact (`0→1`, `1→0`, `2→1`, `3→1`, `3→1`, `1→0`, `0→1`, `2→1`) |

### 6. Deliberate target, device, and semantic refusals

| Category | Case / command | Observed code / exit | Notes |
| --- | --- | --- | --- |
| Source target `E1765` (live-verified on `rust`) | `faber build -t rust --library-home native corpus/product/query-observations` | `E1765` (`exit 65`) | `finite function-space values and queries are not supported on the rust target` |
| Source target `E1765` (live-verified on `rust`) | `faber build -t rust --library-home native corpus/behavior/function-space-rule-table/main.fab` | `E1765` (`exit 65`) | Same target admission refusal |
| Source target `E1765` (manifest-pinned) | `13` manifests under `corpus/behavior/query-*/`, `corpus/behavior/function-space-rule-table/`, `corpus/product/query-observations/` | `[case.targets.{c,go,python,rust,swift,ts}]` = `["E1765"]` | `c`, `go`, `python`, `swift`, `ts` are not compiled into this `emit-rust,emit-metal` build |
| Non-mapping device kernel on `rust` | `faber build -t rust --library-home native corpus/device/grouped-record-sum/src/main.fab` | `exit 70` (plugin refusal) | `rustc` rejected emitted code (`planata`/`structa` device kernel surface) |
| Device mapping refusal `E1741` | `faber emit -t metal --library-home native corpus/behavior/function-space-device-reject/main.fab` | `E1741` (`exit 65`) | Lookup and application outside lane-form bounded `u8` ordinal table |
| C emitter containment refusal (source inspection) | `emitters-rs/c/src/expr/labels.rs` (`HirBinOp::Contains \| HirBinOp::NotContains`) | Unsupported (`"reverse membership"`) | `#4960` qualified Go, Python, Rust, Swift, and TS; C emitter is not compiled into this build |
| Device record layout refusal | `corpus/device/grouped-record-sum-bad-layout/src/main.fab` | CPU `E0478` (`exit 65`); Metal run `E0478` (`exit 65`); `emit -t metal` `E1747` (`exit 65`) | CPU / `emit -t metal`: `kernel device view element: f64 field`; Metal run: `kernel_target_requirements_not_met` (`f64` has no native Metal lane) |
| Device runtime-key bounds traps | `corpus/device/grouped-runtime-key-neg/src/main.fab`, `grouped-runtime-key-high/src/main.fab` | CPU `E0474` (`exit 70`); Metal `E0474` (`exit 70`) | Both backends trap with `E_DEVICE_KERNEL_FAULT: index out of range` (attributed to `launch:2`) |
| Query semantic/syntax refusals (`41` in `query-`) | `faber corpus corpus/behavior --filter query- --target clif-jit` | All `41` designed | `E0103` (1), `E0132` (5, duplicate grouping keys), `E0510` (2, `per` alias / projected before binder), `E0872`/`E0962`/`E0965`/`E1208` (2, absence-predicate type mismatch / outside query), `E0910` (2, partial labeled `at`), `E1008` (9, float/nullable/string grouping keys), `E1011` (1, positional rank mismatch), `E1031` (3, nullable string min/sum & fixed-bucket nullable), `E1032` (1, nullable count), `E2018`/`E2055` (1, static space capture), `E2024` (2, unknown/unrelated axis), `E2056` (1, field domain mismatch), `E2072` (1, unnamed tensor in labeled `at`), `E2073` (2, mixed labeled/unlabeled `at`), `E2074` (2, out-of-order labeled `at`), `E2075` (1, duplicate binding in labeled `at`), `E2077` (4, unknown/incompatible fresh `per` key), `E2078` (1, ambiguous fresh `per` key) |
| Membership refusals (`6` in `membership-glyph`) | `faber corpus corpus/behavior --filter membership-glyph --target clif-jit` | All `6` designed | `E0962` (3), `E0963` (1, empty unresolved), `E0965` (1), `E2030` (1, wrong space) |
| Triangle sort refusals (`9` in `sort-triangle`) | `faber corpus corpus/behavior --filter sort-triangle --target clif-jit` | All `9` designed | `E1061` (1, unordered key), `E2065` (1, range before source), `E2066` (1, arrow in triangle sort), `E2067` (1, duplicate direction), `E2068` (1, unknown key), `E2069` (1, ambiguous key), `E2070` (2, invalid/stepped range), `E2071` (1, empty keys) |
| Multikey fixed-bucket reject (`1` in `reducta-pro`) | `corpus/reference/reject/reducta/reducta-pro-multikey-reject.fab` | `E1011` (designed) | Fixed-bucket tensor result rank must equal key count |

### 7. Deferred / parked work outside first delivery (`#4933`)

The following items are explicitly **outside** Epic `#4933` first delivery and
are not claimed by the evidence above:

- `#4967`–`#4969`: general, lazy, and device-native function-space value representations
- `#4972`–`#4973`: non-host and automatic function-space rule tabulation
- `#4984`: additional sort orderings and locale collation rules
- `#4987`: broader device-native maps and extrema reductions
- Window functions, ranking, top-k query syntax, `HAVING`, and a dedicated `mean` keyword
- General implicit/automatic map conversions and automatic query fusion
- Nullable grouping keys (`E1008`)
- GPU backend execution on CUDA, AMD/ROCm, and WGSL/WebGPU (unverified on this macOS host)

## Independent finite observation and horizon oracle (#4673)

The self-contained host fixture
[`corpus/behavior/finite-observation-oracle/main.fab`](../../corpus/behavior/finite-observation-oracle/main.fab)
establishes an independent reference for finite observation traces and horizon
partitions over an eight-cell binary ring (256 boards, `b ∈ 0 ‥ 256`), with no
dependency on `space` mapping (`D → C`) or partition implementations:

- **Encoding, orientation, and initial time:** Cell `c ∈ 0 ‥ 8` sits at bit `c`
  of board `b` (cell 0 is LSB). Each transition rotates left toward cell 0 by
  one position (`next[c] = curr[(c + 1) % 8]`, wrapping cell 0 to cell 7;
  cross-checked against `b8.rotr(1)`). Initial time `t = 0` reads cell 0 of the
  unrotated board; horizon `h` reads times `0 … h` (`h + 1` outputs).
- **Verified properties:**
  - Across all 256 boards, horizons `0 … 8` yield group counts
    `[2, 4, 8, 16, 32, 64, 128, 256, 256]`; step 8 leaves all 256 singleton
    groups unchanged.
  - Every horizon `0 … 8` matches the independent closed-form bit-position
    oracle (`(1 ⇐ ((h + 1) ⊓ 8)) - 1`, `255` at 8 distinct cells) on **exact
    group membership** and full board coverage, not just counts. Horizon 0
    explicitly matches `[evens, odds]`.
  - Every board's simulated trace at every step `t ∈ 0 … 8` matches the
    independent `t % 8` bit read.
  - Splitting pair `(0, 16)` (bit 4 differs) agrees on all observations and
    shares a group at `h = 3`, then disagrees and splits into distinct groups at
    `h = 4`.
  - Degenerate regimes match exact partitions: no observations → `1` group of
    all 256 boards; constant observation (`h = 8`) → `1` group of all 256
    boards; full-state observation at `h = 0` → `256` singleton groups matching
    `h = 7` and `h = 8`.

### Verified route, limits, and refusals (#4673)

Verified on installed `faber 1.45.0-danger-zone` (no Rust rebuild):

| Route / Check | Observed result |
| --- | --- |
| `faber format --common --check corpus/behavior/finite-observation-oracle/main.fab` | Pass (`1 files already formatted`) |
| `faber check --library-home native --deny W0046 corpus/behavior/finite-observation-oracle/main.fab` | Pass (`ok`) |
| `faber run --library-home native corpus/behavior/finite-observation-oracle/main.fab` | Pass (`clif-jit`, exit `0`) |
| `faber corpus corpus/behavior --filter finite-observation-oracle --library-home native --target clif-jit` | Pass (`1 passed, 0 failed`, `409.585 ms`) |
| `faber corpus corpus/behavior --filter finite-observation-oracle --library-home native --target roundtrip` | Pass (`1 passed, 0 failed`, `447.386 ms`) |

Limits and remaining refusals observed during #4673:

- **Host-only independent oracle scope:** This fixture verifies the finite
  8-cell / 256-board host oracle in plain Faber. It does not exercise `space`
  mappings (`D → C`), relations, fields, source emitters, or device kernels;
  target refusals for finite function spaces (`E1765` on `c`, `go`, `python`,
  `rust`, `swift`, `ts`; `E1741` on `metal`) and structured point axes remain
  recorded in the sections below.
- **`faber corpus --target roundtrip` invocation:** Passing the single-case
  directory path (`corpus/behavior/finite-observation-oracle --target roundtrip`)
  exits `64` with `non-interpreter targets require a suite with a target recipe`;
  run via the suite path with `--filter finite-observation-oracle`.
- **MIR list index domain on `faber 1.45.0-danger-zone`:** Indexing a `list<T>`
  with an `unsigned` value passes `faber check` but fails `faber check --lower`
  with `E0470` (`invalid MIR: array index is not int`); the fixture converts
  computed indices to `signed` (`↦ signed ⊥ 0`) until MIR accepts `unsigned`
  list indices.
- **`return copy ring` on `faber 1.45.0-danger-zone`:** Rejected with
  `E0510`/`E0768` (`unknown identifier` on `copy`); `observe_full_state` copies
  explicitly via a loop.

## Structured point axes and repeated domains (#4395, #4411)

The following paired locale examples, cross-module oracle package, and flat
Cartesian product collision fixture verify the implemented Track 1 (`#4395`)
surface (`#4403`, `#4405`–`#4410`, `#4478`–`#4480`) in-process on `main`:

- **Formatter idempotency (`Preserve` and `Common`):**
  `CARGO_BUILD_JOBS=2 cargo test --locked -p radix-module --features hir-faber --lib structured_point_conformance_fixtures_format_idempotently`
  (covers `en`, `la`, `structured-point-oracle/domain.fab`, and `structured-point-oracle/main.fab`).
- **CLIF-JIT execution, portable HIR reload, host-MIR cache check, `E1765` source refusals, and `E1997` collision check:**
  `CARGO_BUILD_JOBS=2 cargo test --locked -p radix-program --features mir-clif,private-tests --lib structured_point_conformance_corpus_cases_run_on_clif_and_refuse_source_targets`

| Case | Locale / Shape | Observed result | Scope |
| --- | --- | --- | --- |
| [`corpus/reference/concept/structured-point-axes/structured-point-axes.fab`](../../corpus/reference/concept/structured-point-axes/structured-point-axes.fab) | `en` (`exclusive 4` / `exclusive 8`) | CLIF-JIT exit 0, stdout `32 1024 224 68768 16 2 1` | 32 workers, 1,024 positions (`AllPairs`), 224 directed links (`Link`), `link.sender.key()`, `ordinal()`/`indices()` round trips (domain and point receivers), filtered inner holes (`[0, 1, 2]` excluding `1`, `[10, 20, 30]` excluding `20`), guarded point store (`if w ∈ Senior`), zero owner allocation, zero network access. |
| [`corpus/behavior/structured-point-axes-la/main.fab`](../../corpus/behavior/structured-point-axes-la/main.fab) | `la` (`ante 4` / `ante 8`) | CLIF-JIT exit 0, stdout `32 1024 224 68768 16 2 1` | Paired Latin spelling (`spatium`, `punctum`, `longitudo()`, `capacitas()`, `ordinalis()`, `indices()`, `cum`/`sine`, `si w ∈ Senior`). |
| [`corpus/product/structured-point-oracle/`](../../corpus/product/structured-point-oracle/main.fab) (`faber.toml`, `domain.fab`, `main.fab`) | `en` cross-module package | CLIF-JIT exit 0, stdout `32 1024 224 68768 17` | Imports `Worker`, `Senior`, `AllPairs`, `Link`, `FilteredWorker`, `FilteredLink` across `./domain`; compares total link count and key sum against a scalar triple-loop oracle; verifies portable HIR reload preserves exact cardinalities (`32`, `16`, `1024`, `224`, `2`, `4`). |
| [`corpus/reference/reject/space-flat-product-collision/space-flat-product-collision.fab`](../../corpus/reference/reject/space-flat-product-collision/space-flat-product-collision.fab) | `en` negative fixture | Check rejected with `E1997` (`SpaceDuplicateAxis`) | Confirms flat Cartesian product `Worker × Worker` keeps its duplicate-axis refusal alongside named point axes. |

### Host-only vs. target-limited operations (#4411)

| Target / Route | Observed status | Exact diagnostic / boundary |
| --- | --- | --- |
| `clif-jit` (host) | **Executed live** | Pass on `en`, `la`, and cross-module `structured-point-oracle`; `Worker × Worker` rejected with `E1997`. |
| Formatter (`Preserve`, `Common`) | **Verified idempotent** | Both passes produce byte-identical output for `en`, `la`, `domain.fab`, and `main.fab`. |
| Portable HIR reload (`#4410`) | **Verified** | `encode_sexp` → `load_hir_sexp` preserves `Worker` (`32`), `Senior` (`16`), `AllPairs` (`1024`), `Link` (`224`), `FilteredWorker` (`2`), and `FilteredLink` (`4`). |
| Local host-MIR v2 cache | **Bypassed for imported space methods** | `structured-point-oracle/main.fab` calls `link.sender.key()` from `./domain`; `crates/radix-program/src/mir/lower_package.rs:2088-2101` intentionally bypasses `HostMirCache` when `imported_space_methods` is non-empty, producing byte-identical lowered MIR on repeat. |
| Source emitters (`c`, `go`, `python`, `rust`, `swift`, `ts`) | **Deliberately refused** | All six carry `[case.targets.*] diagnostics = ["E1765"]`; `radix_codegen_shared::reject_space_loop` emits `space_loop_target_unsupported_not_yet` (and `function_space_target_unsupported_not_yet` for finite function spaces). |
| Device lanes / kernels (`metal`, `cuda`, `amd`, `wgsl`, CPU KIR) | **Deliberately refused** | Nested point axes in device lanes decline with `MirError::not_yet` (`"space traversal axis domain"`, mapped to `E1741` on device targets); unresolved runtime-checked point stores in device kernels decline with `MirError::not_yet` (`"device runtime checked point destination membership"`). Covered by `radix-mir-lower` (`nested_point_device_lane_declines_cleanly`, `unresolved_point_membership_refuses_device_lowering`). |

### Noted follow-ups surfaced by #4411

1. **Flow-narrowed `p.ordinal()` inside `if w ∈ Senior`:** Under `#4478`
   (`crates/radix-semantic/src/passes/typecheck/control.rs:1652-1680`),
   `if w ∈ Senior` narrows `FactKey::Binding(w)` to `point<Senior>`. Inside the
   guarded branch, `w.ordinal()` therefore evaluates `Senior.ordinal(w)` (`0`)
   rather than `Worker`'s declared-domain ordinal (`16`). Explicit
   `Worker.ordinal(w)` and `back.ordinal()` (on `let point<Worker> back ← s`)
   both return `16`; capturing `let unsigned worker_ord ← w.ordinal()` before
   the guard preserves the outer ordinal as well. Track whether point-receiver
   intrinsics should read declared vs. flow-narrowed domains as a follow-up.
2. **Host-MIR v2 cache eligibility for imported space methods:** Extending
   `HostMirCache` (`crates/radix-program/src/mir/lower_package.rs:2088-2101`) to
   key `imported_space_methods` digests would enable warm host-MIR cache hits on
   cross-module packages like `structured-point-oracle`.

## Finite functions and wide counts (#4278)

The following host validation used an integrated local `faber 1.46.0` debug
build for #4278. The ordinary-space measurements below were
obtained separately. Run these commands from the repository root with the
matching compiler.

```sh
faber corpus corpus/reference/concept/function-space/function-space.fab --library-home native --target clif-jit
faber corpus corpus/behavior/function-space-la --library-home native --target clif-jit
faber corpus corpus/behavior/function-space-wide --library-home native --target clif-jit
faber corpus corpus/behavior/function-space-direct-only --library-home native --target clif-jit
faber corpus corpus/behavior/function-space-inverse-budget --library-home native --target clif-jit
faber corpus corpus/product/function-space-import --library-home native --target clif-jit
faber debug spaces corpus/reference/concept/function-space/symbolic-counts.fab
faber debug spaces --numeric corpus/reference/concept/function-space/symbolic-counts.fab
faber emit -t metal --library-home native corpus/behavior/function-space-device-reject/main.fab
```

| Case | Observed result | Scope |
| --- | --- | --- |
| [English reference](../../corpus/reference/concept/function-space/function-space.fab) | CLIF-JIT exit 0 | Six pixel/color pairs, eight binary images, nested frame/image calls, a refined two-pixel input, reduction, and both input values of closure vs ordinal-2 negation. |
| [Latin example](../../corpus/behavior/function-space-la/main.fab) | CLIF-JIT exit 0 | Latin spelling of the Boolean mapping, both applications and closure inverse. |
| [Wide counts](../../corpus/behavior/function-space-wide/main.fab) | CLIF-JIT exit 0 | A binary register over 1024 inputs, its 1025-bit count, and the all-set member's 1024-bit ordinal. An ordinary product of four 32-bit extents has a 129-bit count. |
| [Direct application](../../corpus/behavior/function-space-direct-only/main.fab) | CLIF-JIT exit 0 | Directly applies a proved constant closure over 300 inputs. |
| [Inverse budget](../../corpus/behavior/function-space-inverse-budget/main.fab) | Expected exit 70 and inverse-budget message | The same 300-input shape exceeds closure ordinal evaluation's bound. |
| [Imported mapping](../../corpus/product/function-space-import/main.fab) | CLIF-JIT exit 0 | A product package imports the input and function spaces and applies an indexed mapping across the module boundary. |
| [Symbolic counts](../../corpus/reference/concept/function-space/symbolic-counts.fab) | Inspection reports exact `2^(3 × 10^58)` in factored form. `--numeric` reports the 131072-bit budget. | The result records inspection only. |
| [Device refusal](../../corpus/behavior/function-space-device-reject/main.fab) | Metal emission refused with E1741 at lookup and application | Compilation refusal. GPU execution remains unverified. |

The executable reference and Latin, wide, direct-only and budget cases carry
target-specific E1765 expectations for the C, Go, Python, Rust, Swift and TS
source emitters. An integrated in-process development CLI for #4278
with mapping preflight exercised all six emitters against the English
reference, a count-only mapping without a closure, and an indexed and
closure-backed comparison without inverse. Each source was tested with
`--no-ir-cache` and twice with default cache settings. All 54 probes returned
E1765 and named the selected target. The repeated default runs do not establish
an IR cache hit. These probes did not execute emitted target programs.

The Metal fixture carries an E1741 target
expectation, verified by the explicit `emit` command above. GPU execution
remains unverified. The CLI's normal checked formatter reached a stable result
on the new non-reject examples. The parameterized `spatium.fab` reference
formats cleanly under both Preserve and `--common` since the #4149
fingerprint fixes.

The reject cases under `corpus/reference/reject/function-space-*` pin E0972
for the too-narrow count destination, E0877/E0825 for a key from another space,
and E2040/E0877/E0900 for an unproved closure call. In this snapshot E0972's
generic message refers to a signed literal. The fixture establishes rejection
and records the current diagnostic. The numeric count budget is 131072 bits.
The inspection display has an independent 4096-byte bound. The closure inverse
guard requires at most 256 admitted inputs, at most 256 dense positions for a
nonempty input, and `inputs × bit_length(codomain_count) ≤ 4096`. Naming the
space, representing one member, counting and visiting all members are distinct
operations. A factored count does not establish feasible enumeration.

Additional CLIF host validation covered ordinary rectangular key conversions
at `2^96` and `2^128`. A closure-backed mapping point can serve as a key through
the bounded ordinal route. Direct closure calls admit an in-bounds constant
lookup in the exact codomain, identity with a provable same-coordinate subset,
or one conditional on a Boolean input axis with proven branches. Captures and
nested conditionals are refused.

For an oversized concrete mapping codomain with a provable cardinality lower
bound of `2^64`, the lookup and application shortcut supports selected mapping
ordinals below `2^64`. An ordinal at or above that boundary reports a targeted
runtime refusal. This is a bound on that shortcut, and other mapping operations
retain their own admission and resource limits.

This page records end-to-end conformance and bounded-resource evidence for
#3064 (Part of #3018 · Phase 7 #3025). Every table separates **actual
execution** from **compilation / source inspection** and **cardinality
projections**. Spaces and tensors remain distinct; no case relies on implicit
conversion between them.

- **Compiler revision:** `faber 1.44.0` (`main` at `dfc538f6`, `arm64` macOS
  host with Apple Metal 4 GPU).
- **Commands:**
  - Source check: `faber check --library-home native --no-ir-cache --deny W0046 <path>`
  - Dual HIR export & reload: `faber ir export-dual -o <dual.fab> <neutral-src>` followed by `faber check --no-ir-cache <dual.fab>` and `faber run --no-ir-cache <dual.fab>`
  - Package v2 IR cache reload: `faber check <pkg>` (cold, then warm hit)
  - CLIF-JIT: `faber run --library-home native --no-ir-cache <path>`
  - Native AOT: `faber build -t clif --library-home native --no-ir-cache -o <out-dir> <path>`
  - Device parity & kernel inspection: `cargo test --locked -p faber-bundle --no-default-features --features emit-metal,emit-cuda --test virtual_space_parity -- --nocapture` (and with `emit-amd` for `amdgcn-gfx942` inspection)

## Acceptance matrix and linked corpus cases

| Case | Independent oracle & acceptance surface | Source check (`--deny W0046`) | Reload (dual HIR + v2 cache) | CLIF-JIT | Native (`clif`) | Device route |
| --- | --- | --- | --- | --- | --- | --- |
| [`corpus/behavior/space-conformance-oracle/main.fab`](../../corpus/behavior/space-conformance-oracle/main.fab) | Eight-point oracle from #3018 (`Patch<size 16>`): explicit indexed reference, 8 admitted members, untouched hole (`99`), sum `624`, per-row sums `[32, 80, 512]`, `argmax` winner `(8, 4)` (`samples() == 256`), 8 source-level visits/observations | Pass (`exit 0`, `231.0 ms`) | Pass (`dual_bytes=198,225 B`, reload `check` `139.3 ms`, reload `run` `exit 0` `158.1 ms`; v2 cache `22,107 B`, warm `163.9 ms`) | Pass (`exit 0`, `325.1 ms`) | Pass (build `828.4 ms`, exec `exit 0`, `82.0 ms`) | Host-only case (device parity verified in `virtual-space-parity` below) |
| [`corpus/behavior/space-conformance-observations/main.fab`](../../corpus/behavior/space-conformance-observations/main.fab) | `map from Patches` saving `values` + `valid` mask; saved sum (`624`) and min (`4`) vs direct reductions; guarded hole (`safe.valid[[1, 1]] == false`, excluded lane does not fault) | Pass (`exit 0`, `221.0 ms`) | Pass (`dual_bytes=128,302 B`, reload `check` `134.0 ms`, reload `run` `exit 0` `150.6 ms`; v2 cache `17,745 B`, warm `164.9 ms`) | Pass (`exit 0`, `268.9 ms`) | Pass (build `765.8 ms`, exec `exit 0`, `141.7 ms`) | Host-only case |
| [`corpus/behavior/space-conformance-apps/`](../../corpus/behavior/space-conformance-apps/main.fab) (`domain.fab` + `main.fab`) | Cross-module imported space (`domain.Image`) with imported point method `p.offset()` (4 resampled pixels) and derived space `Interior = domain.Grid { with ... }` (4 interior stencil cells, `-1.0` border untouched) | Pass (`domain.fab` `204.0 ms`, `main.fab` `233.4 ms`) | Pass (`dual_bytes=17,250 + 306,015 B`, reload `check` `142.8 ms`, reload `run` `exit 0` `162.0 ms`; v2 cache `30,254 B`, warm `166.9 ms`) | Pass (`exit 0`, `343.7 ms`) | Pass (build `760.3 ms`, exec `exit 0`, `76.7 ms`) | Host-only case |
| [`corpus/behavior/space-conformance-large/main.fab`](../../corpus/behavior/space-conformance-large/main.fab) | Two `0 ‥ 1_000_000` axes (**projection:** $10^{12}$ possible positions; compile-only, never executed exhaustively) | Pass (`exit 0`, `223.3 ms`) | Pass (`dual_bytes=24,046 B`, reload `check` `129.7 ms`; v2 cache `9,950 B`, warm `212.3 ms`; not run) | Not run (compile-only) | Built compile-only (`658.5 ms`, `2,528,024 B`; not run) | Host compile-only (large 1M-point device virtual reduction verified in `virtual-space-parity`) |
| [`corpus/device/virtual-space-parity/`](../../corpus/device/virtual-space-parity/src/main.fab) | 10 `@ public kernel`s (`11` monomorphized KIR entries): masked virtual writes, nested bounded serial inner space, generic `pixels<size N>`, direct `u64`/`f32` virtual reductions, whole-domain & grouped `argmax`/`argmin` with holes/ties, and `large_virtual_sum` over `1,000,000` points | Pass (`exit 0`) | Covered by device bundle compilation | Covered via CLIF host driver + KIR | — | **Executed live:** CPU KIR (`cranelift`) and Apple Metal (`metal4`), 11 entries / 22 launches / 0 `old_path` fallbacks, exact match against independent Rust oracle (`1e-5` rel tol on `f32`) |

Additional focused corpus cases verified (`check` + `clif-jit` `exit 0` at `dfc538f6`):
- Public language reference: [`corpus/reference/keyword/spatium/spatium.fab`](../../corpus/reference/keyword/spatium/spatium.fab)
- Host space composition & size-witness image: [`corpus/behavior/space-composed-host/main.fab`](../../corpus/behavior/space-composed-host/main.fab), [`corpus/behavior/space-size-witness-image/main.fab`](../../corpus/behavior/space-size-witness-image/main.fab)
- Typecheck binder diagnostics: `corpus/behavior/typecheck/space-loop-binders`, `corpus/behavior/typecheck/space-loop-binder-arity`, `corpus/behavior/typecheck/space-loop-generic`

## Compilation cost, generated code size, workspace bytes, and evaluation counts

### Host conformance fixtures (measured figures)

| Case | Source bytes | Dual HIR bytes | MIR lines / bytes | Native `clif` binary / `__TEXT` bytes | Logical tensor workspace (author-declared) | Source-level observation count |
| --- | ---: | ---: | --- | --- | --- | --- |
| `space-conformance-oracle` | 2,321 B | 198,225 B | 19,594 lines / 792,373 B | 2,610,664 B / 2,195,456 B | `96 B` (`2 × tensor<u32, [3, 3]>` + `tensor<u64, [3]>`) | `8` admitted point visits & `samples()` calls (source counter, not compiler-instrumented) |
| `space-conformance-observations` | 1,717 B | 128,302 B | 20,771 lines / 833,304 B | 2,592,808 B / 2,179,072 B | `162 B` (`2 ×` (`tensor<i64, [3, 3]>` + `tensor<bool, [3, 3]>`)) | `9` grid positions (`8` admitted, `1` masked hole) |
| `space-conformance-apps` | 2,616 B (`342 + 2,274`) | 323,265 B (`17,250 + 306,015`) | Multi-file package | 2,591,448 B / 2,179,072 B | `144 B` (`2 × tensor<f32, [4, 4]>` + `tensor<f32, [2, 2]>`) | `4` resampled pixels + `4` interior stencil cells (source counters) |
| `space-conformance-large` | 467 B | 24,046 B | **1,413 lines / 56,618 B** (`17` basic blocks, **`0` heap/tensor/list mentions**) | **2,528,024 B / 2,129,920 B** | **`0 B`** (no tensor or table allocated; scalar loop counters only) | **Not run** (`10^12` is a domain-cardinality projection, not a measured execution) |

Notes:
- Native `clif` executable sizes (`~2.53–2.61 MiB`, `__TEXT ~2.13–2.20 MiB`)
  include the statically linked CLIF host runtime. The `10^12`-point
  `space-conformance-large` binary (`2,528,024 B`) and MIR (`56,618 B`, `17`
  basic blocks, `0` heap/tensor allocations) are smaller than the `9`-point
  oracle, confirming that virtual space iteration lowers to scalar loop nests
  with bounded compile-time and code-size cost independent of domain
  cardinality.
- Source-level `visits`, `observations`, `samples`, and `cells` counters count
  admitted iterations observed inside user code; they are distinct from
  compiler-instrumented operation counts.

### Device parity fixture (`corpus/device/virtual-space-parity`)

| Route | Verification class | KIR entries / stage launches | Runtime allocation & transfer (measured) | Per-kernel scratch highlights |
| --- | --- | --- | --- | --- |
| CPU KIR (`cranelift`) | **Actual live execution** | 11 entries / 22 CPU launches (`0` GPU, `0` `old_path` fallbacks) | `peak_allocated_bytes = 4,203,092 B`, `host_fresh_output_bytes = 156 B`, `downloaded_bytes = 196 B` | `fill_patches` (`k0`), `nested_row_sums` (`k1`), `pixels<2/4>` (`k29`/`k30`): `0 B` scratch, single output buffer, no dummy input |
| Apple Metal (`metal4`) | **Actual live GPU execution** + MSL inspection | 11 entries / 22 GPU launches (`0` CPU, `0` `old_path` fallbacks) | `peak_allocated_bytes = 4,203,092 B`, `host_fresh_output_bytes = 156 B`, `downloaded_bytes = 196 B` | `large_virtual_sum` (`k23`, `1,000,000` points): `2` stages, **`virtual_partials: i64[1024]` (`8,192 B` logical scratch)**, **no 1,000,000-element source or staging buffer** |

## Per-target execution, compilation, and refusal ledger

| Target | Class | Result | Exact observed evidence / refusal |
| --- | --- | --- | --- |
| `clif-jit` (host) | Executed live | Pass | `exit 0` on `oracle`, `observations`, `apps`, `spatium`, `space-composed-host`, `space-size-witness-image`; `large` intentionally not run |
| `clif` (native AOT) | Built & executed live | Pass | Built and ran `exit 0` on `oracle`, `observations`, `apps`; built compile-only on `large` (`658.5 ms`) |
| `cranelift` (CPU KIR) | Executed live | Pass | 11/11 KIR entries, 22/22 stage launches, 0 fallbacks, exact match against independent Rust host oracle |
| `metal4` (Apple Metal 4) | Executed live + inspected | Pass | 11/11 KIR entries, 22/22 GPU stage launches, 0 CPU fallbacks, 22/22 MSL entries, exact match against CPU KIR and Rust oracle |
| `metal` (MSL) | Compiled & inspected only | Admitted | 22/22 MSL stage kernels emitted with 0 errors |
| `nvptx-sm80` (CUDA PTX) | Compiled & inspected only | Admitted | 22/22 PTX `.visible .entry` kernels emitted with 0 errors; no host `call.uni` calls (not executed on CUDA hardware on this host) |
| `amdgcn-gfx942` (AMDGCN LLVM IR) | Compiled & inspected only | Admitted | 22/22 `define amdgpu_kernel void @kir_*` entries emitted with 0 errors (not executed on AMD hardware on this host) |
| `wgsl` | Compiled & inspected only | Refused | `printer refused wgsl: target wgsl is not compiled in` when `emit-wgsl` is omitted from the bundle |
| `c` (HIR target) | Device corpus contract | Refused | `E1765` (device kernel launch refused by C HIR target; pinned in `corpus/device/virtual-space-parity/case.toml`) |
| `fhir` (single-unit emit) | CLI refusal | Refused | `E0002`: single-unit FHIR emission is retired; use `emit --target hir` or `ir export-dual` |

## Remaining limitations and tracked follow-ups

1. **Grouped virtual reduction staging fusion (#3382):** Grouped virtual
   arg-extrema (`winners_by_row`, `winners_by_col` — `k15`, `k19`) currently
   run a 4-stage pipeline (`virtual_terms`, `virtual_group_init`,
   `virtual_group_chunks`, `virtual_group_combine`) with product-sized
   `virtual_terms` / `virtual_membership` scratch rather than fusing the
   virtual point expression directly into the grouped reduction kernel. Scalar
   and whole-domain virtual reductions (`patch_sum`, `patch_weighted_f32`,
   `winning_patch`, `winning_tied`, `large_virtual_sum`) already fuse into
   2 stages without `virtual_terms` scratch.
2. **IDE & cross-module polish (#3328, #3330, #3362):** Derived-space IDE
   navigation/completion and refined point import polish remain tracked as
   non-blocking follow-ups.
3. **Factored optimization epic (#3068):** Algebraic factoring of separable
   space reductions and extrema is intentionally deferred to a dedicated
   follow-up optimization epic.
4. **Formatter round-trip on parameterized spaces:** Parameterized
   `space Patch<size Side>` declarations format cleanly under Preserve,
   `--common`, `--canonical`, and `--compact` (#4149). Single-file
   `format --common` on a file with a relative `./domain` space import still
   reports `E0049`. Semantic checking, `ir export-dual`, `clif-jit`, native
   `clif`, and device KIR execution are unaffected.
5. **Standalone package IR export:** `faber ir export-standalone` requires a
   reduced-package cache generation; reload conformance above is therefore
   verified via `faber ir export-dual` (`+++ sexp hir`) and warm `target/faber/ir/v2`
   package cache reloads rather than `ir export-standalone`.
