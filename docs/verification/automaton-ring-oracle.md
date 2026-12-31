# Eight-cell ring automaton host oracle and snapshot-safe field reuse (#4446)

> **Evidence posture:** This page records **executed** host conformance evidence for [`faberlang/faber#4446`](https://github.com/faberlang/faber/issues/4446), closing Track 5 (`#4399`) under Epic `#4374`. Both public fixtures use bounded table construction over `tensor<u8, [256]>` and `field<BoardSlot, point<Board>>` with no relaxation of closure admission, and keep the scalar reference oracle independent of ordinal lowering.

## Related contracts and evidence

- [`docs/design/domain-indexed-fields.md`](../design/domain-indexed-fields.md) — approved field layout, snapshot, masked-bridge, and failure-phase contract (`#4439`).
- [`docs/design/function-space-targets.md`](../design/function-space-targets.md) — finite function-space digit order, closure inversion limits, and target refusal matrix (`#4278`, `#4417`, `#4455`).
- [`docs/design/space-map-observations.md`](../design/space-map-observations.md) — space `map` `{ values, valid }` observation record contract (`#3060`, `#3061`).
- [`docs/verification/space-conformance.md`](./space-conformance.md) — ordinary spaces, structured point axes, finite function spaces, and independent observation oracle (`#3064`, `#4278`, `#4411`, `#4673`).
- [`docs/verification/point-indexed-ownership.md`](./point-indexed-ownership.md) — Track 6 host ownership verification evidence (`#4454`).

## Public fixtures

| Fixture | Role | Key properties |
| --- | --- | --- |
| [`corpus/behavior/automaton-ring-oracle/main.fab`](../../corpus/behavior/automaton-ring-oracle/main.fab) | Single-file behavior oracle (`en`) | Orientation pin, all **65,536** one-step results (`256 rules × 256 boards`), gen-256 table via **8** doubling compositions, zero-copy vs explicit snapshot verification, and masked-field observation round-trip + mask-mismatch rejection. |
| [`corpus/product/automaton-ring-snapshot/`](../../corpus/product/automaton-ring-snapshot/main.fab) ([`domain.fab`](../../corpus/product/automaton-ring-snapshot/domain.fab), [`faber.toml`](../../corpus/product/automaton-ring-snapshot/faber.toml)) | Multi-file product package (`en`) | Cross-module export/import of `Cell`, `Bit`, `Nbhd`, `Board`, `Rule`, `BoardSlot`, `RingSample`, `read_transition`, and `write_transition`; snapshot retention across live mutation; masked-field bridge across module boundary. |

## Neighborhood digit orientation (`LastInputFastest` vs. Wolfram numbering)

Both `Board = Cell → Bit` and `Rule = Nbhd → Bit` follow the finite function-space `LastInputFastest` digit convention:

- **Board (`Cell → Bit`):** Cell `i ∈ 0‥8` occupies bit `7 - i` of the 8-bit ordinal (`Cell[0]` is MSB weight `128`, `Cell[7]` is LSB weight `1`).
- **Ring neighborhood:** At cell `i`, `left = (i + 7) % 8`, `center = i`, `right = (i + 1) % 8`, and `pat = left * 4 + center * 2 + right ∈ 0‥8`.
- **Rule (`Nbhd → Bit`):** Pattern `pat` occupies bit `7 - pat` of `Rule.ordinal(rule)` (`Nbhd[0]` is MSB weight `128`, `Nbhd[7]` is LSB weight `1`).
- **Wolfram numbering correspondence:** Standard Wolfram rule numbering places pattern `000` at bit `0` (LSB) and `111` at bit `7` (MSB), so `Rule.ordinal(rule) = reverse_bits_8(wolfram_code)`.

The oracle pins this orientation explicitly with asymmetric single-cell boards:

| Rule | Wolfram code | `Rule.ordinal` (`LastInputFastest`) | Asymmetric check from `Board[1]` (`Cell[7] = 1`) | Period-256 note |
| --- | ---: | ---: | --- | --- |
| Shift-left (`next[i] = right`) | `170` (`0b10101010`) | `85` (`0b01010101`) | `Board[2]` (`Cell[6] = 1`); from `Board[128]` wraps to `Board[1]` | Period 8 on 8-cell ring; gen 256 is identity (checksum `32640 = 255 × 256 / 2`) |
| Shift-right (`next[i] = left`) | `240` (`0b11110000`) | `15` (`0b00001111`) | `Board[128]` (`Cell[0] = 1`) | — |
| Rule 110 | `110` (`0b01101110`) | `118` (`0b01110110`) | `Nbhd[0]→0`, `Nbhd[1]→1`, `Nbhd[4]→0`, `Nbhd[7]→0` | All 9 snapshots (`gen 1..256`) match direct stepping (gen-256 checksum `35190`) |

## Acceptance claim and observed evidence

| Requirement | How verified | Observed result |
| --- | --- | --- |
| Bounded table construction (no relaxed closure admission) | `build_rule_table_buf` evaluates `step_typed(Rule[r], Board[b])` into `tensor<u8, [256]>`, then views it as `field<BoardSlot, point<Board>>` | Executed cleanly; no closure admission relaxed. |
| Independent scalar oracle | `step_scalar(rule_bits, board_bits)` uses plain integer shifts, masks, and modulo with no `space`, `point`, or `.ordinal()` lowering | Exact match on all tested pairs and generations. |
| All 65,536 one-step results (`256 rules × 256 boards`) | `verify_all_65536_one_step` checks `field<BoardSlot, point<Board>>[BoardSlot[b]]` (built via `step_typed`) against `step_scalar(r, b)` for all `r ∈ 0‥256`, `b ∈ 0‥256` | `65536` checked, 0 mismatches. |
| Generation-256 table after 8 doubling compositions | `compose_double_buffer` computes `dst[s] = src[src[s]]` alternating `buf_a` / `buf_b` for `gen 1 → 2 → 4 → 8 → 16 → 32 → 64 → 128 → 256`; `assert_board_snapshots` steps each board directly 256 times and compares all 9 snapshots | Rule 110 (`Rule[118]`): checksum `35190`. Shift-left (`Rule[85]`): checksum `32640`. All 9 snapshots match direct stepping and final `buf_a` / `buf_b` contents (`gen 256` / `gen 128`). |
| Zero-copy view sharing vs. retained snapshot independence | `verify_zero_copy_vs_snapshot` mutates `live[BoardSlot[1]] ← Board[42]` and checks both `backing[[1]]` and copied `snap[BoardSlot[1]]`; `verify_gen256_and_snapshots` retains 9 explicit copies across 8 swaps; `automaton-ring-snapshot` mutates live buffer to `Board[99]` and reads `snap[BoardSlot[1]]` | `backing[[1]] ≡ 42` (zero-copy write-through), `snap[BoardSlot[1]] ≡ 0` (isolated copy), imported `snap[BoardSlot[1]] ≡ 2` (unchanged after swap/mutation). |
| Masked-field behavior & hole vs. real zero (`#4443`) | `RingSample` (`exclusive 8`, `without index ≡ 3`): `map` record `{ values, valid }` bridged to `field<RingSample, unsigned, via masked>` and back | `obs.values[[0]] ≡ 0, obs.valid[[0]] ≡ true` (admitted zero); `obs.values[[3]] ≡ 0, obs.valid[[3]] ≡ false` (excluded hole); `mf[RingSample[3]] ≡ 4` (shifted past hole); flipped `bad_valid[[3]] ← true` rejected at runtime formation. |
| Cross-module domain counts & contract reuse (`#4445`) | `faber-bare debug spaces --numeric corpus/product/automaton-ring-snapshot/domain.fab` and `corpus/product --filter automaton-ring-snapshot` | Exact counts: `Cell: 8`, `Bit: 2`, `Nbhd: 8`, `Board: 256`, `Rule: 256`, `BoardSlot: 256`, `RingSample: 7`; product run exit `0`, stdout `256 7`. |

## Representation costs vs. mathematical payload size

The theoretical minimum bit width of an ordinal is tracked separately from the dense tensor carrier and the CLIF host runtime representation of a live `point<M>` value:

| Object / structure | Cardinality | Mathematical payload | Backing carrier / layout | Byte cost | Notes |
| --- | ---: | ---: | --- | ---: | --- |
| `Cell` / `Nbhd` | `8` | `3` bits | Domain coordinate | — | Axis indices `0‥8` |
| `Bit` | `2` | `1` bit | Domain coordinate | — | Axis values `0‥2` |
| `Board = Cell → Bit` | `256` | `8` bits (`1` B) | Compact `u8` carrier (in fields) | `1` B / slot | `256/256` patterns canonical (`0` unused) |
| `Rule = Nbhd → Bit` | `256` | `8` bits (`1` B) | Compact `u8` carrier (in fields) | `1` B / slot | `256/256` patterns canonical (`0` unused) |
| Single transition table (`field<BoardSlot, point<Board>>`) | `256` entries | `256` B (`2,048` bits) | `tensor<u8, [256]>` | `256` B | Zero mask tensor (compact domain) |
| Double-buffer ping-pong working set (`buf_a`, `buf_b`) | `2 × 256` entries | `512` B | Two `tensor<u8, [256]>` | `512` B | Minimum storage for out-of-place doubling |
| Full retained doubling archive (`gen 1..256`, 9 snapshots) | `9 × 256` entries | `2,304` B | Nine `tensor<u8, [256]>` | `2,304` B | Explicit copies isolate every historical generation |
| Full one-step table (`256 rules × 256 boards`) | `65,536` entries | `65,536` B (`64` KiB) | Dense `u8` (if materialized) | `65,536` B | Fixture constructs one 256-B rule table at a time |
| Live host `point<Board>` / `point<Rule>` value | `1` point | `8` bits (`1` B) | CLIF host tuple `[i64 tag, inf payload]` | `> 1` B (heap-backed `inf` past inline width) | Packed into `1` B `u8` on field store; unpacked on read |
| Masked `RingSample` (`field<RingSample, unsigned, via masked>`) | `7` admitted / `8` capacity | `7 × 8` B (`56` B) payload | `values: tensor<unsigned, [8]>` (`64` B) + `valid: tensor<bool, [8]>` (`8` B) | `72` B | Includes initialized default cell for excluded index `3` + 1-B/cell validity mask |

Contrast with partial-range mapping carriers (covered by `#4444`): `Board` and `Rule` fill `u8` completely (`256/256` values canonical), whereas a smaller mapping such as `TriMap = Tri → Tri` (`27` members in `u8`) leaves `229` unused bit patterns that checked formation, reads, and writes reject at runtime.

## Masked-field behavior and support boundaries

- **Authoritative validity mask (`#4443`):** An observation record `record<values: tensor<unsigned, [8]>, valid: tensor<bool, [8]>>` distinguishes real zero `(0, true)` at index `0` from excluded hole `(0, false)` at index `3`.
- **Exact mask validation on formation:** Bridging to `field<RingSample, unsigned, via masked>` rejects any disagreement between `valid` and the declared domain before reads are allowed (`bad_valid[[3]] ← true` is caught explicitly in `verify_masked_ring_sample`).
- **Compact vs. masked indexing:** Inside `RingSample`, `RingSample[0]` reads index `0` (real zero `0`), while `RingSample[3]` reads position `4` (`4`, shifted past excluded index `3`).
- **Unsupported masked mapping-point elements:** Per `#4443`, masked fields currently admit native dense scalar elements only; `field<D, point<Board>, via masked>` remains explicitly refused.
- **Explicit copy for snapshots:** Compact and masked field views (`tensor ↦ field<...>`) are zero-copy views over caller-owned backing storage. Retaining an immutable historical snapshot across buffer reuse or swaps requires an explicit backing copy (`copy_board_buf`), as demonstrated by both fixtures.

## Exact commands and measured results (`faber 1.46.0` debug `faber-bare`)

| Command | Observed result |
| --- | --- |
| `./target/debug/faber-bare check --library-home native --deny W0046 corpus/behavior/automaton-ring-oracle/main.fab` | Pass (`ok`; emits `W0020` on `mut dst_buf` — see observation below) |
| `./target/debug/faber-bare check --library-home native --deny W0046 corpus/product/automaton-ring-snapshot/domain.fab` | Pass (`ok`) |
| `./target/debug/faber-bare check --library-home native --deny W0046 corpus/product/automaton-ring-snapshot/main.fab` | Pass (`ok`) |
| `./target/debug/faber-bare format --common --check corpus/behavior/automaton-ring-oracle/main.fab corpus/product/automaton-ring-snapshot/domain.fab` | Pass (`2 files already formatted`) |
| `./target/debug/faber-bare debug spaces --numeric corpus/product/automaton-ring-snapshot/domain.fab` | Pass (`Cell: exact 8`, `Bit: exact 2`, `Nbhd: exact 8`, `Board: exact 256`, `Rule: exact 256`, `BoardSlot: exact 256`, `RingSample: exact 7`) |
| `./target/debug/faber-bare corpus corpus/product --filter automaton-ring-snapshot --library-home native --target clif-jit` | Pass (`1 passed, 0 failed`, stdout `256 7`, `841.616 ms`) |
| `./target/debug/faber-bare corpus corpus/behavior --filter automaton-ring-oracle --library-home native --target clif-jit` | Pass (`1 passed, 0 failed`, stdout `65536 35190 32640 7`, `77.04 s` wall / `59.25 s` user on unoptimized debug build) |
| `./target/debug/faber-bare corpus corpus/behavior --filter automaton-ring-oracle --library-home native --target roundtrip` | Pass (`1 passed, 0 failed`, `851.726 ms`) |
| `./target/debug/faber-bare check --library-home native --device metal corpus/behavior/automaton-ring-oracle/main.fab` | Host check `ok` with `I0003` device-eligibility rejection on all automaton functions (outside supported device subset) |

## Target refusals and out-of-scope observations

1. **Source emitters (`c`, `go`, `python`, `rust`, `swift`, `ts`):** Both fixture manifests pin `[case.targets.*] diagnostics = ["E1765"]`, matching [`docs/design/function-space-targets.md`](../design/function-space-targets.md). This local verification used `faber-bare` (host-only, no external source-emitter plugins linked), so source-emitter `E1765` execution was not re-run in this session.
2. **Device lowering:** Device eligibility check (`--device metal`) reports `I0003` on all functions in `automaton-ring-oracle/main.fab`. Device/KIR field and mapping-point lowering remain tracked outside `#4446` (`#4459`–`#4460`, `#4401`).
3. **Observed mutability-tracking gap on `tensor ↦ mut field<...>`:** Converting a read-only `let tensor<u8, [256]>` binding to `mut field<BoardSlot, point<Board>>` is currently accepted without `E1662` deep read-only rejection and allows writes through the view to mutate the source tensor (`backing[[1]] ≡ 42`). Conversely, `mut` source bindings/parameters mutated only through such a view trigger `W0026` (`backing`, `buf_a`) or `W0020` (`compose_double_buffer`'s `mut dst_buf`). Tracked outside `#4446` scope (no compiler Rust edits in this PR).
4. **Pre-existing single-file `format --common` limit on cross-module product entries:** `format --common --check corpus/product/automaton-ring-snapshot/main.fab` reports `E0872` on `domain.read_transition(...)` return-type comparison because standalone format does not resolve imported return types (same pre-existing behavior noted in [`point-indexed-ownership.md`](./point-indexed-ownership.md)). Full `check --library-home native --deny W0046` and `corpus/product --target clif-jit` pass cleanly.
5. **Debug CLIF-JIT latency note:** Executing all 65,536 `step_typed` evaluations (1,048,576 `Board`/`Rule` mapping applications) plus 131,072 direct scalar steps took `59.25 s` user CPU (`77.04 s` wall) on the unoptimized debug `faber-bare` build; a standalone 65,536-call `step_scalar` micro-probe measured `6.96 s`. The product package `automaton-ring-snapshot` executes in `0.84 s`.
