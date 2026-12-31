# Point-indexed ownership verification evidence

> **Current evidence vs. target specification:** This page records **executed**
> conformance evidence for Track 6 (`#4400`) and its closing integration proof
> (`#4454`), verified against the reviewed host-owner contract in
> [`docs/design/point-indexed-ownership.md`](../design/point-indexed-ownership.md)
> and the Track 1/2 space conformance baseline in
> [`docs/verification/space-conformance.md`](./space-conformance.md).
> Per `#4374`, the owner lifecycle is proved on the host **before** freezing a
> public Norma owner API.

## Verification surfaces

Two complementary integration proofs cover the exact motivating domain (`Worker`
= 4 teams × 8 slots = **32** workers, `Link` = **224** directed same-team
non-self links → **448** endpoint occurrences, `Topology = Link → Bit` =
**2²²⁴** configurations):

1. **Public Faber product package (`corpus/product/point-indexed-ownership/`):**
   Combines imported `Bit`, `Worker`, `Link`, `Topology`, and `Config` spaces
   with two ordinary Faber simulation owner tables (`SimOwner`,
   `WorkerInstance`, `SimCounters` — no unapproved Norma owner syntax).
   - Eager output: `64 64 899 64` (64 factory calls = 32 + 32; 64 distinct
     instances across both owners; 899 resolutions = 448 + 448 link endpoints
     plus 3 isolation checks; 64 LIFO teardowns = 32 + 32).
   - Lazy output: `9 115 9` (8 team-0 workers demanded across 56 links / 112
     endpoints in simulation A + 1 worker in simulation B = 9 factory calls;
     115 resolutions including repeat/cross-owner checks; 9 LIFO teardowns).
   - Source emitters (`c`, `go`, `python`, `rust`, `swift`, `ts`) carry
     `diagnostics = ["E1765"]`, matching `structured-point-oracle` and
     `composite-mapping-import`.
2. **Rust host-owner integration test (`crates/faber-compiler-host/src/owner_two_sim_test.rs`):**
   Exercises the actual Track 6 host stack (`OwnerDomain`, `EagerOwner`,
   `ManagedOwner`, `LazyOwner`, `OwnerAddress`, `PlacementEpoch`,
   `PlacementMetadata`, `MockOwnerResolver`, `SessionAdapter`, and
   `HostedDriver`) over the exact 32-worker / 224-link / 448-endpoint-occurrence
   topology across two independent simulations:
   - `two_sim_eager_identity_isolation_and_teardown`
   - `two_sim_lazy_single_flight_and_isolation`
   - `two_sim_hosted_adapter_and_mock_relocation`

## Acceptance claim and observation matrix (`#4454`, `#4447`)

| Claim / ID | Requirement | Verified by | Observed result |
| --- | --- | --- | --- |
| I-1 | Describing `Worker`, `Link`, `Topology`, and `Config` invokes **0** factories | `point-indexed-ownership/main.fab` (`inspect_domains_without_factory`), `two_sim_eager_identity_isolation_and_teardown` | `factory_calls == 0` after checking `Bit` (`2`), `Worker` (`32`), `Link` (`224`, capacity `1024`), `Topology` (`2^224`), `Config` (`4 * 2^224`). |
| I-2 | Inspecting all **224** links (**448** endpoint occurrences) creates **0** workers | `point-indexed-ownership/main.fab`, `two_sim_eager_identity_isolation_and_teardown` | `observed == 448`, `factory_calls == 0`. |
| I-3 | Each complete traversal of `Link` resolves **448** endpoints through exactly **32** eager instances per owner | `point-indexed-ownership/main.fab`, `two_sim_eager_identity_isolation_and_teardown` | `distinct_a == 32`, `distinct_b == 32`, `resolutions_a == 448`, `resolutions_b == 448`, `0` extra factory calls. |
| I-4 | Two independent eager owners hold **64** live, isolated instances (`32 + 32`) | `point-indexed-ownership/main.fab`, `two_sim_eager_identity_isolation_and_teardown` | Distinct `OwnerId`s, distinct `OwnerKey`s, disjoint instance ID sets (`32 + 32 = 64`). |
| I-5 | One-owner mutation is visible via a second handle to the same key and isolated from all other keys and the second owner | `point-indexed-ownership/main.fab` (`verify_isolation`), `two_sim_eager_identity_isolation_and_teardown`, `two_sim_lazy_single_flight_and_isolation` | Mutating `(1, 2)` in owner A is visible on handle 2 in A; all other 31 entries in A and all 32 entries in B stay unchanged. |
| I-6 | Proven subset keys normalize to the parent entry | Covered in `#4448` (`crates/faber-compiler-host/src/owner_key_test.rs`: `owner_key_normalizes_and_rejects`) | Pass in existing host test suite. |
| I-7 | Relocation advances `PlacementEpoch` without changing `OwnerAddress` and rejects stale-epoch delivery | `two_sim_hosted_adapter_and_mock_relocation`, `#4452` (`owner_address_test.rs`), `#4453` (`owner_session_adapter_test.rs`) | Rebinding `(1, 2)` keeps `lease_a1.address() == lease_a0.address()`, advances epoch `0 → 1`, rejects old lease with `StaleEpoch { expected: 0, current: 1 }`, accepts epoch `1`. |
| I-8 | Ephemeral `SessionHandle` stays off the wire; `RoutedAddress` separates `address` and `epoch` | `two_sim_hosted_adapter_and_mock_relocation` | `RoutedAddress` encode/decode round-trips cleanly with `epoch` outside `address`; `DomainRevisionMismatch` rejected before touching state. |
| I-9 / I-10 | Empty owners, holes, unrelated domains, and unaffordable domains refuse before invoking any factory | `two_sim_eager_identity_isolation_and_teardown`, `owner_key_test.rs` | `OwnerDomain::new` over `Topology` returns `Err(OwnerKeyError::UnresolvedDomain)`; under-budgeted `Worker` eager init (`capacity 32 > budget 10`) returns `Err(EagerInitError::Domain(OwnerKeyError::Unaffordable))` with `0` factory calls. |
| Lazy single-flight | Concurrent demand on one key executes **1** factory call; repeated lookups reuse the instance; independent owner stays isolated | `two_sim_lazy_single_flight_and_isolation` (deterministic `Barrier`s, no sleeps), `point-indexed-ownership/main.fab` (`run_lazy_proof`) | Concurrent `get_or_init` returns identical `EntryHandle` with `1` factory call; 56 team-0 links (112 endpoints) create `8` workers; simulation B creates `1` isolated worker. |
| Exactly-once LIFO teardown | Each created instance is destroyed once in reverse order; repeated `close()` triggers **0** additional teardowns | `point-indexed-ownership/main.fab`, all three tests in `owner_two_sim_test.rs` | Eager: `64` teardowns (`31..=0` per owner), clean reports, post-close lookup returns `OwnerClosed`. Lazy: `8` + `1` teardowns. Adapter: `2` active session confirms across close, `0` on repeat. |

## Mock relocation boundary

The Track 6 relocation contract is intentionally a **host-local mock boundary**:

- `MockOwnerResolver` (`crates/faber-compiler-host/src/owner_address.rs`) stores
  in-memory `(OwnerId, DomainRevision, CanonicalKey)` bindings paired with a
  separate checked `PlacementEpoch(u64)` and `PlacementMetadata { endpoint, slot }`.
- `SessionAdapter` (`crates/faber-compiler-host/src/owner_session_adapter.rs`)
  binds logical `EntryHandle`s to ephemeral `SessionHandle`s in a caller-owned,
  thread-affine `HostedDriver`.
- **Excluded / out of scope:** Live distributed state migration protocols,
  checkpoint replay, network transport/TLS, cluster scheduler policy, idle
  eviction policy, and public Norma owner API freezing (deferred until after
  this host proof per `#4374`).

## Exact commands and measured results

### Faber corpus case (`faber 1.46.0` debug CLI from `main` @ `6fab9c47d`)

| Command | Result |
| --- | --- |
| `faber-bare check --library-home native --deny W0046 corpus/product/point-indexed-ownership/domain.fab` | Pass (`ok`) |
| `faber-bare check --library-home native --deny W0046 corpus/product/point-indexed-ownership/main.fab` | Pass (`ok`) |
| `faber-bare format --common --check corpus/product/point-indexed-ownership/domain.fab` | Pass (`1 files already formatted`) |
| `faber-bare corpus corpus/product --filter point-indexed-ownership --target clif-jit` | Pass (`1 passed, 0 failed`, stdout `64 64 899 64 \| 9 115 9`, `589.2 ms`) |
| `faber-bare corpus corpus/product --filter point-indexed-ownership --target roundtrip` | `not-applicable` (product package directories are not standalone source files per `corpus/product/corpus.toml`) |

### Rust host verification

| Command | Result |
| --- | --- |
| `rustfmt --edition 2024 crates/faber-compiler-host/src/owner_two_sim_test.rs` | Pass |
| `cargo check --locked -p faber-compiler-host --lib` | Pass (`1.14 s`) |
| Exact-source scratch Cargo harness (`cargo test --offline owner_two_sim_test -- --nocapture`) | Pass (`3 passed; 0 failed`, `0.02 s`) |

### Direct `owner_` test caveat and observed baseline findings

1. **Installed CLI version lag:** The globally installed `faber` binary in this
   environment is `1.45.0-danger-zone`, which predates Track 1/2 `axis ∈
   exclusive N` (`E0211`) and `Link → Bit` (`E0397`) syntax even on existing
   `main` cases (`structured-point-oracle`, `composite-mapping-import`).
   Verification above therefore used a `faber 1.46.0` debug build from `main`
   (`6fab9c47d`).
2. **Pre-existing cross-module `format --common` refusal:** Single-file
   `format --common --check` on `point-indexed-ownership/main.fab` refuses
   `let point<domain.Topology> const_one ← domain.constant_one_topology()` with
   `E0877`/`E0900` — the same pre-existing behavior observed on
   `composite-mapping-import/main.fab`. Full `check --deny W0046` and
   `clif-jit` execution pass cleanly.
3. **`unsigned` list indexing in MIR:** `domain.Worker.ordinal(...)` returns
   `unsigned`, whereas MIR list indexing currently expects `signed` (`E0470:
   invalid MIR: array index is not int`). `point-indexed-ownership/main.fab`
   bridges this once through `slot_index(unsigned ord) → signed`.
4. **Wide mapping domains in `OwnerDomain`:** `OwnerDomain::new` calls
   `resolve_space_ref_domain_readonly`, which returns `Ok(None)` for
   `SpaceRef::Mapping` (`Topology = Link → Bit`). Wide configuration domains
   are therefore rejected cleanly with `OwnerKeyError::UnresolvedDomain` rather
   than being materialized eagerly.
5. **Pre-existing `faber-compiler-host` dev-dependency & test observations:**
   - Direct `cargo test --locked --offline -p faber-compiler-host` requires
     `FABER_THIN_BIN` or `FABER_GENERATED_EMITTERS_DIR` because `faber-gen-agent`
     is in `[dev-dependencies]`; the scratch harness compiles the exact lane
     sources directly without `faber-gen-agent`.
   - When running all existing `owner_` tests via the scratch harness, 31/33
     passed; the pre-existing test
     `owner_lazy::tests::close_during_construction_drains_cooperatively_and_destroys_lifo`
     observed `[3, 2, 5]` vs expected `[2, 5, 3]` (tracked outside `#4454`
     scope; `owner_lazy_test.rs` was not modified).

## Related documents

- [`docs/design/point-indexed-ownership.md`](../design/point-indexed-ownership.md) — Approved Track 6 contract (`#4447`).
- [`docs/verification/space-conformance.md`](./space-conformance.md) — Ordinary spaces, repeated-domain structured point axes (`#4395` / `#4411`), and finite function spaces (`#4278`).
