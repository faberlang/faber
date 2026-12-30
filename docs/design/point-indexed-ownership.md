# Point-keyed owner identity and factory lifetime

> **Status:** Proposed specification for
> [#4447](https://github.com/faberlang/faber/issues/4447) (part of
> [#4400](https://github.com/faberlang/faber/issues/4400) under
> [#4374](https://github.com/faberlang/faber/issues/4374)).
> **Implementation is paused.** This document introduces **no** Rust, Norma, or
> compiler changes. Every section labels what is **settled**, what exists in
> the **current baseline**, what is **derived**, and what remains **proposed
> for operator approval** (collected in [Section 9](#9-open-decisions-for-operator-approval)).

This specification separates finite-domain identity from effectful instance
lifetime and host placement. It defines the candidate owner/entry state
machine, portable logical addressing, teardown invariants, and open API/policy
questions that must be approved before implementation begins in
[#4448](https://github.com/faberlang/faber/issues/4448)–[#4454](https://github.com/faberlang/faber/issues/4454).

---

## 1. Core separations and non-goals

### 1.1 Three settled separations

Per [#4447](https://github.com/faberlang/faber/issues/4447) and
[#4374](https://github.com/faberlang/faber/issues/4374), this contract keeps
three concerns strictly separate:

1. **Mathematical lookup vs. allocation and instantiation.**
   Naming a space, inspecting its cardinality/rank/shape/members, computing
   compact ordinals or positional indices, and describing a configuration
   (such as a `Link → Bit` topology) are pure queries. They **must never**
   invoke an instance factory or allocate mutable worker state.
2. **Hosted handles vs. durable logical keys.**
   Process-local runtime handles (`AgentHandle` / `SessionHandle`) and bare
   compact ordinals are insufficient for durable addressing. Durable identity
   pins an owner namespace, a domain revision, and a canonical point key;
   runtime handles are ephemeral local leases bound to a live entry generation.
3. **Relocation vs. object creation.**
   Changing where an instance runs updates placement metadata and advances a
   monotonically checked placement epoch. Relocation **must never** alter the
   logical key or silently conflate a location change with creating a new
   logical object.

### 1.2 Outside this contract

The following concerns are explicitly excluded from `#4447` and `#4400`:

- Live distributed state migration protocols or checkpoint replay.
- Experiment or cluster scheduler policy, placement heuristics, and load balancing.
- Eviction / retention policy for idle instances.
- Graph algorithms and numerical solver policy.
- Network transport, TLS, authentication, or wire encryption changes.
- Unrestricted first-class space values, arbitrary space-returning functions, or
  general dependent typing (deferred by `#4374`).
- Changes to ordinary tensor semantics or the existing `{ values, valid }`
  space-map result ([`space-map-observations.md`](./space-map-observations.md)).

As in [`agent-history-handles.md`](./agent-history-handles.md) and
[`agent_address.rs`](../../crates/faber-compiler-host/src/agent_address.rs), a
well-formed key, address, or handle identifies an entry; **it is never
authorization**. Ownership checks, liveness checks, and authenticated host
grants remain mandatory at every lookup and delivery boundary.

---

## 2. Current repository baseline

Every claim in this section cites live code in this checkout. Nothing below
claims that point-keyed owners already exist.

| Surface | Live file | Current behavior & constraint |
| --- | --- | --- |
| Space & axis definitions | [`crates/radix-types/src/space.rs`](../../crates/radix-types/src/space.rs) | `TypeTable` records one `SpaceDomainSpec` per checked `space` declaration (`SpaceAxisValue`, `SpaceRef`: `Named`, `Specialize`, `Refine`, `Mapping`, `Binary`). |
| Point assignability | [`crates/radix-types/src/types/table_relations.rs`](../../crates/radix-types/src/types/table_relations.rs#L812-L814) | Checks `(Type::Point(source), Type::Point(destination))` via `self.space_ref_subset(source, destination) == Some(true)`. Ruling 4 in `#4374` adds individual-value evidence and store-site checks (not yet implemented). |
| Space conformance & targets | [`docs/verification/space-conformance.md`](../verification/space-conformance.md), [`docs/design/function-space-targets.md`](./function-space-targets.md) | CLIF host executes finite function spaces and ordinary spaces with explicit budgets (numeric count 131,072 bits; inspection display 4,096 B; closure inverse ≤ 256 inputs / ≤ 256 dense positions / `inputs × bit_length(codomain_count) ≤ 4096`). Source emitters refuse mapping values with `E1765`; Metal refuses mapping lookup/application with `E1741`. |
| Space-map results | [`docs/design/space-map-observations.md`](./space-map-observations.md) | `map from Space` produces ordinary structural records `{ values: tensor<T, S>, valid: tensor<bool, S> }`. Compact ordinals (`S[k]`) and positional indices (`S.indices(p)`) are already distinct. |
| Process-local runtime handles | [`crates/faber-compiler-host/src/handles.rs`](../../crates/faber-compiler-host/src/handles.rs), [`docs/design/agent-history-handles.md`](./agent-history-handles.md) | `AgentHandle(NonZeroU32)` packs an ASCII kind byte (`a`, `t`, `r`, `w`, `e`) and a shared monotonic 24-bit index (`1..=0x00ff_ffff`). Non-recycling, zero-as-unset, permanently exhausted at limit, valid only within one process incarnation. |
| Runtime-scoped wire envelope | [`crates/faber-compiler-host/src/agent_address.rs`](../../crates/faber-compiler-host/src/agent_address.rs) | `RuntimeId` (UUIDv4 incarnation), `AgentAddress { runtime, handle }`, `AgentEnvelope` (`ENVELOPE_VERSION = 1`, 8 fixed JSON fields, `MAX_ENVELOPE_BYTES = 1 MiB`), and `PeerGrant` authorization in `decode_for_delivery`. |
| Hosted session admission | [`crates/faber-compiler-host/src/hosted.rs`](../../crates/faber-compiler-host/src/hosted.rs), [`crates/faber-compiler-host/src/hosted/driver.rs`](../../crates/faber-compiler-host/src/hosted/driver.rs) | `SessionHandle(AgentHandle)` wraps a 4-byte agent handle. `HostedDriver` is thread-affine with bounded `capacity`, `admit`, `poll_next`, and `cancel`. |
| Teardown & unconfirmed shutdown | [`crates/faber-compiler-host/src/hosted/children.rs`](../../crates/faber-compiler-host/src/hosted/children.rs), [`crates/faber-compiler-host/src/tasks.rs`](../../crates/faber-compiler-host/src/tasks.rs#L103) | `TeardownRecord` tracks `attached`, `awaiting`, `confirmed`, `tainted`, `tasks_confirmed`, and `in_flight: HashSet<BackendHandle>`. `HostedChildren::close` returns `Vec<AgentHandle>` whose teardown is unconfirmed and emits `TaskOutcome::ShutdownUnconfirmed(String)`. |
| Relay checkpoint boundary | [`docs/design/mesh-host-relay.md`](./mesh-host-relay.md) | Separates logical relay state from host-owned sockets/queues and warns that snapshots are not exactly-once delivery acknowledgements. |
| Memory & arena rules | [`docs/design/allocation-and-memory-lifecycle.md`](./allocation-and-memory-lifecycle.md) | Distinguishes copy/register values, bounded explicit values (`E1665`/`E1666`), aliasing containers, and `own` transfers. Scoped `arena` functions refuse non-promotable inputs (`E1973`) and exits (`E1974`), `mut` non-scalar params (`E1971`), and `mut` receivers (`E1972`). |
| Norma module conventions | [`native/norma/src/sorted_map.fab`](../../native/norma/src/sorted_map.fab), [`native/norma/src/fault.fab`](../../native/norma/src/fault.fab), [`native/norma/src/mesh.fab`](../../native/norma/src/mesh.fab) | Module import paths are always English (`faber:<mod>`; Latin paths fail with `E1739`). Faults are discriminated unions without message strings (`fault.IoFault`). Host-backed classes keep an internal handle field and expose ordinary method calls. |

---

## 3. Settled identity observations and motivating oracle

The motivating domain from [#4374](https://github.com/faberlang/faber/issues/4374)
illustrates every required identity distinction:

> **Support level:** *Proposed surface example — not claimed executable on
> current `main`.* Structured `point<Worker>` axes and `Link → Bit` over this
> shape require `#4395` / `#4396` work alongside `#4400`.

```fab
# Proposed surface (en) — illustrates #4374 motivating domains only.
# Bit is an ordered two-member domain.

space Worker {
    axis unsigned team ∈ exclusive 4
    axis unsigned slot ∈ exclusive 8
}

space Link {
    axis point<Worker> sender ∈ Worker
    axis point<Worker> receiver ∈ Worker
    with sender.team ≡ receiver.team
    without sender.slot ≡ receiver.slot
}

space Topology = Link → Bit
```

Cardinalities (derived mathematically):

- `Worker`: `4 × 8 = 32` admitted points.
- `Link`: `4 × 8 × 7 = 224` admitted directed links (same team, distinct slot).
- `Topology`: `2²²⁴` members (224-bit ordinal). Distinct from the unrestricted
  relation space over all `32 × 32 = 1024` pairs (`2¹⁰²⁴` members).
- Complete traversal of `Link`: `224` links × `2` endpoints (`sender`, `receiver`)
  = **`448` endpoint observations**.

### Required identity observations (settled)

| ID | Required observation | Why it holds / what it rules out | Primary issue |
| --- | --- | --- | --- |
| I-1 | Describing a configuration (`Worker`, `Link`, `Topology`, or a point of `Topology`) invokes **0** instance factories. | Space/configuration values describe domains and mappings, never live owned objects. | `#4448`, `#4454` |
| I-2 | Inspecting all **224** directed links creates **0** workers. | Link inspection performs only pure domain queries (`sender`, `receiver`, counts, ordinals). | `#4448`, `#4454` |
| I-3 | Each complete traversal of `Link` performs **448** endpoint observations, all resolving through exactly **32** distinct workers per eager owner. | Endpoint lookups resolve to the existing keyed entry in the owner; repeated mentions never construct duplicates. | `#4449`, `#4454` |
| I-4 | Two independent eager owners over `Worker` hold **64** live, isolated worker instances (`32 + 32`). | Owner namespace identity is fresh per owner instance, never keyed globally by domain name. | `#4448`, `#4450`, `#4454` |
| I-5 | A second lookup/reference to the same worker key in one owner observes that worker's permitted mutations. | One logical key in one owner maps to at most one live instance identity. Mutations in Owner A never appear in Owner B. | `#4450`, `#4454` |
| I-6 | A proven subset point key (e.g., `point<Team0Worker>` where `Team0Worker ⊆ Worker`) translates to the **same** entry as the matching `point<Worker>`. | Translation normalizes into the owner's pinned domain coordinates/ordinal before key lookup; subsets do not create parallel key slots. | `#4448` |
| I-7 | Changing placement (new node/driver/slot) **cannot** change the logical key. | Placement metadata and `PlacementEpoch` live outside the logical key. | `#4452`, `#4453` |
| I-8 | A hosted-session admission handle (`SessionHandle` / `AgentHandle`) or bare ordinal alone is insufficient for durable addressing. | `AgentHandle` is 4 bytes, process-local, and non-reusable across restarts; bare ordinals lose domain/hole/revision meaning. | `#4452`, `#4453` |
| I-9 | An empty owner (0 admitted points, from a filtered-out domain or zero-length axis) constructs **0** instances and rejects all point lookups cleanly. | No factory call is ever attempted; `length()` is `0`. | `#4448`, `#4449` |
| I-10 | An excluded point (hole), a point from an unrelated equal-shaped domain, or an unaffordable key is rejected before touching any entry or factory. | Domain identity and revision are checked, not mere cardinality or integer shape. | `#4448` |

---

## 4. Identity model: logical keys, owners, placement epochs, and handles

To keep the three separations in Section 1.1 unbreakable, four distinct types
form the identity boundary. Their exact public spellings are proposed for
operator approval in [OD-1](#od-1-public-norma-module-type-method-surface-and-latin-spellings).

| Concept | Fields (logical) | Scope & mutability | Allowed on the wire? |
| --- | --- | --- | --- |
| **Owner namespace** (`OwnerId`) | Fresh, non-reusable opaque identifier (e.g., UUIDv4 or host-issued 128-bit ID) minted when an owner is created | Immutable for the owner's lifetime; never recycled after close; distinct for two owners of the same domain | Yes — identifies the owner namespace (not authorization) |
| **Domain revision** (`DomainRev`) | Pinned identifier/digest of the exact concrete admitted domain (axes, types, order, filter/refinement definition, cardinality basis) | Immutable for the owner's lifetime; reordered axes or changed filters yield a different `DomainRev` | Yes — prevents misinterpreting keys across domain changes |
| **Canonical point key** (`CanonicalKey`) | Either a checked compact ordinal (when finite and within the configured affordability ceiling) or a canonical structured coordinate tuple pinned to `DomainRev` | Immutable value; validated against membership in `DomainRev` before key creation | Yes — **only** paired with `(OwnerId, DomainRev)` |
| **Portable owner address** (`OwnerAddress`) | `(OwnerId, DomainRev, CanonicalKey)` | Immutable durable logical address; invariant across relocation, restart, and handle re-admission | Yes — canonical cross-boundary logical key |
| **Placement epoch** (`PlacementEpoch`) | Strictly monotonic checked generation (`u64`, checked `add(1)`; never wraps) + separate routing metadata (host endpoint / local driver slot) | Advances on relocation/rebind; independent of `OwnerAddress` | Yes — carried **alongside** `OwnerAddress`, never inside it |
| **Runtime entry handle** (`EntryHandle`) | Process-local opaque capability bound to `(OwnerId, CanonicalKey, entry_gen)` (or adapted onto `AgentHandle` in `#4453`) | Ephemeral; invalidated when the entry or owner closes, or when a rebind supersedes `entry_gen` | **No** — process-local only |

### 4.1 Wire hygiene rules (required for `#4452`)

The following values **must never** appear as durable identity fields on the
wire:

- Raw compiler-internal IDs (`DefId`, `TypeId`, `IndexId`, `Symbol` intern indices).
- Arena pointers, heap addresses, or raw runtime object offsets.
- Unversioned bare integer ordinals without `(OwnerId, DomainRev)`.
- Bare `AgentHandle` / `SessionHandle` values without owner, revision, and
  runtime-incarnation scoping (see [`agent_address.rs`](../../crates/faber-compiler-host/src/agent_address.rs)).

### 4.2 Relocation & stale-epoch rejection

When a mock resolver (`#4452`) or hosted adapter (`#4453`) rebinds a logical
address from placement `P₁` at epoch `e` to placement `P₂` at epoch `e + 1`:

1. `OwnerAddress = (owner_id, domain_rev, canonical_key)` is **unchanged**.
2. `placement_epoch` advances via checked arithmetic (`e.checked_add(1)`).
   Overflow fails permanently rather than wrapping back to an old epoch.
3. Any delayed write, poll, or callback arriving with `epoch < current_epoch` is
   rejected with `StaleEpoch` without mutating state or reaching the new
   binding.
4. Any message arriving with `domain_rev != owner.domain_rev` is rejected with
   `DomainRevisionMismatch` without mutating state.
5. Any resolution whose target is currently absent or closed returns
   `Unavailable` (or `OwnerClosed`), never silently creating a replacement
   object unless the caller explicitly invokes construction/rebind.

### 4.3 Mock resolver boundary

The generic owner contract depends only on an abstract, host-injectable
resolver boundary (for `#4452` / `#4453`):

```text
resolve(address: OwnerAddress, expected_epoch: PlacementEpoch)
    → Bound { binding, current_epoch }
    | Unavailable
    | StaleEpoch { expected, current }
    | DomainRevisionMismatch { expected, actual }
    | OwnerClosed
```

No live network client, socket, or scheduler policy lives inside the generic
owner. In `#4453`, an opt-in adapter maps `OwnerAddress` + `PlacementEpoch` to a
`HostedDriver` admission (`SessionHandle`) and `ChildTeardown` record while
keeping unrelated sessions and owners isolated.

---

## 5. Entry lifecycle and state-transition table (candidate contract)

Each admitted point key inside one owner has its own entry state machine
isolated from every other owner (and, for lazy construction, from independent
keys in the same owner).

### 5.1 Owner-level phases

An owner moves monotonically through four phases:

| Owner phase | Meaning | Accepts lookups? | Accepts new constructions / retries? |
| --- | --- | --- | --- |
| `initializing` | Eager constructor is populating entries in domain order. **Unpublished** — no caller holds a handle to this owner yet. | Internal only (factory sees recursion guard) | Internal eager sequence only |
| `open` | Published owner accepting validated lookups, mutations, and (if lazy) on-demand construction / explicit retry. | Yes | Yes (lazy only) |
| `closing` | Teardown has started: admissions closed, waiters cancelled, in-flight factories signalled, `ready` entries draining LIFO. | **No** (`OwnerClosed`) | **No** (`OwnerClosed`) |
| `closed` | All reachable entries are closed; `CloseReport` records any unconfirmed teardown or cleanup errors. | **No** (`OwnerClosed`) | **No** (`OwnerClosed`) |

> **All-or-nothing eager publication (candidate rule):** If eager
> initialization fails at key *k*, the owner never enters `open`. Earlier
> `ready` entries (keys `k-1 .. 0`) are rolled back in reverse construction
> order (LIFO), all cleanup errors are preserved, and the caller receives the
> failure with **no** usable partial owner.

### 5.2 Entry states

Every key within an owner is conceptually in one of five states (unvisited keys
in a lazy owner behave as `vacant` without allocating storage until demanded):

- **`vacant`**: Valid admitted key in the owner's `DomainRev`; no instance has
  been constructed and no attempt is active.
- **`constructing`**: Exactly **one** in-flight factory attempt (`attempt_id`)
  is executing for this key. Zero or more waiters are attached. No partial
  value is visible or publishable.
- **`ready`**: Fully initialized instance is live at generation `entry_gen`,
  accessible through validated handles/references under owner-local
  serialization.
- **`failed`**: The latest construction attempt failed (or was rejected as
  recursive). No instance exists; the failure reason is cached until an
  explicit retry (candidate policy — see [OD-2](#od-2-retry-policy-failure-caching-and-waiter-cancellation-semantics)).
- **`closed`**: The owner is `closing`/`closed` (or the entry was explicitly
  torn down). Terminal for this owner lifetime; old handles are stale and
  rejected.

### 5.3 State diagram

```mermaid
stateDiagram-v2
    [*] --> vacant: key admitted (no factory call)
    vacant --> constructing: get_or_init / eager step (attempt_id++)
    constructing --> constructing: concurrent lookup (join waiter list)
    constructing --> constructing: recursive lookup (reject RecursiveInit; no transition)
    constructing --> constructing: one waiter cancelled (detach; others stay)
    constructing --> ready: factory Ok(val) while owner != closing (entry_gen++)
    constructing --> failed: factory Err(e) / panic while owner != closing
    constructing --> closed: owner close (abort signalled; late Ok discarded)
    failed --> constructing: explicit retry(key) while owner == open (attempt_id++)
    failed --> closed: owner close
    ready --> ready: lookup / scoped mutation (owner-local serialization)
    ready --> closed: owner close / eager rollback (destroy once, LIFO)
    vacant --> closed: owner close
    closed --> [*]: stale handles rejected
```

### 5.4 Complete state-transition table

Every row specifies `(Current State, Event)` under `owner` phase constraints.
All transitions that inspect or update slot state happen inside the owner's
short metadata critical section; **factory execution and user mutation callbacks
must never hold the table metadata lock** so independent lazy keys make
progress concurrently (`#4451`).

| Current state | Event / guard | Next state | Side effects & invariant | Outcome returned to caller / waiters |
| --- | --- | --- | --- | --- |
| *(any)* | Invalid key (excluded hole, wrong/unrelated domain, mismatched `DomainRev`, unaffordable key) | *(unchanged)* | Rejected **before** touching entry table or invoking any factory. | `Err(InvalidKey / DomainMismatch / UnaffordableKey)` |
| *(any)* | Key from a **proven subset** domain matching an admitted parent key | *(matches parent key)* | Normalized to the owner's canonical parent key first; shares that exact slot. | Proceeds using the parent key's row below |
| *(any)* | Same key coordinates accessed on **Owner B** (independent owner) | *(Owner B's own state)* | Disjoint `OwnerId` and table; zero blocking, sharing, failure bleed, or close propagation from Owner A. | Handled solely by Owner B |
| `vacant` | Pure domain inspection / count / link traversal | `vacant` | **0** factory calls, **0** slot allocations. | Pure metadata result |
| `vacant` | `get_or_init(k)` / lazy demand (`owner == open`) | `constructing` | Allocate `attempt_id`, mark `k` active on owner's re-entrancy guard, attach caller as waiter #1, start **one** factory attempt outside table lock. | Caller awaits attempt completion |
| `vacant` | Eager build step (`owner == initializing`) | `constructing` | Same as above, driven sequentially in domain order. | Eager builder awaits step |
| `vacant` | `get(k)` (peek without creating) | `vacant` | Does **not** trigger construction. | `none` / `NotInitialized` |
| `vacant` | `retry(k)` | `vacant` | Refused — nothing has failed. | `Err(NotFailed)` *(candidate; see OD-2)* |
| `vacant` | `close` (`owner` enters `closing`) | `closed` | No factory was called; no teardown needed. | Owner close proceeds; `0` instances closed |
| `constructing` | Concurrent `get_or_init(k)` from a distinct caller (`owner == open`) | `constructing` | Caller is **not** inside `k`'s active factory. Joins the single in-flight attempt's waiter list. **No second factory call.** | Waiter awaits the shared attempt result |
| `constructing` | **Recursive initialization** (`get_or_init(k)` or `with_mut(k)` re-entering `k` from inside `k`'s active factory) | `constructing` *(unchanged)* | Detected by the active-construction guard **before** waiter insertion (prevents self-deadlock). Does not poison or cancel the outer attempt unless the factory itself propagates the error. | `Err(RecursiveInit)` returned immediately to the recursive call |
| `constructing` | **Cancel one waiter** while ≥ 1 other waiter remains | `constructing` | Cancelled waiter is removed from the waiter list immediately. In-flight attempt **continues unaffected**. | Cancelled waiter gets `Err(Cancelled)`; remaining waiter(s) still receive final `ready` or `failed` outcome |
| `constructing` | **Cancel last waiter** (waiter count becomes 0) | `constructing` *(candidate — see OD-2)* | Candidate default: let the in-flight attempt finish and publish if `owner == open` (or discard if `closing`). Alternative: send cooperative abort signal to factory. | Cancelled waiter gets `Err(Cancelled)` |
| `constructing` | Demand on a **different** key `k' ≠ k` (`owner == open`) | `k`: `constructing`; `k'`: transitions independently | Table lock is not held during `k`'s factory, so `k'` progresses independently (`#4451`). *(Cross-key cycles checked — see OD-4.)* | Handled by `k'`'s row |
| `constructing` | Factory returns `Ok(instance)` and `owner ∈ {initializing, open}` | `ready` | **Atomic publish:** store fully initialized `instance`, assign new `entry_gen`, clear active-construction marker, drain waiter list and wake all remaining waiters. | All attached waiters receive valid handle/access to the single instance |
| `constructing` | Factory returns `Err(e)` (or trapped/panicked) and `owner == open` | `failed` | **No partial instance published.** Clear active-construction marker, cache failure summary `e`, drain waiter list and wake all remaining waiters. | All attached waiters receive `Err(InitFailed(e))` |
| `constructing` | Factory returns `Err(e)` during **eager** build (`owner == initializing`) | `failed` → **rollback** → `closed` | Trigger eager LIFO rollback: close every earlier `ready` entry (`k-1 .. 0`) once, aggregate any cleanup errors, mark owner `closed` without publishing. | Caller receives `Err(EagerInitFailed { failed_key, cause, rollback_errors, unconfirmed })` |
| `constructing` | **Owner `close` arrives while constructing** | `closed` *(awaiting factory settle)* | Owner enters `closing`; signal cooperative abort to factory; wake all attached waiters with `Err(OwnerClosed)`; record entry as pending teardown confirmation until factory settles. | Waiters receive `Err(OwnerClosed)`; close report marks unconfirmed if factory has not confirmed stop |
| `constructing` *(after owner `closing`)* | Late factory returns `Ok(instance)` after close began | `closed` | **Never publish** into a `closing`/`closed` owner. Immediately destroy `instance` via its teardown hook; if destruction fails or is unconfirmed, record in `CloseReport`. | Waiters already got `OwnerClosed`; teardown failure recorded in `CloseReport` |
| `constructing` *(after owner `closing`)* | Late factory returns `Err(e)` / confirms abort | `closed` | No live instance was leaked. Mark entry teardown confirmed (unless factory signalled backend work remains unconfirmed). | Update `CloseReport` confirmation status |
| `ready` | `get(k)` / `get_or_init(k)` (`owner == open`) | `ready` | **0** factory calls. Returns handle/reference matching current `entry_gen`. | `Ok(handle)` observing all prior permitted mutations |
| `ready` | Scoped mutation (`with_mut(k, f)`) with valid handle matching `entry_gen` | `ready` | Serialized under owner-local/entry-local exclusivity; concurrent conflicting mutation is rejected/serialized (see [OD-4](#od-4-owner-local-serialization-exclusive-mutation-and-re-entrancy-scope)). | Callback result; subsequent lookups see permitted mutations |
| `ready` | Mutation or lookup with **stale handle** (wrong `entry_gen`, wrong `OwnerId`, or post-close) | `ready` *(or `closed`)* | Rejected before touching instance state. | `Err(StaleHandle)` |
| `ready` | `retry(k)` | `ready` | Refused — entry is already initialized. | `Err(AlreadyInitialized)` |
| `ready` | `close` (`owner` enters `closing`) | `closed` | Invalidate `entry_gen` immediately (future handles become stale). Invoke instance teardown **exactly once** (LIFO across owner). If teardown fails or cannot confirm stop, record in `CloseReport.errors` / `CloseReport.unconfirmed`. | Confirmed clean or recorded unconfirmed in `CloseReport` |
| `failed` | `get(k)` / `get_or_init(k)` (`owner == open`) | `failed` | **No automatic retry.** Returns cached failure summary without invoking factory. | `Err(InitFailed(cached_cause))` *(candidate — see OD-2)* |
| `failed` | **Explicit `retry(k)`** (`owner == open`) | `constructing` | Clears cached failure for a fresh `attempt_id`, marks active-construction guard, starts one new attempt. Concurrent waiters joining during retry observe the new attempt. | Caller awaits retry attempt |
| `failed` | `close` (`owner` enters `closing`) | `closed` | No instance to destroy; clears failure slot for final closed state. | Owner close proceeds cleanly |
| `closed` | Any `get(k)`, `get_or_init(k)`, `retry(k)`, or mutation | `closed` | Rejected immediately without invoking factory or touching old state. | `Err(OwnerClosed)` (or `Err(StaleHandle)` when presented a retained handle) |
| `closed` | **`close()` called a second time** | `closed` | **No second teardown** of any entry (`close` runs at most once per entry). | Returns idempotent `CloseReport` (or `Err(AlreadyClosed)` — see [OD-3](#od-3-publication-teardown-ordering-and-unconfirmed-shutdown-reporting)) |
| *(any unconfirmed)* | Teardown could not confirm stop of an entry's backend / late factory | `closed` *(tainted)* | Logically closed for all future admissions and lookups, **never** reported as a clean confirmed close. Aligns with `HostedChildren::close` / `TaskOutcome::ShutdownUnconfirmed`. | `CloseReport` flags entry in `unconfirmed` (plus error detail) |

---

## 6. Serialization, recursion guards, and deterministic teardown

### 6.1 Owner-local serialization & exclusive mutation

The candidate starting point from `#4374` is **owner-local serialization**:

- Metadata transitions (`vacant → constructing → ready | failed | closed`,
  waiter attach/detach, `entry_gen` checks, and `owner` phase changes) execute
  under one owner-local lock (or single-threaded owner cell on thread-affine
  drivers).
- **Never hold the metadata lock while executing a factory or user I/O.** Hold
  the lock only to claim a transition (`attempt_id`, active-construction tag)
  and release it before running the factory, so:
  - A factory for key `k` cannot block lookups of already-`ready` keys or
    independent construction of key `k' ≠ k` (`#4451`).
  - A factory for key `k` that recursively demands key `k` hits the explicit
    active-construction guard and fails immediately with `RecursiveInit` rather
    than deadlocking on a mutex.
- Permitted mutations on a `ready` instance execute exclusively (at most one
  writer at a time per instance, no simultaneous aliasing mutable borrows).
  Whether mutation uses a scoped callback (`with_mut`), an exclusive guard, or
  serialized command dispatch is open for operator sign-off in
  [OD-4](#od-4-owner-local-serialization-exclusive-mutation-and-re-entrancy-scope).

### 6.2 Deterministic teardown order

Closing an owner (or rolling back a failed eager build) runs in one strict
sequence:

1. **Seal admission:** Transition `owner` phase to `closing` under the metadata
   lock. Every subsequent lookup, `get_or_init`, `retry`, or mutation returns
   `OwnerClosed` (or `StaleHandle` for stale handles).
2. **Detach and wake waiters:** Every pending waiter across all `constructing`
   slots receives `OwnerClosed`.
3. **Signal in-flight constructions:** Send cooperative cancellation to every
   active attempt. Track attempts that have not yet settled as unconfirmed
   until their factory exits and any late `Ok(instance)` is destroyed (never
   published).
4. **Destroy `ready` entries exactly once in LIFO order:** Invalidate each
   entry's `entry_gen`, transition it to `closed`, and invoke its destructor/close
   hook outside the metadata lock. Capture every cleanup error instead of
   aborting teardown of remaining entries.
5. **Finalize `closed` and report honestly:** Record `CloseReport` containing
   confirmed-closed count, all aggregated cleanup errors, and all entries with
   unconfirmed shutdown. **Never report a clean confirmed close when any entry
   is unconfirmed or tainted.**

This aligns directly with the existing hosted child teardown pattern in
[`crates/faber-compiler-host/src/hosted/children.rs`](../../crates/faber-compiler-host/src/hosted/children.rs)
(`TeardownRecord.tainted`, `HostedChildren::close` returning unconfirmed
`AgentHandle`s, and `TaskOutcome::ShutdownUnconfirmed` in
[`crates/faber-compiler-host/src/tasks.rs`](../../crates/faber-compiler-host/src/tasks.rs#L103)).

---

## 7. Relationship to Faber ownership & memory lifecycle

Per [`docs/design/allocation-and-memory-lifecycle.md`](./allocation-and-memory-lifecycle.md)
and the language skill:

- **Owner and handles are aliasing/capability types, not copy values:**
  Copying an `Owner` must never silently duplicate live workers (which would
  violate I-3 and I-4). An `Owner` is uniquely owned (`own` transfer) or
  referenced via non-owning handles/borrows bound to its `OwnerId`.
- **Two owners require two explicit constructor calls:**
  Passing the same domain (`Worker`) and factory to two owner constructions
  mints two distinct `OwnerId`s and yields `64` isolated worker instances (I-4).
- **Scoped `arena` interaction:**
  Under current compiler rules (`E1971`–`E1974`), functions marked `arena`
  cannot take `mut` receivers, `mut` non-scalar parameters, or non-promotable
  capabilities/conversation handles. Long-lived owners and live worker
  instances therefore live **outside** pooled child arenas (root arena or host
  allocation).
- **Target boundary:**
  This contract is initially **host-only** (CLIF host and `faber-compiler-host`).
  Device kernels and non-host source emitters must refuse owner/factory
  operations explicitly rather than falling back to CPU execution or global
  singletons.

---

## 8. Implementation traceability & verification oracles (`#4448`–`#4454`)

| Issue | Deliverable | Contract sections | Required verification oracle |
| --- | --- | --- | --- |
| [`#4448`](https://github.com/faberlang/faber/issues/4448) | Concrete finite domain bound to fresh owner & checked point keys | §§ 3, 4 | Two lookups of one key equal in one owner and distinct across owners; proven subset key maps to same parent entry; empty owner (`0` entries); reject hole, unrelated equal-shaped domain, and unaffordable key; `0` factory calls during inspection/validation. |
| [`#4449`](https://github.com/faberlang/faber/issues/4449) | Eager instantiation with failure-safe rollback | §§ 5.1, 5.4, 6.2 | Counting fixture with holes, zero-member case, and failure at the 3rd admitted key; exact creation & LIFO cleanup order; cleanup errors preserved; no usable partial owner returned; repeated endpoint resolution creates no duplicates. |
| [`#4450`](https://github.com/faberlang/faber/issues/4450) | Owner-local mutation & deterministic shutdown | §§ 5.4, 6.1, 6.2 | Handle 1 mutates, handle 2 observes; second owner isolated; close twice; lookup during close; stale handle & simultaneous forbidden mutation rejected; teardown errors and unconfirmed shutdown preserved. |
| [`#4451`](https://github.com/faberlang/faber/issues/4451) | Lazy construction, waiter cancellation & explicit retry | §§ 5.2–5.4, 6.1 | Deterministic barriers (no sleeps/timing assertions): two simultaneous requests → 1 factory call; cancel 1 waiter → other still gets result; explicit retry after failure; independent progress on `k' ≠ k`; recursive lookup rejected; owner close during construction leaks no published entry or permanent waiter. |
| [`#4452`](https://github.com/faberlang/faber/issues/4452) | Portable owner addresses & separate placement epochs | §§ 4.1–4.3 | Round-trip stable key across relocation; delayed write with old epoch rejected; mismatched `DomainRev` rejected; no raw compiler IDs, arena addresses, or unversioned ordinals on wire; explicit `Unavailable` result; mock resolver only. |
| [`#4453`](https://github.com/faberlang/faber/issues/4453) | Adapt `HostedDriver` `SessionHandle` to logical instance key | §§ 2, 4.3, 6.2 | Opt-in adapter + deterministic hosted-session double; two references share one session; close & rebind prove stale work cannot reach new admission; capacity & unconfirmed shutdown tested; second owner & unrelated sessions isolated. |
| [`#4454`](https://github.com/faberlang/faber/issues/4454) | Combined integration proof (two simulations) | All | Inspect counts & `Link → Bit` topology with `0` factory calls; 224 links → 448 endpoint observations through 32 eager instances per owner (64 total); one-owner mutation isolated from second owner; single construction per demanded lazy key; exactly-once teardown; mock relocation boundary documented. |

---

## 9. Open decisions for operator approval

None of the choices below are operator rulings yet. Implementation issues
should treat each **recommended starting point** as provisional until approved.

### OD-1: Public Norma module, type, method surface, and Latin spellings

- **Decision needed:** Where does the public API live, what are the exact
  `en` and `la` spellings, and should `#4448`–`#4453` prove the contract in
  Rust host code before freezing a public Norma surface?
- **Recommended starting point:** Prove the generic owner contract in host code
  first (keeping it independent of `HostedDriver`), and propose one English
  module path **`faber:owners`** (recall module paths are always English;
  Latin paths are `E1739`). Candidate surface (illustrative, **not** reserved
  in locale packs or checked by the compiler yet):
  - Types (`en` / candidate `la`): `Owner<D, T>` / `Dominus<D, T>`,
    `PointKey<D>` / `ClavisPuncti<D>`, `EntryHandle<D, T>` / `Ansa<D, T>`,
    `OwnerAddress` / `InscriptioDomini`, `PlacementEpoch` / `EpochaLoci`,
    `CloseReport` / `RelatioClausurae`, `InstanceFault` / `CulpaInstantiae`.
  - Methods (ordinary calls, matching `#4374` method convention and avoiding
    collision with `#4374` Ruling 7 intrinsic names on spaces/points):
    `length()`, `get(key)`, `get_or_init(key)` *(lazy)*, `retry(key)` *(lazy)*,
    `with_mut(key, f)`, `address(key)`, `close()`.
  - Fault variants (following `fault.IoFault` — discriminated union, no
    message strings): `InvalidKey`, `DomainMismatch`, `UnaffordableKey`,
    `InitFailed`, `RecursiveInit`, `Cancelled`, `StaleHandle`, `StaleEpoch`,
    `OwnerClosed`, `NotFailed`, `AlreadyInitialized`, `ShutdownUnconfirmed`.
- **Alternatives:**
  - *Extend `faber:mesh`:* Keeps networking/addressing in one module, but couples
    pure local ownership (which has no sockets or routing) to mesh I/O types.
  - *Immediate Norma-first surface in `#4448`:* Exposes the final language API
    earlier, but blocks `#4448` on `#4418` generic space-parameter spelling and
    risks churn if `#4449`–`#4453` reveal friction.

### OD-2: Retry policy, failure caching, and waiter cancellation semantics

- **Decision needed:**
  1. Should `failed` cache its error until explicit `retry(key)`, or auto-retry
     on the next `get_or_init(key)`?
  2. When the **last** waiter cancels during an in-flight lazy construction,
     should the attempt finish normally or be cooperatively aborted?
- **Recommended starting point:**
  1. **Cache `failed` + explicit `retry(key)`.** Prevents silent retry storms
     for expensive/effectful factories and makes failure deterministic for
     waiters arriving after the failure.
  2. **Last-waiter cancellation continues** the attempt to completion if the
     owner stays `open` (avoiding wasted partial work when another caller asks
     shortly after, and keeping cancellation strictly distinct from owner
     shutdown). Only owner `close` cancels an in-flight construction.
- **Alternatives:**
  - *Auto-evict `failed → vacant` on failure:* Simpler state set, but risks
    hidden retry loops under repeated polling.
  - *Cooperative abort when waiter count hits 0:* Saves resources for abandoned
    slow factories, but requires a deterministic cancellation-race rule when a
    new waiter arrives right as abort is signalled (would need an extra
    `cancelling` substate).

### OD-3: Publication, teardown ordering, and unconfirmed-shutdown reporting

- **Decision needed:**
  1. Confirm atomic all-or-nothing eager publication and LIFO rollback/close order.
  2. Should calling `close()` a second time be idempotent (returning the cached
     `CloseReport`) or fail with `AlreadyClosed`?
  3. How should unconfirmed shutdown and cleanup errors be reported: structured
     `CloseReport` return value, `⇥ InstanceFault.ShutdownUnconfirmed`, or both?
- **Recommended starting point:**
  1. **Atomic eager publish + LIFO rollback/close** (symmetric with RAII and
     scoped cleanup; never exposes a partial owner).
  2. **Idempotent `close()`** returning the finalized `CloseReport` (never runs
     any destructor twice; preserves prior unconfirmed entries on repeat calls).
  3. **Return `CloseReport`** directly on `close()` (containing `confirmed_count`,
     `errors`, and `unconfirmed` keys/IDs) rather than throwing on the first
     error, so **all** failures are preserved together. The `#4453` host adapter
     maps unconfirmed entries directly to `TaskOutcome::ShutdownUnconfirmed`
     and `TeardownRecord.tainted`.
- **Alternatives:**
  - *Throw `InstanceFault.ShutdownUnconfirmed` on `⇥`:* Forces callers to handle
    unconfirmed teardown via `do/catch`, matching `faber:fault` ergonomics, but
    requires bundling the full report inside the fault payload so no entry error
    is lost.
  - *FIFO close order:* Matches creation order rather than unwinding
    dependencies; unsafe if later entries reference earlier entries.

### OD-4: Owner-local serialization, exclusive mutation, and re-entrancy scope

- **Decision needed:**
  1. What exclusive mutation contract should callers use: scoped callback
     `with_mut(key, f)`, RAII/borrow guard, or message/command dispatch?
  2. Should a factory executing inside an owner reject **same-key** recursion
     only (plus cross-key cycles), or **any** re-entrant lookup into the same
     owner?
  3. Confirm metadata lock is **not** held across factory execution or user
     callbacks (required for `#4451` independent progress on `k' ≠ k`).
- **Recommended starting point:**
  1. **Scoped exclusive callback `with_mut(key, fn (mut T) → R) → R`** (avoids
     escaping mutable alias handles that undermine single-owner serialization
     and aligns with Faber's `E1535`/`E1537` borrow discipline). Note: closure
     capture limitations in Faber (`E1664` for bounded buffers) must be checked
     before locking this into Norma.
  2. **Reject same-key recursion + cross-key wait cycles** (via the owner's
     active-construction dependency edge set) while permitting reads of
     already-`ready` entries inside the same owner.
  3. **Short metadata critical section only** — never hold the owner table lock
     across factory execution or callbacks.
- **Alternatives:**
  - *Reject all owner re-entrancy inside factories:* Simpler implementation and
    trivially deadlock-free, but prevents a worker factory from consulting a
    sibling `ready` entry during initialization.
  - *Per-key command mailbox / actor loop:* Cleanest fit for async hosted
    sessions (`#4453`), but heavier for simple synchronous in-process owners.
  - *Explicit exclusive borrow guard:* More ergonomic than callbacks in Rust,
    but requires lifetime/drop enforcement in Faber source that does not yet
    exist for arbitrary user handles.

### OD-5: Compact ordinal vs. structured key representation & affordability bound

- **Decision needed:** What affordability limit governs whether a domain uses a
  compact integer ordinal (`u64` / `u128`) vs. canonical structured coordinates,
  and should oversized domains fail with `UnaffordableKey`?
- **Recommended starting point:** Reuse checked compact ordinals when the
  domain cardinality fits `u64` (matching existing host indexing); support
  canonical coordinate tuples when explicitly requested for structured sparse
  access; refuse any dense table allocation or silent ordinal narrowing
  (`UnaffordableKey`). Defer arbitrary-width (`> u128`) key indexing budgets
  until a concrete consumer needs them.
- **Alternatives:** Always use structured coordinate tuples (simpler uniformity,
  more bytes/hashing on dense small domains like `Worker`), or allow `inf`
  ordinals everywhere (unbounded allocation cost, harder wire format).

### OD-6: Wire envelope compatibility with `AgentEnvelope`

- **Decision needed:** Should `OwnerAddress` + `PlacementEpoch` define a
  separate versioned envelope schema, or extend `AgentEnvelope`?
- **Recommended starting point:** **Separate versioned schema** (do not break
  `AgentEnvelope` `ENVELOPE_VERSION = 1` in
  [`agent_address.rs`](../../crates/faber-compiler-host/src/agent_address.rs#L13),
  which validates `obj.len() == 8`). Leave `AgentHandle`'s 4-byte, 24-bit
  non-recycling layout untouched.
- **Alternatives:** Bump `AgentEnvelope` to version 2 with optional owner/epoch
  fields (consolidates transport framing, but couples unrelated mesh/agent
  callers to `#4400`).

### OD-7: Initial value of `PlacementEpoch`

- **Decision needed:** Should `PlacementEpoch` start at `1` (reserving `0` as
  unset, matching `AgentHandle` and `docs/design/agent-history-handles.md`) or
  `0`?
- **Recommended starting point:** Start at **`1`**, reserve **`0` as unset**,
  and increment via checked `u64::checked_add(1)` (never wrap).
- **Alternatives:** Start at `0` with `Option<PlacementEpoch>` for unset (more
  Rust-idiomatic, less consistent with existing handle conventions).

### OD-8: Target refusals and diagnostic code allocation

- **Decision needed:** Confirm that owners remain host-only in this phase and
  defer allocating `E####` diagnostic codes until implementation PRs land.
- **Recommended starting point:** Host-only initial contract (CLIF host and
  `faber-compiler-host`). Device kernels and non-host source emitters explicitly
  refuse owner instantiation/lookup with no silent fallback. Allocate permanent
  diagnostic codes in
  [`docs/design/diagnostic-code-allocation.tsv`](./diagnostic-code-allocation.tsv)
  only when the enforcing implementation PR is authorized.

---

## 10. Related documents

- [`docs/design/space-map-observations.md`](./space-map-observations.md) — `{ values, valid }` space-map contract and compact-ordinal vs. position distinction.
- [`docs/design/function-space-targets.md`](./function-space-targets.md) — Target admission boundaries and current `E1765`/`E1741` refusals.
- [`docs/design/allocation-and-memory-lifecycle.md`](./allocation-and-memory-lifecycle.md) — Ownership classes, root arena, and scoped `arena` rules.
- [`docs/design/agent-history-handles.md`](./agent-history-handles.md) — Process-local 24-bit `AgentHandle` budget and non-recycling semantics.
- [`docs/design/mesh-host-relay.md`](./mesh-host-relay.md) — Separation of relay state from host-owned sockets and eviction boundaries.
- [`docs/verification/space-conformance.md`](../verification/space-conformance.md) — Executed evidence vs. compilation refusals for current spaces.
