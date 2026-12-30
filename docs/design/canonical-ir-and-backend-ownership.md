# Compiler ownership, canonical IR and verifiable Faber documents

Design direction agreed on 2026-12-12. The implementation observations below refer to
Radix `dc6f96a06a`. This record guides future work. Released codecs and tools still
define what existing files and plugins can use.

**Finish extracting the emitters first. Then move day-to-day compiler development to
`faberlang/faber`. Undertake the wider IR redesign from the public compiler repository.**
A new wire format, wholesale rewrite in Faber, formal proofs and document signing can
all wait. The immediate test is whether we can develop, test and release the compiler
from a public checkout without a private backend checkout.

## Delivery order

| Order | Deliverable | Evidence for moving on |
| --- | --- | --- |
| 1. Extract | Independent backends using the available versioned IR interfaces | Each target works through its installed package. The compiler builds and tests without private implementations, including test-only copies. |
| 2. Change the source of truth | Direct compiler development in `faberlang/faber` | A clean public PR, CI run and release exercise the new ownership. Exactly one repository publishes each compiler artifact. |
| 3. Generalize | Consumer-independent HIR, MIR, AIR, LIR and KIR | Independent consumers receive the same canonical bytes and preserve the specified behavior or refuse explicitly. |
| 4. Specify and verify | Public IR specifications, executable Faber references, conformance suites and independently checkable evidence | An independent implementation can read, validate and evaluate examples using the specification. A verifier can identify exactly what a proof or signature covers. |

Write down contracts and preserve fixtures as each emitter moves. This keeps the evidence
needed for later specifications. Stages 3 and 4 can proceed together by IR after the
repository cutover. A contract needed to remove a private dependency belongs in validation step 1.
A general improvement to every IR belongs in the later work.

### Finish the existing extraction

The emitter protocol epic and
the Wave 2 tracker own this work.
Keep the compiler's shared frontend and semantic passes in one place. The older
description of a thin printer works for some targets. A GPU backend also needs to
own the code that turns its output into a running computation.

For each backend, inventory the production and development dependency graphs, source
trees, embedded runtime files, CLI aliases, discovery, package assembly, build scripts,
hardware workflows, artifact checks and local and distributed execution. Compare the
external code against the **current in-tree implementation** before removing it. A port
may have diverged since its initial copy. Preserve later fixes, optimizations, negative
cases and hardware oracles. Move target-specific tests to the backend. Keep generic
contract tests in the compiler and real cross-repository integration tests at release
boundaries.

CUDA illustrates the difference between a working cutover and a completed extraction.
The printer cutover and
entry validation landed. The
[1.0.1 emitter](https://github.com/faberlang/releases/releases/tag/faber-emit-cuda-v1.0.1)
builds against published KIR. At the recorded revision, `radix-kir-ptx` still serves
four development dependencies, `radix-device-cuda` still implements execution, and the
compiler still understands PTX declarations. CUDA ownership
includes all three. The inline constants change is a useful regression case. An
eight-byte inline value and an eight-byte pointer can have the same width and different
meanings. Verify the bytes the driver receives as well as the printed signature.

The exit test for a device backend includes an explicit request with the provider
absent, incompatible and installed. Missing support must produce a named refusal.
Success must exercise the actual provider through inspection, build or emission,
execution and applicable cluster routes. Test malformed metadata, stale handles,
incompatible bindings and failure before artifact publication. Compare numerical
results and representative performance against a pinned baseline. A passing printer
suite alone cannot establish driver behavior or performance.

A transitional profile adapter may be needed to support an existing KIR reader.
Document the dependency, owner and removal condition. Keep private implementations
behind the external boundary. A public compiler can still contain historical
target-shaped data while schema migration is pending. Track that debt explicitly.

### Make the public repository authoritative

Today compiler changes cross a filtered export before plugin authors can pin public
crates. Export policy rewrites manifests and locks, filters source and tests, and
reconciles release history. A private build can pass while the public candidate fails.
A delayed public revision can then block otherwise independent plugin releases. The
1.36 mirror incident illustrates
this operational cost. The public test-build report
also shows why a successful binary build is insufficient evidence for a development
repository.

Before switching writers:

1. Classify everything still excluded by the export, including assets, tests,
   operational workflows and historical material. Preserve private history and
   private operational data. Use the reviewed public history as the starting point.
2. Match a known compiler revision to its public counterpart. Reconcile outstanding
   changes, release tags, package versions, schemas and plugin compatibility.
   Reproduce the compiler build, corpus gates, install and upgrade from a clean
   public checkout. Check both a minimal installation and installed external targets.
3. Transfer the public-safe backlog, release ownership, branch protections, CI,
   documentation and contribution instructions. Record where private integration
   tests run and how their results are tied to a public commit. Keep credentials
   and private source outside public jobs and logs.
4. At an explicit cutover, drain changes, freeze the old writer, verify the final
   revision mapping and disable the mirror writer before taking direct public
   commits. Exercise a normal public PR and a release. Record a rollback point
   and a way to pause publishing without losing later public commits.
5. Retire redundant export plumbing and duplicate gates after the new path is
   demonstrated. Retain private records and redirect outstanding compiler work.

The current mirror-only rule applies until that cutover. This document authorizes
neither a public history rewrite nor publication of private repositories.

## Three independent decisions

| Question | Examples |
| --- | --- |
| Who can read the implementation? | Public specification, public library, private commercial backend |
| What language implements it? | Faber, Rust, C, or a mix at a native boundary |
| Who owns and distributes it? | Compiler, Norma, Gradus, shared library, emitter, device runtime, application |

Prefer Faber when the component has a clear boundary and meets its correctness,
performance, interoperability and operational requirements. Norma demonstrates that
pure Faber can ship embedded in a Rust compiler. Gradus demonstrates that a
separately distributed pure-Faber library can carry substantial ML and differentiation
work. A private instruction selector can be written in Faber. A public compiler
component can remain in Rust while its Faber replacement matures.

For an extraction, move the working implementation first. Port one component at a
time against the same fixtures, semantic oracle and benchmark conditions. Preserve
a bootstrappable compiler path. Record concrete Faber limitations encountered during
a port as language or toolchain work. Self-hosting is a possible outcome of these
steps, never an entry condition.

## The canonical IR contract

For fixed authored input, resolved dependency identities, language edition, semantic
options, IR schema and producer rules, a given canonical IR has one byte representation.
Changing the requested emitter, installed plugins, driver, host architecture or
accelerator must leave it unchanged. This covers construction, validation, encoding
and cache lookup. A pipeline that specializes first and strips the target name at
serialization still violates this rule.

A source author can explicitly require a native import, a numerical policy or a
particular synchronization relationship. Preserve that requirement in the document.
A consumer can implement it or explain why it cannot. A compiler-selected hardware
profile, runtime symbol mapping or scheduling decision belongs downstream.

The compiler checks whether the program is meaningful and legal. A consumer checks
whether it can realize the program under its constraints. A valid document can exist
on a machine with no capable consumer. Target independence also permits a fixed
abstract machine model, such as LIR's eight-byte pointer model, when the specification
defines it consistently.

### Audit by layer

| Layer | Canonical content | Work indicated by the current implementation |
| --- | --- | --- |
| HIR | Resolved declarations, types, contracts, library identities, authored requirements | Replace serialized Rust runtime module, method and type mappings with consumer lookup. Derive Metal and AMD reports from requirements. Move emitter-requested host float widening to a semantics-preserving consumer pass. |
| AIR | Pure operations, mathematical domains, exact values, transformation provenance and derivative relationships | Audit admission and materialization against mathematical semantics. Keep StableHLO, Lean and hardware constraints in consumers. Preserve the identity of the transformed graph used for a proof. |
| MIR | Operational control flow, evaluation order, value and storage semantics, traps and recovery | Specify the behavior of integer range edges once. Retire consumer-selectable guard omission from canonical lowering. Audit kernel preparation and imported module policy for the same issue. |
| LIR | Typed SSA, block arguments, explicit runtime imports, widths and low-level semantics | Use the target-independence ruling as precedent. The schema description and encoder are now reconciled (target-free schema 1); reconcile the freshness stamp. Audit linker-section hints and calling conventions for authored constraints versus implementation choices. |
| KIR | Parallel computation, data dependencies, access and ownership facts, numerical policy and required synchronization | Separate logical kernels from target planning, validation and physical scheduling. Introduce a versioned transition for current profile-bearing documents. |
| Executable images | Compiled artifacts and concrete dispatch data | Identify target-specific sections explicitly. A container such as FMIR may package both portable computation and specialized images. Give them distinct identities and compatibility rules. |

Concrete starting points at the recorded revision:

- HIR [library mappings](../../crates/radix-hir-fhir/src/sexp/libraries.rs),
  [kernel reports](../../crates/radix-hir-fhir/src/sexp/envelope/kernel.rs) and
  [host float adaptation](../../crates/radix-module/src/services/portable_hir.rs).
- [Emitter protocol descriptors](../../crates/faber-emitter-protocol/src/lib.rs) and
  [emitter options](../../crates/faber-emitter-api/src/lib.rs),
  [MIR guard policy](../../crates/radix-module/src/services/inspect.rs) and
  [MIR cache inputs](../../crates/radix-module/src/driver/portable_mir_input.rs).
- [AIR graph validation](air-wire-v1-graph-validation.md) and
  [numeric materialization](air-wire-v1-numeric-materialization.md).
- [LIR wire notes](lir-wire-v1.md) describe target-free schema 1: the
  [encoder](../../crates/radix-lir/src/sexp.rs) writes no target and legacy
  `(target ...)` envelopes are refused with `CodecError::LegacyTargetField`,
  while the [stamp](../../crates/radix-module/src/services/portable_lir.rs)
  still keys on a fixed `clif-host` profile (`target_id`). A fixed string in a
  cache key and a target-dependent program are different problems. Both deserve
  an explicit specification.
- [KIR codec](../../crates/radix-kir/src/program_codec.rs),
  [target validation](../../crates/radix-kir/src/validate.rs),
  [profile-dependent document preparation](../../crates/faber/src/package/kir_document.rs)
  and [FMIR device sections](../../crates/radix-mir-fmir/src/schema/device.rs).

## What happens to today's physical KIR?

Consider a matrix product with f16 inputs and f32 accumulation. The mathematical
operation is a sum of products. A logical kernel adds shapes, storage and access
contracts, parallel domains, ownership, allowed precision, reduction order and
determinism. None of those facts alone selects a physical tile.

Today [product lowering](../../crates/radix-kir-lower/src/product.rs) selects
16 × 8 × 16 fragments for one NVIDIA path and 8 × 8 × 8 for one Metal path.
The same code considers divisibility, layout, determinism and other preconditions.
A change to the target can therefore change the body before serialization.
[Lane lowering](../../crates/radix-kir-lower/src/lane.rs) also makes profile-specific
choices about cooperation and numeric conversion.

The proposed split preserves the useful algorithms:

1. Radix derives the logical operation, legality facts and observable constraints.
   It can prove alignment, disjoint writes and which operations may legally fuse.
2. An external backend chooses a profitable plan. It can tile the operation,
   specialize for a shape, introduce shared-memory padding, select fragments,
   partition work, allocate scratch and decide when to fuse. It must discharge
   resource and correctness obligations for its chosen plan.
3. The backend materializes code and validates its own binary or source format.
   It returns the entry, bindings and execution information needed by the host.

Existing physical KIR builders, validators and optimizers can move together behind
the boundary. Share them among consumers where worthwhile. A separate public
physical IR section would require evidence of a real interchange need. The term
*physical KIR* describes an implementation strategy, not a new file format.

For an authored barrier, a fixed reduction order, a specified workgroup relation
or a trap that must be observable, the logical IR must express the constraint even
if it eliminates an optimization. An implementation may select a different schedule
only when the constraint still holds. Refuse unsupported behavior explicitly.
A portable IR must never collapse to the intersection of the hardware available today.

## Composition and execution

Three contracts need separate specifications.

| Contract | Information exchanged |
| --- | --- |
| Compiler to emitter | A versioned `+++ sexp hir`, `mir`, `air`, `lir` or `kir` section, or a defined combination |
| Plugin host to emitter | Discovery, protocol and schema negotiation, operation, diagnostics, refusal, artifact publication |
| Host program to execution provider | Resource ownership, argument bindings, submission, completion, synchronization, faults and release |

The compiler-to-device-emitter boundary remains **`+++ sexp kir`**. A language-specific
SDK can implement a contract. A third party must be able to implement it without
importing private compiler types. A public target-neutral SDK is an authorized
direction. Its transport, packaging and relationship to the host ABI remain open.

A single application can need two compilations. The host emitter consumes LIR
(or HIR for a source route) and the parallel backend consumes KIR. Both need stable
logical kernel identities and argument contracts. A host import can name a logical
kernel while the provider binds it to one or more physical launches. This permits
a Metal backend to group kernels into libraries, CUDA to package PTX for driver
compilation, and AMD to choose LLVM-based or direct code-object generation.
The compiler should never have to parse PTX declarations or understand an AMD
object format to dispatch a logical operation.

A CPU can also be the host or the parallel device. A CPU kernel consumer could
lower KIR to LIR and reuse an ordinary native backend. This is a design option.
Neither a new device-plan section nor KIR-to-LIR lowering is settled.

Two execution designs remain plausible. A linked or dynamically loaded provider
can keep the launch path in process and requires a stable native interface. A
persistent service can retain resident allocations and isolate the driver, at the
cost of transfer, batching and failure-recovery design. Compare cold startup,
steady-state small launches, long resident runs, asynchronous transfers and
multi-device coordination. Never serialize the whole kernel document for every
iteration of an already prepared computation. Test stale handles, device loss,
duplicate submissions, partial failures, cleanup and cluster ownership.

### Migration and compatibility

> **Versioning & capability contract:** The target design combining a rarely-bumped
> `format` major, skippable tagged optional/advisory fields, and per-program
> `(requires (...))` feature sets (decoupled from internal `ir_cache` keys and aligned
> with BFAB v1) is specified in
> [IR Versioning & Capabilities Contract](ir-versioning-and-capabilities.md).

Version incompatible semantic or encoding changes explicitly. Preserve fixtures for
old documents, including malformed and previously admitted examples. A profile-bound
KIR document may have lost the logical choices needed to retarget it. Re-lower from
identified source when possible, otherwise require a compatible reader or return a
precise refusal. Relabeling such a document would misrepresent its semantics.

Release and test compatible consumers before changing the default producer. Record
the compiler, schema, plugin and runtime combinations tested. A cached payload that
fails identity or schema checks must never be executed as though current. Where a
source rebuild is permitted, report its provenance separately from the supplied
artifact. End the transition by removing consumer-selected canonical preparation
options and obsolete profile tables.

## Specifications as language deliverables

Each canonical IR needs a versioned, independently implementable specification.
A reader using only public materials should be able to write a second decoder,
reject malformed programs correctly and predict observable results. A codec that
round-trips its own output is only one piece of evidence.

For each tier publish:

- Abstract syntax, identifier scope, cross-module identity, types, allowed
  operations and references to adjacent tiers.
- Exact encoding and canonical bytes, including ordering, escaping, numeric bit
  patterns, normalization, optional fields, duplicate handling and version rules.
- Static validity, resource limits for decoding and the distinction between an
  invalid document and an unsupported valid program.
- Operational or mathematical semantics, including evaluation order, traps,
  recovery, effects, aliasing, precision, rounding, synchronization and permitted
  nondeterminism where applicable.
- Transformation obligations, a version migration policy and examples covering
  disputed cases. For instance, a wide integer intermediate may exceed the storage
  width and return to range before a checked store. An early trap changes behavior.
- Executable examples, malformed documents, negative cases, canonical byte vectors,
  conformance tests and a reference evaluator or formal model for the admitted subset.

Author executable parts in Faber wherever practical. Readers, writers, validators,
traversal libraries, interpreters and transformation checkers are production
components. Existing `norma:sexp` and `norma:emitter` provide parsing and envelope
support. A typed IR library would add node definitions, identities, semantic checks
and traversal. A useful first milestone is a Faber reader that consumes fixtures
produced by the Rust compiler, emits canonical bytes, and independently rejects
mutated invalid inputs. Then reverse the producer and consumer.

Maintain the written specification, Faber reference and formal semantics together.
When they disagree, resolve the discrepancy with a versioned decision and a
regression case. The repository layout is open. A standalone specification repository,
packages distributed through Norma and separately versioned libraries are options.
No new repository is required for the extraction milestone.

## Identity, signing and reproducibility

A single file can carry authored source, generated IR, reference inputs and outputs,
a formal model, authored proofs and attestations. Ordinary source-only files remain
valid. A document signature covers the complete unsigned document. Other identities
let us relate that document to its inputs and products.

| Identity | Inputs | Example invalidation |
| --- | --- | --- |
| Authored computation | Authored body, semantic metadata, dependency identities | Source edit, edition change or changed imported contract |
| IR content | Tier, schema and exact canonical payload | Different lowering result or encoding |
| Derivation | Input identities, producer version, semantic options and output identities | Rebuilt with a different compiler |
| Document | Exact file bytes through the end of the last non-signature section | Any change to those bytes, including a cache refresh that changes a payload |
| Deployment artifact | IR, backend and runtime identities, hardware profile, toolchain, options and artifact bytes | Different code generation or incompatible runtime |

A cache stamp answers whether recorded inputs still match. It does not authenticate
the cached payload. Hash the actual document bytes independently. The same source
can produce two valid IR revisions. Conversely, different sources can lower to
the same computation. Preserve those relationships explicitly. A driver update
can invalidate a deployment cache while leaving the logical computation untouched.

### Terminal signature sections

The design for the provenance epic
uses zero or more **terminal, repeatable** `+++ signature <type> <digest>` sections.
Each has its own TOML payload. The top-level `+++ toml` header participates in the
document digest verbatim. There is no field whitelist or per-signer section list.

> **Normative v1 specification:** The exact reversible trailer boundaries, marker
> grammar, versioned signer-message encoding, v1 TOML profile (including optional
> file-level `release` binding), and external key-rotation/revocation trust policy are
> settled in [Faber Document Signing Specification (v1)](document-signing-v1.md).
> Whole-document source signing is promoted ahead of `prior work` so official published
> `.fab` releases can carry verifiable file-level provenance immediately; canonical IR
> provenance, Lean replay, TLA+, and backend execution receipts remain under `prior work`.

The following abbreviated example shows two independent signatures over one document.
The digest and signature strings are placeholders. The first marker word after
`signature` names the signing algorithm. The digest includes its hash algorithm.

```text
+++ toml
locale = "en"

+++ faber
main {}

+++ signature ed25519 sha256:<document-digest>
version = 1
key = "<author key identifier>"
role = "author"
created = "2026-12-12T12:00:00Z"
signature = "<base64 signature by author>"

+++ signature ed25519 sha256:<document-digest>
version = 1
key = "<reviewer key identifier>"
role = "reviewer"
created = "2026-12-13T14:00:00Z"
signature = "<base64 signature by reviewer>"
```

Once the first signature starts, only signature sections may follow. Reject a
malformed trailer or a later ordinary section. Use the [document section scanner](../../crates/radix-module/src/driver/frontmatter.rs)
to identify real markers, including the case of marker-like lines inside multiline
Faber literals. Parse each payload independently with the TOML reader and validate
its signature schema. Signature payloads cannot supply executable content, override
metadata or participate in program interpretation.

#### Signing and verification

1. Separate the unsigned document from the complete signature trailer. Removing
   the trailer must recover the exact bytes that were hashed. Include the shebang,
   top-level metadata, comments, license, source, generated IR, tests, proofs and
   future ordinary sections as present, in file order. Preserve whitespace and
   line endings. Hash the original byte range without parsing and reserializing TOML.
2. Compute the digest once per hash algorithm. Every marker using that algorithm
   must agree with the recomputed value. A section freshness stamp cannot stand
   in for a digest of the bytes being signed.
3. Each signer signs a versioned, unambiguously framed message specific to Faber
   document signatures. Bind the signing algorithm, digest algorithm, document
   digest, key identity and all claims made by that signer, including role and
   creation time when present. Exclude the signature value itself. This prevents
   relabeling a reviewer as an author while retaining a valid signature.
4. Preserve existing signature sections when appending another signer to unchanged
   content. Each signature stands independently. A verifier checks each message
   against its key and reports the result separately from the document trust decision.
   Never update a prior signer's digest or reattach an old signature as valid after
   changing the signed bytes.

The versioned specification must settle the exact separator before the first
marker, including files that lack a final newline. Specify how to distinguish
framing from authored blank lines and how to handle LF, CRLF and a missing final
newline in the trailer. Require byte-for-byte recovery vectors for every accepted
case. The [formatter](../../crates/faber/src/commands/format_sections.rs) currently
reconstructs separators, so ordinary formatting cannot serve as the digest algorithm.

#### Trust, dependencies and publication

An independent signature can be removed without damaging the others. After all
signatures are removed, the file alone cannot distinguish stripping from an
unsigned original. A verifier that requires a publisher, a reviewer or a quorum
must obtain that requirement from trusted external policy. Resolve authorized keys
and roles there, count distinct authorized signers, and report unknown keys,
unsupported algorithms, invalid signatures and missing required signers separately.
A signature detects modification and authenticates a key holder's statement.
It cannot prevent edits or establish the truth of a proof.

An import declaration identifies what the document requests. To attest to a
particular dependency resolution, include its locked identities in the signed
content or bind a separate signed derivation receipt to this document's digest.

Format, check, generate caches and models, and verify proofs **before signing**.
Adding a signature leaves the original TOML header and computation untouched.
The [Lean freshness calculation](../../crates/radix-module/src/driver/portable_lean_input.rs)
hashes the verbatim header, body and imported interface digests. Signing must
preserve these inputs, including the body boundary of a source-only document.
Changing a generated section, even with unchanged source, changes the document
digest. Tools must make such changes explicit and require fresh signatures for
the revised document. Preserve a signed source edition separately when a derived
edition adds compiled sections. Its provenance can reference the original digest.

The v1 marker grammar, Single-EOL separator law, algorithm pair (`ed25519` + `sha256`),
key and value encodings, length-prefixed signed message framing, strict unknown-field
rejection, and external trust/rotation/revocation policy are settled in
[document-signing-v1.md](document-signing-v1.md). Countersigning and post-v1 algorithm
or schema extensions remain future work. The CLI/library path uses `ring` Ed25519
already linked in the workspace; the
Norma Ed25519 issue covers pure-Faber
cryptographic primitives for independent Faber tooling and cross-checking. The document
reader owns framing and preservation.

## Verification at the IR boundaries

A stable representation lets a theorem refer to one logical computation across
backends. It also creates an explicit obligation for each transformation to preserve
what the theorem assumes. A theorem about AIR applies to a particular executable
only through justified links from the modeled graph to the code that runs.

| Boundary | Example property to establish |
| --- | --- |
| Source to HIR | Resolution and elaboration preserve declared contracts |
| HIR through AIR | Specialization or differentiation preserves the specified mathematical relation on its domain |
| HIR or AIR to MIR | Effects, recovery and evaluation order are preserved |
| MIR to LIR | Fast integer paths agree with exact semantics, including cold recovery paths |
| MIR to KIR | Parallel writes are independent or explicitly coordinated, and required reductions preserve their order |
| KIR to device artifact | A tile decomposition covers every output exactly as required, including edges, with legal barriers and precision |
| Runtime protocol | Buffers outlive all queued uses, failed submissions never appear successful and retries cannot duplicate logical completion |

Define each relation in terms of observable behavior. Use exact equality where
required, allowed error bounds where specified and an explicit set of legal traces
for concurrent or nondeterministic execution. Reproducibility on one target does
not imply bitwise equality across vendors.

Use Lean for reusable semantics, transformation lemmas and program-specific proofs.
The existing [section implementation](../../crates/radix-module/src/driver/frontmatter.rs)
distinguishes generated `+++ lean model` from authored `+++ lean proof`.
Refreshing the model preserves the proof text. Record which input IR, model generator,
theorem, assumptions, imported definitions and checker version were actually verified.
A changed model requires the proof to be checked again. Model fidelity is itself
a proof or validation obligation.

For scheduling, asynchronous transfers, partition failure and retries, explore
TLA+ specifications. State the model bounds and fairness assumptions with any
model-checking result. Keep a bounded check distinct from a general proof.
A TLA+ document section is an open option. No marker syntax has been selected.

Two strategies can coexist. Prove a transformation once for all inputs satisfying
its preconditions, or validate a particular input and output pair. A document with
multiple canonical sections can support the second approach. Neither a matching
digest nor a signature establishes the correctness of a transformation.

## A test of the design

Take a scientific computation with a matrix product and an ordered reduction.
Generate its canonical sections on two hosts with different installed emitters.
Compare the canonical bytes, replay the logical oracle and check the authored
theorem against the exact model. Sign the completed document, append a second
signature and verify both against the same document digest. Hand the same KIR
to two GPU backends and a CPU consumer. Check numerical bounds, traps, synchronization and
observable ordering. Retain separate execution receipts linked to one logical input.

Then add a new backend using the published contract and corpus. It should need no
compiler change to register its hardware, choose a tile, validate its artifact or
implement its runtime. A genuinely new semantic operation may require a language or
IR revision. That is the distinction the architecture should make visible.
