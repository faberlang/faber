# ISA contract proposal

This note proposes a boundary for the in-tree ISA emitter. It does not change
public formats, CLI routing, provider defaults, or release behavior. The
canonical LIR remains the input contract. The ISA representation is an
in-process, verified lowering boundary.

## Representation choice

1. **Separate instruction types.** Give each stage or target its own
   instruction enum (for example, shared virtual operations, then AArch64 and
   x86-64 operations). This makes target-only forms explicit, but creates
   conversion layers and risks duplicating common operation semantics.
2. **Verified plans over common operations.** Keep one typed virtual operation
   set and attach verified plans for shared simplification facts,
   target capability/legalization decisions, and target allocation/ABI facts.
   A plan is valid only for the exact operation graph and profile it verifies.

Prefer the second design. Keep the common operations target-neutral, and model
native instruction choices in target-private selectors. Use distinct types at
hard stage boundaries when they prevent invalid states. Avoid making parallel
copies of every common operation merely to name a stage. AMD remains a separate
family-specific lowering and verification path. It supplies neither ISA plans nor an
implicit source of ISA semantics.

## Ownership and pass contract

Norma owns decoding and canonical LIR validation. The ISA adapter owns a typed
projection, preserving stable source origins and all required semantic facts.
Shared ISA passes own only transformations whose legality follows from common
operation effects, traps, and control flow. They receive validated operations
and an explicit effect model, and return a new graph plus a verification result.
They do not mutate an untracked shared LIR value.

A target profile owns capabilities, register classes (if any), ABI constraints,
immediate limits, and runtime requirements. Legalization consumes the verified
shared graph and profile and returns legal operations, explicit expansions,
runtime requirements or a refusal. Native allocation consumes those operations, block order, ABI constraints,
and a liveness/effect summary. Its plan records widths, locations, fixed
constraints, live ranges, call clobbers, frame layout, and the graph/profile
identity it covers. The encoder accepts only a plan verified for its target.

Any graph rewrite, profile change, ABI change, or change to liveness-relevant
facts invalidates dependent legality and allocation plans. Recompute them from
the earliest affected stage. Never patch an old plan silently. Diagnostics keep
an origin chain from generated operations to the originating LIR operation and
source span when available. Validation and semantic refusals point to the original operation.
Target capability refusals name the unsupported operation and profile
requirement. Encoder invariant failures identify the violated plan invariant
and are reported as internal errors.

Downstream passes retain typed operation and value
identities, types/widths, CFG and block arguments, effects/trap behavior,
imports/signatures/calling conventions, data and entry identity, source origins,
and derived facts that are explicitly tied to a graph version. Do not rely on
string tags, names, or reconstructed conventions as semantic truth.

## Required cases and invariants

1. **Select.** A pure, non-trapping diamond may become a select in shared ISA
   form. The verifier checks both arms and preserves the condition and value
   types. A target that lacks a select may expand it during legalization.
2. **Trapping arm.** A division or other trapping operation in either arm
   prevents eager select conversion. Preserve control dependence so the trap
   occurs only on the selected path. Do not let a target selector erase it.
3. **Cyclic loop copy.** Block-argument transfers are simultaneous. The shared
   copy scheduler emits a cycle-safe sequence using a target-provided
   temporary location. The plan proves the temporary is available and not an
   overwritten source or destination.
4. **Address-taken slot.** An escaping or address-taken slot remains memory
   backed and is not promoted to a virtual register value. The escape/effect
   fact survives projection and is checked before allocation.
5. **Indirect call.** The operation retains a typed signature, calling
   convention, and callee value. Legalization checks target support. Allocation
   honors fixed argument/result locations and call clobbers. The encoder does
   not infer the signature from a symbol name.
6. **Runtime import.** Preserve import identity, signature, and calling
   convention through the plan. A target must explicitly provide a compatible
   runtime binding or refuse with a diagnostic tied to the import origin.

A stack target uses the same operations and effect rules. Its plan records
typed locals, operand-stack effects, structured labels and branch signatures.
The verifier checks stack balance at joins and the types of loop backedges.
This path never enters the physical register allocator.

## Design review for #1902

Use verified plans over shared operations for the initial scalar slice. The
diamond and cyclic copy need the same semantic checks on both paths, while
register interference and stack balance require different proofs. Keep those
proofs separate. A graph revision can identify a verified in-place rewrite
without cloning the entire graph. Test invalidation by changing an edge after
planning and requiring both encoders to reject the stale plan.

Keep instruction encoding private to each target. If a target needs an
operation that cannot be expressed without weakening shared verification,
introduce a target-specific type at that boundary and document its invariant.
