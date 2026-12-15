# Tuple-step training fixture inventory

The live detector is `crates/faber/src/package/kir_build/training.rs`: it
recognises a backward-companion-selected entry local rebound from a separate
tuple-returning step call. These fixtures do not use `[device] steps`.

| Fixture | Target or exception |
| --- | --- |
| `corpus/device/training-sources` | Replace the host-carrier loop with a carried reduce retaining the two changing step sources, parity and transfer-count checks. The selected state is a bare tensor, not the record parameter required by record-carried training; runtime counts and `from` sources are also tracked by prior work. |
| `corpus/device/training-sources-lockstep` | Same target for the lockstep sources, preserving their distinct values, aliasing, parity and step counts. Bare tensor state needs prior work; runtime counts and `from` sources need prior work. |
| `crates/faber/src/package/device/training_test.rs` | `CARRIED_SOURCES_PACKAGE` and its source variants exercise step-source recognition, counts, identity, provenance and scoped entries. Migrate the corresponding positive coverage to record-carried folds after prior work, with runtime source/count cases depending on prior work. The handcrafted MIR tuple/projection and gradient-link fixtures should remain as detector regression coverage until detector retirement prior work; they test tuple-specific refusals and cannot simply be rewritten as folds without losing that coverage. |
| `crates/faber/src/package/device/rename_invariance_test.rs` | `TRAINING_STEP_SOURCE` and its renamed variant test tuple training recognition independent of names. Add equivalent record-carried rename coverage after prior work; retain the tuple assertion until prior work. Its selected state is a tensor. |
| `crates/faber/src/package/device/training_provenance_test.rs` | Variants of `CARRIED_SOURCES_PACKAGE` test gradient provenance and refusals. Preserve those tuple-detector regressions until prior work, and cover equivalent record-carried provenance after prior work. |
| `crates/faber/src/package/device/carried_record_resident_test.rs` | A `training_plan_facts` caller for the record-carried route, not a tuple-step fixture; retain as record-route coverage. |

`MIXED_TRAINING_PACKAGE` in `training_test.rs` deliberately combines a record
fold and a tensor tuple loop: `admit_training` refuses mixed identities in one
entry. Retain this refusal test until prior work; a full migration of the tensor half
requires prior work, not a second route in the same entry.

No tuple-step fixture above qualifies for migration to the landed training route
as-is: it requires a record-typed companion-selected parameter and nonempty
record field paths. Pure step and companion calls *can* appear in a carried
body; the issue is admission of the tensor state, not a blanket call ban.
Both routes stay live. The existing source packages intentionally use host
carrier loops and their route tests retain their source and transfer assertions.

## Not tuple-step trainers

- `corpus/device/training-adjoint`: one AD call.
- `corpus/device/span-train-probe`: in-place mutation, no companion step.
- `corpus/device/c4-tuple-return`: tuple-returning kernel, not training.
- `corpus/device/training-looped-shared-weight`: companion tuple rebound directly, not a separate step call.
- `corpus/device/training-static-facts`: compile-facts fixture.
