# A2-flood-stencil Metal text line-count receipt

- **Date (UTC):** 2026-12-01 (re-measured; supersedes the `1640bf6e`/`e5c2c7a` reading below)
- **Source checkout commit:** `f63d935fd2061c40721f007b322a127cb83a13e8`
- **Recogniser deletion is MSL-inert:** the MIR control-flow shape recognisers were deleted by
  `da094b1f43`, which removed `crates/radix-mir/src/control.rs`, `crates/radix-mir/src/control_test.rs`
  and their two `#[cfg(test)] mod` declarations. The module was `#[cfg(test)]`-only with no
  production importer, so deleting it cannot change emitted MSL; this measurement is of the KIR
  route alone.
- **Binary:** scheduled `lean` build `9ac608bcfa4f08ec560df8972edf01fe3dd38a84` at
  `$CACHE_ROOT/faber-builds/lean/current/faber` (`faber 1.27.0`); nothing was built
  for this measurement.
- **Emit command:**
  `$CACHE_ROOT/faber-builds/lean/current/faber emit --target metal-text corpus/device/a2-flood-stencil -o <tmp>/a2.metal`
  (exit status 1).
- **Emit result:** no `.metal` file was produced. Package emission stopped at
  `kernel 48 decomposition failed: device function range loop/control flow cannot decompose into
  subchain kernels: projected storage in a decomposed loop; use statically bounded integer ranges
  or express iteration in a lane-form kernel`, reported as `metal-text package emit failed`.
  The command fails the whole library on the first refusal by design, so it prints no partial text.
  No device and no MIR interpreter was used.

## Stage-kernel line counts

Counts are unavailable for this case because package emission refused before writing MSL. The
stage entry kernels declared in `src/kernels.fab` are listed so the missing measurements are
explicit:

| Stage kernel | MSL lines |
| --- | ---: |
| `init_state` | not emitted |
| `wave_speed` | not emitted |
| `advance` | not emitted |
| `potential` | not emitted |
| `stage1` | not emitted |
| `stage2` | not emitted |
| `depth_plane` | not emitted |
| **Total** | **not emitted** |

The counting rule, had text been emitted, is to count each emitted kernel function from its
`kernel void` boundary to the line before the next `kernel void` boundary, with the last function
running through its closing brace; the total is the sum of those function-line counts. A refused
kernel has no emitted function, not a zero-line one. No emitted text was available to delimit or
count, so this receipt does not claim a new count.

A narrowed run (a temporary copy of the case with `advance` and its two calls removed) still
refused before printing, this time on a stage kernel: `kernel k54 cannot launch through KIR:
refused: needs: wide-integer-carrier (i64 add), wide-integer-carrier (i64 mul); missing on metal`.
That is the same wide-integer carrier gap the predecessor case recorded; it is why the stage
kernels themselves do not print. The kernel ordinal differs from the earlier `k47` reading only
because the narrowed copy and build differ; the requirement is the same.

## Historical baseline and comparison

The **43,075-line** baseline is historical: it came from the deleted MIR-to-Metal emitter, removed
in `f42063b91b`. The KIR route introduced in `05cae106b08` is what prints Metal text today, and it
does not emit this case on this checkout.

The predecessor `corpus/acceptance/a2-flood` (removed with that directory; its kernels are the
source of this case's stage bodies) recorded a **partial** KIR-route measurement of **8,325 lines**
at `42e3d6c591`, with five of its seven stage kernels refused for the same wide-integer carrier
gap. That number is not this case's count and is repeated only as the last KIR-route observation.
Any comparison is historical, not like-for-like and not a regression gate. No test or script
asserts an MSL size count. The historical A2 ladder README
(`corpus/acceptance/a2-flood/ladder/README.md:83-85`, removed with that directory) measures
different kernels, so those measurements are not substitutes for these stage-kernel counts.

## Gaps

The five gaps this case runs into are pre-existing capability or policy gaps, not regressions from
the recogniser deletion. Each is listed with the code that refuses or omits the behaviour.

1. **Projected storage in a decomposed range loop.** A decomposed loop that reads or writes a
   place with projections is refused by
   `crates/radix-kir-lower/src/kernel_decomposition/range.rs:188` (`projected storage in a
   decomposed loop`) and `:207` (`mutation of parameter or projected storage in a decomposed
   loop`). The emitter reports the refusal as `kernel 48` and does not map that ordinal back to a
   name, so the `advance` identification is an inference from its body: `advance` writes the
   projected places `clock[…]` and `om_al[…]` (`src/kernels.fab:505`). That body has no lane loop
   (it is a single-lane kernel), so this receipt does not claim `advance` contains the decomposed
   loop named in the message, nor that its decomposition refusal is proven; the inference is only
   that its projected writes are the kind of storage that refusal rejects. Effect: emission stops
   at that kernel and prints no MSL.
2. **Metal has no wide-integer carrier.** `crates/radix-kir/src/capability.rs:87` names the
   `wide-integer-carrier` feature and `:156` prints the `missing on <target>` line; the enveloped
   refusal (exit 69) is exercised by `crates/faber/tests/kir_integer_envelope_test.rs:11-14`. Effect:
   the narrowed copy without `advance` stops on a stage kernel (`i64` add/mul) for this reason.
3. **Device `Switch` has no structured form.** The structurizer ends every unhandled terminator at
   `crates/radix-mir/src/structurize.rs:653` (`not_yet_terminator`), with the `switch` name coming
   from `terminator_name` at `:386`. Device admission takes its structured-CFG allowance from
   `structurize_duplicating_tails` (`crates/radix-mir/src/device/safe.rs:422`), carried through
   `ExecutionForm` (`crates/radix-mir/src/device/safe/state.rs:470-477`) to the multi-block gate
   (`:500-502`), so a device function whose CFG contains `Switch` records the switch policy gap.
   The CPU device lowers `Switch` (`crates/radix-mir-clif/src/kernel/lower.rs:3962`), so such
   kernels run there and are refused here; the shape recognisers that used to admit two switch
   forms are gone.
4. **WGSL Region walker refusals.** The walker refuses forms it cannot render yet with
   `MirWgslTextProbeError::not_yet`: `Switch terminator`
   (`crates/radix-mir-wgsl/src/emit/region.rs:25`), any structurize error (`:28`), a multi-block
   Region carrying a workgroup reduction (`:31-33`), `Region::Fault` (`:119`) and `Region
   Unreachable` (`:122`), with further `not_yet` sites at `:83`, `:88`, `:110`, `:136` and `:159`.
   Those kernels are refused, not shape-matched.
5. **No method/public inline refusal policy.** `crates/radix-semantic/src/passes/thread_independence/calls.rs:505`
   (`is_inlinable_kernel`, visibility deliberately not excluded) and `:297` (`add_helper`), plus
   `crates/radix-semantic/src/passes/typecheck/reduction.rs:2503` (`is_inlinable_method`), establish
   safety for eligible calls only; no check refuses inline-by-default composition because a callee is
   a method or because a kernel is public (see the section below).

Follow-up issues for gaps 1 and 2 go to the operator to file: this record reports the gaps and does
not file them.

## Inline-by-default checks and gap

Semantic thread-independence analysis looks through eligible synchronous kernel-role calls,
including method calls and public kernels, and checks the callee body for safe effects and storage
accesses. `crates/radix-semantic/src/passes/thread_independence/calls.rs` defines
`is_inlinable_kernel` (kernel role and synchronous posture, visibility deliberately not excluded)
and `add_helper` builds caller-relative alias facts. Method eligibility is further limited to a
statically identified inlinable method in `crates/radix-semantic/src/passes/typecheck/reduction.rs`
(`is_inlinable_method`). Tests include `k8_thread_calls_test.rs`
(`public_kernel_call_is_looked_through`) and `k8_thread_methods_test.rs`
(`method_writing_its_tensor_field_at_another_coordinate_is_rejected`).

The MIR fragment composer documents that it preserves public launch definitions
(`crates/radix-mir-lower/src/fragment_composition.rs:192`), rejects call cycles before expansion,
and bounds each expansion by `max_cloned_nodes_per_entry` (65,536) and
`max_cloned_nodes_per_root_callsite` (32,768), reporting `reason = callsite_nodes`; that budget
diagnostic is covered by `crates/radix-module/src/mir/fragment_composition_test.rs:638-642`. **There is no
check that refuses inline-by-default composition because a callee is a method or because a kernel
is public.** The semantic checks establish safety for eligible calls; they do not enforce a
method/public non-inlining policy. That missing method/public refusal check is a gap, not a
claimed safeguard.

The line counts are an observation only. They are not asserted by a test, script, or size gate.
