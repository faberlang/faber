# AIR-lane VJP: bounded feasibility and oracle

This package tests the current `@ radix` reverse-mode companion path on one
small pure-tensor linear objective:

```text
L = mean(X ⋅ W)
```

`X` and `W` are 4×4 tensors. The input rows are `[1, 2, 3, 4]`; every row
of `W` is `[2, 1, 1, 3]`. Thus every row of `X ⋅ W` is `[20, 10, 10, 30]`
and `L = 17.5`.

For upstream cotangent 1, the hand-derived independent oracle is

```text
dL/dX[i,k] = sum_j W[k,j] / 16 = 7/16 = 0.4375
dL/dW[k,j] = sum_i X[i,k] / 16 = k-column value / 4
```

The Faber entry evaluates those scalar formulas separately from the generated
backward companion and asserts every one of the 32 gradient elements. It also
asserts the forward scalar loss. The tolerance is `1e-5`; all reported values
in the passing reference and Metal runs are exact binary fractions.

## Evidence boundary

- **Differentiated surface proved here:** generic tensor matrix multiplication,
  a tensor mean returning a scalar `f32`, the generated VJP companion, and all
  tensor-parameter gradients for this concrete shape and input.
- **Scalar code:** the primal returns a scalar loss, but it has no scalar-valued
  input parameter. This package does not establish scalar-parameter gradients.
  The general companion ABI returns a gradient slot for each tensor-typed
  primal parameter (see `docs/design/aiml-foundation.md`, “What ships today”).
- **Control flow:** the differentiated function has no branch or loop. The two
  small `@ kernel` seed routines contain a conditional and lane stores only to
  prepare deterministic inputs; they are not differentiated. This is not a
  control-flow VJP proof. Current reverse-AD validation linearizes admitted
  control flow and rejects unresolved runtime branch conditions; the generated
  differentiable-eligibility contract lists loops and loop control as refused
  (`crates/radix-air/src/reverse_ad/validate.rs`,
  `crates/radix-air/src/generated_differentiable_eligibility.rs`).
- **Mutable-lane boundary:** `seed_x` and `seed_w` are ordinary device data
  initialization. Their existence must not be read as general mutable-lane
  support in AIR or autodiff. The `loss` primal itself is pure tensor
  computation; this package makes no claim that training simulations with
  mutable lane stores are differentiable.
- **Targets/devices:** successful evidence below is a recorded capture from the retired
  reference runner (not rerun) and Apple Metal. CPU was explicitly attempted but fails in device execution before
  the companion can be compared (details below); this is not CPU parity proof.
  CUDA is not available on this Apple arm64 host. No other compiler target is
  claimed by this package.

`faber run` does not expose a source-level “selected backend” query to this
program. The command heading records how the capture was made; CPU and Metal also
print the CLI's actual selected-backend receipt. A heading is not substituted
for a successful device run: the CPU failure is reported as such.

## Proofs and captured results

Commands were run from the repository root with the built `target/debug/faber`.
The recorded outputs below preserve the actual backend selection and program
results. CPU output is the failed run, not a passing oracle comparison.

### Reference (recorded capture, retired runner; not rerun)

Backend: **reference** (selected by the command shown here; the reference route
does not print a device-discovery receipt).

```console
$ target/debug/faber run --device interpreter corpus/acceptance/air-lane-vjp
loss actual=17.5 oracle=17.5
gradient dx[0,0] actual=0.4375 oracle=0.4375
gradient dx[0,1] actual=0.4375 oracle=0.4375
gradient dx[0,2] actual=0.4375 oracle=0.4375
gradient dx[0,3] actual=0.4375 oracle=0.4375
gradient dx[1,0] actual=0.4375 oracle=0.4375
gradient dx[1,1] actual=0.4375 oracle=0.4375
gradient dx[1,2] actual=0.4375 oracle=0.4375
gradient dx[1,3] actual=0.4375 oracle=0.4375
gradient dx[2,0] actual=0.4375 oracle=0.4375
gradient dx[2,1] actual=0.4375 oracle=0.4375
gradient dx[2,2] actual=0.4375 oracle=0.4375
gradient dx[2,3] actual=0.4375 oracle=0.4375
gradient dx[3,0] actual=0.4375 oracle=0.4375
gradient dx[3,1] actual=0.4375 oracle=0.4375
gradient dx[3,2] actual=0.4375 oracle=0.4375
gradient dx[3,3] actual=0.4375 oracle=0.4375
gradient dw[0,0] actual=0.25 oracle=0.25
gradient dw[0,1] actual=0.25 oracle=0.25
gradient dw[0,2] actual=0.25 oracle=0.25
gradient dw[0,3] actual=0.25 oracle=0.25
gradient dw[1,0] actual=0.5 oracle=0.5
gradient dw[1,1] actual=0.5 oracle=0.5
gradient dw[1,2] actual=0.5 oracle=0.5
gradient dw[1,3] actual=0.5 oracle=0.5
gradient dw[2,0] actual=0.75 oracle=0.75
gradient dw[2,1] actual=0.75 oracle=0.75
gradient dw[2,2] actual=0.75 oracle=0.75
gradient dw[2,3] actual=0.75 oracle=0.75
gradient dw[3,0] actual=1.0 oracle=1.0
gradient dw[3,1] actual=1.0 oracle=1.0
gradient dw[3,2] actual=1.0 oracle=1.0
gradient dw[3,3] actual=1.0 oracle=1.0
PASS: all 32 gradient elements match the hand-derived VJP
```

Result: exit 0; all 32 gradient assertions and the scalar loss assertion pass.

### CPU device

Backend: **cpu**. The CLI receipt confirms the selected backend, but execution
fails before a VJP result is produced.

```console
$ target/debug/faber run --device cpu corpus/acceptance/air-lane-vjp
device: selected backend `cpu` on the local host
error[PKG001:E_DEVICE_UNSUPPORTED] tool corpus/acceptance/air-lane-vjp
message: device operation E_DEVICE_UNSUPPORTED failed: kernel `k6__0`: no producer for buffer `x` in the unit sequence
```

Result: exit 70. The primal passes package checking and the reference/Metal
runs, but CPU execution reports no producer for the `x` read resource in the
unit sequence. Consequently this package cannot claim CPU VJP parity. This is
an observed runtime/device-route limitation, not a language change proposal.

### Metal hardware

Backend: **metal**, Apple M5 Max, as confirmed by the actual CLI receipt.

```console
$ target/debug/faber run --device metal corpus/acceptance/air-lane-vjp
device: selected backend `metal` on Apple M5 Max (memory budget 30150672384 bytes)
loss actual=17.5 oracle=17.5
gradient dx[0,0] actual=0.4375 oracle=0.4375
gradient dx[0,1] actual=0.4375 oracle=0.4375
gradient dx[0,2] actual=0.4375 oracle=0.4375
gradient dx[0,3] actual=0.4375 oracle=0.4375
gradient dx[1,0] actual=0.4375 oracle=0.4375
gradient dx[1,1] actual=0.4375 oracle=0.4375
gradient dx[1,2] actual=0.4375 oracle=0.4375
gradient dx[1,3] actual=0.4375 oracle=0.4375
gradient dx[2,0] actual=0.4375 oracle=0.4375
gradient dx[2,1] actual=0.4375 oracle=0.4375
gradient dx[2,2] actual=0.4375 oracle=0.4375
gradient dx[2,3] actual=0.4375 oracle=0.4375
gradient dx[3,0] actual=0.4375 oracle=0.4375
gradient dx[3,1] actual=0.4375 oracle=0.4375
gradient dx[3,2] actual=0.4375 oracle=0.4375
gradient dx[3,3] actual=0.4375 oracle=0.4375
gradient dw[0,0] actual=0.25 oracle=0.25
gradient dw[0,1] actual=0.25 oracle=0.25
gradient dw[0,2] actual=0.25 oracle=0.25
gradient dw[0,3] actual=0.25 oracle=0.25
gradient dw[1,0] actual=0.5 oracle=0.5
gradient dw[1,1] actual=0.5 oracle=0.5
gradient dw[1,2] actual=0.5 oracle=0.5
gradient dw[1,3] actual=0.5 oracle=0.5
gradient dw[2,0] actual=0.75 oracle=0.75
gradient dw[2,1] actual=0.75 oracle=0.75
gradient dw[2,2] actual=0.75 oracle=0.75
gradient dw[2,3] actual=0.75 oracle=0.75
gradient dw[3,0] actual=1.0 oracle=1.0
gradient dw[3,1] actual=1.0 oracle=1.0
gradient dw[3,2] actual=1.0 oracle=1.0
gradient dw[3,3] actual=1.0 oracle=1.0
PASS: all 32 gradient elements match the hand-derived VJP
```

Result: exit 0; all gradients agree on this actual Metal run.

The reproducible hardware regression is
`crates/faber/src/package/device/air_lane_vjp_hw_test.rs`:
`cargo test -p faber air_lane_vjp` runs
`air_lane_vjp_package_assertions_pass_on_metal`, which runs this acceptance
package on Metal and requires both the `loss actual=17.5 oracle=17.5` line and
the final all-32-gradients PASS marker. The test skips only when no Metal
device is present; on hardware, package execution errors or assertion failures
fail the test. It is also listed in
`scripta/gpu-verification/metal-inventory.json`.

### CUDA availability

Skipped: this is an Apple arm64 Darwin host (`uname -a` reports Darwin arm64),
with no `nvidia-smi` executable or CUDA device available. No CUDA hardware proof
is claimed.

### Package check

Result: package check succeeded (the CLI printed its absolute package path; the
path is abbreviated here for portability).
