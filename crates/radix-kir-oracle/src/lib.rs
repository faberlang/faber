//! The KIR oracle: a test-only host reference executor for kernel programs.
//!
//! Stages execute in list order over program scratch. Workgroups execute in
//! linear order (x fastest), with structured lockstep execution within each
//! group. Private arrays belong to one lane; shared arrays are fresh per group.
//! Barriers and cooperative folds require complete participation at their scope.
//! Undefined scratch, shared and private cells cannot be read until written.
//! Programs with data races are outside the contract. This is never a product
//! interpreter or a runtime fallback.
//!
//! # What it implements
//!
//! * **Statements:** `Let`, `Var`, `Assign`, `Store` (with the destination's
//!   [`StorePolicy`](radix_kir::ir::StorePolicy)), `If`, `For`, `Loop`,
//!   `Break`, `Return`, `Barrier`, device `Fence`, serial/subgroup/workgroup `Fold`, blocked
//!   sum/product `Scan`, and `Fault`.
//! * **Expressions:** constants, locals, scalar parameters, `Unary`, `Arith`,
//!   `Fma`, `Compare`, `Select`, `Convert`, `Math`, buffer `Load` (any width
//!   with `Extract`), `PackedLoad` (bytes of a packed buffer, bound as a
//!   byte buffer), `IntDot` (exact, per signedness), `FloatFromBits`
//!   (binary16 or bfloat16 widened exactly), `ThreadId`, `GroupId`,
//!   `GroupSize`, `ExtentOf`, and
//!   `RangeOf` (the window bound in [`Memory::ranges`], whole when unbound).
//! * **Numbers** follow [`radix_kir::semantics`]: integer arithmetic is exact
//!   inside ruling 17's envelope (`[-2^63, 2^64 - 1]`, floor division, zero
//!   divisor a fault) and an integer intermediate that leaves it is a fault,
//!   float arithmetic is host IEEE, and the width and policy of a destination
//!   apply only at a store or conversion. `Fma` is fused (`mul_add`: one
//!   rounding), lane by lane when its operands are vectors, so it matches a
//!   device's explicit FMA bit for bit and not a separate multiply and add.
//! * **`Math`** runs on the host's `std`. A result is the reference for the
//!   default-tier tolerance (within the published bound of the exact value),
//!   **not** a bit-exact claim about any device's `exp`, `sin` or `tanh`.
//! * **Folds** use [`radix_kir::fold`]'s reference functions in exact mode: the
//!   defined order's bits are exact. Float elements and a
//!   defined order without a grid stage are implemented. An integer `Sum`,
//!   `Product`, `Max` or `Min` is exact and needs no order (the partials and
//!   the tree change no bit of an exact integer fold), so the oracle folds it
//!   with one ascending accumulator: a running total or product that leaves
//!   ruling 17's envelope is a fault of the lane, and an extremum is the plain
//!   integer one. A device that folds in another order may leave the envelope
//!   at a different step; a fold that never leaves it is the same value on
//!   every device.
//! * **Faults:** a `Fault` statement, a zero integer divisor, an exact integer
//!   intermediate that leaves ruling 17's envelope, and a trapping store or
//!   conversion that does not fit record a fault for the lane and stop it; the
//!   report keeps the **lowest faulting lane** (`lane =
//!   linear_group * threads_per_group + linear_thread`).
//!
//! # Two modes
//!
//! * **Exact mode** ([`Mode::Exact`], [`run`], the default) follows the
//!   program's operations and order in the stored precision. It predicts the
//!   bits of a [`Determinism::Deterministic`](radix_kir::Determinism) program
//!   (explicit `Fma` fused, a plain `a * b + c` as two roundings, a defined
//!   fold in its defined order). It is not the reference for a `Bounded`
//!   program, whose backend may contract and whose folds may reorder.
//! * **Reference mode** ([`Mode::Reference`], [`run_reference`]) evaluates float
//!   arithmetic in `f64`, folds exactly in `f64` (a `Sum` is the correctly
//!   rounded exact sum whatever the declared order; `Product` multiplies
//!   ascending in `f64`; the ordered operations use the combine law) and keeps
//!   float buffer values in `f64` until the caller reads them with
//!   [`Memory::reference`]. It is the oracle the 2026-11-05 reduction ruling
//!   names. Integer, raw-bits and coordinate results are exact in both modes.
//!
//! Two helpers state the ruling's acceptance rules:
//!
//! * [`reduction_within_bound`]: a reduction order is accepted when greedy
//!   outputs are unchanged and the error against the f64 or exact oracle at
//!   real shapes is within `sqrt(n) * 2^-24 * sum(|x|)` (for `f32`). The
//!   previous order is not treated as the reference.
//! * [`route_agreement`]: the same program on two devices agrees to about 1e-6,
//!   relative to `sum(|x|)`, for reductions.
//!
//! A hardware-ordered fold and `Dot` run in one ascending order, one of the
//! orders the hardware may take; a parity check holds them to the reduction
//! bound, not to bits.
//!
//! # What it refuses, by name
//!
//! Grid folds and fold grid-order metadata, atomics,
//! workgroup fences, exclusive extremum scans, matrix fragments, subgroup exchanges and ids,
//! non-scalar buffers/arrays, and
//! conversions to `bf16` (store into a `bf16` buffer instead) and bool. All stages are checked before execution.
//! [`unsupported`] lists them for a program, and [`run`] refuses the whole
//! program up front when the list is not empty.
//!
//! # Memory
//!
//! A [`Memory`] binds buffers (byte vectors with a typed view, little-endian),
//! logical extents and scalar parameters. The oracle reads **logical** extents
//! directly; the artifact's extent map is the dispatcher's concern. A `Plain`
//! store that does not fit its destination is an error of the run, not a
//! fault: the program broke its own statement.
//!
//! This crate depends on `radix-kir` alone. It has no edge to the MIR to KIR
//! lowering, so the reference cannot share the code it checks.

mod exec;
mod memory;

pub use exec::{
    Config, Execution, FaultKind, FaultReport, Mode, OracleError, REDUCTION_UNIT, ROUTE_AGREEMENT,
    reduction_within_bound, route_agreement, run, run_legalized, run_legalized_with, run_reference,
    run_with, unsupported,
};
pub use memory::{AccessError, Buffer, Memory, Value};

/// Source-order `f32` scatter-add reference oracle shared with AIR reverse-AD
/// tests.
///
/// Each update row `t` is added into destination row `ids[t]` in ascending `t`
/// order at `f32` precision, preserving every rounding bit so source-order
/// determinism is testable rather than merely approximate.
///
/// # Errors
///
/// Returns a diagnostic string when shapes overflow, `updates.len()` does not
/// equal `ids.len() * width`, or any id is negative or `>= destination_rows`.
pub fn evaluate_scatter_add_rows_f32(
    ids: &[i64],
    updates: &[f32],
    destination_rows: usize,
    width: usize,
) -> Result<Vec<f32>, String> {
    let update_len = ids
        .len()
        .checked_mul(width)
        .ok_or_else(|| "scatter_add update shape overflows usize".to_owned())?;
    if updates.len() != update_len {
        return Err(format!(
            "scatter_add updates has {} elements, expected {update_len} for [T={},{width}]",
            updates.len(),
            ids.len()
        ));
    }
    let destination_len = destination_rows
        .checked_mul(width)
        .ok_or_else(|| "scatter_add destination shape overflows usize".to_owned())?;
    let mut out = vec![0.0_f32; destination_len];
    for (t, &id) in ids.iter().enumerate() {
        let row = usize::try_from(id)
            .map_err(|_| format!("scatter_add id at index {t} is negative ({id})"))?;
        if row >= destination_rows {
            return Err(format!(
                "scatter_add id at index {t} ({id}) is out of range for {destination_rows} rows"
            ));
        }
        for d in 0..width {
            out[row * width + d] += updates[t * width + d];
        }
    }
    Ok(out)
}
