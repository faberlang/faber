use super::*;

pub(super) fn check_matmul_runtime_shapes(
    left: &[u64],
    right: &[u64],
    out: &[u64],
) -> Result<(), String> {
    let Some((right_batch, k_right, n)) = matmul_right_extents(right) else {
        return Err(format!(
            "matmul operands must have left rank 2..=4 and right rank 1..=left rank: left {left:?}, right {right:?}, output {out:?}"
        ));
    };
    if !(2..=4).contains(&left.len())
        || (right.len() == 1 && left.len() != 2)
        || (right.len() > 1 && !(2..=4).contains(&right.len()))
    {
        return Err(format!(
            "matmul operands must have rank 2..=4 (a rank-1 right only beside a rank-2 left): left {left:?}, right {right:?}, output {out:?}"
        ));
    }
    let left_batch = &left[..left.len() - 2];
    let m = left[left.len() - 2];
    let k_left = left[left.len() - 1];
    // Either batch prefix may be the shorter one; the result carries the longer.
    let result_batch = if left_batch.len() >= right_batch.len() {
        left_batch
    } else {
        right_batch
    };
    let (long_batch, short_batch) = if left_batch.len() >= right_batch.len() {
        (left_batch, right_batch)
    } else {
        (right_batch, left_batch)
    };
    if !matmul_batch_prefix_shares(long_batch, short_batch) {
        return Err(format!(
            "tensor matmul batch prefix mismatch: left {left:?}, right {right:?}, output {out:?}"
        ));
    }
    if k_left != k_right {
        return Err(format!(
            "tensor matmul inner dimension mismatch: left {left:?} has K = {k_left}, right {right:?} has K = {k_right}"
        ));
    }
    let want = if right.len() == 1 {
        matmul_result_shape(m, n, right.len())
    } else {
        let mut shape = result_batch.to_vec();
        shape.extend([m, n]);
        shape
    };
    if out != want {
        return Err(format!(
            "tensor matmul output shape mismatch: output {out:?} must be {want:?} for left {left:?} and right {right:?}"
        ));
    }
    Ok(())
}

/// Shape law for a fused attention call: queries `[kv_heads, q_per_kv, rows,
/// head_dim]`, keys and values the same `[kv_heads, capacity, head_dim]`, a
/// cursor of four words when the call has one, and an output holding `rows *
/// kv_heads * q_per_kv * head_dim` elements. The `Err` text names the operand
/// and both shapes; a mismatch is refused before any launch.
pub(super) fn check_attention_runtime_shapes<'a>(
    check: &super::kir_target::AttentionShapes,
    shape_of: impl Fn(u32) -> Option<&'a [u64]>,
) -> Result<(), String> {
    let get = |name: &str, binding: u32| {
        shape_of(binding).ok_or_else(|| format!("attention {name} has no shape"))
    };
    let q = get("queries", check.q)?;
    let k = get("keys", check.k)?;
    let v = get("values", check.v)?;
    let &[q_heads, q_group, rows, q_dim] = q else {
        return Err(format!(
            "attention queries must be [kv_heads, q_per_kv, rows, head_dim]: queries {q:?}"
        ));
    };
    if (q_heads, q_group, q_dim) != (check.kv_heads, check.q_per_kv, check.head_dim) {
        return Err(format!(
            "attention queries {q:?} do not match [{}, {}, rows, {}]",
            check.kv_heads, check.q_per_kv, check.head_dim
        ));
    }
    let &[k_heads, capacity, k_dim] = k else {
        return Err(format!(
            "attention keys must be [kv_heads, capacity, head_dim]: keys {k:?}"
        ));
    };
    if capacity == 0 || (k_heads, k_dim) != (check.kv_heads, check.head_dim) {
        return Err(format!(
            "attention keys {k:?} do not match [{}, capacity, {}]",
            check.kv_heads, check.head_dim
        ));
    }
    if v != k {
        return Err(format!(
            "attention values must have the shape of the keys: values {v:?}, keys {k:?}"
        ));
    }
    if let Some(binding) = check.cursor {
        let cursor = get("cursor", binding)?;
        if cursor.iter().product::<u64>() != 4 {
            return Err(format!(
                "attention cursor must hold four words: cursor {cursor:?}"
            ));
        }
    }
    let out = get("output", check.out)?;
    let want = rows
        .checked_mul(check.kv_heads)
        .and_then(|n| n.checked_mul(check.q_per_kv))
        .and_then(|n| n.checked_mul(check.head_dim));
    let have = out
        .iter()
        .try_fold(1_u64, |count, extent| count.checked_mul(*extent));
    if want.is_none() || want != have {
        return Err(format!(
            "attention output must hold {rows} * {} * {} * {} elements: output {out:?}",
            check.kv_heads, check.q_per_kv, check.head_dim
        ));
    }
    Ok(())
}

pub(super) fn check_runtime_row_softmax_shapes(
    input: &[u64],
    output: &[u64],
) -> Result<(), String> {
    if !(1..=4).contains(&input.len()) {
        return Err(format!(
            "runtime row softmax requires rank 1 to 4: input {input:?}, output {output:?}"
        ));
    }
    if input != output {
        return Err(format!(
            "runtime row softmax output shape must match its input: input {input:?}, output {output:?}"
        ));
    }
    if input.contains(&0) {
        return Err(format!(
            "runtime row softmax extents must be positive: input {input:?}"
        ));
    }
    let count = input
        .iter()
        .try_fold(1_u64, |count, extent| count.checked_mul(*extent));
    if input.iter().any(|extent| u32::try_from(*extent).is_err())
        || count.is_none_or(|count| u32::try_from(count).is_err())
    {
        return Err(format!(
            "runtime row softmax extents must fit the 32-bit device index domain: input {input:?}"
        ));
    }
    Ok(())
}

/// Shape law for a run-time gather: `table` is a rank-2 `[V, D]`, `ids` is a
/// rank-1 `[T]`, `out` is `[T, D]` — the ids vector counts the output rows
/// and the table width sets the row width. The `Err` text names both shapes,
/// because a size mismatch must surface as a recoverable error, never a
/// silent reshape.
pub(super) fn check_runtime_row_normalization_shapes(
    operation: &str,
    input: &[u64],
    output: &[u64],
    affine_inputs: &[&[u64]],
) -> Result<(), String> {
    if !(1..=2).contains(&input.len()) {
        return Err(format!(
            "runtime {operation} requires rank 1 or 2: input {input:?}, output {output:?}"
        ));
    }
    if input != output {
        return Err(format!(
            "runtime {operation} output shape must match its input: input {input:?}, output {output:?}"
        ));
    }
    if input.last() == Some(&0) {
        return Err(format!(
            "runtime {operation} reduction extent must be positive: input {input:?}"
        ));
    }
    let count = input
        .iter()
        .try_fold(1_u64, |count, extent| count.checked_mul(*extent));
    if input.iter().any(|extent| u32::try_from(*extent).is_err())
        || count.is_none_or(|count| u32::try_from(count).is_err())
    {
        return Err(format!(
            "runtime {operation} extents must fit the 32-bit device index domain: input {input:?}"
        ));
    }

    let width = input[input.len() - 1];
    for (index, affine) in affine_inputs.iter().enumerate() {
        let name = match index {
            0 => "gamma",
            1 => "beta",
            _ => "affine input",
        };
        if affine.len() != 1 || affine[0] != width {
            return Err(format!(
                "runtime {operation} {name} shape must be [{width}]: {affine:?}"
            ));
        }
    }
    Ok(())
}

pub(super) fn check_gather_runtime_shapes(
    table: &[u64],
    ids: &[u64],
    out: &[u64],
) -> Result<(), String> {
    let ([_, width], [count]) = (table, ids) else {
        return Err(format!(
            "gather operands must be a rank-2 table and a rank-1 ids vector: table {table:?}, ids {ids:?}, output {out:?}"
        ));
    };
    let want = vec![*count, *width];
    if out != want {
        return Err(format!(
            "tensor gather output shape mismatch: output {out:?} must be {want:?} for table {table:?} and ids {ids:?}"
        ));
    }
    Ok(())
}

/// The result shape of a fresh (return-form) run-time gather, from the table
/// `[V, D]` and ids `[T]` call-site shapes: `[T, D]`. Only the operand ranks
/// are read here; the row/width agreement is the launch-time check
/// `check_gather_runtime_shapes` makes on the same shapes.
pub(super) fn gather_fresh_output_shape(table: &[u64], ids: &[u64]) -> Result<Vec<u64>, String> {
    match (table, ids) {
        ([_, width], [count]) => Ok(vec![*count, *width]),
        _ => Err(format!(
            "gather operands must be a rank-2 table and a rank-1 ids vector: table {table:?}, ids {ids:?}"
        )),
    }
}

/// The result shape of a fresh (return-form) run-time matmul, from the two
/// operand call-site shapes. Only the operand ranks and batch-prefix sharing
/// are read here; the inner-dimension agreement is the launch-time check
/// `check_matmul_runtime_shapes` makes on the same shapes.
pub(super) fn matmul_fresh_output_shape(left: &[u64], right: &[u64]) -> Result<Vec<u64>, String> {
    let Some((right_batch, _, n)) = matmul_right_extents(right) else {
        return Err(format!(
            "matmul operands must have left rank 2..=4 and right rank 1..=left rank: left {left:?}, right {right:?}"
        ));
    };
    if !(2..=4).contains(&left.len())
        || (right.len() == 1 && left.len() != 2)
        || (right.len() > 1 && !(2..=4).contains(&right.len()))
    {
        return Err(format!(
            "matmul operands must have rank 2..=4 (a rank-1 right only beside a rank-2 left): left {left:?}, right {right:?}"
        ));
    }
    let left_batch = &left[..left.len() - 2];
    // Either batch prefix may be the shorter one; the result carries the longer.
    let (long_batch, short_batch) = if left_batch.len() >= right_batch.len() {
        (left_batch, right_batch)
    } else {
        (right_batch, left_batch)
    };
    if !matmul_batch_prefix_shares(long_batch, short_batch) {
        return Err(format!(
            "matmul batch prefix mismatch: left {left:?}, right {right:?}"
        ));
    }
    let m = left[left.len() - 2];
    if right.len() == 1 {
        Ok(matmul_result_shape(m, n, right.len()))
    } else {
        let mut shape = long_batch.to_vec();
        shape.extend([m, n]);
        Ok(shape)
    }
}

/// `(batch_axes, k, n)` of a matmul right operand: `[k]` is a vector with a
/// single column, while any rank-2-or-higher operand ends in `[k, n]`.
pub(super) fn matmul_right_extents(right: &[u64]) -> Option<(&[u64], u64, u64)> {
    match right.len() {
        1 => Some((&[], right[0], 1)),
        rank if rank >= 2 => Some((&right[..rank - 2], right[rank - 2], right[rank - 1])),
        _ => None,
    }
}

/// The shorter batch prefix shares an initial portion of the longer one. A
/// shorter extent may cover several consecutive longer batches, but must divide
/// its corresponding longer extent exactly (no broadcast or reshape).
fn matmul_batch_prefix_shares(long_batch: &[u64], short_batch: &[u64]) -> bool {
    short_batch.len() <= long_batch.len()
        && short_batch
            .iter()
            .zip(long_batch)
            .all(|(short, long)| *short != 0 && long % short == 0)
}

/// `[m, n]` for a matrix right operand, `[m]` for a vector one.
fn matmul_result_shape(m: u64, n: u64, right_rank: usize) -> Vec<u64> {
    if right_rank == 1 { vec![m] } else { vec![m, n] }
}

pub(super) fn runtime_row_preserving_recipe(plan: &CollectionKernelPlan) -> bool {
    match plan {
        CollectionKernelPlan::RowSoftmax(plan) => {
            matches!(
                plan.dims,
                radix_kir_lower::kernel_plan::RowOpDims::Runtime { .. }
            )
        }
        CollectionKernelPlan::RmsNormalization(plan) => {
            matches!(
                plan.dims,
                radix_kir_lower::kernel_plan::RowOpDims::Runtime { .. }
            )
        }
        CollectionKernelPlan::LayerNormalization(plan) => {
            matches!(
                plan.dims,
                radix_kir_lower::kernel_plan::RowOpDims::Runtime { .. }
            )
        }
        _ => false,
    }
}

/// The entry symbol a call launches. A run-time matmul launches the class
/// entry [`matmul_launch_plan`] selects from the call-site shapes (the
/// device image emits one entry per class); every other kernel launches its
/// own entry.
pub(super) fn launch_entry_for_call<'a>(
    unit: &'a KernelUnit,
    shapes: &[Vec<u64>],
) -> Result<Cow<'a, str>, String> {
    if let CollectionKernelPlan::TiledMatMul(plan) = &unit.plan
        && matches!(plan.dims, MatMulDims::Runtime { .. })
    {
        let launched = matmul_launch_plan(plan, shapes)
            .map_err(|error| format!("{}: {:?}", error.code, error.args))?;
        if let MatMulDims::Runtime { class } = launched.dims {
            return Ok(Cow::Owned(matmul_class_entry(&unit.entry, class)));
        }
    }
    Ok(Cow::Borrowed(&unit.entry))
}

/// Fold tree-reduction partials in workgroup order using device-width `f32` arithmetic.
///
/// Returns `None` for no partials or any non-float value. Sum and Mean both add: the producer
/// must already have normalized Mean partials by the total input length. This is a tree-plan
/// result, not a reconstruction of the reference runner's element-by-element summation order.
pub(super) fn combine_partials(
    values: &[Value],
    plan: &radix_kir_lower::kernel_plan::ReductionPlan,
) -> Option<f32> {
    use radix_kir_lower::kernel_plan::ReduceOp;
    let mut acc: Option<f32> = None;
    for value in values {
        let Value::Float(value) = value else {
            return None;
        };
        // cast: partials use the f32 device format; narrowing the runner's f64 carrier
        // intentionally restores that precision before host combination.
        let value = *value as f32;
        acc = Some(match acc {
            None => value,
            Some(acc) => match plan.op {
                ReduceOp::Sum | ReduceOp::Mean => acc + value,
                ReduceOp::Max => acc.max(value),
                ReduceOp::Min => acc.min(value),
            },
        });
    }
    // Mean normalization belongs to partial production, so combining here must not divide
    // again by the number of workgroups or by the tensor length.
    acc
}

/// Select the span for one launch stage, refusing a planner result that is shorter than the
/// launch sequence.
pub(super) fn stage_span<'a>(
    entry: &str,
    spans: &'a [LaunchSpan],
    stage: usize,
) -> Result<&'a LaunchSpan, String> {
    spans.get(stage).ok_or_else(|| {
        format!(
            "spanned launch of '{entry}' has no span for stage {stage} of {}",
            spans.len()
        )
    })
}

/// Wrap a host device error as a runner error, keeping the device code as
/// both the issue identifier and a `code` argument so diagnostics identify
/// the failure by code rather than prose.
pub(super) fn device_error(span: Span, error: &HostError) -> RunnerError {
    let mut out =
        RunnerError::internal_with_issue(span, error.diagnostic_message(), "device_error");
    out.issue.clone_from(&error.code);
    out.args.push(("code".to_owned(), error.code.clone()));
    out.args.extend(
        error
            .args
            .iter()
            .map(|(name, value)| (name.to_string(), value.clone())),
    );
    out
}

/// Wrap a host device error and attach the source-level call ordinal of the first launch the
/// runtime attributes it to, when this dispatcher recorded that launch. A runtime fault raised
/// outside the fault arena (the CPU engine reports through `sync`/`read` errors) still names its
/// call; a launch without a recorded ordinal gains no `call` fact.
pub(super) fn session_error(
    span: Span,
    error: &HostError,
    call_by_launch: &std::collections::BTreeMap<LaunchId, u64>,
) -> RunnerError {
    let mut out = device_error(span, error);
    if let Some(call) = error
        .launch_ids
        .iter()
        .find_map(|launch| call_by_launch.get(launch))
        && !out.args.iter().any(|(name, _)| *name == "call")
    {
        out.args.push(("call".to_owned(), call.to_string()));
    }
    out
}

/// A fail-closed runner error for a fact a launch needed and did not have:
/// `code` identifies the diagnostic, `message` names the kernel and the
/// missing fact.
pub(super) fn missing_fact(span: Span, code: &str, message: impl Into<String>) -> RunnerError {
    device_error(
        span,
        &HostError {
            code: code.to_owned(),
            message: message.into(),
            retryable: false,
            launch_ids: Vec::new(),
            args: Vec::new(),
        },
    )
}

pub(super) fn device_refusal(
    span: Span,
    class: DeviceRefusalClass,
    message: impl Into<String>,
) -> RunnerError {
    let error = match class {
        DeviceRefusalClass::Impossible => HostError::device_impossible(message),
        DeviceRefusalClass::NotYet => HostError::device_not_yet(message),
        DeviceRefusalClass::Internal => HostError::device_internal(message),
    };
    device_error(span, &error)
}

/// A feature this crate will never support (language rule, target or ABI limit,
/// or operator ruling), as a device-unsupported error naming the missing fact.
pub(super) fn impossible(span: Span, message: impl Into<String>) -> RunnerError {
    device_refusal(span, DeviceRefusalClass::Impossible, message)
}

/// A valid feature this crate has not implemented yet, as a device-unsupported
/// error naming the missing fact.
pub(super) fn not_yet(span: Span, message: impl Into<String>) -> RunnerError {
    device_refusal(span, DeviceRefusalClass::NotYet, message)
}

/// Preserve the named first-stage lane-limit refusal as a device error; other geometry failures
/// retain the caller's existing generic device/argument classification.
pub(super) fn geometry_refusal(
    span: Span,
    error: &GeometryError,
    fallback_code: &str,
) -> RunnerError {
    if error.code != GEOMETRY_SCAN_LANE_COUNT_LIMIT {
        return missing_fact(
            span,
            fallback_code,
            format!("{}: {:?}", error.code, error.args),
        );
    }

    let fact = |name| {
        error
            .args
            .iter()
            .find_map(|(key, value)| (*key == name).then_some(value.as_str()))
            .unwrap_or("unknown")
    };
    let elements = fact("elements");
    let buckets = fact("buckets");
    let lanes = fact("lanes");
    let limit = fact("limit");
    let host_error = HostError {
        code: E_DEVICE_UNSUPPORTED.to_owned(),
        message: format!(
            "grouped scan first stage requires {lanes} lanes for {elements} elements and {buckets} buckets; addressable lane limit is {limit}"
        ),
        retryable: false,
        launch_ids: Vec::new(),
        args: vec![
            (
                "shape_issue",
                "grouped_scan_first_stage_lane_limit".to_owned(),
            ),
            ("elements", elements.to_owned()),
            ("buckets", buckets.to_owned()),
            ("lanes", lanes.to_owned()),
            ("limit", limit.to_owned()),
        ],
    };
    device_error(span, &host_error)
}
