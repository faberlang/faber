//! Tensor layer operations: matmul, axis sums, layer and RMS norm, rotary
//! embedding, gather, scatter-add, and transpose.

use super::{
    DenseKind, ERR_MATMUL_ARGUMENT_RANK, ERR_MATMUL_INNER_DIMENSION, ERR_MATMUL_RECEIVER_RANK,
    IndexExpr, MirConstant, MirOperand, MirType, NumericWidth, Rc, RefCell, Runner, RunnerError,
    Span, Type, TypeId, Value, dense_kind_of_type, dimension_to_usize, extract_f64s, extract_i64s,
    extract_u64s, matmul_f64, matmul_i64, matmul_u64, matmul_values, numeric_add, numeric_as_f64,
    numeric_max, numeric_min, numeric_mul, require_rank1_extent, shape_product, sum_axis_cell,
    tensor_kind, tensor_value_kind, tensor_value_typed,
};

/// Copy indexed slices in logical row-major order. The caller validates IDs against
/// the selected extent; checked shape arithmetic keeps malformed inputs fail-closed.
fn gather_axis_values(
    values: &[Value],
    shape: &[usize],
    axis: usize,
    indices: &[usize],
) -> Option<Vec<Value>> {
    let extent = *shape.get(axis)?;
    let outer = shape[..axis]
        .iter()
        .try_fold(1usize, |a, &b| a.checked_mul(b))?;
    let inner = shape[axis + 1..]
        .iter()
        .try_fold(1usize, |a, &b| a.checked_mul(b))?;
    if outer.checked_mul(extent)?.checked_mul(inner)? != values.len()
        || indices.iter().any(|&index| index >= extent)
    {
        return None;
    }
    let count = outer.checked_mul(indices.len())?.checked_mul(inner)?;
    let mut output = Vec::with_capacity(count);
    if count == 0 {
        return Some(output);
    }
    for prefix in 0..outer {
        for &index in indices {
            let start = (prefix * extent + index) * inner;
            output.extend_from_slice(&values[start..start + inner]);
        }
    }
    Some(output)
}

#[derive(Clone, Copy)]
enum ScatterPolicy {
    Overwrite,
    Sum,
    Product,
    Max,
    Min,
}

/// Apply indexed slices in row-major logical order, including repeated IDs.
fn scatter_axis_values(
    output: &mut [Value],
    shape: &[usize],
    axis: usize,
    indices: &[usize],
    updates: &[Value],
    policy: ScatterPolicy,
    width: NumericWidth,
    span: Span,
) -> Result<(), RunnerError> {
    let invalid = || RunnerError::internal(span, "tensor scatter-add invalid shape");
    let extent = *shape.get(axis).ok_or_else(invalid)?;
    let outer = shape[..axis]
        .iter()
        .try_fold(1usize, |a, &b| a.checked_mul(b))
        .ok_or_else(invalid)?;
    let inner = shape[axis + 1..]
        .iter()
        .try_fold(1usize, |a, &b| a.checked_mul(b))
        .ok_or_else(invalid)?;
    let output_len = outer
        .checked_mul(extent)
        .and_then(|n| n.checked_mul(inner))
        .ok_or_else(invalid)?;
    let updates_len = outer
        .checked_mul(indices.len())
        .and_then(|n| n.checked_mul(inner))
        .ok_or_else(invalid)?;
    if output.len() != output_len
        || updates.len() != updates_len
        || indices.iter().any(|&id| id >= extent)
    {
        return Err(invalid());
    }
    if updates_len == 0 {
        return Ok(());
    }
    for prefix in 0..outer {
        for (lane, &index) in indices.iter().enumerate() {
            let source = (prefix * indices.len() + lane) * inner;
            let target = (prefix * extent + index) * inner;
            for column in 0..inner {
                let current = &output[target + column];
                let update = &updates[source + column];
                output[target + column] = match policy {
                    ScatterPolicy::Overwrite => update.clone(),
                    ScatterPolicy::Sum => numeric_add(current, update, width, span)?,
                    ScatterPolicy::Product => numeric_mul(current, update, width, span)?,
                    ScatterPolicy::Max => numeric_max(current, update, width, span)?,
                    ScatterPolicy::Min => numeric_min(current, update, width, span)?,
                };
            }
        }
    }
    Ok(())
}

impl<H: crate::Host + ?Sized> Runner<'_, H> {
    /// Multiply rank-two to rank-four receivers by rank-two-or-higher arguments whose batch axes
    /// are a prefix of the receiver's, or vice versa: the shorter batch prefix is shared and the
    /// longer operand's remaining batch axes carry the result. Rank-two receivers also accept a
    /// vector. Check contracted extents and logical lengths, read views logically, then apply
    /// result element stores to completed cells. F32 rounding follows dot accumulation rather
    /// than each multiply/add.
    pub(super) fn tensor_matmul(
        &mut self,
        args: &[MirOperand],
        span: Span,
        return_ty: MirType,
    ) -> Result<Value, RunnerError> {
        let [left, right] = args else {
            return Err(RunnerError::internal(span, "tensor matmul arity"));
        };
        // Defer element policy until each dot product has finished.
        let element = self.tensor_element_type(return_ty);
        let left = self.tensor_arg(left, span)?;
        let right = self.tensor_arg(right, span)?;
        let l_shape = left.borrow().shape.clone();
        let r_shape = right.borrow().shape.clone();
        let left_len = left.borrow().logical_len();
        let right_len = right.borrow().logical_len();
        let left_values = self.tensor_logical_values(&left, span)?;
        let right_values = self.tensor_logical_values(&right, span)?;
        if !(2..=4).contains(&l_shape.len()) {
            return Err(RunnerError::internal(span, ERR_MATMUL_RECEIVER_RANK));
        }
        let rhs_rank1 = r_shape.len() == 1 && l_shape.len() == 2;
        // Both operands rank two..=four: either batch prefix may be the shorter one.
        if !rhs_rank1 && !(2..=4).contains(&r_shape.len()) {
            return Err(RunnerError::internal(span, ERR_MATMUL_ARGUMENT_RANK));
        }
        let l_batch = &l_shape[..l_shape.len() - 2];
        let r_batch = if rhs_rank1 {
            &[][..]
        } else {
            &r_shape[..r_shape.len() - 2]
        };
        let shared = l_batch.len().min(r_batch.len());
        if l_batch[..shared] != r_batch[..shared] {
            return Err(RunnerError::internal(span, ERR_MATMUL_INNER_DIMENSION));
        }
        // The result carries the longer batch prefix; the shorter operand repeats over the
        // longer one's trailing batch axes. One prefix must contain the other entirely: a
        // size-one batch axis never broadcasts against a wider one.
        let (result_batch, l_repeat, r_repeat) = if l_batch.len() >= r_batch.len() {
            (l_batch, 1, shape_product(&l_batch[r_batch.len()..], span)?)
        } else {
            (r_batch, shape_product(&r_batch[l_batch.len()..], span)?, 1)
        };
        let k_left = l_shape[l_shape.len() - 1];
        let k_right = if rhs_rank1 {
            r_shape[0]
        } else {
            r_shape[r_shape.len() - 2]
        };
        if k_left != k_right {
            return Err(RunnerError::internal(span, ERR_MATMUL_INNER_DIMENSION));
        }
        let m = l_shape[l_shape.len() - 2];
        let n = if rhs_rank1 {
            1
        } else {
            r_shape[r_shape.len() - 1]
        };
        let mut output_shape = result_batch.to_vec();
        if rhs_rank1 {
            output_shape.push(m);
        } else {
            output_shape.extend([m, n]);
        }
        if left_len != Some(left_values.len()) || right_len != Some(right_values.len()) {
            return Err(RunnerError::internal(
                span,
                "matmul tensor layout is invalid",
            ));
        }
        let batch_count = shape_product(result_batch, span)?;
        let lhs_batch_count = shape_product(l_batch, span)?;
        let rhs_batch_count = shape_product(r_batch, span)?;
        let m_usize = dimension_to_usize(m, span)?;
        let k_usize = dimension_to_usize(k_left, span)?;
        let n_usize = dimension_to_usize(n, span)?;
        let left_matrix_len = m_usize
            .checked_mul(k_usize)
            .ok_or_else(|| RunnerError::internal(span, "matmul shape overflow"))?;
        let right_matrix_len = k_usize
            .checked_mul(n_usize)
            .ok_or_else(|| RunnerError::internal(span, "matmul shape overflow"))?;
        let mut cells = Vec::with_capacity(
            batch_count
                .checked_mul(m_usize)
                .and_then(|count| count.checked_mul(n_usize))
                .ok_or_else(|| RunnerError::internal(span, "matmul shape overflow"))?,
        );
        for batch in 0..batch_count {
            let lhs_batch = if l_batch.is_empty() {
                0
            } else {
                batch
                    .checked_div(l_repeat)
                    .ok_or_else(|| RunnerError::internal(span, "matmul batch shape is empty"))?
            };
            let rhs_batch = if r_batch.is_empty() {
                0
            } else {
                batch
                    .checked_div(r_repeat)
                    .ok_or_else(|| RunnerError::internal(span, "matmul batch shape is empty"))?
            };
            if lhs_batch >= lhs_batch_count || rhs_batch >= rhs_batch_count {
                return Err(RunnerError::internal(span, ERR_MATMUL_INNER_DIMENSION));
            }
            let left_start = lhs_batch
                .checked_mul(left_matrix_len)
                .ok_or_else(|| RunnerError::internal(span, "matmul offset overflow"))?;
            let right_start = rhs_batch
                .checked_mul(right_matrix_len)
                .ok_or_else(|| RunnerError::internal(span, "matmul offset overflow"))?;
            let left_matrix = &left_values[left_start..left_start + left_matrix_len];
            let right_matrix = &right_values[right_start..right_start + right_matrix_len];
            if let (Some(left_f), Some(right_f)) =
                (extract_f64s(left_matrix), extract_f64s(right_matrix))
            {
                cells.extend(
                    matmul_f64(&left_f, &right_f, m, k_left, n)
                        .into_iter()
                        .map(Value::Float),
                );
            } else if let (Some(left_i), Some(right_i)) =
                (extract_i64s(left_matrix), extract_i64s(right_matrix))
            {
                cells.extend(
                    matmul_i64(&left_i, &right_i, m, k_left, n, span)?
                        .into_iter()
                        .map(Value::Int),
                );
            } else if let (Some(left_u), Some(right_u)) =
                (extract_u64s(left_matrix), extract_u64s(right_matrix))
            {
                cells.extend(
                    matmul_u64(&left_u, &right_u, m, k_left, n, span)?
                        .into_iter()
                        .map(Value::UInt),
                );
            } else {
                cells.extend(matmul_values(
                    left_matrix,
                    right_matrix,
                    m,
                    k_left,
                    n,
                    NumericWidth::I64,
                    span,
                )?);
            }
        }
        let mut cells = self.store_computed_cells(element, cells, span)?;
        // Dense F32 results round once after f64 dot accumulation.
        if element.and_then(|element| dense_kind_of_type(self.types, element))
            == Some(DenseKind::F32)
        {
            for cell in &mut cells {
                if let Value::Float(value) = cell {
                    *value = f64::from(*value as f32);
                }
            }
        }
        tensor_value_typed(self.types, cells, element, output_shape, span)
    }

    /// Reduce rank-one/two `[input, axis]`, removing that axis; rank one returns a scalar. Integer
    /// partials use the shared exact range before element stores. Invalid rank/axis fails.
    pub(super) fn tensor_sum_axis(
        &mut self,
        args: &[MirOperand],
        span: Span,
        return_ty: MirType,
    ) -> Result<Value, RunnerError> {
        if args.len() != 2 {
            return Err(RunnerError::internal(span, "tensor sum_axis arity"));
        }
        // Choose the finished integer carrier before applying the element store policy.
        let element = self
            .tensor_element_type(return_ty)
            .unwrap_or_else(|| return_ty.semantic_id());
        let element_width = self
            .prepared
            .width_facts
            .effective(self.types, element)
            .unwrap_or(NumericWidth::I64);
        let axis = match &args[1] {
            MirOperand::Constant(MirConstant::Int(i)) => *i,
            other => {
                let v = self.eval_operand(other, span)?;
                match v {
                    Value::Int(i) => i,
                    _ => {
                        return Err(RunnerError::internal(
                            span,
                            "tensor sum_axis axis must be int",
                        ));
                    }
                }
            }
        };
        let input = self.tensor_arg(&args[0], span)?;
        let shape = input.borrow().shape.clone();
        let values = self.tensor_logical_values(&input, span)?;
        if shape.is_empty() || shape.len() > 2 {
            return Err(RunnerError::internal(
                span,
                "tensor sum_axis requires rank 1 or 2",
            ));
        }
        let rank = shape.len();
        if axis < 0 || axis as usize >= rank {
            return Err(RunnerError::internal(
                span,
                "tensor sum_axis axis out of range",
            ));
        }
        if rank == 1 {
            let cell: Vec<&Value> = values.iter().collect();
            let sum = sum_axis_cell(&cell, element_width, span)?;
            return self.store_tensor_element(element, sum, span);
        }
        let rows = shape[0] as usize;
        let cols = shape[1] as usize;
        if axis == 0 {
            let mut result = Vec::with_capacity(cols);
            for ci in 0..cols {
                let cell: Vec<&Value> = (0..rows).map(|ri| &values[ri * cols + ci]).collect();
                result.push(sum_axis_cell(&cell, element_width, span)?);
            }
            let result = self.store_tensor_elements(element, result, span)?;
            tensor_value_typed(self.types, result, Some(element), vec![cols as i64], span)
        } else {
            let mut result = Vec::with_capacity(rows);
            for ri in 0..rows {
                let cell: Vec<&Value> = values[ri * cols..(ri + 1) * cols].iter().collect();
                result.push(sum_axis_cell(&cell, element_width, span)?);
            }
            let result = self.store_tensor_elements(element, result, span)?;
            tensor_value_typed(self.types, result, Some(element), vec![rows as i64], span)
        }
    }

    /// Store each cell under element policy, stopping at first failure.
    pub(super) fn store_tensor_elements(
        &mut self,
        element: TypeId,
        values: Vec<Value>,
        span: Span,
    ) -> Result<Vec<Value>, RunnerError> {
        values
            .into_iter()
            .map(|value| self.store_tensor_element(element, value, span))
            .collect()
    }

    /// Store the finished buffer before wrapping; `None` preserves cells without typed stores.
    pub(super) fn store_computed_cells(
        &mut self,
        element: Option<TypeId>,
        data: Vec<Value>,
        span: Span,
    ) -> Result<Vec<Value>, RunnerError> {
        match element {
            Some(element) => self.store_tensor_elements(element, data, span),
            None => Ok(data),
        }
    }

    /// Normalize `[input, axis, epsilon, gamma?, beta?]` over nonempty rank-one/two last axes.
    /// Affine peers must match the axis. Compute centered variance in f64, then apply gamma/beta.
    pub(super) fn tensor_layernorm(
        &mut self,
        args: &[MirOperand],
        span: Span,
        return_ty: MirType,
    ) -> Result<Value, RunnerError> {
        let n = args.len();
        if !(3..=5).contains(&n) {
            return Err(RunnerError::internal(span, "tensor layernorm arity"));
        }

        let width = self
            .prepared
            .width_facts
            .effective(self.types, return_ty.semantic_id())
            .unwrap_or(NumericWidth::I64);

        // Axis and epsilon can be typed temporaries, not just literal operands.
        let axis = match self.eval_operand(&args[1], span)? {
            Value::Int(i) => i,
            other => {
                return Err(RunnerError::internal(
                    span,
                    format!("tensor layernorm axis must be int, got {other:?}"),
                ));
            }
        };
        let epsilon = match self.eval_operand(&args[2], span)? {
            Value::Float(f) => f,
            other => {
                return Err(RunnerError::internal(
                    span,
                    format!("tensor layernorm epsilon must be float, got {other:?}"),
                ));
            }
        };

        let input = self.tensor_arg(&args[0], span)?;
        let shape = input.borrow().shape.clone();
        let input_values = self.tensor_logical_values(&input, span)?;

        if shape.is_empty() || shape.len() > 2 {
            return Err(RunnerError::internal(
                span,
                "tensor layernorm requires rank 1 or 2",
            ));
        }

        let rank = shape.len();
        if axis < 0 || axis as usize >= rank {
            return Err(RunnerError::internal(
                span,
                "tensor layernorm axis out of range",
            ));
        }

        // Only last-axis normalization is implemented.
        if axis as usize != rank - 1 {
            return Err(RunnerError::internal(
                span,
                "tensor layernorm axis must be the last axis (v1)",
            ));
        }

        let total_len = input_values.len();
        if total_len == 0 {
            return Err(RunnerError::internal(
                span,
                "tensor layernorm requires non-empty tensor",
            ));
        }

        let norm_dim = shape[rank - 1] as usize;
        let batch = total_len / norm_dim;

        let (gamma, beta) = match n {
            4 => {
                let gamma = self.tensor_arg(&args[3], span)?;
                require_rank1_extent(
                    &gamma.borrow(),
                    norm_dim,
                    span,
                    "tensor layernorm gamma shape mismatch",
                )?;
                (Some(gamma), None)
            }
            5 => {
                let gamma = self.tensor_arg(&args[3], span)?;
                require_rank1_extent(
                    &gamma.borrow(),
                    norm_dim,
                    span,
                    "tensor layernorm gamma shape mismatch",
                )?;
                let beta = self.tensor_arg(&args[4], span)?;
                require_rank1_extent(
                    &beta.borrow(),
                    norm_dim,
                    span,
                    "tensor layernorm beta shape mismatch",
                )?;
                (Some(gamma), Some(beta))
            }
            _ => (None, None),
        };

        let mut means = vec![0.0f64; batch];
        for (row, mean_slot) in means.iter_mut().enumerate() {
            let mut sum = 0.0f64;
            let base = row * norm_dim;
            for c in 0..norm_dim {
                sum += numeric_as_f64(&input_values[base + c], span)?;
            }
            *mean_slot = sum / norm_dim as f64;
        }

        let mut x_centered = Vec::with_capacity(total_len);
        for (row, mean) in means.iter().enumerate() {
            let base = row * norm_dim;
            for c in 0..norm_dim {
                let val = numeric_as_f64(&input_values[base + c], span)?;
                let centered = val - mean;
                x_centered.push(Value::Float(centered));
            }
        }

        let mut inv_stds = vec![0.0f64; batch];
        for (row, inv_std_slot) in inv_stds.iter_mut().enumerate() {
            let mut sum_sq = 0.0f64;
            let base = row * norm_dim;
            for c in 0..norm_dim {
                let centered = x_centered[base + c].clone();
                let val = numeric_as_f64(&centered, span)?;
                sum_sq += val * val;
            }
            let var = sum_sq / norm_dim as f64;
            *inv_std_slot = 1.0 / (var + epsilon).sqrt();
        }

        let mut normalized = Vec::with_capacity(total_len);
        for (row, istd) in inv_stds.iter().enumerate() {
            let base = row * norm_dim;
            for c in 0..norm_dim {
                let centered = &x_centered[base + c];
                let val = numeric_as_f64(centered, span)?;
                normalized.push(Value::Float(val * istd));
            }
        }

        let output: Vec<Value> = match (gamma, beta) {
            (Some(g), Some(b)) => {
                let gamma_values = self.tensor_logical_values(&g, span)?;
                let beta_values = self.tensor_logical_values(&b, span)?;
                let mut out = Vec::with_capacity(total_len);
                for row in 0..batch {
                    let base = row * norm_dim;
                    for c in 0..norm_dim {
                        let norm = &normalized[base + c];
                        let g_val = &gamma_values[c];
                        let b_val = &beta_values[c];
                        let prod = numeric_mul(norm, g_val, width, span)?;
                        let sum = numeric_add(&prod, b_val, width, span)?;
                        out.push(sum);
                    }
                }
                out
            }
            (Some(g), None) => {
                let gamma_values = self.tensor_logical_values(&g, span)?;
                let mut out = Vec::with_capacity(total_len);
                for row in 0..batch {
                    let base = row * norm_dim;
                    for c in 0..norm_dim {
                        let norm = &normalized[base + c];
                        let g_val = &gamma_values[c];
                        out.push(numeric_mul(norm, g_val, width, span)?);
                    }
                }
                out
            }
            _ => normalized,
        };

        tensor_value_kind(output, tensor_kind(&input), shape, span)
    }

    /// Normalize `[input, axis, epsilon, gamma]` over the last axis of nonempty rank-one/two input.
    /// Gamma must match that axis. Squares sum in f64, but mean and inverse-root scale use f32;
    /// unlike layer normalization, the input mean is not subtracted.
    pub(super) fn tensor_rms_norm(
        &mut self,
        args: &[MirOperand],
        span: Span,
    ) -> Result<Value, RunnerError> {
        let [input, axis_arg, eps_arg, gamma_arg] = args else {
            return Err(RunnerError::internal(span, "tensor rms_norm arity"));
        };

        let axis = match self.eval_operand(axis_arg, span)? {
            Value::Int(i) => i,
            other => {
                return Err(RunnerError::internal(
                    span,
                    format!("tensor rms_norm axis must be int, got {other:?}"),
                ));
            }
        };
        let epsilon = match self.eval_operand(eps_arg, span)? {
            Value::Float(f) => f,
            other => {
                return Err(RunnerError::internal(
                    span,
                    format!("tensor rms_norm epsilon must be float, got {other:?}"),
                ));
            }
        };

        let input = self.tensor_arg(input, span)?;
        let shape = input.borrow().shape.clone();
        let input_values = self.tensor_logical_values(&input, span)?;

        if shape.is_empty() || shape.len() > 2 {
            return Err(RunnerError::internal(
                span,
                "tensor rms_norm requires rank 1 or 2",
            ));
        }
        let rank = shape.len();
        if axis < 0 || usize::try_from(axis).map_or(true, |a| a >= rank) {
            return Err(RunnerError::internal(
                span,
                "tensor rms_norm axis out of range",
            ));
        }
        if usize::try_from(axis).map_or(true, |a| a != rank - 1) {
            return Err(RunnerError::internal(
                span,
                "tensor rms_norm axis must be the last axis (v1)",
            ));
        }

        let total_len = input_values.len();
        if total_len == 0 {
            return Err(RunnerError::internal(
                span,
                "tensor rms_norm requires non-empty tensor",
            ));
        }
        let norm_dim = shape[rank - 1] as usize;
        let batch = total_len / norm_dim;

        let gamma = self.tensor_arg(gamma_arg, span)?;
        require_rank1_extent(
            &gamma.borrow(),
            norm_dim,
            span,
            "tensor rms_norm gamma shape mismatch",
        )?;
        let gamma_values = self.tensor_logical_values(&gamma, span)?;

        // The f32 mean and inverse-root roundings are observable between the f64 stages.
        let mut output = Vec::with_capacity(total_len);
        for row in 0..batch {
            let base = row * norm_dim;
            let mut sum_sq = 0.0f64;
            for c in 0..norm_dim {
                let val = numeric_as_f64(&input_values[base + c], span)?;
                sum_sq += val * val;
            }
            let mean = (sum_sq / norm_dim as f64) as f32;
            let eps_f32 = epsilon as f32;
            let scale = f64::from(1.0f32 / (mean + eps_f32).sqrt());
            for c in 0..norm_dim {
                let x = numeric_as_f64(&input_values[base + c], span)?;
                let g = numeric_as_f64(&gamma_values[c], span)?;
                output.push(Value::Float(x * scale * g));
            }
        }
        tensor_value_kind(output, tensor_kind(&input), shape, span)
    }

    /// Rotate `[input, position, dim, table]` using table cosine/sine entries; position is
    /// validated but unused. Dim must be positive, even, and within the last axis. A rank-one/two
    /// input requires table shape `[batch, dim/2, 3]`; `rotate_half` pairs halves instead of adjacent
    /// cells.
    pub(super) fn tensor_rope(
        &mut self,
        args: &[MirOperand],
        span: Span,
        rotate_half: bool,
    ) -> Result<Value, RunnerError> {
        let [input, pos_arg, dim_arg, table_arg] = args else {
            return Err(RunnerError::internal(span, "tensor rope arity"));
        };
        let _pos = match self.eval_operand(pos_arg, span)? {
            Value::Int(i) => i,
            other => {
                return Err(RunnerError::internal(
                    span,
                    format!("tensor rope pos must be int, got {other:?}"),
                ));
            }
        };
        let dim = match self.eval_operand(dim_arg, span)? {
            Value::Int(i) => i,
            other => {
                return Err(RunnerError::internal(
                    span,
                    format!("tensor rope dim must be int, got {other:?}"),
                ));
            }
        };

        let input = self.tensor_arg(input, span)?;
        let shape = input.borrow().shape.clone();
        let input_values = self.tensor_logical_values(&input, span)?;
        if shape.is_empty() || shape.len() > 2 {
            return Err(RunnerError::internal(
                span,
                "tensor rope requires rank 1 or 2",
            ));
        }
        let last_extent = shape[shape.len() - 1] as usize;
        if dim <= 0 || dim % 2 != 0 || usize::try_from(dim).map_or(true, |d| d > last_extent) {
            return Err(RunnerError::internal(
                span,
                format!(
                    "tensor rope dim {dim} must be even and within the last-axis extent {last_extent}"
                ),
            ));
        }
        let batch = input_values.len() / last_extent;
        if batch == 0 {
            return Err(RunnerError::internal(
                span,
                "tensor rope requires non-empty tensor",
            ));
        }

        let table = self.tensor_arg(table_arg, span)?;
        let table_shape = table.borrow().shape.clone();
        let table_values = self.tensor_logical_values(&table, span)?;
        let expected_table_shape = vec![batch as i64, (dim / 2), 3];
        if table_shape != expected_table_shape {
            return Err(RunnerError::internal(
                span,
                format!("tensor rope table shape {table_shape:?} must be {expected_table_shape:?}"),
            ));
        }

        // Each table entry stores angle, cosine, and sine; only cosine/sine are read.
        let half = (dim / 2) as usize;
        let mut output = Vec::with_capacity(input_values.len());
        for row in 0..batch {
            let base = row * last_extent;
            let mut row_data: Vec<Value> = input_values[base..base + last_extent].to_vec();
            for k in 0..half {
                let table_base = (row * half + k) * 3;
                let cos = numeric_as_f64(&table_values[table_base + 1], span)?;
                let sin = numeric_as_f64(&table_values[table_base + 2], span)?;
                let (i0, i1) = if rotate_half {
                    (k, k + half)
                } else {
                    (2 * k, 2 * k + 1)
                };
                let x0 = numeric_as_f64(&row_data[i0], span)?;
                let x1 = numeric_as_f64(&row_data[i1], span)?;
                row_data[i0] = Value::Float(x0 * cos - x1 * sin);
                row_data[i1] = Value::Float(x0 * sin + x1 * cos);
            }
            output.extend(row_data);
        }
        tensor_value_kind(output, tensor_kind(&input), shape, span)
    }

    fn indexed_inputs(
        &mut self,
        tensor_arg: &MirOperand,
        ids_arg: &MirOperand,
        axis_arg: &MirOperand,
        span: Span,
    ) -> Result<(Vec<usize>, usize, Vec<usize>), RunnerError> {
        let tensor = self.tensor_arg(tensor_arg, span)?;
        let shape: Vec<usize> = tensor
            .borrow()
            .shape
            .iter()
            .map(|&d| usize::try_from(d))
            .collect::<Result<_, _>>()
            .map_err(|_| RunnerError::internal(span, "tensor gather invalid table shape"))?;
        let axis = match axis_arg {
            MirOperand::Constant(MirConstant::Int(axis)) => usize::try_from(*axis).ok(),
            _ => None,
        }
        .filter(|&axis| axis < shape.len())
        .ok_or_else(|| RunnerError::internal(span, "tensor indexed axis out of range"))?;
        let ids = self.tensor_arg(ids_arg, span)?;
        if ids.borrow().shape.len() != 1 {
            return Err(RunnerError::internal(
                span,
                "tensor gather ids must be a rank-1 tensor",
            ));
        }
        let mut indices = Vec::new();
        for value in self.tensor_logical_values(&ids, span)? {
            let (index, id) = match value {
                Value::Int(id) => (usize::try_from(id).ok(), id.to_string()),
                Value::UInt(id) => (usize::try_from(id).ok(), id.to_string()),
                _ => {
                    return Err(RunnerError::internal(
                        span,
                        radix_runtime_contract::trap::text::tensor_gather_non_integer(&format!(
                            "{value:?}"
                        )),
                    ));
                }
            };
            let Some(index) = index.filter(|&id| id < shape[axis]) else {
                return Err(RunnerError::internal(
                    span,
                    format!(
                        "tensor gather id {id} is out of range for table rows {}",
                        shape[axis]
                    ),
                ));
            };
            indices.push(index);
        }
        Ok((shape, axis, indices))
    }

    pub(super) fn tensor_indexed_gather(
        &mut self,
        args: &[MirOperand],
        span: Span,
    ) -> Result<Value, RunnerError> {
        let [input, ids, axis] = args else {
            return Err(RunnerError::internal(span, "tensor indexed gather arity"));
        };
        let (mut shape, axis, indices) = self.indexed_inputs(input, ids, axis, span)?;
        let tensor = self.tensor_arg(input, span)?;
        let values = self.tensor_logical_values(&tensor, span)?;
        let output = gather_axis_values(&values, &shape, axis, &indices)
            .ok_or_else(|| RunnerError::internal(span, "tensor gather invalid table shape"))?;
        shape[axis] = indices.len();
        let result_shape = shape
            .into_iter()
            .map(|d| i64::try_from(d))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|_| RunnerError::internal(span, "tensor gather invalid table shape"))?;
        tensor_value_kind(output, tensor_kind(&tensor), result_shape, span)
    }

    pub(super) fn tensor_indexed_scatter(
        &mut self,
        args: &[MirOperand],
        return_ty: MirType,
        span: Span,
    ) -> Result<Value, RunnerError> {
        let [destination, ids, source, axis, policy] = args else {
            return Err(RunnerError::internal(span, "tensor indexed scatter arity"));
        };
        let (shape, axis, indices) = self.indexed_inputs(destination, ids, axis, span)?;
        let policy = match policy {
            MirOperand::Constant(MirConstant::Int(0)) => ScatterPolicy::Overwrite,
            MirOperand::Constant(MirConstant::Int(1)) => ScatterPolicy::Sum,
            MirOperand::Constant(MirConstant::Int(2)) => ScatterPolicy::Product,
            MirOperand::Constant(MirConstant::Int(3)) => ScatterPolicy::Max,
            MirOperand::Constant(MirConstant::Int(4)) => ScatterPolicy::Min,
            _ => {
                return Err(RunnerError::internal(
                    span,
                    "tensor indexed scatter invalid policy",
                ));
            }
        };
        let dst = self.tensor_arg(destination, span)?;
        let src = self.tensor_arg(source, span)?;
        let mut expected = shape.clone();
        expected[axis] = indices.len();
        let src_shape = src.borrow().shape.clone();
        if src_shape
            .iter()
            .map(|&d| usize::try_from(d))
            .collect::<Result<Vec<_>, _>>()
            .ok()
            .as_ref()
            != Some(&expected)
        {
            return Err(RunnerError::internal(
                span,
                "tensor scatter-add invalid shape",
            ));
        }
        let mut values = self.tensor_logical_values(&dst, span)?;
        let updates = self.tensor_logical_values(&src, span)?;
        let element = self
            .tensor_element_type(return_ty)
            .unwrap_or_else(|| return_ty.semantic_id());
        let width = self
            .prepared
            .width_facts
            .effective(self.types, element)
            .unwrap_or(NumericWidth::I64);
        scatter_axis_values(
            &mut values,
            &shape,
            axis,
            &indices,
            &updates,
            policy,
            width,
            span,
        )?;
        let result_shape = dst.borrow().shape.clone();
        tensor_value_kind(values, tensor_kind(&dst), result_shape, span)
    }

    /// Copy rows of a rank-two table using a rank-one Int ID tensor; preserve ID order/repetition
    /// and reject invalid IDs.
    pub(super) fn tensor_gather(
        &mut self,
        args: &[MirOperand],
        span: Span,
    ) -> Result<Value, RunnerError> {
        let [table_arg, ids_arg] = args else {
            return Err(RunnerError::internal(span, "tensor gather arity"));
        };
        let table = self.tensor_arg(table_arg, span)?;
        let shape = table.borrow().shape.clone();
        if shape.len() != 2 {
            return Err(RunnerError::internal(
                span,
                "tensor gather requires a rank-2 table receiver",
            ));
        }
        let rows = shape[0];
        let cols = usize::try_from(shape[1]).unwrap_or(0);
        let ids_tensor = self.tensor_arg(ids_arg, span)?;
        if ids_tensor.borrow().shape.len() != 1 {
            return Err(RunnerError::internal(
                span,
                "tensor gather ids must be a rank-1 tensor",
            ));
        }
        let ids = self.tensor_logical_values(&ids_tensor, span)?;
        let mut indices = Vec::with_capacity(ids.len());
        for value in &ids {
            let Value::Int(id) = value else {
                return Err(RunnerError::internal(
                    span,
                    radix_runtime_contract::trap::text::tensor_gather_non_integer(&format!(
                        "{value:?}"
                    )),
                ));
            };
            if *id < 0 || *id >= rows {
                return Err(RunnerError::internal(
                    span,
                    format!("tensor gather id {id} is out of range for table rows {rows}"),
                ));
            }
            let index = usize::try_from(*id).map_err(|_| {
                RunnerError::internal(
                    span,
                    format!("tensor gather id {id} is out of range for table rows {rows}"),
                )
            })?;
            indices.push(index);
        }
        let table_values = self.tensor_logical_values(&table, span)?;
        let row_count = usize::try_from(rows)
            .map_err(|_| RunnerError::internal(span, "tensor gather invalid table shape"))?;
        let output = gather_axis_values(&table_values, &[row_count, cols], 0, &indices)
            .ok_or_else(|| RunnerError::internal(span, "tensor gather invalid table shape"))?;
        let result_shape = vec![indices.len() as i64, cols as i64];
        tensor_value_kind(output, tensor_kind(&table), result_shape, span)
    }

    /// Accumulate `[ids, updates]` rows into a fresh zero-filled tensor. IDs are rank-one Int
    /// cells; updates are rank two with one row per ID. Destination rows come from the result type;
    /// repeated IDs add in input order and untouched rows remain zero. Arithmetic width and initial
    /// zero follow update backing kind, not the declared result element type.
    ///
    /// ScatterAdd has no source spelling: the compiler produces it only as the Gather VJP, so its
    /// destination rows are the gathered table's rows and an out-of-range id reports the host
    /// gather's error text (`tensor gather id N is out of range for table rows V`).
    pub(super) fn tensor_scatter_add(
        &mut self,
        args: &[MirOperand],
        return_ty: MirType,
        span: Span,
    ) -> Result<Value, RunnerError> {
        let [ids_arg, updates_arg] = args else {
            return Err(RunnerError::internal(span, "tensor scatter-add arity"));
        };
        let ids_tensor = self.tensor_arg(ids_arg, span)?;
        if ids_tensor.borrow().shape.len() != 1 {
            return Err(RunnerError::internal(
                span,
                "tensor scatter-add ids must be a rank-1 tensor",
            ));
        }
        let updates = self.tensor_arg(updates_arg, span)?;
        let updates_shape = updates.borrow().shape.clone();
        if updates_shape.len() != 2 {
            return Err(RunnerError::internal(
                span,
                "tensor scatter-add updates must be a rank-2 tensor",
            ));
        }
        let update_rows = usize::try_from(updates_shape[0]).unwrap_or(0);
        let cols = usize::try_from(updates_shape[1]).unwrap_or(0);
        let destination_rows = self.scatter_add_rows(return_ty, span)?;
        let ids = self.tensor_logical_values(&ids_tensor, span)?;
        if ids.len() != update_rows {
            return Err(RunnerError::internal(
                span,
                format!(
                    "tensor scatter-add has {} ids for {update_rows} update rows",
                    ids.len()
                ),
            ));
        }
        let mut indices = Vec::with_capacity(ids.len());
        for value in &ids {
            let Value::Int(id) = value else {
                return Err(RunnerError::internal(
                    span,
                    format!("tensor scatter-add id is not numerus: {value:?}"),
                ));
            };
            if *id < 0 || *id >= destination_rows as i64 {
                return Err(RunnerError::internal(
                    span,
                    format!(
                        "tensor gather id {id} is out of range for table rows {destination_rows}"
                    ),
                ));
            }
            indices.push(usize::try_from(*id).map_err(|_| {
                RunnerError::internal(
                    span,
                    format!(
                        "tensor gather id {id} is out of range for table rows {destination_rows}"
                    ),
                )
            })?);
        }
        let kind = tensor_kind(&updates);
        let zero = match kind {
            Some(DenseKind::F32 | DenseKind::F64) => Value::Float(0.0),
            Some(DenseKind::U64) => Value::UInt(0),
            _ => Value::Int(0),
        };
        let add_width = match kind {
            Some(DenseKind::U64) => NumericWidth::U64,
            Some(DenseKind::F32 | DenseKind::F64) => NumericWidth::F64,
            _ => NumericWidth::I64,
        };
        let output_len = destination_rows
            .checked_mul(cols)
            .ok_or_else(|| RunnerError::internal(span, "tensor scatter-add invalid shape"))?;
        let mut output = vec![zero; output_len];
        let update_values = self.tensor_logical_values(&updates, span)?;
        scatter_axis_values(
            &mut output,
            &[destination_rows, cols],
            0,
            &indices,
            &update_values,
            ScatterPolicy::Sum,
            add_width,
            span,
        )?;
        let result_shape = vec![destination_rows as i64, cols as i64];
        tensor_value_kind(output, kind, result_shape, span)
    }

    /// Require a literal first extent in the result tensor shape tuple.
    pub(super) fn scatter_add_rows(&self, ty: MirType, span: Span) -> Result<usize, RunnerError> {
        let Type::Tensor(_, shape) = self.types.get(ty.semantic_id()) else {
            return Err(RunnerError::internal(
                span,
                "tensor scatter-add result is not a tensor",
            ));
        };
        let IndexExpr::Tuple(dims) = self.types.get_index(*shape) else {
            return Err(RunnerError::internal(
                span,
                "tensor scatter-add result shape is not a rank-2 tuple",
            ));
        };
        let Some(IndexExpr::Literal(rows)) = dims.first().map(|dim| self.types.get_index(*dim))
        else {
            return Err(RunnerError::internal(
                span,
                "tensor scatter-add result row count is not a static literal",
            ));
        };
        usize::try_from(*rows).map_err(|_| {
            RunnerError::internal(span, "tensor scatter-add result row count overflows usize")
        })
    }

    /// Share storage with last axes swapped, recording the edge inverse; ranks below two keep
    /// layout.
    pub(super) fn tensor_transpose(
        &mut self,
        args: &[MirOperand],
        span: Span,
    ) -> Result<Value, RunnerError> {
        let [tensor] = args else {
            return Err(RunnerError::internal(span, "tensor transpose arity"));
        };
        let tensor = self.tensor_arg(tensor, span)?;
        let borrow = tensor.borrow();
        let view = borrow
            .transposed_view()
            .ok_or_else(|| RunnerError::internal(span, "tensor transpose view is invalid"))?;
        Ok(Value::Tensor(Rc::new(RefCell::new(view))))
    }
}

#[cfg(test)]
#[path = "tensor_layers_test.rs"]
mod tensor_layers_test;
