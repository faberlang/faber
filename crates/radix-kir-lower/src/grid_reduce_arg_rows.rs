//! One lane per contiguous `[B, D]` row for grouped `argmin` / `argmax` returning `i32`.

use super::*;

pub(crate) fn is_valid_i32_fallback(value: f64) -> bool {
    value.is_finite()
        && value.fract() == 0.0
        && value >= f64::from(i32::MIN)
        && value <= f64::from(i32::MAX)
}

pub(crate) fn is_direct_axis0_key(axis: &crate::scan::KeyAxis) -> bool {
    if axis.min != 0 || !axis.block.is_empty() || axis.coords.len() != 2 {
        return false;
    }
    let mut expr = &axis.value;
    while let Expr::Convert { value, to, .. } = expr {
        if !matches!(to, ScalarType::I64 | ScalarType::U64) {
            return false;
        }
        expr = value;
    }
    matches!(expr, Expr::Var(var) if *var == axis.coords[0])
}

pub(crate) fn is_valid_grouped_arg_operands(
    operands: &crate::grid_recipe::GridOperands,
    elems: &std::collections::BTreeMap<u32, ScalarType>,
) -> bool {
    if !matches!(
        operands.op,
        radix_mir::MirReduceOp::ArgMin | radix_mir::MirReduceOp::ArgMax
    ) || operands.ordered
        || operands.term.is_some()
        || operands.virtual_domain.is_some()
        || operands.input_record
        || operands.cpu_only_group_key
        || operands.cpu_only_group_copy
        || !operands.group_captures.is_empty()
        || operands.rank != 2
        || !matches!(operands.out_index, crate::grid_recipe::OutOperand::Const(0))
        || !matches!(operands.arg_coords, ArgCoords::Flat)
        || !matches!(
            operands.output_policy,
            StorePolicy::Plain | StorePolicy::Trapping
        )
        || operands.value != crate::lane::ReduceValue::Number
        || !operands.preconditions.is_empty()
        || operands
            .group_empty
            .is_some_and(|v| !is_valid_i32_fallback(v))
    {
        return false;
    }
    if operands
        .source
        .and_then(|source| elems.get(&source).copied())
        != Some(ScalarType::F32)
        || elems.get(&operands.output).copied() != Some(ScalarType::I32)
    {
        return false;
    }
    let Some(prefix) = operands.retained_prefix.as_ref() else {
        return false;
    };
    if prefix.dims.len() != 2 || prefix.retained != 1 {
        return false;
    }
    let [rows, width] = prefix.dims.as_slice() else {
        return false;
    };
    if *rows == 0
        || *width == 0
        || prefix.rows != *rows
        || prefix.width != *width
        || *width - 1 > i32::MAX as u64
        || rows
            .checked_mul(*width)
            .is_none_or(|total| total > radix_kir::program::INDEX_LIMIT)
    {
        return false;
    }
    operands.group.as_ref().is_some_and(|group| {
        group.axes.len() == 1
            && group.axes[0].extent == *rows
            && is_direct_axis0_key(&group.axes[0])
    })
}

pub(crate) fn is_valid_grouped_arg_spec(spec: &GridReduceSpec) -> bool {
    if spec.virtual_domain.is_some()
        || !matches!(spec.op, FoldOp::ArgMin | FoldOp::ArgMax)
        || spec.ordered
        || spec.elem != ScalarType::F32
        || spec.value != crate::lane::ReduceValue::Number
        || spec.term.is_some()
        || !spec.group_captures.is_empty()
        || spec.output_elem != ScalarType::I32
        || spec.output_policy != StorePolicy::Plain
        || !matches!(spec.out_index, OutIndex::Const(0))
        || !matches!(spec.arg_coords, ArgCoords::Flat)
        || spec.combine != GridCombine::TwoStage
        || spec.group_empty.is_some_and(|v| !is_valid_i32_fallback(v))
    {
        return false;
    }
    let Some(group) = spec.group.as_ref() else {
        return false;
    };
    if group.axes.len() != 1 {
        return false;
    }
    let axis = &group.axes[0];
    if axis.extent == 0
        || axis.extent > radix_kir::program::INDEX_LIMIT
        || !is_direct_axis0_key(axis)
    {
        return false;
    }
    let Ok(total) = spec.count.eval(&radix_kir::NamedExtents::new()) else {
        return false;
    };
    let rows = axis.extent;
    total > 0
        && total <= radix_kir::program::INDEX_LIMIT
        && total % rows == 0
        && (total / rows) - 1 <= i32::MAX as u64
}

fn grouped_arg_refusal() -> LowerError {
    LowerError::NotYet {
        recipe: "a grouped grid reduction of an arg extremum",
    }
}

/// Lower a rectangular nonempty static `f32` `[B, D]` grouped `argmin` / `argmax`
/// over row key `[i]` to a single-stage row-owner KIR program returning `i32` indices.
pub(crate) fn build_arg_rows(
    spec: &GridReduceSpec,
    prefix: &crate::grid_recipe::RetainedPrefix,
    target: &Target,
    tier: KernelTier,
) -> Result<Program, LowerError> {
    if !is_valid_grouped_arg_spec(spec)
        || prefix.dims.len() != 2
        || prefix.retained != 1
        || prefix.rows == 0
        || prefix.width == 0
        || prefix.dims[0] != prefix.rows
        || prefix.dims[1] != prefix.width
        || prefix.width - 1 > i32::MAX as u64
    {
        return Err(grouped_arg_refusal());
    }
    let rows = prefix.rows;
    let width = prefix.width;
    let Some(total) = rows.checked_mul(width) else {
        return Err(grouped_arg_refusal());
    };
    if total > radix_kir::program::INDEX_LIMIT {
        return Err(grouped_arg_refusal());
    }
    let Some(group) = spec.group.as_ref() else {
        return Err(grouped_arg_refusal());
    };
    if group.axes.len() != 1 || group.axes[0].extent != rows {
        return Err(grouped_arg_refusal());
    }
    if let Ok(literal_total) = spec.count.eval(&radix_kir::NamedExtents::new())
        && literal_total != total
    {
        return Err(grouped_arg_refusal());
    }
    let Ok(width_u32) = u32::try_from(width) else {
        return Err(grouped_arg_refusal());
    };

    let mut program = ProgramBuilder::new(&spec.name, target, tier);
    program.determinism(spec.determinism);
    let mut kernel = KernelBuilder::new(&format!("{}.arg_rows", spec.name));
    kernel.lane_domain();
    let input = kernel.buffer(&spec.input, spec.elem, Access::Read);
    let output = kernel.buffer(&spec.output, spec.output_elem, Access::Write);
    let row = kernel.bind(add(
        mul(
            convert(group_x(), ScalarType::U64),
            lit_u64(u64::from(GRID_LANES)),
        ),
        convert(thread_x(), ScalarType::U64),
    ));
    kernel.if_then(lt(row.clone(), lit_u64(rows)), |kernel| {
        let start = kernel.bind(mul(row.clone(), lit_u64(width)));
        let best_val = kernel.var(ScalarType::F32, input.load(start.clone()));
        let best_col = kernel.var(ScalarType::U32, lit_u32(0));
        kernel.for_range(
            lit_u32(1),
            lit_u32(width_u32),
            Size::lit(1),
            |kernel, col| {
                let val = kernel
                    .bind(input.load(add(start.clone(), convert(col.clone(), ScalarType::U64))));
                let wins = kernel.bind(super::virtual_grouped::better(
                    spec.op,
                    ScalarType::F32,
                    val.clone(),
                    col.clone(),
                    best_val.get(),
                    best_col.get(),
                ));
                kernel.assign(best_val, select(wins.clone(), val, best_val.get()));
                kernel.assign(best_col, select(wins, col, best_col.get()));
            },
        );
        kernel.store(output.at(row), convert(best_col.get(), ScalarType::I32));
    });
    program.stage(
        kernel.finish(),
        Launch::linear(
            Size::lit(u64::from(GRID_LANES)),
            Size::lit(rows.div_ceil(u64::from(GRID_LANES))),
        ),
    );
    program.span(StageSpan::First {
        reason: SpanReason::Staged,
    });
    Ok(program.build())
}

pub(crate) fn build_from_spec(
    spec: &GridReduceSpec,
    target: &Target,
    tier: KernelTier,
) -> Result<Program, LowerError> {
    if !is_valid_grouped_arg_spec(spec) {
        return Err(grouped_arg_refusal());
    }
    let total = spec
        .count
        .eval(&radix_kir::NamedExtents::new())
        .map_err(|_| grouped_arg_refusal())?;
    let rows = spec
        .group
        .as_ref()
        .and_then(|group| group.axes.first())
        .map(|axis| axis.extent)
        .filter(|rows| *rows > 0)
        .ok_or_else(grouped_arg_refusal)?;
    if total % rows != 0 {
        return Err(grouped_arg_refusal());
    }
    let width = total / rows;
    let prefix = crate::grid_recipe::RetainedPrefix {
        dims: vec![rows, width],
        retained: 1,
        rows,
        width,
    };
    build_arg_rows(spec, &prefix, target, tier)
}
