//! One lane per contiguous retained-prefix bucket of a computed grouped sum.

use super::*;

/// Few wide rows leave a Metal SIMD group mostly idle while each active lane
/// walks thousands of terms. Keep the chunk-parallel route for those shapes.
pub(super) fn prefer_chunks(target: &Target, rows: u64, width: u64) -> bool {
    target.kind == TargetKind::Metal && rows < 32 && width >= 4096
}

/// Recover the row-major coordinates within either half of the shape.
/// The shape proof bounds all suffix products and all coordinates.
fn bind_coordinates(kernel: &mut KernelBuilder, flat: Expr, dims: &[u64], vars: &[VarId]) {
    let mut stride = 1;
    for axis in (0..dims.len()).rev() {
        let quotient = if stride == 1 {
            flat.clone()
        } else {
            div(flat.clone(), lit_u64(stride))
        };
        let value = if axis == 0 {
            quotient
        } else {
            rem(quotient, lit_u64(dims[axis]))
        };
        kernel.push(Stmt::Let {
            var: vars[axis],
            value,
        });
        stride *= dims[axis];
    }
}

/// The proof supplies constant row-major dimensions and a contiguous prefix.
pub(crate) fn build_rows(
    spec: &GridReduceSpec,
    prefix: &crate::grid_recipe::RetainedPrefix,
    target: &Target,
    tier: KernelTier,
) -> Option<Program> {
    let term = spec.term.as_ref()?;
    let group = spec.group.as_ref()?;
    if prefix.dims.len() < 2
        || prefix.retained == 0
        || prefix.retained >= prefix.dims.len()
        || prefix.rows == 0
        || prefix.width == 0
        || prefer_chunks(target, prefix.rows, prefix.width)
        || term.coords.len() != prefix.dims.len()
        || term.element_lanes != 1
        || contains_fault(&term.block)
        || spec.elem != ScalarType::F32
        || term.element_scalar != ScalarType::F32
        || term.value_scalar != ScalarType::F32
        || spec.output_elem != ScalarType::F32
        || spec.op != FoldOp::Sum
        || spec.ordered
        || !spec.group_captures.is_empty()
        || group.axes.len() != prefix.retained
        || group
            .axes
            .iter()
            .zip(&prefix.dims)
            .any(|(axis, dim)| axis.coords.len() != prefix.dims.len() || axis.extent != *dim)
        || spec.combine != GridCombine::TwoStage
        || !matches!(spec.out_index, OutIndex::Const(0))
    {
        return None;
    }
    // Recheck the static proof before using literal strides or loop bounds.
    let product = |dims: &[u64]| dims.iter().try_fold(1_u64, |n, d| n.checked_mul(*d));
    if prefix.dims.contains(&0)
        || product(&prefix.dims[..prefix.retained])? != prefix.rows
        || product(&prefix.dims[prefix.retained..])? != prefix.width
    {
        return None;
    }
    let count = prefix.rows.checked_mul(prefix.width)?;
    // The staged builder's Size arithmetic and loop bounds must both fit.
    count.checked_mul(prefix.rows)?;
    if count > u64::from(u32::MAX) {
        return None;
    }
    let block_size = grouped_block(Size::lit(count), prefix.rows);
    let block = block_size.eval(&radix_kir::NamedExtents::new()).ok()?;
    let chunks = count.div_ceil(block);
    if block > u64::from(u32::MAX) || chunks > u64::from(u32::MAX) {
        return None;
    }

    let mut program = ProgramBuilder::new(&spec.name, target, tier);
    program.determinism(spec.determinism);
    let mut kernel = KernelBuilder::new(&format!("{}.rows", spec.name));
    let input = kernel.buffer(&spec.input, spec.elem, Access::Read);
    bind_grouped_term_captures(&mut kernel, spec);
    let output = kernel.buffer(&spec.output, spec.output_elem, Access::Write);
    let row = kernel.bind(add(
        mul(
            convert(group_x(), ScalarType::U64),
            lit_u64(u64::from(GRID_LANES)),
        ),
        convert(thread_x(), ScalarType::U64),
    ));
    let (outer, inner) = prefix.dims.split_at(prefix.retained);
    let (row_coords, element_coords) = term.coords.split_at(prefix.retained);
    kernel.if_then(lt(row.clone(), lit_u64(prefix.rows)), |kernel| {
        let start = kernel.bind(mul(row.clone(), lit_u64(prefix.width)));
        let end = kernel.bind(add(start.clone(), lit_u64(prefix.width)));
        // Retained coordinates depend only on the row, so bind their term
        // variables once outside both the chunk and element loops.
        bind_coordinates(kernel, row.clone(), outer, row_coords);
        let total = kernel.var(ScalarType::F32, lit_f32(0.0));
        let fold_chunk = |kernel: &mut KernelBuilder, lo: Expr, hi: Expr| {
            let partial = kernel.var(ScalarType::F32, lit_f32(0.0));
            kernel.for_range(lo, hi, Size::lit(1), |kernel, position| {
                // Each position is inside this row, so the offset cannot underflow.
                let offset = Expr::arith(ArithOp::WrapSub, position.clone(), start.clone());
                bind_coordinates(kernel, offset, inner, element_coords);
                kernel.push(Stmt::Let {
                    var: term.element,
                    value: input.load(position),
                });
                for stmt in &term.block {
                    kernel.push(stmt.clone());
                }
                kernel.assign(partial, add(partial.get(), term.value.clone()));
            });
            partial.get()
        };
        if prefix.width % block == 0 {
            // Each row consists of whole global chunks. Literal loop lengths
            // make the contiguous inner reads visible to the Metal emitter.
            kernel.for_range(
                lit_u64(0),
                lit_u64(prefix.width / block),
                Size::lit(1),
                |kernel, c| {
                    let lo = kernel.bind(add(start.clone(), mul(c, lit_u64(block))));
                    let partial = fold_chunk(kernel, lo.clone(), add(lo, lit_u64(block)));
                    kernel.assign(total, add(total.get(), partial));
                },
            );
        } else {
            let first = kernel.bind(div(start.clone(), lit_u64(block)));
            let last = kernel.bind(div(sub(end.clone(), lit_u64(1)), lit_u64(block)));
            kernel.for_range(
                first,
                add(last, lit_u64(1)),
                Size::lit(1),
                |kernel, chunk| {
                    let chunk_start = kernel.bind(mul(chunk, lit_u64(block)));
                    let lo = kernel.bind(select(
                        lt(chunk_start.clone(), start.clone()),
                        start.clone(),
                        chunk_start.clone(),
                    ));
                    let remaining = kernel.bind(sub(lit_u64(count), chunk_start.clone()));
                    let chunk_end = kernel.bind(add(
                        chunk_start,
                        select(
                            lt(remaining.clone(), lit_u64(block)),
                            remaining,
                            lit_u64(block),
                        ),
                    ));
                    let hi = kernel.bind(select(
                        lt(end.clone(), chunk_end.clone()),
                        end.clone(),
                        chunk_end,
                    ));
                    let partial = fold_chunk(kernel, lo, hi);
                    kernel.assign(total, add(total.get(), partial));
                },
            );
        }
        // The staged combine also visits empty trailing chunks.
        kernel.if_then(
            lt(
                div(sub(end.clone(), lit_u64(1)), lit_u64(block)),
                lit_u64(chunks - 1),
            ),
            |kernel| {
                kernel.assign(total, add(total.get(), lit_f32(0.0)));
            },
        );
        kernel.store(output.at(row), total.get());
    });
    program.stage(
        kernel.finish(),
        Launch::linear(
            Size::lit(u64::from(GRID_LANES)),
            Size::lit(prefix.rows.div_ceil(u64::from(GRID_LANES))),
        ),
    );
    program.span(StageSpan::First {
        reason: SpanReason::Staged,
    });
    Some(program.build())
}
