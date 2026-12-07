//! An ordered bucket uses the grid's absolute source ordinals, not the ordinal
//! of a term among that key's hits. Each key has its own slots and halving trees.

use super::*;
use crate::scan::{ScanGroup, coordinates, group_bucket};

pub(super) fn build(
    spec: &GridReduceSpec,
    group: &ScanGroup,
    target: &Target,
    tier: KernelTier,
) -> Result<Program, LowerError> {
    let refuse = |recipe| LowerError::NotYet { recipe };
    let layout = grid_layout(spec, target)?;
    let neutral = identity(spec.op, layout.compute);
    let (empty_partial, empty_extremum) = if let Some(neutral) = &neutral {
        (neutral.clone(), None)
    } else {
        let empty = spec
            .group_empty
            .filter(|_| matches!(spec.op, FoldOp::Min | FoldOp::Max))
            .ok_or_else(|| refuse("an ordered grouped extremum without an empty-bucket value"))?;
        let empty = match layout.compute {
            ScalarType::F32 => lit_f32(empty as f32),
            ScalarType::F64 => lit_f64(empty),
            ty => lit_int(ty, empty as i128),
        };
        (empty.clone(), Some(empty))
    };
    let rank = group
        .axes
        .first()
        .and_then(|axis| u8::try_from(axis.coords.len()).ok())
        .filter(|rank| {
            *rank > 0
                && group
                    .axes
                    .iter()
                    .all(|axis| axis.coords.len() == usize::from(*rank))
        })
        .ok_or_else(|| refuse("an ordered thread reduction with invalid group coordinates"))?;
    let groups = group
        .axes
        .iter()
        .try_fold(1u64, |count, axis| count.checked_mul(axis.extent))
        .filter(|count| *count > 0 && *count <= radix_kir::program::INDEX_LIMIT)
        .ok_or_else(|| refuse("an ordered thread reduction with an unsupported group extent"))?;
    let (workgroup_lanes, scope) = stage_shape(target);
    let lanes = Size::lit(u64::from(workgroup_lanes));
    let mut program = ProgramBuilder::new(&spec.name, target, tier);
    program.determinism(spec.determinism);
    let stage = StageSpan::First {
        reason: SpanReason::Staged,
    };
    let slots = layout.slot_count.clone();
    let slot_table = Size::Mul(Box::new(Size::lit(groups)), Box::new(slots.clone()));
    let partials = program.scratch(
        "partials",
        layout.compute,
        slot_table.clone(),
        ScratchInit::Undefined,
    );
    let seen = empty_extremum.as_ref().map(|_| {
        program.scratch(
            "seen",
            ScalarType::U32,
            slot_table.clone(),
            ScratchInit::Undefined,
        )
    });
    let keys = program.scratch(
        "keys",
        ScalarType::U64,
        spec.count.clone(),
        ScratchInit::Undefined,
    );
    let terms = if let Some(term) = &spec.term {
        let values = program.scratch(
            "terms",
            layout.compute,
            spec.count.clone(),
            ScratchInit::Undefined,
        );
        emit_terms_stage(
            spec,
            term,
            &values,
            &mut program,
            workgroup_lanes,
            layout.compute,
        )?;
        Some(values)
    } else {
        None
    };

    // Lower key helpers once per source cell, rather than invoking them inside every bucket fold.
    let mut kernel = KernelBuilder::new(&format!("{}.keys", spec.name));
    kernel.buffer(&spec.input, spec.elem, Access::Read);
    bind_group_captures(&mut kernel, spec);
    let count = size_expr(&mut kernel, &spec.count)?;
    let count = kernel.bind(count);
    let at = kernel.bind(add(
        mul(
            convert(group_x(), ScalarType::U64),
            lit_u64(u64::from(workgroup_lanes)),
        ),
        convert(thread_x(), ScalarType::U64),
    ));
    kernel.if_then(lt(at.clone(), count), |kernel| {
        let coords = coordinates(kernel, &spec.input, rank, &at);
        let bucket = group_bucket(kernel, group, &coords);
        kernel.store(keys.at(at), bucket);
    });
    program.stage(
        kernel.finish(),
        Launch::linear(
            lanes.clone(),
            Size::DivCeil(Box::new(spec.count.clone()), Box::new(lanes.clone())),
        ),
    );
    program.span(stage.clone());

    // One workgroup per (bucket, slot). Members keep the same slot and
    // partial as they would in an ungrouped fold.
    let mut kernel = KernelBuilder::new(&format!("{}.partials", spec.name));
    let input = kernel.buffer(&spec.input, spec.elem, Access::Read);
    let count = size_expr(&mut kernel, &spec.count)?;
    let count = kernel.bind(count);
    let width = size_expr(&mut kernel, &slots)?;
    let width = kernel.bind(width);
    let workgroup = convert(group_x(), ScalarType::U64);
    let bucket = kernel.bind(div(workgroup.clone(), crate::scan::guarded(width.clone())));
    let slot = rem(workgroup.clone(), crate::scan::guarded(width.clone()));
    // Even an empty domain has a slot per bucket. Initialize those slots
    // without touching element zero of the source or its scratch buffers.
    kernel.if_then(eq(count.clone(), lit_u64(0)), |kernel| {
        kernel.if_then(eq(thread_x(), lit_u32(0)), |kernel| {
            kernel.store(partials.at(workgroup.clone()), empty_partial);
            if let Some(seen) = &seen {
                kernel.store(seen.at(workgroup.clone()), lit_u32(0));
            }
        });
        kernel.return_();
    });
    let block = lit_u64(layout.block);
    let offset = kernel.bind(mul(slot, block.clone()));
    let stride = kernel.bind(mul(width, block.clone()));
    let wrap_add = |a, b| Expr::arith(ArithOp::WrapAdd, a, b);
    let wrap_mul = |a, b| Expr::arith(ArithOp::WrapMul, a, b);
    let position = |index| {
        let index = convert(index, ScalarType::U64);
        wrap_add(
            wrap_add(
                wrap_mul(div(index.clone(), block.clone()), stride.clone()),
                offset.clone(),
            ),
            rem(index, block.clone()),
        )
    };
    let present = |index| {
        let at = position(index);
        let valid = lt(at.clone(), count.clone());
        and(
            valid.clone(),
            eq(keys.load(select(valid, at, lit_u64(0))), bucket.clone()),
        )
    };
    let value = |index| {
        let at = position(index);
        let at = select(lt(at.clone(), count.clone()), at, lit_u64(0));
        match &terms {
            Some(terms) => terms.load(at),
            None => widened(input.load(at), spec.elem, layout.compute),
        }
    };
    let fold = BucketFold {
        op: spec.op,
        ty: layout.compute,
        scope,
        neutral,
    };
    let (total, observed) = fold.emit(
        &mut kernel,
        Some(GridStage {
            partials: slots.clone(),
            combine: SlotOrder::Halving,
        }),
        layout.domain,
        present,
        value,
    );
    kernel.if_then(eq(thread_x(), lit_u32(0)), |kernel| {
        kernel.store(partials.at(workgroup.clone()), total);
        if let (Some(seen), Some(observed)) = (&seen, observed) {
            kernel.store(seen.at(workgroup), select(observed, lit_u32(1), lit_u32(0)));
        }
    });
    program.stage(kernel.finish(), Launch::linear(lanes.clone(), slot_table));
    program.span(stage.clone());

    // The second tree is the same Defined fold, this time over the W slots of a bucket.
    let mut kernel = KernelBuilder::new(&format!("{}.combine", spec.name));
    kernel.buffer(&spec.input, spec.elem, Access::Read);
    let output = kernel.buffer(&spec.output, spec.output_elem, Access::Write);
    let width = size_expr(&mut kernel, &slots)?;
    let bucket = convert(group_x(), ScalarType::U64);
    let base = kernel.bind(mul(bucket.clone(), width));
    let at = |index| wrap_add(base.clone(), convert(index, ScalarType::U64));
    let (total, observed) = fold.emit(
        &mut kernel,
        None,
        slots,
        |index| {
            seen.as_ref().map_or_else(
                || radix_kir::build::expr::lit_bool(true),
                |seen| ne(seen.load(at(index)), lit_u32(0)),
            )
        },
        |index| partials.load(at(index)),
    );
    let total = match (observed, empty_extremum) {
        (Some(observed), Some(empty)) => select(observed, total, empty),
        _ => total,
    };
    let (value, policy) = landing(spec, total, layout.compute);
    kernel.if_then(eq(thread_x(), lit_u32(0)), |kernel| {
        kernel.store_with(
            output.at(bucket),
            value,
            radix_kir::types::AccessWidth::W1,
            policy,
        );
    });
    program.stage(kernel.finish(), Launch::linear(lanes, Size::lit(groups)));
    program.span(stage);
    Ok(program.build())
}

struct BucketFold {
    op: FoldOp,
    ty: ScalarType,
    scope: FoldScope,
    neutral: Option<Expr>,
}

impl BucketFold {
    fn emit(
        &self,
        kernel: &mut KernelBuilder,
        grid: Option<GridStage>,
        domain: Size,
        present: impl Fn(Expr) -> Expr,
        value: impl Fn(Expr) -> Expr,
    ) -> (Expr, Option<Expr>) {
        let (fill, seen) = if let Some(neutral) = &self.neutral {
            (neutral.clone(), None)
        } else {
            // An extremum has no unseen scalar. Duplicate the first present
            // value in empty positions: neither a sentinel NaN nor a numeric
            // boundary may defeat the first real term on a tie.
            let missing = lit_u64(u64::MAX);
            let first = kernel.fold(
                FoldOp::Min,
                ScalarType::U64,
                self.scope,
                grid_order(false, grid.clone()),
                domain.clone(),
                |index| {
                    select(
                        present(index.clone()),
                        convert(index, ScalarType::U64),
                        missing.clone(),
                    )
                },
            );
            let seen = kernel.bind(ne(first.clone(), missing));
            let index = kernel.bind(convert(
                select(seen.clone(), first, lit_u64(0)),
                ScalarType::U32,
            ));
            (value(index), Some(seen))
        };
        let total = kernel.fold(
            self.op,
            self.ty,
            self.scope,
            grid_order(false, grid),
            domain,
            |index| select(present(index.clone()), value(index), fill),
        );
        (total, seen)
    }
}
