//! Nested workgroup/serial reductions inside a user lane kernel body.
//!
//! Each nested reduction site lowers to a single `Stmt::Fold` over the whole
//! source tensor (in `FoldScope::Workgroup` on GPU targets and
//! `FoldScope::Serial` on Cranelift). A term helper is lowered via
//! [`crate::lane::lower_term`]: a fault-free single-expression body feeds the
//! fold domain directly, while a body that branches, binds statements or can
//! fault runs in a preceding terms stage whose scratch, partitioned by the
//! outer lane coordinate, the fold reads. An inline term body carried by the
//! reduction itself is still refused.

use super::ops::{convert, exact};
use super::term::faults;
use super::{Body, Buffer, RangeCheck, Val};
use crate::LowerError;
use crate::lane::nested::{
    NestedCall, NestedExtent, nested_call, nested_call_over, nested_coordinates, suffix_domain,
};
use crate::lane::types::{Carrier, carrier, half_float_format, internal, not_yet};
use crate::lane::{LoweredTerm, TermConfig, TermParam};
use radix_kir::build::expr;
use radix_kir::fold::{FoldOp, FoldOrder, FoldScope};
use radix_kir::ir::ArithOp;
use radix_kir::param::AlignFact;
use radix_kir::size::Size;
use radix_kir::types::AccessWidth;
use radix_kir::{Expr, Place, ScalarType, Stmt, VarId};
use radix_mir::{
    MirFilumReduceOp, MirFunction, MirFunctionId, MirKernelResourceAccess, MirKernelResourceKind,
    MirLocalId, MirOperand, MirParam, MirPlace, MirPlaceBase, MirReduceOp,
};

struct NestedDomain {
    count: Size,
    total_expr: Expr,
    extent_exprs: Vec<Expr>,
}

fn nested_fold_op(op: MirReduceOp) -> FoldOp {
    match op {
        MirReduceOp::Sum | MirReduceOp::Count => FoldOp::Sum,
        MirReduceOp::Product => FoldOp::Product,
        MirReduceOp::Max => FoldOp::Max,
        MirReduceOp::Min => FoldOp::Min,
        MirReduceOp::All => FoldOp::All,
        MirReduceOp::Any => FoldOp::Any,
        MirReduceOp::ArgMax => FoldOp::ArgMax,
        MirReduceOp::ArgMin => FoldOp::ArgMin,
    }
}

/// Accumulator carrier and KIR fold scalar type for a nested reduction.
///
/// A count folds its 0/1 indicator as an exact integer sum; an arg fold's
/// result is the winner's flat `u32` index.
fn nested_fold_accumulator(op: MirReduceOp, term_carrier: Carrier) -> (Carrier, ScalarType) {
    if op == MirReduceOp::Count {
        (Carrier::Int, Carrier::Int.scalar())
    } else if matches!(op, MirReduceOp::ArgMax | MirReduceOp::ArgMin) {
        (Carrier::UInt, ScalarType::U32)
    } else {
        (term_carrier, term_carrier.scalar())
    }
}

/// The pure element expression of a lowered nested reduction term helper, when
/// it is one: no fault and only the result's declaration and its one
/// assignment. Anything else is staged over a scratch ahead of the fold.
pub(super) fn pure_term_expr(lowered: &LoweredTerm) -> Option<Expr> {
    if faults(&lowered.block) {
        return None;
    }
    let Expr::Var(result_var) = &lowered.value else {
        return None;
    };
    let mut bound_value = None;
    for statement in &lowered.block {
        match statement {
            Stmt::Var { var, .. } if *var == *result_var => {}
            Stmt::Assign { var, value: expr } if *var == *result_var => {
                if bound_value.replace(expr.clone()).is_some() {
                    return None;
                }
            }
            _ => return None,
        }
    }
    bound_value
}

/// Compiler-owned scratch offset arithmetic: exact on CPU so row-stripe
/// analysis proves the disjoint partition, wrapping on GPU so the fold
/// element stays free of checked-overflow preambles.
fn stage_mul(a: Expr, b: Expr, cpu: bool) -> Expr {
    if cpu {
        expr::mul(a, b)
    } else {
        Expr::arith(ArithOp::WrapMul, a, b)
    }
}

fn stage_add(a: Expr, b: Expr, cpu: bool) -> Expr {
    if cpu {
        expr::add(a, b)
    } else {
        Expr::arith(ArithOp::WrapAdd, a, b)
    }
}

impl Body<'_> {
    /// The suffix `(G, R)` a strict-prefix group's fold covers; `None` in an
    /// ordinary lane region or a full-rank group (which carries no fold).
    fn group_suffix(&self) -> Option<(u8, u8)> {
        match self.mode {
            super::BodyMode::Lane {
                group_axes: Some(group_axes),
                ..
            } => crate::lane::nested::group_suffix(self.kernel(), group_axes),
            _ => None,
        }
    }
    /// The extent of axis `axis` of the nested source as a fold-count factor
    /// and as an expression: the bound extent of the buffer's own name, or of
    /// a same-axes parameter the signature binds instead.
    fn nested_extent(
        &self,
        buffer: &Buffer,
        source_local: MirLocalId,
        axis: u8,
    ) -> Result<(Size, Expr), LowerError> {
        let bound = |name: &str| {
            self.bindings()
                .buffers
                .extents
                .contains(&(name.to_owned(), axis))
        };
        let name = if bound(&buffer.name) {
            buffer.name.clone()
        } else {
            // The index-domain proof keys extents by buffer name; same-axis
            // parameters must share one name for its dispatch bound to apply.
            let source_ty = self
                .function()
                .params
                .iter()
                .find(|param| param.local == source_local)
                .map(|param| param.ty)
                .ok_or_else(|| internal("a nested source that is not a parameter"))?;
            self.function()
                .params
                .iter()
                .find_map(|param| {
                    let candidate = self.bindings().buffers.map.get(&(param.local, None))?;
                    (crate::lane::same_axes(self.types(), source_ty, param.ty)
                        && bound(&candidate.name))
                    .then(|| candidate.name.clone())
                })
                .ok_or_else(|| internal("a tensor extent the signature does not bind"))?
        };
        Ok((
            Size::extent(&name, axis),
            convert(expr::extent_of(&name, axis), ScalarType::U64),
        ))
    }

    fn build_nested_domain(
        &self,
        buffer: &Buffer,
        parsed: &NestedCall<'_>,
        cpu: bool,
    ) -> Result<NestedDomain, LowerError> {
        let mut count = None;
        let mut total_expr = None;
        let mut extent_exprs = Vec::with_capacity(parsed.extents.len());
        for extent in &parsed.extents {
            let (extent_size, extent_expr) = match *extent {
                NestedExtent::Bound { axis } => {
                    self.nested_extent(buffer, parsed.source_local, axis)?
                }
                NestedExtent::Literal(value) => (Size::lit(value), expr::lit_u64(value)),
            };
            count = Some(match count {
                None => extent_size,
                Some(prev) => Size::Mul(Box::new(prev), Box::new(extent_size)),
            });
            total_expr = Some(match total_expr {
                None => extent_expr.clone(),
                Some(prev) => stage_mul(prev, extent_expr.clone(), cpu),
            });
            extent_exprs.push(extent_expr);
        }
        Ok(NestedDomain {
            count: count.unwrap_or_else(|| Size::lit(1)),
            total_expr: total_expr.unwrap_or_else(|| expr::lit_u64(1)),
            extent_exprs,
        })
    }

    fn marshal_nested_capture(
        &mut self,
        capture: &MirOperand,
        param: &MirParam,
    ) -> Result<TermParam, LowerError> {
        if let MirOperand::Place(place) = capture
            && let MirPlaceBase::Local(local) = &place.base
            && place.projections.is_empty()
        {
            if let Some(resource) =
                self.kernel()
                    .signature
                    .resources_by_binding()
                    .find(|resource| {
                        resource.source_local == Some(*local)
                            && matches!(resource.kind, MirKernelResourceKind::StructParam { .. })
                    })
            {
                let (_, record) = crate::lane::record_param(self.kernel().context, resource)?;
                return Ok(TermParam::Record(record));
            }
            if let Some(buffer) = self.bindings().buffers.map.get(&(*local, None)) {
                return self.marshal_nested_tensor_capture(*local, &buffer.name.clone());
            }
        }
        let capture_carrier = carrier(self.types(), param.ty)?;
        let expr = if let (MirOperand::Constant(constant), Some(format)) =
            (capture, half_float_format(self.types(), param.ty))
        {
            let ty = match format {
                radix_kir::ir::FloatBits::Half => ScalarType::F16,
                radix_kir::ir::FloatBits::Brain => ScalarType::Bf16,
            };
            crate::grid_recipe::constant_capture_expr(constant, ty)?.0
        } else {
            let lowered = self.operand(capture, Some(capture_carrier))?;
            self.coerce(lowered, capture_carrier)?
        };
        Ok(TermParam::Scalar {
            expr,
            scalar: Some(capture_carrier.scalar()),
        })
    }

    fn marshal_nested_tensor_capture(
        &self,
        local: MirLocalId,
        buffer_name: &str,
    ) -> Result<TermParam, LowerError> {
        let resource = self
            .kernel()
            .signature
            .resources_by_binding()
            .find(|resource| {
                resource.source_local == Some(local)
                    && matches!(resource.kind, MirKernelResourceKind::StorageBuffer)
            })
            .ok_or_else(|| not_yet("a nested reduction term that captures a tensor"))?;
        if resource.access != MirKernelResourceAccess::Read {
            return Err(not_yet(
                "a nested reduction term that captures a tensor the kernel writes",
            ));
        }
        let rank = crate::lane::tensor_rank(self.function(), self.kernel().context, Some(local))?;
        let axes: Vec<u8> = (0..rank).collect();
        let count = axes
            .iter()
            .map(|axis| convert(expr::extent_of(buffer_name, *axis), ScalarType::I64))
            .reduce(expr::mul)
            .ok_or_else(|| not_yet("a nested reduction term that captures a rank-zero tensor"))?;
        Ok(TermParam::Tensor {
            name: buffer_name.to_owned(),
            count,
            axes,
        })
    }

    fn lower_nested_term_helper(
        &mut self,
        helper_id: MirFunctionId,
        parsed: &NestedCall<'_>,
        declared_rank: usize,
        index: &Expr,
        extent_exprs: &[Expr],
        source_element: &Expr,
    ) -> Result<LoweredTerm, LowerError> {
        let helper: &MirFunction = self
            .kernel()
            .functions
            .iter()
            .find(|function| function.id == helper_id)
            .ok_or_else(|| internal("a nested reduction term helper is not in the program"))?;
        // The helper takes only the coordinates declared at the call site;
        // a rank-zero term takes its captures and element alone.
        if helper.params.len() != parsed.captures.len() + declared_rank + 1 {
            return Err(internal(
                "a nested reduction term that does not take its captures, coordinates and element",
            ));
        }
        let mut term_args = Vec::with_capacity(helper.params.len());
        for (capture, param) in parsed.captures.iter().zip(&helper.params) {
            term_args.push(self.marshal_nested_capture(capture, param)?);
        }
        let coordinates = nested_coordinates(index, extent_exprs, declared_rank);
        term_args.extend(coordinates.into_iter().map(|expr| TermParam::Scalar {
            expr,
            scalar: Some(ScalarType::U64),
        }));
        let element_param = helper
            .params
            .last()
            .ok_or_else(|| internal("a nested reduction term with no element parameter"))?;
        let element_carrier = carrier(self.types(), element_param.ty)?;
        let coerced = self.coerce(
            Val {
                expr: source_element.clone(),
                carrier: element_carrier,
            },
            element_carrier,
        )?;
        term_args.push(TermParam::Scalar {
            expr: coerced,
            scalar: Some(element_carrier.scalar()),
        });
        let first_var = self.fresh().0;
        let lowered = crate::lane::lower_term_with_config(
            helper,
            self.kernel().functions,
            self.kernel().signature,
            self.kernel().context,
            term_args,
            TermConfig {
                float64: self.bindings().policy.float64,
                faults_ok: true,
                first_var,
            },
        )?;
        // The helper's variables start at `first_var`, which the body consumed
        // above; move the body's counter past all of them so later statements
        // do not reuse one.
        for _ in 1..lowered.vars {
            self.fresh();
        }
        Ok(lowered)
    }

    /// Stage a non-pure nested term ahead of the fold: one loop over the
    /// source runs the term on every element and writes its value to a scratch
    /// the fold then reads at its own index. The scratch is partitioned by the
    /// outer lane coordinate, so concurrent workgroups for different outer
    /// coordinates never write the same cells. On a GPU every thread computes
    /// the term and thread 0 writes; a barrier hands the cells to the fold.
    fn stage_nested_term(
        &mut self,
        helper_id: MirFunctionId,
        parsed: &NestedCall<'_>,
        declared_rank: usize,
        buffer: &Buffer,
        domain: &NestedDomain,
        term_carrier: Carrier,
        fold_index: VarId,
        cpu: bool,
    ) -> Result<Expr, LowerError> {
        let outer = self
            .bindings()
            .launch
            .outer_count
            .clone()
            .ok_or_else(|| internal("a staged nested term without an outer lane count"))?;
        let stage_var = self.fresh();
        let stage_index = convert(Expr::Var(stage_var), ScalarType::U64);
        let loaded_raw = Expr::load(
            Place::Buffer {
                param: buffer.name.clone(),
                index: Box::new(stage_index.clone()),
            },
            AccessWidth::W1,
            AlignFact::Element,
        );
        let loaded = exact(loaded_raw, buffer.cell.carrier, buffer.cell.scalar);
        self.facts.reads.record(&buffer.name, &stage_index, false);
        let source_element = self.coerce(
            Val {
                expr: loaded,
                carrier: buffer.cell.carrier,
            },
            term_carrier,
        )?;
        let lowered = self.lower_nested_term_helper(
            helper_id,
            parsed,
            declared_rank,
            &stage_index,
            &domain.extent_exprs,
            &source_element,
        )?;
        let scratch_name = format!("nested_terms_{}", self.fresh().0);
        self.scratch.push(radix_kir::Scratch {
            name: scratch_name.clone(),
            elem: radix_kir::Type::Scalar(lowered.scalar),
            len: Size::Mul(Box::new(outer.clone()), Box::new(domain.count.clone())),
            init: radix_kir::ScratchInit::Undefined,
        });
        // The outer coordinate of this workgroup, and the cell this element's
        // term value occupies in its partition of the scratch.
        let partition = stage_mul(
            convert(expr::group_x(), ScalarType::U64),
            domain.total_expr.clone(),
            cpu,
        );
        let cell = stage_add(partition.clone(), stage_index, cpu);
        let store = Stmt::Store {
            target: expr::scratch_at(&scratch_name, cell),
            value: lowered.value,
            width: AccessWidth::W1,
            policy: radix_kir::ir::StorePolicy::Plain,
            align: radix_kir::AlignFact::Element,
        };
        let store = if cpu {
            store
        } else {
            Stmt::If {
                cond: expr::eq(expr::thread_x(), expr::lit_u32(0)),
                then_block: vec![store],
                else_block: Vec::new(),
            }
        };
        let block = lowered.block;
        let body = self.nested(|body| {
            for statement in block {
                body.push(statement);
            }
            body.push(store);
            Ok(())
        })?;
        let end = convert(domain.total_expr.clone(), ScalarType::I64);
        self.push(crate::lane::nested::serial_pass(stage_var, end, body));
        if !cpu {
            self.push(Stmt::Barrier);
        }
        let at = stage_add(
            partition,
            convert(Expr::Var(fold_index), ScalarType::U64),
            cpu,
        );
        Ok(Expr::load(
            expr::scratch_at(&scratch_name, at),
            AccessWidth::W1,
            AlignFact::Element,
        ))
    }

    /// One nested reduction site: one fold over the whole source, in the
    /// workgroup scope on a GPU and serially on Cranelift. The fold's element
    /// is the source cell at the fold's index, or the term computed on it; the
    /// term's coordinates are the index unflattened row-major.
    pub(super) fn nested_reduce(
        &mut self,
        destination: &MirPlace,
        reduction: &MirFilumReduceOp,
        args: &[MirOperand],
        cpu: bool,
    ) -> Result<(), LowerError> {
        if reduction.ordered && reduction.group.is_some() {
            return Err(not_yet("an ordered nested reduction with per-key grouping"));
        }
        if self.mode.inline_depth() > 0 {
            return Err(not_yet("a nested reduction inside an inlined call"));
        }
        let width = match self.group_suffix() {
            Some(_) => crate::kernel_plan::GRID_REDUCE_WORKGROUP,
            None => self
                .kernel()
                .nested_workgroup
                .unwrap_or(reduction.lane_width),
        };
        if reduction.lane_width != width || width == 0 || !width.is_power_of_two() {
            return Err(internal(
                "a nested reduction width that disagrees with its launch",
            ));
        }
        let bound = crate::grid_recipe::bound_extents(
            self.function()
                .blocks
                .iter()
                .flat_map(|block| block.statements.iter()),
            None,
            || not_yet("a nested reduction whose extents are not its source's"),
        )?;
        let group_suffix = self.group_suffix();
        let extent_operands = reduction.coordinates.len();
        let suffix_count = match group_suffix {
            Some((group_axes, rank)) => Some((
                group_axes,
                suffix_domain(self.kernel(), args, group_axes, rank, extent_operands)?.ok_or_else(
                    || not_yet("a thread group fold whose source has no literal suffix"),
                )?,
            )),
            None => None,
        };
        let parsed = match suffix_count {
            Some((axis_base, count)) => nested_call_over(
                args,
                extent_operands,
                reduction.term_captures,
                self.kernel(),
                &bound,
                axis_base,
                Some(count),
            )?,
            None => nested_call(
                args,
                extent_operands,
                reduction.term_captures,
                self.kernel(),
                &bound,
            )?,
        };
        let buffer = self
            .bindings()
            .buffers
            .map
            .get(&(parsed.source_local, None))
            .cloned()
            .ok_or_else(|| {
                not_yet("a nested reduction over a tensor that is not a kernel parameter")
            })?;
        let is_arg = matches!(reduction.op, MirReduceOp::ArgMax | MirReduceOp::ArgMin);
        if is_arg && parsed.extents.len() >= 2 {
            // The coordinate of a higher-rank source is a tuple, not a cell.
            return Err(not_yet("a nested arg reduction into a coordinate"));
        }
        // A strict-prefix group fold runs over the source's literal suffix count,
        // so an extremum over a nonempty suffix always has a value of its own.
        let nonempty_suffix = suffix_count.is_some_and(|(_, count)| count > 0);
        if matches!(reduction.op, MirReduceOp::Max | MirReduceOp::Min)
            && parsed.coalesce.is_none()
            && !nonempty_suffix
        {
            return Err(not_yet("a nested max or min with no coalesce value"));
        }
        if buffer.record.is_some() {
            return Err(not_yet(
                "a nested reduction directly over a record-element tensor",
            ));
        }
        if buffer.packed.is_some() {
            return Err(not_yet(
                "a nested reduction directly over a bit-packed tensor<uK|iK>",
            ));
        }
        let term_carrier = carrier(self.types(), reduction.term_ty)?;
        let (accumulator, scalar) = nested_fold_accumulator(reduction.op, term_carrier);
        let domain = self.build_nested_domain(&buffer, &parsed, cpu)?;

        let fold_index = self.fresh();
        // A group fold reads its own row: the physical cell is the row base
        // `group_x() * lane_total` plus the row-local fold index, which also
        // supplies the term's row-local coordinates.
        let local_index = convert(Expr::Var(fold_index), ScalarType::U64);
        let index = match group_suffix {
            Some(_) => stage_add(
                stage_mul(
                    convert(expr::group_x(), ScalarType::U64),
                    domain.total_expr.clone(),
                    cpu,
                ),
                local_index.clone(),
                cpu,
            ),
            None => local_index.clone(),
        };
        let loaded_raw = Expr::load(
            Place::Buffer {
                param: buffer.name.clone(),
                index: Box::new(index.clone()),
            },
            AccessWidth::W1,
            AlignFact::Element,
        );
        let loaded = exact(loaded_raw, buffer.cell.carrier, buffer.cell.scalar);
        self.facts.reads.record(&buffer.name, &index, false);
        let base_term = self.coerce(
            Val {
                expr: loaded,
                carrier: buffer.cell.carrier,
            },
            term_carrier,
        )?;
        let mut element = match parsed.term {
            Some(term_id) => {
                let lowered = self.lower_nested_term_helper(
                    term_id,
                    &parsed,
                    reduction.coordinates.len(),
                    &local_index,
                    &domain.extent_exprs,
                    &base_term,
                )?;
                match pure_term_expr(&lowered) {
                    Some(pure) => pure,
                    None if group_suffix.is_some() => {
                        return Err(not_yet("a thread group fold whose term must be staged"));
                    }
                    None => self.stage_nested_term(
                        term_id,
                        &parsed,
                        reduction.coordinates.len(),
                        &buffer,
                        &domain,
                        term_carrier,
                        fold_index,
                        cpu,
                    )?,
                }
            }
            None => base_term,
        };
        // A count folds its indicator: `term ? 1 : 0`, summed as integers.
        if reduction.op == MirReduceOp::Count {
            element = convert(
                expr::select(element, expr::lit_i32(1), expr::lit_i32(0)),
                ScalarType::I64,
            );
        }
        let fold_result = self.fresh();
        self.push(Stmt::Fold(radix_kir::Fold {
            op: nested_fold_op(reduction.op),
            ty: scalar,
            domain: radix_kir::fold::Domain {
                count: domain.count,
                index: fold_index,
                elem: Box::new(element),
            },
            scope: if cpu {
                FoldScope::Serial
            } else {
                FoldScope::Workgroup
            },
            order: FoldOrder::defined(width),
            result: fold_result,
        }));
        let result = self.apply_nested_coalesce(
            Expr::Var(fold_result),
            parsed.coalesce,
            domain.total_expr,
            accumulator,
            scalar,
            is_arg,
        )?;
        let (_, destination_ty) = self.slot_of(destination)?;
        let destination_carrier = carrier(self.types(), destination_ty)?;
        let result = self.coerce(
            Val {
                expr: result,
                carrier: accumulator,
            },
            destination_carrier,
        )?;
        self.store_place(
            destination,
            Val {
                expr: result,
                carrier: destination_carrier,
            },
            RangeCheck::AlreadyInRange,
        )
    }

    fn apply_nested_coalesce(
        &mut self,
        fold_result: Expr,
        coalesce: Option<&MirOperand>,
        total_expr: Expr,
        accumulator: Carrier,
        scalar: ScalarType,
        is_arg: bool,
    ) -> Result<Expr, LowerError> {
        let Some(coalesce) = coalesce else {
            return Ok(fold_result);
        };
        let coalesce = self.operand(coalesce, Some(accumulator))?;
        let coalesce = if is_arg {
            convert(coalesce.expr, scalar)
        } else {
            coalesce.expr
        };
        Ok(expr::select(
            expr::eq(total_expr, expr::lit_u64(0)),
            coalesce,
            fold_result,
        ))
    }
}
