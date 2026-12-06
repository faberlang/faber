//! The axis reduction: a body of tensor operations around one `sum_axis`.
//!
//! The planner calls a kernel `AxisReduction` when its body holds a
//! `sum_axis` of one tensor along one axis, with whatever whole-tensor
//! operations come before it (the operand is computed) and after it (the
//! reduced value is broadcast back with `tensor_fill` and combined with other
//! tensors). The kernel's results are the reduction itself (one cell per
//! position of the other axes, the *reduced* shape of `R` cells) and results
//! of the full shape of `F = R * A` cells, `A` being the removed axis's extent.
//!
//! # The reduction
//!
//! A source of shape `[.., A, ..]` with `I` cells after the removed axis has
//! outer index `o / I` and inner index `o % I` for reduced cell `o`; element
//! `j` of the axis is source cell `(o / I * A + j) * I + o % I`. The flat
//! reduced projection ([`radix_mir::abi::ReducedProjection`]) of a full-shape
//! position `p` is the cell `p / (A * I) * I + p % I`; for the last axis
//! (`I = 1`) it is `p / A`.
//!
//! The order is a fold along the axis, as a row's is: one workgroup of
//! [`FOLD_LANES`] lanes per reduced cell, element `j` to partial `j mod 128`,
//! each partial ascending, the halving tree over the partials. The fold's
//! order is data, so the bits do not depend on the layout of the axis in
//! memory (a column reduction reads with stride `I`; it is the same fold).
//! Metal's eligible rank-two f32 column folds process 32 adjacent columns
//! in one workgroup, keeping the same 128 partials and halving tree in shared
//! memory. Other shapes and targets use the original fold.
//!
//! # The stages
//!
//! 1. **Operand** (only when the reduced tensor is computed, not a kernel
//!    tensor of the full shape): a lane program over the `F` positions reads
//!    the body up to the reduction as one element would and writes the value
//!    to a scratch.
//! 2. **Reduce:** one workgroup per reduced cell, or per 32 columns on the
//!    tiled Metal path, stores sums to reduced scratch and to the kernel's
//!    reduction result, if it has one.
//! 3. **Tail** (only when the kernel has any other result): a lane program
//!    over the `F` positions reads the whole body as one element would. The
//!    reduction is the reduced scratch at the position's projection; the
//!    values computed from it are pointwise, so each is the reduction's value
//!    at the position's cell.
//!
//! Only a sum of floats is taken. The reduction's result may be computed on
//! after the fold at any shape: a full-shape result is stored by a tail lane
//! at its position, and a reduced-shape result (a mean over the extent, say)
//! at the reduced cell the position projects to, every position of a cell
//! holding the same value. Any other result shape is refused.

use super::*;
use crate::kernel_plan::AxisReductionPlan;
use radix_kir::fold::Domain;
use radix_kir::validate::ValidationError;
use radix_kir::{ScratchInit, SpanReason, StageSpan};

/// The operand's scratch, when it is computed.
const OPERAND: &str = "axis_operand";

/// The reduced values, one per reduced cell.
const REDUCED: &str = "axis_reduced";

/// The partials of 32 adjacent columns, in defined-fold order.
const COLUMN_PARTIALS: &str = "axis_column_partials";

/// Which part of the body is being read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Phase {
    /// Up to the reduction, to compute its operand.
    Operand,
    /// The whole body, the reduction read from its scratch.
    Tail,
}

/// An axis reduction's facts.
#[derive(Clone)]
pub(super) struct AxisState {
    phase: Phase,
    /// The removed axis's extent.
    extent: u64,
    /// The cells after the removed axis.
    inner: u64,
    /// The type of the sum.
    carrier: Carrier,
    /// The output the fold stage stores: the reduction's destination local,
    /// of the reduced shape, still holding the reduction's value when the
    /// tail reads it. A body that writes the destination again after the
    /// call demotes it to a tail result.
    stored: Option<usize>,
}

/// Where the fold reads its elements.
enum Source {
    /// A tensor parameter of the full shape.
    Param { name: String, cell: Cell },
    /// The scratch the operand stage wrote.
    Scratch,
}

impl Lowering<'_> {
    /// Lower the kernel as the stages of the module documentation.
    pub(super) fn axis_reduction(
        &mut self,
        plan: &AxisReductionPlan,
        target: &Target,
        tier: KernelTier,
        determinism: Determinism,
    ) -> Result<Program, LowerError> {
        if plan.op != ReduceOp::Sum {
            return Err(not_yet("an axis reduction other than a sum"));
        }
        let function = self.kernel.function;
        let [block] = function.blocks.as_slice() else {
            return Err(not_yet("an axis reduction of more than one block"));
        };
        let mut found = None;
        for (index, statement) in block.statements.iter().enumerate() {
            if let MirStatementKind::RuntimeCall { destination, call } = &statement.kind
                && call.intrinsic == MirIntrinsic::Collection(MirCollectionOp::TensorSumAxis)
                && found.replace((index, destination, call)).is_some()
            {
                return Err(not_yet("a kernel with more than one axis reduction"));
            }
        }
        let (stop, destination, call) =
            found.ok_or_else(|| internal("an axis reduction plan with no reduction"))?;
        let [operand, MirOperand::Constant(MirConstant::Int(axis))] = call.args.as_slice() else {
            return Err(internal("an axis reduction without an operand and an axis"));
        };
        if u64::try_from(*axis).ok() != Some(plan.axis) {
            return Err(internal(
                "an axis reduction whose axis disagrees with its plan",
            ));
        }
        let (extent, inner) = (plan.projection.axis_extent, plan.projection.inner_stride);
        // The full shape is the widest cell count the kernel names.
        let full = self
            .projection
            .infos
            .values()
            .filter_map(|info| match info {
                ParamInfo::Tensor { count, .. } => Some(*count),
                _ => None,
            })
            .chain(self.projection.outs.iter().map(|out| out.count))
            .max()
            .unwrap_or(0);
        if extent == 0 || inner == 0 || full == 0 || full % extent != 0 {
            return Err(internal(
                "an axis reduction whose shape disagrees with its plan",
            ));
        }
        let reduced = full / extent;
        if reduced % inner != 0 {
            return Err(internal(
                "an axis reduction whose shape disagrees with its plan",
            ));
        }
        let narrow = |value: u64| {
            // target: device tensor extents are 32-bit
            u32::try_from(value).map_err(|_| impossible("an axis reduction of 2^32 cells or more"))
        };
        narrow(full)?;
        let dims = self
            .projection
            .outs
            .iter()
            .find(|out| out.count == full)
            .and_then(|out| out.shape.as_deref())
            .and_then(literal_dims)
            .or_else(|| {
                self.projection.infos.values().find_map(|info| match info {
                    ParamInfo::Tensor { count, shape, .. } if *count == full => {
                        shape.as_deref().and_then(literal_dims)
                    }
                    _ => None,
                })
            });
        let rank_two_axis_zero =
            plan.axis == 0 && dims.as_deref().is_some_and(|d| d == [extent, inner]);
        self.domain = ResultDomain::Literal { count: full, dims };
        let sum = match destination {
            Some(MirPlace {
                base: MirPlaceBase::Local(local),
                projections,
            }) if projections.is_empty() => Some(*local),
            _ => None,
        };
        let sum_out = self
            .projection
            .outs
            .iter()
            .position(|out| sum.is_some() && out.local == sum);
        // A result the reduction's destination local names is the reduction's
        // own only at the reduced shape.
        if let Some(position) = sum_out
            && self.projection.outs[position].count != reduced
        {
            return Err(internal(
                "an axis reduction whose result is not of the reduced shape",
            ));
        }
        // A body that writes the destination again after the call replaces
        // the reduction with a computed value (a mean over the extent), so
        // the result is the tail's, not the fold's.
        let rewritten = sum.is_some()
            && block.statements[stop + 1..].iter().any(|statement| {
                let place = match &statement.kind {
                    MirStatementKind::Assign { place, .. } => Some(place),
                    MirStatementKind::RuntimeCall {
                        destination: Some(place),
                        ..
                    } => Some(place),
                    MirStatementKind::Construct { destination, .. } => Some(destination),
                    _ => None,
                };
                matches!(
                    place,
                    Some(MirPlace {
                        base: MirPlaceBase::Local(local),
                        ..
                    }) if Some(*local) == sum
                )
            });
        // Every other result is the tail's, at the full shape or at the
        // reduced one computed from the reduction; a result of neither
        // shape is refused.
        for out in &self.projection.outs {
            if out.count != full && out.count != reduced {
                return Err(not_yet(
                    "a result of neither the full nor the reduced shape",
                ));
            }
        }
        let stored = if rewritten { None } else { sum_out };
        let needs_tail = (0..self.projection.outs.len()).any(|position| Some(position) != stored);
        self.axis = Some(AxisState {
            phase: Phase::Operand,
            extent,
            inner,
            carrier: Carrier::F32,
            stored,
        });

        // The operand: a tensor parameter of the full shape is read where it
        // is; anything else is computed by a stage ahead of the fold.
        let direct = match operand {
            MirOperand::Place(MirPlace {
                base: MirPlaceBase::Local(local),
                projections,
            }) if projections.is_empty() => match self.projection.infos.get(local) {
                Some(ParamInfo::Tensor {
                    name, cell, count, ..
                }) if *count == full => Some((name.clone(), *cell)),
                _ => None,
            },
            _ => None,
        };
        let mut stages = Vec::new();
        let source = match direct {
            Some((name, cell)) => {
                self.axis_mut()?.carrier = cell.carrier;
                Source::Param { name, cell }
            }
            None => {
                let (body, carrier) = self.axis_operand_stage(stop, operand)?;
                self.axis_mut()?.carrier = carrier;
                stages.push(("operand", body, Self::lane_launch(full), true));
                Source::Scratch
            }
        };
        let carrier = self.axis_mut()?.carrier;
        self.check_carrier(carrier)?;
        if !carrier.is_float() {
            return Err(not_yet(
                "an axis reduction over elements that are not floats",
            ));
        }
        let tiled = target.kind == radix_kir::TargetKind::Metal
            && self.tiled_transpose
            && target.shared_bytes >= 128 * 32 * 4
            && target.max_workgroup >= 256
            && reduced.div_ceil(32) <= target.max_grid[0]
            // This specialization encodes the 128-partial defined tree.
            && FOLD_LANES == 128
            && carrier == Carrier::F32
            && match &source {
                Source::Param { cell, .. } => cell.scalar == ScalarType::F32,
                Source::Scratch => true,
            }
            && rank_two_axis_zero
            // Bound unrolled code size and keep small reductions on the original launch.
            && (128..=512).contains(&extent)
            && reduced >= 960;
        let (body, launch) = if tiled {
            (
                self.axis_column_stage(&source, stored)?,
                Launch::linear(Size::lit(256), Size::lit(reduced.div_ceil(32))),
            )
        } else {
            (
                self.axis_reduce_stage(&source, stored)?,
                Launch::linear(Size::lit(self.fold_lanes(FOLD_LANES)), Size::lit(reduced)),
            )
        };
        stages.push(("reduce", body, launch, false));
        if needs_tail {
            let body = self.axis_tail_stage()?;
            stages.push(("tail", body, Self::lane_launch(full), true));
        }

        let scalar = carrier.scalar();
        let assemble = |lane: KernelDomain| {
            let mut builder = radix_kir::build::ProgramBuilder::new(self.kernel.name, target, tier);
            builder.determinism(determinism);
            if matches!(source, Source::Scratch) {
                builder.scratch(OPERAND, scalar, Size::lit(full), ScratchInit::Undefined);
            }
            builder.scratch(REDUCED, scalar, Size::lit(reduced), ScratchInit::Undefined);
            for (label, body, launch, is_lane) in &stages {
                builder.stage(
                    Kernel {
                        signature: self.projection.params.clone(),
                        domain: if *is_lane {
                            lane
                        } else {
                            KernelDomain::Cooperative
                        },
                        name: format!("{}.{label}", self.kernel.name),
                        params: self.projection.params.clone(),
                        shared: if tiled && *label == "reduce" {
                            vec![radix_kir::program::SharedArray {
                                name: COLUMN_PARTIALS.to_owned(),
                                elem: KirType::Scalar(ScalarType::F32),
                                len: Size::lit(128 * 32),
                                stride: None,
                                max_len: None,
                            }]
                        } else {
                            Vec::new()
                        },
                        private: Vec::new(),
                        body: body.clone(),
                        assumptions: Vec::new(),
                    },
                    launch.clone(),
                );
                builder.span(StageSpan::First {
                    reason: SpanReason::Staged,
                });
            }
            builder.build()
        };
        let program = assemble(KernelDomain::Lane);
        let unproven = radix_kir::validate(&program, target).is_err_and(|errors| {
            errors
                .iter()
                .any(|error| matches!(error, ValidationError::StoreOwnership { .. }))
        });
        Ok(if unproven {
            assemble(KernelDomain::Cooperative)
        } else {
            program
        })
    }

    fn axis_mut(&mut self) -> Result<&mut AxisState, LowerError> {
        self.axis
            .as_mut()
            .ok_or_else(|| internal("an axis reduction read outside its lowering"))
    }

    /// One lane per position of the full shape.
    fn lane_launch(full: u64) -> Launch {
        Launch::linear(
            Size::lit(LANE_WORKGROUP),
            Size::lit(full.div_ceil(LANE_WORKGROUP)),
        )
    }

    /// Forget what a stage read: the next stage reads the body afresh.
    fn axis_restart(&mut self, phase: Phase) -> Result<(), LowerError> {
        self.state.slots.clear();
        self.state.values.clear();
        self.state.stmts.clear();
        self.axis_mut()?.phase = phase;
        self.state.window.reset();
        Ok(())
    }

    /// The start of a lane stage over the full shape: the lane's position and
    /// the guard that ends every lane past the shape. The statements the
    /// stage reads follow.
    fn axis_lane_prologue(&mut self) -> Vec<Stmt> {
        let position = self.bind(Self::lane_position());
        let mut body = std::mem::take(&mut self.state.stmts);
        let past = u32::try_from(self.domain.literal_count().unwrap_or(u64::from(u32::MAX)))
            .unwrap_or(u32::MAX);
        body.push(Stmt::If {
            cond: expr::ge(position.clone(), expr::lit_u32(past)),
            then_block: vec![Stmt::Return],
            else_block: Vec::new(),
        });
        self.state.lane = position;
        body
    }

    /// The operand stage: the body up to the reduction, the operand's value
    /// written to the scratch at the lane's position. Also its carrier.
    fn axis_operand_stage(
        &mut self,
        stop: usize,
        operand: &MirOperand,
    ) -> Result<(Vec<Stmt>, Carrier), LowerError> {
        self.axis_restart(Phase::Operand)?;
        let mut body = self.axis_lane_prologue();
        self.in_read_window(
            ReadWindow::StopBefore {
                at: stop,
                roots: operand.clone(),
            },
            |this| this.statements(),
        )?;
        let Item::One(v) = self.item(operand, None)? else {
            return Err(internal(
                "an axis reduction of something that is not a tensor",
            ));
        };
        body.append(&mut self.state.stmts);
        body.push(Stmt::Store {
            target: expr::scratch_at(OPERAND, self.state.lane.clone()),
            value: v.expr,
            width: AccessWidth::W1,
            policy: StorePolicy::Plain,
            align: radix_kir::AlignFact::Element,
        });
        Ok((body, v.carrier))
    }

    /// Fold 32 adjacent columns together. Each shared row is one of the 128
    /// defined partials; all threads reach every barrier in the halving tree.
    fn axis_column_stage(
        &mut self,
        source: &Source,
        stored: Option<usize>,
    ) -> Result<Vec<Stmt>, LowerError> {
        self.axis_restart(Phase::Operand)?;
        let (inner, extent) = {
            let axis = self.axis_mut()?;
            (axis.inner as u32, axis.extent as u32)
        };
        // All index calculations stay inside the validated 32-bit full shape.
        let add = |a, b| Expr::arith(ArithOp::WrapAdd, a, b);
        let mul = |a, b| Expr::arith(ArithOp::WrapMul, a, b);
        let x = expr::rem(expr::thread_x(), expr::lit_u32(32));
        let y = expr::div(expr::thread_x(), expr::lit_u32(32));
        let column = self.bind(add(mul(expr::group_x(), expr::lit_u32(32)), x.clone()));
        let within = self.bind(expr::rem(column.clone(), expr::lit_u32(inner)));
        let at_partial = |partial: Expr| add(mul(partial, expr::lit_u32(32)), x.clone());
        for k in 0..16 {
            let partial = add(y.clone(), expr::lit_u32(k * 8));
            let slot = at_partial(partial.clone());
            self.state.stmts.push(Stmt::Store {
                target: expr::shared_at(COLUMN_PARTIALS, slot.clone()),
                value: expr::lit_f32(0.0),
                width: AccessWidth::W1,
                policy: StorePolicy::Plain,
                align: radix_kir::AlignFact::Element,
            });
            for offset in (0..extent).step_by(128) {
                let row = add(partial.clone(), expr::lit_u32(offset));
                let at = add(mul(row.clone(), expr::lit_u32(inner)), within.clone());
                let value = match source {
                    Source::Param { name, cell } => widen(
                        expr::load(expr::buffer_at(name, at)),
                        cell.scalar,
                        cell.carrier,
                    ),
                    Source::Scratch => expr::load(expr::scratch_at(OPERAND, at)),
                };
                self.state.stmts.push(Stmt::If {
                    cond: expr::and(
                        expr::lt(column.clone(), expr::lit_u32(inner)),
                        expr::lt(row, expr::lit_u32(extent)),
                    ),
                    then_block: vec![Stmt::Store {
                        target: expr::shared_at(COLUMN_PARTIALS, slot.clone()),
                        value: expr::add(
                            expr::load(expr::shared_at(COLUMN_PARTIALS, slot.clone())),
                            value,
                        ),
                        width: AccessWidth::W1,
                        policy: StorePolicy::Plain,
                        align: radix_kir::AlignFact::Element,
                    }],
                    else_block: Vec::new(),
                });
            }
        }
        self.state.stmts.push(Stmt::Barrier);
        for step in [64, 32, 16, 8, 4, 2, 1] {
            for k in 0..(step + 7) / 8 {
                let partial = add(y.clone(), expr::lit_u32(k * 8));
                let left = at_partial(partial.clone());
                let right = at_partial(add(partial.clone(), expr::lit_u32(step)));
                self.state.stmts.push(Stmt::If {
                    cond: expr::lt(partial, expr::lit_u32(step)),
                    then_block: vec![Stmt::Store {
                        target: expr::shared_at(COLUMN_PARTIALS, left.clone()),
                        value: expr::add(
                            expr::load(expr::shared_at(COLUMN_PARTIALS, left)),
                            expr::load(expr::shared_at(COLUMN_PARTIALS, right)),
                        ),
                        width: AccessWidth::W1,
                        policy: StorePolicy::Plain,
                        align: radix_kir::AlignFact::Element,
                    }],
                    else_block: Vec::new(),
                });
            }
            self.state.stmts.push(Stmt::Barrier);
        }
        let total = expr::load(expr::shared_at(COLUMN_PARTIALS, x));
        let mut stores = vec![Stmt::Store {
            target: expr::scratch_at(REDUCED, column.clone()),
            value: total.clone(),
            width: AccessWidth::W1,
            policy: StorePolicy::Plain,
            align: radix_kir::AlignFact::Element,
        }];
        if let Some(position) = stored {
            let (name, cell) = (
                self.projection.outs[position].name.clone(),
                self.projection.outs[position].cell,
            );
            let value = self.fit(
                V {
                    expr: total,
                    carrier: Carrier::F32,
                },
                cell,
            )?;
            stores.push(Stmt::Store {
                target: expr::buffer_at(&name, column.clone()),
                value,
                width: AccessWidth::W1,
                policy: cell.policy,
                align: radix_kir::AlignFact::Element,
            });
        }
        self.state.stmts.push(Stmt::If {
            cond: expr::and(
                expr::eq(y, expr::lit_u32(0)),
                expr::lt(column, expr::lit_u32(inner)),
            ),
            then_block: stores,
            else_block: Vec::new(),
        });
        Ok(std::mem::take(&mut self.state.stmts))
    }

    /// The reduce stage: reduced cell `o` is workgroup `o`.
    fn axis_reduce_stage(
        &mut self,
        source: &Source,
        stored: Option<usize>,
    ) -> Result<Vec<Stmt>, LowerError> {
        self.axis_restart(Phase::Operand)?;
        let (extent, inner, carrier) = {
            let axis = self.axis_mut()?;
            (axis.extent, axis.inner, axis.carrier)
        };
        let word = |value: u64| {
            u32::try_from(value)
                .map(expr::lit_u32)
                // target: device tensor extents are 32-bit
                .map_err(|_| impossible("an axis reduction extent above 2^32"))
        };
        let cell = expr::group_x();
        let outer = self.bind(expr::div(cell.clone(), word(inner)?));
        let within = self.bind(expr::rem(cell.clone(), word(inner)?));
        let first = self.state.allocate(2);
        let var = VarId(first);
        let result = VarId(first + 1);
        // The element's index arithmetic cannot fault (a fold element is one
        // expression), so it runs in the ring word: `outer` is bounded by the
        // region `extent * inner`, which lies inside the 32-bit index domain,
        // so every product and sum stays below 2^63 and the ring word is exact.
        let at = Expr::arith(
            ArithOp::WrapAdd,
            Expr::arith(
                ArithOp::WrapMul,
                Expr::arith(
                    ArithOp::WrapAdd,
                    Expr::arith(ArithOp::WrapMul, outer, word(extent)?),
                    Expr::Var(var),
                ),
                word(inner)?,
            ),
            within,
        );
        let element = match source {
            Source::Param { name, cell } => widen(
                expr::load(Place::Buffer {
                    param: name.clone(),
                    index: Box::new(at),
                }),
                cell.scalar,
                cell.carrier,
            ),
            Source::Scratch => expr::load(expr::scratch_at(OPERAND, at)),
        };
        self.state.stmts.push(Stmt::Fold(radix_kir::Fold {
            op: FoldOp::Sum,
            ty: carrier.scalar(),
            domain: Domain {
                count: Size::lit(extent),
                index: var,
                elem: Box::new(element),
            },
            scope: self.fold_scope(),
            order: FoldOrder::defined(FOLD_LANES),
            result,
        }));
        let total = Expr::Var(result);
        let mut stores = vec![Stmt::Store {
            target: expr::scratch_at(REDUCED, cell.clone()),
            value: total.clone(),
            width: AccessWidth::W1,
            policy: StorePolicy::Plain,
            align: radix_kir::AlignFact::Element,
        }];
        if let Some(position) = stored {
            let (name, out_cell) = (
                self.projection.outs[position].name.clone(),
                self.projection.outs[position].cell,
            );
            let value = self.fit(
                V {
                    expr: total,
                    carrier,
                },
                out_cell,
            )?;
            stores.push(Stmt::Store {
                target: Place::Buffer {
                    param: name,
                    index: Box::new(cell),
                },
                value,
                width: AccessWidth::W1,
                policy: out_cell.policy,
                align: radix_kir::AlignFact::Element,
            });
        }
        self.state.stmts.push(Stmt::If {
            cond: expr::eq(expr::thread_x(), expr::lit_u32(0)),
            then_block: stores,
            else_block: Vec::new(),
        });
        Ok(std::mem::take(&mut self.state.stmts))
    }

    /// The tail stage: the whole body, one position per lane.
    fn axis_tail_stage(&mut self) -> Result<Vec<Stmt>, LowerError> {
        self.axis_restart(Phase::Tail)?;
        let mut body = self.axis_lane_prologue();
        let returned = self.statements()?;
        self.store_results(&returned)?;
        body.append(&mut self.state.stmts);
        Ok(body)
    }

    /// The cell of the reduced shape a full-shape position belongs to.
    fn axis_project(&self, position: Expr) -> Option<Expr> {
        let axis = self.axis.as_ref()?;
        let word = |value: u64| u32::try_from(value).ok().map(expr::lit_u32);
        Some(if axis.inner == 1 {
            expr::div(position, word(axis.extent)?)
        } else {
            expr::add(
                expr::mul(
                    expr::div(position.clone(), word(axis.extent * axis.inner)?),
                    word(axis.inner)?,
                ),
                expr::rem(position, word(axis.inner)?),
            )
        })
    }

    /// Whether `call` is the reduction, read in the tail: its result is the
    /// reduced scratch, so its operand is not read again.
    pub(super) fn reads_reduced(&self, call: &radix_mir::MirRuntimeCall) -> bool {
        call.intrinsic == MirIntrinsic::Collection(MirCollectionOp::TensorSumAxis)
            && self
                .axis
                .as_ref()
                .is_some_and(|axis| axis.phase == Phase::Tail)
    }

    /// Whether result `index` is the reduction's own, which the reduce stage
    /// stored. Any other result the tail stores: a full-shape one at the
    /// lane's position, a reduced-shape one at the position's projection. A
    /// result of neither shape was refused before any stage was built.
    pub(super) fn axis_stored(&self, index: usize) -> Result<bool, LowerError> {
        Ok(self
            .axis
            .as_ref()
            .is_some_and(|axis| axis.stored == Some(index)))
    }

    /// The cell of an output a lane stores: the lane's position for a
    /// full-shape result, the position's projection into the reduced shape
    /// for a result the body computes from the reduction.
    pub(super) fn axis_store_index(&self, cells: u64) -> Result<Expr, LowerError> {
        if self.axis.is_none() || self.domain.literal_count() == Some(cells) {
            return Ok(self.state.lane.clone());
        }
        self.axis_project(self.state.lane.clone())
            .ok_or_else(|| impossible("an axis reduction extent above 2^32"))
    }

    /// Only the lane at axis coordinate zero writes a reduced output cell.
    pub(super) fn axis_store_guard(&self, cells: u64) -> Result<Option<Expr>, LowerError> {
        let Some(axis) = &self.axis else {
            return Ok(None);
        };
        if self.domain.literal_count() == Some(cells) {
            return Ok(None);
        }
        let word = |value| {
            u32::try_from(value)
                .map(expr::lit_u32)
                .map_err(|_| impossible("an axis reduction extent above 2^32"))
        };
        Ok(Some(expr::eq(
            expr::rem(
                expr::div(self.state.lane.clone(), word(axis.inner)?),
                word(axis.extent)?,
            ),
            expr::lit_u32(0),
        )))
    }

    /// The reduction's value at the lane's position, in the tail stage.
    pub(super) fn reduced_value(&mut self, args: &[MirOperand]) -> Result<V, LowerError> {
        let (phase, carrier) = match &self.axis {
            Some(axis) => (axis.phase, axis.carrier),
            None => return Err(internal("an axis reduction in a kernel that is not one")),
        };
        if phase != Phase::Tail || args.len() != 2 {
            return Err(internal("an axis reduction read before it is folded"));
        }
        let index = self
            .axis_project(self.state.lane.clone())
            // target: device tensor extents are 32-bit
            .ok_or_else(|| impossible("an axis reduction extent above 2^32"))?;
        Ok(V {
            expr: widen(
                expr::load(expr::scratch_at(REDUCED, index)),
                carrier.scalar(),
                carrier,
            ),
            carrier,
        })
    }
}
