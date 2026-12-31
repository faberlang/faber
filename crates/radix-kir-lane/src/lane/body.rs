//! The body of a user lane kernel: MIR's structured region tree to KIR
//! statements.
//!
//! The body is the kernel function as one lane runs it. MIR is a control-flow
//! graph, so the body is first given its structured form with
//! [`radix_mir::structurize::structurize`]; a shape with no structured form is
//! refused by name. Locals and temporaries become KIR variables, declared at
//! the top of the kernel, because MIR assigns them in one block and reads
//! them in another. A block-local value is bound once with `Let`.
//!
//! # Numbers
//!
//! Arithmetic is exact "in the ether". An integer slot is an exact `i64`; a
//! `f32` operation is a `f32` operation and a wider one is a `f64` operation.
//! Width rules apply at the store into a tensor cell (the cell's policy),
//! when a modular word is stored into a slot (reduced), and at an explicit
//! conversion. Nothing clamps, wraps or traps per operation; the only checks
//! the lowering writes are the ones the language states: a zero integer
//! divisor, a domain error of `sqrt`, `ln` and `exp`, and a float that does
//! not fit the integer it is converted to when no recovery value is given
//! (refused by name today).
//!
//! # Faults
//!
//! A buffer index outside its buffer is [`FAULT_FATAL_BOUNDS`]. The Cranelift
//! printer checks every access against the bound buffer's length and ends the
//! chunk with its fatal bounds status. A GPU printer has no buffer lengths, so
//! for a GPU target the body states the check: an index the checker proved in
//! range (`ProvenIndex`) needs none, and any other is bound once and compared
//! with the buffer's element count (the declared literal, or the product of its
//! extents) before the access, with the index as the fault's detail. The other
//! faults the lowering writes are [`FAULT_FATAL_ARITHMETIC`] statements.
//!
//! # Submodules
//!
//! - [`state`] — explicit parameter/launch bindings, pure KIR emitter state
//!   machine, and per-domain slot/fact tables
//! - [`term`] — inlineable term-helper lowering and call inlining
//! - [`nested_reduce`] — workgroup/serial nested reductions, with a terms
//!   stage for function terms that compute or fault before the fold
//! - [`store`] — assignments, place/buffer/slot stores, and static ranged ints
//! - [`ops`] — indexing, operands, reads, coercions, and unary/binary ops
//! - [`math`] — runtime call dispatch, scalar math, and extrema
//! - [`convert`] — explicit conversions, witness ranged ints, and rounding
//! - [`bits`], [`decimal`], [`packed`], [`record`], [`record_cell`],
//!   [`tensor`], [`vector`] — specialized representation lowerings

use super::LaneKernel;
use super::types::{
    Carrier, Cell, carrier, impossible, internal, not_yet, plain_int_width, resolve, vector_shape,
};
use crate::LowerError;
use radix_kir::build::expr;
use radix_kir::ir::FaultRecord;
use radix_kir::{Block, Expr, FAULT_FATAL_ARITHMETIC, ScalarType, Stmt, VarId};
use radix_lexer::{Interner, Symbol};
use radix_mir::structurize::{Region, structurize, structurize_duplicating_tails};
use radix_mir::{
    MirAggregate, MirAggregateKind, MirBlockId, MirConstant, MirFilumForm, MirFunction,
    MirIntrinsic, MirKernelBuiltin, MirLocalId, MirOperand, MirPlace, MirPlaceBase, MirProjection,
    MirStatementKind, MirTempId, MirType, MirValue, MirValueKind,
};
use radix_types::{NumericWidth, TypeTable};
use std::collections::{HashMap, HashSet};

mod bits;
mod convert;
mod decimal;
mod math;
mod nested_reduce;
mod ops;
mod packed;
mod pair;
mod record;
mod record_cell;
mod state;
mod store;
mod tensor;
mod term;
mod vector;
pub(super) mod word_bit;

use convert::RoundMode;
#[cfg(test)]
pub(super) use nested_reduce::inline_pure_term_expr;
use ops::{compare_op, exact, int_const, uint_const};
pub(super) use ops::{convert, convert_with};
pub(super) use packed::{PackedExtent, PackedTensor, packed_tensor};
pub(super) use record_cell::{RecordTensor, record_tensor};
pub(super) use state::{Bindings, IndexBounds, LaunchMode, LoweredBody, LoweringFacts};
use state::{
    BodyMode, ConstTrack, KirEmitter, PrivateArrays, ProvenIndexCapture, RecordSlots, ScalarSlots,
    VectorSlots,
};
use store::landing;
pub(super) use store::policy_of;
use tensor::TempAggregate;
pub(super) use term::{Term, TermArg, TermLowering, lower_term};

/// A tensor parameter of the kernel as the body names it.
#[derive(Debug, Clone)]
pub(super) struct Buffer {
    /// The KIR buffer parameter.
    pub name: String,
    /// What one cell is, and how a store into it behaves.
    pub cell: Cell,
    /// The lane count when an element of the tensor is a vector: the buffer
    /// then holds `lanes` consecutive cells per element.
    pub lanes: Option<u8>,
    /// The bit-packed decode facts of a read-only `tensor<uK|iK>` parameter:
    /// the buffer is then the layout's `u32` word buffer and
    /// every read decodes (see `packed`); `None` for every other element.
    pub packed: Option<PackedTensor>,
    /// The byte layout of a read-only packable `tensor<Struct, [...]>`
    /// parameter: the buffer is then a packed byte stream read with
    /// `Expr::PackedLoad` (see `record_cell`); `None` for every other element.
    pub record: Option<RecordTensor>,
}

/// A scalar parameter of the kernel as the body names it.
#[derive(Debug, Clone)]
pub(super) struct ScalarParam {
    pub name: String,
    pub carrier: Carrier,
    /// The scalar type the parameter is declared with.
    pub scalar: ScalarType,
}

/// A storage slot of the body.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Slot {
    Local(MirLocalId),
    Temp(MirTempId),
}

/// A lowered scalar: its expression and the carrier it is in.
#[derive(Debug, Clone)]
struct Val {
    expr: Expr,
    carrier: Carrier,
}

/// Whether a value being stored into a plain integer local slot still needs a
/// range check, or is already known to fit in the slot's type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum RangeCheck {
    Required,
    AlreadyInRange,
}

#[derive(Debug, Clone, Copy)]
#[doc(hidden)]
pub struct ReducedRead {
    pub at: (usize, usize),
    pub scalar: ScalarType,
}

/// A record kernel parameter: the KIR parameter carrying its packed bytes and
/// the scalar fields the body reads from it.
#[derive(Debug, Clone)]
#[doc(hidden)]
pub struct RecordParam {
    pub(super) name: String,
    pub(super) fields: Vec<RecordField>,
}

/// One scalar or vector leaf of a record parameter: `path` is the field chain
/// from the parameter (one symbol per nesting level) and `field` is the leaf's
/// dot-joined name in the KIR record the parameter binds.
#[derive(Debug, Clone)]
pub(super) struct RecordField {
    pub path: Vec<Symbol>,
    pub ty: MirType,
    /// The leaf's name in the KIR record.
    pub field: String,
    pub kind: RecordFieldKind,
}

#[derive(Debug, Clone)]
pub(super) enum RecordFieldKind {
    Scalar {
        carrier: Carrier,
        scalar: ScalarType,
    },
    Vector {
        width: u8,
        elem_ty: MirType,
        elem_carrier: Carrier,
        elem_scalar: ScalarType,
    },
}

/// Immutable environment shared across all lowering phases of a [`Body`].
struct BodyEnv<'a> {
    kernel: &'a LaneKernel<'a>,
    types: &'a TypeTable,
    interner: Option<&'a Interner>,
    bindings: &'a Bindings,
    /// The fault-record slot of each checked run-time site, by the position of
    /// its block and statement.
    checked: HashMap<(usize, usize), u32>,
}

pub(super) struct Body<'a> {
    env: BodyEnv<'a>,
    /// The block and statement position being lowered.
    at: (usize, usize),
    mode: BodyMode<'a>,
    emit: KirEmitter,
    scalars: ScalarSlots,
    records: RecordSlots,
    vectors: VectorSlots,
    pairs: HashMap<Slot, [VarId; 2]>,
    private: PrivateArrays,
    /// Tensor aliases and their backing buffers. Reshapes preserve flat order;
    /// permutation aliases additionally carry physical addressing below.
    /// A view never allocates storage of its own.
    views: HashMap<Slot, Buffer>,
    /// Physical addressing for permutation aliases.
    strided_views: HashMap<Slot, radix_mir::MirStridedView>,
    scratch: Vec<radix_kir::Scratch>,
    consts: ConstTrack,
    facts: LoweringFacts,
    call_stack: Vec<radix_mir::MirFunctionId>,
    loop_stack: Vec<LoopFrame>,
    vector_result: Option<(super::types::VectorShape, Vec<VarId>)>,
    record_result: Option<(MirType, Vec<record::InlineRecordLeaf>)>,
    subgroup_row: Option<(VarId, VarId)>,
}

/// The kernel body for `kernel.function`, with its variable declarations first,
/// and which of its tensor reads the checker proved in range.
///
/// # Errors
///
/// [`LowerError::Unsupported`] naming the first form the lowering does not take.
pub(super) fn lower_body(
    kernel: &LaneKernel<'_>,
    types: &TypeTable,
    interner: Option<&Interner>,
    bindings: &Bindings,
    cpu: bool,
    strict_prefix_group: bool,
    group_axes: Option<u8>,
) -> Result<LoweredBody, LowerError> {
    let function = kernel.function;
    let checked = radix_mir::checked_sites(function, types)
        .iter()
        .zip(kernel.checked_slots)
        .map(|(site, slot)| ((site.block, site.statement), *slot))
        .collect();
    let region = structurize(function)
        .or_else(|_| structurize_duplicating_tails(function))
        .map_err(|error| not_yet(format!("control flow with no structured form: {error:?}")))?;
    let mut body = Body::new_lane(
        kernel,
        types,
        interner,
        bindings,
        checked,
        cpu,
        strict_prefix_group,
        group_axes,
    );
    body.lane_prologue()?;
    body.record_prologue()?;
    body.vector_prologue()?;
    body.region(&region, false)?;
    let (block, proven, _) = body.emit.finish()?;
    Ok(LoweredBody {
        block,
        private_arrays: body.private.arrays,
        scratch: body.scratch,
        facts: body.facts,
        proven: proven.into_output(),
        subgroup_live: body.subgroup_row.map(|(_, live)| live),
    })
}

fn reduced_result_is_narrower(
    types: &TypeTable,
    destination_ty: MirType,
    destination: Carrier,
    fold: ScalarType,
) -> bool {
    match fold {
        ScalarType::F32 => !destination.is_float(),
        ScalarType::F64 => destination != Carrier::F64,
        ScalarType::I64 => plain_int_width(types, destination_ty) != Some(NumericWidth::I64),
        ScalarType::U64 => plain_int_width(types, destination_ty) != Some(NumericWidth::U64),
        _ => true,
    }
}

impl<'a> Body<'a> {
    fn new_lane(
        kernel: &'a LaneKernel<'a>,
        types: &'a TypeTable,
        interner: Option<&'a Interner>,
        bindings: &'a Bindings,
        checked: HashMap<(usize, usize), u32>,
        cpu: bool,
        strict_prefix_group: bool,
        group_axes: Option<u8>,
    ) -> Self {
        Self {
            env: BodyEnv {
                kernel,
                types,
                interner,
                bindings,
                checked,
            },
            at: (0, 0),
            mode: BodyMode::Lane {
                cpu,
                functions: kernel.functions,
                strict_prefix_group,
                group_axes,
            },
            call_stack: vec![kernel.function.id],
            loop_stack: Vec::new(),
            vector_result: None,
            record_result: None,
            subgroup_row: None,
            emit: KirEmitter::new(0, ProvenIndexCapture::enabled_from(u32::MAX)),
            scalars: ScalarSlots::default(),
            records: RecordSlots::default(),
            vectors: VectorSlots::default(),
            pairs: HashMap::new(),
            private: PrivateArrays::new(0),
            views: HashMap::new(),
            strided_views: HashMap::new(),
            scratch: Vec::new(),
            consts: ConstTrack::default(),
            facts: LoweringFacts::default(),
        }
    }

    fn new_term(
        kernel: &'a LaneKernel<'a>,
        types: &'a TypeTable,
        interner: Option<&'a Interner>,
        bindings: &'a Bindings,
        functions: &'a [MirFunction],
        presets: HashMap<MirLocalId, Val>,
        cursor: term::TermCursor,
    ) -> Self {
        Self {
            env: BodyEnv {
                kernel,
                types,
                interner,
                bindings,
                checked: HashMap::new(),
            },
            at: (0, 0),
            mode: BodyMode::TermPrologue {
                functions,
                depth: cursor.depth,
                cpu: cursor.cpu,
            },
            call_stack: cursor.call_stack,
            loop_stack: Vec::new(),
            vector_result: None,
            record_result: None,
            subgroup_row: None,
            emit: KirEmitter::new(cursor.first_var, cursor.proven),
            scalars: ScalarSlots {
                lane_vars: presets,
                ..ScalarSlots::default()
            },
            records: RecordSlots::default(),
            vectors: VectorSlots::default(),
            pairs: HashMap::new(),
            private: PrivateArrays {
                inherited: cursor.inherited_private,
                ..PrivateArrays::new(cursor.first_private)
            },
            views: HashMap::new(),
            strided_views: HashMap::new(),
            scratch: Vec::new(),
            consts: ConstTrack::default(),
            facts: LoweringFacts::default(),
        }
    }

    fn enter_term_body(&mut self, rc: Carrier) -> Result<VarId, LowerError> {
        let result = self.declare_var(rc);
        self.mode = self.mode.enter_term((result, rc))?;
        Ok(result)
    }

    // ---- environment accessors --------------------------------------------------

    fn kernel(&self) -> &'a LaneKernel<'a> {
        self.env.kernel
    }

    fn function(&self) -> &'a MirFunction {
        self.env.kernel.function
    }

    fn types(&self) -> &'a TypeTable {
        self.env.types
    }

    fn interner(&self) -> Option<&'a Interner> {
        self.env.interner
    }

    fn bindings(&self) -> &'a Bindings {
        self.env.bindings
    }

    // ---- emission ---------------------------------------------------------------

    fn push(&mut self, stmt: Stmt) {
        self.emit.push(stmt);
    }

    fn fresh(&mut self) -> VarId {
        self.emit.fresh()
    }

    fn declare_var(&mut self, carrier: Carrier) -> VarId {
        self.emit.declare(carrier)
    }

    /// Keep a checker proof attached to its single-assignment MIR temporary;
    /// simplification leaves that variable in the load/store index.
    fn capture_proven_index_temp(&mut self, projection: &MirProjection, index: &Val) {
        if !self.bindings().policy.bounds.is_unchecked()
            && projection.is_proven_index()
            && index.carrier == Carrier::Int
            && matches!(projection.index_operand(), Some(MirOperand::Temp(_)))
            && let Expr::Var(var) = &index.expr
        {
            self.emit.record_proven_var(*var);
        }
    }

    /// Replace a checker-proven tree index only after recording its original
    /// expression for vectorization and the post-lowering carrier pass.
    fn mark_proven(&mut self, index: Val) -> Result<Val, LowerError> {
        if self.bindings().policy.bounds.is_unchecked()
            || index.carrier != Carrier::Int
            || matches!(&index.expr, Expr::Const(_) | Expr::Var(_))
        {
            return Ok(index);
        }
        let Some(placeholder) = self.emit.reserve_placeholder(index.expr.clone())? else {
            return Ok(index);
        };
        Ok(Val {
            expr: Expr::Var(placeholder),
            carrier: index.carrier,
        })
    }

    /// Bind `value` once and return the variable's value (a constant or a
    /// variable is returned as it is).
    fn bind(&mut self, value: Val) -> Val {
        if matches!(value.expr, Expr::Const(_) | Expr::Var(_)) {
            return value;
        }
        let var = self.fresh();
        self.push(Stmt::Let {
            var,
            value: value.expr,
        });
        Val {
            expr: Expr::Var(var),
            carrier: value.carrier,
        }
    }

    fn nested(
        &mut self,
        f: impl FnOnce(&mut Self) -> Result<(), LowerError>,
    ) -> Result<Block, LowerError> {
        let saved_const_scalars = self.consts.scalars.clone();
        self.emit.enter_block();
        let result = f(self);
        let block = self.emit.exit_block()?;
        self.consts.scalars = saved_const_scalars;
        result?;
        Ok(block)
    }

    /// `if condition { fault }`.
    fn fault_if(&mut self, condition: Expr) {
        self.fault_with(condition, FAULT_FATAL_ARITHMETIC, None);
    }

    /// `if condition { fault(code, detail) }`.
    fn fault_with(&mut self, condition: Expr, code: u32, detail: Option<Expr>) {
        let fault = vec![Stmt::Fault(FaultRecord { code, detail })];
        self.push(Stmt::If {
            cond: condition,
            then_block: fault,
            else_block: Vec::new(),
        });
    }

    // ---- the lane ---------------------------------------------------------------

    /// Bind the lane builtins: the global X lane is the grid position, Y and Z
    /// are zero (the grid is one-dimensional).
    ///
    /// A spanned launch gives the grid position through the window: the lane
    /// is the window's `first` plus the invocation's own position, and an
    /// invocation whose lane is at or past the window's `end` belongs to the
    /// next partition and does nothing here (see [`radix_kir::Expr::RangeOf`]).
    fn lane_prologue(&mut self) -> Result<(), LowerError> {
        // Widened before the product: a launch of more than 2^32 lanes must
        // not wrap in 32 bits.
        let wide = |value| convert(value, ScalarType::U64);
        let position =
            if let Some((_, subgroup_width, rows_per_group)) =
                self.bindings().launch.mode.subgroup_schedule()
            {
                let cpu = self.mode.is_cpu_lane();
                let outer_count =
                    self.bindings().launch.outer_count.clone().ok_or_else(|| {
                        internal("a subgroup group launch without an outer count")
                    })?;
                let outer_total = nested_reduce::size_to_u64_expr(&outer_count, cpu)?;
                let raw_row_expr = nested_reduce::stage_add(
                    nested_reduce::stage_mul(
                        wide(expr::group_x()),
                        expr::lit_u64(u64::from(rows_per_group)),
                        cpu,
                    ),
                    wide(expr::div(expr::thread_x(), expr::lit_u32(subgroup_width))),
                    cpu,
                );
                let raw_row = self.bind(Val {
                    expr: raw_row_expr,
                    carrier: Carrier::UInt,
                });
                let live = self.bind(Val {
                    expr: expr::lt(raw_row.expr.clone(), outer_total),
                    carrier: Carrier::Bool,
                });
                let row = self.bind(Val {
                    expr: expr::select(live.expr.clone(), raw_row.expr, expr::lit_u64(0)),
                    carrier: Carrier::UInt,
                });
                if let (Expr::Var(row_var), Expr::Var(live_var)) = (&row.expr, &live.expr) {
                    self.subgroup_row = Some((*row_var, *live_var));
                }
                row
            } else if self.bindings().launch.mode.is_cooperative() {
                Val {
                    expr: wide(expr::group_x()),
                    carrier: Carrier::UInt,
                }
            } else {
                Val {
                    expr: expr::add(
                        expr::mul(wide(expr::group_x()), wide(expr::group_size_x())),
                        wide(expr::thread_x()),
                    ),
                    carrier: Carrier::UInt,
                }
            };
        let windowed = self
            .bindings()
            .launch
            .mode
            .window_name()
            .map(str::to_owned)
            .map(|window| self.emit_window_guard(&window, &position));
        let mut lanes: Vec<_> = self.bindings().params.lanes.iter().collect();
        lanes.sort_by_key(|(local, _)| local.0);
        for (local, builtin) in lanes {
            let val = match builtin {
                MirKernelBuiltin::GlobalInvocationX => match &windowed {
                    Some(lane) => lane.clone(),
                    None => self.bind(position.clone()),
                },
                MirKernelBuiltin::GlobalInvocationY | MirKernelBuiltin::GlobalInvocationZ => self
                    .bind(Val {
                        expr: convert(int_const(0), ScalarType::U64),
                        carrier: Carrier::UInt,
                    }),
                other => return Err(not_yet(format!("the kernel builtin {other:?}"))),
            };
            self.scalars.lane_vars.insert(*local, val);
        }
        Ok(())
    }

    fn emit_window_guard(&mut self, window: &str, position: &Val) -> Val {
        let word = |lane| convert(expr::extract(expr::range_of(window), lane), ScalarType::U64);
        let first = self.bind(Val {
            expr: word(0),
            carrier: Carrier::UInt,
        });
        let end = self.bind(Val {
            expr: word(1),
            carrier: Carrier::UInt,
        });
        let position = self.bind(position.clone());
        let lane = self.bind(Val {
            expr: expr::add(first.expr, position.expr),
            carrier: Carrier::UInt,
        });
        self.push(Stmt::If {
            cond: expr::ge(lane.expr.clone(), end.expr),
            then_block: vec![Stmt::Return],
            else_block: Vec::new(),
        });
        lane
    }

    // ---- regions & statements ---------------------------------------------------

    /// Lower `region`. `tail` is whether control that leaves it reaches the
    /// top of the innermost loop (a `Continue` there is the loop's own back edge).
    fn region(&mut self, region: &Region, tail: bool) -> Result<(), LowerError> {
        match region {
            Region::Seq(items) => {
                for (index, item) in items.iter().enumerate() {
                    self.region(item, tail && index + 1 == items.len())?;
                }
                Ok(())
            }
            Region::Block(id) => self.block(*id),
            Region::If {
                cond,
                then_region,
                else_region,
            } => {
                let cond = self.operand(cond, Some(Carrier::Bool))?;
                if cond.carrier != Carrier::Bool {
                    return Err(internal("a branch on a value that is not a flag"));
                }
                let before_zeros = self.scalars.zero_initialized.clone();
                let then_block = self.nested(|this| this.region(then_region, tail))?;
                let then_zeros =
                    std::mem::replace(&mut self.scalars.zero_initialized, before_zeros);
                let else_block = self.nested(|this| this.region(else_region, tail))?;
                self.scalars
                    .zero_initialized
                    .retain(|local| then_zeros.contains(local));
                self.push(Stmt::If {
                    cond: cond.expr,
                    then_block,
                    else_block,
                });
                Ok(())
            }
            Region::Return(None) => {
                self.push(Stmt::Return);
                Ok(())
            }
            // A kernel entry has no return target unless the one-lane launch
            // bound its returned value's output buffer; `redde` there stores the
            // value into the cell and ends the lane.
            Region::Return(Some(value)) => {
                let Some(target) = self.bindings().return_target.clone() else {
                    return Err(impossible("a kernel that returns a value"));
                };
                let value = self.operand(value, Some(target.cell.carrier))?;
                let stored = self.cell_store_value(&target.cell, value)?;
                self.push_buffer_store(&target, expr::lit_u32(0), stored)?;
                self.push(Stmt::Return);
                Ok(())
            }
            Region::Fault(ordinal) => {
                let slot = self.throw_slot(*ordinal)?;
                self.push(Stmt::Fault(FaultRecord {
                    code: slot,
                    detail: None,
                }));
                Ok(())
            }
            // Control that reaches an unreachable terminator ends the lane as a
            // fatal arithmetic fault, like the runner's.
            Region::Unreachable => {
                self.push(Stmt::Fault(FaultRecord {
                    code: FAULT_FATAL_ARITHMETIC,
                    detail: None,
                }));
                Ok(())
            }
            Region::Loop { body } => {
                if matches!(
                    self.mode,
                    BodyMode::Lane {
                        strict_prefix_group: true,
                        ..
                    }
                ) {
                    if self.try_group_counted_for(body)? {
                        return Ok(());
                    }
                    return Err(not_yet(
                        "a prefix thread group body containing a loop that is not a counted row pass",
                    ));
                }
                self.lower_loop(body)
            }
            Region::Break => {
                let frame = self
                    .loop_stack
                    .last()
                    .copied()
                    .ok_or_else(|| internal("a loop break outside any loop"))?;
                if frame.wrapped {
                    let var = frame
                        .exit_state
                        .ok_or_else(|| internal("a wrapped loop break with no exit state"))?;
                    self.push(Stmt::Assign {
                        var,
                        value: expr::lit_u64(break_code(frame.id)),
                    });
                }
                self.push(Stmt::Break);
                Ok(())
            }
            Region::Continue if tail => Ok(()),
            Region::Continue => {
                let frame = self
                    .loop_stack
                    .last()
                    .copied()
                    .ok_or_else(|| internal("a loop continue outside any loop"))?;
                if !frame.wrapped {
                    return Err(internal("a non-tail continue in an unwrapped loop"));
                }
                self.push(Stmt::Break);
                Ok(())
            }
            Region::BreakOuter(depth) => self.emit_outer_loop_jump(*depth, false),
            Region::ContinueOuter(depth) => self.emit_outer_loop_jump(*depth, true),
        }
    }

    fn lower_loop(&mut self, body: &Region) -> Result<(), LowerError> {
        let mut scan = LoopScan::default();
        scan_loop_body(body, 0, true, &mut scan);
        let inherited = self.loop_stack.last().and_then(|frame| frame.exit_state);
        if !scan.needs_wrapper() && !scan.needs_exit_state() {
            let id = self.loop_stack.last().map_or(0, |frame| frame.id + 1);
            self.loop_stack.push(LoopFrame {
                id,
                exit_state: inherited,
                wrapped: false,
                targeted_by_inner_break: false,
                max_escape: 0,
            });
            let block = self.nested(|this| this.region(body, true));
            self.loop_stack.pop();
            self.push(Stmt::Loop { body: block? });
            return Ok(());
        }

        let (exit_state, id) = if scan.needs_exit_state() {
            if let Some(var) = inherited {
                let id = self.loop_stack.last().map_or(0, |frame| frame.id + 1);
                (Some(var), id)
            } else {
                let var = self.declare_var(Carrier::UInt);
                self.push(Stmt::Assign {
                    var,
                    value: expr::lit_u64(0),
                });
                (Some(var), 0)
            }
        } else {
            (
                inherited,
                self.loop_stack.last().map_or(0, |frame| frame.id + 1),
            )
        };

        let wrapped = scan.needs_wrapper();
        let frame = LoopFrame {
            id,
            exit_state,
            wrapped,
            targeted_by_inner_break: scan.targeted_by_inner_break,
            max_escape: scan.max_escape,
        };
        self.loop_stack.push(frame);
        let body_result = self.nested(|this| this.region(body, true));
        self.loop_stack.pop();
        let mut inner_block = body_result?;

        if wrapped {
            if !matches!(
                inner_block.last(),
                Some(Stmt::Break | Stmt::Return | Stmt::Fault(_))
            ) {
                inner_block.push(Stmt::Break);
            }
            let mut outer_body = vec![Stmt::Loop { body: inner_block }];
            if let Some(var) = exit_state {
                Self::push_post_wrapper_dispatch(&mut outer_body, var, frame, scan);
            }
            self.push(Stmt::Loop { body: outer_body });
        } else {
            self.push(Stmt::Loop { body: inner_block });
        }

        if scan.max_escape > 0
            && let Some(parent) = self.loop_stack.last().copied()
            && let Some(var) = parent.exit_state
        {
            self.push_parent_exit_dispatch(var, parent);
        }
        Ok(())
    }

    fn emit_outer_loop_jump(&mut self, depth: usize, is_continue: bool) -> Result<(), LowerError> {
        let target_index = self
            .loop_stack
            .len()
            .checked_sub(depth + 1)
            .ok_or_else(|| internal("multi-level loop exit exceeds enclosing loop depth"))?;
        let target = self.loop_stack[target_index];
        let var = target
            .exit_state
            .ok_or_else(|| internal("multi-level loop exit target has no exit state"))?;
        let code = if is_continue {
            continue_code(target.id)
        } else {
            break_code(target.id)
        };
        self.push(Stmt::Assign {
            var,
            value: expr::lit_u64(code),
        });
        self.push(Stmt::Break);
        Ok(())
    }

    fn push_post_wrapper_dispatch(
        out: &mut Vec<Stmt>,
        var: VarId,
        frame: LoopFrame,
        scan: LoopScan,
    ) {
        let mut else_block = Vec::new();
        if scan.max_escape > 0 {
            else_block.push(Stmt::If {
                cond: expr::ne(Expr::Var(var), expr::lit_u64(0)),
                then_block: vec![Stmt::Break],
                else_block: Vec::new(),
            });
        }
        if scan.targeted_by_inner_continue {
            else_block = vec![Stmt::If {
                cond: expr::eq(Expr::Var(var), expr::lit_u64(continue_code(frame.id))),
                then_block: vec![Stmt::Assign {
                    var,
                    value: expr::lit_u64(0),
                }],
                else_block,
            }];
        }
        if scan.has_break || scan.targeted_by_inner_break {
            else_block = vec![Stmt::If {
                cond: expr::eq(Expr::Var(var), expr::lit_u64(break_code(frame.id))),
                then_block: vec![
                    Stmt::Assign {
                        var,
                        value: expr::lit_u64(0),
                    },
                    Stmt::Break,
                ],
                else_block,
            }];
        }
        out.extend(else_block);
    }

    fn push_parent_exit_dispatch(&mut self, var: VarId, parent: LoopFrame) {
        if parent.wrapped {
            self.push(Stmt::If {
                cond: expr::ne(Expr::Var(var), expr::lit_u64(0)),
                then_block: vec![Stmt::Break],
                else_block: Vec::new(),
            });
            return;
        }
        let mut else_block = Vec::new();
        if parent.max_escape > 0 {
            else_block.push(Stmt::If {
                cond: expr::ne(Expr::Var(var), expr::lit_u64(0)),
                then_block: vec![Stmt::Break],
                else_block: Vec::new(),
            });
        }
        if parent.targeted_by_inner_break {
            else_block = vec![Stmt::If {
                cond: expr::eq(Expr::Var(var), expr::lit_u64(break_code(parent.id))),
                then_block: vec![
                    Stmt::Assign {
                        var,
                        value: expr::lit_u64(0),
                    },
                    Stmt::Break,
                ],
                else_block,
            }];
        }
        for stmt in else_block {
            self.push(stmt);
        }
    }

    fn try_group_counted_for(&mut self, loop_body: &Region) -> Result<bool, LowerError> {
        let Region::Seq(items) = loop_body else {
            return Ok(false);
        };
        let [
            Region::Block(header_id),
            Region::If {
                cond,
                then_region,
                else_region,
            },
        ] = items.as_slice()
        else {
            return Ok(false);
        };
        let is_break = |r: &Region| match r {
            Region::Break => true,
            Region::Seq(v) => matches!(v.as_slice(), [Region::Break]),
            _ => false,
        };
        if !is_break(else_region) {
            return Ok(false);
        }
        let MirOperand::Temp(cond_temp) = cond else {
            return Ok(false);
        };
        let function = self.function();
        let Some(header_block) = function.block_by_id(*header_id) else {
            return Ok(false);
        };
        let Some((counter_local, bound_op)) =
            header_block
                .statements
                .iter()
                .find_map(|stmt| match &stmt.kind {
                    MirStatementKind::Assign {
                        place:
                            MirPlace {
                                base: MirPlaceBase::Temp(t),
                                projections,
                            },
                        value:
                            MirValue {
                                kind:
                                    MirValueKind::Binary {
                                        op: radix_mir::MirBinOp::Lt,
                                        lhs:
                                            MirOperand::Place(MirPlace {
                                                base: MirPlaceBase::Local(counter_local),
                                                projections: lp,
                                            }),
                                        rhs: bound_op,
                                    },
                                ..
                            },
                    } if *t == *cond_temp && projections.is_empty() && lp.is_empty() => {
                        Some((*counter_local, bound_op.clone()))
                    }
                    _ => None,
                })
        else {
            return Ok(false);
        };
        if !self.scalars.zero_initialized.contains(&counter_local) {
            return Ok(false);
        }
        let Region::Seq(then_items) = &**then_region else {
            return Ok(false);
        };
        let without_continue = match then_items.split_last() {
            Some((Region::Continue, rest)) => rest,
            _ => then_items.as_slice(),
        };
        let Some((Region::Block(latch_id), body_regions)) = without_continue.split_last() else {
            return Ok(false);
        };
        // A counted row pass lowers to `Stmt::For` followed by a workgroup
        // `Stmt::Barrier`: refuse multi-level exits targeting or escaping the
        // pass so no divergent thread skips the barrier, and treat a direct
        // `Break` or header-jumping `Continue` (bypassing `latch_id`) as not a
        // counted row pass.
        let mut body_scan = LoopScan::default();
        for region in body_regions {
            scan_loop_body(region, 0, false, &mut body_scan);
        }
        if body_scan.targeted_by_inner_break
            || body_scan.targeted_by_inner_continue
            || body_scan.max_escape > 0
        {
            return Err(not_yet("a thread group pass with a multi-level loop exit"));
        }
        if body_scan.has_break || body_scan.has_non_tail_continue {
            return Ok(false);
        }
        let Some(latch_block) = function.block_by_id(*latch_id) else {
            return Ok(false);
        };
        let [stride_stmt, assign_stmt] = latch_block.statements.as_slice() else {
            return Ok(false);
        };
        let MirStatementKind::Assign {
            place:
                MirPlace {
                    base: MirPlaceBase::Temp(stride_temp),
                    projections: sp,
                },
            value:
                MirValue {
                    kind:
                        MirValueKind::Binary {
                            op: radix_mir::MirBinOp::Add,
                            lhs:
                                MirOperand::Place(MirPlace {
                                    base: MirPlaceBase::Local(c),
                                    projections: lp,
                                }),
                            rhs: MirOperand::Constant(MirConstant::Int(1)),
                        },
                    ..
                },
        } = &stride_stmt.kind
        else {
            return Ok(false);
        };
        if *c != counter_local || !sp.is_empty() || !lp.is_empty() {
            return Ok(false);
        }
        let MirStatementKind::Assign {
            place:
                MirPlace {
                    base: MirPlaceBase::Local(assigned_local),
                    projections: ap,
                },
            value:
                MirValue {
                    kind: MirValueKind::Operand(MirOperand::Temp(t)),
                    ..
                },
        } = &assign_stmt.kind
        else {
            return Ok(false);
        };
        if *assigned_local != counter_local || !ap.is_empty() || *t != *stride_temp {
            return Ok(false);
        }

        let to_val = self.operand(&bound_op, None)?;
        let var = self.emit.fresh();
        // The locals the row body declared before the pass. The pass's own
        // binders (`at [j]`, `let v`) and anything declared inside it are
        // scoped to the pass, so each thread may hold its own; a local of the
        // row body is the row's.
        let row_locals = self
            .scalars
            .slots
            .keys()
            .filter_map(|slot| match slot {
                Slot::Local(local) => Some(*local),
                _ => None,
            })
            .collect::<HashSet<_>>();
        let prev_slot = self
            .scalars
            .slots
            .insert(Slot::Local(counter_local), (var, to_val.carrier));
        let for_body = self.nested(|this| {
            for region in body_regions {
                this.region(region, false)?;
            }
            Ok(())
        });
        match prev_slot {
            Some(val) => {
                self.scalars.slots.insert(Slot::Local(counter_local), val);
            }
            None => {
                self.scalars.slots.remove(&Slot::Local(counter_local));
            }
        }
        let for_body = for_body?;
        self.scalars.zero_initialized.remove(&counter_local);
        let strided = matches!(&self.mode, BodyMode::Lane { cpu: false, .. });
        if strided && pass_can_leave(&for_body) {
            return Err(not_yet(
                "a thread group pass whose body can fault, return or break on the device",
            ));
        }
        // Each thread runs its own cells only, so a local the pass reassigns
        // would end holding one thread's cells rather than the row's.
        if strided && pass_reassigns(&for_body, &self.scalars.slots, &row_locals) {
            return Err(not_yet(
                "a thread group pass that reassigns a local of the body on the device",
            ));
        }
        // A GPU workgroup splits the row's cells by its stride: thread `t` takes the
        // cells `t, t + G, ...`, so each store lands from one thread and needs no
        // thread-0 guard. A barrier after the pass hands the stored cells to the
        // next fold or pass of the body. Cranelift runs one thread per group, so
        // its pass stays serial from zero and barrier-free.
        let from = if strided {
            convert(expr::thread_x(), to_val.carrier.scalar())
        } else {
            Expr::u32(0)
        };
        let step = if strided {
            radix_kir::Size::lit(u64::from(crate::kernel_plan::GRID_REDUCE_WORKGROUP))
        } else {
            radix_kir::Size::lit(1)
        };
        self.push(Stmt::For {
            var,
            from,
            to: to_val.expr,
            step,
            law: None,
            body: for_body,
        });
        if strided {
            self.push(Stmt::Barrier);
        }
        Ok(true)
    }

    fn block(&mut self, id: MirBlockId) -> Result<(), LowerError> {
        let function = self.function();
        let block = function
            .block_by_id(id)
            .ok_or_else(|| internal("a region naming a block the function lacks"))?;
        let position = function
            .blocks
            .iter()
            .position(|candidate| candidate.id == id)
            .ok_or_else(|| internal("a region naming a block the function lacks"))?;
        for (index, statement) in block.statements.iter().enumerate() {
            self.at = (position, index);
            self.statement(&statement.kind)?;
        }
        Ok(())
    }

    /// The fault-record slot a constant-text throw reports: the first
    /// recoverable site whose text is the thrown text.
    fn throw_slot(&self, ordinal: u32) -> Result<u32, LowerError> {
        let sites = radix_mir::throw_sites(self.function(), self.types())
            .ok_or_else(|| internal("a kernel throw with no constant text"))?;
        let site = usize::try_from(ordinal)
            .ok()
            .and_then(|ordinal| sites.get(ordinal))
            .ok_or_else(|| internal("a throw the fault record does not list"))?;
        let interner = self
            .interner()
            .ok_or_else(|| internal("a throw with no interner to read its text"))?;
        let text = interner.resolve(site.text);
        self.kernel()
            .recoverable
            .iter()
            .find(|(_, site_text)| site_text == text)
            .map(|(slot, _)| *slot)
            .ok_or_else(|| internal("a throw with no recoverable fault site"))
    }

    /// Whether `place ← value` only supplies the constant text of a throw: a
    /// throw whose message is held in a slot written once, by a literal (the
    /// form a throw takes when its function is inlined into a kernel). The
    /// throw reports its site through the fault record, so the text itself
    /// is never a value of the lane.
    fn supplies_throw_text(&self, place: &MirPlace, value: &MirValue) -> bool {
        if !place.projections.is_empty()
            || !matches!(
                &value.kind,
                MirValueKind::Operand(MirOperand::Constant(
                    MirConstant::String(_) | MirConstant::Ascii(_)
                ))
            )
        {
            return false;
        }
        radix_mir::throw_sites(self.function(), self.types()).is_some_and(|sites| {
            sites
                .iter()
                .any(|site| site.slot.as_ref() == Some(&place.base))
        })
    }

    /// The fault-record slot of the checked site at the statement being lowered.
    fn checked_slot(&self, form: &'static str) -> Result<u32, LowerError> {
        self.env
            .checked
            .get(&self.at)
            .copied()
            .ok_or_else(|| internal(format!("{form} with no fault site")))
    }

    /// The fault-record slot at the current statement, falling back to the
    /// generic fatal arithmetic fault when the site is unchecked.
    fn checked_code_or_arithmetic(&self) -> u32 {
        self.env
            .checked
            .get(&self.at)
            .copied()
            .unwrap_or(FAULT_FATAL_ARITHMETIC)
    }

    fn statement(&mut self, kind: &MirStatementKind) -> Result<(), LowerError> {
        match kind {
            MirStatementKind::Assign { place, value } => {
                self.assign(place, value)?;
                if let MirPlaceBase::Local(local) = place.base
                    && place.projections.is_empty()
                {
                    if matches!(
                        value.kind,
                        MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(0)))
                    ) {
                        self.scalars.zero_initialized.insert(local);
                    } else {
                        self.scalars.zero_initialized.remove(&local);
                    }
                }
                Ok(())
            }
            MirStatementKind::RuntimeCall { destination, call } => {
                if let Some(place) = destination
                    && let MirPlaceBase::Local(local) = place.base
                    && place.projections.is_empty()
                {
                    self.scalars.zero_initialized.remove(&local);
                }
                self.lower_runtime_call_stmt(destination.as_ref(), call)
            }
            MirStatementKind::Call {
                destination,
                callee,
                args,
            } => {
                if let Some(place) = destination
                    && let MirPlaceBase::Local(local) = place.base
                    && place.projections.is_empty()
                {
                    self.scalars.zero_initialized.remove(&local);
                }
                self.inline_call(destination.as_ref(), callee, args)
            }
            MirStatementKind::Construct {
                destination,
                aggregate,
            } => {
                if let MirPlaceBase::Local(local) = destination.base
                    && destination.projections.is_empty()
                {
                    self.scalars.zero_initialized.remove(&local);
                }
                self.lower_construct_stmt(destination, aggregate)
            }
        }
    }

    fn lower_runtime_call_stmt(
        &mut self,
        destination: Option<&MirPlace>,
        call: &radix_mir::MirRuntimeCall,
    ) -> Result<(), LowerError> {
        if let (Some(reduced), MirIntrinsic::ThreadReduce(_)) =
            (self.bindings().launch.reduced_read, &call.intrinsic)
            && self.at == reduced.at
        {
            return self.lower_grid_reduced_read(destination, reduced);
        }
        if let MirIntrinsic::ThreadReduce(reduction) = &call.intrinsic
            && reduction.form == MirFilumForm::Nested
            && (self.kernel().nested_workgroup.is_some()
                || matches!(
                    self.mode,
                    BodyMode::Lane {
                        strict_prefix_group: true,
                        ..
                    }
                ))
        {
            let destination =
                destination.ok_or_else(|| internal("a nested reduction with no destination"))?;
            return self.nested_reduce(destination, reduction, &call.args, self.mode.is_cpu_lane());
        }
        self.runtime_call(destination, call)
    }

    fn lower_grid_reduced_read(
        &mut self,
        destination: Option<&MirPlace>,
        reduced: ReducedRead,
    ) -> Result<(), LowerError> {
        let destination =
            destination.ok_or_else(|| not_yet("a grid reduction result with no destination"))?;
        let (_, ty) = self.slot_of(destination)?;
        let destination_carrier = carrier(self.types(), ty)?;
        let fold_carrier = match reduced.scalar {
            ScalarType::F32 => Carrier::F32,
            ScalarType::F64 => Carrier::F64,
            ScalarType::I64 => Carrier::Int,
            ScalarType::U64 => Carrier::UInt,
            _ => return Err(internal("a grid fold with a non-fold scalar")),
        };
        if reduced_result_is_narrower(self.types(), ty, destination_carrier, reduced.scalar) {
            return Err(not_yet("a grid reduction result narrower than its fold"));
        }
        let value = Val {
            expr: expr::load(expr::scratch_at("grid_reduced", expr::lit_u32(0))),
            carrier: fold_carrier,
        };
        let value = self.coerce(value, destination_carrier)?;
        self.store_place(
            destination,
            Val {
                expr: value,
                carrier: destination_carrier,
            },
            RangeCheck::AlreadyInRange,
        )
    }

    fn lower_construct_stmt(
        &mut self,
        destination: &MirPlace,
        aggregate: &MirAggregate,
    ) -> Result<(), LowerError> {
        if self.pair_member_type(aggregate.ty).is_some() {
            return self.construct_pair(destination, aggregate);
        }
        if vector_shape(self.types(), aggregate.ty).is_some() {
            return self.construct_vector(destination, aggregate);
        }
        if self.is_tensor(aggregate.ty) {
            return self.construct_tensor(destination, aggregate);
        }
        if matches!(aggregate.kind, MirAggregateKind::Array)
            && destination.projections.is_empty()
            && let MirPlaceBase::Temp(temp) = destination.base
        {
            let entry = match self.try_extract_const_array(aggregate) {
                Some((cell, values)) => TempAggregate::ConstArray {
                    ty: aggregate.ty,
                    cell,
                    values,
                },
                // A literal-capacity bounded list with runtime elements keeps
                // its values for the whole-array assign to spill; every
                // other non-constant aggregate stays a dead array.
                None => match self.try_retain_operand_array(aggregate) {
                    Some((cell, items)) => {
                        let mut values = Vec::with_capacity(items.len());
                        for item in &items {
                            let value = self.operand(item, Some(cell.carrier))?;
                            values.push(self.snapshot(value));
                        }
                        TempAggregate::Operands {
                            ty: aggregate.ty,
                            cell,
                            items: values,
                        }
                    }
                    None => TempAggregate::DeadArray,
                },
            };
            self.consts.temp_aggregates.insert(temp, entry);
            return Ok(());
        }
        if self.has_record_view(destination) {
            return Err(not_yet(
                "a record local holding both a tensor cell view and a local record",
            ));
        }
        self.construct(destination, aggregate)
    }

    // ---- slots ------------------------------------------------------------------

    fn slot_of(&self, place: &MirPlace) -> Result<(Slot, MirType), LowerError> {
        match place.base {
            MirPlaceBase::Local(local) => {
                // A parameter is a local the function declares too: a tensor
                // parameter's cell is read and stored through its place.
                let ty = radix_mir::local_ty::local_ty(self.function(), local)
                    .ok_or_else(|| internal("a local the function does not declare"))?;
                Ok((Slot::Local(local), ty))
            }
            MirPlaceBase::Temp(temp) => {
                let ty = self
                    .function()
                    .temp_ty(temp)
                    .ok_or_else(|| internal("a temporary the function does not declare"))?;
                Ok((Slot::Temp(temp), ty))
            }
        }
    }

    /// The variable of a slot, declared on first use.
    fn slot(&mut self, slot: Slot, ty: MirType) -> Result<(VarId, Carrier), LowerError> {
        if let Some(found) = self.scalars.slots.get(&slot) {
            return Ok(*found);
        }
        let mut carrier = carrier(self.types(), ty)?;
        // A `d64` temporary is an intermediate: it stays wide until a store.
        if carrier == Carrier::D64 && matches!(slot, Slot::Temp(_)) {
            carrier = Carrier::Wide;
        }
        let var = self.declare_var(carrier);
        self.scalars.slots.insert(slot, (var, carrier));
        Ok((var, carrier))
    }
}

/// Summary of non-trivial control flow inside one `Region::Loop` body.
#[derive(Debug, Default, Clone, Copy)]
struct LoopScan {
    has_break: bool,
    has_non_tail_continue: bool,
    targeted_by_inner_break: bool,
    targeted_by_inner_continue: bool,
    max_escape: usize,
}

impl LoopScan {
    fn needs_wrapper(self) -> bool {
        self.has_non_tail_continue || self.targeted_by_inner_continue
    }

    fn needs_exit_state(self) -> bool {
        self.targeted_by_inner_break
            || self.targeted_by_inner_continue
            || self.max_escape > 0
            || (self.has_non_tail_continue && self.has_break)
    }
}

/// Active loop lowering state on [`Body::loop_stack`].
#[derive(Debug, Clone, Copy)]
struct LoopFrame {
    id: u64,
    exit_state: Option<VarId>,
    wrapped: bool,
    targeted_by_inner_break: bool,
    max_escape: usize,
}

fn break_code(id: u64) -> u64 {
    2 * id + 1
}

fn continue_code(id: u64) -> u64 {
    2 * id + 2
}

fn scan_loop_body(region: &Region, depth: usize, tail: bool, out: &mut LoopScan) {
    match region {
        Region::Seq(items) => {
            for (index, item) in items.iter().enumerate() {
                scan_loop_body(item, depth, tail && index + 1 == items.len(), out);
            }
        }
        Region::If {
            then_region,
            else_region,
            ..
        } => {
            scan_loop_body(then_region, depth, tail, out);
            scan_loop_body(else_region, depth, tail, out);
        }
        Region::Loop { body } => scan_loop_body(body, depth + 1, true, out),
        Region::Break if depth == 0 => out.has_break = true,
        Region::Continue if depth == 0 && !tail => out.has_non_tail_continue = true,
        Region::BreakOuter(d) => {
            if *d == depth {
                out.targeted_by_inner_break = true;
            } else if *d > depth {
                out.max_escape = out.max_escape.max(*d - depth);
            }
        }
        Region::ContinueOuter(d) => {
            if *d == depth {
                out.targeted_by_inner_continue = true;
            } else if *d > depth {
                out.max_escape = out.max_escape.max(*d - depth);
            }
        }
        Region::Block(_)
        | Region::Return(_)
        | Region::Fault(_)
        | Region::Unreachable
        | Region::Break
        | Region::Continue => {}
    }
}

/// Whether a workgroup-strided pass holds a statement that can take a thread
/// out of it for good: a fault, a return, a trapping store, or a break (each
/// thread would stop at its own cell). Such a thread never reaches the pass's
/// barrier, so the pass stays refused until its body cannot leave.
fn pass_can_leave(block: &[Stmt]) -> bool {
    block.iter().any(|statement| match statement {
        Stmt::Fault(_) | Stmt::Return | Stmt::Break => true,
        Stmt::Store {
            policy: radix_kir::ir::StorePolicy::Trapping,
            ..
        } => true,
        Stmt::If {
            then_block,
            else_block,
            ..
        } => pass_can_leave(then_block) || pass_can_leave(else_block),
        Stmt::For { body, .. } | Stmt::Loop { body } => pass_can_leave(body),
        _ => false,
    })
}

/// Whether a workgroup-strided pass reassigns a local the row body declared
/// before it (`row_locals`): its value would then be one thread's, not the
/// row's. A local the pass itself declares is scoped to the pass.
fn pass_reassigns(
    block: &[Stmt],
    slots: &HashMap<Slot, (VarId, Carrier)>,
    row_locals: &HashSet<MirLocalId>,
) -> bool {
    let is_row_local = |var: &VarId| {
        slots.iter().any(|(slot, (assigned, _))| {
            assigned == var && matches!(slot, Slot::Local(local) if row_locals.contains(local))
        })
    };
    block.iter().any(|statement| match statement {
        Stmt::Assign { var, .. } => is_row_local(&var),
        Stmt::If {
            then_block,
            else_block,
            ..
        } => {
            pass_reassigns(then_block, slots, row_locals)
                || pass_reassigns(else_block, slots, row_locals)
        }
        Stmt::For { body, .. } | Stmt::Loop { body } => pass_reassigns(body, slots, row_locals),
        _ => false,
    })
}

#[cfg(test)]
#[path = "body_loop_test.rs"]
mod loop_tests;

#[cfg(test)]
#[path = "body_proof_test.rs"]
mod proof_tests;

#[cfg(test)]
#[path = "body_test.rs"]
mod tests;
