//! Explicit lowering state types and pure emitter state machine for user lane
//! kernel bodies.
//!
//! This module owns the parameter-binding shapes (`Bindings`, `IndexBounds`,
//! `LaunchMode`), the pure KIR emission state machine (`BlockStack`,
//! `ProvenIndexCapture`, `KirEmitter`), and the per-domain slot/fact tables
//! carried by [`super::Body`]. Keeping illegal state combinations
//! unrepresentable here lets the emitter and scoping invariants be verified
//! directly by a bounded model check in `body_proof_test.rs`.

use super::record_cell::RecordView;
use super::tensor::{PrivateTensor, TempAggregate};
use super::{Buffer, RecordParam, ReducedRead, ScalarParam, Slot, Val};
use crate::LowerError;
use crate::lane::types::{Carrier, internal};
use crate::lane::vectorize::ReadFacts;
use radix_kir::ir::{ArithOp, Constant, StorePolicy};
use radix_kir::param::AlignFact;
use radix_kir::program::PrivateArray;
use radix_kir::{Block, Expr, ScalarType, Size, Stmt, VarId};
use radix_lexer::Symbol;
use radix_mir::{
    MirFunction, MirKernelBuiltin, MirLocalId, MirPlace, MirPlaceBase, MirProjection, MirTempId,
    MirType, MirValueId,
};
use std::collections::{HashMap, HashSet};

/// How buffer bounds checks are enforced for a lowered body.
///
/// The three variants replace the former `(counts: Option<...>, unchecked_indexing: bool)`
/// pair, making the impossible `(None, true)` state unrepresentable.
#[derive(Debug, Clone)]
pub(in crate::lane) enum IndexBounds {
    /// The printer checks every access against its bound buffer length (Cranelift unsafe).
    Printer,
    /// The body checks unproven accesses against each buffer's element count expression.
    Checked(HashMap<String, Expr>),
    /// The unsafe GPU tier omits bounds checks while preserving GPU target semantics.
    Unchecked,
}

impl IndexBounds {
    /// Whether the target uses body-side count semantics (true for GPU targets and
    /// safe-tier Cranelift; false for Cranelift printer-checked mode).
    pub(super) fn has_body_counts(&self) -> bool {
        !matches!(self, Self::Printer)
    }

    /// Whether the body emits explicit bounds checks for unproven indices.
    pub(super) fn emits_checks(&self) -> bool {
        matches!(self, Self::Checked(_))
    }

    /// Whether the unsafe tier asserts every index is in range.
    pub(super) fn is_unchecked(&self) -> bool {
        matches!(self, Self::Unchecked)
    }

    /// The element-count expression for `buffer` when the body checks bounds.
    pub(super) fn count_of(&self, buffer: &str) -> Option<&Expr> {
        match self {
            Self::Checked(counts) => counts.get(buffer),
            Self::Printer | Self::Unchecked => None,
        }
    }
}

/// Target and stage lowering capabilities.
#[derive(Debug, Clone)]
pub(in crate::lane) struct TargetPolicy {
    pub bounds: IndexBounds,
    /// Whether the target has binary64. Without it the body keeps a `f32`
    /// value in binary32 wherever that gives the same bits (see `exact_f32`).
    pub float64: bool,
    /// Whether an `f32` transcendental takes the target's own `f32` form
    /// rather than binary64. Kernels round at their declared width on every
    /// device (operator ruling 2026-11-21), so an `f32` `exp` or `ln` never
    /// needs binary64, whichever target prints the kernel.
    pub narrow_f32_transcendentals: bool,
    /// Whether a term may fault: a stage that has the fault record writes
    /// its bounds checks and zero-divisor faults, where a stage without one
    /// refuses a body that can fault.
    pub faults_ok: bool,
    /// Whether the target lowers inline `MirIntrinsic::ShapedCompare` boolean
    /// folds (CPU Cranelift, Metal, and CUDA NVPTX; other GPU targets stay
    /// fail-closed).
    pub shaped_compare: bool,
}

impl TargetPolicy {
    pub(in crate::lane) fn for_lane() -> Self {
        Self {
            bounds: IndexBounds::Printer,
            float64: true,
            narrow_f32_transcendentals: true,
            faults_ok: false,
            shaped_compare: false,
        }
    }

    pub(super) fn for_term(
        counts: Option<HashMap<String, Expr>>,
        float64: bool,
        faults_ok: bool,
    ) -> Self {
        Self {
            bounds: counts.map_or(IndexBounds::Printer, IndexBounds::Checked),
            // Inherit the enclosing target's binary64 support when lowering a
            // nested term inside a lane kernel; standalone terms keep binary64
            // forms and let targets without binary64 refuse by name.
            float64,
            narrow_f32_transcendentals: true,
            faults_ok,
            shaped_compare: false,
        }
    }
}

/// How the launch maps grid/workgroup invocations to lanes.
///
/// Windowed spanned grid launches and cooperative nested-workgroup launches are
/// mutually exclusive.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(in crate::lane) enum LaunchMode {
    /// Ordinary unwindowed lane or single-lane launch.
    Standard,
    /// Spanned grid launch: the grid position the body sees is the window's
    /// `first` plus the invocation's own, and an invocation at or past `end`
    /// does nothing.
    Windowed { window: String },
    /// Nested-workgroup cooperative launch: one workgroup of `width` threads
    /// per outer lane, so `GroupId.x` is the lane and buffer stores belong to
    /// thread 0.
    Cooperative { width: u32 },
    /// Subgroup-scheduled cooperative launch for pure-reduce strict-prefix
    /// `thread group` bodies: `rows_per_group` outer coordinates share one
    /// workgroup of `width` threads (one subgroup of `subgroup_width` lanes per
    /// row). Inactive subgroups clamp their row to `0` so all lanes reach the
    /// fold uniformly, and buffer stores guard on
    /// `live && (thread_x() % subgroup_width == 0)`.
    SubgroupCooperative {
        width: u32,
        subgroup_width: u32,
        rows_per_group: u32,
    },
}

impl LaunchMode {
    pub(super) fn is_cooperative(&self) -> bool {
        matches!(
            self,
            Self::Cooperative { .. } | Self::SubgroupCooperative { .. }
        )
    }

    pub(super) fn subgroup_schedule(&self) -> Option<(u32, u32, u32)> {
        match *self {
            Self::SubgroupCooperative {
                width,
                subgroup_width,
                rows_per_group,
            } => Some((width, subgroup_width, rows_per_group)),
            Self::Standard | Self::Windowed { .. } | Self::Cooperative { .. } => None,
        }
    }

    pub(super) fn window_name(&self) -> Option<&str> {
        match self {
            Self::Windowed { window } => Some(window.as_str()),
            Self::Standard | Self::Cooperative { .. } | Self::SubgroupCooperative { .. } => None,
        }
    }

    /// Mode inherited by a helper inlined inside this body: the callee has no
    /// lane prologue of its own, so any spanned window is dropped, while a
    /// cooperative workgroup width is inherited so stores stay guarded.
    pub(super) fn for_inline_call(&self) -> Self {
        match self {
            Self::Standard | Self::Windowed { .. } => Self::Standard,
            Self::Cooperative { width } => Self::Cooperative { width: *width },
            Self::SubgroupCooperative {
                width,
                subgroup_width,
                rows_per_group,
            } => Self::SubgroupCooperative {
                width: *width,
                subgroup_width: *subgroup_width,
                rows_per_group: *rows_per_group,
            },
        }
    }
}

/// Launch-scoped binding facts: reduction scratch, launch mode, and slab origins.
#[derive(Debug, Clone)]
pub(in crate::lane) struct LaunchBindings {
    /// A FilumReduce call at this body position reads the preceding grid-fold scratch.
    pub reduced_read: Option<ReducedRead>,
    pub mode: LaunchMode,
    /// The outer lane count of a cooperative nested reduction, one workgroup per
    /// outer coordinate: a staged term partitions its scratch by this count.
    pub outer_count: Option<Size>,
    /// Buffers declared as written-only resources in MIR, keyed by their KIR parameter name.
    /// Read-write resources are excluded because their lanes still need the whole buffer.
    pub write_only: HashSet<String>,
    /// Buffers that carry a `Param::SlabOrigin` parameter: every flat element
    /// access subtracts lane 0 (`origin`) after global bounds checking.
    pub slab_origins: HashSet<String>,
}

impl LaunchBindings {
    pub(super) fn standard() -> Self {
        Self {
            reduced_read: None,
            mode: LaunchMode::Standard,
            outer_count: None,
            write_only: HashSet::new(),
            slab_origins: HashSet::new(),
        }
    }

    /// Launch facts inherited by an inlined helper: `reduced_read` resets to
    /// `None`, `mode` drops any lane window while preserving cooperative width,
    /// and `write_only` / `slab_origins` are inherited so buffer accesses remap
    /// identically.
    pub(super) fn for_inline_call(&self) -> Self {
        Self {
            reduced_read: None,
            mode: self.mode.for_inline_call(),
            outer_count: None,
            write_only: self.write_only.clone(),
            slab_origins: self.slab_origins.clone(),
        }
    }
}

/// Scalar, lane, record, and vector parameter projections keyed by MIR local.
#[derive(Debug, Default)]
pub(in crate::lane) struct ParamBindings {
    pub scalars: HashMap<MirLocalId, ScalarParam>,
    pub lanes: HashMap<MirLocalId, MirKernelBuiltin>,
    /// The record parameters of the kernel by local. The body starts by
    /// reading their fields into the leaves of a record local.
    pub records: HashMap<MirLocalId, RecordParam>,
    /// The vector parameters of a term helper by local: the expression of each
    /// lane, and the scalar type it has. The body starts by reading them into
    /// the variables of a vector slot.
    pub vectors: HashMap<MirLocalId, Vec<(Expr, ScalarType)>>,
}

/// Tensor buffer parameters and their bound runtime extents.
#[derive(Debug, Default)]
pub(in crate::lane) struct BufferBindings {
    pub map: HashMap<(MirLocalId, Option<Symbol>), Buffer>,
    /// The `(buffer, axis)` extents the kernel declares.
    pub extents: HashSet<(String, u8)>,
    /// Proven base byte alignment per buffer parameter, derived from launch alignment.
    pub aligns: HashMap<String, AlignFact>,
}

/// What the parameter projection found for the body to name.
pub(in crate::lane) struct Bindings {
    pub buffers: BufferBindings,
    pub params: ParamBindings,
    pub policy: TargetPolicy,
    pub launch: LaunchBindings,
    /// The one-cell output buffer a value-returning kernel's single-lane launch
    /// stores `redde` into. Only a single-lane projection binds it; a lane grid
    /// has none, so a returned value there stays refused by name.
    pub return_target: Option<Buffer>,
}

impl Bindings {
    pub(in crate::lane) fn for_lane() -> Self {
        Self {
            buffers: BufferBindings::default(),
            params: ParamBindings::default(),
            policy: TargetPolicy::for_lane(),
            launch: LaunchBindings::standard(),
            return_target: None,
        }
    }

    pub(super) fn for_term(
        counts: Option<HashMap<String, Expr>>,
        float64: bool,
        faults_ok: bool,
    ) -> Self {
        Self {
            buffers: BufferBindings::default(),
            params: ParamBindings::default(),
            policy: TargetPolicy::for_term(counts, float64, faults_ok),
            launch: LaunchBindings::standard(),
            return_target: None,
        }
    }

    /// Build child bindings for an inlined helper call, keeping explicit
    /// inherit-vs-reset semantics per field.
    pub(super) fn for_inline_call(
        &self,
        buffers: HashMap<(MirLocalId, Option<Symbol>), Buffer>,
        records: HashMap<MirLocalId, RecordParam>,
        vectors: HashMap<MirLocalId, Vec<(Expr, ScalarType)>>,
    ) -> Self {
        Self {
            buffers: BufferBindings {
                map: buffers,
                extents: HashSet::new(),
                aligns: self.buffers.aligns.clone(),
            },
            params: ParamBindings {
                scalars: HashMap::new(),
                lanes: HashMap::new(),
                records,
                vectors,
            },
            policy: self.policy.clone(),
            launch: self.launch.for_inline_call(),
            return_target: None,
        }
    }

    /// Resolve `place` to a bound tensor buffer and the remaining projections after
    /// peeling `(local, None)` or `(local, Some(field))` for flattened class tensor fields.
    pub(super) fn buffer_for_place<'p>(
        &self,
        place: &'p MirPlace,
    ) -> Option<(&Buffer, &'p [MirProjection])> {
        let MirPlaceBase::Local(local) = place.base else {
            return None;
        };
        if let Some((MirProjection::Field(field), rest)) = place.projections.split_first()
            && let Some(buffer) = self.buffers.map.get(&(local, Some(*field)))
        {
            return Some((buffer, rest));
        }
        self.buffers
            .map
            .get(&(local, None))
            .map(|buffer| (buffer, place.projections.as_slice()))
    }
}

/// Non-empty stack of KIR blocks: the root block always exists, eliminating
/// empty-stack panics by construction.
#[derive(Debug, Default)]
pub(super) struct BlockStack {
    root: Block,
    nested: Vec<Block>,
}

impl BlockStack {
    pub(super) fn push_stmt(&mut self, stmt: Stmt) {
        self.nested.last_mut().unwrap_or(&mut self.root).push(stmt);
    }

    pub(super) fn enter(&mut self) {
        self.nested.push(Vec::new());
    }

    pub(super) fn exit(&mut self) -> Result<Block, LowerError> {
        self.nested
            .pop()
            .ok_or_else(|| internal("nested block stack underflow"))
    }

    pub(super) fn finish(self) -> Result<Block, LowerError> {
        if !self.nested.is_empty() {
            return Err(internal("unclosed nested block when finishing body"));
        }
        Ok(self.root)
    }

    #[cfg(test)]
    pub(super) fn depth(&self) -> usize {
        self.nested.len()
    }
}

fn preserves_small_pow2_mod(scalar: ScalarType) -> bool {
    matches!(
        scalar,
        ScalarType::I8
            | ScalarType::I16
            | ScalarType::I32
            | ScalarType::I64
            | ScalarType::U8
            | ScalarType::U16
            | ScalarType::U32
            | ScalarType::U64
    )
}

fn expr_mod_residue(expr: &Expr, residues: &HashMap<VarId, i128>, modulus: i128) -> Option<i128> {
    match expr {
        Expr::Const(Constant::Int { value, .. }) => Some(value.rem_euclid(modulus)),
        Expr::Var(var) => residues.get(var).copied(),
        Expr::Convert {
            value,
            to,
            policy: StorePolicy::Plain | StorePolicy::Wrapping | StorePolicy::Trapping,
            ..
        } if preserves_small_pow2_mod(*to) => expr_mod_residue(value, residues, modulus),
        Expr::Arith(ArithOp::Add | ArithOp::WrapAdd, a, b) => {
            let ra = expr_mod_residue(a, residues, modulus)?;
            let rb = expr_mod_residue(b, residues, modulus)?;
            Some((ra + rb).rem_euclid(modulus))
        }
        Expr::Arith(ArithOp::Sub | ArithOp::WrapSub, a, b) => {
            let ra = expr_mod_residue(a, residues, modulus)?;
            let rb = expr_mod_residue(b, residues, modulus)?;
            Some((ra - rb).rem_euclid(modulus))
        }
        Expr::Arith(ArithOp::Mul | ArithOp::WrapMul, a, b) => {
            let ra = expr_mod_residue(a, residues, modulus);
            let rb = expr_mod_residue(b, residues, modulus);
            if matches!(ra, Some(0)) || matches!(rb, Some(0)) {
                return Some(0);
            }
            Some((ra? * rb?).rem_euclid(modulus))
        }
        _ => None,
    }
}

/// Proven-index placeholder capture state.
///
/// Couples `next_placeholder`, recorded placeholder definitions, and recorded
/// proven-index temp variables to the `Enabled` variant so disabled lowering
/// cannot allocate or mutate placeholder ids.
#[derive(Debug, Clone)]
pub(super) enum ProvenIndexCapture {
    Disabled,
    Enabled {
        next_placeholder: u32,
        placeholders: Vec<(VarId, Expr)>,
        vars: Vec<VarId>,
    },
}

impl ProvenIndexCapture {
    pub(super) fn enabled_from(next_placeholder: u32) -> Self {
        Self::Enabled {
            next_placeholder,
            placeholders: Vec::new(),
            vars: Vec::new(),
        }
    }

    pub(super) fn child_cursor(&self) -> Self {
        match self {
            Self::Disabled => Self::Disabled,
            Self::Enabled {
                next_placeholder, ..
            } => Self::enabled_from(*next_placeholder),
        }
    }

    pub(super) fn into_output(self) -> ProvenIndexOutput {
        match self {
            Self::Disabled => ProvenIndexOutput::default(),
            Self::Enabled {
                placeholders, vars, ..
            } => ProvenIndexOutput { placeholders, vars },
        }
    }
}

/// Captured proven-index placeholders and temporary variable ids returned to
/// post-lowering passes.
#[derive(Debug, Default)]
pub(in crate::lane) struct ProvenIndexOutput {
    pub placeholders: Vec<(VarId, Expr)>,
    pub vars: Vec<VarId>,
}

/// Pure KIR statement emitter, variable allocator, and proven-index recorder.
pub(super) struct KirEmitter {
    blocks: BlockStack,
    declared: Vec<(VarId, Carrier)>,
    next_var: u32,
    proven: ProvenIndexCapture,
}

impl KirEmitter {
    pub(super) fn new(first_var: u32, proven: ProvenIndexCapture) -> Self {
        Self {
            blocks: BlockStack::default(),
            declared: Vec::new(),
            next_var: first_var,
            proven,
        }
    }

    pub(super) fn push(&mut self, stmt: Stmt) {
        self.blocks.push_stmt(stmt);
    }

    pub(super) fn fresh(&mut self) -> VarId {
        let id = VarId(self.next_var);
        self.next_var += 1;
        id
    }

    pub(super) fn declare(&mut self, carrier: Carrier) -> VarId {
        let var = self.fresh();
        self.declared.push((var, carrier));
        var
    }

    pub(super) fn next_var(&self) -> u32 {
        self.next_var
    }

    pub(super) fn child_proven(&self) -> ProvenIndexCapture {
        self.proven.child_cursor()
    }

    pub(super) fn enter_block(&mut self) {
        self.blocks.enter();
    }

    pub(super) fn exit_block(&mut self) -> Result<Block, LowerError> {
        self.blocks.exit()
    }

    /// Compute `expr mod modulus` (for power-of-two `modulus <= 16`) from
    /// dominating immutable `Let` bindings in enclosing blocks and uninvalidated
    /// assignments in the innermost active block.
    pub(super) fn index_residue(&self, expr: &Expr, modulus: i128) -> Option<i128> {
        if !matches!(modulus, 1 | 2 | 4 | 8 | 16) {
            return None;
        }
        let mut let_vars: HashSet<VarId> = HashSet::new();
        let mut residues: HashMap<VarId, i128> = HashMap::new();
        let total = 1 + self.blocks.nested.len();
        for (idx, block) in std::iter::once(&self.blocks.root)
            .chain(self.blocks.nested.iter())
            .enumerate()
        {
            let is_innermost = idx + 1 == total;
            for stmt in block {
                match stmt {
                    Stmt::Let { var, value } => {
                        let_vars.insert(*var);
                        if let Some(r) = expr_mod_residue(value, &residues, modulus) {
                            residues.insert(*var, r);
                        }
                    }
                    Stmt::Assign { var, value } if is_innermost => {
                        let r = expr_mod_residue(value, &residues, modulus);
                        if let Some(r) = r {
                            residues.insert(*var, r);
                        } else {
                            residues.remove(var);
                        }
                    }
                    Stmt::Assign { .. } if !is_innermost => {}
                    Stmt::Store { .. } | Stmt::Fault(_) | Stmt::Var { .. } | Stmt::Barrier => {}
                    _ => {
                        residues.retain(|var, _| let_vars.contains(var));
                    }
                }
            }
            if !is_innermost {
                residues.retain(|var, _| let_vars.contains(var));
            }
        }
        expr_mod_residue(expr, &residues, modulus)
    }

    pub(super) fn record_proven_var(&mut self, var: VarId) {
        if let ProvenIndexCapture::Enabled { vars, .. } = &mut self.proven {
            vars.push(var);
        }
    }

    /// Reserve a descending placeholder id for `expr` when proven-index capture
    /// is enabled, refusing any overlap with ascending KIR variable ids.
    pub(super) fn reserve_placeholder(&mut self, expr: Expr) -> Result<Option<VarId>, LowerError> {
        let ProvenIndexCapture::Enabled {
            next_placeholder,
            placeholders,
            ..
        } = &mut self.proven
        else {
            return Ok(None);
        };
        let placeholder = VarId(*next_placeholder);
        if placeholder.0 <= self.next_var {
            return Err(internal(
                "proven-index placeholder ids overlap KIR variables",
            ));
        }
        *next_placeholder = next_placeholder
            .checked_sub(1)
            .ok_or_else(|| internal("proven-index placeholder ids are exhausted"))?;
        placeholders.push((placeholder, expr));
        Ok(Some(placeholder))
    }

    /// Merge an inlined child term's variable count, proven-index capture, and
    /// statements into this emitter.
    pub(super) fn merge_inline(
        &mut self,
        child_vars: u32,
        child_proven: ProvenIndexCapture,
        child_block: Block,
    ) {
        self.next_var += child_vars;
        if let (
            ProvenIndexCapture::Enabled {
                next_placeholder,
                placeholders,
                vars,
            },
            ProvenIndexCapture::Enabled {
                next_placeholder: child_next,
                placeholders: child_placeholders,
                vars: child_vars_list,
            },
        ) = (&mut self.proven, child_proven)
        {
            *next_placeholder = child_next;
            placeholders.extend(child_placeholders);
            vars.extend(child_vars_list);
        }
        for stmt in child_block {
            self.push(stmt);
        }
    }

    /// Finalize the root block with variable declarations prepended, returning
    /// `(full_block, body_without_decls_has_faults_block_ref, proven_capture, next_var)`.
    pub(super) fn finish(self) -> Result<(Block, ProvenIndexCapture, u32), LowerError> {
        let mut block = self.blocks.finish()?;
        let mut out = Vec::with_capacity(self.declared.len() + block.len());
        for (var, carrier) in self.declared {
            out.push(Stmt::Var {
                var,
                ty: carrier.ty(),
            });
        }
        out.append(&mut block);
        Ok((out, self.proven, self.next_var))
    }

    #[cfg(test)]
    pub(super) fn block_depth(&self) -> usize {
        self.blocks.depth()
    }

    #[cfg(test)]
    pub(super) fn proven_state(&self) -> &ProvenIndexCapture {
        &self.proven
    }
}

/// Execution mode of [`super::Body`]: either a lane kernel entry body or an
/// inlineable term helper.
#[derive(Clone, Copy)]
pub(super) enum BodyMode<'a> {
    /// Lowering a lane kernel entry body (no return value).
    Lane {
        cpu: bool,
        functions: &'a [MirFunction],
        strict_prefix_group: bool,
        /// The authored prefix count `G` of a strict-prefix group, whose folds cover `[G,R)`.
        group_axes: Option<u8>,
    },
    /// Lowering a term helper's record/vector prologues before allocating the
    /// return slot (keeps variable numbering identical to prior lowering).
    TermPrologue {
        functions: &'a [MirFunction],
        depth: u32,
        cpu: bool,
    },
    /// Lowering a term helper body whose `return` assigns `result`.
    Term {
        functions: &'a [MirFunction],
        result: (VarId, Carrier),
        depth: u32,
        cpu: bool,
    },
}

impl<'a> BodyMode<'a> {
    pub(super) fn is_cpu_lane(self) -> bool {
        match self {
            Self::Lane { cpu, .. } | Self::TermPrologue { cpu, .. } | Self::Term { cpu, .. } => cpu,
        }
    }

    pub(super) fn inline_depth(self) -> u32 {
        match self {
            Self::Lane { .. } => 0,
            Self::TermPrologue { depth, .. } | Self::Term { depth, .. } => depth,
        }
    }

    pub(super) fn term_result(self) -> Option<(VarId, Carrier)> {
        match self {
            Self::Term { result, .. } => Some(result),
            Self::Lane { .. } | Self::TermPrologue { .. } => None,
        }
    }

    /// Functions and depth available for calls in lane bodies and active terms.
    /// Prologues and empty function tables remain closed.
    pub(super) fn inline_call_context(self) -> Option<(&'a [MirFunction], u32)> {
        match self {
            Self::Lane { functions, .. } if !functions.is_empty() => Some((functions, 0)),
            Self::Term {
                functions, depth, ..
            } if !functions.is_empty() => Some((functions, depth)),
            _ => None,
        }
    }

    /// Transition from `TermPrologue` into `Term` once prologues finish and the
    /// return variable has been allocated.
    pub(super) fn enter_term(self, result: (VarId, Carrier)) -> Result<Self, LowerError> {
        match self {
            Self::TermPrologue {
                functions,
                depth,
                cpu,
            } => Ok(Self::Term {
                functions,
                result,
                depth,
                cpu,
            }),
            Self::Lane { .. } | Self::Term { .. } => {
                Err(internal("entered term body from a non-prologue mode"))
            }
        }
    }
}

/// Key for a scalarized record leaf slot (eliminates tuple-key type complexity).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(super) struct LeafKey {
    pub slot: Slot,
    pub path: Vec<Symbol>,
    pub lane: Option<u8>,
}

/// Scalar slots, lane builtin values, and lowered MIR SSA values.
#[derive(Default)]
pub(super) struct ScalarSlots {
    pub slots: HashMap<Slot, (VarId, Carrier)>,
    pub lane_vars: HashMap<MirLocalId, Val>,
    pub values: HashMap<MirValueId, Val>,
    pub zero_initialized: HashSet<MirLocalId>,
}

/// Scalarized record leaves and read-only record tensor views.
#[derive(Default)]
pub(super) struct RecordSlots {
    pub leaves: HashMap<LeafKey, (VarId, Carrier)>,
    pub views: HashMap<Slot, RecordView>,
}

/// Vector slot variables and lowered vector MIR values.
#[derive(Default)]
pub(super) struct VectorSlots {
    pub slots: HashMap<Slot, Vec<(VarId, Carrier)>>,
    pub values: HashMap<MirValueId, Vec<Val>>,
}

/// Lane-local private array allocations.
#[derive(Default)]
pub(super) struct PrivateArrays {
    pub tensors: HashMap<Slot, PrivateTensor>,
    pub arrays: Vec<PrivateArray>,
    /// Read-only arrays owned by enclosing inlined bodies, never emitted twice.
    pub inherited: Vec<PrivateArray>,
    pub next_id: u32,
}

impl PrivateArrays {
    pub(super) fn new(first_private: u32) -> Self {
        Self {
            tensors: HashMap::new(),
            arrays: Vec::new(),
            inherited: Vec::new(),
            next_id: first_private,
        }
    }
}

/// Compile-time constant scalar and aggregate tracking for private lookup tables.
#[derive(Default)]
pub(super) struct ConstTrack {
    /// Compile-time scalar constants tracked for constant array extraction.
    pub scalars: HashMap<Slot, Constant>,
    /// Constant values assigned to immutable array/tensor slots (for aliasing/TensorFromFlat).
    pub private_values: HashMap<Slot, (MirType, Vec<Constant>)>,
    /// Unmaterialized array/tensor MIR temporary aggregates (mutually exclusive by kind).
    pub temp_aggregates: HashMap<MirTempId, TempAggregate>,
}

impl ConstTrack {
    pub(super) fn is_array_temp(&self, temp: MirTempId) -> bool {
        matches!(
            self.temp_aggregates.get(&temp),
            Some(
                TempAggregate::ConstArray { .. }
                    | TempAggregate::Operands { .. }
                    | TempAggregate::DeadArray
            )
        )
    }

    pub(super) fn is_const_array_temp(&self, temp: MirTempId) -> bool {
        matches!(
            self.temp_aggregates.get(&temp),
            Some(TempAggregate::ConstArray { .. })
        )
    }

    pub(super) fn is_operand_array_temp(&self, temp: MirTempId) -> bool {
        matches!(
            self.temp_aggregates.get(&temp),
            Some(TempAggregate::Operands { .. })
        )
    }

    pub(super) fn is_materializable_tensor_temp(&self, temp: MirTempId) -> bool {
        matches!(
            self.temp_aggregates.get(&temp),
            Some(
                TempAggregate::EmptyTensor { .. }
                    | TempAggregate::ConstTensor { .. }
                    | TempAggregate::ConstArray { .. }
            )
        )
    }

    pub(super) fn const_array_values(&self, temp: MirTempId) -> Option<&[Constant]> {
        match self.temp_aggregates.get(&temp) {
            Some(TempAggregate::ConstArray { values, .. }) => Some(values.as_slice()),
            _ => None,
        }
    }

    pub(super) fn take_vacua_tensor(&mut self, temp: MirTempId) -> Option<(MirType, Option<Val>)> {
        if !matches!(
            self.temp_aggregates.get(&temp),
            Some(TempAggregate::EmptyTensor { .. })
        ) {
            return None;
        }
        match self.temp_aggregates.remove(&temp) {
            Some(TempAggregate::EmptyTensor { ty, fill }) => Some((ty, fill)),
            _ => None,
        }
    }

    pub(super) fn take_const_tensor(
        &mut self,
        temp: MirTempId,
    ) -> Option<(MirType, Vec<Constant>)> {
        if !matches!(
            self.temp_aggregates.get(&temp),
            Some(TempAggregate::ConstTensor { .. })
        ) {
            return None;
        }
        match self.temp_aggregates.remove(&temp) {
            Some(TempAggregate::ConstTensor { ty, values }) => Some((ty, values)),
            _ => None,
        }
    }

    pub(super) fn take_const_array(
        &mut self,
        temp: MirTempId,
    ) -> Option<(MirType, crate::lane::types::Cell, Vec<Constant>)> {
        if !matches!(
            self.temp_aggregates.get(&temp),
            Some(TempAggregate::ConstArray { .. })
        ) {
            return None;
        }
        match self.temp_aggregates.remove(&temp) {
            Some(TempAggregate::ConstArray { ty, cell, values }) => Some((ty, cell, values)),
            _ => None,
        }
    }

    /// Consume a bounded-array aggregate temp's retained element operands.
    /// A failed take must leave the state intact, like every other take.
    pub(super) fn take_operands_array(
        &mut self,
        temp: MirTempId,
    ) -> Option<(MirType, crate::lane::types::Cell, Vec<Val>)> {
        if !matches!(
            self.temp_aggregates.get(&temp),
            Some(TempAggregate::Operands { .. })
        ) {
            return None;
        }
        match self.temp_aggregates.remove(&temp) {
            Some(TempAggregate::Operands { ty, cell, items }) => Some((ty, cell, items)),
            _ => None,
        }
    }
}

/// Post-lowering analysis facts handed back to lane optimization passes.
#[derive(Default)]
pub(in crate::lane) struct LoweringFacts {
    /// Which tensor reads were proven in range (see `vectorize`).
    pub reads: ReadFacts,
    /// Integer rounding results whose guarded float value can safely serve an
    /// int-to-float read. The key is the lowered integer slot variable; the
    /// value is a float shadow assigned alongside that slot.
    pub rounded_shadows: HashMap<VarId, (VarId, ScalarType)>,
    /// Variables whose float value is known finite: what a trapping float
    /// store checked, or what a trapping float cell or local holds. The two
    /// extremum lowerings drop their NaN selects over such operands.
    pub finite_vars: HashSet<VarId>,
    /// MIR temp slots and the KIR variable holding each stored value.
    pub temp_results: HashMap<VarId, VarId>,
}

/// The lowered kernel body together with its private arrays and post-lowering facts.
pub(in crate::lane) struct LoweredBody {
    pub block: Block,
    pub private_arrays: Vec<PrivateArray>,
    /// Program scratch buffers a staged nested reduction term writes and the
    /// fold beside it reads.
    pub scratch: Vec<radix_kir::Scratch>,
    pub facts: LoweringFacts,
    pub proven: ProvenIndexOutput,
    /// For `LaunchMode::SubgroupCooperative`, the `bool` `VarId` indicating
    /// whether the calling subgroup's outer coordinate is in range.
    pub subgroup_live: Option<VarId>,
}

/// Inline-call state carried from a lowered helper term back into its caller.
pub(super) struct InlineCarry {
    pub proven: ProvenIndexCapture,
    pub temp_results: HashMap<VarId, VarId>,
    pub private_arrays: Vec<PrivateArray>,
    pub next_private: u32,
}
