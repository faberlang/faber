//! Structural bounds-guard selection for MIR tensor and register accesses.
//!
//! Reads a lowered function and its matching validation type/layout/field tables; returns symbolic
//! proof state, bounds comparisons, and deduplicated fault-site forms. This is not MIR validation:
//! IDs and semantic carriers must already be coherent. Nothing here emits diagnostics, mutates MIR,
//! performs I/O, or executes a kernel. Signature construction in `abi/signature.rs` uses the forms
//! to allocate count/fault resources; device emitters use the guards to check individual accesses.
//!
//! A recognized lane entry branches on `lane >= total` to an empty return block. On the continuing
//! path, a flat lane read is accepted when the tensor's extent factors match `total`; a flat lane
//! store relies instead on the launcher's separate output-cover check. Single-lane functions and
//! explicitly requested helper proofs have no lane facts. `ProvenIndex` is trusted as an upstream
//! per-axis proof, not revalidated here. Literal coordinates and the must-dataflow in
//! `lane_index_counter.rs` provide additional bounds without requiring a lane parameter.
//!
//! For rank-two and higher tensors, the analysis recognizes the lowered row-major expression
//! `((c0 * e1 + c1) * e2 + c2) ...`. A flat check alone would let an overflowing inner coordinate
//! read the next row, so each unproven inner axis gets its own unsigned comparison. Once inner axes
//! are bounded, the flat comparison also bounds axis zero. If recombination is not recovered, the
//! fallback is a flat check, not reconstructed source-level coordinates. Fixed-array fields and
//! register-vector indexes have separate operand-based fault sites rather than tensor count inputs.
//!
//! Symbolic evaluation follows only single definitions, has a depth limit, and treats unsupported
//! arithmetic as opaque. This loses proof precision rather than inventing a bound for a recognized
//! tensor access. Unsupported function forms, unrecognized places, and unresolved tensor types can
//! nevertheless produce empty results: emptiness is not a general safety certificate. Callers must
//! establish the supported ABI and projection forms separately. `lane_index_write_map.rs` reuses
//! the expression machinery for transfer ranges; those maps do not replace any of these device
//! guards. `lane_index_read_map.rs` derives read dependencies and recognizes identity grid sums;
//! neither analysis changes the bounds authority. The validator also uses helper proofs to record
//! which reduction-helper parameters need tensor index checks.

use std::collections::BTreeMap;

use radix_lexer::Symbol;
use radix_types::{IndexExpr, Type};

use crate::{
    MirBinOp, MirConstant, MirFunction, MirKernelSignature, MirLocalId, MirOperand, MirParamMode,
    MirPlace, MirPlaceBase, MirProjection, MirStatement, MirStatementKind, MirTerminatorKind,
    MirType, MirValidationContext, MirValueKind, visit::MirVisitor,
};

use super::signature::ParameterAliases;

#[path = "lane_index_counter.rs"]
mod counter;

/// A deliberately small expression language for comparing index and shape expressions.
///
/// `Dim` holds an index-arena ID from the proof's validation context, not a runtime extent value.
/// Equality is structural except for the explicit folding and row-major simplification below.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Sym {
    /// The recognized lane parameter, before any local definition overrides it.
    Lane,
    /// Signed integer used for literals and folded arithmetic/product factors.
    Const(i64),
    /// Identity of a nonliteral tensor axis in the matching index arena.
    Dim(u32),
    /// An addition not reduced by the row-major identity.
    Add(Box<Sym>, Box<Sym>),
    /// A product; guard comparisons later sort its factors.
    Mul(Box<Sym>, Box<Sym>),
    /// A symbolic quotient, without general algebraic normalization.
    Div(Box<Sym>, Box<Sym>),
    /// A symbolic remainder used to recognize inner lane coordinates.
    Mod(Box<Sym>, Box<Sym>),
    /// Unsupported, multiply written, over-depth, or otherwise unresolved input.
    Opaque,
}

/// A tensor fault-site identity shared by accesses with the same parameter, field, and direction.
///
/// It does not identify an individual instruction or index expression. See
/// [`LaneIndexProof::unproven`] for ordering and [`LaneIndexProof::guards`] for per-access checks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UnprovenIndex {
    /// Tensor parameter local in the analyzed function, after parameter-alias resolution.
    pub tensor: MirLocalId,
    /// Declared field name when the tensor lives on a flattened `class` parameter.
    pub field: Option<Symbol>,
    /// `true` for a store destination, `false` for a load.
    pub store: bool,
}

impl UnprovenIndex {
    const fn ord_key(self) -> (MirLocalId, Option<u32>, bool) {
        (
            self.tensor,
            match self.field {
                Some(field) => Some(field.0),
                None => None,
            },
            self.store,
        )
    }
}

impl Ord for UnprovenIndex {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.ord_key().cmp(&other.ord_key())
    }
}

impl PartialOrd for UnprovenIndex {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

/// An operand-based fatal bounds-fault site for a vector or fixed-array projection.
///
/// Equal operands share one site even when used on different containers; widths/capacities remain
/// per-access checks in the emitter. This is function-local MIR identity, not a source location.
#[derive(Debug, Clone, PartialEq)]
pub struct UnprovenVectorIndex {
    /// Index operand shared by the guarded projections represented by this site.
    pub index: MirOperand,
}

/// One required device comparison; every returned guard must pass before the access.
///
/// Consumers compare unsigned values so negative signed coordinates also fault. A guard describes
/// operands only: the emitter supplies the comparison, fault recording, and control flow.
#[derive(Debug, Clone, PartialEq)]
pub enum IndexGuard {
    /// Compare the payload's flat index with the addressed tensor's runtime element count.
    Flat(MirOperand),
    /// Compare an inner-axis coordinate (axis one or later) with its extent.
    Axis {
        /// The coordinate operand.
        coordinate: MirOperand,
        /// The extent operand the recombination multiplies by.
        extent: MirOperand,
    },
}

/// Function-local storage identity, keeping local and temporary namespaces distinct.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum BaseKey {
    /// Numeric `MirLocalId` in this function.
    Local(u32),
    /// Numeric `MirTempId` in this function.
    Temp(u32),
}

impl BaseKey {
    /// Preserve the storage namespace while discarding the wrapper type.
    pub(super) fn of(base: &MirPlaceBase) -> Self {
        match base {
            MirPlaceBase::Local(local) => Self::Local(local.0),
            MirPlaceBase::Temp(temp) => Self::Temp(temp.0),
        }
    }
}

/// The base a projection-free operand names, if it names one.
pub(super) fn operand_key(operand: &MirOperand) -> Option<BaseKey> {
    match operand {
        MirOperand::Place(place) if place.projections.is_empty() => Some(BaseKey::of(&place.base)),
        MirOperand::Temp(temp) => Some(BaseKey::Temp(temp.0)),
        _ => None,
    }
}

/// Whole-function write summary; a retained value is usable only if its key is absent from `multi`.
struct Defs<'a> {
    /// First projection-free assignment available for symbolic expansion.
    single: BTreeMap<BaseKey, &'a crate::MirValue>,
    /// Bases with repeated writes, projected writes, or non-assignment destinations.
    multi: std::collections::BTreeSet<BaseKey>,
}

impl<'a> Defs<'a> {
    /// Invalidate expansion for partial writes and values produced by calls or construction.
    fn note(&mut self, place: &MirPlace, value: Option<&'a crate::MirValue>) {
        let base = BaseKey::of(&place.base);
        match value {
            Some(value) if place.projections.is_empty() && !self.single.contains_key(&base) => {
                self.single.insert(base, value);
            }
            _ => {
                self.multi.insert(base);
            }
        }
    }
}

/// Borrowed guard-analysis state for one guarded lane function, single-lane function, or helper.
///
/// Construct with [`Self::new`] for ABI recognition or [`Self::for_helper`] to omit lane facts. The
/// function and validation arenas must describe the same MIR snapshot; construction does not
/// validate control-flow dominance, semantic carriers, or the launcher's output-cover obligation.
pub struct LaneIndexProof<'a> {
    /// Immutable function whose local/temp IDs all analysis keys refer to.
    function: &'a MirFunction,
    /// Matching type, index, layout, and record-field metadata.
    validation: &'a MirValidationContext<'a>,
    /// Whole-function definitions, not a cross-block SSA map.
    defs: Defs<'a>,
    /// Resolves local tensor copies back to their declaring parameters.
    aliases: ParameterAliases<'a>,
    /// Lane ID for a recognized entry guard; `None` for single-lane functions and helper proofs.
    lane: Option<MirLocalId>,
    /// Sorted guard-total factors; empty when no lane guard was used.
    guard_factors: Vec<Sym>,
    /// The sequential counters every read of which lies below each listed bound (see the `counter`
    /// submodule).
    counters: BTreeMap<BaseKey, std::collections::BTreeSet<Sym>>,
}

/// Projection-bearing places in visitor order, including checker-proven indexes.
///
/// Only assignment destinations are marked as stores. Other statement kinds use the ordinary
/// visitor, whose destination places are not distinguished from reads here; footprint analyses
/// separately screen call and construction effects before accepting their results.
#[derive(Default)]
struct IndexPlaces {
    /// Owned place and `true` for an assignment destination; visitor-read places use `false`.
    found: Vec<(MirPlace, bool)>,
}

impl MirVisitor for IndexPlaces {
    // Assignment destinations need store identity, but their index operands are still reads.
    fn visit_stmt(&mut self, stmt: &MirStatement) {
        if let MirStatementKind::Assign { place, value } = &stmt.kind {
            if place.projections.iter().any(|projection| {
                matches!(
                    projection,
                    MirProjection::Index(_) | MirProjection::ProvenIndex(_)
                )
            }) {
                self.found.push((place.clone(), true));
            }
            for projection in &place.projections {
                if let MirProjection::Index(index) | MirProjection::ProvenIndex(index) = projection
                {
                    self.visit_operand(index);
                }
            }
            self.visit_value(value);
        } else {
            crate::visit::walk_stmt(self, stmt);
        }
    }

    fn visit_place(&mut self, place: &MirPlace) {
        if place.projections.iter().any(|projection| {
            matches!(
                projection,
                MirProjection::Index(_) | MirProjection::ProvenIndex(_)
            )
        }) {
            self.found.push((place.clone(), false));
        }
        crate::visit::walk_place(self, place);
    }
}

/// Include call and alternate-exit destinations so symbolic expansion cannot reuse a stale value.
fn collect_writes(function: &MirFunction) -> Defs<'_> {
    let mut writes = Defs {
        single: BTreeMap::new(),
        multi: std::collections::BTreeSet::new(),
    };
    for block in &function.blocks {
        for statement in &block.statements {
            match &statement.kind {
                MirStatementKind::Assign { place, value } => writes.note(place, Some(value)),
                MirStatementKind::Call { destination, .. }
                | MirStatementKind::RuntimeCall { destination, .. } => {
                    if let Some(place) = destination {
                        writes.note(place, None);
                    }
                }
                MirStatementKind::Construct { destination, .. } => writes.note(destination, None),
            }
        }
        if let MirTerminatorKind::TryCall {
            destination,
            error_place,
            ..
        } = &block.terminator.kind
        {
            if let Some(place) = destination {
                writes.note(place, None);
            }
            writes.note(error_place, None);
        }
    }
    writes
}

impl<'a> LaneIndexProof<'a> {
    /// Recognize the entry shape and collect definitions, aliases, and sequential-counter bounds.
    ///
    /// With a lane parameter, the first block must branch on a single-definition `lane >= total`
    /// condition whose true target is an empty `Return(None)` block. Without one, the signature's
    /// single-lane predicate must accept the function. `validation` must belong to `function`.
    ///
    /// Returns `None` for unsupported function/guard shapes or missing entry/exit blocks. This is
    /// an applicability result, not a diagnostic or proof that the rejected function is safe.
    /// Accepted functions still rely on lowered control-flow invariants outside this recognizer:
    /// it does not check that the comparison executes in the entry, that its false target exists,
    /// or that the guarded continuation dominates every lane use. The guard's total can remain
    /// opaque, in which case matching a read's tensor extent generally needs a runtime guard.
    #[must_use]
    pub fn new(
        function: &'a MirFunction,
        validation: &'a MirValidationContext<'a>,
    ) -> Option<Self> {
        let Some(lane) = function
            .params
            .iter()
            .find(|param| param.mode == MirParamMode::Lane)
            .map(|param| param.local)
        else {
            if !MirKernelSignature::is_single_lane_form(function, validation) {
                return None;
            }
            let mut proof = Self {
                function,
                validation,
                defs: collect_writes(function),
                aliases: ParameterAliases::new(function),
                lane: None,
                guard_factors: Vec::new(),
                counters: BTreeMap::new(),
            };
            proof.counters = counter::bounded_counters(&proof);
            return Some(proof);
        };
        let entry = function.blocks.first()?;
        let MirTerminatorKind::Branch {
            condition,
            then_block,
            ..
        } = &entry.terminator.kind
        else {
            return None;
        };
        let exit = function.block_by_id(*then_block)?;
        // Only the canonical no-work return arm establishes the continuing path's lane bound.
        if !exit.statements.is_empty()
            || !matches!(exit.terminator.kind, MirTerminatorKind::Return(None))
        {
            return None;
        }
        let mut proof = Self {
            function,
            validation,
            defs: collect_writes(function),
            aliases: ParameterAliases::new(function),
            lane: Some(lane),
            guard_factors: Vec::new(),
            counters: BTreeMap::new(),
        };
        let total = proof.guard_total(condition)?;
        proof.guard_factors = factors(&total);
        proof.counters = counter::bounded_counters(&proof);
        Some(proof)
    }

    /// Analyze a reduction term or group-key helper without requiring a kernel entry shape.
    ///
    /// The caller supplies a function and its matching validation tables. No lane is recognized,
    /// even if a lane-mode parameter exists. Checker-carried `ProvenIndex`, literal coordinates,
    /// and sequential counters can still suppress guards. Other recognized accesses require
    /// comparisons supplied by the enclosing kernel; this method allocates no fault resources.
    /// Unlike [`Self::new`], this always constructs state, even for a function with no blocks or
    /// recognizable accesses; it is not evidence that the helper is a supported device function.
    #[must_use]
    pub fn for_helper(function: &'a MirFunction, validation: &'a MirValidationContext<'a>) -> Self {
        let mut proof = Self {
            function,
            validation,
            defs: collect_writes(function),
            aliases: ParameterAliases::new(function),
            lane: None,
            guard_factors: Vec::new(),
            counters: BTreeMap::new(),
        };
        proof.counters = counter::bounded_counters(&proof);
        proof
    }

    /// `total` of a single-definition `lane >= total` condition, or `None` for other comparisons.
    ///
    /// The left operand must resolve to the lane; the right operand may remain opaque. Merely
    /// recognizing the branch must not require a shape expression this evaluator understands.
    fn guard_total(&self, condition: &MirOperand) -> Option<Sym> {
        let key = operand_key(condition)?;
        if self.defs.multi.contains(&key) {
            return None;
        }
        let value = self.defs.single.get(&key)?;
        let MirValueKind::Binary {
            op: MirBinOp::GtEq,
            lhs,
            rhs,
        } = &value.kind
        else {
            return None;
        };
        (self.eval_operand(lhs, 0) == Sym::Lane).then(|| self.eval_operand(rhs, 0))
    }

    /// Follow single-definition copies; unknown inputs and chains deeper than 64 become opaque.
    fn eval_operand(&self, operand: &MirOperand, depth: u32) -> Sym {
        if depth > 64 {
            return Sym::Opaque;
        }
        if let MirOperand::Constant(MirConstant::Int(n)) = operand {
            return Sym::Const(*n);
        }
        let Some(key) = operand_key(operand) else {
            return Sym::Opaque;
        };
        if self.defs.multi.contains(&key) {
            return Sym::Opaque;
        }
        match self.defs.single.get(&key) {
            Some(value) => self.eval_value(&value.kind, depth + 1),
            None if self.lane.is_some_and(|lane| key == BaseKey::Local(lane.0)) => Sym::Lane,
            None => Sym::Opaque,
        }
    }

    /// Recognize only arithmetic needed by lane linearization and parameter tensor extents.
    fn eval_value(&self, kind: &MirValueKind, depth: u32) -> Sym {
        match kind {
            MirValueKind::Operand(operand) => self.eval_operand(operand, depth),
            MirValueKind::Binary { op, lhs, rhs } => {
                let lhs = self.eval_operand(lhs, depth);
                let rhs = self.eval_operand(rhs, depth);
                if lhs == Sym::Opaque || rhs == Sym::Opaque {
                    return Sym::Opaque;
                }
                // Constants fold, so a literal coordinate list recombines to literals the per-axis
                // proof can read.
                if let (Sym::Const(a), Sym::Const(b)) = (&lhs, &rhs) {
                    match op {
                        MirBinOp::Add => return a.checked_add(*b).map_or(Sym::Opaque, Sym::Const),
                        MirBinOp::Sub => return a.checked_sub(*b).map_or(Sym::Opaque, Sym::Const),
                        MirBinOp::Mul => return a.checked_mul(*b).map_or(Sym::Opaque, Sym::Const),
                        _ => {}
                    }
                }
                match op {
                    MirBinOp::Add => simplify_add(lhs, rhs),
                    MirBinOp::Sub => match rhs {
                        Sym::Const(value) => value
                            .checked_neg()
                            .map_or(Sym::Opaque, |offset| simplify_add(lhs, Sym::Const(offset))),
                        _ => Sym::Opaque,
                    },
                    MirBinOp::Mul => Sym::Mul(Box::new(lhs), Box::new(rhs)),
                    MirBinOp::Div => Sym::Div(Box::new(lhs), Box::new(rhs)),
                    MirBinOp::Mod => Sym::Mod(Box::new(lhs), Box::new(rhs)),
                    _ => Sym::Opaque,
                }
            }
            MirValueKind::TensorExtent { tensor, axis } => {
                let MirOperand::Place(place) = tensor else {
                    return Sym::Opaque;
                };
                let (MirPlaceBase::Local(local), field) =
                    (&place.base, place.projections.as_slice())
                else {
                    return Sym::Opaque;
                };
                let field = match field {
                    [] => None,
                    [MirProjection::Field(field)] => Some(*field),
                    _ => return Sym::Opaque,
                };
                let local = self.aliases.resolve(*local);
                self.tensor_field_dims(local, field)
                    .and_then(|dims| dims.get(*axis as usize).cloned())
                    .unwrap_or(Sym::Opaque)
            }
            _ => Sym::Opaque,
        }
    }

    /// The per-axis extents of tensor parameter `local` (or `local.field`), from its type.
    ///
    /// The ID must already be alias-resolved. Non-parameters and unsupported types return `None`;
    /// dimensions retain index-arena identity rather than resolving actual call-time shapes.
    pub(crate) fn tensor_field_dims(
        &self,
        local: MirLocalId,
        field: Option<Symbol>,
    ) -> Option<Vec<Sym>> {
        let ty = crate::class_param::resource_tensor_type(
            Some(local),
            field,
            self.function,
            self.validation,
        )?;
        tensor_type_dims(ty, self.validation)
    }

    /// The per-axis extents of standalone tensor parameter `local`, from its type.
    fn tensor_dims(&self, local: MirLocalId) -> Option<Vec<Sym>> {
        self.tensor_field_dims(local, None)
    }

    /// Whether [`Self::guards`] returns no checks for this access (`store` selects a write).
    ///
    /// Callers must first establish a supported tensor-parameter access. Unrecognized places also
    /// return `true`; this predicate is not a general verifier for arbitrary MIR places.
    #[must_use]
    pub fn is_proven(&self, place: &MirPlace, store: bool) -> bool {
        self.guards(place, store).is_empty()
    }

    /// Select comparisons for a supported tensor-parameter place, resolving parameter aliases.
    ///
    /// `store` is `true` for a write. A leading `ProvenIndex` is trusted without re-deriving its
    /// semantic proof. An empty vector means either no guards are needed or the place was outside
    /// the recognized projection/type forms; callers must distinguish applicability themselves. No
    /// MIR is changed and no diagnostics or fault sites are emitted. For recognized accesses,
    /// inner-axis guards precede the flat guard, and all comparisons must succeed before loading
    /// or storing. Vector/fixed-array suffix checks are collected separately by
    /// [`unproven_vector_indexes`].
    #[must_use]
    pub fn guards(&self, place: &MirPlace, store: bool) -> Vec<IndexGuard> {
        let Some((tensor, field, index)) = self.addressed_tensor_target(place) else {
            return Vec::new();
        };
        // The upstream per-axis carrier survives lowering specifically so this phase need not
        // repeat interval analysis. Ordinary Index projections still require structural analysis.
        let index_pos = usize::from(field.is_some());
        if place
            .projections
            .get(index_pos)
            .is_some_and(MirProjection::is_proven_index)
        {
            return Vec::new();
        }
        self.tensor_index_guards(tensor, field, index, store)
    }

    /// Select guards for flat `index` in the declared shape of tensor parameter `tensor`.
    ///
    /// `tensor` must be a parameter ID, not an unresolved alias. `store` permits a flat lane write
    /// to rely on the launcher's output-cover check; reads require matching grid extent factors. A
    /// view resolver can query this before mapping view coordinates onto the base parameter.
    ///
    /// Returned inner-axis guards precede any flat guard. Empty means a structural proof succeeded
    /// or the tensor shape could not be resolved, not that arbitrary input was validated. No
    /// checker carrier is consulted because this API receives an operand rather than a projection.
    #[must_use]
    pub fn index_guards(
        &self,
        tensor: MirLocalId,
        index: &MirOperand,
        store: bool,
    ) -> Vec<IndexGuard> {
        self.tensor_index_guards(tensor, None, index, store)
    }

    fn tensor_index_guards(
        &self,
        tensor: MirLocalId,
        field: Option<Symbol>,
        index: &MirOperand,
        store: bool,
    ) -> Vec<IndexGuard> {
        let Some(dims) = self.tensor_field_dims(tensor, field) else {
            return Vec::new();
        };
        let covers_grid = factor_product(&dims) == self.guard_factors;
        if let [extent] = dims.as_slice()
            && (literal_in_range(&self.eval_operand(index, 0), extent)
                || self.counter_below(index, extent))
        {
            return Vec::new();
        }
        if self.eval_operand(index, 0) == Sym::Lane {
            // Writes use the dispatcher's separate shape-cover law; reads cannot assume it.
            if store || covers_grid {
                return Vec::new();
            }
            return vec![IndexGuard::Flat(index.clone())];
        }
        let Some(axes) = self.coordinates(index, &dims) else {
            return vec![IndexGuard::Flat(index.clone())];
        };
        let mut guards = Vec::new();
        for (axis, (coordinate, extent)) in axes.iter().enumerate().skip(1) {
            if let Some(extent) = extent
                && !self.axis_proven(axis, coordinate, &dims, covers_grid)
            {
                guards.push(IndexGuard::Axis {
                    coordinate: coordinate.clone(),
                    extent: extent.clone(),
                });
            }
        }
        if !self.axis_proven(0, &axes[0].0, &dims, covers_grid) {
            guards.push(IndexGuard::Flat(index.clone()));
        }
        guards
    }

    /// The proven per-axis coordinates of `index` into `tensor`, in declaration order.
    ///
    /// `Some` only when `index` is the exact row-major recombination of its coordinates over the
    /// tensor's own extents and [`Self::index_guards`] needs no check for it, so every returned
    /// coordinate lies in `[0, extent)` of its axis. A view resolver uses them in place of
    /// recovering the coordinates from the flat index by division.
    #[must_use]
    pub(crate) fn proven_coordinates(
        &self,
        tensor: MirLocalId,
        index: &MirOperand,
    ) -> Option<Vec<MirOperand>> {
        let dims = self.tensor_dims(tensor)?;
        let axes = self.coordinates(index, &dims)?;
        if !self.index_guards(tensor, index, false).is_empty() {
            return None;
        }
        Some(axes.into_iter().map(|(coordinate, _)| coordinate).collect())
    }

    /// Recover declaration-order coordinates from `index` for the tensor dimensions `dims`.
    ///
    /// Each result pairs a coordinate with its recombination extent operand; axis zero uses
    /// `None` because no leading stride multiplies it. Returns `None` for rank below two or any
    /// expression that does not match the exact row-major add/multiply shape and extent order.
    pub(crate) fn coordinates(
        &self,
        index: &MirOperand,
        dims: &[Sym],
    ) -> Option<Vec<(MirOperand, Option<MirOperand>)>> {
        if dims.len() < 2 {
            return None;
        }
        let mut axes = Vec::with_capacity(dims.len());
        let mut current = index.clone();
        for axis in (1..dims.len()).rev() {
            let (scaled, coordinate) = self.binary_parts(&current, |op| op == MirBinOp::Add)?;
            let (prefix, extent) = self.binary_parts(&scaled, |op| op == MirBinOp::Mul)?;
            // An arbitrary linear expression is not evidence of source coordinates: its stride
            // must be the addressed tensor's own axis extent before per-axis checks are meaningful.
            if self.eval_operand(&extent, 0) != dims[axis] {
                return None;
            }
            axes.push((coordinate, Some(extent)));
            current = prefix;
        }
        axes.push((current, None));
        axes.reverse();
        Some(axes)
    }

    /// The operands of the single `lhs op rhs` definition of `operand`.
    ///
    /// Does not peel copies: coordinate recovery deliberately matches the lowered recombination
    /// tree, while extent equality is checked separately through symbolic evaluation.
    fn binary_parts(
        &self,
        operand: &MirOperand,
        wanted: impl Fn(MirBinOp) -> bool,
    ) -> Option<(MirOperand, MirOperand)> {
        let key = operand_key(operand)?;
        if self.defs.multi.contains(&key) {
            return None;
        }
        let MirValueKind::Binary { op, lhs, rhs } = &self.defs.single.get(&key)?.kind else {
            return None;
        };
        wanted(*op).then(|| (lhs.clone(), rhs.clone()))
    }

    /// Accept literals, bounded counters, or the canonical lane coordinate of this axis.
    ///
    /// Lane axis `k` is `(lane / e_(N-1) / ... / e_(k+1)) % e_k`, matching lowering's division
    /// order. Axis zero omits the remainder and requires the tensor to cover the grid.
    fn axis_proven(
        &self,
        axis: usize,
        coordinate: &MirOperand,
        dims: &[Sym],
        covers_grid: bool,
    ) -> bool {
        if literal_in_range(&self.eval_operand(coordinate, 0), &dims[axis])
            || self.counter_below(coordinate, &dims[axis])
        {
            return true;
        }
        if axis == 0 && !covers_grid {
            return false;
        }
        let mut expected = Sym::Lane;
        for later in (axis + 1..dims.len()).rev() {
            expected = Sym::Div(Box::new(expected), Box::new(dims[later].clone()));
        }
        if axis > 0 {
            expected = Sym::Mod(Box::new(expected), Box::new(dims[axis].clone()));
        }
        self.eval_operand(coordinate, 0) == expected
    }

    /// Whether `operand` reads (directly or through single-definition copies) a sequential counter
    /// bounded by `extent`.
    fn counter_below(&self, operand: &MirOperand, extent: &Sym) -> bool {
        let mut current = operand;
        for _ in 0..64 {
            let Some(key) = operand_key(current) else {
                return false;
            };
            if self
                .counters
                .get(&key)
                .is_some_and(|bounds| bounds.contains(extent))
            {
                return true;
            }
            if self.defs.multi.contains(&key) {
                return false;
            }
            match self.defs.single.get(&key).map(|value| &value.kind) {
                Some(MirValueKind::Operand(next)) => current = next,
                _ => return false,
            }
        }
        false
    }

    /// The tensor parameter, optional class field, and index operand of a tensor access. A
    /// vector-element tensor may then have a constant `VectorLane` or one run-time vector `Index`;
    /// those projections do not change which tensor coordinate is bounds-checked. `None` for other
    /// places.
    pub(crate) fn addressed_tensor_target<'p>(
        &self,
        place: &'p MirPlace,
    ) -> Option<(MirLocalId, Option<Symbol>, &'p MirOperand)> {
        let (field, index, rest) = match place.projections.as_slice() {
            [
                MirProjection::Field(field),
                MirProjection::Index(index) | MirProjection::ProvenIndex(index),
                rest @ ..,
            ] => (Some(*field), index, rest),
            [
                MirProjection::Index(index) | MirProjection::ProvenIndex(index),
                rest @ ..,
            ] => (None, index, rest),
            _ => return None,
        };
        let vector_lane = rest
            .iter()
            .all(|projection| matches!(projection, MirProjection::VectorLane(_)));
        let vector_index = matches!(
            rest,
            [MirProjection::Index(_) | MirProjection::ProvenIndex(_)]
        );
        // A record-element tensor read in place: one field of the element, then optionally an
        // element of a fixed-array field or a lane of a vector field. The tensor coordinate is the
        // only index checked here; a run-time fixed-array index is its own site (below).
        let record_field = matches!(
            rest,
            [MirProjection::Field(_)]
                | [
                    MirProjection::Field(_),
                    MirProjection::Index(_)
                        | MirProjection::ProvenIndex(_)
                        | MirProjection::VectorLane(_)
                ]
        );
        if !vector_lane && !vector_index && !record_field {
            return None;
        }
        let MirPlaceBase::Local(local) = &place.base else {
            return None;
        };
        let local = self.aliases.resolve(*local);
        self.tensor_field_dims(local, field)?;
        Some((local, field, index))
    }

    /// Standalone tensor parameter variant of [`Self::addressed_tensor_target`].
    fn addressed_tensor<'p>(&self, place: &'p MirPlace) -> Option<(MirLocalId, &'p MirOperand)> {
        let (local, None, index) = self.addressed_tensor_target(place)? else {
            return None;
        };
        Some((local, index))
    }

    /// Return one site form per unproven `(tensor parameter, field, load/store)` tuple.
    ///
    /// Forms are sorted by parameter declaration order (then struct field declaration order),
    /// loads before stores for each tensor resource. Distinct index expressions on that pair
    /// share a site; [`Self::guards`] still checks each access. Empty means no recognized tensor
    /// access needs a site, not full function validation.
    #[must_use]
    pub fn unproven(&self) -> Vec<UnprovenIndex> {
        let mut places = IndexPlaces::default();
        places.visit_function(self.function);
        let mut forms = std::collections::BTreeSet::new();
        for (place, store) in &places.found {
            if let Some((tensor, field, _)) = self.addressed_tensor_target(place)
                && !self.is_proven(place, *store)
            {
                forms.insert(UnprovenIndex {
                    tensor,
                    field,
                    store: *store,
                });
            }
        }
        let mut forms: Vec<UnprovenIndex> = forms.into_iter().collect();
        let order = |local: MirLocalId| {
            self.function
                .params
                .iter()
                .position(|param| param.local == local)
                .unwrap_or(usize::MAX)
        };
        let field_order = |local: MirLocalId, field: Option<Symbol>| {
            let Some(field) = field else {
                return 0;
            };
            let Some(param) = self
                .function
                .params
                .iter()
                .find(|param| param.local == local)
            else {
                return usize::MAX;
            };
            let Some(def_id) = crate::class_param::struct_def_of_type(param.ty, self.validation)
            else {
                return usize::MAX;
            };
            self.validation
                .struct_field_order
                .get(&def_id)
                .and_then(|fields| fields.iter().position(|candidate| *candidate == field))
                .map_or(usize::MAX, |index| index + 1)
        };
        // Fault-resource numbering follows parameter and declaration order, not numeric local IDs.
        forms.sort_by_key(|form| {
            (
                order(form.tensor),
                field_order(form.tensor, form.field),
                form.store,
            )
        });
        forms
    }
}

/// Recognize `function` with [`LaneIndexProof::new`] and return its tensor fault-site forms.
///
/// Requires the matching validation tables. Ordering/deduplication follow
/// [`LaneIndexProof::unproven`]. Empty also represents an unsupported function form, so callers
/// must not interpret it as proof that all possible indexes are in range.
#[must_use]
pub fn unproven_indexes(
    function: &MirFunction,
    validation: &MirValidationContext<'_>,
) -> Vec<UnprovenIndex> {
    LaneIndexProof::new(function, validation).map_or_else(Vec::new, |proof| proof.unproven())
}

/// Collect operand-based vector and fixed-array fault sites in first-use MIR visitor order.
///
/// Requires the function's matching type/layout/record-field tables. Equal operands share a site.
/// Device-vector `Index` and `ProvenIndex` projections are collected; fixed arrays of literal
/// capacity omit `ProvenIndex` and directly in-range signed/unsigned literals. Each access still
/// uses its own width/capacity in the emitter, with no tensor count resource for that projection.
///
/// Empty also represents rejection by [`LaneIndexProof::new`] or unresolved projection types. This
/// collection does not validate a function or establish bounds for omitted unknown types.
#[must_use]
pub fn unproven_vector_indexes(
    function: &MirFunction,
    validation: &MirValidationContext<'_>,
) -> Vec<UnprovenVectorIndex> {
    if LaneIndexProof::new(function, validation).is_none() {
        return Vec::new();
    }
    let mut places = VectorIndexPlaces {
        function,
        validation,
        found: Vec::new(),
    };
    places.visit_function(function);
    places
        .found
        .into_iter()
        .map(|index| UnprovenVectorIndex { index })
        .collect()
}

/// Vector and fixed-array index operands found while walking one function's projection types.
struct VectorIndexPlaces<'a, 'v> {
    /// Source of local and temporary base types.
    function: &'a MirFunction,
    /// Layout and field metadata for projection-by-projection type recovery.
    validation: &'a MirValidationContext<'v>,
    /// First-use order, deduplicated by operand equality across containers.
    found: Vec<MirOperand>,
}

impl MirVisitor for VectorIndexPlaces<'_, '_> {
    fn visit_place(&mut self, place: &MirPlace) {
        let mut ty = match &place.base {
            MirPlaceBase::Local(local) => crate::local_ty::local_ty(self.function, *local),
            MirPlaceBase::Temp(temp) => self.function.temp_ty(*temp),
        };
        for projection in &place.projections {
            if let (Some(base_ty), MirProjection::Index(index) | MirProjection::ProvenIndex(index)) =
                (ty, projection)
                && matches!(
                    self.validation
                        .layouts
                        .layout_for_type(base_ty)
                        .map(|layout| layout.kind),
                    Ok(crate::MirLayoutKind::DeviceVector(_))
                )
                && !self.found.contains(index)
            {
                self.found.push(index.clone());
            }
            // An element of a fixed-array record field: the run-time index is compared with the
            // field's literal capacity, the same fatal identity as a register-vector index. A
            // literal inside the capacity is proven by value; a checker-proven coordinate
            // (`ProvenIndex`) needs no site.
            if let (Some(base_ty), MirProjection::Index(index)) = (ty, projection)
                && let Some(capacity) = fixed_array_capacity(base_ty, self.validation)
                && !literal_in_capacity(index, capacity)
                && !self.found.contains(index)
            {
                self.found.push(index.clone());
            }
            ty = ty.and_then(|base_ty| projected_index_type(base_ty, projection, self.validation));
        }
        crate::visit::walk_place(self, place);
    }
}

/// Follow aliases and one tensor, vector, fixed-array, or record-field projection.
///
/// Unsupported projections and absent field metadata return `None`, stopping subsequent type
/// recognition. Alias acyclicity and valid arena IDs are upstream type-table invariants.
fn projected_index_type(
    ty: MirType,
    projection: &MirProjection,
    validation: &MirValidationContext<'_>,
) -> Option<MirType> {
    if let MirProjection::Field(name) = projection {
        return record_field_type(ty, *name, validation);
    }
    if !matches!(
        projection,
        MirProjection::Index(_) | MirProjection::ProvenIndex(_) | MirProjection::VectorLane(_)
    ) {
        return None;
    }
    let mut ty = ty;
    loop {
        match validation.types.get(ty.semantic_id()) {
            Type::Alias(_, target) => ty = MirType::semantic(*target),
            Type::Tensor(element, _)
            | Type::Vector(element, _)
            | Type::BoundedArray { element, .. } => {
                return Some(MirType::semantic(*element));
            }
            _ => return None,
        }
    }
}

/// The declared type of field `name` of the genus `ty`.
fn record_field_type(
    ty: MirType,
    name: radix_lexer::Symbol,
    validation: &MirValidationContext<'_>,
) -> Option<MirType> {
    let mut ty = ty;
    loop {
        match validation.types.get(ty.semantic_id()) {
            Type::Alias(_, target) => ty = MirType::semantic(*target),
            Type::Struct(def_id) => {
                return validation.struct_fields.get(def_id)?.get(&name).copied();
            }
            _ => return None,
        }
    }
}

/// The literal capacity of a fixed-array (`list<T, size N>`) type.
fn fixed_array_capacity(ty: MirType, validation: &MirValidationContext<'_>) -> Option<u64> {
    let mut ty = ty;
    loop {
        match validation.types.get(ty.semantic_id()) {
            Type::Alias(_, target) => ty = MirType::semantic(*target),
            Type::BoundedArray { capacity, .. } => {
                return match validation.types.get_index(*capacity) {
                    IndexExpr::Literal(count) => Some(*count),
                    _ => None,
                };
            }
            _ => return None,
        }
    }
}

/// Whether `index` is an integer literal inside `[0, capacity)`.
fn literal_in_capacity(index: &MirOperand, capacity: u64) -> bool {
    match index {
        MirOperand::Constant(MirConstant::Int(n)) => u64::try_from(*n).is_ok_and(|n| n < capacity),
        MirOperand::Constant(MirConstant::UInt(n)) => *n < capacity,
        _ => false,
    }
}

/// Whether `coordinate` is a literal `n` with `0 <= n < extent` on a literal `extent`.
fn literal_in_range(coordinate: &Sym, extent: &Sym) -> bool {
    matches!((coordinate, extent), (Sym::Const(n), Sym::Const(e)) if (0..*e).contains(n))
}

/// `Add(Mul(Div(x, e), e), Mod(x, e))` is `x` (row-major recombination).
fn simplify_add(lhs: Sym, rhs: Sym) -> Sym {
    if let (Sym::Mul(scaled, e_mul), Sym::Mod(x_mod, e_mod)) = (&lhs, &rhs)
        && let Sym::Div(x_div, e_div) = scaled.as_ref()
        && x_div == x_mod
        && e_div == e_mod
        && e_mul == e_mod
    {
        return x_mod.as_ref().clone();
    }
    Sym::Add(Box::new(lhs), Box::new(rhs))
}

/// Sort product factors for shape equality, combining literals with saturating multiplication.
///
/// This is not an overflow check; callers rely on admitted shape/guard products being meaningful.
/// Sorting permits equivalent axis products in different orders, but does not equate different
/// index-arena IDs merely because their runtime values might agree.
fn factors(sym: &Sym) -> Vec<Sym> {
    /// Flatten only multiplication: distributing sums would introduce algebraic assumptions beyond
    /// the structural lane/shape comparison used by this analysis.
    fn collect(sym: &Sym, out: &mut Vec<Sym>, constant: &mut i64) {
        match sym {
            Sym::Mul(a, b) => {
                collect(a, out, constant);
                collect(b, out, constant);
            }
            Sym::Const(n) => *constant = constant.saturating_mul(*n),
            other => out.push(other.clone()),
        }
    }
    let mut out = Vec::new();
    let mut constant = 1;
    collect(sym, &mut out, &mut constant);
    if constant != 1 {
        out.push(Sym::Const(constant));
    }
    out.sort();
    out
}

/// Normalize a dimension list like `factors`, without building a product expression first.
fn factor_product(dims: &[Sym]) -> Vec<Sym> {
    let mut out = Vec::new();
    let mut constant = 1_i64;
    for dim in dims {
        match dim {
            Sym::Const(n) => constant = constant.saturating_mul(*n),
            other => out.push(other.clone()),
        }
    }
    if constant != 1 {
        out.push(Sym::Const(constant));
    }
    out.sort();
    out
}

/// Resolve tensor aliases to declaration-order dimensions in the validation context's index arena.
///
/// Rank-one shapes use one dimension; tuples preserve each axis. Nonliteral dimensions retain their
/// index IDs. `None` means a non-tensor type or a literal too large for signed symbolic arithmetic.
/// Alias acyclicity is assumed rather than checked here.
fn tensor_type_dims(ty: MirType, validation: &MirValidationContext<'_>) -> Option<Vec<Sym>> {
    match validation.types.get(ty.semantic_id()) {
        Type::Tensor(_, shape) => match validation.types.get_index(*shape) {
            IndexExpr::Literal(count) => Some(vec![Sym::Const(i64::try_from(*count).ok()?)]),
            IndexExpr::Tuple(dims) => dims
                .iter()
                .map(|dim| match validation.types.get_index(*dim) {
                    IndexExpr::Literal(count) => Some(Sym::Const(i64::try_from(*count).ok()?)),
                    _ => Some(Sym::Dim(dim.0)),
                })
                .collect(),
            // A rank-1 dynamic extent (a generic helper formal that kept its size parameter after
            // specialization) is one opaque dimension: an unproven read of it faults, like any
            // other dynamic bound.
            _ => Some(vec![Sym::Dim(shape.0)]),
        },
        Type::Alias(_, target) => tensor_type_dims(MirType::semantic(*target), validation),
        _ => None,
    }
}

#[path = "lane_index_write_map.rs"]
mod write_map;
/// Transfer-slice facts and recognition owned by `lane_index_write_map.rs`.
pub use write_map::{LaneWriteMap, LaneWriteSelector, lane_write_maps};

#[path = "lane_index_read_map.rs"]
mod read_map;
/// Read-window dependency facts and identity-sum recognition owned by `lane_index_read_map.rs`.
pub use read_map::{LaneReadMap, lane_identity_sum, lane_read_maps};
