//! Shift views inside device kernels.
//!
//! `src.shift([dy, dx]).edge<via P>()` is a view: element `c` of the view is the
//! base element at `c + offset`, with the edge policy `P` deciding what a
//! coordinate past the edge reads. A stencil states its neighbour radius this
//! way. The view has its base tensor's shape, so on a device it needs no
//! storage of its own: this pass resolves every element read of the view onto
//! the base tensor parameter and every extent of the view onto the base's
//! extent, then drops the view's construction.
//!
//! For a view of base `B` (extents `e_0 … e_{r-1}`) read at flat index `f`,
//! the coordinates are `c_k = (f / (e_{k+1} · … · e_{r-1})) % e_k` and the read
//! becomes `B[(n_0 · e_1 + n_1) · e_2 + …]` with, for offset `s` on an axis of
//! extent `e`:
//!
//! - `edge<via clamp>`: `n = min(c + s, e - 1)` for `s > 0`, and
//!   `n = max(c, -s) + s` for `s < 0` (both stay in `[0, e)` for every `s`);
//! - `edge<via wrap>`: `n = (c + s mod e) % e`, with `s mod e` built from
//!   non-negative terms only.
//!
//! The base read is then always in range, so the only index that can fault
//! is the view index itself. For indexed reads in a lane kernel, the pass
//! requires that index to be proven in range of the view (the lane's own
//! coordinate, as a stencil reads it); any other view index is refused by
//! name rather than read without its check. For a single-block whole-tensor
//! elementwise kernel (`dst ⇇ expr`), every result lane is in range by
//! launch geometry, so validated `clamp`/`wrap` views consumed only by
//! whole-tensor elementwise operations stay intact for elementwise KIR
//! lowering (`lane/tensor.rs`) to emit the same per-lane shifted reads.
//! Kernels allow less, never mean something different: `edge<reflect>`, a
//! custom policy, a fill (`coalesce`), non-constant offsets, non-parameter
//! bases and any other whole-view use (recipe ops, lane-kernel whole reads,
//! multi-block bodies) are refused by name.
//!
//! Boundary: the pass borrows one device-resident `MirFunction` plus the
//! validation context (type table and index-guard facts) and returns a
//! rewritten clone; the input function is never mutated, and a kernel with
//! no `shift` comes back as `Ok(None)` so the caller keeps its input. Every
//! refusal is a fail-closed `ShiftViewError` (converting to `ShapeFoldError`
//! of kind `NotDeviceMaterializable`) carrying a structured
//! `ShiftViewErrorKind` and naming the refused form — never a silent
//! host-side fallback or a partial rewrite. The pass allocates memory and
//! reads nothing else: no files, no diagnostics, no target probes.
//!
//! Navigation: `static_shape_fold::fold_static_shapes` runs this pass after
//! expansion-witness folding and before shape-construction folding; the
//! index-guard facts come from `abi::LaneIndexProof`, and the folded body
//! then feeds device-plan construction.

use crate::abi::{LaneIndexProof, ParameterAliases};
use crate::shape_fold_error::{ShapeFoldError, ShapeFoldKind};
use crate::{
    MirAggregateFields, MirAggregateItem, MirBinOp, MirBuiltinEdgePolicy, MirCollectionOp,
    MirConstant, MirEdgePolicy, MirFunction, MirIntrinsic, MirLiftOp, MirLocalId, MirOperand,
    MirParamMode, MirPlace, MirPlaceBase, MirProjection, MirRuntimeCall, MirStatement,
    MirStatementKind, MirTemp, MirTempId, MirTerminatorKind, MirType, MirUnOp,
    MirValidationContext, MirValue, MirValueId, MirValueKind, visit::MirVisitor,
};
use radix_lexer::Span;
use radix_types::{IndexExpr, NumericWidth, Primitive, Type};
use std::collections::BTreeSet;

/// `edge<P>` boundary that the device lowering cannot express faithfully:
/// `edge<reflect>` and custom policies have no index-arithmetic form, so a
/// view bounded by them is refused rather than approximated.
pub const ERR_SHIFT_VIEW_POLICY: &str = "kernel shift view edge policy is not lowered on devices";
/// A shift whose result is not bounded by a supported edge policy: an
/// unbounded shift result is a new tensor, not a view of its base, and devices
/// refuse to materialize it.
pub const ERR_SHIFT_VIEW_UNBOUNDED: &str =
    "kernel shift view must have a supported edge policy on devices";
/// A shift view used other than by element read or extent: only those two
/// uses can be rewritten onto the base, so any other use (a whole-view read,
/// a second binding) is refused.
pub const ERR_SHIFT_VIEW_USE: &str =
    "kernel shift view is lowered only for element reads and extents";
/// A shift view read at an index not proven in range of the view: the read
/// moves onto an always-in-range base read, so the view index itself must
/// carry its own in-range proof first.
pub const ERR_SHIFT_VIEW_INDEX: &str =
    "kernel shift view read must be at an index proven in range of the view";
/// A shift whose base or offsets are not a tensor parameter and constants:
/// the index arithmetic is built from constant offsets against a parameter
/// base, so anything else cannot be resolved.
pub const ERR_SHIFT_VIEW_SHAPE: &str =
    "kernel shift view needs a tensor parameter base and constant offsets of its rank";

/// The largest offset magnitude a device index carries (32-bit signed).
const DEVICE_INDEX_MAX: u64 = 0x7fff_ffff;

/// Machine-matchable refusal reason for a device kernel shift view.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShiftViewErrorKind {
    /// `edge<reflect>` or a custom edge policy has no device index-arithmetic form.
    UnsupportedPolicy,
    /// A `shift` is not bounded by a single `edge<P>` call (for example `coalesce`).
    UnboundedShift,
    /// A shift view is used outside element reads, extents, or whole-tensor elementwise ops.
    UnsupportedUse,
    /// An indexed shift-view read lacks an in-range lane index proof.
    UnprovenIndex,
    /// A shift lacks a tensor parameter base, constant rank-matching offsets, or device-range wrap offsets.
    InvalidShape,
}

impl ShiftViewErrorKind {
    /// Fixed refusal detail text for this reason.
    #[must_use]
    pub const fn detail(self) -> &'static str {
        match self {
            Self::UnsupportedPolicy => ERR_SHIFT_VIEW_POLICY,
            Self::UnboundedShift => ERR_SHIFT_VIEW_UNBOUNDED,
            Self::UnsupportedUse => ERR_SHIFT_VIEW_USE,
            Self::UnprovenIndex => ERR_SHIFT_VIEW_INDEX,
            Self::InvalidShape => ERR_SHIFT_VIEW_SHAPE,
        }
    }
}

/// Owned refusal returned when a device kernel shift view cannot be lowered.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShiftViewError {
    /// Stable refusal reason.
    pub kind: ShiftViewErrorKind,
    /// Human-readable cause naming the refused form.
    pub message: String,
}

impl std::fmt::Display for ShiftViewError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for ShiftViewError {}

impl From<ShiftViewError> for ShapeFoldError {
    fn from(error: ShiftViewError) -> Self {
        Self::new(ShapeFoldKind::NotDeviceMaterializable, error.message)
    }
}

/// A refusal: the structured `kind` and its detail text with the offending
/// `what` (a view name or form) appended in parentheses.
fn refuse(kind: ShiftViewErrorKind, what: impl std::fmt::Display) -> ShiftViewError {
    ShiftViewError {
        kind,
        message: format!("{} ({what})", kind.detail()),
    }
}

/// The edge policy of a device-lowerable shift view.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShiftViewEdge {
    Clamp,
    Wrap,
}

/// One validated shift view of a single-block whole-tensor elementwise kernel.
#[derive(Debug, Clone, PartialEq)]
pub struct WholeTensorShiftView {
    /// The tensor parameter the view reads.
    pub base: MirLocalId,
    /// The constant offset of each axis.
    pub offsets: Vec<i64>,
    /// Clamp or wrap — the two policies with an index-arithmetic form.
    pub edge: ShiftViewEdge,
    /// Destination slot of the `TensorEdgePolicy` call.
    pub result: MirPlaceBase,
    /// Destination slot of the `TensorShift` call.
    pub shifted: MirPlaceBase,
    /// Dedicated offset-list and constant-element slots (each read only by
    /// this shift view's offset list / `TensorShift` call).
    pub offset_storage: Vec<MirPlaceBase>,
}

/// One resolvable shift view of a kernel.
struct ShiftView {
    /// The tensor parameter the view reads.
    base: MirLocalId,
    /// The constant offset of each axis.
    offsets: Vec<i64>,
    /// Clamp or wrap — the two policies with an index-arithmetic form.
    edge: ShiftViewEdge,
    /// Destination slot of the `TensorEdgePolicy` call.
    result: Key,
    /// Every non-parameter local and temp naming the view (the edge result and its copies).
    names: BTreeSet<Key>,
    /// The shift result (read only by the edge call).
    shifted: Key,
    /// The offsets list and its element temps, each dropped with the view
    /// when nothing else reads it.
    offset_storage: Vec<Key>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Key {
    Local(u32),
    Temp(u32),
}

impl Key {
    fn of(base: &MirPlaceBase) -> Self {
        match base {
            MirPlaceBase::Local(local) => Self::Local(local.0),
            MirPlaceBase::Temp(temp) => Self::Temp(temp.0),
        }
    }

    fn to_place_base(self) -> MirPlaceBase {
        match self {
            Self::Local(local) => MirPlaceBase::Local(MirLocalId(local)),
            Self::Temp(temp) => MirPlaceBase::Temp(MirTempId(temp)),
        }
    }

    /// The storage a bare operand names (no projections).
    fn of_operand(operand: &MirOperand) -> Option<Self> {
        match operand {
            MirOperand::Temp(temp) => Some(Self::Temp(temp.0)),
            MirOperand::Place(place) if place.projections.is_empty() => Some(Self::of(&place.base)),
            _ => None,
        }
    }
}

/// The whole-value storage a statement writes, when it writes exactly one:
/// the unprojected destination place of an assignment, a call with a
/// destination, or a construct. `None` when the statement stores nowhere or
/// writes through projections (a projected write is not a whole-value
/// binding of the base).
fn destination_key(statement: &MirStatement) -> Option<Key> {
    let place = match &statement.kind {
        MirStatementKind::Assign { place, .. }
        | MirStatementKind::RuntimeCall {
            destination: Some(place),
            ..
        }
        | MirStatementKind::Call {
            destination: Some(place),
            ..
        } => place,
        MirStatementKind::Construct { destination, .. } => destination,
        MirStatementKind::RuntimeCall { .. } | MirStatementKind::Call { .. } => return None,
    };
    place.projections.is_empty().then(|| Key::of(&place.base))
}

/// Counts every reference to a set of storage names, wherever it appears:
/// operands naming a temp or a bare place, and every place whose base is one
/// of the names. Definitions are references too, so a local defined once and
/// read once counts two.
struct References<'a> {
    names: &'a BTreeSet<Key>,
    count: usize,
}

impl MirVisitor for References<'_> {
    fn visit_operand(&mut self, operand: &MirOperand) {
        if let MirOperand::Temp(temp) = operand
            && self.names.contains(&Key::Temp(temp.0))
        {
            self.count += 1;
        }
        crate::visit::walk_operand(self, operand);
    }

    fn visit_place(&mut self, place: &MirPlace) {
        if self.names.contains(&Key::of(&place.base)) {
            self.count += 1;
        }
        crate::visit::walk_place(self, place);
    }
}

/// Total references to any of `names` in `function`, definitions included.
fn reference_count(function: &MirFunction, names: &BTreeSet<Key>) -> usize {
    let mut references = References { names, count: 0 };
    references.visit_function(function);
    references.count
}

/// Every statement of every block, in block order.
fn statements(function: &MirFunction) -> impl Iterator<Item = &MirStatement> {
    function.blocks.iter().flat_map(|block| &block.statements)
}

/// Analyze the validated shift views of a single-block whole-tensor elementwise
/// kernel.
///
/// A kernel without any `TensorShift` returns `Ok(None)`. A single-block
/// whole-tensor elementwise kernel whose shift views are all valid (`clamp` or
/// `wrap`, tensor parameter base, constant rank-matching offsets) and consumed
/// only by whole-tensor elementwise operations returns `Ok(Some(views))`.
///
/// # Errors
/// Returns a [`ShiftViewError`] naming the refused form for any invalid shift
/// view (unsupported edge policy, unbounded shift, non-parameter base,
/// non-constant offsets, wrong rank) or non-elementwise / disallowed use.
pub fn whole_tensor_shift_views(
    function: &MirFunction,
    validation: &MirValidationContext<'_>,
) -> Result<Option<Vec<WholeTensorShiftView>>, ShiftViewError> {
    let views = find_views(function, validation)?;
    if views.is_empty() {
        return Ok(None);
    }
    if !is_whole_tensor_elementwise_shift_kernel(function, &views) {
        return Err(refuse(
            ShiftViewErrorKind::UnsupportedUse,
            view_name(function, &views[0]),
        ));
    }
    Ok(Some(
        views
            .into_iter()
            .map(|view| {
                let offset_storage = view
                    .offset_storage
                    .into_iter()
                    .filter(|key| reference_count(function, &BTreeSet::from([*key])) == 2)
                    .map(Key::to_place_base)
                    .collect();
                WholeTensorShiftView {
                    base: view.base,
                    offsets: view.offsets,
                    edge: view.edge,
                    result: view.result.to_place_base(),
                    shifted: view.shifted.to_place_base(),
                    offset_storage,
                }
            })
            .collect(),
    ))
}

/// Resolve the shift views of one device kernel onto their base parameters.
///
/// A kernel without a `shift` is returned unchanged (`Ok(None)`); the input
/// function is borrowed, never mutated. A single-block whole-tensor elementwise
/// kernel whose views are all valid whole-tensor reads keeps its shift-view
/// definitions (retargeting any view `TensorExtent` reads onto the base) so
/// elementwise KIR lowering emits per-lane shifted reads directly.
///
/// # Errors
/// Returns a [`ShiftViewError`] naming the refused form: an unsupported edge
/// policy, an unbounded shift, a non-parameter base or non-constant offsets,
/// a use other than an element read, extent, or whole-tensor elementwise
/// operand, or a view read at an index not proven in range of the view.
pub fn resolve_kernel_shift_views(
    function: &MirFunction,
    validation: &MirValidationContext<'_>,
) -> Result<Option<MirFunction>, ShiftViewError> {
    let views = find_views(function, validation)?;
    if views.is_empty() {
        return Ok(None);
    }
    if is_whole_tensor_elementwise_shift_kernel(function, &views) {
        let mut resolved = function.clone();
        for view in &views {
            retarget_extents(&mut resolved, view);
        }
        return Ok((resolved != *function).then_some(resolved));
    }
    let mut resolved = function.clone();
    for view in &views {
        retarget_extents(&mut resolved, view);
        drop_construction(&mut resolved, view);
    }
    // The view index must be proven in range of the view before the read is
    // moved onto the always-in-range base read. The view has its base's
    // shape, so the proof asks about the base parameter at the view index.
    // A read at the lane's own coordinate is the row-major recombination of
    // coordinates the proof has already placed in range on every axis; those
    // coordinates are kept so the rewrite need not divide them back out.
    let proof = LaneIndexProof::new(&resolved, validation);
    let mut coordinates = Vec::new();
    for view in &views {
        for index in view_read_indexes(&resolved, view) {
            let proven = proof
                .as_ref()
                .is_some_and(|proof| proof.index_guards(view.base, &index, false).is_empty());
            if !proven {
                return Err(refuse(
                    ShiftViewErrorKind::UnprovenIndex,
                    view_name(function, view),
                ));
            }
            if let Some(axes) = proof
                .as_ref()
                .and_then(|proof| proof.proven_coordinates(view.base, &index))
            {
                coordinates.push((view.base, index, axes));
            }
        }
    }
    drop(proof);
    let mut rewriter = Rewriter {
        coordinates,
        next_temp: resolved
            .temps
            .iter()
            .map(|temp| temp.id.0 + 1)
            .max()
            .unwrap_or(0),
        next_value: statements(&resolved)
            .filter_map(|statement| match &statement.kind {
                MirStatementKind::Assign { value, .. } => Some(value.id.0 + 1),
                _ => None,
            })
            .max()
            .unwrap_or(0),
        new_temps: Vec::new(),
        validation,
    };
    for view in &views {
        rewriter.rewrite_reads(&mut resolved, view)?;
    }
    resolved.temps.extend(rewriter.new_temps);
    for view in &views {
        let mut names = view.names.clone();
        names.insert(view.shifted);
        if reference_count(&resolved, &names) != 0 {
            return Err(refuse(
                ShiftViewErrorKind::UnsupportedUse,
                view_name(function, view),
            ));
        }
    }
    Ok(Some(resolved))
}

/// The view's name for refusal messages: its offsets and its base
/// parameter's source name (or id when the local is unnamed).
fn view_name(function: &MirFunction, view: &ShiftView) -> String {
    let base = function
        .locals
        .iter()
        .find(|local| local.id == view.base)
        .and_then(|local| local.name)
        .map_or_else(|| format!("_{}", view.base.0), |name| format!("{name:?}"));
    format!("shift {:?} of parameter {base}", view.offsets)
}

/// Every `tensor_shift` of the kernel, each with its edge view.
fn find_views(
    function: &MirFunction,
    validation: &MirValidationContext<'_>,
) -> Result<Vec<ShiftView>, ShiftViewError> {
    let mut views = Vec::new();
    for statement in statements(function) {
        let MirStatementKind::RuntimeCall { call, .. } = &statement.kind else {
            continue;
        };
        if call.intrinsic != MirIntrinsic::Collection(MirCollectionOp::TensorShift) {
            continue;
        }
        let shifted = destination_key(statement).ok_or_else(|| {
            refuse(
                ShiftViewErrorKind::UnsupportedUse,
                "shift result is not stored",
            )
        })?;
        let (base, offsets, offset_storage) = shift_operands(function, validation, call)?;
        let (edge, view) = limes_of(function, shifted, &offsets)?;
        if edge == ShiftViewEdge::Wrap
            && offsets
                .iter()
                .any(|offset| offset.unsigned_abs() > DEVICE_INDEX_MAX)
        {
            return Err(refuse(
                ShiftViewErrorKind::InvalidShape,
                "a wrap offset exceeds the device index range",
            ));
        }
        let names = view_names(function, view);
        // Each name of the view is written once: dropping its definition
        // must not drop another value stored into the same local.
        for name in &names {
            let writes = statements(function)
                .filter(|statement| destination_key(statement) == Some(*name))
                .count();
            if writes != 1 {
                return Err(refuse(
                    ShiftViewErrorKind::UnsupportedUse,
                    "a view binding is written again",
                ));
            }
        }
        views.push(ShiftView {
            base,
            offsets,
            edge,
            result: view,
            names,
            shifted,
            offset_storage,
        });
    }
    Ok(views)
}

/// The base parameter, the constant offsets and the offsets list of a shift.
fn shift_operands(
    function: &MirFunction,
    validation: &MirValidationContext<'_>,
    call: &MirRuntimeCall,
) -> Result<(MirLocalId, Vec<i64>, Vec<Key>), ShiftViewError> {
    let [base, offsets] = call.args.as_slice() else {
        return Err(refuse(ShiftViewErrorKind::InvalidShape, "shift arity"));
    };
    let base = match Key::of_operand(base) {
        Some(Key::Local(local)) => ParameterAliases::new(function).resolve(MirLocalId(local)),
        _ => {
            return Err(refuse(
                ShiftViewErrorKind::InvalidShape,
                "base is not a parameter",
            ));
        }
    };
    let Some(param) = function.params.iter().find(|param| param.local == base) else {
        return Err(refuse(
            ShiftViewErrorKind::InvalidShape,
            "base is not a parameter",
        ));
    };
    let list = Key::of_operand(offsets);
    let items = list
        .and_then(|key| {
            statements(function).find_map(|statement| match &statement.kind {
                MirStatementKind::Construct {
                    destination,
                    aggregate,
                } if destination.projections.is_empty() && Key::of(&destination.base) == key => {
                    Some(aggregate)
                }
                _ => None,
            })
        })
        .and_then(|aggregate| match &aggregate.fields {
            MirAggregateFields::Ordered(items) => Some(items),
            _ => None,
        })
        .ok_or_else(|| {
            refuse(
                ShiftViewErrorKind::InvalidShape,
                "offsets are not a list literal",
            )
        })?;
    let mut storage: Vec<Key> = list.into_iter().collect();
    let offsets = items
        .iter()
        .map(|item| match item {
            MirAggregateItem::Operand(operand) => {
                if let Some(key) = Key::of_operand(operand) {
                    storage.push(key);
                }
                constant_value(function, operand, 0)
            }
            MirAggregateItem::Spread(_) => None,
        })
        .collect::<Option<Vec<_>>>()
        .ok_or_else(|| {
            refuse(
                ShiftViewErrorKind::InvalidShape,
                "offsets are not constants",
            )
        })?;
    if tensor_rank(param.ty, validation) != Some(offsets.len()) {
        return Err(refuse(
            ShiftViewErrorKind::InvalidShape,
            "offsets do not match the rank",
        ));
    }
    Ok((base, offsets, storage))
}

/// The integer constant an offset operand holds: a literal, or a single
/// definition that negates or copies one (`-1` lowers to `neg const 1`).
fn constant_value(function: &MirFunction, operand: &MirOperand, depth: u32) -> Option<i64> {
    match operand {
        MirOperand::Constant(MirConstant::Int(value)) => return Some(*value),
        MirOperand::Constant(MirConstant::UInt(value)) => return i64::try_from(*value).ok(),
        _ => {}
    }
    let key = Key::of_operand(operand)?;
    if depth > 8 {
        return None;
    }
    let mut definitions =
        statements(function).filter(|statement| destination_key(statement) == Some(key));
    let (Some(definition), None) = (definitions.next(), definitions.next()) else {
        return None;
    };
    let MirStatementKind::Assign { value, .. } = &definition.kind else {
        return None;
    };
    match &value.kind {
        MirValueKind::Operand(inner) => constant_value(function, inner, depth + 1),
        MirValueKind::Unary {
            op: crate::MirUnOp::Neg,
            operand,
        } => constant_value(function, operand, depth + 1)?.checked_neg(),
        _ => None,
    }
}

/// The rank of a tensor type; `None` when `ty` is not a ranked tensor.
fn tensor_rank(ty: MirType, validation: &MirValidationContext<'_>) -> Option<usize> {
    match validation.types.get(ty.semantic_id()) {
        Type::Tensor(_, shape) => match validation.types.get_index(*shape) {
            IndexExpr::Literal(_) => Some(1),
            IndexExpr::Tuple(dims) => Some(dims.len()),
            _ => None,
        },
        Type::Alias(_, target) => tensor_rank(MirType::semantic(*target), validation),
        _ => None,
    }
}

/// Whether `function` is a single-block whole-tensor elementwise body whose
/// shift views are consumed only as unprojected whole-tensor elementwise
/// operands (or whole-tensor copies/returns), with no lane parameter, no
/// recipe ops, and no indexed view reads.
fn is_whole_tensor_elementwise_shift_kernel(function: &MirFunction, views: &[ShiftView]) -> bool {
    if function
        .params
        .iter()
        .any(|param| param.mode == MirParamMode::Lane)
    {
        return false;
    }
    let [block] = function.blocks.as_slice() else {
        return false;
    };
    if !matches!(block.terminator.kind, MirTerminatorKind::Return(_)) {
        return false;
    }
    for statement in &block.statements {
        if let MirStatementKind::RuntimeCall { call, .. } = &statement.kind {
            match &call.intrinsic {
                MirIntrinsic::Collection(op) if crate::collection_recipe_ops::is_recipe_op(*op) => {
                    return false;
                }
                MirIntrinsic::ThreadReduce(_) | MirIntrinsic::Scan(_) => return false,
                _ => {}
            }
        }
    }
    if views
        .iter()
        .any(|view| !view_read_indexes(function, view).is_empty())
    {
        return false;
    }
    let all_view_names: BTreeSet<Key> = views
        .iter()
        .flat_map(|view| view.names.iter().copied())
        .collect();
    for statement in &block.statements {
        if !statement_references_any(statement, &all_view_names) {
            continue;
        }
        if destination_key(statement).is_some_and(|dest| all_view_names.contains(&dest)) {
            continue;
        }
        if !is_whole_tensor_view_consumer(statement, &all_view_names) {
            return false;
        }
    }
    if let MirTerminatorKind::Return(Some(operand)) = &block.terminator.kind
        && operand_references_any(operand, &all_view_names)
        && Key::of_operand(operand).is_none()
    {
        return false;
    }
    true
}

/// Whether `statement` references any key in `names` (anywhere in operands or places).
fn statement_references_any(statement: &MirStatement, names: &BTreeSet<Key>) -> bool {
    let mut refs = References { names, count: 0 };
    refs.visit_stmt(statement);
    refs.count > 0
}

/// Whether `operand` references any key in `names`.
fn operand_references_any(operand: &MirOperand, names: &BTreeSet<Key>) -> bool {
    let mut refs = References { names, count: 0 };
    refs.visit_operand(operand);
    refs.count > 0
}

/// Whether `statement` references any key in `names` through a non-empty place projection.
fn statement_has_projected_view_use(statement: &MirStatement, names: &BTreeSet<Key>) -> bool {
    struct Projected<'a> {
        names: &'a BTreeSet<Key>,
        found: bool,
    }
    impl MirVisitor for Projected<'_> {
        fn visit_place(&mut self, place: &MirPlace) {
            if self.names.contains(&Key::of(&place.base)) && !place.projections.is_empty() {
                self.found = true;
            }
            crate::visit::walk_place(self, place);
        }
    }
    let mut projected = Projected {
        names,
        found: false,
    };
    projected.visit_stmt(statement);
    projected.found
}

/// Whether `statement` is an admitted whole-tensor elementwise consumer of
/// shift-view operands (all view uses unprojected, destination unprojected).
fn is_whole_tensor_view_consumer(statement: &MirStatement, view_names: &BTreeSet<Key>) -> bool {
    if statement_has_projected_view_use(statement, view_names) {
        return false;
    }
    match &statement.kind {
        MirStatementKind::Assign { place, value } => {
            if !place.projections.is_empty() {
                return false;
            }
            match &value.kind {
                MirValueKind::Operand(_) | MirValueKind::TensorExtent { .. } => true,
                MirValueKind::Unary { op, .. } => {
                    *op == MirUnOp::Neg
                        || crate::collection_recipe_ops::is_admitted_tensor_unary(*op)
                }
                MirValueKind::Binary { op, .. } => matches!(
                    op,
                    MirBinOp::Add
                        | MirBinOp::Sub
                        | MirBinOp::Mul
                        | MirBinOp::Div
                        | MirBinOp::BitAnd
                        | MirBinOp::BitOr
                        | MirBinOp::BitXor
                        | MirBinOp::Shl
                        | MirBinOp::Shr
                ),
                _ => false,
            }
        }
        MirStatementKind::RuntimeCall {
            destination: Some(destination),
            call,
        } => {
            if !destination.projections.is_empty() {
                return false;
            }
            match &call.intrinsic {
                MirIntrinsic::TensorLift(op) => *op != MirLiftOp::Coalesce,
                MirIntrinsic::Collection(op) => {
                    (crate::collection_recipe_ops::is_elementwise_collection_op(*op)
                        && !matches!(
                            op,
                            MirCollectionOp::TensorExpand | MirCollectionOp::TensorShift
                        ))
                        || matches!(
                            op,
                            MirCollectionOp::TensorMath(_)
                                | MirCollectionOp::TensorMath2(_)
                                | MirCollectionOp::TensorLdexp
                                | MirCollectionOp::TensorFma
                        )
                }
                _ => false,
            }
        }
        MirStatementKind::RuntimeCall {
            destination: None, ..
        }
        | MirStatementKind::Call { .. }
        | MirStatementKind::Construct { .. } => false,
    }
}

/// The edge policy and result of the one edge call that bounds `shifted`.
fn limes_of(
    function: &MirFunction,
    shifted: Key,
    offsets: &[i64],
) -> Result<(ShiftViewEdge, Key), ShiftViewError> {
    let mut found = None;
    for statement in statements(function) {
        let MirStatementKind::RuntimeCall { call, .. } = &statement.kind else {
            continue;
        };
        let MirIntrinsic::TensorEdgePolicy(policy) = &call.intrinsic else {
            continue;
        };
        if call.args.first().and_then(Key::of_operand) != Some(shifted) {
            continue;
        }
        let edge = match policy {
            MirEdgePolicy::Builtin(MirBuiltinEdgePolicy::Clamp) => ShiftViewEdge::Clamp,
            MirEdgePolicy::Builtin(MirBuiltinEdgePolicy::Wrap) => ShiftViewEdge::Wrap,
            MirEdgePolicy::Builtin(MirBuiltinEdgePolicy::Reflect) => {
                return Err(refuse(
                    ShiftViewErrorKind::UnsupportedPolicy,
                    "reflect policy",
                ));
            }
            MirEdgePolicy::Custom { .. } => {
                return Err(refuse(
                    ShiftViewErrorKind::UnsupportedPolicy,
                    "custom edge policy",
                ));
            }
        };
        let view = destination_key(statement).ok_or_else(|| {
            refuse(
                ShiftViewErrorKind::UnsupportedUse,
                "edge result is not stored",
            )
        })?;
        found = Some((edge, view));
    }
    let found = found.ok_or_else(|| {
        refuse(
            ShiftViewErrorKind::UnboundedShift,
            format!("shift {offsets:?}"),
        )
    })?;
    // The shift result is written once and read only by its limes call.
    if reference_count(function, &BTreeSet::from([shifted])) != 2 {
        return Err(refuse(
            ShiftViewErrorKind::UnboundedShift,
            format!("shift {offsets:?}"),
        ));
    }
    Ok(found)
}

/// The view's result and every non-parameter whole-value copy of it.
/// Writes into a function parameter (such as `dst = view` from `dst ⇇ view`)
/// are output stores, not dead view aliases.
fn view_names(function: &MirFunction, view: Key) -> BTreeSet<Key> {
    let mut names = BTreeSet::from([view]);
    loop {
        let before = names.len();
        for statement in statements(function) {
            if let MirStatementKind::Assign { place, value } = &statement.kind
                && place.projections.is_empty()
                && !matches!(place.base, MirPlaceBase::Local(local)
                    if function.params.iter().any(|param| param.local == local))
                && let MirValueKind::Operand(source) = &value.kind
                && Key::of_operand(source).is_some_and(|key| names.contains(&key))
            {
                names.insert(Key::of(&place.base));
            }
        }
        if names.len() == before {
            return names;
        }
    }
}

/// `extent view axis k` reads `extent base axis k`: the view has its base's
/// shape.
fn retarget_extents(function: &mut MirFunction, view: &ShiftView) {
    for block in &mut function.blocks {
        for statement in &mut block.statements {
            if let MirStatementKind::Assign { value, .. } = &mut statement.kind
                && let MirValueKind::TensorExtent { tensor, .. } = &mut value.kind
                && Key::of_operand(tensor).is_some_and(|key| view.names.contains(&key))
            {
                *tensor = MirOperand::Place(MirPlace::local(view.base));
            }
        }
    }
}

/// Drop the shift, the edge resolution, the view copies and (when nothing else reads
/// it) the offsets list.
fn drop_construction(function: &mut MirFunction, view: &ShiftView) {
    // An offsets list (or one of its element temps) read only by this shift
    // has exactly two references: its definition and that one read.
    let dead_storage: BTreeSet<Key> = view
        .offset_storage
        .iter()
        .copied()
        .filter(|key| reference_count(function, &BTreeSet::from([*key])) == 2)
        .collect();
    for block in &mut function.blocks {
        block.statements.retain(|statement| {
            let Some(key) = destination_key(statement) else {
                return true;
            };
            !(key == view.shifted || view.names.contains(&key) || dead_storage.contains(&key))
        });
    }
}

/// The flat index of every element read of the view.
fn view_read_indexes(function: &MirFunction, view: &ShiftView) -> Vec<MirOperand> {
    struct Reads<'a> {
        names: &'a BTreeSet<Key>,
        found: Vec<MirOperand>,
    }
    impl MirVisitor for Reads<'_> {
        fn visit_place(&mut self, place: &MirPlace) {
            if self.names.contains(&Key::of(&place.base))
                && let Some(MirProjection::Index(index) | MirProjection::ProvenIndex(index)) =
                    place.projections.first()
            {
                self.found.push(index.clone());
            }
            crate::visit::walk_place(self, place);
        }
    }
    let mut reads = Reads {
        names: &view.names,
        found: Vec::new(),
    };
    reads.visit_function(function);
    reads.found
}

/// Mints the index arithmetic that moves a view read onto its base.
struct Rewriter<'a> {
    /// Proven coordinates of view reads, by base parameter and flat view index.
    coordinates: Vec<(MirLocalId, MirOperand, Vec<MirOperand>)>,
    next_temp: u32,
    next_value: u32,
    new_temps: Vec<MirTemp>,
    /// The validated type table, for the index arithmetic type's constant bound.
    validation: &'a MirValidationContext<'a>,
}

impl Rewriter<'_> {
    /// Mint a fresh temp of `ty`; the temp is collected into `new_temps` for
    /// the function's temp table.
    fn temp(&mut self, ty: MirType, span: Span) -> MirTempId {
        let id = MirTempId(self.next_temp);
        self.next_temp += 1;
        self.new_temps.push(MirTemp { id, ty, span });
        id
    }

    /// Append `kind` into a fresh temp of `ty` with a fresh value id and
    /// return the temp as the operand naming the result.
    fn assign(
        &mut self,
        out: &mut Vec<MirStatement>,
        ty: MirType,
        kind: MirValueKind,
        span: Span,
    ) -> MirOperand {
        let temp = self.temp(ty, span);
        let id = MirValueId(self.next_value);
        self.next_value += 1;
        out.push(MirStatement {
            kind: MirStatementKind::Assign {
                place: MirPlace::temp(temp),
                value: MirValue { id, kind, ty, span },
            },
            span,
        });
        MirOperand::Temp(temp)
    }

    /// A binary computation into a fresh temp.
    fn binary(
        &mut self,
        out: &mut Vec<MirStatement>,
        ty: MirType,
        op: MirBinOp,
        lhs: MirOperand,
        rhs: MirOperand,
        span: Span,
    ) -> MirOperand {
        self.assign(out, ty, MirValueKind::Binary { op, lhs, rhs }, span)
    }

    /// A `maximus`/`minimus` runtime call into a fresh temp: an extremum is
    /// a collection op, not a `MirBinOp`.
    fn extremum(
        &mut self,
        out: &mut Vec<MirStatement>,
        ty: MirType,
        op: MirCollectionOp,
        lhs: MirOperand,
        rhs: MirOperand,
        span: Span,
    ) -> MirOperand {
        let temp = self.temp(ty, span);
        out.push(MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::temp(temp)),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Collection(op),
                    args: vec![lhs, rhs],
                    return_ty: ty,
                },
            },
            span,
        });
        MirOperand::Temp(temp)
    }

    /// An integer constant into a fresh temp of `ty` — the index arithmetic
    /// combines operands, so constants must be operands like the rest.
    fn constant(
        &mut self,
        out: &mut Vec<MirStatement>,
        ty: MirType,
        value: i64,
        span: Span,
    ) -> MirOperand {
        self.assign(
            out,
            ty,
            MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(value))),
            span,
        )
    }

    /// The base flat index of the view read at flat `index` (type `ty`).
    fn base_index(
        &mut self,
        out: &mut Vec<MirStatement>,
        view: &ShiftView,
        index: &MirOperand,
        ty: MirType,
        span: Span,
    ) -> MirOperand {
        let rank = view.offsets.len();
        // A read whose coordinates the proof recovered uses them directly:
        // they are already in range, and a division per axis per read is the
        // costliest part of a stencil's index arithmetic on a GPU. The proof
        // keys coordinates by the read's original index operand, so recover
        // them before the index is normalized below.
        let known = self
            .coordinates
            .iter()
            .find(|(base, read, axes)| *base == view.base && read == index && axes.len() == rank)
            .map(|(_, _, axes)| axes.clone());
        // A lane coordinate over a literal extent arrives as a ranged view of
        // its plain carrier, but a `TensorExtent` result and a
        // `Minimum`/`Maximum` clamp accept only a bare or sized `numerus`, so
        // arithmetic minted at the ranged type fails revalidation. Normalize
        // the index to its plain carrier once (a typed copy, as coordinates
        // are narrowed below) and mint every extent, extremum, and binary op
        // at that type.
        let plain_ty = self.plain_index_ty(ty);
        let index = if plain_ty.semantic_id() == ty.semantic_id() {
            index.clone()
        } else {
            self.assign(out, plain_ty, MirValueKind::Operand(index.clone()), span)
        };
        let ty = plain_ty;
        let extents: Vec<MirOperand> = (0..rank)
            .map(|axis| {
                self.assign(
                    out,
                    ty,
                    MirValueKind::TensorExtent {
                        tensor: MirOperand::Place(MirPlace::local(view.base)),
                        axis: u32::try_from(axis).unwrap_or(u32::MAX),
                    },
                    span,
                )
            })
            .collect();
        // Coordinates, last axis first: c_k = rest % e_k, rest = rest / e_k.
        let mut coordinates = vec![MirOperand::Constant(MirConstant::Int(0)); rank];
        let mut rest = index.clone();
        for axis in (0..rank).rev() {
            if let Some(known) = &known {
                // A lane coordinate is wider than the index arithmetic; a typed
                // copy narrows it, as lowering narrows coordinates elsewhere.
                coordinates[axis] =
                    self.assign(out, ty, MirValueKind::Operand(known[axis].clone()), span);
                continue;
            }
            if axis == 0 {
                coordinates[0] = rest.clone();
            } else {
                coordinates[axis] = self.binary(
                    out,
                    ty,
                    MirBinOp::Mod,
                    rest.clone(),
                    extents[axis].clone(),
                    span,
                );
                rest = self.binary(out, ty, MirBinOp::Div, rest, extents[axis].clone(), span);
            }
        }
        let mut flat: Option<MirOperand> = None;
        for axis in 0..rank {
            let moved = self.moved_coordinate(
                out,
                view.edge,
                coordinates[axis].clone(),
                &extents[axis],
                view.offsets[axis],
                ty,
                span,
            );
            flat = Some(match flat {
                None => moved,
                Some(prefix) => {
                    let scaled =
                        self.binary(out, ty, MirBinOp::Mul, prefix, extents[axis].clone(), span);
                    self.binary(out, ty, MirBinOp::Add, scaled, moved, span)
                }
            });
        }
        flat.unwrap_or_else(|| index.clone())
    }

    /// The plain integer carrier of a ranged index type, or `ty` itself.
    ///
    /// A ranged (or witness-ranged) index unwraps to the sized carrier of
    /// its width — the bare `numerus` for a 64-bit width, or when no sized
    /// carrier is interned in the validated arena — mirroring mir-lower's
    /// `unwrap_ranged_int_carrier` for row-major linear index arithmetic.
    /// Every other index type passes through untouched, so reads already
    /// minted at a validator-accepted type are rewritten exactly as before.
    fn plain_index_ty(&self, ty: MirType) -> MirType {
        let table = self.validation.types.as_table();
        let mut kind = table.get(ty.semantic_id());
        while let Type::Alias(_, target) = kind {
            kind = table.get(*target);
        }
        let width = match kind {
            Type::RangedInt { width, .. } | Type::WitnessRangedInt { width, .. } => *width,
            _ => return ty,
        };
        if width == NumericWidth::I64 {
            return MirType::semantic(table.primitive(Primitive::Int));
        }
        MirType::semantic(
            table
                .find_sized_numeric(Primitive::Int, width)
                .unwrap_or_else(|| table.primitive(Primitive::Int)),
        )
    }

    /// The largest integer constant the index arithmetic type admits, capped
    /// at the u32 extent range; `None` when the type bounds nothing smaller
    /// (a machine-width `int`, an `inf` width, or a 64-bit bits slot).
    fn index_bound(&self, ty: MirType) -> Option<u64> {
        let table = self.validation.types.as_table();
        let mut kind = table.get(ty.semantic_id());
        while let Type::Alias(_, target) = kind {
            kind = table.get(*target);
        }
        let hi = match kind {
            Type::SizedNumeric(Primitive::Int, width)
            | Type::ModularWord(width)
            | Type::SaturatingWord(width) => width.integer_range().map_or(u64::MAX, |(_, hi)| {
                u64::try_from(hi.max(0)).unwrap_or(u64::MAX)
            }),
            Type::RangedInt { hi, .. } => u64::try_from((*hi).max(0)).unwrap_or(u64::MAX),
            // Bits slots admit any nonnegative pattern of their width.
            Type::Bits(width) if u32::from(width.bits()) < 64 => {
                (1u64 << u32::from(width.bits())) - 1
            }
            _ => return None,
        };
        Some(hi.min(u64::from(u32::MAX)))
    }

    /// Coordinate `c` (in `[0, e)`) moved by offset `s` under the edge policy;
    /// every intermediate is non-negative.
    #[allow(clippy::too_many_arguments)]
    fn moved_coordinate(
        &mut self,
        out: &mut Vec<MirStatement>,
        edge: ShiftViewEdge,
        coordinate: MirOperand,
        extent: &MirOperand,
        offset: i64,
        ty: MirType,
        span: Span,
    ) -> MirOperand {
        if offset == 0 {
            return coordinate;
        }
        // A clamp offset keeps its magnitude up to the u32 extent range: the
        // shapes below saturate against the extent (`min` with the room, or
        // `max(c, mag) - mag`), so any magnitude at least the room moves onto
        // the same element. The minted constant must also fit the index
        // arithmetic type (`integer_constant_fits` range-checks constants),
        // so the magnitude is capped at the type's upper bound as well: a
        // machine-width index keeps the full extent range; a narrower one caps
        // where its representable extents cap, which saturates identically.
        let magnitude = offset.unsigned_abs().min(u64::from(u32::MAX));
        let magnitude = match self.index_bound(ty) {
            Some(hi) => magnitude.min(hi),
            None => magnitude,
        };
        let magnitude = self.constant(out, ty, i64::try_from(magnitude).unwrap_or(i64::MAX), span);
        match edge {
            ShiftViewEdge::Clamp if offset > 0 => {
                // `min(c + min(s, e - 1), e - 1)`: equal to `min(c + s, e - 1)`
                // and never past `2e - 2`, so the sum cannot overflow.
                let one = self.constant(out, ty, 1, span);
                let last = self.binary(out, ty, MirBinOp::Sub, extent.clone(), one, span);
                let step = self.extremum(
                    out,
                    ty,
                    MirCollectionOp::Minimum,
                    magnitude,
                    last.clone(),
                    span,
                );
                let moved = self.binary(out, ty, MirBinOp::Add, coordinate, step, span);
                self.extremum(out, ty, MirCollectionOp::Minimum, moved, last, span)
            }
            ShiftViewEdge::Clamp => {
                let floor = self.extremum(
                    out,
                    ty,
                    MirCollectionOp::Maximum,
                    coordinate,
                    magnitude.clone(),
                    span,
                );
                self.binary(out, ty, MirBinOp::Sub, floor, magnitude, span)
            }
            ShiftViewEdge::Wrap => {
                // `s mod e` from non-negative terms: `|s| % e` for `s > 0`,
                // `e - |s| % e` for `s < 0` (at most `e`, so the sum stays
                // below `2e` and one `% e` lands it in range).
                let reduced = self.binary(out, ty, MirBinOp::Mod, magnitude, extent.clone(), span);
                let step = if offset > 0 {
                    reduced
                } else {
                    self.binary(out, ty, MirBinOp::Sub, extent.clone(), reduced, span)
                };
                let moved = self.binary(out, ty, MirBinOp::Add, coordinate, step, span);
                self.binary(out, ty, MirBinOp::Mod, moved, extent.clone(), span)
            }
        }
    }

    /// Rewrite every element read of `view` onto its base parameter.
    fn rewrite_reads(
        &mut self,
        function: &mut MirFunction,
        view: &ShiftView,
    ) -> Result<(), ShiftViewError> {
        let types = OperandTypes::new(function);
        for block in &mut function.blocks {
            let mut statements = Vec::with_capacity(block.statements.len());
            for mut statement in std::mem::take(&mut block.statements) {
                let span = statement.span;
                let mut prefix = Vec::new();
                for operand in statement_operands(&mut statement) {
                    self.rewrite_operand(&mut prefix, operand, view, &types, span)?;
                }
                statements.extend(prefix);
                statements.push(statement);
            }
            let span = block.terminator.span;
            let mut prefix = Vec::new();
            for operand in terminator_operands(&mut block.terminator.kind) {
                self.rewrite_operand(&mut prefix, operand, view, &types, span)?;
            }
            statements.extend(prefix);
            block.statements = statements;
        }
        Ok(())
    }

    /// Rewrite `operand` when it is an element read of `view`: emit the base
    /// index arithmetic into `out` and retarget the place onto the base
    /// parameter. Every other operand passes through untouched.
    fn rewrite_operand(
        &mut self,
        out: &mut Vec<MirStatement>,
        operand: &mut MirOperand,
        view: &ShiftView,
        types: &OperandTypes,
        span: Span,
    ) -> Result<(), ShiftViewError> {
        let MirOperand::Place(place) = operand else {
            return Ok(());
        };
        if !view.names.contains(&Key::of(&place.base)) {
            return Ok(());
        }
        let Some(MirProjection::Index(index) | MirProjection::ProvenIndex(index)) =
            place.projections.first()
        else {
            return Err(refuse(
                ShiftViewErrorKind::UnsupportedUse,
                "whole-view read",
            ));
        };
        let ty = types.of(index).ok_or_else(|| {
            refuse(
                ShiftViewErrorKind::UnsupportedUse,
                "view index has no integer type",
            )
        })?;
        let index = index.clone();
        let base_index = self.base_index(out, view, &index, ty, span);
        place.base = MirPlaceBase::Local(view.base);
        // Every moved coordinate lies in `[0, extent)` of its base axis by
        // construction (clamped or wrapped), and the recombination uses the
        // base's own extents, so the base read is in range: a proof by
        // construction, not a check the consumer must keep.
        place.projections[0] = MirProjection::ProvenIndex(base_index);
        Ok(())
    }
}

/// The declared type of a temp or local operand, for typing the minted index
/// arithmetic.
struct OperandTypes {
    temps: std::collections::BTreeMap<u32, MirType>,
    locals: std::collections::BTreeMap<u32, MirType>,
}

impl OperandTypes {
    fn new(function: &MirFunction) -> Self {
        Self {
            temps: function
                .temps
                .iter()
                .map(|temp| (temp.id.0, temp.ty))
                .collect(),
            locals: function
                .locals
                .iter()
                .map(|local| (local.id.0, local.ty))
                .collect(),
        }
    }

    fn of_key(&self, key: Key) -> Option<MirType> {
        match key {
            Key::Temp(temp) => self.temps.get(&temp).copied(),
            Key::Local(local) => self.locals.get(&local).copied(),
        }
    }

    fn of(&self, operand: &MirOperand) -> Option<MirType> {
        self.of_key(Key::of_operand(operand)?)
    }
}

/// The read operands of a statement that can hold a view element read.
fn statement_operands(statement: &mut MirStatement) -> Vec<&mut MirOperand> {
    match &mut statement.kind {
        MirStatementKind::Assign { value, .. } => match &mut value.kind {
            MirValueKind::Operand(operand) | MirValueKind::Unary { operand, .. } => vec![operand],
            MirValueKind::Binary { lhs, rhs, .. } => vec![lhs, rhs],
            _ => Vec::new(),
        },
        MirStatementKind::Call { args, .. } => args.iter_mut().collect(),
        MirStatementKind::RuntimeCall { call, .. } => call.args.iter_mut().collect(),
        MirStatementKind::Construct { aggregate, .. } => match &mut aggregate.fields {
            MirAggregateFields::Ordered(items) => items
                .iter_mut()
                .map(|item| match item {
                    MirAggregateItem::Operand(operand) | MirAggregateItem::Spread(operand) => {
                        operand
                    }
                })
                .collect(),
            _ => Vec::new(),
        },
    }
}

/// The read operands of a terminator that can hold a view element read
/// (branch condition, switch value, returns, try-call arguments).
fn terminator_operands(kind: &mut MirTerminatorKind) -> Vec<&mut MirOperand> {
    match kind {
        MirTerminatorKind::Return(Some(operand))
        | MirTerminatorKind::ReturnError(operand)
        | MirTerminatorKind::Branch {
            condition: operand, ..
        }
        | MirTerminatorKind::Switch { value: operand, .. } => vec![operand],
        MirTerminatorKind::TryCall { args, .. } => args.iter_mut().collect(),
        _ => Vec::new(),
    }
}

#[cfg(test)]
#[path = "kernel_shift_view_test.rs"]
mod tests;
