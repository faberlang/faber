//! HIR expression typing, expected-type propagation, and contextual rewrites.
//!
//! This is the expression dispatcher within typechecking, after resolution and
//! AST-to-HIR lowering. `stmt` and `item` own statement/declaration traversal;
//! sibling modules own operator (`ops`), call (`call`, `intrinsics`), access
//! (`access`), conversion (`convert`), control-flow (`control`), and store
//! (`store`) rules. This file coordinates those rules and owns literal-constructor
//! shaping, iteration binder setup, and the final expected-type/store boundary.
//!
//! Inputs are mutable HIR, an optional expected `TypeId`, and the checker's
//! scopes, function/error/async context, declaration metadata, inference state,
//! and matching type/index/symbol arenas. IDs must be local to that analysis;
//! `check_program` seeds fresh identities before rewrites allocate children.
//! A store caller supplies `pending_store` for one node, not its operands.
//! `None` expected type requests synthesis, not permission to guess a collection
//! shape; some literals and inferred constructors therefore require context.
//!
//! The normal exit returns a store-facing type and records a resolved type on
//! `expr.ty`; those types can differ for an optional/union member. An inserted
//! widening instead annotates a new outer node and preserves the operand type.
//! Early preflight/refusal exits do not all annotate the node or run
//! the final store rules. A returned non-error type alone is not success: some
//! named refusals deliberately return the expected type to suppress cascades.
//! The coordinator finalizes inference and publishes presentation, shape, and
//! tensor-edge facts in `typecheck_with_config`; later semantic passes, HIR
//! consumers, and `radix-mir-lower` must receive the coherent analyzed state.
//!
//! Rewrites retain outer IDs where authored-form side tables depend on them,
//! may allocate fresh children/types, and can change literal payloads or insert
//! conversions. Calls invalidate mutable-source range facts unless recognized
//! as read-only; loops install scoped bindings and range/extent facts. Checks
//! are not generally idempotent, so rewrite probes memoize receiver types.
//! Diagnostics accumulate without rolling back HIR or checker state. Recovery
//! uses `error_type` or a context-specific type, never a backend fallback.
//! No files are read or processes launched here; target emission and execution
//! remain downstream responsibilities.

use super::expr_dispatch::KindCheck;
use super::store::StoreSite;
use super::tensor_index::PartialBind;
#[allow(clippy::wildcard_imports)]
// parent module provides shared imports for typechecking
use super::*;
use radix_hir::HirStoreKind;

/// Active control-flow destination frame pushed during typecheck body traversal.
#[derive(Debug, Clone)]
pub(super) enum ControlFrame {
    Targetable {
        descriptors: Vec<radix_hir::TargetDescriptor>,
        /// True for `thread lane` frames: searchable as a target AND a forbidden
        /// boundary for jumps aimed outside the lane.
        is_lane: bool,
    },
    /// Forbidden control-flow boundary (closure, reduction, carried reduction,
    /// scan, sort, or `thread group`).
    Boundary,
}

/// Classify the stored shape's rank without resolving index substitutions.
///
/// Scalar index forms (literal, parameter, runtime, affine, division) denote
/// rank one here. A tuple contributes its length, including rank zero for an
/// empty tuple. `Infer` and `Unspecified` return `None`, meaning no static rank
/// is available from this entry, not necessarily an invalid shape. `shape`
/// must be a valid index in `types`; dimensions are not evaluated or validated.
///
/// # Panics
///
/// Panics if `shape` is outside the supplied index arena.
pub fn tensor_shape_rank(types: &TypeTable, shape: crate::IndexId) -> Option<u64> {
    match types.get_index(shape) {
        IndexExpr::Literal(_)
        | IndexExpr::Param(_)
        | IndexExpr::Runtime(_)
        | IndexExpr::LengthRange { .. }
        | IndexExpr::Affine { .. }
        | IndexExpr::Divide { .. }
        | IndexExpr::Add { .. }
        | IndexExpr::Subtract { .. }
        | IndexExpr::Scale { .. } => Some(1),
        IndexExpr::Tuple(dims) => Some(dims.len() as u64),
        IndexExpr::Infer(_) | IndexExpr::Unspecified => None,
    }
}

/// Shared `apud` arity law (also reused by the `reducta via` admission in
/// `reduction`): the coordinate count must equal the iterable's rank —
/// tensor shape length or matrix 2 — never a partial bind. A rank >= 2
/// iterable without an `apud` clause is arity 0 != rank. Non-shaped
/// iterables reject coordinates fail-closed; coordinate-free iteration over
/// a non-shaped iterable is left to the owning construct's own iterable
/// surface.
pub(super) enum ApudArity {
    /// Coordinate-free rank-one shaped iterable, any exact count/rank match
    /// (including rank zero), or a non-shaped source with no coordinates.
    Admitted,
    /// No usable static shape rank is available for the supplied coordinates.
    RequiresShaped,
    /// Coordinate count does not equal the iterable's rank: `expected` is
    /// the rank, `actual` the number of `apud` names bound.
    Mismatch { expected: u64, actual: usize },
}

/// Decide the shared tensor/matrix coordinate-count rule without diagnostics.
///
/// `dispatch_ty` must already have aliases/inference resolved and access
/// markers peeled, using the supplied type arena. Matrices have rank two;
/// tensor rank comes from `tensor_shape_rank`. Other types and tensors with
/// unknown rank count as non-shaped here. `has_coordinates` describes clause
/// presence; `coordinate_count` is the number of supplied names. The caller
/// must interpret the outcome and report any mode-specific refusal.
pub(super) fn apud_arity(
    types: &TypeTable,
    dispatch_ty: TypeId,
    has_coordinates: bool,
    coordinate_count: usize,
) -> ApudArity {
    let rank = apud_rank(types, dispatch_ty);
    match rank {
        Some(rank) if !has_coordinates && rank == 1 => ApudArity::Admitted,
        Some(rank) if rank == coordinate_count as u64 => ApudArity::Admitted,
        Some(rank) => ApudArity::Mismatch {
            expected: rank,
            actual: coordinate_count,
        },
        None if has_coordinates => ApudArity::RequiresShaped,
        None => ApudArity::Admitted,
    }
}

/// Coordinate rank of a ranked `apud` source: the tensor shape length or `2` for a matrix.
pub(super) fn apud_rank(types: &TypeTable, dispatch_ty: TypeId) -> Option<u64> {
    match types.get(dispatch_ty) {
        Type::Tensor(_, shape) => tensor_shape_rank(types, *shape),
        Type::Matrix(_, _) => Some(2),
        _ => None,
    }
}

/// One comma-head clause's claimed coordinates plus the unclaimed recovery list.
type CommaHeadClaim = (Vec<(DefId, Symbol)>, Vec<(DefId, Symbol)>);

/// Active splitting state for one comma-separated `itera` head's flat `apud` list.
///
/// Lowering attaches all head coordinates to clause 0 and records the clause count
/// and any shadowed outer bindings on `comma_head_coords`. As typecheck walks the
/// nested clauses outermost to innermost, each clause rewrites/rejects references
/// to still-unclaimed coordinates in its source, resolves its source type, claims
/// its exact axis count, and the final clause verifies that the whole head's axes
/// match the supplied list.
pub(super) struct CommaHeadCoordState {
    clause_ids: Vec<HirId>,
    clause_index: usize,
    all_coordinates: Vec<(DefId, Symbol)>,
    shadowed_outer: FxHashMap<DefId, DefId>,
    cursor: usize,
    expected_total: usize,
    head_span: radix_lexer::Span,
    suppress_head_arity: bool,
}

/// Rewrites or rejects references to unclaimed comma-head coordinates in inner
/// clause sources (and outer clause binder tails) once earlier clauses have
/// claimed their coordinate slices.
struct UnclaimedCoordRewriter<'a> {
    unclaimed: &'a [(DefId, Symbol)],
    shadowed_outer: &'a FxHashMap<DefId, DefId>,
    errors: &'a mut Vec<SemanticError>,
    errored_exprs: &'a mut FxHashSet<HirId>,
}

impl radix_hir::visit::HirVisitorMut for UnclaimedCoordRewriter<'_> {
    fn visit_expr_mut(&mut self, expr: &mut HirExpression) {
        if let HirExpressionKind::Path(def_id) = &mut expr.kind
            && self
                .unclaimed
                .iter()
                .any(|(unclaimed_def, _)| unclaimed_def == def_id)
        {
            if let Some(&outer_def) = self.shadowed_outer.get(def_id) {
                *def_id = outer_def;
            } else {
                self.errors.push(SemanticError::from_id(
                    radix_diagnostics::DiagnosticId::UnknownIdentifier,
                    SemanticErrorKind::VariableUndefined,
                    expr.span,
                ));
                expr.kind = HirExpressionKind::Error;
                self.errored_exprs.insert(expr.id);
            }
            return;
        }
        radix_hir::visit::walk_expr_mut(self, expr);
    }
}

/// Static axis count of a single-source `ex` clause inside a comma head with `apud`.
enum SourceCoordRank {
    Rank(usize),
    RecordOrStruct,
    UnresolvedParam,
    Error,
    Unindexed,
}

fn comma_head_source_rank(types: &TypeTable, dispatch_ty: TypeId) -> SourceCoordRank {
    match types.get(dispatch_ty) {
        Type::Error | Type::Infer(_) => SourceCoordRank::Error,
        Type::Param(_) => SourceCoordRank::UnresolvedParam,
        Type::Record(_) | Type::Struct(_) => SourceCoordRank::RecordOrStruct,
        Type::Space(def_id) => match types.space_domain(*def_id) {
            Some(domain) => SourceCoordRank::Rank(domain.axes.len()),
            None => match types.space_dependent_domain(*def_id) {
                Some(dep) => SourceCoordRank::Rank(dep.axes.len()),
                None => match types.space_family(*def_id) {
                    Some(fam) => fam
                        .dependent_domain
                        .as_ref()
                        .map(|d| SourceCoordRank::Rank(d.axes.len()))
                        .or_else(|| {
                            fam.constant_domain
                                .as_ref()
                                .map(|d| SourceCoordRank::Rank(d.axes.len()))
                        })
                        .unwrap_or(SourceCoordRank::Unindexed),
                    None => SourceCoordRank::Unindexed,
                },
            },
        },
        Type::Array(_)
        | Type::BoundedArray { .. }
        | Type::RangedArray { .. }
        | Type::Set(_)
        | Type::Queue(_)
        | Type::BoundedQueue { .. }
        | Type::Stack(_)
        | Type::BoundedStack { .. }
        | Type::Heap { .. }
        | Type::Primitive(Primitive::String | Primitive::Ascii | Primitive::Bytes)
        | Type::BoundedString { .. }
        | Type::BoundedAscii { .. }
        | Type::BoundedBytes { .. }
        | Type::Cursor(_)
        | Type::AsyncCursor(_, _)
        | Type::Enum(_) => SourceCoordRank::Rank(1),
        Type::Map(key, _) | Type::Ledger(key, _) => {
            let mut peeled = *key;
            while let Type::Alias(_, inner) = types.get(peeled) {
                peeled = *inner;
            }
            match types.get(peeled) {
                Type::Tuple(parts) => SourceCoordRank::Rank(parts.len()),
                _ => SourceCoordRank::Rank(1),
            }
        }
        Type::Tensor(_, shape) => match tensor_shape_rank(types, *shape) {
            Some(rank) => SourceCoordRank::Rank(rank as usize),
            None => SourceCoordRank::Unindexed,
        },
        Type::Matrix(_, _) => SourceCoordRank::Rank(2),
        _ => SourceCoordRank::Unindexed,
    }
}

/// Collect the ordered `HirId`s of `depth` nested clauses starting at `expr`.
pub(super) fn collect_comma_head_clause_ids(expr: &HirExpression, depth: usize) -> Vec<HirId> {
    let mut ids = Vec::with_capacity(depth);
    let mut current = expr;
    for step in 0..depth {
        ids.push(current.id);
        if step + 1 == depth {
            break;
        }
        let body = match &current.kind {
            HirExpressionKind::For { body, .. }
            | HirExpressionKind::ForLockstep { body, .. }
            | HirExpressionKind::ForRange { body, .. } => body,
            _ => break,
        };
        let Some(HirStatement {
            kind: HirStatementKind::Expr(next),
            ..
        }) = body.statements.last()
        else {
            break;
        };
        current = next;
    }
    ids
}

/// `itera ex … apud` admission: the coordinate types when the names match the
/// iterable's index surface.
enum IteraApud {
    /// One type per `apud` name (empty when there are none).
    Admitted(Vec<TypeId>),
    /// The iterable has no index surface for `apud` names.
    RequiresIndexed,
    /// Name count does not equal the iterable's index-surface width:
    /// `expected` is that width, `actual` the number of `apud` names bound.
    Mismatch { expected: u64, actual: usize },
}

/// Index types of an indexed iterable: `lista` is rank one over `numerus`;
/// maps and ledgers use their key type, or the ordered parts of an alias-peeled
/// tuple key. Tensors and matrices use the shared `apud_arity` rule with
/// `numerus` coordinates. The supplied source must already be normalized.
///
/// With no coordinate clause, maps/lists return an empty admitted vector;
/// tensors still enforce their rank rule. Other sources delegate to
/// `apud_arity`, translating `RequiresShaped` to `RequiresIndexed`. This
/// helper allocates only result vectors; its caller emits diagnostics and
/// installs bindings. Element eligibility is checked separately.
fn itera_apud_coordinates(
    types: &TypeTable,
    dispatch_ty: TypeId,
    number: TypeId,
    has_coordinates: bool,
    coordinate_count: usize,
) -> IteraApud {
    let index_types = match types.get(dispatch_ty) {
        Type::Space(def_id) => {
            if types.space_mapping(*def_id).is_some()
                || types.space_dependent_domain(*def_id).is_some()
                || types.space_family(*def_id).is_some()
                || types.space_binder(*def_id).is_some()
            {
                return if has_coordinates {
                    IteraApud::RequiresIndexed
                } else {
                    IteraApud::Admitted(Vec::new())
                };
            }
            let Some(domain) = types.space_domain(*def_id) else {
                return IteraApud::RequiresIndexed;
            };
            vec![number; domain.axes.len()]
        }
        Type::Array(_)
        | Type::BoundedArray { .. }
        | Type::RangedArray { .. }
        | Type::Set(_)
        | Type::Queue(_)
        | Type::BoundedQueue { .. }
        | Type::Stack(_)
        | Type::BoundedStack { .. }
        | Type::Heap { .. }
        | Type::Primitive(Primitive::String | Primitive::Ascii | Primitive::Bytes)
        | Type::BoundedString { .. }
        | Type::BoundedAscii { .. }
        | Type::BoundedBytes { .. }
        | Type::Cursor(_)
        | Type::AsyncCursor(_, _)
        | Type::Enum(_) => vec![number],
        Type::Map(key, _) | Type::Ledger(key, _) => {
            let mut peeled = *key;
            while let Type::Alias(_, inner) = types.get(peeled) {
                peeled = *inner;
            }
            match types.get(peeled) {
                Type::Tuple(parts) => parts.clone(),
                _ => vec![*key],
            }
        }
        _ => {
            return match apud_arity(types, dispatch_ty, has_coordinates, coordinate_count) {
                ApudArity::Admitted => IteraApud::Admitted(vec![number; coordinate_count]),
                ApudArity::RequiresShaped => IteraApud::RequiresIndexed,
                ApudArity::Mismatch { expected, actual } => {
                    IteraApud::Mismatch { expected, actual }
                }
            };
        }
    };
    // Coordinate-free value iteration over a list or tabula stays legal.
    if !has_coordinates || index_types.len() == coordinate_count {
        return IteraApud::Admitted(if has_coordinates {
            index_types
        } else {
            Vec::new()
        });
    }
    IteraApud::Mismatch {
        expected: index_types.len() as u64,
        actual: coordinate_count,
    }
}

impl TypeChecker<'_> {
    /// Narrow an AIR range-loop binder from directly evaluable constant bounds.
    ///
    /// Only a direct `Intervallum` whose original bound type is `numerus` is
    /// considered; otherwise returns `bound`. The inclusive hull deliberately
    /// contains both endpoints even for an exclusive or reversed range. Step
    /// and emptiness are not analyzed here. Interns the smallest integer width
    /// holding that conservative hull, without reporting a diagnostic.
    pub(super) fn constant_range_loop_type(
        &mut self,
        iter: &HirExpression,
        bound: TypeId,
    ) -> TypeId {
        let HirExpressionKind::Range { start, end, .. } = &iter.kind else {
            return bound;
        };
        let (Some(a), Some(b)) = (
            super::integer_range::const_int_value(start),
            super::integer_range::const_int_value(end),
        ) else {
            return bound;
        };
        if !self.body.posture.is_air_function() || bound != self.number_type() {
            return bound;
        }
        self.width_type(radix_types::numeric_range::smallest_width((
            a.min(b),
            a.max(b),
        )))
    }

    /// Type kernel and AIR `apud` tensor/matrix coordinate binders as
    /// `trapping<i32, 0 ‥ E>`, keeping the signed 32-bit device coordinate
    /// carrier so signed offsets like `i - 1` stay valid while carrying each
    /// axis's `0 ‥ E` range.
    ///
    /// On TypeScript (issue 2607) and Go (issue 2658) the range is erased and
    /// every binder keeps the plain signed 32-bit carrier: those targets have
    /// no ranged-store lowering, so a ranged cell in the arena is refused by
    /// name before the emitter runs. The binder's range is loop-proven
    /// `0 ‥ E`, so the erasure preserves behavior; the loop-provenance facts
    /// (`dimension_binders`, `seed_coordinates` intervals, recorded extents)
    /// still prove every index the range did. Other targets without a ranged
    /// store keep the by-name refusal until each is verified against their own
    /// suite. The driver selects the erasing targets through
    /// `PassConfig::erase_coordinate_ranges`; this pass never names them.
    pub(super) fn kernel_apud_coordinates(
        &mut self,
        dispatch_ty: TypeId,
        coordinate_types: &mut [TypeId],
    ) {
        self.kernel_apud_coordinates_for_source(dispatch_ty, None, coordinate_types);
    }

    pub(super) fn kernel_apud_coordinates_for_source(
        &mut self,
        dispatch_ty: TypeId,
        source: Option<&HirExpression>,
        coordinate_types: &mut [TypeId],
    ) {
        if self.config.erase_coordinate_ranges {
            let coordinate = self.width_type(radix_types::NumericWidth::I32);
            self.types.array(coordinate);
            coordinate_types.fill(coordinate);
            return;
        }
        // WHY: MIR lowering's shaped kernel walk addresses every coordinate as
        // one plain carrier — the kernel role selects `i32` directly and the
        // AIR path unwraps the `RangedInt`/`WitnessRangedInt` cells interned
        // below — so the plain `lista<i32>` must exist beside those ranged
        // rows, and the plain `lista<numerus>` covers a coordinate with no
        // typed body use. Lowering reads the table through `require_array`
        // and interns nothing itself, exactly like the host branch's
        // `lista<numerus>` carrier below.
        let coordinate = self.width_type(radix_types::NumericWidth::I32);
        let number = self.number_type();
        self.types.array(coordinate);
        self.types.array(number);
        let peeled = self.types.peel_access_marker(dispatch_ty).1;
        let dims: Vec<IndexId> = match self.types.get(peeled) {
            Type::Space(def_id) => {
                let specialized = source.and_then(|expr| match &expr.kind {
                    HirExpressionKind::SpaceSpecialize { space } => {
                        let space_ref = space.to_space_ref()?;
                        self.types
                            .resolve_space_ref_domain_readonly(&space_ref)
                            .ok()
                            .flatten()
                    }
                    _ => None,
                });
                let domain_ref = specialized
                    .as_ref()
                    .or_else(|| self.types.space_domain(*def_id));
                let Some(domain) = domain_ref else {
                    return;
                };
                domain.axes.iter().map(|axis| axis.extent).collect()
            }
            Type::Tensor(_, shape) | Type::Matrix(_, shape) => match self.types.get_index(*shape) {
                IndexExpr::Tuple(parts) => parts.clone(),
                IndexExpr::Infer(_) | IndexExpr::Unspecified => return,
                _ => vec![*shape],
            },
            _ => return,
        };
        if dims.len() != coordinate_types.len() {
            // A strict-prefix group head or its suffix lane head binds part of
            // the shape; no per-dimension range is narrowed for a partial bind.
            if !coordinate_types.is_empty() && coordinate_types.len() < dims.len() {
                coordinate_types.fill(coordinate);
            }
            return;
        }
        for (slot, dim) in coordinate_types.iter_mut().zip(dims) {
            let ty = match self.types.get_index(dim).clone() {
                IndexExpr::Literal(n) => {
                    if let Some(last) = n.checked_sub(1).map(From::from)
                        && last <= i128::from(i32::MAX)
                    {
                        self.types.ranged_int(
                            radix_types::IntPolicy::Trapping,
                            radix_types::NumericWidth::I32,
                            0,
                            last,
                        )
                    } else {
                        self.width_type(radix_types::NumericWidth::I32)
                    }
                }
                IndexExpr::Infer(_) | IndexExpr::Unspecified => {
                    self.width_type(radix_types::NumericWidth::I32)
                }
                IndexExpr::Affine { base, offset } => {
                    let lo = self.types.intern_index(IndexExpr::Literal(0));
                    let hi = match offset.checked_sub(1) {
                        Some(0) => base,
                        Some(new_offset) => self.types.intern_index(IndexExpr::Affine {
                            base,
                            offset: new_offset,
                        }),
                        None => {
                            let ty = self.width_type(radix_types::NumericWidth::I32);
                            self.types.array(ty);
                            *slot = ty;
                            continue;
                        }
                    };
                    self.types.witness_ranged_int(
                        radix_types::IntPolicy::Trapping,
                        radix_types::NumericWidth::I32,
                        lo,
                        hi,
                    )
                }
                _ => {
                    let lo = self.types.intern_index(IndexExpr::Literal(0));
                    let hi = self.types.intern_index(IndexExpr::Affine {
                        base: dim,
                        offset: -1,
                    });
                    self.types.witness_ranged_int(
                        radix_types::IntPolicy::Trapping,
                        radix_types::NumericWidth::I32,
                        lo,
                        hi,
                    )
                }
            };
            self.types.array(ty);
            *slot = ty;
        }
    }

    /// Preserve exact integer digits when a checked literal takes a float carrier.
    ///
    /// Expression lowering pre-interns canonical decimal digits. Synthesized literals
    /// or reduced test contexts may lack them, and retain the machine-float fallback.
    /// `literal_type` has already performed the range and exactness checks.
    pub(super) fn retype_integer_constant_as_float(&self, lit: &mut HirLiteral, ty: TypeId) {
        if !matches!(
            self.types.get(ty),
            Type::Primitive(Primitive::Float)
                | Type::SizedNumeric(Primitive::Float, _)
                | Type::PolicyFloat(_, _)
        ) {
            return;
        }
        let converted = match lit {
            HirLiteral::Int(value) | HirLiteral::IntText { value, .. } => self
                .interner
                .and_then(|interner| interner.lookup(&value.to_string()))
                .map(|text| (radix_types::Magnus::from_u64(*value).to_f64(), text)),
            HirLiteral::BigInt(digits) => radix_types::big_literal::parse_big_literal(digits)
                .and_then(|value| {
                    self.interner
                        .and_then(|interner| interner.lookup(digits))
                        .map(|text| (value.to_f64(), text))
                }),
            _ => None,
        };
        if let Some((value, text)) = converted {
            *lit = HirLiteral::FloatText {
                value,
                text,
                atom: None,
            };
        } else {
            match lit {
                HirLiteral::Int(value) | HirLiteral::IntText { value, .. } => {
                    *lit = HirLiteral::Float(radix_types::Magnus::from_u64(*value).to_f64());
                }
                HirLiteral::BigInt(digits) => {
                    if let Some(value) = radix_types::big_literal::parse_big_literal(digits) {
                        *lit = HirLiteral::Float(value.to_f64());
                    }
                }
                _ => {}
            }
        }
    }

    /// Whether `expr` is an inferred-constructor hole: `_ { … }` (a `Verte`
    /// whose target is the unresolved hole, with fields or constant entries)
    /// or a bare bracket literal `[ … ]`. The bare literal is sugar for the
    /// hole form, so it solves from a typed cell and raises the
    /// multi-member-union error exactly as `_ [ … ]` does.
    fn is_inferred_constructor_hole(&self, expr: &HirExpression) -> bool {
        if matches!(expr.kind, HirExpressionKind::Array(_)) {
            return true;
        }
        let HirExpressionKind::Ascribe {
            source,
            target,
            entries,
        } = &expr.kind
        else {
            return false;
        };
        self.is_infer(self.resolve_inferred_type(*target))
            && (entries.is_some()
                || matches!(
                    &source.kind,
                    HirExpressionKind::Literal(
                        HirLiteral::JsonValue(radix_syntax::JsonValue::Object(_))
                            | HirLiteral::Regex(..)
                    ) | HirExpressionKind::Array(_)
                ))
    }

    /// The anonymous object is `record`. A bare `{ field = value }` literal
    /// leaves its type slot unsolved, and lowering marks that hole with
    /// `TypeTable::mark_default_record_hole`; this builds the `record`
    /// shaped by the literal's fields and writes it back into `*target`. An
    /// explicit `record<*> {}` also has a unique empty-record type. Other
    /// empty inferred constructors remain context-dependent. Returns `None`
    /// unless the target is a marked hole and every entry is a named key with
    /// an explicit value; an untyped value or repeated key reports the named
    /// error. Only success updates `*target`.
    pub(super) fn check_default_record_literal(
        &mut self,
        target: &mut TypeId,
        entries: &mut [HirObjectField],
        span: radix_lexer::Span,
    ) -> Option<TypeId> {
        if (entries.is_empty()
            && !self
                .types
                .is_default_empty_record_hole(self.resolve_inferred_type(*target)))
            || !self
                .types
                .is_default_record_hole(self.resolve_inferred_type(*target))
        {
            return None;
        }
        // Shape gate before any checking so a `None` return leaves no side
        // effects: plain named keys only, each with an explicit value.
        let mut named = Vec::with_capacity(entries.len());
        for entry in entries.iter_mut() {
            let name = match &entry.key {
                HirObjectKey::Ident(name) | HirObjectKey::String(name) => *name,
                HirObjectKey::Computed(_) | HirObjectKey::Spread(_) => return None,
            };
            let value = entry.value.as_mut()?;
            named.push((name, value));
        }
        let mut fields = Vec::with_capacity(named.len());
        let mut seen = Vec::with_capacity(named.len());
        for (name, value) in named {
            if self.field_conversion_assigns.contains(&value.id) {
                self.error_id(
                    SemanticErrorKind::TypeMismatch,
                    radix_diagnostics::DiagnosticId::ConversionAssignInferenceHoleDestination,
                    value.span,
                );
                if let HirExpressionKind::Conversion {
                    source, recovery, ..
                } = &mut value.kind
                {
                    self.check_expr(source);
                    if let Some(fallback) = recovery {
                        self.check_expr(fallback);
                    }
                }
                value.ty = Some(self.error_type);
                return Some(self.error_type);
            }
            let checked = self.check_expr(value);
            let value_ty = self.resolve_inferred_type(checked);
            if self.is_infer(value_ty) {
                self.invalid_conversion(
                    radix_diagnostics::DiagnosticId::InferredConstructorNoExpectedType,
                    span,
                );
                return Some(self.error_type);
            }
            if seen.contains(&name) {
                self.invalid_conversion(
                    radix_diagnostics::DiagnosticId::InferredConstructorNoExpectedType,
                    value.span,
                );
                return Some(self.error_type);
            }
            seen.push(name);
            fields.push((name, value_ty));
        }
        let record_ty = self.types.record(fields);
        *target = record_ty;
        Some(record_ty)
    }

    /// The type an inferred constructor builds when the slot is optional/union.
    ///
    /// A single distinct non-none leaf supplies the constructor context;
    /// several leaves append the ambiguity diagnostic and return `Err(slot)`
    /// as a recovery type, not `error_type`. No non-none leaves returns
    /// `Ok(None)` so the owning constructor reports missing context if needed.
    /// Non-hole expressions, non-union slots, and absent expectations pass
    /// through unchanged. This helper does not annotate or rewrite the node.
    fn inferred_constructor_expected(
        &mut self,
        expr: &HirExpression,
        expected: Option<TypeId>,
    ) -> Result<Option<TypeId>, TypeId> {
        let Some(slot) = expected else {
            return Ok(None);
        };
        if !self.is_inferred_constructor_hole(expr) {
            return Ok(expected);
        }
        let ty = self.resolve_inferred_type(slot);
        let mut members = Vec::new();
        if !self.collect_non_none_members(ty, &mut members) {
            return Ok(expected);
        }
        match members.as_slice() {
            [] => Ok(None),
            [only] => Ok(Some(*only)),
            _ => {
                self.invalid_conversion(
                    radix_diagnostics::DiagnosticId::InferredConstructorAmbiguousUnion,
                    expr.span,
                );
                // The named error stands alone: the node takes the slot's type.
                Err(slot)
            }
        }
    }

    /// Append distinct non-none leaves of aliases, options, and nested unions.
    ///
    /// Returns true for options/unions and for `nihil` itself; aliases delegate
    /// to their body. False means an ordinary leaf that the caller must add
    /// separately. `out` is not cleared. No inference solving or access-marker
    /// peeling occurs here.
    fn collect_non_none_members(&self, ty: TypeId, out: &mut Vec<TypeId>) -> bool {
        let nihil = self.types.primitive(Primitive::None);
        match self.types.get(ty) {
            Type::Alias(_, inner) => self.collect_non_none_members(*inner, out),
            Type::Option(inner) => {
                self.collect_leaf(*inner, nihil, out);
                true
            }
            Type::Union(members) => {
                for member in members {
                    self.collect_leaf(*member, nihil, out);
                }
                true
            }
            _ => self.types.equals(ty, nihil),
        }
    }

    /// Add `ty`'s distinct non-none leaves to `out`, comparing by type
    /// equality so a member spelled twice or nested through `Option`
    /// contributes once.
    fn collect_leaf(&self, ty: TypeId, nihil: TypeId, out: &mut Vec<TypeId>) {
        let mut nested = Vec::new();
        if self.collect_non_none_members(ty, &mut nested) {
            for member in nested {
                if !out.iter().any(|seen| self.types.equals(*seen, member)) {
                    out.push(member);
                }
            }
        } else if !self.types.equals(ty, nihil)
            && !out.iter().any(|seen| self.types.equals(*seen, ty))
        {
            out.push(ty);
        }
    }

    /// Diagnose an empty bare object/array that has no concrete expected cell.
    ///
    /// Returns `Some(error_type)` only for an empty object, settling it before
    /// dispatch. An empty array also emits the missing-context diagnostic but
    /// returns `None`, leaving its element hole to ordinary array checking and
    /// finalization. Thus `None` does not mean that nothing was reported.
    /// Any resolved, non-inference expectation defers to ordinary construction;
    /// this helper does not establish that the expected type is suitable.
    fn reject_empty_literal_without_cell(
        &mut self,
        expr: &HirExpression,
        expected: Option<TypeId>,
    ) -> Option<TypeId> {
        let empty_object = matches!(
            &expr.kind,
            HirExpressionKind::Literal(HirLiteral::JsonValue(radix_syntax::JsonValue::Object(
                members
            ))) if members.is_empty()
        );
        let empty_array = matches!(
            &expr.kind,
            HirExpressionKind::Array(elements) if elements.is_empty()
        );
        if !empty_object && !empty_array {
            return None;
        }
        if expected.is_some_and(|ty| !self.is_infer(self.resolve_inferred_type(ty))) {
            return None;
        }
        self.invalid_conversion(
            radix_diagnostics::DiagnosticId::InferredConstructorNoExpectedType,
            expr.span,
        );
        // `{}` has no later backstop diagnostic, so settle it on the error
        // type. `[]` keeps its element hole for the existing finalize error.
        empty_object.then_some(self.error_type)
    }

    /// `_ { … }` content shape. The hole before braces builds the expected
    /// type, and the contents must match what that type takes: ENTRIES
    /// (`"key": value`) build a map or a `json` value exactly as the bare
    /// `{ … }` literal does, FIELDS (`name = value`) build a genus. A map
    /// target with no contents is the empty bare literal. The wrong shape is
    /// a named error. `Some(type)` settles this preflight, either with a
    /// recovery type or by delegating to the dense-zero refusal. `None` means
    /// continue ordinary dispatch and can accompany a rewrite or an appended
    /// `inferred_constructor_ids` entry; it is not a no-side-effects result.
    fn desugar_inferred_constructor_shape(
        &mut self,
        expr: &mut HirExpression,
        expected: Option<TypeId>,
    ) -> Option<TypeId> {
        let HirExpressionKind::Ascribe {
            source,
            target,
            entries,
        } = &expr.kind
        else {
            return None;
        };
        if !self.is_infer(self.resolve_inferred_type(*target)) {
            return None;
        }
        let entry_form = entries.is_none()
            && matches!(
                &source.kind,
                HirExpressionKind::Literal(HirLiteral::JsonValue(radix_syntax::JsonValue::Object(
                    _
                )))
            );
        let field_form = entries.is_some();
        if !entry_form && !field_form {
            return None;
        }
        // The authored hole: re-emission prints `_ { … }` for this node id.
        self.presentation.inferred_constructor_ids.push(expr.id);
        let no_fields = entries.as_ref().is_some_and(Vec::is_empty);
        let span = expr.span;
        let concrete = expected
            .map(|ty| self.resolve_inferred_type(ty))
            .filter(|ty| !self.is_infer(*ty));
        let Some(concrete) = concrete else {
            if entry_form {
                self.invalid_conversion(
                    radix_diagnostics::DiagnosticId::InferredConstructorNoExpectedType,
                    span,
                );
                return Some(self.error_type);
            }
            return None;
        };
        let is_map = matches!(self.types.get(concrete), Type::Map(..) | Type::Ledger(..));
        let json = self.json_type();
        if entry_form {
            if !(is_map || concrete == json) {
                self.invalid_conversion(
                    radix_diagnostics::DiagnosticId::InferredConstructorEntriesNeedMap,
                    span,
                );
                // The named error stands alone: the node takes the slot's type.
                return Some(concrete);
            }
            let placeholder = HirExpressionKind::Tuple(Vec::new(), None);
            if let HirExpressionKind::Ascribe { source, .. } =
                std::mem::replace(&mut expr.kind, placeholder)
            {
                expr.kind = source.kind;
            }
            return None;
        }
        // `_ {}` at a dense tensor, vector, or matrix slot is the typed zero
        // `Type {}`: the very rewrite `empty` (`vacua`) takes at that slot.
        if no_fields
            && matches!(
                self.types.get(concrete),
                Type::Tensor(..) | Type::Vector(..) | Type::Matrix(..)
            )
        {
            expr.kind = HirExpressionKind::Empty;
            expr.ty = None;
            return match self.desugar_empty_dense(expr, Some(concrete)) {
                super::empty_dense::EmptyDense::Refused => Some(concrete),
                _ => None,
            };
        }
        if is_map {
            if !no_fields {
                self.invalid_conversion(
                    radix_diagnostics::DiagnosticId::InferredConstructorFieldsForMap,
                    span,
                );
                // The named error stands alone: the node takes the slot's type.
                return Some(concrete);
            }
            expr.kind = HirExpressionKind::Literal(HirLiteral::JsonValue(
                radix_syntax::JsonValue::Object(Vec::new()),
            ));
        }
        None
    }

    /// `_ [ … ]` and a bare `[ … ]` against a tuple or set cell. The hole
    /// form (`Verte` with an `Infer` target over an array) builds the expected
    /// bracket type: a tuple cell makes the tuple, a set cell makes the
    /// `array ↦ set` conversion, any other cell gets the plain array literal
    /// (and its ordinary checking), and no expected type is a named error. A
    /// bare array literal takes a tuple or set cell's type too (the literal is
    /// a hole with a default; no cell leaves it a list). Returns `Some(type)`
    /// when the node is settled here. `None` can mean either no matching form
    /// or a successful rewrite that still requires ordinary dispatch. Plain
    /// tuple/set lists preserve their outer ID in `inferred_constructor_ids`;
    /// a set conversion allocates and checks a fresh array child before
    /// returning `Some(set_ty)`, even if those element checks diagnosed errors.
    fn desugar_bracket_literal_shape(
        &mut self,
        expr: &mut HirExpression,
        expected: Option<TypeId>,
    ) -> Option<TypeId> {
        let hole = match &expr.kind {
            HirExpressionKind::Ascribe {
                source,
                target,
                entries: None,
            } => {
                matches!(source.kind, HirExpressionKind::Array(_))
                    && self.is_infer(self.resolve_inferred_type(*target))
            }
            _ => false,
        };
        let bare = matches!(expr.kind, HirExpressionKind::Array(_));
        if !hole && !bare {
            return None;
        }
        let concrete = expected
            .map(|ty| self.resolve_inferred_type(ty))
            .filter(|ty| !self.is_infer(*ty));
        if hole && concrete.is_none() {
            self.invalid_conversion(
                radix_diagnostics::DiagnosticId::InferredConstructorNoExpectedType,
                expr.span,
            );
            return Some(self.error_type);
        }
        // A set cell takes the bracket literal as the source of the same
        // `array ↦ set` conversion the authored `↦ set<T>` checks. The cells'
        // elements are checked against the set's element type below; a spread
        // element is not a plain element list, so it keeps the ordinary rule.
        let set_target = concrete.and_then(|ty| match self.types.get(ty) {
            Type::Set(elem) => Some((ty, *elem)),
            _ => None,
        });
        let all_expr = |elements: &[HirArrayElement]| {
            elements
                .iter()
                .all(|element| matches!(element, HirArrayElement::Expr(_)))
        };
        let set_literal = set_target.is_some()
            && match &expr.kind {
                HirExpressionKind::Ascribe { source, .. } => match &source.kind {
                    HirExpressionKind::Array(elements) => all_expr(elements),
                    _ => false,
                },
                HirExpressionKind::Array(elements) => all_expr(elements),
                _ => false,
            };
        let is_tuple = concrete.is_some_and(|ty| matches!(self.types.get(ty), Type::Tuple(_)));
        if hole || is_tuple || set_literal {
            // The node is rewritten to an `Array`, `Tuple`, or conversion and
            // loses its authored shape; re-emission keys on this id to print
            // `_ [ … ]` (the hole's type form survives under the node id), the
            // bare `[ … ]` the author wrote, or the authored set literal.
            self.presentation.inferred_constructor_ids.push(expr.id);
        }
        if hole {
            let placeholder = HirExpressionKind::Tuple(Vec::new(), None);
            if let HirExpressionKind::Ascribe { source, .. } =
                std::mem::replace(&mut expr.kind, placeholder)
            {
                expr.kind = source.kind;
            }
        }
        if is_tuple
            && let HirExpressionKind::Array(elements) = &mut expr.kind
            && elements
                .iter()
                .all(|element| matches!(element, HirArrayElement::Expr(_)))
        {
            let items = std::mem::take(elements)
                .into_iter()
                .filter_map(|element| match element {
                    HirArrayElement::Expr(item) => Some(item),
                    _ => None,
                })
                .collect();
            expr.kind = HirExpressionKind::Tuple(items, None);
        }
        if set_literal
            && let Some((set_ty, elem_ty)) = set_target
            && matches!(expr.kind, HirExpressionKind::Array(_))
        {
            // The array stays the conversion source, checked against the
            // set's element type so each item is an element store and a wrong
            // element is the ordinary element mismatch. The conversion keeps
            // the literal's node id (the hole's authored form is keyed to it)
            // and the fresh source id is its checked array child.
            let mut source = HirExpression {
                id: self.fresh_hir_id(),
                kind: std::mem::replace(&mut expr.kind, HirExpressionKind::Error),
                ty: None,
                span: expr.span,
            };
            let array_ty = self.types.array(elem_ty);
            self.check_expr_with_expected(&mut source, Some(array_ty));
            expr.kind = HirExpressionKind::Conversion {
                source: Box::new(source),
                target: HirConversionTarget::Type(set_ty),
                params: Vec::new(),
                recovery: None,
                route: None,
                implicit: None,
            };
            expr.ty = Some(set_ty);
            return Some(set_ty);
        }
        None
    }

    /// `_ /a/` against a typed cell: the hole form (`Verte` with an `Infer`
    /// target over a regex literal) unwraps to the literal so the ordinary
    /// regex check runs against the expected type. With no concrete expected
    /// type the hole is the named no-expected-type error. That failure returns
    /// `Some(error_type)` without changing the node. `None` covers both a
    /// non-hole and an unwrapped literal needing ordinary checking; this
    /// helper does not add an authored-constructor provenance entry.
    fn desugar_regex_hole(
        &mut self,
        expr: &mut HirExpression,
        expected: Option<TypeId>,
    ) -> Option<TypeId> {
        let hole = match &expr.kind {
            HirExpressionKind::Ascribe {
                source,
                target,
                entries: None,
            } => {
                matches!(
                    source.kind,
                    HirExpressionKind::Literal(HirLiteral::Regex(..))
                ) && self.is_infer(self.resolve_inferred_type(*target))
            }
            _ => false,
        };
        if !hole {
            return None;
        }
        let concrete = expected
            .map(|ty| self.resolve_inferred_type(ty))
            .filter(|ty| !self.is_infer(*ty));
        if concrete.is_none() {
            self.invalid_conversion(
                radix_diagnostics::DiagnosticId::InferredConstructorNoExpectedType,
                expr.span,
            );
            return Some(self.error_type);
        }
        let placeholder = HirExpressionKind::Tuple(Vec::new(), None);
        if let HirExpressionKind::Ascribe { source, .. } =
            std::mem::replace(&mut expr.kind, placeholder)
        {
            expr.kind = source.kind;
        }
        None
    }

    /// Synthesize and context-check one expression, rewriting HIR when needed.
    ///
    /// The node, expected type, symbols, and declaration facts must belong to
    /// this checker instance. Scopes and current-function context must already
    /// describe the expression's lexical position, and `check_program` must
    /// have seeded allocators before any rewrite that needs fresh identities.
    ///
    /// `expected = None` requests synthesis. `Some` supplies context for
    /// literals, aggregates, closures, and branch results, then normally runs
    /// assignment unification. It is not by itself a narrowing store: only
    /// `store` entry points install a `pending_store` site for coercion. That
    /// site is consumed for this node so nested operands do not inherit it.
    /// A matching `twin_probed_receiver` returns its cached type immediately,
    /// before consuming pending state or applying a new expectation.
    ///
    /// The ordinary exit writes resolved `expr.ty`, records tensor-edge type
    /// use, and returns a store-facing type that may differ from the annotation
    /// for optional/union members. An explicit widening gives the new outer node
    /// its destination type while retaining the operand's synthesized type.
    /// Preflight helpers and some refusal branches return earlier, so not every
    /// return annotates the node or refreshes `last_synthesized_type`. Rewrites,
    /// inference bindings, presentation provenance, and range/shape facts remain
    /// on errors.
    /// Rechecking is not generally idempotent, particularly for localized
    /// intrinsic symbols; this is a mutating pass entry, not a type query.
    ///
    /// # Diagnostics
    ///
    /// Appends structured semantic diagnostics and usually returns `error_type`
    /// on failure. Some named refusals return the expected type to suppress
    /// cascades, while other diagnosed forms retain their ordinary result type.
    /// Callers must inspect diagnostics, not just the returned sentinel, before
    /// admitting the module to later consumers.
    ///
    /// # Panics
    ///
    /// Arena lookups can panic for invalid type, index, or symbol handles.
    /// Synthesized identity counters must have room in `u32`; this entry does
    /// not turn counter exhaustion into a source diagnostic.
    pub fn check_expr_with_expected(
        &mut self,
        expr: &mut HirExpression,
        expected: Option<TypeId>,
    ) -> TypeId {
        let previous = self.active_throw_expr.replace(expr.id);
        let lane = match &expr.kind {
            HirExpressionKind::For { filum, .. } => *filum,
            HirExpressionKind::ForLockstep { thread, .. } => *thread,
            _ => None,
        };
        if let Some(filum) = lane {
            let owner = self
                .lane_destination_stack
                .last()
                .filter(|(domain, _)| *domain == filum.domain)
                .map_or(expr.id, |(_, owner)| *owner);
            self.lane_destination_stack.push((filum.domain, owner));
        }
        let ty = self.check_expr_with_expected_inner(expr, expected);
        if lane.is_some() {
            self.lane_destination_stack.pop();
        }
        self.active_throw_expr = previous;
        ty
    }

    fn check_expr_with_expected_inner(
        &mut self,
        expr: &mut HirExpression,
        expected: Option<TypeId>,
    ) -> TypeId {
        self.expr_handoff.last_synthesized_expr = None;
        // Numeric-twin and axis-related probes may have checked this receiver.
        // Checking is not idempotent: an intrinsic call can canonicalize its
        // method symbol, which a second check can reject as a locale mismatch.
        // Adopt the probed type without rerunning its effects or expectations.
        if let Some((probed, ty)) = self.expr_handoff.twin_probed_receiver
            && probed == expr.id
        {
            self.expr_handoff.twin_probed_receiver = None;
            return ty;
        }
        let saved_pending_conversion = self.expr_handoff.pending_conversion.take();
        let store = self.store_state.pending.take();
        // A store site applies to exactly this node — the store entry point
        // stashes it just before calling in — so consume it here; the
        // preflight stage below reads it. The normal exit and preflight
        // refusals restore the saved conversion route after isolating nested
        // checks. Direct returns inside the kind match bypass that restoration.

        // Desugar and preflight are one stage: each refusal settles the node
        // itself, and the entry restores the saved conversion route once.
        let (expected, in_place_twin, empty_refused) =
            match self.preflight_expr(expr, expected, store) {
                ExprPreflight::Settled(settled) => {
                    self.expr_handoff.pending_conversion = saved_pending_conversion;
                    return settled;
                }
                ExprPreflight::Checked {
                    expected,
                    in_place_twin,
                    empty_refused,
                } => (expected, in_place_twin, empty_refused),
            };
        // Comma-head coordinates are pushed before kind dispatch and popped
        // after it; a refusal from dispatch returns before the pop.
        let pushed_comma_head = self.enter_comma_head_coords(expr);
        let (ty, field_walk, rewrite_copy_into_to_sink, rewrite_shaped_compare) =
            match self.dispatch_expr_kind(expr, expected, store, empty_refused) {
                // The arm already typed its own refusal, and the common exit
                // below is skipped exactly as the in-arm return skipped it.
                KindCheck::Refused(ty) => return ty,
                KindCheck::Checked {
                    ty,
                    field_walk,
                    rewrite_copy_into_to_sink,
                    rewrite_shaped_compare,
                } => (
                    ty,
                    field_walk,
                    rewrite_copy_into_to_sink,
                    rewrite_shaped_compare,
                ),
            };
        if pushed_comma_head && let Some(state) = self.comma_head_coord_stack.pop() {
            // A lane domain is shared by the clauses of this head, not by
            // unrelated cloned heads that happen to retain the same domain number.
            let tuple: Vec<_> = state.all_coordinates.iter().map(|(id, _)| *id).collect();
            for (owner, destinations) in &mut self.presentation.control_destinations {
                if !state.clause_ids.contains(owner) {
                    continue;
                }
                if let radix_hir::ControlDestinations::Targetable(groups) = destinations {
                    for group in groups {
                        if matches!(group.target_id, radix_hir::ControlTargetId::Lane(_)) {
                            group.coordinates.clone_from(&tuple);
                        }
                    }
                }
            }
        }

        if let Some(field_walk) = field_walk {
            expr.kind = match std::mem::replace(&mut expr.kind, HirExpressionKind::Empty) {
                HirExpressionKind::For {
                    iter,
                    guard,
                    filter,
                    body,
                    ..
                } => HirExpressionKind::ForFields {
                    source: iter,
                    name_binding: field_walk.name_binding,
                    name_binding_name: field_walk.name_binding_name,
                    value_binding: field_walk.value_binding,
                    value_binding_name: field_walk.value_binding_name,
                    guard,
                    filter,
                    authored_body: Box::new(body),
                    steps: field_walk.steps,
                },
                other => other,
            };
        }
        if rewrite_copy_into_to_sink {
            expr.kind = match std::mem::replace(&mut expr.kind, HirExpressionKind::Error) {
                HirExpressionKind::CopyInto { target, value } => HirExpressionKind::SinkInto {
                    sink: target,
                    item: value,
                },
                other => other,
            };
            self.split_deprecated_output(expr, ty);
        }
        if let Some(plan) = rewrite_shaped_compare {
            expr.kind = match std::mem::replace(&mut expr.kind, HirExpressionKind::Error) {
                HirExpressionKind::MethodCall(receiver, _, _, mut args, _) => {
                    if let Some(arg) = args.pop() {
                        let right = Box::new(arg.expr);
                        let operands = match plan.broadcast {
                            radix_types::shaped_compare::ShapedCompareBroadcast::Shapes => {
                                radix_types::shaped_compare::ShapedCompareOperands::Shapes {
                                    left: receiver,
                                    right,
                                }
                            }
                            radix_types::shaped_compare::ShapedCompareBroadcast::ShapeScalar => {
                                radix_types::shaped_compare::ShapedCompareOperands::ShapeScalar {
                                    left: receiver,
                                    right,
                                }
                            }
                            radix_types::shaped_compare::ShapedCompareBroadcast::ScalarShape => {
                                radix_types::shaped_compare::ShapedCompareOperands::ScalarShape {
                                    left: receiver,
                                    right,
                                }
                            }
                        };
                        HirExpressionKind::ShapedCompare(
                            radix_types::shaped_compare::ShapedCompare {
                                op: plan.op,
                                ty: plan.ty,
                                operands,
                            },
                        )
                    } else {
                        HirExpressionKind::Error
                    }
                }
                other => other,
            };
        }
        self.finish_expr_check(ExprExit {
            expr,
            ty,
            expected,
            store,
            in_place_twin,
            saved_conversion: saved_pending_conversion,
        })
    }

    /// Desugar context-free rewrites and settle the node's named refusals.
    ///
    /// Runs before the kind dispatch so a rewritten node is checked in its
    /// normalized form. Every refusal returns `Settled`, and the caller owns
    /// the single restore of the saved conversion route, so this stage must
    /// not write `pending_conversion` itself. `store` is the site this node
    /// lands in; it only marks a `wrapping<W>` operand tree.
    fn preflight_expr(
        &mut self,
        expr: &mut HirExpression,
        expected: Option<TypeId>,
        store: Option<StoreSite>,
    ) -> ExprPreflight {
        // `grouped max/min coalesce each v` is the reduction with `v` as its empty-bucket fill.
        self.desugar_grouped_coalesce_each(expr);
        // `t.sum(axis n)` / `t.mean(axis n)` expand to the grouped reduction
        // before the call is checked.
        if let super::reduction::AxisReduction::Refused = self.desugar_axis_reduction(expr) {
            return ExprPreflight::Settled(self.error_type);
        }
        // `t.expande([...], axis n)` marks the new dimension of a
        // broadcast-back; invalid target rank and axis are named errors.
        if let super::expanded_axis::ExpandedAxis::Refused = self.desugar_expanded_axis(expr) {
            return ExprPreflight::Settled(self.error_type);
        }
        // `t.softmax(axis n)` may name the last axis explicitly; the marker is
        // cleared before the call is checked.
        if let super::reduction::SoftmaxAxis::Refused = self.desugar_softmax_axis(expr) {
            return ExprPreflight::Settled(self.error_type);
        }
        // A numeric method twin means its operator; rewrite it first.
        let in_place_twin = self.desugar_numeric_twin(expr);
        // `empty` at a dense tensor, vector, or matrix slot is the typed zero
        // of that slot; rewrite it before it is checked.
        let empty_refused = matches!(expr.kind, HirExpressionKind::Empty)
            && expr.ty.is_none()
            && matches!(
                self.desugar_empty_dense(expr, expected),
                super::empty_dense::EmptyDense::Refused
            );
        if let (Some(_), Some(slot)) = (&store, expected) {
            // A store into a `wrapping<W>` slot may keep word arithmetic
            // across the whole operand tree; mark the tree before it is
            // checked and possibly rewritten.
            self.mark_word_ring(expr, slot);
        }
        // Constructor context is selected before dispatch: syntax may become
        // a tuple, set conversion, record, or dense zero. A settled preflight
        // skips the common annotation/store tail, so its helper owns recovery.
        let expected = match self.inferred_constructor_expected(expr, expected) {
            Ok(expected) => expected,
            Err(slot) => return ExprPreflight::Settled(slot),
        };
        if let Some(settled) = self.reject_empty_literal_without_cell(expr, expected) {
            return ExprPreflight::Settled(settled);
        }
        if let Some(settled) = self.desugar_inferred_constructor_shape(expr, expected) {
            return ExprPreflight::Settled(settled);
        }
        if let Some(settled) = self.desugar_bracket_literal_shape(expr, expected) {
            return ExprPreflight::Settled(settled);
        }
        if let Some(settled) = self.desugar_regex_hole(expr, expected) {
            return ExprPreflight::Settled(settled);
        }
        ExprPreflight::Checked {
            expected,
            in_place_twin,
            empty_refused,
        }
    }

    /// Apply the store/expected boundary, inference fixups, and annotation.
    ///
    /// Returns the store-facing type, which may remain a slot type while
    /// `expr.ty` carries the resolved member. An explicit `inf` widening
    /// returns the new outer node's type and annotates that node instead.
    fn finish_expr_check(&mut self, exit: ExprExit<'_>) -> TypeId {
        let ExprExit {
            expr,
            ty,
            expected,
            store,
            in_place_twin,
            saved_conversion,
        } = exit;
        // An imperative twin mutates in place and yields no value, even
        // though its desugared assignment is typed as the target.
        let ty = if in_place_twin && ty != self.error_type {
            self.vacuum_type()
        } else {
            ty
        };
        // Do not treat `last_synthesized_type` as a per-node table: nested
        // checks overwrite it, and preflight exits above need not update it.
        // The call checker reads it immediately for lifting diagnostics.
        self.expr_handoff.last_synthesized_type = Some(ty);
        self.expr_handoff.last_synthesized_expr = Some(expr.id);
        let synthesized = ty;
        if self.is_bottom(synthesized) {
            // No value reaches the destination. Preserve the expression's own
            // type, without binding an expected hole or inserting a store.
            let bottom = self.resolve_inferred_type(synthesized);
            expr.ty = Some(bottom);
            self.expr_handoff.pending_conversion = saved_conversion;
            return bottom;
        }
        self.record_exact_host_expr(expr, synthesized);
        if matches!(expr.kind, HirExpressionKind::Path(_)) {
            self.presentation.none_only_paths.remove(&expr.id);
            if self.types.equals(
                self.resolve_inferred_type(synthesized),
                self.types.primitive(Primitive::None),
            ) {
                self.presentation.none_only_paths.insert(expr.id);
            }
        }
        let ty = match (expected, store) {
            // These refused nodes have no value to coerce into the receiving slot.
            _ if matches!(
                expr.kind,
                HirExpressionKind::ShapedConversion(_)
                    | HirExpressionKind::ShapedConversionAssign(_)
            ) =>
            {
                ty
            }
            // An integer quotient cannot land in a float slot; the help
            // points at `÷`, which divides integers into an `f64`.
            (Some(expected), _)
                if matches!(expr.kind, HirExpressionKind::Binary(HirBinOp::Div, ..))
                    && self.is_integer_into_float(ty, expected) =>
            {
                self.error_id(
                    SemanticErrorKind::TypeMismatch,
                    radix_diagnostics::DiagnosticId::IntegerQuotientToFloatRequiresTrueDivision,
                    expr.span,
                );
                self.error_type
            }
            // An optional value stored into a declared cell that cannot hold
            // `none` is a named error, not a silent unwrap.
            (Some(expected), Some(site))
                if matches!(
                    site.kind,
                    HirStoreKind::Declaration
                        | HirStoreKind::Assignment
                        | HirStoreKind::Argument
                        | HirStoreKind::Return
                        | HirStoreKind::Yield
                        | HirStoreKind::Throw
                        | HirStoreKind::Field
                        | HirStoreKind::Element
                        | HirStoreKind::TuplePosition
                ) && !site.optional_slot
                    && self.reject_optional_into_plain_cell(ty, expected, expr.span) =>
            {
                // The named error stands alone: the node takes the slot's type.
                expected
            }
            (Some(expected), Some(site)) => self.coerce_store(expr, ty, expected, site),
            (Some(expected), None) => self
                .coerce_callable_discipline(expr, ty, expected)
                .unwrap_or_else(|| self.unify_expected(ty, expected, expr.span)),
            (None, _) => ty,
        };
        self.expr_handoff.pending_conversion = saved_conversion;
        if let Some(slot) = expected
            && ty != self.error_type
            && let Some(widened) = self.widen_into_rational(expr, synthesized, slot)
        {
            return widened;
        }
        // A bounded integer that landed in an `inf` slot keeps its own type
        // under an explicit widening node instead of being repainted.
        if let Some(slot) = expected
            && ty != self.error_type
            && let Some(widened) = self.widen_into_inf(expr, synthesized, slot)
        {
            return widened;
        }
        let resolved = self.resolve_inferred_type(ty);
        // `vacua` or a tuple literal landing in an optional / union slot is the
        // slot's single collection / tuple member; the store widens it.
        let mut resolved = match expr.kind {
            HirExpressionKind::Empty => self.vacua_collection_member(resolved).unwrap_or(resolved),
            HirExpressionKind::Tuple(..) => self
                .single_slot_member(resolved, |ty| matches!(ty, Type::Tuple(_)))
                .unwrap_or(resolved),
            _ => resolved,
        };
        let synthesized_resolved = self.resolve_inferred_type(synthesized);
        // Construct a list with its concrete type; widening to `any` belongs
        // to the store, not to the aggregate itself.
        if matches!(expr.kind, HirExpressionKind::Array(_))
            && ty != self.error_type
            && matches!(
                self.types.get(self.peel_nominal_aliases(resolved)),
                Type::Primitive(Primitive::Unknown)
            )
            && matches!(
                self.types
                    .get(self.peel_nominal_aliases(synthesized_resolved)),
                Type::Array(_)
            )
        {
            resolved = synthesized_resolved;
        }
        // Open-data storage widens a unary result after evaluating the numeric
        // operation; MIR must see the operator's numeric type, not `value`.
        let value_target = self.types.nullable_inner(resolved).unwrap_or(resolved);
        if matches!(expr.kind, HirExpressionKind::Unary(..))
            && ty != self.error_type
            && matches!(
                self.types.get(self.peel_nominal_aliases(value_target)),
                Type::Primitive(Primitive::Value)
            )
            && self.types.is_assignable(synthesized_resolved, value_target)
        {
            resolved = synthesized_resolved;
        }
        // A call produces its instantiated witness-ranged type even when its
        // enclosing store widens that value to an assignable destination.
        if matches!(expr.kind, HirExpressionKind::Call(..))
            && ty != self.error_type
            && resolved != synthesized_resolved
            && matches!(
                self.types.get(synthesized_resolved),
                Type::WitnessRangedInt { .. }
            )
            && self.types.is_assignable(synthesized_resolved, resolved)
        {
            resolved = synthesized_resolved;
        }
        // A text method call records the callee's own result type, not the slot it
        // widened into: the widening belongs to the store boundary (`⊥` default,
        // return, declaration), and the text intrinsic contract checks — here and
        // in MIR validation — read the node. A refused call keeps the slot type so
        // cascades stay suppressed.
        if matches!(expr.kind, HirExpressionKind::MethodCall(..))
            && ty != self.error_type
            && resolved != synthesized_resolved
            && synthesized_resolved == self.text_type()
        {
            resolved = synthesized_resolved;
        }
        // A register expression (matrix or vector) records its own shaped result
        // type, not an optional or union slot it widened into: the widening
        // belongs to the store boundary (return, declaration, assignment, arg),
        // while MIR lowering and aggregate validation require the expression
        // node itself to carry its concrete matrix/vector shape. Exclude `Path`
        // so narrowed optional bindings keep their slot-typed read semantics.
        // Qualified callable expressions likewise retain their authored signature
        // so source re-emission can recover its postfix modifiers.
        // Statement-bodied closures need their actual return contract for
        // fallthrough checking, even when their store widens to a union.
        let statement_closure = matches!(
            &expr.kind,
            HirExpressionKind::Closure(_, _, _, body)
                if matches!(body.kind, HirExpressionKind::Block(_) | HirExpressionKind::Handled { .. })
        );
        if !matches!(expr.kind, HirExpressionKind::Path(_))
            && ty != self.error_type
            && resolved != synthesized_resolved
            && matches!(
                self.types.get(self.peel_nominal_aliases(resolved)),
                Type::Option(_) | Type::Union(_)
            )
            && (matches!(
                self.types
                    .get(self.peel_nominal_aliases(synthesized_resolved)),
                Type::Matrix(..) | Type::Vector(..)
            ) || statement_closure
                && matches!(
                    self.types
                        .get(self.peel_nominal_aliases(synthesized_resolved)),
                    Type::Func(_)
                )
                || matches!(
                    self.types.get(self.peel_nominal_aliases(synthesized_resolved)),
                    Type::Func(sig)
                        if sig.is_capturing || sig.is_pure || sig.is_readonly || sig.is_static
                ))
        {
            resolved = synthesized_resolved;
        }
        // A closure landing in a plain function slot likewise records its
        // authored signature, not the slot type unification returns.
        // Collection callbacks synthesize a capturing expected signature so
        // both authored forms are admitted; repainting the node with that
        // slot type would make source re-emission invent `capture` (and
        // drop any authored `pure`/`readonly`/`static`). The store-facing
        // type returned above keeps the slot type. Pure/static promotion is
        // the exception: when the slot requires a discipline the closure did
        // not author, the promoted type stays on the node so downstream
        // lowering sees the settled contract; the callable-discipline pass
        // validates the body against the resolver's authored marks, not
        // this annotation. (`capture`/`readonly` are never promoted, so
        // authored marks for them always survive.) A slot whose shape —
        // arity, async, generator — differs from the authored signature is
        // an already-diagnosed mismatch and keeps the slot repaint.
        if matches!(expr.kind, HirExpressionKind::Closure(..))
            && ty != self.error_type
            && resolved != synthesized_resolved
        {
            let slot_sig = match self.types.get(self.peel_nominal_aliases(resolved)) {
                Type::Func(sig) => Some(sig.clone()),
                _ => None,
            };
            let synth_sig = match self
                .types
                .get(self.peel_nominal_aliases(synthesized_resolved))
            {
                Type::Func(sig) => Some(sig.clone()),
                _ => None,
            };
            if let (Some(slot_sig), Some(synth_sig)) = (slot_sig, synth_sig)
                && slot_sig.params.len() == synth_sig.params.len()
                && slot_sig.is_async == synth_sig.is_async
                && slot_sig.is_generator == synth_sig.is_generator
                && !(slot_sig.is_pure && !synth_sig.is_pure)
                && !(slot_sig.is_static && !synth_sig.is_static)
            {
                resolved = synthesized_resolved;
            }
        }
        // A same-width optional integer store (`saturating<u8> ∪ none` into
        // `u8 ∪ none`) keeps the source expression's own optional type so
        // calls, method calls, and paths retain their callee/storage type for
        // MIR validation while the store boundary supplies the destination type.
        if ty != self.error_type
            && resolved != synthesized_resolved
            && self
                .optional_int_policy_store(synthesized_resolved, resolved)
                .is_some()
        {
            resolved = synthesized_resolved;
        }
        // Keep the source point's declared type on the node when a compatible
        // Ruling 4 store records a runtime membership obligation or proves an
        // individual value against a narrower destination.
        if ty != self.error_type
            && resolved != synthesized_resolved
            && matches!(
                self.types
                    .get(self.peel_nominal_aliases(synthesized_resolved)),
                Type::Point(_)
            )
            && self
                .shape_obligations
                .point_membership_checks
                .contains_key(&expr.id)
        {
            resolved = synthesized_resolved;
        }
        // A binding that received an unresolved tensor edge-policy view keeps
        // that context; a path expression reading it is marked in turn, so
        // access and intrinsic checks see the shift through names.
        if let HirExpressionKind::Path(binding) = &expr.kind {
            if self
                .tensor_policy
                .tensor_edge_policies
                .shifted_bindings
                .contains(binding)
            {
                self.tensor_policy
                    .tensor_edge_policies
                    .shifted_expressions
                    .insert(expr.id);
            }
            if let Some(context) = self
                .tensor_policy
                .tensor_edge_policies
                .shifted_view_bindings
                .get(binding)
                .copied()
            {
                self.tensor_policy
                    .tensor_edge_policies
                    .shifted_view_expressions
                    .insert(expr.id, context);
            }
        }
        // The common exit annotates after inference resolution. This is not
        // full recursive finalization, which the program-level pass owns.
        // The returned `ty` can remain a slot type while this is its member.
        expr.ty = Some(resolved);
        self.record_tensor_edge_policy_runtime_type_use(resolved);
        ty
    }

    /// Check a thrown value against the active error sink and return bottom.
    ///
    /// A declared function channel uses a throw store without imposing its
    /// expected type on the payload; local/trap sinks instead synthesize the
    /// payload and unify into their accumulated type. Missing channels and
    /// mismatched payloads diagnose without changing the throw's result type.
    pub(super) fn check_throw(
        &mut self,
        value: &mut HirExpression,
        span: radix_lexer::Span,
    ) -> TypeId {
        // A declared `⇥ T` channel is a slot: the thrown value is a store
        // into `T`. Local and trap sinks accumulate.
        let value_ty = match self.body.error_sink {
            Some(ErrorSink::Function(slot)) => {
                self.check_store_by_type(value, slot, StoreSite::new(HirStoreKind::Throw))
            }
            _ => self.check_expr(value),
        };
        if let Some(err_ty) = self.body.error_sink.map(|sink| match sink {
            ErrorSink::Function(ty) | ErrorSink::Local(ty) => ty,
            // The throw payload accumulates into the trap hole — the same
            // funnel, no channel-specific typing.
            ErrorSink::Trap { hole: var, .. } => self.trap_sink_type(var),
        }) {
            self.unify_assign_issue(
                value_ty,
                err_ty,
                value.span,
                radix_diagnostics::DiagnosticId::ThrowValueTypeMismatch,
            );
        } else {
            self.error_id(
                SemanticErrorKind::TypeMismatch,
                radix_diagnostics::DiagnosticId::ThrowRequiresAlternateExit,
                span,
            );
        }
        self.types.primitive(Primitive::Never)
    }

    /// Record typed groups before any range-coordinate materialization.
    pub(super) fn record_control_destinations(
        &mut self,
        owner: HirId,
        coordinates: &[(DefId, Symbol)],
        filum: Option<radix_hir::HirFilum>,
        atomic: bool,
        axis_count: usize,
    ) {
        use radix_hir::{
            ControlBoundary, ControlDestinations, ControlOperations, ControlTargetId, HirFilumMode,
            TargetDescriptor,
        };
        let ids: Vec<_> = coordinates.iter().map(|(id, _)| *id).collect();
        let carried = self
            .loop_facts
            .carried_reduce_stack
            .iter()
            .any(|(_, ids)| ids.contains(&owner));
        let result = match filum {
            _ if carried => ControlDestinations::NonTargetable,
            Some(f) if f.mode == HirFilumMode::Group => ControlDestinations::NonTargetable,
            Some(f) => {
                let lane_owner = self
                    .lane_destination_stack
                    .last()
                    .filter(|(domain, _)| *domain == f.domain)
                    .map_or(owner, |(_, owner)| *owner);
                ControlDestinations::Targetable(vec![TargetDescriptor {
                    target_id: ControlTargetId::Lane(lane_owner),
                    coordinates: ids,
                    operations: ControlOperations::ContinueOnly,
                    boundary: ControlBoundary::Lane(lane_owner),
                }])
            }
            None => {
                let groups: Vec<Vec<DefId>> = if atomic {
                    vec![ids]
                } else if ids.is_empty() {
                    vec![Vec::new(); axis_count]
                } else {
                    ids.into_iter().map(|id| vec![id]).collect()
                };
                ControlDestinations::Targetable(
                    groups
                        .into_iter()
                        .enumerate()
                        .map(|(level, coordinates)| TargetDescriptor {
                            target_id: ControlTargetId::Sequential(owner, level),
                            coordinates,
                            operations: ControlOperations::BreakAndContinue,
                            boundary: ControlBoundary::Sequential,
                        })
                        .collect(),
                )
            }
        };
        if let Some(entry) = self
            .presentation
            .control_destinations
            .iter_mut()
            .find(|(id, _)| *id == owner)
        {
            entry.1 = result;
        } else {
            self.presentation.control_destinations.push((owner, result));
        }
    }

    /// Push the control destination or boundary frame recorded for `owner`.
    pub(super) fn push_control_destinations(&mut self, owner: HirId) -> bool {
        let Some((_, destinations)) = self
            .presentation
            .control_destinations
            .iter()
            .find(|(id, _)| *id == owner)
        else {
            return false;
        };
        match destinations {
            radix_hir::ControlDestinations::NonTargetable => {
                self.control_stack.push(ControlFrame::Boundary);
                true
            }
            radix_hir::ControlDestinations::Targetable(descriptors) => {
                let mut descriptors = descriptors.clone();
                let is_lane = descriptors
                    .iter()
                    .any(|d| matches!(d.target_id, radix_hir::ControlTargetId::Lane(_)));
                if is_lane {
                    let lane_id = descriptors[0].target_id;
                    // Inner clauses of a comma-head `thread lane` share the single
                    // atomic destination already pushed by the outer clause.
                    if self.control_stack.iter().rev().any(|frame| match frame {
                        ControlFrame::Targetable { descriptors, .. } => {
                            descriptors.iter().any(|d| d.target_id == lane_id)
                        }
                        ControlFrame::Boundary => false,
                    }) {
                        return false;
                    }
                    // Use the full comma-head coordinate tuple before the body is checked.
                    if let Some(state) = self.comma_head_coord_stack.last()
                        && state.clause_ids.contains(&owner)
                    {
                        let tuple: Vec<_> =
                            state.all_coordinates.iter().map(|(id, _)| *id).collect();
                        for descriptor in &mut descriptors {
                            if matches!(descriptor.target_id, radix_hir::ControlTargetId::Lane(_)) {
                                descriptor.coordinates.clone_from(&tuple);
                            }
                        }
                    }
                }
                self.control_stack.push(ControlFrame::Targetable {
                    descriptors,
                    is_lane,
                });
                true
            }
        }
    }

    pub(super) fn pop_control_frame(&mut self, pushed: bool) {
        if pushed {
            self.control_stack.pop();
        }
    }

    pub(super) fn current_control_owner(&self) -> Option<HirId> {
        self.control_stack
            .iter()
            .rev()
            .find_map(|frame| match frame {
                ControlFrame::Targetable { descriptors, .. } => descriptors
                    .first()
                    .map(|d| crate::passes::normal_exit::control_target_owner(d.target_id)),
                ControlFrame::Boundary => None,
            })
    }

    /// Resolve a targeted `break at [...]` or `continue at [...]` against the active
    /// control-destination stack and emit E2033 / E2034 / E2035 / E0847 on refusal.
    pub(super) fn check_targeted_control(
        &mut self,
        is_break: bool,
        target: &mut radix_hir::HirControlTarget,
        span: Span,
    ) {
        use radix_hir::{ControlOperations, ControlTargetId};
        target.target_id = None;
        let requested: Vec<DefId> = target.coordinates.iter().map(|(id, _)| *id).collect();

        // Phase 1: search within the current legal boundary.
        let mut saw_in_boundary_coord = false;
        let mut exact_match: Option<(ControlTargetId, ControlOperations)> = None;
        let mut boundary_idx = None;
        for (idx, frame) in self.control_stack.iter().enumerate().rev() {
            match frame {
                ControlFrame::Boundary => {
                    boundary_idx = Some(idx);
                    break;
                }
                ControlFrame::Targetable {
                    descriptors,
                    is_lane,
                } => {
                    for descriptor in descriptors {
                        if !descriptor.coordinates.is_empty() && descriptor.coordinates == requested
                        {
                            exact_match = Some((descriptor.target_id, descriptor.operations));
                            break;
                        }
                        if requested
                            .iter()
                            .any(|id| descriptor.coordinates.contains(id))
                        {
                            saw_in_boundary_coord = true;
                        }
                    }
                    if exact_match.is_some() {
                        break;
                    }
                    if *is_lane {
                        boundary_idx = Some(idx);
                        break;
                    }
                }
            }
        }

        if let Some((target_id, operations)) = exact_match {
            if is_break && operations == ControlOperations::ContinueOnly {
                self.error_id(
                    SemanticErrorKind::TypeMismatch,
                    radix_diagnostics::DiagnosticId::BreakInThreadBody,
                    span,
                );
            } else {
                target.target_id = Some(target_id);
            }
            return;
        }

        if saw_in_boundary_coord {
            self.error_id(
                SemanticErrorKind::TypeMismatch,
                radix_diagnostics::DiagnosticId::TargetedControlGroupMismatch,
                span,
            );
            return;
        }

        // Phase 2: check whether any requested coordinate belongs beyond a boundary.
        if let Some(limit) = boundary_idx {
            for frame in self.control_stack[..limit].iter().rev() {
                if let ControlFrame::Targetable { descriptors, .. } = frame
                    && descriptors.iter().any(|descriptor| {
                        requested
                            .iter()
                            .any(|id| descriptor.coordinates.contains(id))
                    })
                {
                    self.error_id(
                        SemanticErrorKind::TypeMismatch,
                        radix_diagnostics::DiagnosticId::TargetedControlCrossesBoundary,
                        span,
                    );
                    return;
                }
            }
        }

        // Phase 3: no enclosing `at [...]` coordinate matches.
        self.error_id(
            SemanticErrorKind::TypeMismatch,
            radix_diagnostics::DiagnosticId::TargetedControlUnknownCoordinate,
            span,
        );
    }

    /// Begin comma-head `apud` splitting if `expr` is the outermost loop of a
    /// comma head carrying coordinates from lowering.
    fn enter_comma_head_coords(&mut self, expr: &mut HirExpression) -> bool {
        let Some(meta) = self.comma_head_coords.get(&expr.id).cloned() else {
            return false;
        };
        let clause_ids = collect_comma_head_clause_ids(expr, meta.clause_count);
        if clause_ids.len() < 2 {
            return false;
        }
        let all_coordinates = match &mut expr.kind {
            HirExpressionKind::For { coordinates, .. }
            | HirExpressionKind::ForLockstep { coordinates, .. } => std::mem::take(coordinates),
            _ => return false,
        };
        if all_coordinates.is_empty() {
            return false;
        }
        self.comma_head_coord_stack.push(CommaHeadCoordState {
            clause_ids,
            clause_index: 0,
            all_coordinates,
            shadowed_outer: meta.shadowed_outer,
            cursor: 0,
            expected_total: 0,
            head_span: expr.span,
            suppress_head_arity: false,
        });
        true
    }

    /// Whether `expr_id` is the next expected clause of the active comma head.
    pub(super) fn is_active_comma_head_clause(&self, expr_id: HirId) -> bool {
        self.comma_head_coord_stack
            .last()
            .and_then(|state| state.clause_ids.get(state.clause_index))
            .is_some_and(|&expected_id| expected_id == expr_id)
    }

    /// Whether the active comma head still has inner clauses to check after the current one.
    pub(super) fn has_more_comma_head_clauses(&self) -> bool {
        self.comma_head_coord_stack
            .last()
            .is_some_and(|state| state.clause_index < state.clause_ids.len())
    }

    /// Rewrite or reject references to unclaimed comma-head coordinates in an
    /// inner clause's source expression.
    pub(super) fn rewrite_unclaimed_comma_head_coords(&mut self, expr: &mut HirExpression) {
        let Some(state) = self.comma_head_coord_stack.last() else {
            return;
        };
        if state.clause_index == 0 || state.cursor >= state.all_coordinates.len() {
            return;
        }
        let mut rewriter = UnclaimedCoordRewriter {
            unclaimed: &state.all_coordinates[state.cursor..],
            shadowed_outer: &state.shadowed_outer,
            errors: &mut self.errors,
            errored_exprs: &mut self.errored_exprs,
        };
        radix_hir::visit::HirVisitorMut::visit_expr_mut(&mut rewriter, expr);
    }

    /// Rewrite or reject references to unclaimed comma-head coordinates in a
    /// binder-tail or destructuring statement belonging to an outer clause.
    pub(super) fn rewrite_unclaimed_comma_head_coords_in_stmt(&mut self, stmt: &mut HirStatement) {
        let Some(state) = self.comma_head_coord_stack.last() else {
            return;
        };
        if state.clause_index == 0 || state.cursor >= state.all_coordinates.len() {
            return;
        }
        let mut rewriter = UnclaimedCoordRewriter {
            unclaimed: &state.all_coordinates[state.cursor..],
            shadowed_outer: &state.shadowed_outer,
            errors: &mut self.errors,
            errored_exprs: &mut self.errored_exprs,
        };
        radix_hir::visit::HirVisitorMut::visit_stmt_mut(&mut rewriter, stmt);
    }

    /// Claim `wanted` coordinates for the current comma-head clause, emitting
    /// `itera_apud_head_arity_mismatch` on the final clause if the head total
    /// disagrees with the authored list. Returns `(claimed, unclaimed_recovery)`.
    pub(super) fn claim_comma_head_coordinates(
        &mut self,
        wanted: usize,
        suppress: bool,
    ) -> CommaHeadClaim {
        let Some(state) = self.comma_head_coord_stack.last_mut() else {
            return (Vec::new(), Vec::new());
        };
        state.clause_index += 1;
        if suppress {
            state.suppress_head_arity = true;
        } else {
            state.expected_total += wanted;
        }
        let available = state.all_coordinates.len().saturating_sub(state.cursor);
        let take = wanted.min(available);
        let claimed = state.all_coordinates[state.cursor..state.cursor + take].to_vec();
        state.cursor += take;
        let is_last = state.clause_index == state.clause_ids.len();
        let mut unclaimed = Vec::new();
        let mismatch = if is_last {
            unclaimed = state.all_coordinates[state.cursor..].to_vec();
            state.cursor = state.all_coordinates.len();
            (!state.suppress_head_arity && state.expected_total != state.all_coordinates.len())
                .then_some((
                    state.expected_total,
                    state.all_coordinates.len(),
                    state.head_span,
                ))
        } else {
            None
        };
        if let Some((expected, actual, span)) = mismatch {
            self.errors.push(
                SemanticError::from_id(
                    radix_diagnostics::DiagnosticId::ForLoopApudHeadArityMismatch,
                    SemanticErrorKind::TypeMismatch,
                    span,
                )
                .with_arg("expected", expected.to_string())
                .with_arg("actual", actual.to_string()),
            );
        }
        (claimed, unclaimed)
    }

    /// Check an `itera` source, coordinate admission, binders, and loop body.
    ///
    /// Resolution/lowering supplies distinct binder definitions and matching
    /// names. The source is checked before opening the body scope; a bare enum
    /// type name is admitted specially for non-range iteration. `Ab` requires
    /// an interval, while other modes dispatch through `itera_element` after
    /// peeling access markers. Coordinates require `Ex` and its index surface.
    ///
    /// AIR tensor coordinates can narrow to literal extent ranges; other
    /// kernel tensor/matrix coordinates use signed 32-bit carriers. Binder
    /// types and range/extent facts are installed before loop-entry mutation
    /// analysis, which can invalidate unsafe facts. Body scope and range
    /// binders are released afterwards. Diagnostics do not suppress the body
    /// walk; an invalid range source uses `numerus` for recovery. Always
    /// returns `vacuum`, not an error sentinel for a diagnosed loop.
    // WHY: this internal analysis entry threads independently supplied context; grouping it into a wrapper would not shrink the argument set.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn check_itera_expr(
        &mut self,
        expr_id: HirId,
        mode: radix_hir::HirForMode,
        coordinate_bindings: &mut Vec<(DefId, Symbol)>,
        (binding, binding_name): (DefId, Symbol),
        mutable: bool,
        lane_domain: bool,
        group_head: bool,
        filum: Option<radix_hir::HirFilum>,
        binding_ty: &mut Option<TypeId>,
        iter: &mut Box<HirExpression>,
        guard_prelude_len: &mut usize,
        guard: Option<&mut radix_hir::HirLoopGuard>,
        filter: Option<&mut HirExpression>,
        block: &mut HirBlock,
        field_walk: &mut Option<super::for_fields::FieldWalk>,
    ) -> TypeId {
        let in_comma_head = self.is_active_comma_head_clause(expr_id);
        if in_comma_head {
            self.rewrite_unclaimed_comma_head_coords(iter);
        }
        // An `ordo` name in `itera ex` source position names the enum's own
        // member series, which the ordinary expression checker rejects as a
        // type-kind name. Use the enum type as the source type; every other
        // expression still checks normally.
        let enum_source_ty = if matches!(mode, radix_hir::HirForMode::Range)
            || matches!(iter.kind, HirExpressionKind::SpaceSpecialize { .. })
        {
            None
        } else {
            self.enum_iteration_source_type(iter)
                .or_else(|| self.space_method_source_type(iter))
        };
        let iter_ty = if matches!(mode, radix_hir::HirForMode::Range) {
            self.check_expr_allowing_unbounded_intervallum(iter)
        } else if let HirExpressionKind::SpaceSpecialize { space } = &mut iter.kind {
            let ty = self.check_space_specialize_expr(space, iter.span);
            iter.ty = Some(ty);
            ty
        } else if let Some(ty) = enum_source_ty {
            iter.ty = Some(ty);
            ty
        } else if matches!(mode, radix_hir::HirForMode::From)
            && self.is_bound_family_call_expr(iter)
        {
            self.with_bound_space_source(|tc| tc.check_expr(iter))
        } else {
            self.check_expr(iter)
        };
        if matches!(mode, radix_hir::HirForMode::From)
            && let Type::Space(space_def) = self.types.get(iter_ty).clone()
            && !matches!(self.types.get(iter_ty), Type::Error)
        {
            self.check_dependent_space_host_admission(space_def, iter.span);
        }
        // A collection field read through an immutable `ref` root
        // is a read-only view of the carrier collection. Use that
        // carrier for iterable-shape dispatch; field projections
        // retain their `Ref` type for access and borrow checks.
        let dispatch_ty = if matches!(mode, radix_hir::HirForMode::Range) {
            iter_ty
        } else {
            self.types
                .peel_access_marker(self.resolve_inferred_type(iter_ty))
                .1
        };

        let mut comma_head_unclaimed: Vec<(DefId, Symbol)> = Vec::new();
        let mut ex_head_rank: Option<usize> = None;
        if in_comma_head {
            match mode {
                radix_hir::HirForMode::Range => {
                    let (claimed, unclaimed) = self.claim_comma_head_coordinates(1, false);
                    *coordinate_bindings = claimed;
                    comma_head_unclaimed = unclaimed;
                }
                radix_hir::HirForMode::From | radix_hir::HirForMode::Ref => {
                    match comma_head_source_rank(self.types, dispatch_ty) {
                        SourceCoordRank::Rank(rank) => {
                            let (claimed, unclaimed) =
                                self.claim_comma_head_coordinates(rank, false);
                            *coordinate_bindings = claimed;
                            comma_head_unclaimed = unclaimed;
                            ex_head_rank = Some(rank);
                        }
                        SourceCoordRank::RecordOrStruct => {
                            self.error_id(
                                SemanticErrorKind::TypeMismatch,
                                radix_diagnostics::DiagnosticId::ForLoopCampiLockstepUnsupported,
                                iter.span,
                            );
                            comma_head_unclaimed = self.claim_comma_head_coordinates(0, true).1;
                        }
                        SourceCoordRank::UnresolvedParam => {
                            let ty_name = self.format_type_for_diagnostic(dispatch_ty);
                            self.error_id_with_args(
                                SemanticErrorKind::TypeMismatch,
                                radix_diagnostics::DiagnosticId::ForLoopCampiStructureUnresolved,
                                iter.span,
                                &[("type", ty_name)],
                            );
                            comma_head_unclaimed = self.claim_comma_head_coordinates(0, true).1;
                        }
                        SourceCoordRank::Error => {
                            comma_head_unclaimed = self.claim_comma_head_coordinates(0, true).1;
                        }
                        SourceCoordRank::Unindexed => {
                            self.error_id(
                                SemanticErrorKind::TypeMismatch,
                                radix_diagnostics::DiagnosticId::ForLoopApudRequiresIndexedIterable,
                                iter.span,
                            );
                            comma_head_unclaimed = self.claim_comma_head_coordinates(0, true).1;
                        }
                    }
                }
            }
            if self.has_more_comma_head_clauses() {
                let prefix_len = block.statements.len().saturating_sub(1);
                for stmt in &mut block.statements[..prefix_len] {
                    self.rewrite_unclaimed_comma_head_coords_in_stmt(stmt);
                }
            }
        }

        let is_zero_origin_unstepped = matches!(
            &iter.kind,
            HirExpressionKind::Range { start, step, .. }
                if matches!(
                    &start.kind,
                    HirExpressionKind::Literal(radix_hir::HirLiteral::Int(0))
                ) && step.is_none()
        );
        if matches!(mode, radix_hir::HirForMode::Range) {
            super::range::check_range_extent_binder_shadowing(self, iter, binding_name);
            let is_unbounded = radix_hir::is_unbounded_intervallum(iter);
            if lane_domain && is_unbounded {
                self.error_id(
                    SemanticErrorKind::TypeMismatch,
                    radix_diagnostics::DiagnosticId::UnboundedRangeThreadRefused,
                    iter.span,
                );
            } else if lane_domain
                && matches!(&iter.kind, HirExpressionKind::Range { .. })
                && !is_zero_origin_unstepped
            {
                self.errors.push(SemanticError::from_id(
                    radix_diagnostics::DiagnosticId::ForLoopLaneRangeRequiresZeroOrigin,
                    SemanticErrorKind::LoweringError,
                    iter.span,
                ));
            }
        }
        let has_coordinates = !coordinate_bindings.is_empty();
        let atomic = matches!(
            self.types.get(dispatch_ty),
            Type::Map(..) | Type::Ledger(..)
        );
        let axis_count = if matches!(mode, radix_hir::HirForMode::Range) {
            1
        } else {
            apud_rank(self.types, dispatch_ty).map_or(1, |rank| (rank as usize).max(1))
        };
        self.record_control_destinations(expr_id, coordinate_bindings, filum, atomic, axis_count);

        // A single `apud` name over a record or genus walks that value's
        // immediate instance fields. Typecheck unrolls the walk into one checked
        // step per field, so no per-field union or erased carrier is introduced.
        if !in_comma_head
            && matches!(mode, radix_hir::HirForMode::From)
            && has_coordinates
            && matches!(
                self.types.get(dispatch_ty),
                Type::Record(_) | Type::Struct(_)
            )
        {
            self.validate_labeled_apud_coordinates(
                expr_id,
                dispatch_ty,
                iter.span,
                mode,
                coordinate_bindings.len(),
                guard_prelude_len,
                block,
                false,
            );
            let pushed_control = self.push_control_destinations(expr_id);
            *field_walk = super::for_fields::check_field_walk(
                self,
                dispatch_ty,
                coordinate_bindings,
                binding,
                binding_name,
                mutable,
                iter,
                guard.as_deref(),
                filter.as_deref(),
                block,
                iter.span,
            );
            self.pop_control_frame(pushed_control);
            return self.vacuum_type();
        }

        if !in_comma_head
            && matches!(mode, radix_hir::HirForMode::From)
            && has_coordinates
            && matches!(self.types.get(dispatch_ty), Type::Param(_))
        {
            let ty_name = self.format_type_for_diagnostic(dispatch_ty);
            self.error_id_with_args(
                SemanticErrorKind::TypeMismatch,
                radix_diagnostics::DiagnosticId::ForLoopCampiStructureUnresolved,
                iter.span,
                &[("type", ty_name)],
            );
            return self.vacuum_type();
        }

        if !in_comma_head
            && matches!(mode, radix_hir::HirForMode::Range)
            && has_coordinates
            && coordinate_bindings.len() != 1
        {
            self.errors.push(
                SemanticError::from_id(
                    radix_diagnostics::DiagnosticId::ForLoopApudArityMismatch,
                    SemanticErrorKind::TypeMismatch,
                    iter.span,
                )
                .with_arg("expected", "1")
                .with_arg("actual", coordinate_bindings.len().to_string()),
            );
        }

        // Arity rule: the `apud` names are exactly what goes in
        // the index brackets to get the element back, so their count
        // equals the iterable's rank — tensor shape length, matrix 2,
        // list 1, tabula 1 or its tuple-key arity — never a partial
        // bind. A rank >= 2 tensor without an `apud` clause is arity
        // 0 != rank. Unindexed iterables (copia, cursors, text, …)
        // reject `apud` fail-closed.
        let number = self.number_type();
        let mut coordinate_types = vec![number; coordinate_bindings.len()];
        let check_ex_coordinates = matches!(
            mode,
            radix_hir::HirForMode::From | radix_hir::HirForMode::Ref
        ) && (!in_comma_head
            || ex_head_rank.is_some_and(|rank| rank == coordinate_bindings.len()));
        // Strict-prefix group admission records `(rank, prefix)`; the storage root
        // is resolved when the frame is pushed so a nested suffix lane matches by
        // source identity, not TypeId alone.
        let mut group_prefix: Option<(u64, usize)> = None;
        let mut suffix_bind = false;
        if check_ex_coordinates {
            match itera_apud_coordinates(
                self.types,
                dispatch_ty,
                number,
                has_coordinates,
                coordinate_bindings.len(),
            ) {
                IteraApud::Admitted(types) => coordinate_types = types,
                IteraApud::RequiresIndexed => self.error_id(
                    SemanticErrorKind::TypeMismatch,
                    radix_diagnostics::DiagnosticId::ForLoopApudRequiresIndexedIterable,
                    iter.span,
                ),
                // A `thread group` head binds a strict prefix `[0,G)` of a ranked
                // tensor's coordinates; the lane domain is the suffix `[G,R)`.
                IteraApud::Mismatch { expected, actual }
                    if group_head
                        && (1..expected).contains(&(actual as u64))
                        && super::expr::apud_rank(self.types, dispatch_ty) == Some(expected) =>
                {
                    group_prefix = Some((expected, coordinate_bindings.len()));
                    coordinate_types = vec![number; coordinate_bindings.len()];
                }
                // A `thread lane` head nested in that group's body binds exactly the
                // suffix `[G,R)` of the same source storage; any other partial count,
                // or a different tensor of the same type, is refused.
                IteraApud::Mismatch { expected, actual }
                    if lane_domain
                        && !group_head
                        && self.loop_facts.group_prefix_stack.last().is_some_and(
                            |(group_source, rank, prefix)| {
                                super::lockstep_independence::source_root(
                                    iter,
                                    &self.loop_facts.lockstep_path_aliases,
                                    &self.loop_facts.lockstep_alias_unknown,
                                ) == Some(*group_source)
                                    && expected == *rank
                                    && actual as u64 == rank - *prefix as u64
                            },
                        ) =>
                {
                    suffix_bind = true;
                    coordinate_types = vec![number; coordinate_bindings.len()];
                }
                IteraApud::Mismatch { expected, actual } => self.errors.push(
                    SemanticError::from_id(
                        radix_diagnostics::DiagnosticId::ForLoopApudArityMismatch,
                        SemanticErrorKind::TypeMismatch,
                        iter.span,
                    )
                    .with_arg("expected", expected.to_string())
                    .with_arg("actual", actual.to_string()),
                ),
            }
        }

        if check_ex_coordinates
            && (self.body.posture.is_air_function() || self.body.posture.is_nucleum_entry())
        {
            self.kernel_apud_coordinates_for_source(dispatch_ty, Some(iter), &mut coordinate_types);
        } else if check_ex_coordinates
            && has_coordinates
            && let Some(types) = super::tensor_index::host_coordinate_types(
                self,
                dispatch_ty,
                number,
                coordinate_bindings.len(),
            )
        {
            for &coord_ty in &types {
                self.types.array(coord_ty);
            }
            self.types.array(number);
            coordinate_types = types;
        }

        let elem_ty = if matches!(mode, radix_hir::HirForMode::Range) {
            if let Some(bound) = self.intervallum_bound_type(iter_ty) {
                self.constant_range_loop_type(iter, bound)
            } else {
                self.error_id(
                    SemanticErrorKind::TypeMismatch,
                    radix_diagnostics::DiagnosticId::ForLoopAbSourceRequiresRange,
                    iter.span,
                );
                self.number_type()
            }
        } else if matches!(mode, radix_hir::HirForMode::From)
            && let HirExpressionKind::SpaceSpecialize { space } = &iter.kind
            && let Some(space_ref) = space.to_space_ref()
            && !matches!(self.types.get(dispatch_ty), Type::Error)
        {
            self.types.point(space_ref)
        } else {
            self.itera_element_type(dispatch_ty, mode, iter.span)
        };
        if matches!(self.types.get(dispatch_ty), Type::Space(id) if self.types.space_mapping(*id).is_some())
        {
            self.types
                .sized_numeric(Primitive::Int, radix_types::NumericWidth::Inf);
        }
        if let Type::Space(id) = self.types.get(dispatch_ty).clone()
            && let Some(spec) = self.types.space_binder(id)
        {
            match spec.op {
                radix_syntax::SpaceBinderOp::Product if self.host_bound_space_supported() => {
                    self.types
                        .sized_numeric(Primitive::Int, radix_types::NumericWidth::Inf);
                }
                radix_syntax::SpaceBinderOp::Sum
                    if spec.sum_point_member_space().is_some()
                        && self.host_bound_space_supported() => {}
                _ => {
                    self.error_id(
                        SemanticErrorKind::TypeMismatch,
                        radix_diagnostics::DiagnosticId::SpaceBinderLiveUnsupported,
                        iter.span,
                    );
                }
            }
        }

        // Array loop binders lower to numeric projections of a hidden element.
        // For a point, those positions denote named axes in declaration order.
        if let Type::Space(def_id) = self.types.get(dispatch_ty).clone()
            && let Some((_, axes)) = self.space_axis_summary(def_id)
        {
            let axes: Vec<_> = axes.into_iter().map(|(name, _)| name).collect();
            let witness = block.statements.first().and_then(|first| {
                self.presentation
                    .destructures
                    .iter()
                    .find(|entry| {
                        entry.stmt_ids.first() == Some(&first.id)
                            && entry.stmt_ids.len() <= *guard_prelude_len
                            && block
                                .statements
                                .iter()
                                .zip(&entry.stmt_ids)
                                .all(|(stmt, id)| stmt.id == *id)
                    })
                    .cloned()
            });
            if let Some(witness) = witness
                && let radix_hir::HirDestructurePattern::Array { elements, rest } = witness.pattern
            {
                if elements.len() != axes.len() || rest.is_some() {
                    self.error_id(
                        SemanticErrorKind::TypeMismatch,
                        radix_diagnostics::DiagnosticId::SpaceLoopBinderArity,
                        iter.span,
                    );
                }
                let subject = if witness.hoisted {
                    match &block.statements[0].kind {
                        HirStatementKind::Local(local)
                            if local.init.as_ref().is_some_and(|init|
                                matches!(init.kind, HirExpressionKind::Path(id) if id == binding)) => Some(local.def_id),
                        _ => None,
                    }
                } else {
                    Some(binding)
                };
                for stmt in block.statements.iter_mut().take(witness.stmt_ids.len()) {
                    let HirStatementKind::Local(local) = &mut stmt.kind else {
                        continue;
                    };
                    let Some(init) = &mut local.init else {
                        continue;
                    };
                    let HirExpressionKind::Index(object, index) = &mut init.kind else {
                        continue;
                    };
                    if !matches!(object.kind, HirExpressionKind::Path(id) if Some(id) == subject) {
                        continue;
                    }
                    let HirExpressionKind::Literal(radix_hir::HirLiteral::Int(position)) =
                        &index.kind
                    else {
                        continue;
                    };
                    if let Some(&name) = axes.get(*position as usize) {
                        init.kind = HirExpressionKind::Field(object.clone(), name);
                    }
                }
            }
        }

        // A valid zero-origin unstepped range coordinate lowers as an immutable
        // local at the top of the loop body initialized from the range binder,
        // keeping `coordinates` empty on the range HIR node so every backend
        // executes an ordinary counted range.
        let is_descending_range = matches!(
            &iter.kind,
            HirExpressionKind::Range {
                descending: true,
                ..
            }
        );
        let mut materialized_range_coord: Option<DefId> = None;
        if matches!(mode, radix_hir::HirForMode::Range)
            && coordinate_bindings.len() == 1
            && !(lane_domain && (!is_zero_origin_unstepped || is_descending_range))
            && self.intervallum_bound_type(iter_ty).is_some()
        {
            let (coord_def, coord_name) = coordinate_bindings[0];
            let init_id = HirId(self.ids.next_hir_id);
            self.ids.next_hir_id += 1;
            let stmt_id = HirId(self.ids.next_hir_id);
            self.ids.next_hir_id += 1;
            let coord_stmt = HirStatement {
                id: stmt_id,
                kind: HirStatementKind::Local(radix_hir::HirLocal {
                    def_id: coord_def,
                    name: coord_name,
                    ty: None,
                    init: Some(HirExpression {
                        id: init_id,
                        kind: HirExpressionKind::Path(binding),
                        ty: None,
                        span: iter.span,
                    }),
                    mutable: false,
                    is_await: false,
                    runtime_provided: false,
                    await_store: None,
                    size: radix_hir::HirLocalSize::None,
                }),
                span: iter.span,
            };
            block.statements.insert(0, coord_stmt);
            *guard_prelude_len += 1;
            coordinate_bindings.clear();
            coordinate_types.clear();
            self.loop_facts.dimension_binders.insert(coord_def);
            self.presentation
                .range_coordinates
                .push(radix_hir::HirRangeCoordinate {
                    expr: expr_id,
                    stmt_id,
                    local: coord_def,
                    name: coord_name,
                });
            materialized_range_coord = Some(coord_def);
        }

        if matches!(mode, radix_hir::HirForMode::Range)
            && !coordinate_bindings.is_empty()
            && (self.body.posture.is_air_function() || self.body.posture.is_nucleum_entry())
        {
            // WHY: descending lane-range coordinates cannot materialize from the
            // descending range binder (`i != r`), so they stay in `coordinate_bindings`
            // and need the same concrete kernel width as the range binder instead of bare `int`.
            let coordinate = if elem_ty == number {
                self.width_type(radix_types::NumericWidth::I32)
            } else {
                elem_ty
            };
            self.types.array(coordinate);
            coordinate_types.fill(coordinate);
        }

        self.push_scope();
        for ((def_id, _name), ty) in coordinate_bindings.iter().zip(coordinate_types) {
            self.insert_binding(*def_id, ty);
            self.loop_facts.dimension_binders.insert(*def_id);
        }
        for (def_id, _) in &comma_head_unclaimed {
            self.insert_binding(*def_id, number);
        }
        if matches!(mode, radix_hir::HirForMode::From) && self.body.posture.is_nucleum_entry() {
            super::tensor_index::record_partial_coordinate_binder_extents(
                self,
                dispatch_ty,
                coordinate_bindings,
                if group_prefix.is_some() {
                    PartialBind::Prefix
                } else if suffix_bind {
                    PartialBind::Suffix
                } else {
                    PartialBind::Whole
                },
            );
        }
        self.insert_binding_with_scalar(binding, elem_ty, false, mutable);
        self.validate_labeled_apud_coordinates(
            expr_id,
            dispatch_ty,
            iter.span,
            mode,
            coordinate_bindings.len(),
            guard_prelude_len,
            block,
            true,
        );
        let space_point_binder = !mutable
            && matches!(mode, radix_hir::HirForMode::From)
            && matches!(
                self.types.get(self.types.peel_access_marker(dispatch_ty).1),
                Type::Space(_)
            );
        if space_point_binder {
            self.flow.space_point_binders.insert(binding);
        }
        // Interval facts for the binders, seeded before the loop-entry policy
        // runs so a body that may write a mutable source drops them.
        match mode {
            radix_hir::HirForMode::Range => {
                self.seed_range_loop_binder(binding, binding_name, iter);
                for &(coord_def, coord_name) in coordinate_bindings.iter() {
                    self.seed_range_loop_binder(coord_def, coord_name, iter);
                }
                if super::range::has_computed_endpoint(iter) {
                    self.loop_facts.computed_range_binders.insert(binding);
                }
            }
            radix_hir::HirForMode::From | radix_hir::HirForMode::Ref
                if !coordinate_bindings.is_empty() =>
            {
                self.seed_coordinates_partial(
                    dispatch_ty,
                    Some(iter),
                    coordinate_bindings,
                    if group_prefix.is_some() {
                        PartialBind::Prefix
                    } else if suffix_bind {
                        PartialBind::Suffix
                    } else {
                        PartialBind::Whole
                    },
                );
            }
            _ => {}
        }
        let previous_positive_size_params = self.nominals.lane_positive_size_params.clone();
        if lane_domain {
            let shape = match self.types.get(dispatch_ty) {
                Type::Tensor(_, shape) | Type::Matrix(_, shape) => Some(*shape),
                _ => None,
            };
            if let Some(shape) = shape {
                let dimensions = match self.types.get_index(shape) {
                    IndexExpr::Tuple(dimensions) => dimensions.clone(),
                    _ => vec![shape],
                };
                for dimension in dimensions {
                    if let IndexExpr::Param(name) = self.types.get_index(dimension)
                        && let Some(def_id) = self.fn_scope.size_params.def_for_name(*name)
                    {
                        self.nominals.lane_positive_size_params.insert(def_id);
                    }
                }
            }
        }
        let proven_map_key = if matches!(
            self.types.get(dispatch_ty),
            Type::Map(..) | Type::Ledger(..)
        ) {
            match mode {
                radix_hir::HirForMode::From if !coordinate_bindings.is_empty() => {
                    coordinate_bindings
                        .iter()
                        .map(|(def_id, _)| *def_id)
                        .collect()
                }
                radix_hir::HirForMode::Ref => {
                    let mut keys = Vec::new();
                    if !mutable {
                        keys.push(binding);
                    }
                    keys.extend(coordinate_bindings.iter().map(|(def_id, _)| *def_id));
                    keys
                }
                _ => Vec::new(),
            }
        } else {
            Vec::new()
        };
        let pushed_group_prefix = group_prefix.is_some_and(|(rank, prefix)| {
            let Some(root) = super::lockstep_independence::source_root(
                iter,
                &self.loop_facts.lockstep_path_aliases,
                &self.loop_facts.lockstep_alias_unknown,
            ) else {
                // No stable storage root: admit the prefix head itself, but do not
                // open a suffix lane domain (identity is required for nested lanes).
                return false;
            };
            self.loop_facts
                .group_prefix_stack
                .push((root, rank, prefix));
            true
        });
        let pushed_control = self.push_control_destinations(expr_id);
        self.check_loop_block_guarded_over_with_map_key(
            iter,
            proven_map_key,
            *guard_prelude_len,
            guard,
            filter,
            block,
        );
        self.pop_control_frame(pushed_control);
        if pushed_group_prefix {
            self.loop_facts.group_prefix_stack.pop();
        }
        self.nominals.lane_positive_size_params = previous_positive_size_params;
        if space_point_binder {
            self.flow.space_point_binders.remove(&binding);
        }
        self.loop_facts.computed_range_binders.remove(&binding);
        *binding_ty = Some(self.resolve_inferred_type(elem_ty));
        self.release_range_binders(
            std::iter::once(binding)
                .chain(materialized_range_coord)
                .chain(coordinate_bindings.iter().map(|(def_id, _)| *def_id)),
        );
        self.pop_scope();
        self.vacuum_type()
    }

    /// Validate any labeled `apud` (`at [axis: pos]`) witnesses owned by `expr_id`
    /// using the shared side-effect-free [`Self::lookup_named_projection`] query.
    ///
    /// Invalid witnesses have their synthesized `let <label> = <point>.<label>`
    /// prelude local stripped so typechecking does not emit cascading field-access
    /// errors on top of the root labeled-`at` diagnostic.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn validate_labeled_apud_coordinates(
        &mut self,
        expr_id: HirId,
        dispatch_ty: TypeId,
        source_span: Span,
        mode: radix_hir::HirForMode,
        coord_count: usize,
        guard_prelude_len: &mut usize,
        block: &mut HirBlock,
        bind_stripped_in_scope: bool,
    ) {
        let mut owned: Vec<radix_hir::HirLabeledCoordinate> = self
            .presentation
            .labeled_coordinates
            .iter()
            .copied()
            .filter(|w| w.expr == expr_id)
            .collect();
        if owned.is_empty() {
            return;
        }
        owned.sort_by_key(|w| w.slot);

        let mut strip_stmts: Vec<HirId> = Vec::new();
        let mut strip_locals: Vec<DefId> = Vec::new();

        if owned.len() != coord_count {
            self.error_id(
                SemanticErrorKind::TypeMismatch,
                radix_diagnostics::DiagnosticId::LabeledApudIncompleteOrMixed,
                source_span,
            );
            for w in &owned {
                if let Some(stmt_id) = w.stmt_id {
                    strip_stmts.push(stmt_id);
                }
                strip_locals.push(w.label_local);
            }
        } else if !matches!(
            mode,
            radix_hir::HirForMode::From | radix_hir::HirForMode::Ref
        ) || !matches!(self.types.get(dispatch_ty), Type::Space(_))
        {
            if !matches!(self.types.get(dispatch_ty), Type::Error) {
                self.error_id(
                    SemanticErrorKind::TypeMismatch,
                    radix_diagnostics::DiagnosticId::LabeledApudRequiresSpace,
                    source_span,
                );
            }
            for w in &owned {
                if let Some(stmt_id) = w.stmt_id {
                    strip_stmts.push(stmt_id);
                }
                strip_locals.push(w.label_local);
            }
        } else {
            let Type::Space(space_def) = self.types.get(dispatch_ty).clone() else {
                return;
            };
            let space_name = self.space_def_display_name(space_def);
            let axis_names: Vec<Symbol> = self
                .space_axis_summary(space_def)
                .map(|(_, axes)| axes.into_iter().map(|(name, _)| name).collect())
                .unwrap_or_default();
            let arity_matches = axis_names.len() == coord_count;

            for w in &owned {
                let axis_spelling = self.interner.map_or("", |i| i.resolve(w.label)).to_owned();
                match self.lookup_named_projection(dispatch_ty, w.label) {
                    super::projection_lookup::ProjectionLookup::Absent => {
                        self.error_id_with_args(
                            SemanticErrorKind::TypeMismatch,
                            radix_diagnostics::DiagnosticId::SpacePointUnknownAxis,
                            source_span,
                            &[("spatium", space_name.clone()), ("axis", axis_spelling)],
                        );
                        if let Some(stmt_id) = w.stmt_id {
                            strip_stmts.push(stmt_id);
                        }
                        strip_locals.push(w.label_local);
                    }
                    super::projection_lookup::ProjectionLookup::Ambiguous(_) => {
                        self.error_id_with_args(
                            SemanticErrorKind::TypeMismatch,
                            radix_diagnostics::DiagnosticId::LabeledApudAxisAmbiguous,
                            source_span,
                            &[("spatium", space_name.clone()), ("axis", axis_spelling)],
                        );
                        if let Some(stmt_id) = w.stmt_id {
                            strip_stmts.push(stmt_id);
                        }
                        strip_locals.push(w.label_local);
                    }
                    super::projection_lookup::ProjectionLookup::Resolved(proj) => {
                        let Some(mapping) = proj.domain_mapping else {
                            self.error_id(
                                SemanticErrorKind::TypeMismatch,
                                radix_diagnostics::DiagnosticId::LabeledApudRequiresSpace,
                                source_span,
                            );
                            if let Some(stmt_id) = w.stmt_id {
                                strip_stmts.push(stmt_id);
                            }
                            strip_locals.push(w.label_local);
                            continue;
                        };
                        if arity_matches && mapping.axis_order != w.slot {
                            let expected = axis_names
                                .get(w.slot as usize)
                                .and_then(|sym| self.interner.map(|i| i.resolve(*sym)))
                                .unwrap_or("?")
                                .to_owned();
                            self.error_id_with_args(
                                SemanticErrorKind::TypeMismatch,
                                radix_diagnostics::DiagnosticId::LabeledApudAxisOrderMismatch,
                                source_span,
                                &[
                                    ("expected", expected),
                                    ("actual", axis_spelling),
                                    ("index", w.slot.to_string()),
                                ],
                            );
                        }
                    }
                }
            }
        }

        if !strip_stmts.is_empty() {
            let before = block.statements.len();
            block
                .statements
                .retain(|stmt| !strip_stmts.contains(&stmt.id));
            let removed = before - block.statements.len();
            *guard_prelude_len = guard_prelude_len.saturating_sub(removed);
            self.presentation.labeled_coordinates.retain(|w| {
                !(w.expr == expr_id && w.stmt_id.is_some_and(|id| strip_stmts.contains(&id)))
            });
            if bind_stripped_in_scope {
                for def_id in strip_locals {
                    self.insert_binding_with_scalar(def_id, self.error_type, false, false);
                }
            }
        }
    }

    /// Resolve a bare or module-qualified space source or relation operand without treating it as a value.
    pub(in crate::typecheck) fn space_iteration_source_type(
        &mut self,
        iter: &HirExpression,
    ) -> Option<TypeId> {
        self.space_source_type(iter, false, false)
    }

    /// Permit mapping receivers for method dispatch; unsupported methods are refused there.
    pub(in crate::typecheck) fn space_method_source_type(
        &mut self,
        iter: &HirExpression,
    ) -> Option<TypeId> {
        self.space_source_type(iter, true, false)
    }

    /// Permit mapping and binary relation receivers for indexing and intrinsic calls.
    pub(in crate::typecheck) fn space_value_source_type(
        &mut self,
        iter: &HirExpression,
    ) -> Option<TypeId> {
        self.space_source_type(iter, true, true)
    }

    fn space_source_type(
        &mut self,
        iter: &HirExpression,
        allow_mapping: bool,
        allow_relation: bool,
    ) -> Option<TypeId> {
        let def_id = match &iter.kind {
            HirExpressionKind::Path(def_id) => *def_id,
            HirExpressionKind::Field(base, member) => {
                let HirExpressionKind::Path(namespace_def) = &base.kind else {
                    return None;
                };
                let namespace = self.resolver.get_symbol(*namespace_def)?;
                if namespace.kind != crate::SymbolKind::Module {
                    return None;
                }
                self.resolver.namespace_file_type(namespace.name, *member)?;
                self.resolver
                    .namespace_file_type_def(namespace.name, *member)?
            }
            _ => return None,
        };
        // A generic `space S` witness parameter denotes a space receiver in its
        // own function/space body without registering as a nominal space decl.
        if self.is_space_param_def(def_id) {
            return Some(self.types.intern(Type::Space(def_id)));
        }
        // A bare selective-import (or test-section) binding denotes its nominal space
        // through the selective-import index; the qualified arm above already resolved
        // its nominal definition, for which this is the identity.
        let space_def = self.resolver.bare_space_def_id(def_id)?;
        if self.is_family_space(space_def) {
            self.error_id(
                SemanticErrorKind::TypeMismatch,
                radix_diagnostics::DiagnosticId::SpaceFamilyPartial,
                iter.span,
            );
            return Some(self.error_type);
        }
        if !allow_relation && self.types.space_relation(space_def).is_some() {
            self.error_id(
                SemanticErrorKind::TypeMismatch,
                radix_diagnostics::DiagnosticId::SpaceRelationNotImplemented,
                iter.span,
            );
            return Some(self.error_type);
        }
        if !allow_mapping && self.types.space_mapping(space_def).is_some() {
            self.error_id(
                SemanticErrorKind::TypeMismatch,
                radix_diagnostics::DiagnosticId::SpaceMappingNotImplemented,
                iter.span,
            );
            return Some(self.error_type);
        }
        Some(self.types.intern(Type::Space(space_def)))
    }

    /// Resolve a bare enum iteration source before ordinary value checking.
    fn enum_iteration_source_type(&mut self, iter: &HirExpression) -> Option<TypeId> {
        let HirExpressionKind::Path(def_id) = &iter.kind else {
            return None;
        };
        let symbol = self.resolver.get_symbol(*def_id)?;
        (symbol.kind == crate::SymbolKind::Enum).then(|| self.types.intern(Type::Enum(*def_id)))
    }

    fn bounded_ascii_text_conversion_required(&self, ty: TypeId, expected: TypeId) -> bool {
        let actual = self.peel_nominal_aliases(self.resolve_inferred_type(ty));
        let expected = self.peel_nominal_aliases(self.resolve_inferred_type(expected));
        matches!(self.types.get(expected), Type::Primitive(Primitive::String))
            && matches!(self.types.get(actual), Type::BoundedAscii { capacity }
                if matches!(self.types.get_index(*capacity), crate::IndexExpr::Literal(width) if *width > 1))
    }

    /// Unify a synthesized expression type with the expected type, keeping
    /// access-marker facts intact: when either side carries a marker, the
    /// carrier assign checks payload compatibility and the synthesized type
    /// is returned unchanged (a `ref` path keeps its marker fact); otherwise
    /// the ordinary assignment unification applies and reports a named type
    /// mismatch on failure. Both types must be valid in the checker's arena;
    /// unification can bind holes and append diagnostics.
    /// A marked mismatch can still return `ty`, so the result is not a success
    /// flag. This does not insert a store/conversion or annotate a HIR node.
    pub(super) fn unify_expected(
        &mut self,
        ty: TypeId,
        expected: TypeId,
        span: radix_lexer::Span,
    ) -> TypeId {
        let src_marked = self
            .types
            .peel_access_marker(self.resolve_inferred_type(ty))
            .0
            .is_some();
        let dest_marked = self
            .types
            .peel_access_marker(self.resolve_inferred_type(expected))
            .0
            .is_some();
        let mismatch_issue = if self.bounded_ascii_text_conversion_required(ty, expected) {
            radix_diagnostics::DiagnosticId::BoundedAsciiRequiresExplicitTextConversion
        } else {
            radix_diagnostics::DiagnosticId::ExpressionTypeMismatch
        };
        if src_marked || dest_marked {
            // Keep the synthesized type so a `ref` Path retains its fact;
            // payload compatibility is checked separately.
            self.unify_carrier_assign(ty, expected, span, mismatch_issue);
            ty
        } else {
            self.unify_assign_issue(ty, expected, span, mismatch_issue)
        }
    }

    /// Select one matching member inside an optional/union slot.
    ///
    /// `None` means the outer type is not optional/union, or that zero or
    /// several immediate members yield a match. Members are resolved, peeled
    /// of access markers, and recursively probed for a unique inner match.
    /// Equal matching members are not deduplicated; a nested group with no
    /// unique match is tested as a whole. This is not a general flattening
    /// operation or inference-solving pass, and does not peel an outer alias.
    pub(super) fn single_slot_member(
        &self,
        slot: TypeId,
        admits: fn(&Type) -> bool,
    ) -> Option<TypeId> {
        let members: Vec<TypeId> = match self.types.get(slot) {
            Type::Option(inner) => vec![*inner],
            Type::Union(members) => members.clone(),
            _ => return None,
        };
        let mut found = members.into_iter().filter_map(|member| {
            let member = self
                .types
                .peel_access_marker(self.resolve_inferred_type(member))
                .1;
            let member = self.single_slot_member(member, admits).unwrap_or(member);
            admits(self.types.get(member)).then_some(member)
        });
        let only = found.next()?;
        found.next().is_none().then_some(only)
    }

    /// The single collection member an optional or union slot exposes for an
    /// empty literal (`vacua`): `list<T> ∪ none` hands over `list<T>`.
    /// `check_vacua` and the dense-`empty` rewrite both use it to find the
    /// collection shape hidden behind the option. Callers normalize the outer
    /// slot first. `None` covers non-union slots, no collection member, and
    /// ambiguous collection members; it does not itself report a diagnostic.
    pub(super) fn vacua_collection_member(&self, slot: TypeId) -> Option<TypeId> {
        self.single_slot_member(slot, |ty| {
            matches!(
                ty,
                Type::Array(_)
                    | Type::BoundedArray { .. }
                    | Type::RangedArray { .. }
                    | Type::Queue(_)
                    | Type::BoundedQueue { .. }
                    | Type::Stack(_)
                    | Type::BoundedStack { .. }
                    | Type::Heap { .. }
                    | Type::Map(_, _)
                    | Type::Ledger(_, _)
                    | Type::Set(_)
                    | Type::Tensor(..)
                    | Type::Sparse(..)
                    | Type::Vector(..)
                    | Type::Matrix(..)
            )
        })
    }

    /// Type the ordinary empty-collection form after dense-zero probing.
    ///
    /// Requires a concrete expected collection type in this checker's arena;
    /// absence/unresolved inference emits `vacua_requires_declared_type`, while
    /// a non-collection emits `vacua_requires_collection_type`. Both return
    /// `error_type`. Optional/union context can expose one collection member.
    ///
    /// Ordinary collections return their resolved type. Ranged arrays check
    /// length zero through the ranged-literal rule. Tensors and sparse values
    /// constrain an unresolved whole-shape hole to rank zero, otherwise retain
    /// the shape. Vector/matrix zeros must already have been rewritten; this
    /// fallback does not admit them. It does not annotate the node itself.
    pub(super) fn check_vacua(
        &mut self,
        expected: Option<TypeId>,
        span: radix_lexer::Span,
    ) -> TypeId {
        let Some(expected) = expected else {
            self.missing_type_annotation(
                radix_diagnostics::DiagnosticId::VacuaRequiresDeclaredType,
                span,
            );
            return self.error_type;
        };

        let resolved = self
            .types
            .peel_access_marker(self.resolve_inferred_type(expected))
            .1;
        if self.is_infer(resolved) {
            self.missing_type_annotation(
                radix_diagnostics::DiagnosticId::VacuaRequiresDeclaredType,
                span,
            );
            return self.error_type;
        }
        // An optional / union slot (`list<T> ∪ none`) hands the literal its
        // single collection member, as for a list literal.
        let resolved = self.value_carrier_type(resolved);
        let resolved = self.vacua_collection_member(resolved).unwrap_or(resolved);
        if let Type::Heap { element, .. } = *self.types.get(resolved) {
            let element = self.resolve_inferred_type(element);
            if !crate::heap_type::orderable(self.types, element) {
                self.invalid_operand_types_with_args(
                    radix_diagnostics::DiagnosticId::HeapElementUnordered,
                    span,
                    &[("type", self.format_type_for_diagnostic(element))],
                );
                return self.error_type;
            }
        }

        // A length range never admits the empty list: its low end is at
        // least one (`list<T, size 0…N>` is the bounded list), so `empty` in such a
        // slot is a statically known length outside the range.
        if matches!(self.types.get(resolved), Type::RangedArray { .. }) {
            return self.check_ranged_literal_length(resolved, 0, span);
        }

        let shape = match self.types.get(resolved) {
            Type::Array(_)
            | Type::BoundedArray { .. }
            | Type::Queue(_)
            | Type::BoundedQueue { .. }
            | Type::Stack(_)
            | Type::BoundedStack { .. }
            | Type::Heap { .. }
            | Type::Map(_, _)
            | Type::Ledger(_, _)
            | Type::Set(_) => {
                return resolved;
            }
            Type::Tensor(_, shape) | Type::Sparse(_, shape) => *shape,
            _ => {
                self.invalid_operand_types(
                    radix_diagnostics::DiagnosticId::VacuaRequiresCollectionType,
                    span,
                );
                return self.error_type;
            }
        };
        if self.is_unresolved_index_hole(shape) {
            let rank0 = self.types.rank0_shape();
            self.constrain_index_equal(shape, rank0, span);
        }
        resolved
    }

    /// Check an expression with no expected type, retaining all pass effects.
    ///
    /// Uses the same arena, lexical-context, and allocator preconditions as
    /// `check_expr_with_expected`. Prefer that entry when an enclosing argument,
    /// branch, closure, or aggregate supplies a meaningful expected shape; use
    /// the store entry points when the value actually lands in a typed slot.
    /// This wrapper does not clear a pending store installed by its caller.
    ///
    /// Rewrites HIR and updates inference/fact tables just like the contextual
    /// entry. Missing required context or invalid forms append diagnostics and
    /// return a recovery type; a non-error result is not proof of acceptance.
    /// The common exit annotates `expr.ty`, but early refusal paths may not.
    ///
    /// # Panics
    ///
    /// Has the arena-handle and identity-capacity panic conditions described
    /// by `check_expr_with_expected`.
    pub fn check_expr(&mut self, expr: &mut HirExpression) -> TypeId {
        self.check_expr_with_expected(expr, None)
    }
}

impl TypeChecker<'_> {
    /// Fold `reduce via max … per … coalesce each v` into the grouped reduction with `v` as its
    /// empty-bucket fill (ruling 2026-11-16).
    ///
    /// A grouped extremum's result is a tensor of per-bucket optional values; `coalesce each v`
    /// fills the empty buckets. Folding keeps one grouped pass with a per-bucket seen flag on every
    /// route, so no optional value is built only to be filled. The node keeps its id, which the
    /// presentation records as `coalesce each` for re-emission. Any other node is left alone.
    fn desugar_grouped_coalesce_each(&mut self, expr: &mut HirExpression) {
        if !self.coalesce_each_ids.contains(&expr.id) {
            return;
        }
        let HirExpressionKind::Binary(HirBinOp::Coalesce, lhs, _) = &expr.kind else {
            return;
        };
        if !matches!(
            &lhs.kind,
            HirExpressionKind::Reduction {
                op: radix_hir::HirReductionOp::Max
                    | radix_hir::HirReductionOp::Min
                    | radix_hir::HirReductionOp::ArgMax
                    | radix_hir::HirReductionOp::ArgMin
                    | radix_hir::HirReductionOp::Param(_),
                group: Some(_),
                identity: None,
                ..
            }
        ) {
            return;
        }
        expr.kind = match std::mem::replace(&mut expr.kind, HirExpressionKind::Empty) {
            HirExpressionKind::Binary(_, lhs, rhs) => {
                let mut reduction = *lhs;
                if let HirExpressionKind::Reduction { identity, .. } = &mut reduction.kind {
                    *identity = Some(rhs);
                }
                reduction.kind
            }
            other => other,
        };
    }
}

/// Outcome of the desugar/preflight stage that runs before kind dispatch.
enum ExprPreflight {
    /// The stage settled the node: a rewrite was typed, or a named refusal
    /// ran. The entry restores the saved conversion route and returns this.
    Settled(TypeId),
    /// The node is ready for kind dispatch with its constructor context,
    /// its in-place-twin flag, and whether its `empty` refusal was named.
    Checked {
        expected: Option<TypeId>,
        in_place_twin: bool,
        empty_refused: bool,
    },
}

/// State the entry hands the common exit funnel after kind dispatch.
struct ExprExit<'e> {
    /// The dispatched node, annotated with its resolved type by the funnel.
    expr: &'e mut HirExpression,
    /// The synthesized type from dispatch, before the store/expected rules.
    ty: TypeId,
    /// Constructor context selected before dispatch.
    expected: Option<TypeId>,
    /// Store site this node lands in, consumed from `pending_store`.
    store: Option<StoreSite>,
    /// The node was rewritten from an imperative numeric twin.
    in_place_twin: bool,
    /// Conversion route the entry took off before preflight; the funnel
    /// restores it after the store/expected rules run.
    saved_conversion: Option<DefId>,
}
