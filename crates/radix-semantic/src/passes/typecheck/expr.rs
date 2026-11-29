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

use super::store::StoreSite;
#[allow(clippy::wildcard_imports)]
// parent module provides shared imports for typechecking
use super::*;
use radix_hir::HirStoreKind;

/// Throwing where no enclosing error channel (a declared `⇥` or a trap)
/// exists.
const ISSUE_IACE_REQUIRES_ALTERNATE_EXIT: &str = "iace_requires_alternate_exit";
/// A thrown value does not unify with the enclosing error channel's type.
const ISSUE_IACE_VALUE_TYPE_MISMATCH: &str = "iace_value_type_mismatch";
/// An `adfirma` condition is not a boolean.
const ISSUE_ASSERT_CONDITION_TYPE_MISMATCH: &str = "assert_condition_type_mismatch";
/// The opener expression of an `ad` stream route does not unify with the
/// `valor` the route accepts (used by the route checker in `sermo_route`).
pub(super) const ISSUE_STREAM_AD_OPENER_TYPE_MISMATCH: &str = "stream_ad_opener_type_mismatch";
/// A synthesized expression type does not unify with its expected slot; the
/// issue of last resort in `unify_expected`.
const ISSUE_EXPRESSION_TYPE_MISMATCH: &str = "expression_type_mismatch";
/// An integer quotient stored into a float slot; the diagnostic's help points
/// at `÷`, which divides integers into a float.
const ISSUE_INTEGER_QUOTIENT_TO_FLOAT: &str = "integer_quotient_to_float_requires_true_division";
/// An `itera ab` source is not a range.
const ISSUE_ITERA_AB_SOURCE_REQUIRES_RANGE: &str = "itera_ab_source_requires_range";
/// Iterating a cursor requires `ex` iteration (used by the iterable dispatch
/// in `itera_element`).
pub(super) const ISSUE_CURSOR_ITERATION_REQUIRES_EX: &str = "cursor_iteration_requires_ex";
/// `apud` coordinates require `ex` (or zero-origin unstepped `ab`) iteration.
const ISSUE_ITERA_APUD_REQUIRES_EX: &str = "itera_apud_requires_ex";
/// Coordinate count versus iterable rank; shared with the `reducta via`
/// admission in `reduction`.
pub(super) const ISSUE_ITERA_APUD_ARITY_MISMATCH: &str = "itera_apud_arity_mismatch";
/// Comma-head `apud` coordinate count versus total axes across all clauses.
const ISSUE_HEAD_COORD_ARITY_MISMATCH: &str = "itera_apud_head_arity_mismatch";
/// Non-`thread` range clause with `apud` requires literal zero origin and no step.
const ISSUE_RANGE_COORD_REQUIRES_ZERO_ORIGIN: &str = "itera_apud_range_requires_zero_origin";
/// `apud` coordinates over an iterable that carries no shape.
pub(super) const ISSUE_ITERA_APUD_REQUIRES_SHAPED_ITERABLE: &str =
    "itera_apud_requires_shaped_iterable";
/// `itera ex … apud` over a source with no index surface (copia,
/// cursors and generators, text, sparsa).
const ISSUE_ITERA_APUD_REQUIRES_INDEXED_ITERABLE: &str = "itera_apud_requires_indexed_iterable";
/// Different numbers of lockstep sources and value binders; checked in `lockstep`.
pub(super) const ISSUE_ITERA_LOCKSTEP_SOURCE_BINDER_ARITY_MISMATCH: &str =
    "itera_lockstep_source_binder_arity_mismatch";
/// More than one shared `apud` coordinate in a lockstep walk.
pub(super) const ISSUE_ITERA_LOCKSTEP_AT_COORDINATE_CARDINALITY: &str =
    "itera_lockstep_at_coordinate_cardinality";
/// Every lockstep source must be a `lista`.
pub(super) const ISSUE_ITERA_LOCKSTEP_SOURCE_REQUIRES_LIST: &str =
    "itera_lockstep_source_requires_lista";
/// All lockstep sources must have the same length.
pub(super) const ISSUE_ITERA_LOCKSTEP_LENGTH_MISMATCH: &str = "itera_lockstep_length_mismatch";
/// Awaiting (`reddet`, `tacebit`) a value that is not a promissum.
const ISSUE_CEDE_REQUIRES_PROMISSUM: &str = "cede_requires_promissum";
/// `cede` outside a generator function.
const ISSUE_CEDE_REQUIRES_GENERATOR: &str = "cede_requires_generator";
/// `reddet` outside an async function.
const ISSUE_REDDET_REQUIRES_ASYNC_FUNCTION: &str = "reddet_requires_async_function";
/// `tacebit` outside an async context.
const ISSUE_TACEBIT_REQUIRES_ASYNC_CONTEXT: &str = "tacebit_requires_async_context";
/// A lowered recovery form that cannot be typed normally. `Error` nodes use
/// `errored_exprs` to avoid duplicate reports; legacy `Cede` reports directly.
const ISSUE_INVALID_LOWERED_EXPRESSION: &str = "invalid_lowered_expression";
/// The gradient HIR form has no implemented operand/selector/result typing
/// here; every occurrence receives this explicit unsupported-form diagnostic.
const ISSUE_GRADIENT_EXPRESSION_UNSUPPORTED: &str = "gradient_expression_unsupported";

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
pub(super) fn tensor_shape_rank(types: &TypeTable, shape: crate::IndexId) -> Option<u64> {
    match types.get_index(shape) {
        IndexExpr::Literal(_)
        | IndexExpr::Param(_)
        | IndexExpr::Runtime(_)
        | IndexExpr::LengthRange { .. }
        | IndexExpr::Affine { .. }
        | IndexExpr::Divide { .. } => Some(1),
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
    let rank = match types.get(dispatch_ty) {
        Type::Tensor(_, shape) => tensor_shape_rank(types, *shape),
        Type::Matrix(_, _) => Some(2),
        _ => None,
    };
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

/// Active splitting state for one comma-separated `itera` head's flat `apud` list.
///
/// Lowering attaches all head coordinates to clause 0 and records the clause count
/// and any shadowed outer bindings on `comma_head_coords`. As typecheck walks the
/// nested clauses outermost to innermost, each clause rewrites/rejects references
/// to still-unclaimed coordinates in its source, resolves its source type, claims
/// its exact axis count, and the final clause verifies that the whole head's axes
/// match the supplied list.
/// One comma-head clause's claimed coordinates plus the unclaimed recovery list.
type CommaHeadClaim = (Vec<(DefId, Symbol)>, Vec<(DefId, Symbol)>);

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
                self.errors.push(
                    SemanticError::structured(SemanticErrorKind::VariableUndefined, expr.span)
                        .with_arg("issue", "unknown_identifier"),
                );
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
        Type::Array(_) => SourceCoordRank::Rank(1),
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
fn collect_comma_head_clause_ids(expr: &HirExpression, depth: usize) -> Vec<HirId> {
    let mut ids = Vec::with_capacity(depth);
    let mut current = expr;
    for step in 0..depth {
        ids.push(current.id);
        if step + 1 == depth {
            break;
        }
        let body = match &current.kind {
            HirExpressionKind::Itera { body, .. }
            | HirExpressionKind::IteraLockstep { body, .. }
            | HirExpressionKind::IteraRange { body, .. } => body,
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
        Type::Array(_) => vec![number],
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
        let HirExpressionKind::Intervallum { start, end, .. } = &iter.kind else {
            return bound;
        };
        let (Some(a), Some(b)) = (
            super::integer_range::const_int_value(start),
            super::integer_range::const_int_value(end),
        ) else {
            return bound;
        };
        if !self.current_air_function || bound != self.number_type() {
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
    fn kernel_apud_coordinates(&mut self, dispatch_ty: TypeId, coordinate_types: &mut [TypeId]) {
        if self.erase_coordinate_ranges {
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
        let shape = match self.types.get(peeled) {
            Type::Tensor(_, shape) | Type::Matrix(_, shape) => *shape,
            _ => return,
        };
        let dims: Vec<IndexId> = match self.types.get_index(shape) {
            IndexExpr::Tuple(parts) => parts.clone(),
            IndexExpr::Infer(_) | IndexExpr::Unspecified => return,
            _ => vec![shape],
        };
        if dims.len() != coordinate_types.len() {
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

    /// Align an integer literal's payload with a directly selected float type.
    ///
    /// `literal_type` must already have admitted the value in that float's
    /// range. Small integers and parseable big integers become `Float` values;
    /// other literals and non-float types are unchanged. No type or diagnostic
    /// is written here. This keeps ordinary lowering from receiving an integer
    /// payload annotated with a floating carrier.
    fn retype_integer_constant_as_float(&self, lit: &mut HirLiteral, ty: TypeId) {
        if !matches!(
            self.types.get(ty),
            Type::Primitive(Primitive::Fractus)
                | Type::SizedNumeric(Primitive::Fractus, _)
                | Type::PolicyFloat(_, _)
        ) {
            return;
        }
        match lit {
            HirLiteral::Int(value) => {
                *lit = HirLiteral::Float(radix_types::Magnus::from_u64(*value).to_f64());
            }
            // A big literal in a float slot rounds to nearest;
            // `literal_type` already proved it inside the float's range.
            HirLiteral::BigInt(digits) => {
                if let Some(value) = radix_types::big_literal::parse_big_literal(digits) {
                    *lit = HirLiteral::Float(value.to_f64());
                }
            }
            _ => {}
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
        let HirExpressionKind::Verte {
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
                        HirLiteral::JsonValor(radix_syntax::JsonValue::Object(_))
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
    fn check_default_record_literal(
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
            let checked = self.check_expr(value);
            let value_ty = self.resolve_inferred_type(checked);
            if self.is_infer(value_ty) {
                self.invalid_conversion(
                    super::convert::ISSUE_INFERRED_CONSTRUCTOR_NO_EXPECTED_TYPE,
                    span,
                );
                return Some(self.error_type);
            }
            if seen.contains(&name) {
                self.invalid_conversion(
                    super::convert::ISSUE_INFERRED_CONSTRUCTOR_NO_EXPECTED_TYPE,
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
                    super::convert::ISSUE_INFERRED_CONSTRUCTOR_AMBIGUOUS_UNION,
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
        let nihil = self.types.primitive(Primitive::Nihil);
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
            HirExpressionKind::Literal(HirLiteral::JsonValor(radix_syntax::JsonValue::Object(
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
            super::convert::ISSUE_INFERRED_CONSTRUCTOR_NO_EXPECTED_TYPE,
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
        let HirExpressionKind::Verte {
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
                HirExpressionKind::Literal(HirLiteral::JsonValor(radix_syntax::JsonValue::Object(
                    _
                )))
            );
        let field_form = entries.is_some();
        if !entry_form && !field_form {
            return None;
        }
        // The authored hole: re-emission prints `_ { … }` for this node id.
        self.inferred_constructor_ids.push(expr.id);
        let no_fields = entries.as_ref().is_some_and(Vec::is_empty);
        let span = expr.span;
        let concrete = expected
            .map(|ty| self.resolve_inferred_type(ty))
            .filter(|ty| !self.is_infer(*ty));
        let Some(concrete) = concrete else {
            if entry_form {
                self.invalid_conversion(
                    super::convert::ISSUE_INFERRED_CONSTRUCTOR_NO_EXPECTED_TYPE,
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
                    super::convert::ISSUE_INFERRED_CONSTRUCTOR_ENTRIES_NEED_MAP,
                    span,
                );
                // The named error stands alone: the node takes the slot's type.
                return Some(concrete);
            }
            let placeholder = HirExpressionKind::Tuple(Vec::new(), None);
            if let HirExpressionKind::Verte { source, .. } =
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
            expr.kind = HirExpressionKind::Vacua;
            expr.ty = None;
            return match self.desugar_empty_dense(expr, Some(concrete)) {
                super::empty_dense::EmptyDense::Refused => Some(concrete),
                _ => None,
            };
        }
        if is_map {
            if !no_fields {
                self.invalid_conversion(
                    super::convert::ISSUE_INFERRED_CONSTRUCTOR_FIELDS_FOR_MAP,
                    span,
                );
                // The named error stands alone: the node takes the slot's type.
                return Some(concrete);
            }
            expr.kind = HirExpressionKind::Literal(HirLiteral::JsonValor(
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
            HirExpressionKind::Verte {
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
                super::convert::ISSUE_INFERRED_CONSTRUCTOR_NO_EXPECTED_TYPE,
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
                HirExpressionKind::Verte { source, .. } => match &source.kind {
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
            self.inferred_constructor_ids.push(expr.id);
        }
        if hole {
            let placeholder = HirExpressionKind::Tuple(Vec::new(), None);
            if let HirExpressionKind::Verte { source, .. } =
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
            expr.kind = HirExpressionKind::Conversio {
                source: Box::new(source),
                target: HirConversioTarget::Type(set_ty),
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
            HirExpressionKind::Verte {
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
                super::convert::ISSUE_INFERRED_CONSTRUCTOR_NO_EXPECTED_TYPE,
                expr.span,
            );
            return Some(self.error_type);
        }
        let placeholder = HirExpressionKind::Tuple(Vec::new(), None);
        if let HirExpressionKind::Verte { source, .. } =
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
        // Numeric-twin and axis-related probes may have checked this receiver.
        // Checking is not idempotent: an intrinsic call can canonicalize its
        // method symbol, which a second check can reject as a locale mismatch.
        // Adopt the probed type without rerunning its effects or expectations.
        if let Some((probed, ty)) = self.twin_probed_receiver
            && probed == expr.id
        {
            self.twin_probed_receiver = None;
            return ty;
        }
        let saved_pending_conversion = self.pending_conversion.take();
        let store = self.pending_store.take();
        // A store site applies to exactly this node — the store entry point
        // stashes it just before calling in — so consume it here; the
        // word-ring marking below reads it. The normal exit and preflight
        // refusals restore the saved conversion route after isolating nested
        // checks. Direct returns inside the kind match bypass that restoration.

        // `grouped max/min coalesce each v` is the reduction with `v` as its empty-bucket fill.
        self.desugar_grouped_coalesce_each(expr);
        // `t.sum(axis n)` / `t.mean(axis n)` expand to the grouped reduction
        // before the call is checked.
        if let super::reduction::AxisReduction::Refused = self.desugar_axis_reduction(expr) {
            self.pending_conversion = saved_pending_conversion;
            return self.error_type;
        }
        // `t.expande([...], axis n)` marks the new dimension of a
        // broadcast-back; invalid target rank and axis are named errors.
        if let super::expanded_axis::ExpandedAxis::Refused = self.desugar_expanded_axis(expr) {
            self.pending_conversion = saved_pending_conversion;
            return self.error_type;
        }
        // `t.softmax(axis n)` may name the last axis explicitly; the marker is
        // cleared before the call is checked.
        if let super::reduction::SoftmaxAxis::Refused = self.desugar_softmax_axis(expr) {
            self.pending_conversion = saved_pending_conversion;
            return self.error_type;
        }
        // A numeric method twin means its operator; rewrite it first.
        let in_place_twin = self.desugar_numeric_twin(expr);
        // `empty` at a dense tensor, vector, or matrix slot is the typed zero
        // of that slot; rewrite it before it is checked.
        let empty_refused = matches!(expr.kind, HirExpressionKind::Vacua)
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
            Err(slot) => {
                self.pending_conversion = saved_pending_conversion;
                return slot;
            }
        };
        if let Some(settled) = self.reject_empty_literal_without_cell(expr, expected) {
            self.pending_conversion = saved_pending_conversion;
            return settled;
        }
        if let Some(settled) = self.desugar_inferred_constructor_shape(expr, expected) {
            self.pending_conversion = saved_pending_conversion;
            return settled;
        }
        if let Some(settled) = self.desugar_bracket_literal_shape(expr, expected) {
            self.pending_conversion = saved_pending_conversion;
            return settled;
        }
        if let Some(settled) = self.desugar_regex_hole(expr, expected) {
            self.pending_conversion = saved_pending_conversion;
            return settled;
        }
        if matches!(
            expr.kind,
            HirExpressionKind::TypeCheck {
                finite_abs: Some(_),
                ..
            }
        ) {
            let settled = self.check_finite_test(expr, expected);
            self.pending_conversion = saved_pending_conversion;
            return settled;
        }
        let mut rewrite_copy_into_to_sink = false;
        // A concrete field walk is unrolled at typecheck; the checked pieces
        // replace the authored `Itera` node after dispatch releases the borrow.
        let mut field_walk: Option<super::itera_campi::FieldWalk> = None;
        let pushed_comma_head = self.enter_comma_head_coords(expr);
        let ty = match &mut expr.kind {
            HirExpressionKind::Path(def_id) => self.check_path(*def_id, expr.span),
            // A math atom is an exact real: a decimal slot rounds its digits
            // half-even at the store (`decimal_text_to_carrier`), where a
            // written literal with excess digits is a precision error.
            HirExpressionKind::Literal(HirLiteral::FloatText { .. })
                if self.glyph_ids.contains(&expr.id)
                    && let Some(decimal_ty) = self.expected_decimal_slot_type(expected) =>
            {
                decimal_ty
            }
            HirExpressionKind::Literal(lit) => {
                let ty = self.literal_type(lit, expr.span, expected);
                self.retype_integer_constant_as_float(lit, ty);
                ty
            }
            // The refusal is already named; typing the node as its slot keeps
            // the follow-on store checks from piling mismatches on top of it.
            HirExpressionKind::Vacua if empty_refused => expected.unwrap_or(self.error_type),
            HirExpressionKind::Vacua => self.check_vacua(expected, expr.span),
            HirExpressionKind::Binary(op, lhs, rhs)
                if matches!(
                    *op,
                    HirBinOp::Between
                        | HirBinOp::NotBetween
                        | HirBinOp::InRange
                        | HirBinOp::NotInRange
                ) =>
            {
                // The right operand's type picks range or collection, including
                // when a previously resolved range-membership node is rechecked.
                self.check_membership(op, lhs, rhs)
            }
            HirExpressionKind::Binary(op, lhs, rhs) => {
                let ty = if *op == HirBinOp::Coalesce && self.coalesce_each_ids.contains(&expr.id) {
                    self.check_coalesce_each(lhs, rhs)
                } else {
                    self.check_binary(*op, lhs, rhs, expected)
                };
                self.tensor_edge_policies.word_routes.remove(&expr.id);
                if let Some(route) =
                    radix_hir::word_route_for_binary(*op, lhs.ty, rhs.ty, self.types)
                {
                    self.tensor_edge_policies.word_routes.insert(expr.id, route);
                }
                ty
            }
            HirExpressionKind::Unary(op, operand) => self.check_unary(*op, operand, expected),
            HirExpressionKind::Call(callee, type_args, args, conversion) => {
                // Nested calls each own their argument contracts; the id is
                // the diagnostic anchor while the arguments are checked.
                let previous_shape_call = self.current_shape_call.replace(expr.id);
                let ty = self.check_call(callee, type_args, args, expected);
                self.current_shape_call = previous_shape_call;
                // A conversion-function route resolved while checking the
                // callee or arguments is attached to the node here.
                *conversion = self.pending_conversion.take();
                // A call may write any mutable source it can reach;
                // arguments were evaluated first.
                self.kill_mutable_source_ranges();
                ty
            }
            HirExpressionKind::Gradient { .. } => {
                // Fail closed: this dispatcher has no implemented operand,
                // selector, or result typing for gradients. Do not let the
                // represented HIR form reach a consumer as an accepted value.
                self.error_issue(
                    SemanticErrorKind::TypeMismatch,
                    ISSUE_GRADIENT_EXPRESSION_UNSUPPORTED,
                    expr.span,
                );
                self.error_type
            }
            HirExpressionKind::CopyInto { target, value } => {
                let decision = self.check_copy_into(target, value, expr.span);
                let ty = match decision {
                    super::call::CopyIntoDecision::Checked(ty) => ty,
                    super::call::CopyIntoDecision::Sink(resolved) => {
                        rewrite_copy_into_to_sink = true;
                        self.check_sink_pair(target, value, resolved, expr.span)
                    }
                };
                self.kill_mutable_source_ranges();
                ty
            }
            HirExpressionKind::SinkInto { sink, item } => {
                let ty = self.check_sink_into(sink, item, expr.span);
                self.kill_mutable_source_ranges();
                ty
            }
            HirExpressionKind::Format { value, spec } => {
                super::format::check_format_expr(self, value, *spec, expr.span)
            }
            HirExpressionKind::MethodCall(receiver, name, type_args, args, conversion) => {
                let previous_shape_call = self.current_shape_call.replace(expr.id);
                let ty = self.check_method_call(receiver, name, type_args, args, expected);
                self.current_shape_call = previous_shape_call;
                *conversion = self.pending_conversion.take();
                self.record_inferred_sermo_view_type_arg(receiver, *name, type_args, ty);
                // Mutating intrinsic, closure call or ordinary method: any of
                // them may write a reachable mutable source. The exemption is
                // a registry intrinsic that only reads (`longitudo`, `apud`,
                // `sectio`, ...): it cannot write any list.
                // `check_method_call` has canonicalized intrinsic names; do not translate
                // them as reader surfaces again when classifying the outer call's effect.
                if !self.is_read_only_intrinsic_call(receiver, *name, args.len()) {
                    self.kill_mutable_source_ranges();
                }
                ty
            }
            HirExpressionKind::Field(object, name) => self.check_field(object, *name),
            HirExpressionKind::Index(object, index) => {
                let ty = self.check_index(object, index);
                super::tensor_index::check_kernel_slice_access(self, object, index);
                // An index read whose components are all proven records its
                // proof, keyed by node id, for the shape-obligation discharge.
                self.record_index_proof(expr.id, object, index);
                ty
            }
            HirExpressionKind::OptionalChain(object, chain) => {
                self.check_optional_chain(object, chain, expr.span)
            }
            HirExpressionKind::NonNull(object, chain) => {
                self.check_non_null(object, chain, expr.span)
            }
            HirExpressionKind::Block(block) => self.check_block(block, expected),
            HirExpressionKind::Si {
                cond,
                then_block,
                then_catch,
                else_block,
            } => self.check_if(
                cond,
                then_block,
                then_catch.as_deref_mut(),
                else_block.as_mut(),
                expected,
            ),
            HirExpressionKind::Discerne {
                scrutinees, arms, ..
            } => self.check_match(scrutinees, arms, expected),
            HirExpressionKind::Loop(block) => {
                self.check_loop_block(block);
                self.vacuum_type()
            }
            HirExpressionKind::Dum(cond, block) => {
                self.check_condition(cond);
                self.check_dum_block(cond, block);
                self.vacuum_type()
            }
            HirExpressionKind::Itera {
                mode,
                coordinates: coordinate_bindings,
                binding,
                binding_name,
                binding_ty,
                iter,
                body: block,
                mutable,
                filum,
                ..
            } => self.check_itera_expr(
                expr.id,
                *mode,
                coordinate_bindings,
                (*binding, *binding_name),
                *mutable,
                filum.is_some(),
                binding_ty,
                iter,
                block,
                &mut field_walk,
            ),
            HirExpressionKind::IteraLockstep {
                sources,
                coordinates,
                bindings,
                body,
                mutable,
            } => {
                let in_comma_head = self.is_active_comma_head_clause(expr.id);
                if in_comma_head {
                    for source in sources.iter_mut() {
                        self.rewrite_unclaimed_comma_head_coords(source);
                    }
                }
                let unclaimed = if in_comma_head {
                    let (claimed, unclaimed) = self.claim_comma_head_coordinates(1, false);
                    *coordinates = claimed;
                    unclaimed
                } else {
                    Vec::new()
                };
                if in_comma_head && self.has_more_comma_head_clauses() {
                    let prefix_len = body.statements.len().saturating_sub(1);
                    for stmt in &mut body.statements[..prefix_len] {
                        self.rewrite_unclaimed_comma_head_coords_in_stmt(stmt);
                    }
                }
                if unclaimed.is_empty() {
                    super::lockstep::check_lockstep_expr(
                        self,
                        sources,
                        coordinates,
                        bindings,
                        *mutable,
                        body,
                        expr.span,
                    )
                } else {
                    let number = self.number_type();
                    self.push_scope();
                    for (def_id, _) in &unclaimed {
                        self.insert_binding(*def_id, number);
                    }
                    let ty = super::lockstep::check_lockstep_expr(
                        self,
                        sources,
                        coordinates,
                        bindings,
                        *mutable,
                        body,
                        expr.span,
                    );
                    self.pop_scope();
                    ty
                }
            }
            HirExpressionKind::IteraRange {
                ranges,
                bindings,
                body,
                mutable,
            } => {
                let in_comma_head = self.is_active_comma_head_clause(expr.id);
                if in_comma_head {
                    for range in ranges.iter_mut() {
                        self.rewrite_unclaimed_comma_head_coords(range);
                    }
                }
                let unclaimed = if in_comma_head {
                    self.claim_comma_head_coordinates(0, true).1
                } else {
                    Vec::new()
                };
                if unclaimed.is_empty() {
                    super::range::check_range_product_expr(
                        self, ranges, bindings, *mutable, body, expr.span,
                    )
                } else {
                    let number = self.number_type();
                    self.push_scope();
                    for (def_id, _) in &unclaimed {
                        self.insert_binding(*def_id, number);
                    }
                    let ty = super::range::check_range_product_expr(
                        self, ranges, bindings, *mutable, body, expr.span,
                    );
                    self.pop_scope();
                    ty
                }
            }
            HirExpressionKind::IteraCampi {
                source,
                authored_body,
                steps,
                ..
            } => {
                // No producer unrolls a field walk yet; check the children so
                // independent errors still surface, then recover as vacuum.
                self.check_expr(source);
                self.check_block(authored_body, None);
                for step in steps.iter_mut() {
                    self.check_block(&mut step.body, None);
                }
                self.vacuum_type()
            }
            HirExpressionKind::Reduction {
                op,
                source,
                lockstep,
                coordinates,
                walk_coordinates,
                group,
                filum: thread,
                binding,
                filter,
                body,
                identity,
                prelude,
                raw_binding,
                ..
            } => {
                // An axis expansion supplies its own bucket shape.
                let expected = self.axis_reduction_results.remove(&expr.id).or(expected);
                let expected_rank = self.axis_reduction_ranks.remove(&expr.id);
                super::reduction::check_reduction_expr(
                    self,
                    *op,
                    source,
                    lockstep,
                    coordinates,
                    walk_coordinates,
                    group.as_mut(),
                    *thread,
                    *binding,
                    filter.as_deref_mut(),
                    body.as_mut(),
                    identity.as_mut(),
                    prelude,
                    *raw_binding,
                    expected,
                    expected_rank,
                    expr.span,
                )
            }
            HirExpressionKind::CarriedReduction { .. } => {
                self.error_issue(
                    SemanticErrorKind::TypeMismatch,
                    "reducta_carry_check_pending",
                    expr.span,
                );
                self.error_type
            }
            HirExpressionKind::CarriedReduce {
                init,
                carry,
                state_ty,
                nest,
                ..
            } => super::reduction::check_carried_reduce_expr(
                self, init, *carry, state_ty, nest, expected, expr.span,
            ),
            HirExpressionKind::Scan {
                op,
                total,
                source,
                coordinates,
                group,
                group_domain,
                binding,
                body,
                ..
            } => super::scan::check_scan_expr(
                self,
                *op,
                *total,
                source,
                coordinates,
                group.as_mut(),
                group_domain,
                *binding,
                body,
                expr.span,
            ),
            HirExpressionKind::Intervallum {
                start,
                end,
                step,
                implied_start,
                kind,
            } => self.check_intervallum_expr(start, end, step, *implied_start, *kind, expr.span),
            HirExpressionKind::Assign(target, value) => self.check_assign(target, value),
            HirExpressionKind::Marked {
                marker,
                expr: inner,
            } => {
                // Value-side `copy` (`b ← copy c`): the value has the type of
                // its operand; a scalar carrier takes no access marker, the
                // same refusal the binding-side form gets at the type.
                let inner_span = inner.span;
                let ty = self.check_expr_with_expected(inner, expected);
                if matches!(marker, radix_hir::HirArgMarker::Copy) && ty != self.error_type {
                    let resolved = self.resolve_inferred_type(ty);
                    if self.types.is_scalar_for_access_marker(resolved) {
                        self.error_issue_with_args(
                            SemanticErrorKind::LoweringError,
                            crate::ISSUE_SCALAR_ACCESS_MARKER,
                            inner_span,
                            &[],
                        );
                    } else {
                        // A deep duplicate must never silently share a member
                        // with identity.
                        let (_, payload) = self.types.peel_access_marker(resolved);
                        self.refuse_copy_of_nonduplicable(payload, inner_span);
                    }
                }
                ty
            }
            HirExpressionKind::ConversioAssign {
                target,
                source,
                recovery,
                params,
            } => self.check_conversion_assign(
                target,
                source,
                recovery.as_deref_mut(),
                params,
                expr.span,
            ),
            HirExpressionKind::Array(elements) => self.check_array(elements, expr.span, expected),
            HirExpressionKind::Struct(def_id, fields) => self.check_struct_literal(*def_id, fields),
            HirExpressionKind::Verte {
                source,
                target,
                entries,
            } => {
                // `_ /pattern/`: the inferred regex hole takes its type from
                // the expected slot and is a named error without one. The
                // explicit `regex /pattern/` form stays a self-typed literal
                // and never reaches this hole shape.
                if entries.is_none()
                    && self.is_infer(self.resolve_inferred_type(*target))
                    && matches!(
                        &source.kind,
                        HirExpressionKind::Literal(HirLiteral::Regex(..))
                    )
                    && expected.is_none_or(|ty| self.is_infer(self.resolve_inferred_type(ty)))
                {
                    self.invalid_conversion(
                        super::convert::ISSUE_INFERRED_CONSTRUCTOR_NO_EXPECTED_TYPE,
                        expr.span,
                    );
                    return self.error_type;
                }
                let default_record =
                    if entries.is_some() && self.is_infer(self.resolve_inferred_type(*target)) {
                        match expected.map(|ty| self.resolve_inferred_type(ty)) {
                            Some(ty) if !self.is_infer(ty) => {
                                *target = ty;
                                None
                            }
                            _ => {
                                // Bare `{ field = value }` with no typed cell, or
                                // the explicit `record<*>` field-list hole, builds
                                // a record from its own entries. Keep the result in
                                // the ordinary expression flow below so its type
                                // is written onto the HIR node before MIR lowering.
                                let Some(record_ty) = entries.as_deref_mut().and_then(|fields| {
                                    self.check_default_record_literal(target, fields, expr.span)
                                }) else {
                                    self.invalid_conversion(
                                        super::convert::ISSUE_INFERRED_CONSTRUCTOR_NO_EXPECTED_TYPE,
                                        expr.span,
                                    );
                                    return self.error_type;
                                };
                                Some(record_ty)
                            }
                        }
                    } else {
                        None
                    };
                if let Some(record_ty) = default_record {
                    record_ty
                } else {
                    let checked =
                        self.check_verte(source, *target, entries.as_mut(), expected, expr.span);
                    // WHY: the authored target of `list<_>[1, 2]` keeps the
                    // unsolved hole id while the element checks bind it in the
                    // substitution table. Lowering reads this field, not the
                    // expression type finalization rewrites, so write the solved
                    // canonical shape back. The memoized cache may hold the
                    // pre-solve shape, so drop it first.
                    if self.verte_type_has_inference_hole(*target) {
                        self.canonical_cache.clear();
                        *target = self.canonicalize_type(*target);
                    }
                    checked
                }
            }
            // An implicit store node is the checker's own output; re-checking
            // it re-derives the slot type and never re-runs `↦` admission.
            HirExpressionKind::Conversio {
                source,
                target: HirConversioTarget::Type(slot),
                implicit: Some(_),
                ..
            } => {
                self.check_expr(source);
                *slot
            }
            HirExpressionKind::Conversio {
                route,
                source,
                target,
                params,
                recovery,
                ..
            } => self.check_conversion(
                source,
                target,
                params,
                recovery.as_deref_mut(),
                route,
                expr.span,
            ),
            HirExpressionKind::Tuple(items, type_args) => {
                self.check_tuple(items, type_args.as_ref(), expected)
            }
            HirExpressionKind::Scribe(_, items) => {
                for item in items {
                    self.check_expr(item);
                }
                self.vacuum_type()
            }
            HirExpressionKind::Scriptum(_template, args) => {
                for arg in args {
                    self.check_expr(arg);
                }
                self.text_type()
            }
            HirExpressionKind::ReadLine(_) => {
                let text = self.text_type();
                self.types.option(text)
            }
            HirExpressionKind::Adfirma(cond, message) => {
                let cond_ty = self.check_expr(cond);
                let bool_ty = self.bool_type();
                self.unify_assign_issue(
                    cond_ty,
                    bool_ty,
                    cond.span,
                    ISSUE_ASSERT_CONDITION_TYPE_MISMATCH,
                );
                if let Some(message) = message {
                    self.check_expr(message);
                }
                self.vacuum_type()
            }
            HirExpressionKind::Panic(value) => {
                self.check_expr(value);
                self.vacuum_type()
            }
            HirExpressionKind::Throw(value) => self.check_throw(value, expr.span),
            HirExpressionKind::Handled { body, catch } => {
                self.check_handled_block(body, catch, expected)
            }
            HirExpressionKind::Trap(body) => self.check_trap(body, expr.span),
            HirExpressionKind::CallDefault {
                body,
                default,
                err_ty,
            } => self.check_call_default(body, default, err_ty, expected, store, expr.span),
            HirExpressionKind::Clausura(params, ret, err, body) => {
                self.check_closure(expr.id, params, ret.as_mut(), err.as_mut(), body, expected)
            }
            HirExpressionKind::Cede(inner) => {
                self.check_expr(inner);
                self.error_issue(
                    SemanticErrorKind::LoweringError,
                    ISSUE_INVALID_LOWERED_EXPRESSION,
                    expr.span,
                );
                self.error_type
            }
            HirExpressionKind::ReturnAwait(inner) => {
                // `reddet future` — await a promissum<T> and produce T.
                if !self.current_await_return_context {
                    self.error_issue(
                        SemanticErrorKind::TypeMismatch,
                        ISSUE_REDDET_REQUIRES_ASYNC_FUNCTION,
                        expr.span,
                    );
                }
                let inner_ty = self.check_expr(inner);
                self.await_success_type(inner_ty, inner.span, ISSUE_CEDE_REQUIRES_PROMISSUM)
            }
            HirExpressionKind::Await(inner) => {
                // `tacebit future` — await to completion, discard success T.
                if !self.current_await_context {
                    self.error_issue(
                        SemanticErrorKind::TypeMismatch,
                        ISSUE_TACEBIT_REQUIRES_ASYNC_CONTEXT,
                        expr.span,
                    );
                }
                let inner_ty = self.check_expr(inner);
                self.await_success_type(inner_ty, inner.span, ISSUE_CEDE_REQUIRES_PROMISSUM);
                self.vacuum_type()
            }
            HirExpressionKind::Yield(inner) => {
                // `cede value` — yield one item. It is no longer an await form.
                if !self.current_generator_function {
                    self.error_issue(
                        SemanticErrorKind::TypeMismatch,
                        ISSUE_CEDE_REQUIRES_GENERATOR,
                        inner.span,
                    );
                    return self.error_type;
                }
                // The declared element type is a slot: yielding `cede e` is a
                // store into it.
                match self.current_return {
                    Some(element) => {
                        let site = StoreSite::new(HirStoreKind::Yield);
                        let ty = self.check_store_by_type(inner, element, site);
                        self.unify_expected(ty, element, inner.span);
                        ty
                    }
                    None => self.check_expr(inner),
                }
            }
            HirExpressionKind::Ref(kind, inner) => {
                let inner_ty = self.check_expr(inner);
                let mutability = match kind {
                    radix_hir::HirRefKind::Shared => crate::SemanticMutability::Immutable,
                    radix_hir::HirRefKind::Mutable => crate::SemanticMutability::Mutable,
                };
                self.types.reference(mutability, inner_ty)
            }
            HirExpressionKind::Deref(inner) => self.check_deref(inner, expr.span),
            HirExpressionKind::Ad { route, opener } => {
                self.check_ad_expr(*route, opener.as_deref_mut(), expr.span)
            }
            HirExpressionKind::TypeCheck {
                positive: _,
                expr,
                ty,
                ..
            } => {
                let operand_ty = self.check_expr(expr);
                self.warn_dead_type_test(operand_ty, *ty, expr.span);
                self.bool_type()
            }
            HirExpressionKind::Widen { operand, to, .. } => {
                // Typecheck inserts this node itself; a re-check keeps it.
                self.check_expr(operand);
                *to
            }
            HirExpressionKind::Praefixum(inner) => self.check_praefixum(inner, expected),
            HirExpressionKind::Insere(path) => {
                super::insere::check_insere(self, *path, expected, expr.span)
            }
            HirExpressionKind::Sort {
                source_mode,
                source,
                binding,
                body,
                ..
            } => super::sort_expr::check_sort_expr(
                self,
                *source_mode,
                source,
                *binding,
                body.as_mut(),
                expr.span,
            ),
            HirExpressionKind::Error => {
                if self.errored_exprs.insert(expr.id) {
                    self.error_issue(
                        SemanticErrorKind::LoweringError,
                        ISSUE_INVALID_LOWERED_EXPRESSION,
                        expr.span,
                    );
                }
                self.error_type
            }
        };
        if pushed_comma_head {
            self.comma_head_coord_stack.pop();
        }

        if let Some(field_walk) = field_walk {
            expr.kind = match std::mem::replace(&mut expr.kind, HirExpressionKind::Vacua) {
                HirExpressionKind::Itera { iter, body, .. } => HirExpressionKind::IteraCampi {
                    source: iter,
                    name_binding: field_walk.name_binding,
                    name_binding_name: field_walk.name_binding_name,
                    value_binding: field_walk.value_binding,
                    value_binding_name: field_walk.value_binding_name,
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
        }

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
        self.last_synthesized_type = Some(ty);
        let synthesized = ty;
        let ty = match (expected, store) {
            // An integer quotient cannot land in a float slot; the help
            // points at `÷`, which divides integers into an `f64`.
            (Some(expected), _)
                if matches!(expr.kind, HirExpressionKind::Binary(HirBinOp::Div, ..))
                    && self.is_integer_into_float(ty, expected) =>
            {
                self.error_issue(
                    SemanticErrorKind::TypeMismatch,
                    ISSUE_INTEGER_QUOTIENT_TO_FLOAT,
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
            (Some(expected), None) => self.unify_expected(ty, expected, expr.span),
            (None, _) => ty,
        };
        self.pending_conversion = saved_pending_conversion;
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
            HirExpressionKind::Vacua => self.vacua_collection_member(resolved).unwrap_or(resolved),
            HirExpressionKind::Tuple(..) => self
                .single_slot_member(resolved, |ty| matches!(ty, Type::Tuple(_)))
                .unwrap_or(resolved),
            _ => resolved,
        };
        // A text method call records the callee's own result type, not the slot it
        // widened into: the widening belongs to the store boundary (`⊥` default,
        // return, declaration), and the text intrinsic contract checks — here and
        // in MIR validation — read the node. A refused call keeps the slot type so
        // cascades stay suppressed.
        let synthesized_resolved = self.resolve_inferred_type(synthesized);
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
            ) || matches!(
                self.types.get(self.peel_nominal_aliases(synthesized_resolved)),
                Type::Func(sig) if sig.is_free || sig.is_pure
            ))
        {
            resolved = synthesized_resolved;
        }
        // A binding that received an unresolved tensor edge-policy view keeps
        // that context; a path expression reading it is marked in turn, so
        // access and intrinsic checks see the shift through names.
        if let HirExpressionKind::Path(binding) = &expr.kind {
            if self.tensor_edge_policies.shifted_bindings.contains(binding) {
                self.tensor_edge_policies
                    .shifted_expressions
                    .insert(expr.id);
            }
            if let Some(context) = self
                .tensor_edge_policies
                .shifted_view_bindings
                .get(binding)
                .copied()
            {
                self.tensor_edge_policies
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

    /// Check a thrown value against the active error sink and return `vacuum`.
    ///
    /// A declared function channel uses a throw store without imposing its
    /// expected type on the payload; local/trap sinks instead synthesize the
    /// payload and unify into their accumulated type. Missing channels and
    /// mismatched payloads diagnose without changing the throw's result type.
    fn check_throw(&mut self, value: &mut HirExpression, span: radix_lexer::Span) -> TypeId {
        // A declared `⇥ T` channel is a slot: the thrown value is a store
        // into `T`. Local and trap sinks accumulate.
        let value_ty = match self.current_error {
            Some(ErrorSink::Function(slot)) => {
                self.check_store_by_type(value, slot, StoreSite::new(HirStoreKind::Throw))
            }
            _ => self.check_expr(value),
        };
        if let Some(err_ty) = self.current_error.map(|sink| match sink {
            ErrorSink::Function(ty) | ErrorSink::Local(ty) => ty,
            // The throw payload accumulates into the trap hole — the same
            // funnel, no channel-specific typing.
            ErrorSink::Trap(var) => self.trap_sink_type(var),
        }) {
            self.unify_assign_issue(value_ty, err_ty, value.span, ISSUE_IACE_VALUE_TYPE_MISMATCH);
        } else {
            self.error_issue(
                SemanticErrorKind::TypeMismatch,
                ISSUE_IACE_REQUIRES_ALTERNATE_EXIT,
                span,
            );
        }
        self.vacuum_type()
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
            HirExpressionKind::Itera { coordinates, .. }
            | HirExpressionKind::IteraLockstep { coordinates, .. } => std::mem::take(coordinates),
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
    fn is_active_comma_head_clause(&self, expr_id: HirId) -> bool {
        self.comma_head_coord_stack
            .last()
            .and_then(|state| state.clause_ids.get(state.clause_index))
            .is_some_and(|&expected_id| expected_id == expr_id)
    }

    /// Whether the active comma head still has inner clauses to check after the current one.
    fn has_more_comma_head_clauses(&self) -> bool {
        self.comma_head_coord_stack
            .last()
            .is_some_and(|state| state.clause_index < state.clause_ids.len())
    }

    /// Rewrite or reject references to unclaimed comma-head coordinates in an
    /// inner clause's source expression.
    fn rewrite_unclaimed_comma_head_coords(&mut self, expr: &mut HirExpression) {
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
    fn rewrite_unclaimed_comma_head_coords_in_stmt(&mut self, stmt: &mut HirStatement) {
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
    fn claim_comma_head_coordinates(&mut self, wanted: usize, suppress: bool) -> CommaHeadClaim {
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
                SemanticError::structured(SemanticErrorKind::TypeMismatch, span)
                    .with_arg("issue", ISSUE_HEAD_COORD_ARITY_MISMATCH)
                    .with_arg("expected", expected.to_string())
                    .with_arg("actual", actual.to_string()),
            );
        }
        (claimed, unclaimed)
    }

    // WHY: this internal analysis entry threads independently supplied context; grouping it into a wrapper would not shrink the argument set.
    #[allow(clippy::too_many_arguments)]
    fn check_itera_expr(
        &mut self,
        expr_id: HirId,
        mode: radix_hir::HirIteraMode,
        coordinate_bindings: &mut Vec<(DefId, Symbol)>,
        (binding, binding_name): (DefId, Symbol),
        mutable: bool,
        lane_domain: bool,
        binding_ty: &mut Option<TypeId>,
        iter: &mut Box<HirExpression>,
        block: &mut HirBlock,
        field_walk: &mut Option<super::itera_campi::FieldWalk>,
    ) -> TypeId {
        let in_comma_head = self.is_active_comma_head_clause(expr_id);
        if in_comma_head {
            self.rewrite_unclaimed_comma_head_coords(iter);
        }
        // An `ordo` name in `itera ex` source position names the enum's own
        // member series, which the ordinary expression checker rejects as a
        // type-kind name. Use the enum type as the source type; every other
        // expression still checks normally.
        let enum_source_ty = if matches!(mode, radix_hir::HirIteraMode::Ab) {
            None
        } else {
            self.enum_iteration_source_type(iter)
        };
        let iter_ty = if matches!(mode, radix_hir::HirIteraMode::Ab) {
            self.check_expr_allowing_unbounded_intervallum(iter)
        } else if let Some(ty) = enum_source_ty {
            iter.ty = Some(ty);
            ty
        } else {
            self.check_expr(iter)
        };
        // A collection field read through an immutable `ref` root
        // is a read-only view of the carrier collection. Use that
        // carrier for iterable-shape dispatch; field projections
        // retain their `Ref` type for access and borrow checks.
        let dispatch_ty = if matches!(mode, radix_hir::HirIteraMode::Ab) {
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
                radix_hir::HirIteraMode::Ab => {
                    let (claimed, unclaimed) = self.claim_comma_head_coordinates(1, false);
                    *coordinate_bindings = claimed;
                    comma_head_unclaimed = unclaimed;
                }
                radix_hir::HirIteraMode::Ex => {
                    match comma_head_source_rank(self.types, dispatch_ty) {
                        SourceCoordRank::Rank(rank) => {
                            let (claimed, unclaimed) =
                                self.claim_comma_head_coordinates(rank, false);
                            *coordinate_bindings = claimed;
                            comma_head_unclaimed = unclaimed;
                            ex_head_rank = Some(rank);
                        }
                        SourceCoordRank::RecordOrStruct => {
                            self.error_issue(
                                SemanticErrorKind::TypeMismatch,
                                super::itera_campi::ISSUE_ITERA_CAMPI_LOCKSTEP_UNSUPPORTED,
                                iter.span,
                            );
                            comma_head_unclaimed = self.claim_comma_head_coordinates(0, true).1;
                        }
                        SourceCoordRank::UnresolvedParam => {
                            let ty_name = self.format_type_for_diagnostic(dispatch_ty);
                            self.error_issue_with_args(
                                SemanticErrorKind::TypeMismatch,
                                super::itera_campi::ISSUE_ITERA_CAMPI_STRUCTURE_UNRESOLVED,
                                iter.span,
                                &[("type", ty_name)],
                            );
                            comma_head_unclaimed = self.claim_comma_head_coordinates(0, true).1;
                        }
                        SourceCoordRank::Error => {
                            comma_head_unclaimed = self.claim_comma_head_coordinates(0, true).1;
                        }
                        SourceCoordRank::Unindexed => {
                            self.error_issue(
                                SemanticErrorKind::TypeMismatch,
                                ISSUE_ITERA_APUD_REQUIRES_INDEXED_ITERABLE,
                                iter.span,
                            );
                            comma_head_unclaimed = self.claim_comma_head_coordinates(0, true).1;
                        }
                    }
                }
                radix_hir::HirIteraMode::De => {
                    self.error_issue(
                        SemanticErrorKind::TypeMismatch,
                        ISSUE_ITERA_APUD_REQUIRES_EX,
                        iter.span,
                    );
                    comma_head_unclaimed = self.claim_comma_head_coordinates(0, true).1;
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
            HirExpressionKind::Intervallum { start, step, .. }
                if matches!(
                    &start.kind,
                    HirExpressionKind::Literal(radix_hir::HirLiteral::Int(0))
                ) && step.is_none()
        );
        let has_range_coord = matches!(mode, radix_hir::HirIteraMode::Ab)
            && (!coordinate_bindings.is_empty() || in_comma_head);
        if matches!(mode, radix_hir::HirIteraMode::Ab) {
            super::range::check_range_extent_binder_shadowing(self, iter, binding_name);
            let is_unbounded = radix_hir::is_unbounded_intervallum(iter);
            if lane_domain && is_unbounded {
                self.error_issue(
                    SemanticErrorKind::TypeMismatch,
                    "unbounded_range_thread_refused",
                    iter.span,
                );
            } else if lane_domain
                && matches!(&iter.kind, HirExpressionKind::Intervallum { .. })
                && !is_zero_origin_unstepped
            {
                self.errors.push(
                    SemanticError::structured(SemanticErrorKind::LoweringError, iter.span)
                        .with_arg("issue", "itera_filum_range_requires_zero_origin"),
                );
            } else if !lane_domain
                && has_range_coord
                && self.intervallum_bound_type(iter_ty).is_some()
                && !is_zero_origin_unstepped
            {
                self.error_issue(
                    SemanticErrorKind::TypeMismatch,
                    ISSUE_RANGE_COORD_REQUIRES_ZERO_ORIGIN,
                    iter.span,
                );
            }
        }
        let has_coordinates = !coordinate_bindings.is_empty();

        // A single `apud` name over a record or genus walks that value's
        // immediate instance fields. Typecheck unrolls the walk into one checked
        // step per field, so no per-field union or erased carrier is introduced.
        if !in_comma_head
            && matches!(mode, radix_hir::HirIteraMode::Ex)
            && has_coordinates
            && matches!(
                self.types.get(dispatch_ty),
                Type::Record(_) | Type::Struct(_)
            )
        {
            *field_walk = super::itera_campi::check_field_walk(
                self,
                dispatch_ty,
                coordinate_bindings,
                binding,
                binding_name,
                mutable,
                iter,
                block,
                iter.span,
            );
            return self.vacuum_type();
        }

        if !in_comma_head
            && matches!(mode, radix_hir::HirIteraMode::Ex)
            && has_coordinates
            && matches!(self.types.get(dispatch_ty), Type::Param(_))
        {
            let ty_name = self.format_type_for_diagnostic(dispatch_ty);
            self.error_issue_with_args(
                SemanticErrorKind::TypeMismatch,
                super::itera_campi::ISSUE_ITERA_CAMPI_STRUCTURE_UNRESOLVED,
                iter.span,
                &[("type", ty_name)],
            );
            return self.vacuum_type();
        }

        // Mode checking is independent of source/arity checking so a bad
        // coordinate clause does not prevent binding and checking the body.
        if has_coordinates && matches!(mode, radix_hir::HirIteraMode::De) {
            self.error_issue(
                SemanticErrorKind::TypeMismatch,
                ISSUE_ITERA_APUD_REQUIRES_EX,
                iter.span,
            );
        }

        if !in_comma_head
            && matches!(mode, radix_hir::HirIteraMode::Ab)
            && has_coordinates
            && coordinate_bindings.len() != 1
        {
            self.errors.push(
                SemanticError::structured(SemanticErrorKind::TypeMismatch, iter.span)
                    .with_arg("issue", ISSUE_ITERA_APUD_ARITY_MISMATCH)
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
        let check_ex_coordinates = matches!(mode, radix_hir::HirIteraMode::Ex)
            && (!in_comma_head
                || ex_head_rank.is_some_and(|rank| rank == coordinate_bindings.len()));
        if check_ex_coordinates {
            match itera_apud_coordinates(
                self.types,
                dispatch_ty,
                number,
                has_coordinates,
                coordinate_bindings.len(),
            ) {
                IteraApud::Admitted(types) => coordinate_types = types,
                IteraApud::RequiresIndexed => self.error_issue(
                    SemanticErrorKind::TypeMismatch,
                    ISSUE_ITERA_APUD_REQUIRES_INDEXED_ITERABLE,
                    iter.span,
                ),
                IteraApud::Mismatch { expected, actual } => self.errors.push(
                    SemanticError::structured(SemanticErrorKind::TypeMismatch, iter.span)
                        .with_arg("issue", ISSUE_ITERA_APUD_ARITY_MISMATCH)
                        .with_arg("expected", expected.to_string())
                        .with_arg("actual", actual.to_string()),
                ),
            }
        }

        if check_ex_coordinates && (self.current_air_function || self.current_nucleum_entry) {
            self.kernel_apud_coordinates(dispatch_ty, &mut coordinate_types);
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

        let elem_ty = if matches!(mode, radix_hir::HirIteraMode::Ab) {
            if let Some(bound) = self.intervallum_bound_type(iter_ty) {
                self.constant_range_loop_type(iter, bound)
            } else {
                self.error_issue(
                    SemanticErrorKind::TypeMismatch,
                    ISSUE_ITERA_AB_SOURCE_REQUIRES_RANGE,
                    iter.span,
                );
                self.number_type()
            }
        } else {
            self.itera_element_type(dispatch_ty, mode, iter.span)
        };

        // A valid zero-origin unstepped range coordinate lowers as an immutable
        // local at the top of the loop body initialized from the range binder,
        // keeping `coordinates` empty on the range HIR node so every backend
        // executes an ordinary counted range.
        let mut materialized_range_coord: Option<DefId> = None;
        if matches!(mode, radix_hir::HirIteraMode::Ab)
            && coordinate_bindings.len() == 1
            && is_zero_origin_unstepped
            && self.intervallum_bound_type(iter_ty).is_some()
        {
            let (coord_def, coord_name) = coordinate_bindings[0];
            let init_id = HirId(self.next_hir_id);
            self.next_hir_id += 1;
            let stmt_id = HirId(self.next_hir_id);
            self.next_hir_id += 1;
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
            coordinate_bindings.clear();
            coordinate_types.clear();
            self.dimension_binders.insert(coord_def);
            self.range_coordinates.push(radix_hir::HirRangeCoordinate {
                expr: expr_id,
                stmt_id,
                local: coord_def,
                name: coord_name,
            });
            materialized_range_coord = Some(coord_def);
        }

        self.push_scope();
        for ((def_id, _name), ty) in coordinate_bindings.iter().zip(coordinate_types) {
            self.insert_binding(*def_id, ty);
            self.dimension_binders.insert(*def_id);
        }
        for (def_id, _) in &comma_head_unclaimed {
            self.insert_binding(*def_id, number);
        }
        if matches!(mode, radix_hir::HirIteraMode::Ex) && self.current_nucleum_entry {
            super::tensor_index::record_coordinate_binder_extents(
                self,
                dispatch_ty,
                coordinate_bindings,
            );
        }
        self.insert_binding_with_scalar(binding, elem_ty, false, mutable);
        // Interval facts for the binders, seeded before the loop-entry policy
        // runs so a body that may write a mutable source drops them.
        match mode {
            radix_hir::HirIteraMode::Ab => {
                self.seed_range_loop_binder(binding, binding_name, iter);
            }
            radix_hir::HirIteraMode::Ex if !coordinate_bindings.is_empty() => {
                self.seed_coordinates(dispatch_ty, Some(iter), coordinate_bindings);
            }
            _ => {}
        }
        let previous_positive_size_params = self.lane_positive_size_params.clone();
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
                        && let Some(def_id) = self.current_size_param_by_name.get(name)
                    {
                        self.lane_positive_size_params.insert(*def_id);
                    }
                }
            }
        }
        self.check_loop_block_over(std::iter::once(&**iter), block);
        self.lane_positive_size_params = previous_positive_size_params;
        *binding_ty = Some(self.resolve_inferred_type(elem_ty));
        self.release_range_binders(
            std::iter::once(binding)
                .chain(materialized_range_coord)
                .chain(coordinate_bindings.iter().map(|(def_id, _)| *def_id)),
        );
        self.pop_scope();
        self.vacuum_type()
    }

    /// Enum type of an `itera ex` / `itera de` source that is exactly a bare
    /// `ordo` name, or `None` for every other expression.
    ///
    /// `Color` in `itera ex Color` names the enum's member series, not a
    /// value; the ordinary expression checker would reject the type-kind name
    /// before element dispatch could type the members. The caller uses this to
    /// keep the source type and let `itera_element_type` decide the mode
    /// (members for `ex`, refusal for `de`). This helper interns the enum type
    /// but does not check or annotate the source expression itself.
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
        matches!(self.types.get(expected), Type::Primitive(Primitive::Textus))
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
            super::call::ISSUE_BOUNDED_ASCII_REQUIRES_TEXT_CONVERSION
        } else {
            ISSUE_EXPRESSION_TYPE_MISMATCH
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
    fn single_slot_member(&self, slot: TypeId, admits: fn(&Type) -> bool) -> Option<TypeId> {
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
                    | Type::Map(_, _)
                    | Type::Ledger(_, _)
                    | Type::Set(_)
                    | Type::Tensor(..)
                    | Type::Sparsa(..)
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
    fn check_vacua(&mut self, expected: Option<TypeId>, span: radix_lexer::Span) -> TypeId {
        let Some(expected) = expected else {
            self.missing_type_annotation("vacua_requires_declared_type", span);
            return self.error_type;
        };

        let resolved = self
            .types
            .peel_access_marker(self.resolve_inferred_type(expected))
            .1;
        if self.is_infer(resolved) {
            self.missing_type_annotation("vacua_requires_declared_type", span);
            return self.error_type;
        }
        // An optional / union slot (`list<T> ∪ none`) hands the literal its
        // single collection member, as for a list literal.
        let resolved = self.vacua_collection_member(resolved).unwrap_or(resolved);

        // A length range never admits the empty list: its low end is at
        // least one (`list<T, size 0…N>` is the bounded list), so `empty` in such a
        // slot is a statically known length outside the range.
        if matches!(self.types.get(resolved), Type::RangedArray { .. }) {
            return self.check_ranged_literal_length(resolved, 0, span);
        }

        let shape = match self.types.get(resolved) {
            Type::Array(_)
            | Type::BoundedArray { .. }
            | Type::RangedArray { .. }
            | Type::Queue(_)
            | Type::BoundedQueue { .. }
            | Type::Stack(_)
            | Type::BoundedStack { .. }
            | Type::Map(_, _)
            | Type::Ledger(_, _)
            | Type::Set(_) => {
                return resolved;
            }
            Type::Tensor(_, shape) | Type::Sparsa(_, shape) => *shape,
            _ => {
                self.invalid_operand_types("vacua_requires_collection_type", span);
                return self.error_type;
            }
        };
        if self.is_unresolved_index_hole(shape) {
            let rank0 = self.types.rank0_shape();
            self.constrain_index_equal(shape, rank0, span);
        }
        resolved
    }

    /// Check and rewrite the float value-class test `x is finite` / `x not is finite`.
    ///
    /// The target is not a type. The operand must be a float scalar, checked
    /// once here and cached for the synthesized receiver so the rewrite does
    /// not check it a second time. A non-float operand is refused by name
    /// through `est_finite_requires_float`; the node becomes the error
    /// placeholder and the result is `bivalens`. Otherwise the test becomes
    /// `x.abs() ≺ ∞` (and `not` around it for `not is`), kept as ordinary HIR
    /// so every tier and target lowers it like a written comparison. In
    /// particular nothing folds it: NaN fails `<`, so `not is finite` is true,
    /// and `x ≢ x` keeps IEEE semantics.
    fn check_finite_test(&mut self, expr: &mut HirExpression, expected: Option<TypeId>) -> TypeId {
        let HirExpressionKind::TypeCheck {
            positive,
            expr: operand,
            finite_abs: Some(abs_name),
            ..
        } = &mut expr.kind
        else {
            return self.error_type;
        };
        let positive = *positive;
        let abs_name = *abs_name;
        let operand_ty = self.check_expr(operand);
        if !self.is_float(operand_ty) {
            let type_name = self.display_union_constituent(operand_ty);
            self.invalid_operand_types_with_args(
                "est_finite_requires_float",
                expr.span,
                &[("type", type_name)],
            );
            expr.kind = HirExpressionKind::Error;
            return self.bool_type();
        }
        let operand = match std::mem::replace(&mut expr.kind, HirExpressionKind::Error) {
            HirExpressionKind::TypeCheck { expr: operand, .. } => *operand,
            _ => return self.error_type,
        };
        let operand_id = operand.id;
        let span = expr.span;
        let abs = HirExpression {
            id: self.fresh_hir_id(),
            kind: HirExpressionKind::MethodCall(
                Box::new(operand),
                abs_name,
                Vec::new(),
                Vec::new(),
                None,
            ),
            ty: None,
            span,
        };
        let infinity = HirExpression {
            id: self.fresh_hir_id(),
            kind: HirExpressionKind::Literal(HirLiteral::Infinity),
            ty: None,
            span,
        };
        let comparison = HirExpression {
            id: self.fresh_hir_id(),
            kind: HirExpressionKind::Binary(HirBinOp::Lt, Box::new(abs), Box::new(infinity)),
            ty: None,
            span,
        };
        expr.kind = if positive {
            comparison.kind
        } else {
            HirExpressionKind::Unary(radix_hir::HirUnOp::Not, Box::new(comparison))
        };
        self.twin_probed_receiver = Some((operand_id, operand_ty));
        self.check_expr_with_expected(expr, expected)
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
                    | radix_hir::HirReductionOp::ArgMin,
                group: Some(_),
                identity: None,
                ..
            }
        ) {
            return;
        }
        expr.kind = match std::mem::replace(&mut expr.kind, HirExpressionKind::Vacua) {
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
