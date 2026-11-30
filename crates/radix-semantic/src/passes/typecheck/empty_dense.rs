//! Context-dependent dense-zero construction for the `empty` (`vacua`) literal.
//!
//! `expr` calls this before ordinary expression dispatch, including after it
//! turns an inferred `_ {}` constructor into `Vacua`. The caller supplies the
//! expected slot type in the checker's type/index arenas. Access markers are
//! peeled and an optional/union slot can expose a single collection member;
//! this module does not infer a shape from the literal itself.
//!
//! A nonempty tuple-shaped tensor becomes a `crea` method call on a pre-typed
//! receiver. A vector or matrix becomes a zero array under `Verte`. These are
//! ordinary HIR forms: intrinsic/conversion checking in the sibling modules
//! still owns their validity, and later HIR consumers need no new zero node.
//! Rank-zero tensors, non-tuple tensor shapes, sparse types, and non-dense
//! collections fall back to `expr`'s ordinary `check_vacua` path.
//!
//! Successful construction replaces only the outer node's kind, preserves its
//! ID and span, allocates child IDs, and appends to `empty_dense_ids`. The
//! typecheck coordinator transfers that provenance to `HirPresentation` when
//! presentation is supplied. The caller must check and annotate the new HIR.
//! Failure appends `vacua_requires_resolved_extents` and leaves the outer node
//! untouched; the caller uses the expected type to avoid cascading mismatches.
//! Temporary child allocations and index-solver effects are not rolled back.
//! All effects are in memory; no files are read and no processes are launched.

use radix_hir::{HirArrayElement, HirCallArg, HirExpression, HirExpressionKind, HirLiteral};
use radix_lexer::Span;
use radix_types::{IndexExpr, IndexId, RuntimeExtentId, Type, TypeId};

use super::TypeChecker;

/// Issue used when dense-zero HIR cannot be built from the expected type.
///
/// Covers unavailable extent values, unsupported register dimensions, and a
/// missing `crea` symbol; it does not distinguish those construction failures.
pub(super) const ISSUE_VACUA_REQUIRES_RESOLVED_EXTENTS: &str = "vacua_requires_resolved_extents";

/// Result of attempting one contextual zero rewrite, not of typechecking it.
///
/// Only `Rewritten` changes the supplied node. A declined or refused attempt
/// can still advance synthesized-ID allocation or resolve index substitutions.
pub(super) enum EmptyDense {
    /// No rewrite applies, including rank-zero or non-tuple-shaped tensors;
    /// the caller continues with ordinary literal checking.
    NotDense,
    /// Typed-zero HIR replaced the kind and its outer ID was recorded for
    /// re-emission. The new form still needs ordinary expression checking.
    Rewritten,
    /// Construction failed and a named diagnostic was appended. The node's
    /// kind and type were not changed; the caller supplies a recovery type.
    Refused,
}

impl TypeChecker<'_> {
    /// Rewrite a caller-identified `Vacua` node into a contextual dense zero.
    ///
    /// This helper dispatches on `expected`, not on `expr.kind`; the caller
    /// must gate the literal shape and avoid re-expanding a pre-typed receiver.
    /// All type, index, and definition IDs must belong to the current analysis,
    /// and the fresh-HIR-ID allocator must have been seeded by `check_program`.
    ///
    /// `None`, an unresolved expected type, and unsupported outer shapes return
    /// `NotDense`. `Rewritten` replaces only the kind and records the outer ID;
    /// it neither checks the new children nor sets `expr.ty`. `Refused` leaves
    /// the node unchanged and appends the extent issue. Neither outcome rolls
    /// back checker allocations or index resolution performed while building.
    pub(super) fn desugar_empty_dense(
        &mut self,
        expr: &mut HirExpression,
        expected: Option<TypeId>,
    ) -> EmptyDense {
        let Some(expected) = expected else {
            return EmptyDense::NotDense;
        };
        let resolved = self
            .types
            .peel_access_marker(self.resolve_inferred_type(expected))
            .1;
        if self.is_infer(resolved) {
            return EmptyDense::NotDense;
        }
        // An optional or union slot hides its single collection member; the
        // dense shape lives on that member, exactly as in `check_vacua`.
        let resolved = self.vacua_collection_member(resolved).unwrap_or(resolved);
        let span = expr.span;
        let kind = match self.types.get(resolved).clone() {
            Type::Tensor(element, shape) => self.empty_tensor_zero(resolved, element, shape, span),
            Type::Vector(element, width) => {
                self.empty_register_zero(resolved, element, &[width], span)
            }
            Type::Matrix(element, shape) => {
                let dims = self.tuple_dims(shape);
                match dims {
                    Some(dims) if dims.len() == 2 => {
                        self.empty_register_zero(resolved, element, &dims, span)
                    }
                    _ => Err(()),
                }
            }
            _ => return EmptyDense::NotDense,
        };
        match kind {
            Ok(Some(kind)) => {
                expr.kind = kind;
                // The rewrite keeps the literal's node id; Faber re-emission
                // prints `empty` for exactly this id instead of the typed
                // zero it became.
                self.empty_dense_ids.push(expr.id);
                EmptyDense::Rewritten
            }
            Ok(None) => EmptyDense::NotDense,
            Err(()) => {
                self.invalid_operand_types(ISSUE_VACUA_REQUIRES_RESOLVED_EXTENTS, span);
                EmptyDense::Refused
            }
        }
    }

    /// Resolve the outer shape and copy its ordered tuple dimensions.
    ///
    /// `Some([])` is rank zero; `None` includes unresolved holes and every
    /// non-tuple index term. Child dimensions are resolved only when consumed.
    fn tuple_dims(&mut self, shape: IndexId) -> Option<Vec<IndexId>> {
        let shape = self.resolve_index(shape);
        match self.types.get_index(shape) {
            IndexExpr::Tuple(dims) => Some(dims.clone()),
            _ => None,
        }
    }

    /// Build a tensor `crea(fill, extents)` call with a pre-typed receiver.
    ///
    /// `claimed` is the complete tensor type, not its element type. `Ok(None)`
    /// delegates empty tuples and non-tuple shapes to ordinary `Vacua` typing.
    /// `Err(())` means an extent, fill, or constructor symbol could not be
    /// produced; the caller emits the shared diagnostic. Generated children
    /// carry `span`, but only the receiver has a type before checking.
    fn empty_tensor_zero(
        &mut self,
        claimed: TypeId,
        element: TypeId,
        shape: IndexId,
        span: Span,
    ) -> Result<Option<HirExpressionKind>, ()> {
        let Some(dims) = self.tuple_dims(shape) else {
            return Ok(None);
        };
        if dims.is_empty() {
            return Ok(None);
        }
        let mut extents = Vec::with_capacity(dims.len());
        for dim in dims {
            let extent = self.extent_value(dim, span)?;
            extents.push(HirArrayElement::Expr(extent));
        }
        let fill = self.zero_of(element, span)?;
        let extents = self.synthesized_expr(HirExpressionKind::Array(extents), span);
        // `crea` dispatches on its receiver's type, and the `vacua` literal
        // has none of its own, so the claimed tensor type is written onto the
        // synthesized receiver.
        let receiver = HirExpression {
            id: self.fresh_hir_id(),
            kind: HirExpressionKind::Empty,
            ty: Some(claimed),
            span,
        };
        let name = self.crea_symbol().ok_or(())?;
        let arg = |expr| HirCallArg {
            name: None,
            spread: false,
            marker: None,
            expr,
            span,
        };
        Ok(Some(HirExpressionKind::MethodCall(
            Box::new(receiver),
            name,
            Vec::new(),
            vec![arg(fill), arg(extents)],
            None,
        )))
    }

    /// Build a vector row or matrix row-array under `Verte { target: claimed }`.
    ///
    /// Every dimension must evaluate to a natural fitting `usize`; symbolic
    /// dimensions cannot determine how many literal lanes to materialize.
    /// Exactly one or two dimensions are accepted. Success is always
    /// `Ok(Some(kind))`; dimension or recursive element-zero failures return
    /// `Err(())` for the caller's common construction diagnostic.
    fn empty_register_zero(
        &mut self,
        claimed: TypeId,
        element: TypeId,
        dims: &[IndexId],
        span: Span,
    ) -> Result<Option<HirExpressionKind>, ()> {
        let mut lengths = Vec::with_capacity(dims.len());
        for dim in dims {
            lengths.push(self.literal_extent(*dim).ok_or(())?);
        }
        let zero = self.zero_of(element, span)?;
        let source = match lengths.as_slice() {
            [lanes] => self.zero_row(&zero, *lanes, span),
            [rows, cols] => {
                let mut row_exprs = Vec::new();
                for _ in 0..*rows {
                    let row = self.zero_row(&zero, *cols, span);
                    row_exprs.push(HirArrayElement::Expr(self.synthesized_expr(row, span)));
                }
                HirExpressionKind::Array(row_exprs)
            }
            _ => return Err(()),
        };
        let source = self.synthesized_expr(source, span);
        Ok(Some(HirExpressionKind::Ascribe {
            source: Box::new(source),
            target: claimed,
            entries: None,
        }))
    }

    /// Clone one element zero into a literal row of `lanes` entries.
    ///
    /// Each lane gets a fresh root ID because side tables key expressions by
    /// ID. The clone retains descendant IDs when `zero` is itself a composite
    /// expression; only the lane root is refreshed here. Zero lanes yields an
    /// empty array, and no element-type or dimension validation occurs here.
    fn zero_row(&mut self, zero: &HirExpression, lanes: usize, span: Span) -> HirExpressionKind {
        let mut row = Vec::with_capacity(lanes);
        for _ in 0..lanes {
            let mut lane = zero.clone();
            lane.id = self.fresh_hir_id();
            lane.span = span;
            row.push(HirArrayElement::Expr(lane));
        }
        HirExpressionKind::Array(row)
    }

    /// Synthesize an element zero, recursively constructing vector/matrix values.
    ///
    /// Recognized tensor-float elements use a floating literal; every other
    /// scalar form falls back to integer zero. This fallback does not validate
    /// element eligibility: ordinary checking of the produced HIR owns that.
    /// Returns `Err(())` for recursive register-construction failures, without
    /// emitting a diagnostic itself. The returned root starts with `ty: None`.
    fn zero_of(&mut self, element: TypeId, span: Span) -> Result<HirExpression, ()> {
        let resolved = self.resolve_inferred_type(element);
        let kind = match self.types.get(resolved).clone() {
            Type::Vector(inner, width) => {
                self.empty_register_zero(resolved, inner, &[width], span)?
            }
            Type::Matrix(inner, shape) => {
                let dims = self.tuple_dims(shape).ok_or(())?;
                self.empty_register_zero(resolved, inner, &dims, span)?
            }
            _ if self.is_tensor_float_element(resolved) => {
                Some(HirExpressionKind::Literal(HirLiteral::Float(0.0)))
            }
            _ => Some(HirExpressionKind::Literal(HirLiteral::Int(0))),
        };
        let kind = kind.ok_or(())?;
        Ok(self.synthesized_expr(kind, span))
    }

    /// Materialize a tensor extent as a literal or value-binding path.
    ///
    /// Accepts literal dimensions, runtime scalar bindings, and size parameters
    /// found first in the enclosing function, then among HIR value bindings.
    /// Other runtime origins, holes, affine/division terms, and missing parameter
    /// bindings return `Err(())`; this does not construct general index arithmetic.
    fn extent_value(&mut self, dim: IndexId, span: Span) -> Result<HirExpression, ()> {
        let dim = self.resolve_index(dim);
        let kind = match self.types.get_index(dim).clone() {
            IndexExpr::Literal(value) => HirExpressionKind::Literal(HirLiteral::Int(value)),
            IndexExpr::Runtime(RuntimeExtentId::ScalarBinding(def)) => HirExpressionKind::Path(def),
            IndexExpr::Param(symbol) => {
                let def = self
                    .size_param_def(symbol)
                    .or_else(|| self.hir_value_binding_def(symbol))
                    .ok_or(())?;
                HirExpressionKind::Path(def)
            }
            _ => return Err(()),
        };
        Ok(self.synthesized_expr(kind, span))
    }

    /// Look up an enclosing function's size-parameter value binding.
    ///
    /// `None` means the current size-parameter map has no entry for `symbol`;
    /// it does not rule out a constant or other value binding with that name.
    fn size_param_def(&self, symbol: radix_lexer::Symbol) -> Option<radix_hir::DefId> {
        self.fn_scope.size_params.def_for_name(symbol)
    }

    /// Evaluate a register dimension to a host allocation length.
    ///
    /// Resolves index substitutions, then accepts evaluable literals and
    /// concrete arithmetic. `None` covers symbolic terms, invalid arithmetic,
    /// non-scalar terms, or values outside `usize`; zero is a valid result.
    /// Failure is intentionally collapsed for the common dense-zero diagnostic.
    fn literal_extent(&mut self, dim: IndexId) -> Option<usize> {
        let dim = self.resolve_index(dim);
        match radix_types::evaluate_index_dimension(dim, self.types) {
            Ok(Some(value)) => usize::try_from(value).ok(),
            _ => None,
        }
    }

    /// The `crea` method symbol the typed-zero constructor uses.
    ///
    /// The intrinsic checker recognizes the synthesized call by the pack's
    /// surface spelling and rewrites it to the canonical one; the checker
    /// cannot intern, so it takes whichever spelling the interner already
    /// holds. `None` means either no interner is supplied or neither spelling
    /// was interned; it sends construction through the common refusal path.
    fn crea_symbol(&self) -> Option<radix_lexer::Symbol> {
        let interner = self.interner?;
        let surface = self.config.locale_pack.map_or(
            radix_intrinsics::IntrinsicId::Create.canonical_key(),
            |pack| pack.intrinsic_surface(radix_intrinsics::IntrinsicId::Create.canonical_key()),
        );
        interner
            .lookup(surface)
            .or_else(|| interner.lookup(radix_intrinsics::IntrinsicId::Create.canonical_key()))
    }

    /// Allocate an untyped root with the supplied kind and source span.
    ///
    /// Ordinary checking must type the result later. The kind's existing
    /// descendants are taken as supplied; this does not recursively refresh IDs.
    fn synthesized_expr(&mut self, kind: HirExpressionKind, span: Span) -> HirExpression {
        HirExpression {
            id: self.fresh_hir_id(),
            kind,
            ty: None,
            span,
        }
    }
}
