//! Value paths, assignment places, projections, and null-chain typing for lowered HIR.
//!
//! Resolution has already chosen `DefId`s, and typecheck's `collect` has registered declaration
//! contracts. These methods read the active `TypeChecker`'s bindings, nominal fields, import
//! interfaces, and inference state. IDs, symbols, spans, and types must belong to the same HIR,
//! resolver, interner, and type arena. Handles must be in range and alias/substitution chains
//! acyclic; invalid handles can panic in arena lookup rather than produce a source diagnostic.
//! Type-only entry points assume operands were checked; expression entry points visit children
//! needed by their selected access rule. Namespace lookup and invalid-place recovery can return
//! without visiting a receiver or its children.
//!
//! Results are arena-local `TypeId`s and can retain inference holes. `expr` normally records the
//! enclosing access node's type; `check_lvalue` instead annotates its target directly. Child
//! checks may constrain inference, intern types, cache bindings, and populate flow, tensor-edge,
//! or shape-obligation facts. Composite map keys can be rewritten from array syntax to tuples.
//! Assignment-place checking suppresses read-index proofs until the store's own evaluation point.
//!
//! This file owns access admission and projection, not name resolution, call contracts, or target
//! layout. Field visibility lives in `member_privacy`, tensor slices and literal bounds in
//! `tensor_index`, call checking in `call`, and final substitutions in `finalize`. Definite
//! assignment owns write-once local initialization; borrow analysis owns last-use transfers of
//! unmarked paths. The own-bind checks here are syntactic admission, not an ownership proof.
//!
//! Optional and non-null chains strip one directly resolved optional layer; only optional chains
//! rewrap the result, without nesting an existing option. They reuse type-only projection rules,
//! not every expression-aware check of ordinary bracket syntax. Union and `ignotum` indexing
//! have explicit permissive rules. Target-native imports also admit field access on `ignotum`;
//! this is not evidence that any particular output route implements that access.
//!
//! Invalid source appends diagnostics and often retains a useful recovery type instead of
//! `error_type`. Visibility or bounds failures need not change the returned type. Later analyses
//! and the driver must reject error-bearing analysis rather than treating a type as an access
//! certificate. No files are read or written, no processes run, and no executable bounds or null
//! checks are inserted here. Typed HIR continues through semantic analyses before source emission
//! or HIR-to-MIR lowering.

use super::member_privacy::MemberAccess;
#[allow(clippy::wildcard_imports)]
// parent module provides shared imports for typechecking
use super::*;
use crate::{AccessMarker, WarningKind};

impl TypeChecker<'_> {
    /// Check an assignment place and return the type expected of its new value.
    ///
    /// Accepts binding paths, fields, and indexes, checking their children and
    /// declared write restrictions. Local write-once legality is deferred to
    /// definite assignment; a local binding need not be mutable to get a type.
    /// Constants and size parameters diagnose immutability but retain a useful
    /// type for checking the right-hand side. Other invalid shapes return the
    /// checker's error type and append diagnostics.
    ///
    /// `target` must be lowered HIR in this checker's definition and type environment.
    /// Annotates `target.ty` with the resolved result even during recovery, while
    /// the return value can still be the unresolved binding or element type.
    /// Index-proof recording is disabled and restored on normal return: a store
    /// must prove its own bounds after right-hand-side effects, not borrow an
    /// earlier read proof. Suppression restoration is not unwind-safe.
    ///
    /// # Diagnostics
    ///
    /// Invalid places and writes through restricted fields append errors. Field
    /// modifier or visibility errors need not replace the projected type. An
    /// unsupported target form is not recursively checked; its root receives
    /// `error_type` so the caller can continue checking the right-hand side.
    pub fn check_lvalue(&mut self, target: &mut HirExpression) -> TypeId {
        // An index read inside a target is evaluated at the store, so it
        // records no proof here (the store proves its own target).
        self.without_index_proofs(|checker| checker.check_lvalue_place(target))
    }

    /// Type the place itself, then check all field segments before annotating it.
    /// Keeping modifier checks after child typing makes receiver types available.
    fn check_lvalue_place(&mut self, target: &mut HirExpression) -> TypeId {
        let ty = match &mut target.kind {
            HirExpressionKind::Path(def_id) => {
                // Write-once enforcement for `fixum` locals needs initialization state,
                // which belongs to definite assignment. A local may receive its single
                // initializer here; constants and size parameters are never storage.
                if let Some(binding) = self.lookup_binding(*def_id) {
                    binding.ty
                } else if let Some(ty) = self.const_values.consts.get(def_id).copied() {
                    self.immutable_assignment(
                        radix_diagnostics::DiagnosticId::AssignmentToConstant,
                        target.span,
                    );
                    ty
                } else if self.fn_scope.size_params.defs().contains(def_id) {
                    // Lexical size parameters denote extents, not writable storage.
                    self.immutable_assignment(
                        radix_diagnostics::DiagnosticId::AssignmentToSizeParam,
                        target.span,
                    );
                    self.types.primitive(Primitive::Int)
                } else if let Some(symbol) = self.resolver.get_symbol(*def_id) {
                    // Resolver-owned size parameters are read-only as well.
                    if symbol.kind == crate::SymbolKind::IndexParam {
                        self.immutable_assignment(
                            radix_diagnostics::DiagnosticId::AssignmentToSizeParam,
                            target.span,
                        );
                        self.types.primitive(Primitive::Int)
                    // Resolver-registered symbols may carry their own declared type.
                    } else if let Some(ty) = symbol.ty {
                        self.insert_binding(*def_id, ty);
                        ty
                    } else {
                        self.error_id(
                            SemanticErrorKind::AssignmentTargetInvalid,
                            radix_diagnostics::DiagnosticId::InvalidAssignmentTarget,
                            target.span,
                        );
                        self.error_type
                    }
                } else {
                    self.error_id(
                        SemanticErrorKind::AssignmentTargetInvalid,
                        radix_diagnostics::DiagnosticId::InvalidAssignmentTarget,
                        target.span,
                    );
                    self.error_type
                }
            }
            HirExpressionKind::Field(object, name) => {
                self.access_state.place_write = true;
                let ty = self.check_field(object, *name);
                if let Some(object_ty) = object.ty
                    && let Some(enum_def) = self.enum_def_from_type(object_ty)
                    && self.resolver.commune_field(enum_def, *name).is_some()
                {
                    self.immutable_assignment(
                        radix_diagnostics::DiagnosticId::AssignmentToCommuneField,
                        target.span,
                    );
                }
                ty
            }
            HirExpressionKind::Index(object, index) => self.check_index_lvalue(object, index),
            _ => {
                self.error_id(
                    SemanticErrorKind::AssignmentTargetInvalid,
                    radix_diagnostics::DiagnosticId::InvalidAssignmentTarget,
                    target.span,
                );
                self.error_type
            }
        };
        self.check_place_write_modifiers(target);
        if let HirExpressionKind::Index(object, index) = &target.kind {
            self.record_field_access_fact(target.id, object, index, true);
        }
        target.ty = Some(self.resolve_inferred_type(ty));
        ty
    }

    /// Check every field segment an assignment place passes through.
    ///
    /// No assignment place may pass through a `fixum` field (`p.x`, `p.inner.y`,
    /// `p.xs[0]`). This walk follows only field/index receivers, not index
    /// expressions; a field used to compute an index is not itself being stored
    /// through. Mutating methods follow a separate call path.
    pub(super) fn check_place_write_modifiers(&mut self, target: &HirExpression) {
        let span = target.span;
        let mut place = self.writable_window_receiver(target).unwrap_or(target);
        loop {
            match &place.kind {
                HirExpressionKind::Field(object, name) => {
                    if let Some(object_ty) = object.ty {
                        self.check_field_write_modifier(object_ty, *name, span);
                    }
                    place = object;
                }
                HirExpressionKind::Index(object, _) => place = object,
                _ => break,
            }
        }
    }
    pub(super) fn writable_window_receiver<'a>(
        &self,
        expr: &'a HirExpression,
    ) -> Option<&'a HirExpression> {
        crate::passes::tensor_window::writable_window_receiver(expr, self.types, self.interner?)
    }

    /// Diagnose record writes and nominal field modifiers that forbid a store.
    ///
    /// Construction literals do not use this path. `Fixum` and `Const` fields
    /// reject writes; unmarked fields pass this modifier check. Union writes
    /// check every available modifier and require agreeing visibility through
    /// `member_privacy`. These diagnostics do not change the projected type.
    fn check_field_write_modifier(
        &mut self,
        object_ty: TypeId,
        name: Symbol,
        span: radix_lexer::Span,
    ) {
        let peeled = self
            .types
            .peel_access_marker(self.resolve_inferred_type(object_ty))
            .1;
        let vector_receiver = self.normalize_applied_alias(peeled);
        if let Type::Vector(_, width) = self.types.get(vector_receiver)
            && crate::literal_vector_width(*width, self.types).is_some_and(|n| (1..=4).contains(&n))
            && self.interner.is_some_and(|i| {
                let spelling = i.resolve(name);
                (1..=4).contains(&spelling.len())
                    && spelling
                        .bytes()
                        .all(|c| matches!(c, b'x' | b'y' | b'z' | b'w'))
            })
        {
            self.immutable_assignment_with_args(
                radix_diagnostics::DiagnosticId::AssignmentToConstField,
                span,
                &[("field", self.member_display_name(name))],
            );
            return;
        }
        if matches!(self.types.get(peeled), Type::Record(_)) {
            self.immutable_assignment_with_args(
                radix_diagnostics::DiagnosticId::AssignmentToConstField,
                span,
                &[("field", self.member_display_name(name))],
            );
            return;
        }
        if self.check_rational_member_assign(peeled, name, span) {
            return;
        }
        if let Type::Point(space_ref) = self.types.get(peeled).clone()
            && let Some(spec) = self.types.resolve_space_binder_spec(&space_ref)
            && spec.op == radix_syntax::SpaceBinderOp::Sum
            && self
                .interner
                .is_some_and(|i| matches!(i.resolve(name), "base" | "member"))
        {
            self.immutable_assignment_with_args(
                radix_diagnostics::DiagnosticId::SpacePointCoordinateImmutable,
                span,
                &[("axis", self.member_display_name(name))],
            );
            return;
        }
        if let Type::Point(space_ref) = self.types.get(peeled).clone()
            && (self
                .types
                .resolve_space_ref_domain(&space_ref)
                .ok()
                .flatten()
                .or_else(|| self.types.space_ref_base_domain(&space_ref).cloned())
                .is_some_and(|domain| domain.axis(name).is_some())
                || self.space_ref_dependent_axis_ty(&space_ref, name).is_some())
        {
            self.immutable_assignment_with_args(
                radix_diagnostics::DiagnosticId::SpacePointCoordinateImmutable,
                span,
                &[("axis", self.member_display_name(name))],
            );
            return;
        }
        if let Some(members) = self.union_members_of(object_ty) {
            // A write through the overlap reaches every member's field, so each
            // one that declares a modifier must declare `varia`.
            let not_varia = members
                .iter()
                .filter(|member| {
                    self.declared_field_modifier(**member, name)
                        .is_some_and(|modifier| modifier != radix_syntax::FieldModifier::Mut)
                })
                .map(|member| self.display_union_constituent(*member))
                .collect::<Vec<_>>();
            self.check_union_write_visibility(&members, name, span);
            if !not_varia.is_empty() {
                self.immutable_assignment_with_args(
                    radix_diagnostics::DiagnosticId::UnionMemberNotMut,
                    span,
                    &[
                        ("member", self.member_display_name(name)),
                        ("members", not_varia.join(", ")),
                    ],
                );
            }
            return;
        }
        match self.declared_field_modifier(object_ty, name) {
            Some(radix_syntax::FieldModifier::Let) => {
                self.immutable_assignment_with_args(
                    radix_diagnostics::DiagnosticId::AssignmentToConstField,
                    span,
                    &[("field", self.member_display_name(name))],
                );
            }
            // A `const` member is a compile-time constant of the type: no
            // store reaches it, through the type name, `self` or an instance.
            Some(radix_syntax::FieldModifier::Const) => {
                self.immutable_assignment_with_args(
                    radix_diagnostics::DiagnosticId::AssignmentToConstMember,
                    span,
                    &[("field", self.member_display_name(name))],
                );
            }
            _ => {}
        }
    }

    /// Read a nominal field's authored modifier through a peeled access marker.
    /// `None` covers both an unmarked field and a missing/non-struct field; it
    /// must not be interpreted as proof that the field exists.
    fn declared_field_modifier(
        &self,
        ty: TypeId,
        name: Symbol,
    ) -> Option<radix_syntax::FieldModifier> {
        let peeled = self
            .types
            .peel_access_marker(self.resolve_inferred_type(ty))
            .1;
        let struct_def = self.struct_def_from_type(peeled)?;
        self.nominals
            .structs
            .get(&struct_def)?
            .fields
            .get(&name)?
            .modifier
    }

    /// Compute bracket-result typing from already-checked receiver and index types.
    ///
    /// Both IDs and the diagnostic spans must come from the active analysis.
    /// Peels the receiver's access marker. Lists and vectors return their element,
    /// maps/ledgers unify against the key and return the value, and tensors check
    /// scalar/list index shape before returning the element. List range reads
    /// yield an unbounded list. Text scalar reads yield `ascii<1>`, ASCII reads
    /// yield `littera`, and byte reads yield `numerus<u8>`; ranges retain text or
    /// byte-container results. Unbounded text scalar reads can append a warning.
    ///
    /// Union/`ignotum` receivers accept integer indexing with an unknown result;
    /// an inference-hole receiver produces a fresh element hole without solving
    /// the receiver's collection shape.
    ///
    /// This method cannot inspect literal bounds or tuple positions, perform
    /// syntax-specific slice rewrites, or annotate operand HIR. Use `check_index`
    /// for ordinary syntax and its additional bounds/lane checks.
    ///
    /// # Diagnostics
    ///
    /// Invalid indices often diagnose but keep the element type for recovery;
    /// unsupported receivers return `error_type`. Tuple position selection
    /// requires the expression-aware caller and returns `error_type` here,
    /// silently when the supplied index type is integer. Invalid text indexing
    /// can still return a scalar type; unbounded text warnings are non-fatal.
    pub fn check_index_from_type(
        &mut self,
        object_ty: TypeId,
        idx_ty: TypeId,
        object_span: radix_lexer::Span,
        index_span: radix_lexer::Span,
    ) -> TypeId {
        let object_ty = self
            .types
            .peel_access_marker(self.resolve_inferred_type(object_ty))
            .1;
        let resolved = self.resolve_inferred_type(object_ty);
        let resolved_kind = self.types.get(resolved).clone();
        if let Type::Field {
            domain,
            element,
            layout,
        } = resolved_kind
        {
            return self
                .check_field_key_from_type(&domain, element, layout, None, idx_ty, index_span);
        }
        // Text and ASCII share admissible index types, not scalar result types.
        // Range reads instead return a text substring for both receiver families.
        if matches!(
            resolved_kind,
            Type::Primitive(Primitive::String | Primitive::Ascii)
                | Type::BoundedString { .. }
                | Type::BoundedAscii { .. }
        ) {
            let valid_index = self.is_text_index_type(idx_ty);
            if !valid_index {
                self.invalid_operand_types(
                    radix_diagnostics::DiagnosticId::StringIndexMustBeIntOrRange,
                    index_span,
                );
            }
            if self.is_range_index(idx_ty) {
                return if matches!(
                    resolved_kind,
                    Type::Primitive(Primitive::Ascii) | Type::BoundedAscii { .. }
                ) {
                    self.types.primitive(Primitive::Ascii)
                } else {
                    self.types.primitive(Primitive::String)
                };
            }
            if valid_index && matches!(&resolved_kind, Type::Primitive(Primitive::String)) {
                // Potentially expensive unbounded scalar access is a warning,
                // not a refusal: keep its result type available to later checks.
                self.errors.push(SemanticError::from_id(
                    radix_diagnostics::DiagnosticId::UnboundedStringIndex,
                    SemanticErrorKind::Warning(WarningKind::UnboundedTextusIndex),
                    index_span,
                ));
            }
            // Scalar indexing on text yields `string[1]` and on ASCII yields `ascii[1]`.
            // This phase selects types, not runtime traps.
            return if matches!(
                resolved_kind,
                Type::Primitive(Primitive::Ascii) | Type::BoundedAscii { .. }
            ) {
                self.ascii_one_type()
            } else {
                self.string_one_type()
            };
        }
        // WHY: bytes[i] is one byte (`numerus<u8>`), O(1). bytes[lo‥hi] is a
        // half-open window that stays `octeti`. Do not reuse the text return
        // (`ascii` / substring). Bounded `octeti<N>` keeps the same live-byte
        // scalar return; spare `len..N` is not a readable index.
        if matches!(
            resolved_kind,
            Type::Primitive(Primitive::Bytes) | Type::BoundedBytes { .. }
        ) {
            if !self.is_text_index_type(idx_ty) {
                self.invalid_operand_types(
                    radix_diagnostics::DiagnosticId::BytesIndexMustBeIntOrRange,
                    index_span,
                );
            }
            if self.is_range_index(idx_ty) {
                return self.types.primitive(Primitive::Bytes);
            }
            return self.byte_element_type();
        }
        // A list range is a new list, so bounded input does not retain capacity
        // in the result. Tensor/vector syntax-specific slices route elsewhere
        // before reaching this generic window check.
        if self.is_range_index(idx_ty) {
            match &resolved_kind {
                Type::Array(elem)
                | Type::BoundedArray { element: elem, .. }
                | Type::RangedArray { element: elem, .. } => {
                    if !self.is_text_index_type(idx_ty) {
                        self.invalid_operand_types(
                            radix_diagnostics::DiagnosticId::ArrayIndexMustBeInt,
                            index_span,
                        );
                    }
                    return self.types.array(*elem);
                }
                Type::Tensor(..)
                | Type::Vector(..)
                | Type::Tuple(_)
                | Type::Primitive(_)
                | Type::Pages { .. } => {
                    self.invalid_operand_types(
                        radix_diagnostics::DiagnosticId::WindowRequiresList,
                        object_span,
                    );
                    return self.error_type;
                }
                _ if self.words_key_of(object_ty).is_some()
                    || self.pages_key_of(object_ty).is_some() =>
                {
                    self.invalid_operand_types(
                        radix_diagnostics::DiagnosticId::WindowRequiresList,
                        object_span,
                    );
                    return self.error_type;
                }
                _ => {}
            }
        }
        if let Type::Tensor(elem, shape) | Type::Matrix(elem, shape) = resolved_kind {
            return self.check_tensor_bracket_index(elem, shape, idx_ty, index_span);
        }
        if let Type::Space(def_id) = resolved_kind {
            if !self.is_integer(idx_ty) {
                self.invalid_operand_types(
                    radix_diagnostics::DiagnosticId::ArrayIndexMustBeInt,
                    index_span,
                );
            }
            // Host wide space decoding uses an unbounded intermediate even when the
            // source index has a fixed width. Ensure that carrier is interned for MIR.
            if self
                .types
                .space_domain(def_id)
                .and_then(|domain| domain.capacity(self.types).ok().flatten())
                .is_some_and(|capacity| {
                    capacity > radix_types::space_count::SpaceCount::from(i64::MAX as u128)
                })
            {
                self.types
                    .sized_numeric(Primitive::Int, radix_types::NumericWidth::Inf);
            }
            if self.types.space_mapping(def_id).is_some()
                || self.types.space_relation(def_id).is_some()
                || self
                    .types
                    .space_binder(def_id)
                    .is_some_and(|spec| spec.op == radix_syntax::SpaceBinderOp::Product)
            {
                self.types
                    .sized_numeric(Primitive::Int, radix_types::NumericWidth::Inf);
            }
            return self.types.point(radix_types::SpaceRef::Named(def_id));
        }
        // Lane reads return the element, not an option, even at parametric
        // widths. Literal bounds are checked by expression-aware callers.
        if let Type::Vector(elem, _) = resolved_kind {
            if !self.is_integer(idx_ty) {
                self.invalid_operand_types(
                    radix_diagnostics::DiagnosticId::ArrayIndexMustBeInt,
                    index_span,
                );
            }
            return elem;
        }
        if self.words_key_of(object_ty).is_some() {
            if !self.is_integer(idx_ty) {
                self.invalid_operand_types(
                    radix_diagnostics::DiagnosticId::ArrayIndexMustBeInt,
                    index_span,
                );
            }
            return self.types.bits(radix_types::BitsWidth::B32);
        }
        if self.pages_key_of(object_ty).is_some() {
            if !self.is_integer(idx_ty) {
                self.invalid_operand_types(
                    radix_diagnostics::DiagnosticId::ArrayIndexMustBeInt,
                    index_span,
                );
            }
            return self.types.page_block_carrier();
        }
        let kind = match resolved_kind {
            Type::Array(elem)
            | Type::BoundedArray { element: elem, .. }
            | Type::RangedArray { element: elem, .. } => Some((Some(elem), None, None)),
            Type::Map(key, value) | Type::Ledger(key, value) => {
                Some((None, Some(key), Some(value)))
            }
            Type::Tuple(_elements) => {
                // Without the expression there is no position to select. Do not
                // guess an element; an integer index gets only the error type,
                // while a wrong index type also receives a diagnostic here.
                if !self.is_integer(idx_ty) {
                    self.invalid_operand_types(
                        radix_diagnostics::DiagnosticId::ArrayIndexMustBeInt,
                        index_span,
                    );
                }
                return self.error_type;
            }
            Type::Union(_) => Some((Some(self.types.primitive(Primitive::Unknown)), None, None)),
            Type::Primitive(Primitive::Unknown) => {
                Some((Some(self.types.primitive(Primitive::Unknown)), None, None))
            }
            Type::Infer(_) => Some((Some(self.fresh_infer()), None, None)),
            _ => None,
        };

        match kind {
            Some((Some(elem), None, None)) => {
                if !self.is_integer(idx_ty) {
                    self.invalid_operand_types(
                        radix_diagnostics::DiagnosticId::ArrayIndexMustBeInt,
                        index_span,
                    );
                }
                elem
            }
            Some((None, Some(key), Some(value))) => {
                self.unify_assign_issue(
                    idx_ty,
                    key,
                    index_span,
                    radix_diagnostics::DiagnosticId::MapIndexTypeMismatch,
                );
                value
            }
            _ => {
                self.invalid_operand_types(
                    radix_diagnostics::DiagnosticId::IndexingRequiresArrayOrMap,
                    object_span,
                );
                self.error_type
            }
        }
    }
    /// Admit integer scalars, integer-bounded ranges, or unions entirely of
    /// integer types. A union of ranges is not accepted by this predicate.
    fn is_text_index_type(&mut self, idx_ty: TypeId) -> bool {
        if self.is_integer(idx_ty) {
            return true;
        }

        match self.types.get(self.resolve_inferred_type(idx_ty)).clone() {
            Type::Range(bound, _) => self.is_integer(bound),
            Type::Union(types) => types.into_iter().all(|ty| self.is_integer(ty)),
            _ => false,
        }
    }

    /// Recognize a directly resolved range type, not a union containing ranges.
    /// The receiver decides whether that range is a window, a slice, or invalid.
    fn is_range_index(&mut self, idx_ty: TypeId) -> bool {
        matches!(
            self.types.get(self.resolve_inferred_type(idx_ty)),
            Type::Range(..)
        )
    }
    /// Validate a tensor bracket index and return the element type `T`.
    ///
    /// Accepts integer-list indices; a scalar integer is rejected only when the
    /// resolved rank is known and not one. Decimal scalars have a distinct issue.
    /// Returns `elem` even after an invalid index so later checking can recover;
    /// no bounds check is emitted or performed here. Literal bounds and
    /// syntax-specific slot/range handling belong to `tensor_index`, while
    /// `.accipe` is a separate method rule. An unresolved shape does not
    /// establish any scalar rank.
    /// The ordinary expression read can return a window; place writes and
    /// optional-chain segments still use the element-index rules.
    fn check_leading_axis_window(&mut self, receiver: TypeId, index: TypeId) -> Option<TypeId> {
        let Type::Tensor(elem, shape) = *self.types.get(receiver) else {
            return None;
        };
        let index = self.resolve_inferred_type(index);
        if !self.is_index_scalar(index) {
            return None;
        }
        let shape = self.resolve_index(shape);
        let crate::IndexExpr::Tuple(dims) = self.types.get_index(shape) else {
            return None;
        };
        if dims.len() < 2 {
            return None;
        }
        let tail = crate::IndexExpr::Tuple(dims[1..].to_vec());
        let tail = self.types.intern_index(tail);
        Some(self.types.tensor_with_shape(elem, tail))
    }

    fn check_tensor_bracket_index(
        &mut self,
        elem: TypeId,
        shape: crate::index::IndexId,
        idx_ty: TypeId,
        index_span: radix_lexer::Span,
    ) -> TypeId {
        let resolved_idx = self.resolve_inferred_type(idx_ty);
        // Distinguishing decimal scalars gives a targeted diagnostic rather
        // than conflating them with an entirely unsupported index shape.
        if crate::numeric_width::is_decimal_index_scalar(self.types, resolved_idx) {
            self.invalid_operand_types(
                radix_diagnostics::DiagnosticId::TensorBracketIndexDecimalRejected,
                index_span,
            );
        } else if crate::tensor_bracket::is_bracket_index_list_type(self.types, resolved_idx) {
            if !crate::numeric_width::is_integer_index_vector(self.types, resolved_idx) {
                self.invalid_operand_types(
                    radix_diagnostics::DiagnosticId::TensorIndexVectorIntegerElements,
                    index_span,
                );
            }
        } else if self.is_index_scalar(resolved_idx) {
            // This element-index path requires rank one for scalar coordinates.
            // An unresolved shape does not produce a rank diagnostic here.
            if let Some(rank) = self.static_tensor_rank(shape)
                && rank != 1
            {
                self.invalid_operand_types(
                    radix_diagnostics::DiagnosticId::TensorScalarIndexRank,
                    index_span,
                );
            }
        } else {
            self.invalid_operand_types(
                radix_diagnostics::DiagnosticId::TensorBracketIndexIntegerOrList,
                index_span,
            );
        }
        elem
    }

    /// Return a resolved tuple shape's length, even if individual extents remain
    /// unknown. `None` means the shape has not resolved to a tuple.
    fn static_tensor_rank(&mut self, shape: crate::index::IndexId) -> Option<usize> {
        let resolved = self.resolve_index(shape);
        match self.types.get_index(resolved) {
            crate::index::IndexExpr::Tuple(dims) => Some(dims.len()),
            _ => None,
        }
    }
    /// Resolve a field read from a receiver type already checked by the caller.
    ///
    /// Uses the checker's declaration/import metadata and canonical field
    /// symbol, checking visibility before projection. Supports nominal and
    /// variant fields, common enum fields, map/ledger values, record fields, and
    /// the built-in message field. Union receivers require a common field with
    /// agreeing types. Optional receivers require chaining and are diagnosed.
    ///
    /// May intern optional, substituted, or reference-view types. Does not check
    /// or annotate a receiver expression, recognize namespace/static-field syntax,
    /// or consult field-path refinements; `check_field` owns those entry rules.
    ///
    /// # Diagnostics
    ///
    /// Missing fields and unsupported concrete receivers append diagnostics and
    /// return `error_type`; existing errors and unresolved types can return that
    /// sentinel silently to avoid cascades. A visibility diagnostic can accompany
    /// a non-error field type, so a result is not proof of permitted access.
    pub fn check_field_from_type(
        &mut self,
        object_ty: TypeId,
        name: Symbol,
        span: radix_lexer::Span,
    ) -> TypeId {
        self.check_field_access_from_type(object_ty, name, span, MemberAccess::Read)
    }

    /// Check read/write visibility for every reached nominal receiver, then
    /// compute the field type. Visibility errors accumulate but do not prevent
    /// projection; the returned type alone cannot establish access permission.
    pub(super) fn check_field_access_from_type(
        &mut self,
        object_ty: TypeId,
        name: Symbol,
        span: radix_lexer::Span,
        access: MemberAccess,
    ) -> TypeId {
        if access == MemberAccess::Write {
            let resolved = self.resolve_inferred_type(object_ty);
            let (_, payload) = self.types.peel_access_marker(resolved);
            if let Type::Point(space_ref) = self.types.get(payload).clone()
                && let Ok(Some(domain)) = self.types.resolve_space_ref_domain(&space_ref)
                && domain.method(name).is_some()
            {
                self.error_id_with_args(
                    SemanticErrorKind::AssignmentTargetInvalid,
                    radix_diagnostics::DiagnosticId::SpaceMethodNotWritableField,
                    span,
                    &[("method", self.member_display_name(name))],
                );
                return self.error_type;
            }
        }
        self.check_field_visibility(object_ty, name, access, span);
        self.field_type_from_type(object_ty, name, span)
    }

    /// Project by receiver shape after visibility checking, retaining specialized
    /// nominal behavior before falling back to structural and union rules.
    fn field_type_from_type(
        &mut self,
        object_ty: TypeId,
        name: Symbol,
        span: radix_lexer::Span,
    ) -> TypeId {
        let resolved = self.resolve_inferred_type(object_ty);
        // Access markers describe the binding view, not optionality. Test the
        // payload so a reference view does not bypass the chain requirement.
        let (_, payload) = self.types.peel_access_marker(resolved);
        if matches!(self.types.get(payload), Type::Option(_)) {
            self.undefined_member(
                radix_diagnostics::DiagnosticId::OptionalReceiverRequiresChain,
                span,
            );
            return self.error_type;
        }
        let vector_receiver = self.normalize_applied_alias(payload);
        if let Type::Vector(elem, width) = self.types.get(vector_receiver).clone()
            && let Some(interner) = self.interner
        {
            let spelling = interner.resolve(name);
            if (1..=4).contains(&spelling.len())
                && spelling
                    .bytes()
                    .all(|c| matches!(c, b'x' | b'y' | b'z' | b'w'))
                && let Some(n) = crate::literal_vector_width(width, self.types)
                && (1..=4).contains(&n)
            {
                let invalid = spelling.bytes().any(|c| match c {
                    b'x' => 0, b'y' => 1, b'z' => 2, _ => 3,
                } >= n);
                let len = spelling.len();
                if invalid {
                    self.invalid_operand_types(
                        radix_diagnostics::DiagnosticId::VectorCoordinateOutOfRange,
                        span,
                    );
                    return self.error_type;
                }
                if len == 1 {
                    return elem;
                }
                let result_width = self.types.intern_index(IndexExpr::Literal(len as u64));
                return self.types.vector_with_width(elem, result_width);
            }
        }
        if let Some(field_ty) = self.variant_field_from_type(object_ty, name) {
            return self.project_ref_view(object_ty, field_ty);
        }
        if let Some(struct_def) = self.struct_def_from_type(object_ty) {
            if let Some(info) = self.nominals.structs.get(&struct_def)
                && let Some(field) = info.fields.get(&name).copied()
            {
                if let Some(payload_ty) =
                    self.scrinium_payload_field_type(object_ty, struct_def, name)
                {
                    return payload_ty;
                }
                // Field declarations use generic parameters. Substitute receiver
                // witnesses before adding optionality or a reference view.
                let field_ty = self.applied_field_type(object_ty, struct_def, field.ty);
                if field.optional {
                    let optional_ty = self.types.option(field_ty);
                    return self.project_ref_view(object_ty, optional_ty);
                }
                return self.project_ref_view(object_ty, field_ty);
            }
            self.undefined_member(radix_diagnostics::DiagnosticId::UnknownStructField, span);
            return self.error_type;
        }
        if let Some(enum_def) = self.enum_def_from_type(object_ty) {
            if let Some(field) = self.resolver.commune_field(enum_def, name) {
                return self.project_ref_view(object_ty, field.ty);
            }
            if !self.resolver.commune_fields(enum_def).is_empty() {
                self.undefined_member(radix_diagnostics::DiagnosticId::UnknownUnionField, span);
                return self.error_type;
            }
        }
        if let Some(field_ty) = self.nuntius_field_type(object_ty, name) {
            return field_ty;
        }
        if let Type::Map(_, value_ty) | Type::Ledger(_, value_ty) = self.types.get(resolved) {
            return *value_ty;
        }
        if let Type::Complex(component) = *self.types.get(resolved) {
            return self.check_complex_member(component, name, span);
        }
        if matches!(self.types.get(resolved), Type::Rational) {
            return self.check_rational_member(name, span);
        }
        if matches!(self.types.get(resolved), Type::Record(_)) {
            match self.lookup_named_projection(resolved, name) {
                super::projection_lookup::ProjectionLookup::Resolved(proj) => {
                    return proj.value_ty;
                }
                super::projection_lookup::ProjectionLookup::Absent
                | super::projection_lookup::ProjectionLookup::Ambiguous(_) => {
                    self.error_id(
                        SemanticErrorKind::VariableUndefined,
                        radix_diagnostics::DiagnosticId::UnknownRecordField,
                        span,
                    );
                    return self.error_type;
                }
            }
        }
        if matches!(self.types.get(resolved), Type::Tuple(_)) {
            self.undefined_member(
                radix_diagnostics::DiagnosticId::SemanticUnknownTupleElementLabel,
                span,
            );
            return self.error_type;
        }
        if let Type::Point(space_ref) = self.types.get(payload).clone()
            && let Some(spec) = self.types.resolve_space_binder_spec(&space_ref).cloned()
        {
            return self.project_dependent_binder_field(&spec, None, name, span);
        }
        if let Type::Point(space_ref) = self.types.get(payload).clone() {
            if let super::projection_lookup::ProjectionLookup::Resolved(proj) =
                self.lookup_named_projection(payload, name)
            {
                return self.project_ref_view(object_ty, proj.value_ty);
            }
            if let Some(domain) = self
                .types
                .resolve_space_ref_domain(&space_ref)
                .ok()
                .flatten()
                .or_else(|| self.types.space_ref_base_domain(&space_ref).cloned())
            {
                if let Some(axis) = domain.axis(name) {
                    return self.project_ref_view(object_ty, axis.ty);
                }
                if domain.method(name).is_none() {
                    let space_label = self.space_def_display_name(domain.space_def_id);
                    self.undefined_member_with_args(
                        radix_diagnostics::DiagnosticId::SpacePointUnknownAxis,
                        span,
                        &[
                            ("spatium", space_label),
                            ("axis", self.member_display_name(name)),
                        ],
                    );
                    return self.error_type;
                }
            } else if let Some((_, axis_ty)) = self.space_ref_dependent_axis_ty(&space_ref, name) {
                return self.project_ref_view(object_ty, axis_ty);
            }
        }
        // A union field is useful only when every constituent exposes it with
        // an agreeing type. Attribute failure to the disagreeing constituents
        // instead of returning an unchecked unknown type.
        if let Some(members) = self.union_members_of(object_ty) {
            return self.check_union_field_from_type(&members, name, span);
        }
        self.report_fieldless_type_access(object_ty, name, span);
        self.error_type
    }

    /// Probe a nominal field for field-path narrowing without diagnostics.
    ///
    /// `None` means no ordinary struct field can be projected, not failed source
    /// validation. Does not check visibility or the special `scrinium.data`
    /// rule; successful probes still substitute generics, wrap optional fields,
    /// project reference views, and may intern types. Full access validation
    /// must use the ordinary field checker.
    pub(super) fn try_genus_field_type(
        &mut self,
        object_ty: TypeId,
        name: Symbol,
    ) -> Option<TypeId> {
        let resolved = self.resolve_inferred_type(object_ty);
        if matches!(self.types.get(resolved), Type::Option(_)) {
            return None;
        }
        let (_, peeled) = self.types.peel_access_marker(resolved);
        let peeled = self.resolve_inferred_type(peeled);
        if let Type::Record(fields) = self.types.get(peeled) {
            let field_ty = fields.get(&name).copied()?;
            return Some(self.project_ref_view(object_ty, field_ty));
        }
        let struct_def = self.struct_def_from_type(object_ty)?;
        let field = self
            .nominals
            .structs
            .get(&struct_def)?
            .fields
            .get(&name)
            .copied()?;
        let field_ty = self.applied_field_type(object_ty, struct_def, field.ty);
        let field_ty = if field.optional {
            self.types.option(field_ty)
        } else {
            field_ty
        };
        Some(self.project_ref_view(object_ty, field_ty))
    }

    /// The `.nuntius` built-in field read: `textus`, `ignotum`, and the
    /// built-in fault family unions expose the message text as a field. Shared
    /// by the ordinary and union field rules. Without an interner the special
    /// name cannot be recognized, so this probe returns `None` just as for a
    /// nonmatching receiver/name.
    fn nuntius_field_type(&self, receiver_ty: TypeId, name: Symbol) -> Option<TypeId> {
        let resolved = self.resolve_inferred_type(receiver_ty);
        let message_carrier = match self.types.get(resolved) {
            Type::Primitive(Primitive::String | Primitive::Unknown) => true,
            Type::Enum(def) => self.is_builtin_fault_family(*def),
            _ => false,
        };
        if !message_carrier {
            return None;
        }
        if self
            .interner
            .is_none_or(|interner| interner.resolve(name) != "nuntius")
        {
            return None;
        }
        Some(self.types.primitive(Primitive::String))
    }

    /// Whether `def` is one of the implicit-prelude built-in fault unions.
    ///
    /// Registration marks these definitions as builtin; the name check keeps a
    /// user declaration that reuses a family spelling (registration skipped it)
    /// out. Without an interner the family spelling cannot be read.
    fn is_builtin_fault_family(&self, def: DefId) -> bool {
        if !def.is_builtin() {
            return false;
        }
        let Some(interner) = self.interner else {
            return false;
        };
        self.resolver.get_symbol(def).is_some_and(|symbol| {
            radix_runtime_contract::fault_codes::is_builtin_family(interner.resolve(symbol.name))
        })
    }

    /// Named diagnostic for a field access on a type that has no such field.
    ///
    /// This is the final fall-through of `field_type_from_type`: the
    /// receiver is a built-in or otherwise fieldless type (`1.nonsense`,
    /// `"a".length`, `xs.length`). Built-in types expose methods, not fields.
    /// Two exceptions are hard-coded earlier in the function and never reach
    /// here: `.nuntius` on `textus`/`ignotum` and dot-key lookup on map types.
    /// A receiver that is already an error, an unsolved hole, or an unsubstituted
    /// parameter stays silent so the first error is not cascaded.
    fn report_fieldless_type_access(
        &mut self,
        object_ty: TypeId,
        name: Symbol,
        span: radix_lexer::Span,
    ) {
        let resolved = self.resolve_inferred_type(object_ty);
        let receiver = self.types.get(resolved).clone();
        if matches!(
            receiver,
            Type::Error
                | Type::Infer(_)
                | Type::InferUnion(_)
                | Type::MarkerHole { .. }
                | Type::Param(_)
        ) {
            return;
        }
        let member = self.member_display_name(name);
        let is_length = member == "length"
            || radix_intrinsics::IntrinsicId::from_canonical_key(&member)
                == Some(radix_intrinsics::IntrinsicId::Length);
        let sequence_receiver = matches!(
            receiver,
            Type::Primitive(Primitive::String | Primitive::Ascii)
                | Type::BoundedString { .. }
                | Type::BoundedAscii { .. }
                | Type::Array(_)
                | Type::BoundedArray { .. }
                | Type::RangedArray { .. }
        );
        if is_length && sequence_receiver {
            self.undefined_member(radix_diagnostics::DiagnosticId::LengthIsMethod, span);
            return;
        }
        let type_name = self.display_union_constituent(resolved);
        self.undefined_member_with_args(
            radix_diagnostics::DiagnosticId::TypeHasNoField,
            span,
            &[("member", member), ("type", type_name)],
        );
    }

    /// Require a field on every union constituent with agreeing member types.
    ///
    /// Missing members produce `union_member_not_common` before type agreement
    /// is considered; disagreement produces `union_member_differs`. Both name
    /// constituent details and return the error type. An empty member list
    /// returns that sentinel silently. Agreement uses alias-transparent type
    /// equality, not a common-type join or inference unification. The first
    /// projected type is returned unchanged when all constituents agree.
    /// Visibility was checked by the caller; projection details come from
    /// `union_constituent_field_type`.
    fn check_union_field_from_type(
        &mut self,
        members: &[TypeId],
        name: Symbol,
        span: radix_lexer::Span,
    ) -> TypeId {
        let mut lacking: Vec<String> = Vec::new();
        let mut found: Vec<(TypeId, TypeId)> = Vec::new();
        for member in members {
            match self.union_constituent_field_type(*member, name) {
                Some(field_ty) => found.push((*member, field_ty)),
                None => lacking.push(self.display_union_constituent(*member)),
            }
        }
        if !lacking.is_empty() {
            self.undefined_member_with_args(
                radix_diagnostics::DiagnosticId::UnionMemberNotCommon,
                span,
                &[
                    ("member", self.member_display_name(name)),
                    ("lacking", lacking.join(", ")),
                ],
            );
            return self.error_type;
        }
        let Some(&(_, common)) = found.first() else {
            return self.error_type;
        };
        if found
            .iter()
            .all(|(_, field_ty)| self.member_type_equals(common, *field_ty))
        {
            return common;
        }
        let detail = found
            .iter()
            .map(|(member, field_ty)| {
                format!(
                    "`{}` in {}",
                    self.format_union_constituent_type(*field_ty),
                    self.display_union_constituent(*member)
                )
            })
            .collect::<Vec<_>>()
            .join(", ");
        self.undefined_member_with_args(
            radix_diagnostics::DiagnosticId::UnionMemberDiffers,
            span,
            &[
                ("member", self.member_display_name(name)),
                ("detail", detail),
            ],
        );
        self.error_type
    }

    /// Project a field carried by one enum variant represented as a nominal
    /// `Type::Struct(variant_def)`. Variant payload metadata is collected in
    /// parallel tables because variants are values of their parent enum at
    /// construction sites, not standalone declarations in the struct table.
    /// Only a directly resolved struct is recognized; references are not peeled.
    /// Missing name/payload metadata or a non-variant receiver returns `None`
    /// without diagnostics, and no generic substitution is performed here.
    fn variant_field_from_type(&self, object_ty: TypeId, name: Symbol) -> Option<TypeId> {
        let resolved = self.resolve_inferred_type(object_ty);
        let Type::Struct(variant_def) = self.types.get(resolved) else {
            return None;
        };
        let field_index = self
            .variants
            .variant_field_names
            .get(variant_def)?
            .iter()
            .position(|field_name| *field_name == name)?;
        self.variants
            .variant_fields
            .get(variant_def)?
            .get(field_index)
            .copied()
    }

    /// Probe one constituent without diagnostics or visibility checks.
    ///
    /// `None` means no supported field was found. The struct arm substitutes
    /// applied arguments but returns the declared field type without the
    /// optional-field wrapping or reference projection of single-receiver access.
    /// Other arms consult variant, enum, built-in message, map, or record data.
    fn union_constituent_field_type(&mut self, member: TypeId, name: Symbol) -> Option<TypeId> {
        if let Some(field_ty) = self.variant_field_from_type(member, name) {
            return Some(field_ty);
        }
        if let Some(struct_def) = self.struct_def_from_type(member) {
            let field = self
                .nominals
                .structs
                .get(&struct_def)?
                .fields
                .get(&name)
                .copied()?;
            return Some(self.applied_field_type(member, struct_def, field.ty));
        }
        if let Some(enum_def) = self.enum_def_from_type(member) {
            if let Some(field) = self.resolver.commune_field(enum_def, name) {
                return Some(field.ty);
            }
        }
        if let Some(field_ty) = self.nuntius_field_type(member, name) {
            return Some(field_ty);
        }
        if let Type::Map(_, value_ty) | Type::Ledger(_, value_ty) =
            self.types.get(self.resolve_inferred_type(member))
        {
            return Some(*value_ty);
        }
        if let Type::Record(fields) = self.types.get(self.resolve_inferred_type(member)) {
            return fields.get(&name).copied();
        }
        None
    }

    /// Format a receiver for attribution diagnostics, preferring a resolved
    /// nominal name when the interner supplies a nonempty one. Otherwise uses
    /// the checker's type formatter. The owned string is presentation only,
    /// not a stable identity or a name suitable for semantic lookup.
    pub fn display_union_constituent(&self, member: TypeId) -> String {
        let resolved = self.resolve_inferred_type(member);
        match self.types.get(resolved) {
            Type::Struct(def_id) | Type::Interface(def_id) | Type::Enum(def_id) => self
                .resolver
                .get_symbol(*def_id)
                .and_then(|symbol| {
                    self.interner
                        .map(|interner| interner.resolve(symbol.name).to_owned())
                })
                .filter(|name| !name.is_empty())
                .unwrap_or_else(|| self.format_union_constituent_type(resolved)),
            _ => self.format_union_constituent_type(resolved),
        }
    }

    /// Substitute an applied generic nominal's arguments into a field type.
    ///
    /// `object_ty`, `struct_def`, and `field_ty` must identify the same nominal
    /// declaration and arena. Any access marker on `object_ty` is peeled before
    /// matching `Type::Applied`; non-applied receivers or absent bindings return
    /// `field_ty` unchanged. Type and size arguments bind their respective
    /// substitution maps, potentially interning a projected type. Argument
    /// arity/kind validation belongs to construction/type application.
    pub(super) fn applied_field_type(
        &mut self,
        object_ty: TypeId,
        struct_def: DefId,
        field_ty: TypeId,
    ) -> TypeId {
        let resolved = self.resolve_inferred_type(object_ty);
        let (_, resolved) = self.types.peel_access_marker(resolved);
        let Type::Applied(_, args) = self.types.get(resolved).clone() else {
            return field_ty;
        };
        let Some(params) = self.nominals.type_params_by_def.get(&struct_def) else {
            return field_ty;
        };
        let (mut vars, mut shape_vars, policy_vars) =
            applied_argument_bindings(params, &args, &self.policy_infer);
        if vars.is_empty() && shape_vars.is_empty() && policy_vars.is_empty() {
            return field_ty;
        }
        self.substitute_type_params_with_policies(
            field_ty,
            &mut vars,
            Some(&mut shape_vars),
            Some(&policy_vars),
        )
    }

    /// Instantiate an applied generic nominal's arguments into a method
    /// signature.
    ///
    /// Receiver type/size witnesses instantiate the nominal owner's parameters;
    /// a method's own generics keep their identity and shadow owner parameters
    /// of the same name. Access markers on the receiver are peeled first.
    /// Non-applied receivers or missing nominal/parameter metadata return the
    /// signature unchanged. The signature and witnesses must come from this
    /// checker; projected types can be interned, but the owned signature is not
    /// mutated through a declaration-table entry. Does not validate argument arity.
    pub(super) fn applied_method_signature(
        &mut self,
        receiver_ty: TypeId,
        sig: FuncSig,
    ) -> FuncSig {
        let resolved = self.resolve_inferred_type(receiver_ty);
        let (_, resolved) = self.types.peel_access_marker(resolved);
        let Type::Applied(_, args) = self.types.get(resolved).clone() else {
            return sig;
        };
        let Some(struct_def) = self.struct_def_from_type(receiver_ty) else {
            return sig;
        };
        let Some(params) = self.nominals.type_params_by_def.get(&struct_def).cloned() else {
            return sig;
        };
        let (mut vars, mut shape_vars, mut policy_vars) =
            applied_argument_bindings(&params, &args, &self.policy_infer);
        if vars.is_empty() && shape_vars.is_empty() && policy_vars.is_empty() {
            return sig;
        }
        // A method's own generic of the same name shadows the class's.
        for param in &sig.type_params {
            shape_vars.remove(&param.name);
            policy_vars.remove(&param.name);
            let identity = self.types.intern(Type::Param(param.name));
            vars.insert(param.name, identity);
        }
        self.substitute_func_sig_with_policies(
            &sig,
            &mut vars,
            Some(&mut shape_vars),
            Some(&policy_vars),
        )
    }

    /// Preserve a receiver's reference view on non-scalar fields. Scalar fields
    /// and fields already marked `ref` keep their own type; a non-ref receiver
    /// adds no wrapper. May intern the resulting access-marker type.
    fn project_ref_view(&mut self, object_ty: TypeId, field_ty: TypeId) -> TypeId {
        if !self.types.is_ref_view(object_ty) {
            return field_ty;
        }
        if self.types.is_scalar_for_access_marker(field_ty) || self.types.is_ref_view(field_ty) {
            return field_ty;
        }
        self.types.access_marker(AccessMarker::Ref, field_ty)
    }

    /// Apply the syntactic admission rule for an already-checked own-bind RHS.
    ///
    /// Allows the listed value-producing forms and `own`/`copy` paths. Unmarked
    /// paths remain for borrow analysis to prove last-use transfer. Rejects
    /// projections and reference views with shape-specific diagnostics, and
    /// other forms as shared values. A block delegates only to its tail, if any;
    /// an error expression is allowed here to avoid a redundant rejection.
    /// Does not itself prove freshness, consume a value, or rewrite HIR.
    pub(super) fn check_own_bind_rhs(&mut self, rhs: &HirExpression) {
        match &rhs.kind {
            HirExpressionKind::Literal(_)
            | HirExpressionKind::Empty
            | HirExpressionKind::Array(_)
            | HirExpressionKind::Struct(_, _)
            | HirExpressionKind::Tuple(_, _)
            | HirExpressionKind::PointConstruct { .. }
            | HirExpressionKind::Call(_, _, _, _)
            | HirExpressionKind::MethodCall(_, _, _, _, _)
            | HirExpressionKind::Gradient { .. }
            | HirExpressionKind::Binary(_, _, _)
            | HirExpressionKind::Unary(_, _)
            | HirExpressionKind::Closure(..)
            | HirExpressionKind::Range { .. }
            | HirExpressionKind::FormatCall(_, _)
            | HirExpressionKind::Conversion { .. }
            | HirExpressionKind::Ascribe { .. }
            | HirExpressionKind::ReadLine
            | HirExpressionKind::Route { .. }
            | HirExpressionKind::Comptime(_)
            | HirExpressionKind::TypeCheck { .. }
            | HirExpressionKind::Error => {}
            HirExpressionKind::Path(_) => match self.rhs_access_marker(rhs) {
                Some(AccessMarker::Own | AccessMarker::Copy) | None => {}
                Some(AccessMarker::Ref) => {
                    self.reject_own_bind(radix_diagnostics::DiagnosticId::RefIntoOwn, rhs.span);
                }
                Some(AccessMarker::Mut) => {
                    self.reject_own_bind(radix_diagnostics::DiagnosticId::MutIntoOwn, rhs.span);
                }
            },
            HirExpressionKind::Field(_, _) => {
                self.reject_own_bind(radix_diagnostics::DiagnosticId::FieldIntoOwn, rhs.span);
            }
            HirExpressionKind::Index(_, _) => {
                self.reject_own_bind(radix_diagnostics::DiagnosticId::IndexIntoOwn, rhs.span);
            }
            HirExpressionKind::Deref(_) => {
                self.reject_own_bind(radix_diagnostics::DiagnosticId::DerefIntoOwn, rhs.span);
            }
            HirExpressionKind::OptionalChain(_, _) | HirExpressionKind::NonNull(_, _) => {
                self.reject_own_bind(radix_diagnostics::DiagnosticId::ProjectionIntoOwn, rhs.span);
            }
            HirExpressionKind::Ref(_, _) => {
                self.reject_own_bind(radix_diagnostics::DiagnosticId::RefIntoOwn, rhs.span);
            }
            HirExpressionKind::Block(block) => {
                if let Some(expr) = &block.expr {
                    self.check_own_bind_rhs(expr);
                }
            }
            _ => self.reject_own_bind(radix_diagnostics::DiagnosticId::SharedIntoOwn, rhs.span),
        }
    }

    /// Prefer the expression's analyzed access marker; consult a path binding
    /// only when its type is absent. `None` means no marker was found, including
    /// an unmarked type or missing binding, not a proof of ownership.
    fn rhs_access_marker(&self, expr: &HirExpression) -> Option<AccessMarker> {
        if let Some(ty) = expr.ty {
            return self
                .types
                .peel_access_marker(self.resolve_inferred_type(ty))
                .0;
        }
        match &expr.kind {
            HirExpressionKind::Path(def_id) => self.lookup_binding(*def_id).and_then(|binding| {
                self.types
                    .peel_access_marker(self.resolve_inferred_type(binding.ty))
                    .0
            }),
            _ => None,
        }
    }

    /// The place a method call writes through. In `value!.method()` the
    /// receiver is the assertion `NonNull(value, Value)`; the place is
    /// `value`. Any other receiver is its own place. Removes only one value
    /// assertion layer, borrowing existing HIR without changing it.
    pub(super) fn method_receiver_place(receiver: &HirExpression) -> &HirExpression {
        match &receiver.kind {
            HirExpressionKind::NonNull(object, radix_hir::HirNonNullKind::Value) => object,
            _ => receiver,
        }
    }

    /// Recognize a reference view from an expression type or a binding root.
    /// Follows field, index, and dereference receivers when needed. False means
    /// this limited search found no ref view, not that the value is exclusively
    /// owned; optional/non-null chain shapes are not recursively peeled here.
    pub(super) fn expr_is_ref_view(&self, expr: &HirExpression) -> bool {
        if let Some(ty) = expr.ty
            && self.types.is_ref_view(self.resolve_inferred_type(ty))
        {
            return true;
        }
        match &expr.kind {
            HirExpressionKind::Field(object, _)
            | HirExpressionKind::Index(object, _)
            | HirExpressionKind::Deref(object) => self.expr_is_ref_view(object),
            HirExpressionKind::Path(def_id) => self
                .lookup_binding(*def_id)
                .is_some_and(|binding| self.types.is_ref_view(binding.ty)),
            _ => false,
        }
    }

    /// Checks a non-null chain segment after removing one optional layer from
    /// the receiver when present.
    ///
    /// Checks and annotates the receiver and segment operands through the
    /// active checker. A value assertion returns the inner type; member, index,
    /// and call segments use the corresponding already-typed rules. Only a
    /// directly resolved option is stripped, and the result is not rewrapped.
    /// Tuple selection and vector-lane checks are expression-aware exceptions.
    ///
    /// `span` anchors call-segment errors; member and index errors use their
    /// operand spans. Call segments have neither explicit type arguments nor an
    /// expected return type here; `call` owns argument and callee validation.
    ///
    /// # Diagnostics
    ///
    /// Diagnostics accumulate and the result can be `error_type`. This is a
    /// type-level assertion only: it does not insert runtime null checks or run
    /// all syntax-specific slice/bounds checks used by ordinary indexing.
    pub fn check_non_null(
        &mut self,
        object: &mut HirExpression,
        chain: &mut radix_hir::HirNonNullKind,
        span: radix_lexer::Span,
    ) -> TypeId {
        let object_ty = self.check_expr(object);
        let inner_ty = match self.types.get(self.resolve_inferred_type(object_ty)) {
            Type::Option(inner) => *inner,
            _ => object_ty,
        };

        match chain {
            radix_hir::HirNonNullKind::Value => inner_ty,
            radix_hir::HirNonNullKind::Member(name) => {
                self.check_field_from_type(inner_ty, *name, object.span)
            }
            radix_hir::HirNonNullKind::Index(index) => {
                if let Some(element) = self.check_tuple_receiver_index(inner_ty, object.span, index)
                {
                    return element;
                }
                let idx_ty = self.check_expr_allowing_direct_intervallum_step(index);
                let result = self.check_index_from_type(inner_ty, idx_ty, object.span, index.span);
                super::tensor_index::check_vector_lane_index(self, inner_ty, index);
                result
            }
            radix_hir::HirNonNullKind::Call(args) => {
                self.check_call_from_type(inner_ty, &[], args, span)
            }
        }
    }

    /// Checks an optional chain segment and wraps the access result in `optio`.
    ///
    /// Checks the receiver once and annotates segment operands, stripping one
    /// directly resolved option before the member/index/call rule. A `nihil`
    /// member receiver uses `ignotum` as the segment result. A non-optional
    /// receiver is also admitted; existing option results are not nested.
    ///
    /// `span` anchors call-segment errors, while member and index checks use
    /// operand spans. Like `check_non_null`, call segments supply no expected
    /// return type or explicit type arguments.
    ///
    /// # Diagnostics
    ///
    /// Appends diagnostics from segment checking and may return an option of
    /// `error_type`. Does not insert runtime checks or run every syntax-specific
    /// slice/bounds rule of ordinary indexing. The returned type does not by
    /// itself establish that the segment was valid.
    pub fn check_optional_chain(
        &mut self,
        object: &mut HirExpression,
        chain: &mut radix_hir::HirOptionalChainKind,
        span: radix_lexer::Span,
    ) -> TypeId {
        let object_ty = self.check_expr(object);
        let object_resolved = self.resolve_inferred_type(object_ty);

        let inner_ty = match self.types.get(object_resolved) {
            Type::Option(inner) => *inner,
            _ => object_ty,
        };

        let result = match chain {
            radix_hir::HirOptionalChainKind::Member(name) => {
                if matches!(
                    self.types.get(self.resolve_inferred_type(inner_ty)),
                    Type::Primitive(Primitive::None)
                ) {
                    self.types.primitive(Primitive::Unknown)
                } else {
                    self.check_field_from_type(inner_ty, *name, object.span)
                }
            }
            radix_hir::HirOptionalChainKind::Index(index) => {
                if let Some(element) = self.check_tuple_receiver_index(inner_ty, object.span, index)
                {
                    element
                } else {
                    let idx_ty = self.check_expr_allowing_direct_intervallum_step(index);
                    let result =
                        self.check_index_from_type(inner_ty, idx_ty, object.span, index.span);
                    super::tensor_index::check_vector_lane_index(self, inner_ty, index);
                    result
                }
            }
            radix_hir::HirOptionalChainKind::Call(args) => {
                self.check_call_from_type(inner_ty, &[], args, span)
            }
        };

        if matches!(
            self.types.get(self.resolve_inferred_type(result)),
            Type::Option(_)
        ) {
            result
        } else {
            self.types.option(result)
        }
    }
    /// Check ordinary bracket syntax, including expression-dependent projections.
    ///
    /// Checks the receiver before selecting tuple positions, tensor/matrix slot
    /// lists, register-vector slices, or the generic index rule. Composite map
    /// keys may rewrite `index` from an array to a typed tuple. Other child
    /// checking can annotate or elaborate operands and constrain inference.
    /// An unresolved shifted tensor view is rejected after checking the index.
    ///
    /// The receiver and index must be HIR from the active analysis. Runtime
    /// bounds checks and the enclosing node's type/index-proof annotation are
    /// not installed by this method: `expr` records the read proof afterward.
    ///
    /// # Diagnostics
    ///
    /// Returns the result type (possibly `error_type`) and appends index, bounds,
    /// or lane diagnostics/warnings. The final generic route adds static bounds
    /// and kernel-index checks; specialized routes return through their own
    /// helpers. A static bounds error need not replace the element result type.
    pub fn check_index(&mut self, object: &mut HirExpression, index: &mut HirExpression) -> TypeId {
        let slice_receiver = matches!(
            &object.kind,
            HirExpressionKind::Path(def_id) if self.access_state.kernel_slice_bindings.contains(def_id)
        );
        let obj_ty = if let Some(ty) = self.space_value_source_type(object) {
            object.ty = Some(ty);
            ty
        } else if self.is_bound_family_call_expr(object) {
            self.with_bound_space_source(|tc| tc.check_expr(object))
        } else {
            self.with_kernel_slice_receiver(slice_receiver, |tc| tc.check_expr(object))
        };
        if let Type::Space(id) = self.types.get(obj_ty).clone()
            && !self.check_dependent_space_host_admission(id, object.span)
        {
            self.check_expr(index);
            return self.error_type;
        }
        if let Type::Space(id) = self.types.get(obj_ty).clone()
            && self.types.space_mapping(id).is_some()
            && !self.require_mapping_operation(id, object.span)
        {
            self.check_expr(index);
            return self.error_type;
        }
        if let Type::Space(id) = self.types.get(obj_ty).clone()
            && self.types.space_relation(id).is_some()
            && !self.require_relation_operation(id, object.span)
        {
            self.check_expr(index);
            return self.error_type;
        }
        if let Type::Space(id) = self.types.get(obj_ty).clone()
            && let Some(spec) = self.types.space_binder(id)
        {
            let allowed = self.host_bound_space_supported()
                && match spec.op {
                    radix_syntax::SpaceBinderOp::Product => true,
                    radix_syntax::SpaceBinderOp::Sum => spec.sum_point_member_space().is_some(),
                };
            if !allowed {
                self.check_expr(index);
                self.error_id(
                    SemanticErrorKind::TypeMismatch,
                    radix_diagnostics::DiagnosticId::SpaceBinderLiveUnsupported,
                    object.span,
                );
                return self.error_type;
            }
        }
        if self
            .tensor_policy
            .tensor_edge_policies
            .shifted_expressions
            .contains(&object.id)
        {
            self.check_expr(index);
            self.invalid_operand_types(
                radix_diagnostics::DiagnosticId::TensorEdgeViewRequiresResolution,
                object.span,
            );
            return self.error_type;
        }
        if let Some(element) = self.check_tuple_receiver_index(obj_ty, object.span, index) {
            return element;
        }
        let resolved = self.resolve_inferred_type(obj_ty);
        // WHY: a bracket range on a tensor is a sliced tensor, not a list
        // window, so it routes to the tensor range checker before the
        // composite-key path (a range is never a tuple key) and before the
        // window decline in `check_index_from_type`.
        let (_, payload) = self.types.peel_access_marker(resolved);
        if let Type::Field {
            domain,
            element,
            layout,
        } = self.types.get(payload).clone()
        {
            let idx_ty = self.check_expr_allowing_direct_intervallum_step(index);
            return self.check_field_key_from_type(
                &domain,
                element,
                layout,
                Some(index),
                idx_ty,
                index.span,
            );
        }
        if let Type::Tensor(elem, shape) = self.types.get(payload).clone() {
            if matches!(index.kind, HirExpressionKind::Range { .. }) {
                return super::tensor_index::check_tensor_bracket_range_index(
                    self, obj_ty, elem, shape, index,
                );
            }
            if matches!(index.kind, HirExpressionKind::Array(_)) {
                return super::tensor_index::check_tensor_bracket_slot_list_index(
                    self, obj_ty, elem, shape, index,
                );
            }
        }
        if let Type::Matrix(elem, shape) = self.types.get(payload).clone()
            && let HirExpressionKind::Array(elements) = &index.kind
            && elements.iter().any(|element| {
                matches!(
                    element,
                    HirArrayElement::Spread(_) | HirArrayElement::Infer(_)
                ) || matches!(
                    element,
                    HirArrayElement::Expr(expr)
                        if matches!(expr.kind, HirExpressionKind::Range { ..})
                )
            })
        {
            return super::tensor_index::check_matrix_bracket_slot_list_index(
                self, obj_ty, elem, shape, index,
            );
        }
        // A register-vector range stays a vector with width derived from literal
        // bounds, so it must precede the generic list-window rejection.
        if let Type::Vector(elem, width) = self.types.get(payload).clone()
            && matches!(index.kind, HirExpressionKind::Range { .. })
        {
            return super::tensor_index::check_vector_bracket_range_index(self, elem, width, index);
        }
        let idx_ty = match self.check_tuple_key_bracket(resolved, index) {
            Some(ty) => ty,
            None if matches!(self.types.get(payload), Type::Space(_))
                && matches!(
                    index.kind,
                    HirExpressionKind::Literal(HirLiteral::Int(_) | HirLiteral::BigInt(_))
                )
                && matches!(self.types.get(payload), Type::Space(id) if self.types.space_domain(*id)
                    .and_then(|domain| domain.capacity(self.types).ok().flatten())
                    .is_some_and(|capacity| capacity > radix_types::space_count::SpaceCount::from(i64::MAX as u128))) =>
            {
                let inf = self
                    .types
                    .sized_numeric(Primitive::Int, radix_types::NumericWidth::Inf);
                self.check_expr_with_expected(index, Some(inf))
            }
            None if matches!(self.types.get(payload), Type::Tensor(..))
                && matches!(
                    index.kind,
                    HirExpressionKind::Binary(..) | HirExpressionKind::Unary(..)
                ) =>
            {
                super::tensor_index::check_index_scalar_expr(self, index)
            }
            None => self.check_expr_allowing_direct_intervallum_step(index),
        };
        let mut result = self
            .check_leading_axis_window(payload, idx_ty)
            .unwrap_or_else(|| self.check_index_from_type(obj_ty, idx_ty, object.span, index.span));
        if matches!(
            self.types.get(payload),
            Type::Primitive(Primitive::String | Primitive::Ascii)
                | Type::BoundedString { .. }
                | Type::BoundedAscii { .. }
        ) && let HirExpressionKind::Range {
            start,
            end,
            step,
            kind,
            ..
        } = &index.kind
            && step
                .as_deref()
                .is_none_or(|s| super::integer_range::const_int_value(s) == Some(1))
        {
            result = self.text_range_result_type(payload, object, start, end, *kind);
        }
        super::tensor_index::reject_static_bounded_index_oob(self, obj_ty, index);
        super::tensor_index::reject_tensor_leading_index_oob(self, obj_ty, index);
        super::tensor_index::warn_unproven_kernel_index(self, obj_ty, index);
        super::tensor_index::check_vector_lane_index(self, obj_ty, index);
        self.reject_static_bytes_index_oob(object, index);
        result
    }

    fn field_space_display_name(&self, space: &radix_types::SpaceRef) -> String {
        if let Some(domain) = self
            .types
            .resolve_space_ref_domain_readonly(space)
            .ok()
            .flatten()
            .or_else(|| self.types.space_ref_base_domain(space).cloned())
        {
            return self.space_def_display_name(domain.space_def_id);
        }
        "space".to_owned()
    }

    /// Check a key expression indexing `field<field_domain, element, via layout>`.
    ///
    /// Requires a `point<key_domain>` key whose domain equals or is a proven subset
    /// of `field_domain`. Equal-sized unrelated domains, nested domain mismatches,
    /// invalid static membership, and unproved compatible key transport are all
    /// rejected before lowering can form a raw tensor offset.
    fn check_field_key_from_type(
        &mut self,
        field_domain: &radix_types::SpaceRef,
        element: TypeId,
        layout: radix_types::FieldLayout,
        index_expr: Option<&HirExpression>,
        idx_ty: TypeId,
        index_span: radix_lexer::Span,
    ) -> TypeId {
        let resolved_idx = self.peel_nominal_aliases(self.resolve_inferred_type(idx_ty));
        let (_, idx_payload) = self.types.peel_access_marker(resolved_idx);
        let idx_payload = self.peel_nominal_aliases(self.resolve_inferred_type(idx_payload));
        if matches!(self.types.get(idx_payload), Type::Error) {
            return self.error_type;
        }
        let field_label = self.field_space_display_name(field_domain);
        let Type::Point(key_domain) = self.types.get(idx_payload).clone() else {
            self.error_id_with_args(
                SemanticErrorKind::TypeMismatch,
                radix_diagnostics::DiagnosticId::FieldKeyMustBePoint,
                index_span,
                &[("spatium", field_label)],
            );
            return self.error_type;
        };
        let key_label = self.field_space_display_name(&key_domain);
        match self.types.prove_field_key_domain(&key_domain, field_domain) {
            Ok(()) => {
                // Ensure host helper types exist in the type table for MIR lowering
                // of compact and masked field accesses (`#4442`, `#4443`, `#4444`).
                if matches!(
                    layout,
                    radix_types::FieldLayout::Compact | radix_types::FieldLayout::Masked
                ) {
                    let int_ty = self.number_type();
                    let _ = self.types.array(int_ty);
                    if layout == radix_types::FieldLayout::Compact
                        && let Some(radix_types::CompactFieldElementKind::MappingPoint(mapping)) =
                            radix_types::compact_field_element_kind(self.types, element)
                    {
                        let _ = self
                            .types
                            .sized_numeric(Primitive::Int, mapping.carrier.numeric_width());
                        let _ = self.types.sized_numeric(Primitive::Int, NumericWidth::Inf);
                        let _ = self.types.primitive(Primitive::Bool);
                    }
                }
                if let Some(expr) = index_expr
                    && let Some(coords) = self.known_point_coords(expr)
                {
                    if self
                        .types
                        .check_space_point_membership_static(field_domain, &coords)
                        == Some(false)
                    {
                        self.error_id_with_args(
                            SemanticErrorKind::TypeMismatch,
                            radix_diagnostics::DiagnosticId::SpacePointExcludedByPredicate,
                            index_span,
                            &[("spatium", field_label)],
                        );
                        return self.error_type;
                    }
                    let concrete: Option<Vec<radix_types::SpaceAxisValue>> =
                        coords.into_iter().collect();
                    if let Some(concrete) = concrete {
                        match self.types.translate_field_coords(
                            &key_domain,
                            &concrete,
                            field_domain,
                            layout,
                        ) {
                            Ok(_)
                            | Err(
                                radix_types::FieldTranslateError::Decode(_)
                                | radix_types::FieldTranslateError::Specialize(_),
                            ) => {}
                            Err(radix_types::FieldTranslateError::InvalidMembership) => {
                                self.error_id_with_args(
                                    SemanticErrorKind::TypeMismatch,
                                    radix_diagnostics::DiagnosticId::SpacePointExcludedByPredicate,
                                    index_span,
                                    &[("spatium", field_label)],
                                );
                                return self.error_type;
                            }
                            Err(
                                radix_types::FieldTranslateError::IncompatibleDomain
                                | radix_types::FieldTranslateError::NestedDomainMismatch { .. },
                            ) => {
                                self.error_id_with_args(
                                    SemanticErrorKind::TypeMismatch,
                                    radix_diagnostics::DiagnosticId::FieldKeyDomainMismatch,
                                    index_span,
                                    &[("key", key_label), ("spatium", field_label)],
                                );
                                return self.error_type;
                            }
                            Err(radix_types::FieldTranslateError::UnprovedTransport) => {
                                self.error_id_with_args(
                                    SemanticErrorKind::TypeMismatch,
                                    radix_diagnostics::DiagnosticId::FieldKeyTransportUnproved,
                                    index_span,
                                    &[("key", key_label), ("spatium", field_label)],
                                );
                                return self.error_type;
                            }
                        }
                    }
                }
                element
            }
            Err(radix_types::FieldTranslateError::IncompatibleDomain) => {
                self.error_id_with_args(
                    SemanticErrorKind::TypeMismatch,
                    radix_diagnostics::DiagnosticId::FieldKeyDomainMismatch,
                    index_span,
                    &[("key", key_label), ("spatium", field_label)],
                );
                self.error_type
            }
            Err(radix_types::FieldTranslateError::UnprovedTransport) => {
                let excluded = index_expr
                    .and_then(|expr| self.known_point_coords(expr))
                    .is_some_and(|coords| {
                        self.types
                            .check_space_point_membership_static(field_domain, &coords)
                            == Some(false)
                    })
                    || self.types.classify_point_store(&key_domain, field_domain)
                        == radix_types::PointStoreCompatibility::ProvenViolation;
                if excluded {
                    self.error_id_with_args(
                        SemanticErrorKind::TypeMismatch,
                        radix_diagnostics::DiagnosticId::SpacePointExcludedByPredicate,
                        index_span,
                        &[("spatium", field_label)],
                    );
                } else {
                    self.error_id_with_args(
                        SemanticErrorKind::TypeMismatch,
                        radix_diagnostics::DiagnosticId::FieldKeyTransportUnproved,
                        index_span,
                        &[("key", key_label), ("spatium", field_label)],
                    );
                }
                self.error_type
            }
            Err(
                radix_types::FieldTranslateError::InvalidMembership
                | radix_types::FieldTranslateError::NestedDomainMismatch { .. }
                | radix_types::FieldTranslateError::Decode(_)
                | radix_types::FieldTranslateError::Specialize(_),
            ) => self.error_type,
        }
    }

    /// Record a checked domain-to-layout translation fact for a proven field
    /// index read or write (`#4441`).
    pub(super) fn record_field_access_fact(
        &mut self,
        expr_id: radix_hir::HirId,
        object: &HirExpression,
        index: &HirExpression,
        is_write: bool,
    ) {
        let Some(obj_ty) = object.ty else {
            return;
        };
        let Some(idx_ty) = index.ty else {
            return;
        };
        let obj_resolved = self.peel_nominal_aliases(self.resolve_inferred_type(obj_ty));
        let (_, obj_payload) = self.types.peel_access_marker(obj_resolved);
        let obj_payload = self.peel_nominal_aliases(self.resolve_inferred_type(obj_payload));
        let Type::Field {
            domain: field_domain,
            layout,
            ..
        } = self.types.get(obj_payload).clone()
        else {
            return;
        };
        let idx_resolved = self.peel_nominal_aliases(self.resolve_inferred_type(idx_ty));
        let (_, idx_payload) = self.types.peel_access_marker(idx_resolved);
        let idx_payload = self.peel_nominal_aliases(self.resolve_inferred_type(idx_payload));
        let Type::Point(key_domain) = self.types.get(idx_payload).clone() else {
            return;
        };
        if self
            .types
            .prove_field_key_domain(&key_domain, &field_domain)
            .is_err()
        {
            return;
        }
        let translated_address = self.known_point_coords(index).and_then(|coords| {
            let concrete: Vec<radix_types::SpaceAxisValue> =
                coords.into_iter().collect::<Option<_>>()?;
            self.types
                .translate_field_coords(&key_domain, &concrete, &field_domain, layout)
                .ok()
        });
        self.shape_obligations.field_accesses.insert(
            expr_id,
            radix_hir::shape_obligations::FieldAccessFact {
                key_domain,
                field_domain,
                layout,
                is_write,
                translated_address,
            },
        );
    }

    /// Composite-key lookup: on a `tabula<iuncta<K1, …, Kn>, V>`
    /// the bracket list is the key, so `m[[k1, …, kn]]` reads the entry for
    /// that `iuncta`. A plain list literal of exactly n elements becomes the
    /// tuple construction checked against the key type; any other index
    /// shape returns `None` without rewriting, leaving the ordinary map-index
    /// rule to report incompatibility. On recognition, checks against the key
    /// type, annotates `index.ty`, and returns `Some` even if checking diagnosed
    /// an error. Access markers on the map and aliases on the key are peeled.
    fn check_tuple_key_bracket(
        &mut self,
        object_ty: TypeId,
        index: &mut HirExpression,
    ) -> Option<TypeId> {
        let map_ty = self
            .types
            .peel_access_marker(self.resolve_inferred_type(object_ty))
            .1;
        let (Type::Map(key, _) | Type::Ledger(key, _)) = self.types.get(map_ty).clone() else {
            return None;
        };
        let mut peeled = key;
        while let Type::Alias(_, inner) = self.types.get(peeled) {
            peeled = *inner;
        }
        let Type::Tuple(parts) = self.types.get(peeled) else {
            return None;
        };
        let HirExpressionKind::Array(elements) = &mut index.kind else {
            return None;
        };
        if elements.len() != parts.len()
            || elements.iter().any(|element| {
                matches!(
                    element,
                    HirArrayElement::Spread(_) | HirArrayElement::Infer(_)
                )
            })
        {
            return None;
        }
        // Spreads and holes were excluded above, so every element is an expression.
        let items = std::mem::take(elements)
            .into_iter()
            .filter_map(|element| match element {
                HirArrayElement::Expr(expr) => Some(expr),
                HirArrayElement::Spread(_) | HirArrayElement::Infer(_) => None,
            })
            .collect();
        index.kind = HirExpressionKind::Tuple(items, None);
        let ty = self.check_expr_with_expected(index, Some(key));
        index.ty = Some(ty);
        Some(ty)
    }

    /// Index access on a tuple receiver, shared by `t[i]`, `t![i]` and `t?[i]`.
    ///
    /// Returns `None` when the receiver is not a tuple, leaving the ordinary
    /// index rule to the caller. A recognized tuple always checks its index and
    /// returns `Some`, including `Some(error_type)` after rejection. Only outer
    /// aliases/inference are resolved; receiver access markers are not peeled.
    /// `check_index_from_type` cannot resolve a tuple element on its own: the
    /// constant position is only available from the expression here.
    fn check_tuple_receiver_index(
        &mut self,
        receiver_ty: TypeId,
        object_span: radix_lexer::Span,
        index: &mut HirExpression,
    ) -> Option<TypeId> {
        let resolved = self.resolve_inferred_type(receiver_ty);
        let Type::Tuple(elements) = self.types.get(resolved).clone() else {
            return None;
        };
        let idx_ty = self.check_expr_allowing_direct_intervallum_step(index);
        if self.is_range_index(idx_ty) {
            self.invalid_operand_types(
                radix_diagnostics::DiagnosticId::WindowRequiresList,
                object_span,
            );
            return Some(self.error_type);
        }
        Some(self.check_tuple_index(&elements, index, index.span))
    }

    /// Resolve a `Type::Tuple` index access to the element at the given position.
    ///
    /// Only an unsigned integer literal HIR node is accepted; constant arithmetic
    /// is not evaluated here. Non-literals and out-of-bounds literals diagnose
    /// and return the error type. The caller has already checked the index.
    fn check_tuple_index(
        &mut self,
        elements: &[TypeId],
        index: &HirExpression,
        index_span: radix_lexer::Span,
    ) -> TypeId {
        let literal = if let HirExpressionKind::Literal(HirLiteral::Int(n)) = &index.kind {
            *n
        } else {
            self.invalid_operand_types(
                radix_diagnostics::DiagnosticId::TupleIndexMustBeConstant,
                index_span,
            );
            return self.error_type;
        };

        // An index too large for `usize` cannot index any real tuple.
        let const_idx = usize::try_from(literal).unwrap_or(usize::MAX);
        if const_idx >= elements.len() {
            self.error_id_with_args(
                SemanticErrorKind::TypeMismatch,
                radix_diagnostics::DiagnosticId::TupleIndexOutOfBounds,
                index_span,
                &[
                    ("index", literal.to_string()),
                    ("arity", elements.len().to_string()),
                    (
                        "max_index",
                        elements
                            .len()
                            .checked_sub(1)
                            .map_or_else(|| "none".to_owned(), |n| n.to_string()),
                    ),
                ],
            );
            return self.error_type;
        }

        elements[const_idx]
    }
    /// Check bracket access in assignment position.
    ///
    /// Checks receiver and index children, propagating write context through a
    /// field receiver, and permits composite-key rewriting. Tensor/matrix writes
    /// return the plain element even after index-shape diagnostics. Tuples need a
    /// literal position; list range writes are refused because windows are reads.
    /// This is not the ordinary read's slice/slot-list routing. The caller checks
    /// enclosing field modifiers and annotates the assignment target.
    fn check_index_lvalue(
        &mut self,
        object: &mut HirExpression,
        index: &mut HirExpression,
    ) -> TypeId {
        // `p.xs[0] ← …` writes through the field `xs`.
        let write_field = matches!(object.kind, HirExpressionKind::Field(..));
        let slice_receiver = matches!(
            &object.kind,
            HirExpressionKind::Path(def_id) if self.access_state.kernel_slice_bindings.contains(def_id)
        );
        let obj_ty = self.with_place_write(write_field, |tc| {
            tc.with_kernel_slice_receiver(slice_receiver, |tc| tc.check_expr(object))
        });
        // A scalar coordinate list on a tensor write takes the same slot
        // checking as a read. That keeps a computed index expression at the i64
        // index boundary instead of letting the ordinary array check widen it and
        // then refusing the widened list.
        let write_resolved = self
            .types
            .peel_access_marker(self.resolve_inferred_type(obj_ty))
            .1;
        let scalar_slot_list = matches!(&index.kind, HirExpressionKind::Array(elements)
        if elements.iter().all(|element| matches!(
            element,
            HirArrayElement::Expr(expr)
                if !matches!(expr.kind, HirExpressionKind::Range { .. })
        )));
        if scalar_slot_list {
            match self.types.get(write_resolved).clone() {
                Type::Tensor(elem, shape) => {
                    super::tensor_index::check_tensor_bracket_slot_list_index(
                        self, obj_ty, elem, shape, index,
                    );
                    super::tensor_index::check_kernel_slice_access(self, object, index);
                    return elem;
                }
                _ => {}
            }
        }
        let idx_ty = match self.check_tuple_key_bracket(obj_ty, index) {
            Some(ty) => ty,
            None if matches!(self.types.get(write_resolved), Type::Tensor(..))
                && matches!(
                    index.kind,
                    HirExpressionKind::Binary(..) | HirExpressionKind::Unary(..)
                ) =>
            {
                super::tensor_index::check_index_scalar_expr(self, index)
            }
            None => self.check_expr_allowing_direct_intervallum_step(index),
        };
        super::tensor_index::check_kernel_slice_access(self, object, index);
        // The access marker (`copy`, `own`, ...) is a binding fact: peel it so
        // a marked tensor takes the same element write as an unmarked one.
        let resolved = self
            .types
            .peel_access_marker(self.resolve_inferred_type(obj_ty))
            .1;
        if let Type::Field {
            domain,
            element,
            layout,
        } = self.types.get(resolved).clone()
        {
            return self.check_field_key_from_type(
                &domain,
                element,
                layout,
                Some(index),
                idx_ty,
                index.span,
            );
        }
        if let Type::Tensor(elem, shape) | Type::Matrix(elem, shape) =
            self.types.get(resolved).clone()
        {
            self.check_tensor_bracket_index(elem, shape, idx_ty, index.span);
            super::tensor_index::reject_static_bounded_index_oob(self, obj_ty, index);
            super::tensor_index::warn_unproven_kernel_index(self, obj_ty, index);
            return elem;
        }
        if let Type::Tuple(elements) = self.types.get(resolved).clone() {
            return self.check_tuple_index(&elements, index, index.span);
        }
        // A window is a read: a range index on a list write keeps the
        // integer-index refusal.
        if self.is_range_index(idx_ty)
            && matches!(
                self.types.get(resolved),
                Type::Array(_) | Type::BoundedArray { .. } | Type::RangedArray { .. }
            )
        {
            self.invalid_operand_types(
                radix_diagnostics::DiagnosticId::ArrayIndexMustBeInt,
                index.span,
            );
            return self.error_type;
        }
        let result = self.check_index_from_type(obj_ty, idx_ty, object.span, index.span);
        super::tensor_index::check_vector_lane_index(self, obj_ty, index);
        self.reject_static_bytes_index_oob(object, index);
        result
    }

    /// Reject a compile-time-provable out-of-range index on a byte-list literal.
    ///
    /// Requires a direct byte-list literal, a decodable payload in the interner,
    /// and literal integer endpoints recognized by `static_bytes_index_window`.
    /// Other shapes (including malformed payloads or unrepresentable positions)
    /// are silently left to other checks. A reversed or oversized recognized
    /// window appends a type-mismatch diagnostic without changing the result type.
    /// This does not prove arbitrary runtime indexing safe.
    fn reject_static_bytes_index_oob(&mut self, object: &HirExpression, index: &HirExpression) {
        let HirExpressionKind::Literal(HirLiteral::Bytes(sym)) = object.kind else {
            return;
        };
        let Some(raw) = self.interned_literal_payload(sym) else {
            return;
        };
        let Ok(bytes) = radix_lexer::byte_literal::decode_hex_bytes(raw) else {
            return;
        };
        let len = bytes.len();
        if let Some((start, end)) = static_bytes_index_window(index)
            && (start > end || end > len)
        {
            self.error_id(
                SemanticErrorKind::TypeMismatch,
                radix_diagnostics::DiagnosticId::BytesIndexOutOfBounds,
                index.span,
            );
        }
    }
    /// Type an ordinary field access, resolving namespace/static reads first.
    ///
    /// Consumes `place_write` to distinguish reads from assignment places,
    /// propagating it through nested field receivers only while checking them.
    /// Imported constant/variant metadata can resolve without checking the
    /// namespace as a value. A struct-name read outside its own members instead
    /// requires a static `const` field; instance reads of static fields reject.
    ///
    /// Otherwise checks/annotates the receiver and rejects unresolved tensor-edge
    /// views. Target-native imports allow an `ignotum` result, while a recorded
    /// field-path refinement may supply a type before ordinary projection.
    /// Appends access diagnostics but can retain a useful non-error type. The
    /// caller annotates the enclosing field node; this method does not create
    /// runtime reads or checks. `name` is the canonical field symbol in the
    /// checker's interner, not a spelling to resolve again.
    ///
    /// # Diagnostics
    ///
    /// Unknown, unavailable, incorrectly static/instance, and inaccessible members
    /// are diagnosed on the selected route. Namespace metadata and field facts
    /// return early and do not pass through ordinary visibility/projection checks.
    /// A namespace constant or variant hit can leave `object.ty` unannotated.
    pub fn check_field(&mut self, object: &mut HirExpression, name: Symbol) -> TypeId {
        let write = std::mem::take(&mut self.access_state.place_write);
        // Namespace const data members (`module.CONST`) are first-class value
        // references: resolve the const's remapped type from the installed
        // file interface, mirroring how the call path resolves namespace
        // functions. Type exports stay type-position-only; structs/enums/
        // aliases referenced as values keep their existing error path.
        if let HirExpressionKind::Path(module_def_id) = &object.kind
            && let Some(namespace) = self
                .resolver
                .get_symbol(*module_def_id)
                .map(|symbol| symbol.name)
        {
            if let Some(ty) = self
                .resolver
                .namespace_file_const_canonical(namespace, name)
            {
                return ty;
            }
            // A namespace function referenced as a value: an `@ nondum`
            // export is refused here, the same as a call through the namespace.
            if let Some(gates) = self
                .resolver
                .namespace_file_unavailable_canonical(namespace, name)
                .map(<[_]>::to_vec)
            {
                let qualified = self.qualified_function_name(namespace, name);
                if self.report_unavailable_function(&gates, qualified, object.span) {
                    return self.error_type;
                }
            }
            // Namespace function values carry the same remapped signature as namespace calls.
            // Resolving this before treating the module as an `ignotum` value lets the linked
            // package layer replace the field with its synthetic source definition.
            if let Some(signature) = self
                .resolver
                .namespace_file_function_canonical(namespace, name)
                .cloned()
            {
                return self.types.function(signature);
            }
            // Imported variants use the consumer's remapped enum identity,
            // rather than the exporting module's arena-local definition.
            if let Some((_, ty)) = self.resolver.namespace_file_variant(namespace, name) {
                return ty;
            }
        }
        // WHY: `ego` also lowers to `Path(genus)`, so inside the genus's own
        // members the path is ambiguous between the type name and the receiver
        // and keeps the receiver reading; everywhere else it is the type name.
        let type_name_def = match &object.kind {
            HirExpressionKind::Path(def)
                if self
                    .resolver
                    .get_symbol(*def)
                    .is_some_and(|symbol| symbol.kind == crate::SymbolKind::Struct) =>
            {
                Some(*def)
            }
            _ => None,
        };
        if !write
            && let Some(type_def) = type_name_def
            && self.access_state.member_owner != Some(type_def)
        {
            return self.check_static_field_read(object, type_def, name);
        }
        let nested_write = write && matches!(object.kind, HirExpressionKind::Field(..));
        let obj_ty = self.with_place_write(nested_write, |tc| tc.check_expr(object));
        // In a program bound to a target by a target-native import, member
        // access on an `ignotum` value is admitted unchecked: the target's own
        // compiler or runtime judges it.
        if !self.imports.trusted_imports.is_empty()
            && matches!(
                self.types.get(self.resolve_inferred_type(obj_ty)),
                Type::Primitive(Primitive::Unknown)
            )
        {
            return self.types.primitive(Primitive::Unknown);
        }
        if self
            .tensor_policy
            .tensor_edge_policies
            .shifted_expressions
            .contains(&object.id)
        {
            self.invalid_operand_types(
                radix_diagnostics::DiagnosticId::TensorEdgeViewRequiresResolution,
                object.span,
            );
            return self.error_type;
        }
        if !write
            && type_name_def.is_none()
            && self.declared_field_modifier(obj_ty, name)
                == Some(radix_syntax::FieldModifier::Const)
        {
            self.undefined_member_with_args(
                radix_diagnostics::DiagnosticId::StaticFieldReadThroughInstance,
                object.span,
                &[("field", self.member_display_name(name))],
            );
            return self.error_type;
        }
        let access = if write {
            MemberAccess::Write
        } else {
            MemberAccess::Read
        };
        // Branch facts are keyed by a root binding plus its field-name path,
        // not just by the final name. Consult them only after the namespace,
        // static-field, and tensor-edge rules. A hit returns before ordinary
        // field visibility/projection, and is never used for a write. The
        // persistent table holds the same key shape for facts a diverging
        // guard armed for the continuation.
        if !write && let Some((base, path)) = super::control::field_path_key(object) {
            let mut key_path = path;
            key_path.push(name);
            if !key_path.is_empty() {
                let key = (base, key_path);
                if let Some(&ty) = self
                    .flow
                    .field_facts
                    .get(&key)
                    .or_else(|| self.flow.persistent_field_facts.get(&key))
                {
                    return ty;
                }
            }
        }
        let resolved_obj = self.resolve_inferred_type(obj_ty);
        let (_, obj_payload) = self.types.peel_access_marker(resolved_obj);
        if let Type::Point(space_ref) = self.types.get(obj_payload).clone()
            && let Some(spec) = self.types.resolve_space_binder_spec(&space_ref).cloned()
        {
            if access == MemberAccess::Write {
                self.immutable_assignment_with_args(
                    radix_diagnostics::DiagnosticId::SpacePointCoordinateImmutable,
                    object.span,
                    &[("axis", self.member_display_name(name))],
                );
                return self.error_type;
            }
            let receiver_def = match object.kind {
                HirExpressionKind::Path(def_id)
                    if !self.lookup_binding(def_id).is_some_and(|b| b.mutable) =>
                {
                    Some(def_id)
                }
                _ => None,
            };
            return self.project_dependent_binder_field(&spec, receiver_def, name, object.span);
        }
        self.check_field_access_from_type(obj_ty, name, object.span, access)
    }

    /// Project the base tag (`.base`) or local fiber member (`.member`) of a
    /// tagged dependent sum point (`∑ t ∈ B { F(t) }`). Product/section points
    /// expose neither projection.
    fn project_dependent_binder_field(
        &mut self,
        spec: &radix_types::SpaceBinderSpec,
        receiver_def: Option<DefId>,
        name: Symbol,
        span: radix_lexer::Span,
    ) -> TypeId {
        let field_name = self.interner.map(|i| i.resolve(name)).unwrap_or("");
        if spec.op != radix_syntax::SpaceBinderOp::Sum {
            self.undefined_member_with_args(
                radix_diagnostics::DiagnosticId::SpacePointUnknownAxis,
                span,
                &[
                    ("spatium", "∏".to_owned()),
                    ("axis", self.member_display_name(name)),
                ],
            );
            return self.error_type;
        }
        match field_name {
            "base" => self.types.point(spec.domain.clone()),
            "member" => match &spec.body_fiber {
                Some(radix_types::SpaceBinderFiber::Constant(fiber_ref)) => {
                    self.types.point(fiber_ref.clone())
                }
                Some(radix_types::SpaceBinderFiber::ConstantDomain {
                    root_def_id,
                    generic_args,
                    domain,
                }) => {
                    let app_span = (span.start, span.end);
                    self.types.register_space_application(
                        app_span,
                        radix_types::SpaceApplicationWitness {
                            root_def_id: *root_def_id,
                            generic_args: generic_args.clone(),
                            value_args: Vec::new(),
                            dependent_value_args: Vec::new(),
                            constant_domain: Some(domain.clone()),
                        },
                    );
                    self.types.point(radix_types::SpaceRef::Apply {
                        base: Box::new(radix_types::SpaceRef::Named(*root_def_id)),
                        span: app_span,
                    })
                }
                Some(radix_types::SpaceBinderFiber::Family {
                    root_def_id,
                    generic_args,
                    binder_param_index,
                    ..
                }) => {
                    let Some(recv_def) = receiver_def else {
                        self.error_id(
                            SemanticErrorKind::TypeMismatch,
                            radix_diagnostics::DiagnosticId::SpaceFamilyWitnessMismatch,
                            span,
                        );
                        return self.error_type;
                    };
                    let app_span = (span.start, span.end);
                    let base_ty = self.types.point(spec.domain.clone());
                    self.types.register_space_application(
                        app_span,
                        radix_types::SpaceApplicationWitness {
                            root_def_id: *root_def_id,
                            generic_args: generic_args.clone(),
                            value_args: vec![radix_types::SpaceWitnessArg {
                                def_id: recv_def,
                                ty: base_ty,
                            }],
                            dependent_value_args: vec![*binder_param_index],
                            constant_domain: None,
                        },
                    );
                    self.types.point(radix_types::SpaceRef::Apply {
                        base: Box::new(radix_types::SpaceRef::Named(*root_def_id)),
                        span: app_span,
                    })
                }
                Some(radix_types::SpaceBinderFiber::Nested) | None => {
                    self.error_id(
                        SemanticErrorKind::TypeMismatch,
                        radix_diagnostics::DiagnosticId::SpaceBinderLiveUnsupported,
                        span,
                    );
                    self.error_type
                }
            },
            _ => {
                self.undefined_member_with_args(
                    radix_diagnostics::DiagnosticId::SpacePointUnknownAxis,
                    span,
                    &[
                        ("spatium", "∑".to_owned()),
                        ("axis", self.member_display_name(name)),
                    ],
                );
                self.error_type
            }
        }
    }

    /// Type a read through a genus name (`Tab.Z`): only a `const` member is
    /// readable there, and its type is the declared field type. Unknown or
    /// instance-only fields return the error sentinel with a named diagnostic;
    /// a visibility failure can still return the declared type for recovery.
    fn check_static_field_read(
        &mut self,
        object: &mut HirExpression,
        type_def: DefId,
        name: Symbol,
    ) -> TypeId {
        let object_ty = self.check_expr(object);
        let span = object.span;
        let Some(field) = self
            .nominals
            .structs
            .get(&type_def)
            .and_then(|info| info.fields.get(&name))
            .copied()
        else {
            self.undefined_member(radix_diagnostics::DiagnosticId::UnknownStructField, span);
            return self.error_type;
        };
        if field.modifier != Some(radix_syntax::FieldModifier::Const) {
            self.undefined_member_with_args(
                radix_diagnostics::DiagnosticId::InstanceFieldReadThroughType,
                span,
                &[("field", self.member_display_name(name))],
            );
            return self.error_type;
        }
        self.check_field_visibility(object_ty, name, MemberAccess::Read, span);
        field.ty
    }

    /// Specialize built-in `scrinium.data` to its first applied type witness.
    /// A bare scrinium yields `valor`; wrong names, absent metadata/interner,
    /// or a size witness yield `None` so ordinary field projection can proceed.
    fn scrinium_payload_field_type(
        &self,
        object_ty: TypeId,
        struct_def: DefId,
        name: Symbol,
    ) -> Option<TypeId> {
        if Some(struct_def) != self.resolver.builtin_scrinium_def_id() {
            return None;
        }
        if self
            .interner
            .is_none_or(|interner| interner.resolve(name) != "data")
        {
            return None;
        }
        match self.types.get(self.resolve_inferred_type(object_ty)) {
            Type::Applied(_, args) => args.first().and_then(|arg| match arg {
                radix_types::AppliedArg::Type(id) => Some(*id),
                radix_types::AppliedArg::Size(_) | radix_types::AppliedArg::Policy(_) => None,
            }),
            Type::Struct(_) => Some(self.types.primitive(Primitive::Value)),
            _ => None,
        }
    }

    /// Use the kernel coordinate carrier (`numerus<i32>`) for size-name reads
    /// inside kernels, and ordinary `numerus` elsewhere. This selects a value
    /// type only; the separate lvalue rule refuses writes to size parameters.
    fn size_value_type(&mut self) -> TypeId {
        if self.body.posture.is_nucleum_entry() {
            self.width_type(radix_types::NumericWidth::I32)
        } else {
            self.types.primitive(Primitive::Int)
        }
    }

    /// Converts a resolved definition path into the value type visible at an
    /// expression site.
    ///
    /// `def_id` must be the resolved identity from this checker's environment;
    /// `span` locates any unavailable/unknown-name diagnostic. Active bindings,
    /// constants, and function signatures take precedence over resolver fallback.
    /// Variants use the parent enum type; struct/interface names retain nominal
    /// types for the surrounding access/call rules to interpret.
    ///
    /// Module namespaces and imported receivers deliberately produce `ignotum`
    /// for qualified lookup, not a certificate that a module is a runtime value.
    /// Size parameters produce read-only integer values, using the kernel
    /// coordinate carrier inside kernels. Resolver-provided value types may be
    /// cached as bindings, and function/nominal types may be interned.
    ///
    /// # Diagnostics
    ///
    /// Unavailable functions, selective type-only imports used as values, and
    /// unknown definitions append diagnostics and return `error_type`. Availability
    /// is checked before active bindings or cached signatures, so value references
    /// cannot bypass a function's gate. This method does not annotate a path node;
    /// expression dispatch owns that.
    pub fn check_path(&mut self, def_id: DefId, span: radix_lexer::Span) -> TypeId {
        // A kernel range slice is an alias with no value of its own: only the
        // receiver position of an element access may name it.
        if self.access_state.kernel_slice_bindings.contains(&def_id)
            && !self.access_state.allow_kernel_slice_receiver
        {
            self.error_id_with_args(
                SemanticErrorKind::TypeMismatch,
                radix_diagnostics::DiagnosticId::KernelSliceUnprovenTypeMismatch,
                span,
                &[("slot", "binding used as a value".to_owned())],
            );
        }
        // Any use of an `@ nondum` function — call target or value — is refused.
        if self.report_unavailable_path(def_id, span) {
            return self.error_type;
        }

        if let Some(binding) = self.lookup_binding(def_id) {
            super::flow_range_probe::observe(self, def_id);
            return binding.ty;
        }

        if let Some(ty) = self.const_values.consts.get(&def_id) {
            return *ty;
        }

        if let Some(sig) = self.callables.functions.get(&def_id) {
            return self.types.function(sig.clone());
        }

        if let Some(parent) = self.variants.variant_parent.get(&def_id).copied() {
            if self
                .variants
                .variant_field_names
                .get(&def_id)
                .is_some_and(|fields| !fields.is_empty())
            {
                self.invalid_operand_types_with_args(
                    radix_diagnostics::DiagnosticId::PayloadVariantRequiresConstructor,
                    span,
                    &[("issue", "payload_variant_requires_constructor".to_owned())],
                );
                return self.error_type;
            }
            return self.types.intern(Type::Enum(parent));
        }

        // One get_symbol probe; branch on kind / ty without re-hashing DefId.
        if let Some(symbol) = self.resolver.get_symbol(def_id) {
            match symbol.kind {
                crate::SymbolKind::Struct => {
                    return self.types.intern(Type::Struct(def_id));
                }
                crate::SymbolKind::Interface => {
                    return self.types.intern(Type::Interface(def_id));
                }
                crate::SymbolKind::Module => {
                    return self.types.primitive(Primitive::Unknown);
                }
                // Reading an extent does not grant write access; assignment
                // rejects the same resolver kind in `check_lvalue`.
                crate::SymbolKind::IndexParam => return self.size_value_type(),
                _ => {}
            }

            if self.imports.import_receivers.contains(&def_id) {
                return self.types.primitive(Primitive::Unknown);
            }

            // Resolver-stored types remain available when no lexical binding shadows them.
            if let Some(ty) = symbol.ty {
                self.insert_binding(def_id, ty);
                return ty;
            }
        } else if self.imports.import_receivers.contains(&def_id) {
            return self.types.primitive(Primitive::Unknown);
        }

        // Function-local size parameters can lack resolver symbols, so the
        // active lexical definition set is a separate read-only fallback.
        if self.fn_scope.size_params.defs().contains(&def_id) {
            return self.size_value_type();
        }

        // Distinguish a known type-only import from a genuinely unknown value.
        let issue = if self.resolver.selective_import_type(def_id).is_some() {
            radix_diagnostics::DiagnosticId::NameNotValue
        } else {
            radix_diagnostics::DiagnosticId::UnknownIdentifier
        };
        self.error_id(SemanticErrorKind::VariableUndefined, issue, span);
        self.error_type
    }
}

/// Partition applied witnesses into type and size substitutions by parameter name.
/// The lists are zipped, so an arity mismatch leaves the tail unbound rather
/// than diagnosing it here. The caller must have checked application validity;
/// this helper uses each argument's kind, not a separate parameter-sort table.
fn applied_argument_bindings(
    params: &[Symbol],
    args: &[radix_types::AppliedArg],
    policy_infer: &radix_types::policy_inference::PolicyInference,
) -> (
    FxHashMap<Symbol, TypeId>,
    FxHashMap<Symbol, crate::index::IndexId>,
    FxHashMap<Symbol, radix_types::GenericPolicyArg>,
) {
    let mut vars = FxHashMap::default();
    let mut shape_vars = FxHashMap::default();
    let mut policy_vars = FxHashMap::default();
    for (param, arg) in params.iter().zip(args.iter()) {
        match arg {
            radix_types::AppliedArg::Type(witness) => {
                vars.insert(*param, *witness);
            }
            radix_types::AppliedArg::Size(witness) => {
                shape_vars.insert(*param, *witness);
            }
            radix_types::AppliedArg::Policy(policy) => {
                let resolved = match *policy {
                    radix_types::GenericPolicyArg::Infer(var) => {
                        policy_infer.witness(var).unwrap_or(*policy)
                    }
                    other => other,
                };
                policy_vars.insert(*param, resolved);
            }
        }
    }
    (vars, shape_vars, policy_vars)
}

/// Exclusive `[start, end)` window for a constant bytes index, when both
/// endpoints (or the scalar index) are integer literals.
///
/// A scalar `i` is the window `[i, i+1)`. Exclusive `lo‥hi` is `[lo, hi)`.
/// Inclusive `lo…hi` is `[lo, hi+1)`. `None` means the index is not a
/// recognized literal integer window, including conversion or endpoint overflow.
/// This is a best-effort static probe, not constant-expression evaluation.
fn static_bytes_index_window(index: &HirExpression) -> Option<(usize, usize)> {
    match &index.kind {
        HirExpressionKind::Literal(HirLiteral::Int(n)) => {
            let start = usize::try_from(*n).ok()?;
            let end = start.checked_add(1)?;
            Some((start, end))
        }
        HirExpressionKind::Range {
            start, end, kind, ..
        } => {
            let HirExpressionKind::Literal(HirLiteral::Int(start)) = start.kind else {
                return None;
            };
            let HirExpressionKind::Literal(HirLiteral::Int(end)) = end.kind else {
                return None;
            };
            let start = usize::try_from(start).ok()?;
            let end = usize::try_from(end).ok()?;
            let end = match kind {
                radix_hir::HirRangeKind::Exclusive => end,
                radix_hir::HirRangeKind::Inclusive => end.checked_add(1)?,
            };
            Some((start, end))
        }
        _ => None,
    }
}
