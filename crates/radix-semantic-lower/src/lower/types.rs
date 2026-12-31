//! Parsed type syntax to semantic types during AST-to-HIR lowering.
//!
//! These `Lowerer` methods consume `TypeExpr`/`GenericArgExpr`/`ShapeExpr` nodes using the
//! current resolver, lexical generic/local scopes, locale pack, interner, and type/index arenas.
//! Syntax symbols and resolver metadata must describe the same lowering run; callers establish
//! those scopes before entering these methods. Returned `TypeId`s and `IndexId`s belong to that
//! same table; declaration and expression lowerers store them in HIR. Optional authored-form capture
//! also records source spellings and child witnesses in the presentation sidecar. Resolution's own
//! syntax-to-type path lives in `passes::resolve`; type compatibility, inference solving, and
//! operation legality live in `passes::typecheck`, not here.
//!
//! Builtin and locale-bound names are tried before user type lookup. User heads resolve to
//! type-bearing definitions, with generic declaration metadata directing type versus size
//! arguments and local defaults. Nullable unions remove `nihil`, sort/deduplicate the remaining
//! members by semantic equality, and wrap the result in `Option`. Access markers wrap the base
//! before the parser nullable flag is applied. Generic argument order and matrix row/column order
//! remain positional; tensor shape terms share the index arena rather than becoming type arguments.
//!
//! Callers establish the active lexical and signature contexts before lowering. Authored capture
//! is non-nesting and records a witness for each supplied site; it does not make those sites unique
//! or prove types are solved. A returned carrier can still contain inference holes or error children:
//! consumers must retain diagnostics, not interpret an arena ID as proof of successful analysis.
//! This module mutates arenas, inference/synthetic counters, presentation, and the lowerer's
//! diagnostic buffer, not files or processes. Invalid forms generally record diagnostics and
//! recover with error types, unspecified indices, or partial carriers; helper `Result`/`Option`
//! failures follow the local caller's policy and are not transactional. The outer lowering
//! coordinator returns HIR and diagnostics together; the semantic coordinator in `lib.rs` stops
//! a run with recorded lowering errors before typechecking.

use super::Lowerer;
use crate::{
    CollectionKind, FuncSig, IndexExpr, IndexId, InferVar, ParamType, Primitive,
    SemanticGenericParamDefault, SemanticParamMode, Type, TypeId,
};
use handroll::FxHashMap;
use radix_diagnostics::DiagnosticArg;
use radix_syntax::{
    GenericArgExpr, GenericParamKind, Ident, RangeBoundExpr, RangeKind, ShapeExpr, TypeExpr,
    TypeExprKind,
};
use radix_types::{
    AppliedArg, BuiltinTensorEdgePolicy, BuiltinTypeHead, IntPolicy, TensorFamilyKind,
    compose_index_affine_constant, divide_index_exact, evaluate_index_dimension,
};

/// Recovery message for an unsupported primary expression inside a spelled size lift.
const FIGURA_LIFT_PRIMARY_MSG: &str =
    "size lift extent expects a natural literal, a name, or a parenthesized expression";

/// Adapt parser-ambiguous bare names to type syntax; size/range arguments cannot be adapted.
///
/// The synthesized name has long form and no modifiers or positional label. This helper does
/// not resolve the name, so width-marker consumers can still recognize reserved spellings.
fn generic_type_expr(arg: &GenericArgExpr) -> Option<TypeExpr> {
    match arg {
        GenericArgExpr::Type(ty) => Some(ty.clone()),
        GenericArgExpr::Name(name) => Some(TypeExpr {
            nullable: false,
            mode: None,
            kind: TypeExprKind::Named(name.clone(), Vec::new()),
            builtin_head: None,
            span: name.span,
            form: radix_syntax::TypeFormLevel::LONG,
            iuncta_label: None,
        }),
        GenericArgExpr::Size(_)
        | GenericArgExpr::Range(_)
        | GenericArgExpr::Policy { .. }
        | GenericArgExpr::PolicyInfer { .. } => None,
    }
}

/// Adapt a whole argument list or return `None` at the first size/range argument.
///
/// Empty input succeeds with an empty vector; no diagnostics or interning occur here.
fn generic_type_exprs(params: &[GenericArgExpr]) -> Option<Vec<TypeExpr>> {
    params.iter().map(generic_type_expr).collect()
}

impl Lowerer<'_> {
    /// Lower an ordinary type occurrence into this lowerer's semantic type table.
    ///
    /// Supply syntax whose symbols belong to this lowerer's interner; its active lexical and
    /// resolver scopes determine name lookup. Returns an ID in its borrowed type table, possibly
    /// containing inference holes or error children; diagnostics accumulate in the lowerer rather
    /// than a `Result`. The current diagnostic span is updated during traversal, not restored.
    /// Nullable unions and access wrappers are normalized without checking type compatibility.
    ///
    /// Ordinary bindings retain scalar access-marker rejection. Parameter positions use
    /// `lower_parameter_type` so scalar `mut` markers can describe the parameter ABI;
    /// authored source sites use `lower_authored_type` to retain presentation. This entry does not
    /// start authored capture, but contributes child forms if a capture is already active.
    ///
    /// # Panics
    ///
    /// Panics if an accessed resolved type/index ID or symbol is out of bounds in the lowerer's
    /// companion arenas. Arena ownership is a caller invariant, not checked by this entry point.
    pub fn lower_type(&mut self, ty: &TypeExpr) -> TypeId {
        self.lower_type_with_context(ty, false, false, false)
    }

    /// Lower a parameter-slot type with scalar `mut` ABI markers admitted.
    ///
    /// `own`/`copy` are still rejected on scalars. This helper does not increment signature
    /// nesting or forbid inference holes; the carrying declaration establishes that context.
    /// Recovery and arena effects match `lower_type`.
    pub(super) fn lower_parameter_type(&mut self, ty: &TypeExpr) -> TypeId {
        self.lower_type_with_context(ty, true, false, false)
    }

    /// Lower an authored type occurrence and append its presentation witness at `site`.
    ///
    /// `site` identifies the owner and slot in the same HIR run; it is recorded without checking
    /// uniqueness. `allow_scalar_ref_mut` selects parameter-style scalar markers, while
    /// `signature_position` rejects a root `_`, standalone `∪`, or field-list hole. These flags
    /// do not set `signature_type_nesting`; declaration callers establish that extent context.
    ///
    /// Returns the same table-local type ID as ordinary lowering in that context, and appends one
    /// `radix_hir::HirAuthoredTypeUse`. Named heads retain spelled paths; semantic wrappers keep
    /// access/nullability separate from the authored base. Early failure still records a fallback
    /// semantic witness, possibly error-typed. Diagnostics, arenas, and counters change as for
    /// `lower_type`; synthesized occurrences need not use this presentation-recording entry.
    ///
    /// # Panics
    ///
    /// With debug assertions enabled, panics if an authored capture is already active. Nested
    /// source nodes use the existing frame stack rather than recursively opening another authored
    /// site. The caller must also supply valid table-local IDs and symbols through the lowerer's
    /// companion state; invalid arena/interner accesses can panic as in presentation-free lowering.
    pub fn lower_authored_type(
        &mut self,
        site: radix_hir::HirTypeSite,
        ty: &TypeExpr,
        allow_scalar_ref_mut: bool,
        signature_position: bool,
    ) -> TypeId {
        self.lower_authored_type_with_context(
            site,
            ty,
            allow_scalar_ref_mut,
            false,
            signature_position,
        )
    }

    /// Lower a local declaration type whose `copy` value marker is on a bracket
    /// index. Scalar-copy validity is deferred until typechecking knows whether
    /// the indexed receiver is text or another scalar-producing collection.
    pub(super) fn lower_authored_local_type(
        &mut self,
        site: radix_hir::HirTypeSite,
        ty: &TypeExpr,
        allow_scalar_copy: bool,
    ) -> TypeId {
        self.lower_authored_type_with_context(site, ty, false, allow_scalar_copy, false)
    }

    /// Lower an authored error-channel type, removing its presentation record
    /// when `inhabited_error_channel` erases an uninhabited `never` channel
    /// (including transparent aliases to `never`) so `authored_types` never
    /// retains an orphan `HirTypeSlot::Error` site for `err_ty: None`.
    pub(super) fn lower_authored_error_type(
        &mut self,
        owner: radix_hir::HirOwnerRef,
        ty: &TypeExpr,
    ) -> Option<TypeId> {
        let authored_before = self.presentation.authored_types.len();
        let lowered = self.lower_authored_type(
            radix_hir::HirTypeSite {
                owner,
                slot: radix_hir::HirTypeSlot::Error,
            },
            ty,
            false,
            true,
        );
        let inhabited = self.types.inhabited_error_channel(Some(lowered));
        if inhabited.is_none() {
            self.presentation.authored_types.truncate(authored_before);
        }
        inhabited
    }

    fn lower_authored_type_with_context(
        &mut self,
        site: radix_hir::HirTypeSite,
        ty: &TypeExpr,
        allow_scalar_ref_mut: bool,
        allow_scalar_copy: bool,
        signature_position: bool,
    ) -> TypeId {
        debug_assert!(
            self.form_frames.is_empty(),
            "nested authored type capture is not supported"
        );
        // Marker frame: the root node's own completion (below) lands its form
        // here as the sole argument.
        self.form_frames.push(super::TypeFormFrame::default());
        let ty_id = self.lower_type_with_context(
            ty,
            allow_scalar_ref_mut,
            allow_scalar_copy,
            signature_position,
        );
        let marker = self.form_frames.pop();
        let form = match marker.as_ref().and_then(|frame| frame.args.first()) {
            Some(radix_hir::HirTypeFormArg::Type(form)) => (**form).clone(),
            // Lowering bailed out before the root node completed (e.g. a
            // rejected hole in signature position): fail closed with an
            // Error-typed witness over the authored level.
            _ => radix_hir::HirTypeForm {
                ty: ty_id,
                head: radix_hir::HirTypeFormHead::Semantic(ty.form),
                args: Vec::new(),
                label: None,
            },
        };
        self.presentation
            .authored_types
            .push(radix_hir::HirAuthoredTypeUse { site, form });
        ty_id
    }

    /// Lower a return/error signature slot while suppressing annotation-extent diagnostics.
    ///
    /// Root `_`, standalone `∪`, and field-list holes are rejected; this positional flag is not
    /// recursively propagated to every child type. Local binding holes remain legal. The nesting
    /// counter is restored after the call, while diagnostics and arena additions are retained.
    pub(super) fn lower_signature_type(&mut self, ty: &TypeExpr) -> TypeId {
        self.signature_type_nesting += 1;
        let lowered = self.lower_type_with_context(ty, false, false, true);
        self.signature_type_nesting -= 1;
        lowered
    }

    /// Lower a type nested inside another type expression.
    ///
    /// Access markers describe acquisition sites, not stored element types.
    /// Reject them before lowering the nested carrier so `lista<copy T>` and
    /// its ref/mut/own counterparts cannot become type-table facts.
    pub(super) fn lower_nested_type(&mut self, ty: &TypeExpr) -> TypeId {
        if ty.mode.is_some() {
            self.error(radix_diagnostics::DiagnosticId::NestedAccessMarker);
            return self.types.intern(Type::Error);
        }
        self.lower_type(ty)
    }

    /// Central dispatch with independent root-hole, scalar-marker, and presentation contexts.
    ///
    /// Root-hole rejection must precede the frame push so an early return cannot leave a child
    /// frame on the authored-form stack. Base, marked, and final IDs are kept separately to retain
    /// the source carrier beneath access/nullability wrappers in presentation.
    fn lower_type_with_context(
        &mut self,
        ty: &TypeExpr,
        allow_scalar_ref_mut: bool,
        allow_scalar_copy: bool,
        signature_position: bool,
    ) -> TypeId {
        self.current_span = ty.span;

        if signature_position
            && matches!(
                ty.kind,
                TypeExprKind::Infer | TypeExprKind::UnionHole | TypeExprKind::FieldListHole
            )
        {
            self.error(radix_diagnostics::DiagnosticId::SignaturePositionHole);
            return self.types.intern(Type::Error);
        }

        // Authored-form capture: every node inside a recording session owns a
        // frame; child forms are pushed into it by the children's own
        // completion below.
        let capturing_form = !self.form_frames.is_empty();
        if capturing_form {
            self.form_frames.push(super::TypeFormFrame::default());
        }

        let mut hoisted_union_mode = None;
        let mut ty_id = match &ty.kind {
            TypeExprKind::Infer | TypeExprKind::FieldListHole => {
                let infer_id = self.next_def_id().0;
                self.types.intern(Type::Infer(InferVar(infer_id)))
            }
            TypeExprKind::UnionHole => {
                let infer_id = self.next_def_id().0;
                self.types.intern(Type::InferUnion(InferVar(infer_id)))
            }
            TypeExprKind::Tensor(elem, figura) => self.lower_tensor_type(elem, figura),
            TypeExprKind::Vector(elem, figura) => self.lower_vector_type(elem, figura),
            TypeExprKind::Matrix(elem, figura) => self.lower_matrix_type(elem, figura),
            TypeExprKind::Sparse(elem, figura) => self.lower_sparsa_type(elem, figura),
            TypeExprKind::ParamInt { signed, width } => self.lower_param_int_type(*signed, width),
            TypeExprKind::ParamFloat { sign, exp, mant } => {
                self.lower_param_float_type(sign.as_deref(), exp, mant)
            }
            TypeExprKind::ParamBits { width } => self.lower_param_bits_type(width),
            TypeExprKind::ParamDecimal { width, scale } => {
                self.lower_param_decimal_type(width.as_deref(), scale)
            }
            TypeExprKind::ParamWords { count } => self.lower_param_words_type(count),
            TypeExprKind::ParamPages { count } => self.lower_param_pages_type(count),
            TypeExprKind::Point(space) => self.lower_point_type(space),
            TypeExprKind::Field {
                domain,
                element,
                layout,
                explicit_layout,
            } => self.lower_field_type(domain, element, *layout, *explicit_layout),
            TypeExprKind::Atomic(elem) => self.lower_atomic_type(elem),
            TypeExprKind::AsyncCursor(item, alternate) => {
                let item = self.lower_nested_type(item);
                let alternate = match alternate {
                    Some(alternate) => self.lower_nested_type(alternate),
                    None => {
                        let never = self.types.primitive(Primitive::Never);
                        // WHY: `stream<T>` lowers to binary `Type::AsyncCursor(T, never)`.
                        // Retain the implicit `never` child in the captured form so the binary
                        // witness and authored argument list match at FHIR validation;
                        // `radix-hir-faber` still drops `⇥ never` when formatting `stream<T>`.
                        if capturing_form && let Some(frame) = self.form_frames.last_mut() {
                            frame.args.push(radix_hir::HirTypeFormArg::Type(Box::new(
                                radix_hir::HirTypeForm {
                                    ty: never,
                                    head: radix_hir::HirTypeFormHead::Semantic(
                                        radix_syntax::TypeFormLevel::LONG,
                                    ),
                                    args: Vec::new(),
                                    label: None,
                                },
                            )));
                        }
                        never
                    }
                };
                self.types.async_cursor(item, alternate)
            }
            TypeExprKind::PromiseFailable(success, alternate) => {
                let success = self.lower_nested_type(success);
                let alternate = self.lower_nested_type(alternate);
                if self
                    .types
                    .inhabited_error_channel(Some(alternate))
                    .is_none()
                {
                    self.types.promissum(success)
                } else {
                    self.types.promissum_failable(success, alternate)
                }
            }
            TypeExprKind::Named(name, params) => self.lower_named_type(
                name,
                ty.builtin_head.map(BuiltinTypeHead::from_syntax),
                params,
            ),
            TypeExprKind::Qualified(path, params) => self.lower_qualified_type(path, params),
            TypeExprKind::Func(func) => self.lower_function_type(func),
            TypeExprKind::Union(members) => {
                let (union_id, hoisted) = self.lower_union_type(members);
                hoisted_union_mode = hoisted;
                union_id
            }
            TypeExprKind::Intersection(members) => self.lower_intersection_type(members),
        };

        let base_ty = ty_id;
        if let Some(mode) = ty.mode.or(hoisted_union_mode) {
            ty_id = self.apply_access_marker(ty_id, mode, allow_scalar_ref_mut, allow_scalar_copy);
        }

        let marked_ty = ty_id;
        if ty.nullable {
            ty_id = self.types.option(ty_id);
        }

        if capturing_form {
            ty_id = self.capture_authored_form(ty, base_ty, marked_ty, ty_id);
        }

        ty_id
    }

    /// Lower validated concrete or symbolic integer extents. Resolution still
    /// refuses this syntax until the remaining downstream consumers are ready.
    fn lower_param_int_type(&mut self, signed: bool, width: &ShapeExpr) -> TypeId {
        let width = match self.lower_figura_expr(width) {
            Ok(id) => id,
            Err(msg) => {
                self.error_from_message(msg);
                return self.types.intern(Type::Error);
            }
        };
        match crate::passes::resolve::validate_param_int_indices(width, signed, self.types) {
            Ok(Some(ty)) => ty,
            Ok(None) if signed => self.types.symbolic_signed(width),
            Ok(None) => self.types.symbolic_unsigned(width),
            Err(issue) => {
                self.error(sem008_diagnostic_id_from_issue(issue));
                self.types.intern(Type::Error)
            }
        }
    }

    /// Lower a parameterized raw-bits type `bits[W]`.
    fn lower_param_bits_type(&mut self, width: &ShapeExpr) -> TypeId {
        let width = match self.lower_figura_expr(width) {
            Ok(id) => id,
            Err(msg) => {
                self.error_from_message(msg);
                return self.types.intern(Type::Error);
            }
        };
        match crate::passes::resolve::validate_param_bits_indices(width, self.types) {
            Ok(Some(ty)) => ty,
            Ok(None) => self.types.symbolic_bits(width),
            Err(issue) => {
                self.error(sem008_diagnostic_id_from_issue(issue));
                self.types.intern(Type::Error)
            }
        }
    }

    /// Lower a parameterized multi-word type `words[N]` (`verba[N]`) into `bits[32 * N]`.
    fn lower_param_words_type(&mut self, count: &ShapeExpr) -> TypeId {
        let count = match self.lower_figura_expr(count) {
            Ok(id) => id,
            Err(msg) => {
                self.error_from_message(msg);
                return self.types.intern(Type::Error);
            }
        };
        if !radix_types::numeric_width::is_static_extent_index(count, self.types) {
            self.error(radix_diagnostics::DiagnosticId::ParamWordsExtentNotStatic);
            return self.types.intern(Type::Error);
        }
        match radix_types::evaluate_index_dimension(count, self.types) {
            Ok(Some(n)) => {
                let Some(width) = radix_types::BitsWidth::from_word_count(n) else {
                    self.push_error(
                        radix_diagnostics::DiagnosticId::WordsCountOutOfRange,
                        crate::SemanticErrorKind::OperandTypesInvalid,
                        vec![DiagnosticArg::new("count", n.to_string())],
                        self.current_span,
                    );
                    return self.types.intern(Type::Error);
                };
                self.intern_words_width(width)
            }
            Ok(None) => match radix_types::scale_index(self.types, count, 32) {
                Ok(scaled) => self.types.symbolic_bits(scaled),
                Err(_) => {
                    self.push_error(
                        radix_diagnostics::DiagnosticId::WordsCountOutOfRange,
                        crate::SemanticErrorKind::OperandTypesInvalid,
                        vec![DiagnosticArg::new("count", "0")],
                        self.current_span,
                    );
                    self.types.intern(Type::Error)
                }
            },
            Err(_) => {
                self.push_error(
                    radix_diagnostics::DiagnosticId::WordsCountOutOfRange,
                    crate::SemanticErrorKind::OperandTypesInvalid,
                    vec![DiagnosticArg::new("count", "0")],
                    self.current_span,
                );
                self.types.intern(Type::Error)
            }
        }
    }

    /// Lower a parameterized page-buffer type `pages[N]` (`paginae[N]`).
    fn lower_param_pages_type(&mut self, count: &ShapeExpr) -> TypeId {
        let count = match self.lower_figura_expr(count) {
            Ok(id) => id,
            Err(msg) => {
                self.error_from_message(msg);
                return self.types.intern(Type::Error);
            }
        };
        if !radix_types::numeric_width::is_static_extent_index(count, self.types) {
            self.error(radix_diagnostics::DiagnosticId::ParamPagesExtentNotStatic);
            return self.types.intern(Type::Error);
        }
        match radix_types::evaluate_index_dimension(count, self.types) {
            Ok(Some(n)) => {
                if n == 0 || n > radix_types::numeric_width::MAX_PAGES_COUNT {
                    self.push_error(
                        radix_diagnostics::DiagnosticId::PagesCountOutOfRange,
                        crate::SemanticErrorKind::OperandTypesInvalid,
                        vec![DiagnosticArg::new("count", n.to_string())],
                        self.current_span,
                    );
                    return self.types.intern(Type::Error);
                }
                let lit = self.types.intern_index(IndexExpr::Literal(n));
                self.types.pages(lit)
            }
            Ok(None) => self.types.pages(count),
            Err(_) => {
                self.push_error(
                    radix_diagnostics::DiagnosticId::PagesCountOutOfRange,
                    crate::SemanticErrorKind::OperandTypesInvalid,
                    vec![DiagnosticArg::new("count", "0")],
                    self.current_span,
                );
                self.types.intern(Type::Error)
            }
        }
    }

    /// Lower a parameterized binary float `float[E, M]` or `float[S, E, M]`.
    fn lower_param_float_type(
        &mut self,
        sign: Option<&ShapeExpr>,
        exp: &ShapeExpr,
        mant: &ShapeExpr,
    ) -> TypeId {
        let sign_id = match sign {
            Some(dim) => match self.lower_figura_expr(dim) {
                Ok(id) => id,
                Err(msg) => {
                    self.error_from_message(msg);
                    return self.types.intern(Type::Error);
                }
            },
            None => self.types.intern_index(IndexExpr::Literal(1)),
        };
        let exp_id = match self.lower_figura_expr(exp) {
            Ok(id) => id,
            Err(msg) => {
                self.error_from_message(msg);
                return self.types.intern(Type::Error);
            }
        };
        let mant_id = match self.lower_figura_expr(mant) {
            Ok(id) => id,
            Err(msg) => {
                self.error_from_message(msg);
                return self.types.intern(Type::Error);
            }
        };
        match crate::passes::resolve::validate_param_float_indices(
            sign_id, exp_id, mant_id, self.types,
        ) {
            Ok(ty) => ty,
            Err(issue) => {
                self.error(sem008_diagnostic_id_from_issue(issue));
                self.types.intern(Type::Error)
            }
        }
    }

    /// Lower a parameterized fixed-point decimal `decimal[S]` or `decimal[W, S]`.
    fn lower_param_decimal_type(&mut self, width: Option<&ShapeExpr>, scale: &ShapeExpr) -> TypeId {
        let width_id = match width {
            Some(dim) => match self.lower_figura_expr(dim) {
                Ok(id) => id,
                Err(msg) => {
                    self.error_from_message(msg);
                    return self.types.intern(Type::Error);
                }
            },
            None => self.types.intern_index(IndexExpr::Literal(64)),
        };
        let scale_id = match self.lower_figura_expr(scale) {
            Ok(id) => id,
            Err(msg) => {
                self.error_from_message(msg);
                return self.types.intern(Type::Error);
            }
        };
        match crate::passes::resolve::validate_param_decimal_indices(width_id, scale_id, self.types)
        {
            Ok(Some(ty)) => ty,
            Ok(None) => self.types.symbolic_decimal(width_id, scale_id),
            Err(issue) => {
                self.error(sem008_diagnostic_id_from_issue(issue));
                self.types.intern(Type::Error)
            }
        }
    }

    /// Lower a `functio(T, …) → R` type expression into the interned function
    /// shape. Parameters keep the parameter-slot marker rules; the return and
    /// error channels keep the signature-slot hole refusal.
    fn lower_function_type(&mut self, func: &radix_syntax::FuncTypeExpr) -> TypeId {
        let params = func
            .params
            .iter()
            .map(|param| {
                self.signature_type_nesting += 1;
                let ty = self.lower_parameter_type(param);
                self.signature_type_nesting -= 1;
                ParamType {
                    ty,
                    mode: match param.mode {
                        Some(type_mode) => super::type_mode_semantic_param_mode(type_mode),
                        None if matches!(param.kind, TypeExprKind::Union(_)) => {
                            match self.types.get(ty) {
                                Type::Ref(crate::SemanticMutability::Mutable, _) => {
                                    SemanticParamMode::MutRef
                                }
                                Type::Ref(crate::SemanticMutability::Immutable, _) => {
                                    SemanticParamMode::Ref
                                }
                                _ => SemanticParamMode::Owned,
                            }
                        }
                        None => SemanticParamMode::Owned,
                    },
                    optional: false,
                    sponte: false,
                }
            })
            .collect();
        let ret = self.lower_signature_type(&func.ret);
        let err = func.err.as_ref().map(|err| self.lower_signature_type(err));
        let err = self.types.inhabited_error_channel(err);
        self.types.function(FuncSig {
            type_params: Vec::new(),
            params,
            ret,
            err,
            is_async: false,
            is_generator: false,
            is_capturing: func.is_capturing,
            is_pure: func.is_pure,
            is_readonly: func.is_readonly,
            is_static: func.is_static,
        })
    }

    /// Apply an access marker, rejecting one that cannot modify a scalar.
    fn apply_access_marker(
        &mut self,
        ty_id: TypeId,
        mode: radix_syntax::TypeMode,
        allow_scalar_ref_mut: bool,
        allow_scalar_copy: bool,
    ) -> TypeId {
        let marker = crate::access_marker_from_type_mode(mode);
        if self.types.is_scalar_for_access_marker(ty_id)
            && !(allow_scalar_ref_mut && mode == radix_syntax::TypeMode::Mut)
            && !(allow_scalar_copy && mode == radix_syntax::TypeMode::Copy)
        {
            self.error(radix_diagnostics::DiagnosticId::ScalarAccessMarker);
            self.types.intern(Type::Error)
        } else {
            self.types.access_marker(marker, ty_id)
        }
    }

    /// Attach the authored form captured for one type node to its parent frame.
    ///
    /// Returns the type unchanged when lowering already bailed out and left no
    /// frame on the stack.
    fn capture_authored_form(
        &mut self,
        ty: &TypeExpr,
        base_ty: TypeId,
        marked_ty: TypeId,
        ty_id: TypeId,
    ) -> TypeId {
        // The frame was pushed by the caller; an empty stack means lowering
        // already bailed out, so leave the type without a form.
        let Some(frame) = self.form_frames.pop() else {
            return ty_id;
        };
        let union_form_children = if matches!(ty.kind, TypeExprKind::Union(_))
            && matches!(self.types.get(base_ty), Type::Option(_))
        {
            let children = frame
                .args
                .iter()
                .filter_map(|arg| match arg {
                    radix_hir::HirTypeFormArg::Type(child)
                        if !matches!(
                            self.types.get(child.ty),
                            Type::Primitive(Primitive::None)
                        ) =>
                    {
                        Some(arg.clone())
                    }
                    _ => None,
                })
                .collect::<Vec<_>>();
            (children.len() == 1).then_some(children)
        } else {
            None
        };
        let mut form =
            Self::complete_type_form(ty, base_ty, frame, union_form_children, self.interner);
        // Access and nullable modifiers wrap the authored carrier. Keep
        // its name and generic children beneath each semantic wrapper.
        for wrapper_ty in [marked_ty, ty_id] {
            if wrapper_ty != form.ty {
                form = radix_hir::HirTypeForm {
                    ty: wrapper_ty,
                    head: radix_hir::HirTypeFormHead::Semantic(radix_syntax::TypeFormLevel::LONG),
                    args: vec![radix_hir::HirTypeFormArg::Type(Box::new(form))],
                    label: None,
                };
            }
        }
        // The label belongs to this node's position in its parent (the
        // `gx` of `iuncta<gx: int, …>`), so it rides the outermost form.
        form.label = ty.iuncta_label.as_ref().map(|ident| ident.name);
        // A parent frame always exists during capture: the marker frame
        // pushed by `lower_authored_type` sits at the bottom of the stack.
        if let Some(parent) = self.form_frames.last_mut() {
            parent
                .args
                .push(radix_hir::HirTypeFormArg::Type(Box::new(form)));
        }
        ty_id
    }

    /// Complete one authored form node from its frame.
    ///
    /// The witness is the base carrier before access and nullable wrappers; the head records
    /// how the author spelled that fact. `union_form_children: None` means no unambiguous nullable
    /// child list survived normalization. Intersections retain no child forms.
    /// Unions keep only the single non-`nihil` child of a nullable union when available; other
    /// union shapes re-emit canonically because sorting/deduplication loses positional matching.
    fn complete_type_form(
        expr: &TypeExpr,
        ty: TypeId,
        frame: super::TypeFormFrame,
        union_form_children: Option<Vec<radix_hir::HirTypeFormArg>>,
        interner: &radix_lexer::Interner,
    ) -> radix_hir::HirTypeForm {
        let head = match &expr.kind {
            TypeExprKind::Infer | TypeExprKind::FieldListHole => radix_hir::HirTypeFormHead::Infer,
            TypeExprKind::UnionHole => radix_hir::HirTypeFormHead::UnionHole,
            _ => match frame.named {
                Some((def_id, path)) => radix_hir::HirTypeFormHead::Named { def_id, path },
                None => match frame.imported_alias {
                    Some(path) => radix_hir::HirTypeFormHead::ImportedAlias { path },
                    None => radix_hir::HirTypeFormHead::Semantic(expr.form),
                },
            },
        };
        let mut args = match &expr.kind {
            TypeExprKind::Intersection(_) => Vec::new(),
            TypeExprKind::Union(_) => union_form_children.unwrap_or_default(),
            _ => frame.args,
        };
        // Range endpoints and the inclusive/exclusive glyph do not contribute
        // to the resolved type's child tree. Keep the source argument beside
        // the witness so the formatter can re-emit the authored surface.
        if let TypeExprKind::Named(_, params) = &expr.kind {
            args.extend(params.iter().filter_map(|param| {
                let GenericArgExpr::Range(range) = param else {
                    return None;
                };
                let bound = |bound: &RangeBoundExpr| match bound {
                    RangeBoundExpr::Literal { value, .. } => {
                        radix_hir::HirRangeBound::Literal(value.to_string())
                    }
                    RangeBoundExpr::Float { text, .. } => {
                        radix_hir::HirRangeBound::Literal(interner.resolve(*text).to_owned())
                    }
                    RangeBoundExpr::Unbounded { negative, .. } => {
                        radix_hir::HirRangeBound::Unbounded {
                            negative: *negative,
                        }
                    }
                    RangeBoundExpr::Name { name, lifted, .. } => radix_hir::HirRangeBound::Name {
                        name: name.name,
                        lifted: *lifted,
                    },
                    RangeBoundExpr::Affine {
                        name,
                        lifted,
                        offset,
                        ..
                    } => radix_hir::HirRangeBound::Affine {
                        name: name.name,
                        lifted: *lifted,
                        offset: *offset,
                    },
                };
                Some(radix_hir::HirTypeFormArg::Range(
                    radix_hir::HirRangeArgument {
                        lo: bound(&range.lo),
                        hi: bound(&range.hi),
                        inclusive: matches!(range.kind, RangeKind::Inclusive),
                    },
                ))
            }));
        }
        radix_hir::HirTypeForm {
            ty,
            head,
            args,
            // The label is position-owned: `lower_type_with_context` stamps it
            // on the completed node, where the parent frame reads it.
            label: None,
        }
    }

    /// Normalize a source union into the canonical semantic union/option shape.
    ///
    /// Normalization maps `T ∪ nihil` to `Option<T>` and collapses a singleton non-null union to
    /// that member. Larger non-null unions remain `Type::Union` after duplicate removal.
    ///
    /// Non-null members are sorted and deduplicated with semantic equality. Empty input or a
    /// union containing only `nihil` records an error. The second result is an access mode to
    /// apply around the completed optional union, not around its member; `None` means no mode
    /// was eligible to hoist. Authored-form capture records that outer wrapper at the caller.
    fn lower_union_type(
        &mut self,
        members: &[TypeExpr],
    ) -> (TypeId, Option<radix_syntax::TypeMode>) {
        if members.is_empty() {
            self.error(radix_diagnostics::DiagnosticId::EmptyUnionType);
            return (self.types.intern(Type::Error), None);
        }

        // A single de/in marker on any member can wrap the completed optional cell rather
        // than a stored element. Multiple markers and nonoptional unions do not receive that
        // wrapper. Scalar rejection still applies to the marked member itself before wrapping.
        let mut marked_member: Option<usize> = None;
        let mut seen_modes = 0;
        for (index, member) in members.iter().enumerate() {
            if let Some(mode) = member.mode {
                seen_modes += 1;
                if matches!(
                    mode,
                    radix_syntax::TypeMode::Ref | radix_syntax::TypeMode::Mut
                ) {
                    marked_member = Some(index);
                }
            }
        }

        let mut cleaned: Vec<TypeId> = Vec::with_capacity(members.len());
        let mut had_nihil = false;

        for (index, member) in members.iter().enumerate() {
            let lowered = if marked_member == Some(index) {
                self.lower_hoisted_union_member(member)
            } else {
                self.lower_nested_type(member)
            };
            if let Type::Primitive(Primitive::None) = self.types.get(lowered) {
                had_nihil = true;
                continue;
            }
            cleaned.push(lowered);
        }

        // Sorting replaces quadratic pairwise scans, but raw TypeId order alone would split
        // alias/equivalent primitive members around unrelated types. The semantic sort key
        // clusters aliases and numeric equivalences before adjacent deduplication; the raw ID
        // is only a tie-breaker for deterministic representative order.
        cleaned.sort_by_key(|id| (self.types.union_member_sort_key(*id).0, id.0));
        cleaned.dedup_by(|a, b| self.types.equals(*a, *b));

        // Ruling 51: refuse union members that differ only in integer store
        // policy or range (same carrier width). Scan across all deduplicated
        // members because `union_member_sort_key` does not cluster different
        // integer policies adjacently.
        let mut seen_widths: Vec<(radix_types::NumericWidth, bool)> = Vec::new();
        cleaned.retain(|&id| {
            if let Some(width) = self.union_int_carrier_width(id) {
                if let Some((_, reported)) = seen_widths.iter_mut().find(|(w, _)| *w == width) {
                    if !*reported {
                        self.error(radix_diagnostics::DiagnosticId::UnionMembersDifferOnlyInPolicy);
                        *reported = true;
                    }
                    return false;
                }
                seen_widths.push((width, false));
            }
            true
        });

        // `never` contributes no inhabitants to a union. Keep one representative
        // when every non-none member is bottom, including for an optional bottom.
        let never = self.types.primitive(Primitive::Never);
        if cleaned.iter().any(|&id| !self.types.equals(id, never)) {
            cleaned.retain(|&id| !self.types.equals(id, never));
        }

        if cleaned.is_empty() {
            self.error(radix_diagnostics::DiagnosticId::UnionOnlyNone);
            return (self.types.intern(Type::Error), None);
        }

        let base = match cleaned.as_slice() {
            [only] => *only,
            many => self.types.intern(Type::Union(many.to_vec())),
        };

        let union_id = if had_nihil && self.types.equals(base, never) {
            self.types.primitive(Primitive::None)
        } else if had_nihil {
            self.types.option(base)
        } else {
            base
        };

        let hoisted = marked_member
            .filter(|_| seen_modes == 1 && had_nihil)
            .map(|index| members[index].mode.expect("marked member carries a mode"));
        if marked_member.is_some() && seen_modes == 1 && !had_nihil {
            // A shaped union that is not optional (`ref A ∪ B`) keeps the
            // nested-marker refusal.
            self.error(radix_diagnostics::DiagnosticId::NestedAccessMarker);
        }
        (union_id, hoisted)
    }

    /// Carrier width of a bounded integer union member (peeling access markers
    /// and nominal aliases), excluding decimals (`d64`) and unbounded `inf`.
    fn union_int_carrier_width(&self, mut ty: TypeId) -> Option<radix_types::NumericWidth> {
        loop {
            ty = self.types.peel_access_marker(ty).1;
            match self.types.get(ty) {
                Type::Alias(_, inner) => ty = *inner,
                Type::Primitive(Primitive::Int | Primitive::Signed) => {
                    return Some(radix_types::NumericWidth::I64);
                }
                Type::Primitive(Primitive::Unsigned) => {
                    return Some(radix_types::NumericWidth::U64);
                }
                Type::SizedNumeric(Primitive::Int, width)
                    if !width.is_decimal() && !width.is_unbounded() =>
                {
                    return Some(*width);
                }
                Type::ModularWord(width)
                | Type::SaturatingWord(width)
                | Type::RangedInt { width, .. }
                | Type::WitnessRangedInt { width, .. } => return Some(*width),
                _ => return None,
            }
        }
    }

    /// Lower the mode-carrying member of a hoisted optional union: the
    /// marker moves to the union, so the member lowers bare. The scalar
    /// refusal (`ref int ∪ none`) fires on the member itself, because wrapping a scalar in
    /// an option does not make a scalar access marker valid.
    fn lower_hoisted_union_member(&mut self, member: &TypeExpr) -> TypeId {
        let bare = TypeExpr {
            mode: None,
            ..member.clone()
        };
        let lowered = self.lower_nested_type(&bare);
        if self.types.is_scalar_for_access_marker(lowered) {
            self.error(radix_diagnostics::DiagnosticId::ScalarAccessMarker);
            return self.types.intern(Type::Error);
        }
        lowered
    }

    /// Normalize a source intersection into the canonical semantic shape.
    ///
    /// Sort and deduplicate as for unions, collapsing a single remaining member. The explicit
    /// operand check rejects direct `Type::Primitive` values; it does not peel aliases or enforce
    /// a complete nominal-only predicate. Later type rules must not infer such a proof from
    /// construction here. Empty input records an error and returns `Type::Error`.
    fn lower_intersection_type(&mut self, members: &[TypeExpr]) -> TypeId {
        if members.is_empty() {
            self.error(radix_diagnostics::DiagnosticId::EmptyIntersectionType);
            return self.types.intern(Type::Error);
        }

        let mut cleaned: Vec<TypeId> = Vec::with_capacity(members.len());
        for member in members {
            let lowered = self.lower_nested_type(member);
            match self.types.get(lowered) {
                Type::Primitive(_) => {
                    self.error(radix_diagnostics::DiagnosticId::IntersectionPrimitiveOperand);
                    return self.types.intern(Type::Error);
                }
                _ => cleaned.push(lowered),
            }
        }

        cleaned.sort_by_key(|id| (self.types.union_member_sort_key(*id).0, id.0));
        cleaned.dedup_by(|a, b| self.types.equals(*a, *b));

        match cleaned.as_slice() {
            [only] => *only,
            many => self.types.intern(Type::Intersection(many.to_vec())),
        }
    }

    /// Lower an argument required to be a type, recovering size/range mismatches as error types.
    ///
    /// Explicit type nodes reject nested access markers; bare names take ordinary named lookup.
    fn lower_generic_type_arg(&mut self, arg: &GenericArgExpr) -> TypeId {
        match arg {
            GenericArgExpr::Type(ty) => self.lower_nested_type(ty),
            GenericArgExpr::Name(name) => self.lower_named_type(name, None, &[]),
            GenericArgExpr::Size(_) => {
                self.error(radix_diagnostics::DiagnosticId::GenericSizeArgumentInTypePosition);
                self.types.intern(Type::Error)
            }
            GenericArgExpr::Policy { .. } | GenericArgExpr::PolicyInfer { .. } => {
                self.error(radix_diagnostics::DiagnosticId::GenericPolicyArgumentInTypePosition);
                self.types.intern(Type::Error)
            }
            GenericArgExpr::Range(_) => {
                self.error(radix_diagnostics::DiagnosticId::RangedPolicyArity);
                self.types.intern(Type::Error)
            }
        }
    }

    /// Lower a bounded-capacity argument (`[N]`, `[_]`, `[N + 1]`, or legacy `size N`),
    /// unwrapping a single-dimension bracket tuple into its scalar index.
    fn lower_bounded_capacity_arg(&mut self, arg: &GenericArgExpr) -> Option<IndexId> {
        if let GenericArgExpr::Size(ShapeExpr::Tuple(dims)) = arg {
            let [inner] = dims.as_slice() else {
                self.error(radix_diagnostics::DiagnosticId::BoundedCapacityNotNatural);
                return None;
            };
            if matches!(inner, ShapeExpr::Tuple(_) | ShapeExpr::Range(_)) {
                self.error(radix_diagnostics::DiagnosticId::BoundedCapacityNotNatural);
                return None;
            }
            return match self.lower_figura_expr(inner) {
                Ok(index) if !index_contains_runtime(self.types, index) => Some(index),
                Ok(_)
                | Err(crate::FIGURA_NOT_INDEX_PARAM_MSG | crate::FIGURA_UNKNOWN_INDEX_MSG) => {
                    self.error(radix_diagnostics::DiagnosticId::BoundedCapacityNotNatural);
                    None
                }
                Err(message) => {
                    self.error_from_message(message);
                    None
                }
            };
        }
        self.lower_generic_index_arg(arg)
    }

    /// Interpret size syntax, `_`, natural spellings, or declared size parameters as index terms.
    ///
    /// `None` means no index was produced. Wrong sorts/ranges emit diagnostics, but errors from
    /// an explicit `Size(figura)` are currently discarded by `.ok()` rather than reported here.
    /// Successful nested interning is retained on failure; callers choose an error type or an
    /// `IndexExpr::Unspecified` recovery term.
    fn lower_generic_index_arg(&mut self, arg: &GenericArgExpr) -> Option<IndexId> {
        match arg {
            GenericArgExpr::Size(figura) => self.lower_figura_expr(figura).ok(),
            GenericArgExpr::Type(ty) if matches!(ty.kind, TypeExprKind::Infer) => {
                let var = self.types.fresh_index_infer_var();
                Some(self.types.intern_index(IndexExpr::Infer(var)))
            }
            GenericArgExpr::Name(ident) => self.lower_named_index_arg(ident),
            // Bounded-capacity applications keep the explicit `Type` shape, so
            // a bare named index argument arrives here as `Type(Named(…))`;
            // digit spellings and index params lower exactly like `Name`.
            GenericArgExpr::Type(TypeExpr {
                kind: TypeExprKind::Named(ident, nested),
                ..
            }) if nested.is_empty() => {
                if let Some(value) =
                    radix_types::parse_natural_capacity(self.interner.resolve(ident.name))
                {
                    return Some(self.types.intern_index(IndexExpr::Literal(value)));
                }
                self.lower_named_index_arg(ident)
            }
            GenericArgExpr::Type(_)
            | GenericArgExpr::Policy { .. }
            | GenericArgExpr::PolicyInfer { .. } => {
                self.error(radix_diagnostics::DiagnosticId::GenericTypeArgumentInSizePosition);
                None
            }
            GenericArgExpr::Range(_) => {
                self.error(radix_diagnostics::DiagnosticId::RangedPolicyArity);
                None
            }
        }
    }

    /// True when `name` resolves to a declared `IndexParam` symbol.
    fn is_declared_index_param(&self, name: radix_lexer::Symbol) -> bool {
        self.resolver
            .lookup(name)
            .and_then(|def_id| self.resolver.get_symbol(def_id))
            .is_some_and(|symbol| symbol.kind == crate::SymbolKind::IndexParam)
    }

    /// Admit only declared lexical/resolver size parameters, diagnosing other bare names.
    ///
    /// Unlike figura extent lowering, this path does not admit runtime local value bindings.
    fn lower_named_index_arg(&mut self, ident: &Ident) -> Option<IndexId> {
        match self.lexical_generic_param_kind(ident.name) {
            Some(GenericParamKind::Size) => {
                Some(self.types.intern_index(IndexExpr::Param(ident.name)))
            }
            Some(GenericParamKind::Type) | Some(GenericParamKind::Policy) => {
                self.error(radix_diagnostics::DiagnosticId::GenericTypeArgumentInSizePosition);
                None
            }
            None => {
                if self.is_declared_index_param(ident.name) {
                    Some(self.types.intern_index(IndexExpr::Param(ident.name)))
                } else {
                    self.error(radix_diagnostics::DiagnosticId::GenericTypeArgumentInSizePosition);
                    None
                }
            }
        }
    }

    /// Lower a generic argument without declaration-sort guidance.
    ///
    /// Explicit size syntax and recognized size-parameter names produce `AppliedArg::Size`;
    /// `_` remains a type hole. A failed size conversion yields `IndexExpr::Unspecified` so the
    /// argument remains positional; that sentinel is recovery, not a fresh inference variable.
    /// Ranges are invalid here and recover as a type error.
    pub(super) fn lower_applied_arg(&mut self, arg: &GenericArgExpr) -> AppliedArg {
        let lowered = match arg {
            GenericArgExpr::Size(_) => AppliedArg::Size(
                self.lower_generic_index_arg(arg)
                    .unwrap_or_else(|| self.types.intern_index(IndexExpr::Unspecified)),
            ),
            GenericArgExpr::Type(ty) if matches!(ty.kind, TypeExprKind::Infer) => {
                AppliedArg::Type(self.lower_nested_type(ty))
            }
            GenericArgExpr::Name(ident)
                if matches!(
                    self.lexical_generic_param_kind(ident.name),
                    Some(GenericParamKind::Size)
                ) =>
            {
                AppliedArg::Size(
                    self.lower_generic_index_arg(arg)
                        .unwrap_or_else(|| self.types.intern_index(IndexExpr::Unspecified)),
                )
            }
            GenericArgExpr::Name(ident) if self.is_declared_index_param(ident.name) => {
                AppliedArg::Size(
                    self.lower_generic_index_arg(arg)
                        .unwrap_or_else(|| self.types.intern_index(IndexExpr::Unspecified)),
                )
            }
            GenericArgExpr::Name(_) => AppliedArg::Type(self.lower_generic_type_arg(arg)),
            GenericArgExpr::Type(ty) => AppliedArg::Type(self.lower_nested_type(ty)),
            GenericArgExpr::Policy { name, .. } => {
                AppliedArg::Policy(self.lower_generic_policy_arg(name, None))
            }
            GenericArgExpr::PolicyInfer { span } => {
                AppliedArg::Policy(self.lower_via_infer_policy_arg(*span))
            }
            GenericArgExpr::Range(_) => {
                self.error(radix_diagnostics::DiagnosticId::RangedPolicyArity);
                AppliedArg::Type(self.types.intern(Type::Error))
            }
        };
        match lowered {
            AppliedArg::Size(index) => self.capture_applied_size_form(index),
            AppliedArg::Policy(policy) => self.capture_applied_policy_form(policy),
            AppliedArg::Type(_) => {}
        }
        lowered
    }

    /// Validate and lower one explicit generic argument in a `space T` or `point P` slot.
    pub(super) fn retain_single_space_witness_arg(
        &mut self,
        kind: radix_syntax::SpaceParamKind,
        source: &GenericArgExpr,
        emit_errors: bool,
    ) -> TypeId {
        match kind {
            radix_syntax::SpaceParamKind::Space => {
                if let Some(path) = source.bare_path()
                    && let Some(id) = self.resolver.resolve_space_path_def_id(path)
                {
                    return self.types.space(id);
                }
                if let Some(path) = source.bare_path()
                    && let [ident] = path
                    && self.lexical_space_param_kind(ident.name)
                        == Some(radix_syntax::SpaceParamKind::Space)
                    && let Some((id, _)) = self.lexical_type_param(ident.name)
                {
                    return self.types.space(id);
                }
                if emit_errors {
                    self.error(radix_diagnostics::DiagnosticId::GenericArgumentKindMismatch);
                }
                self.types.intern(Type::Error)
            }
            radix_syntax::SpaceParamKind::Point => {
                let is_space_path = source.bare_path().is_some_and(|path| {
                    self.resolver.resolve_space_path_def_id(path).is_some()
                        || matches!(
                            path,
                            [ident]
                                if self.lexical_space_param_kind(ident.name)
                                    == Some(radix_syntax::SpaceParamKind::Space)
                        )
                });
                if is_space_path {
                    if emit_errors {
                        self.error(radix_diagnostics::DiagnosticId::GenericArgumentKindMismatch);
                    }
                    return self.types.intern(Type::Error);
                }
                let lowered = self.lower_applied_arg(source);
                let valid = match lowered {
                    AppliedArg::Type(ty) => {
                        let mut peeled = ty;
                        let mut seen = handroll::FxHashSet::default();
                        while seen.insert(peeled) {
                            match self.types.get(peeled) {
                                Type::Alias(_, inner) => peeled = *inner,
                                _ => break,
                            }
                        }
                        matches!(self.types.get(peeled), Type::Point(_) | Type::Error)
                            || matches!(
                                self.types.get(peeled),
                                Type::Param(sym)
                                    if self.lexical_space_param_kind(*sym)
                                        == Some(radix_syntax::SpaceParamKind::Point)
                            )
                    }
                    _ => false,
                };
                if valid && let AppliedArg::Type(ty) = lowered {
                    return ty;
                }
                if emit_errors {
                    self.error(radix_diagnostics::DiagnosticId::GenericArgumentKindMismatch);
                }
                self.types.intern(Type::Error)
            }
        }
    }

    /// Retain named domains as domain witnesses in space specialization slots
    /// and enforce `space T` / `point P` witness kinds when declared.
    pub(super) fn retain_space_witness_args(
        &mut self,
        base_def: Option<crate::DefId>,
        written: &[GenericArgExpr],
        args: &mut [AppliedArg],
        emit_errors: bool,
    ) {
        let witness_kinds = base_def
            .and_then(|id| self.resolver.space_witness_kinds(id))
            .map(ToOwned::to_owned);
        for (index, (source, result)) in written.iter().zip(args).enumerate() {
            match witness_kinds.as_deref() {
                Some(kinds) => match kinds.get(index).copied().flatten() {
                    Some(radix_syntax::SpaceParamKind::Space) => {
                        if let Some(path) = source.bare_path()
                            && let Some(id) = self.resolver.resolve_space_path_def_id(path)
                        {
                            *result = AppliedArg::Type(self.types.space(id));
                        } else if let Some(path) = source.bare_path()
                            && let [ident] = path
                            && self.lexical_space_param_kind(ident.name)
                                == Some(radix_syntax::SpaceParamKind::Space)
                            && let Some((id, _)) = self.lexical_type_param(ident.name)
                        {
                            *result = AppliedArg::Type(self.types.space(id));
                        } else {
                            if emit_errors
                                && !matches!(result, AppliedArg::Type(ty) if matches!(self.types.get(*ty), Type::Error))
                            {
                                self.error(
                                    radix_diagnostics::DiagnosticId::GenericArgumentKindMismatch,
                                );
                            }
                            *result = AppliedArg::Type(self.types.intern(Type::Error));
                        }
                    }
                    Some(radix_syntax::SpaceParamKind::Point) => {
                        let is_space_path = source.bare_path().is_some_and(|path| {
                            self.resolver.resolve_space_path_def_id(path).is_some()
                                || matches!(
                                    path,
                                    [ident]
                                        if self.lexical_space_param_kind(ident.name)
                                            == Some(radix_syntax::SpaceParamKind::Space)
                                )
                        });
                        if is_space_path {
                            if emit_errors {
                                self.error(
                                    radix_diagnostics::DiagnosticId::GenericArgumentKindMismatch,
                                );
                            }
                            *result = AppliedArg::Type(self.types.intern(Type::Error));
                            continue;
                        }
                        let valid = match *result {
                            AppliedArg::Type(ty) => {
                                let mut peeled = ty;
                                let mut seen = handroll::FxHashSet::default();
                                while seen.insert(peeled) {
                                    match self.types.get(peeled) {
                                        Type::Alias(_, inner) => peeled = *inner,
                                        _ => break,
                                    }
                                }
                                matches!(self.types.get(peeled), Type::Point(_) | Type::Error)
                                    || matches!(
                                        self.types.get(peeled),
                                        Type::Param(sym)
                                            if self.lexical_space_param_kind(*sym)
                                                == Some(radix_syntax::SpaceParamKind::Point)
                                    )
                            }
                            _ => false,
                        };
                        if !valid {
                            if emit_errors {
                                self.error(
                                    radix_diagnostics::DiagnosticId::GenericArgumentKindMismatch,
                                );
                            }
                            *result = AppliedArg::Type(self.types.intern(Type::Error));
                        }
                    }
                    None => {}
                },
                None => {
                    if matches!(result, AppliedArg::Type(_))
                        && let Some(path) = source.bare_path()
                        && let Some(id) = self.resolver.resolve_space_path_def_id(path)
                    {
                        *result = AppliedArg::Type(self.types.space(id));
                    }
                }
            }
        }
    }

    /// Retain a generic size argument in the enclosing authored type form.
    fn capture_applied_size_form(&mut self, index: IndexId) {
        if let Some(frame) = self.form_frames.last_mut() {
            frame.args.push(radix_hir::HirTypeFormArg::Size(index));
        }
    }

    /// Retain an explicit `via` policy argument in the enclosing authored type form.
    fn capture_applied_policy_form(&mut self, policy: radix_types::GenericPolicyArg) {
        if let Some(frame) = self.form_frames.last_mut() {
            frame.args.push(radix_hir::HirTypeFormArg::Policy(policy));
        }
    }

    /// True when `def_id` declares at least one generic parameter, by either
    /// descriptor list or kind list.
    fn has_declared_generic_params(&self, def_id: crate::DefId) -> bool {
        self.resolver
            .generic_param_descriptors(def_id)
            .is_some_and(|descriptors| !descriptors.is_empty())
            || self
                .resolver
                .generic_param_kinds(def_id)
                .is_some_and(|kinds| !kinds.is_empty())
    }

    /// True when every declared generic parameter of `def_id` carries a default. A missing
    /// descriptor list is not a defaults proof: those declarations keep the raw admission.
    fn declared_params_all_default(&self, def_id: crate::DefId) -> bool {
        self.resolver
            .generic_param_descriptors(def_id)
            .is_some_and(|descriptors| {
                !descriptors.is_empty()
                    && descriptors
                        .iter()
                        .all(|descriptor| descriptor.default.is_some())
            })
    }

    /// Lower a named declaration's explicit prefix and append its declared
    /// trailing defaults. Positional explicit arguments are sort-checked, only a defaulted suffix
    /// may be omitted, and a required omission returns `None` after an arity diagnostic. Argument
    /// kind errors can instead produce recovery arguments in `Some`. Without descriptors, the
    /// declaration-kind list (if present) directs lowering but supplies no defaults.
    pub(super) fn lower_declared_applied_args(
        &mut self,
        def_id: crate::DefId,
        params: &[GenericArgExpr],
    ) -> Option<Vec<AppliedArg>> {
        let descriptors = self
            .resolver
            .generic_param_descriptors(def_id)
            .map(ToOwned::to_owned);
        let Some(descriptors) = descriptors else {
            let kinds = self
                .resolver
                .generic_param_kinds(def_id)
                .map(ToOwned::to_owned);
            return Some(self.lower_applied_args_directed(kinds.as_deref(), params, None));
        };

        if !crate::types::generic_explicit_prefix_len_in_range(&descriptors, params.len()) {
            self.error(radix_diagnostics::DiagnosticId::GenericArgumentArityMismatch);
            return None;
        }

        let kinds: Vec<GenericParamKind> = descriptors
            .iter()
            .map(|param| match param.sort {
                crate::GenericParamSort::Type => GenericParamKind::Type,
                crate::GenericParamSort::Size => GenericParamKind::Size,
                crate::GenericParamSort::Policy => GenericParamKind::Policy,
            })
            .collect();
        let mut args = self.lower_applied_args_directed(
            Some(&kinds[..params.len()]),
            params,
            Some(&descriptors),
        );
        for descriptor in descriptors.iter().skip(params.len()) {
            let Some(default) = &descriptor.default else {
                // This is only reachable for a malformed non-trailing
                // declaration default. Keep the binder fail-closed.
                self.error(radix_diagnostics::DiagnosticId::GenericArgumentArityMismatch);
                return None;
            };
            args.push(match default {
                SemanticGenericParamDefault::Type(ty) => AppliedArg::Type(*ty),
                SemanticGenericParamDefault::Size(value) => {
                    AppliedArg::Size(self.types.intern_index(IndexExpr::Literal(*value)))
                }
                SemanticGenericParamDefault::PolicyName(member) => {
                    AppliedArg::Policy(radix_types::GenericPolicyArg::Policy(*member))
                }
                SemanticGenericParamDefault::Policy(policy) => AppliedArg::Policy(*policy),
            });
        }
        Some(args)
    }

    /// Lower applied arguments under an ordered declaration-kind list.
    ///
    /// `None` uses syntax-directed lowering for heads with unknown declaration kinds. A known
    /// list dictates each argument's sort; mismatches produce positional recovery values. If
    /// lengths differ, an arity diagnostic is recorded and `zip` processes only the shared
    /// prefix, so the returned vector is not a proof of a complete application.
    fn lower_applied_args_directed(
        &mut self,
        kinds: Option<&[GenericParamKind]>,
        params: &[GenericArgExpr],
        descriptors: Option<&[radix_types::GenericParamDescriptor]>,
    ) -> Vec<AppliedArg> {
        let Some(kinds) = kinds else {
            return params
                .iter()
                .map(|arg| self.lower_applied_arg(arg))
                .collect();
        };
        if kinds.len() != params.len() {
            self.error(radix_diagnostics::DiagnosticId::GenericArgumentArityMismatch);
        }
        params
            .iter()
            .zip(kinds.iter())
            .enumerate()
            .map(|(index, (arg, kind))| {
                let lowered = match kind {
                    GenericParamKind::Type => match arg {
                        GenericArgExpr::Size(_) | GenericArgExpr::Policy { .. } => {
                            self.error(
                                radix_diagnostics::DiagnosticId::GenericArgumentKindMismatch,
                            );
                            AppliedArg::Type(self.types.intern(Type::Error))
                        }
                        GenericArgExpr::Name(ident) if self.is_declared_index_param(ident.name) => {
                            self.error(
                                radix_diagnostics::DiagnosticId::GenericArgumentKindMismatch,
                            );
                            AppliedArg::Type(self.types.intern(Type::Error))
                        }
                        _ => AppliedArg::Type(self.lower_generic_type_arg(arg)),
                    },
                    GenericParamKind::Size => match arg {
                        GenericArgExpr::Policy { .. } => {
                            self.error(
                                radix_diagnostics::DiagnosticId::GenericArgumentKindMismatch,
                            );
                            AppliedArg::Size(self.types.intern_index(IndexExpr::Unspecified))
                        }
                        GenericArgExpr::Type(ty)
                            if !matches!(ty.kind, TypeExprKind::Infer)
                                && !self.type_arg_names_an_index(&ty.kind) =>
                        {
                            self.error(
                                radix_diagnostics::DiagnosticId::GenericArgumentKindMismatch,
                            );
                            AppliedArg::Size(self.types.intern_index(IndexExpr::Unspecified))
                        }
                        GenericArgExpr::Name(ident)
                            if !self.is_declared_index_param(ident.name)
                                && !matches!(
                                    self.lexical_generic_param_kind(ident.name),
                                    Some(GenericParamKind::Size)
                                ) =>
                        {
                            self.error(
                                radix_diagnostics::DiagnosticId::GenericArgumentKindMismatch,
                            );
                            AppliedArg::Size(self.types.intern_index(IndexExpr::Unspecified))
                        }
                        _ => AppliedArg::Size(
                            self.lower_generic_index_arg(arg)
                                .unwrap_or_else(|| self.types.intern_index(IndexExpr::Unspecified)),
                        ),
                    },
                    GenericParamKind::Policy => match arg {
                        GenericArgExpr::Policy { name, .. } => AppliedArg::Policy(
                            self.lower_generic_policy_arg(
                                name,
                                descriptors
                                    .and_then(|descriptors| descriptors.get(index))
                                    .and_then(|descriptor| descriptor.domain.as_ref()),
                            ),
                        ),
                        GenericArgExpr::PolicyInfer { span } => {
                            AppliedArg::Policy(self.lower_via_infer_policy_arg(*span))
                        }
                        GenericArgExpr::Type(ty) if matches!(ty.kind, TypeExprKind::Infer) => {
                            self.push_error(
                                radix_diagnostics::DiagnosticId::PolicyHoleRequiresVia,
                                crate::SemanticErrorKind::LoweringError,
                                Vec::new(),
                                ty.span,
                            );
                            AppliedArg::Policy(radix_types::GenericPolicyArg::Policy(
                                self.interner.intern(""),
                            ))
                        }
                        _ => {
                            self.error(
                                radix_diagnostics::DiagnosticId::GenericArgumentKindMismatch,
                            );
                            AppliedArg::Policy(radix_types::GenericPolicyArg::Policy(
                                self.interner.intern(""),
                            ))
                        }
                    },
                };
                match lowered {
                    AppliedArg::Size(index) => self.capture_applied_size_form(index),
                    AppliedArg::Policy(policy) => self.capture_applied_policy_form(policy),
                    AppliedArg::Type(_) => {}
                }
                lowered
            })
            .collect()
    }

    /// True when `name` resolves to a declared `PolicyParam` symbol.
    fn is_declared_policy_param(&self, name: radix_lexer::Symbol) -> bool {
        self.resolver
            .lookup(name)
            .and_then(|def_id| self.resolver.get_symbol(def_id))
            .is_some_and(|symbol| symbol.kind == crate::SymbolKind::PolicyParam)
    }

    /// Lower an explicit `via <ident>` argument to a forwarded parameter or concrete policy.
    fn lower_generic_policy_arg(
        &mut self,
        ident: &Ident,
        domain: Option<&radix_types::PolicyDomain>,
    ) -> radix_types::GenericPolicyArg {
        match self.lexical_generic_param_kind(ident.name) {
            Some(GenericParamKind::Policy) => radix_types::GenericPolicyArg::Param(ident.name),
            Some(GenericParamKind::Type | GenericParamKind::Size) => {
                self.error(radix_diagnostics::DiagnosticId::GenericArgumentKindMismatch);
                radix_types::GenericPolicyArg::Policy(ident.name)
            }
            None => {
                if self.is_declared_policy_param(ident.name) {
                    radix_types::GenericPolicyArg::Param(ident.name)
                } else if domain.is_some() {
                    // Both named enum domains and inline `[...]` listed domains
                    // compare their members as literal authored identities.
                    radix_types::GenericPolicyArg::Policy(ident.name)
                } else {
                    let word = self.interner.resolve(ident.name).to_owned();
                    if let Some(canonical) = super::policy_domain::canonical_direction_policy_word(
                        &word,
                        self.locale_pack,
                    )
                    .or_else(|| {
                        super::policy_domain::canonical_builtin_policy_word(&word, self.locale_pack)
                    }) {
                        let sym = self.interner.intern(canonical);
                        radix_types::GenericPolicyArg::Policy(sym)
                    } else if self.locale_pack.is_some()
                        && (super::policy_domain::is_canonical_direction_key(&word)
                            || super::policy_domain::canonical_builtin_policy_word(&word, None)
                                .is_some())
                    {
                        // Seal foreign-locale direction and reduction keys on
                        // unrestricted policy slots before canonical keys enter the type table.
                        self.push_error(
                            radix_diagnostics::DiagnosticId::GenericPolicyArgInvalid,
                            crate::SemanticErrorKind::OperandTypesInvalid,
                            vec![DiagnosticArg::new("policy", word)],
                            ident.span,
                        );
                        radix_types::GenericPolicyArg::Policy(self.interner.intern(""))
                    } else {
                        radix_types::GenericPolicyArg::Policy(ident.name)
                    }
                }
            }
        }
    }

    /// Lower a `via _` policy inference hole.
    ///
    /// A signature position refuses the hole outright; elsewhere it becomes a
    /// fresh unsolved policy variable that must be solved or refused before
    /// code generation.
    fn lower_via_infer_policy_arg(
        &mut self,
        span: radix_lexer::Span,
    ) -> radix_types::GenericPolicyArg {
        if self.signature_type_nesting > 0 {
            self.push_error(
                radix_diagnostics::DiagnosticId::PolicyHoleInSignature,
                crate::SemanticErrorKind::LoweringError,
                Vec::new(),
                span,
            );
            return radix_types::GenericPolicyArg::Policy(self.interner.intern(""));
        }
        radix_types::GenericPolicyArg::Infer(self.types.fresh_policy_var())
    }

    /// True when a `Type(Named(…))` argument names a compile-time index — a
    /// NATURAL digit spelling or a declared index/magnitudo param — and so
    /// binds a `magnitudo` slot instead of mismatching.
    fn type_arg_names_an_index(&self, kind: &TypeExprKind) -> bool {
        let TypeExprKind::Named(ident, nested) = kind else {
            return false;
        };
        if !nested.is_empty() {
            return false;
        }
        radix_types::parse_natural_capacity(self.interner.resolve(ident.name)).is_some()
            || self.is_declared_index_param(ident.name)
            || matches!(
                self.lexical_generic_param_kind(ident.name),
                Some(GenericParamKind::Size)
            )
    }

    /// True when a bare identifier resolves to a known type in the current
    /// scope or active locale pack without emitting diagnostics.
    pub(super) fn is_known_bare_type_name(
        &self,
        name: radix_lexer::Symbol,
        has_builtin_head: bool,
    ) -> bool {
        if self.is_lexical_type_param(name)
            || self.resolver.lookup_type(name).is_some()
            || self.resolver.lookup_selective_import_type(name).is_some()
        {
            return true;
        }
        if self.resolver.has_user_type_binding(name) {
            return false;
        }
        let name_str = self.interner.resolve(name);
        has_builtin_head
            || self
                .locale_pack
                .and_then(|pack| pack.type_binding_kind(name_str))
                .is_some()
            || BuiltinTensorEdgePolicy::from_latin(name_str).is_some()
    }

    /// Resolve a named type spelling before generic application.
    ///
    /// Primitive and collection names are language-owned spellings with fixed
    /// arity rules. User names must resolve to symbols that actually denote
    /// types; values, functions, and unresolved names become `Type::Error`
    /// rather than leaking expression-level definitions into type syntax.
    ///
    /// Local declaration descriptors supply trailing defaults. Imported heads reuse their imported
    /// identity and available kind metadata, rather than synthesizing a nominal definition here.
    /// A bare selective import returns that type directly; unlike the qualified import path, this
    /// branch does not independently require explicit generic arguments.
    fn lower_named_type(
        &mut self,
        name: &Ident,
        head: Option<BuiltinTypeHead>,
        params: &[GenericArgExpr],
    ) -> TypeId {
        self.current_span = name.span;

        if self.is_lexical_type_param(name.name) {
            return self.types.intern(Type::Param(name.name));
        }

        let name_text = self.interner.resolve(name.name).to_owned();
        let name_str = name_text.as_str();

        // Consult user-declared, type-parameter, and selectively imported
        // bindings under the authored identifier before dispatching to any
        // built-in head or locale-pack alias.
        if !self.resolver.has_user_type_binding(name.name) {
            if let Some(ty) = self.lower_primitive_named_type(head, name_str, params) {
                return ty;
            }

            if let Some(ty) = self.lower_frame_named_type(name, head, params) {
                return ty;
            }
        }

        // Applied NATURAL (`linear_from_raw<2, 2, 2>`) is interned as Param so
        // call-site typecheck can bind magnitudo slots. Digit spellings are not
        // type names.
        if params.is_empty() && radix_types::parse_natural_capacity(name_str).is_some() {
            return self.types.intern(Type::Param(name.name));
        }

        let def_id = if let Some(def_id) = self.resolver.lookup_type(name.name) {
            Some(def_id)
        } else if !self.resolver.has_user_type_binding(name.name) {
            head.and_then(|head| self.builtin_nominal_def_id(head))
        } else {
            None
        };

        let Some(def_id) = def_id else {
            // Selective and qualified imports must share the imported TypeId, rather than
            // manufacturing a new local nominal identity from the authored spelling.
            if let Some(type_id) = self.resolver.lookup_selective_import_type(name.name) {
                if matches!(self.types.get(type_id), Type::Space(_)) {
                    return self.types.intern(Type::Error);
                }
                if let Some(heap) = self.lower_imported_heap_alias(type_id, params) {
                    return heap;
                }
                self.record_imported_named_head(type_id, vec![name.name], !params.is_empty());
                if let Some(def_id) = self.imported_nominal_def_id(type_id)
                    && self.resolver.generic_param_descriptors(def_id).is_some()
                {
                    if params.is_empty() {
                        if self.allow_bare_generic_construction
                            && self.has_declared_generic_params(def_id)
                            && self.declared_params_all_default(def_id)
                            && let Some(args) = self.lower_declared_applied_args(def_id, params)
                        {
                            return self.types.intern(Type::Applied(type_id, args));
                        }
                        return type_id;
                    }
                    let Some(args) = self.lower_declared_applied_args(def_id, params) else {
                        return self.types.intern(Type::Error);
                    };
                    if args.is_empty() {
                        return type_id;
                    }
                    return self.types.intern(Type::Applied(type_id, args));
                }
                if params.is_empty() {
                    return type_id;
                }
                let decl_kinds = self
                    .resolver
                    .lookup_selective_import_decl_param_kinds(name.name);
                let args = self.lower_applied_args_directed(decl_kinds.as_deref(), params, None);
                return self.types.intern(Type::Applied(type_id, args));
            }
            self.error(radix_diagnostics::DiagnosticId::UnknownTypeName);
            return self.types.intern(Type::Error);
        };

        // Authored-form capture: record the resolved user definition so the
        // completed head can carry the authored spelling beside its identity.
        if let Some(frame) = self.form_frames.last_mut() {
            frame.named = Some((def_id, vec![name.name]));
        }

        let Some(symbol) = self.resolver.get_symbol(def_id) else {
            self.error(radix_diagnostics::DiagnosticId::MissingTypeSymbolInfo);
            return self.types.intern(Type::Error);
        };

        let symbol_kind = symbol.kind;
        let symbol_name = symbol.name;
        let original_ty = symbol.ty;
        let symbol_ty = self.resolver.resolved_builtin_alias(def_id, self.types);
        if original_ty.is_none()
            && symbol_ty.is_some()
            && let Some(symbol) = self.resolver.get_symbol_mut(def_id)
        {
            symbol.ty = symbol_ty;
        }
        let base = match symbol_kind {
            crate::SymbolKind::Struct => self.types.intern(Type::Struct(def_id)),
            crate::SymbolKind::Enum => self.types.intern(Type::Enum(def_id)),
            crate::SymbolKind::Interface => self.types.intern(Type::Interface(def_id)),
            crate::SymbolKind::Space => self.types.intern(Type::Error),
            crate::SymbolKind::TypeAlias => {
                let resolved = symbol_ty.or_else(|| {
                    (def_id.is_builtin() && name_str == radix_lexer::RATIONAL_TYPE_KEY)
                        .then(|| self.types.rational())
                });
                if let Some(resolved) = resolved {
                    let body = crate::index::freshen_alias_index_holes(self.types, resolved);
                    self.types.intern(Type::Alias(def_id, body))
                } else {
                    self.error(radix_diagnostics::DiagnosticId::MissingResolvedTypeAlias);
                    self.types.intern(Type::Error)
                }
            }
            crate::SymbolKind::TypeParam => self.types.intern(Type::Param(symbol_name)),
            _ => {
                self.error(radix_diagnostics::DiagnosticId::TypeNameNotType);
                self.types.intern(Type::Error)
            }
        };

        let has_declared_params = self.has_declared_generic_params(def_id);
        if params.is_empty() && (!has_declared_params || self.allow_bare_generic_construction) {
            // Under the construction admission a bare generic name admits because construction
            // infers the witnesses — except when every declared parameter carries a default:
            // then zero-argument application applies the trailing defaults, giving field
            // checking and MIR construction the substituted types instead of the raw nominal.
            if self.allow_bare_generic_construction
                && has_declared_params
                && self.declared_params_all_default(def_id)
                && let Some(args) = self.lower_declared_applied_args(def_id, params)
            {
                return self.types.intern(Type::Applied(base, args));
            }
            return base;
        }

        let Some(args) = self.lower_declared_applied_args(def_id, params) else {
            return self.types.intern(Type::Error);
        };
        if args.is_empty() {
            return base;
        }
        // Preserve the alias identity while substituting a type-only body. Size witnesses must
        // stay in Applied arguments for index-aware substitution, not enter the type-only map.
        if symbol_kind == crate::SymbolKind::TypeAlias && has_declared_params {
            let descriptors = self
                .resolver
                .generic_param_descriptors(def_id)
                .map(ToOwned::to_owned);
            if let Some(descriptors) = descriptors {
                let has_non_type_params = descriptors.iter().any(|descriptor| {
                    matches!(
                        descriptor.sort,
                        crate::GenericParamSort::Size | crate::GenericParamSort::Policy
                    )
                });
                let has_non_type_args = args
                    .iter()
                    .any(|arg| matches!(arg, AppliedArg::Size(_) | AppliedArg::Policy(_)));
                if !has_non_type_params && !has_non_type_args {
                    let vars: FxHashMap<_, _> = descriptors
                        .iter()
                        .zip(&args)
                        .filter_map(|(descriptor, arg)| match arg {
                            AppliedArg::Type(ty) => Some((descriptor.name, *ty)),
                            AppliedArg::Size(_) | AppliedArg::Policy(_) => None,
                        })
                        .collect();
                    if let Type::Alias(alias, body) = self.types.get(base).clone() {
                        let body = crate::index::substitute_alias_params(self.types, body, &vars);
                        return self.types.intern(Type::Alias(alias, body));
                    }
                }
            }
        }
        self.types.intern(Type::Applied(base, args))
    }

    /// Resolve compiler-registered nominal built-ins (`sermo`, `status`, `meus`,
    /// `tuus`, `forma`, `trapped`, `erratum`) by typed head when the authored
    /// identifier is not shadowed by a user declaration or selective import.
    fn builtin_nominal_def_id(&self, head: BuiltinTypeHead) -> Option<crate::DefId> {
        match head {
            BuiltinTypeHead::Channel => self.resolver.builtin_sermo_def_id(),
            BuiltinTypeHead::Status => self.resolver.builtin_status_def_id(),
            BuiltinTypeHead::SendView => self.resolver.builtin_meus_def_id(),
            BuiltinTypeHead::ReceiveView => self.resolver.builtin_tuus_def_id(),
            BuiltinTypeHead::Template => self.resolver.builtin_forma_def_id(),
            BuiltinTypeHead::Trapped => self.resolver.builtin_trapped_def_id(),
            BuiltinTypeHead::Error => self
                .interner
                .lookup(BuiltinTypeHead::Error.canonical_name())
                .and_then(|sym| self.resolver.lookup_type(sym))
                .filter(|def_id| def_id.is_builtin()),
            _ => None,
        }
    }

    /// Lower the builtin primitive, word-policy, width, and SQL-row names.
    ///
    /// Returns `None` when `name_str` is not one of these builtins, so the caller can continue
    /// with frame and user-type lookup. A recognized name returns `Some` even when its arguments
    /// are invalid and the ID denotes `Type::Error`; that failure must not fall through to a
    /// user declaration of the same name.
    fn lower_primitive_named_type(
        &mut self,
        head: Option<BuiltinTypeHead>,
        name_str: &str,
        params: &[GenericArgExpr],
    ) -> Option<TypeId> {
        if let Some(ty) = self.lower_locale_pack_type(name_str, params) {
            return Some(ty);
        }

        // The parser canonicalizes localized policy markers to their Latin
        // identities before HIR lowering. Resolve those identities directly
        // into the tagged marker type, even when the source surface was
        // localized (for example English `clamp` → canonical `clampa`).
        if let Some(policy) = BuiltinTensorEdgePolicy::from_latin(name_str) {
            return Some(self.lower_tensor_edge_policy_type(policy, params));
        }

        match head {
            Some(BuiltinTypeHead::Rational) => {
                if !params.is_empty() {
                    self.error(radix_diagnostics::DiagnosticId::PrimitiveParams);
                    return Some(self.types.intern(Type::Error));
                }
                return Some(self.types.rational());
            }
            Some(BuiltinTypeHead::Signed) => {
                return Some(self.lower_primitive_type(Primitive::Signed, params));
            }
            Some(BuiltinTypeHead::Unsigned) => {
                return Some(self.lower_primitive_type(Primitive::Unsigned, params));
            }
            Some(BuiltinTypeHead::Bits) => {
                self.error(radix_diagnostics::DiagnosticId::BareBitsRequiresWidth);
                return Some(self.types.intern(Type::Error));
            }
            Some(BuiltinTypeHead::Decimal) => {
                return Some(self.lower_primitive_type(Primitive::Decimal, params));
            }
            Some(BuiltinTypeHead::Primitive(prim)) => {
                return Some(self.lower_primitive_type(prim, params));
            }
            Some(BuiltinTypeHead::IntPolicy(IntPolicy::Wrapping)) => {
                return Some(self.lower_modular_word_type(params));
            }
            Some(BuiltinTypeHead::IntPolicy(IntPolicy::Saturating)) => {
                return Some(self.lower_saturating_word_type(params));
            }
            Some(BuiltinTypeHead::IntPolicy(IntPolicy::Trapping)) => {
                return Some(self.lower_trapping_word_type(params));
            }
            Some(BuiltinTypeHead::Words) => {
                return Some(self.lower_words_type(params));
            }
            Some(BuiltinTypeHead::Pages) => {
                return Some(self.lower_pages_type(params));
            }
            _ => {}
        }

        if let Some((_, bit_count)) = crate::numeric_width::parse_out_of_range_int_width(name_str) {
            if !params.is_empty() {
                self.error(radix_diagnostics::DiagnosticId::SemanticWidthMarkerParams008);
                return Some(self.types.intern(Type::Error));
            }
            self.push_error(
                radix_diagnostics::DiagnosticId::IntBitWidthOutOfRange,
                crate::SemanticErrorKind::OperandTypesInvalid,
                vec![
                    DiagnosticArg::new("width", name_str.to_owned()),
                    DiagnosticArg::new("count", bit_count.to_string()),
                ],
                self.current_span,
            );
            return Some(self.types.intern(Type::Error));
        }

        if crate::numeric_width::is_standalone_width_name(name_str) {
            if crate::numeric_width::has_range_arg(params) {
                // The policy word is mandatory with a range (`u8<0‥8>` is
                // refused), so the edge behaviour is always visible.
                self.error(radix_diagnostics::DiagnosticId::RangedPolicyWordRequired);
                return Some(self.types.intern(Type::Error));
            }
            let Some(type_params) = generic_type_exprs(params) else {
                self.error(radix_diagnostics::DiagnosticId::GenericSizeArgumentInTypePosition);
                return Some(self.types.intern(Type::Error));
            };
            let mut issues = Vec::new();
            let Some(ty) = crate::numeric_width::lower_standalone_width_type(
                name_str,
                &type_params,
                self.types,
                &mut |issue| issues.push(issue),
            ) else {
                self.error(radix_diagnostics::DiagnosticId::StandaloneWidthInternal);
                return Some(self.types.intern(Type::Error));
            };
            if let Some(issue) = issues.first() {
                self.error(width_lower_diagnostic_id(*issue));
            }
            return Some(ty);
        }

        // The dynamic SQL-row carrier is a text-keyed map with value cells.
        if head == Some(BuiltinTypeHead::Series) {
            if !params.is_empty() {
                self.error(radix_diagnostics::DiagnosticId::SeriesParams);
                return Some(self.types.intern(Type::Error));
            }
            let text = self.types.primitive(Primitive::String);
            let value = self.types.primitive(Primitive::Value);
            return Some(self.types.map(text, value));
        }

        if head == Some(BuiltinTypeHead::TensorFamily(TensorFamilyKind::Range)) {
            if params.len() != 1 && params.len() != 2 {
                self.error(radix_diagnostics::DiagnosticId::IntervalArity);
                return Some(self.types.intern(Type::Error));
            }
            let bound = self.lower_generic_type_arg(&params[0]);
            if !crate::is_intervallum_bound_type(self.types, bound) {
                self.error(radix_diagnostics::DiagnosticId::IntervalBound);
                return Some(self.types.intern(Type::Error));
            }
            let Some(step_arg) = params.get(1) else {
                return Some(self.types.intervallum(bound));
            };
            let step = match crate::passes::resolve::intervallum_step_index(step_arg, self.types) {
                Ok(step) => step,
                Err(issue) => {
                    self.error(sem008_diagnostic_id_from_issue(issue));
                    return Some(self.types.intern(Type::Error));
                }
            };
            if !crate::passes::resolve::is_integer_intervallum_bound(self.types, bound) {
                self.error(radix_diagnostics::DiagnosticId::IntervalStepBoundNotInteger);
                return Some(self.types.intern(Type::Error));
            }
            return Some(self.types.intervallum_with_step(bound, step));
        }

        None
    }

    /// Lower the builtin frame, shape, tuple, ratio, and collection names.
    ///
    /// Returns `None` when `name_str` is not one of these builtins.
    fn lower_frame_named_type(
        &mut self,
        name: &Ident,
        head: Option<BuiltinTypeHead>,
        params: &[GenericArgExpr],
    ) -> Option<TypeId> {
        match head? {
            BuiltinTypeHead::Channel if !params.is_empty() => {
                // Bare `sermo` resolves through the ordinary builtin symbol; only an explicit
                // opener/reply pair needs the typed conversation carrier here.
                let Some(def_id) = crate::builtins::frame_types::sermo_def_id(self.resolver) else {
                    self.error(radix_diagnostics::DiagnosticId::StreamMissingBuiltin);
                    return Some(self.types.intern(Type::Error));
                };
                let [opener, reply] = params else {
                    self.error(radix_diagnostics::DiagnosticId::StreamArity);
                    return Some(self.types.intern(Type::Error));
                };
                let opener = self.lower_generic_type_arg(opener);
                let reply = self.lower_generic_type_arg(reply);
                // Record the builtin identity beside both authored child forms. Finalization
                // erases the typed conversation carrier, but re-emission still needs its spelled
                // opener/reply arguments rather than just the bare semantic frame.
                if let Some(frame) = self.form_frames.last_mut() {
                    frame.named = Some((def_id, vec![name.name]));
                }
                Some(crate::builtins::frame_types::sermo_typed_type_id(
                    self.types, def_id, opener, reply,
                ))
            }
            BuiltinTypeHead::Frame => {
                let Some(def_id) = crate::builtins::frame_types::scrinium_def_id(self.resolver)
                else {
                    self.error(radix_diagnostics::DiagnosticId::ScriniumMissingBuiltin);
                    return Some(self.types.intern(Type::Error));
                };
                let payload_ty = match params {
                    [] => self.types.primitive(Primitive::Value),
                    [payload] => self.lower_generic_type_arg(payload),
                    _ => {
                        self.error(radix_diagnostics::DiagnosticId::ScriniumArity);
                        return Some(self.types.intern(Type::Error));
                    }
                };
                // Authored-form capture: the frame word names the builtin
                // definition. Its witness stays `scrinium<T>` (unlike the erased
                // conversation type), so the payload child keeps its form.
                if let Some(frame) = self.form_frames.last_mut() {
                    frame.named = Some((def_id, vec![name.name]));
                }
                Some(crate::builtins::frame_types::scrinium_payload_type_id(
                    self.types, def_id, payload_ty,
                ))
            }
            BuiltinTypeHead::TensorFamily(TensorFamilyKind::Atomic) => {
                if params.len() == 1 {
                    self.error(radix_diagnostics::DiagnosticId::AtomicCompilerOwnedSyntax);
                } else {
                    self.error(radix_diagnostics::DiagnosticId::SemanticAtomicArity);
                }
                Some(self.types.intern(Type::Error))
            }
            BuiltinTypeHead::TensorFamily(TensorFamilyKind::Tensor) => {
                if params.is_empty() {
                    self.error(radix_diagnostics::DiagnosticId::SemanticTensorIncomplete);
                } else {
                    self.error(radix_diagnostics::DiagnosticId::SemanticTensorMissingShape);
                }
                Some(self.types.intern(Type::Error))
            }
            BuiltinTypeHead::TensorFamily(TensorFamilyKind::Sparse) => {
                if params.is_empty() {
                    self.error(radix_diagnostics::DiagnosticId::SemanticSparsaIncomplete);
                } else {
                    self.error(radix_diagnostics::DiagnosticId::SemanticSparsaMissingShape);
                }
                Some(self.types.intern(Type::Error))
            }
            BuiltinTypeHead::TensorFamily(TensorFamilyKind::Matrix) => {
                if params.is_empty() {
                    self.error(radix_diagnostics::DiagnosticId::SemanticMatrixIncomplete);
                } else {
                    self.error(radix_diagnostics::DiagnosticId::SemanticMatrixMissingShape);
                }
                Some(self.types.intern(Type::Error))
            }
            BuiltinTypeHead::Tuple => Some(self.lower_iuncta_type(params)),
            BuiltinTypeHead::Record => Some(self.lower_ratio_type(params)),
            BuiltinTypeHead::Complex => Some(self.lower_complex_type(params)),
            BuiltinTypeHead::Collection(collection) => {
                Some(self.lower_collection_type(collection, params))
            }
            _ => None,
        }
    }

    /// Lower `iuncta<...>` into a monomorphic tuple, including the empty tuple.
    ///
    /// Each slot must be an explicit type node; malformed or union-hole slots become error
    /// children rather than deleting positions. Ordinary `_` holes are left for inference.
    fn lower_iuncta_type(&mut self, params: &[GenericArgExpr]) -> TypeId {
        let elements: Vec<TypeId> = params
            .iter()
            .map(|param| {
                let GenericArgExpr::Type(param) = param else {
                    self.error(radix_diagnostics::DiagnosticId::TupleTypeArgShape);
                    return self.types.intern(Type::Error);
                };
                if matches!(param.kind, TypeExprKind::UnionHole) {
                    // A standalone ∪ is a heterogeneous accumulation hole for
                    // collection elements, not a valid monomorphic tuple
                    // position. Reject it here so the issue points at the
                    // offending iuncta element instead of leaking WARN017.
                    self.current_span = param.span;
                    self.error(radix_diagnostics::DiagnosticId::TupleUnionTypeArgUnsupported);
                    self.types.intern(Type::Error)
                } else {
                    self.lower_nested_type(param)
                }
            })
            .collect();
        self.types.tuple(elements)
    }

    /// Lower `complex<T>` (`la`: `complexus<T>`) into `Type::Complex(T)`.
    ///
    /// Admits bare signed IEEE binary float components (`S = 1, M >= 1`) plus
    /// generic/inference/symbolic placeholders validated on specialization.
    fn lower_complex_type(&mut self, params: &[GenericArgExpr]) -> TypeId {
        if params.len() != 1 {
            self.error(radix_diagnostics::DiagnosticId::ComplexArity);
            return self.types.intern(Type::Error);
        }
        let GenericArgExpr::Type(param) = &params[0] else {
            self.error(radix_diagnostics::DiagnosticId::ComplexComponentNotBinaryFloat);
            return self.types.intern(Type::Error);
        };
        if matches!(param.kind, TypeExprKind::UnionHole) {
            self.current_span = param.span;
            self.error(radix_diagnostics::DiagnosticId::ComplexComponentNotBinaryFloat);
            return self.types.intern(Type::Error);
        }
        let component = self.lower_nested_type(param);
        match radix_types::validate_complex_component(self.types, component) {
            Ok(_) => self.types.complex(component),
            Err(issue) => {
                self.current_span = param.span;
                self.error(complex_component_diagnostic_id(issue));
                self.types.intern(Type::Error)
            }
        }
    }

    /// Lower `ratio<label: T, …>` into interned `Type::Record`.
    ///
    /// Labels supply the semantic field-map keys; source order is not part of that map. The
    /// parser is expected to supply a label on every slot: this helper silently skips unlabeled
    /// slots and diagnoses/skips non-type arguments. `_` remains an inference hole; a standalone
    /// `∪` becomes an error field type with a slot-specific diagnostic rather than a later
    /// unsolved-union warning.
    fn lower_ratio_type(&mut self, params: &[GenericArgExpr]) -> TypeId {
        let mut fields = Vec::with_capacity(params.len());
        for arg in params {
            let GenericArgExpr::Type(param) = arg else {
                self.error(radix_diagnostics::DiagnosticId::RatioTypeArgShape);
                continue;
            };
            let Some(label) = param.iuncta_label.as_ref() else {
                continue;
            };
            let ty = if matches!(param.kind, TypeExprKind::UnionHole) {
                self.current_span = param.span;
                self.error(radix_diagnostics::DiagnosticId::RatioUnionTypeArgUnsupported);
                self.types.intern(Type::Error)
            } else {
                self.lower_nested_type(param)
            };
            fields.push((label.name, ty));
        }
        self.types.record(fields)
    }

    /// Dispatch locale-pack bindings that have direct semantic constructors here.
    ///
    /// `None` means no pack, no binding, or a family deliberately handled by canonical-name or
    /// dedicated syntax paths. `Some(Type::Error)` instead means a recognized binding failed.
    fn lower_locale_pack_type(&mut self, name: &str, params: &[GenericArgExpr]) -> Option<TypeId> {
        let pack = self.locale_pack?;
        let binding = pack.type_binding_kind(name).or_else(|| {
            (name == radix_lexer::RATIONAL_TYPE_KEY
                || pack
                    .deprecated_type(name)
                    .is_some_and(|entry| entry.key == radix_lexer::RATIONAL_TYPE_KEY))
            .then_some(crate::locale::TypeBindingKind::Rational)
        })?;
        match binding {
            crate::locale::TypeBindingKind::Primitive(prim) => {
                Some(self.lower_primitive_type(prim, params))
            }
            crate::locale::TypeBindingKind::Rational => {
                if !params.is_empty() {
                    self.error(radix_diagnostics::DiagnosticId::PrimitiveParams);
                    return Some(self.types.intern(Type::Error));
                }
                Some(self.types.rational())
            }
            crate::locale::TypeBindingKind::Collection(collection) => {
                Some(self.lower_collection_type(collection, params))
            }
            crate::locale::TypeBindingKind::ModularWord => {
                Some(self.lower_modular_word_type(params))
            }
            crate::locale::TypeBindingKind::SaturatingWord => {
                Some(self.lower_saturating_word_type(params))
            }
            crate::locale::TypeBindingKind::TrappingWord => {
                Some(self.lower_trapping_word_type(params))
            }
            crate::locale::TypeBindingKind::TensorEdgePolicy(policy) => {
                Some(self.lower_tensor_edge_policy_type(policy, params))
            }
            crate::locale::TypeBindingKind::Ratio => Some(self.lower_ratio_type(params)),
            crate::locale::TypeBindingKind::Words => Some(self.lower_words_type(params)),
            crate::locale::TypeBindingKind::Pages => Some(self.lower_pages_type(params)),
            crate::locale::TypeBindingKind::Complex => Some(self.lower_complex_type(params)),
            crate::locale::TypeBindingKind::ParamSigned => {
                Some(self.lower_primitive_type(Primitive::Signed, params))
            }
            crate::locale::TypeBindingKind::ParamUnsigned => {
                Some(self.lower_primitive_type(Primitive::Unsigned, params))
            }
            crate::locale::TypeBindingKind::ParamBits => {
                self.error(radix_diagnostics::DiagnosticId::BareBitsRequiresWidth);
                Some(self.types.intern(Type::Error))
            }
            crate::locale::TypeBindingKind::ParamDecimal => {
                Some(self.lower_primitive_type(Primitive::Decimal, params))
            }
            // Shape families require dedicated TypeExprKind nodes, not a flat argument list.
            // Other rows have no direct constructor in this locale dispatcher and continue
            // through canonical-name lookup. In particular, bare series keeps its dynamic
            // row-map special case and frame names use registered builtin definitions.
            crate::locale::TypeBindingKind::TensorFamily(_)
            | crate::locale::TypeBindingKind::Relational(_)
            | crate::locale::TypeBindingKind::Erratum
            | crate::locale::TypeBindingKind::Trapped
            | crate::locale::TypeBindingKind::FaultFamily(_)
            | crate::locale::TypeBindingKind::Frame(_) => None,
        }
    }

    /// Intern a policy marker with no arguments; any supplied argument is a primitive-arity error.
    fn lower_tensor_edge_policy_type(
        &mut self,
        policy: crate::BuiltinTensorEdgePolicy,
        params: &[GenericArgExpr],
    ) -> TypeId {
        if !params.is_empty() {
            self.error(radix_diagnostics::DiagnosticId::PrimitiveParams);
            return self.types.intern(Type::Error);
        }
        self.types.tensor_edge_policy(policy)
    }

    /// Route capacity-bearing text and precision-bearing instants before rejecting primitive args.
    ///
    /// Width spellings and integer-policy wrappers use their separate named-type paths; this
    /// constructor otherwise accepts only a bare primitive and records an error on parameters.
    fn lower_primitive_type(&mut self, prim: Primitive, params: &[GenericArgExpr]) -> TypeId {
        // text/ascii capacities are index arguments, not types. Handle them before the
        // type-only adapter so literal and symbolic capacities enter the shared index arena.
        if matches!(prim, Primitive::Ascii | Primitive::String) {
            return self.lower_bounded_primitive(prim, params);
        }
        let Some(type_params) = generic_type_exprs(params) else {
            self.error(radix_diagnostics::DiagnosticId::GenericSizeArgumentInTypePosition);
            return self.types.intern(Type::Error);
        };
        // WHY: `instans<ms|us|ns>` uses reserved precision markers, parallel to
        // sized `numerus`/`fractus` width markers — not generic type parameters.
        if matches!(prim, Primitive::Instant) {
            let mut messages = Vec::new();
            let ty = crate::instant_precision::lower_sized_instans(
                &type_params,
                self.interner,
                self.types,
                &mut |message| messages.push(message.to_owned()),
            );
            if let Some(message) = messages.first() {
                self.error_from_message(message);
            }
            return ty;
        }
        if !params.is_empty() {
            self.error(radix_diagnostics::DiagnosticId::PrimitiveParams);
            return self.types.intern(Type::Error);
        }
        self.types.primitive(prim)
    }

    /// Intern a `words[N]` width, keeping the `words[32]` page-block carrier
    /// unmarked so carrier-only admission does not confuse it with an authored
    /// `bits[1024]`, which stays refused outside the pages block form.
    fn intern_words_width(&mut self, width: radix_types::BitsWidth) -> TypeId {
        if width == radix_types::BitsWidth::Width(1024) {
            self.types.page_block_carrier()
        } else {
            self.types.bits(width)
        }
    }

    fn lower_words_type(&mut self, params: &[GenericArgExpr]) -> TypeId {
        match params {
            [count_arg] => {
                let Some(count) = self.lower_generic_index_arg(count_arg) else {
                    return self.types.intern(Type::Error);
                };
                match radix_types::evaluate_index_dimension(count, self.types) {
                    Ok(Some(n)) => {
                        let Some(width) = radix_types::BitsWidth::from_word_count(n) else {
                            self.push_error(
                                radix_diagnostics::DiagnosticId::WordsCountOutOfRange,
                                crate::SemanticErrorKind::OperandTypesInvalid,
                                vec![DiagnosticArg::new("count", n.to_string())],
                                self.current_span,
                            );
                            return self.types.intern(Type::Error);
                        };
                        self.intern_words_width(width)
                    }
                    Ok(None) => match radix_types::scale_index(self.types, count, 32) {
                        Ok(scaled) => self.types.symbolic_bits(scaled),
                        Err(_) => self.types.intern(Type::Error),
                    },
                    Err(_) => {
                        self.push_error(
                            radix_diagnostics::DiagnosticId::WordsCountOutOfRange,
                            crate::SemanticErrorKind::OperandTypesInvalid,
                            vec![DiagnosticArg::new("count", "0")],
                            self.current_span,
                        );
                        self.types.intern(Type::Error)
                    }
                }
            }
            _ => {
                self.error(radix_diagnostics::DiagnosticId::PrimitiveParams);
                self.types.intern(Type::Error)
            }
        }
    }

    fn lower_pages_type(&mut self, params: &[GenericArgExpr]) -> TypeId {
        match params {
            [count_arg] => {
                let Some(count) = self.lower_generic_index_arg(count_arg) else {
                    return self.types.intern(Type::Error);
                };
                if let IndexExpr::Literal(n) = self.types.get_index(count)
                    && (*n == 0 || *n > radix_types::numeric_width::MAX_PAGES_COUNT)
                {
                    self.push_error(
                        radix_diagnostics::DiagnosticId::PagesCountOutOfRange,
                        crate::SemanticErrorKind::OperandTypesInvalid,
                        vec![DiagnosticArg::new("count", n.to_string())],
                        self.current_span,
                    );
                    return self.types.intern(Type::Error);
                }
                self.types.pages(count)
            }
            _ => {
                self.error(radix_diagnostics::DiagnosticId::PrimitiveParams);
                self.types.intern(Type::Error)
            }
        }
    }

    /// Lower bare or single-capacity ascii/text, retaining holes or parameters as index terms.
    ///
    /// The caller selects only `Ascii` or `Text`. Ascii formatting hints are refused as
    /// capacities; wrong arity and failed index conversion recover with `Type::Error`.
    /// Capacity solving and store checks are later responsibilities.
    fn lower_bounded_primitive(&mut self, prim: Primitive, params: &[GenericArgExpr]) -> TypeId {
        match params {
            [] => self.types.primitive(prim),
            [capacity]
                if prim == Primitive::Ascii
                    && generic_arg_is_ascii_format_hint(capacity, self.interner) =>
            {
                self.error(radix_diagnostics::DiagnosticId::SemanticAsciiFormatHintNotCapacity);
                self.types.intern(Type::Error)
            }
            [capacity] => {
                let Some(capacity) = self.lower_bounded_capacity_arg(capacity) else {
                    return self.types.intern(Type::Error);
                };
                match prim {
                    Primitive::Ascii => self.types.bounded_ascii(capacity),
                    Primitive::String => self.types.bounded_textus(capacity),
                    _ => {
                        self.error(radix_diagnostics::DiagnosticId::PrimitiveParams);
                        self.types.intern(Type::Error)
                    }
                }
            }
            _ => {
                self.error(radix_diagnostics::DiagnosticId::PrimitiveParams);
                self.types.intern(Type::Error)
            }
        }
    }
}

/// Distinguish bare ascii format hints from capacity names in either parser argument shape.
fn generic_arg_is_ascii_format_hint(
    param: &GenericArgExpr,
    interner: &radix_lexer::Interner,
) -> bool {
    match param {
        GenericArgExpr::Name(ident) => {
            crate::numeric_width::is_ascii_format_hint(interner.resolve(ident.name))
        }
        GenericArgExpr::Type(ty) => match &ty.kind {
            TypeExprKind::Named(ident, nested) if nested.is_empty() => {
                crate::numeric_width::is_ascii_format_hint(interner.resolve(ident.name))
            }
            _ => false,
        },
        GenericArgExpr::Size(ShapeExpr::Tuple(dims)) => matches!(
            dims.as_slice(),
            [ShapeExpr::Var(ident)]
                if crate::numeric_width::is_ascii_format_hint(interner.resolve(ident.name))
        ),
        GenericArgExpr::Size(_)
        | GenericArgExpr::Range(_)
        | GenericArgExpr::Policy { .. }
        | GenericArgExpr::PolicyInfer { .. } => false,
    }
}

/// Whether `index_id` references any runtime binding or parameter extent.
fn index_contains_runtime(types: &radix_types::TypeTable, index_id: IndexId) -> bool {
    match types.get_index(index_id) {
        IndexExpr::Runtime(_) => true,
        IndexExpr::Affine { base, .. } | IndexExpr::Scale { base, .. } => {
            index_contains_runtime(types, *base)
        }
        IndexExpr::Divide { numerator, .. } => index_contains_runtime(types, *numerator),
        IndexExpr::Add { lhs, rhs } | IndexExpr::Subtract { lhs, rhs } => {
            index_contains_runtime(types, *lhs) || index_contains_runtime(types, *rhs)
        }
        IndexExpr::Tuple(dims) => dims.iter().any(|dim| index_contains_runtime(types, *dim)),
        IndexExpr::Literal(_)
        | IndexExpr::Param(_)
        | IndexExpr::LengthRange { .. }
        | IndexExpr::Infer(_)
        | IndexExpr::Unspecified => false,
    }
}

/// Signature shared by the non-ranged integer-policy constructors in `crate::numeric_width`.
///
/// The helper interns a type and reports typed issues through the callback. The lowerer converts
/// only the first issue to its source-located diagnostic, independently of the returned type.
type WordLowering = fn(
    &[TypeExpr],
    &radix_lexer::Interner,
    &mut radix_types::TypeTable,
    &mut dyn FnMut(crate::numeric_width::WidthLowerIssue),
) -> TypeId;

impl Lowerer<'_> {
    /// Select wrapping integer semantics while sharing ranged and width-marker validation.
    fn lower_modular_word_type(&mut self, params: &[GenericArgExpr]) -> TypeId {
        self.lower_word_type(
            params,
            radix_types::IntPolicy::Wrapping,
            crate::numeric_width::lower_modular_word,
        )
    }

    /// Select trapping integer semantics while sharing ranged and width-marker validation.
    fn lower_trapping_word_type(&mut self, params: &[GenericArgExpr]) -> TypeId {
        self.lower_word_type(
            params,
            radix_types::IntPolicy::Trapping,
            crate::numeric_width::lower_trapping_word,
        )
    }

    /// Select saturating integer semantics while sharing ranged and width-marker validation.
    fn lower_saturating_word_type(&mut self, params: &[GenericArgExpr]) -> TypeId {
        self.lower_word_type(
            params,
            radix_types::IntPolicy::Saturating,
            crate::numeric_width::lower_saturating_word,
        )
    }

    /// Lower one sized word wrapper (`modulus`/`saturatus`/`exactus`) and
    /// report its first width-lowering issue, if any. A range after the width
    /// (`saturating<u32, 0‥8>`) takes the ranged path, and a range end may name
    /// a static size (`const size N = 8`), at module scope or in an enclosing
    /// block, or a write-once size declaration with a literal initializer
    /// (`let size N ← 8`), which resolves to that declaration's natural literal.
    /// A local or generic binding of the same name shadows that declaration, and
    /// a size parameter, a witness initialized from a non-literal, and every
    /// other value name have no compile-time value here and stay refused as
    /// non-constant.
    fn lower_word_type(
        &mut self,
        params: &[GenericArgExpr],
        policy: radix_types::IntPolicy,
        lower: WordLowering,
    ) -> TypeId {
        // The ranged path needs the original syntax, including endpoint inclusivity. Converting
        // to a type-only list first would reject the range before its policy can be checked.
        let mut ranged_issue = None;
        let static_sizes = &self.module_static_sizes;
        let local_scopes = &self.local_scopes;
        let local_static_sizes = &self.local_static_sizes;
        let type_param_scopes = &self.type_param_scopes;
        let size_witness_locals = &self.size_witness_locals;
        // Intern each candidate symbolic end once, keyed by the binding it
        // resolves to: a lexical `magnitudo` parameter becomes its `Param`
        // term under its name, and a declared `let size`/`const size` binding
        // becomes the runtime scalar binding the shape path already uses under
        // its `DefId`. Keying a local witness by name would give an inner
        // shadowing witness the outer binding's index. A literal snapshot still
        // wins in `size_value`.
        let mut local_size_indices: FxHashMap<radix_hir::DefId, IndexId> = FxHashMap::default();
        for scope in local_scopes {
            for def_id in scope.values() {
                if size_witness_locals.contains(def_id) {
                    local_size_indices.entry(*def_id).or_insert_with(|| {
                        self.types.intern_index(IndexExpr::Runtime(
                            radix_types::RuntimeExtentId::ScalarBinding(*def_id),
                        ))
                    });
                }
            }
        }
        let mut param_size_indices: FxHashMap<radix_hir::DefId, IndexId> = FxHashMap::default();
        for layer in type_param_scopes {
            for (name, (def_id, kind)) in layer {
                if *kind == GenericParamKind::Size {
                    param_size_indices
                        .entry(*def_id)
                        .or_insert_with(|| self.types.intern_index(IndexExpr::Param(*name)));
                }
            }
        }
        let has_value_name_end = match params {
            [_, GenericArgExpr::Range(range)] => [&range.lo, &range.hi].iter().any(|bound| {
                let ident = match bound {
                    RangeBoundExpr::Name { name, .. } | RangeBoundExpr::Affine { name, .. } => name,
                    _ => return false,
                };
                let local = local_scopes
                    .iter()
                    .rev()
                    .find_map(|scope| scope.get(&ident.name).copied());
                matches!(local, Some(def_id) if !size_witness_locals.contains(&def_id))
            }),
            _ => false,
        };
        let size_index = |ident: &Ident| -> Option<IndexId> {
            let local = local_scopes
                .iter()
                .rev()
                .find_map(|scope| scope.get(&ident.name).copied());
            if let Some(def_id) = local {
                return size_witness_locals
                    .contains(&def_id)
                    .then(|| local_size_indices.get(&def_id).copied())
                    .flatten();
            }
            let (def_id, kind) = type_param_scopes
                .iter()
                .rev()
                .find_map(|layer| layer.get(&ident.name).copied())?;
            (kind == GenericParamKind::Size)
                .then(|| param_size_indices.get(&def_id).copied())
                .flatten()
        };
        if let Some(ty) = crate::numeric_width::lower_ranged_word_with_sizes(
            policy,
            params,
            self.interner,
            self.types,
            &mut |ident| {
                if type_param_scopes
                    .iter()
                    .rev()
                    .any(|layer| layer.contains_key(&ident.name))
                {
                    return None;
                }
                let local = local_scopes
                    .iter()
                    .zip(local_static_sizes)
                    .rev()
                    .find(|(scope, _)| scope.contains_key(&ident.name));
                match local {
                    Some((_, statics)) => statics.get(&ident.name).copied(),
                    None => static_sizes.get(&ident.name).copied(),
                }
            },
            &mut |ident| size_index(ident),
            &mut |issue| {
                let issue = if matches!(
                    issue,
                    crate::numeric_width::WidthLowerIssue::RangedBoundNotConstant
                ) && has_value_name_end
                {
                    crate::numeric_width::WidthLowerIssue::RangedBoundValueName
                } else {
                    issue
                };
                ranged_issue.get_or_insert(issue);
            },
        ) {
            if let Some(issue) = ranged_issue {
                self.error(width_lower_diagnostic_id(issue));
            }
            return ty;
        }
        let Some(type_params) = generic_type_exprs(params) else {
            self.error(radix_diagnostics::DiagnosticId::GenericSizeArgumentInTypePosition);
            return self.types.intern(Type::Error);
        };
        if let [arg] = type_params.as_slice()
            && matches!(arg.kind, TypeExprKind::ParamInt { .. })
        {
            let resolved = crate::numeric_width::resolve_param_int_width(arg, &mut |ident| {
                if type_param_scopes
                    .iter()
                    .rev()
                    .any(|layer| layer.contains_key(&ident.name))
                {
                    return None;
                }
                let local = local_scopes
                    .iter()
                    .zip(local_static_sizes)
                    .rev()
                    .find(|(scope, _)| scope.contains_key(&ident.name));
                match local {
                    Some((_, statics)) => statics.get(&ident.name).copied(),
                    None => static_sizes.get(&ident.name).copied(),
                }
            });
            return match resolved {
                Ok(Some(width)) => match policy {
                    radix_types::IntPolicy::Trapping => {
                        self.types.sized_numeric(Primitive::Int, width)
                    }
                    radix_types::IntPolicy::Wrapping => self.types.intern(Type::ModularWord(width)),
                    radix_types::IntPolicy::Saturating => {
                        self.types.intern(Type::SaturatingWord(width))
                    }
                },
                Err(issue) => {
                    self.error(width_lower_diagnostic_id(issue));
                    self.types.intern(Type::Error)
                }
                Ok(None) => {
                    self.error(radix_diagnostics::DiagnosticId::ParamIntInvalidWidth);
                    self.types.intern(Type::Error)
                }
            };
        }
        let mut issues = Vec::new();
        let ty = lower(&type_params, self.interner, self.types, &mut |issue| {
            issues.push(issue);
        });
        if let Some(issue) = issues.first() {
            self.error(width_lower_diagnostic_id(*issue));
        }
        ty
    }

    /// Check collection arity and lower type arguments, except for index-bearing sequence forms.
    ///
    /// list, queue, and stack must be dispatched first because their capacity/range slots are
    /// index syntax that a type-only adapter would reject. Other collections use their declared
    /// `CollectionKind` arity and constructor; invalid arity yields an error type.
    fn lower_collection_type(
        &mut self,
        collection: CollectionKind,
        params: &[GenericArgExpr],
    ) -> TypeId {
        if collection == CollectionKind::List {
            return self.lower_list_type(params);
        }
        if matches!(collection, CollectionKind::Queue | CollectionKind::Stack) {
            return self.lower_queue_stack_type(collection, params);
        }
        if collection == CollectionKind::Heap {
            return self.lower_heap_type(params);
        }
        if !collection.accepts_arity(params.len()) {
            self.error(collection_arity_diagnostic_id(collection));
            return self.types.intern(Type::Error);
        }
        let lowered = params
            .iter()
            .map(|param| self.lower_generic_type_arg(param))
            .collect::<Vec<_>>();
        collection.lower(self.types, &lowered)
    }

    /// Lower an unbounded list, a capacity-index list, or a list with a trapping length range.
    ///
    /// Element errors remain in the carrier; a failed capacity index or wrong arity returns an
    /// error type. The shared range helper reports only its first issue through this boundary.
    fn lower_list_type(&mut self, params: &[GenericArgExpr]) -> TypeId {
        match params {
            [elem] => {
                let elem = self.lower_generic_type_arg(elem);
                self.types.array(elem)
            }
            [elem, GenericArgExpr::Range(range)] => {
                // A length range, `list<T, size lo‥hi>`: always the trapping range.
                let elem = self.lower_generic_type_arg(elem);
                let mut issue = None;
                let ty = radix_types::lower_ranged_list(elem, range, self.types, &mut |found| {
                    issue.get_or_insert(found);
                });
                if let Some(issue) = issue {
                    self.error(width_lower_diagnostic_id(issue));
                }
                ty
            }
            [elem, capacity] => {
                let elem = self.lower_generic_type_arg(elem);
                let Some(capacity) = self.lower_bounded_capacity_arg(capacity) else {
                    return self.types.intern(Type::Error);
                };
                self.types.bounded_array(elem, capacity)
            }
            _ => {
                self.error(collection_arity_diagnostic_id(CollectionKind::List));
                self.types.intern(Type::Error)
            }
        }
    }

    /// Lower queue/stack element types and an optional capacity index, preserving family identity.
    ///
    /// Called only for those two collection kinds; wrong arity or a different kind fails with
    /// the collection arity diagnostic and an error type rather than defaulting to a list.
    fn lower_queue_stack_type(
        &mut self,
        collection: CollectionKind,
        params: &[GenericArgExpr],
    ) -> TypeId {
        match params {
            [elem] => {
                let elem = self.lower_generic_type_arg(elem);
                match collection {
                    CollectionKind::Queue => self.types.queue(elem),
                    CollectionKind::Stack => self.types.stack(elem),
                    _ => {
                        self.error(collection_arity_diagnostic_id(collection));
                        self.types.intern(Type::Error)
                    }
                }
            }
            [elem, capacity] => {
                let elem = self.lower_generic_type_arg(elem);
                let Some(capacity) = self.lower_bounded_capacity_arg(capacity) else {
                    return self.types.intern(Type::Error);
                };
                match collection {
                    CollectionKind::Queue => self.types.bounded_queue(elem, capacity),
                    CollectionKind::Stack => self.types.bounded_stack(elem, capacity),
                    _ => {
                        self.error(collection_arity_diagnostic_id(collection));
                        self.types.intern(Type::Error)
                    }
                }
            }
            _ => {
                self.error(collection_arity_diagnostic_id(collection));
                self.types.intern(Type::Error)
            }
        }
    }

    /// Lower the type, capacity index, and canonical direction together.
    fn lower_heap_type(&mut self, params: &[GenericArgExpr]) -> TypeId {
        let (element, capacity, direction) = match crate::heap_type::slots(params, self.interner) {
            Ok(slots) => slots,
            Err(issue) => {
                self.error(match issue {
                    "heap_arity" => radix_diagnostics::DiagnosticId::HeapArity,
                    "heap_generic_order" => radix_diagnostics::DiagnosticId::HeapGenericOrder,
                    "heap_direction" => radix_diagnostics::DiagnosticId::HeapDirection,
                    _ => radix_diagnostics::DiagnosticId::BoundedCapacityNotNatural,
                });
                return self.types.intern(Type::Error);
            }
        };
        let element = self.lower_generic_type_arg(element);
        if !crate::heap_type::orderable(self.types, element) {
            let display =
                crate::format_type::format_faber_type(element, self.types, self.interner, &|def| {
                    format!("type#{}", def.0)
                });
            self.error_with_args(
                radix_diagnostics::DiagnosticId::HeapElementUnordered,
                vec![DiagnosticArg::new("type", display)],
            );
            return self.types.intern(Type::Error);
        }
        let capacity = match capacity {
            None => None,
            Some(shape) => match self.lower_figura_expr(shape) {
                Ok(index)
                    if matches!(
                        self.types.get_index(index),
                        IndexExpr::Literal(_) | IndexExpr::Param(_)
                    ) =>
                {
                    Some(index)
                }
                _ => {
                    self.error(radix_diagnostics::DiagnosticId::BoundedCapacityNotNatural);
                    return self.types.intern(Type::Error);
                }
            },
        };
        self.types.heap(element, capacity, direction)
    }

    /// Authored-form capture for an imported named type: record the imported
    /// definition beside the spelled `path` so the completed head is a `Named`
    /// constructor exactly as a locally declared type's is.
    ///
    /// `type_id` is the imported base type; its definition identity is the
    /// struct, enum, interface or alias it names. A base that names no
    /// definition is an imported alias carried as its resolved body: with no
    /// applied arguments it is recorded as an `ImportedAlias` head, and an
    /// applied one keeps the semantic head.
    fn imported_nominal_def_id(&self, type_id: TypeId) -> Option<crate::DefId> {
        let mut current = type_id;
        loop {
            match self.types.get(current) {
                Type::Struct(def_id)
                | Type::Enum(def_id)
                | Type::Interface(def_id)
                | Type::Alias(def_id, _) => return Some(*def_id),
                Type::Applied(base, _) => current = *base,
                _ => return None,
            }
        }
    }

    fn record_imported_named_head(
        &mut self,
        type_id: TypeId,
        path: Vec<radix_lexer::Symbol>,
        applied: bool,
    ) {
        let Some(def_id) = self.imported_nominal_def_id(type_id) else {
            if !applied && let Some(frame) = self.form_frames.last_mut() {
                frame.imported_alias = Some(path);
            }
            return;
        };
        if let Some(frame) = self.form_frames.last_mut() {
            frame.named = Some((def_id, path));
        }
    }

    /// Imported heap aliases expand to their canonical structural form in presentation.
    fn lower_imported_heap_alias(
        &mut self,
        ty: TypeId,
        params: &[GenericArgExpr],
    ) -> Option<TypeId> {
        let Type::Alias(def, body) = *self.types.get(ty) else {
            return None;
        };
        if !matches!(self.types.get(body), Type::Heap { .. }) {
            return None;
        }
        let descriptors = self.resolver.generic_param_descriptors(def)?.to_vec();
        let args = self.lower_declared_applied_args(def, params);
        let heap = args
            .as_ref()
            .and_then(|args| crate::heap_type::apply_alias(self.types, body, &descriptors, args));
        if let Some(frame) = self.form_frames.last_mut() {
            frame.args.clear();
        }
        Some(heap.unwrap_or_else(|| self.types.intern(Type::Error)))
    }

    /// Resolve a namespace-qualified type using the first and last path segments.
    ///
    /// File-interface types already carry imported identity; exported local members fall back
    /// to resolver declaration lookup. Middle path segments are retained in presentation but
    /// are not traversed for namespace lookup here. Empty paths, non-module prefixes, unknown
    /// members, and missing required arguments diagnose and return an error type.
    fn lower_qualified_type(&mut self, path: &[Ident], params: &[GenericArgExpr]) -> TypeId {
        let Some((namespace, type_name)) = path.first().zip(path.last()) else {
            self.error(radix_diagnostics::DiagnosticId::EmptyQualifiedTypePath);
            return self.types.intern(Type::Error);
        };
        let Some(namespace_def_id) = self.resolver.lookup(namespace.name) else {
            self.error(radix_diagnostics::DiagnosticId::SemanticUnknownNamespace008);
            return self.types.intern(Type::Error);
        };
        if !matches!(
            self.resolver
                .get_symbol(namespace_def_id)
                .map(|symbol| symbol.kind),
            Some(crate::SymbolKind::Module)
        ) {
            self.error(radix_diagnostics::DiagnosticId::SemanticQualifiedTypePrefixNotNamespace008);
            return self.types.intern(Type::Error);
        }
        if let Some(type_id) = self
            .resolver
            .namespace_file_type(namespace.name, type_name.name)
        {
            if matches!(self.types.get(type_id), Type::Space(_)) {
                return self.types.intern(Type::Error);
            }
            if let Some(heap) = self.lower_imported_heap_alias(type_id, params) {
                return heap;
            }
            self.record_imported_named_head(
                type_id,
                path.iter().map(|segment| segment.name).collect(),
                !params.is_empty(),
            );
            if let Some(def_id) = self.imported_nominal_def_id(type_id)
                && self.resolver.generic_param_descriptors(def_id).is_some()
            {
                let has_declared_params = self.has_declared_generic_params(def_id);
                if params.is_empty()
                    && (!has_declared_params || self.allow_bare_generic_construction)
                {
                    if self.allow_bare_generic_construction
                        && has_declared_params
                        && self.declared_params_all_default(def_id)
                        && let Some(args) = self.lower_declared_applied_args(def_id, params)
                    {
                        return self.types.intern(Type::Applied(type_id, args));
                    }
                    return type_id;
                }
                let Some(args) = self.lower_declared_applied_args(def_id, params) else {
                    return self.types.intern(Type::Error);
                };
                if args.is_empty() {
                    return type_id;
                }
                return self.types.intern(Type::Applied(type_id, args));
            }
            // Imported declaration kinds preserve type/size argument distinctions across the
            // file boundary; unknown metadata retains the undirected compatibility path.
            let decl_kinds = self
                .resolver
                .namespace_file_decl_param_kinds(namespace.name, type_name.name);
            if params.is_empty() {
                // Same rule as the unqualified path: a bare generic name is
                // admitted only where construction infers the witnesses.
                let declares_params = decl_kinds.as_ref().is_some_and(|kinds| !kinds.is_empty());
                if declares_params && !self.allow_bare_generic_construction {
                    self.error(radix_diagnostics::DiagnosticId::GenericArgumentArityMismatch);
                    return self.types.intern(Type::Error);
                }
                return type_id;
            }
            let args = self.lower_applied_args_directed(decl_kinds.as_deref(), params, None);
            return self.types.intern(Type::Applied(type_id, args));
        }
        if self
            .resolver
            .namespace_exports_member(namespace.name, type_name.name)
            && let Some((def_id, type_id)) =
                self.resolver
                    .lookup_type(type_name.name)
                    .and_then(|def_id| {
                        self.resolver
                            .get_symbol(def_id)
                            .and_then(|symbol| symbol.ty)
                            .map(|type_id| (def_id, type_id))
                    })
        {
            // Authored-form capture: the exported member is a resolved user
            // definition, recorded under the spelled qualified path.
            if let Some(frame) = self.form_frames.last_mut() {
                frame.named = Some((def_id, path.iter().map(|segment| segment.name).collect()));
            }
            let has_declared_params = self.has_declared_generic_params(def_id);
            if params.is_empty() && !has_declared_params {
                return type_id;
            }
            let Some(args) = self.lower_declared_applied_args(def_id, params) else {
                return self.types.intern(Type::Error);
            };
            if args.is_empty() {
                return type_id;
            }
            return self.types.intern(Type::Applied(type_id, args));
        }
        self.push_error(
            radix_diagnostics::DiagnosticId::UnknownQualifiedType,
            crate::SemanticErrorKind::TypeUndefined,
            Vec::new(),
            self.current_span,
        );
        self.types.intern(Type::Error)
    }

    /// Reject unbounded integers and `never` as tensor-family elements.
    ///
    /// Other element types are not necessarily numeric or supported by the target.
    fn reject_unbounded_element(&mut self, elem_ty: TypeId) -> bool {
        let (_, resolved) = self.types.peel_access_marker(elem_ty);
        if matches!(self.types.get(resolved), Type::Primitive(Primitive::Never)) {
            self.error(radix_diagnostics::DiagnosticId::TensorElementNever);
            return true;
        }
        if crate::numeric_width::contains_rational(self.types, elem_ty) {
            self.error(radix_diagnostics::DiagnosticId::TensorElementRational);
            return true;
        }
        if !crate::numeric_width::is_unbounded_integer_type(self.types, elem_ty) {
            return false;
        }
        self.error(radix_diagnostics::DiagnosticId::TensorElementUnbounded);
        true
    }

    /// Construct a tensor with an interned shape, recording that shape in an active form frame.
    ///
    /// Unbounded integers, `never`, and shape-lowering failures return an error type. Other element and
    /// shape constraints remain for typechecking; successful shapes may still contain holes.
    fn lower_tensor_type(&mut self, elem: &TypeExpr, figura: &ShapeExpr) -> TypeId {
        let elem_ty = self.lower_nested_type(elem);
        if self.reject_unbounded_element(elem_ty) {
            return self.types.intern(Type::Error);
        }
        match self.lower_figura_expr(figura) {
            Ok(shape) => {
                if let Some(frame) = self.form_frames.last_mut() {
                    frame.args.push(radix_hir::HirTypeFormArg::Size(shape));
                }
                self.types.tensor_with_shape(elem_ty, shape)
            }
            Err(message) => {
                self.error_from_message(message);
                self.types.intern(Type::Error)
            }
        }
    }

    /// Construct a vector from an element and scalar-width syntax, without target-width checking.
    ///
    /// Width errors and unbounded integer or `never` elements diagnose and return an error type.
    fn lower_vector_type(&mut self, elem: &TypeExpr, width: &ShapeExpr) -> TypeId {
        let elem_ty = self.lower_nested_type(elem);
        if self.reject_unbounded_element(elem_ty) {
            return self.types.intern(Type::Error);
        }
        match self.lower_vector_width_expr(width) {
            Ok(width_id) => self.types.vector_with_width(elem_ty, width_id),
            Err(message) => {
                self.error_from_message(message);
                self.types.intern(Type::Error)
            }
        }
    }

    /// Construct a matrix with a row/column index pair, leaving target dimensions to typechecking.
    ///
    /// Rejects unbounded integer or `never` elements and failed outer-shape/index lowering.
    fn lower_matrix_type(&mut self, elem: &TypeExpr, shape: &ShapeExpr) -> TypeId {
        let elem_ty = self.lower_nested_type(elem);
        if self.reject_unbounded_element(elem_ty) {
            return self.types.intern(Type::Error);
        }
        match self.lower_matrix_shape_expr(shape) {
            Ok(shape_id) => self.types.matrix_with_shape(elem_ty, shape_id),
            Err(message) => {
                self.error_from_message(message);
                self.types.intern(Type::Error)
            }
        }
    }

    /// Construct a sparse tensor only after numeric-element admission and shape lowering.
    ///
    /// Unlike the dense constructors, this path explicitly checks `is_tensor_numeric_element`;
    /// nonnumeric/unbounded elements and shape errors diagnose and return an error type.
    fn lower_sparsa_type(&mut self, elem: &TypeExpr, figura: &ShapeExpr) -> TypeId {
        let elem_ty = self.lower_nested_type(elem);
        if self.reject_unbounded_element(elem_ty) {
            return self.types.intern(Type::Error);
        }
        if !crate::numeric_width::is_tensor_numeric_element(self.types, elem_ty) {
            self.error(radix_diagnostics::DiagnosticId::SparsaElementNotNumeric);
            return self.types.intern(Type::Error);
        }
        match self.lower_figura_expr(figura) {
            Ok(shape) => self.types.sparsa_with_shape(elem_ty, shape),
            Err(message) => {
                self.error_from_message(message);
                self.types.intern(Type::Error)
            }
        }
    }

    /// Construct an atomic carrier only for an element accepted by `is_atomic_element_type`.
    ///
    /// Invalid elements record `atomic_element` and return `Type::Error`; no target-specific
    /// atomic-operation support is established by constructing the carrier.
    fn lower_atomic_type(&mut self, elem: &TypeExpr) -> TypeId {
        let elem_ty = self.lower_nested_type(elem);
        if !crate::is_atomic_element_type(self.types, elem_ty) {
            self.error(radix_diagnostics::DiagnosticId::SemanticAtomicElement);
            return self.types.intern(Type::Error);
        }
        self.types.atomic(elem_ty)
    }

    /// Unwrap a single width tuple and lower its term in extent context.
    ///
    /// Other tuple arities fail before lowering. The extent-nesting counter is restored even
    /// when lowering returns an error.
    fn lower_vector_width_expr(&mut self, width: &ShapeExpr) -> Result<IndexId, &'static str> {
        let extent = match width {
            // The unwrapped single dim is still an extent position.
            ShapeExpr::Tuple(dims) if dims.len() == 1 => &dims[0],
            ShapeExpr::Tuple(_) => return Err(crate::VECTOR_WIDTH_SINGLE_DIM_MSG),
            other => other,
        };
        self.figura_extent_nesting += 1;
        let lowered = self.lower_figura_expr(extent);
        self.figura_extent_nesting -= 1;
        lowered
    }

    /// Lower exactly two outer axes in extent context, restoring the counter on either axis error.
    ///
    /// This context-aware counterpart to `crate::lower_matrix_shape_expr` can use the lowerer's
    /// local runtime bindings. It proves outer arity only; nested tuple axes are not refused here.
    fn lower_matrix_shape_expr(&mut self, shape: &ShapeExpr) -> Result<IndexId, &'static str> {
        let ShapeExpr::Tuple(dims) = shape else {
            return Err(crate::MATRIX_SHAPE_TWO_DIM_MSG);
        };
        if dims.len() != 2 {
            return Err(crate::MATRIX_SHAPE_TWO_DIM_MSG);
        }
        self.figura_extent_nesting += 1;
        let lowered = (|| {
            let rows = self.lower_figura_expr(&dims[0])?;
            let columns = self.lower_figura_expr(&dims[1])?;
            Ok(self
                .types
                .intern_index(IndexExpr::Tuple(vec![rows, columns])))
        })();
        self.figura_extent_nesting -= 1;
        lowered
    }

    /// Intern shape terms using lexical size parameters before local runtime bindings or resolver
    /// index parameters. Local parameter references use ordinals for portability; other locals
    /// retain their definition ID. Root runtime names may represent whole shapes, whereas tuple
    /// elements and vector/matrix axes enter the stricter extent context.
    ///
    /// Returns static messages for invalid terms/arithmetic. A bare runtime annotation extent can
    /// also append a diagnostic and still return its runtime index term; success is not an absence
    /// of diagnostics. No partially interned terms are rolled back.
    fn lower_figura_expr(&mut self, figura: &ShapeExpr) -> Result<IndexId, &'static str> {
        match figura {
            ShapeExpr::Infer => {
                let var = self.types.fresh_index_infer_var();
                Ok(self.types.intern_index(IndexExpr::Infer(var)))
            }
            ShapeExpr::Literal(value) => Ok(self.types.intern_index(IndexExpr::Literal(*value))),
            ShapeExpr::Proj { base, symbol, .. } => {
                if !self.is_lexical_type_param(base.name) {
                    return Err(crate::FIGURA_NOT_INDEX_PARAM_MSG);
                }
                Ok(self.types.intern_index(IndexExpr::Param(*symbol)))
            }
            ShapeExpr::Var(ident) => match self.lexical_generic_param_kind(ident.name) {
                Some(radix_syntax::GenericParamKind::Size) => {
                    Ok(self.types.intern_index(IndexExpr::Param(ident.name)))
                }
                Some(
                    radix_syntax::GenericParamKind::Type | radix_syntax::GenericParamKind::Policy,
                ) => Err(crate::FIGURA_TYPE_PARAM_IN_INDEX_MSG),
                None => {
                    // Runtime scalar bindings are valid extent sources in a
                    // type's dimension position. Keep declaration identity;
                    // the backend reads the value at the carrying boundary.
                    let local = self
                        .local_scopes
                        .iter()
                        .rev()
                        .find_map(|scope| scope.get(&ident.name).copied());
                    if let Some(binding) = local {
                        // Bare ordinary values require an explicit size lift in annotation
                        // extents. Declared size/list bindings already have admissible index
                        // meaning. Signatures defer to their own crossing diagnostic instead
                        // of issuing the annotation-specific suggestion here.
                        if self.figura_extent_nesting > 0
                            && self.figura_lift_nesting == 0
                            && self.signature_type_nesting == 0
                            && !self.figura_extent_admissible_locals.contains(&binding)
                        {
                            let name = self.interner.resolve(ident.name).to_owned();
                            self.error_with_args_at(
                                radix_diagnostics::DiagnosticId::AnnotationExtentBareValueName,
                                vec![DiagnosticArg::new("name", name)],
                                ident.span,
                            );
                        }
                        let source = self.parameter_ordinals.get(&binding).copied().map_or(
                            radix_types::RuntimeExtentId::ScalarBinding(binding),
                            |parameter| radix_types::RuntimeExtentId::ScalarParameter { parameter },
                        );
                        Ok(self.types.intern_index(IndexExpr::Runtime(source)))
                    } else if let Some(value) = self.module_static_sizes.get(&ident.name).copied() {
                        Ok(self.types.intern_index(IndexExpr::Literal(value)))
                    } else {
                        crate::lower_figura_expr(figura, self.resolver, self.types)
                    }
                }
            },
            ShapeExpr::Lift(expr) => self.lower_figura_lift(expr),
            ShapeExpr::Range(range) => {
                let (min, max, inclusive) = crate::shape::resolve_shape_length_range(range)?;
                Ok(self.types.intern_index(IndexExpr::LengthRange {
                    min,
                    max,
                    inclusive,
                }))
            }
            ShapeExpr::Add(_, _) | ShapeExpr::Subtract(_, _) => {
                self.lower_figura_affine_expr(figura)
            }
            ShapeExpr::AddExpr(lhs, rhs) => {
                let lhs = self.lower_figura_expr(lhs)?;
                let rhs = self.lower_figura_expr(rhs)?;
                radix_types::add_index_terms(self.types, lhs, rhs)
                    .map_err(crate::shape::figura_arithmetic_error_message)
            }
            ShapeExpr::SubtractExpr(lhs, rhs) => {
                let lhs = self.lower_figura_expr(lhs)?;
                let rhs = self.lower_figura_expr(rhs)?;
                radix_types::subtract_index_terms(self.types, lhs, rhs)
                    .map_err(crate::shape::figura_arithmetic_error_message)
            }
            ShapeExpr::Divide(value, divisor) => {
                let numerator = self.lower_figura_expr(value)?;
                divide_index_exact(self.types, numerator, *divisor)
                    .map_err(crate::shape::figura_arithmetic_error_message)
            }
            ShapeExpr::Tuple(dims) => {
                let lowered = dims
                    .iter()
                    .map(|dim| {
                        // Tuple children are extent positions; a root name retains its
                        // distinct whole-shape value interpretation.
                        self.figura_extent_nesting += 1;
                        let lowered = self.lower_figura_expr(dim);
                        self.figura_extent_nesting -= 1;
                        lowered
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                Ok(self.types.intern_index(IndexExpr::Tuple(lowered)))
            }
        }
    }

    /// Lower an explicit size lift with annotation-extent admission enabled for its payload.
    ///
    /// Negative primaries and bracketed shapes fail here; accepted forms reuse ordinary figura
    /// terms rather than introducing a runtime conversion node. Lift nesting is always restored.
    fn lower_figura_lift(
        &mut self,
        extent: &radix_syntax::LiftExtent,
    ) -> Result<IndexId, &'static str> {
        // Resolve already checks negative literal lifts. Keep a defensive refusal here and
        // admit explicit scalar crossings without also issuing the bare-value suggestion.
        let figura = match extent {
            radix_syntax::LiftExtent::Infer => ShapeExpr::Infer,
            radix_syntax::LiftExtent::Literal(value) => ShapeExpr::Literal(*value),
            radix_syntax::LiftExtent::Name(ident) => ShapeExpr::Var(ident.clone()),
            radix_syntax::LiftExtent::Proj {
                base,
                member,
                span,
                symbol,
            } => ShapeExpr::Proj {
                base: base.clone(),
                member: member.clone(),
                span: *span,
                symbol: *symbol,
            },
            radix_syntax::LiftExtent::Paren(term) => (**term).clone(),
            radix_syntax::LiftExtent::Negative { .. } => return Err(FIGURA_LIFT_PRIMARY_MSG),
            radix_syntax::LiftExtent::Shape(_) => return Err(crate::shape::FIGURA_LIFT_SHAPE_MSG),
        };
        self.figura_lift_nesting += 1;
        let lowered = self.lower_figura_expr(&figura);
        self.figura_lift_nesting -= 1;
        lowered
    }

    /// Flatten constant offsets around one base and fold a dimension only when evaluation is known.
    ///
    /// Unknown bases retain an affine term. Checked composition/evaluation maps negative,
    /// overflowing, or nonscalar arithmetic to the shared figura error messages. Adjacent offsets
    /// are combined before evaluation so a temporarily negative subtraction can cancel with a
    /// later addition; division remains a separate exact-arithmetic boundary.
    fn lower_figura_affine_expr(&mut self, figura: &ShapeExpr) -> Result<IndexId, &'static str> {
        let mut offset = 0i128;
        let base_expr = crate::shape::flatten_figura_affine(figura, &mut offset)
            .map_err(crate::shape::figura_arithmetic_error_message)?;
        let base = self.lower_figura_expr(base_expr)?;
        let term = compose_index_affine_constant(self.types, base, offset)
            .map_err(crate::shape::figura_arithmetic_error_message)?;
        match evaluate_index_dimension(term, self.types)
            .map_err(crate::shape::figura_arithmetic_error_message)?
        {
            Some(value) => Ok(self.types.intern_index(IndexExpr::Literal(value))),
            None => Ok(term),
        }
    }

    fn lower_field_type(
        &mut self,
        domain: &radix_syntax::SpaceExpr,
        element: &TypeExpr,
        layout: radix_syntax::FieldLayout,
        explicit_layout: bool,
    ) -> TypeId {
        if !crate::passes::resolve::field_domain_supported(domain) {
            self.error(radix_diagnostics::DiagnosticId::FieldDomainInvalid);
            return self.types.intern(Type::Error);
        }
        let saved_frames = std::mem::take(&mut self.form_frames);
        let capture_hir = !saved_frames.is_empty();
        let (domain_ref, domain_hir) = self.lower_space_expr_to_ref_and_hir(domain, capture_hir);
        self.form_frames = saved_frames;
        if let Some(hir) = domain_hir
            && let Some(frame) = self.form_frames.last_mut()
        {
            frame
                .args
                .push(radix_hir::HirTypeFormArg::Space(Box::new(hir)));
        }
        let element = self.lower_nested_type(element);
        if !crate::passes::resolve::field_element_supported(self.types, element) {
            self.error(radix_diagnostics::DiagnosticId::FieldElementUnsupported);
            return self.types.intern(Type::Error);
        }
        if explicit_layout {
            let spelling = match layout {
                radix_syntax::FieldLayout::Compact => "compact",
                radix_syntax::FieldLayout::Masked => "masked",
            };
            let symbol = self.interner.intern(spelling);
            self.capture_applied_policy_form(radix_types::GenericPolicyArg::Policy(symbol));
        }
        match domain_ref {
            Some(domain) => self.types.intern(Type::Field {
                domain,
                element,
                layout,
            }),
            None => self.types.intern(Type::Error),
        }
    }

    fn lower_point_type(&mut self, space: &radix_syntax::SpaceExpr) -> TypeId {
        // Save and detach the enclosing `form_frames` stack so `lower_declared_applied_args`,
        // `lower_annotations`, and predicate `lower_expr` inside the space expression neither
        // emit stray flat args into the `point` frame nor hit nested-capture assertions.
        let saved_frames = std::mem::take(&mut self.form_frames);
        let capture_hir = !saved_frames.is_empty();
        let (space_ref, space_hir) = self.lower_space_expr_to_ref_and_hir(space, capture_hir);
        self.form_frames = saved_frames;
        match space_ref {
            Some(space_ref) => {
                if let Some(hir) = space_hir
                    && let Some(frame) = self.form_frames.last_mut()
                {
                    frame
                        .args
                        .push(radix_hir::HirTypeFormArg::Space(Box::new(hir)));
                }
                self.types.point(space_ref)
            }
            None => self.types.intern(Type::Error),
        }
    }

    fn lower_space_expr_to_ref_and_hir(
        &mut self,
        space: &radix_syntax::SpaceExpr,
        capture_hir: bool,
    ) -> (
        Option<radix_types::SpaceRef>,
        Option<radix_hir::HirSpaceExpr>,
    ) {
        let wrap = |this: &mut Self, kind: radix_hir::HirSpaceExprKind| radix_hir::HirSpaceExpr {
            id: this.next_hir_id(),
            kind,
            span: space.span,
        };
        match &space.kind {
            radix_syntax::SpaceExprKind::Relation { left, right } => {
                let (left_ref, left_hir) = self.lower_space_expr_to_ref_and_hir(left, capture_hir);
                let (right_ref, right_hir) =
                    self.lower_space_expr_to_ref_and_hir(right, capture_hir);
                let (Some(left_ref), Some(right_ref)) = (left_ref, right_ref) else {
                    return (None, None);
                };
                let hir = match (left_hir, right_hir) {
                    (Some(left), Some(right)) => Some(wrap(
                        self,
                        radix_hir::HirSpaceExprKind::Relation {
                            left: Box::new(left),
                            right: Box::new(right),
                        },
                    )),
                    _ => None,
                };
                (
                    Some(radix_types::SpaceRef::Relation {
                        left: Box::new(left_ref),
                        right: Box::new(right_ref),
                    }),
                    hir,
                )
            }
            radix_syntax::SpaceExprKind::Mapping { domain, codomain } => {
                let (domain_ref, domain_hir) =
                    self.lower_space_expr_to_ref_and_hir(domain, capture_hir);
                let (codomain_ref, codomain_hir) =
                    self.lower_space_expr_to_ref_and_hir(codomain, capture_hir);
                let (Some(domain_ref), Some(codomain_ref)) = (domain_ref, codomain_ref) else {
                    return (None, None);
                };
                let hir = match (domain_hir, codomain_hir) {
                    (Some(domain), Some(codomain)) => Some(wrap(
                        self,
                        radix_hir::HirSpaceExprKind::Mapping {
                            domain: Box::new(domain),
                            codomain: Box::new(codomain),
                        },
                    )),
                    _ => None,
                };
                (
                    Some(radix_types::SpaceRef::Mapping {
                        domain: Box::new(domain_ref),
                        codomain: Box::new(codomain_ref),
                    }),
                    hir,
                )
            }
            radix_syntax::SpaceExprKind::Named(path) => {
                let def_id = self.resolver.resolve_space_path_def_id(path).or_else(|| {
                    if let [ident] = path.as_slice()
                        && self.lexical_space_param_kind(ident.name)
                            == Some(radix_syntax::SpaceParamKind::Space)
                    {
                        self.lexical_type_param(ident.name).map(|(id, _)| id)
                    } else {
                        None
                    }
                });
                let Some(def_id) = def_id else {
                    return (None, None);
                };
                let hir = capture_hir.then(|| {
                    wrap(
                        self,
                        radix_hir::HirSpaceExprKind::Named {
                            def_id: Some(def_id),
                            path: path.iter().map(|segment| segment.name).collect(),
                        },
                    )
                });
                (Some(radix_types::SpaceRef::Named(def_id)), hir)
            }
            radix_syntax::SpaceExprKind::Paren(inner) => {
                let (inner_ref, inner_hir) =
                    self.lower_space_expr_to_ref_and_hir(inner, capture_hir);
                let hir = inner_hir.map(|inner_hir| {
                    wrap(
                        self,
                        radix_hir::HirSpaceExprKind::Paren(Box::new(inner_hir)),
                    )
                });
                (inner_ref, hir)
            }
            radix_syntax::SpaceExprKind::Apply { base, args } => {
                let (base_ref, base_hir) = self.lower_space_expr_to_ref_and_hir(base, capture_hir);
                let Some(base_ref) = base_ref else {
                    return (None, None);
                };
                let hir = base_hir.map(|base| {
                    let args = args
                        .0
                        .iter()
                        .map(|arg| super::expr::lower_expr(self, arg))
                        .collect();
                    wrap(
                        self,
                        radix_hir::HirSpaceExprKind::Apply {
                            base: Box::new(base),
                            args,
                        },
                    )
                });
                (
                    Some(radix_types::SpaceRef::Apply {
                        base: Box::new(base_ref),
                        span: (space.span.start, space.span.end),
                    }),
                    hir,
                )
            }
            radix_syntax::SpaceExprKind::Binder {
                op,
                binder,
                domain,
                body,
            } => {
                let (domain_ref, domain_hir) =
                    self.lower_space_expr_to_ref_and_hir(domain, capture_hir);
                self.push_scope();
                let binder_def_id = self.next_def_id();
                self.bind_local(binder.name, binder_def_id);
                let (body_ref, body_hir) = self.lower_space_expr_to_ref_and_hir(body, capture_hir);
                self.pop_scope();
                let (Some(domain_ref), Some(body_ref)) = (domain_ref, body_ref) else {
                    return (None, None);
                };
                let hir = match (domain_hir, body_hir) {
                    (Some(domain), Some(body)) => Some(wrap(
                        self,
                        radix_hir::HirSpaceExprKind::Binder {
                            op: *op,
                            binder_def_id,
                            binder: binder.name,
                            binder_span: binder.span,
                            domain: Box::new(domain),
                            body: Box::new(body),
                        },
                    )),
                    _ => None,
                };
                (
                    Some(radix_types::SpaceRef::Binder {
                        op: *op,
                        domain: Box::new(domain_ref),
                        body: Box::new(body_ref),
                        span: (space.span.start, space.span.end),
                    }),
                    hir,
                )
            }
            radix_syntax::SpaceExprKind::Specialize { base, args } => {
                let (base_ref, base_hir) = self.lower_space_expr_to_ref_and_hir(base, capture_hir);
                let Some(base_ref) = base_ref else {
                    return (None, None);
                };
                let mut lowered_args = match &base_ref {
                    radix_types::SpaceRef::Named(base_def) => {
                        match self.lower_declared_applied_args(*base_def, args) {
                            Some(args) => args,
                            None => return (None, None),
                        }
                    }
                    _ => args.iter().map(|arg| self.lower_applied_arg(arg)).collect(),
                };
                let base_def_opt = match &base_ref {
                    radix_types::SpaceRef::Named(base_def) => Some(*base_def),
                    _ => None,
                };
                self.retain_space_witness_args(base_def_opt, args, &mut lowered_args, true);
                let hir = base_hir.map(|base_hir| {
                    wrap(
                        self,
                        radix_hir::HirSpaceExprKind::Specialize {
                            base: Box::new(base_hir),
                            args: lowered_args.clone(),
                        },
                    )
                });
                (
                    Some(radix_types::SpaceRef::Specialize {
                        base: Box::new(base_ref),
                        args: lowered_args,
                    }),
                    hir,
                )
            }
            radix_syntax::SpaceExprKind::Refine { base, refinement } => {
                let (base_ref, base_hir) = self.lower_space_expr_to_ref_and_hir(base, capture_hir);
                let Some(base_ref) = base_ref else {
                    return (None, None);
                };
                let hir = base_hir.map(|base_hir| {
                    let axes = self.resolver.space_expr_axes(base);
                    self.push_scope();
                    for (axis_def_id, axis_name) in axes {
                        self.bind_local(axis_name, axis_def_id);
                    }
                    let constraints = refinement
                        .0
                        .constraints
                        .iter()
                        .map(|constraint| radix_hir::HirSpaceConstraint {
                            polarity: constraint.polarity,
                            annotations: self.lower_annotations(&constraint.annotations),
                            predicate: super::expr::lower_expr(self, &constraint.predicate),
                            span: constraint.span,
                        })
                        .collect();
                    self.pop_scope();
                    wrap(
                        self,
                        radix_hir::HirSpaceExprKind::Refine {
                            base: Box::new(base_hir),
                            constraints,
                        },
                    )
                });
                let span = refinement.0.span;
                (
                    Some(radix_types::SpaceRef::Refine {
                        base: Box::new(base_ref),
                        span: (span.start, span.end),
                    }),
                    hir,
                )
            }
            radix_syntax::SpaceExprKind::Binary { left, op, right } => {
                let (left_ref, left_hir) = self.lower_space_expr_to_ref_and_hir(left, capture_hir);
                let Some(left_ref) = left_ref else {
                    return (None, None);
                };
                let (right_ref, right_hir) =
                    self.lower_space_expr_to_ref_and_hir(right, capture_hir);
                let Some(right_ref) = right_ref else {
                    return (None, None);
                };
                let hir = match (left_hir, right_hir) {
                    (Some(left_hir), Some(right_hir)) => Some(wrap(
                        self,
                        radix_hir::HirSpaceExprKind::Binary {
                            left: Box::new(left_hir),
                            op: *op,
                            right: Box::new(right_hir),
                        },
                    )),
                    _ => None,
                };
                (
                    Some(radix_types::SpaceRef::Binary {
                        left: Box::new(left_ref),
                        op: *op,
                        right: Box::new(right_ref),
                    }),
                    hir,
                )
            }
        }
    }
}

/// Map a typed numeric-width lowering failure to its central [`radix_diagnostics::DiagnosticId`].
const fn width_lower_diagnostic_id(
    issue: crate::numeric_width::WidthLowerIssue,
) -> radix_diagnostics::DiagnosticId {
    use crate::numeric_width::WidthLowerIssue;
    use radix_diagnostics::DiagnosticId;
    match issue {
        WidthLowerIssue::Params => DiagnosticId::SemanticWidthMarkerParams008,
        WidthLowerIssue::RemovedDecimalWidth => DiagnosticId::SemanticRemovedDecimalWidthD32008,
        WidthLowerIssue::ModularWordRequired => DiagnosticId::ModularWordWidthRequired,
        WidthLowerIssue::ModularWordShape => DiagnosticId::ModularWordWidthShape,
        WidthLowerIssue::ModularWordUnsupported => DiagnosticId::UnsupportedModularWordWidth,
        WidthLowerIssue::ModularWordUnsignedRequired => {
            DiagnosticId::ModularWordUnsignedWidthRequired
        }
        WidthLowerIssue::SaturatingWordRequired => DiagnosticId::SaturatingWordWidthRequired,
        WidthLowerIssue::SaturatingWordShape => DiagnosticId::SaturatingWordWidthShape,
        WidthLowerIssue::SaturatingWordUnsupported => DiagnosticId::UnsupportedSaturatingWordWidth,
        WidthLowerIssue::TrappingWordRequired => DiagnosticId::TrappingWordWidthRequired,
        WidthLowerIssue::TrappingWordShape => DiagnosticId::TrappingWordWidthShape,
        WidthLowerIssue::TrappingWordUnsupported => DiagnosticId::UnsupportedTrappingWordWidth,
        WidthLowerIssue::RangedBoundNotConstant => DiagnosticId::RangedPolicyBoundNotConstant,
        WidthLowerIssue::RangedBoundValueName => DiagnosticId::RangedPolicyBoundValueName,
        WidthLowerIssue::RangedPolicyWordRequired => DiagnosticId::RangedPolicyWordRequired,
        WidthLowerIssue::RangedArity => DiagnosticId::RangedPolicyArity,
        WidthLowerIssue::RangedEmpty => DiagnosticId::RangedPolicyRangeEmpty,
        WidthLowerIssue::RangedOutsideWidth => DiagnosticId::RangedPolicyRangeOutsideWidth,
        WidthLowerIssue::RangedUnsignedNegative => DiagnosticId::RangedPolicyUnsignedNegativeBound,
        WidthLowerIssue::RangedWidthUnsupported => DiagnosticId::RangedPolicyWidthUnsupported,
        WidthLowerIssue::RangedFloatBoundOnInteger => {
            DiagnosticId::RangedPolicyFloatBoundIntegerWidth
        }
        WidthLowerIssue::RangedListBoundNotConstant => DiagnosticId::RangedListBoundNotConstant,
        WidthLowerIssue::RangedListEmpty => DiagnosticId::RangedListRangeEmpty,
        WidthLowerIssue::RangedListBoundNegative => DiagnosticId::RangedListBoundNegative,
        WidthLowerIssue::RangedListPolicyWord => DiagnosticId::RangedListPolicyWord,
        WidthLowerIssue::ParamFloatExtentNotStatic => DiagnosticId::ParamFloatExtentNotStatic,
        WidthLowerIssue::ParamFloatInvalidFormat => DiagnosticId::ParamFloatInvalidFormat,
        WidthLowerIssue::ParamIntExtentNotStatic => DiagnosticId::ParamIntExtentNotStatic,
        WidthLowerIssue::ParamIntInvalidWidth => DiagnosticId::ParamIntInvalidWidth,
        WidthLowerIssue::ParamBitsExtentNotStatic => DiagnosticId::ParamBitsExtentNotStatic,
        WidthLowerIssue::ParamBitsInvalidWidth => DiagnosticId::ParamBitsInvalidWidth,
        WidthLowerIssue::BareBitsRequiresWidth => DiagnosticId::BareBitsRequiresWidth,
        WidthLowerIssue::ParamDecimalExtentNotStatic => DiagnosticId::ParamDecimalExtentNotStatic,
        WidthLowerIssue::ParamDecimalInvalidFormat => DiagnosticId::ParamDecimalInvalidFormat,
        WidthLowerIssue::ParamWordsExtentNotStatic => DiagnosticId::ParamWordsExtentNotStatic,
        WidthLowerIssue::ParamPagesExtentNotStatic => DiagnosticId::ParamPagesExtentNotStatic,
    }
}

/// Map a collection family's arity failure to its central [`radix_diagnostics::DiagnosticId`].
const fn collection_arity_diagnostic_id(
    collection: CollectionKind,
) -> radix_diagnostics::DiagnosticId {
    use radix_diagnostics::DiagnosticId;
    match collection {
        CollectionKind::List => DiagnosticId::ListArity,
        CollectionKind::Map => DiagnosticId::MapArity,
        CollectionKind::Ledger => DiagnosticId::TabulaeArity,
        CollectionKind::Set => DiagnosticId::CopiaArity,
        CollectionKind::Promise => DiagnosticId::PromiseArity,
        CollectionKind::Cursor => DiagnosticId::CursorArity,
        CollectionKind::Queue => DiagnosticId::QueueArity,
        CollectionKind::Stack => DiagnosticId::StackArity,
        CollectionKind::Heap => DiagnosticId::HeapArity,
    }
}

/// Map a `complex<T>` component validation failure to its central [`radix_diagnostics::DiagnosticId`].
const fn complex_component_diagnostic_id(
    issue: radix_types::ComplexComponentIssue,
) -> radix_diagnostics::DiagnosticId {
    use radix_diagnostics::DiagnosticId;
    use radix_types::ComplexComponentIssue;
    match issue {
        ComplexComponentIssue::UnsignedFloat => DiagnosticId::ComplexComponentUnsignedFloat,
        ComplexComponentIssue::ExponentOnlyFloat => DiagnosticId::ComplexComponentExponentOnlyFloat,
        ComplexComponentIssue::PolicyFloat => DiagnosticId::ComplexComponentPolicyFloat,
        ComplexComponentIssue::NotBinaryFloat => DiagnosticId::ComplexComponentNotBinaryFloat,
    }
}

/// Map a lowering issue returned by a sibling `passes::resolve` validator to its `DiagnosticId`.
fn sem008_diagnostic_id_from_issue(issue: &'static str) -> radix_diagnostics::DiagnosticId {
    crate::passes::resolve::lowering_diagnostic_id(issue)
}

#[cfg(test)]
#[path = "param_int_test.rs"]
mod param_int_tests;
