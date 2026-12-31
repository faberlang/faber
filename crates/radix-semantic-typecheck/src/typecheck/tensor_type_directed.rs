//! Type-directed tensor construction and early tensor API rejection during typecheck.
//!
//! `call` delegates here before ordinary receiver-intrinsic lookup or after namespace export
//! admission. Inputs are the checked receiver or namespace definition, method spelling,
//! explicit type arguments, and mutable HIR arguments. All identities must share this
//! checker's resolver, type/index arenas, and interner, with valid handles and acyclic
//! alias/inference chains. Catalog generic names must already be interned by analysis setup.
//! Namespace recognition tests the resolver name `tensor`, not library provenance.
//!
//! `None` declines dispatch without checking value arguments; `Some(TypeId)` consumes the
//! recognized case. Synthesized `Vacua.crea(fill, extents)` retains its claimed tensor type,
//! while namespace `creata` and `structa` first require a statically complete tensor target.
//! Argument checking annotates HIR, extends inference/call facts, and appends diagnostics;
//! accepted synthesized calls may also rewrite the method symbol to canonical `crea`.
//! Receiver resolution can path-compress substitutions even through shared checker access.
//!
//! Recognized rejection usually returns `error_type` after checking values for recovery.
//! Fill/data mismatches can instead retain the requested tensor type: callers must consult
//! diagnostics, not infer success from `Some` or a non-error result. These checks establish
//! neither extent-list equality with a constructor's claim nor flat-data length equality
//! with the target shape product. Runtime construction validation belongs downstream.
//!
//! `radix-intrinsics` owns catalog signatures; `crate::tensor_type_directed` extracts complete
//! static tensor types; sibling `tensor_index` owns general shape constraints. Receiver
//! reshape checking stays in `intrinsics`. Enclosing expression typing and finalization retain the
//! result for subsequent semantic analyses and HIR consumers.

use super::TypeChecker;
use super::store::StoreSite;
use crate::tensor_type_directed::complete_tensor_type;
use crate::{Type, TypeId, numeric_width};
use radix_hir::{HirArrayElement, HirCallArg, HirExpression, HirExpressionKind, HirStoreKind};
use radix_lexer::{Span, Symbol};

impl TypeChecker<'_> {
    /// Recognize a tensor bridge namespace by its import binding identity.
    pub fn is_tensor_namespace(&self, module_def_id: radix_hir::DefId) -> bool {
        self.imports.tensor_namespaces.contains(&module_def_id)
    }

    /// Handle synthesized tensor construction or diagnose retired receiver forms.
    ///
    /// `receiver_ty` must be the already-checked receiver's type in this checker;
    /// `name` is its HIR method symbol and `method_name` the dispatch spelling.
    /// Only a `Type::Tensor` exposed by alias/inference resolution enters this path;
    /// this function does not itself peel access markers. `None` means no special case
    /// matched and leaves arguments for the ordinary checker, though receiver resolution
    /// may already have compressed substitutions.
    ///
    /// Synthesized construction requires a `Vacua` receiver, a recognized `crea`
    /// spelling, and two arguments (fill, extents). It checks both arguments and
    /// may canonicalize `name`; `Some(claimed_type)` can accompany fill diagnostics.
    /// Explicit type arguments are not inspected for that synthesized form. The
    /// constructor and retirement checks precede ordinary intrinsic lookup so that
    /// an internal lowering form is accepted without restoring the retired source API.
    ///
    /// # Errors
    ///
    /// Recognized retired receiver forms, or type arguments on receiver `creata`,
    /// append a named issue and check all value expressions before returning
    /// `Some(error_type)`. A synthesized constructor with a non-integer extent list
    /// also returns that sentinel; a fill mismatch instead retains the claim.
    ///
    /// # Panics
    ///
    /// Panics on out-of-range type/index handles reached during checking, or argument symbols
    /// outside the checker's interner. Valid handles and acyclic chains are caller obligations.
    // WHY: this internal analysis entry threads independently supplied context; grouping it into a wrapper would not shrink the argument set.
    #[allow(clippy::too_many_arguments)]
    pub fn check_tensor_receiver_method_call(
        &mut self,
        receiver: &HirExpression,
        receiver_ty: TypeId,
        name: &mut Symbol,
        method_name: &str,
        explicit_type_args: &[TypeId],
        args: &mut [HirCallArg],
        span: Span,
    ) -> Option<TypeId> {
        let resolved = self.resolve_inferred_type(receiver_ty);
        if !matches!(self.types.get(resolved), Type::Tensor(_, _)) {
            return None;
        }

        if method_name == "structa" {
            self.invalid_operand_types(
                radix_diagnostics::DiagnosticId::TensorReceiverStructaRenamed,
                span,
            );
            self.typecheck_call_arg_exprs(args);
            return Some(self.error_type);
        }

        if method_name == "transpose" && args.len() == 2 {
            return Some(self.check_tensor_transpose_axes(receiver_ty, args, span));
        }

        if method_name == "creata" && !explicit_type_args.is_empty() {
            self.invalid_operand_types(
                radix_diagnostics::DiagnosticId::TensorReceiverCreataTypeArgs,
                span,
            );
            self.typecheck_call_arg_exprs(args);
            return Some(self.error_type);
        }

        // Retired tensor population methods have no receiver catalog rows, so
        // ordinary surface-to-canonical lookup can no longer recognize them.
        // Compare pack surfaces directly before intrinsic lookup to preserve a
        // useful retirement diagnostic. `crea` remains a Vector canonical name;
        // the removed English `from_flat` surface needs its own literal check.
        let crea_surface = self.config.locale_pack.map_or(
            radix_intrinsics::IntrinsicId::Create.canonical_key(),
            |pack| pack.intrinsic_surface(radix_intrinsics::IntrinsicId::Create.canonical_key()),
        );
        let strue_surface = self.config.locale_pack.map_or(
            radix_intrinsics::IntrinsicId::Build.canonical_key(),
            |pack| pack.intrinsic_surface(radix_intrinsics::IntrinsicId::Build.canonical_key()),
        );
        // `lower_construct` and the empty-literal rewrite synthesize a Vacua
        // receiver carrying the claimed tensor type, with fill then extents.
        // Recognize that internal shape despite removal of the receiver catalog
        // row. The pre-typed receiver also admits canonical `crea` from the empty
        // literal rewrite without reopening ordinary authored receiver calls.
        let is_construct = matches!(receiver.kind, HirExpressionKind::Empty)
            && (method_name == crea_surface
                || (method_name == radix_intrinsics::IntrinsicId::Create.canonical_key()
                    && receiver.ty.is_some()))
            && args.len() == 2;
        if is_construct {
            return Some(self.check_tensor_construct(receiver_ty, name, args, span));
        }
        let retired = if method_name == strue_surface || method_name == "from_flat" {
            Some(radix_diagnostics::DiagnosticId::TensorStrueRetired)
        } else if method_name == crea_surface
            || method_name == radix_intrinsics::IntrinsicId::Create.canonical_key()
        {
            Some(radix_diagnostics::DiagnosticId::TensorCreaRetired)
        } else {
            None
        };
        if let Some(issue) = retired {
            self.invalid_operand_types(issue, span);
            self.typecheck_call_arg_exprs(args);
            return Some(self.error_type);
        }

        None
    }

    /// Check the constructor's fill and extent list against its claimed tensor type.
    ///
    /// The caller has recognized a synthesized call and guarantees exactly two
    /// arguments. Return `error_type` for a non-tensor claim or non-integer extent
    /// list; a fill mismatch emits a diagnostic but preserves `claimed` for recovery.
    /// Shape/count equality is not established here. Extents must pass the structural
    /// integer-list predicate, which admits ordinary, bounded, or ranged lists with
    /// supported integer elements; it does not inspect their length or individual values.
    /// The fill is checked first with the claimed element type as its expectation.
    /// Rewrite the method symbol to canonical `crea` only if the current interner
    /// already contains that spelling; absence leaves `name` unchanged without an error.
    ///
    /// # Panics
    ///
    /// Indexing the argument slice panics if a tensor claim arrives with fewer
    /// than two arguments; the sole caller enforces the exact arity first.
    fn check_tensor_construct(
        &mut self,
        claimed: TypeId,
        name: &mut Symbol,
        args: &mut [HirCallArg],
        span: Span,
    ) -> TypeId {
        let resolved = self.resolve_inferred_type(claimed);
        let Some(elem) = (match self.types.get(resolved) {
            Type::Tensor(elem, _) => Some(*elem),
            _ => None,
        }) else {
            return self.error_type;
        };
        let fill = self.check_expr_with_expected(&mut args[0].expr, Some(elem));
        self.unify_assign_issue(
            fill,
            elem,
            args[0].span,
            radix_diagnostics::DiagnosticId::SemanticArgumentTypeMismatch,
        );
        // Constructor extents are synthesized from checked shape terms. A size
        // witness can retain an unsigned carrier, while the tensor runtime shape
        // list uses signed indices. Fit that witness with a checked store rather
        // than changing the admission rule for authored index vectors.
        if let HirExpressionKind::Array(elements) = &mut args[1].expr.kind {
            for element in elements {
                let HirArrayElement::Expr(expr) = element else {
                    continue;
                };
                if !matches!(expr.kind, HirExpressionKind::Path(_)) {
                    continue;
                }
                let ty = self.check_expr(expr);
                let resolved = self.resolve_inferred_type(ty);
                if !self.is_index_scalar(resolved)
                    && numeric_width::numerus_integer_width(self.types, resolved)
                        .is_some_and(|width| width.is_unsigned_int())
                {
                    let number = self.number_type();
                    self.wrap_implicit_store(
                        expr,
                        ty,
                        number,
                        StoreSite::new(HirStoreKind::Element),
                    );
                }
            }
        }
        let extents = self.check_expr(&mut args[1].expr);
        if !numeric_width::is_integer_index_vector(self.types, extents) {
            self.invalid_operand_types(
                radix_diagnostics::DiagnosticId::TensorIndexVectorIntegerElements,
                span,
            );
            return self.error_type;
        }
        if let Some(interner) = self.interner
            && let Some(canonical) =
                interner.lookup(radix_intrinsics::IntrinsicId::Create.canonical_key())
        {
            *name = canonical;
        }
        claimed
    }

    /// Dispatch a method on the canonical `tensor` namespace through the catalog.
    ///
    /// The definition and type arguments must belong to this checker's resolver
    /// and type arena; `call` is responsible for admitting the namespace export.
    /// Returns `None` without checking arguments for a different namespace or an
    /// unknown catalog name. `method_name` must already be the catalog spelling;
    /// this helper does not translate locale surfaces. Recognized calls return
    /// `Some(type)` and check or reject their arguments. Recognition of the namespace
    /// itself depends on a symbol named `tensor`, not on library provenance.
    ///
    /// # Errors
    ///
    /// Removed `structa_forma`, invalid generic arity, an incomplete/non-tensor
    /// target, or wrong value arity produces diagnostics and `Some(error_type)`,
    /// checking value expressions for recovery. Fill/data type mismatches append an
    /// argument diagnostic but retain `Some(target)` rather than returning the sentinel.
    ///
    /// # Panics
    ///
    /// Panics if a reached type/index handle or inspected symbol is outside its matching arena.
    pub fn check_tensor_namespace_method_call(
        &mut self,
        module_def_id: radix_hir::DefId,
        method_name: &str,
        explicit_type_args: &[TypeId],
        args: &mut [HirCallArg],
        span: Span,
    ) -> Option<TypeId> {
        if !self.is_tensor_namespace(module_def_id) {
            return None;
        }

        if method_name == "structa_forma" {
            self.invalid_operand_types(
                radix_diagnostics::DiagnosticId::TensorStructaShapeRemoved,
                span,
            );
            self.typecheck_call_arg_exprs(args);
            return Some(self.error_type);
        }

        if method_name == radix_intrinsics::IntrinsicId::Concat.canonical_key() {
            // Peers infer the element, so a call with no type arguments stays legal.
            // The catalog still has one generic slot: more explicit arguments are the
            // same arity error as other namespace intrinsics, before peer shapes run.
            if let Some(entry) =
                radix_intrinsics::lookup_namespace_method_by_name("tensor", method_name)
            {
                if explicit_type_args.len() > entry.generic.len()
                    && super::intrinsics::reject_catalog_arity(
                        self,
                        entry.generic,
                        entry.arg_count,
                        entry.missing_generic_issue,
                        entry.excess_generic_issue,
                        entry.value_arity_issue,
                        entry.diagnostic_method,
                        explicit_type_args,
                        args,
                        span,
                    )
                {
                    return Some(self.error_type);
                }
            }
            return Some(self.check_tensor_join_axis(args, span));
        }

        let entry = radix_intrinsics::lookup_namespace_method_by_name("tensor", method_name)?;
        if super::intrinsics::check_intrinsic_lifecycle(self, entry.lifecycle, span) {
            self.typecheck_call_arg_exprs(args);
            return Some(self.error_type);
        }
        Some(self.check_tensor_namespace_catalog_call(entry, explicit_type_args, args, span))
    }

    /// Bind the catalog's generic target before inspecting fill or data values.
    ///
    /// Generic-arity rejection owns argument recovery; nonzero value arity is checked by the
    /// fill/data helpers after target validation. The generic signature has no value parameters
    /// because its purpose is only to instantiate the target type. A complete tensor target is
    /// required before either supported value checker runs; unsupported entries recover by
    /// checking values and returning `error_type`. Generic names must already exist in the
    /// checker's interner: `interned_catalog_generics` otherwise uses `Symbol(0)`, not a new
    /// name or a diagnostic. The catalog must supply at least one type parameter; an empty
    /// generic list returns `error_type` without a new diagnostic or value checking here.
    fn check_tensor_namespace_catalog_call(
        &mut self,
        entry: &radix_intrinsics::NamespaceIntrinsic,
        explicit_type_args: &[TypeId],
        args: &mut [HirCallArg],
        span: Span,
    ) -> TypeId {
        if super::intrinsics::reject_catalog_arity(
            self,
            entry.generic,
            entry.arg_count,
            entry.missing_generic_issue,
            entry.excess_generic_issue,
            entry.value_arity_issue,
            entry.diagnostic_method,
            explicit_type_args,
            args,
            span,
        ) {
            return self.error_type;
        }
        let type_params = super::intrinsics::interned_catalog_generics(self, entry.generic);
        let Some(param_name) = type_params.first().map(|param| param.name) else {
            return self.error_type;
        };
        let ret = self.types.intern(crate::Type::Param(param_name));
        let sig = crate::FuncSig {
            type_params,
            params: Vec::new(),
            ret,
            err: None,
            is_async: false,
            is_generator: false,
            is_capturing: false,
            is_pure: false,
            is_readonly: false,
            is_static: false,
        };
        let mut bind_args = Vec::new();
        // The empty signature binds the target before values are inspected. This avoids
        // using a default fill/data type to infer a target that must be explicitly supplied.
        let bound =
            self.check_instantiated_call(&sig, explicit_type_args, &mut bind_args, span, None);
        let dummy_receiver = self.vacuum_type();
        // Reuse reshape's completeness validator without its receiver element/count checks;
        // construction has no existing tensor whose storage must be preserved.
        let target = super::intrinsics::validate_generic_typus_tensor(
            self,
            dummy_receiver,
            bound,
            None,
            span,
        );
        if target == self.error_type {
            self.typecheck_call_arg_exprs(args);
            return self.error_type;
        }
        match entry.faber_name {
            "creata" => self.check_tensor_module_creata_fill(target, args, span),
            "structa" => self.check_tensor_module_structa_data(target, args, span),
            _ => {
                self.typecheck_call_arg_exprs(args);
                self.error_type
            }
        }
    }

    /// Type one fill expression with the complete target's element as expectation.
    ///
    /// A failed complete-type extraction returns `error_type` without a new
    /// diagnostic or argument checking; the catalog path validates it first. Wrong value
    /// arity diagnoses and checks all arguments for recovery. A fill mismatch reports
    /// an error but still returns the target's element/shape tensor, so later inference
    /// can continue. The fill is checked once, not once per target element.
    fn check_tensor_module_creata_fill(
        &mut self,
        target: TypeId,
        args: &mut [HirCallArg],
        span: Span,
    ) -> TypeId {
        let resolved = self.resolve_inferred_type(target);
        let Some(complete) = complete_tensor_type(resolved, self.types) else {
            return self.error_type;
        };
        if args.len() != 1 {
            self.wrong_arity(
                radix_diagnostics::DiagnosticId::WrongNumberOfArguments,
                span,
            );
            self.typecheck_call_arg_exprs(args);
            return self.error_type;
        }
        let arg_ty = self.check_expr_with_expected(&mut args[0].expr, Some(complete.elem));
        self.unify_assign_issue(
            arg_ty,
            complete.elem,
            args[0].span,
            radix_diagnostics::DiagnosticId::SemanticArgumentTypeMismatch,
        );
        self.types.tensor_with_shape(complete.elem, complete.shape)
    }

    /// Type one flat data expression as a list of the complete target's element.
    ///
    /// As for fill construction, completeness is prevalidated by the catalog path;
    /// an incomplete target returns `error_type` without checking values again. Wrong
    /// arity checks arguments before returning `error_type`. The data expression is
    /// checked against `array(complete.elem)`, not an index-vector predicate. The target
    /// tensor shape is retained even on list-type mismatch. This establishes the list
    /// element contract, not equality of the data length and shape product.
    fn check_tensor_module_structa_data(
        &mut self,
        target: TypeId,
        args: &mut [HirCallArg],
        span: Span,
    ) -> TypeId {
        let resolved = self.resolve_inferred_type(target);
        let Some(complete) = complete_tensor_type(resolved, self.types) else {
            return self.error_type;
        };
        if args.len() != 1 {
            self.wrong_arity(
                radix_diagnostics::DiagnosticId::WrongNumberOfArguments,
                span,
            );
            self.typecheck_call_arg_exprs(args);
            return self.error_type;
        }
        let list_ty = self.types.array(complete.elem);
        let arg_ty = self.check_expr_with_expected(&mut args[0].expr, Some(list_ty));
        self.unify_assign_issue(
            arg_ty,
            list_ty,
            args[0].span,
            radix_diagnostics::DiagnosticId::SemanticArgumentTypeMismatch,
        );
        self.types.tensor_with_shape(complete.elem, complete.shape)
    }

    /// Check `x.transpose(axis i, axis j)`: two static axis indices swap in the
    /// receiver shape. Both arguments must carry the `axis` marker and be
    /// constant integers in range; equal extents are unambiguous here.
    fn check_tensor_transpose_axes(
        &mut self,
        receiver_ty: TypeId,
        args: &mut [HirCallArg],
        span: Span,
    ) -> TypeId {
        for arg in args.iter() {
            self.check_axis_marker(arg, true);
        }
        let mut axes = Vec::new();
        for arg in args.iter_mut() {
            self.check_expr(&mut arg.expr);
            match super::integer_range::const_int_value_resolved(
                &arg.expr,
                &self.const_values.const_int_values,
            ) {
                Some(value) => axes.push(value),
                None => {
                    self.invalid_operand_types(
                        radix_diagnostics::DiagnosticId::IndexedAxisNotConstant,
                        arg.span,
                    );
                    return self.error_type;
                }
            }
        }
        let resolved = self.resolve_inferred_type(receiver_ty);
        let (elem, shape) = match self.types.get(resolved) {
            Type::Tensor(elem, shape) => (*elem, *shape),
            _ => return self.error_type,
        };
        let shape = self.resolve_index(shape);
        let mut dims = match self.types.get_index(shape) {
            crate::IndexExpr::Tuple(dims) => dims.clone(),
            crate::IndexExpr::Literal(_) => vec![shape],
            _ => {
                self.invalid_operand_types(
                    radix_diagnostics::DiagnosticId::LogSumExpShapeNotStatic,
                    span,
                );
                return self.error_type;
            }
        };
        let [first, second] = [axes[0], axes[1]];
        let valid = dims.len() >= 2
            && usize::try_from(first).is_ok_and(|i| i < dims.len())
            && usize::try_from(second).is_ok_and(|i| i < dims.len());
        if !valid {
            self.invalid_operand_types(
                radix_diagnostics::DiagnosticId::AxisReductionOutOfRange,
                span,
            );
            return self.error_type;
        }
        dims.swap(first as usize, second as usize);
        let shape = self.types.intern_index(crate::IndexExpr::Tuple(dims));
        self.types.tensor_with_shape(elem, shape)
    }

    /// Check the namespace join form: static axis, at least two
    /// peer tensors agreeing off-axis; the result axis extent is their sum.
    fn check_tensor_join_axis(&mut self, args: &mut [HirCallArg], span: Span) -> TypeId {
        if args.len() != 2 {
            self.wrong_arity(
                radix_diagnostics::DiagnosticId::WrongNumberOfArguments,
                span,
            );
            self.typecheck_call_arg_exprs(args);
            return self.error_type;
        }
        self.check_axis_marker(&args[0], true);
        self.check_axis_marker(&args[1], false);
        self.check_expr(&mut args[0].expr);
        let Some(axis_value) = super::integer_range::const_int_value_resolved(
            &args[0].expr,
            &self.const_values.const_int_values,
        ) else {
            self.invalid_operand_types(
                radix_diagnostics::DiagnosticId::IndexedAxisNotConstant,
                args[0].span,
            );
            self.typecheck_call_arg_exprs(&mut args[1..]);
            return self.error_type;
        };
        // The peer list is checked elementwise so each tensor keeps its own type:
        // peers differ along the join axis, so a homogeneous list check would
        // reject them before the axis rule sees them.
        let mut shapes: Vec<(TypeId, Vec<crate::IndexId>)> = Vec::new();
        let mut shape_failure = false;
        match &mut args[1].expr.kind {
            HirExpressionKind::Array(elements) => {
                for element in elements.iter_mut() {
                    let radix_hir::HirArrayElement::Expr(peer) = element else {
                        shape_failure = true;
                        break;
                    };
                    self.check_expr(peer);
                    let Some(peer_ty) = peer.ty else {
                        shape_failure = true;
                        break;
                    };
                    let resolved = self.resolve_inferred_type(peer_ty);
                    let (elem, shape) = match self.types.get(resolved) {
                        Type::Tensor(elem, shape) => (*elem, *shape),
                        _ => {
                            self.invalid_operand_types(
                                radix_diagnostics::DiagnosticId::TypeMismatch,
                                peer.span,
                            );
                            return self.error_type;
                        }
                    };
                    let shape = self.resolve_index(shape);
                    let dims = match self.types.get_index(shape) {
                        crate::IndexExpr::Tuple(dims) => dims.clone(),
                        crate::IndexExpr::Literal(_) => vec![shape],
                        _ => {
                            self.invalid_operand_types(
                                radix_diagnostics::DiagnosticId::LogSumExpShapeNotStatic,
                                peer.span,
                            );
                            return self.error_type;
                        }
                    };
                    shapes.push((elem, dims));
                }
            }
            _ => shape_failure = true,
        }
        if shape_failure || shapes.len() < 2 {
            self.invalid_operand_types(radix_diagnostics::DiagnosticId::TypeMismatch, args[1].span);
            return self.error_type;
        }
        let Ok(axis) = usize::try_from(axis_value) else {
            self.invalid_operand_types(
                radix_diagnostics::DiagnosticId::AxisReductionOutOfRange,
                args[0].span,
            );
            return self.error_type;
        };
        let (first_elem, first_dims) = &shapes[0];
        if axis >= first_dims.len()
            || shapes.iter().any(|(elem, dims)| {
                elem != first_elem
                    || dims.len() != first_dims.len()
                    || dims
                        .iter()
                        .enumerate()
                        .any(|(i, d)| i != axis && !self.types.index_equals(*d, first_dims[i]))
            })
        {
            self.invalid_operand_types(radix_diagnostics::DiagnosticId::TypeMismatch, span);
            return self.error_type;
        }
        let mut total = first_dims[axis];
        for (_, dims) in &shapes[1..] {
            total = self.types.intern_index(crate::IndexExpr::Add {
                lhs: total,
                rhs: dims[axis],
            });
        }
        let mut sum = Some(0u64);
        for (_, dims) in &shapes {
            sum = match (
                sum,
                radix_types::evaluate_index_dimension(dims[axis], self.types),
            ) {
                (Some(acc), Ok(Some(v))) => acc.checked_add(v),
                _ => None,
            };
        }
        if let Some(sum) = sum {
            total = self.types.intern_index(crate::IndexExpr::Literal(sum));
        }
        let mut dims = first_dims.clone();
        dims[axis] = total;
        let shape = self.types.intern_index(crate::IndexExpr::Tuple(dims));
        args[0].expr.kind = HirExpressionKind::Literal(radix_hir::HirLiteral::Int(axis as u64));
        args[0].expr.ty = Some(self.number_type());
        self.types.tensor_with_shape(*first_elem, shape)
    }
}
