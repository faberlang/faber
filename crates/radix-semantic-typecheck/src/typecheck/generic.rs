//! Call-site instantiation and shared substitution of generic callable types.
//!
//! Call and intrinsic checking supply a resolved `FuncSig`, lowered explicit
//! generic arguments, mutable HIR value arguments, and an optional expected
//! result type. This module creates per-call type/index witnesses, checks the
//! arguments and result context, applies defaults, and validates domains, bounds,
//! and alternate-exit handling. Its substitution routines also serve nominal
//! field, method, pattern, and contract checking without running that pipeline.
//! Declaration collection and name resolution live upstream; argument stores and
//! access markers live in `call.rs`/`store.rs`, and index solving in `index_infer.rs`.
//!
//! Inputs must use this checker's type arena, interner, and declaration identities.
//! Signatures supply descriptors in declaration order, with defaults trailing
//! within each sort. Alias/substitution chains and recursively traversed structural
//! types must be acyclic; nominal definitions are not expanded by substitution.
//! Each instantiation shares one witness per generic symbol and freshens anonymous
//! parameter extents without rewriting the declared signature. Borrowed enclosing
//! type parameters stay rigid; the intrinsic-method path does not solve size terms.
//!
//! Checking annotates or rewrites argument HIR, updates inference state, appends
//! diagnostics, and may record `TypeTable::resolved_generic_calls`, deferred tensor
//! edge-policy calls, and runtime size bindings in `ShapeObligationTable`. Complete
//! binding vectors preserve descriptor order; runtime operands belong in the shape
//! side table rather than specialization keys. `expr.rs` installs the call's HIR ID
//! for those call-keyed facts. `tensor_edge_policy_generic.rs` discharges deferred
//! policy calls after body checking; analyzed HIR carries resolved call and size
//! facts toward MIR lowering.
//!
//! Failures do not roll back mutations. Many return the shared error type; others
//! retain a known result type to avoid cascades. A returned type or recorded call
//! is not proof of error-free analysis: diagnostics remain authoritative.
//! Substitution alone allocates arena entries without diagnosing. No files are
//! read and no processes are launched here. Invalid IDs can panic in arena accessors.

#[allow(clippy::wildcard_imports)]
// parent module provides shared imports for typechecking
use super::*;
use crate::IndexId;
use crate::format_faber_type_for_locale;
use radix_hir::HirCallArg;
use radix_syntax::NumericParamKind;
use radix_types::{add_index_constant, divide_index_exact};

/// Type-argument and default refusal issues for one numeric parameter family.
fn numeric_param_issues(
    family: NumericParamKind,
) -> (
    radix_diagnostics::DiagnosticId,
    radix_diagnostics::DiagnosticId,
) {
    match family {
        NumericParamKind::Float => (
            radix_diagnostics::DiagnosticId::FloatParamTypeArgNotFloat,
            radix_diagnostics::DiagnosticId::FloatParamDefaultNotFloat,
        ),
        NumericParamKind::Signed => (
            radix_diagnostics::DiagnosticId::SignedParamTypeArgNotSigned,
            radix_diagnostics::DiagnosticId::SignedParamDefaultNotSigned,
        ),
        NumericParamKind::Unsigned => (
            radix_diagnostics::DiagnosticId::UnsignedParamTypeArgNotUnsigned,
            radix_diagnostics::DiagnosticId::UnsignedParamDefaultNotUnsigned,
        ),
        NumericParamKind::Bits => (
            radix_diagnostics::DiagnosticId::BitsParamTypeArgNotBits,
            radix_diagnostics::DiagnosticId::BitsParamDefaultNotBits,
        ),
        NumericParamKind::Word => (
            radix_diagnostics::DiagnosticId::WordParamTypeArgNotWord,
            radix_diagnostics::DiagnosticId::WordParamDefaultNotWord,
        ),
        NumericParamKind::Page => (
            radix_diagnostics::DiagnosticId::PageParamTypeArgNotPage,
            radix_diagnostics::DiagnosticId::PageParamDefaultNotPage,
        ),
        NumericParamKind::Decimal => (
            radix_diagnostics::DiagnosticId::DecimalParamTypeArgNotDecimal,
            radix_diagnostics::DiagnosticId::DecimalParamDefaultNotDecimal,
        ),
    }
}

/// Per-call signature, type-witness map, size-witness map, policy-witness map,
/// explicitly bound symbols, and explicit `via _` policy-hole symbols.
///
/// Maps share witnesses across repeated occurrences of a symbol; an empty
/// explicit-symbol set means no witness was successfully bound explicitly.
struct CallInstantiation {
    sig: FuncSig,
    param_vars: FxHashMap<Symbol, TypeId>,
    shape_vars: FxHashMap<Symbol, IndexId>,
    policy_vars: FxHashMap<Symbol, radix_types::GenericPolicyArg>,
    explicit_bound: FxHashSet<Symbol>,
    explicit_policy_holes: FxHashSet<Symbol>,
}

/// One call-site `via _` policy hole whose witness was still unsolved when the
/// call returned, retained for finalization once enclosing constraints run.
pub(super) struct PendingPolicyHole {
    pub(super) var: radix_types::policy_inference::PolicyVar,
    pub(super) domain: Option<radix_types::PolicyDomain>,
}

/// Call-site policy-hole validation and specialization deferred until enclosing
/// call and binding constraints have unified.
pub(super) struct PendingPolicyCall {
    pub(super) span: radix_lexer::Span,
    /// The checked call expression's `HirId`, carried so the row recorded once
    /// the hole resolves retains the checked call identity.
    pub(super) call_id: Option<radix_hir::HirId>,
    pub(super) caller: Option<DefId>,
    pub(super) callee: Option<DefId>,
    pub(super) policy_callee: Option<DefId>,
    pub(super) holes: Vec<PendingPolicyHole>,
    pub(super) enclosing_policy_domains: FxHashMap<Symbol, radix_types::PolicyDomain>,
    pub(super) bindings: Option<Vec<ResolvedGenericBinding>>,
}

impl TypeChecker<'_> {
    /// Whether `ty` names one of the active function's type parameters.
    ///
    /// Tensor edge policies are compile-time selectors, so only a policy-sorted
    /// generic parameter can stand in for one. `Type::Param` is also used for
    /// magnitudo witnesses; accepting those here would defer an invalid policy
    /// until a later compiler stage. Resolves inference and aliases before
    /// testing the active declaration's sort; resolution can compress type
    /// substitutions. Non-parameter types return `false`.
    pub fn is_tensor_edge_policy_type_param(&self, ty: TypeId) -> bool {
        let mut resolved = self.resolve_inferred_type(ty);
        let mut seen = FxHashSet::default();
        while let Type::Alias(_, inner) = self.types.get(resolved) {
            if !seen.insert(resolved) {
                return false;
            }
            resolved = *inner;
        }
        match self.types.get(resolved) {
            Type::Param(symbol) => {
                self.fn_scope.generics.kinds.get(symbol)
                    == Some(&radix_syntax::GenericParamKind::Policy)
            }
            _ => false,
        }
    }

    /// Resolve a policy witness to the existing tensor edge policy identity.
    pub(super) fn tensor_edge_policy_symbol_type(&mut self, symbol: Symbol) -> Option<TypeId> {
        if self.is_policy_param_symbol(symbol) {
            return Some(self.types.intern(Type::Param(symbol)));
        }
        let word = self.interner?.resolve(symbol);
        let builtin = self
            .config
            .locale_pack
            .and_then(|pack| match pack.type_binding_kind(word) {
                Some(crate::locale::TypeBindingKind::TensorEdgePolicy(policy)) => Some(policy),
                _ => None,
            })
            .or_else(|| radix_types::BuiltinTensorEdgePolicy::from_latin(word));
        if let Some(policy) = builtin {
            return Some(self.types.tensor_edge_policy(policy));
        }
        let def = self.resolver.lookup(symbol)?;
        let entry = self.resolver.get_symbol(def)?;
        if entry.kind == crate::SymbolKind::Struct {
            Some(self.types.intern(Type::Struct(def)))
        } else {
            entry.ty
        }
    }

    pub(super) fn tensor_edge_policy_argument_type(&mut self, ty: TypeId) -> Option<TypeId> {
        let name = self.explicit_policy_of(ty)?;
        let symbol = self.interner?.lookup(name)?;
        self.tensor_edge_policy_symbol_type(symbol)
    }

    /// Check a callable with per-call generic witnesses, without access markers.
    ///
    /// `sig` and `explicit_type_args` must belong to this checker; the latter
    /// uses the lowered explicit-size encoding, not just ordinary type IDs.
    /// An empty list requests inference. `expected == None` supplies no result
    /// context. Size markers require the matching interner to decode their
    /// lowered spelling. Arguments are checked in place and may gain store
    /// conversions; the declared signature is borrowed and never rewritten.
    /// This synthesized-signature path retains no stable callee identity and
    /// does not diagnose scalar-function lifting attempts specially.
    ///
    /// Returns the resolved result type or a recovery type and appends errors
    /// to the checker. Even a non-error return can accompany diagnostics.
    /// Generic-call and runtime-size facts are recorded when available; callers
    /// must install `current_shape_call` to retain call-keyed obligations and
    /// separate runtime size sources from specialization witnesses. If descriptor
    /// resolution completes, even a nongeneric signature records an empty binding
    /// vector. An inferred root still unbound without a default prevents a
    /// complete record.
    pub fn check_instantiated_call(
        &mut self,
        sig: &FuncSig,
        explicit_type_args: &[TypeId],
        args: &mut [HirCallArg],
        span: radix_lexer::Span,
        expected: Option<TypeId>,
    ) -> TypeId {
        self.check_instantiated_call_impl(
            sig,
            explicit_type_args,
            args,
            span,
            expected,
            true,
            None,
            None,
            false,
            false,
            None,
        )
    }

    /// Check a source-declared callable without a stable specialization identity.
    ///
    /// Uses the same arena, explicit-argument, result-context, mutation, and
    /// diagnostic contract as `check_instantiated_call`, but enforces argument
    /// access markers. Used for interface methods, function values, and callable
    /// fields as well as methods without a known declaration. `axis_override`
    /// supplies declared axis flags by value-argument ordinal; `None` means no
    /// override and missing entries in a supplied slice are treated as false.
    /// With no override or callee identity, axis-marker checking is disabled,
    /// rather than treating every parameter as non-axis.
    /// Does not enable the scalar-user-function lifting diagnostic.
    pub fn check_instantiated_call_marked(
        &mut self,
        sig: &FuncSig,
        explicit_type_args: &[TypeId],
        args: &mut [HirCallArg],
        span: radix_lexer::Span,
        expected: Option<TypeId>,
        axis_override: Option<&[bool]>,
    ) -> TypeId {
        self.check_instantiated_call_impl(
            sig,
            explicit_type_args,
            args,
            span,
            expected,
            true,
            None,
            None,
            false,
            true,
            axis_override,
        )
    }

    /// Check a namespace-resolved user/library call without a specialization ID.
    ///
    /// Shares `check_instantiated_call`'s arena, explicit-argument, result-context,
    /// and recovery contract. Enforces access markers and diagnoses unsupported
    /// scalar-function lifting on tensor arguments. `policy_callee` optionally
    /// identifies the declaration for deferred edge-policy obligations, not for
    /// `ResolvedGenericCall::callee`, which remains absent on this path.
    ///
    /// `axis` overrides declared axis flags in value-argument order; missing
    /// entries are false. This path does not look up flags by `policy_callee`;
    /// without a slice, axis-marker checking is disabled. Argument HIR, inference,
    /// diagnostics, and generic/shape side tables may be updated even on failure.
    // WHY: this internal analysis entry threads independently supplied context; grouping it into a wrapper would not shrink the argument set.
    #[allow(clippy::too_many_arguments)]
    pub fn check_user_function_call(
        &mut self,
        sig: &FuncSig,
        explicit_type_args: &[TypeId],
        args: &mut [HirCallArg],
        span: radix_lexer::Span,
        expected: Option<TypeId>,
        policy_callee: Option<radix_hir::DefId>,
        axis: Option<&[bool]>,
    ) -> TypeId {
        self.check_instantiated_call_impl(
            sig,
            explicit_type_args,
            args,
            span,
            expected,
            true,
            None,
            policy_callee,
            true,
            true,
            axis,
        )
    }

    /// Check a direct user-function call and retain its declaration identity.
    ///
    /// `callee` must identify `sig` in this analysis. In addition to the input,
    /// mutation, and recovery contract of `check_instantiated_call`, this path
    /// enforces access markers, reads declared axis flags by `callee`, enables
    /// the scalar-function lifting diagnostic, and records `callee` for both
    /// generic specialization and deferred edge-policy checking. Diagnostics
    /// remain authoritative even when the resolved result type is returned.
    pub fn check_instantiated_call_for_callee(
        &mut self,
        callee: radix_hir::DefId,
        sig: &FuncSig,
        explicit_type_args: &[TypeId],
        args: &mut [HirCallArg],
        span: radix_lexer::Span,
        expected: Option<TypeId>,
    ) -> TypeId {
        self.check_instantiated_call_impl(
            sig,
            explicit_type_args,
            args,
            span,
            expected,
            true,
            Some(callee),
            Some(callee),
            true,
            true,
            None,
        )
    }

    /// Check a resolved method and retain its identity for policy obligations.
    ///
    /// Inputs, argument mutation, and recovery follow `check_instantiated_call`.
    /// `callee` identifies the method for axis flags and deferred edge-policy
    /// checks, but is not stored as the specialization callee. Access markers
    /// are enforced; unsupported scalar-function lifting is not diagnosed by
    /// the user-function path. The result may remain known despite errors.
    pub fn check_instantiated_method_call_for_callee(
        &mut self,
        callee: radix_hir::DefId,
        sig: &FuncSig,
        explicit_type_args: &[TypeId],
        args: &mut [HirCallArg],
        span: radix_lexer::Span,
        expected: Option<TypeId>,
    ) -> TypeId {
        self.check_instantiated_call_impl(
            sig,
            explicit_type_args,
            args,
            span,
            expected,
            true,
            None,
            Some(callee),
            false,
            true,
            None,
        )
    }

    /// Intrinsic-method argument checking with rigid shape terms.
    ///
    /// The signature comes from the receiver's type, so an `IndexExpr::Param`
    /// width belongs to the enclosing generic body, not to a new callee size
    /// parameter. This path skips anonymous-extent freshening and generic-size
    /// solving/recording so that width stays rigid. Type parameters are still
    /// substituted. No explicit generic arguments, expected result, access
    /// marker enforcement, or user-function lifting diagnostic are supplied.
    /// Arguments are checked in place; errors are appended and the return value
    /// follows the same recovery policy as `check_instantiated_call`.
    pub fn check_rigid_method_call(
        &mut self,
        sig: &FuncSig,
        args: &mut [HirCallArg],
        span: radix_lexer::Span,
    ) -> TypeId {
        self.check_instantiated_call_impl(
            sig,
            &[],
            args,
            span,
            None,
            false,
            None,
            None,
            false,
            false,
            None,
        )
    }

    /// Shared call pipeline; wrappers select identity, marker, and lifting policy.
    ///
    /// Explicit-argument validation precedes value checking; arguments and the
    /// expected result constrain holes before defaults are applied. Final
    /// domain/bound/error-channel checks consume those completed witnesses.
    /// Only parameter types are freshened for anonymous extents. The result and
    /// alternate exit still receive named generic substitution, but their
    /// anonymous extent IDs are copied from the declaration. The rigid-method
    /// wrapper skips freshening and binding-vector resolution altogether.
    /// Failures do not roll back inference, HIR, or side-table entries.
    // WHY: this internal analysis entry threads independently supplied context; grouping it into a wrapper would not shrink the argument set.
    #[allow(clippy::too_many_arguments)]
    fn check_instantiated_call_impl(
        &mut self,
        sig: &FuncSig,
        explicit_type_args: &[TypeId],
        args: &mut [HirCallArg],
        span: radix_lexer::Span,
        expected: Option<TypeId>,
        solve_shape_params: bool,
        callee: Option<radix_hir::DefId>,
        policy_callee: Option<radix_hir::DefId>,
        user_function: bool,
        markers: bool,
        axis_override: Option<&[bool]>,
    ) -> TypeId {
        // The callee's declared parameter types, captured before any call-site
        // instantiation: a generic `copy` parameter decides duplicability at
        // the concrete argument (the `copy_nonduplicable_member` call site).
        let declared_params: Vec<TypeId> = sig.params.iter().map(|param| param.ty).collect();
        // Anonymous extent holes in a callee's parameters must be fresh for each
        // call: the declared term is shared, so binding it directly would let
        // the first caller constrain later callers. Receiver-derived intrinsic
        // signatures instead retain their enclosing body's rigid size terms.
        let sig = if solve_shape_params {
            self.instantiate_anonymous_extents(sig)
        } else {
            sig.clone()
        };
        // Magnitudo shape params are carried by the signature's generic
        // descriptors: the declared sort is authoritative, so a size param
        // is a shape param even when no signature shape mentions it.
        let shape_symbols = if solve_shape_params {
            sig.type_params
                .iter()
                .filter(|param| param.sort == GenericParamSort::Size)
                .map(|param| param.name)
                .collect()
        } else {
            FxHashSet::default()
        };
        let projection_signature = sig.clone();
        let CallInstantiation {
            mut sig,
            param_vars,
            mut shape_vars,
            mut policy_vars,
            explicit_bound,
            explicit_policy_holes,
        } = if explicit_type_args.is_empty() {
            self.instantiate_inferred_bindings(&sig, &shape_symbols)
        } else if let Some(error_ty) = self.reject_invalid_explicit_type_args(
            &sig,
            explicit_type_args,
            args,
            span,
            policy_callee,
        ) {
            return error_ty;
        } else if self.reject_type_arg_domain_misses(
            &sig,
            &self.split_explicit_args(explicit_type_args).0,
            span,
        ) {
            self.typecheck_call_arg_exprs(args);
            return self.error_type;
        } else {
            self.bind_explicit_type_args(&sig, explicit_type_args, &shape_symbols)
        };

        if let Some(callee_def) = policy_callee
            && let Some(space_defs) = self
                .callables
                .space_witness_params
                .get(&callee_def)
                .cloned()
        {
            self.substitute_space_witness_refs_in_sig(&space_defs, &param_vars, &mut sig);
        }

        if !explicit_type_args.is_empty() && self.validate_complex_components_in_sig(&sig, span) {
            self.typecheck_call_arg_exprs(args);
            return self.error_type;
        }

        let invalid_arithmetic = sig
            .params
            .iter()
            .find_map(|param| self.first_index_arithmetic_error_in_type(param.ty))
            .or_else(|| self.first_index_arithmetic_error_in_type(sig.ret))
            .or_else(|| {
                sig.err
                    .and_then(|error| self.first_index_arithmetic_error_in_type(error))
            });
        if let Some(error) = invalid_arithmetic {
            let message = crate::shape::figura_arithmetic_error_message(error);
            let reason = crate::shape::figura_arithmetic_reason(message)
                .unwrap_or("invalid dimension arithmetic");
            self.error_id_with_args(
                SemanticErrorKind::LoweringError,
                radix_diagnostics::DiagnosticId::ShapeArithmeticInvalid,
                span,
                &[("reason", reason.to_owned())],
            );
            self.typecheck_call_arg_exprs(args);
            return self.error_type;
        }

        // A lifting attempt (a scalar user function called on a tensor) is one
        // diagnosed error. The scalar result type is not the tensor the
        // caller meant, so the call takes the type its context expects
        // instead of cascading a second mismatch.
        //
        // An imported function has no consumer-local declaration `DefId` on
        // the namespace path, so its interface flags arrive as an explicit
        // override; local callees and imported methods read `axis_params`.
        let axis = axis_override.map(<[bool]>::to_vec).or_else(|| {
            let axis_key = callee.or(if user_function { None } else { policy_callee });
            axis_key.and_then(|key| self.callables.axis_params.get(&key).cloned())
        });
        // Explicit arguments can bind other sorts while leaving a type parameter
        // omitted. The projection helper skips type witnesses already bound.
        let mut projection_evidence = if solve_shape_params {
            self.prepare_projection_inference(&mut sig, &declared_params, &param_vars)
        } else {
            Vec::new()
        };
        let promise_witness_start = self.infer.empty_promise_witnesses.len();
        let errors_before_args = self.errors.len();
        let lifted = self.with_call_declared_params(declared_params.clone(), |tc| {
            tc.check_call_args_lifting(
                &sig,
                args,
                span,
                user_function,
                markers,
                axis.as_deref(),
                &mut projection_evidence,
            )
        });
        if lifted {
            let pending_policy_holes =
                self.collect_pending_policy_holes(&sig, &policy_vars, &explicit_policy_holes);
            if !pending_policy_holes.is_empty() {
                self.pending_policy_calls.push(PendingPolicyCall {
                    span,
                    call_id: self.shape_site.call,
                    caller: self.fn_scope.def_id,
                    callee,
                    policy_callee,
                    holes: pending_policy_holes,
                    enclosing_policy_domains: self.fn_scope.generics.policy_domains.clone(),
                    bindings: None,
                });
            }
            return expected.unwrap_or(self.error_type);
        }
        let projection_failed = self.finish_projection_inference(
            &sig,
            &param_vars,
            &projection_evidence,
            span,
            self.errors.len() > errors_before_args,
        );
        if !projection_evidence.is_empty() {
            let mut vars = param_vars.clone();
            let mut sizes = shape_vars.clone();
            sig.ret =
                self.substitute_type_params(projection_signature.ret, &mut vars, Some(&mut sizes));
            sig.err = projection_signature
                .err
                .map(|err| self.substitute_type_params(err, &mut vars, Some(&mut sizes)));
        }
        // A result that only needs a checked integer or point-membership store
        // to reach the slot (`int` into `u8`, `point<Worker>` into
        // `point<Senior>`) is not a mismatch: the caller applies that store.
        if let Some(expected) = expected
            && self.store_narrowing_target(sig.ret, expected).is_none()
            && self.optional_int_policy_store(sig.ret, expected).is_none()
            && !self.is_compatible_point_store_candidate(sig.ret, expected)
        {
            // A return-only shape param leaves the return type's whole
            // shape as the callee's own unbound inference hole. Binding it
            // from the expected type is inference, not a run-time shape
            // boundary of the enclosing store, return, or argument slot (those
            // are checked on the call's result afterwards), so suspend the
            // boundary contexts: otherwise the hole meeting a ranked
            // expectation reports `cannot_infer_tensor_shape`. Returns whose
            // shape is not a bare callee hole keep the boundary path.
            if self.return_shape_is_unbound_hole(sig.ret) {
                self.with_cleared_shape_boundary(|tc| {
                    let saved_store = tc.store_state.current_expr.take();
                    tc.unify_carrier_assign(
                        sig.ret,
                        expected,
                        span,
                        radix_diagnostics::DiagnosticId::ExpressionTypeMismatch,
                    );
                    tc.store_state.current_expr = saved_store;
                });
            } else {
                self.unify_carrier_assign(
                    sig.ret,
                    expected,
                    span,
                    radix_diagnostics::DiagnosticId::ExpressionTypeMismatch,
                );
            }
        }
        // Infallible promise arguments supply an empty alternate only when
        // no inhabited argument or result context settled that parameter.
        let witnessed: FxHashSet<_> = self.infer.empty_promise_witnesses[promise_witness_start..]
            .iter()
            .map(|ty| self.resolve_inferred_type(*ty))
            .collect();
        let never = self.types.primitive(Primitive::Never);
        for ty in param_vars.values().copied() {
            let ty = self.resolve_inferred_type(ty);
            if witnessed.contains(&ty) && self.is_infer(ty) {
                self.unify_invariant_issue(
                    never,
                    ty,
                    span,
                    radix_diagnostics::DiagnosticId::ExpressionTypeMismatch,
                );
            }
        }
        // Collect any explicit `via _` holes still unsolved after immediate
        // argument and expected-type checking so enclosing call constraints can
        // still solve linked holes before finalization validates or refuses them.
        let pending_policy_holes =
            self.collect_pending_policy_holes(&sig, &policy_vars, &explicit_policy_holes);
        // Validate any solved `point P` witness against concrete point types or
        // active enclosing `point` parameters before accepting the call.
        if let Some(callee_def) = policy_callee
            && let Some(point_names) = self
                .callables
                .point_witness_params
                .get(&callee_def)
                .cloned()
        {
            for name in point_names {
                if let Some(&witness) = param_vars.get(&name) {
                    let resolved = self.resolve_inferred_type(witness);
                    if !self.is_infer(resolved)
                        && !matches!(self.types.get(resolved), Type::Error)
                        && !self.is_point_witness_type(resolved)
                    {
                        self.error_id(
                            SemanticErrorKind::TypeMismatch,
                            radix_diagnostics::DiagnosticId::GenericArgumentKindMismatch,
                            span,
                        );
                        return self.error_type;
                    }
                }
            }
        }
        // Validate any policy witness already solved by inference against
        // declared policy domains or the active locale vocabulary before
        // specialization. Deferred holes are validated at finalization once
        // solved.
        if self.reject_inferred_policy_domain_misses(&sig, &policy_vars, &explicit_bound, span) {
            return self.error_type;
        }
        // Arguments and the result context take precedence over defaults.
        // Resolve descriptors in order, binding a default only for an unbound
        // root. A default can be applied only if every earlier descriptor yielded
        // a witness. An incomplete vector is not a specialization record;
        // earlier bindings still remain visible to the checks below.
        let mut deferred_bindings = None;
        if solve_shape_params
            && !projection_failed
            && let Some(mut bindings) = self.resolve_generic_bindings(
                &sig,
                &param_vars,
                &mut shape_vars,
                &mut policy_vars,
                &explicit_bound,
                &explicit_policy_holes,
                span,
            )
        {
            let runtime_size_symbols =
                self.capture_runtime_call_size_bindings(&sig.type_params, &shape_vars, span);
            self.reject_negative_constant_size_args(
                &sig.type_params,
                &shape_vars,
                &runtime_size_symbols,
                span,
            );
            // Runtime extent identity belongs in the sidecar operand map, not
            // in the instance key. Keep the callee's formal generic symbol as
            // the key witness while its instantiated signature above retains
            // the caller's concrete runtime source.
            for binding in &mut bindings {
                if runtime_size_symbols.contains(&binding.name)
                    && let GenericWitness::Size(_) = binding.witness
                {
                    binding.witness = GenericWitness::Size(
                        self.types.intern_index(IndexExpr::Param(binding.name)),
                    );
                }
            }
            if pending_policy_holes.is_empty() {
                let resolved_call = ResolvedGenericCall {
                    call_span: span,
                    call_id: self.shape_site.call,
                    callee,
                    bindings,
                };
                if !resolved_call.bindings.is_empty() {
                    self.tensor_policy.tensor_edge_generic_calls.push(
                        super::tensor_edge_policy_generic::GenericPolicyCall {
                            caller: self.fn_scope.def_id,
                            callee: policy_callee,
                            span,
                            bindings: resolved_call.bindings.clone(),
                        },
                    );
                }
                self.types.resolved_generic_calls.push(resolved_call);
            } else {
                deferred_bindings = Some(bindings);
            }
        }
        if !pending_policy_holes.is_empty() {
            self.pending_policy_calls.push(PendingPolicyCall {
                span,
                call_id: self.shape_site.call,
                caller: self.fn_scope.def_id,
                callee,
                policy_callee,
                holes: pending_policy_holes,
                enclosing_policy_domains: self.fn_scope.generics.policy_domains.clone(),
                bindings: deferred_bindings,
            });
        }
        // A shape param bound by neither arguments nor the expected type is
        // an explicit error, never a silent guess.
        if self.reject_unbound_shape_params(&shape_vars, &declared_params, span) {
            return self.error_type;
        }
        // A policy param without an explicit `via` argument or declaration default
        // cannot be inferred from value arguments.
        if self.reject_unbound_policy_params(&sig, &policy_vars, &explicit_policy_holes, span) {
            return self.error_type;
        }
        if self.reject_inferred_type_arg_domain_misses(&sig, &param_vars, span) {
            return self.error_type;
        }
        if self.validate_complex_components_in_sig(&sig, span) {
            return self.error_type;
        }
        // Bound failures preserve the known result to avoid a second error in
        // the surrounding binding. Contract checking accepts declared nominal
        // membership as well as its builtin exceptions.
        self.reject_bound_misses(&sig, &param_vars, span);
        if self.reject_failable_call(&sig, span) || projection_failed {
            return self.error_type;
        }
        let ret = self.resolve_inferred_type(sig.ret);
        if let Type::PromiseFailable(success, error) = *self.types.get(ret)
            && self.is_bottom(error)
        {
            return self.types.promissum(self.resolve_inferred_type(success));
        }
        ret
    }

    /// Call-site instantiation with no explicit type arguments: one fresh
    /// infer per Typus descriptor, one fresh index hole per magnitudo
    /// symbol, then signature substitution.
    fn instantiate_inferred_bindings(
        &mut self,
        sig: &FuncSig,
        shape_symbols: &FxHashSet<Symbol>,
    ) -> CallInstantiation {
        let mut param_vars = FxHashMap::default();
        // Pre-create one infer per Typus descriptor so a param that
        // occurs in no signature type still has a bindable slot for
        // defaults and for the resolved-binding record.
        for param in &sig.type_params {
            if param.sort == GenericParamSort::Type {
                let infer = self.fresh_infer();
                param_vars.insert(param.name, infer);
            }
        }
        let mut policy_vars = FxHashMap::default();
        for param in &sig.type_params {
            if param.sort == GenericParamSort::Policy {
                policy_vars.insert(param.name, self.fresh_policy_hole());
            }
        }
        let mut shape_vars = self.shape_vars_for(shape_symbols);
        self.seed_rigid_enclosing_params(sig, &mut param_vars);
        let sig = self.substitute_func_sig_with_policies(
            sig,
            &mut param_vars,
            Some(&mut shape_vars),
            Some(&policy_vars),
        );
        CallInstantiation {
            sig,
            param_vars,
            shape_vars,
            policy_vars,
            explicit_bound: FxHashSet::default(),
            explicit_policy_holes: FxHashSet::default(),
        }
    }

    /// Keep the enclosing function's own rigid type parameters rigid when a
    /// callee signature merely borrows them.
    ///
    /// A value callee's signature (`(T) → U f` inside `fn ap<T, U>`) declares
    /// no type parameters of its own, yet its `T` and `U` are the enclosing
    /// function's rigid params. `substitute_type_params` would
    /// otherwise turn every `Type::Param` leaf into a fresh infer with no rigid
    /// anchor, so a later `out.append(f(x))` records an unsolvable hole
    /// (`cannot_infer_expression_type`). Seeding the identity mapping keeps
    /// those borrowed params rigid; the callee's own descriptors still take
    /// fresh infers for argument-driven solving.
    fn seed_rigid_enclosing_params(
        &mut self,
        sig: &FuncSig,
        param_vars: &mut FxHashMap<Symbol, TypeId>,
    ) {
        if self.fn_scope.generics.kinds.is_empty()
            && self.fn_scope.generics.genus_param_kinds.is_empty()
        {
            return;
        }
        let own: FxHashSet<Symbol> = sig.type_params.iter().map(|param| param.name).collect();
        let mut symbols = FxHashSet::default();
        let mut seen = FxHashSet::default();
        for param in &sig.params {
            collect_type_param_symbols(param.ty, self.types, &mut seen, &mut symbols);
        }
        collect_type_param_symbols(sig.ret, self.types, &mut seen, &mut symbols);
        if let Some(err) = sig.err {
            collect_type_param_symbols(err, self.types, &mut seen, &mut symbols);
        }
        for sym in symbols {
            if own.contains(&sym)
                || !(self.fn_scope.generics.kinds.contains_key(&sym)
                    || self.fn_scope.generics.genus_param_kinds.contains_key(&sym))
            {
                continue;
            }
            param_vars
                .entry(sym)
                .or_insert_with(|| self.types.intern(Type::Param(sym)));
        }
    }

    /// Call-site instantiation for an explicit argument list. The list binds
    /// by marker: an unmarked argument binds the next Typus param, a `size`
    /// argument binds the next magnitudo param, and the two cursors advance
    /// independently. Every Typus slot the list leaves unbound falls to a
    /// fresh infer, and every unbound size slot stays an index hole. Both maps
    /// are solved from arguments and the result context, then defaults.
    /// Arity/sort checks and explicit finite-domain checks must already have
    /// accepted the list. An undecodable size name leaves its hole available to
    /// inference and is not marked explicit; this helper emits no rejection.
    fn bind_explicit_type_args(
        &mut self,
        sig: &FuncSig,
        explicit_type_args: &[TypeId],
        shape_symbols: &FxHashSet<Symbol>,
    ) -> CallInstantiation {
        let (type_args, size_args, policy_args) = self.split_explicit_args(explicit_type_args);
        let mut param_vars = FxHashMap::default();
        let mut explicit_bound = FxHashSet::default();
        for (param, ty) in sig
            .type_params
            .iter()
            .filter(|param| param.sort == GenericParamSort::Type)
            .zip(type_args.iter())
        {
            param_vars.insert(param.name, *ty);
            explicit_bound.insert(param.name);
        }
        for param in &sig.type_params {
            if param.sort == GenericParamSort::Type {
                param_vars
                    .entry(param.name)
                    .or_insert_with(|| self.fresh_infer());
            }
        }
        self.seed_rigid_enclosing_params(sig, &mut param_vars);
        let mut shape_vars = self.shape_vars_for(shape_symbols);
        self.bind_explicit_magnitudo_args(sig, &size_args, &mut shape_vars, &mut explicit_bound);
        let mut policy_vars = FxHashMap::default();
        let mut explicit_policy_holes = FxHashSet::default();
        self.bind_explicit_policy_args(
            sig,
            &policy_args,
            &mut policy_vars,
            &mut explicit_bound,
            &mut explicit_policy_holes,
        );
        for param in &sig.type_params {
            if param.sort == GenericParamSort::Policy {
                policy_vars
                    .entry(param.name)
                    .or_insert_with(|| self.fresh_policy_hole());
            }
        }
        let instantiated_sig = self.substitute_func_sig_with_policies(
            sig,
            &mut param_vars,
            Some(&mut shape_vars),
            Some(&policy_vars),
        );
        CallInstantiation {
            sig: instantiated_sig,
            param_vars,
            shape_vars,
            policy_vars,
            explicit_bound,
            explicit_policy_holes,
        }
    }

    /// Reject a size-slot argument whose compile-time value is negative.
    ///
    /// A runtime integer supplied to a generic size slot needs a nonnegative
    /// size lift. Constant affine witnesses below zero cannot satisfy it and
    /// receive `size_lift_negative`; symbols already captured as runtime size
    /// bindings are left to lowering. This only recognizes the literal and
    /// static-binding affine forms below, not every possible arithmetic term.
    fn reject_negative_constant_size_args(
        &mut self,
        params: &[radix_types::GenericParamDescriptor],
        shape_vars: &FxHashMap<Symbol, IndexId>,
        runtime_symbols: &FxHashSet<Symbol>,
        span: radix_lexer::Span,
    ) {
        for param in params {
            if param.sort != GenericParamSort::Size || runtime_symbols.contains(&param.name) {
                continue;
            }
            let Some(witness) = shape_vars.get(&param.name).copied() else {
                continue;
            };
            let witness = self.resolve_index(witness);
            let negative = match self.types.get_index(witness) {
                IndexExpr::Affine { base, offset } => match self.types.get_index(*base) {
                    IndexExpr::Literal(value) => {
                        let total = i128::from(*value) + *offset;
                        (total < 0).then_some(total)
                    }
                    // A static `const size N = <literal>` folds here, so
                    // `N - 1` with `N = 0` fails the same lift obligation.
                    // Declared sizes reach figura terms as
                    // Runtime(ScalarBinding(def)); forwarded params resolve
                    // through the scope stack.
                    IndexExpr::Param(sym) => self
                        .hir_value_binding_def(*sym)
                        .and_then(|def| self.const_values.static_size_values.get(&def).copied())
                        .map(|value| i128::from(value) + *offset)
                        .filter(|total| *total < 0),
                    IndexExpr::Runtime(RuntimeExtentId::ScalarBinding(def)) => self
                        .const_values
                        .static_size_values
                        .get(def)
                        .map(|value| i128::from(*value) + *offset)
                        .filter(|total| *total < 0),
                    _ => None,
                },
                _ => None,
            };
            if let Some(total) = negative {
                self.invalid_operand_types_with_args(
                    radix_diagnostics::DiagnosticId::SizeLiftNegativeOperand,
                    span,
                    &[("value", total.to_string())],
                );
            }
        }
    }

    /// Diagnose negative affine extents based on known static size bindings.
    ///
    /// Used for store annotations: `N - 1` with `const size N = 0` cannot pass
    /// the size lift. Walks tuple dimensions and checks affine terms backed by
    /// `static_size_values`; it does not rewrite the shape or evaluate arbitrary
    /// arithmetic. Unknown and nonnegative values produce no diagnostic.
    pub fn reject_negative_static_affine_extents(
        &mut self,
        shape: IndexId,
        span: radix_lexer::Span,
    ) {
        let mut work = vec![shape];
        while let Some(id) = work.pop() {
            match self.types.get_index(id).clone() {
                IndexExpr::Tuple(dims) => work.extend(dims.iter().rev().copied()),
                IndexExpr::Affine { base, offset } => {
                    // A declared size reaches figura terms as
                    // Runtime(ScalarBinding(def)); a forwarded size param
                    // stays Param(sym) and resolves through the scope stack.
                    let binding = match self.types.get_index(base).clone() {
                        IndexExpr::Runtime(RuntimeExtentId::ScalarBinding(def)) => Some(def),
                        IndexExpr::Param(sym) => self.hir_value_binding_def(sym),
                        _ => None,
                    };
                    let Some(total) = binding
                        .and_then(|def| self.const_values.static_size_values.get(&def).copied())
                        .map(|value| i128::from(value) + offset)
                        .filter(|total| *total < 0)
                    else {
                        continue;
                    };
                    self.invalid_operand_types_with_args(
                        radix_diagnostics::DiagnosticId::SizeLiftNegativeOperand,
                        span,
                        &[("value", total.to_string())],
                    );
                }
                _ => {}
            }
        }
    }

    /// Returns the shared error type when explicit args are invalid for `sig`.
    ///
    /// The list is split by marker into type arguments and `size` arguments
    /// (`split_explicit_args`). Each side binds its own sort's params in
    /// declared order. The type side must cover the non-defaulted Typus
    /// prefix once it starts (a list of only `size` arguments leaves every
    /// type to inference), and a nonempty size side must cover the non-defaulted
    /// magnitudo prefix. A `size` argument on a callee that declares no
    /// magnitudo param is `size_marker_unexpected`; one past the last
    /// declared magnitudo param is an arity miss.
    ///
    /// An empty size-only or type-only partition leaves the other sort to
    /// inference. `None` means this validation accepted the list, not that its
    /// witnesses satisfy domains or bounds. On rejection, argument expressions
    /// are still checked and `Some(error_type)` is returned.
    ///
    /// # Panics
    ///
    /// Debug builds assert that the original explicit list is nonempty.
    fn reject_invalid_explicit_type_args(
        &mut self,
        sig: &FuncSig,
        explicit_type_args: &[TypeId],
        args: &mut [HirCallArg],
        span: radix_lexer::Span,
        policy_callee: Option<DefId>,
    ) -> Option<TypeId> {
        debug_assert_ne!(explicit_type_args, []);

        let (type_args, size_args, policy_args) = self.split_explicit_args(explicit_type_args);
        let typus: Vec<&radix_types::GenericParamDescriptor> = sig
            .type_params
            .iter()
            .filter(|param| param.sort == GenericParamSort::Type)
            .collect();
        let magnitudo: Vec<&radix_types::GenericParamDescriptor> = sig
            .type_params
            .iter()
            .filter(|param| param.sort == GenericParamSort::Size)
            .collect();
        let via: Vec<&radix_types::GenericParamDescriptor> = sig
            .type_params
            .iter()
            .filter(|param| param.sort == GenericParamSort::Policy)
            .collect();
        if sig.type_params.is_empty() {
            self.wrong_arity(
                radix_diagnostics::DiagnosticId::CalleeTypeArgsUnsupported,
                span,
            );
            return Some(self.reject_explicit_args(args));
        }
        if magnitudo.is_empty() && !size_args.is_empty() {
            // The marker is written where the callee declares no `size`
            // parameter at all, as `axis` is on a parameter not declared
            // `axis`.
            self.error_id(
                SemanticErrorKind::ModeMismatch,
                radix_diagnostics::DiagnosticId::SizeMarkerUnexpected,
                span,
            );
            return Some(self.reject_explicit_args(args));
        }
        if via.is_empty() && !policy_args.is_empty() {
            self.error_id(
                SemanticErrorKind::ModeMismatch,
                radix_diagnostics::DiagnosticId::ViaMarkerUnexpected,
                span,
            );
            return Some(self.reject_explicit_args(args));
        }
        if size_args.len() > magnitudo.len() || policy_args.len() > via.len() {
            self.wrong_arity(
                radix_diagnostics::DiagnosticId::WrongNumberOfTypeArguments,
                span,
            );
            return Some(self.reject_explicit_args(args));
        }
        // Validate each explicit `via` argument: reject forwarding a non-policy
        // generic parameter (`T` or `size N`) as a wrong-sort argument, admit
        // enclosing `via V` parameters subject to domain inclusion, and check
        // concrete names against a domain or the active locale vocabulary.
        for (param, policy_ty) in via.iter().zip(policy_args.iter()) {
            let Some(name) = self.explicit_policy_of(*policy_ty) else {
                continue;
            };
            let name = name.to_owned();
            // Holes are bound as inference witnesses and refused at finalization.
            if name == "_" {
                continue;
            }
            if let Some(sym) = self.interner.and_then(|interner| interner.lookup(&name)) {
                if matches!(
                    self.fn_scope.generics.enclosing_kind(sym),
                    Some(
                        radix_syntax::GenericParamKind::Type | radix_syntax::GenericParamKind::Size
                    )
                ) {
                    self.reject_type_arg_sort(param, span);
                    return Some(self.reject_explicit_args(args));
                }
                if self.is_policy_param_symbol(sym) {
                    if let Some(target) = &param.domain
                        && !self
                            .fn_scope
                            .generics
                            .policy_domains
                            .get(&sym)
                            .is_some_and(|source| self.policy_domain_is_subset_of(source, target))
                    {
                        self.invalid_operand_types_with_args(
                            radix_diagnostics::DiagnosticId::PolicyDomainNotSubset,
                            span,
                            &[("policy", name)],
                        );
                        return Some(self.reject_explicit_args(args));
                    }
                    continue;
                }
            }
            if let Some(domain) = &param.domain {
                if !self.concrete_policy_in_domain(&name, domain) {
                    self.invalid_operand_types_with_args(
                        radix_diagnostics::DiagnosticId::PolicyArgOutsideDomain,
                        span,
                        &[("policy", name)],
                    );
                    return Some(self.reject_explicit_args(args));
                }
                continue;
            }
            // Imported requirements can identify class-valued policies before
            // local nominal obligations are collected.
            let edge_class = policy_callee.is_some_and(|callee| {
                self.tensor_edge_policy_parameter_is_required(callee, param.name)
            }) && self
                .tensor_edge_policy_argument_type(*policy_ty)
                .is_some_and(|ty| matches!(self.types.get(ty), Type::Struct(_)));
            if !edge_class && !is_valid_concrete_policy_name(&name, self.config.locale_pack) {
                let nominal = self
                    .interner
                    .and_then(|interner| interner.lookup(&name))
                    .filter(|sym| {
                        self.resolver
                            .lookup(*sym)
                            .and_then(|def| self.resolver.get_symbol(def))
                            .is_some_and(|entry| entry.kind == crate::SymbolKind::Struct)
                    });
                // Requirements are collected only after all bodies are checked.
                // Defer nominal witnesses until that pass can distinguish an
                // edge provider from a class passed to an unrelated policy slot.
                if let Some(sym) = nominal {
                    self.tensor_policy.pending_nominal_policy_args.push((
                        policy_callee,
                        param.name,
                        sym,
                        span,
                    ));
                } else {
                    self.invalid_operand_types_with_args(
                        radix_diagnostics::DiagnosticId::GenericPolicyArgInvalid,
                        span,
                        &[("policy", name)],
                    );
                    return Some(self.reject_explicit_args(args));
                }
            }
        }
        if type_args.len() > typus.len()
            && size_args.len() >= magnitudo.len()
            && type_args[typus.len()..]
                .iter()
                .take(via.len().saturating_sub(policy_args.len()))
                .any(|ty| matches!(self.types.get(*ty), Type::Infer(_)))
        {
            self.error_id(
                SemanticErrorKind::LoweringError,
                radix_diagnostics::DiagnosticId::PolicyHoleRequiresVia,
                span,
            );
            return Some(self.reject_explicit_args(args));
        }
        if type_args.len() > typus.len() {
            // A caller's own type param handed to a size-only or policy-only callee
            // is a wrong-sort argument; any other extra type has no slot at all.
            if typus.is_empty()
                && let Some(first_non_type) = magnitudo.first().or_else(|| via.first())
                && type_args
                    .iter()
                    .any(|ty| matches!(self.types.get(*ty), Type::Param(_)))
            {
                self.reject_type_arg_sort(first_non_type, span);
                return Some(self.reject_explicit_args(args));
            }
            let issue = if typus.is_empty() {
                radix_diagnostics::DiagnosticId::CalleeTypeArgsUnsupported
            } else {
                radix_diagnostics::DiagnosticId::WrongNumberOfTypeArguments
            };
            self.wrong_arity(issue, span);
            return Some(self.reject_explicit_args(args));
        }
        // Trailing defaults make the defaulted params of each sort a suffix
        // of that sort's list, so the required prefix is its non-defaulted
        // count. Types are checked once the list names any; sizes and policies likewise.
        let typus_min = typus
            .iter()
            .take_while(|param| param.default.is_none())
            .count();
        let magnitudo_min = magnitudo
            .iter()
            .take_while(|param| param.default.is_none())
            .count();
        let via_min = via
            .iter()
            .take_while(|param| param.default.is_none())
            .count();
        if (!type_args.is_empty() && type_args.len() < typus_min)
            || (!size_args.is_empty() && size_args.len() < magnitudo_min)
            || (!policy_args.is_empty() && policy_args.len() < via_min)
        {
            self.wrong_arity(
                radix_diagnostics::DiagnosticId::WrongNumberOfTypeArguments,
                span,
            );
            return Some(self.reject_explicit_args(args));
        }
        if type_args
            .iter()
            .any(|ty| self.infer_union_var_of(*ty).is_some())
        {
            // A union-accumulation hole is not a monomorphic witness.
            // Accumulation does not solve the callee param, so reject with a
            // named issue rather than leaking an unsolved InferUnion into
            // later variable-type inference diagnostics.
            self.invalid_operand_types(
                radix_diagnostics::DiagnosticId::ExplicitUnionTypeArgUnsupported,
                span,
            );
            return Some(self.reject_explicit_args(args));
        }
        None
    }

    /// Complete one explicit-argument rejection: the call arguments are still
    /// typechecked so their own diagnostics surface, then the call yields the
    /// shared error type.
    fn reject_explicit_args(&mut self, args: &mut [HirCallArg]) -> TypeId {
        self.typecheck_call_arg_exprs(args);
        self.error_type
    }

    /// Structured wrong-sort rejection for one explicit generic argument.
    fn reject_type_arg_sort(
        &mut self,
        param: &radix_types::GenericParamDescriptor,
        span: radix_lexer::Span,
    ) {
        let param_name = self.interner.map_or_else(
            || "T".to_owned(),
            |interner| interner.resolve(param.name).to_owned(),
        );
        let expected = match param.sort {
            GenericParamSort::Type => "a type argument",
            GenericParamSort::Size => "a size argument",
            GenericParamSort::Policy => "a policy argument",
        };
        self.invalid_operand_types_with_args(
            radix_diagnostics::DiagnosticId::GenericTypeArgSort,
            span,
            &[("param", param_name), ("expected", expected.to_owned())],
        );
    }

    /// Check the supplied type-sorted prefix against finite declared domains.
    /// Returns whether any witness was rejected, retaining all diagnostics.
    fn reject_type_arg_domain_misses(
        &mut self,
        sig: &FuncSig,
        witnesses: &[TypeId],
        span: radix_lexer::Span,
    ) -> bool {
        let mut rejected = false;
        for (param, witness) in sig
            .type_params
            .iter()
            .filter(|param| param.sort == GenericParamSort::Type)
            .zip(witnesses.iter())
        {
            if self.type_arg_rejects_domain(param.name, &param.constraint, *witness, span) {
                rejected = true;
            }
        }
        rejected
    }

    /// Check resolved type witnesses after inference/defaults; unresolved root
    /// holes are skipped because their absence is handled by inference checks.
    /// Returns whether any finite-domain violation was diagnosed.
    fn reject_inferred_type_arg_domain_misses(
        &mut self,
        sig: &FuncSig,
        param_vars: &FxHashMap<Symbol, TypeId>,
        span: radix_lexer::Span,
    ) -> bool {
        let mut rejected = false;
        for param in &sig.type_params {
            let Some(witness) = param_vars.get(&param.name).copied() else {
                continue;
            };
            if self.is_infer(self.resolve_inferred_type(witness)) {
                continue;
            }
            if self.type_arg_rejects_domain(param.name, &param.constraint, witness, span) {
                rejected = true;
            }
        }
        rejected
    }

    fn param_name_for_diagnostic(&self, param: Symbol) -> String {
        self.interner.map_or_else(
            || "T".to_owned(),
            |interner| interner.resolve(param).to_owned(),
        )
    }

    /// Whether `ty` resolves to a concrete binary float width
    /// or an active rigid `float`-constrained generic parameter. Bare `float`/`fractus`,
    /// policy-wrapped floats (`trapping<f32>`, `saturating<f32>`), decimals (`d64`),
    /// integers, and unbounded generic parameters return `false`.
    pub(super) fn is_binary_float_type_witness(&self, ty: TypeId) -> bool {
        let resolved = self.resolve_inferred_type(ty);
        match self.types.get(resolved) {
            Type::SizedNumeric(Primitive::Float, width) => width.is_float(),
            Type::Param(symbol) => self.is_float_param_symbol(*symbol),
            _ => false,
        }
    }

    /// Whether `ty` resolves to an explicit fixed-width integer of `family`'s signedness
    /// (`i2`..`i64` for `Signed`, `u1`..`u64` for `Unsigned`) or an active rigid parameter of
    /// the same family. Bare `int`, `int<inf>`, policy and ranged integers, raw bits, floats and
    /// decimals return `false`; `Float` always returns `false` here.
    pub(super) fn is_fixed_integer_type_witness(
        &self,
        family: NumericParamKind,
        ty: TypeId,
    ) -> bool {
        let resolved = self.resolve_inferred_type(ty);
        match self.types.get(resolved) {
            Type::SizedNumeric(Primitive::Int, width) => match family {
                NumericParamKind::Signed => width.is_signed_int(),
                NumericParamKind::Unsigned => width.is_unsigned_int(),
                NumericParamKind::Float
                | NumericParamKind::Bits
                | NumericParamKind::Word
                | NumericParamKind::Page
                | NumericParamKind::Decimal => false,
            },
            Type::Param(symbol) => {
                matches!(
                    family,
                    NumericParamKind::Signed | NumericParamKind::Unsigned
                ) && self.numeric_param_family(*symbol) == Some(family)
            }
            _ => false,
        }
    }

    /// Whether `ty` resolves to a concrete fixed-point decimal width (`d64`, `decimal[S]`,
    /// `decimal[W, S]`) or an active rigid `decimal D` parameter. Bare `decimal` and non-decimal
    /// types return `false`.
    pub(super) fn is_decimal_type_witness(&self, ty: TypeId) -> bool {
        let resolved = self.resolve_inferred_type(ty);
        match self.types.get(resolved) {
            Type::SizedNumeric(Primitive::Int, width) => width.is_decimal(),
            Type::Param(symbol) => {
                self.numeric_param_family(*symbol) == Some(NumericParamKind::Decimal)
            }
            _ => false,
        }
    }

    /// Whether `ty` is an admitted witness for a parameter of numeric `family`.
    pub(super) fn is_numeric_family_witness(&self, family: NumericParamKind, ty: TypeId) -> bool {
        match family {
            NumericParamKind::Float => self.is_binary_float_type_witness(ty),
            NumericParamKind::Signed | NumericParamKind::Unsigned => {
                self.is_fixed_integer_type_witness(family, ty)
            }
            NumericParamKind::Bits => self.is_bits_type_witness(ty),
            NumericParamKind::Word => self.is_words_type_witness(ty),
            NumericParamKind::Page => self.is_pages_type_witness(ty),
            NumericParamKind::Decimal => self.is_decimal_type_witness(ty),
        }
    }

    /// Defaults retain the original named-width restriction for float parameters.
    fn is_numeric_family_default(&self, family: NumericParamKind, ty: TypeId) -> bool {
        if family == NumericParamKind::Float {
            match self.types.get(self.resolve_inferred_type(ty)) {
                Type::SizedNumeric(Primitive::Float, width) => matches!(
                    width,
                    NumericWidth::F16 | NumericWidth::BF16 | NumericWidth::F32 | NumericWidth::F64
                ),
                Type::Param(symbol) => self.is_float_param_symbol(*symbol),
                _ => false,
            }
        } else {
            self.is_numeric_family_witness(family, ty)
        }
    }

    /// Whether `ty` resolves to a 32-bit-multiple raw-bits width (`W >= 32 && W % 32 == 0`,
    /// including `b32`, `b64`, `w1`..`w32`, `words[N]`, `bits[32 * N]`) or an active rigid
    /// `word W` parameter.
    pub(super) fn is_words_type_witness(&self, ty: TypeId) -> bool {
        match self.types.get(self.resolve_inferred_type(ty)) {
            Type::Bits(width) => width.is_word_aligned(),
            Type::SymbolicBits { width } => {
                radix_types::numeric_width::is_index_multiple_of_32(*width, self.types)
            }
            Type::Param(symbol) => {
                self.numeric_param_family(*symbol) == Some(NumericParamKind::Word)
            }
            _ => false,
        }
    }

    /// Whether `ty` resolves to a page-aligned buffer width (`p1`..`p32` / `pages[N]`)
    /// or an active rigid `page P` parameter.
    pub(super) fn is_pages_type_witness(&self, ty: TypeId) -> bool {
        match self.types.get(self.resolve_inferred_type(ty)) {
            Type::Pages { .. } => true,
            Type::Param(symbol) => {
                self.numeric_param_family(*symbol) == Some(NumericParamKind::Page)
            }
            _ => false,
        }
    }

    /// Whether `ty` resolves to a raw-bits width (`b8`..`b512`, `bits[W]`, `w1`..`w32`,
    /// `words[N]`) or an active rigid `bits B` / `word W` parameter.
    pub(super) fn is_bits_type_witness(&self, ty: TypeId) -> bool {
        match self.types.get(self.resolve_inferred_type(ty)) {
            Type::Bits(_) | Type::SymbolicBits { .. } => true,
            Type::Param(symbol) => matches!(
                self.numeric_param_family(*symbol),
                Some(NumericParamKind::Bits | NumericParamKind::Word)
            ),
            _ => false,
        }
    }

    /// Validate that any declared default on a numeric-family generic parameter
    /// (`float F`, `signed I`, `unsigned U`, `bits B`) is itself an admitted witness of that family.
    pub(super) fn validate_numeric_type_param_defaults(
        &mut self,
        type_params: &[radix_hir::HirTypeParam],
    ) {
        for param in type_params {
            let Some(family) = param.constraint.numeric_family() else {
                continue;
            };
            let Some(SemanticGenericParamDefault::Type(default_ty)) = param.default else {
                continue;
            };
            if matches!(
                self.types.get(self.resolve_inferred_type(default_ty)),
                Type::Error
            ) || self.is_numeric_family_default(family, default_ty)
            {
                continue;
            }
            let rejected = self.format_type_for_diagnostic(default_ty);
            let param_name = self.param_name_for_diagnostic(param.name);
            let (_, issue) = numeric_param_issues(family);
            self.invalid_operand_types_with_args(
                issue,
                param.span,
                &[("rejected", rejected), ("param", param_name)],
            );
        }
    }

    /// Diagnose a resolved witness that violates its `OneOf` or numeric-family
    /// (`Float`, `Signed`, `Unsigned`) domain.
    /// Other constraints and unresolved ordinary/union/error holes are not
    /// rejected here. The boolean reports a diagnostic, not general bound satisfaction.
    fn type_arg_rejects_domain(
        &mut self,
        param: Symbol,
        constraint: &TypeParamConstraint,
        witness: TypeId,
        span: radix_lexer::Span,
    ) -> bool {
        let witness = self.resolve_inferred_type(witness);
        if self.is_infer(witness)
            || self.infer_union_var_of(witness).is_some()
            || matches!(self.types.get(witness), Type::Error)
        {
            return false;
        }
        match constraint {
            TypeParamConstraint::Float => {
                self.reject_numeric_family_type_arg(NumericParamKind::Float, param, witness, span)
            }
            TypeParamConstraint::Signed => {
                self.reject_numeric_family_type_arg(NumericParamKind::Signed, param, witness, span)
            }
            TypeParamConstraint::Unsigned => self.reject_numeric_family_type_arg(
                NumericParamKind::Unsigned,
                param,
                witness,
                span,
            ),
            TypeParamConstraint::Bits => {
                self.reject_numeric_family_type_arg(NumericParamKind::Bits, param, witness, span)
            }
            TypeParamConstraint::Word => {
                self.reject_numeric_family_type_arg(NumericParamKind::Word, param, witness, span)
            }
            TypeParamConstraint::Page => {
                self.reject_numeric_family_type_arg(NumericParamKind::Page, param, witness, span)
            }
            TypeParamConstraint::Decimal => {
                self.reject_numeric_family_type_arg(NumericParamKind::Decimal, param, witness, span)
            }
            TypeParamConstraint::OneOf(allowed) => {
                if allowed
                    .iter()
                    .any(|allowed_ty| self.types.equals(*allowed_ty, witness))
                {
                    return false;
                }

                let rejected = self.format_type_for_diagnostic(witness);
                let accepted = allowed
                    .iter()
                    .map(|allowed_ty| self.format_type_for_diagnostic(*allowed_ty))
                    .collect::<Vec<_>>()
                    .join(", ");
                let param_name = self.param_name_for_diagnostic(param);
                self.invalid_operand_types_with_args(
                    radix_diagnostics::DiagnosticId::GenericTypeArgDomain,
                    span,
                    &[
                        ("rejected", rejected),
                        ("param", param_name),
                        ("accepted", accepted),
                    ],
                );
                true
            }
            TypeParamConstraint::Any | TypeParamConstraint::Implements(_) => false,
        }
    }

    /// Diagnose a resolved witness outside its numeric parameter family; `true` when diagnosed.
    fn reject_numeric_family_type_arg(
        &mut self,
        family: NumericParamKind,
        param: Symbol,
        witness: TypeId,
        span: radix_lexer::Span,
    ) -> bool {
        if self.is_numeric_family_witness(family, witness) {
            return false;
        }
        let rejected = self.format_type_for_diagnostic(witness);
        let param_name = self.param_name_for_diagnostic(param);
        let (issue, _) = numeric_param_issues(family);
        self.invalid_operand_types_with_args(
            issue,
            span,
            &[("rejected", rejected), ("param", param_name)],
        );
        true
    }

    /// Render a type for diagnostic arguments, using this analysis's interner.
    /// Without an interner, returns the type node's debug representation;
    /// nominal names use `Def<number>` because no declaration-name lookup is
    /// supplied here. Does not resolve inference or emit a diagnostic.
    pub fn format_type_for_diagnostic(&self, ty: TypeId) -> String {
        let Some(interner) = self.interner else {
            return format!("{:?}", self.types.get(ty));
        };
        format_faber_type_for_locale(
            ty,
            self.types,
            interner,
            self.config.locale_pack,
            &|def_id| format!("Def{}", def_id.0),
        )
    }

    /// Freshen anonymous extent holes in signature parameter types per call.
    /// Repeated occurrences share a fresh hole within this traversal; distinct
    /// holes stay distinct. The return and alternate-exit types are copied
    /// unchanged: their opaque extents are not anonymous input parameters.
    /// Nested function types start their own parameter-hole map.
    fn instantiate_anonymous_extents(&mut self, sig: &FuncSig) -> FuncSig {
        let mut holes: FxHashMap<radix_types::IndexVar, IndexId> = FxHashMap::default();
        FuncSig {
            type_params: sig.type_params.clone(),
            params: sig
                .params
                .iter()
                .map(|param| ParamType {
                    ty: self.freshen_anonymous_type_holes(param.ty, &mut holes),
                    mode: param.mode,
                    optional: param.optional,
                    sponte: param.sponte,
                })
                .collect(),
            ret: sig.ret,
            err: sig.err,
            is_async: sig.is_async,
            is_generator: sig.is_generator,
            is_capturing: sig.is_capturing,
            is_pure: sig.is_pure,
            is_readonly: sig.is_readonly,
            is_static: sig.is_static,
        }
    }

    /// Rewrite `IndexExpr::Infer` leaves reached in a signature parameter type.
    /// Composite types rebuild as in `substitute_type_params`; generic symbols
    /// and unhandled leaves retain their original identity. Nominal definitions
    /// are not expanded. `holes` preserves sharing outside nested function types.
    /// Nested function signatures use their own hole map.
    /// Interval reconstruction uses the default step rather than retaining the
    /// declared step index.
    fn freshen_anonymous_type_holes(
        &mut self,
        ty: TypeId,
        holes: &mut FxHashMap<radix_types::IndexVar, IndexId>,
    ) -> TypeId {
        let resolved = self.resolve_inferred_type(ty);
        match self.types.get(resolved).clone() {
            Type::Array(inner) => {
                let inner = self.freshen_anonymous_type_holes(inner, holes);
                self.types.array(inner)
            }
            Type::Map(key, value) => {
                let key = self.freshen_anonymous_type_holes(key, holes);
                let value = self.freshen_anonymous_type_holes(value, holes);
                self.types.map(key, value)
            }
            Type::Set(inner) => {
                let inner = self.freshen_anonymous_type_holes(inner, holes);
                self.types.set(inner)
            }
            Type::Option(inner) => {
                let inner = self.freshen_anonymous_type_holes(inner, holes);
                self.types.option(inner)
            }
            Type::Promise(inner) => {
                let inner = self.freshen_anonymous_type_holes(inner, holes);
                self.types.promissum(inner)
            }
            Type::PromiseFailable(success, alternate) => {
                let success = self.freshen_anonymous_type_holes(success, holes);
                let alternate = self.freshen_anonymous_type_holes(alternate, holes);
                self.types.promissum_failable(success, alternate)
            }
            Type::Cursor(inner) => {
                let inner = self.freshen_anonymous_type_holes(inner, holes);
                self.types.cursor(inner)
            }
            Type::AsyncCursor(item, alternate) => {
                let item = self.freshen_anonymous_type_holes(item, holes);
                let alternate = self.freshen_anonymous_type_holes(alternate, holes);
                self.types.async_cursor(item, alternate)
            }
            Type::Range(inner, _) => {
                let inner = self.freshen_anonymous_type_holes(inner, holes);
                self.types.intervallum(inner)
            }
            Type::Ref(mode, inner) => {
                let inner = self.freshen_anonymous_type_holes(inner, holes);
                self.types.reference(mode, inner)
            }
            Type::Tensor(elem, shape) => {
                let element = self.freshen_anonymous_type_holes(elem, holes);
                let shape = self.freshen_anonymous_index_holes(shape, holes);
                self.types.tensor_with_shape(element, shape)
            }
            Type::Vector(elem, width) => {
                let element = self.freshen_anonymous_type_holes(elem, holes);
                let width = self.freshen_anonymous_index_holes(width, holes);
                self.types.vector_with_width(element, width)
            }
            Type::Matrix(elem, shape) => {
                let element = self.freshen_anonymous_type_holes(elem, holes);
                let shape = self.freshen_anonymous_index_holes(shape, holes);
                self.types.matrix_with_shape(element, shape)
            }
            Type::Sparse(elem, shape) => {
                let element = self.freshen_anonymous_type_holes(elem, holes);
                let shape = self.freshen_anonymous_index_holes(shape, holes);
                self.types.sparsa_with_shape(element, shape)
            }
            Type::BoundedAscii { capacity } => {
                let capacity = self.freshen_anonymous_index_holes(capacity, holes);
                self.types.bounded_ascii(capacity)
            }
            Type::BoundedString { capacity } => {
                let capacity = self.freshen_anonymous_index_holes(capacity, holes);
                self.types.bounded_textus(capacity)
            }
            Type::BoundedBytes { capacity } => {
                let capacity = self.freshen_anonymous_index_holes(capacity, holes);
                self.types.bounded_octeti(capacity)
            }
            Type::Pages { count } => {
                let count = self.freshen_anonymous_index_holes(count, holes);
                self.types.pages(count)
            }
            Type::SymbolicFloat { sign, exp, mant } => {
                let sign = self.freshen_anonymous_index_holes(sign, holes);
                let exp = self.freshen_anonymous_index_holes(exp, holes);
                let mant = self.freshen_anonymous_index_holes(mant, holes);
                self.types.symbolic_float(sign, exp, mant)
            }
            Type::SymbolicSigned { width } => {
                let width = self.freshen_anonymous_index_holes(width, holes);
                self.types.symbolic_signed(width)
            }
            Type::SymbolicUnsigned { width } => {
                let width = self.freshen_anonymous_index_holes(width, holes);
                self.types.symbolic_unsigned(width)
            }
            Type::SymbolicBits { width } => {
                let width = self.freshen_anonymous_index_holes(width, holes);
                self.types.symbolic_bits(width)
            }
            Type::SymbolicDecimal { width, scale } => {
                let width = self.freshen_anonymous_index_holes(width, holes);
                let scale = self.freshen_anonymous_index_holes(scale, holes);
                self.types.symbolic_decimal(width, scale)
            }
            Type::BoundedArray { element, capacity } => {
                let element = self.freshen_anonymous_type_holes(element, holes);
                let capacity = self.freshen_anonymous_index_holes(capacity, holes);
                self.types.bounded_array(element, capacity)
            }
            Type::RangedArray { element, min, max } => {
                let element = self.freshen_anonymous_type_holes(element, holes);
                self.types.ranged_array(element, min, max)
            }
            Type::Queue(inner) => {
                let inner = self.freshen_anonymous_type_holes(inner, holes);
                self.types.queue(inner)
            }
            Type::Heap {
                element,
                capacity,
                direction,
            } => {
                let element = self.freshen_anonymous_type_holes(element, holes);
                let capacity =
                    capacity.map(|capacity| self.freshen_anonymous_index_holes(capacity, holes));
                self.types.heap(element, capacity, direction)
            }
            Type::BoundedQueue { element, capacity } => {
                let element = self.freshen_anonymous_type_holes(element, holes);
                let capacity = self.freshen_anonymous_index_holes(capacity, holes);
                self.types.bounded_queue(element, capacity)
            }
            Type::Stack(inner) => {
                let inner = self.freshen_anonymous_type_holes(inner, holes);
                self.types.stack(inner)
            }
            Type::BoundedStack { element, capacity } => {
                let element = self.freshen_anonymous_type_holes(element, holes);
                let capacity = self.freshen_anonymous_index_holes(capacity, holes);
                self.types.bounded_stack(element, capacity)
            }
            Type::Atomic(inner) => {
                let inner = self.freshen_anonymous_type_holes(inner, holes);
                self.types.atomic(inner)
            }
            Type::Complex(inner) => {
                let inner = self.freshen_anonymous_type_holes(inner, holes);
                self.types.complex(inner)
            }
            Type::Ledger(key, value) => {
                let key = self.freshen_anonymous_type_holes(key, holes);
                let value = self.freshen_anonymous_type_holes(value, holes);
                self.types.ledger(key, value)
            }
            Type::Record(fields) => {
                let fields: Vec<_> = fields
                    .iter()
                    .map(|(name, field)| (*name, self.freshen_anonymous_type_holes(*field, holes)))
                    .collect();
                self.types.record(fields)
            }
            Type::Func(sig) => {
                let instantiated = self.instantiate_anonymous_extents(&sig);
                self.types.function(instantiated)
            }
            Type::Applied(base, args) => {
                let base = self.freshen_anonymous_type_holes(base, holes);
                let args = args
                    .iter()
                    .map(|arg| match arg {
                        radix_types::AppliedArg::Type(id) => radix_types::AppliedArg::Type(
                            self.freshen_anonymous_type_holes(*id, holes),
                        ),
                        radix_types::AppliedArg::Size(id) => radix_types::AppliedArg::Size(
                            self.freshen_anonymous_index_holes(*id, holes),
                        ),
                        radix_types::AppliedArg::Policy(policy) => {
                            radix_types::AppliedArg::Policy(*policy)
                        }
                    })
                    .collect();
                self.types.intern(Type::Applied(base, args))
            }
            Type::Union(types) => {
                let types = types
                    .iter()
                    .map(|member| self.freshen_anonymous_type_holes(*member, holes))
                    .collect();
                self.types.intern(Type::Union(types))
            }
            Type::Intersection(types) => {
                let types = types
                    .iter()
                    .map(|member| self.freshen_anonymous_type_holes(*member, holes))
                    .collect();
                self.types.intern(Type::Intersection(types))
            }
            Type::Tuple(elements) => {
                let elements = elements
                    .iter()
                    .map(|element| self.freshen_anonymous_type_holes(*element, holes))
                    .collect();
                self.types.intern(Type::Tuple(elements))
            }
            Type::Alias(def, inner) => {
                let inner = self.freshen_anonymous_type_holes(inner, holes);
                self.types.intern(Type::Alias(def, inner))
            }
            _ => ty,
        }
    }

    /// Freshen inference leaves without chasing the declaration's substitutions.
    /// `holes` is local to one signature instantiation. Failed arithmetic folding
    /// retains a rebuilt term so later signature validation can diagnose it.
    fn freshen_anonymous_index_holes(
        &mut self,
        id: IndexId,
        holes: &mut FxHashMap<radix_types::IndexVar, IndexId>,
    ) -> IndexId {
        match self.types.get_index(id).clone() {
            IndexExpr::Infer(var) => {
                if let Some(fresh) = holes.get(&var) {
                    *fresh
                } else {
                    let fresh = self.fresh_index_hole();
                    holes.insert(var, fresh);
                    fresh
                }
            }
            IndexExpr::Tuple(dims) => {
                let dims = dims
                    .iter()
                    .map(|dim| self.freshen_anonymous_index_holes(*dim, holes))
                    .collect();
                self.types.intern_index(IndexExpr::Tuple(dims))
            }
            IndexExpr::Affine { base, offset } => {
                let base = self.freshen_anonymous_index_holes(base, holes);
                add_index_constant(self.types, base, offset)
                    .unwrap_or_else(|_| self.types.intern_index(IndexExpr::Affine { base, offset }))
            }
            IndexExpr::Divide { numerator, divisor } => {
                let numerator = self.freshen_anonymous_index_holes(numerator, holes);
                divide_index_exact(self.types, numerator, divisor).unwrap_or_else(|_| {
                    self.types
                        .intern_index(IndexExpr::Divide { numerator, divisor })
                })
            }
            IndexExpr::Add { lhs, rhs } => {
                let lhs = self.freshen_anonymous_index_holes(lhs, holes);
                let rhs = self.freshen_anonymous_index_holes(rhs, holes);
                radix_types::add_index_terms(self.types, lhs, rhs)
                    .unwrap_or_else(|_| self.types.intern_index(IndexExpr::Add { lhs, rhs }))
            }
            IndexExpr::Subtract { lhs, rhs } => {
                let lhs = self.freshen_anonymous_index_holes(lhs, holes);
                let rhs = self.freshen_anonymous_index_holes(rhs, holes);
                radix_types::subtract_index_terms(self.types, lhs, rhs)
                    .unwrap_or_else(|_| self.types.intern_index(IndexExpr::Subtract { lhs, rhs }))
            }
            IndexExpr::Scale { base, factor } => {
                let base = self.freshen_anonymous_index_holes(base, holes);
                radix_types::scale_index(self.types, base, factor)
                    .unwrap_or_else(|_| self.types.intern_index(IndexExpr::Scale { base, factor }))
            }
            _ => id,
        }
    }

    /// Substitute parameter, result, and alternate-exit types using shared maps.
    ///
    /// `vars` supplies type witnesses and gains one fresh infer for each absent
    /// type symbol encountered. `shape_vars == None` disables named index
    /// replacement of ordinary size symbols; projections use the type bindings even
    /// without a size map. A supplied size map is shared across the whole signature. Generic descriptors, access modes, optional/default
    /// posture, and async/generator flags are copied without validation. Nested
    /// function signatures reuse these maps: this routine does not introduce a
    /// new binder or shield nested generic descriptor names from substitution.
    ///
    /// Inputs and map entries must use this checker's arenas. Returns a new
    /// signature and may allocate types/indices or fresh type holes; no errors
    /// are emitted. Invalid arithmetic is retained for a separate check.
    pub fn substitute_func_sig(
        &mut self,
        sig: &FuncSig,
        vars: &mut FxHashMap<Symbol, TypeId>,
        shape_vars: Option<&mut FxHashMap<Symbol, IndexId>>,
    ) -> FuncSig {
        self.substitute_func_sig_with_policies(sig, vars, shape_vars, None)
    }

    /// Instantiate a function signature with type, size, and optional policy witnesses.
    pub fn substitute_func_sig_with_policies(
        &mut self,
        sig: &FuncSig,
        vars: &mut FxHashMap<Symbol, TypeId>,
        mut shape_vars: Option<&mut FxHashMap<Symbol, IndexId>>,
        policy_vars: Option<&FxHashMap<Symbol, radix_types::GenericPolicyArg>>,
    ) -> FuncSig {
        FuncSig {
            type_params: sig.type_params.clone(),
            params: sig
                .params
                .iter()
                .map(|param| ParamType {
                    ty: self.substitute_type_params_with_policies(
                        param.ty,
                        vars,
                        shape_vars.as_deref_mut(),
                        policy_vars,
                    ),
                    mode: param.mode,
                    optional: param.optional,
                    sponte: param.sponte,
                })
                .collect(),
            ret: self.substitute_type_params_with_policies(
                sig.ret,
                vars,
                shape_vars.as_deref_mut(),
                policy_vars,
            ),
            err: sig.err.map(|err| {
                self.substitute_type_params_with_policies(err, vars, shape_vars, policy_vars)
            }),
            is_async: sig.is_async,
            is_generator: sig.is_generator,
            is_capturing: sig.is_capturing,
            is_pure: sig.is_pure,
            is_readonly: sig.is_readonly,
            is_static: sig.is_static,
        }
    }

    /// Rebuild a type with the supplied type and optional size witnesses.
    ///
    /// Resolves the root type for matching, recursively traverses structural
    /// children (including applied arguments and nested function signatures),
    /// and leaves nominal definitions unexpanded. Missing `Type::Param` entries
    /// in `vars` gain a shared fresh infer. Seed identity mappings for enclosing
    /// rigid parameters before calling. Missing size-map entries stay rigid;
    /// `shape_vars == None` disables ordinary size substitution, not projection lookup.
    ///
    /// All IDs and symbols must belong to this analysis. May allocate arena
    /// entries and type holes, but does not check constraints or diagnose bad
    /// index arithmetic. Unhandled leaves return the original `ty`, not
    /// necessarily its resolved representative. Root resolution can peel aliases
    /// and compress type substitutions even though this is not a solving pass.
    /// Only the matched constructors are rebuilt: interval reconstruction uses
    /// the default step rather than retaining its declared step index.
    pub fn substitute_type_params(
        &mut self,
        ty: TypeId,
        vars: &mut FxHashMap<Symbol, TypeId>,
        shape_vars: Option<&mut FxHashMap<Symbol, IndexId>>,
    ) -> TypeId {
        self.substitute_type_params_with_policies(ty, vars, shape_vars, None)
    }

    /// Rebuild a type with the supplied type, size, and optional policy witnesses.
    pub fn substitute_type_params_with_policies(
        &mut self,
        ty: TypeId,
        vars: &mut FxHashMap<Symbol, TypeId>,
        mut shape_vars: Option<&mut FxHashMap<Symbol, IndexId>>,
        policy_vars: Option<&FxHashMap<Symbol, radix_types::GenericPolicyArg>>,
    ) -> TypeId {
        let resolved = self.resolve_inferred_type(ty);
        match self.types.get(resolved).clone() {
            Type::Field {
                domain,
                element,
                layout,
            } => {
                let domain = self.substitute_field_domain(
                    domain,
                    vars,
                    shape_vars.as_deref_mut(),
                    policy_vars,
                );
                let element = self.substitute_type_params_with_policies(
                    element,
                    vars,
                    shape_vars,
                    policy_vars,
                );
                self.types.intern(Type::Field {
                    domain,
                    element,
                    layout,
                })
            }
            Type::Param(sym) => *vars.entry(sym).or_insert_with(|| self.fresh_infer()),
            Type::Array(inner) => {
                let inner =
                    self.substitute_type_params_with_policies(inner, vars, shape_vars, policy_vars);
                self.types.array(inner)
            }
            Type::Map(key, value) => {
                let key = self.substitute_type_params_with_policies(
                    key,
                    vars,
                    shape_vars.as_deref_mut(),
                    policy_vars,
                );
                let value = self.substitute_type_params_with_policies(
                    value,
                    vars,
                    shape_vars.as_deref_mut(),
                    policy_vars,
                );
                self.types.map(key, value)
            }
            Type::Set(inner) => {
                let inner =
                    self.substitute_type_params_with_policies(inner, vars, shape_vars, policy_vars);
                self.types.set(inner)
            }
            Type::Option(inner) => {
                let inner =
                    self.substitute_type_params_with_policies(inner, vars, shape_vars, policy_vars);
                if self
                    .types
                    .equals(inner, self.types.primitive(Primitive::Never))
                {
                    self.types.primitive(Primitive::None)
                } else {
                    self.types.option(inner)
                }
            }
            Type::Promise(inner) => {
                let inner =
                    self.substitute_type_params_with_policies(inner, vars, shape_vars, policy_vars);
                self.types.promissum(inner)
            }
            Type::PromiseFailable(success, alternate) => {
                let success = self.substitute_type_params_with_policies(
                    success,
                    vars,
                    shape_vars.as_deref_mut(),
                    policy_vars,
                );
                let alternate = self.substitute_type_params_with_policies(
                    alternate,
                    vars,
                    shape_vars.as_deref_mut(),
                    policy_vars,
                );
                self.types.promissum_failable(success, alternate)
            }
            Type::Cursor(inner) => {
                let inner =
                    self.substitute_type_params_with_policies(inner, vars, shape_vars, policy_vars);
                self.types.cursor(inner)
            }
            Type::AsyncCursor(item, alternate) => {
                let item = self.substitute_type_params_with_policies(
                    item,
                    vars,
                    shape_vars.as_deref_mut(),
                    policy_vars,
                );
                let alternate = self.substitute_type_params_with_policies(
                    alternate,
                    vars,
                    shape_vars.as_deref_mut(),
                    policy_vars,
                );
                self.types.async_cursor(item, alternate)
            }
            Type::Range(inner, _) => {
                let inner =
                    self.substitute_type_params_with_policies(inner, vars, shape_vars, policy_vars);
                self.types.intervallum(inner)
            }
            Type::Ref(mode, inner) => {
                let inner = self.substitute_type_params_with_policies(
                    inner,
                    vars,
                    shape_vars.as_deref_mut(),
                    policy_vars,
                );
                self.types.reference(mode, inner)
            }
            Type::Tensor(elem, shape) => {
                let element = self.substitute_type_params_with_policies(
                    elem,
                    vars,
                    shape_vars.as_deref_mut(),
                    policy_vars,
                );
                let shape = self.substitute_index_params(shape, vars, shape_vars.as_deref());
                self.types.tensor_with_shape(element, shape)
            }
            Type::Vector(elem, width) => {
                let element = self.substitute_type_params_with_policies(
                    elem,
                    vars,
                    shape_vars.as_deref_mut(),
                    policy_vars,
                );
                let width = self.substitute_index_params(width, vars, shape_vars.as_deref());
                self.types.vector_with_width(element, width)
            }
            Type::Matrix(elem, shape) => {
                let element = self.substitute_type_params_with_policies(
                    elem,
                    vars,
                    shape_vars.as_deref_mut(),
                    policy_vars,
                );
                let shape = self.substitute_index_params(shape, vars, shape_vars.as_deref());
                self.types.matrix_with_shape(element, shape)
            }
            Type::Sparse(elem, shape) => {
                let element = self.substitute_type_params_with_policies(
                    elem,
                    vars,
                    shape_vars.as_deref_mut(),
                    policy_vars,
                );
                let shape = self.substitute_index_params(shape, vars, shape_vars.as_deref());
                self.types.sparsa_with_shape(element, shape)
            }
            Type::BoundedAscii { capacity } => {
                let capacity = self.substitute_index_params(capacity, vars, shape_vars.as_deref());
                self.types.bounded_ascii(capacity)
            }
            Type::BoundedString { capacity } => {
                let capacity = self.substitute_index_params(capacity, vars, shape_vars.as_deref());
                self.types.bounded_textus(capacity)
            }
            Type::BoundedBytes { capacity } => {
                let capacity = self.substitute_index_params(capacity, vars, shape_vars.as_deref());
                self.types.bounded_octeti(capacity)
            }
            Type::Pages { count } => {
                let count = self.substitute_index_params(count, vars, shape_vars.as_deref());
                self.types.pages(count)
            }
            Type::SymbolicFloat { sign, exp, mant } => {
                let sign = self.substitute_index_params(sign, vars, shape_vars.as_deref());
                let exp = self.substitute_index_params(exp, vars, shape_vars.as_deref());
                let mant = self.substitute_index_params(mant, vars, shape_vars.as_deref());
                self.types.symbolic_float(sign, exp, mant)
            }
            Type::SymbolicSigned { width } => {
                let width = self.substitute_index_params(width, vars, shape_vars.as_deref());
                self.types.symbolic_signed(width)
            }
            Type::SymbolicUnsigned { width } => {
                let width = self.substitute_index_params(width, vars, shape_vars.as_deref());
                self.types.symbolic_unsigned(width)
            }
            Type::SymbolicBits { width } => {
                let width = self.substitute_index_params(width, vars, shape_vars.as_deref());
                self.types.symbolic_bits(width)
            }
            Type::SymbolicDecimal { width, scale } => {
                let width = self.substitute_index_params(width, vars, shape_vars.as_deref());
                let scale = self.substitute_index_params(scale, vars, shape_vars.as_deref());
                self.types.symbolic_decimal(width, scale)
            }
            Type::BoundedArray { element, capacity } => {
                let element = self.substitute_type_params_with_policies(
                    element,
                    vars,
                    shape_vars.as_deref_mut(),
                    policy_vars,
                );
                let capacity = self.substitute_index_params(capacity, vars, shape_vars.as_deref());
                self.types.bounded_array(element, capacity)
            }
            Type::RangedArray { element, min, max } => {
                let element = self.substitute_type_params_with_policies(
                    element,
                    vars,
                    shape_vars.as_deref_mut(),
                    policy_vars,
                );
                self.types.ranged_array(element, min, max)
            }
            Type::Queue(inner) => {
                let inner =
                    self.substitute_type_params_with_policies(inner, vars, shape_vars, policy_vars);
                self.types.queue(inner)
            }
            Type::Heap {
                element,
                capacity,
                direction,
            } => {
                let element = self.substitute_type_params_with_policies(
                    element,
                    vars,
                    shape_vars.as_deref_mut(),
                    policy_vars,
                );
                let capacity = capacity.map(|capacity| {
                    self.substitute_index_params(capacity, vars, shape_vars.as_deref())
                });
                self.types.heap(element, capacity, direction)
            }
            Type::BoundedQueue { element, capacity } => {
                let element = self.substitute_type_params_with_policies(
                    element,
                    vars,
                    shape_vars.as_deref_mut(),
                    policy_vars,
                );
                let capacity = self.substitute_index_params(capacity, vars, shape_vars.as_deref());
                self.types.bounded_queue(element, capacity)
            }
            Type::Stack(inner) => {
                let inner =
                    self.substitute_type_params_with_policies(inner, vars, shape_vars, policy_vars);
                self.types.stack(inner)
            }
            Type::BoundedStack { element, capacity } => {
                let element = self.substitute_type_params_with_policies(
                    element,
                    vars,
                    shape_vars.as_deref_mut(),
                    policy_vars,
                );
                let capacity = self.substitute_index_params(capacity, vars, shape_vars.as_deref());
                self.types.bounded_stack(element, capacity)
            }
            Type::Atomic(inner) => {
                let inner =
                    self.substitute_type_params_with_policies(inner, vars, shape_vars, policy_vars);
                self.types.atomic(inner)
            }
            Type::Complex(inner) => {
                let inner =
                    self.substitute_type_params_with_policies(inner, vars, shape_vars, policy_vars);
                self.types.complex(inner)
            }
            Type::Ledger(key, value) => {
                let key = self.substitute_type_params_with_policies(
                    key,
                    vars,
                    shape_vars.as_deref_mut(),
                    policy_vars,
                );
                let value = self.substitute_type_params_with_policies(
                    value,
                    vars,
                    shape_vars.as_deref_mut(),
                    policy_vars,
                );
                self.types.ledger(key, value)
            }
            Type::Record(fields) => {
                let fields: Vec<_> = fields
                    .iter()
                    .map(|(name, field)| {
                        (
                            *name,
                            self.substitute_type_params_with_policies(
                                *field,
                                vars,
                                shape_vars.as_deref_mut(),
                                policy_vars,
                            ),
                        )
                    })
                    .collect();
                self.types.record(fields)
            }
            Type::Func(sig) => {
                let substituted = self.substitute_func_sig_with_policies(
                    &sig,
                    vars,
                    shape_vars.as_deref_mut(),
                    policy_vars,
                );
                self.types.function(substituted)
            }
            Type::Applied(base, args) => {
                let base = self.substitute_type_params_with_policies(
                    base,
                    vars,
                    shape_vars.as_deref_mut(),
                    policy_vars,
                );
                let policy_bindings: Vec<(Symbol, radix_types::GenericPolicyArg)> = policy_vars
                    .map(|map| map.iter().map(|(&k, &v)| (k, v)).collect())
                    .unwrap_or_default();
                let args = args
                    .iter()
                    .map(|arg| match arg {
                        radix_types::AppliedArg::Type(id) => radix_types::AppliedArg::Type(
                            self.substitute_type_params_with_policies(
                                *id,
                                vars,
                                shape_vars.as_deref_mut(),
                                policy_vars,
                            ),
                        ),
                        radix_types::AppliedArg::Size(id) => radix_types::AppliedArg::Size(
                            self.substitute_index_params(*id, vars, shape_vars.as_deref()),
                        ),
                        radix_types::AppliedArg::Policy(policy) => radix_types::AppliedArg::Policy(
                            self.resolve_policy(policy.substitute_bindings(&policy_bindings)),
                        ),
                    })
                    .collect();
                self.types.intern(Type::Applied(base, args))
            }
            Type::Union(types) => {
                let types = types
                    .iter()
                    .map(|member| {
                        self.substitute_type_params_with_policies(
                            *member,
                            vars,
                            shape_vars.as_deref_mut(),
                            policy_vars,
                        )
                    })
                    .collect();
                self.types.union_absorb_never(types)
            }
            Type::Intersection(types) => {
                let types = types
                    .iter()
                    .map(|member| {
                        self.substitute_type_params_with_policies(
                            *member,
                            vars,
                            shape_vars.as_deref_mut(),
                            policy_vars,
                        )
                    })
                    .collect();
                self.types.intern(Type::Intersection(types))
            }
            Type::Tuple(elements) => {
                let elements = elements
                    .iter()
                    .map(|element| {
                        self.substitute_type_params_with_policies(
                            *element,
                            vars,
                            shape_vars.as_deref_mut(),
                            policy_vars,
                        )
                    })
                    .collect();
                self.types.intern(Type::Tuple(elements))
            }
            Type::Alias(def, inner) => {
                let inner =
                    self.substitute_type_params_with_policies(inner, vars, shape_vars, policy_vars);
                self.types.intern(Type::Alias(def, inner))
            }
            _ => ty,
        }
    }

    fn substitute_space_witness_refs_in_sig(
        &mut self,
        space_defs: &FxHashMap<radix_hir::DefId, Symbol>,
        param_vars: &FxHashMap<Symbol, TypeId>,
        sig: &mut FuncSig,
    ) {
        let mut subst = FxHashMap::default();
        for (&def_id, &sym) in space_defs {
            if let Some(&bound) = param_vars.get(&sym) {
                let resolved = self.resolve_inferred_type(bound);
                if let Type::Space(target) = self.types.get(resolved) {
                    subst.insert(def_id, radix_types::SpaceRef::Named(*target));
                }
            }
        }
        if subst.is_empty() {
            return;
        }
        for param in &mut sig.params {
            param.ty =
                self.types
                    .substitute_space_family_type(param.ty, &subst, &FxHashMap::default());
        }
        sig.ret = self
            .types
            .substitute_space_family_type(sig.ret, &subst, &FxHashMap::default());
        sig.err = sig.err.map(|err| {
            self.types
                .substitute_space_family_type(err, &subst, &FxHashMap::default())
        });
    }

    fn substitute_field_domain(
        &mut self,
        domain: radix_types::SpaceRef,
        vars: &mut FxHashMap<Symbol, TypeId>,
        mut shape_vars: Option<&mut FxHashMap<Symbol, IndexId>>,
        policy_vars: Option<&FxHashMap<Symbol, radix_types::GenericPolicyArg>>,
    ) -> radix_types::SpaceRef {
        use radix_types::{AppliedArg, SpaceRef};
        match domain {
            apply @ (SpaceRef::Apply { .. } | SpaceRef::Binder { .. }) => apply,
            SpaceRef::Named(id) => SpaceRef::Named(id),
            SpaceRef::Specialize { base, args } => {
                let base = Box::new(self.substitute_field_domain(
                    *base,
                    vars,
                    shape_vars.as_deref_mut(),
                    policy_vars,
                ));
                let bindings: Vec<_> = policy_vars
                    .map(|map| map.iter().map(|(&k, &v)| (k, v)).collect())
                    .unwrap_or_default();
                let args =
                    args.into_iter()
                        .map(|arg| match arg {
                            AppliedArg::Type(ty) => {
                                AppliedArg::Type(self.substitute_type_params_with_policies(
                                    ty,
                                    vars,
                                    shape_vars.as_deref_mut(),
                                    policy_vars,
                                ))
                            }
                            AppliedArg::Size(index) => AppliedArg::Size(
                                self.substitute_index_params(index, vars, shape_vars.as_deref()),
                            ),
                            AppliedArg::Policy(policy) => AppliedArg::Policy(
                                self.resolve_policy(policy.substitute_bindings(&bindings)),
                            ),
                        })
                        .collect();
                SpaceRef::Specialize { base, args }
            }
            SpaceRef::Refine { base, span } => SpaceRef::Refine {
                base: Box::new(self.substitute_field_domain(*base, vars, shape_vars, policy_vars)),
                span,
            },
            SpaceRef::Mapping { domain, codomain } => SpaceRef::Mapping {
                domain: Box::new(self.substitute_field_domain(
                    *domain,
                    vars,
                    shape_vars.as_deref_mut(),
                    policy_vars,
                )),
                codomain: Box::new(self.substitute_field_domain(
                    *codomain,
                    vars,
                    shape_vars,
                    policy_vars,
                )),
            },
            SpaceRef::Relation { left, right } => SpaceRef::Relation {
                left: Box::new(self.substitute_field_domain(
                    *left,
                    vars,
                    shape_vars.as_deref_mut(),
                    policy_vars,
                )),
                right: Box::new(self.substitute_field_domain(
                    *right,
                    vars,
                    shape_vars,
                    policy_vars,
                )),
            },
            SpaceRef::Binary { left, op, right } => SpaceRef::Binary {
                left: Box::new(self.substitute_field_domain(
                    *left,
                    vars,
                    shape_vars.as_deref_mut(),
                    policy_vars,
                )),
                op,
                right: Box::new(self.substitute_field_domain(
                    *right,
                    vars,
                    shape_vars,
                    policy_vars,
                )),
            },
        }
    }

    /// Substitute `IndexExpr::Param` shape nodes using `shape_vars`.
    ///
    /// Projections resolve only through explicitly supplied type bindings; unresolved
    /// projections remain rigid. Arithmetic failures retain a rebuilt term.
    fn substitute_index_params(
        &mut self,
        id: IndexId,
        vars: &FxHashMap<Symbol, TypeId>,
        shape_vars: Option<&FxHashMap<Symbol, IndexId>>,
    ) -> IndexId {
        match self.types.get_index(id).clone() {
            IndexExpr::Param(sym) => {
                if let Some(interner) = self.interner
                    && let Some((base, member)) =
                        radix_types::parse_assoc_size(interner.resolve(sym))
                {
                    return interner
                        .lookup(base)
                        .and_then(|base| vars.get(&base))
                        .and_then(|ty| interner.lookup(member).map(|member| (*ty, member)))
                        .and_then(|(ty, member)| {
                            let ty = self.resolve_inferred_type(ty);
                            self.resolver.resolve_assoc_size(ty, member, self.types)
                        })
                        .unwrap_or(id);
                }
                shape_vars
                    .and_then(|map| map.get(&sym))
                    .copied()
                    .unwrap_or(id)
            }
            IndexExpr::Tuple(dims) => {
                let dims = dims
                    .iter()
                    .map(|dim| self.substitute_index_params(*dim, vars, shape_vars))
                    .collect();
                self.types.intern_index(IndexExpr::Tuple(dims))
            }
            IndexExpr::Affine { base, offset } => {
                let base = self.substitute_index_params(base, vars, shape_vars);
                add_index_constant(self.types, base, offset)
                    .unwrap_or_else(|_| self.types.intern_index(IndexExpr::Affine { base, offset }))
            }
            IndexExpr::Divide { numerator, divisor } => {
                let numerator = self.substitute_index_params(numerator, vars, shape_vars);
                divide_index_exact(self.types, numerator, divisor).unwrap_or_else(|_| {
                    self.types
                        .intern_index(IndexExpr::Divide { numerator, divisor })
                })
            }
            IndexExpr::Scale { base, factor } => {
                let base = self.substitute_index_params(base, vars, shape_vars);
                radix_types::scale_index(self.types, base, factor)
                    .unwrap_or_else(|_| self.types.intern_index(IndexExpr::Scale { base, factor }))
            }
            IndexExpr::Add { lhs, rhs } => {
                let lhs = self.substitute_index_params(lhs, vars, shape_vars);
                let rhs = self.substitute_index_params(rhs, vars, shape_vars);
                radix_types::add_index_terms(self.types, lhs, rhs)
                    .unwrap_or_else(|_| self.types.intern_index(IndexExpr::Add { lhs, rhs }))
            }
            IndexExpr::Subtract { lhs, rhs } => {
                let lhs = self.substitute_index_params(lhs, vars, shape_vars);
                let rhs = self.substitute_index_params(rhs, vars, shape_vars);
                radix_types::subtract_index_terms(self.types, lhs, rhs)
                    .unwrap_or_else(|_| self.types.intern_index(IndexExpr::Subtract { lhs, rhs }))
            }
            IndexExpr::Literal(_)
            | IndexExpr::LengthRange { .. }
            | IndexExpr::Runtime(_)
            | IndexExpr::Infer(_)
            | IndexExpr::Unspecified => id,
        }
    }

    /// Find the first invalid affine/exact-division term in handled type forms.
    ///
    /// Inspects structural children and shape/capacity/applied-size terms listed
    /// in the traversal below, without resolving type or index substitutions.
    /// Callers pass already substituted types. `None` means no error was found
    /// there, not that unhandled forms or unresolved arithmetic are validated.
    pub fn first_index_arithmetic_error_in_type(
        &self,
        ty: TypeId,
    ) -> Option<radix_types::IndexArithmeticError> {
        first_index_arithmetic_error_in_type(
            ty,
            self.types,
            &mut FxHashSet::default(),
            &mut FxHashSet::default(),
        )
    }

    /// Whether an explicit call argument is a `size` argument. The marker
    /// travels in the spelling of the lowered `Type::Param`
    /// (`radix_types::parse_explicit_size`); a plain `Param` or any other
    /// type is a type argument.
    fn explicit_arg_is_size(&self, ty: TypeId) -> bool {
        self.explicit_size_of(ty).is_some()
    }

    /// Decode a lowered explicit-size marker using the matching interner.
    /// `None` means no `Type::Param` marker, unavailable interner, or an
    /// unrecognized encoding; callers then treat the argument as type-sorted.
    fn explicit_size_of(&self, ty: TypeId) -> Option<radix_types::ExplicitSize<'_>> {
        let Type::Param(sym) = self.types.get(ty) else {
            return None;
        };
        radix_types::parse_explicit_size(self.interner?.resolve(*sym))
    }

    /// Decode a lowered explicit-policy marker (`via <name>`) using the matching interner.
    fn explicit_policy_of(&self, ty: TypeId) -> Option<&str> {
        let Type::Param(sym) = self.types.get(ty) else {
            return None;
        };
        radix_types::parse_explicit_policy(self.interner?.resolve(*sym))
    }

    /// Split an explicit argument list by marker into its type, `size`, and `via`
    /// policy partitions, each in written order.
    fn split_explicit_args(
        &self,
        explicit_type_args: &[TypeId],
    ) -> (Vec<TypeId>, Vec<TypeId>, Vec<TypeId>) {
        let mut type_args = Vec::new();
        let mut size_args = Vec::new();
        let mut policy_args = Vec::new();
        for ty in explicit_type_args {
            if self.explicit_arg_is_size(*ty) {
                size_args.push(*ty);
            } else if self.explicit_policy_of(*ty).is_some() {
                policy_args.push(*ty);
            } else {
                type_args.push(*ty);
            }
        }
        (type_args, size_args, policy_args)
    }

    /// Whether `sym` names a caller-owned compile-time policy parameter (`via V`).
    pub(super) fn is_policy_param_symbol(&self, sym: Symbol) -> bool {
        if let Some(kind) = self.fn_scope.generics.enclosing_kind(sym) {
            return kind == radix_syntax::GenericParamKind::Policy;
        }
        self.resolver
            .lookup(sym)
            .and_then(|def_id| self.resolver.get_symbol(def_id))
            .is_some_and(|symbol| symbol.kind == crate::SymbolKind::PolicyParam)
    }

    /// Resolve a concrete policy spelling to a member of a scoped domain.
    ///
    /// Domain members remain literal identifiers. A localized builtin may
    /// additionally name its canonical member when that identity is present;
    /// other localized keywords and arbitrary identifiers do not gain aliases.
    fn policy_domain_member(
        &self,
        name: &str,
        domain: &radix_types::PolicyDomain,
    ) -> Option<Symbol> {
        let interner = self.interner?;
        if let Some(authored) = interner.lookup(name)
            && domain.contains(authored)
        {
            return Some(authored);
        }
        if domain.kind != radix_types::PolicyDomainKind::Listed {
            return None;
        }
        let canonical = crate::lower::policy_domain::canonical_direction_policy_word(
            name,
            self.config.locale_pack,
        )
        .or_else(|| {
            crate::lower::policy_domain::canonical_builtin_policy_word(
                name,
                self.config.locale_pack,
            )
        })?;
        let member = interner.lookup(canonical)?;
        domain.contains(member).then_some(member)
    }

    /// Policy witness of an explicit `via` argument: an enclosing `via V`
    /// parameter forwards as `GenericPolicyArg::Param(V)`, any other policy
    /// name resolves to `GenericPolicyArg::Policy(sym)` (with locale-sealed
    /// sort direction words canonicalized to `ascendens`/`descendens`), and
    /// `via _` returns `None` so the slot remains unbound for
    /// call-argument/expected-type inference while still consuming its
    /// positional parameter.
    fn explicit_policy_witness(
        &self,
        ty: TypeId,
        domain: Option<&radix_types::PolicyDomain>,
    ) -> Option<radix_types::GenericPolicyArg> {
        let name = self.explicit_policy_of(ty)?;
        if name == "_" {
            return None;
        }
        let interner = self.interner?;
        let sym = interner.lookup(name)?;
        if self.is_policy_param_symbol(sym) {
            return Some(radix_types::GenericPolicyArg::Param(sym));
        }
        if let Some(domain) = domain {
            // Prefer a literal domain identity, but let this locale's spelling
            // of a builtin policy select its canonical listed member.
            let member = self.policy_domain_member(name, domain).unwrap_or(sym);
            return Some(radix_types::GenericPolicyArg::Policy(member));
        }
        // Unrestricted policy slots resolve built-in direction and reduction
        // words through the active reader locale.
        if let Some(canonical) = crate::lower::policy_domain::canonical_direction_policy_word(
            name,
            self.config.locale_pack,
        )
        .or_else(|| {
            crate::lower::policy_domain::canonical_builtin_policy_word(
                name,
                self.config.locale_pack,
            )
        }) && let Some(canonical_sym) = interner.lookup(canonical)
        {
            Some(radix_types::GenericPolicyArg::Policy(canonical_sym))
        } else {
            Some(radix_types::GenericPolicyArg::Policy(sym))
        }
    }

    /// True when an authored concrete policy spelling `name` identifies a
    /// member of `domain`, directly or through an active-locale builtin word.
    fn concrete_policy_in_domain(&self, name: &str, domain: &radix_types::PolicyDomain) -> bool {
        self.policy_domain_member(name, domain).is_some()
    }

    /// True when every literal member of `source` appears in `target`.
    fn policy_domain_is_subset_of(
        &self,
        source: &radix_types::PolicyDomain,
        target: &radix_types::PolicyDomain,
    ) -> bool {
        source.is_subset_of(target)
    }

    /// Retain the resolved identity of unrestricted concrete policy arguments
    /// for source emission. Scoped domains (both named and listed) keep literal
    /// member spellings and must not be localized.
    pub(super) fn canonicalize_call_policy_args(&mut self, sig: &FuncSig, args: &mut [TypeId]) {
        let mut params = sig
            .type_params
            .iter()
            .filter(|p| p.sort == GenericParamSort::Policy);
        for ty in args {
            if self.explicit_policy_of(*ty).is_none() {
                continue;
            }
            let Some(param) = params.next() else { break };
            if param.domain.is_some() {
                continue;
            }
            let Some(radix_types::GenericPolicyArg::Policy(sym)) =
                self.explicit_policy_witness(*ty, param.domain.as_ref())
            else {
                continue;
            };
            let Some(interner) = self.interner else {
                continue;
            };
            let word = interner.resolve(sym);
            if crate::lower::policy_domain::canonical_builtin_policy_word(word, None).is_none()
                && !crate::lower::policy_domain::is_canonical_direction_key(word)
            {
                continue;
            }
            if let Some(marked) = interner.lookup(&radix_types::spell_resolved_policy(word)) {
                *ty = self.types.intern(Type::Param(marked));
            }
        }
    }

    /// Bind the policy-marked partition to `via` descriptors in declaration order.
    ///
    /// Concrete and forwarded witnesses bind into `policy_vars` and
    /// `explicit_bound`. An explicit `via _` consumes its slot without binding
    /// and is recorded in `explicit_policy_holes` so an unsolved hole is
    /// refused rather than falling back to a parameter default.
    fn bind_explicit_policy_args(
        &self,
        sig: &FuncSig,
        policy_args: &[TypeId],
        policy_vars: &mut FxHashMap<Symbol, radix_types::GenericPolicyArg>,
        explicit_bound: &mut FxHashSet<Symbol>,
        explicit_policy_holes: &mut FxHashSet<Symbol>,
    ) {
        for (param, ty) in sig
            .type_params
            .iter()
            .filter(|param| param.sort == GenericParamSort::Policy)
            .zip(policy_args.iter())
        {
            if let Some(policy) = self.explicit_policy_witness(*ty, param.domain.as_ref()) {
                policy_vars.insert(param.name, policy);
                explicit_bound.insert(param.name);
            } else if self.explicit_policy_of(*ty) == Some("_") {
                explicit_policy_holes.insert(param.name);
            }
        }
    }

    /// Whether `sym` names a caller-owned compile-time size parameter. HIR
    /// keeps generic type and size parameters in the same `Type::Param` form,
    /// so the active function declaration supplies the lexical sort while the
    /// resolver covers imported index parameters.
    fn is_size_param_symbol(&self, sym: Symbol) -> bool {
        if let Some(kind) = self.fn_scope.generics.kinds.get(&sym) {
            return *kind == radix_syntax::GenericParamKind::Size;
        }
        self.resolver
            .lookup(sym)
            .and_then(|def_id| self.resolver.get_symbol(def_id))
            .is_some_and(|symbol| symbol.kind == crate::SymbolKind::IndexParam)
    }

    /// Index witness of an explicit `size` argument: a NATURAL lowers to a
    /// literal index, a bracketed shape to a tuple of literals, a caller
    /// `size` param forwards as a rigid `IndexExpr::Param` so the caller's
    /// shape identity is preserved, and an in-scope value is the run-time
    /// extent of that binding. Returns `None` if the encoding or named binding
    /// cannot be recovered; no diagnostic is emitted.
    pub(super) fn explicit_size_witness_index(&mut self, ty: TypeId) -> Option<IndexId> {
        let size = self.explicit_size_of(ty)?;
        match size {
            radix_types::ExplicitSize::Natural(value) => {
                Some(self.types.intern_index(IndexExpr::Literal(value)))
            }
            radix_types::ExplicitSize::Shape(dims) => {
                let dims = dims
                    .into_iter()
                    .map(|value| self.types.intern_index(IndexExpr::Literal(value)))
                    .collect();
                Some(self.types.intern_index(IndexExpr::Tuple(dims)))
            }
            radix_types::ExplicitSize::Name(name) => {
                if radix_types::parse_assoc_size(name).is_some() {
                    let sym = self.interner?.lookup(name)?;
                    return Some(self.types.intern_index(IndexExpr::Param(sym)));
                }
                let sym = self.interner?.lookup(name)?;
                if self.is_size_param_symbol(sym) {
                    return Some(self.types.intern_index(IndexExpr::Param(sym)));
                }
                self.hir_value_binding_def(sym).map(|def_id| {
                    self.types
                        .intern_index(IndexExpr::Runtime(RuntimeExtentId::ScalarBinding(def_id)))
                })
            }
        }
    }

    /// Recover a live HIR binding with the spelling `sym` for a size witness.
    ///
    /// Searches `binding_shadow` by the names in `binding_names`, rather than
    /// consulting the resolver's declaration table. Returns `None` if no live
    /// binding matches. If several live bindings share the spelling, the first
    /// hash-map match wins; this does not order candidates by lexical depth.
    pub(super) fn hir_value_binding_def(
        &self,
        sym: radix_lexer::Symbol,
    ) -> Option<radix_hir::DefId> {
        self.scopes
            .shadow()
            .keys()
            .copied()
            .find(|def_id| self.binding_names.get(def_id) == Some(&sym))
    }

    /// Bind the size-marked partition to size descriptors in declaration order.
    /// Only successfully recovered witnesses replace holes and enter
    /// `explicit_bound`; validation of partition length belongs to the caller.
    fn bind_explicit_magnitudo_args(
        &mut self,
        sig: &FuncSig,
        explicit_type_args: &[TypeId],
        shape_vars: &mut FxHashMap<Symbol, IndexId>,
        explicit_bound: &mut FxHashSet<Symbol>,
    ) {
        for (param, ty) in sig
            .type_params
            .iter()
            .filter(|param| param.sort == GenericParamSort::Size)
            .zip(explicit_type_args.iter())
        {
            if let Some(index) = self.explicit_size_witness_index(*ty) {
                shape_vars.insert(param.name, index);
                explicit_bound.insert(param.name);
            }
        }
    }

    /// Resolve witnesses in descriptor order: explicit, inferred, then default.
    /// Returns `None` when a slot is absent, has an unresolved root without a
    /// default, or fails default binding; this prevents a complete call record.
    /// Descriptor traversal stops at the first such failure, so later defaults
    /// need not have been applied. Earlier default bindings are not rolled back.
    /// This is a root-witness check, not recursive finalization of nested holes.
    ///
    /// Defaults bind the underlying inference cells, not just the result vector,
    /// so subsequent domain and unbound-shape checks see the same witnesses.
    fn resolve_generic_bindings(
        &mut self,
        sig: &FuncSig,
        param_vars: &FxHashMap<Symbol, TypeId>,
        shape_vars: &mut FxHashMap<Symbol, IndexId>,
        policy_vars: &mut FxHashMap<Symbol, radix_types::GenericPolicyArg>,
        explicit_bound: &FxHashSet<Symbol>,
        explicit_policy_holes: &FxHashSet<Symbol>,
        span: radix_lexer::Span,
    ) -> Option<Vec<ResolvedGenericBinding>> {
        let mut bindings = Vec::with_capacity(sig.type_params.len());
        for param in &sig.type_params {
            let (source, witness) = if explicit_bound.contains(&param.name) {
                (
                    GenericBindingSource::Explicit,
                    self.witness_of(param, param_vars, shape_vars, policy_vars)?,
                )
            } else {
                match param.sort {
                    GenericParamSort::Type => {
                        let var_ty = *param_vars.get(&param.name)?;
                        let resolved = self.resolve_inferred_type(var_ty);
                        if !self.is_infer(resolved) {
                            (
                                GenericBindingSource::Inferred,
                                GenericWitness::Type(resolved),
                            )
                        } else if let Some(SemanticGenericParamDefault::Type(default_ty)) =
                            param.default
                        {
                            // A `None` return suppresses binding resolution: the bad
                            // default already reported its diagnostic.
                            let bound = self.bind_type_param_default(
                                var_ty,
                                &param.constraint,
                                default_ty,
                                span,
                            )?;
                            (GenericBindingSource::Defaulted, GenericWitness::Type(bound))
                        } else {
                            return None;
                        }
                    }
                    GenericParamSort::Size => {
                        let hole = *shape_vars.get(&param.name)?;
                        let resolved = self.resolve_index(hole);
                        if !matches!(self.types.get_index(resolved), IndexExpr::Infer(_)) {
                            (
                                GenericBindingSource::Inferred,
                                GenericWitness::Size(resolved),
                            )
                        } else if let Some(SemanticGenericParamDefault::Size(value)) = param.default
                        {
                            let bound = self.bind_size_param_default(resolved, value, span)?;
                            (GenericBindingSource::Defaulted, GenericWitness::Size(bound))
                        } else {
                            return None;
                        }
                    }
                    GenericParamSort::Policy => {
                        let resolved = policy_vars
                            .get(&param.name)
                            .copied()
                            .map(|policy| self.resolve_policy(policy));
                        if let Some(policy) = resolved
                            && !matches!(policy, radix_types::GenericPolicyArg::Infer(_))
                        {
                            (
                                GenericBindingSource::Inferred,
                                GenericWitness::Policy(policy),
                            )
                        } else if explicit_policy_holes.contains(&param.name) {
                            // An explicit `via _` hole never falls back to the
                            // parameter default. Retain the placeholder hole so
                            // `PendingPolicyCall` can commit the specialization
                            // if enclosing constraints solve it before finalize.
                            let Some(policy @ radix_types::GenericPolicyArg::Infer(_)) = resolved
                            else {
                                return None;
                            };
                            (
                                GenericBindingSource::Inferred,
                                GenericWitness::Policy(policy),
                            )
                        } else {
                            let (policy, default_is_canonical) = match param.default {
                                Some(SemanticGenericParamDefault::PolicyName(member)) => {
                                    let canonical = if param.domain.is_some() {
                                        member
                                    } else {
                                        self
                                        .interner
                                        .and_then(|interner| {
                                            crate::lower::policy_domain::canonical_direction_policy_word(
                                                interner.resolve(member),
                                                self.config.locale_pack,
                                            )
                                            .and_then(|key| interner.lookup(key))
                                        })
                                        .unwrap_or(member)
                                    };
                                    (radix_types::GenericPolicyArg::Policy(canonical), false)
                                }
                                Some(SemanticGenericParamDefault::Policy(policy)) => (policy, true),
                                _ => return None,
                            };
                            if let radix_types::GenericPolicyArg::Policy(member) = policy {
                                if let Some(domain) = &param.domain {
                                    if !domain.contains(member) {
                                        self.invalid_operand_types_with_args(
                                            radix_diagnostics::DiagnosticId::PolicyArgOutsideDomain,
                                            span,
                                            &[],
                                        );
                                        return None;
                                    }
                                } else {
                                    // Catalog defaults carry canonical Latin keys, while authored
                                    // `PolicyName` defaults stay sealed to the active reader pack
                                    // (apart from cross-locale canonicalized direction keys).
                                    let pack = (!default_is_canonical)
                                        .then_some(self.config.locale_pack)
                                        .flatten();
                                    // The bisect catalog's default is a canonical lower-bound
                                    // word, not an authored spelling in the reader locale.
                                    let invalid = self
                                        .interner
                                        .map(|interner| interner.resolve(member).to_owned())
                                        .filter(|name| {
                                            !name.is_empty()
                                                && !(default_is_canonical && name == radix_lexer::KeywordId::Inferior.canonical_key())
                                                && !crate::lower::policy_domain::is_canonical_direction_key(name)
                                                && !is_valid_concrete_policy_name(name, pack)
                                        });
                                    if let Some(name) = invalid {
                                        self.invalid_operand_types_with_args(
                                            radix_diagnostics::DiagnosticId::GenericPolicyArgInvalid,
                                            span,
                                            &[("policy", name)],
                                        );
                                        return None;
                                    }
                                }
                            }
                            // Validate the authored member above before canonicalizing the
                            // witness, so scoped domain members retain their own spelling.
                            let policy = match policy {
                                radix_types::GenericPolicyArg::Policy(member)
                                    if param.domain.is_none() =>
                                {
                                    let canonical = self.interner.and_then(|interner| {
                                        crate::lower::policy_domain::canonical_builtin_policy_word(
                                            interner.resolve(member),
                                            self.config.locale_pack,
                                        )
                                        .and_then(|key| interner.lookup(key))
                                    });
                                    radix_types::GenericPolicyArg::Policy(
                                        canonical.unwrap_or(member),
                                    )
                                }
                                other => other,
                            };
                            if let Some(radix_types::GenericPolicyArg::Infer(var)) =
                                policy_vars.get(&param.name).copied()
                                && self.policy_infer.bind(var, policy).is_err()
                            {
                                return None;
                            }
                            (
                                GenericBindingSource::Defaulted,
                                GenericWitness::Policy(policy),
                            )
                        }
                    }
                }
            };
            let witness = if matches!(witness, GenericWitness::Policy(radix_types::GenericPolicyArg::Policy(sym)) if param.domain.as_ref().is_some_and(|domain| domain.contains(sym)))
            {
                witness
            } else {
                self.canonicalize_direction_policy_witness(witness)
            };
            bindings.push(ResolvedGenericBinding {
                name: param.name,
                source,
                witness,
            });
        }
        Some(bindings)
    }

    /// Normalize locale-spelled sort direction policy words (`asc`/`desc` etc.) to
    /// their canonical Latin keys (`ascendens`/`descendens`) in recorded generic
    /// witnesses so specialization and lowering never depend on the reader pack.
    pub(super) fn canonicalize_direction_policy_witness(
        &self,
        witness: GenericWitness,
    ) -> GenericWitness {
        let GenericWitness::Policy(radix_types::GenericPolicyArg::Policy(sym)) = witness else {
            return witness;
        };
        let (Some(pack), Some(interner)) = (self.config.locale_pack, self.interner) else {
            return witness;
        };
        let word = interner.resolve(sym);
        if let Some(canonical) = pack.keyword_latin_key(word)
            && matches!(
                radix_lexer::KeywordId::from_canonical_key(canonical),
                Some(
                    radix_lexer::KeywordId::Ascendens
                        | radix_lexer::KeywordId::Descendens
                        | radix_lexer::KeywordId::Inferior
                        | radix_lexer::KeywordId::Superior
                )
            )
            && let Some(canonical_sym) = interner.lookup(canonical)
        {
            return GenericWitness::Policy(radix_types::GenericPolicyArg::Policy(canonical_sym));
        }
        witness
    }

    /// Witness for an explicitly bound parameter, read back from the binding
    /// maps. Returns `None` when the maps lack the slot (never expected for a
    /// bound param, but keeps the caller total).
    fn witness_of(
        &mut self,
        param: &radix_types::GenericParamDescriptor,
        param_vars: &FxHashMap<Symbol, TypeId>,
        shape_vars: &mut FxHashMap<Symbol, IndexId>,
        policy_vars: &FxHashMap<Symbol, radix_types::GenericPolicyArg>,
    ) -> Option<GenericWitness> {
        match param.sort {
            GenericParamSort::Type => {
                let ty = self.resolve_inferred_type(*param_vars.get(&param.name)?);
                Some(GenericWitness::Type(ty))
            }
            GenericParamSort::Size => {
                let id = self.resolve_index(*shape_vars.get(&param.name)?);
                Some(GenericWitness::Size(id))
            }
            GenericParamSort::Policy => {
                let policy = self.resolve_policy(*policy_vars.get(&param.name)?);
                Some(GenericWitness::Policy(policy))
            }
        }
    }

    /// Solve one still-unsolved type infer var to its declared default.
    /// Returns `None` when the bind failed and reported its own diagnostic,
    /// or when a `Float` parameter's declaration default was already invalid
    /// (suppressing a duplicate call-site diagnostic).
    fn bind_type_param_default(
        &mut self,
        var_ty: TypeId,
        constraint: &TypeParamConstraint,
        default_ty: TypeId,
        span: radix_lexer::Span,
    ) -> Option<TypeId> {
        // A numeric-family default outside its family was already refused at the
        // declaration (`*_param_default_not_*`); poison the hole instead of repeating it here.
        let family = match constraint {
            TypeParamConstraint::Float => Some(NumericParamKind::Float),
            TypeParamConstraint::Signed => Some(NumericParamKind::Signed),
            TypeParamConstraint::Unsigned => Some(NumericParamKind::Unsigned),
            TypeParamConstraint::Bits => Some(NumericParamKind::Bits),
            TypeParamConstraint::Word => Some(NumericParamKind::Word),
            TypeParamConstraint::Page => Some(NumericParamKind::Page),
            TypeParamConstraint::Decimal => Some(NumericParamKind::Decimal),
            TypeParamConstraint::Any
            | TypeParamConstraint::OneOf(_)
            | TypeParamConstraint::Implements(_) => None,
        };
        if family.is_some_and(|family| !self.is_numeric_family_default(family, default_ty)) {
            if let Some(var) = self.infer_var_of(var_ty) {
                self.infer
                    .substitutions
                    .borrow_mut()
                    .insert(var, self.error_type);
            }
            return None;
        }
        if let Some(var) = self.infer_var_of(var_ty) {
            self.bind_infer_exact_issue(
                var,
                default_ty,
                span,
                radix_diagnostics::DiagnosticId::GenericTypeArgDomain,
            );
        }
        let bound = self.resolve_inferred_type(var_ty);
        if self.is_infer(bound) {
            return None;
        }
        Some(bound)
    }

    /// Solve one still-unsolved index hole to its declared natural default.
    /// Returns `None` when the bind failed and reported its own diagnostic.
    fn bind_size_param_default(
        &mut self,
        hole: IndexId,
        value: u64,
        span: radix_lexer::Span,
    ) -> Option<IndexId> {
        let literal = self.types.intern_index(IndexExpr::Literal(value));
        let mut unifier = self.index_infer.unifier(self.types);
        if let Ok(bound) = unifier.unify(hole, literal) {
            Some(bound)
        } else {
            self.error_id(
                SemanticErrorKind::TypeMismatch,
                radix_diagnostics::DiagnosticId::IncompatibleTensorIndex,
                span,
            );
            None
        }
    }

    /// Whether `ty` is directly a tensor with an unresolved root shape hole.
    /// This does not peel aliases or inspect per-axis holes in a known rank.
    fn return_shape_is_unbound_hole(&mut self, ty: TypeId) -> bool {
        let Type::Tensor(_, shape) = self.types.get(ty).clone() else {
            return false;
        };
        let shape = self.resolve_index(shape);
        matches!(self.types.get_index(shape), IndexExpr::Infer(_))
    }

    /// Allocate one fresh index hole per distinct shape-parameter symbol.
    fn shape_vars_for(&mut self, shape_symbols: &FxHashSet<Symbol>) -> FxHashMap<Symbol, IndexId> {
        shape_symbols
            .iter()
            .map(|sym| (*sym, self.fresh_index_hole()))
            .collect()
    }

    /// Diagnose size witnesses still resolving to unbound root inference holes.
    /// Arguments, expected results, and defaults must already have constrained
    /// the map. Nested holes in a compound witness are not inspected here.
    /// Returns whether any missing-shape diagnostic was emitted.
    fn reject_unbound_shape_params(
        &mut self,
        shape_vars: &FxHashMap<Symbol, IndexId>,
        declared_params: &[TypeId],
        span: radix_lexer::Span,
    ) -> bool {
        let mut rejected = false;
        for (sym, hole) in shape_vars {
            let resolved = self.resolve_index(*hole);
            let IndexExpr::Infer(var) = self.types.get_index(resolved).clone() else {
                continue;
            };
            // Bound through a constraint chain (even to a hole the caller owns):
            // the caller's own annotation reports the remaining gap.
            if self.index_infer.substitutions().contains_key(&var) {
                continue;
            }
            let param_name = self.interner.map_or_else(
                || "shape".to_owned(),
                |interner| interner.resolve(*sym).to_owned(),
            );
            let mentioned = declared_params
                .iter()
                .any(|ty| type_mentions_size(*ty, *sym, self.types, &mut FxHashSet::default()));
            let id = if mentioned {
                radix_diagnostics::DiagnosticId::CannotInferTensorShape
            } else {
                radix_diagnostics::DiagnosticId::CannotInferSizeParam
            };
            let error = SemanticError::from_id(id, SemanticErrorKind::TypeAnnotationAbsent, span)
                .with_arg("param", param_name);
            self.errors.push(error);
            rejected = true;
        }
        rejected
    }

    /// Collect explicit `via _` policy holes still unsolved after immediate
    /// argument and expected-type checking so enclosing call constraints can
    /// solve linked holes before finalization validates or refuses them.
    fn collect_pending_policy_holes(
        &self,
        sig: &FuncSig,
        policy_vars: &FxHashMap<Symbol, radix_types::GenericPolicyArg>,
        explicit_policy_holes: &FxHashSet<Symbol>,
    ) -> Vec<PendingPolicyHole> {
        if explicit_policy_holes.is_empty() {
            return Vec::new();
        }
        let mut pending = Vec::new();
        for param in &sig.type_params {
            if param.sort != GenericParamSort::Policy
                || !explicit_policy_holes.contains(&param.name)
            {
                continue;
            }
            let Some(policy) = policy_vars
                .get(&param.name)
                .copied()
                .map(|arg| self.resolve_policy(arg))
            else {
                continue;
            };
            if let radix_types::GenericPolicyArg::Infer(var) = policy {
                pending.push(PendingPolicyHole {
                    var,
                    domain: param.domain.clone(),
                });
            }
        }
        pending
    }

    /// Validate one inferred (non-explicit) policy witness against a declared
    /// policy domain or the active locale vocabulary.
    ///
    /// Pass `enclosing_policy_domains = Some(...)` when running at finalization
    /// after `fn_scope` has been exited, or `None` to consult the active scope.
    pub(super) fn reject_inferred_policy_witness(
        &mut self,
        domain: Option<&radix_types::PolicyDomain>,
        enclosing_policy_domains: Option<&FxHashMap<Symbol, radix_types::PolicyDomain>>,
        policy: radix_types::GenericPolicyArg,
        span: radix_lexer::Span,
    ) -> bool {
        match policy {
            radix_types::GenericPolicyArg::Infer(_) => false,
            radix_types::GenericPolicyArg::Policy(member) => {
                let name = self
                    .interner
                    .map_or_else(String::new, |interner| interner.resolve(member).to_owned());
                if let Some(domain) = domain {
                    if !domain.contains(member) {
                        self.invalid_operand_types_with_args(
                            radix_diagnostics::DiagnosticId::PolicyArgOutsideDomain,
                            span,
                            &[("policy", name)],
                        );
                        return true;
                    }
                } else if !name.is_empty()
                    && !crate::lower::policy_domain::is_canonical_direction_key(&name)
                    && !is_valid_concrete_policy_name(&name, self.config.locale_pack)
                {
                    self.invalid_operand_types_with_args(
                        radix_diagnostics::DiagnosticId::GenericPolicyArgInvalid,
                        span,
                        &[("policy", name)],
                    );
                    return true;
                }
                false
            }
            radix_types::GenericPolicyArg::Param(sym) => {
                if let Some(target) = domain {
                    let domains =
                        enclosing_policy_domains.unwrap_or(&self.fn_scope.generics.policy_domains);
                    if !domains
                        .get(&sym)
                        .is_some_and(|source| self.policy_domain_is_subset_of(source, target))
                    {
                        let name = self
                            .interner
                            .map_or_else(String::new, |interner| interner.resolve(sym).to_owned());
                        self.invalid_operand_types_with_args(
                            radix_diagnostics::DiagnosticId::PolicyDomainNotSubset,
                            span,
                            &[("policy", name)],
                        );
                        return true;
                    }
                }
                false
            }
        }
    }

    /// Validate inferred (non-explicit) policy witnesses against declared policy
    /// domains or the active locale vocabulary before recording a specialization.
    fn reject_inferred_policy_domain_misses(
        &mut self,
        sig: &FuncSig,
        policy_vars: &FxHashMap<Symbol, radix_types::GenericPolicyArg>,
        explicit_bound: &FxHashSet<Symbol>,
        span: radix_lexer::Span,
    ) -> bool {
        let mut rejected = false;
        for param in &sig.type_params {
            if param.sort != GenericParamSort::Policy || explicit_bound.contains(&param.name) {
                continue;
            }
            let Some(policy) = policy_vars
                .get(&param.name)
                .copied()
                .map(|arg| self.resolve_policy(arg))
            else {
                continue;
            };
            if self.reject_inferred_policy_witness(param.domain.as_ref(), None, policy, span) {
                rejected = true;
            }
        }
        rejected
    }

    /// Diagnose declared `via` policy parameters that received neither an explicit
    /// `via` argument, an inferred witness, nor a declaration default.
    fn reject_unbound_policy_params(
        &mut self,
        sig: &FuncSig,
        policy_vars: &FxHashMap<Symbol, radix_types::GenericPolicyArg>,
        explicit_policy_holes: &FxHashSet<Symbol>,
        span: radix_lexer::Span,
    ) -> bool {
        let mut rejected = false;
        for param in &sig.type_params {
            if param.sort != GenericParamSort::Policy {
                continue;
            }
            if explicit_policy_holes.contains(&param.name) {
                // Explicit `via _` holes are validated or refused at finalization
                // once enclosing call constraints have run.
                continue;
            }
            if policy_vars.get(&param.name).is_some_and(|policy| {
                !matches!(
                    self.resolve_policy(*policy),
                    radix_types::GenericPolicyArg::Infer(_)
                )
            }) {
                continue;
            }
            if matches!(
                param.default,
                Some(
                    SemanticGenericParamDefault::PolicyName(_)
                        | SemanticGenericParamDefault::Policy(_)
                )
            ) {
                continue;
            }
            let param_name = self.param_name_for_diagnostic(param.name);
            self.invalid_operand_types_with_args(
                radix_diagnostics::DiagnosticId::GenericPolicyArgRequired,
                span,
                &[("param", param_name)],
            );
            rejected = true;
        }
        rejected
    }

    /// Reject invalid or foreign-locale concrete policy names inside applied types.
    pub(super) fn validate_applied_policy_args(&mut self, ty: TypeId, span: radix_lexer::Span) {
        let mut seen = FxHashSet::default();
        self.validate_applied_policy_args_inner(ty, span, &mut seen);
    }

    fn validate_applied_policy_args_inner(
        &mut self,
        ty: TypeId,
        span: radix_lexer::Span,
        seen: &mut FxHashSet<TypeId>,
    ) {
        if !seen.insert(ty) {
            return;
        }
        match self.types.get(ty).clone() {
            Type::Array(inner)
            | Type::Queue(inner)
            | Type::Stack(inner)
            | Type::Set(inner)
            | Type::Promise(inner)
            | Type::Cursor(inner)
            | Type::Atomic(inner)
            | Type::Range(inner, _)
            | Type::Option(inner)
            | Type::Ref(_, inner)
            | Type::Alias(_, inner)
            | Type::Tensor(inner, _)
            | Type::Vector(inner, _)
            | Type::Matrix(inner, _)
            | Type::Sparse(inner, _)
            | Type::BoundedArray { element: inner, .. }
            | Type::RangedArray { element: inner, .. }
            | Type::BoundedQueue { element: inner, .. }
            | Type::Heap { element: inner, .. }
            | Type::BoundedStack { element: inner, .. } => {
                self.validate_applied_policy_args_inner(inner, span, seen);
            }
            Type::Map(a, b)
            | Type::Ledger(a, b)
            | Type::PromiseFailable(a, b)
            | Type::AsyncCursor(a, b) => {
                self.validate_applied_policy_args_inner(a, span, seen);
                self.validate_applied_policy_args_inner(b, span, seen);
            }
            Type::Record(fields) => {
                for field_ty in fields.values() {
                    self.validate_applied_policy_args_inner(*field_ty, span, seen);
                }
            }
            Type::Func(signature) => {
                for param in &signature.params {
                    self.validate_applied_policy_args_inner(param.ty, span, seen);
                }
                self.validate_applied_policy_args_inner(signature.ret, span, seen);
                if let Some(err) = signature.err {
                    self.validate_applied_policy_args_inner(err, span, seen);
                }
            }
            Type::Union(members) | Type::Intersection(members) | Type::Tuple(members) => {
                for member in members {
                    self.validate_applied_policy_args_inner(member, span, seen);
                }
            }
            Type::Applied(base, args) => {
                self.validate_applied_policy_args_inner(base, span, seen);
                let descriptors: Option<Vec<radix_types::GenericParamDescriptor>> =
                    match self.types.get(base) {
                        Type::Struct(def_id) | Type::Enum(def_id) | Type::Interface(def_id) => self
                            .resolver
                            .generic_param_descriptors(*def_id)
                            .map(<[radix_types::GenericParamDescriptor]>::to_vec),
                        _ => None,
                    };
                for (index, arg) in args.into_iter().enumerate() {
                    let param_domain = descriptors
                        .as_deref()
                        .and_then(|list| list.get(index))
                        .and_then(|param| param.domain.as_ref());
                    match arg {
                        radix_types::AppliedArg::Type(inner) => {
                            self.validate_applied_policy_args_inner(inner, span, seen);
                        }
                        radix_types::AppliedArg::Size(_) => {}
                        radix_types::AppliedArg::Policy(policy) => {
                            match self.resolve_policy(policy) {
                                radix_types::GenericPolicyArg::Policy(sym) => {
                                    let Some(name) = self
                                        .interner
                                        .map(|interner| interner.resolve(sym).to_owned())
                                    else {
                                        continue;
                                    };
                                    if name.is_empty() {
                                        continue;
                                    }
                                    if let Some(domain) = param_domain {
                                        if !domain.contains(sym) {
                                            self.invalid_operand_types_with_args(
                                                radix_diagnostics::DiagnosticId::PolicyArgOutsideDomain,
                                                span,
                                                &[("policy", name)],
                                            );
                                        }
                                    } else if !crate::lower::policy_domain::is_canonical_direction_key(
                                        &name,
                                    ) && !is_valid_concrete_policy_name(
                                        &name,
                                        self.config.locale_pack,
                                    ) {
                                        self.invalid_operand_types_with_args(
                                            radix_diagnostics::DiagnosticId::GenericPolicyArgInvalid,
                                            span,
                                            &[("policy", name)],
                                        );
                                    }
                                }
                                radix_types::GenericPolicyArg::Param(sym) => {
                                    if let Some(target) = param_domain
                                        && !self
                                            .fn_scope
                                            .generics
                                            .policy_domains
                                            .get(&sym)
                                            .is_some_and(|source| {
                                                self.policy_domain_is_subset_of(source, target)
                                            })
                                    {
                                        let name = self
                                            .interner
                                            .map(|interner| interner.resolve(sym).to_owned())
                                            .unwrap_or_default();
                                        self.invalid_operand_types_with_args(
                                            radix_diagnostics::DiagnosticId::PolicyDomainNotSubset,
                                            span,
                                            &[("policy", name)],
                                        );
                                    }
                                }
                                radix_types::GenericPolicyArg::Infer(_) => {}
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }
}

/// Whether `name` is a recognized compile-time policy keyword in the active locale pack.
///
/// When `locale_pack` is supplied, validation resolves `name` through that pack only
/// (preserving locale sealing across `en`, `la`, and translated packs). When no pack is
/// attached (default Latin test analysis), Latin canonical policy spellings are accepted.
pub(super) fn is_valid_concrete_policy_name(
    name: &str,
    locale_pack: Option<&crate::locale::LocalePack>,
) -> bool {
    const KEYWORD_POLICIES: &[&str] = &[
        "summa",
        "factum",
        "maxima",
        "minima",
        "omnia",
        "quilibet",
        "numeratio",
        "argmaxima",
        "argminima",
        "prima",
        "ascendens",
        "descendens",
        "le",
        "be",
        "hex",
        "bin",
        "oct",
        "code",
        "floor",
        "ceil",
        "trunc",
        "half_even",
        "interleaved",
        "half",
        "full",
        "causal",
    ];
    const TYPE_POLICIES: &[&str] = &["clampa", "reflexa", "involuta"];

    if let Some(pack) = locale_pack {
        if let Some(key) = pack.keyword_latin_key(name)
            && (KEYWORD_POLICIES.contains(&key)
                || matches!(
                    radix_lexer::KeywordId::from_canonical_key(key),
                    Some(radix_lexer::KeywordId::Inferior | radix_lexer::KeywordId::Superior)
                ))
        {
            return true;
        }
        if let Some(key) = pack.type_latin_key(name)
            && TYPE_POLICIES.contains(&key)
        {
            return true;
        }
        false
    } else {
        KEYWORD_POLICIES.contains(&name)
            || TYPE_POLICIES.contains(&name)
            || matches!(
                radix_lexer::KeywordId::from_canonical_key(name),
                Some(radix_lexer::KeywordId::Inferior | radix_lexer::KeywordId::Superior)
            )
    }
}

/// Gather `Type::Param` leaves from structural children and applied type args.
///
/// Nominal definitions and index expressions are not expanded. `seen_types`
/// prevents revisiting shared arena nodes and `symbols` accumulates unique
/// names; callers may share both sets across a signature's parameter/results.
/// Nested function parameter and result types are visited without filtering by
/// their descriptors; enclosing-scope membership is decided by the caller.
fn collect_type_param_symbols(
    ty: TypeId,
    types: &TypeTable,
    seen_types: &mut FxHashSet<TypeId>,
    symbols: &mut FxHashSet<Symbol>,
) {
    if !seen_types.insert(ty) {
        return;
    }
    let collect = |ty, seen_types: &mut FxHashSet<TypeId>, symbols: &mut FxHashSet<Symbol>| {
        collect_type_param_symbols(ty, types, seen_types, symbols);
    };
    match types.get(ty) {
        Type::Param(sym) => {
            symbols.insert(*sym);
        }
        Type::Array(inner)
        | Type::Queue(inner)
        | Type::Stack(inner)
        | Type::Set(inner)
        | Type::Promise(inner)
        | Type::Cursor(inner)
        | Type::Atomic(inner)
        | Type::Complex(inner)
        | Type::Range(inner, _)
        | Type::Option(inner)
        | Type::Ref(_, inner)
        | Type::Alias(_, inner) => collect(*inner, seen_types, symbols),
        Type::Map(key, value) | Type::Ledger(key, value) => {
            collect(*key, seen_types, symbols);
            collect(*value, seen_types, symbols);
        }
        Type::Record(fields) => {
            for field in fields.values() {
                collect(*field, seen_types, symbols);
            }
        }
        Type::PromiseFailable(success, alternate) | Type::AsyncCursor(success, alternate) => {
            collect(*success, seen_types, symbols);
            collect(*alternate, seen_types, symbols);
        }
        Type::Tensor(element, _)
        | Type::Vector(element, _)
        | Type::Matrix(element, _)
        | Type::Sparse(element, _)
        | Type::BoundedArray { element, .. }
        | Type::RangedArray { element, .. }
        | Type::BoundedQueue { element, .. }
        | Type::Heap { element, .. }
        | Type::BoundedStack { element, .. } => collect(*element, seen_types, symbols),
        Type::Func(signature) => {
            for param in &signature.params {
                collect(param.ty, seen_types, symbols);
            }
            collect(signature.ret, seen_types, symbols);
            if let Some(err) = signature.err {
                collect(err, seen_types, symbols);
            }
        }
        Type::Applied(base, args) => {
            collect(*base, seen_types, symbols);
            let type_args = args.iter().filter_map(|arg| match arg {
                radix_types::AppliedArg::Type(ty) => Some(*ty),
                radix_types::AppliedArg::Size(_) | radix_types::AppliedArg::Policy(_) => None,
            });
            for ty in type_args {
                collect(ty, seen_types, symbols);
            }
        }
        Type::Union(members) | Type::Intersection(members) | Type::Tuple(members) => {
            for member in members {
                collect(*member, seen_types, symbols);
            }
        }
        _ => {}
    }
}

/// Whether a declared value parameter contains the given size, including nested types.
fn type_mentions_size(
    ty: TypeId,
    sym: Symbol,
    types: &TypeTable,
    seen: &mut FxHashSet<TypeId>,
) -> bool {
    if !seen.insert(ty) {
        return false;
    }
    fn index_has(id: IndexId, sym: Symbol, types: &TypeTable) -> bool {
        match types.get_index(id) {
            IndexExpr::Param(name) => *name == sym,
            IndexExpr::Tuple(items) => items.iter().any(|id| index_has(*id, sym, types)),
            IndexExpr::Affine { base, .. } | IndexExpr::Scale { base, .. } => {
                index_has(*base, sym, types)
            }
            IndexExpr::Divide { numerator, .. } => index_has(*numerator, sym, types),
            IndexExpr::Add { lhs, rhs } | IndexExpr::Subtract { lhs, rhs } => {
                index_has(*lhs, sym, types) || index_has(*rhs, sym, types)
            }
            _ => false,
        }
    }
    let has_index = |id| index_has(id, sym, types);
    match types.get(ty) {
        Type::Array(inner)
        | Type::Queue(inner)
        | Type::Stack(inner)
        | Type::Set(inner)
        | Type::Promise(inner)
        | Type::Cursor(inner)
        | Type::Atomic(inner)
        | Type::Complex(inner)
        | Type::Option(inner)
        | Type::Ref(_, inner)
        | Type::Alias(_, inner)
        | Type::RangedArray { element: inner, .. } => type_mentions_size(*inner, sym, types, seen),
        Type::Heap {
            element, capacity, ..
        } => capacity.is_some_and(has_index) || type_mentions_size(*element, sym, types, seen),
        Type::Range(inner, idx)
        | Type::Tensor(inner, idx)
        | Type::Vector(inner, idx)
        | Type::Matrix(inner, idx)
        | Type::Sparse(inner, idx)
        | Type::BoundedArray {
            element: inner,
            capacity: idx,
        }
        | Type::BoundedQueue {
            element: inner,
            capacity: idx,
        }
        | Type::BoundedStack {
            element: inner,
            capacity: idx,
        } => has_index(*idx) || type_mentions_size(*inner, sym, types, seen),
        Type::BoundedString { capacity }
        | Type::BoundedAscii { capacity }
        | Type::BoundedBytes { capacity }
        | Type::Pages { count: capacity } => has_index(*capacity),
        Type::SymbolicFloat { sign, exp, mant } => {
            has_index(*sign) || has_index(*exp) || has_index(*mant)
        }
        Type::SymbolicSigned { width }
        | Type::SymbolicUnsigned { width }
        | Type::SymbolicBits { width } => has_index(*width),
        Type::SymbolicDecimal { width, scale } => has_index(*width) || has_index(*scale),
        Type::WitnessRangedInt { lo, hi, .. } => has_index(*lo) || has_index(*hi),
        Type::Map(a, b)
        | Type::Ledger(a, b)
        | Type::PromiseFailable(a, b)
        | Type::AsyncCursor(a, b) => {
            type_mentions_size(*a, sym, types, seen) || type_mentions_size(*b, sym, types, seen)
        }
        Type::Record(fields) => fields
            .values()
            .any(|ty| type_mentions_size(*ty, sym, types, seen)),
        Type::Func(sig) => {
            sig.params
                .iter()
                .any(|p| type_mentions_size(p.ty, sym, types, seen))
                || type_mentions_size(sig.ret, sym, types, seen)
                || sig
                    .err
                    .is_some_and(|ty| type_mentions_size(ty, sym, types, seen))
        }
        Type::Applied(base, args) => {
            type_mentions_size(*base, sym, types, seen)
                || args.iter().any(|arg| match arg {
                    radix_types::AppliedArg::Type(ty) => type_mentions_size(*ty, sym, types, seen),
                    radix_types::AppliedArg::Size(id) => has_index(*id),
                    radix_types::AppliedArg::Policy(_) => false,
                })
        }
        Type::Union(items) | Type::Intersection(items) | Type::Tuple(items) => items
            .iter()
            .any(|ty| type_mentions_size(*ty, sym, types, seen)),
        _ => false,
    }
}

/// Find the first arithmetic error in the type forms handled below.
/// Shared visited sets bound traversal across both arenas. Unhandled types,
/// including nominal definitions, contribute no error; `None` is not a proof
/// that every possible type form has been recursively validated. In particular,
/// interval step indices are not inspected by this walk, although other
/// traversals may reach them.
fn first_index_arithmetic_error_in_type(
    ty: TypeId,
    types: &TypeTable,
    seen_types: &mut FxHashSet<TypeId>,
    seen_indices: &mut FxHashSet<IndexId>,
) -> Option<radix_types::IndexArithmeticError> {
    if !seen_types.insert(ty) {
        return None;
    }
    let check_type =
        |ty, seen_types: &mut FxHashSet<TypeId>, seen_indices: &mut FxHashSet<IndexId>| {
            first_index_arithmetic_error_in_type(ty, types, seen_types, seen_indices)
        };
    let check_index = |id, seen_indices: &mut FxHashSet<IndexId>| {
        first_index_arithmetic_error_in_index(id, types, seen_indices)
    };

    match types.get(ty) {
        radix_types::Type::Array(inner)
        | radix_types::Type::Queue(inner)
        | radix_types::Type::Stack(inner)
        | radix_types::Type::Set(inner)
        | radix_types::Type::Promise(inner)
        | radix_types::Type::Cursor(inner)
        | radix_types::Type::Atomic(inner)
        | radix_types::Type::Complex(inner)
        | radix_types::Type::Range(inner, _)
        | radix_types::Type::Option(inner)
        | radix_types::Type::Ref(_, inner)
        | radix_types::Type::Alias(_, inner) => check_type(*inner, seen_types, seen_indices),
        radix_types::Type::Heap {
            element, capacity, ..
        } => capacity
            .and_then(|capacity| check_index(capacity, seen_indices))
            .or_else(|| check_type(*element, seen_types, seen_indices)),
        radix_types::Type::BoundedArray { element, capacity }
        | radix_types::Type::BoundedQueue { element, capacity }
        | radix_types::Type::BoundedStack { element, capacity } => {
            check_index(*capacity, seen_indices)
                .or_else(|| check_type(*element, seen_types, seen_indices))
        }
        radix_types::Type::BoundedString { capacity }
        | radix_types::Type::BoundedAscii { capacity }
        | radix_types::Type::BoundedBytes { capacity }
        | radix_types::Type::Pages { count: capacity } => check_index(*capacity, seen_indices),
        radix_types::Type::SymbolicFloat { sign, exp, mant } => check_index(*sign, seen_indices)
            .or_else(|| check_index(*exp, seen_indices))
            .or_else(|| check_index(*mant, seen_indices)),
        radix_types::Type::SymbolicSigned { width }
        | radix_types::Type::SymbolicUnsigned { width }
        | radix_types::Type::SymbolicBits { width } => check_index(*width, seen_indices),
        radix_types::Type::SymbolicDecimal { width, scale } => {
            check_index(*width, seen_indices).or_else(|| check_index(*scale, seen_indices))
        }
        radix_types::Type::Map(key, value) | radix_types::Type::Ledger(key, value) => {
            check_type(*key, seen_types, seen_indices)
                .or_else(|| check_type(*value, seen_types, seen_indices))
        }
        radix_types::Type::Record(fields) => fields
            .values()
            .find_map(|field| check_type(*field, seen_types, seen_indices)),
        radix_types::Type::RangedArray { element, .. } => {
            check_type(*element, seen_types, seen_indices)
        }
        radix_types::Type::PromiseFailable(success, alternate)
        | radix_types::Type::AsyncCursor(success, alternate) => {
            check_type(*success, seen_types, seen_indices)
                .or_else(|| check_type(*alternate, seen_types, seen_indices))
        }
        radix_types::Type::Tensor(element, shape)
        | radix_types::Type::Vector(element, shape)
        | radix_types::Type::Matrix(element, shape)
        | radix_types::Type::Sparse(element, shape) => check_index(*shape, seen_indices)
            .or_else(|| check_type(*element, seen_types, seen_indices)),
        radix_types::Type::Func(signature) => signature
            .params
            .iter()
            .find_map(|param| check_type(param.ty, seen_types, seen_indices))
            .or_else(|| check_type(signature.ret, seen_types, seen_indices))
            .or_else(|| {
                signature
                    .err
                    .and_then(|err| check_type(err, seen_types, seen_indices))
            }),
        radix_types::Type::Applied(base, args) => check_type(*base, seen_types, seen_indices)
            .or_else(|| {
                args.iter().find_map(|arg| match arg {
                    radix_types::AppliedArg::Type(ty) => check_type(*ty, seen_types, seen_indices),
                    radix_types::AppliedArg::Size(index) => check_index(*index, seen_indices),
                    radix_types::AppliedArg::Policy(_) => None,
                })
            }),
        radix_types::Type::Union(members)
        | radix_types::Type::Intersection(members)
        | radix_types::Type::Tuple(members) => members
            .iter()
            .find_map(|member| check_type(*member, seen_types, seen_indices)),
        _ => None,
    }
}

/// Inspect tuple dimensions and affine/exact-division terms for an error.
/// Evaluation is attempted before descending into an arithmetic operand so the
/// enclosing invalid operation wins. Symbolic/runtime leaves alone yield none.
fn first_index_arithmetic_error_in_index(
    id: IndexId,
    types: &TypeTable,
    seen_indices: &mut FxHashSet<IndexId>,
) -> Option<radix_types::IndexArithmeticError> {
    if !seen_indices.insert(id) {
        return None;
    }
    let expression = types.get_index(id);
    match expression {
        IndexExpr::Tuple(dims) => dims
            .iter()
            .find_map(|dim| first_index_arithmetic_error_in_index(*dim, types, seen_indices)),
        IndexExpr::Affine { base, .. }
        | IndexExpr::Scale { base, .. }
        | IndexExpr::Divide {
            numerator: base, ..
        } => radix_types::evaluate_index_dimension(id, types)
            .err()
            .or_else(|| first_index_arithmetic_error_in_index(*base, types, seen_indices)),
        IndexExpr::Add { lhs, rhs } | IndexExpr::Subtract { lhs, rhs } => {
            radix_types::evaluate_index_dimension(id, types)
                .err()
                .or_else(|| first_index_arithmetic_error_in_index(*lhs, types, seen_indices))
                .or_else(|| first_index_arithmetic_error_in_index(*rhs, types, seen_indices))
        }
        _ => None,
    }
}

#[cfg(test)]
#[path = "size_default_unify_test.rs"]
mod size_default_unify_tests;

#[cfg(test)]
#[path = "size_lift_negative_test.rs"]
mod size_lift_negative_tests;
