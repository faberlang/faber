//! Call dispatch, argument compatibility, and copy/sink statement typing on resolved HIR.
//!
//! `expr.rs` delegates calls here with an optional expected result type. Definition IDs, symbols,
//! and type IDs must belong to the checker's resolver, interner, and type table, with acyclic
//! alias/substitution chains. Declaration and import metadata must already be collected: function
//! and method signatures, variant fields and parents, generic parameters, availability gates, and
//! contract conformances drive dispatch. Receiver expressions normally need checking here; a
//! synthesized `Vacua` constructor receiver may instead carry its claimed type from lowering.
//! Foreign or out-of-range arena IDs violate the entry contract and can panic in table lookup.
//!
//! Dispatch preserves declaration contracts before considering recovery: namespace functions are
//! tried before value receivers, declared methods before callable fields, and common union methods
//! before compiler-owned intrinsics. Unknown concrete methods are refused; only `ignotum` retains
//! permissive unknown calls. Inferred callees acquire provisional function signatures instead of
//! being mistaken for declared generic functions. Both paths reject explicit type arguments.
//!
//! These routines return table-local result types, annotate checked child expressions, constrain
//! inference variables, and append structured diagnostics. A returned type can still contain
//! inference holes or accompany errors; the diagnostic stream, not the result alone, determines
//! acceptance. Known signatures check paired arguments in parameter store contexts. Recovery is
//! not transactional: rejected paths often visit children, but do not guarantee a fully typed
//! subtree or undo HIR rewrites and inference changes.
//!
//! Call checking records generic/shape and tensor-edge facts through the checker and type table.
//! For ordinary calls, `expr.rs` installs `current_shape_call`, consumes `pending_conversion` into
//! the HIR call, and scopes that conversion slot across nested expressions. Argument checking
//! temporarily supplies `current_shape_argument`; generic instantiation supplies the original
//! declared parameters needed for concrete `copy` checks. Method symbols may be rewritten to
//! canonical names for later consumers.
//!
//! `generic.rs` owns call-site instantiation and result inference, `lookup.rs` and `access.rs` own
//! member lookup/projection, `store.rs` owns store coercions, and `intrinsics.rs` owns ordinary
//! receiver-catalog checking. Conversation checks cooperate with `sermo_route.rs`. Finalization in
//! `finalize.rs` resolves inferred types before later semantic analyses and HIR/MIR consumers;
//! this module neither certifies backend support nor replaces access/borrow analysis.

use super::member_privacy::MemberAccess;
use super::store::{StoreSite, argument_site};
#[allow(clippy::wildcard_imports)]
// The checker context and shared semantic types are owned by the parent module.
use super::*;
use crate::format_faber_type_for_locale;
use radix_hir::{HirCallArg, HirStoreKind};

/// Direction carried by a registered `meus<T>` or `tuus<T>` receiver.
///
/// Kept separate from the payload so the same type argument can drive different method surfaces.
enum DirectionalViewKind {
    /// Send view; a second applied argument may mark it closed to handler sends.
    Meus,
    /// Receive view; frame-producing methods wrap the payload in `scrinium`.
    Tuus,
}

/// Selection result for the shared into glyph's target-directed typechecking.
pub enum CopyIntoDecision {
    Checked(TypeId),
    Sink(TypeId),
}

/// Borrowed call-site inputs threaded through direct path dispatch.
pub(super) struct CallSite<'a> {
    pub(super) explicit_type_args: &'a [TypeId],
    pub(super) args: &'a mut [HirCallArg],
    pub(super) span: radix_lexer::Span,
    pub(super) expected: Option<TypeId>,
}

/// Return the diagnostic issue when a literal callee violates template-application rules.
///
/// String, ASCII, and byte-list literals cannot take explicit type arguments, and ASCII or
/// byte-list literals cannot serve as template callees at all. Plain string literals without
/// explicit type arguments return `None` so they follow the ordinary non-callable fallback.
const fn literal_template_rejection_issue(
    kind: &HirExpressionKind,
    has_explicit_type_args: bool,
) -> Option<radix_diagnostics::DiagnosticId> {
    match kind {
        HirExpressionKind::Literal(
            HirLiteral::String(_) | HirLiteral::Ascii(_) | HirLiteral::Bytes(_),
        ) if has_explicit_type_args => {
            Some(radix_diagnostics::DiagnosticId::TemplateApplicationTypeArgs)
        }
        HirExpressionKind::Literal(HirLiteral::Ascii(_)) => {
            Some(radix_diagnostics::DiagnosticId::AsciiLiteralTemplateApplication)
        }
        HirExpressionKind::Literal(HirLiteral::Bytes(_)) => {
            Some(radix_diagnostics::DiagnosticId::BytesLiteralTemplateApplication)
        }
        _ => None,
    }
}

/// Whether a parameter slot is a capture-free callable contract.
///
/// A callable argument is checked against that contract in its expected-type
/// context, which already names why a capturing closure cannot enter it. The
/// generic argument mismatch would restate that refusal on the same argument.
fn capture_free_slot_refusal(tc: &TypeChecker<'_>, slot: TypeId) -> bool {
    let slot = tc.resolve_inferred_type(slot);
    matches!(tc.types.get(slot), Type::Func(sig) if !sig.is_capturing)
}

impl TypeChecker<'_> {
    /// Type a finite binary relation point application as two ordered typed keys returning `bool`.
    fn check_relation_point_call(
        &mut self,
        space: &radix_types::SpaceRef,
        explicit_type_args: &[TypeId],
        args: &mut [HirCallArg],
        span: radix_lexer::Span,
        expected: Option<TypeId>,
    ) -> Option<TypeId> {
        let operands = match radix_types::space_mapping::relation_operands(space, self.types) {
            Ok(Some(operands)) => operands,
            Ok(None) => return None,
            Err(_) => {
                self.typecheck_call_arg_exprs(args);
                self.error_id(
                    SemanticErrorKind::TypeMismatch,
                    radix_diagnostics::DiagnosticId::SpaceRelationNotImplemented,
                    span,
                );
                return Some(self.error_type);
            }
        };
        if !operands.refinements.is_empty()
            || self.types.is_relation_ref(&operands.left)
            || self.types.is_relation_ref(&operands.right)
        {
            self.typecheck_call_arg_exprs(args);
            self.error_id(
                SemanticErrorKind::TypeMismatch,
                radix_diagnostics::DiagnosticId::SpaceRelationNotImplemented,
                span,
            );
            return Some(self.error_type);
        }
        self.types
            .sized_numeric(Primitive::Int, radix_types::NumericWidth::Inf);
        if self.reject_explicit_type_args_on_dynamic_callee(
            explicit_type_args,
            args,
            span,
            radix_diagnostics::DiagnosticId::CalleeTypeArgsUnsupported,
        ) {
            return Some(self.error_type);
        }
        let left = self.types.point(operands.left);
        let right = self.types.point(operands.right);
        let sig = FuncSig {
            type_params: Vec::new(),
            params: vec![
                ParamType {
                    ty: left,
                    mode: SemanticParamMode::Owned,
                    optional: false,
                    sponte: false,
                },
                ParamType {
                    ty: right,
                    mode: SemanticParamMode::Owned,
                    optional: false,
                    sponte: false,
                },
            ],
            ret: self.bool_type(),
            err: None,
            is_async: false,
            is_generator: false,
            is_capturing: false,
            is_pure: true,
            is_readonly: true,
            is_static: false,
        };
        Some(self.check_instantiated_call_marked(&sig, &[], args, span, expected, None))
    }

    /// Type a dependent product section application (`s(t)` yields `point<Fiber(t)>`).
    /// Dependent sums are tagged pairs and cannot be called as sections.
    fn check_section_point_call(
        &mut self,
        space: &radix_types::SpaceRef,
        explicit_type_args: &[TypeId],
        args: &mut [HirCallArg],
        span: radix_lexer::Span,
    ) -> Option<TypeId> {
        let spec = self.types.resolve_space_binder_spec(space).cloned()?;
        if spec.op != radix_syntax::SpaceBinderOp::Product || !self.host_bound_space_supported() {
            self.typecheck_call_arg_exprs(args);
            self.error_id(
                SemanticErrorKind::TypeMismatch,
                radix_diagnostics::DiagnosticId::SpaceBinderLiveUnsupported,
                span,
            );
            return Some(self.error_type);
        }
        if self.reject_explicit_type_args_on_dynamic_callee(
            explicit_type_args,
            args,
            span,
            radix_diagnostics::DiagnosticId::CalleeTypeArgsUnsupported,
        ) {
            return Some(self.error_type);
        }
        let domain_ty = self.types.point(spec.domain.clone());
        let unit = self.types.primitive(Primitive::Void);
        let sig = FuncSig {
            type_params: Vec::new(),
            params: vec![ParamType {
                ty: domain_ty,
                mode: SemanticParamMode::Owned,
                optional: false,
                sponte: false,
            }],
            ret: unit,
            err: None,
            is_async: false,
            is_generator: false,
            is_capturing: false,
            is_pure: true,
            is_readonly: true,
            is_static: false,
        };
        let checked = self.check_instantiated_call_marked(&sig, &[], args, span, None, None);
        if checked == self.error_type || args.len() != 1 {
            return Some(self.error_type);
        }
        let Some(body_fiber) = spec.body_fiber else {
            self.error_id(
                SemanticErrorKind::TypeMismatch,
                radix_diagnostics::DiagnosticId::SpaceBinderLiveUnsupported,
                span,
            );
            return Some(self.error_type);
        };
        match body_fiber {
            radix_types::SpaceBinderFiber::Constant(fiber_ref) => Some(self.types.point(fiber_ref)),
            radix_types::SpaceBinderFiber::ConstantDomain {
                root_def_id,
                generic_args,
                domain,
            } => {
                let app_span = (span.start, span.end);
                self.types.register_space_application(
                    app_span,
                    radix_types::SpaceApplicationWitness {
                        root_def_id,
                        generic_args,
                        value_args: Vec::new(),
                        dependent_value_args: Vec::new(),
                        constant_domain: Some(domain),
                    },
                );
                Some(self.types.point(radix_types::SpaceRef::Apply {
                    base: Box::new(radix_types::SpaceRef::Named(root_def_id)),
                    span: app_span,
                }))
            }
            radix_types::SpaceBinderFiber::Family {
                root_def_id,
                generic_args,
                binder_param_index,
                ..
            } => {
                let arg_expr = &args[0].expr;
                let HirExpressionKind::Path(arg_def) = arg_expr.kind else {
                    self.error_id(
                        SemanticErrorKind::TypeMismatch,
                        radix_diagnostics::DiagnosticId::SpaceFamilyWitnessMismatch,
                        arg_expr.span,
                    );
                    return Some(self.error_type);
                };
                let Some(binding) = self.lookup_binding(arg_def) else {
                    self.error_id(
                        SemanticErrorKind::TypeMismatch,
                        radix_diagnostics::DiagnosticId::SpaceFamilyWitnessMismatch,
                        arg_expr.span,
                    );
                    return Some(self.error_type);
                };
                if binding.mutable {
                    self.error_id(
                        SemanticErrorKind::TypeMismatch,
                        radix_diagnostics::DiagnosticId::SpaceFamilyWitnessMismatch,
                        arg_expr.span,
                    );
                    return Some(self.error_type);
                }
                let app_span = (span.start, span.end);
                self.types.register_space_application(
                    app_span,
                    radix_types::SpaceApplicationWitness {
                        root_def_id,
                        generic_args,
                        value_args: vec![radix_types::SpaceWitnessArg {
                            def_id: arg_def,
                            ty: binding.ty,
                        }],
                        dependent_value_args: vec![binder_param_index],
                        constant_domain: None,
                    },
                );
                Some(self.types.point(radix_types::SpaceRef::Apply {
                    base: Box::new(radix_types::SpaceRef::Named(root_def_id)),
                    span: app_span,
                }))
            }
            radix_types::SpaceBinderFiber::Nested => {
                self.error_id(
                    SemanticErrorKind::TypeMismatch,
                    radix_diagnostics::DiagnosticId::SpaceBinderLiveUnsupported,
                    span,
                );
                Some(self.error_type)
            }
        }
    }

    /// Type a finite mapping or relation point as an application, without changing its HIR call form.
    fn check_mapping_point_call(
        &mut self,
        callee_ty: TypeId,
        explicit_type_args: &[TypeId],
        args: &mut [HirCallArg],
        span: radix_lexer::Span,
        expected: Option<TypeId>,
    ) -> Option<TypeId> {
        let carrier = self.value_carrier_type(callee_ty);
        let payload = self.types.peel_access_marker(carrier).1;
        let Type::Point(space) = self.types.get(payload).clone() else {
            return None;
        };
        if let Some(result) = self.check_section_point_call(&space, explicit_type_args, args, span)
        {
            return Some(result);
        }
        if let Some(result) =
            self.check_relation_point_call(&space, explicit_type_args, args, span, expected)
        {
            return Some(result);
        }
        if self.types.is_relation_ref(&space) {
            self.typecheck_call_arg_exprs(args);
            self.error_id(
                SemanticErrorKind::TypeMismatch,
                radix_diagnostics::DiagnosticId::SpaceRelationNotImplemented,
                span,
            );
            return Some(self.error_type);
        }
        let operands = match radix_types::space_mapping::mapping_operands(&space, self.types) {
            Ok(Some(operands)) => operands,
            Ok(None) => return None,
            Err(_) => {
                self.typecheck_call_arg_exprs(args);
                self.error_id(
                    SemanticErrorKind::TypeMismatch,
                    radix_diagnostics::DiagnosticId::SpaceMappingNotImplemented,
                    span,
                );
                return Some(self.error_type);
            }
        };
        if !operands.refinements.is_empty() {
            self.typecheck_call_arg_exprs(args);
            self.error_id(
                SemanticErrorKind::TypeMismatch,
                radix_diagnostics::DiagnosticId::SpaceMappingNotImplemented,
                span,
            );
            return Some(self.error_type);
        }
        self.types
            .sized_numeric(Primitive::Int, radix_types::NumericWidth::Inf);
        if self.reject_explicit_type_args_on_dynamic_callee(
            explicit_type_args,
            args,
            span,
            radix_diagnostics::DiagnosticId::CalleeTypeArgsUnsupported,
        ) {
            return Some(self.error_type);
        }
        let domain = self.types.point(operands.domain);
        let codomain = self.types.point(operands.codomain);
        let sig = FuncSig {
            type_params: Vec::new(),
            params: vec![ParamType {
                ty: domain,
                mode: SemanticParamMode::Owned,
                optional: false,
                sponte: false,
            }],
            ret: codomain,
            err: None,
            is_async: false,
            is_generator: false,
            is_capturing: false,
            is_pure: true,
            is_readonly: true,
            is_static: false,
        };
        Some(self.check_instantiated_call_marked(&sig, &[], args, span, expected, None))
    }

    /// Reject explicit type arguments when no declaration can supply generic parameter bindings.
    ///
    /// Returns `true` after appending the supplied issue and checking all argument expressions for
    /// recovery. An empty type-argument list returns `false` without checking the value arguments;
    /// the caller must then select the ordinary call path.
    pub(in crate::typecheck) fn reject_explicit_type_args_on_dynamic_callee(
        &mut self,
        explicit_type_args: &[TypeId],
        args: &mut [HirCallArg],
        span: radix_lexer::Span,
        issue: radix_diagnostics::DiagnosticId,
    ) -> bool {
        if explicit_type_args.is_empty() {
            return false;
        }
        self.invalid_operand_types(issue, span);
        self.typecheck_call_arg_exprs(args);
        true
    }

    /// Handle a resolved inference variable or `ignotum` callee without a known signature.
    ///
    /// Inference variables are constrained by a synthesized function type; `ignotum` preserves its
    /// escape type after visiting arguments. Both reject explicit type arguments with an error
    /// result. `None` means neither shape matched and leaves arguments for the caller to handle.
    fn check_dynamic_callee_call(
        &mut self,
        resolved: TypeId,
        explicit_type_args: &[TypeId],
        args: &mut [HirCallArg],
        span: radix_lexer::Span,
    ) -> Option<TypeId> {
        if self.is_infer(resolved) {
            if self.reject_explicit_type_args_on_dynamic_callee(
                explicit_type_args,
                args,
                span,
                radix_diagnostics::DiagnosticId::InferredCalleeTypeArgs,
            ) {
                return Some(self.error_type);
            }
            return Some(self.check_inferred_call(resolved, args, span));
        }

        if matches!(
            self.types.get(resolved),
            Type::Primitive(Primitive::Unknown)
        ) {
            if self.reject_explicit_type_args_on_dynamic_callee(
                explicit_type_args,
                args,
                span,
                radix_diagnostics::DiagnosticId::DynamicCalleeTypeArgs,
            ) {
                return Some(self.error_type);
            }
            self.typecheck_call_arg_exprs(args);
            return Some(self.types.primitive(Primitive::Unknown));
        }

        None
    }

    /// Check every argument without a parameter expectation, retaining child diagnostics.
    ///
    /// Used when dispatch cannot provide a trustworthy signature. Also rejects unresolved shifted
    /// tensor-edge expressions at the argument boundary. This mutates argument HIR and checker
    /// facts but does not validate names, spread syntax, access markers, or argument count.
    pub fn typecheck_call_arg_exprs(&mut self, args: &mut [HirCallArg]) {
        for arg in args {
            self.check_expr(&mut arg.expr);
            if self
                .tensor_policy
                .tensor_edge_policies
                .shifted_expressions
                .contains(&arg.expr.id)
            {
                self.invalid_operand_types(
                    radix_diagnostics::DiagnosticId::TensorEdgeViewRequiresResolution,
                    arg.span,
                );
            }
        }
    }

    /// Synthesize one owned, required parameter per argument, preserving source order.
    ///
    /// This inference-only path visits each expression once without a parameter expectation. It
    /// does not interpret written argument names, spreads, or access markers as declaration facts.
    fn typecheck_call_args_once(&mut self, args: &mut [HirCallArg]) -> Vec<ParamType> {
        args.iter_mut()
            .map(|arg| ParamType {
                ty: self.check_expr(&mut arg.expr),
                mode: SemanticParamMode::Owned,
                optional: false,
                sponte: false,
            })
            .collect()
    }

    /// Resolve a diagnostic method name, or use `"method"` when no interner is installed.
    fn method_display_name(&self, name: Symbol) -> String {
        self.interner.map_or_else(
            || "method".to_owned(),
            |interner| interner.resolve(name).to_owned(),
        )
    }

    /// Resolve a diagnostic member name, or use `"member"` when no interner is installed.
    ///
    /// `name` must belong to the checker's interner when one is present.
    pub fn member_display_name(&self, name: Symbol) -> String {
        self.interner.map_or_else(
            || "member".to_owned(),
            |interner| interner.resolve(name).to_owned(),
        )
    }

    /// Report target-specific `nondum` availability from interface method metadata.
    ///
    /// A matching gate checks all value arguments for recovery, appends an unavailable-method
    /// diagnostic with the optional reason, and returns `true`. No applicable gate returns `false`
    /// without visiting arguments. The caller supplies the diagnostic span and interner-local name.
    fn report_nondum_method_call(
        &mut self,
        name: Symbol,
        availability: &[radix_hir::HirAvailability],
        span: radix_lexer::Span,
        args: &mut [HirCallArg],
    ) -> bool {
        let Some(radix_hir::HirAvailability::NotYet { reason, .. }) =
            self.nondum_for_target(availability)
        else {
            return false;
        };
        self.typecheck_call_arg_exprs(args);
        let method_name = self.method_display_name(name);
        let reason = reason.and_then(|reason| {
            self.interner
                .map(|interner| interner.resolve(reason).to_owned())
        });
        self.unavailable_declaration(
            radix_diagnostics::DiagnosticId::NondumMethodForTarget,
            span,
            method_name,
            reason,
        );
        true
    }

    /// Append an unavailable-declaration diagnostic when the supplied gates cover this target.
    ///
    /// A gate with no target covers all targets. `name` is caller-supplied diagnostic text,
    /// possibly qualified with its namespace or owner. Returns `true` exactly when a diagnostic was
    /// appended; `false` leaves the stream unchanged. Does not check call arguments or alter the
    /// declaration.
    pub(super) fn report_unavailable_function(
        &mut self,
        gates: &[crate::file_interface::InterfaceUnavailable],
        name: impl Into<String>,
        span: radix_lexer::Span,
    ) -> bool {
        let Some(gate) = crate::file_interface::InterfaceUnavailable::applicable(gates, |target| {
            self.target_name_matches(target)
        }) else {
            return false;
        };
        let reason = gate.reason.clone();
        let mut error = SemanticError::from_id(
            radix_diagnostics::DiagnosticId::NondumFunctionForTarget,
            SemanticErrorKind::UnavailableDeclaration,
            span,
        )
        .with_arg("function", name);
        if let Some(reason) = reason {
            error = error.with_arg("reason", reason);
        }
        self.errors.push(error);
        true
    }

    /// Report target unavailability for a declared struct method as `Owner.method`.
    ///
    /// `receiver_ty` and `name` belong to the checker. Returns `true` when the owner's collected
    /// gates append a diagnostic through `report_unavailable_function`; missing struct identity,
    /// absent gates, or an available target returns `false`. Does not visit call arguments.
    pub(super) fn report_unavailable_method(
        &mut self,
        receiver_ty: TypeId,
        name: Symbol,
        span: radix_lexer::Span,
    ) -> bool {
        if self.callables.unavailable_methods.is_empty() {
            return false;
        }
        let Some(owner) = self.struct_def_from_type(receiver_ty) else {
            return false;
        };
        let Some(gates) = self
            .callables
            .unavailable_methods
            .get(&(owner, name))
            .cloned()
        else {
            return false;
        };
        let owner_name = self.resolver.get_symbol(owner).map_or_else(
            || "genus".to_owned(),
            |symbol| self.method_display_name(symbol.name),
        );
        let qualified = format!("{owner_name}.{}", self.method_display_name(name));
        self.report_unavailable_function(&gates, qualified, span)
    }

    /// Join namespace and member diagnostic spellings with a dot.
    ///
    /// Both symbols belong to the checker's interner; without one each component is `"method"`.
    /// This formats text only and does not perform namespace lookup.
    pub(super) fn qualified_function_name(&self, namespace: Symbol, member: Symbol) -> String {
        format!(
            "{}.{}",
            self.method_display_name(namespace),
            self.method_display_name(member)
        )
    }

    /// Report target unavailability for a local function or selective-import binding.
    ///
    /// `def_id` is resolved in the current resolver. Checker-collected function gates take
    /// precedence over resolver binding gates. Returns `true` exactly when a diagnostic is
    /// appended; an ungated, available, or unrecognized binding returns `false`. Arguments are not
    /// visited.
    pub(super) fn report_unavailable_path(
        &mut self,
        def_id: DefId,
        span: radix_lexer::Span,
    ) -> bool {
        if self.callables.unavailable_functions.is_empty()
            && !self.resolver.has_unavailable_bindings()
        {
            return false;
        }
        let Some(gates) = self
            .callables
            .unavailable_functions
            .get(&def_id)
            .cloned()
            .or_else(|| self.resolver.binding_unavailable(def_id).map(<[_]>::to_vec))
        else {
            return false;
        };
        let name = self.resolver.get_symbol(def_id).map_or_else(
            || "function".to_owned(),
            |symbol| self.method_display_name(symbol.name),
        );
        self.report_unavailable_function(&gates, name, span)
    }

    /// Build a provisional function signature from actual arguments for callee inference.
    ///
    /// Visits expressions once, using their synthesized types as owned, required parameters in
    /// argument order. The result has a fresh return inference variable, no declared generics or
    /// error channel, and neither async nor generator posture. It is a use-site constraint, not a
    /// source declaration; child diagnostics remain in the checker.
    pub fn build_call_signature(&mut self, args: &mut [HirCallArg]) -> FuncSig {
        let params = self.typecheck_call_args_once(args);
        FuncSig {
            type_params: Vec::new(),
            params,
            ret: self.fresh_infer(),
            err: None,
            is_async: false,
            is_generator: false,
            is_capturing: true,
            is_pure: false,
            is_readonly: false,
            is_static: false,
        }
    }

    /// Constrain an inferred callee from its arguments without a second argument traversal.
    ///
    /// The caller supplies an inference-shaped `callee_ty`. Known signatures instead use
    /// `check_call_args`. A unification failure appends a not-callable diagnostic, but the returned
    /// ID is still the provisional signature's return hole, not a success indicator.
    fn check_inferred_call(
        &mut self,
        callee_ty: TypeId,
        args: &mut [HirCallArg],
        span: radix_lexer::Span,
    ) -> TypeId {
        let sig = self.build_call_signature(args);
        let func_ty = self.types.function(sig.clone());
        self.unify_assign_issue(
            callee_ty,
            func_ty,
            span,
            radix_diagnostics::DiagnosticId::SemanticCalleeNotCallable,
        );
        sig.ret
    }

    /// Clone a function signature after following outer aliases and inference substitutions.
    ///
    /// The ID must belong to the checker's type table. `None` means the resolved outer type is not
    /// `Type::Func`: access/option wrappers and applied alias bodies are not expanded here. This
    /// probe does not instantiate generics or emit diagnostics; the clone's type IDs still refer
    /// to the same table.
    pub fn signature_from_type(&self, ty: TypeId) -> Option<FuncSig> {
        match self.types.get(self.resolve_inferred_type(ty)) {
            Type::Func(sig) => Some(sig.clone()),
            _ => None,
        }
    }
    /// Check a call whose callee type was obtained by an access operation elsewhere.
    ///
    /// `access.rs` uses this for optional and non-null call segments. The caller owns any nullable
    /// result wrapping. Known signatures instantiate generics and enforce argument markers without
    /// an expected result type; inference variables acquire provisional function types; `ignotum`
    /// returns `ignotum` unless explicit type arguments are supplied. Other types visit arguments,
    /// append a not-callable diagnostic, and return the shared error type.
    ///
    /// All IDs must belong to the checker. Diagnostics accumulate even when a non-error type is
    /// returned; this routine does not annotate a separate call expression. Unlike the final
    /// non-callable fallback in `check_call`, its fallback visits arguments for recovery.
    pub fn check_call_from_type(
        &mut self,
        callee_ty: TypeId,
        explicit_type_args: &[TypeId],
        args: &mut [HirCallArg],
        span: radix_lexer::Span,
    ) -> TypeId {
        let resolved = self.resolve_inferred_type(callee_ty);
        if let Some(result) =
            self.check_mapping_point_call(resolved, explicit_type_args, args, span, None)
        {
            return result;
        }
        if let Some(sig) = self.signature_from_type(resolved) {
            return self.check_instantiated_call_marked(
                &sig,
                explicit_type_args,
                args,
                span,
                None,
                None,
            );
        }

        if let Some(result) =
            self.check_dynamic_callee_call(resolved, explicit_type_args, args, span)
        {
            return result;
        }

        self.typecheck_call_arg_exprs(args);
        self.not_callable(
            radix_diagnostics::DiagnosticId::SemanticCalleeNotCallable012,
            span,
        );
        self.error_type
    }
    /// Probe the compatibility path that supplies all fixed parameters from one spread array.
    ///
    /// The caller decides whether this single argument is eligible for the probe. A non-spread
    /// argument returns `false` untouched. Otherwise the expression is checked without an expected
    /// type; only a resolved `Array` and a signature with no optional parameters select this path.
    /// Each parameter then receives the array's element type, without a static length check.
    /// Bounded/ranged arrays do not select this path. The caller's ordinary argument loop is
    /// bypassed on success, including its marker, mutable-scalar, and shape-position checks.
    ///
    /// `true` means the path was selected, even if element compatibility emitted diagnostics.
    /// `false` discards diagnostics from this probe so ordinary checking can report them once; it
    /// does not roll back expression annotations, inference substitutions, or other checker facts.
    pub fn check_spread_array_compat(&mut self, sig: &FuncSig, arg: &mut HirCallArg) -> bool {
        if !arg.spread {
            return false;
        }
        let errors_before = self.errors.len();
        let arg_ty = self.check_expr(&mut arg.expr);
        let resolved = self.resolve_inferred_type(arg_ty);
        let inner = match self.types.get(resolved) {
            Type::Array(inner) if !sig.params.iter().any(|param| param.optional) => *inner,
            _ => {
                // Ordinary parameter checking will revisit a declined spread probe. Keep its
                // diagnostics single without pretending that inference/HIR changes are rolled back.
                self.errors.truncate(errors_before);
                return false;
            }
        };
        for param in &sig.params {
            self.unify_assign_issue(
                inner,
                param.ty,
                arg.span,
                radix_diagnostics::DiagnosticId::SemanticArgumentTypeMismatch,
            );
        }
        true
    }
    /// Validate arity and paired argument types against an already prepared signature.
    ///
    /// Arguments pair with parameters by position; names label store sites rather than reorder
    /// arguments. Each paired expression is checked in its parameter's store context, allowing
    /// aggregates, closures, and empty literals to adopt its expected shape. Required parameters
    /// determine the minimum argument count; all parameters determine the maximum. The spread-array
    /// path may satisfy the whole signature. Diagnostics accumulate; no success value is returned.
    ///
    /// The caller must instantiate generic parameters first. This wrapper does not enforce written
    /// access or axis markers, nor diagnose user-function lifting specially. Excess arguments cause
    /// an arity diagnostic but are not visited by the paired-argument loop.
    pub fn check_call_args(
        &mut self,
        sig: &FuncSig,
        args: &mut [HirCallArg],
        span: radix_lexer::Span,
    ) {
        self.check_call_args_lifting(sig, args, span, false, false, None, &mut []);
    }

    /// Check arguments with optional marker checks and a scalar-function lifting diagnostic.
    ///
    /// The signature must already have call-site parameter types. `user_function` selects the
    /// special refusal for a numeric tensor/vector/matrix passed to a scalar numeric slot; `true`
    /// is returned only when that refusal replaces a mismatch, not for other argument errors.
    /// `markers` enables access-marker agreement. `axis = None` disables axis checks; a supplied
    /// slice gives declaration flags by parameter position, with missing entries treated as false.
    ///
    /// `generic.rs` supplies pre-instantiation types through `current_call_declared_params` so
    /// generic `copy` payloads are checked for duplicability at the concrete argument. Positions
    /// are installed temporarily in `current_shape_argument` for shape obligations and restored on
    /// every loop exit. Like `check_call_args`, this checks only arguments paired with parameters.
    /// Parameter `optional` controls arity, whereas `sponte` marks the store as an optional slot;
    /// these are distinct facts. A selected spread-array path bypasses this per-position work.
    pub(super) fn check_call_args_lifting(
        &mut self,
        sig: &FuncSig,
        args: &mut [HirCallArg],
        span: radix_lexer::Span,
        user_function: bool,
        markers: bool,
        axis: Option<&[bool]>,
        projection_evidence: &mut [super::projection_inference::ProjectionEvidence],
    ) -> bool {
        let mut lifted = false;
        let required = sig.params.iter().filter(|param| !param.optional).count();
        let spread_compat = args.len() == 1
            && sig.params.len() > 1
            && self.check_spread_array_compat(sig, &mut args[0]);
        if !spread_compat && (args.len() < required || args.len() > sig.params.len()) {
            self.wrong_arity(
                radix_diagnostics::DiagnosticId::WrongNumberOfArguments,
                span,
            );
        }
        if spread_compat {
            return false;
        }

        let mut mut_ref_targets_to_invalidate = Vec::new();
        for (argument, (arg, param)) in args.iter_mut().zip(sig.params.iter()).enumerate() {
            let (arg_lifted, invalidate_mut_ref) =
                self.with_shape_argument(crate::ordinal_u32(argument), |tc| {
                    // Positional and colon-labeled call arguments are policy stores.
                    let site = argument_site(arg.name)
                        .optional_slot(param.sponte)
                        .allow_checked_point_store(!tc.store_state.disallow_checked_point_store);
                    let errors_before = tc.errors.len();
                    if markers {
                        tc.check_call_marker(arg, param);
                    }
                    if let Some(axis) = axis {
                        let declared = axis.get(argument).copied().unwrap_or(false);
                        tc.check_axis_marker(arg, declared);
                    }
                    let arg_ty = tc.check_store_expr(&mut arg.expr, param.ty, site);
                    tc.capture_projection_evidence(projection_evidence, argument, arg_ty);
                    // A positional variant call is refused by name; the generic
                    // argument mismatch below would only repeat that refusal.
                    let variant_call_refused = tc.errors[errors_before..].iter().any(|error| {
                        error.is_error()
                            && error.diagnostic_id
                                == Some(radix_diagnostics::DiagnosticId::PositionalVariantConstructor)
                    });
                    let mut_ref_widens = !arg.spread
                        && matches!(param.mode, SemanticParamMode::MutRef)
                        && !tc.member_type_equals(arg_ty, param.ty);
                    if !arg.spread
                        && (matches!(param.mode, SemanticParamMode::MutRef)
                            || tc.types.is_mut_view(tc.resolve_inferred_type(param.ty)))
                    {
                        tc.check_place_write_modifiers(&arg.expr);
                    }
                    // A shifted tensor view must acquire an edge policy before it crosses an argument
                    // boundary. Its carrier type alone cannot establish that policy, so stop this
                    // argument's compatibility checks after reporting the missing resolution.
                    if tc.tensor_policy.tensor_edge_policies
                        .shifted_expressions
                        .contains(&arg.expr.id)
                    {
                        tc.invalid_operand_types(
                            radix_diagnostics::DiagnosticId::TensorEdgeViewRequiresResolution,
                            arg.span,
                        );
                        return (false, mut_ref_widens);
                    }
                    if user_function
                        && tc.errors.len() > errors_before
                        && tc
                            .expr_handoff
                            .last_synthesized_type
                            .is_some_and(|ty| tc.is_lifting_attempt(ty, param.ty))
                    {
                        tc.replace_mismatch_with_lift_issue(errors_before, arg.span);
                        return (true, mut_ref_widens);
                    }
                    if tc.types.is_ref_view(arg_ty)
                        && (matches!(
                            param.mode,
                            SemanticParamMode::MutRef | SemanticParamMode::Move
                        ) || tc.types.is_mut_or_own_view(param.ty))
                    {
                        tc.error_id(
                            SemanticErrorKind::ModeMismatch,
                            radix_diagnostics::DiagnosticId::RefToMutOrOwnPosition,
                            arg.span,
                        );
                    }
                    // A generic `copy T` parameter duplicates at entry with the
                    // concrete argument the caller echoed, so the argument decides;
                    // a concrete declared payload was refused at its declaration.
                    if matches!(
                        tc.types
                            .peel_access_marker(tc.resolve_inferred_type(param.ty))
                            .0,
                        Some(radix_types::AccessMarker::Copy)
                    ) && let Some(declared) = tc.current_call_declared_params.get(argument)
                    {
                        let declared_payload = tc
                            .types
                            .peel_access_marker(tc.resolve_inferred_type(*declared))
                            .1;
                        if tc.type_is_generic_carrier(declared_payload) {
                            let argument_payload = tc
                                .types
                                .peel_access_marker(tc.resolve_inferred_type(arg_ty))
                                .1;
                            tc.refuse_copy_of_nonduplicable(argument_payload, arg.span);
                        }
                    }
                    let errors_before_unify = tc.errors.len();
                    let bounded_ascii_text_refusal =
                        tc.errors[errors_before..].iter().any(|error| {
                            error.diagnostic_id
                                == Some(
                                    radix_diagnostics::DiagnosticId::BoundedAsciiRequiresExplicitTextConversion,
                                )
                        });
                    // A capturing closure cannot enter a capture-free callable
                    // slot. The argument check already refused that capture in its
                    // expected-type context, so the generic argument mismatch would
                    // only restate it on the same expression.
                    let capture_contract_refusal = capture_free_slot_refusal(tc, param.ty)
                        && tc.errors[errors_before..].iter().any(|error| {
                            error.is_error()
                                && error.span == arg.span
                                && error.diagnostic_id
                                    == Some(
                                        radix_diagnostics::DiagnosticId::ExpressionTypeMismatch,
                                    )
                        });
                    // A named text-slot or store-value refusal was already emitted while checking
                    // the argument in its expected-type context; do not add the generic argument
                    // mismatch as a cascade.
                    let store_value_refused = tc.resolve_inferred_type(arg_ty) == tc.error_type
                        && tc.errors[errors_before..].iter().any(|error| {
                            error.is_error()
                                && super::stmt::is_store_value_refusal(error.diagnostic_id)
                        });
                    if !bounded_ascii_text_refusal
                        && !capture_contract_refusal
                        && !variant_call_refused
                        && !store_value_refused
                    {
                        tc.unify_carrier_assign(
                            arg_ty,
                            param.ty,
                            arg.span,
                            radix_diagnostics::DiagnosticId::SemanticArgumentTypeMismatch,
                        );
                    }
                    // Only add the cell-exactness diagnostic once ordinary carrier compatibility holds;
                    // otherwise it would duplicate an already sufficient argument mismatch.
                    if tc.errors.len() == errors_before_unify {
                        tc.check_mut_scalar_argument_is_exact(param, arg_ty, arg.span);
                    }
                    (false, mut_ref_widens)
                });
            lifted |= arg_lifted;
            if invalidate_mut_ref {
                mut_ref_targets_to_invalidate.push(argument);
            }
        }
        for index in mut_ref_targets_to_invalidate {
            self.invalidate_assignment_target(&args[index].expr);
        }
        lifted
    }

    /// Require written argument access markers to agree with the parameter's access marker.
    ///
    /// `mut`, `own`, and `copy` require an exact echo; a read-only slot allows an optional `ref`.
    /// Spread arguments bypass the check. This reports marker errors, not type or place legality.
    fn check_call_marker(&mut self, arg: &HirCallArg, param: &ParamType) {
        use radix_hir::HirArgMarker as Written;
        use radix_types::AccessMarker as Declared;
        if arg.spread {
            return;
        }
        let declared = self
            .types
            .peel_access_marker(self.resolve_inferred_type(param.ty))
            .0;
        let required = match declared {
            Some(Declared::Mut) => Some(Written::Mut),
            Some(Declared::Own) => Some(Written::Own),
            Some(Declared::Copy) => Some(Written::Copy),
            Some(Declared::Ref) | None => None,
        };
        let issue = match (required, arg.marker) {
            (Some(_), None) => radix_diagnostics::DiagnosticId::CallMarkerMissing,
            (Some(need), Some(got)) if need != got => {
                radix_diagnostics::DiagnosticId::CallMarkerMismatch
            }
            (None, Some(Written::Mut | Written::Own | Written::Copy)) => {
                radix_diagnostics::DiagnosticId::CallMarkerOnReadOnly
            }
            _ => return,
        };
        let name = |marker: Option<Written>| match marker {
            Some(Written::Ref) => "ref",
            Some(Written::Mut) => "mut",
            Some(Written::Own) => "own",
            Some(Written::Copy) => "copy",
            Some(Written::Axis) => "axis",
            None => "none",
        };
        self.error_id_with_args(
            SemanticErrorKind::ModeMismatch,
            issue,
            arg.span,
            &[
                ("expected", name(required).to_owned()),
                ("found", name(arg.marker).to_owned()),
            ],
        );
    }

    /// Require a written `axis` marker exactly when the parameter is declared as an axis.
    ///
    /// `declared` comes from declaration or imported-interface metadata, not the parameter's
    /// integer type: forwarding an axis parameter must repeat the marker. Spread arguments bypass
    /// this check. A mismatch appends a mode diagnostic; matching markers have no side effects.
    pub(super) fn check_axis_marker(&mut self, arg: &HirCallArg, declared: bool) {
        if arg.spread {
            return;
        }
        let written = arg.marker == Some(radix_hir::HirArgMarker::Axis);
        let issue = match (declared, written) {
            (true, false) => radix_diagnostics::DiagnosticId::AxisMarkerRequired,
            (false, true) => radix_diagnostics::DiagnosticId::AxisMarkerUnexpected,
            _ => return,
        };
        self.error_id(SemanticErrorKind::ModeMismatch, issue, arg.span);
    }

    /// Reject scalar widening across a mutable parameter's borrowed cell boundary.
    ///
    /// A store through the parameter is checked against its declared type, not the caller's cell
    /// type. Allowing a narrower numeric cell (`u8`) at a wider `mut` parameter (`int`) would admit
    /// stores the cell cannot hold. After resolving aliases and access markers, scalar payloads
    /// therefore require type equality, not one-way assignability. Other modes and non-scalar
    /// parameters are left to ordinary carrier compatibility and subsequent access analyses.
    fn check_mut_scalar_argument_is_exact(
        &mut self,
        param: &ParamType,
        arg_ty: TypeId,
        span: radix_lexer::Span,
    ) {
        if !matches!(param.mode, SemanticParamMode::MutRef) {
            return;
        }
        let param_ty = self.peel_nominal_aliases(
            self.types
                .peel_access_marker(self.resolve_inferred_type(param.ty))
                .1,
        );
        if !self.types.is_scalar_for_access_marker(param_ty) {
            return;
        }
        let arg_ty = self.peel_nominal_aliases(
            self.types
                .peel_access_marker(self.resolve_inferred_type(arg_ty))
                .1,
        );
        if !self.types.equals(arg_ty, param_ty) {
            self.error_id(
                SemanticErrorKind::TypeMismatch,
                radix_diagnostics::DiagnosticId::MutArgumentTypeMismatch,
                span,
            );
        }
    }

    /// Recognize a numeric tensor/vector/matrix in a scalar numeric parameter slot.
    ///
    /// The argument's access marker and nominal aliases are peeled before checking its element
    /// family. This is a diagnostic classifier only; it neither constructs a lifted call nor checks
    /// that shapes or widths would support one.
    fn is_lifting_attempt(&self, arg_ty: TypeId, param_ty: TypeId) -> bool {
        if !self.is_numeric(param_ty) {
            return false;
        }
        let resolved = self.resolve_inferred_type(arg_ty);
        let (_, mut payload) = self.types.peel_access_marker(resolved);
        while let Type::Alias(_, inner) = self.types.get(payload) {
            payload = *inner;
        }
        match self.types.get(payload) {
            Type::Tensor(element, _) | Type::Vector(element, _) | Type::Matrix(element, _) => {
                self.is_tensor_numeric_element(*element)
            }
            _ => false,
        }
    }

    /// Swap the argument-mismatch cascade a lifting attempt just produced for
    /// the one structured diagnostic. Only the two mismatch issues the failed
    /// store check raises are dropped; any other error in the argument stays.
    fn replace_mismatch_with_lift_issue(&mut self, errors_before: usize, span: radix_lexer::Span) {
        let mut index = 0;
        self.errors.retain(|error| {
            let keep = index < errors_before
                || !matches!(
                    error.diagnostic_id,
                    Some(
                        radix_diagnostics::DiagnosticId::ExpressionTypeMismatch
                            | radix_diagnostics::DiagnosticId::SemanticArgumentTypeMismatch
                    )
                );
            index += 1;
            keep
        });
        self.invalid_operand_types(
            radix_diagnostics::DiagnosticId::TensorFunctionNotLifted,
            span,
        );
    }

    /// Check an imported namespace function before treating its receiver as a value.
    ///
    /// The HIR path identifies the nearest value binding, so a local parameter may shadow the
    /// import while its spelling still identifies a namespace export. Lookup uses that spelling
    /// and the canonical member name, preserving the imported signature and error channel.
    ///
    /// Returns `None` if the receiver is not a path or no exported signature is found. Otherwise
    /// returns the checked result, including the error type on target-unavailable calls. Imported
    /// tensor-edge requirements are cached in checker state; exported axis flags accompany the
    /// signature because the consumer has no local function declaration for those flags.
    fn check_namespace_function_call_from_path(
        &mut self,
        receiver: &HirExpression,
        name: radix_lexer::Symbol,
        explicit_type_args: &[TypeId],
        args: &mut [HirCallArg],
        expected: Option<TypeId>,
    ) -> Option<TypeId> {
        let HirExpressionKind::Path(module_def_id) = &receiver.kind else {
            return None;
        };
        let namespace = self.path_namespace_name(*module_def_id)?;
        // A local that shadows an import binding still owns the Path DefId. The
        // namespace spelling wins only when the receiver's own type has no
        // member of that spelling; a genuine method stays a method call and is
        // typed from the receiver, not from the imported signature.
        if !self.is_namespace_binding(*module_def_id)
            && let Some(ty) = receiver.ty.or_else(|| {
                self.lookup_binding(*module_def_id)
                    .map(|binding| binding.ty)
            })
            && self.type_has_genuine_member(ty, name, args.len())
        {
            return None;
        }
        let sig = self
            .resolver
            .namespace_file_function_canonical(namespace, name)
            .cloned()?;
        if self
            .resolver
            .namespace_file_is_field_walk_template_canonical(namespace, name)
        {
            if self
                .resolver
                .namespace_file_field_walk_template_canonical(namespace, name)
                .is_none()
            {
                self.error_id(
                    SemanticErrorKind::TypeMismatch,
                    radix_diagnostics::DiagnosticId::ForLoopCampiTemplateCallUnresolved,
                    receiver.span,
                );
                self.typecheck_call_arg_exprs(args);
                return Some(self.error_type);
            }
            self.tensor_policy
                .imported_field_walk_calls
                .push(ImportedFieldWalkCall {
                    call_span: receiver.span,
                    namespace,
                    member: name,
                    is_selective: false,
                });
        }
        if let Some(gates) = self
            .resolver
            .namespace_file_unavailable_canonical(namespace, name)
            .map(<[_]>::to_vec)
        {
            let qualified = self.qualified_function_name(namespace, name);
            if self.report_unavailable_function(&gates, qualified, receiver.span) {
                self.typecheck_call_arg_exprs(args);
                return Some(self.error_type);
            }
        }
        let imported_policy = self
            .resolver
            .namespace_file_tensor_edge_policy_requirements_canonical(namespace, name)
            .map(|(def_id, requirements)| (def_id, requirements.to_vec()));
        if let Some((def_id, requirements)) = &imported_policy {
            self.tensor_policy
                .tensor_edge_policy_imported_requirements
                .insert(*def_id, requirements.clone());
        }
        // The consumer has no local declaration carrying this function's axis flags, so the
        // exported interface must provide them alongside the signature.
        let imported_axis = self
            .resolver
            .namespace_file_axis_params_canonical(namespace, name)
            .map(<[_]>::to_vec);
        let ret = self.with_chorda_scalar_closure_context(name, |tc| {
            tc.check_user_function_call(
                &sig,
                explicit_type_args,
                args,
                receiver.span,
                expected,
                imported_policy.map(|(def_id, _)| def_id),
                imported_axis.as_deref(),
            )
        });
        self.validate_interval_bound_call_args(name, &sig, args);
        Some(ret)
    }

    /// Recover the spelling used for namespace lookup from a path's definition ID.
    ///
    /// Whether a path receiver's checked type declares a member with this spelling.
    ///
    /// Declared struct/interface methods, imported method identities, and compiler-owned
    /// receiver intrinsics all count. A shadowing local whose type has one of these keeps the
    /// member call; the namespace route is reserved for a receiver with no such member.
    pub(super) fn type_has_genuine_member(
        &self,
        ty: TypeId,
        name: Symbol,
        arg_count: usize,
    ) -> bool {
        let Some(interner) = self.interner else {
            return false;
        };
        if self.lookup_method_signature(ty, name).is_some()
            || radix_intrinsics::lookup_method_for_type_id(
                ty,
                self.types,
                interner.resolve(name),
                arg_count,
            )
            .is_some()
        {
            return true;
        }
        self.struct_def_from_type(ty)
            .or_else(|| self.interface_def_from_type(ty))
            .is_some_and(|def| {
                self.resolver
                    .imported_method_canonical_name(def, name)
                    .is_some()
            })
    }

    /// Resolver symbols take precedence; HIR-local shadowing bindings fall back to `binding_names`.
    /// `None` means neither table records a spelling. This does not itself prove that the name
    /// identifies an imported namespace.
    pub(super) fn path_namespace_name(
        &self,
        def_id: radix_hir::DefId,
    ) -> Option<radix_lexer::Symbol> {
        self.resolver
            .get_symbol(def_id)
            .map(|symbol| symbol.name)
            .or_else(|| self.binding_names.get(&def_id).copied())
    }

    /// Project a canonical intrinsic spelling into the active locale for ordinary dispatch.
    ///
    /// Returns the pack's surface spelling, or the canonical input when no pack is installed.
    /// Rewrites `name` only if that spelling already exists in the interner; does not intern it.
    /// The ordinary intrinsic checker is responsible for canonicalizing the accepted call again.
    fn intrinsic_surface_name(&self, canonical: &str, name: &mut Symbol) -> String {
        let surface = self
            .config
            .locale_pack
            .map_or(canonical, |pack| pack.intrinsic_surface(canonical));
        if let Some(interner) = self.interner
            && let Some(symbol) = interner.lookup(surface)
        {
            *name = symbol;
        }
        surface.to_owned()
    }

    /// Pass a sized non-decimal float expectation down to an unsized literal receiver chain.
    ///
    /// A `SameAsReceiver` float method returns the receiver's type, so a store's width must reach
    /// the literal before method dispatch rather than only constrain the result afterwards.
    /// Recursive same-receiver methods carry that context down a chain such as
    /// `(8.0).cbrt().abs()`. For postfix `ⅈ` (`__faber_glyph_imaginary`), a `Type::Complex(T)`
    /// expectation similarly passes `T` down to an unsized float literal receiver (`let cf32 w ←
    /// 2.0 ⅈ`) and `complex<T>` down to a nested imaginary literal chain (`let cf32 w ← (2.0 ⅈ)
    /// ⅈ`). Returns `None` for a missing expectation, an ineligible outer type, a decimal width,
    /// or a non-literal receiver chain.
    fn float_literal_receiver_expected(
        &mut self,
        receiver: &HirExpression,
        method_name: &str,
        expected: Option<TypeId>,
    ) -> Option<TypeId> {
        let expected = self.resolve_inferred_type(expected?);
        if method_name == super::complex::GLYPH_IMAGINARY_METHOD
            && let Some(component) = self.complex_component_of(expected)
        {
            let component = self.resolve_inferred_type(component);
            let Type::SizedNumeric(Primitive::Float, width) = *self.types.get(component) else {
                return None;
            };
            if width.is_decimal() {
                return None;
            }
            if self.is_unsized_float_literal_chain(receiver) {
                return Some(self.numeric_expected_type(component));
            }
            if self.is_unsized_imaginary_literal_chain(receiver) {
                return self.complex_peeled_of(expected);
            }
            return None;
        }
        let Type::SizedNumeric(Primitive::Float, width) = *self.types.get(expected) else {
            return None;
        };
        if width.is_decimal() || !self.is_unsized_float_literal_chain(receiver) {
            return None;
        }
        Some(self.numeric_expected_type(expected))
    }

    /// Recognize an unsized float literal chain rotated by one or more postfix `ⅈ` glyphs,
    /// optionally negated, so `let cf32 w ← (2.0 ⅈ) ⅈ` threads `cf32` to the inner `2.0 ⅈ`.
    fn is_unsized_imaginary_literal_chain(&mut self, expr: &HirExpression) -> bool {
        if let HirExpressionKind::Unary(radix_hir::HirUnOp::Neg, inner) = &expr.kind {
            return self.is_unsized_imaginary_literal_chain(inner);
        }
        if let HirExpressionKind::MethodCall(inner, name, type_args, args, _) = &expr.kind
            && type_args.is_empty()
            && args.is_empty()
            && self.method_display_name(*name) == super::complex::GLYPH_IMAGINARY_METHOD
        {
            return self.is_unsized_float_literal_chain(inner)
                || self.is_unsized_imaginary_literal_chain(inner);
        }
        false
    }

    /// Recognize a possibly negated float literal under only same-receiver float methods.
    ///
    /// The recursive method probe uses the active locale and argument count. It does not check
    /// explicit method type arguments, type the expressions, or prove the complete call valid;
    /// ordinary dispatch still performs those checks after width context reaches the literal.
    fn is_unsized_float_literal_chain(&mut self, expr: &HirExpression) -> bool {
        match &expr.kind {
            HirExpressionKind::MethodCall(inner, name, _, args, _) => {
                self.is_unsized_float_literal_chain(inner)
                    && super::intrinsics::is_float_same_as_receiver_method(self, *name, args.len())
            }
            _ => super::ops::numeric_literal_family(expr) == Some(Primitive::Float),
        }
    }

    /// Give a written extrema receiver the numeric context of its peer before dispatch.
    fn extremum_literal_receiver_expected(
        &mut self,
        receiver: &HirExpression,
        name: Symbol,
        args: &mut [HirCallArg],
        expected: Option<TypeId>,
    ) -> Option<TypeId> {
        let family = super::ops::numeric_literal_family(receiver)?;
        if args.len() != 1 {
            return None;
        }
        let interner = self.interner?;
        let raw = interner.resolve(name);
        let canonical = self
            .config
            .locale_pack
            .and_then(|pack| {
                pack.intrinsic_canonical(radix_intrinsics::IntrinsicReceiver::Numeric, raw)
            })
            .unwrap_or(raw);
        if !matches!(
            radix_intrinsics::IntrinsicId::from_canonical_key(canonical),
            Some(radix_intrinsics::IntrinsicId::Maximum | radix_intrinsics::IntrinsicId::Minimum)
        ) {
            return None;
        }
        let peer_family = super::ops::numeric_literal_family(&args[0].expr);
        if peer_family.is_some() {
            if let Some(hint) = expected.and_then(|ty| {
                self.literal_numeric_expected(receiver, Some(ty))
                    .or_else(|| {
                        let ty = self.resolve_inferred_type(ty);
                        (family == Primitive::Int
                            && self.numeric_shape(ty).is_some_and(|shape| {
                                shape.prim == Primitive::Float || shape.is_decimal()
                            }))
                        .then_some(self.numeric_expected_type(ty))
                    })
            }) {
                return Some(hint);
            }
            if family == Primitive::Float || peer_family == Some(Primitive::Int) {
                return None;
            }
        }
        let peer_ty = self.check_expr(&mut args[0].expr);
        self.expr_handoff.twin_probed_receiver = Some((args[0].expr.id, peer_ty));
        let peer_ty = self.resolve_inferred_type(peer_ty);
        self.numeric_shape(peer_ty)
            .map(|_| self.numeric_expected_type(peer_ty))
    }

    /// Dispatch method syntax, synthesizing its receiver and checking the selected call shape.
    ///
    /// Namespace exports are tried before value receivers. A lowered `Vacua` receiver may supply
    /// its claimed constructor type; other receivers are checked here, with a float-literal width
    /// expectation when applicable. Imported and locale-dependent names may rewrite `name` in HIR.
    ///
    /// Special conversation/tensor methods precede optional-receiver refusal and declared lookup.
    /// Declared or bound methods precede function-valued fields; union methods require an agreeing
    /// signature on every constituent. Compiler-owned receiver families have a closed intrinsic
    /// surface. Higher-order tensor methods may instead leave a fresh result hole for AIR analysis.
    /// Only `ignotum` keeps unknown receiver methods permissive, without explicit type arguments.
    ///
    /// `expected = None` supplies no result constraint. All IDs and symbols must match the checker;
    /// metadata and error-sink context must already be installed. Child HIR, inference and call
    /// facts, diagnostics, and possibly `pending_conversion` are updated. A non-error result can
    /// still accompany visibility, argument, or channel diagnostics. `expr.rs` records the
    /// enclosing call's type and conversion; this routine returns a type rather than certifying
    /// acceptance. Receiver and argument checking may canonicalize method names, so it must not be
    /// treated as an idempotent validation pass over already checked HIR.
    pub fn check_method_call(
        &mut self,
        receiver: &mut HirExpression,
        name: &mut Symbol,
        explicit_type_args: &mut [TypeId],
        args: &mut [HirCallArg],
        expected: Option<TypeId>,
    ) -> TypeId {
        let initial_method_name = self.method_display_name(*name);
        if let Some(op) = super::ops::InclusionOp::from_marker(&initial_method_name) {
            return self.check_inclusion_glyph(receiver, name, args, op);
        }
        if let Some(ret) = self.check_namespace_function_call_from_path(
            receiver,
            *name,
            explicit_type_args,
            args,
            expected,
        ) {
            return ret;
        }
        // Lowering seeds synthesized `crea` calls with the claimed tensor receiver type.
        // Rechecking the empty literal would instead constrain annotation shape holes to rank 0.
        let receiver_ty = if let Some(ty) = self.space_value_source_type(receiver) {
            receiver.ty = Some(ty);
            ty
        } else if self.is_bound_family_call_expr(receiver) {
            self.with_bound_space_source(|tc| tc.check_expr(receiver))
        } else if matches!(receiver.kind, HirExpressionKind::Empty)
            && let Some(claimed) = receiver.ty
        {
            claimed
        } else {
            let receiver_expected = self
                .extremum_literal_receiver_expected(receiver, *name, args, expected)
                .or_else(|| {
                    self.float_literal_receiver_expected(receiver, &initial_method_name, expected)
                });
            self.check_expr_with_expected(receiver, receiver_expected)
        };
        let receiver_payload = self
            .types
            .peel_access_marker(self.resolve_inferred_type(receiver_ty))
            .1;
        if let Type::Point(space_ref) = self.types.get(receiver_payload).clone()
            && let Some(domain) = self
                .types
                .resolve_space_ref_domain(&space_ref)
                .ok()
                .flatten()
                .or_else(|| self.types.space_ref_base_domain(&space_ref).cloned())
        {
            if let Some(method) = domain.method(*name) {
                let return_ty = method.return_ty;
                if self.reject_explicit_type_args_on_dynamic_callee(
                    explicit_type_args,
                    args,
                    receiver.span,
                    radix_diagnostics::DiagnosticId::MethodCallTypeArgs,
                ) {
                    return self.error_type;
                }
                if !args.is_empty() {
                    self.typecheck_call_arg_exprs(args);
                    let label = self.method_display_name(*name);
                    self.wrong_arity_with_arg(
                        radix_diagnostics::DiagnosticId::MethodAcceptsNoArguments,
                        receiver.span,
                        "method",
                        &label,
                    );
                    return self.error_type;
                }
                return return_ty;
            }
            if let Some(axis) = domain.axis(*name) {
                let axis_ty = axis.ty;
                if let Some(result) = self.check_mapping_point_call(
                    axis_ty,
                    explicit_type_args,
                    args,
                    receiver.span,
                    expected,
                ) {
                    return result;
                }
            }
        }
        if let Some(def_id) = self
            .struct_def_from_type(receiver_ty)
            .or_else(|| self.interface_def_from_type(receiver_ty))
        {
            if let Some(dep) = self.resolver.imported_method_deprecation(def_id, *name) {
                let method_span = self.current_member_name_span(receiver.span);
                self.emit_deprecated_spelling(
                    crate::locale::DeprecatedSpellingKind::LibraryMember,
                    &dep.alias,
                    &dep.replacement,
                    dep.retired,
                    method_span,
                );
            }
            if let Some(canonical_name) =
                self.resolver.imported_method_canonical_name(def_id, *name)
            {
                *name = canonical_name;
            }
        }
        if self.canonicalize_sermo_view_method(receiver_ty, name)
            || self.canonicalize_directional_view_method(receiver_ty, name, receiver.span)
        {
            // WHY: under a non-la pack the canonical Latin spelling of a
            // channel view method is a wrong-locale miss, the same compile
            // error an ordinary intrinsic gets (no Latin fallback).
            self.typecheck_call_arg_exprs(args);
            self.undefined_member(
                radix_diagnostics::DiagnosticId::UnknownMethod,
                receiver.span,
            );
            return self.error_type;
        }
        let method_name = self.method_display_name(*name);
        let method_name = if method_name.strip_prefix("__faber_glyph_round:").is_some() {
            // Keep the `__faber_glyph_round:` prefix on `*name` so downstream MIR/HIR
            // targets distinguish rounding glyphs from plain method spellings.
            method_name
        } else if method_name == super::tensor_index::GLYPH_TRANSPOSE_METHOD {
            if !explicit_type_args.is_empty() || !args.is_empty() {
                self.typecheck_call_arg_exprs(args);
                self.invalid_operand_types(
                    radix_diagnostics::DiagnosticId::GlyphTransposeSuffixTakesNoArguments,
                    receiver.span,
                );
                return self.error_type;
            }
            if let Some(issue) = super::tensor_index::glyph_transpose_rank_issue(self, receiver_ty)
            {
                let id = match issue {
                    super::tensor_index::ISSUE_GLYPH_TRANSPOSE_RANK_REQUIRED => {
                        radix_diagnostics::DiagnosticId::GlyphTransposeStaticRankRequired
                    }
                    super::tensor_index::ISSUE_GLYPH_TRANSPOSE_RANK1 => {
                        radix_diagnostics::DiagnosticId::GlyphTransposeRank1NoRowColumnDistinction
                    }
                    _ => radix_diagnostics::DiagnosticId::GlyphTransposeOperandsUnsupported,
                };
                self.invalid_operand_types(id, receiver.span);
                return self.error_type;
            }
            // The parser interns the canonical and English pack spellings
            // alongside the private glyph marker. Rewriting to the active
            // pack's surface lets the ordinary intrinsic checker perform its
            // locale mapping while every backend still receives `transpone`.
            self.intrinsic_surface_name(super::tensor_index::TENSOR_TRANSPONE, name)
        } else if method_name == super::complex::GLYPH_IMAGINARY_METHOD {
            return self.check_imaginary_glyph_call(
                receiver_ty,
                explicit_type_args,
                args,
                receiver.span,
            );
        } else {
            method_name
        };
        if let Some(result) = self.check_rational_method_call(
            receiver_ty,
            name,
            &method_name,
            explicit_type_args,
            args,
            receiver.span,
        ) {
            return result;
        }
        if self
            .tensor_policy
            .tensor_edge_policies
            .shifted_expressions
            .contains(&receiver.id)
        {
            let edge_intrinsic = self
                .config
                .locale_pack
                .and_then(|pack| {
                    pack.intrinsic_canonical(
                        radix_intrinsics::IntrinsicReceiver::Tensor,
                        &method_name,
                    )
                })
                .unwrap_or(&method_name);
            if !matches!(
                radix_intrinsics::IntrinsicId::from_canonical_key(edge_intrinsic),
                Some(radix_intrinsics::IntrinsicId::Edge | radix_intrinsics::IntrinsicId::Shift)
            ) {
                self.typecheck_call_arg_exprs(args);
                self.invalid_operand_types(
                    radix_diagnostics::DiagnosticId::TensorEdgeViewRequiresResolution,
                    receiver.span,
                );
                return self.error_type;
            }
        }
        if let Some(result) = self.check_directional_view_method(
            receiver_ty,
            &method_name,
            explicit_type_args,
            args,
            receiver.span,
        ) {
            return result;
        }
        if let Some(result) = self.check_sermo_resource_id(
            receiver_ty,
            &method_name,
            explicit_type_args,
            args,
            receiver.span,
        ) {
            return result;
        }
        if let Some(result) = self.check_sermo_close(
            receiver_ty,
            &method_name,
            explicit_type_args,
            args,
            receiver.span,
        ) {
            return result;
        }
        if let Some(result) = self.check_sermo_stream_view_method(
            receiver_ty,
            &method_name,
            explicit_type_args,
            args,
            receiver.span,
        ) {
            return result;
        }
        if let Some(result) = self.check_tensor_receiver_method_call(
            receiver,
            receiver_ty,
            name,
            &method_name,
            explicit_type_args,
            args,
            receiver.span,
        ) {
            return result;
        }
        if matches!(
            self.types.get(self.resolve_inferred_type(receiver_ty)),
            Type::Option(_)
        ) {
            self.typecheck_call_arg_exprs(args);
            self.undefined_member(
                radix_diagnostics::DiagnosticId::OptionalReceiverRequiresChain,
                receiver.span,
            );
            return self.error_type;
        }
        // Bound contracts expose a generic receiver's methods even without a concrete struct.
        if let Some(ret) = self.check_bound_method_call(receiver_ty, *name, args, receiver.span) {
            return ret;
        }
        if let Some(sig) = self.lookup_method_signature(receiver_ty, *name) {
            let sig = self.applied_method_signature(receiver_ty, sig);
            self.check_method_visibility(receiver_ty, *name, receiver.span);
            if self.report_unavailable_method(receiver_ty, *name, receiver.span) {
                self.typecheck_call_arg_exprs(args);
                return self.error_type;
            }
            if let Some(method) = self.lookup_interface_method_info(receiver_ty, *name) {
                let availability = method.availability.clone();
                let span = method.span;
                if self.report_nondum_method_call(*name, &availability, span, args) {
                    return self.error_type;
                }
            }
            // Interface methods carry axis flags in their method metadata rather than the
            // concrete method-definition map used by struct calls.
            let interface_method_axis = self
                .lookup_interface_method_info(receiver_ty, *name)
                .map(|method| method.axis.clone());
            let method_def = self
                .struct_def_from_type(receiver_ty)
                .and_then(|def| self.callables.method_defs.get(&(def, *name)).copied());
            let ret = self.with_chorda_scalar_closure_context(*name, |tc| {
                if let Some(method_def) = method_def {
                    tc.check_instantiated_method_call_for_callee(
                        method_def,
                        &sig,
                        explicit_type_args,
                        args,
                        receiver.span,
                        expected,
                    )
                } else {
                    tc.check_instantiated_call_marked(
                        &sig,
                        explicit_type_args,
                        args,
                        receiver.span,
                        expected,
                        interface_method_axis.as_deref(),
                    )
                }
            });
            self.validate_interval_bound_call_args(*name, &sig, args);
            return ret;
        }

        // A member callee normally names a method, but lowering preserves the
        // same MethodCall shape for a function-valued struct field. Probe the
        // field only after method lookup so an explicit method always wins.
        if let Some(field_ty) = self.lookup_field_type(receiver_ty, *name)
            && let Some(sig) = self.signature_from_type(field_ty)
        {
            self.check_field_visibility(receiver_ty, *name, MemberAccess::Read, receiver.span);
            return self.check_instantiated_call_marked(
                &sig,
                explicit_type_args,
                args,
                receiver.span,
                expected,
                None,
            );
        }

        // A union method needs one declared contract valid for every alternative. A missing
        // declaration and a conflicting signature are different errors, with different attribution.
        if let Some(members) = self.union_members_of(receiver_ty) {
            if let Some(sig) = self.union_common_method_signature(&members, *name) {
                self.check_method_visibility(receiver_ty, *name, receiver.span);
                for member in &members {
                    if self.report_unavailable_method(*member, *name, receiver.span) {
                        self.typecheck_call_arg_exprs(args);
                        return self.error_type;
                    }
                }
                let ret = self.with_chorda_scalar_closure_context(*name, |tc| {
                    tc.check_instantiated_call_marked(
                        &sig,
                        explicit_type_args,
                        args,
                        receiver.span,
                        expected,
                        None,
                    )
                });
                self.validate_interval_bound_call_args(*name, &sig, args);
                return ret;
            }
            self.typecheck_call_arg_exprs(args);
            let lacking = self.union_lacking_constituents(&members, *name);
            if lacking.is_empty() {
                // No declaration is missing, so show the contracts that prevent a common call.
                let detail = self.union_method_signature_detail(&members, *name);
                self.undefined_member_with_args(
                    radix_diagnostics::DiagnosticId::UnionMemberDiffers,
                    receiver.span,
                    &[
                        ("member", self.method_display_name(*name)),
                        ("detail", detail),
                    ],
                );
            } else {
                self.undefined_member_with_args(
                    radix_diagnostics::DiagnosticId::UnionMemberNotCommon,
                    receiver.span,
                    &[
                        ("member", self.method_display_name(*name)),
                        ("lacking", lacking.join(", ")),
                    ],
                );
            }
            return self.error_type;
        }

        let resolved_receiver_ty = self.resolve_inferred_type(receiver_ty);
        let (_, intrinsic_ty) = self.types.peel_access_marker(resolved_receiver_ty);
        // Intrinsic dispatch belongs to the builtin value carrier, not its alias wrapper;
        // aliases must not bypass a carrier's closed-method rejection policy.
        let receiver_carrier = self.value_carrier_type(intrinsic_ty);
        let resolved_receiver = self.types.get(receiver_carrier);
        let receiver_is_atomic = matches!(resolved_receiver, Type::Atomic(_));
        let tensor_higher_order_method = matches!(resolved_receiver, Type::Tensor(_, _))
            && crate::passes::shared::is_higher_order_method(&method_name);
        // Every receiver with an intrinsic family (scalar numerics, float policy
        // cells, list, map, set, text, queue, stack, tensor family) is a closed,
        // compiler-owned method surface: a registry miss is `unknown_method` here
        // rather than an inferred result that every emitter prints as a verbatim call.
        if super::intrinsics::receiver_supports_intrinsics(resolved_receiver)
            || super::intrinsics_word_bit::is_word_bit_rejected_receiver(resolved_receiver)
            || self.is_float_param_type(receiver_carrier)
            || self.is_integer_param_type(receiver_carrier)
            || self.is_point_param_type(receiver_carrier)
        {
            if let Some(result) = super::intrinsics::check_intrinsic_method_call(
                self,
                receiver,
                receiver_ty,
                name,
                explicit_type_args,
                args,
                expected,
                receiver.span,
            ) {
                return result;
            }
            self.typecheck_call_arg_exprs(args);
            if receiver_is_atomic {
                self.invalid_operand_types(
                    radix_diagnostics::DiagnosticId::UnsupportedAtomicMethod,
                    receiver.span,
                );
                return self.error_type;
            }
            if radix_intrinsics::is_atomic_operator_method(&method_name) {
                self.invalid_operand_types(
                    radix_diagnostics::DiagnosticId::AtomicMethodRequiresAtomicReceiver,
                    receiver.span,
                );
                return self.error_type;
            }
            if !tensor_higher_order_method {
                self.undefined_member(
                    radix_diagnostics::DiagnosticId::UnknownMethod,
                    receiver.span,
                );
                return self.error_type;
            }
            // Higher-order tensor callback/result typing belongs to the later AIR analyses,
            // not the ordinary receiver registry. Leave a result hole for that analysis.
            return self.fresh_infer();
        }

        if let HirExpressionKind::Path(module_def_id) = &receiver.kind {
            if let Some(ret) = self.check_namespace_function_call_from_path(
                receiver,
                *name,
                explicit_type_args,
                args,
                expected,
            ) {
                return ret;
            }
            // Compiler-owned tensor namespace methods (`concat`, `creata`, …) are not
            // `norma:tensor` file exports. Admit them before the missing-export rejection
            // so importing the bridge module does not hide the ruled intrinsic surface.
            if let Some(result) = self.check_tensor_namespace_method_call(
                *module_def_id,
                &method_name,
                explicit_type_args,
                args,
                receiver.span,
            ) {
                return result;
            }
            // Namespace identity and remaining constructor dispatch need resolver metadata, not
            // just the receiver's synthesized value type. Missing exports are diagnosed before
            // the later `ignotum` escape can make an absent namespace member appear callable.
            if let Some(namespace) = self
                .resolver
                .get_symbol(*module_def_id)
                .map(|symbol| symbol.name)
                && !self
                    .resolver
                    .namespace_exports_member_canonical(namespace, *name)
            {
                self.typecheck_call_arg_exprs(args);
                if let Some(issue) = self
                    .resolver
                    .namespace_member_rejection_issue(namespace, *name)
                {
                    self.errors.push(crate::passes::import_seam::diagnostic(
                        receiver.span,
                        issue,
                        &method_name,
                    ));
                } else if self.resolver.namespace_has_file_interface(namespace) {
                    self.undefined_member_with_args(
                        radix_diagnostics::DiagnosticId::NamespaceMissingExport,
                        receiver.span,
                        &[("member", method_name.clone())],
                    );
                } else {
                    self.undefined_member(
                        radix_diagnostics::DiagnosticId::UnknownMethod,
                        receiver.span,
                    );
                }
                return self.error_type;
            }
        }

        let resolved_receiver_ty = self.resolve_inferred_type(receiver_ty);
        if matches!(
            self.types.get(resolved_receiver_ty),
            Type::Primitive(Primitive::Unknown)
        ) {
            if self.reject_explicit_type_args_on_dynamic_callee(
                explicit_type_args,
                args,
                receiver.span,
                radix_diagnostics::DiagnosticId::DynamicReceiverMethodTypeArgs,
            ) {
                return self.error_type;
            }
            self.typecheck_call_arg_exprs(args);
            return self.types.primitive(Primitive::Unknown);
        }

        if self.interface_def_from_type(receiver_ty).is_some() {
            self.typecheck_call_arg_exprs(args);
            self.undefined_member(
                radix_diagnostics::DiagnosticId::UnknownMethod,
                receiver.span,
            );
            return self.error_type;
        }

        if self.reject_explicit_type_args_on_dynamic_callee(
            explicit_type_args,
            args,
            receiver.span,
            radix_diagnostics::DiagnosticId::MethodCallTypeArgs,
        ) {
            return self.error_type;
        }

        self.typecheck_call_arg_exprs(args);
        self.undefined_member(
            radix_diagnostics::DiagnosticId::UnknownMethod,
            receiver.span,
        );
        self.error_type
    }

    /// Type a catalogued conversation view constructor without executing stream operations.
    ///
    /// Non-conversation receivers and unknown catalog names return `None` before visiting
    /// arguments. Catalogued conversation methods take no value arguments. Typed conversations
    /// constrain or infer the payload through `check_typed_sermo_view`; bare conversations bind
    /// catalog generics and build a registered directional view type. Arity and registration
    /// refusals return `Some(error_type)`; payload instantiation may leave diagnostics alongside a
    /// constructed view. A catalog entry lacking its expected generic descriptor returns the error
    /// sentinel without a new diagnostic. A non-view return recipe declines with `None`, but only
    /// after the earlier argument and generic checks; that decline is not a rollback.
    fn check_sermo_stream_view_method(
        &mut self,
        receiver_ty: TypeId,
        method_name: &str,
        explicit_type_args: &[TypeId],
        args: &mut [HirCallArg],
        span: radix_lexer::Span,
    ) -> Option<TypeId> {
        if !self.is_sermo_receiver(receiver_ty) {
            return None;
        }
        let entry = radix_intrinsics::lookup_namespace_method_by_name("sermo", method_name)?;
        if super::intrinsics::check_intrinsic_lifecycle(self, entry.lifecycle, span) {
            self.typecheck_call_arg_exprs(args);
            return Some(self.error_type);
        }
        let method_label = entry.diagnostic_method.unwrap_or(entry.faber_name);
        if !args.is_empty() {
            self.typecheck_call_arg_exprs(args);
            self.wrong_arity_with_arg(
                radix_diagnostics::DiagnosticId::MethodAcceptsNoArguments,
                span,
                "method",
                method_label,
            );
            return Some(self.error_type);
        }
        if let Some(view_ty) =
            self.check_typed_sermo_view(receiver_ty, entry.return_kind, explicit_type_args, span)
        {
            return Some(view_ty);
        }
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
            return Some(self.error_type);
        }
        let type_params = super::intrinsics::interned_catalog_generics(self, entry.generic);
        let Some(param_name) = type_params.first().map(|param| param.name) else {
            return Some(self.error_type);
        };
        let ret = self.types.intern(Type::Param(param_name));
        let sig = FuncSig {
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
        let payload_ty =
            self.check_instantiated_call(&sig, explicit_type_args, &mut bind_args, span, None);
        let view_def = match entry.return_kind {
            radix_intrinsics::NamespaceReturnKind::ReceiveView => {
                crate::builtins::frame_types::tuus_def_id(self.resolver)
            }
            radix_intrinsics::NamespaceReturnKind::SendView => {
                crate::builtins::frame_types::meus_def_id(self.resolver)
            }
            radix_intrinsics::NamespaceReturnKind::GenericType => return None,
        };
        let Some(view_def) = view_def else {
            self.missing_type_annotation(
                radix_diagnostics::DiagnosticId::DirectionalViewTypeNotRegistered,
                span,
            );
            return Some(self.error_type);
        };
        Some(
            crate::builtins::frame_types::directional_view_payload_type_id(
                self.types, view_def, payload_ty,
            ),
        )
    }

    /// Check the fixed method surface on a recognized send or receive view.
    ///
    /// `None` declines non-view receivers or unknown method names; recognized views reject all
    /// explicit method type arguments before name dispatch. Send `sink` checks a move parameter
    /// against the payload, while a closed send view refuses it. Receive `accipe` returns
    /// `scrinium<payload> ∪ nihil`, `cursor` returns a cursor of frames, and `exhauri` returns the
    /// payload. Completion methods return registered status, falling back to `ignotum` if status
    /// is unavailable. Missing frame registration returns `Some(error_type)` with a diagnostic.
    /// Zero-argument methods reject supplied arguments the same way; `sink` uses ordinary signature
    /// recovery and may retain `vacuum` with errors. A recognized receiver may intern status/unit
    /// types even when the method name ultimately declines.
    fn check_directional_view_method(
        &mut self,
        receiver_ty: TypeId,
        method_name: &str,
        explicit_type_args: &[TypeId],
        args: &mut [HirCallArg],
        span: radix_lexer::Span,
    ) -> Option<TypeId> {
        let (view_kind, payload_ty) = self.directional_view_payload(receiver_ty)?;
        if !explicit_type_args.is_empty() {
            self.invalid_operand_types(
                radix_diagnostics::DiagnosticId::DirectionalViewMethodTypeArgs,
                span,
            );
            self.typecheck_call_arg_exprs(args);
            return Some(self.error_type);
        }

        let status_ty = crate::builtins::frame_types::status_type_id(self.types, self.resolver)
            .unwrap_or_else(|| self.types.primitive(Primitive::Unknown));
        let vacuum_ty = self.types.primitive(Primitive::Void);
        let nihil = self.types.primitive(Primitive::None);

        match (
            view_kind,
            radix_intrinsics::IntrinsicId::from_canonical_key(method_name),
            method_name,
        ) {
            (DirectionalViewKind::Meus, _, "sink") if self.is_closed_meus(receiver_ty) => {
                self.typecheck_call_arg_exprs(args);
                self.error_id(
                    SemanticErrorKind::TypeMismatch,
                    radix_diagnostics::DiagnosticId::AnswerHandlerSendClosed,
                    span,
                );
                Some(self.error_type)
            }
            (DirectionalViewKind::Meus, _, "sink") => {
                super::intrinsic_arg_markers::normalize_intrinsic_call_arg_markers(self, args);
                Some(self.check_known_method_args(
                    args,
                    vec![ParamType {
                        ty: payload_ty,
                        mode: SemanticParamMode::Move,
                        optional: false,
                        sponte: false,
                    }],
                    vacuum_ty,
                    span,
                ))
            }
            (DirectionalViewKind::Meus, _, "flush") => {
                if self.reject_view_method_args(args, span, "meus.flush") {
                    return Some(self.error_type);
                }
                Some(vacuum_ty)
            }
            (DirectionalViewKind::Meus, Some(radix_intrinsics::IntrinsicId::Finish), _) => {
                if self.reject_view_method_args(args, span, "meus.fini") {
                    return Some(self.error_type);
                }
                Some(status_ty)
            }
            (DirectionalViewKind::Tuus, Some(radix_intrinsics::IntrinsicId::Get), _) => {
                if self.reject_view_method_args(args, span, "tuus.accipe") {
                    return Some(self.error_type);
                }
                let Some(scrinium_def) =
                    crate::builtins::frame_types::scrinium_def_id(self.resolver)
                else {
                    self.missing_type_annotation(
                        radix_diagnostics::DiagnosticId::ScriniumTypeNotRegistered,
                        span,
                    );
                    return Some(self.error_type);
                };
                let frame_ty = crate::builtins::frame_types::scrinium_payload_type_id(
                    self.types,
                    scrinium_def,
                    payload_ty,
                );
                Some(self.types.intern(Type::Union(vec![frame_ty, nihil])))
            }
            (DirectionalViewKind::Tuus, Some(radix_intrinsics::IntrinsicId::Iterator), _) => {
                if self.reject_view_method_args(args, span, "tuus.cursor") {
                    return Some(self.error_type);
                }
                let Some(scrinium_def) =
                    crate::builtins::frame_types::scrinium_def_id(self.resolver)
                else {
                    self.missing_type_annotation(
                        radix_diagnostics::DiagnosticId::ScriniumTypeNotRegistered,
                        span,
                    );
                    return Some(self.error_type);
                };
                let frame_ty = crate::builtins::frame_types::scrinium_payload_type_id(
                    self.types,
                    scrinium_def,
                    payload_ty,
                );
                Some(self.types.cursor(frame_ty))
            }
            (DirectionalViewKind::Tuus, Some(radix_intrinsics::IntrinsicId::Drain), _) => {
                if self.reject_view_method_args(args, span, "tuus.exhauri") {
                    return Some(self.error_type);
                }
                Some(payload_ty)
            }
            (DirectionalViewKind::Tuus, Some(radix_intrinsics::IntrinsicId::Finish), _) => {
                if self.reject_view_method_args(args, span, "tuus.fini") {
                    return Some(self.error_type);
                }
                Some(status_ty)
            }
            _ => None,
        }
    }

    /// Reject supplied value arguments on a zero-argument directional view method.
    ///
    /// An empty slice returns `false` without work. Otherwise checks the expressions for recovery,
    /// reports `method_accepts_no_arguments`, and returns `true` so the caller returns the error
    /// type.
    fn reject_view_method_args(
        &mut self,
        args: &mut [HirCallArg],
        span: radix_lexer::Span,
        method: &str,
    ) -> bool {
        if args.is_empty() {
            return false;
        }
        self.typecheck_call_arg_exprs(args);
        self.wrong_arity_with_arg(
            radix_diagnostics::DiagnosticId::MethodAcceptsNoArguments,
            span,
            "method",
            method,
        );
        true
    }

    /// Recognize an applied registered directional view and extract its payload type.
    ///
    /// Follows outer aliases and inference substitutions, then requires an applied struct base,
    /// one or two arguments, and a type argument first. It does not normalize the base or payload
    /// IDs or strip an access wrapper. The optional second argument permits the closed-send marker
    /// but is not validated here. `None` declines other representations or missing view
    /// registration; no diagnostics or type-table mutations occur.
    fn directional_view_payload(
        &self,
        receiver_ty: TypeId,
    ) -> Option<(DirectionalViewKind, TypeId)> {
        let resolved = self.resolve_inferred_type(receiver_ty);
        let Type::Applied(base, args) = self.types.get(resolved) else {
            return None;
        };
        // A second argument is the typecheck-only closed-`meus` marker.
        if args.is_empty() || args.len() > 2 {
            return None;
        }
        let Type::Struct(def_id) = self.types.get(*base) else {
            return None;
        };
        let radix_types::AppliedArg::Type(payload) = args[0] else {
            return None;
        };
        if Some(*def_id) == crate::builtins::frame_types::meus_def_id(self.resolver) {
            return Some((DirectionalViewKind::Meus, payload));
        }
        if Some(*def_id) == crate::builtins::frame_types::tuus_def_id(self.resolver) {
            return Some((DirectionalViewKind::Tuus, payload));
        }
        None
    }

    /// Rewrite a conversation view method's locale spelling to its canonical Latin symbol.
    ///
    /// View constructors share the pack's directional-view type spellings. A recognized spelling
    /// rewrites `name` only if its canonical symbol is already interned. Returns `true` for a
    /// canonical Latin name rejected by a non-Latin pack with a different surface spelling; the
    /// caller reports `unknown_method`. Missing pack/interner, non-conversation receivers, and
    /// unrelated names return `false` without a wrong-locale diagnostic.
    fn canonicalize_sermo_view_method(&self, receiver_ty: TypeId, name: &mut Symbol) -> bool {
        let (Some(pack), Some(interner)) = (self.config.locale_pack, self.interner) else {
            return false;
        };
        if !self.is_sermo_receiver(receiver_ty) {
            return false;
        }
        let spelling = interner.resolve(*name);
        if let Some(crate::locale::TypeBindingKind::Frame(
            view @ (crate::locale::FrameTypeKind::Meus | crate::locale::FrameTypeKind::Tuus),
        )) = pack.type_binding_kind(spelling)
        {
            if let Some(canonical) = interner.lookup(view.latin()) {
                *name = canonical;
            }
            return false;
        }
        let Some(view @ (crate::locale::FrameTypeKind::Meus | crate::locale::FrameTypeKind::Tuus)) =
            crate::locale::FrameTypeKind::from_latin(spelling)
        else {
            return false;
        };
        pack.metadata.id != "la"
            && pack.type_surface(crate::locale::TypeBindingKind::Frame(view)) != view.latin()
    }

    /// Rewrite a directional view method's locale spelling to an interned canonical symbol.
    ///
    /// Missing pack/interner, Latin packs, and non-view receivers return `false`. Otherwise a
    /// mapped surface spelling is accepted and rewritten when its symbol exists. An unmapped
    /// spelling returns `true` when it names a canonical catalog entry for this view, letting the
    /// caller report a wrong-locale miss. `sink` is not a projected catalog row and passes through.
    fn canonicalize_directional_view_method(
        &mut self,
        receiver_ty: TypeId,
        name: &mut Symbol,
        fallback_span: radix_lexer::Span,
    ) -> bool {
        let (Some(pack), Some(interner)) = (self.config.locale_pack, self.interner) else {
            return false;
        };
        let Some((view, _)) = self.directional_view_payload(receiver_ty) else {
            return false;
        };
        let view = match view {
            DirectionalViewKind::Meus => radix_intrinsics::SermoViewKind::Send,
            DirectionalViewKind::Tuus => radix_intrinsics::SermoViewKind::Receive,
        };
        let spelling = interner.resolve(*name);
        if pack.metadata.id != "la"
            && let Some(canonical) = pack.sermo_view_method_canonical(view, spelling)
            && let Some(symbol) = interner.lookup(canonical)
        {
            *name = symbol;
            return false;
        }
        if let Some(matched) = pack.deprecated_sermo_view_method(view, spelling)
            && let Some(symbol) = interner.lookup(matched.key)
        {
            let alias = matched.alias.to_owned();
            let replacement = matched.replacement.to_owned();
            let retired = matched.retired;
            *name = symbol;
            let method_span = self.current_member_name_span(fallback_span);
            self.emit_deprecated_spelling(
                crate::locale::DeprecatedSpellingKind::Intrinsic,
                &alias,
                &replacement,
                retired,
                method_span,
            );
            return false;
        }
        if pack.metadata.id == "la" {
            return false;
        }
        radix_intrinsics::SERMO_VIEW_METHODS
            .iter()
            .any(|entry| entry.view == view && entry.faber_name == spelling)
    }

    /// Build a directional view whose payload comes from a typed conversation's opener or reply.
    ///
    /// For `sermo<O, R>`, send uses `O` and receive uses `R`. The helper in `sermo_route.rs` checks
    /// an explicit payload or infers an omitted one; send views are marked closed to further
    /// handler sends. `None` declines non-view return kinds, bare conversations, or a type-argument
    /// list the payload helper does not handle. `Some(error_type)` preserves a payload mismatch or
    /// reports missing directional-view registration.
    fn check_typed_sermo_view(
        &mut self,
        receiver_ty: TypeId,
        return_kind: radix_intrinsics::NamespaceReturnKind,
        explicit_type_args: &[TypeId],
        span: radix_lexer::Span,
    ) -> Option<TypeId> {
        let view = match return_kind {
            radix_intrinsics::NamespaceReturnKind::ReceiveView => {
                super::channel_route::ChannelSide::Reply
            }
            radix_intrinsics::NamespaceReturnKind::SendView => {
                super::channel_route::ChannelSide::Opener
            }
            radix_intrinsics::NamespaceReturnKind::GenericType => return None,
        };
        let payload = self.typed_sermo_view_payload(receiver_ty, view, explicit_type_args, span)?;
        if payload == self.error_type {
            return Some(self.error_type);
        }
        let view_def = match view {
            super::channel_route::ChannelSide::Reply => {
                crate::builtins::frame_types::tuus_def_id(self.resolver)
            }
            super::channel_route::ChannelSide::Opener => {
                crate::builtins::frame_types::meus_def_id(self.resolver)
            }
        };
        let Some(view_def) = view_def else {
            self.missing_type_annotation(
                radix_diagnostics::DiagnosticId::DirectionalViewTypeNotRegistered,
                span,
            );
            return Some(self.error_type);
        };
        Some(match view {
            super::channel_route::ChannelSide::Reply => {
                crate::builtins::frame_types::directional_view_payload_type_id(
                    self.types, view_def, payload,
                )
            }
            super::channel_route::ChannelSide::Opener => {
                crate::builtins::frame_types::closed_meus_type_id(self.types, view_def, payload)
            }
        })
    }

    /// Whether the resolver's registered conversation type recognizes this bare or typed receiver.
    ///
    /// Delegates representation and payload validation to `sermo_shape`; missing registration or
    /// an unrecognized shape returns `false`. No view construction or diagnostics occur here.
    fn is_sermo_receiver(&self, receiver_ty: TypeId) -> bool {
        self.sermo_shape(receiver_ty).is_some()
    }

    /// Check an intrinsic method against supplied, receiver-derived parameter and return types.
    ///
    /// Builds a synchronous, non-generator signature with no generics or error channel and
    /// delegates to `check_rigid_method_call`. Shape terms remain rigid enclosing-body terms rather
    /// than callee parameters to infer. All type IDs must belong to the checker; parameter modes
    /// and optionality are retained, but written access/axis markers are not enforced by this path.
    /// Returns the resolved result type or recovery type while appending argument diagnostics.
    pub fn check_known_method_args(
        &mut self,
        args: &mut [HirCallArg],
        params: Vec<ParamType>,
        ret: TypeId,
        span: radix_lexer::Span,
    ) -> TypeId {
        let sig = FuncSig {
            type_params: Vec::new(),
            params,
            ret,
            err: None,
            is_async: false,
            is_generator: false,
            is_capturing: false,
            is_pure: false,
            is_readonly: false,
            is_static: false,
        };
        self.check_rigid_method_call(&sig, args, span)
    }

    /// Check direct call syntax, including variant constructors and optional-chain methods.
    ///
    /// The callee is resolved HIR, but need not already be typed. `expected` constrains known call
    /// results or supplies same-base constructor witnesses; `None` leaves those constraints absent.
    /// Path calls use declaration identities for generic and tensor-edge facts. GPU builtin reads
    /// have separate arity/device checks. Variant calls substitute parent enum witnesses into field
    /// types and return the bare or applied parent enum; named fields are matched by name.
    ///
    /// Optional-chain method calls wrap the result unless it is already optional. Other callee
    /// expressions synthesize a type, then use known-function or inferred/`ignotum` dispatch.
    /// Literal template restrictions and direct namespace calls are rejected before that escape
    /// path.
    ///
    /// All IDs belong to the checker. Diagnostics accumulate, child HIR and inference/call facts
    /// may change, and registered error-channel conversions may set `pending_conversion` for the
    /// caller. The enclosing expression dispatcher owns call-keyed shape context and consumes that
    /// conversion slot; it also annotates the call's own result type. Direct path dispatch need not
    /// fill `callee.ty`, while the optional-method fast path writes its wrapped result there.
    /// A returned non-error type is not proof of success. The final concrete non-callable fallback
    /// reports the callee error without traversing its argument expressions.
    pub fn check_call(
        &mut self,
        callee: &mut HirExpression,
        explicit_type_args: &[TypeId],
        args: &mut [HirCallArg],
        expected: Option<TypeId>,
    ) -> TypeId {
        if let Some(issue) =
            literal_template_rejection_issue(&callee.kind, !explicit_type_args.is_empty())
        {
            self.invalid_operand_types(issue, callee.span);
            self.typecheck_call_arg_exprs(args);
            return self.error_type;
        }

        if let Some(ty) =
            self.check_optional_chain_method_call(callee, explicit_type_args, args, expected)
        {
            return ty;
        }

        if let HirExpressionKind::Path(def_id) = callee.kind {
            let mut site = CallSite {
                explicit_type_args,
                args,
                span: callee.span,
                expected,
            };
            if let Some(ty) = self.check_path_call(def_id, &mut site) {
                return ty;
            }
        }

        let callee_ty = self.check_expr(callee);
        let resolved = self.resolve_inferred_type(callee_ty);
        if let Some(result) =
            self.check_mapping_point_call(resolved, explicit_type_args, args, callee.span, expected)
        {
            return result;
        }
        if let Some(sig) = self.signature_from_type(resolved) {
            return self.check_instantiated_call_marked(
                &sig,
                explicit_type_args,
                args,
                callee.span,
                expected,
                None,
            );
        }

        if let Some(result) =
            self.check_dynamic_callee_call(resolved, explicit_type_args, args, callee.span)
        {
            return result;
        }

        self.not_callable(
            radix_diagnostics::DiagnosticId::SemanticCalleeNotCallable012,
            callee.span,
        );
        self.error_type
    }

    /// Check a call whose callee is an optional-chain member (`a?.method(...)`).
    ///
    /// A declared method on the nullable object's inner type is a valid callee and keeps the call
    /// result option-wrapped, writing that wrapped type to `callee.ty`. A miss on method lookup
    /// returns `None` so field access and ordinary callee diagnostics stay unchanged.
    fn check_optional_chain_method_call(
        &mut self,
        callee: &mut HirExpression,
        explicit_type_args: &[TypeId],
        args: &mut [HirCallArg],
        expected: Option<TypeId>,
    ) -> Option<TypeId> {
        let HirExpressionKind::OptionalChain(object, radix_hir::HirOptionalChainKind::Member(name)) =
            &mut callee.kind
        else {
            return None;
        };
        let object_ty = self.check_expr(object);
        let inner_ty = match self.types.get(self.resolve_inferred_type(object_ty)) {
            Type::Option(inner) => *inner,
            _ => object_ty,
        };
        if let Some(def_id) = self
            .struct_def_from_type(inner_ty)
            .or_else(|| self.interface_def_from_type(inner_ty))
        {
            if let Some(canonical_name) =
                self.resolver.imported_method_canonical_name(def_id, *name)
            {
                *name = canonical_name;
            }
        }
        let name = *name;
        let sig = self.lookup_method_signature(inner_ty, name)?;
        let sig = self.applied_method_signature(inner_ty, sig);
        self.check_method_visibility(inner_ty, name, callee.span);
        if self.report_unavailable_method(inner_ty, name, callee.span) {
            self.typecheck_call_arg_exprs(args);
            return Some(self.error_type);
        }
        let method_def = self
            .struct_def_from_type(inner_ty)
            .and_then(|def| self.callables.method_defs.get(&(def, name)).copied());
        let ret = if let Some(method_def) = method_def {
            self.check_instantiated_method_call_for_callee(
                method_def,
                &sig,
                explicit_type_args,
                args,
                callee.span,
                expected,
            )
        } else {
            self.check_instantiated_call_marked(
                &sig,
                explicit_type_args,
                args,
                callee.span,
                expected,
                None,
            )
        };
        let wrapped = if matches!(
            self.types.get(self.resolve_inferred_type(ret)),
            Type::Option(_)
        ) {
            ret
        } else {
            self.types.option(ret)
        };
        callee.ty = Some(wrapped);
        Some(wrapped)
    }

    /// Dispatch a direct path callee (`foo(...)`) before falling back to value evaluation.
    ///
    /// Checks declaration-backed routes in priority order: GPU builtins, unavailability gates,
    /// declared functions, enum variant constructors, selective field-walk templates, and
    /// namespace bindings. Returns `None` when the path names an ordinary value binding.
    fn check_path_call(&mut self, def_id: DefId, site: &mut CallSite<'_>) -> Option<TypeId> {
        if self.resolver.gpu_builtin(def_id).is_some() {
            return Some(self.check_gpu_builtin_call(def_id, site));
        }

        if self.report_unavailable_path(def_id, site.span) {
            self.typecheck_call_arg_exprs(site.args);
            return Some(self.error_type);
        }

        if let Some(sig) = self.callables.functions.get(&def_id).cloned() {
            return Some(self.check_direct_function_call(def_id, &sig, site));
        }

        if let Some(parent) = self.variants.variant_parent.get(&def_id).copied() {
            return Some(self.check_variant_constructor_call(def_id, parent, site));
        }

        if let Some(error_ty) = self.check_selective_field_walk_call(def_id, site.args, site.span) {
            return Some(error_ty);
        }

        if let Some(ty) = self.check_bound_family_call(def_id, site) {
            return Some(ty);
        }

        // A module binding is a namespace, not a value (check_path reads
        // it as `ignotum` only so qualified lookup keeps progressing).
        // Without this refusal the ignotum call hatch admits the call and
        // lowering emits the package-provider fetch the backends refuse.
        if self.is_namespace_binding(def_id) {
            self.typecheck_call_arg_exprs(site.args);
            self.not_callable(
                radix_diagnostics::DiagnosticId::NamespaceNotCallable,
                site.span,
            );
            return Some(self.error_type);
        }

        None
    }

    /// Validate a GPU builtin read call (no type args, zero value args, device context only).
    fn check_gpu_builtin_call(&mut self, def_id: DefId, site: &mut CallSite<'_>) -> TypeId {
        if !site.explicit_type_args.is_empty() {
            self.invalid_operand_types(
                radix_diagnostics::DiagnosticId::GpuBuiltinTypeArgs,
                site.span,
            );
        }
        if !site.args.is_empty() {
            self.typecheck_call_arg_exprs(site.args);
            self.wrong_arity(
                radix_diagnostics::DiagnosticId::GpuBuiltinExpectsNoArguments,
                site.span,
            );
            return self.error_type;
        }
        if !self.body.posture.is_device_function() {
            self.invalid_operand_types(
                radix_diagnostics::DiagnosticId::GpuBuiltinDeviceFunctionRequired,
                site.span,
            );
            return self.error_type;
        }
        if let Some(symbol) = self.resolver.get_symbol(def_id)
            && let Some(Type::Func(sig)) = symbol.ty.as_ref().map(|ty| self.types.get(*ty))
        {
            return sig.ret;
        }
        // Builtin registration attaches a function signature. Retain a scalar fallback
        // for recovery if that metadata cannot be recovered, rather than stopping checking.
        self.types.sized_numeric(Primitive::Int, NumericWidth::U32)
    }

    /// Check a call to a directly declared function with symbol-keyed contextual checks.
    fn check_direct_function_call(
        &mut self,
        def_id: DefId,
        sig: &FuncSig,
        site: &mut CallSite<'_>,
    ) -> TypeId {
        let Some(name) = self.resolver.get_symbol(def_id).map(|symbol| symbol.name) else {
            return self.check_instantiated_call_for_callee(
                def_id,
                sig,
                site.explicit_type_args,
                site.args,
                site.span,
                site.expected,
            );
        };
        let ret = self.with_chorda_scalar_closure_context(name, |tc| {
            tc.check_instantiated_call_for_callee(
                def_id,
                sig,
                site.explicit_type_args,
                site.args,
                site.span,
                site.expected,
            )
        });
        self.validate_interval_bound_call_args(name, sig, site.args);
        ret
    }

    /// Check a braced enum variant construction (`finge Variant { field ← value }`),
    /// substituting parent witnesses into field types.
    ///
    /// Positional variant construction is retired. The expression dispatcher
    /// refuses a parenthesized call to a variant by its authored shape; an
    /// unnamed argument that reaches this route is the same retired
    /// construction and is refused here with `E1881`, whose help names the
    /// braced form.
    fn check_variant_constructor_call(
        &mut self,
        def_id: DefId,
        parent: DefId,
        site: &mut CallSite<'_>,
    ) -> TypeId {
        if site.args.iter().any(|arg| arg.name.is_none()) {
            self.invalid_operand_types(
                radix_diagnostics::DiagnosticId::PositionalVariantConstructor,
                site.span,
            );
            self.typecheck_call_arg_exprs(site.args);
            return self.error_type;
        }
        if !site.explicit_type_args.is_empty() && !self.nominal_is_generic(parent) {
            self.invalid_operand_types(
                radix_diagnostics::DiagnosticId::VariantConstructorTypeArgs,
                site.span,
            );
        }
        let (Some(fields), Some(field_names)) = (
            self.variants.variant_fields.get(&def_id).cloned(),
            self.variants.variant_field_names.get(&def_id).cloned(),
        ) else {
            self.error_id(
                SemanticErrorKind::VariableUndefined,
                radix_diagnostics::DiagnosticId::UnknownVariantFields,
                site.span,
            );
            self.typecheck_call_arg_exprs(site.args);
            return self.error_type;
        };
        if site.args.len() != fields.len() {
            self.wrong_arity(
                radix_diagnostics::DiagnosticId::WrongNumberOfArguments,
                site.span,
            );
        }
        // Payloads must see this construction's witnesses, not the enum declaration's
        // raw type parameters. The same witnesses form the resulting applied enum.
        let witnesses =
            self.constructor_witnesses(parent, site.explicit_type_args, site.expected, site.span);
        let mut vars: FxHashMap<Symbol, TypeId> = self
            .nominals
            .type_params_by_def
            .get(&parent)
            .map_or_default(|params| {
                params
                    .iter()
                    .copied()
                    .zip(witnesses.iter().copied())
                    .collect()
            });
        let field_types: Vec<TypeId> = fields
            .iter()
            .map(|field_ty| self.substitute_type_params(*field_ty, &mut vars, None))
            .collect();
        self.check_named_variant_args(site.args, &field_names, &field_types);
        if self.nominal_is_generic(parent) {
            let base = self.types.intern(Type::Enum(parent));
            let witnesses = witnesses
                .into_iter()
                .map(radix_types::AppliedArg::Type)
                .collect();
            self.types.intern(Type::Applied(base, witnesses))
        } else {
            self.types.intern(Type::Enum(parent))
        }
    }

    /// Check variant constructor arguments by declared field name.
    fn check_named_variant_args(
        &mut self,
        args: &mut [HirCallArg],
        field_names: &[Symbol],
        field_types: &[TypeId],
    ) {
        // Small payloads are cheaper to scan; wide payloads amortize this index
        // across their arguments. Keep the first declaration, like `position`.
        const INDEX_THRESHOLD: usize = 16;
        let field_index = (field_names.len() >= INDEX_THRESHOLD).then(|| {
            let mut index = FxHashMap::default();
            for (position, &name) in field_names.iter().enumerate() {
                index.entry(name).or_insert(position);
            }
            index
        });
        let mut seen = FxHashSet::default();
        for arg in args {
            let Some(name) = arg.name else {
                // Unreachable from source: the braced form always names its
                // fields and the constructor route refused unnamed arguments.
                self.check_expr(&mut arg.expr);
                continue;
            };
            if !seen.insert(name) {
                self.undefined_member(
                    radix_diagnostics::DiagnosticId::DuplicateVariantField,
                    arg.span,
                );
            }
            let index = match &field_index {
                Some(index) => index.get(&name).copied(),
                None => field_names.iter().position(|field| *field == name),
            };
            let Some(index) = index else {
                self.check_expr(&mut arg.expr);
                self.undefined_member(
                    radix_diagnostics::DiagnosticId::UnknownVariantField,
                    arg.span,
                );
                continue;
            };
            if let Some(field_ty) = field_types.get(index).copied() {
                let site = StoreSite::new(HirStoreKind::Field).named(name);
                let site = if self.field_equals.contains(&arg.expr.id) {
                    site.construction_fact()
                } else {
                    site
                };
                let arg_ty = self.check_store_expr(&mut arg.expr, field_ty, site);
                self.reject_explicit_named_construction_field(
                    &arg.expr,
                    arg_ty,
                    Some(field_ty),
                    radix_diagnostics::DiagnosticId::BoundedBufferNamedPlace,
                );
                self.unify_assign_issue(
                    arg_ty,
                    field_ty,
                    arg.span,
                    radix_diagnostics::DiagnosticId::SemanticArgumentTypeMismatch,
                );
            }
        }
    }

    /// Validate and record a call through a selectively imported field-walk template binding.
    ///
    /// Returns `Some(self.error_type)` after visiting arguments if the imported template cannot be
    /// resolved. Otherwise records the call site when applicable and returns `None` so path
    /// dispatch continues.
    fn check_selective_field_walk_call(
        &mut self,
        def_id: DefId,
        args: &mut [HirCallArg],
        span: radix_lexer::Span,
    ) -> Option<TypeId> {
        let (namespace, exported) = self.resolver.selective_field_walk_template(def_id)?;
        if self
            .resolver
            .namespace_file_field_walk_template(namespace, exported)
            .is_none()
        {
            self.error_id(
                SemanticErrorKind::TypeMismatch,
                radix_diagnostics::DiagnosticId::ForLoopCampiTemplateCallUnresolved,
                span,
            );
            self.typecheck_call_arg_exprs(args);
            return Some(self.error_type);
        }
        self.tensor_policy
            .imported_field_walk_calls
            .push(ImportedFieldWalkCall {
                call_span: span,
                namespace,
                member: exported,
                is_selective: true,
            });
        None
    }

    /// Report an unavailable error-channel conversion with source and destination spellings.
    ///
    /// If the resolver knows a named helper outside the visible conversion scope, include its name
    /// as a suggestion when an interner is available. Does not register or select a conversion.
    fn conversion_absent_diagnostic(
        &mut self,
        source_ty: TypeId,
        destination_ty: TypeId,
        span: radix_lexer::Span,
    ) {
        let mut args = vec![
            ("source", self.format_union_constituent_type(source_ty)),
            (
                "destination",
                self.format_union_constituent_type(destination_ty),
            ),
        ];
        // An explicit helper name can make an otherwise invisible conversion callable without
        // changing which implicit conversion rows are in scope.
        if let Some(name) = self
            .resolver
            .conversion_name_suggestion(source_ty, destination_ty)
            .and_then(|name| {
                self.interner
                    .map(|interner| interner.resolve(name).to_owned())
            })
        {
            args.push(("suggestion", name));
        }
        self.invalid_operand_types_with_args(
            radix_diagnostics::DiagnosticId::FailableCallConversionAbsent,
            span,
            &args,
        );
    }

    /// Format a table-local constituent type for diagnostics using resolver definition names.
    ///
    /// Without an interner, uses the type's debug form. With one, unknown definition names fall
    /// back to `Def` plus the numeric ID. Does not resolve inference substitutions on the caller's
    /// behalf, and the returned text is not a serialized type identity.
    pub fn format_union_constituent_type(&self, ty: TypeId) -> String {
        let Some(interner) = self.interner else {
            return format!("{:?}", self.types.get(ty));
        };
        format_faber_type_for_locale(
            ty,
            self.types,
            interner,
            self.config.locale_pack,
            &|def_id| {
                self.resolver.get_symbol(def_id).map_or_else(
                    || format!("Def{}", def_id.0),
                    |symbol| interner.resolve(symbol.name).to_owned(),
                )
            },
        )
    }

    /// Return the first constituent's signature only if every constituent exposes an agreeing one.
    ///
    /// Uses ordinary declared-method lookup, including collected inherited views. Empty member
    /// lists, missing methods, and disagreement all return `None` without diagnostics. Signatures
    /// are compared as returned by lookup, without applying receiver-specific generic witnesses.
    fn union_common_method_signature(&self, members: &[TypeId], name: Symbol) -> Option<FuncSig> {
        let mut common: Option<FuncSig> = None;
        for member in members {
            let sig = self.lookup_method_signature(*member, name)?;
            match &common {
                None => common = Some(sig),
                Some(existing) => {
                    if !self.func_sigs_agree(existing, &sig) {
                        return None;
                    }
                }
            }
        }
        common
    }

    /// Compare the callable portions used to decide whether union methods agree.
    ///
    /// Checks parameter count, modes, optionality, parameter/result/error types, and
    /// async/generator posture. Type comparisons resolve inference and use alias-transparent
    /// equality. Generic parameter descriptors and the parameter `sponte` flag are not separately
    /// compared, and axis flags live outside `FuncSig`. This does not unify differing signatures;
    /// resolving existing substitutions can still path-compress checker-local inference state.
    fn func_sigs_agree(&self, lhs: &FuncSig, rhs: &FuncSig) -> bool {
        if lhs.params.len() != rhs.params.len()
            || lhs.is_async != rhs.is_async
            || lhs.is_generator != rhs.is_generator
        {
            return false;
        }
        match (lhs.err, rhs.err) {
            (None, None) => {}
            (Some(lhs_err), Some(rhs_err)) => {
                if !self.member_type_equals(lhs_err, rhs_err) {
                    return false;
                }
            }
            _ => return false,
        }
        if !self.member_type_equals(lhs.ret, rhs.ret) {
            return false;
        }
        lhs.params.iter().zip(rhs.params.iter()).all(|(l, r)| {
            l.mode == r.mode && l.optional == r.optional && self.member_type_equals(l.ty, r.ty)
        })
    }

    /// Join available per-constituent signatures for a `union_member_differs` diagnostic.
    ///
    /// Retains input member order and omits constituents without a declared method. An empty input
    /// or no matching methods produces an empty string, not a diagnostic.
    fn union_method_signature_detail(&self, members: &[TypeId], name: Symbol) -> String {
        members
            .iter()
            .filter_map(|member| {
                let sig = self.lookup_method_signature(*member, name)?;
                Some(format!(
                    "`{}` in {}",
                    self.format_func_sig(&sig),
                    self.display_union_constituent(*member)
                ))
            })
            .collect::<Vec<_>>()
            .join(", ")
    }

    /// Format parameter, return, and optional error-channel types for diagnostic attribution.
    ///
    /// Type IDs must belong to the checker. The text includes `⇥` only when `sig.err` is present;
    /// it omits generic descriptors, access modes, optionality flags, and async/generator posture.
    /// This is a compact description, not a round-trippable function declaration.
    pub(super) fn format_func_sig(&self, sig: &FuncSig) -> String {
        let params = sig
            .params
            .iter()
            .map(|param| self.format_union_constituent_type(param.ty))
            .collect::<Vec<_>>()
            .join(", ");
        let mut text = format!(
            "({params}) → {}",
            self.format_union_constituent_type(sig.ret)
        );
        if let Some(err) = sig.err {
            text.push_str(" ⇥ ");
            text.push_str(&self.format_union_constituent_type(err));
        }
        text
    }

    /// List diagnostic names of constituents lacking the requested declared method.
    ///
    /// Preserves input order; an empty result means every member has a method with this name, not
    /// that their signatures agree. Does not emit a diagnostic.
    fn union_lacking_constituents(&self, members: &[TypeId], name: Symbol) -> Vec<String> {
        members
            .iter()
            .copied()
            .filter(|member| self.lookup_method_signature(*member, name).is_none())
            .map(|member| self.display_union_constituent(member))
            .collect()
    }

    /// Warn about absent common names or conflicting method signatures in a union annotation.
    ///
    /// The caller supplies a table-local authored annotation type and the diagnostic span. Aliased
    /// or optional enum annotations recognized by `annotation_names_enum` are exempt: variants are
    /// refinement views, not a written union of independently stored alternatives.
    ///
    /// Warnings require at least two nominal constituents, but common-name and signature checks
    /// use the full member list, including any non-nominal members. An empty name intersection
    /// emits `UnionNoCommonMembers` and returns; otherwise shared method names with disagreeing
    /// signatures each emit `UnionMethodSignatureShadowed`. Warnings append to the diagnostic
    /// stream without rejecting the annotation. Computing member views may intern types.
    pub fn warn_union_annotation_guardrails(
        &mut self,
        annotation_ty: TypeId,
        span: radix_lexer::Span,
    ) {
        if self.annotation_names_enum(annotation_ty) {
            return;
        }
        let Some(members) = self.union_members_of(annotation_ty) else {
            return;
        };
        let nominal: Vec<TypeId> = members
            .iter()
            .copied()
            .filter(|member| self.constituent_is_nominal(*member))
            .collect();
        if nominal.len() < 2 {
            return;
        }
        let display = members
            .iter()
            .map(|member| self.display_union_constituent(*member))
            .collect::<Vec<_>>()
            .join(" ∪ ");
        // A union with no common declared names cannot expose a shared member surface.
        if self.union_common_member_names(&members).is_empty() {
            self.push_warning(
                WarningKind::UnionNoCommonMembers,
                radix_diagnostics::DiagnosticId::WarnUnionNoCommonMembers025,
                span,
                &[("union", display)],
            );
            return;
        }
        // Name intersection alone hides incompatible method contracts; warn about those
        // collisions separately from the empty-intersection case.
        for name in self.union_shared_method_names(&members) {
            let signatures: Vec<Option<FuncSig>> = members
                .iter()
                .copied()
                .map(|member| self.lookup_method_signature(member, name))
                .collect();
            let Some(first) = signatures.iter().find_map(std::clone::Clone::clone) else {
                continue;
            };
            if signatures
                .iter()
                .flatten()
                .any(|sig| !self.func_sigs_agree(&first, sig))
            {
                let method = self
                    .interner
                    .map(|interner| interner.resolve(name).to_owned())
                    .unwrap_or_default();
                self.push_warning(
                    WarningKind::UnionMethodSignatureShadowed,
                    radix_diagnostics::DiagnosticId::WarnUnionMethodSignatureShadowed026,
                    span,
                    &[("method", method), ("union", display.clone())],
                );
            }
        }
    }

    /// Append a structured warning with an issue identity and copied named arguments.
    ///
    /// `kind` selects warning severity/category, and `span` locates the source construct. The
    /// caller supplies the issue string and diagnostic argument names; no deduplication, rendering,
    /// or validation of those names occurs here. No HIR or type information is changed.
    pub fn push_warning(
        &mut self,
        kind: WarningKind,
        id: radix_diagnostics::DiagnosticId,
        span: radix_lexer::Span,
        args: &[(&'static str, String)],
    ) {
        let mut error = SemanticError::from_id(id, SemanticErrorKind::Warning(kind), span);
        for (name, value) in args {
            error = error.with_arg(name, value.clone());
        }
        self.errors.push(error);
    }

    /// Recognize an enum annotation within eight inspections of its resolved outer shape.
    ///
    /// Alias and inference chains are followed before each inspection; they do not consume the
    /// loop's budget. Each option peel does. An enum must be reached before the budget expires;
    /// access wrappers, applied types, and other shapes return `false`. This bounds option peeling,
    /// not alias-cycle detection, which relies on the checker's acyclic input contract.
    fn annotation_names_enum(&mut self, ty: TypeId) -> bool {
        let mut current = self.resolve_inferred_type(ty);
        for _ in 0..8 {
            match self.types.get(current).clone() {
                Type::Alias(_, inner) | Type::Option(inner) => {
                    current = self.resolve_inferred_type(inner);
                }
                Type::Enum(_) => return true,
                _ => return false,
            }
        }
        false
    }

    /// Whether ordinary receiver lookup recognizes a struct, interface, or enum constituent.
    ///
    /// Uses the same wrapper normalization as nominal member lookup. This tests receiver identity,
    /// not whether declaration metadata contains any fields or methods for it.
    fn constituent_is_nominal(&self, member: TypeId) -> bool {
        self.struct_def_from_type(member).is_some()
            || self.interface_def_from_type(member).is_some()
            || self.enum_def_from_type(member).is_some()
    }

    /// Collect declared field and method names visible in one constituent's stored member view.
    ///
    /// Structs contribute fields and methods, interfaces contribute methods, and enums contribute
    /// resolver-recorded common fields. Unrecognized carriers contribute nothing. Ordering follows
    /// the underlying tables and duplicate names may occur; consumers build sets or count hits.
    fn constituent_member_names(&self, member: TypeId) -> Vec<Symbol> {
        let mut names: Vec<Symbol> = Vec::new();
        if let Some(struct_def) = self.struct_def_from_type(member) {
            if let Some(info) = self.nominals.structs.get(&struct_def) {
                names.extend(info.fields.keys().copied());
                names.extend(info.methods.keys().copied());
            }
            return names;
        }
        if let Some(interface_def) = self.interface_def_from_type(member) {
            if let Some(methods) = self.contracts.interfaces.get(&interface_def) {
                names.extend(methods.keys().copied());
            }
            return names;
        }
        if let Some(enum_def) = self.enum_def_from_type(member) {
            names.extend(
                self.resolver
                    .commune_fields(enum_def)
                    .iter()
                    .map(|f| f.name),
            );
        }
        names
    }

    /// Intersect declared member-name sets across every supplied constituent.
    ///
    /// Empty input yields no names. The result is unordered and deduplicated; a shared name does
    /// not establish agreeing field types or method signatures.
    fn union_common_member_names(&self, members: &[TypeId]) -> Vec<Symbol> {
        let mut sets: Vec<handroll::FxHashSet<Symbol>> = members
            .iter()
            .map(|member| self.constituent_member_names(*member).into_iter().collect())
            .collect();
        let Some(first) = sets.pop() else {
            return Vec::new();
        };
        first
            .into_iter()
            .filter(|name| sets.iter().all(|set| set.contains(name)))
            .collect()
    }

    /// Collect unordered method names seen on at least two constituent member-name entries.
    ///
    /// Each candidate must also pass declared-method lookup. This is only a warning candidate set;
    /// `func_sigs_agree` decides signature conflicts. Empty input yields an empty vector.
    fn union_shared_method_names(&self, members: &[TypeId]) -> Vec<Symbol> {
        let mut count: handroll::FxHashMap<Symbol, usize> = handroll::FxHashMap::default();
        for member in members {
            for name in self.constituent_member_names(*member) {
                if self.lookup_method_signature(*member, name).is_some() {
                    *count.entry(name).or_insert(0) += 1;
                }
            }
        }
        count
            .into_iter()
            .filter(|(_, hits)| *hits >= 2)
            .map(|(name, _)| name)
            .collect()
    }

    /// Check whether a synchronous call's alternate exit has a valid propagation context.
    ///
    /// Signatures without an error channel, and async signatures, return `false` immediately.
    /// Other calls increment `failable_calls_checked`. A local handler checks assignment into its
    /// expected error type; a trap sink accumulates through its inference hole. A function sink
    /// accepts assignable errors or selects a directly registered conversion for the ordered
    /// source/destination pair, checking that conversion's own error channel when present.
    /// A selected conversion sets `pending_conversion` for `expr.rs` to attach to the call.
    ///
    /// Returns `true` only when no sink exists and the direct-main exemption does not apply, after
    /// appending the requires-handler diagnostic. `false` does not mean error-free: sink mismatch,
    /// missing conversion, or conversion-channel diagnostics also return `false` to preserve the
    /// call's normal result type and avoid cascades. IDs and active sink state belong to this
    /// checker; no failure is executed or caught during this analysis.
    pub fn reject_failable_call(&mut self, sig: &FuncSig, span: radix_lexer::Span) -> bool {
        let Some(err_ty) = sig.err else {
            return false;
        };
        if sig.is_async || self.is_bottom(err_ty) {
            return false;
        }
        let err_ty = self.resolve_inferred_type(err_ty);
        self.failable_calls.record_failable_call();
        if let Some(id) = self.active_throw_expr {
            self.failable_calls.throw_sites.insert(id);
        }

        match self.body.error_sink {
            Some(ErrorSink::Local(handler_ty)) => {
                self.unify_assign_issue(
                    err_ty,
                    handler_ty,
                    span,
                    radix_diagnostics::DiagnosticId::FailableCallHandlerErrorTypeMismatch,
                );
                return false;
            }
            // A capture boundary accumulates error alternatives in its trap hole rather than
            // requiring each call to match an independently declared function channel.
            Some(ErrorSink::Trap { hole: var, .. }) => {
                let hole = self.trap_sink_type(var);
                self.unify_assign_issue(
                    err_ty,
                    hole,
                    span,
                    radix_diagnostics::DiagnosticId::TrapMemberTypeMismatch,
                );
                return false;
            }
            Some(ErrorSink::Function(func_err_ty)) => {
                let source_ty = self.resolve_inferred_type(err_ty);
                let destination_ty = self.resolve_inferred_type(func_err_ty);
                if !self.types.is_assignable(source_ty, destination_ty) {
                    // Error propagation uses a directly registered ordered conversion pair,
                    // not a search for chains. A failable conversion must also fit this sink.
                    if let Some(row) = self.resolver.conversion_row_for(source_ty, destination_ty)
                        && let Some(fn_id) = row.fn_def_id
                    {
                        if let Some(channel) =
                            self.callables.functions.get(&fn_id).and_then(|sig| sig.err)
                            && !self.check_registered_row_channel(channel, span)
                        {
                            return false;
                        }
                        self.expr_handoff.pending_conversion = Some(fn_id);
                        return false;
                    }
                    self.conversion_absent_diagnostic(source_ty, destination_ty, span);
                    return false;
                }
                self.unify_assign_issue(
                    err_ty,
                    func_err_ty,
                    span,
                    radix_diagnostics::DiagnosticId::FailableCallEnclosingErrorTypeMismatch,
                );
                return false;
            }
            _ => {}
        }

        // The exemption belongs to the active module-entry frame, not to its transitive callees.
        // Runtime failure handling is a downstream concern; this only admits the call for typing.
        if self.body.posture.in_main_frame() {
            return false;
        }
        self.invalid_operand_types(
            radix_diagnostics::DiagnosticId::FailableCallRequiresHandler,
            span,
        );
        true
    }

    /// Whether a resolved type is the checker's error type or the `Unknown` primitive.
    fn is_unresolved(&self, resolved: TypeId) -> bool {
        resolved == self.error_type
            || matches!(
                self.types.get(resolved),
                Type::Primitive(Primitive::Unknown)
            )
    }

    /// Type `target ⇇ value`, a tensor copy into existing storage, as a statement.
    ///
    /// Field targets use lvalue checking for field visibility/modifiers; other targets synthesize
    /// as reads. A known target must be tensor storage, not a callable or
    /// scalar/list/vector/matrix. The value is checked as an assignment store, carrier unification
    /// checks compatibility, and a separate tensor-element check requires mutual assignability
    /// rather than numeric widening. An inference-shaped target instead takes its type from the
    /// value without the concrete tensor check on that path. An open reshape window
    /// `out.view<_>()` likewise takes its expected tensor type from the value, which is
    /// checked first as a plain read. Error or `ignotum` targets still visit the
    /// value and return the error type.
    ///
    /// Returns `vacuum` on the normal path or the shared error type on early refusal. Diagnostics
    /// such as constant assignment or element mismatch can still accompany `vacuum`; acceptance
    /// must consult the diagnostic stream. The caller supplies coherent resolved HIR and span.
    /// This mutates type/child-expression facts, not program storage. Remaining writable-place,
    /// alias, and view restrictions belong to definite-assignment and borrow analyses.
    pub fn check_copy_into(
        &mut self,
        target: &mut HirExpression,
        value: &mut HirExpression,
        span: radix_lexer::Span,
    ) -> CopyIntoDecision {
        let vacuum = self.vacuum_type();

        // An open reshape window `out.view<_>()` has no type of its own: as for an
        // inference-shaped target, the source is checked first, as a plain read,
        // and becomes the window's expected tensor type.
        let mut source_ty = None;
        let mut expected_target_from_source = None;
        let mut kernel_vector_slice_candidate = false;
        if let Some(receiver_ty) = self.check_open_window_receiver(target) {
            let receiver_ty = self.value_carrier_type(receiver_ty);
            if crate::tensor_bracket::is_tensor_type(self.types, receiver_ty)
                && self.is_open_view_window(target)
            {
                let checked = self.check_expr(value);
                source_ty = Some(checked);
                expected_target_from_source = Some(checked);
            }
        } else if self.body.posture.is_nucleum_entry()
            && self.is_kernel_vector_slice_target_candidate(target)
        {
            source_ty = Some(self.check_expr(value));
            kernel_vector_slice_candidate = source_ty.is_some_and(|ty| {
                let resolved_val = self.value_carrier_type(ty);
                let (_, payload_val) = self.types.peel_access_marker(resolved_val);
                matches!(self.types.get(payload_val), Type::Vector(_, _))
            });
        }

        // A field target goes through the lvalue rules (privacy and `fixum`
        // field modifiers); every other target is typed as a plain read.
        let saved_admit = self.expr_handoff.admit_kernel_vector_slice_expr;
        if kernel_vector_slice_candidate {
            self.expr_handoff.admit_kernel_vector_slice_expr = Some(target.id);
        }
        let target_ty = if matches!(target.kind, HirExpressionKind::Field(..)) {
            self.check_lvalue(target)
        } else if let Some(expected_ty) = expected_target_from_source {
            self.check_expr_with_expected(target, Some(expected_ty))
        } else {
            self.check_expr(target)
        };
        self.expr_handoff.admit_kernel_vector_slice_expr = saved_admit;
        let resolved = self.value_carrier_type(target_ty);

        if self.is_unresolved(resolved) {
            if source_ty.is_none() {
                self.check_expr(value);
            }
            return CopyIntoDecision::Checked(self.error_type);
        }

        if self.signature_from_type(resolved).is_some() {
            // Diagnose the obsolete callable-target spelling rather than accepting it as a copy.
            if source_ty.is_none() {
                self.check_expr(value);
            }
            self.not_callable(radix_diagnostics::DiagnosticId::TransferSinkRetired, span);
            return CopyIntoDecision::Checked(self.error_type);
        }

        if self.is_infer(resolved) {
            // The target is still open: the value decides its type.
            let value_ty = self.copy_into_source_ty(value, source_ty);
            let before = self.errors.len();
            self.unify_carrier_assign(
                value_ty,
                target_ty,
                value.span,
                radix_diagnostics::DiagnosticId::CopyIntoTypeMismatch,
            );
            self.attach_copy_into_mismatch_args(before, target_ty, value_ty);
            return CopyIntoDecision::Checked(vacuum);
        }

        let payload = self.types.peel_access_marker(resolved).1;
        let payload = self.value_carrier_type(payload);
        if matches!(self.types.get(payload), Type::Heap { .. }) {
            return CopyIntoDecision::Sink(payload);
        }

        // Resolve all sink representations before the legacy tensor-only refusal. The
        // caller rewrites the HIR node so every later pass observes the selected operation.
        if matches!(
            self.directional_view_payload(resolved),
            Some((DirectionalViewKind::Meus, _))
        ) || self.sink_contract_item(resolved).is_some()
        {
            self.check_sink_loop_shape(target, span);
            return CopyIntoDecision::Sink(resolved);
        }

        if !crate::tensor_bracket::is_tensor_type(self.types, resolved) {
            let value_ty = self.copy_into_source_ty(value, source_ty);
            self.report_into_pair_undefined(resolved, value_ty, target.span);
            return CopyIntoDecision::Checked(self.error_type);
        }

        let receiver = self.writable_window_receiver(target);
        if receiver.is_some() {
            self.check_place_write_modifiers(target);
        }
        if let HirExpressionKind::Path(def_id) = &receiver.unwrap_or(target).kind
            && self.lookup_binding(*def_id).is_none()
            && self.const_values.consts.contains_key(def_id)
        {
            self.immutable_assignment(
                radix_diagnostics::DiagnosticId::AssignmentToConstant,
                target.span,
            );
        }

        let value_ty = match source_ty {
            Some(ty) => ty,
            None => {
                self.check_store_expr(value, target_ty, StoreSite::new(HirStoreKind::Assignment))
            }
        };
        let resolved_value = self.resolve_inferred_type(value_ty);
        if resolved_value == self.error_type {
            return CopyIntoDecision::Checked(self.error_type);
        }
        if kernel_vector_slice_candidate
            && matches!(
                self.types
                    .get(self.types.peel_access_marker(resolved_value).1),
                Type::Vector(_, _)
            )
            && let Some(bridge_ty) = self.check_collection_family_bridge_conversion(
                self.types.peel_access_marker(resolved_value).1,
                self.types.peel_access_marker(resolved).1,
                None,
                value.span,
            )
        {
            if bridge_ty == self.error_type {
                return CopyIntoDecision::Checked(self.error_type);
            }
            return CopyIntoDecision::Checked(vacuum);
        }
        if !self.is_unresolved(resolved_value)
            && !self.is_infer(resolved_value)
            && !crate::tensor_bracket::is_tensor_type(self.types, resolved_value)
        {
            self.report_into_pair_undefined(resolved, resolved_value, target.span);
            return CopyIntoDecision::Checked(self.error_type);
        }
        let before = self.errors.len();
        let unified = self.unify_carrier_assign(
            value_ty,
            target_ty,
            value.span,
            radix_diagnostics::DiagnosticId::CopyIntoTypeMismatch,
        );
        self.attach_copy_into_mismatch_args(before, target_ty, value_ty);
        if unified == self.error_type {
            return CopyIntoDecision::Checked(self.error_type);
        }
        // Carrier assignment allows element compatibility that is too permissive for an
        // in-place copy: existing destination cells must not silently change their element type.
        self.require_exact_tensor_element(value_ty, target_ty, value.span);
        CopyIntoDecision::Checked(vacuum)
    }

    /// Check the receiver of a candidate open window `out.view<_>()`: a zero-argument
    /// method call with exactly one explicit `_` type argument. Other targets return
    /// `None` unchecked.
    ///
    /// The receiver is checked exactly once: the result is cached in `twin_probed_receiver`
    /// for the target's own check to adopt, whether or not the window is open.
    fn check_open_window_receiver(&mut self, target: &mut HirExpression) -> Option<TypeId> {
        let HirExpressionKind::MethodCall(receiver, _, type_args, args, _) = &mut target.kind
        else {
            return None;
        };
        if !args.is_empty()
            || type_args.len() != 1
            || !matches!(self.types.get(type_args[0]), Type::Infer(_))
        {
            return None;
        }
        let receiver_ty = self.check_expr(receiver);
        self.expr_handoff.twin_probed_receiver = Some((receiver.id, receiver_ty));
        Some(receiver_ty)
    }

    /// Whether `target` is the tensor reshape `view` on a checked tensor receiver.
    ///
    /// Canonicalization is only for recognizing the window; the authored method
    /// symbol is left for ordinary locale-aware call checking.
    fn is_open_view_window(&self, target: &HirExpression) -> bool {
        let HirExpressionKind::MethodCall(_, name, _, _, _) = &target.kind else {
            return false;
        };
        let Some(interner) = self.interner else {
            return false;
        };
        let surface = interner.resolve(*name).to_owned();
        let canonical = self
            .config
            .locale_pack
            .and_then(|pack| {
                pack.intrinsic_canonical(radix_intrinsics::IntrinsicReceiver::Tensor, &surface)
            })
            .map_or(surface, str::to_owned);
        radix_intrinsics::IntrinsicId::from_canonical_key(&canonical)
            == Some(radix_intrinsics::IntrinsicId::View)
    }

    /// Whether `target` is a direct rank-1 `slice<size N>(off)` candidate whose
    /// source value should be checked first so kernel slice↔vector bridges avoid
    /// eager `E1847`.
    fn is_kernel_vector_slice_target_candidate(&self, target: &HirExpression) -> bool {
        let HirExpressionKind::MethodCall(receiver, _, type_args, args, _) = &target.kind else {
            return false;
        };
        if args.len() != 1 || type_args.len() != 1 {
            return false;
        }
        let HirExpressionKind::Path(def_id) = &receiver.kind else {
            return false;
        };
        if self.access_state.kernel_slice_bindings.contains(def_id) {
            return false;
        }
        let Some(info) = self.lookup_binding(*def_id) else {
            return false;
        };
        let resolved = self.resolve_inferred_type(info.ty);
        let (_, payload) = self.types.peel_access_marker(resolved);
        let Type::Tensor(_, shape) = self.types.get(payload) else {
            return false;
        };
        super::expr::tensor_shape_rank(self.types, *shape) == Some(1)
    }

    /// The source type of `target ⇇ value`, checking the value only when an open
    /// window target did not already check it: expression checking is not idempotent.
    fn copy_into_source_ty(
        &mut self,
        value: &mut HirExpression,
        source_ty: Option<TypeId>,
    ) -> TypeId {
        source_ty.unwrap_or_else(|| self.check_expr(value))
    }

    /// Type `sink ⇇ item` using a directional send view or a recognized sinking contract.
    ///
    /// Ordinary sinks obtain their item type from the registered contract role or a built-in
    /// array/set element, not the receiver's own type. The item synthesizes without an expected
    /// store type and must be mutually assignable with that item type; no conversion is inserted.
    /// Send views use their payload directly, but closed handler-send views are refused. Receive
    /// views do not take the send-view path.
    ///
    /// An enclosing-loop shape-change diagnostic is checked before receiver typing. On the ordinary
    /// contract path, a direct read-only path binding also gets a mutating-receiver diagnostic;
    /// that check is not reached by the send-view early return. All IDs must match the checker.
    /// Returns the error type for an unusable receiver or item mismatch, and otherwise `vacuum`,
    /// which can still accompany loop or mutability diagnostics. Both operands receive analysis,
    /// not execution. Surrounding value contexts call `reject_copy_into_value` separately.
    pub fn check_sink_into(
        &mut self,
        sink: &mut HirExpression,
        item: &mut HirExpression,
        span: radix_lexer::Span,
    ) -> TypeId {
        // Report the loop's shape-change violation before receiver errors obscure its cause.
        // Continue checking both operands to retain their independent diagnostics.
        self.check_sink_loop_shape(sink, span);

        let sink_ty = self.check_expr(sink);
        let resolved = self.resolve_inferred_type(sink_ty);

        if self.is_unresolved(resolved) {
            self.check_expr(item);
            return self.error_type;
        }

        self.check_sink_pair(sink, item, resolved, span)
    }

    /// Check the value/target pair after target resolution, independent of operator spelling.
    pub(super) fn check_sink_pair(
        &mut self,
        sink: &mut HirExpression,
        item: &mut HirExpression,
        resolved: TypeId,
        span: radix_lexer::Span,
    ) -> TypeId {
        // Send views carry the item payload directly, without an ordinary conformance row.
        // Receive views deliberately fall through to the ordinary sink-contract probe.
        let expected = if let Some((DirectionalViewKind::Meus, payload_ty)) =
            self.directional_view_payload(resolved)
        {
            if self.is_closed_meus(resolved) {
                self.check_expr(item);
                self.error_id(
                    SemanticErrorKind::TypeMismatch,
                    radix_diagnostics::DiagnosticId::AnswerHandlerSendClosed,
                    span,
                );
                return self.error_type;
            }
            payload_ty
        } else if let Some(expected) = self.sink_contract_item(resolved) {
            expected
        } else {
            let item_ty = self.check_expr(item);
            self.report_into_pair_undefined(resolved, item_ty, span);
            return self.error_type;
        };

        let (_, inner) = self.types.peel_access_marker(resolved);
        if let Type::Heap { capacity, .. } = *self.types.get(inner) {
            super::intrinsics::check_sink_target_writability(self, sink, span);
            let item_ty =
                self.check_store_expr(item, expected, StoreSite::new(HirStoreKind::Element));
            let before = self.errors.len();
            self.unify_assign_issue(
                item_ty,
                expected,
                item.span,
                radix_diagnostics::DiagnosticId::SinkIntoItemTypeMismatch,
            );
            let target = self.format_type_for_diagnostic(resolved);
            let value = self.format_type_for_diagnostic(item_ty);
            for diagnostic in &mut self.errors[before..] {
                if diagnostic.diagnostic_id
                    == Some(radix_diagnostics::DiagnosticId::SinkIntoItemTypeMismatch)
                {
                    diagnostic.args.push(radix_diagnostics::DiagnosticArg::new(
                        "target",
                        target.clone(),
                    ));
                    diagnostic.args.push(radix_diagnostics::DiagnosticArg::new(
                        "value",
                        value.clone(),
                    ));
                }
            }
            let ret = self.vacuum_type();
            if capacity.is_some() {
                let sig = FuncSig {
                    type_params: Vec::new(),
                    params: Vec::new(),
                    ret,
                    err: Some(self.text_type()),
                    is_async: false,
                    is_generator: false,
                    is_capturing: false,
                    is_pure: false,
                    is_readonly: false,
                    is_static: false,
                };
                self.reject_failable_call(&sig, span);
            }
            return ret;
        }
        if self.expr_is_ref_view(sink)
            || matches!(
                self.types.get(inner),
                Type::Array(_)
                    | Type::Set(_)
                    | Type::BoundedArray { .. }
                    | Type::RangedArray { .. }
            )
        {
            super::intrinsics::check_sink_target_writability(self, sink, span);
        }

        if self
            .check_sink_into_item(item, expected, resolved, span)
            .is_none()
        {
            return self.error_type;
        }
        self.vacuum_type()
    }

    /// Check the item's synthesized type by mutual assignability with the sink payload.
    ///
    /// No expected-type store coercion is requested. Returns the resolved item type on agreement;
    /// `None` means checking already produced the error type or a payload mismatch was appended.
    /// This does not check receiver mutability or perform a runtime send.
    fn check_sink_into_item(
        &mut self,
        item: &mut HirExpression,
        expected: TypeId,
        target_ty: TypeId,
        span: radix_lexer::Span,
    ) -> Option<TypeId> {
        let checked = self.check_expr(item);
        let item_ty = self.resolve_inferred_type(checked);
        if item_ty == self.error_type {
            return None;
        }
        let direct_bytes = self.is_direct_bytes_encode(item, target_ty);
        // The ruled direct encode: the conversion has been validated above (its own
        // refusals already reported an error type), so its bytes are written bytewise.
        if direct_bytes {
            return matches!(self.types.get(item_ty), Type::BoundedBytes { .. }).then_some(item_ty);
        }
        let exact = self.is_exact_or_lossless_text(item_ty, expected);
        if !exact {
            let (_, target_inner) = self.types.peel_access_marker(target_ty);
            if matches!(
                self.types.get(target_inner),
                Type::Array(_)
                    | Type::Set(_)
                    | Type::BoundedArray { .. }
                    | Type::RangedArray { .. }
            ) {
                self.report_into_pair_undefined(target_ty, item_ty, span);
            } else {
                let target = self.format_type_for_diagnostic(target_ty);
                let value = self.format_type_for_diagnostic(item_ty);
                self.error_id_with_args(
                    SemanticErrorKind::TypeMismatch,
                    radix_diagnostics::DiagnosticId::SinkIntoItemTypeMismatch,
                    item.span,
                    &[("target", target), ("value", value)],
                );
            }
            return None;
        }
        Some(item_ty)
    }

    /// Whether `sink ⇇ item` is the ruled direct fixed-width byte encode: the sink is a
    /// dynamic `list<b8>` (after peeling its access marker) and the item is an authored
    /// `val ↦ list<b8, [K]> via le|be` conversion with neither recovery nor an implicit store.
    /// The conversion's own checker still owns width, endian and source refusals.
    fn is_direct_bytes_encode(&self, item: &HirExpression, sink_resolved: TypeId) -> bool {
        let (_, sink_inner) = self.types.peel_access_marker(sink_resolved);
        let Type::Array(element) = self.types.get(sink_inner) else {
            return false;
        };
        if self.bits_width_of(*element) != Some(radix_types::BitsWidth::B8) {
            return false;
        }
        let HirExpressionKind::Conversion {
            source,
            params,
            recovery,
            implicit,
            ..
        } = &item.kind
        else {
            return false;
        };
        let Some(source_ty) = source.ty else {
            return false;
        };
        let (_, source_inner) = self
            .types
            .peel_access_marker(self.resolve_inferred_type(source_ty));
        let scalar = matches!(
            self.types.get(source_inner),
            Type::SizedNumeric(_, w)
                if matches!(
                    w,
                    radix_types::NumericWidth::I16
                        | radix_types::NumericWidth::U16
                        | radix_types::NumericWidth::I32
                        | radix_types::NumericWidth::U32
                        | radix_types::NumericWidth::I64
                        | radix_types::NumericWidth::U64
                        | radix_types::NumericWidth::F32
                        | radix_types::NumericWidth::F64
                )
        );
        scalar
            && recovery.is_none()
            && implicit.is_none()
            && self.conversion_is_byte_order_only(params)
    }

    /// Attach target/value displays to carrier-unification diagnostics emitted by its lower-level
    /// solver, which only accepts an issue slug and span.
    fn attach_copy_into_mismatch_args(&mut self, start: usize, target: TypeId, value: TypeId) {
        let target = self.format_type_for_diagnostic(self.resolve_inferred_type(target));
        let value = self.format_type_for_diagnostic(self.resolve_inferred_type(value));
        for diagnostic in &mut self.errors[start..] {
            if diagnostic.diagnostic_id
                == Some(radix_diagnostics::DiagnosticId::CopyIntoTypeMismatch)
            {
                diagnostic.args.push(radix_diagnostics::DiagnosticArg::new(
                    "target",
                    target.clone(),
                ));
                diagnostic.args.push(radix_diagnostics::DiagnosticArg::new(
                    "value",
                    value.clone(),
                ));
            }
        }
    }

    /// Report an undefined target/value pair with both resolved type displays.
    fn report_into_pair_undefined(
        &mut self,
        target: TypeId,
        value: TypeId,
        span: radix_lexer::Span,
    ) {
        let target = self.format_type_for_diagnostic(target);
        let value = self.format_type_for_diagnostic(value);
        self.error_id_with_args(
            SemanticErrorKind::OperandTypesInvalid,
            radix_diagnostics::DiagnosticId::IntoPairUndefined,
            span,
            &[("target", target), ("value", value)],
        );
    }

    /// Preserve sink loop-shape diagnostics regardless of which into spelling selected the pair.
    fn check_sink_loop_shape(&mut self, sink: &HirExpression, span: radix_lexer::Span) {
        self.check_loop_shape_sink(sink, span);
    }

    /// Extract the single item type accepted by a supported ordinary sink representation.
    ///
    /// Peels the access marker from the resolved receiver. Struct conformances and
    /// generic-parameter bounds must name the registered sinking contract and supply exactly one
    /// type argument. Arrays, bounded/ranged arrays, and sets supply their element directly without
    /// a contract row. Other shapes, missing contract registration, and missing or malformed
    /// conformances yield `None`. Applied nominal receivers are not projected to a struct here;
    /// this is a narrower representation probe than ordinary method lookup. It does not search
    /// for a method named `sink`, instantiate a conformance, or insert a conversion.
    fn sink_contract_item(&self, resolved: TypeId) -> Option<TypeId> {
        let item_of = |args: &[TypeId]| match args {
            [arg] => Some(self.resolve_inferred_type(*arg)),
            _ => None,
        };
        let (_, inner) = self.types.peel_access_marker(resolved);
        match self.types.get(inner).clone() {
            Type::Struct(def) => {
                let contracts = self.contracts.implemented_contracts.get(&def)?;
                let matches_contract = |contract: DefId| {
                    contracts
                        .iter()
                        .find(|declared| declared.contract == contract)
                        .and_then(|declared| item_of(&declared.args))
                };
                self.types
                    .sinking_contract
                    .and_then(matches_contract)
                    .or_else(|| {
                        self.contracts
                            .deprecated_io_sinking_contract
                            .and_then(matches_contract)
                    })
            }
            Type::Param(sym) => {
                let contract = self.types.sinking_contract?;
                self.fn_scope
                    .generic_bounds
                    .bounds
                    .get(&sym)?
                    .iter()
                    .find(|bound| bound.contract == contract)
                    .and_then(|bound| item_of(&bound.args))
            }
            Type::Array(elem) | Type::Set(elem) => Some(self.resolve_inferred_type(elem)),
            Type::Heap { element, .. }
            | Type::BoundedArray { element, .. }
            | Type::RangedArray { element, .. } => Some(self.resolve_inferred_type(element)),
            _ => None,
        }
    }

    /// Reject element widening after copy-into carrier compatibility has been checked.
    ///
    /// Resolves inference and peels access markers on both operands. If both resulting outer shapes
    /// are tensors, their resolved elements must assign to each other; a mismatch appends the
    /// copy-into type diagnostic. Other outer shapes are left unchanged. This does not check shape
    /// relations or return a success flag.
    fn require_exact_tensor_element(
        &mut self,
        value_ty: TypeId,
        target_ty: TypeId,
        span: radix_lexer::Span,
    ) {
        let value_ty = self.resolve_inferred_type(value_ty);
        let target_ty = self.resolve_inferred_type(target_ty);
        let value_inner = self.types.peel_access_marker(value_ty).1;
        let target_inner = self.types.peel_access_marker(target_ty).1;
        let (Type::Tensor(value_elem, _), Type::Tensor(target_elem, _)) = (
            self.types.get(value_inner).clone(),
            self.types.get(target_inner).clone(),
        ) else {
            return;
        };
        let value_elem = self.resolve_inferred_type(value_elem);
        let target_elem = self.resolve_inferred_type(target_elem);
        // Exact up to aliases: each element assigns to the other.
        let exact = self.types.is_assignable(value_elem, target_elem)
            && self.types.is_assignable(target_elem, value_elem);
        if !exact {
            let target = self.format_type_for_diagnostic(target_ty);
            let value = self.format_type_for_diagnostic(value_ty);
            self.error_id_with_args(
                SemanticErrorKind::TypeMismatch,
                radix_diagnostics::DiagnosticId::CopyIntoTypeMismatch,
                span,
                &[("target", target), ("value", value)],
            );
        }
    }

    /// Report a copy-into or sink-into statement used where a value is required.
    ///
    /// Both HIR kinds are one `⇇` statement in source, so both report
    /// `copy_into_value_used`. Only inspects the supplied outer HIR kind; it does not recurse or
    /// typecheck operands. Returns `true` after appending the diagnostic, or `false` for other
    /// kinds. The caller must invoke it at value-requiring boundaries because these statement
    /// expressions otherwise have the `vacuum` type.
    pub fn reject_copy_into_value(&mut self, value: &HirExpression) -> bool {
        match &value.kind {
            HirExpressionKind::CopyInto { .. } | HirExpressionKind::SinkInto { .. } => {}
            _ => return false,
        }
        self.error_id(
            SemanticErrorKind::TypeMismatch,
            radix_diagnostics::DiagnosticId::CopyIntoValueUsed,
            value.span,
        );
        true
    }

    /// Whether collected metadata records a nonempty type-parameter list for this definition.
    ///
    /// `def_id` is in the checker's definition namespace. Missing metadata and an explicitly empty
    /// list both return `false`; this does not inspect a type application or emit diagnostics.
    pub fn nominal_is_generic(&self, def_id: DefId) -> bool {
        self.nominals
            .type_params_by_def
            .get(&def_id)
            .is_some_and(|params| !params.is_empty())
    }

    /// Choose ordered type witnesses for a nominal construction from collected parameter metadata.
    ///
    /// Priority is a nonempty explicit list, then a same-base expected applied type of matching
    /// arity, then fresh inference variables per parameter. `expected = None` supplies no
    /// contextual witnesses. Returns one table-local ID per recorded parameter; no recorded
    /// parameters means an empty vector, even if explicit arguments were supplied, so callers
    /// handle that rejection.
    ///
    /// Explicit arity mismatches append a diagnostic and truncate/pad to the declared count so
    /// field checking can continue. Padding allocates fresh inference variables. This chooses
    /// witnesses only; it does not check constructor fields, bounds, or generic defaults.
    pub fn constructor_witnesses(
        &mut self,
        def_id: DefId,
        explicit_type_args: &[TypeId],
        expected: Option<TypeId>,
        span: radix_lexer::Span,
    ) -> Vec<TypeId> {
        let params = self
            .nominals
            .type_params_by_def
            .get(&def_id)
            .cloned()
            .unwrap_or_default();
        if params.is_empty() {
            return Vec::new();
        }
        let arity = params.len();
        if !explicit_type_args.is_empty() {
            if explicit_type_args.len() != arity {
                self.wrong_arity(
                    radix_diagnostics::DiagnosticId::WrongNumberOfTypeArguments,
                    span,
                );
            }
            // Keep exactly the declaration's arity after reporting the mismatch. Extra explicit
            // arguments cannot create extra parameters; missing ones remain inferable from fields.
            let given = explicit_type_args.len().min(arity);
            return explicit_type_args[..given]
                .iter()
                .copied()
                .chain((given..arity).map(|_| self.fresh_infer()))
                .collect();
        }
        if let Some(args) = self.applied_args_for_def(expected, def_id)
            && args.len() == arity
        {
            return args;
        }
        (0..arity).map(|_| self.fresh_infer()).collect()
    }

    /// Extract type witnesses from a same-definition struct or enum application.
    ///
    /// `ty = None`, a non-applied resolved type, a different nominal base, or any size argument
    /// returns `None`. Otherwise returns copied type IDs in application order, including
    /// `Some(empty)` for an empty argument list. Outer and base aliases/inference substitutions
    /// are followed, but access wrappers and applied alias bodies are not expanded; argument IDs
    /// are copied without individual resolution. This probe does not check the declaration's
    /// expected arity or add inference constraints.
    pub fn applied_args_for_def(&self, ty: Option<TypeId>, def_id: DefId) -> Option<Vec<TypeId>> {
        let ty = ty?;
        let resolved = self.resolve_inferred_type(ty);
        let Type::Applied(base, args) = self.types.get(resolved) else {
            return None;
        };
        let base_def = match self.types.get(self.resolve_inferred_type(*base)) {
            Type::Enum(def) | Type::Struct(def) => Some(*def),
            _ => None,
        };
        if base_def != Some(def_id) {
            return None;
        }
        args.iter()
            .map(|arg| match arg {
                radix_types::AppliedArg::Type(id) => Some(*id),
                radix_types::AppliedArg::Size(_) | radix_types::AppliedArg::Policy(_) => None,
            })
            .collect()
    }
}
