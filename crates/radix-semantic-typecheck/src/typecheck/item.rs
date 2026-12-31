//! Item-body checking after signature collection, before HIR type finalization.
//!
//! `collect` has populated callable, global, and nominal metadata before `check_program`
//! dispatches declarations here. HIR definition IDs, parameter types, and symbols must
//! refer to the same resolver, type table, and interner as the checker. Expression and
//! store validation live in `expr` and `store`; this module installs their declaration
//! context rather than reimplementing those checks.
//!
//! Checking annotates bodies and initializers, records global types in `consts`, and
//! fills omitted function return types in HIR and the callable table. Function-local
//! scopes and active return, error, async, device, generic, and shape-source contexts
//! are restored on normal return. Binding-name and read-only-root records, collected
//! diagnostics, and analysis facts persist under module-unique definition IDs.
//! An omitted named-function return annotation disables inferred `redde` results and
//! finalizes to `vacuum`; field defaults keep the declared field type even on error.
//!
//! Errors accumulate in the checker rather than aborting item traversal; annotated
//! recovery HIR is not proof of success. No files are read or written and no processes
//! are launched. `check_program` later calls `finalize_hir` in `finalize`; the sibling
//! `return_path` and `praefixum` passes own return completeness and build-time initializer
//! eligibility beyond the body typing performed here.

use super::store::StoreSite;
#[allow(clippy::wildcard_imports)]
// parent module provides shared imports for typechecking
use super::*;
use radix_hir::HirStoreKind;

// Keep mismatch issues specific to the declaration boundary: these sites preserve
// their declared type after reporting an incompatible initializer or default.

impl TypeChecker<'_> {
    /// Check a named function's defaults, bindings, and optional body.
    ///
    /// `def_id` must identify `func` in the collected callable table; `annotations`
    /// belong to that declaration. `genus_type_params` names an enclosing struct's
    /// parameters for a method, or is empty for a free function. Defaults are
    /// checked before their own parameter is bound, so only earlier parameters
    /// are visible through this function scope. CLI arguments join that scope
    /// after the ordinary parameters; an empty parameter list still opens a scope.
    /// Generic context is installed before defaults, whereas the declared body's
    /// return/error and async/device contexts are installed afterward.
    ///
    /// Installs the declared normal and alternate-exit channels, generic bounds,
    /// shape sources, and async/device posture while checking the body. An absent
    /// body is skipped, but defaults and signature restrictions are still checked.
    /// An omitted return annotation disables return inference and is filled with
    /// `vacuum`; the callable table receives its async/generator boundary form.
    /// Explicit return annotations are retained, not inferred from a block tail.
    ///
    /// Restores the enclosing scope and active contexts on normal return, while
    /// retaining body annotations and analysis facts. Parameter spelling and
    /// read-only-root records outlive the scope for subsequent checks; IDs must
    /// therefore remain unique across declarations. Errors append diagnostics;
    /// this method does not certify return-path completeness or stop on failure.
    pub fn check_function(
        &mut self,
        def_id: DefId,
        annotations: &[radix_hir::HirAnnotation],
        func: &mut HirFunction,
        genus_type_params: &[radix_hir::HirTypeParam],
    ) {
        self.reject_json_annotations_on_site(annotations, "functio");
        let func_name = self.function_display_name(def_id).unwrap_or_default();
        let mut numeric_params = numeric_type_param_families(genus_type_params);
        numeric_params.extend(numeric_type_param_families(&func.type_params));
        let mut space_params = collect_space_param_defs(self.resolver, genus_type_params);
        space_params.extend(collect_space_param_defs(self.resolver, &func.type_params));
        let mut point_params = collect_point_param_symbols(self.resolver, genus_type_params);
        point_params.extend(collect_point_param_symbols(
            self.resolver,
            &func.type_params,
        ));
        // Keep method-local descriptor ordinals stable for other backends; append
        // the unshadowed owner descriptors for witnesses of associated supplies.
        let mut shape_type_params = func.type_params.clone();
        let has_forwarded_supply = self.access_state.member_owner.is_some_and(|owner| {
            self.resolver
                .assoc_size_supplies(owner)
                .is_some_and(|rows| {
                    rows.iter()
                        .any(|row| matches!(row.supply, crate::scope::AssocSizeSupply::ParamRef(_)))
                })
        });
        if has_forwarded_supply {
            shape_type_params.extend(
                genus_type_params
                    .iter()
                    .filter(|owner| {
                        !func
                            .type_params
                            .iter()
                            .any(|param| param.name == owner.name)
                    })
                    .cloned(),
            );
        }
        let scope_frame = FunctionScopeFrame {
            def_id: Some(def_id),
            generics: GenericParamContext {
                kinds: func
                    .type_params
                    .iter()
                    .map(|param| (param.name, param.kind))
                    .collect(),
                genus_param_kinds: genus_type_params
                    .iter()
                    .map(|param| (param.name, param.kind))
                    .collect(),
                policy_domains: collect_policy_domains(genus_type_params, &func.type_params),
                numeric_params,
                width_params: width_params(genus_type_params, &func.type_params),
                space_params,
                point_params,
            },
            size_params: SizeParamContext::from_type_params(&func.type_params),
            generic_bounds: GenericBoundsContext::default(),
            shape_sources: ShapeParamSources::default(),
            witness_param_scope_depth: None,
        };
        self.with_function_scope(scope_frame, |tc| {
            tc.validate_numeric_type_param_defaults(&func.type_params);
            tc.fn_scope.generic_bounds = tc.collect_validated_generic_bounds(&func.type_params);
            tc.push_scope();
            tc.fn_scope.witness_param_scope_depth = Some(tc.scopes.depth().saturating_sub(1));
            // Signature extents cannot depend on runtime value parameters. Keep
            // their spellings available for a diagnostic suggesting size parameters.
            let value_param_names: Vec<radix_lexer::Symbol> =
                func.params.iter().map(|param| param.name).collect();
            for (idx, param) in func.params.iter_mut().enumerate() {
                tc.reject_tensor_edge_policy_value_type(param.ty, param.span);
                tc.validate_applied_policy_args(param.ty, param.span);
                tc.validate_point_types_in_type(param.ty, param.span);
                tc.reject_signature_value_name_extents(param.ty, &value_param_names, param.span);
                if let Some(default) = &mut param.default {
                    let site = StoreSite::new(HirStoreKind::ParameterDefault).named(param.name);
                    let default_ty = tc.check_store_expr(default, param.ty, site);
                    tc.unify_assign_issue(
                        default_ty,
                        param.ty,
                        default.span,
                        radix_diagnostics::DiagnosticId::ParameterDefaultTypeMismatch,
                    );
                }
                let scalar_text = tc.interval_bound_param_is_scalar_text(&func_name, idx, param.ty);
                // Caller-mutating parameters and exclusive value carriers permit
                // writes; ordinary and shared-reference parameters remain read-only.
                let mutable = matches!(param.mode, HirParamMode::Mut)
                    || tc.types.is_exclusive_value(param.ty);
                if !mutable {
                    tc.read_only_param_roots.insert(param.def_id);
                }
                // A `copy` parameter duplicates at entry, so identity-bearing members
                // cannot be hidden in its payload. Generic payloads are decided at
                // call sites, where their actual types are available.
                tc.refuse_copy_slot_of_nonduplicable(param.ty, param.span);
                tc.warn_union_annotation_guardrails(param.ty, param.span);
                tc.check_hashable_keys(param.ty, param.span);
                tc.record_binding_name(param.def_id, param.name);
                // A bare optional parameter receives none when omitted. A defaulted
                // parameter instead receives its default and keeps the declared type.
                let binding_ty = if param.optional
                    && param.default.is_none()
                    && tc.types.nullable_inner(param.ty).is_none()
                {
                    tc.types.option(param.ty)
                } else {
                    param.ty
                };
                tc.insert_binding_with_scalar(param.def_id, binding_ty, scalar_text, mutable);
            }
            if let Some(param) = &func.cli_args {
                tc.record_binding_name(param.def_id, param.name);
                tc.insert_binding(param.def_id, param.ty);
            }

            // The `unsafe` tier drops the index checks the checker cannot
            // prove, so an unproven index there is not advisory.
            let unchecked_indexing = func.is_kernel
                && tc.interner.is_some_and(|interner| {
                    radix_hir::kernel_tier_of(annotations, interner).allows_unchecked_indexing()
                });
            let frame = BodyFrame::for_function(
                func.is_kernel,
                tc.air_lane_defs.contains(&def_id),
                CallableSuspension::from_flags(func.is_async, func.is_generator),
                unchecked_indexing,
                func.ret_ty,
                func.err_ty,
            );
            let ((), inferred) = tc.with_body_frame(frame, |tc| {
                tc.install_function_shape_sources(&shape_type_params, &func.params);
                if let Some(ret) = func.ret_ty {
                    tc.reject_tensor_edge_policy_value_type(ret, radix_lexer::Span::default());
                    tc.validate_applied_policy_args(ret, radix_lexer::Span::default());
                    tc.validate_point_types_in_type(ret, radix_lexer::Span::default());
                    // Return extents cannot remotely bind runtime value parameters any
                    // more than parameter extents can.
                    tc.reject_signature_value_name_extents(
                        ret,
                        &value_param_names,
                        radix_lexer::Span::default(),
                    );
                }
                if let Some(err) = func.err_ty {
                    tc.reject_tensor_edge_policy_value_type(err, radix_lexer::Span::default());
                    tc.validate_applied_policy_args(err, radix_lexer::Span::default());
                    tc.validate_point_types_in_type(err, radix_lexer::Span::default());
                }
                if !func.field_walk_template
                    && let Some(body) = &mut func.body
                {
                    tc.check_test_block(body, None, func.test.as_ref());
                    tc.flush_static_fact_degradations(body);
                }
            });

            // Declaration metadata uses body channels in HIR, but callers consume a
            // promise/cursor boundary for async/generator functions. Update both views
            // only when the authored return annotation was absent.
            if !func.field_walk_template && func.ret_ty.is_none() {
                let ret_ty = inferred.unwrap_or(tc.vacuum_type());
                func.ret_ty = Some(ret_ty);
                let (ret, err) = tc.callable_boundary_return(
                    ret_ty,
                    func.err_ty,
                    func.is_async,
                    func.is_generator,
                );
                if let Some(sig) = tc.callables.functions.get_mut(&def_id) {
                    sig.ret = ret;
                    sig.err = err;
                }
            }

            tc.pop_scope();
        });
    }

    /// Check a global value initializer and record its declaration type.
    ///
    /// `def_id` identifies this HIR declaration in the collected module; `HirConst`
    /// also carries top-level variable forms. An annotation supplies the store
    /// expectation and remains the declared type even after a mismatch diagnostic.
    /// Without one, the expression synthesizes the type. Both `const_item.ty` and
    /// `consts[def_id]` receive the result, including any recovery/error type,
    /// for later path lookup and finalization. This does not install a lexical
    /// binding for ordinary initializers or prove compile-time evaluability.
    ///
    /// A present `statica` marks an annotated initializer's store site as
    /// compile-time; this routine does not execute the initializer. Store checking
    /// can fold constants or insert implicit store expressions. Conversion-directed
    /// initialization temporarily exposes the target binding in a local scope.
    /// All expression and store errors accumulate without withholding the type.
    pub fn check_const(&mut self, def_id: DefId, const_item: &mut radix_hir::HirConst) {
        if const_item.statica.as_ref().is_some_and(|s| s.size_decl) {
            let ty = self.check_expr(&mut const_item.value);
            if let Some(value) = self.check_static_size_initializer(&const_item.value, ty) {
                self.const_values.static_size_values.insert(def_id, value);
                self.const_values
                    .const_int_values
                    .insert(def_id, i128::from(value));
                self.const_values.module_const_ints.insert(def_id);
                const_item.value.kind =
                    HirExpressionKind::Literal(radix_hir::HirLiteral::Int(value));
            }
            self.const_values
                .consts
                .insert(def_id, const_item.ty.unwrap_or(ty));
            return;
        }
        if let Some(ty) = const_item.ty {
            self.reject_tensor_edge_policy_value_type(ty, const_item.value.span);
            self.validate_applied_policy_args(ty, const_item.value.span);
            self.validate_point_types_in_type(ty, const_item.value.span);
        }
        let ty = if let Some(annotated) = const_item.ty {
            // A typed static initializer states a compile-time fact; a typed
            // top-level variable initializer uses the ordinary store boundary.
            let site = StoreSite::new(HirStoreKind::Declaration).named(const_item.name);
            let site = if const_item.statica.is_some() {
                site.compile_time()
            } else {
                site
            };
            // Typed `sit T x ↤ y` at item scope is conversion-directed
            // initialization, not assignment to a constant. Expose the
            // binding only while the initializer is checked so lvalue
            // resolution does not fire SEM020, then drop it so later
            // assignment still reports assignment_to_constant.
            let value_ty = if matches!(
                const_item.value.kind,
                HirExpressionKind::ConversionAssign { .. }
                    | HirExpressionKind::ShapedConversionAssign(_)
            ) {
                self.push_scope();
                self.insert_binding_with_scalar(def_id, annotated, false, const_item.mutable);
                let value_ty = self.check_store_expr(&mut const_item.value, annotated, site);
                self.pop_scope();
                value_ty
            } else {
                self.check_store_expr(&mut const_item.value, annotated, site)
            };
            if value_ty != self.error_type
                || !matches!(
                    const_item.value.kind,
                    HirExpressionKind::ShapedConversion(_)
                        | HirExpressionKind::ShapedConversionAssign(_)
                )
            {
                self.unify_assign_issue(
                    value_ty,
                    annotated,
                    const_item.value.span,
                    radix_diagnostics::DiagnosticId::ConstantAnnotationMismatch,
                );
            }
            annotated
        } else {
            self.check_expr(&mut const_item.value)
        };

        if !const_item.mutable
            && let Some(len) = self.decoded_text_literal_len(&const_item.value)
        {
            self.const_values.const_text_lengths.insert(def_id, len);
        }
        const_item.ty = Some(ty);
        self.const_values.consts.insert(def_id, ty);
    }

    /// Type a `praefixum` initializer in a synchronous return context.
    ///
    /// For a block, `expected == Some(T)` makes `redde` check against `T`; `None`
    /// enables inference from return statements and defaults to `vacuum` if none
    /// contribute. A block tail is checked but does not determine this result.
    /// The result is written to `inner.ty`, including after diagnostics.
    ///
    /// The block has a fresh scope with no alternate-exit sink, generator mode,
    /// await permission, or main frame; the previous contexts are restored on
    /// normal return. Other enclosing metadata, including device and generic
    /// context, is not cleared here. The `praefixum` pass checks purity and capture
    /// eligibility separately; a fresh lexical scope is not proof of isolation.
    /// A non-block recovery input delegates to ordinary expression checking
    /// without using `expected`. All supplied type IDs must belong to this checker.
    pub fn check_praefixum(
        &mut self,
        inner: &mut radix_hir::HirExpression,
        expected: Option<TypeId>,
    ) -> TypeId {
        let HirExpressionKind::Block(body) = &mut inner.kind else {
            return self.check_expr(inner);
        };
        let return_channel = match expected {
            Some(ty) => ReturnChannel::Expected(ty),
            None => ReturnChannel::Infer(None),
        };
        let ((), inferred) =
            self.with_body_frame(self.nested_body_frame(return_channel, None), |tc| {
                tc.push_scope();
                // This is a statement-return initializer, not an expression-bodied closure:
                // checking the tail must not silently make it the initializer's result.
                tc.check_block(body, None);
                tc.pop_scope();
            });
        let ty = expected.or(inferred).unwrap_or_else(|| self.vacuum_type());
        inner.ty = Some(ty);
        ty
    }

    /// Dispatch body-bearing items using metadata already gathered by `collect`.
    ///
    /// Functions and global values use their declaration checkers. Structs check
    /// JSON contracts, declared field types and defaults, then methods under the
    /// struct's member-access ownership and type parameters. Field defaults use
    /// compile-time store sites and never replace their declared field types.
    /// The enclosing member owner is restored after the struct.
    ///
    /// Other item kinds are unchanged here; aliases, enums, interfaces, and imports
    /// rely on collection/resolution and their dedicated checks. This is not a
    /// structural validator for every declaration. Item and child definition IDs,
    /// type IDs, and symbols must match the checker's collected module. Diagnostics
    /// accumulate and mutations are retained for program-level finalization.
    pub fn check_item(&mut self, item: &mut HirItem) {
        match &mut item.kind {
            HirItemKind::Function(func) => {
                self.check_function(item.def_id, &item.annotations, func, &[]);
            }
            HirItemKind::Constant(const_item) => self.check_const(item.def_id, const_item),
            HirItemKind::Struct(struct_item) => {
                // Field defaults and methods execute within the type's access
                // boundary, so its private members are visible while checking them.
                let numeric_params = numeric_type_param_families(&struct_item.type_params);
                let width_params = width_params(&struct_item.type_params, &[]);
                // The closure mutably borrows the struct, so the genus's size
                // parameters travel into the member scope as an owned copy.
                let genus_type_params = struct_item.type_params.clone();
                self.with_struct_member_scope(
                    item.def_id,
                    numeric_params,
                    width_params,
                    &genus_type_params,
                    |tc| {
                        tc.validate_numeric_type_param_defaults(&struct_item.type_params);
                        for contract in &struct_item.implements {
                            for arg in &contract.args {
                                tc.validate_applied_policy_args(*arg, item.span);
                            }
                        }
                        tc.check_json_struct_contract(item.def_id, struct_item);
                        for field in &mut struct_item.fields {
                            tc.reject_tensor_edge_policy_value_type(field.ty, item.span);
                            tc.validate_applied_policy_args(field.ty, item.span);
                            tc.validate_point_types_in_type(field.ty, item.span);
                            tc.check_hashable_keys(field.ty, item.span);
                            if let Some(init) = &mut field.init {
                                let site = StoreSite::new(HirStoreKind::Field)
                                    .named(field.name)
                                    .compile_time();
                                // Only checked associated-size supplies may use the
                                // owner's size parameters in an initializer.
                                let checked_supply =
                                    tc.resolver.assoc_size_supplies(item.def_id).is_some_and(
                                        |rows| rows.iter().any(|row| row.name == field.name),
                                    );
                                let saved = (!checked_supply)
                                    .then(|| std::mem::take(&mut tc.fn_scope.size_params));
                                let init_ty = tc.check_store_expr(init, field.ty, site);
                                if let Some(saved) = saved {
                                    tc.fn_scope.size_params = saved;
                                }
                                tc.unify_assign_issue(
                                    init_ty,
                                    field.ty,
                                    init.span,
                                    radix_diagnostics::DiagnosticId::FieldDefaultTypeMismatch,
                                );
                            }
                        }
                        for method in &mut struct_item.methods {
                            tc.check_function(
                                method.def_id,
                                &method.annotations,
                                &mut method.func,
                                &struct_item.type_params,
                            );
                        }
                    },
                );
            }
            HirItemKind::Enum(enum_item) => {
                self.validate_numeric_type_param_defaults(&enum_item.type_params);
                for field in &enum_item.commune_fields {
                    self.validate_applied_policy_args(field.ty, field.span);
                    self.validate_point_types_in_type(field.ty, field.span);
                }
                for variant in &enum_item.variants {
                    for field in &variant.fields {
                        self.validate_applied_policy_args(field.ty, field.span);
                        self.validate_point_types_in_type(field.ty, field.span);
                    }
                }
            }
            HirItemKind::Interface(interface_item) => {
                self.validate_numeric_type_param_defaults(&interface_item.type_params);
                for method in &interface_item.methods {
                    for param in &method.params {
                        self.validate_applied_policy_args(param.ty, param.span);
                        self.validate_point_types_in_type(param.ty, param.span);
                    }
                    if let Some(ret) = method.ret_ty {
                        self.validate_applied_policy_args(ret, method.span);
                        self.validate_point_types_in_type(ret, method.span);
                    }
                    if let Some(err) = method.err_ty {
                        self.validate_applied_policy_args(err, method.span);
                        self.validate_point_types_in_type(err, method.span);
                    }
                }
            }
            HirItemKind::TypeAlias(alias_item) => {
                self.validate_numeric_type_param_defaults(&alias_item.type_params);
                self.validate_applied_policy_args(alias_item.ty, item.span);
                self.validate_point_types_in_type(alias_item.ty, item.span);
            }
            HirItemKind::Space(space) => {
                if space.derived.is_some() {
                    let _ = self.try_check_derived_space_decl(item.def_id, space, true);
                } else {
                    self.check_base_space_decl(item.def_id, item.span, space);
                }
            }
            _ => {}
        }
    }
}

/// Collect HIR type parameter identities and families for the active generic scope.
pub(super) fn width_params(
    genus_params: &[radix_hir::HirTypeParam],
    function_params: &[radix_hir::HirTypeParam],
) -> FxHashMap<DefId, (Symbol, Option<radix_syntax::NumericParamKind>)> {
    genus_params
        .iter()
        .chain(function_params)
        .filter(|param| param.kind == radix_syntax::GenericParamKind::Type)
        .map(|param| {
            (
                param.def_id,
                (param.name, param.constraint.numeric_family()),
            )
        })
        .collect()
}

/// Numeric-family markers declared on one generic row, keyed by parameter name.
pub(super) fn numeric_type_param_families(
    params: &[radix_hir::HirTypeParam],
) -> FxHashMap<Symbol, radix_syntax::NumericParamKind> {
    params
        .iter()
        .filter_map(|param| Some((param.name, param.constraint.numeric_family()?)))
        .collect()
}

pub(super) fn collect_space_param_defs(
    resolver: &crate::Resolver,
    params: &[radix_hir::HirTypeParam],
) -> FxHashSet<DefId> {
    params
        .iter()
        .filter(|param| resolver.is_space_witness_param(param.def_id))
        .map(|param| param.def_id)
        .collect()
}

pub(super) fn collect_point_param_symbols(
    resolver: &crate::Resolver,
    params: &[radix_hir::HirTypeParam],
) -> FxHashSet<Symbol> {
    params
        .iter()
        .filter(|param| resolver.is_point_type_param(param.def_id))
        .map(|param| param.name)
        .collect()
}

/// Active policy domains visible in a function body, combining enclosing genus
/// parameters with function-local parameters (which shadow enclosing names).
fn collect_policy_domains(
    genus_type_params: &[radix_hir::HirTypeParam],
    func_type_params: &[radix_hir::HirTypeParam],
) -> FxHashMap<Symbol, radix_types::PolicyDomain> {
    let mut domains = FxHashMap::default();
    for param in genus_type_params {
        if let Some(domain) = param.domain.as_ref() {
            domains.insert(param.name, policy_domain_of_hir_param(domain));
        }
    }
    for param in func_type_params {
        if let Some(domain) = param.domain.as_ref() {
            domains.insert(param.name, policy_domain_of_hir_param(domain));
        } else {
            // A method parameter shadowing a genus parameter must not inherit the
            // enclosing genus's policy domain.
            domains.remove(&param.name);
        }
    }
    domains
}

/// Resolved domain of one declared generic parameter, carrying the written
/// domain kind: a named enum domain keeps authored member identities while a
/// listed domain resolves reduction members to builtin identities.
fn policy_domain_of_hir_param(domain: &radix_hir::HirTypeParamDomain) -> radix_types::PolicyDomain {
    match domain {
        radix_hir::HirTypeParamDomain::Named { members, .. } => {
            radix_types::PolicyDomain::named(members.clone())
        }
        radix_hir::HirTypeParamDomain::Members(members) => {
            radix_types::PolicyDomain::listed(members.clone())
        }
    }
}

#[cfg(test)]
#[path = "width_param_test.rs"]
mod width_param_test;
