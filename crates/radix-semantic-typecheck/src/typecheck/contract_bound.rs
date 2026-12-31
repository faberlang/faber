//! Contract-reference validation, bounded member lookup, and generic witness checks.
//!
//! `collect.rs` supplies interface methods, ordered owner type parameters, and
//! struct method rows. Every definition, type handle, and symbol must belong to
//! the same resolver/type-table/interner context as the checker. Kind and arity
//! validation filters malformed references before they enter an active bound
//! scope or a local struct's declared-contract table; it does not validate the
//! supplied argument types or their constraints. Method conformance is checked
//! separately, and its diagnostics do not erase declared membership.
//!
//! `item.rs` installs a callable's bounds while checking defaults and its body,
//! then restores the previous scope on normal return. `call.rs` looks up a bounded
//! parameter's method here, substituting contract arguments into its signature.
//! This lookup returns a `FuncSig`, not the interface's axis/availability metadata.
//! `generic.rs` supplies inferred or explicit witnesses after call inference;
//! membership requires the declared contract identity and equal arguments, or a
//! built-in exception dispatched by `ordering.rs` (including closing). Matching
//! method shapes alone are insufficient. Witness inference and runtime dispatch
//! belong elsewhere; this module neither emits dispatch code nor executes calls.
//!
//! Failures accumulate diagnostics rather than returning a phase-level error.
//! Invalid references are excluded from the lists built here, unrecognized member
//! lookup returns `None`, and failed witness bounds do not poison known call result
//! types. Substitution/formatting may intern types or fresh inference holes, and
//! recognized method calls annotate argument HIR. Mutations are not rolled back;
//! the diagnostic stream, not a populated table or returned type, records refusal.
//! There is no file or process I/O. Arena handles and alias/reference chains must
//! be valid and acyclic; invalid indices can panic, and wrapper walks have no
//! independent cycle diagnostic.

use handroll::FxHashMap;
use radix_hir::{HirCallArg, HirTypeParam, HirTypeParamConstraint};
use radix_lexer::Symbol;
use radix_types::{AppliedArg, ContractRef, FuncSig, Type, TypeId, TypeParamConstraint};

use super::{InterfaceMethodInfo, TypeChecker};
use crate::SemanticErrorKind;

impl TypeChecker<'_> {
    /// Check that a contract reference names a collected interface at its exact arity.
    ///
    /// All applicable interface and type-parameter rows must already be collected.
    /// A missing interface emits `implet_requires_implendum`; a wrong argument
    /// count emits `implet_contract_arity`, both as type-mismatch diagnostics at
    /// `span`. Returns false after one diagnostic for this reference, or true
    /// without diagnostics. A missing parameter row implies zero parameters.
    /// This does not check method conformance or validate argument types/bounds;
    /// callers must drop false-returning references from usable contract lists.
    pub(super) fn validate_contract_ref(
        &mut self,
        contract: &ContractRef,
        span: radix_lexer::Span,
    ) -> bool {
        if !self.contracts.interfaces.contains_key(&contract.contract) {
            self.error_id(
                SemanticErrorKind::TypeMismatch,
                radix_diagnostics::DiagnosticId::ImplementsRequiresInterface,
                span,
            );
            return false;
        }
        let expected = self
            .nominals
            .type_params_by_def
            .get(&contract.contract)
            .map_or(0, Vec::len);
        if expected != contract.args.len() {
            let name = self.contract_display_name(contract.contract);
            self.error_id_with_args(
                SemanticErrorKind::TypeMismatch,
                radix_diagnostics::DiagnosticId::ImplementsContractArity,
                span,
                &[
                    ("contract", name),
                    ("expected", expected.to_string()),
                    ("found", contract.args.len().to_string()),
                ],
            );
            return false;
        }
        true
    }

    /// Validate a callable's generic `implet` bounds and build its [`GenericBoundsContext`].
    ///
    /// Requires collected interfaces and owner parameter rows. Invalid references
    /// diagnose at their type parameter's span and are removed. Parameters with
    /// other constraint kinds have no row; an `implet` parameter retains an empty
    /// row if all its references were rejected.
    pub(super) fn collect_validated_generic_bounds(
        &mut self,
        type_params: &[HirTypeParam],
    ) -> super::GenericBoundsContext {
        let mut bounds = FxHashMap::default();
        for param in type_params {
            let HirTypeParamConstraint::Implements(contracts) = &param.constraint else {
                continue;
            };
            let valid: Vec<ContractRef> = contracts
                .iter()
                .filter(|contract| self.validate_contract_ref(contract, param.span))
                .cloned()
                .collect();
            bounds.insert(param.name, valid);
        }
        super::GenericBoundsContext { bounds }
    }

    /// Check a method call found through a type parameter's active contract bounds.
    ///
    /// Returns `None` without checking arguments if the receiver has no active
    /// bound row or no contract supplies this method. Otherwise substitutes the
    /// signature, checks/annotates arguments, and checks alternate-exit handling.
    /// A refused failable call returns `Some(error_type)`; other argument or sink
    /// diagnostics can coexist with `Some` of the resolved return type. `Some`
    /// therefore means the lookup handled this call, not that checking succeeded.
    /// This path has no explicit generic-argument input and does not run the
    /// general generic-call instantiator or consult interface axis/availability
    /// metadata. Its argument checks also do not enforce explicit access markers.
    pub(super) fn check_bound_method_call(
        &mut self,
        receiver_ty: TypeId,
        name: Symbol,
        args: &mut [HirCallArg],
        span: radix_lexer::Span,
    ) -> Option<TypeId> {
        let sig = self.bound_method_signature(receiver_ty, name)?;
        self.check_call_args(&sig, args, span);
        if self.reject_failable_call(&sig, span) {
            return Some(self.error_type);
        }
        Some(self.resolve_inferred_type(sig.ret))
    }

    /// Find a method through active bounds and substitute the contract's type arguments.
    ///
    /// Resolves the receiver's inference state and follows access markers and
    /// references to a parameter in `current_generic_bounds`; outer aliases are
    /// resolved too. The first bound in stored order whose interface declares
    /// `name` wins; competing declarations are not compared for ambiguity. Owner
    /// parameter names are zipped with the bound arguments, so callers must have
    /// validated contract arity first. An empty bound row contributes no methods.
    ///
    /// Returns `None` on no applicable parameter, bound, or method without a
    /// diagnostic. Substitution may intern types or fresh inference variables;
    /// it does not check arguments, visibility, or method availability. A missing
    /// owner-parameter row is not diagnosed: any unbound symbol reached by
    /// substitution can become a fresh hole instead of remaining rigid.
    pub(super) fn bound_method_signature(
        &mut self,
        receiver_ty: TypeId,
        name: Symbol,
    ) -> Option<FuncSig> {
        let param = self.bounded_param_of(receiver_ty)?;
        let bounds = self.fn_scope.generic_bounds.bounds.get(&param)?.clone();
        for bound in bounds {
            let Some(sig) = self
                .contracts
                .interfaces
                .get(&bound.contract)
                .and_then(|methods| methods.get(&name))
                .map(|method| method.sig.clone())
            else {
                continue;
            };
            let mut vars: FxHashMap<Symbol, TypeId> = self
                .nominals
                .type_params_by_def
                .get(&bound.contract)
                .map(|params| {
                    params
                        .iter()
                        .copied()
                        .zip(bound.args.iter().copied())
                        .collect()
                })
                .unwrap_or_default();
            return Some(self.substitute_func_sig(&sig, &mut vars, None));
        }
        None
    }

    /// Diagnose missing or signature-incompatible methods for declared contracts.
    ///
    /// `contracts` must have passed `validate_contract_ref`, and `def_id` must
    /// have its struct method row collected. Missing interface rows are skipped
    /// defensively. Contract owner parameters are substituted before comparing
    /// signatures; methods are sorted by source span for local diagnostic order.
    /// Equal or synthetic spans retain the underlying map's unspecified order.
    /// Each missing or mismatched method emits its own type-mismatch diagnostic
    /// at the owner's `span`, with genus, contract, and method names. Each
    /// declared size row without a matching checked supply emits its own
    /// diagnostic with genus, contract, and size names; an ordinary const or
    /// instance field of the same name does not satisfy the row.
    ///
    /// Does not inspect bodies, visibility, receivers, availability gates, or
    /// axis bitmaps, and does not remove declarations from membership tables.
    /// An empty contract slice has no effect. Formatting and substitution may
    /// intern types even though this method returns no result.
    pub(super) fn check_impled_conformance(
        &mut self,
        def_id: radix_hir::DefId,
        span: radix_lexer::Span,
        contracts: &[radix_types::ContractRef],
    ) {
        let genus = self
            .function_display_name(def_id)
            .unwrap_or_else(|| format!("Def{}", def_id.0));
        for contract in contracts {
            // Imported contracts without a size snapshot must never be treated as
            // having no requirements. Continue checking any available methods.
            if !self
                .contracts
                .interface_sizes
                .contains_key(&contract.contract)
            {
                self.error_id(
                    SemanticErrorKind::TypeMismatch,
                    radix_diagnostics::DiagnosticId::PackageFeatureNotYet,
                    span,
                );
            }
            let Some(interface) = self.contracts.interfaces.get(&contract.contract) else {
                continue;
            };
            let mut rows: Vec<(Symbol, InterfaceMethodInfo)> = interface
                .iter()
                .map(|(name, info)| (*name, info.clone()))
                .collect();
            rows.sort_by_key(|(_, info)| (info.span.start, info.span.end));
            let vars: FxHashMap<Symbol, TypeId> = self
                .nominals
                .type_params_by_def
                .get(&contract.contract)
                .map(|params| {
                    params
                        .iter()
                        .copied()
                        .zip(contract.args.iter().copied())
                        .collect()
                })
                .unwrap_or_default();
            let contract_name = self.contract_display(contract);
            let owner_args = [
                (crate::error::ARG_GENUS, genus.clone()),
                ("contract", contract_name.clone()),
            ];
            // A contract size row is satisfied only by a checked supply recorded
            // against the implementing genus. An ordinary const or an instance
            // field of the same name is an impostor: it never reaches the
            // resolver's supply rows, so the row stays unsatisfied.
            let sizes = self
                .contracts
                .interface_sizes
                .get(&contract.contract)
                .cloned()
                .unwrap_or_default();
            let supplies = self.resolver.assoc_size_supplies(def_id);
            for name in sizes {
                let supplied = supplies.is_some_and(|rows| rows.iter().any(|row| row.name == name));
                if !supplied {
                    let size = self.interner.map_or_else(
                        || "?".to_owned(),
                        |interner| interner.resolve(name).to_owned(),
                    );
                    self.error_id_with_args(
                        SemanticErrorKind::TypeMismatch,
                        radix_diagnostics::DiagnosticId::ImplementsMissingAssocSize,
                        span,
                        &[owner_args[0].clone(), owner_args[1].clone(), ("size", size)],
                    );
                }
            }
            for (name, info) in rows {
                // Keep fresh substitutions local to one method. Symbols absent
                // from the owner's argument map must not share newly allocated
                // inference holes across otherwise independent method checks.
                let expected = self.substitute_func_sig(&info.sig, &mut vars.clone(), None);
                let method = self.interner.map_or_else(
                    || "?".to_owned(),
                    |interner| interner.resolve(name).to_owned(),
                );
                let found = self
                    .nominals
                    .structs
                    .get(&def_id)
                    .and_then(|struct_info| struct_info.methods.get(&name))
                    .cloned();
                match found {
                    None => {
                        self.error_id_with_args(
                            SemanticErrorKind::TypeMismatch,
                            radix_diagnostics::DiagnosticId::ImplementsMissingMethod,
                            span,
                            &[
                                ("genus", genus.clone()),
                                ("contract", contract_name.clone()),
                                ("method", method),
                            ],
                        );
                    }
                    Some(found) => {
                        if self.impled_signatures_match(&expected, &found) {
                            continue;
                        }
                        let expected_text = self.format_func_sig(&expected);
                        let found_text = self.format_func_sig(&found);
                        self.error_id_with_args(
                            SemanticErrorKind::TypeMismatch,
                            radix_diagnostics::DiagnosticId::ImplementsMethodSignatureMismatch,
                            span,
                            &[
                                owner_args[0].clone(),
                                owner_args[1].clone(),
                                ("method", method),
                                ("expected", expected_text),
                                ("found", found_text),
                            ],
                        );
                    }
                }
            }
        }
    }

    /// Compare the signature properties enforced by nominal method conformance.
    ///
    /// Requires equal value/generic parameter counts, async/generator flags,
    /// alternate-exit presence, and parameter mode/optionality/`sponte`. All
    /// parameter and result types are compared by semantic equality after
    /// inference resolution, not by assignability or variance. In particular,
    /// parameter/result types are not widened as they can be at a call boundary.
    /// Generic descriptor contents are not compared beyond their count. Axis
    /// flags, receivers, and visibility are not carried by `FuncSig` and are not
    /// checked here.
    /// Keeping this separate from general call-signature compatibility preserves
    /// the additional `sponte` and generic-parameter-count checks.
    fn impled_signatures_match(&self, expected: &FuncSig, found: &FuncSig) -> bool {
        if expected.params.len() != found.params.len()
            || expected.type_params.len() != found.type_params.len()
            || expected.is_async != found.is_async
            || expected.is_generator != found.is_generator
            || (!expected.is_capturing && found.is_capturing)
            || (expected.is_pure && !found.is_pure)
            || (expected.is_readonly && !found.is_readonly)
            || (expected.is_static && !found.is_static)
        {
            return false;
        }
        match (expected.err, found.err) {
            (None, None) => {}
            (Some(expected_err), Some(found_err)) => {
                if !self.types.equals(
                    self.resolve_inferred_type(expected_err),
                    self.resolve_inferred_type(found_err),
                ) {
                    return false;
                }
            }
            _ => return false,
        }
        if !self.types.equals(
            self.resolve_inferred_type(expected.ret),
            self.resolve_inferred_type(found.ret),
        ) {
            return false;
        }
        expected
            .params
            .iter()
            .zip(found.params.iter())
            .all(|(expected_param, found_param)| {
                expected_param.mode == found_param.mode
                    && expected_param.optional == found_param.optional
                    && expected_param.sponte == found_param.sponte
                    && self.types.equals(
                        self.resolve_inferred_type(expected_param.ty),
                        self.resolve_inferred_type(found_param.ty),
                    )
            })
    }

    /// Find an actively scoped parameter through inference, access markers, and references.
    ///
    /// A parameter with an empty bound row still qualifies for lookup; its lack
    /// of methods is decided later. Other type shapes return `None`. Reference
    /// recursion assumes well-formed, acyclic wrapper types from the type table.
    pub(super) fn bounded_param_of(&self, ty: TypeId) -> Option<Symbol> {
        let ty = self.resolve_inferred_type(ty);
        let (_, ty) = self.types.peel_access_marker(ty);
        match self.types.get(ty) {
            Type::Param(sym) if self.fn_scope.generic_bounds.bounds.contains_key(sym) => Some(*sym),
            Type::Ref(_, inner) => self.bounded_param_of(*inner),
            _ => None,
        }
    }

    /// Diagnose each solved call witness that fails a declared contract bound.
    ///
    /// `sig` supplies the callee's generic descriptors; `param_vars` maps callee
    /// symbols to call-site witnesses from inference or explicit arguments.
    /// Missing entries and still-unresolved inference/union holes are skipped,
    /// not accepted as proven witnesses; unresolved inference is handled by the
    /// surrounding generic-call machinery. Parameters with other constraints
    /// are ignored here.
    ///
    /// Substitutes all callee variables into each required contract's arguments,
    /// then accepts nominal declarations or the builtin contract exceptions.
    /// Every failed bound emits `generic_type_arg_bound` at `span` with the
    /// rejected witness, parameter, and required contract. This neither changes
    /// `param_vars` nor poisons the known call result, so recovery can continue
    /// without cascading binding errors. Substitution/formatting may intern types.
    pub(super) fn reject_bound_misses(
        &mut self,
        sig: &FuncSig,
        param_vars: &FxHashMap<Symbol, TypeId>,
        span: radix_lexer::Span,
    ) {
        for param in &sig.type_params {
            let TypeParamConstraint::Implements(bounds) = &param.constraint else {
                continue;
            };
            let Some(witness) = param_vars.get(&param.name).copied() else {
                continue;
            };
            let witness = self.resolve_inferred_type(witness);
            if self.is_infer(witness) || self.infer_union_var_of(witness).is_some() {
                // No nominal identity is known yet. Do not turn an unresolved
                // witness into a misleading missing-conformance diagnostic.
                continue;
            }
            for bound in bounds {
                let mut vars = param_vars.clone();
                for witness in vars.values_mut() {
                    *witness = self.resolve_inferred_type(*witness);
                }
                let args: Vec<TypeId> = bound
                    .args
                    .iter()
                    .map(|arg| {
                        let arg = self.substitute_type_params(*arg, &mut vars, None);
                        self.resolve_inferred_type(arg)
                    })
                    .collect();
                let required = ContractRef {
                    contract: bound.contract,
                    args,
                };
                if self.witness_declares_instantiated(witness, &required)
                    || self.builtin_satisfies_contract(witness, &required)
                {
                    continue;
                }
                let param_name = self.interner.map_or_else(
                    || "T".to_owned(),
                    |interner| interner.resolve(param.name).to_owned(),
                );
                let rejected_name = self.format_union_constituent_type(witness);
                let contract = self.contract_display(&required);
                self.invalid_operand_types_with_args(
                    radix_diagnostics::DiagnosticId::GenericTypeArgBound,
                    span,
                    &[
                        ("rejected", rejected_name),
                        ("param", param_name),
                        ("contract", contract),
                    ],
                );
            }
        }
    }

    /// Compare a generic nominal witness's declared bounds after applying its arguments.
    pub(super) fn witness_declares_instantiated(
        &mut self,
        witness: TypeId,
        required: &ContractRef,
    ) -> bool {
        let (_, witness) = self.types.peel_access_marker(witness);
        let Type::Applied(_, arguments) = self.types.get(witness).clone() else {
            return self.witness_declares(witness, required);
        };
        let Some(owner) = self.struct_def_from_type(witness) else {
            return self.witness_declares(witness, required);
        };
        let Some(descriptors) = self
            .resolver
            .generic_param_descriptors(owner)
            .map(<[_]>::to_vec)
        else {
            return self.witness_declares(witness, required);
        };
        if descriptors.len() != arguments.len() {
            return self.witness_declares(witness, required);
        }
        let mut vars = FxHashMap::default();
        let mut sizes = FxHashMap::default();
        for (descriptor, argument) in descriptors.iter().zip(arguments) {
            match (descriptor.sort, argument) {
                (radix_types::GenericParamSort::Type, radix_types::AppliedArg::Type(ty)) => {
                    vars.insert(descriptor.name, self.resolve_inferred_type(ty));
                }
                (radix_types::GenericParamSort::Size, radix_types::AppliedArg::Size(index)) => {
                    sizes.insert(descriptor.name, index);
                }
                _ => return self.witness_declares(witness, required),
            }
        }
        let Some(declared) = self.contracts.implemented_contracts.get(&owner).cloned() else {
            return false;
        };
        declared.iter().any(|bound| {
            bound.contract == required.contract
                && bound.args.len() == required.args.len()
                && bound.args.iter().zip(&required.args).all(|(have, want)| {
                    let have = self.substitute_type_params(*have, &mut vars, Some(&mut sizes));
                    self.types.equals(
                        self.resolve_inferred_type(have),
                        self.resolve_inferred_type(*want),
                    )
                })
        })
    }

    /// Test nominal membership in a struct's declarations or an active parameter's bounds.
    ///
    /// Peels aliases and at most one access wrapper, then looks up an enclosing
    /// parameter's bound row or the underlying struct definition (including
    /// through further references/applied receivers). Interface-typed values do
    /// not supply a declaration row here. Contract identity, argument count, and
    /// inference-resolved argument types must match exactly; matching methods
    /// alone are insufficient. Missing rows return false without a diagnostic;
    /// built-in exceptions are handled by the caller.
    ///
    /// Struct contract arguments are compared as stored: this helper does not
    /// substitute an applied struct witness's own type arguments into them.
    pub(super) fn witness_declares(&self, witness: TypeId, required: &ContractRef) -> bool {
        let (_, witness) = self.types.peel_access_marker(witness);
        let declared = if let Type::Param(sym) = self.types.get(witness) {
            self.fn_scope.generic_bounds.bounds.get(sym)
        } else {
            self.struct_def_from_type(witness)
                .and_then(|def| self.contracts.implemented_contracts.get(&def))
        };
        declared.is_some_and(|contracts| {
            contracts.iter().any(|contract| {
                contract.contract == required.contract
                    && contract.args.len() == required.args.len()
                    && contract
                        .args
                        .iter()
                        .zip(&required.args)
                        .all(|(have, want)| {
                            self.types.equals(
                                self.resolve_inferred_type(*have),
                                self.resolve_inferred_type(*want),
                            )
                        })
            })
        })
    }

    /// Format a resolver-known contract name, falling back to `Def` plus its numeric ID.
    ///
    /// The fallback preserves diagnostic identity when no source spelling can be
    /// recovered; it is not a persistent or portable name for the definition.
    fn contract_display_name(&self, contract: radix_hir::DefId) -> String {
        self.function_display_name(contract)
            .unwrap_or_else(|| format!("Def{}", contract.0))
    }

    /// Format an interface and its supplied arguments for diagnostics.
    ///
    /// Interns an interface type and, for nonempty arguments, an applied type
    /// before using the standard type formatter. Empty arguments print only the
    /// base; this is presentation, not kind or arity validation.
    fn contract_display(&mut self, contract: &ContractRef) -> String {
        let base = self.types.intern(Type::Interface(contract.contract));
        if contract.args.is_empty() {
            return self.format_union_constituent_type(base);
        }
        let applied = self.types.intern(Type::Applied(
            base,
            contract
                .args
                .iter()
                .copied()
                .map(AppliedArg::Type)
                .collect(),
        ));
        self.format_union_constituent_type(applied)
    }
}
