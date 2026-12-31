//! Generic tensor edge-policy requirements and concrete provider validation after body checking.
//!
//! Expression checking in `intrinsics.rs` admits shifted-view `limes<P>` calls (English
//! `edge<P>`) and records builtin, custom, or deferred dispatch in `TensorEdgePolicyTable`.
//! This module collects requirements from deferred calls, iteratively forwards them through
//! recorded generic call bindings, then validates concrete bindings and catalogs their providers.
//! Intrinsic admission, shifted-view provenance, and custom callback signature rules live
//! elsewhere; this pass invokes `check_custom_tensor_edge_policy` rather than duplicating them.
//!
//! Entry requires the body-checked HIR and this checker's matching type arena, generic-call records
//! from `generic.rs`, runtime parameter-use records, and namespace-imported requirements from
//! `call.rs`. Imported types must already use the consumer's arena. Type and symbol handles are
//! analysis-local; alias chains followed without cycle guards must be acyclic. The HIR is borrowed
//! read-only. Only `function_requirements` and `provider_impls` grow in the policy table; per-call
//! dispatch remains unchanged, including deferred entries in generic bodies. Type substitution can
//! intern types or fresh inference holes and outer resolution can compress inference substitutions.
//!
//! Direct and forwarded requirements identify a policy type, tensor element type, and static rank.
//! Provider keys strip outer aliases before exact duplicate suppression. A policy parameter
//! observed in runtime value types is refused: builtin policy markers have no runtime value
//! representation. Direct refused requirements are omitted, while refused forwarding retains the
//! requirement so later checking still sees it. Concrete marker misuse and invalid custom policies
//! append operand-type diagnostics and suppress the affected providers. Other calls continue;
//! partial tables are not a certificate of successful analysis, and mutations are not rolled back.
//! There is no file I/O, process execution, or runtime callback execution here.
//!
//! `typecheck_with_config` in `mod.rs` runs this after all bodies and nullable-field finalization,
//! before exporting the table even on diagnostic paths. The neutral row types live in
//! `radix_hir::tensor_edge_policy`. Downstream MIR specialization in
//! `crates/radix-mir-lower/src/lower/monomorphize.rs` requires a unique checked provider for each
//! concrete deferred call; this pass does not rewrite generic bodies or certify target support.

use super::{
    DefId, FxHashMap, FxHashSet, GenericWitness, HirExpression, HirExpressionKind, HirFunction,
    HirItem, HirItemKind, HirModule, ResolvedGenericBinding, Symbol, Type, TypeChecker, TypeId,
    TypeTable,
};
use radix_hir::visit::{HirVisitor, walk_expr, walk_function, walk_item, walk_method};
use radix_hir::{TensorEdgePolicyProviderImpl, TensorEdgePolicyRequirement};

/// Generic-call witnesses retained until all local policy requirements are known.
///
/// `generic.rs` records this alongside a `ResolvedGenericCall` whenever binding resolution
/// succeeds with a nonempty vector, whether or not the call selects a policy. This is a snapshot
/// of binding witnesses, not proof that the entire call passed typechecking. Definition IDs,
/// symbols, and type witnesses must belong to the checker's coherent analysis; imported callee
/// IDs must match the imported requirement map. Witnesses remain authoritative for substitution;
/// this pass does not repeat inference or infer policy identities from source spellings.
#[derive(Debug, Clone)]
pub(super) struct GenericPolicyCall {
    /// Enclosing function or method definition, used to own forwarded requirements.
    ///
    /// `None` means checking occurred outside a named function, for example in module entry.
    /// Such calls can discharge concrete providers but cannot acquire forwarded requirements.
    pub caller: Option<DefId>,
    /// Definition used to look up local or imported callee requirements.
    ///
    /// `None` means no policy callee identity was retained, not an unknown provider to guess.
    /// Requirement lookup is skipped, and any type binding containing a builtin marker is refused.
    pub callee: Option<DefId>,
    /// Diagnostic location supplied by call checking, also used for imported calls.
    ///
    /// Every refused binding at this call reports here; the span is not a unique row key.
    pub span: radix_lexer::Span,
    /// Callee formal names and their resolved witnesses in declaration order.
    ///
    /// The producer records nonempty vectors; an empty vector contributes nothing in this pass.
    /// Only type witnesses participate here. Size witnesses and binding-source metadata are
    /// retained from call checking but do not drive policy forwarding or element substitution.
    pub bindings: Vec<ResolvedGenericBinding>,
}

/// One usable policy call recovered from HIR and its preexisting dispatch entry.
///
/// The result type supplies the element type after `limes` removes the shift's optional layer.
/// The collector does not recheck admission or callback signatures; concrete dispatch is trusted
/// from expression checking, while deferred dispatch becomes a requirement if it has an owner.
#[derive(Clone, Copy)]
struct DirectPolicyFact {
    /// Owning function or method installed by the visitor, including its defaults.
    /// `None` means no named owner; a deferred policy then contributes no requirement.
    owner: Option<DefId>,
    /// Closure bodies have their own MIR function and do not inherit the owner’s key.
    in_closure: bool,
    /// Source span of the resolution call, where an invalid deferred policy
    /// reports.
    span: radix_lexer::Span,
    /// The type naming the requirement or provider row: for a deferred
    /// (generic) policy the parameter type recorded at the call, otherwise
    /// the written type argument.
    policy_type: TypeId,
    /// Element type of the resolved tensor result the policy serves.
    element_type: TypeId,
    /// Number of dimensions recognized by `tensor_shape_rank_from_index`.
    /// Zero is an empty dimension tuple, not an unknown-rank sentinel.
    rank: usize,
    /// Previously checked dispatch, possibly still deferred to a generic type parameter.
    policy: crate::ResolvedTensorEdgePolicy,
}

/// Read-only HIR sweep collecting direct calls and forwarding-eligible parameter names.
///
/// Function items and methods install their own definition identity. Struct parameters augment
/// each method's type-sorted parameters for forwarding; they are not inferred from value types.
/// The standard HIR walkers determine expression coverage, including defaults and annotations
/// they visit. This collector does not enter type-arena children or load imported function bodies.
struct PolicyUsageCollector<'a> {
    /// The edge-policy side table; read for the resolution recorded at each
    /// call site.
    policies: &'a crate::TensorEdgePolicyTable,
    /// Type arena backing every `TypeId` read here.
    types: &'a TypeTable,
    /// Current function or method definition; `None` in module entry and other unowned contexts.
    owner: Option<DefId>,
    in_closure: bool,
    /// Type parameters of the enclosing struct, in scope for its methods.
    enclosing_type_params: Vec<Symbol>,
    /// Per function or method: the type parameters it may bind a forwarded
    /// policy to (its own type parameters plus any enclosing ones).
    function_type_params: FxHashMap<DefId, FxHashSet<Symbol>>,
    /// Usable calls in HIR encounter order; malformed or incomplete facts are omitted.
    direct_facts: Vec<DirectPolicyFact>,
}

impl PolicyUsageCollector<'_> {
    /// Cache the enclosing and function-local type-sorted parameters under the installed owner.
    ///
    /// `visit_item` or `visit_method` must install the declaration ID before `walk_function`
    /// reaches this hook. With no owner this is a no-op. Size (`magnitudo`) parameters cannot
    /// name policies and are excluded; an empty set means the declaration cannot forward one.
    fn record_function_type_params(&mut self, function: &HirFunction) {
        // `owner` is the function item, or the method definition when
        // walking a method: `walk_method` visits the shared function
        // payload, so methods record under their own id.
        let Some(owner) = self.owner else {
            return;
        };
        let mut params = self
            .enclosing_type_params
            .iter()
            .copied()
            .collect::<FxHashSet<_>>();
        params.retain(|name| !function.type_params.iter().any(|param| param.name == *name));
        params.extend(
            function
                .type_params
                .iter()
                .filter(|param| param.kind == radix_syntax::GenericParamKind::Policy)
                .map(|param| param.name),
        );
        self.function_type_params.insert(owner, params);
    }

    /// Collect a dispatch entry only when its expression still exposes the required HIR facts.
    ///
    /// `expression.id` must key `policies.calls`, the expression must remain a call or method
    /// call with a first policy type argument, and its analyzed result must peel to a tensor
    /// with a rank recognized by `tensor_shape_rank_from_index`. Missing facts are silently
    /// ignored without inventing requirements or diagnostics. Aliases are peeled but inference
    /// is not solved; the caller must provide valid arena handles and acyclic result aliases.
    fn record_limes_call(&mut self, expression: &HirExpression) {
        let Some(policy) = self.policies.calls.get(&expression.id).copied() else {
            return;
        };
        let (HirExpressionKind::Call(_, type_args, ..)
        | HirExpressionKind::MethodCall(_, _, type_args, ..)) = &expression.kind
        else {
            return;
        };
        let Some(&written_policy_type) = type_args.first() else {
            return;
        };
        let Some(result_type) = expression.ty else {
            return;
        };
        // The outer result alias is irrelevant to rank and element requirements; using the
        // result also avoids retaining the shifted receiver's extra optional element layer.
        let mut result_type = result_type;
        while let Type::Alias(_, inner) = self.types.get(result_type) {
            result_type = *inner;
        }
        let Type::Tensor(element_type, shape) = self.types.get(result_type) else {
            return;
        };
        let Some(rank) = super::intrinsics::tensor_shape_rank_from_index(self.types, *shape) else {
            return;
        };
        // A deferred policy is named by the recorded parameter type (the
        // written argument resolves to the same parameter, but the recorded
        // type is authoritative); a concrete policy keeps what was written.
        self.direct_facts.push(DirectPolicyFact {
            owner: self.owner,
            in_closure: self.in_closure,
            span: expression.span,
            policy_type: match policy {
                crate::ResolvedTensorEdgePolicy::Deferred { policy_type } => policy_type,
                _ => written_policy_type,
            },
            element_type: *element_type,
            rank,
            policy,
        });
    }
}

impl HirVisitor for PolicyUsageCollector<'_> {
    /// Install and restore declaration context so siblings cannot inherit an unrelated owner.
    ///
    /// Only function items replace the owner; structs replace the enclosing type-parameter
    /// list and their methods install their own owners. Other items use the standard walker.
    fn visit_item(&mut self, item: &HirItem) {
        match &item.kind {
            HirItemKind::Function(_) => {
                // The function's own definition id owns any requirement found
                // inside its body.
                let previous_owner = self.owner.replace(item.def_id);
                walk_item(self, item);
                self.owner = previous_owner;
            }
            HirItemKind::Struct(struct_item) => {
                // A method of a generic struct may forward the struct's
                // parameters; nested declarations restore the previous scope
                // on exit.
                let previous_type_params = std::mem::replace(
                    &mut self.enclosing_type_params,
                    struct_item
                        .type_params
                        .iter()
                        .filter(|param| param.kind == radix_syntax::GenericParamKind::Policy)
                        .map(|param| param.name)
                        .collect(),
                );
                walk_item(self, item);
                self.enclosing_type_params = previous_type_params;
            }
            _ => walk_item(self, item),
        }
    }

    /// Methods record under their own definition id: requirements and
    /// recorded call bindings both key on it.
    fn visit_method(&mut self, method: &radix_hir::HirMethod) {
        let previous_owner = self.owner.replace(method.def_id);
        walk_method(self, method);
        self.owner = previous_owner;
    }

    /// Capture the forwarding-eligible type parameters before the body walk.
    fn visit_function(&mut self, function: &HirFunction) {
        self.record_function_type_params(function);
        walk_function(self, function);
    }

    /// Probe expression IDs before descending so an outer call and its nested calls each
    /// contribute their own independently keyed fact.
    fn visit_expr(&mut self, expression: &HirExpression) {
        self.record_limes_call(expression);
        let previous = self.in_closure;
        self.in_closure |= matches!(expression.kind, HirExpressionKind::Closure(..));
        walk_expr(self, expression);
        self.in_closure = previous;
    }
}

impl TypeChecker<'_> {
    /// Remember function-local type parameters observed in a runtime value type.
    ///
    /// Expression checking and `reject_tensor_edge_policy_value_type` call this with a type from
    /// this checker's arena. Only type-sorted names in `current_generic_param_kinds` are tested;
    /// the separate enclosing-struct parameter list is not consulted. Nested structural shapes,
    /// such as `Holder<P>` or a callable returning `P`, count as uses of `P`.
    ///
    /// The caller must resolve inference before recording when it needs solved types inspected:
    /// `type_contains_param` follows type children and aliases, not inference substitutions or
    /// nominal fields. No current function or no matching parameter means no change. Repeated
    /// observations are harmless set insertions; this method does not itself emit diagnostics.
    ///
    /// # Panics
    ///
    /// A traversed type handle outside this checker's arena can panic in `TypeTable::get`.
    pub(super) fn record_tensor_edge_policy_runtime_type_use(&mut self, ty: TypeId) {
        let Some(owner) = self.fn_scope.def_id else {
            return;
        };
        for symbol in self
            .fn_scope
            .generics
            .kinds
            .iter()
            .filter(|(_, kind)| **kind == radix_syntax::GenericParamKind::Type)
            .map(|(symbol, _)| *symbol)
        {
            if type_contains_param(self.types, ty, symbol, &mut FxHashSet::default()) {
                self.tensor_policy
                    .tensor_edge_policy_runtime_params
                    .insert((owner, symbol));
            }
        }
    }

    /// Whether recorded facts allow a formal parameter to receive a builtin policy marker.
    ///
    /// `function` must identify a local or imported callee, and `symbol` its formal name in this
    /// analysis's symbol namespace. Call only after requirement propagation and runtime-use
    /// collection: this is a table query, not a body scan or a check of declared generic bounds.
    /// It returns true when at least one requirement names the parameter through aliases and no
    /// runtime use of `(function, symbol)` was recorded. A local requirement vector takes
    /// precedence over the imported vector, even if the local vector is empty.
    ///
    /// False also covers absent or empty summaries and nonmatching names; it does not prove
    /// runtime use. True permits a standalone builtin marker binding, not a compound type
    /// containing one, and does not validate a custom provider's callbacks. No diagnostic or
    /// mutation occurs. Imported runtime-use facts are not reconstructed here.
    ///
    /// # Panics
    ///
    /// Invalid type handles in a consulted requirement can panic in `TypeTable::get`.
    pub fn tensor_edge_policy_parameter_is_required(
        &self,
        function: DefId,
        symbol: Symbol,
    ) -> bool {
        !self
            .tensor_policy
            .tensor_edge_policy_runtime_params
            .contains(&(function, symbol))
            && self
                .tensor_policy
                .tensor_edge_policies
                .function_requirements
                .get(&function)
                .or_else(|| {
                    self.tensor_policy
                        .tensor_edge_policy_imported_requirements
                        .get(&function)
                })
                .is_some_and(|requirements| {
                    requirements.iter().any(|requirement| {
                        type_param_symbol(self.types, requirement.policy_type) == Some(symbol)
                    })
                })
    }

    /// Collect direct requirements, propagate them through generic calls, and catalog providers.
    ///
    /// `typecheck_with_config` calls this once after all bodies have been checked and types
    /// finalized. `hir`, existing call dispatch, recorded generic witnesses, imported requirements,
    /// and runtime-use facts must belong to that same run. Custom provider validation needs the
    /// collected nominal fields, methods, signatures, and interned callback names.
    ///
    /// Leaves HIR and per-call dispatch untouched, including deferred calls with no concrete
    /// instantiation. Adds exact-deduplicated requirement/provider rows and may intern substituted
    /// types or inference holes. An empty module or no recorded calls needs no synthetic rows.
    /// Refusals append operand-type errors without rollback or an early return; the enclosing
    /// typecheck result decides whether the resulting partial facts may reach downstream phases.
    ///
    /// # Panics
    ///
    /// Invalid companion arena handles can panic in type/index lookups. Unguarded alias walks
    /// require acyclic input; malformed cyclic metadata is not diagnosed by this entry point.
    pub(super) fn discharge_tensor_edge_policy_obligations(&mut self, hir: &HirModule) {
        let (direct_facts, function_type_params) = {
            let mut collector = PolicyUsageCollector {
                policies: &self.tensor_policy.tensor_edge_policies,
                types: self.types,
                owner: None,
                in_closure: false,
                enclosing_type_params: Vec::new(),
                function_type_params: FxHashMap::default(),
                direct_facts: Vec::new(),
            };
            collector.visit_program(hir);
            (collector.direct_facts, collector.function_type_params)
        };

        // A deferred policy becomes a requirement on its owner, unless the
        // policy parameter also carries values (a named refusal); a concrete
        // policy was already validated at the call, so it goes straight to
        // the provider catalog.
        for fact in direct_facts {
            match fact.policy {
                crate::ResolvedTensorEdgePolicy::Deferred { .. } => {
                    // The placeholder belongs to a synthetic body. A closure value does
                    // not carry the enclosing declaration's specialization key.
                    if fact.in_closure {
                        self.invalid_operand_types_with_args(
                            radix_diagnostics::DiagnosticId::TensorEdgePolicyCapture,
                            fact.span,
                            &[("issue", "tensor_edge_policy_capture".to_owned())],
                        );
                        continue;
                    }
                    if let Some(owner) = fact.owner {
                        let policy_param = type_param_symbol(self.types, fact.policy_type);
                        if policy_param.is_some_and(|symbol| {
                            self.tensor_policy
                                .tensor_edge_policy_runtime_params
                                .contains(&(owner, symbol))
                        }) {
                            self.invalid_operand_types(
                                radix_diagnostics::DiagnosticId::TensorLimesPolicyInvalid,
                                fact.span,
                            );
                        } else {
                            push_requirement(
                                &mut self.tensor_policy.tensor_edge_policies,
                                owner,
                                TensorEdgePolicyRequirement {
                                    policy_type: fact.policy_type,
                                    element_type: fact.element_type,
                                    rank: fact.rank,
                                },
                            );
                        }
                    }
                }
                policy => {
                    let policy_type = self
                        .tensor_edge_policy_argument_type(fact.policy_type)
                        .unwrap_or(fact.policy_type);
                    push_provider(
                        self.types,
                        &mut self.tensor_policy.tensor_edge_policies,
                        TensorEdgePolicyProviderImpl {
                            policy_type,
                            element_type: fact.element_type,
                            rank: fact.rank,
                            policy,
                        },
                    );
                }
            }
        }

        self.propagate_tensor_edge_policy_requirements(&function_type_params);
        for (callee, param, symbol, span) in
            std::mem::take(&mut self.tensor_policy.pending_nominal_policy_args)
        {
            if !callee
                .is_some_and(|callee| self.tensor_edge_policy_parameter_is_required(callee, param))
            {
                let name = self
                    .interner
                    .map_or_else(String::new, |interner| interner.resolve(symbol).to_owned());
                self.invalid_operand_types_with_args(
                    radix_diagnostics::DiagnosticId::GenericPolicyArgInvalid,
                    span,
                    &[("policy", name)],
                );
            }
        }
        // Forwarding runs first: the concrete step below must see every
        // requirement a chain of generic forwarders accumulated.
        self.discharge_concrete_tensor_edge_policy_calls(&function_type_params);
    }

    fn tensor_edge_policy_witness_type(&mut self, witness: GenericWitness) -> Option<TypeId> {
        match witness {
            GenericWitness::Type(ty) => Some(ty),
            GenericWitness::Policy(radix_types::GenericPolicyArg::Param(sym)) => {
                Some(self.types.intern(Type::Param(sym)))
            }
            GenericWitness::Policy(radix_types::GenericPolicyArg::Policy(sym)) => {
                self.tensor_edge_policy_symbol_type(sym)
            }
            _ => None,
        }
    }

    /// Forward parameter-bound callee requirements until a round adds no new local row.
    ///
    /// `function_type_params` comes from the HIR collector and limits eligible caller names to
    /// function and enclosing-struct type parameters. Missing caller/callee IDs, summaries,
    /// type witnesses, or eligible caller parameters contribute nothing. For each usable call,
    /// substitutes type witnesses into the required element type, preserves rank, and makes the
    /// actual caller parameter the new policy type. Size witnesses are not substituted here.
    ///
    /// Requirements are snapshotted per round; imported vectors replace local vectors with the
    /// same definition ID in that snapshot. A runtime-using forwarder reports once per
    /// `(caller, parameter)` during this invocation but still gains its requirement, so an error
    /// does not erase the downstream obligation. Exact row equality drives the stop condition;
    /// convergence for recursive calls that keep changing element types is not verified. There
    /// is no separate iteration limit, and substitution can allocate types or inference holes.
    fn propagate_tensor_edge_policy_requirements(
        &mut self,
        function_type_params: &FxHashMap<DefId, FxHashSet<Symbol>>,
    ) {
        let mut diagnosed_runtime_forwarders = FxHashSet::default();
        // Keep a stable call list while requirement insertion and substitution mutate checker
        // state; newly forwarded rows become input only in the next round.
        let calls = self.tensor_policy.tensor_edge_generic_calls.clone();
        loop {
            // Snapshotting prevents a row found earlier in this round from being consumed only
            // by later calls; every hop is reconsidered against the next shared snapshot.
            let mut requirements = self
                .tensor_policy
                .tensor_edge_policies
                .function_requirements
                .clone();
            requirements.extend(
                self.tensor_policy
                    .tensor_edge_policy_imported_requirements
                    .clone(),
            );
            let mut forwarded = Vec::new();
            let mut runtime_forward_spans = Vec::new();
            for call in &calls {
                let (Some(caller), Some(callee_def)) = (call.caller, call.callee) else {
                    continue;
                };
                let Some(caller_params) = function_type_params.get(&caller) else {
                    continue;
                };
                let Some(callee_requirements) = requirements.get(&callee_def) else {
                    continue;
                };
                for requirement in callee_requirements {
                    // Only a requirement naming a formal parameter has a call binding to
                    // substitute; concrete policy rows are not forwarding obligations.
                    let Some(policy_param) = type_param_symbol(self.types, requirement.policy_type)
                    else {
                        continue;
                    };
                    let Some(actual_policy) = call
                        .bindings
                        .iter()
                        .find(|binding| binding.name == policy_param)
                        .and_then(|binding| self.tensor_edge_policy_witness_type(binding.witness))
                    else {
                        continue;
                    };
                    let actual_policy = self.resolve_inferred_type(actual_policy);
                    let Some(caller_policy_param) = type_param_symbol(self.types, actual_policy)
                    else {
                        continue;
                    };
                    if !caller_params.contains(&caller_policy_param) {
                        continue;
                    }
                    // Forwarding a parameter that also carries values is the
                    // same marker misuse as binding a marker to it directly;
                    // report once per (caller, parameter) across fixpoint
                    // iterations.
                    if self
                        .tensor_policy
                        .tensor_edge_policy_runtime_params
                        .contains(&(caller, caller_policy_param))
                        && diagnosed_runtime_forwarders.insert((caller, caller_policy_param))
                    {
                        runtime_forward_spans.push(call.span);
                    }
                    let mut substitutions = type_substitutions(&call.bindings);
                    let element_type = self.substitute_type_params(
                        requirement.element_type,
                        &mut substitutions,
                        None,
                    );
                    forwarded.push((
                        caller,
                        TensorEdgePolicyRequirement {
                            policy_type: actual_policy,
                            element_type,
                            rank: requirement.rank,
                        },
                    ));
                }
            }

            for span in runtime_forward_spans {
                self.invalid_operand_types(
                    radix_diagnostics::DiagnosticId::TensorLimesPolicyInvalid,
                    span,
                );
            }
            // Compare complete rows, not just policy parameters: one policy can serve multiple
            // element types or ranks, and each combination must propagate independently.
            let mut changed = false;
            for (function, requirement) in forwarded {
                changed |= push_requirement(
                    &mut self.tensor_policy.tensor_edge_policies,
                    function,
                    requirement,
                );
            }
            if !changed {
                break;
            }
        }
    }

    /// Reject illegal builtin-marker bindings, then validate concrete requirement providers.
    ///
    /// Requires the forwarding fixed point and the collector's caller-parameter map. First checks
    /// all recorded type bindings, not only bindings of required parameters: a builtin marker
    /// anywhere in a type is illegal unless the callee parameter passes
    /// `tensor_edge_policy_parameter_is_required` and the actual type is itself a builtin marker
    /// after outer inference/alias resolution. Compound marker-bearing types and calls with no
    /// callee identity are refused. Invalid bindings are tracked by call ordinal and formal name
    /// so they cannot later contribute a provider; another binding at that call can still do so.
    ///
    /// Then substitutes type witnesses into each requirement's element type, retaining rank and
    /// leaving size witnesses unused. A policy still naming an eligible caller parameter remains
    /// forwarded, not discharged. Builtins supply dispatch directly; other actual types must pass
    /// `check_custom_tensor_edge_policy` for the substituted element type and rank. Missing IDs,
    /// summaries, or policy type bindings are skipped, not assigned default providers.
    ///
    /// Appends named operand-type diagnostics for marker misuse or failed provider validation,
    /// retains successful exact-deduplicated providers, and may extend type/inference state during
    /// substitution. It neither resolves deferred per-call entries nor rechecks generic bounds.
    fn discharge_concrete_tensor_edge_policy_calls(
        &mut self,
        function_type_params: &FxHashMap<DefId, FxHashSet<Symbol>>,
    ) {
        let mut requirements = self
            .tensor_policy
            .tensor_edge_policies
            .function_requirements
            .clone();
        requirements.extend(
            self.tensor_policy
                .tensor_edge_policy_imported_requirements
                .clone(),
        );
        let mut invalid_marker_bindings = FxHashSet::default();
        let calls = self.tensor_policy.tensor_edge_generic_calls.clone();

        // Validate marker placement before provider lookup: a marker hidden in a container, or
        // supplied to an unrelated generic parameter, is not a usable policy selector.
        for (call_index, call) in calls.iter().enumerate() {
            for binding in &call.bindings {
                let GenericWitness::Type(actual) = binding.witness else {
                    continue;
                };
                let actual = self.resolve_inferred_type(actual);
                if !self.types.contains_tensor_edge_policy(actual) {
                    continue;
                }
                let Some(callee) = call.callee else {
                    self.invalid_operand_types(
                        radix_diagnostics::DiagnosticId::TensorEdgePolicyMarkerNotRuntimeValueOperand,
                        call.span,
                    );
                    invalid_marker_bindings.insert((call_index, binding.name));
                    continue;
                };
                if !self.tensor_edge_policy_parameter_is_required(callee, binding.name)
                    || self.types.tensor_edge_policy_kind(actual).is_none()
                {
                    self.invalid_operand_types(
                        radix_diagnostics::DiagnosticId::TensorEdgePolicyMarkerNotRuntimeValueOperand,
                        call.span,
                    );
                    invalid_marker_bindings.insert((call_index, binding.name));
                }
            }
        }

        // Only recorded requirements may produce providers; an otherwise legal custom type
        // argument to an unrelated generic parameter creates no policy obligation.
        for (call_index, call) in calls.iter().enumerate() {
            let Some(callee) = call.callee else {
                continue;
            };
            let Some(callee_requirements) = requirements.get(&callee) else {
                continue;
            };
            for requirement in callee_requirements {
                let Some(policy_param) = type_param_symbol(self.types, requirement.policy_type)
                else {
                    continue;
                };
                let Some(actual_policy) = call
                    .bindings
                    .iter()
                    .find(|binding| binding.name == policy_param)
                    .and_then(|binding| self.tensor_edge_policy_witness_type(binding.witness))
                else {
                    continue;
                };
                // A binding already refused above must not also produce a
                // provider row.
                if invalid_marker_bindings.contains(&(call_index, policy_param)) {
                    continue;
                }
                let actual_policy = self.resolve_inferred_type(actual_policy);
                // Still a formal parameter of the caller: this call forwards
                // the obligation instead of discharging it.
                if let Some(symbol) = type_param_symbol(self.types, actual_policy)
                    && call
                        .caller
                        .and_then(|caller| function_type_params.get(&caller))
                        .is_some_and(|params| params.contains(&symbol))
                {
                    continue;
                }

                let mut substitutions = type_substitutions(&call.bindings);
                let element_type =
                    self.substitute_type_params(requirement.element_type, &mut substitutions, None);
                // A builtin marker is a compiler identity; anything else must
                // be a custom policy class whose callbacks fit the required
                // element type and rank.
                let dispatch =
                    if let Some(policy) = self.types.tensor_edge_policy_kind(actual_policy) {
                        Some(crate::ResolvedTensorEdgePolicy::Builtin(policy))
                    } else {
                        super::intrinsics::check_custom_tensor_edge_policy(
                            self,
                            actual_policy,
                            element_type,
                            requirement.rank,
                        )
                    };
                let Some(policy) = dispatch else {
                    self.invalid_operand_types(
                        radix_diagnostics::DiagnosticId::TensorLimesPolicyInvalid,
                        call.span,
                    );
                    continue;
                };
                push_provider(
                    self.types,
                    &mut self.tensor_policy.tensor_edge_policies,
                    TensorEdgePolicyProviderImpl {
                        policy_type: actual_policy,
                        element_type,
                        rank: requirement.rank,
                        policy,
                    },
                );
            }
        }
    }
}

/// Add an exact requirement row under its owning definition; return whether the table grew.
///
/// Creates the owner's vector on first insertion. Equality includes policy and element `TypeId`
/// values and rank, not alias-normalized type equality. Equal rows reached by different call
/// paths share one entry; distinct element/rank obligations remain separate. Insertion order is
/// retained but is not a priority. The returned flag controls the forwarding loop's stop condition.
fn push_requirement(
    policies: &mut crate::TensorEdgePolicyTable,
    function: DefId,
    requirement: TensorEdgePolicyRequirement,
) -> bool {
    let rows = policies.function_requirements.entry(function).or_default();
    if rows.contains(&requirement) {
        false
    } else {
        rows.push(requirement);
        true
    }
}

/// Match MIR's alias-transparent identity for the two type keys. For a fixed
/// nominal owner the method table supplies a single pair of callback IDs. Keep
/// dispatch in the comparison so conflicting rows cannot mask one another.
fn push_provider(
    types: &TypeTable,
    policies: &mut crate::TensorEdgePolicyTable,
    mut provider: TensorEdgePolicyProviderImpl,
) {
    for key in [&mut provider.policy_type, &mut provider.element_type] {
        let mut seen = FxHashSet::default();
        while let Type::Alias(_, inner) = types.get(*key) {
            if !seen.insert(*key) {
                return;
            }
            *key = *inner;
        }
    }
    if !policies.provider_impls.contains(&provider) {
        policies.provider_impls.push(provider);
    }
}

/// Copy a call's type witnesses into a formal-symbol-to-type map without solving them.
///
/// Size (`magnitudo`) witnesses are omitted. Both consumers pass no size-substitution map to
/// `substitute_type_params`, so size-dependent indices in element types remain unchanged here.
/// Empty input yields an empty map; repeated formal names, if supplied, keep the last type witness.
/// The caller must ensure that names and handles use the same analysis namespace as requirements.
fn type_substitutions(bindings: &[ResolvedGenericBinding]) -> FxHashMap<Symbol, TypeId> {
    bindings
        .iter()
        .filter_map(|binding| match binding.witness {
            GenericWitness::Type(ty) => Some((binding.name, ty)),
            GenericWitness::Size(_) | GenericWitness::Policy(_) => None,
        })
        .collect()
}

/// Read a bare formal type-parameter name through aliases, without resolving inference.
///
/// Returns `None` for concrete types, unsolved holes, compound types that merely contain a
/// parameter, or an alias cycle. The local visited set makes alias cycles terminate without a
/// diagnostic. `ty` and every traversed alias target must be valid handles in `types`.
fn type_param_symbol(types: &TypeTable, mut ty: TypeId) -> Option<Symbol> {
    let mut seen = FxHashSet::default();
    while let Type::Alias(_, inner) = types.get(ty) {
        if !seen.insert(ty) {
            return None;
        }
        ty = *inner;
    }
    match types.get(ty) {
        Type::Param(symbol) => Some(*symbol),
        _ => None,
    }
}

/// Test structural runtime-type children for a parameter name, without expanding nominal types.
///
/// Traverses aliases, collection elements, record fields, callable parameters/results/errors,
/// applied type arguments, and union/intersection/tuple members. Size arguments and indices,
/// function generic defaults, nominal declaration fields, and inference substitutions are not
/// inspected. Callers needing solved inference must supply the resolved type themselves.
///
/// `seen` is scratch state for this symbol search and must initially be empty for a complete
/// query. Each type is visited at most once, making cyclic child/alias graphs terminate; revisits
/// and leaf types without the symbol return false without a diagnostic. All handles must belong
/// to `types`. The helper mutates only `seen`, not the type arena.
fn type_contains_param(
    types: &TypeTable,
    ty: TypeId,
    symbol: Symbol,
    seen: &mut FxHashSet<TypeId>,
) -> bool {
    if !seen.insert(ty) {
        return false;
    }
    let contains =
        |child, seen: &mut FxHashSet<TypeId>| type_contains_param(types, child, symbol, seen);
    match types.get(ty) {
        Type::Param(found) => *found == symbol,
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
        | Type::Alias(_, inner) => contains(*inner, seen),
        Type::BoundedArray { element, .. }
        | Type::RangedArray { element, .. }
        | Type::BoundedQueue { element, .. }
        | Type::BoundedStack { element, .. }
        | Type::Heap { element, .. }
        | Type::Tensor(element, _)
        | Type::Vector(element, _)
        | Type::Matrix(element, _)
        | Type::Sparse(element, _) => contains(*element, seen),
        Type::Map(key, value)
        | Type::Ledger(key, value)
        | Type::PromiseFailable(key, value)
        | Type::AsyncCursor(key, value) => contains(*key, seen) || contains(*value, seen),
        Type::Record(fields) => fields.values().any(|field| contains(*field, seen)),
        Type::Func(signature) => {
            signature
                .params
                .iter()
                .any(|param| contains(param.ty, seen))
                || contains(signature.ret, seen)
                || signature.err.is_some_and(|error| contains(error, seen))
        }
        Type::Applied(base, args) => {
            contains(*base, seen)
                || args.iter().any(|arg| match arg {
                    radix_types::AppliedArg::Type(inner) => contains(*inner, seen),
                    radix_types::AppliedArg::Size(_) | radix_types::AppliedArg::Policy(_) => false,
                })
        }
        Type::Union(members) | Type::Intersection(members) | Type::Tuple(members) => {
            members.iter().any(|member| contains(*member, seen))
        }
        Type::Primitive(_)
        | Type::TensorEdgePolicy(_)
        | Type::BoundedString { .. }
        | Type::BoundedAscii { .. }
        | Type::BoundedBytes { .. }
        | Type::Pages { .. }
        | Type::SizedNumeric(_, _)
        | Type::Bits(_)
        | Type::ModularWord(_)
        | Type::SaturatingWord(_)
        | Type::RangedInt { .. }
        | Type::WitnessRangedInt { .. }
        | Type::PolicyFloat(_, _)
        | Type::RangedFloat { .. }
        | Type::SymbolicFloat { .. }
        | Type::SymbolicSigned { .. }
        | Type::SymbolicUnsigned { .. }
        | Type::SymbolicBits { .. }
        | Type::SymbolicDecimal { .. }
        | Type::SizedInstant(_)
        | Type::Struct(_)
        | Type::Enum(_)
        | Type::Interface(_)
        | Type::Space(_)
        | Type::Infer(_)
        | Type::InferUnion(_)
        | Type::MarkerHole { .. }
        | Type::Rational
        | Type::Error => false,
        Type::Point(space) | Type::Field { domain: space, .. } => {
            fn space_contains(
                types: &TypeTable,
                space: &radix_types::SpaceRef,
                symbol: radix_lexer::Symbol,
                seen: &mut FxHashSet<TypeId>,
            ) -> bool {
                match space {
                    radix_types::SpaceRef::Named(_) => false,
                    radix_types::SpaceRef::Specialize { base, args } => {
                        space_contains(types, base, symbol, seen)
                            || args.iter().any(|arg| {
                                matches!(arg, radix_types::AppliedArg::Type(inner) if type_contains_param(types, *inner, symbol, seen))
                            })
                    }
                    radix_types::SpaceRef::Refine { base, .. } | radix_types::SpaceRef::Apply { base, .. } => {
                        space_contains(types, base, symbol, seen)
                    }
                    radix_types::SpaceRef::Mapping { domain: left, codomain: right }
                    | radix_types::SpaceRef::Binder { domain: left, body: right, .. }
                    | radix_types::SpaceRef::Binary { left, right, .. } | radix_types::SpaceRef::Relation { left, right } => {
                        space_contains(types, left, symbol, seen)
                            || space_contains(types, right, symbol, seen)
                    }
                }
            }
            space_contains(types, space, symbol, seen)
                || matches!(types.get(ty), Type::Field { element, .. } if type_contains_param(types, *element, symbol, seen))
        }
    }
}
