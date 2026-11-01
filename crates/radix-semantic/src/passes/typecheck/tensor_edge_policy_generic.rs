//! Discharge of generic tensor edge-policy obligations after body checking.
//!
//! A shifted tensor view selects a compile-time edge policy when it is
//! resolved (canonical `limes<P>`, `en` surface `edge<P>`). When the written
//! policy `P` is a generic type parameter of the enclosing function,
//! expression checking cannot know it: the side table records a deferred
//! resolution and the obligation stays open. This module runs once, after
//! every body has been checked, and closes those obligations:
//!
//! 1. Collect each resolution call whose policy is still a type parameter
//!    into a requirement on the owning function; a call with a concrete
//!    policy becomes a provider row directly.
//! 2. Forward requirements through generic callers to a fixpoint: a caller
//!    that binds its own type parameter to a callee's policy parameter
//!    carries the same obligation, substituted through the call bindings.
//! 3. Validate the concrete policy a call binds — a builtin marker
//!    (`wrap`, `clamp`, `reflect`) directly, or a custom zero-field class
//!    whose callbacks are checked against the required element type and
//!    rank — and record a provider row for codegen.
//!
//! A policy parameter that also appears in a runtime value type is refused:
//! builtin edge-policy markers are compile-time selectors, never value
//! types, so they may bind only parameters whose sole use is policy
//! selection and forwarding.
//!
//! OWNERSHIP AND BOUNDARY
//! ======================
//! Recording the resolution calls, the shifted-view provenance and the
//! deferred resolutions happens during expression checking (intrinsic
//! method catalog, `intrinsics.rs`); the generic call bindings consumed here
//! are recorded by generic call checking into `tensor_edge_generic_calls`;
//! the table and its row types are defined in `radix-hir` because backends
//! read them. This module only appends requirement and provider rows and
//! reports diagnostics; the HIR it visits is read-only input.
//!
//! Input: the checked module, the edge-policy side table, the recorded
//! generic calls, requirements imported with namespace functions, and the
//! runtime type-parameter uses. Output: the same table with
//! `function_requirements` and `provider_impls` completed, plus diagnostics.
//! It runs between body checking and the hand-off of the side table to the
//! module driver (see `typecheck_with_config` in `mod.rs`); requirements and
//! runtime uses are both complete only then. Rows are deduplicated, which is
//! what lets the forwarding loop terminate.
//!
//! FAILURE POLICY
//! ==============
//! Refusals are named issues appended to the checker's error list and the
//! offending row is skipped; the pass never aborts its traversal.

use super::{
    DefId, FxHashMap, FxHashSet, GenericWitness, HirExpression, HirExpressionKind, HirFunction,
    HirItem, HirItemKind, HirModule, ResolvedGenericBinding, Symbol, Type, TypeChecker, TypeId,
    TypeTable,
};
use radix_hir::visit::{HirVisitor, walk_expr, walk_function, walk_item, walk_method};
use radix_hir::{TensorEdgePolicyProviderImpl, TensorEdgePolicyRequirement};

// Named issues raised here. Diagnostics are identified by `code` + `issue`;
// their message text lives in the locale packs.
const ISSUE_TENSOR_EDGE_POLICY_MARKER_NOT_RUNTIME: &str =
    "tensor_edge_policy_marker_not_runtime_value";
const ISSUE_TENSOR_LIMES_POLICY_INVALID: &str = "tensor_limes_policy_invalid";

/// One generic call whose resolved bindings were recorded during body
/// checking, retained until every policy requirement is known.
///
/// Generic call checking records these for every call that resolves at
/// least one binding, policy-related or not; this pass filters. The
/// authoritative witness representation remains the `ResolvedGenericBinding`
/// / `GenericWitness` pair, which is also what lands in the type table's
/// resolved-call facts.
#[derive(Debug, Clone)]
pub(super) struct GenericPolicyCall {
    /// Function whose body contains the call. `None` when the call was
    /// checked outside any function body; such a call cannot own a forwarded
    /// requirement.
    pub caller: Option<DefId>,
    /// The callee's definition identity. `None` when the checker retained
    /// no definition for it, so no requirement can be looked up and a
    /// policy argument bound at the call is refused as a marker misuse.
    pub callee: Option<DefId>,
    /// Source span of the call, where a refused forwarding or discharge
    /// reports.
    pub span: radix_lexer::Span,
    /// The callee's formal generic names with their resolved witnesses, in
    /// declaration order.
    pub bindings: Vec<ResolvedGenericBinding>,
}

/// One resolution call observed in the finished HIR: the policy written at
/// it, and the tensor element type and rank that policy must serve.
#[derive(Clone, Copy)]
struct DirectPolicyFact {
    /// Function owning the call; `None` outside any function body, in which
    /// case a deferred policy has no owner to require it and is dropped.
    owner: Option<DefId>,
    /// Source span of the resolution call, where an invalid deferred policy
    /// reports.
    span: radix_lexer::Span,
    /// The type naming the requirement or provider row: for a deferred
    /// (generic) policy the parameter type recorded at the call, otherwise
    /// the written type argument.
    policy_type: TypeId,
    /// Element type of the resolved tensor result the policy serves.
    element_type: TypeId,
    /// Statically known rank of the resolved tensor result.
    rank: usize,
    /// The resolution recorded during expression checking.
    policy: crate::ResolvedTensorEdgePolicy,
}

/// Read-only sweep of the finished HIR gathering the direct facts above.
///
/// Tracks, while walking: the function whose body is being visited (the
/// owner any requirement is attributed to), the enclosing struct's type
/// parameters (a method of a generic struct may forward those exactly like
/// its own), and per function the type parameters it may legally forward a
/// policy to.
struct PolicyUsageCollector<'a> {
    /// The edge-policy side table; read for the resolution recorded at each
    /// call site.
    policies: &'a crate::TensorEdgePolicyTable,
    /// Type arena backing every `TypeId` read here.
    types: &'a TypeTable,
    /// Function or method definition currently being visited.
    owner: Option<DefId>,
    /// Type parameters of the enclosing struct, in scope for its methods.
    enclosing_type_params: Vec<Symbol>,
    /// Per function or method: the type parameters it may bind a forwarded
    /// policy to (its own type parameters plus any enclosing ones).
    function_type_params: FxHashMap<DefId, FxHashSet<Symbol>>,
    /// One entry per resolution call found.
    direct_facts: Vec<DirectPolicyFact>,
}

impl PolicyUsageCollector<'_> {
    /// Record the type parameters `function` may use to forward a policy:
    /// the enclosing struct's parameters plus the function's own type
    /// parameters. Size (`magnitudo`) parameters cannot name a policy and
    /// are excluded.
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
        params.extend(
            function
                .type_params
                .iter()
                .filter(|param| param.kind == radix_syntax::GenericParamKind::Typus)
                .map(|param| param.name),
        );
        self.function_type_params.insert(owner, params);
    }

    /// Record a fact for `expression` when it is a resolution call the side
    /// table knows about.
    ///
    /// The side table keys resolutions by the resolution call's own node
    /// id, so the expression must still be a call shape carrying its written
    /// policy as the first type argument, and its result must be the tensor
    /// the checker typed the resolved view as. Anything else is not a usable
    /// fact and is ignored.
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
        // Peel type aliases to reach the tensor result the checker handed
        // the call.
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
    /// Track the owning function and the enclosing struct's parameters while
    /// descending; both are restored on the way out so sibling items are not
    /// contaminated.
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
                        .filter(|param| param.kind == radix_syntax::GenericParamKind::Typus)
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

    /// Facts are keyed by expression id, so every expression is probed.
    fn visit_expr(&mut self, expression: &HirExpression) {
        self.record_limes_call(expression);
        walk_expr(self, expression);
    }
}

impl TypeChecker<'_> {
    /// Record active type parameters that flow into runtime value types.
    ///
    /// A builtin edge-policy marker may bind only a parameter whose uses are
    /// compile-time policy selection and generic forwarding. The recursive
    /// walk makes `Holder<P>` and nested callable/value shapes count as runtime
    /// uses just like a direct `P` slot.
    pub(super) fn record_tensor_edge_policy_runtime_type_use(&mut self, ty: TypeId) {
        let Some(owner) = self.current_function_def else {
            return;
        };
        let params = self
            .current_generic_param_kinds
            .iter()
            .filter(|(_, kind)| **kind == radix_syntax::GenericParamKind::Typus)
            .map(|(symbol, _)| *symbol)
            .collect::<Vec<_>>();
        let used = params
            .into_iter()
            .filter(|symbol| {
                type_contains_param(self.types, ty, *symbol, &mut FxHashSet::default())
            })
            .map(|symbol| (owner, symbol))
            .collect::<Vec<_>>();
        self.tensor_edge_policy_runtime_params.extend(used);
    }

    /// Whether a formal type parameter is used only by a resolved `limes`
    /// obligation and generic forwarding. Callers use this after body
    /// checking, when requirements and runtime-position uses are both known.
    /// When true, binding a builtin policy marker to the parameter is the
    /// legal spelling of supplying its policy; a parameter with any runtime
    /// use answers false.
    pub fn tensor_edge_policy_parameter_is_required(
        &self,
        function: DefId,
        symbol: Symbol,
    ) -> bool {
        !self
            .tensor_edge_policy_runtime_params
            .contains(&(function, symbol))
            && self
                .tensor_edge_policies
                .function_requirements
                .get(&function)
                .or_else(|| self.tensor_edge_policy_imported_requirements.get(&function))
                .is_some_and(|requirements| {
                    requirements.iter().any(|requirement| {
                        type_param_symbol(self.types, requirement.policy_type) == Some(symbol)
                    })
                })
    }

    /// Complete the edge-policy side table: requirements from direct calls,
    /// forwarded requirements through callers, and provider rows from
    /// concrete bindings.
    ///
    /// Must run after body checking; the HIR is visited read-only here, and
    /// everything the three steps read — call sites, generic bindings,
    /// runtime type uses — is complete only then.
    pub(super) fn discharge_tensor_edge_policy_obligations(&mut self, hir: &HirModule) {
        let (direct_facts, function_type_params) = {
            let mut collector = PolicyUsageCollector {
                policies: &self.tensor_edge_policies,
                types: self.types,
                owner: None,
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
                    if let Some(owner) = fact.owner {
                        let policy_param = type_param_symbol(self.types, fact.policy_type);
                        if policy_param.is_some_and(|symbol| {
                            self.tensor_edge_policy_runtime_params
                                .contains(&(owner, symbol))
                        }) {
                            self.invalid_operand_types(
                                ISSUE_TENSOR_LIMES_POLICY_INVALID,
                                fact.span,
                            );
                        } else {
                            push_requirement(
                                &mut self.tensor_edge_policies,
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
                policy => push_provider(
                    &mut self.tensor_edge_policies,
                    TensorEdgePolicyProviderImpl {
                        policy_type: fact.policy_type,
                        element_type: fact.element_type,
                        rank: fact.rank,
                        policy,
                    },
                ),
            }
        }

        self.propagate_tensor_edge_policy_requirements(&function_type_params);
        // Forwarding runs first: the concrete step below must see every
        // requirement a chain of generic forwarders accumulated.
        self.discharge_concrete_tensor_edge_policy_calls(&function_type_params);
    }

    /// Forward callee requirements to generic callers until nothing changes.
    ///
    /// A call that binds one of the caller's own type parameters to a
    /// callee's policy parameter makes the caller carry the same obligation,
    /// with the element type substituted through the call's type bindings.
    /// The loop repeats because a forwarded requirement can be forwarded
    /// again (multi-hop chains); `push_requirement` deduplicates, so the
    /// loop ends when a pass adds no new row. A caller that forwards a
    /// parameter it also uses at runtime is refused once per
    /// (caller, parameter); the requirement is still forwarded so the table
    /// stays complete for consumers.
    fn propagate_tensor_edge_policy_requirements(
        &mut self,
        function_type_params: &FxHashMap<DefId, FxHashSet<Symbol>>,
    ) {
        let mut diagnosed_runtime_forwarders = FxHashSet::default();
        // The recorded calls are immutable inputs here; only the requirement
        // rows grow below.
        let calls = self.tensor_edge_generic_calls.clone();
        loop {
            let mut requirements = self.tensor_edge_policies.function_requirements.clone();
            requirements.extend(self.tensor_edge_policy_imported_requirements.clone());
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
                    // Only a requirement still naming a formal parameter of
                    // the callee can be forwarded; a concrete one terminates
                    // at its owner.
                    let Some(policy_param) = type_param_symbol(self.types, requirement.policy_type)
                    else {
                        continue;
                    };
                    let Some(GenericWitness::Typus(actual_policy)) = call
                        .bindings
                        .iter()
                        .find(|binding| binding.name == policy_param)
                        .map(|binding| binding.witness)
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
                self.invalid_operand_types(ISSUE_TENSOR_LIMES_POLICY_INVALID, span);
            }
            // One pass of forwards; stop when a pass added no new row.
            let mut changed = false;
            for (function, requirement) in forwarded {
                changed |= push_requirement(&mut self.tensor_edge_policies, function, requirement);
            }
            if !changed {
                break;
            }
        }
    }

    /// Validate the concrete policies bound at recorded calls.
    ///
    /// A builtin edge-policy marker appearing as a type argument is legal
    /// only where it binds a parameter this pass proved policy-only, and
    /// only as exactly a builtin marker; every other appearance is a
    /// runtime-value misuse, refused and remembered so the provider step
    /// does not discharge through it. For each remaining requirement whose
    /// bound policy is now concrete, the policy is resolved — builtin kind,
    /// or a custom class whose callbacks check against the required element
    /// type and rank — and a provider row is recorded. Bindings that still
    /// name a caller parameter are skipped: those are the forwarded
    /// obligations handled by the previous step.
    fn discharge_concrete_tensor_edge_policy_calls(
        &mut self,
        function_type_params: &FxHashMap<DefId, FxHashSet<Symbol>>,
    ) {
        let mut requirements = self.tensor_edge_policies.function_requirements.clone();
        requirements.extend(self.tensor_edge_policy_imported_requirements.clone());
        let mut invalid_marker_bindings = FxHashSet::default();
        let calls = self.tensor_edge_generic_calls.clone();

        // Step 1: refuse marker types in value positions.
        for (call_index, call) in calls.iter().enumerate() {
            for binding in &call.bindings {
                let GenericWitness::Typus(actual) = binding.witness else {
                    continue;
                };
                let actual = self.resolve_inferred_type(actual);
                if !self.types.contains_tensor_edge_policy(actual) {
                    continue;
                }
                let Some(callee) = call.callee else {
                    self.invalid_operand_types(
                        ISSUE_TENSOR_EDGE_POLICY_MARKER_NOT_RUNTIME,
                        call.span,
                    );
                    invalid_marker_bindings.insert((call_index, binding.name));
                    continue;
                };
                if !self.tensor_edge_policy_parameter_is_required(callee, binding.name)
                    || self.types.tensor_edge_policy_kind(actual).is_none()
                {
                    self.invalid_operand_types(
                        ISSUE_TENSOR_EDGE_POLICY_MARKER_NOT_RUNTIME,
                        call.span,
                    );
                    invalid_marker_bindings.insert((call_index, binding.name));
                }
            }
        }

        // Step 2: discharge the obligations whose policy is now concrete.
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
                let Some(GenericWitness::Typus(actual_policy)) = call
                    .bindings
                    .iter()
                    .find(|binding| binding.name == policy_param)
                    .map(|binding| binding.witness)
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
                    self.invalid_operand_types(ISSUE_TENSOR_LIMES_POLICY_INVALID, call.span);
                    continue;
                };
                push_provider(
                    &mut self.tensor_edge_policies,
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

/// Insert `requirement` under `function`, returning whether it is new. The
/// boolean drives the forwarding fixpoint: a repeated row means the pass
/// reached the same fact through another route and nothing changed.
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

/// Insert `provider` unless an equal row already exists. Provider rows carry
/// no owner, so deduplication is by value.
fn push_provider(
    policies: &mut crate::TensorEdgePolicyTable,
    provider: TensorEdgePolicyProviderImpl,
) {
    if !policies.provider_impls.contains(&provider) {
        policies.provider_impls.push(provider);
    }
}

/// The type bindings of a call as a symbol-to-type map. Size (`magnitudo`)
/// witnesses cannot occur in a policy or element type and are dropped.
fn type_substitutions(bindings: &[ResolvedGenericBinding]) -> FxHashMap<Symbol, TypeId> {
    bindings
        .iter()
        .filter_map(|binding| match binding.witness {
            GenericWitness::Typus(ty) => Some((binding.name, ty)),
            GenericWitness::Magnitudo(_) => None,
        })
        .collect()
}

/// The formal type parameter a type names, peeling aliases first (the `seen`
/// set guards a cyclic alias chain). `None` for any concrete type.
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

/// Whether `symbol` occurs anywhere in `ty`, through every type constructor
/// that can carry a parameter into a value's runtime type. The `seen` set
/// makes cyclic alias chains terminate.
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
        | Type::Promissum(inner)
        | Type::Cursor(inner)
        | Type::Atomic(inner)
        | Type::Intervallum(inner, _)
        | Type::Option(inner)
        | Type::Ref(_, inner)
        | Type::Alias(_, inner) => contains(*inner, seen),
        Type::BoundedArray { element, .. }
        | Type::RangedArray { element, .. }
        | Type::BoundedQueue { element, .. }
        | Type::BoundedStack { element, .. }
        | Type::Tensor(element, _)
        | Type::Vector(element, _)
        | Type::Matrix(element, _)
        | Type::Sparsa(element, _) => contains(*element, seen),
        Type::Map(key, value)
        | Type::Ledger(key, value)
        | Type::PromissumFailable(key, value)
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
                    radix_types::AppliedArg::Size(_) => false,
                })
        }
        Type::Union(members) | Type::Intersection(members) | Type::Tuple(members) => {
            members.iter().any(|member| contains(*member, seen))
        }
        Type::Primitive(_)
        | Type::TensorEdgePolicy(_)
        | Type::BoundedTextus { .. }
        | Type::BoundedAscii { .. }
        | Type::BoundedOcteti { .. }
        | Type::SizedNumeric(_, _)
        | Type::Bits(_)
        | Type::ModularWord(_)
        | Type::SaturatingWord(_)
        | Type::RangedInt { .. }
        | Type::PolicyFloat(_, _)
        | Type::SizedInstans(_)
        | Type::Struct(_)
        | Type::Enum(_)
        | Type::Interface(_)
        | Type::Infer(_)
        | Type::InferUnion(_)
        | Type::MarkerHole { .. }
        | Type::Error => false,
    }
}
