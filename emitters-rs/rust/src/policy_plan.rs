//! Rust emission plan for statically dispatched tensor edge policies.
//!
//! Semantic analysis owns policy validation, generic-obligation propagation,
//! and callback identity resolution. This leaf only indexes those same-stamp
//! facts by function and policy definition for declaration and expression
//! emission.

use handroll::FxHashMap;
use radix_hir::{
    DefId, HirId, ResolvedTensorEdgePolicy, TensorEdgePolicyProviderImpl,
    TensorEdgePolicyRequirement, TensorEdgePolicyTable,
};
use radix_types::{TypeId, TypeTable};

#[derive(Debug, Default)]
pub(super) struct TensorEdgePolicyPlan {
    calls: FxHashMap<HirId, ResolvedTensorEdgePolicy>,
    requirements: FxHashMap<DefId, Vec<TensorEdgePolicyRequirement>>,
    all_provider_impls: Vec<TensorEdgePolicyProviderImpl>,
    provider_impls_to_emit: Option<Vec<TensorEdgePolicyProviderImpl>>,
    /// `ordo` ordering comparisons: `(variant, declared discriminant)` rows
    /// keyed by the comparison's left operand.
    order_comparisons: FxHashMap<HirId, Vec<(DefId, i64)>>,
    word_routes: FxHashMap<HirId, radix_hir::WordRouteFact>,
}

impl TensorEdgePolicyPlan {
    pub(super) fn from_table(table: Option<&TensorEdgePolicyTable>) -> Self {
        let Some(table) = table else {
            return Self::default();
        };
        let mut plan = Self {
            calls: table.calls.clone(),
            requirements: table.function_requirements.clone(),
            order_comparisons: table.ordo_order.comparisons.clone(),
            word_routes: table.word_routes.clone(),
            ..Self::default()
        };
        for provider in &table.provider_impls {
            if !plan.all_provider_impls.contains(provider) {
                plan.all_provider_impls.push(*provider);
            }
        }
        plan
    }

    pub(super) fn call_policy(&self, call_id: HirId) -> Option<ResolvedTensorEdgePolicy> {
        self.calls.get(&call_id).copied()
    }

    pub(super) fn custom_provider_type(
        &self,
        policy_def: DefId,
        element_type: TypeId,
        rank: usize,
        types: &TypeTable,
    ) -> Option<TypeId> {
        let mut matches = self.all_provider_impls.iter().filter(|provider| {
            provider.rank == rank
                && types.equals(provider.element_type, element_type)
                && matches!(
                    provider.policy,
                    ResolvedTensorEdgePolicy::Custom { policy_def: def, .. } if def == policy_def
                )
        });
        let first = matches.next()?;
        if matches.next().is_some() {
            return None;
        }
        Some(first.policy_type)
    }

    pub(super) fn order_comparison_rows(&self, lhs: HirId) -> Option<&[(DefId, i64)]> {
        self.order_comparisons.get(&lhs).map(Vec::as_slice)
    }

    pub(super) fn word_route(&self, site: HirId) -> Option<radix_hir::WordRouteFact> {
        self.word_routes.get(&site).copied()
    }

    pub(super) fn requirements_for(&self, function: DefId) -> &[TensorEdgePolicyRequirement] {
        self.requirements.get(&function).map_or(&[], Vec::as_slice)
    }

    pub(super) fn provider_rows(&self) -> &[TensorEdgePolicyProviderImpl] {
        &self.all_provider_impls
    }

    pub(super) fn provider_impls_to_emit(&self) -> &[TensorEdgePolicyProviderImpl] {
        self.provider_impls_to_emit
            .as_deref()
            .unwrap_or(&self.all_provider_impls)
    }

    pub(super) fn set_provider_impls_to_emit(
        &mut self,
        rows: Option<&[TensorEdgePolicyProviderImpl]>,
    ) {
        self.provider_impls_to_emit = rows.map(<[radix_hir::TensorEdgePolicyProviderImpl]>::to_vec);
    }

    pub(super) fn has_provider(
        &self,
        policy_type: TypeId,
        element_type: TypeId,
        rank: usize,
        types: &TypeTable,
    ) -> bool {
        self.all_provider_impls.iter().any(|provider| {
            provider.rank == rank
                && types.equals(provider.policy_type, policy_type)
                && types.equals(provider.element_type, element_type)
                && matches!(provider.policy, ResolvedTensorEdgePolicy::Custom { .. })
        })
    }
}
