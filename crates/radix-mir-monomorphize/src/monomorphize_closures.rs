//! Intra-module closure and synthetic-helper specialization for [`MonomorphizationState`].

#[path = "monomorphize_closure_walk.rs"]
mod walk;

pub(crate) use walk::{
    SyntheticRef, closure_env_contains_param, place_references_any_env,
    rewrite_function_closure_envs, rewrite_place_closure_envs, rewrite_synthetic_refs_in_function,
};

use super::*;
use radix_mir::{MirClosureEnvironmentId, MirFunction, MirFunctionId};

impl<'a, 'lowerer, 'unit> MonomorphizationState<'a, 'lowerer, 'unit> {
    /// Specialize direct helper calls, closure values/callees, closure environments, and
    /// function-constant references inside `function`, propagating parent closure-environment
    /// remappings into nested closures.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn specialize_synthetic_callees_with_envs(
        &mut self,
        function: &mut MirFunction,
        bindings: &MirGenericBindings,
        policy_bindings: &MirPolicyBindings,
        span: Span,
        parent_env_remaps: &FxHashMap<MirClosureEnvironmentId, MirClosureEnvironmentId>,
        allocation: &mut StagedAllocation<MirMonomorphizationKey>,
        staged_helpers: &mut StagedHelpers,
    ) -> bool {
        let mut specialized: FxHashMap<MirFunctionId, MirFunctionId> = FxHashMap::default();
        let mut specialized_envs: FxHashMap<MirClosureEnvironmentId, MirClosureEnvironmentId> =
            FxHashMap::default();
        rewrite_synthetic_refs_in_function(function, |site| match site {
            SyntheticRef::Function(id) => {
                let Some(next) = self.specialize_synthetic_function_id(
                    *id,
                    bindings,
                    policy_bindings,
                    span,
                    parent_env_remaps,
                    &mut specialized,
                    &mut specialized_envs,
                    allocation,
                    staged_helpers,
                ) else {
                    return false;
                };
                *id = next;
                true
            }
            SyntheticRef::Closure {
                function: id,
                environment_id,
            } => {
                let Some(next) = self.specialize_synthetic_function_id(
                    *id,
                    bindings,
                    policy_bindings,
                    span,
                    parent_env_remaps,
                    &mut specialized,
                    &mut specialized_envs,
                    allocation,
                    staged_helpers,
                ) else {
                    return false;
                };
                *id = next;
                if let Some(&next_env) = specialized_envs.get(environment_id) {
                    *environment_id = next_env;
                }
                true
            }
            SyntheticRef::ClosureEnv(env_id) => {
                let Some(owner) = self
                    .lowerer
                    .closure_environments
                    .iter()
                    .find(|env| env.id == *env_id)
                    .map(|env| env.function)
                else {
                    return true;
                };
                if self
                    .specialize_synthetic_function_id(
                        owner,
                        bindings,
                        policy_bindings,
                        span,
                        parent_env_remaps,
                        &mut specialized,
                        &mut specialized_envs,
                        allocation,
                        staged_helpers,
                    )
                    .is_none()
                {
                    return false;
                }
                if let Some(&next_env) = specialized_envs.get(env_id) {
                    *env_id = next_env;
                }
                true
            }
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn specialize_synthetic_function_id(
        &mut self,
        helper: MirFunctionId,
        bindings: &MirGenericBindings,
        policy_bindings: &MirPolicyBindings,
        span: Span,
        parent_env_remaps: &FxHashMap<MirClosureEnvironmentId, MirClosureEnvironmentId>,
        specialized: &mut FxHashMap<MirFunctionId, MirFunctionId>,
        specialized_envs: &mut FxHashMap<MirClosureEnvironmentId, MirClosureEnvironmentId>,
        allocation: &mut StagedAllocation<MirMonomorphizationKey>,
        staged_helpers: &mut StagedHelpers,
    ) -> Option<MirFunctionId> {
        if let Some(&id) = specialized.get(&helper) {
            return Some(id);
        }
        let Some(candidate) = self
            .function_index
            .function(&self.lowerer.functions, helper)
        else {
            return Some(helper);
        };
        let has_deferred_tensor_policies = self
            .lowerer
            .deferred_tensor_policies
            .iter()
            .any(|pending| pending.function == helper);
        let old_env = self
            .lowerer
            .closure_environments
            .iter()
            .find(|env| env.function == helper)
            .cloned();
        let env_needs_specialization = old_env.as_ref().is_some_and(|env| {
            closure_env_contains_param(self.types(), env)
                || env.captures.iter().any(|capture| {
                    place_references_any_env(&capture.source_place, parent_env_remaps)
                })
        });
        if candidate.source.is_some()
            || (!function_contains_param(self.types(), candidate)
                && !has_deferred_tensor_policies
                && !env_needs_specialization)
        {
            return Some(helper);
        }
        let mut clone = candidate.clone();
        let Some(id) = allocation.reserve_aux_id() else {
            self.lowerer.errors.push(MirError::validation(
                span,
                "package MIR function id space is exhausted",
            ));
            return None;
        };
        clone.id = id;
        let mut child_env_remaps = parent_env_remaps.clone();
        if let Some(mut new_env) = old_env {
            let old_env_id = new_env.id;
            let new_env_id = MirClosureEnvironmentId(id.0);
            new_env.id = new_env_id;
            new_env.function = id;
            if !self.substitute_ty_in_place(&mut new_env.value_ty, bindings, policy_bindings, span)
            {
                return None;
            }
            for capture in &mut new_env.captures {
                if !self.substitute_ty_in_place(&mut capture.ty, bindings, policy_bindings, span) {
                    return None;
                }
                rewrite_place_closure_envs(&mut capture.source_place, parent_env_remaps);
            }
            child_env_remaps.insert(old_env_id, new_env_id);
            specialized_envs.insert(old_env_id, new_env_id);
            staged_helpers.closure_environments.push(new_env);
        }
        rewrite_function_closure_envs(&mut clone, &child_env_remaps);
        if !self.substitute_function(&mut clone, bindings, policy_bindings, span) {
            return None;
        }
        if !self.specialize_synthetic_callees_with_envs(
            &mut clone,
            bindings,
            policy_bindings,
            span,
            &child_env_remaps,
            allocation,
            staged_helpers,
        ) {
            return None;
        }
        if has_deferred_tensor_policies
            && !self.resolve_deferred_tensor_policies_with_bindings(
                helper,
                policy_bindings,
                &mut clone,
                span,
            )
        {
            return None;
        }
        staged_helpers.push(helper, clone);
        specialized.insert(helper, id);
        Some(id)
    }
}
