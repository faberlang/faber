//! Discovery of forwarded word-policy parameters in intrinsic method calls.

use crate::{
    HirExpression, HirExpressionKind, HirFunction, HirItemKind, HirModule,
    visit::{HirVisitor, walk_expr},
};
use handroll::{FxHashMap, FxHashSet};
use radix_lexer::{Interner, Symbol};
use radix_syntax::GenericParamKind;
use radix_types::{DefId, GenericPolicyArg, GenericWitness, Type, TypeTable};
use serde::{Deserialize, Serialize};

/// Intrinsic policy slot fed by a forwarded word parameter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum WordPolicySlot {
    /// The layout of a rotary position embedding.
    RopeLayout,
    /// The masking mode of softmax.
    SoftmaxMask,
}

fn direct_tensor_word_policy_uses(
    types: &TypeTable,
    interner: &Interner,
    func: &HirFunction,
) -> Vec<(Symbol, WordPolicySlot)> {
    struct Collector<'a> {
        types: &'a TypeTable,
        interner: &'a Interner,
        uses: Vec<(Symbol, WordPolicySlot)>,
    }
    impl HirVisitor for Collector<'_> {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if let HirExpressionKind::MethodCall(receiver, method, _, _, _) = &expr.kind
                && receiver.ty.is_some_and(|ty| {
                    matches!(
                        self.types.get(self.types.peel_access_marker(ty).1),
                        Type::Tensor(..)
                    )
                })
            {
                let slot = match self.interner.resolve(*method) {
                    "rope" => Some((WordPolicySlot::RopeLayout, "layout")),
                    "softmax" => Some((WordPolicySlot::SoftmaxMask, "mask")),
                    _ => None,
                };
                if let Some((slot, name)) = slot
                    && let Some(GenericPolicyArg::Param(param)) = self
                        .types
                        .resolved_generic_calls
                        .iter()
                        .rev()
                        .find(|row| row.call_id == Some(expr.id))
                        .and_then(|row| row.policy_argument(self.interner, name))
                {
                    self.uses.push((param, slot));
                }
            }
            walk_expr(self, expr);
        }
    }
    let mut collector = Collector {
        types,
        interner,
        uses: Vec::new(),
    };
    if let Some(body) = &func.body {
        collector.visit_block(body);
    }
    collector.uses
}

/// Discover unambiguous policy parameters, in declaration order.
/// A parameter used in both slots is omitted: consumers cannot handle it as a
/// single word domain. Only resolved forwarded witnesses are considered.
pub fn word_policy_params(
    types: &TypeTable,
    interner: &Interner,
    func: &HirFunction,
) -> Vec<(usize, Symbol, WordPolicySlot)> {
    let uses = direct_tensor_word_policy_uses(types, interner, func);
    func.type_params
        .iter()
        .enumerate()
        .filter_map(|(index, param)| {
            if param.kind != GenericParamKind::Policy {
                return None;
            }
            let mut slots = uses
                .iter()
                .filter(|(name, _)| *name == param.name)
                .map(|(_, slot)| *slot);
            let first = slots.next()?;
            slots
                .all(|slot| slot == first)
                .then_some((index, param.name, first))
        })
        .collect()
}

/// Discover unambiguous policy parameters across a module's top-level functions,
/// propagating through direct calls and imported namespace calls to a fixed point.
///
/// A parameter feeding both `RopeLayout` and `SoftmaxMask` — directly or
/// transitively — is omitted so backends refuse it instead of guessing a domain.
pub fn module_word_policy_params<'e>(
    hir: &HirModule,
    types: &TypeTable,
    interner: &Interner,
    external: impl Fn(DefId, Symbol) -> Option<&'e [(usize, Symbol, WordPolicySlot)]>,
) -> FxHashMap<DefId, Vec<(usize, Symbol, WordPolicySlot)>> {
    let mut uses: FxHashMap<DefId, FxHashSet<(usize, Symbol, WordPolicySlot)>> =
        FxHashMap::default();
    for item in &hir.items {
        let HirItemKind::Function(func) = &item.kind else {
            continue;
        };
        let mut entries = FxHashSet::default();
        for (name, slot) in direct_tensor_word_policy_uses(types, interner, func) {
            for (index, param) in func.type_params.iter().enumerate() {
                if param.name == name && param.kind == GenericParamKind::Policy {
                    entries.insert((index, name, slot));
                }
            }
        }
        uses.insert(item.def_id, entries);
    }

    loop {
        let previous = uses.clone();
        for item in &hir.items {
            let HirItemKind::Function(func) = &item.kind else {
                continue;
            };
            struct Calls<'a, F> {
                types: &'a TypeTable,
                previous: &'a FxHashMap<DefId, FxHashSet<(usize, Symbol, WordPolicySlot)>>,
                external: &'a F,
                found: Vec<(Symbol, WordPolicySlot)>,
            }
            impl<'e, F> HirVisitor for Calls<'_, F>
            where
                F: Fn(DefId, Symbol) -> Option<&'e [(usize, Symbol, WordPolicySlot)]>,
            {
                fn visit_expr(&mut self, expr: &HirExpression) {
                    if let HirExpressionKind::Call(callee, _, _, _) = &expr.kind
                        && let HirExpressionKind::Path(def) = &callee.kind
                        && let Some(params) = self.previous.get(def)
                        && let Some(row) =
                            self.types.resolved_generic_calls.iter().rev().find(|row| {
                                row.call_id == Some(expr.id)
                                    && row.callee.is_none_or(|id| id == *def)
                            })
                    {
                        for (index, name, slot) in params {
                            if let Some(binding) = row.bindings.get(*index)
                                && binding.name == *name
                                && let GenericWitness::Policy(GenericPolicyArg::Param(param)) =
                                    binding.witness
                            {
                                self.found.push((param, *slot));
                            }
                        }
                    }
                    if let HirExpressionKind::MethodCall(receiver, method, _, _, _) = &expr.kind
                        && let HirExpressionKind::Path(namespace) = receiver.kind
                        && let Some(params) = (self.external)(namespace, *method)
                        && let Some(row) = self
                            .types
                            .resolved_generic_calls
                            .iter()
                            .rev()
                            .find(|row| row.call_id == Some(expr.id))
                    {
                        for (index, name, slot) in params {
                            if let Some(binding) = row.bindings.get(*index)
                                && binding.name == *name
                                && let GenericWitness::Policy(GenericPolicyArg::Param(param)) =
                                    binding.witness
                            {
                                self.found.push((param, *slot));
                            }
                        }
                    }
                    walk_expr(self, expr);
                }
            }
            let mut calls = Calls {
                types,
                previous: &previous,
                external: &external,
                found: Vec::new(),
            };
            if let Some(body) = &func.body {
                calls.visit_block(body);
            }
            let Some(entries) = uses.get_mut(&item.def_id) else {
                continue;
            };
            for (name, slot) in calls.found {
                for (index, param) in func.type_params.iter().enumerate() {
                    if param.name == name && param.kind == GenericParamKind::Policy {
                        entries.insert((index, name, slot));
                    }
                }
            }
        }
        if uses == previous {
            break;
        }
    }

    uses.into_iter()
        .filter_map(|(id, entries)| {
            let mut params: Vec<_> = entries
                .iter()
                .copied()
                .filter(|(index, _, slot)| {
                    !entries
                        .iter()
                        .any(|(other, _, other_slot)| index == other && slot != other_slot)
                })
                .collect();
            params.sort_by_key(|(index, _, _)| *index);
            (!params.is_empty()).then_some((id, params))
        })
        .collect()
}
