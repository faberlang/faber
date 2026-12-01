//! Discovery of forwarded word-policy parameters in intrinsic method calls.

use crate::{
    HirExpression, HirExpressionKind, HirFunction,
    visit::{HirVisitor, walk_expr},
};
use radix_lexer::{Interner, Symbol};
use radix_syntax::GenericParamKind;
use radix_types::{GenericPolicyArg, Type, TypeTable};

/// Intrinsic policy slot fed by a forwarded word parameter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WordPolicySlot {
    /// The layout of a rotary position embedding.
    RopeLayout,
    /// The masking mode of softmax.
    SoftmaxMask,
}

/// Discover unambiguous policy parameters, in declaration order.
/// A parameter used in both slots is omitted: consumers cannot handle it as a
/// single word domain. Only resolved forwarded witnesses are considered.
pub fn word_policy_params(
    types: &TypeTable,
    interner: &Interner,
    func: &HirFunction,
) -> Vec<(usize, Symbol, WordPolicySlot)> {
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
                if let Some((slot, name)) = slot {
                    if let Some(GenericPolicyArg::Param(param)) = self
                        .types
                        .resolved_generic_calls
                        .iter()
                        .rev()
                        .find(|row| row.call_span == receiver.span)
                        .and_then(|row| row.policy_argument(self.interner, name))
                    {
                        self.uses.push((param, slot));
                    }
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
    func.type_params
        .iter()
        .enumerate()
        .filter_map(|(index, param)| {
            if param.kind != GenericParamKind::Policy {
                return None;
            }
            let mut slots = collector
                .uses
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
