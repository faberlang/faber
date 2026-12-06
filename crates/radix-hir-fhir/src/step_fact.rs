//! Conservative re-derivation of range step facts at the decode boundary.
//!
//! A serialized [`HirRangeStepFact`] is producer data, not a proof: the wire
//! accepts `known-positive` beside a step that is not one, and the Rust
//! reduction entry omits its runtime `RangeStep` guard only when positivity
//! is proven. Every codec therefore re-derives the fact from the authored step
//! after referential validation: a positive integer literal keeps its
//! `KnownPositive` fact, a nonpositive or negated literal keeps
//! `KnownNonpositive`, any other step decodes as `Unknown` and keeps the
//! runtime guard, and a range without a step is `Absent`. Literal facts
//! round-trip unchanged; folded-constant steps such as `1 - 3` lose their
//! compile-time classification across the wire and trap at range entry
//! instead.

use crate::artifact::{HirArtifact, ProviderCarriageEntryWire};
use radix_hir::visit::{HirVisitorMut, walk_expr_mut, walk_program_mut};
use radix_hir::{
    HirExpression, HirExpressionKind, HirItemKind, HirLiteral, HirRangeStepFact, HirUnOp,
};

/// Re-derive every range step fact in the decoded unit (and its carried
/// providers) from the authored step expressions, discarding unprovable wire
/// claims.
pub(crate) fn normalize_range_step_facts(artifact: &mut HirArtifact) {
    normalize_module(&mut artifact.hir, &mut artifact.presentation.test_hooks);
    for entry in artifact.provider_units.values_mut() {
        normalize_provider(entry);
    }
}

fn normalize_provider(entry: &mut ProviderCarriageEntryWire) {
    if let ProviderCarriageEntryWire::Unit(unit) = entry {
        // Provider units carry no presentation sidecar; their HIR tree alone.
        normalize_module(&mut unit.hir, &mut []);
        for nested in unit.nested.values_mut() {
            normalize_provider(nested);
        }
    }
}

fn normalize_module(module: &mut radix_hir::HirModule, test_hooks: &mut [radix_hir::HirTestHook]) {
    let mut normalizer = StepFactNormalizer;
    walk_program_mut(&mut normalizer, module);
    for item in &mut module.items {
        // Folded module constants keep their authored body for re-emission;
        // that retained tree needs the same re-derivation.
        if let HirItemKind::Constant(constant) = &mut item.kind
            && let Some(authored) = constant
                .statica
                .as_mut()
                .and_then(|statica| statica.authored.as_deref_mut())
        {
            normalizer.visit_expr_mut(authored);
        }
    }
    for hook in test_hooks.iter_mut() {
        normalizer.visit_block_mut(&mut hook.body);
    }
}

struct StepFactNormalizer;

impl HirVisitorMut for StepFactNormalizer {
    fn visit_expr_mut(&mut self, expr: &mut HirExpression) {
        if let HirExpressionKind::Range {
            step, step_fact, ..
        } = &mut expr.kind
        {
            *step_fact = derived_step_fact(step.as_deref());
        }
        walk_expr_mut(self, expr);
    }
}

/// The fact proven by the step expression alone: no step is `Absent`, a
/// positive integer literal is `KnownPositive`, a nonpositive or negated
/// literal is `KnownNonpositive`, and anything else is `Unknown`.
fn derived_step_fact(step: Option<&HirExpression>) -> HirRangeStepFact {
    let Some(expr) = step else {
        return HirRangeStepFact::Absent;
    };
    match &expr.kind {
        HirExpressionKind::Literal(HirLiteral::Int(value)) => {
            if *value > 0 {
                HirRangeStepFact::KnownPositive
            } else {
                HirRangeStepFact::KnownNonpositive
            }
        }
        HirExpressionKind::Unary(HirUnOp::Neg, inner) => match &inner.kind {
            HirExpressionKind::Literal(HirLiteral::Int(_) | HirLiteral::BigInt(_)) => {
                HirRangeStepFact::KnownNonpositive
            }
            _ => HirRangeStepFact::Unknown,
        },
        _ => HirRangeStepFact::Unknown,
    }
}

#[cfg(test)]
#[path = "step_fact_test.rs"]
mod tests;
