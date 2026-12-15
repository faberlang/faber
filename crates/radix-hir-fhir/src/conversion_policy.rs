//! Wire rows for the conversion checker's per-template policy verdicts.

use std::collections::BTreeSet;

use radix_hir::visit::{HirVisitor, walk_expr};
use radix_hir::{HirExpression, HirExpressionKind, HirId, HirModule};
use radix_types::TypeTable;

use crate::HirArtifactError;

fn conversion_ids(hir: &HirModule) -> BTreeSet<u32> {
    #[derive(Default)]
    struct Collector(BTreeSet<u32>);

    impl HirVisitor for Collector {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if matches!(
                expr.kind,
                HirExpressionKind::Conversion { .. } | HirExpressionKind::ConversionAssign { .. }
            ) {
                self.0.insert(expr.id.0);
            }
            walk_expr(self, expr);
        }
    }

    let mut collector = Collector::default();
    collector.visit_program(hir);
    collector.0
}

/// Capture allowed policy masks for conversion expressions still in the unit.
/// Pruned template IDs are not part of the snapshot and must not be restored.
#[must_use]
pub fn conversion_policy_verdicts(hir: &HirModule, types: &TypeTable) -> Vec<(HirId, u16)> {
    if types.conversion_policy_verdicts.is_empty() {
        return Vec::new();
    }
    conversion_ids(hir)
        .into_iter()
        .filter_map(|id| {
            types
                .conversion_policy_verdicts
                .get(&id)
                .map(|&mask| (HirId(id), mask))
        })
        .collect()
}

pub(crate) fn validate(hir: &HirModule, rows: &[(HirId, u16)]) -> Result<(), HirArtifactError> {
    if rows.is_empty() {
        return Ok(());
    }
    let ids = conversion_ids(hir);
    let allowed_bits = radix_syntax::ConversionPolicy::ALL
        .iter()
        .fold(0, |bits, policy| bits | policy.bit());
    let mut previous = None;
    for &(id, mask) in rows {
        let detail = if !ids.contains(&id.0) {
            "row does not name a conversion expression"
        } else if previous.is_some_and(|previous| previous >= id.0) {
            "rows must be unique and ordered by expression id"
        } else if mask & !allowed_bits != 0 {
            "mask contains an unknown conversion policy bit"
        } else {
            previous = Some(id.0);
            continue;
        };
        return Err(HirArtifactError::MalformedSnapshot {
            kind: "conversion policy verdicts",
            detail: format!("{detail}: HirId({})", id.0),
        });
    }
    Ok(())
}
