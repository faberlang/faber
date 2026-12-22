use super::*;
use radix_diagnostics::FixApplicability;
use radix_hir::HirItemKind;

fn simulated_hyginus_rule(ctx: &CompatContext<'_>, out: &mut Vec<SemanticError>) {
    for item in &ctx.hir.items {
        if let HirItemKind::Function(func) = &item.kind {
            let name = ctx.interner.resolve(func.name);
            if name == "legacy_behavior" {
                let fix = DiagnosticFix::single(
                    FixApplicability::MachineApplicable,
                    item.span,
                    "explicit_behavior".to_owned(),
                );
                out.push(future_incompat_warning(
                    DiagnosticId::IoFormDeprecated,
                    WarningKind::IoFormDeprecated,
                    item.span,
                    fix,
                ));
            }
        }
    }
}

#[test]
fn compat_pass_runs_only_for_edition_next_and_emits_semantics_preserving_fix() {
    let unit = crate::test_support::analyze_source_la(
        "@ publica\nfunctio legacy_behavior() → signatus { redde 1 }\n",
    );
    let hir = unit.hir.as_ref().expect("lowered HIR");
    let rules = [CompatRule {
        id: "simulated_balbus_to_hyginus",
        target_edition: Edition::Hyginus,
        run: simulated_hyginus_rule,
    }];

    // In Balbus (`edition.next() == Some(Hyginus)`): rule fires with a warning + TextEdit.
    let balbus_diags = check_with_rules(
        hir,
        &unit.resolver,
        &unit.types,
        &unit.interner,
        Edition::Balbus,
        &rules,
    );
    assert_eq!(balbus_diags.len(), 1);
    assert!(!balbus_diags[0].is_error());
    assert_eq!(
        balbus_diags[0].diagnostic_id,
        Some(DiagnosticId::IoFormDeprecated)
    );
    assert_eq!(balbus_diags[0].fixes.len(), 1);
    assert_eq!(
        balbus_diags[0].fixes[0].applicability,
        FixApplicability::MachineApplicable
    );
    assert_eq!(
        balbus_diags[0].fixes[0].edits[0].replacement,
        "explicit_behavior"
    );

    // In Hyginus (`edition.next() == None`): forward-compat rules do not fire.
    let hyginus_diags = check_with_rules(
        hir,
        &unit.resolver,
        &unit.types,
        &unit.interner,
        Edition::Hyginus,
        &rules,
    );
    assert!(hyginus_diags.is_empty());
}
