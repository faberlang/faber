use super::evaluate_intrinsic_lifecycle;
use crate::locale::LocalePack;
use radix_diagnostics::{DiagnosticId, Edition, FixApplicability};
use radix_intrinsics::IntrinsicLifecycle;
use radix_lexer::Span;

fn load_en_pack() -> LocalePack {
    LocalePack::from_toml_str(include_str!("../../../../../locale/en/pack.toml"))
        .expect("en pack parses")
}

fn load_la_pack() -> LocalePack {
    LocalePack::from_toml_str(include_str!("../../../../../locale/la/pack.toml"))
        .expect("la pack parses")
}

#[test]
fn active_and_retired_lifecycles_behave_uniformly() {
    let call_span = Span::new(10, 22);
    let fix_span = Span::new(12, 20);

    let (diag, rejected) = evaluate_intrinsic_lifecycle(
        IntrinsicLifecycle::Active,
        Edition::Balbus,
        None,
        call_span,
        fix_span,
    );
    assert!(diag.is_none());
    assert!(!rejected);

    let (diag, rejected) = evaluate_intrinsic_lifecycle(
        IntrinsicLifecycle::Retired {
            diagnostic: DiagnosticId::SoftmaxCausalRetired,
        },
        Edition::Balbus,
        None,
        call_span,
        fix_span,
    );
    let err = diag.expect("retired diagnostic");
    assert!(rejected);
    assert!(err.is_error());
    assert_eq!(err.diagnostic_id, Some(DiagnosticId::SoftmaxCausalRetired));
}

#[test]
fn deprecated_intrinsic_projects_replacement_through_locale_pack_and_transitions_at_retired() {
    let en = load_en_pack();
    let la = load_la_pack();
    let call_span = Span::new(4, 18);
    let fix_span = Span::new(6, 13);
    // `RadixAnnotationDeprecated` carries a registry DeprecationSpec retiring at Edition::Hyginus.
    let lifecycle = IntrinsicLifecycle::Deprecated {
        diagnostic: DiagnosticId::RadixAnnotationDeprecated,
        replacement: Some(radix_intrinsics::IntrinsicId::Append.canonical_key()),
    };

    // Pre-retirement in Balbus with `en` pack: soft advisory with localized `append` TextEdit.
    let (diag_en_balbus, rejected_en_balbus) =
        evaluate_intrinsic_lifecycle(lifecycle, Edition::Balbus, Some(&en), call_span, fix_span);
    let err = diag_en_balbus.expect("soft advisory in balbus");
    assert!(!rejected_en_balbus);
    assert!(!err.is_error());
    assert!(
        err.args
            .iter()
            .any(|arg| arg.name == "replacement" && arg.value == "append"),
        "expected English intrinsic surface 'append', got {:?}",
        err.args
    );
    assert_eq!(err.fixes.len(), 1);
    assert_eq!(
        err.fixes[0].applicability,
        FixApplicability::MachineApplicable
    );
    assert_eq!(err.fixes[0].edits[0].span, fix_span);
    assert_eq!(err.fixes[0].edits[0].replacement, "append");

    // Pre-retirement in Balbus with `la` pack: projects canonical Latin surface.
    let (diag_la_balbus, rejected_la_balbus) =
        evaluate_intrinsic_lifecycle(lifecycle, Edition::Balbus, Some(&la), call_span, fix_span);
    let err_la = diag_la_balbus.expect("soft advisory in la");
    assert!(!rejected_la_balbus);
    assert_eq!(
        err_la.fixes[0].edits[0].replacement,
        radix_intrinsics::IntrinsicId::Append.canonical_key()
    );

    // At retirement in Hyginus: hard error, still carrying localized fix-it.
    let (diag_en_hyginus, rejected_en_hyginus) =
        evaluate_intrinsic_lifecycle(lifecycle, Edition::Hyginus, Some(&en), call_span, fix_span);
    let err_hyg = diag_en_hyginus.expect("hard error in hyginus");
    assert!(rejected_en_hyginus);
    assert!(err_hyg.is_error());
    assert_eq!(err_hyg.fixes[0].edits[0].replacement, "append");
}

#[test]
fn constructor_intrinsic_lifecycle_enforces_active_deprecated_and_retired() {
    use super::{check_constructor_intrinsic_lifecycle, lookup_and_check_constructor_intrinsic};
    use crate::passes::typecheck::TypeChecker;
    use crate::{Resolver, TypeTable};
    use radix_hir::{HirExpression, HirExpressionKind, HirId};
    use radix_intrinsics::{ConstructorIntrinsic, IntrinsicId, IntrinsicReceiver};
    use radix_lexer::Interner;
    use radix_target::Target;

    let en = load_en_pack();
    let la = load_la_pack();
    let call_id = HirId(42);
    let call_span = Span::new(0, 20);
    let member_span = Span::new(5, 12);

    // 1. Live `CONSTRUCTOR_INTRINSICS` lookup (`praeimple` / `prefill`) enforces `Active` cleanly.
    let mut resolver = Resolver::new();
    resolver.record_type_receiver_constructor_call(call_id);
    let mut interner = Interner::new();
    let prefill_sym = interner.intern("prefill");
    let mut types = TypeTable::new();
    let mut checker = TypeChecker::new(&resolver, &mut types, Some(&interner), Target::HirRust);
    checker.config.locale_pack = Some(&en);
    checker.config.edition = Edition::Balbus;
    checker.member_name_spans.insert(call_id, member_span);
    checker.shape_site.call = Some(call_id);

    let (entry, rejected) = lookup_and_check_constructor_intrinsic(
        &mut checker,
        IntrinsicReceiver::List,
        "prefill",
        call_span,
    )
    .expect("en prefill resolves to ConstructorIntrinsic");
    assert_eq!(entry.faber_name, "praeimple");
    assert!(!rejected);
    assert!(checker.errors.is_empty());

    // 2. Simulated Deprecated constructor: soft advisory + localized fix-it in Balbus,
    //    hard error rejection in Hyginus.
    let deprecated_ctor = ConstructorIntrinsic {
        lifecycle: IntrinsicLifecycle::Deprecated {
            diagnostic: DiagnosticId::RadixAnnotationDeprecated,
            replacement: Some(IntrinsicId::Append.canonical_key()),
        },
        ..*entry
    };
    let rejected_balbus =
        check_constructor_intrinsic_lifecycle(&mut checker, &deprecated_ctor, call_span);
    assert!(!rejected_balbus);
    assert_eq!(checker.errors.len(), 1);
    assert!(!checker.errors[0].is_error());
    assert_eq!(checker.errors[0].fixes[0].edits[0].span, member_span);
    assert_eq!(checker.errors[0].fixes[0].edits[0].replacement, "append");

    checker.errors.clear();
    checker.config.edition = Edition::Hyginus;
    let rejected_hyginus =
        check_constructor_intrinsic_lifecycle(&mut checker, &deprecated_ctor, call_span);
    assert!(rejected_hyginus);
    assert_eq!(checker.errors.len(), 1);
    assert!(checker.errors[0].is_error());
    assert_eq!(checker.errors[0].fixes[0].edits[0].replacement, "append");

    // 3. Simulated Retired constructor in Latin locale: immediate hard error rejection.
    checker.errors.clear();
    checker.config.locale_pack = Some(&la);
    checker.config.edition = Edition::Balbus;
    let retired_ctor = ConstructorIntrinsic {
        lifecycle: IntrinsicLifecycle::Retired {
            diagnostic: DiagnosticId::SoftmaxCausalRetired,
        },
        ..deprecated_ctor
    };
    let rejected_retired =
        check_constructor_intrinsic_lifecycle(&mut checker, &retired_ctor, call_span);
    assert!(rejected_retired);
    assert_eq!(checker.errors.len(), 1);
    assert!(checker.errors[0].is_error());
    assert_eq!(
        checker.errors[0].diagnostic_id,
        Some(DiagnosticId::SoftmaxCausalRetired)
    );

    // 4. Wiring check through `check_method_call` with `is_type_receiver_constructor_call`.
    checker.errors.clear();
    checker.config.locale_pack = Some(&en);
    let mut recv = HirExpression {
        id: HirId(41),
        kind: HirExpressionKind::Error,
        ty: None,
        span: call_span,
    };
    let mut name = prefill_sym;
    let mut args = Vec::new();
    let _ = checker.with_shape_call(call_id, |tc| {
        tc.check_method_call(&mut recv, &mut name, &[], &mut args, None)
    });
    // `prefill` is Active so no lifecycle diagnostic was emitted by the constructor hook.
    assert!(
        !checker
            .errors
            .iter()
            .any(|e| e.diagnostic_id == Some(DiagnosticId::SoftmaxCausalRetired))
    );
}
