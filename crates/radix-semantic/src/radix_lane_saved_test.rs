//! The saved pair on braced `@ radix` backward annotations: `forward_saved` / `saves_type`
//! parsing, predeclared identities, the ruled `(primals...) -> (Y, Saves)` and
//! `(primals..., Saves, upstream) -> (grads...)` signatures, nameable saves in a
//! collection, and the refusals for a orphaned or non-string `saves_type`.

use super::RadixLaneMetadata;
use crate::{PassConfig, SemanticError, SemanticErrorKind, Type};
use radix_diagnostics::DiagnosticId;
use radix_target::Target;

fn analyze(source: &str) -> (crate::SemanticResult, radix_lexer::Interner) {
    let lex = crate::test_support::lex_latin(source);
    let mut parse = radix_parser::parse(lex);
    let program = parse.program.expect("parse");
    let config = PassConfig::for_target(Target::MirWasm);
    let result = crate::analyze(&program, &config, &mut parse.interner);
    (result, parse.interner)
}

fn errors(source: &str) -> Vec<SemanticError> {
    analyze(source)
        .0
        .diagnostics
        .into_iter()
        .filter(SemanticError::is_error)
        .collect()
}

fn expect_error(errors: &[SemanticError], id: DiagnosticId, expected_args: &[(&str, &str)]) {
    let err = errors
        .iter()
        .find(|err| {
            err.kind == SemanticErrorKind::AnnotationInvalid
                && err.diagnostic_id == Some(id)
                && expected_args.iter().all(|(name, value)| {
                    err.args
                        .iter()
                        .any(|arg| arg.name == *name && arg.value == *value)
                })
        })
        .unwrap_or_else(|| panic!("missing {id:?} {expected_args:?} in {errors:?}"));
}

fn primal(annotations: &str) -> String {
    format!(
        "{annotations}\nfunctio loss(tf32[2] a, tf32[2] b) → fractus {{\n    redde (a ⊙ b).mean()\n}}\n"
    )
}

const SAVED: &str = r#"@ radix { lane = "air", backward = "loss_backward", forward_saved = "loss_forward_saved", saves_type = "LossSaves" }"#;

fn saved_names(
    lanes: &RadixLaneMetadata,
    interner: &radix_lexer::Interner,
) -> (String, String, radix_hir::DefId) {
    let (_, backward) = lanes.iter_backward().next().expect("one backward");
    let saved = backward.forward_saved.as_ref().expect("saved pair");
    (
        interner.resolve(saved.companion_name).to_owned(),
        saved
            .saves_type
            .map(|name| interner.resolve(name).to_owned())
            .unwrap_or_default(),
        saved.saves_def_id,
    )
}

#[test]
fn braced_forward_saved_and_saves_type_are_parsed_with_predeclared_identities() {
    let (result, interner) = analyze(&primal(SAVED));
    assert!(
        result.diagnostics.iter().all(|e| !e.is_error()),
        "{:?}",
        result.diagnostics
    );
    let (_, backward) = result.radix_lanes.iter_backward().next().unwrap();
    let saved = backward.forward_saved.as_ref().expect("saved pair");
    let (name, saves_type, saves_def_id) = saved_names(&result.radix_lanes, &interner);
    assert_eq!(name, "loss_forward_saved");
    assert_eq!(saves_type, "LossSaves");
    assert_ne!(saved.companion_def_id, radix_hir::DefId::INVALID);
    assert_ne!(saves_def_id, radix_hir::DefId::INVALID);
    assert_ne!(saves_def_id, backward.companion_def_id);
    // Predeclaration bound both names before resolution, in the companion namespace.
    assert_eq!(
        saved.companion_def_id.0 & radix_types::COMPANION_DEF_ID_FLAG,
        radix_types::COMPANION_DEF_ID_FLAG
    );
    assert!(result.resolver.get_symbol(saved.companion_def_id).is_some());
    let saves_symbol = result
        .resolver
        .get_symbol(saves_def_id)
        .expect("saves type symbol");
    assert_eq!(saves_symbol.name, saved.saves_type.unwrap());
}

#[test]
fn forward_saved_without_saves_type_keeps_the_saves_type_inferred_only() {
    let (result, interner) = analyze(&primal(
        r#"@ radix { lane = "air", backward = "loss_backward", forward_saved = "loss_forward_saved" }"#,
    ));
    let errs = &result.diagnostics;
    assert!(errs.iter().all(|e| !e.is_error()), "{errs:?}");
    let (name, saves_type, saves_def_id) = saved_names(&result.radix_lanes, &interner);
    assert_eq!(name, "loss_forward_saved");
    assert_eq!(saves_type, "");
    assert_ne!(saves_def_id, radix_hir::DefId::INVALID);
}

#[test]
fn saves_type_without_forward_saved_is_refused() {
    let errs = errors(&primal(
        r#"@ radix { lane = "air", backward = "loss_backward", saves_type = "LossSaves" }"#,
    ));
    expect_error(
        &errs,
        DiagnosticId::BackwardSavesTypeWithoutForwardSaved,
        &[],
    );
}

#[test]
fn forward_saved_without_backward_is_refused() {
    let errs = errors(&primal(
        r#"@ radix { lane = "air", forward_saved = "loss_forward_saved" }"#,
    ));
    expect_error(&errs, DiagnosticId::MissingBackwardName, &[]);
}

#[test]
fn non_string_saves_type_is_refused_with_the_payload() {
    let errs = errors(&primal(
        r#"@ radix { lane = "air", backward = "loss_backward", forward_saved = "loss_forward_saved", saves_type = 7 }"#,
    ));
    expect_error(
        &errs,
        DiagnosticId::BackwardSavesTypeInvalidValue,
        &[("value", "not a string")],
    );
}

#[test]
fn non_string_forward_saved_name_is_refused() {
    let errs = errors(&primal(
        r#"@ radix { lane = "air", backward = "loss_backward", forward_saved = ["f"] }"#,
    ));
    expect_error(&errs, DiagnosticId::NotStringBackwardName, &[]);
}

/// The backward companion takes `(primals..., Saves, upstream)` and the forward
/// companion returns `(Y, Saves)`; both name one nominal type per primal.
#[test]
fn saved_pair_signatures_share_one_nominal_saves_type() {
    let (result, _) = analyze(&primal(SAVED));
    let (_, backward) = result.radix_lanes.iter_backward().next().unwrap();
    let saved = backward.forward_saved.clone().unwrap();
    let saves_ty = result
        .resolver
        .get_symbol(saved.saves_def_id)
        .and_then(|symbol| symbol.ty)
        .expect("the saves type symbol carries the shared nominal type");
    assert!(matches!(result.types.get(saves_ty), Type::Struct(def) if *def == saved.saves_def_id));

    let backward_ty = result
        .resolver
        .get_symbol(backward.companion_def_id)
        .unwrap()
        .ty
        .unwrap();
    let Type::Func(backward_sig) = result.types.get(backward_ty) else {
        panic!("backward companion is not a function");
    };
    assert_eq!(backward_sig.params.len(), 4);
    assert_eq!(backward_sig.params[2].ty, saves_ty);
    let forward_ty = result
        .resolver
        .get_symbol(saved.companion_def_id)
        .unwrap()
        .ty
        .unwrap();

    // The upstream cotangent is the primal result, the forward companion's first element.
    let Type::Func(forward_sig) = result.types.get(forward_ty) else {
        panic!("forward companion is not a function");
    };
    assert_eq!(forward_sig.params.len(), 2);
    assert_eq!(forward_sig.params[0].ty, backward_sig.params[0].ty);
    let Type::Tuple(pair) = result.types.get(forward_sig.ret) else {
        panic!("forward companion must return (Y, Saves)");
    };
    assert_eq!(pair.len(), 2);
    assert_eq!(pair[1], saves_ty);
    assert_eq!(pair[0], backward_sig.params[3].ty);
    // `saves_type` binds the type name to the very same nominal identity.
    let named = result.resolver.lookup(saved.saves_type.unwrap()).unwrap();
    assert_eq!(
        result.resolver.get_symbol(named).unwrap().ty,
        Some(saves_ty)
    );
}

/// A staged call: forward with saves, the value used on its own, the saves stored in
/// a named collection, then the backward over the same primals and the stored bundle.
/// The plain primal keeps its `f(primals...) -> Y` call: no bundle comes back.
#[test]
fn staged_forward_saved_stored_in_list_and_backward_typechecks() {
    let source = format!(
        "{}\n{}",
        SAVED,
        r#"
functio loss(tf32[2] a, tf32[2] b) → fractus {
    redde (a ⊙ b).mean()
}

incipit {
    sit lista<f32> flat ← [1.0, 2.0]
    sit tf32[2] a ← flat ↦ tf32[2]
    sit tf32[2] b ← flat ↦ tf32[2]
    sit [value, s] ← loss_forward_saved(a, b)
    sit lista<LossSaves> visits ← [s]
    sit fractus plain ← loss(a, b)
    sit fractus upstream ← 1.0
    sit _ grads ← loss_backward(a, b, visits[0], upstream)
    nota value
    nota plain
}
"#
    );
    let (result, _) = analyze(&source);
    assert!(
        result.is_ok(),
        "staged saved pair should typecheck; errors: {:?}",
        result.diagnostics
    );
}

/// A plain call without the saves slot no longer typechecks against a saved companion.
#[test]
fn saved_backward_without_saves_slot_is_refused() {
    let source = format!(
        "{}\n{}",
        SAVED,
        r#"
functio loss(tf32[2] a, tf32[2] b) → fractus {
    redde (a ⊙ b).mean()
}

incipit {
    sit lista<f32> flat ← [1.0, 2.0]
    sit tf32[2] a ← flat ↦ tf32[2]
    sit tf32[2] b ← flat ↦ tf32[2]
    sit fractus upstream ← 1.0
    sit _ grads ← loss_backward(a, b, upstream)
}
"#
    );
    let errs = errors(&source);
    assert!(
        errs.iter()
            .any(|e| e.diagnostic_id == Some(DiagnosticId::WrongNumberOfArguments)),
        "errors: {errs:?}"
    );
}

#[test]
fn saved_backward_rejects_empty_residual() {
    let source = format!(
        "{}\n{}",
        SAVED,
        r#"
functio loss(tf32[2] a, tf32[2] b) → fractus {
    redde (a ⊙ b).mean()
}
incipit {
    sit lista<f32> flat ← [1.0, 2.0]
    sit tf32[2] a ← flat ↦ tf32[2]
    sit _ grads ← loss_backward(a, a, nulla, 1.0)
}
"#
    );
    let errs = errors(&source);
    assert!(
        errs.iter()
            .any(|e| e.diagnostic_id == Some(DiagnosticId::SemanticArgumentTypeMismatch)),
        "empty residual must not stand in for saves: {errs:?}"
    );
}

/// Two primals' saves bundles are distinct nominal types: passing one primal's bundle
/// to the other's backward companion is a type mismatch.
#[test]
fn mismatched_saves_type_is_refused() {
    let source = format!(
        "{}\n{}",
        SAVED,
        r#"
functio loss(tf32[2] a, tf32[2] b) → fractus {
    redde (a ⊙ b).mean()
}

@ radix { lane = "air", backward = "other_backward", forward_saved = "other_forward_saved", saves_type = "OtherSaves" }
functio other(tf32[2] a, tf32[2] b) → fractus {
    redde (a + b).mean()
}

incipit {
    sit lista<f32> flat ← [1.0, 2.0]
    sit tf32[2] a ← flat ↦ tf32[2]
    sit tf32[2] b ← flat ↦ tf32[2]
    sit [o, s_other] ← other_forward_saved(a, b)
    sit fractus upstream ← 1.0
    sit _ grads ← loss_backward(a, b, s_other, upstream)
    nota o
}
"#
    );
    let errs = errors(&source);
    assert!(
        errs.iter()
            .any(|e| e.kind == SemanticErrorKind::TypeMismatch),
        "a foreign saves bundle must not typecheck; errors: {errs:?}"
    );
}

/// Both attached signatures are the [`SavedBackwardAbi`] contract, the one a Phase 3
/// `custom_vjp` pair is checked against: with `wrt = ["b"]` the backward companion still
/// takes every primal, then the bundle, then the upstream cotangent, and returns only
/// `b`'s slot; the forward companion returns `(Y, Saves)`.
#[test]
fn saved_pair_signatures_follow_the_custom_vjp_contract() {
    use radix_types::{BackwardCompanionAbi, SavedBackwardAbi};

    let (result, _) = analyze(&primal(
        r#"@ radix { lane = "air", backward = "loss_backward", wrt = ["b"], forward_saved = "loss_forward_saved", saves_type = "LossSaves" }"#,
    ));
    assert!(
        result.diagnostics.iter().all(|e| !e.is_error()),
        "{:?}",
        result.diagnostics
    );
    let (_, backward) = result.radix_lanes.iter_backward().next().unwrap();
    let saved = backward.forward_saved.clone().unwrap();
    let signature = |def_id| match result
        .types
        .get(result.resolver.get_symbol(def_id).unwrap().ty.unwrap())
    {
        Type::Func(sig) => sig.clone(),
        _ => panic!("expected a function type"),
    };
    let backward_sig = signature(backward.companion_def_id);
    let forward_sig = signature(saved.companion_def_id);
    let saves_ty = result
        .resolver
        .get_symbol(saved.saves_def_id)
        .unwrap()
        .ty
        .unwrap();
    let param_tys = |sig: &crate::FuncSig| sig.params.iter().map(|p| p.ty).collect::<Vec<_>>();

    // The contract over the primal's parameter and result types as typecheck sees them:
    // two primals, pruned by `wrt = ["b"]` to the second one's slot.
    let pruned = BackwardCompanionAbi {
        primal_params: param_tys(&backward_sig)[..2].to_vec(),
        gradient_slots: vec![param_tys(&backward_sig)[1]],
        upstream: param_tys(&backward_sig)[3],
    };
    let contract = SavedBackwardAbi::new(&pruned, saves_ty);
    // `backward(primals..., Saves, upstream) -> (grads...)`
    assert_eq!(param_tys(&backward_sig), contract.backward_params());
    let Type::Tuple(grads) = result.types.get(backward_sig.ret) else {
        panic!("backward companion must return a gradient tuple");
    };
    assert_eq!(grads.as_slice(), contract.gradient_slots());
    // `forward_saved(primals...) -> (Y, Saves)`: the same primals, the value first.
    assert_eq!(param_tys(&forward_sig), contract.forward_saved_params());
    let Type::Tuple(pair) = result.types.get(forward_sig.ret) else {
        panic!("forward companion must return (Y, Saves)");
    };
    assert_eq!(pair.as_slice(), contract.forward_saved_return());
    assert_eq!(contract.saves(), saves_ty);
    // Both companions keep the primal's generic descriptors.
    assert_eq!(forward_sig.type_params, backward_sig.type_params);
}
