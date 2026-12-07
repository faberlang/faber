//! Concrete empty error channels must agree at declarations and call sites.

use super::test_support::analyze_source_la;
use radix_diagnostics::DiagnosticId;
use radix_hir::HirItemKind;

#[test]
fn empty_channel_is_infallible_in_hir_and_at_call_site() {
    let result = analyze_source_la(
        "functio value() → numerus ⇥ numquam { redde 42 }\n\
         functio caller() → numerus { redde value() }\n",
    );
    assert!(result.is_ok(), "{:?}", result.diagnostics);
    let hir = result.hir.as_ref().expect("checked module");
    let function = hir
        .items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Function(f) => Some(f),
            _ => None,
        })
        .expect("function");
    assert_eq!(function.err_ty, None);
}

#[test]
fn empty_channel_still_rejects_throw_and_nonempty_needs_handler() {
    for source in [
        "functio f() → numerus ⇥ numquam { iace \"x\" }\n",
        "functio f() → numerus ⇥ textus { iace \"x\" }\nfunctio g() → numerus { redde f() }\n",
    ] {
        let result = analyze_source_la(source);
        assert!(result.diagnostics.iter().any(|d| d.is_error()), "{source}");
    }
    let result = analyze_source_la(
        "functio f() → numerus ⇥ textus { iace \"x\" }\nfunctio g() → numerus { redde f() }\n",
    );
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::FailableCallRequiresHandler)),
        "{:?}",
        result.diagnostics
    );
}

#[test]
fn alias_to_empty_channel_is_infallible() {
    let result = analyze_source_la(
        "typus Empty = numquam\nfunctio value() → numerus ⇥ Empty { redde 42 }\nfunctio caller() → numerus { redde value() }\n",
    );
    assert!(result.is_ok(), "{:?}", result.diagnostics);
    let hir = result.hir.as_ref().unwrap();
    let function = hir
        .items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Function(f) => Some(f),
            _ => None,
        })
        .unwrap();
    assert_eq!(function.err_ty, None);
}

#[test]
fn open_error_parameter_is_not_empty() {
    let result = analyze_source_la(
        "functio f<E>() → numerus ⇥ E { redde 1 }\nfunctio g() → numerus { redde f<textus>() }\n",
    );
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::FailableCallRequiresHandler)),
        "{:?}",
        result.diagnostics
    );
}

#[test]
fn omitted_and_empty_channel_reject_throw_with_same_diagnostic() {
    for channel in ["", " ⇥ numquam"] {
        let source = format!("functio f() → numerus{channel} {{ iace \"x\" }}\n");
        let result = analyze_source_la(&source);
        assert!(
            result
                .diagnostics
                .iter()
                .any(|d| d.diagnostic_id == Some(DiagnosticId::ThrowRequiresAlternateExit)),
            "{:?}",
            result.diagnostics
        );
    }
}

#[test]
fn generic_promise_with_empty_error_specializes_to_infallible() {
    let result = analyze_source_la(
        "typus Empty = numquam\n\
         functio identity<E>(promissum<numerus ⇥ E> p) → promissum<numerus ⇥ E> { redde p }\n\
         functio caller(promissum<numerus> p) → promissum<numerus> { redde identity<Empty>(p) }\n\
         functio failable(promissum<numerus ⇥ textus> p) → promissum<numerus ⇥ textus> { redde identity<textus>(p) }\n",
    );
    assert!(result.is_ok(), "{:?}", result.diagnostics);
}

#[test]
fn generic_tensor_element_cannot_specialize_to_never() {
    for call in ["mk<numquam>(xs)", "mk(xs)"] {
        let source = format!(
            "functio mk<T>(lista<T> xs) → tensor<T, [2]> ⇥ textus {{ redde xs ↦ tensor<T, [2]> }}\n\
             functio caller(lista<numquam> xs) ⇥ textus {{ sit _ x ← {call} }}\n"
        );
        let result = analyze_source_la(&source);
        assert!(
            result.diagnostics.iter().any(|d| {
                d.diagnostic_id == Some(DiagnosticId::TensorElementNever)
                    && d.span.start as usize == source.rfind(call).unwrap()
            }),
            "{call}: {:?}",
            result.diagnostics
        );
    }
}

#[test]
fn generic_body_tensor_element_cannot_specialize_to_never() {
    for shape in [
        "tensor<T, [2]>",
        "vector<T, magnitudo 4>",
        "matrix<T, [2, 2]>",
    ] {
        let source = format!(
            "functio f<T>(lista<T> xs) {{ sit {shape} t }}\n\
             functio caller(lista<numquam> xs) {{ f(xs) }}\n"
        );
        let result = analyze_source_la(&source);
        assert!(
            result
                .diagnostics
                .iter()
                .any(|d| d.diagnostic_id == Some(DiagnosticId::TensorElementNever)),
            "{shape}: {:?}",
            result.diagnostics
        );
        assert!(
            result
                .diagnostics
                .iter()
                .filter(|d| d.is_error())
                .all(|d| d.diagnostic_id == Some(DiagnosticId::TensorElementNever)),
            "{shape}: {:?}",
            result.diagnostics
        );
        let valid = source.replace("lista<numquam>", "lista<f32>");
        let result = analyze_source_la(&valid);
        assert!(result.is_ok(), "{shape}: {:?}", result.diagnostics);
    }
}

#[test]
fn inferred_promise_error_uses_never_only_without_an_inhabited_witness() {
    let result = analyze_source_la(
        "functio choose<E>(promissum<numerus ⇥ E> first, promissum<numerus ⇥ E> second) → numerus ⇥ E { redde 1 }
         functio infallible(promissum<numerus> p) → numerus { redde choose(p, p) }
         functio left(promissum<numerus> p, promissum<numerus ⇥ textus> q) → numerus ⇥ textus { redde choose(q, p) }
         functio right(promissum<numerus> p, promissum<numerus ⇥ textus> q) → numerus ⇥ textus { redde choose(p, q) }",
    );
    let actual: Vec<_> = result
        .types
        .resolved_generic_calls
        .iter()
        .flat_map(|call| {
            call.bindings
                .iter()
                .filter_map(|binding| match binding.witness {
                    crate::GenericWitness::Type(ty) => Some(ty),
                    _ => None,
                })
        })
        .collect();
    assert_eq!(
        actual,
        [
            result.types.primitive(crate::Primitive::Never),
            result.types.primitive(crate::Primitive::String),
            result.types.primitive(crate::Primitive::String),
        ],
        "{:?}",
        result.diagnostics
    );
    assert!(
        !result
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::FailableCallRequiresHandler)),
        "{:?}",
        result.diagnostics
    );
}

#[test]
fn bottom_call_result_does_not_make_callable_returns_covariant() {
    let result = analyze_source_la(
        "functio fail(numerus x) → numquam { mori \"stop\" }
         functio wrap(numerus x) → numerus { redde fail(x) }
         incipit { sit (numerus) → numerus callback ← fail }",
    );
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::ExpressionTypeMismatch)),
        "{:?}",
        result.diagnostics
    );
}
