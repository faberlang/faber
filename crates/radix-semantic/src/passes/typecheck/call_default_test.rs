#![cfg(feature = "private-tests")]
//! `call ⊥ default` tests (design note).
//!
//! The call-site default channel supplies a value when a failable call fails
//! through its `⇥` channel. The expression has the call's success type; the
//! default must type-check as that type; `⊥` on a call that cannot fail is an
//! error. Fixtures use latin spellings (bare source, no en lex pack).

use super::test_support::{self, entry_local_tys};
use crate::types::{Primitive, Type};

const FAILABLE: &str = "functio f(signatus x) → signatus ⇥ textus {\n    redde x\n}\n\n";

#[test]
fn call_default_has_the_success_type() {
    let result = test_support::analyze_ok_la(&format!(
        "{FAILABLE}incipit {{\n    sit _ n ← f(1) ⊥ 0\n    nota n\n}}\n"
    ));
    let tys = entry_local_tys(&result);
    let [local_ty] = tys[..] else {
        panic!("expected one incipit local, got {tys:?}");
    };
    assert!(matches!(
        result.types.get(local_ty),
        Type::Primitive(Primitive::Int)
    ));
}

#[test]
fn call_default_satisfies_the_handler_rule_outside_a_failable_function() {
    // The default is the handler: no `⇥`, `fac/cape` or `capta` needed.
    let _ = test_support::analyze_ok_la(&format!(
        "{FAILABLE}functio g() → signatus {{\n    redde f(1) ⊥ 0\n}}\n"
    ));
}

#[test]
fn call_default_on_method_call_checks() {
    let _ = test_support::analyze_ok_la(concat!(
        "genus Fons {\n",
        "    functio lege(signatus x) → signatus ⇥ textus {\n        redde x\n    }\n",
        "}\n\n",
        "functio g(Fons s) → signatus {\n    redde s.lege(1) ⊥ 0\n}\n",
    ));
}

#[test]
fn call_default_type_must_match_the_success_type() {
    test_support::assert_rejects_with_id_la(
        &format!("{FAILABLE}incipit {{\n    sit _ n ← f(1) ⊥ \"zero\"\n    nota n\n}}\n"),
        radix_diagnostics::DiagnosticId::CallDefaultTypeMismatch,
    );
}

#[test]
fn call_default_on_an_infallible_call_is_rejected() {
    test_support::assert_rejects_with_id_la(
        concat!(
            "functio g() → signatus {\n    redde 1\n}\n\n",
            "incipit {\n    sit _ n ← g() ⊥ 0\n    nota n\n}\n",
        ),
        radix_diagnostics::DiagnosticId::CallDefaultOnInfallibleCall,
    );
}

#[test]
fn call_default_on_a_hard_diverger_is_rejected_as_infallible() {
    // `→ numquam` has no error channel, spelled or omitted, so there is no
    // caught edge for a default to supply.
    for channel in ["", " ⇥ numquam"] {
        test_support::assert_rejects_with_id_la(
            &format!(
                "functio hard() → numquam{channel} {{ mori \"stop\" }}\n\
                 incipit {{ sit _ n ← hard() ⊥ 0 }}\n"
            ),
            radix_diagnostics::DiagnosticId::CallDefaultOnInfallibleCall,
        );
    }
}

#[test]
fn call_default_does_not_contain_a_failable_default() {
    // The default is evaluated outside the boundary: a failable call there
    // still needs its own handler.
    test_support::assert_rejects_with_id_la(
        &format!("{FAILABLE}functio g() → signatus {{\n    redde f(1) ⊥ f(2)\n}}\n"),
        radix_diagnostics::DiagnosticId::FailableCallRequiresHandler,
    );
}

// --- `vel` (coalesce) on a failable call: use `⊥` -----------------------------

#[test]
fn fallback_on_a_failable_call_is_rejected_toward_the_call_default() {
    test_support::assert_rejects_with_id_la(
        &format!("{FAILABLE}functio g() → signatus ⇥ textus {{\n    redde f(1) vel 0\n}}\n"),
        radix_diagnostics::DiagnosticId::CoalesceOnFailableCall,
    );
}

#[test]
fn fallback_on_a_failable_tensor_get_is_rejected_even_in_main() {
    test_support::assert_rejects_with_id_la(
        concat!(
            "functio idx() → signatus {\n    redde 2\n}\n\n",
            "incipit {\n    varia tensor<f32, [4]> t ← vacua\n    sit signatus i ← idx()\n",
            "    nota t.accipe([i]) vel 0.0\n}\n",
        ),
        radix_diagnostics::DiagnosticId::CoalesceOnFailableCall,
    );
}

#[test]
fn fallback_on_an_infallible_or_optional_call_is_unchanged() {
    // An infallible call returning an optional keeps `vel`.
    let _ = test_support::analyze_ok_la(concat!(
        "functio g(signatus x) → signatus ∪ nihil {\n    redde x\n}\n\n",
        "functio h() → signatus {\n    redde g(1) vel 0\n}\n",
    ));
    // A list element read (`T ∪ nihil`, not failable) keeps `vel`.
    let _ = test_support::analyze_ok_la(concat!(
        "functio h(lista<signatus> xs) → signatus {\n    redde xs.accipe(1) vel 0\n}\n",
    ));
}

// --- zero-argument directional view methods ---------------------------------

#[test]
fn directional_view_method_rejects_a_written_argument() {
    // `fini` takes no arguments: the argument is still typechecked, then the
    // shared arity rejection yields the error type.
    test_support::assert_rejects_with_id_la(
        concat!(
            "@ ad '@demo/x:y'\n",
            "functio f(textus n) → signatus { redde 1 }\n\n",
            "incipit {\n",
            "    sit _ s ← ad '@demo/x:y' (\"a\")\n",
            "    sit _ t ← s.tuus<signatus>()\n",
            "    nota t.fini(1)\n",
            "}\n",
        ),
        radix_diagnostics::DiagnosticId::MethodAcceptsNoArguments,
    );
}

#[test]
fn complex_tensor_read_cases_respect_proven_bounds() {
    for corpus in [
        include_str!("../../../../../corpus/behavior/complex/tensor-f64-cell-reads/main.fab"),
        include_str!(
            "../../../../../corpus/behavior/complex/tensor-narrow-optional-read-clif/main.fab"
        ),
    ] {
        let source = corpus
            .split_once("+++ faber\n")
            .unwrap()
            .1
            .split("\n+++ ")
            .next()
            .unwrap();
        let pack = crate::locale::LocalePack::from_toml_path(
            crate::locale::workspace_locale_pack_path("en"),
        )
        .unwrap();
        let mut config = crate::PassConfig::for_target(radix_target::Target::MirClif);
        config.locale_pack = Some(pack);
        let result = crate::test_support::analyze_source_with_config(source, config);
        assert!(
            result.success(),
            "analysis failed: {:?}",
            result.diagnostics
        );
        let original = if source.contains("get([index()])") {
            source.replace("get([index()])", "get([0])")
        } else {
            source.replace("get([1])", "get([1]) ⊥ (0.0 + 0.0 ⅈ)")
        };
        let pack = crate::locale::LocalePack::from_toml_path(
            crate::locale::workspace_locale_pack_path("en"),
        )
        .unwrap();
        let mut config = crate::PassConfig::for_target(radix_target::Target::MirClif);
        config.locale_pack = Some(pack);
        let original = crate::test_support::analyze_source_with_config(&original, config);
        assert!(
            original.diagnostics.iter().any(|d| d.diagnostic_id
                == Some(radix_diagnostics::DiagnosticId::CallDefaultOnInfallibleCall)),
            "expected infallible-call refusal: {:?}",
            original.diagnostics
        );
    }
}

#[test]
fn bottom_success_call_default_takes_its_type_from_the_recovery() {
    let _ = test_support::analyze_ok_la(
        "functio fail() → numquam ⇥ textus { iace \"stop\" }
         functio f() → signatus { redde fail() ⊥ 7 }
         incipit { sit _ recovered ← fail() ⊥ \"default\"
             nota recovered }",
    );
}
