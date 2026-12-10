//! Regression-prevention tests: closures, namespace inference, structured control
//! flow, proba lowering, destructuring, struct/optional/nullable, and other
//! feature-area regression guards.

use super::compile;
use crate::codegen::Target;
use crate::diagnostics::DiagnosticId;
use crate::driver::{AnalyzeRequest, Config, ModuleCompileRequest, Session, analyze_source};
use crate::locale::LocalePack;
use crate::test_support::test_session_la;
use std::path::PathBuf;

/// Session over the workspace `en` pack: the locale the implied-range concept
/// case declares in its frontmatter.
fn test_session_en(target: Target) -> Session {
    let pack = LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
        .expect("installed pack should load");
    Session::new(
        Config::default()
            .with_target(target)
            .with_latin_locale()
            .with_locale_pack(pack),
    )
}

#[cfg(feature = "mir-clif")]
#[test]
fn failable_closure_with_error_channel_emits_on_clif_jit() {
    let source = r#"+++ toml
locale = "en"

+++ faber
main {
    let (int) → int ⇥ string guard ← int x → int ⇥ string ∴ do {
        if x ≻ 3 {
            throw "too big"
        }
        return x + 1
    }
    do {
        print guard(5)
    }
    catch err {
        print "caught: §"(err)
    }
    do {
        print guard(2)
    }
    catch err {
        print "caught: §"(err)
    }
}
"#;
    let runtime_symbols = radix_mir_clif::abi::RUNTIME_SYMBOLS
        .iter()
        .map(|symbol| (symbol.name, unused_runtime_symbol as *const u8))
        .collect();
    let session = Session::new(
        Config::default()
            .with_target(Target::MirClif)
            .with_latin_locale()
            .with_dev_locale_root()
            .with_clif_engine(crate::ClifEngine::Jit(crate::ClifRuntimeTable::new(runtime_symbols))),
    );
    let result = compile(&session, "failable_closure.fab", source, ModuleCompileRequest::default());
    assert!(result.success(), "clif-jit emission failed: {:?}", result.diagnostics);
    assert!(matches!(result.output, Some(crate::Output::ClifJit(_))));
}

/// Satisfies JIT import-name resolution only; the generated program is never called.
#[cfg(feature = "mir-clif")]
extern "C" fn unused_runtime_symbol() {}

/// The corpus cases rewritten off retired ASCII comparisons must emit on
/// clif-jit: absolute-tolerance comparisons after `.abs()` calls, both
/// euler-identifier runtimes, and the math-atom exemplum.
#[cfg(feature = "mir-clif")]
#[test]
fn retired_comparison_corpus_cases_emit_on_clif_jit() {
    let runtime_symbols = radix_mir_clif::abi::RUNTIME_SYMBOLS
        .iter()
        .map(|symbol| (symbol.name, unused_runtime_symbol as *const u8))
        .collect();
    let session = Session::new(
        Config::default()
            .with_target(Target::MirClif)
            .with_latin_locale()
            .with_dev_locale_root()
            .with_clif_engine(crate::ClifEngine::Jit(crate::ClifRuntimeTable::new(runtime_symbols))),
    );
    for case in [
        "corpus/behavior/comparison-absolute-tolerance/main.fab",
        "corpus/behavior/euler-identifier/en-runtime/main.fab",
        "corpus/behavior/euler-identifier/la-runtime/main.fab",
        "corpus/reference/operator-group/math-atom/math-atom.fab",
    ] {
        let path = std::env::current_dir()
            .expect("current package directory")
            .join("../../")
            .join(case);
        let source = std::fs::read_to_string(&path).unwrap_or_else(|err| panic!("read {case}: {err}"));
        let result = compile(&session, case, &source, ModuleCompileRequest::default());
        assert!(result.success(), "{case} refuses on clif-jit: {:?}", result.diagnostics);
        assert!(
            matches!(result.output, Some(crate::Output::ClifJit(_))),
            "{case} emitted no clif-jit output"
        );
    }
}

/// The bits-generic kernel reference case reads `b64` tensor elements as `u64`, sums them
/// through widened (`> 64`-bit) intermediates, and compares the result. The exact `u64`
/// bit-pattern flow plan must admit the widened arithmetic (the limb handle keeps the whole
/// value), so the case lowers and emits on the clif JIT with its kernels dispatched to a
/// device, exactly as the CPU corpus run dispatches them.
#[cfg(feature = "mir-clif")]
#[test]
fn bits_generic_kernel_reference_case_emits_on_clif_jit_with_device_dispatch() {
    let case = "corpus/reference/kernel/bits-generic-kernel/bits-generic-kernel.fab";
    let path = std::env::current_dir()
        .expect("current package directory")
        .join("../../")
        .join(case);
    let source = std::fs::read_to_string(&path).unwrap_or_else(|err| panic!("read {case}: {err}"));
    let session = Session::new(
        Config::default()
            .with_target(Target::MirClif)
            .with_latin_locale()
            .with_dev_locale_root(),
    );
    let analysis = analyze_source(&session, case, &source, AnalyzeRequest::default())
        .unwrap_or_else(|errors| panic!("{case} analysis: {errors:?}"));
    let lowered =
        crate::mir::lower_analyzed_unit(analysis.application_view(), crate::mir::MirLoweringOptions::default())
            .unwrap_or_else(|errors| panic!("{case} MIR lowering: {errors:?}"));
    // Dispatch every public compute-kernel row to the device, as the CPU device bridge does.
    let mut route = radix_mir_clif::capability::DeviceRoute::default();
    for (id, metadata) in &lowered.device_function_metadata {
        if metadata.role == radix_mir::device::MirDeviceRole::Kernel
            && metadata.visibility == radix_mir::MirFunctionVisibility::Public
        {
            route.dispatch_targets.insert(*id);
        }
    }
    assert!(!route.dispatch_targets.is_empty(), "{case} declares no dispatchable kernel");
    // The device bridge (not the harness table) owns the device-call imports; a stub address
    // satisfies import resolution because the image is never executed here.
    let mut runtime_symbols: Vec<(&'static str, *const u8)> = radix_mir_clif::abi::RUNTIME_SYMBOLS
        .iter()
        .map(|symbol| (symbol.name, unused_runtime_symbol as *const u8))
        .collect();
    runtime_symbols.push((
        radix_mir_clif::abi::device::DEVICE_CALL.name,
        unused_runtime_symbol as *const u8,
    ));
    radix_mir_clif::emit_jit_with_device(
        &lowered.validated,
        &lowered.interner,
        &crate::ClifRuntimeTable::new(runtime_symbols).symbols(),
        &route,
    )
    .unwrap_or_else(|error| panic!("{case} clif-jit emission: {error:?}"));
}

/// The reference handler's generator route emits on CLIF; execution is checked separately.
#[cfg(feature = "mir-clif")]
#[test]
fn sermo_close_reference_case_emits_on_clif_jit() {
    let case = "corpus/reference/method/sermo/sermo-close.fab";
    let path = std::env::current_dir()
        .expect("current package directory")
        .join("../../")
        .join(case);
    let source = std::fs::read_to_string(&path).unwrap_or_else(|err| panic!("read {case}: {err}"));
    let runtime_symbols = radix_mir_clif::abi::RUNTIME_SYMBOLS
        .iter()
        .map(|symbol| (symbol.name, unused_runtime_symbol as *const u8))
        .collect();
    let session = Session::new(
        Config::default()
            .with_target(Target::MirClif)
            .with_latin_locale()
            .with_dev_locale_root()
            .with_clif_engine(crate::ClifEngine::Jit(crate::ClifRuntimeTable::new(runtime_symbols))),
    );
    let result = compile(&session, case, &source, ModuleCompileRequest::default());
    eprintln!("{case} diagnostics: {:#?}", result.diagnostics);
    assert!(result.success(), "{case} failed: {:?}", result.diagnostics);
}

// ── faber roundtrip / annotation ──

#[test]
#[cfg(feature = "hir-faber")]
fn faber_emit_preserves_unstable_interface_method_annotation() {
    let source = r#"
implendum Drawable {
  @ nondum
  functio draw() → vacuum
}

genus Circle implet Drawable {
  functio draw() {
    nota "ok"
  }
}
"#;
    let result = super::faber_emit("nondum.fab", source);

    assert!(
        result.success(),
        "expected nondum interface method to compile with nondum annotation preserved: {:?}",
        result.diagnostics
    );
    let Some(output) = result.output else {
        panic!("expected faber output");
    };
    assert!(output.code.contains("@ nondum"), "output must preserve @ nondum annotation");
}

#[test]
#[cfg(feature = "hir-faber")]
fn annotation_strings_with_quotes_and_newlines_roundtrip_through_faber_codegen() {
    let source = r#"@ verte "a \"hello\" world"
incipit {}"#;
    let result = super::faber_emit("test.fab", source);

    assert!(result.success(), "expected compile success: {:?}", result.diagnostics);
}

#[test]
#[cfg(feature = "hir-faber")]
fn template_rename_annotation_roundtrips_through_faber_codegen() {
    let source = r#"@ verte "auto"
incipit {
  sit _ x ← 42
  sit _ y ← x ∷ textus
}"#;
    let result = super::faber_emit("test.fab", source);

    assert!(result.success(), "expected compile success: {:?}", result.diagnostics);
}

// ── faber roundtrip (tuple types/literals, tensor long form) ──

#[test]
#[cfg(feature = "hir-faber")]
fn tuple_return_and_literal_roundtrip_losslessly_through_faber_codegen() {
    // Before fix: the canonical emitter collapsed `iuncta<...>` return types
    // to `ignotum` and rendered tuple literals as `(a, b)` parens, which the
    // parser rejects (PARSE001). The typed construction form must survive.
    let source = r#"functio pair() → iuncta<numerus, textus> {
  redde iuncta<numerus, textus> [1, "salve"]
}"#;
    let output = super::faber_roundtrip(source);
    assert!(
        output.contains("→ iuncta<numerus, textus>"),
        "tuple return type must be preserved, got:\n{output}"
    );
    assert!(
        output.contains("redde iuncta<numerus, textus> [1, \"salve\"]"),
        "typed tuple literal must be preserved, got:\n{output}"
    );
    assert!(
        !output.contains("ignotum"),
        "tuple types must not collapse to ignotum, got:\n{output}"
    );
    assert!(
        !output.contains("(1, \"salve\")"),
        "paren tuple literal is not parseable source, got:\n{output}"
    );
}

#[test]
#[cfg(feature = "hir-faber")]
fn tensor_type_roundtrips_in_long_form_through_faber_codegen() {
    // The width sugar `tf32[2, 2]` is valid input but is not emitted
    // canonically: the long form `tensor<f32, [2, 2]>` is the documented
    // default surface and keeps canonical output re-parseable everywhere.
    let source = r"functio forward(tensor<f32, [2,2]> input) → tensor<f32, [2,2]> {
  redde input
}";
    let output = super::faber_roundtrip(source);
    assert!(
        output.contains("→ tensor<f32, [2, 2]>"),
        "tensor must round-trip in long form, got:\n{output}"
    );
    assert!(
        !output.contains("tf32"),
        "canonical emit must not use the width sugar, got:\n{output}"
    );
}

// ── faber roundtrip (fac, discerne, ad) ──

#[test]
#[cfg(feature = "hir-faber")]
fn guarded_itera_roundtrips_through_faber_codegen() {
    let source = r"incipit {
  varia _ counter ← 0
  varia bivalens first ← verum
  itera ∞ dum first aut counter ≺ 3 {
    first ← falsum
    counter ← counter + 1
    nota counter
  }
}";
    let output = super::faber_roundtrip(source);
    assert!(output.contains("itera ∞ dum first aut counter ≺ 3"));
    assert!(output.contains("counter ← counter + 1"));
}

#[test]
#[cfg(feature = "hir-faber")]
fn match_alias_and_multi_subject_roundtrip_through_faber_codegen() {
    let source = r#"discretio Res {
  Click { numerus x numerus y },
  Quit
}

functio compare(Res left, Res right) → vacuum {
  discerne left cum right {
    casu Click ut l cum Quit ut r {
      nota l
      nota r
    }
    ceterum {
      nota "other"
    }
  }
}"#;
    let output = super::faber_roundtrip(source);
    assert!(output.contains("discerne left cum right"));
    assert!(output.contains("casu Click ut l cum Quit ut r"));
}

#[test]
fn statement_level_call_does_not_roundtrip_through_faber_codegen() {
    let source = r#"incipit {
  ad "fasciculus:lege" ("hello.txt") → textus content ⇥ textus {
    nota content
  } cape err {
    nota err
  }
}"#;
    let result = compile(
        &test_session_la(Target::HirRust),
        "test.fab",
        source,
        ModuleCompileRequest::default(),
    );
    assert!(!result.success());
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| d.is_error() && d.diagnostic_id == Some(DiagnosticId::AdExpressionOnly))
    );
}

#[test]
fn rejects_old_rename_aliases_as_postfix_operators() {
    let session = test_session_la(Target::HirRust);
    for alias in &["qua", "innatum", "novum"] {
        let source = format!("incipit {{ nota 42 {alias} textus }}");
        let result = compile(&session, "test.fab", &source, ModuleCompileRequest::default());

        assert!(!result.success(), "source using old postfix alias '{alias}' must fail");
        assert!(
            result
                .diagnostics
                .iter()
                .any(crate::diagnostics::Diagnostic::is_error),
            "expected at least one error diagnostic for old alias '{alias}'"
        );
        assert!(
            result
                .diagnostics
                .iter()
                .any(|d| d.is_error() && d.span.is_some_and(|s| s.start > 10 && s.start < 30)),
            "error should be reported near the alias token for '{alias}'"
        );
    }
}

// ── closure syntax (compact + legacy) ──

#[test]
#[cfg(feature = "hir-faber")]
fn faber_output_prefers_compact_closure_syntax() {
    let source = r"incipit {
  sit _ double ← clausura numerus x: x * 2
}";
    let result = super::faber_emit("test.fab", source);

    let Some(output) = result.output else {
        panic!("expected Faber output");
    };
    assert!(output.code.contains("numerus x ∴ x * 2"));
    assert!(!output.code.contains("clausura numerus x"));
}

#[cfg(feature = "hir-rust")]
#[test]
fn compact_do_closure_body_typechecks_with_return() {
    let session = test_session_la(Target::HirRust);
    let source = r"incipit {
  sit _ predicate ← numerus n → bivalens ∴ fac {
    redde n ≻ 1
  }
  nota predicate(2)
}";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(result.success(), "{:?}", result.diagnostics);
}

#[test]
fn compact_do_closure_rejects_return_without_explicit_return_type() {
    let session = test_session_la(Target::HirRust);
    let source = r"incipit {
  sit _ predicate ← numerus n ∴ fac {
    redde n ≻ 1
  }
}";
    let result = compile(&session, "closure-implicit-return.fab", source, ModuleCompileRequest::default());

    assert!(result.output.is_none());
    assert!(!result.success());
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| d.is_error() && d.diagnostic_id == Some(DiagnosticId::ReturnRequiresReturnType))
    );
}

#[test]
fn contextual_compact_do_closure_rejects_return_without_local_return_type() {
    let session = test_session_la(Target::HirRust);
    let source = r"incipit {
  sit (numerus) → bivalens predicate ← numerus n ∴ fac {
    redde n ≻ 1
  }
}";
    let result = compile(
        &session,
        "closure-contextual-implicit-return.fab",
        source,
        ModuleCompileRequest::default(),
    );

    assert!(result.output.is_none());
    assert!(!result.success());
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| d.is_error() && d.diagnostic_id == Some(DiagnosticId::ReturnRequiresReturnType))
    );
}

#[cfg(feature = "hir-ts")]
#[test]
fn compact_do_closure_accepts_throw_with_explicit_error_channel() {
    let session = test_session_la(Target::HirTypeScript);
    let source = r#"incipit {
  sit _ failer ← numerus n ⇥ textus ∴ fac {
    iace "bad"
  }
}"#;
    let result = compile(
        &session,
        "closure-explicit-error-channel.fab",
        source,
        ModuleCompileRequest::default(),
    );

    assert!(result.success(), "{:?}", result.diagnostics);
}

#[test]
fn compact_do_closure_rejects_throw_without_local_error_channel() {
    let session = test_session_la(Target::HirTypeScript);
    let source = r#"functio outer() ⇥ textus {
  sit _ failer ← numerus n ∴ fac {
    iace "bad"
  }
}"#;
    let result = compile(
        &session,
        "closure-missing-error-channel.fab",
        source,
        ModuleCompileRequest::default(),
    );

    assert!(result.output.is_none());
    assert!(!result.success());
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| d.is_error() && d.diagnostic_id == Some(DiagnosticId::ThrowRequiresAlternateExit))
    );
}

#[test]
fn compact_do_closure_accepts_local_catch_without_error_channel() {
    let session = Session::new(Config::default().with_latin_locale().with_dev_locale_root());
    let source = r#"incipit {
  sit _ handled ← numerus n ∴ fac {
    iace "bad"
  } cape err {
    nota err
  }
}"#;
    let result =
        crate::driver::analyze_source(&session, "closure-local-cape-error.fab", source, AnalyzeRequest::default());

    assert!(result.is_ok(), "{:?}", result.err());
}

#[test]
fn compact_do_closure_catch_body_typechecks_with_return() {
    let session = Session::new(Config::default().with_latin_locale().with_dev_locale_root());
    let source = r#"functio parseFlag(textus value) → bivalens ⇥ textus {
  si value ≡ "bad" ergo iace "bad"
  redde verum
}

incipit {
  sit _ predicate ← textus value → bivalens ∴ fac {
    redde parseFlag(value)
  } cape err {
    redde falsum
  }
  nota predicate("bad")
}"#;
    let result = crate::driver::analyze_source(&session, "test.fab", source, AnalyzeRequest::default());

    assert!(result.is_ok(), "{:?}", result.err());
}

#[test]
fn legacy_block_closure_rejects_return_without_explicit_return_type() {
    let session = test_session_la(Target::HirRust);
    let source = r"incipit {
  sit _ predicate ← clausura numerus n {
    redde n ≻ 1
  }
}";
    let result = compile(
        &session,
        "legacy-closure-implicit-return.fab",
        source,
        ModuleCompileRequest::default(),
    );

    assert!(result.output.is_none());
    assert!(!result.success());
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| d.is_error() && d.diagnostic_id == Some(DiagnosticId::ReturnRequiresReturnType))
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn legacy_block_closure_body_typechecks_with_return() {
    let session = test_session_la(Target::HirRust);
    let source = r"incipit {
  sit _ predicate ← clausura numerus n → bivalens {
    redde n ≻ 1
  }
  nota predicate(2)
}";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(result.success(), "{:?}", result.diagnostics);
}

// ── namespace / inference regressions ──

#[test]
fn namespace_function_call_in_condition_no_longer_leaves_infer_type() {
    let session = test_session_la(Target::HirRust);
    let source = r#"importa ex "../../norma/consolum" consolum

incipit {
  si consolum.audit() {
    nota "Interactive mode"
  }
}"#;
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(
        result
            .diagnostics
            .iter()
            .all(|d| d.diagnostic_id != Some(DiagnosticId::CannotInferExpressionType))
    );
    assert!(
        result
            .diagnostics
            .iter()
            .all(|d| d.diagnostic_id != Some(DiagnosticId::ConditionMustBeBool))
    );
}

#[test]
fn namespace_function_call_statements_no_longer_leave_infer_type() {
    let session = test_session_la(Target::HirRust);
    let source = r#"importa ex "../../norma/consolum" consolum

incipit {
  consolum.fundeLineam("x")
  consolum.errorLineam("y")
}"#;
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(
        result
            .diagnostics
            .iter()
            .all(|d| d.diagnostic_id != Some(DiagnosticId::CannotInferExpressionType))
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn reference_iteration_array_index_no_longer_leaves_infer_types() {
    let session = test_session_la(Target::HirRust);
    let source = r"incipit {
  sit _ xs ← [10, 20, 30]
  itera de xs sit idx {
    nota xs[idx]
  }
}";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(result.success());
    assert!(
        result
            .diagnostics
            .iter()
            .all(|d| d.diagnostic_id != Some(DiagnosticId::CannotInferExpressionType))
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn for_range_range_no_longer_leaves_infer_types() {
    let session = test_session_la(Target::HirRust);
    let source = r"incipit {
  itera ab 0‥5 sit i {
    nota i
  }
}";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(result.success());
    assert!(
        result
            .diagnostics
            .iter()
            .all(|d| d.diagnostic_id != Some(DiagnosticId::CannotInferExpressionType))
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn for_range_inclusive_range_glyph_compiles() {
    let session = test_session_la(Target::HirRust);
    let source = r"incipit {
  itera ab 0…5 sit i {
    nota i
  }
}";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(result.success());
    assert!(
        result
            .diagnostics
            .iter()
            .all(|d| d.diagnostic_id != Some(DiagnosticId::CannotInferExpressionType))
    );
}

#[test]
fn deferred_local_assignment_can_drive_inference() {
    let session = test_session_la(Target::HirRust);
    let source = r"incipit {
  varia value
  value = 42
  nota value
}";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(
        result
            .diagnostics
            .iter()
            .all(|d| d.diagnostic_id != Some(DiagnosticId::CannotInferVariableType))
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn compile_supports_extended_binary_operators() {
    let session = test_session_la(Target::HirRust);
    let source = r"incipit {
  sit _ a ← 1
  sit _ b ← 2
  sit numerus ∪ nihil maybe ← nulla

  nota a ≡ b
  nota a ≢ b
  nota maybe ⊨ nihil
  nota a ∈ 0‥3
  nota a ∈ [1, 2, 3]
  nota maybe vel 0
}";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(result.success(), "{:?}", result.diagnostics);
}

#[cfg(feature = "hir-rust")]
#[test]
fn compile_supports_extended_unary_operators() {
    let session = test_session_la(Target::HirRust);
    let source = r"incipit {
  sit _ flag ← verum
  sit textus ∪ nihil maybe ← nulla
  sit _ n ← -3

  nota ¬ flag
  nota maybe ⊨ nihil
  nota maybe ⊭ nihil
  nota n ≺ 0
  nota n ≻ 0
  nota flag ≡ verum
  nota flag ≢ verum
}";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(result.success(), "{:?}", result.diagnostics);
}

// ── proba lowering ──

#[cfg(feature = "hir-rust")]
#[test]
fn compile_lowers_top_level_test_to_rust_test_function() {
    let session = test_session_la(Target::HirRust);
    let source = r#"proba "one plus one equals two" {
  adfirma 1 + 1 ≡ 2
}

incipit {}"#;
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(
        result
            .diagnostics
            .iter()
            .all(|d| d.diagnostic_id != Some(DiagnosticId::UnhandledStatementKind))
    );
    let output = super::rust_output(result);
    assert!(output.code.contains("#[test]"));
    assert!(output.code.contains("fn proba_"));
}

#[cfg(feature = "hir-rust")]
#[test]
fn compile_lowers_test_omit_and_todo_as_ignored_tests() {
    let session = test_session_la(Target::HirRust);
    let source = r#"proba "case one" omitte "blocked" {
  adfirma falsum
}

proba "case two" futurum "todo" {
  adfirma verum
}

incipit {}"#;
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(
        result
            .diagnostics
            .iter()
            .all(|d| d.diagnostic_id != Some(DiagnosticId::UnhandledStatementKind))
    );
    let output = super::rust_output(result);
    assert!(
        output
            .code
            .contains("#[ignore = \"faber: omitte - blocked\"]")
    );
    assert!(
        output
            .code
            .contains("#[ignore = \"faber: futurum - todo\"]")
    );
}

#[test]
fn compile_lowers_describe_nested_cases_without_lowering_errors() {
    let session = test_session_la(Target::HirRust);
    let source = r#"probandum "suite" {
  praepara omnia {
    sit _ x ← 1
    nota x
  }

  proba "case one" {
    adfirma 1 ≡ 1
  }

  probandum "nested" {
    proba "case two" {
      adfirma verum
    }
  }
}"#;
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(
        result
            .diagnostics
            .iter()
            .all(|d| d.diagnostic_id != Some(DiagnosticId::UnhandledStatementKind))
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn compile_describe_hooks_scope_local_to_suite_and_all_to_nested() {
    let session = test_session_la(Target::HirRust);
    let source = r#"probandum "outer" {
  praepara omnia {
    nota "HOOK_ALL"
  }

  praepara {
    nota "HOOK_LOCAL"
  }

  proba "own case" {
    nota "BODY_OWN"
  }

  probandum "inner" {
    proba "nested case" {
      nota "BODY_NESTED"
    }
  }
}"#;
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());
    assert!(
        result.success(),
        "expected suite hooks to compile, got {:?}",
        result.diagnostics
    );
    let code = super::rust_output(result).code;

    let own_start = code.find("BODY_OWN").expect("own case body emitted");
    let own_case = &code[code[..own_start].rfind("fn ").expect("own case fn")..];
    let own_end = own_case.find("BODY_NESTED").unwrap_or(own_case.len());
    let own_case = &own_case[..own_end];
    let all = own_case.find("HOOK_ALL").expect("omnia hook in own case");
    let local = own_case.find("HOOK_LOCAL").expect("local hook in own case");
    let body = own_case.find("BODY_OWN").expect("body in own case");
    assert!(all < local && local < body, "hooks precede body: {own_case}");

    let nested_start = code.find("BODY_NESTED").expect("nested body emitted");
    let nested_case = &code[code[..nested_start].rfind("fn ").expect("nested case fn")..];
    assert!(
        nested_case.contains("HOOK_ALL"),
        "omnia hook reaches nested case: {nested_case}"
    );
    assert!(
        !nested_case.contains("HOOK_LOCAL"),
        "local hook must not reach nested case: {nested_case}"
    );
}

// ── struct / constructors / destructuring ──

#[test]
fn from_destructured_object_fields_can_be_used_in_arithmetic() {
    let session = test_session_la(Target::HirRust);
    let source = r"incipit {
  sit _ point ← Point { x = 4, y = 6 }
  ex point sit x, y
  sit numerus sum ← x + y
  nota sum
}

genus Point {
  varia numerus x = 0
  varia numerus y = 0
}";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(result.diagnostics.iter().all(|d| {
        !matches!(
            d.diagnostic_id,
            Some(DiagnosticId::ExpressionTypeMismatch | DiagnosticId::ExpressionTypeMismatchArity)
        )
    }));
}

#[cfg(feature = "hir-rust")]
#[test]
fn typed_constructor_uses_type_namespace_after_value_shadowing() {
    let session = test_session_la(Target::HirRust);
    let source = r#"genus persona {
  varia textus nomen
}

functio main() → vacuum {
  sit persona persona ← persona { nomen = "Bob" }
  sit persona alia ← persona { nomen = "Alice" }
  nota persona.nomen, alia.nomen
}"#;
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(
        result.success(),
        "expected typed constructors to resolve through the type namespace, got {:?}",
        result.diagnostics
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn object_destructured_aliases_can_be_used_in_arithmetic() {
    let session = test_session_la(Target::HirRust);
    let source = r"functio totalis(Point point) → numerus {
  sit { x ut left, y } ← point
  redde left + y
}

genus Point {
  varia numerus x = 0
  varia numerus y = 0
}";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(
        result.success(),
        "expected object destructuring aliases to compile, got {:?}",
        result.diagnostics
    );
}

#[test]
fn array_destructured_vars_can_be_used_in_arithmetic() {
    let session = test_session_la(Target::HirRust);
    let source = r"incipit {
  sit _ coords ← [100, 200]
  varia [x, y] ← coords
  x ← x + 50
  y ← y + 50
  nota x, y
}";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(result.diagnostics.iter().all(|d| {
        !matches!(
            d.diagnostic_id,
            Some(DiagnosticId::SemanticNumericOperandsRequired | DiagnosticId::SemanticNumericOperandsRequired011)
        )
    }));
}

#[test]
fn method_return_values_can_participate_in_numeric_comparisons() {
    let session = test_session_la(Target::HirRust);
    let source = r#"functio accessArray(lista<numerus> items, numerus index) → numerus {
  si index ≺ 0 aut index ≽ items.longitudo() {
    mori "Index out of bounds"
  }
  redde items[index]
}

incipit {
  sit _ nums ← [1, 2, 3]
  nota accessArray(nums, 1)
}"#;
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(result.diagnostics.iter().all(|d| {
        !matches!(
            d.diagnostic_id,
            Some(DiagnosticId::SemanticNumericOperandsRequired | DiagnosticId::SemanticNumericOperandsRequired011)
        )
    }));
}

#[cfg(feature = "hir-rust")]
#[test]
fn repeated_owned_calls_no_longer_report_use_after_move() {
    let session = test_session_la(Target::HirRust);
    let source = r"functio sumArray(lista<numerus> nums) → numerus {
  varia numerus total ← 0
  itera ex nums sit n {
    total ← total + n
  }
  redde total
}

functio maxValue(lista<numerus> nums) → numerus {
  varia numerus max ← nums[0]
  itera ex nums sit n {
    si n ≻ max {
      max ← n
    }
  }
  redde max
}

incipit {
  # 7562d0cf: annotate so the bounded literal widens explicitly.
  sit lista<numerus> numbers ← [1, 2, 3, 4, 5]
  nota sumArray(numbers)
  nota maxValue(numbers)
}";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(result.success(), "{:?}", result.diagnostics);
    assert!(
        result
            .diagnostics
            .iter()
            .all(|d| d.diagnostic_id != Some(DiagnosticId::SemanticUseAfterMove050))
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn assignment_and_tempta_flow_no_longer_report_use_after_move() {
    let session = test_session_la(Target::HirRust);
    let source = r#"functio process(textus name) → vacuum {
  varia _ resource ← "pending"
  fac {
    resource ← name
    si name ≡ "" {
      iace "Empty name"
    }
    nota resource
  } cape err {
    nota err
  }
}

incipit {
  process("")
}"#;
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(result.success(), "{:?}", result.diagnostics);
    assert!(
        result
            .diagnostics
            .iter()
            .all(|d| d.diagnostic_id != Some(DiagnosticId::SemanticUseAfterMove050))
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn empty_array_and_spread_literals_no_longer_report_annotation_or_type_errors() {
    let session = test_session_la(Target::HirRust);
    let source = r"incipit {
  sit lista<numerus> empty_list ← []
  sit _ first ← [1, 2, 3]
  sit _ extended ← [0, sparge first, 99]
  nota empty_list, extended
}";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(result.success(), "{:?}", result.diagnostics);
    assert!(result.diagnostics.iter().all(|d| {
        !matches!(
            d.diagnostic_id,
            Some(DiagnosticId::CommonTypeMismatch | DiagnosticId::CommonTypeMismatchOperand)
        )
    }));

    let context_free_session = test_session_la(Target::HirRust);
    let context_free_source = r"incipit {
  sit _ empty_list ← []
}";
    let context_free = compile(
        &context_free_session,
        "context-free-empty.fab",
        context_free_source,
        ModuleCompileRequest::default(),
    );

    assert!(!context_free.success(), "{:?}", context_free.diagnostics);
    assert!(context_free.diagnostics.iter().any(|diagnostic| {
        diagnostic.is_error() && diagnostic.diagnostic_id == Some(DiagnosticId::CannotInferEmptyListElementType)
    }));
}

// ── typed vacua / context-free vacua ──

#[cfg(feature = "hir-rust")]
#[test]
fn typed_empty_inhabits_declared_empty_collections() {
    let session = test_session_la(Target::HirRust);
    let source = r"functio empty_numbers() → lista<numerus> {
  sit lista<numerus> xs ← vacua
  redde xs
}

functio empty_counts() → tabula<textus, numerus> {
  sit tabula<textus, numerus> counts ← vacua
  redde counts
}";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(
        result.success(),
        "expected typed vacua collections to compile, got {:?}",
        result.diagnostics
    );
}

#[test]
fn context_free_empty_requires_declared_type() {
    let session = test_session_la(Target::HirRust);
    let source = r"functio empty() → vacuum {
  sit _ xs ← vacua
}";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(result.diagnostics.iter().any(|diagnostic| {
        diagnostic.is_error() && diagnostic.diagnostic_id == Some(DiagnosticId::VacuaRequiresDeclaredType)
    }));
}

#[cfg(feature = "hir-rust")]
#[test]
fn cursor_iteration_accumulator_from_empty_array_no_longer_reports_inference_error() {
    let session = test_session_la(Target::HirRust);
    let source = r"functio rangeSync(numerus n) fiunt → numerus {
  itera ab 0‥n sit i {
    cede i
  }
}

incipit {
  varia lista<numerus> syncResults ← vacua
  itera ex rangeSync(5) sit num {
    syncResults.appende(num * 2)
  }
  nota syncResults
}";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(
        result
            .diagnostics
            .iter()
            .all(|d| d.diagnostic_id != Some(DiagnosticId::CannotInferExpressionType))
    );
    assert!(result.success(), "{:?}", result.diagnostics);
}

// ── optional chain / nullable ──

#[cfg(feature = "hir-rust")]
#[test]
fn optional_chain_no_longer_reports_lowering_stub() {
    let session = test_session_la(Target::HirRust);
    let source = r#"genus User {
  varia textus name = "Anon"
  varia lista<numerus> nums = [1, 2, 3]
}

functio id(textus x) → textus ∪ nihil {
  redde x
}

incipit {
  sit User ∪ nihil maybeUser ← nulla
  sit _ a ← maybeUser?name
  sit _ b ← maybeUser?nums?[0]
  sit (textus) → textus ∪ nihil maybeFn ← id
  sit _ c ← maybeFn?("x")
  nota a, b, c
}"#;
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(result.success(), "{:?}", result.diagnostics);
}

#[cfg(feature = "hir-rust")]
#[test]
fn rust_output_emits_option_map_and_and_then_for_optional_chain() {
    let session = test_session_la(Target::HirRust);
    let source = r#"genus User {
  varia textus name = "Anon"
}

typus Fn = (textus) → textus

functio id(textus x) → textus {
  redde x
}

incipit {
  sit User ∪ nihil maybeUser ← nulla
  sit _ a ← maybeUser?name
  sit Fn ∪ nihil maybeFn ← id
  sit _ c ← maybeFn?("x")
  nota a, c
}"#;
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(result.success());
    let output = super::rust_output(result);
    assert!(output.code.contains(".as_ref().map(|o0| o0."));
    assert!(output.code.contains("o0.name.clone()"));
    assert!(output.code.contains(".and_then(|o0| Some(o0("));
}

#[ignore = "slow: spawns cargo build of generated Rust binary; run with --ignored"]
#[test]
fn rust_output_translates_stdlib_list_methods() {
    let session = test_session_la(Target::HirRust);
    let source = r"incipit {
  varia _ xs ← [1, 2]
  xs.appende(3)
  sit _ n ← xs.longitudo()
  nota n
}";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(result.success());
    let output = super::rust_output(result);
    assert!(output.code.contains(".push(3)"));
    assert!(output.code.contains(".len() as i64"));
    super::compile_rust_source_with_rustc(&output.code, "stdlib-lista-methods");
}

// ── struct construction validation ──

#[test]
fn struct_construction_requires_fields_and_checks_defaults() {
    let session = test_session_la(Target::HirRust);
    let missing = r#"genus User {
  varia textus name
  varia textus email sponte
}

incipit {
  sit _ u ← User { email = "a@example.com" }
}"#;
    let missing_result = compile(&session, "missing.fab", missing, ModuleCompileRequest::default());
    assert!(!missing_result.success());
    assert!(
        missing_result
            .diagnostics
            .iter()
            .any(|d| d.is_error() && d.diagnostic_id == Some(DiagnosticId::MissingRequiredStructField))
    );

    let bad_default = r#"genus User {
  varia numerus score = "bad"
}

incipit {
  sit _ u ← { } ∷ User
}"#;
    let default_result = compile(&session, "default.fab", bad_default, ModuleCompileRequest::default());
    assert!(!default_result.success());
    assert!(
        default_result
            .diagnostics
            .iter()
            .any(|d| d.is_error() && d.diagnostic_id == Some(DiagnosticId::FieldDefaultTypeMismatch))
    );
}

// ── optional coalesce / nullable fields ──

#[cfg(feature = "hir-rust")]
#[test]
fn rust_output_emits_coalesce_unwrap() {
    let session = test_session_la(Target::HirRust);
    let source = r#"incipit {
  sit textus ∪ nihil name ← nulla
  sit _ display ← name vel "Anonymous"
  nota display
}"#;
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(result.success());
    let output = super::rust_output(result);
    assert!(output.code.contains(".unwrap_or("));
}

#[cfg(feature = "hir-rust")]
#[test]
fn rust_output_wraps_optional_fields_in_rename_struct_literals() {
    let session = test_session_la(Target::HirRust);
    let source = r#"genus User {
  varia textus name
  varia textus email sponte
  varia numerus score sponte
}

incipit {
  sit _ a ← User { name = "Ada" }
  sit _ b ← User { name = "Lin", email = "lin@example.com" }
  nota a.name
  nota b.name
}"#;
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(result.success());
    let output = super::rust_output(result);
    assert!(output.code.contains("pub email: Option<String>,"));
    assert!(output.code.contains("pub score: Option<i64>,"));
    assert!(output.code.contains("email: None,"));
    assert!(output.code.contains("score: None,"));
    assert!(
        output
            .code
            .contains("email: Some(\"lin@example.com\".to_string()),")
    );
}

#[ignore = "slow: spawns cargo build of generated Rust binary; run with --ignored"]
#[test]
fn rust_output_applies_nullable_field_defaults_in_rename_struct_literals() {
    let session = test_session_la(Target::HirRust);
    let source = r#"genus User {
  varia textus name
  varia textus nickname = "Anonymous"
  varia textus ∪ nihil email = "Anonymous"
}

incipit {
  sit _ a ← User { name = "Ada" }
  sit _ b ← User { name = "Lin", email = nulla }
  sit _ c ← User { name = "Ken", email = "ken@example.com" }
}"#;
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(result.success());
    let output = super::rust_output(result);
    assert!(output.code.contains("nickname: \"Anonymous\".to_string(),"));
    assert!(output.code.contains("pub email: Option<String>,"));
    assert!(
        output
            .code
            .contains("email: Some(\"Anonymous\".to_string()),")
    );
    assert!(output.code.contains("email: None,"));
    assert!(
        output
            .code
            .contains("email: Some(\"ken@example.com\".to_string()),")
    );
    assert!(!output.code.contains(".to_string().to_string()"));
    super::compile_rust_source_with_rustc(&output.code, "nullable-field-default");
}

// ── ignotum / type system ──

#[cfg(feature = "hir-rust")]
#[test]
fn unknown_callee_no_longer_reports_not_callable() {
    let session = test_session_la(Target::HirRust);
    let source = r"functio invoke(ignotum callee) → ignotum {
  redde callee(1)
}

incipit {
  nota invoke
}";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(result.success(), "{:?}", result.diagnostics);
    assert!(result.diagnostics.iter().all(|d| {
        !matches!(
            d.diagnostic_id,
            Some(DiagnosticId::SemanticCalleeNotCallable | DiagnosticId::SemanticCalleeNotCallable012)
        )
    }));
}

#[test]
fn switch_accepts_enum_variant_case_values() {
    let session = test_session_la(Target::HirRust);
    let source = r#"ordo Color { rubrum, viridis, caeruleum }

incipit {
  sit _ color ← Color.rubrum
  elige color {
    casu Color.rubrum { nota "R" }
    casu Color.viridis { nota "G" }
    casu Color.caeruleum { nota "B" }
  }
}"#;
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(
        result
            .diagnostics
            .iter()
            .all(|d| d.diagnostic_id != Some(DiagnosticId::SwitchCaseValueShape))
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn enum_example_no_longer_reports_switch_literal_error() {
    let session = test_session_la(Target::HirRust);
    // Uses relative path from crate root
    let source_path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../corpus/reference/keyword/ordo/ordo.fab");
    let source = std::fs::read_to_string(&source_path).expect("read ordo exemplum");
    let result = compile(&session, "ordo.fab", &source, ModuleCompileRequest::default());

    assert!(result.success(), "{:?}", result.diagnostics);
    assert!(
        result
            .diagnostics
            .iter()
            .all(|d| d.diagnostic_id != Some(DiagnosticId::SwitchCaseValueShape))
    );
}

#[test]
fn optional_params_no_longer_require_all_arguments() {
    let session = test_session_la(Target::HirRust);
    let source = r#"functio greet(textus nomen, textus ∪ nihil titulus vel nulla) → textus {
  si titulus ⊨ nihil {
    redde nomen
  }
  redde titulus
}

functio paginate(numerus pagina vel 1, numerus per_pagina vel 10) → numerus {
  redde pagina + per_pagina
}

functio analyze(textus source, de numerus ∪ nihil depth vel nulla) → numerus {
  si depth ⊨ nihil {
    redde source.longitudo()
  }
  redde depth
}

incipit {
  nota greet("Marcus")
  nota greet("Marcus", "Dominus")
  nota paginate()
  nota paginate(2)
  nota paginate(2, 25)
  nota analyze("code")
  nota analyze("code", 5)
}"#;
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(
        result
            .diagnostics
            .iter()
            .all(|d| d.diagnostic_id != Some(DiagnosticId::WrongNumberOfArguments))
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn nullable_union_type_forms_are_canonicalized() {
    let session = test_session_la(Target::HirRust);
    let source = r#"typus MaybeValue = textus ∪ numerus ∪ nihil
typus EitherValue = textus ∪ numerus

functio nullable_alias() → MaybeValue {
  redde 1
}

functio plain_alias() → EitherValue {
  redde "ok"
}

functio duplicate_nullable() → textus ∪ textus ∪ nihil {
  redde "ok"
}

functio nullable_direct() → textus ∪ nihil {
  redde nulla
}"#;
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(
        result.success(),
        "expected canonical union forms to compile: {:?}",
        result
            .diagnostics
            .iter()
            .map(|diag| diag.diagnostic_id)
            .collect::<Vec<_>>()
    );
}

#[test]
fn plain_union_does_not_accept_none_without_nullable_member() {
    let session = test_session_la(Target::HirRust);
    let source = r"functio badplain() → textus ∪ numerus {
  redde nulla
}";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(!result.success());
    assert!(
        result
            .diagnostics
            .iter()
            .any(|diag| diag.is_error() && diag.diagnostic_id == Some(DiagnosticId::ReturnTypeMismatch))
    );
}

#[test]
fn degenerate_none_only_union_is_rejected() {
    let session = test_session_la(Target::HirRust);
    let source = r"functio bad() → nihil ∪ nihil {
  redde nulla
}";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(!result.success());
    assert!(
        result
            .diagnostics
            .iter()
            .any(|diag| diag.is_error() && diag.diagnostic_id == Some(DiagnosticId::UnionOnlyNone))
    );
}

// ── additional regression / unused/feature-gated tests ──

#[cfg(feature = "hir-rust")]
#[test]
fn array_method_call_no_longer_reports_non_struct_member_error() {
    let session = test_session_la(Target::HirRust);
    let source = r"incipit {
  sit _ numbers ← [1, 2, 3]
  sit _ doubled ← numbers.mappata(numerus x ∴ x * 2)
  nota doubled
}";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(result.success(), "{:?}", result.diagnostics);
}

#[cfg(feature = "hir-rust")]
#[test]
fn interface_method_call_no_longer_reports_non_struct_member_error() {
    let session = test_session_la(Target::HirRust);
    let source = r#"implendum Drawable {
  functio draw() → vacuum
}

genus Circle implet Drawable {
  functio draw() {
    nota "ok"
  }
}

incipit {
  sit _ c ← Circle {}
  c.draw()
}"#;
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(result.success(), "{:?}", result.diagnostics);
}

#[cfg(feature = "hir-rust")]
#[test]
fn compact_inferred_closure_argument_uses_expected_method_signature() {
    let session = test_session_la(Target::HirRust);
    let source = r"incipit {
  sit _ numbers ← [1, 2, 3]
  nota numbers.mappata(_ x ∴ x * 2)
}";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(result.success(), "{:?}", result.diagnostics);
}

// ── features marked as incomplete (kept as #[ignore] with reason) ──

#[ignore = "PARSE001: json_quoted_key errors from config[\"name\"] syntax; feature incomplete, placeholder until index chain syntax is implemented"]
#[test]
fn object_member_and_index_chains_no_longer_report_index_errors() {
    let session = test_session_la(Target::HirRust);
    let source = r#"incipit {
  sit _ config ← { name = "test", value = 42 }
  nota config["name"]

  sit _ data ← { items = ["first", "second"] }
  nota data.items[0]
}"#;
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(
        result
            .diagnostics
            .iter()
            .all(|d| d.diagnostic_id != Some(DiagnosticId::ArrayIndexMustBeInt))
    );
    assert!(
        result
            .diagnostics
            .iter()
            .all(|d| d.diagnostic_id != Some(DiagnosticId::IndexingRequiresArrayOrMap))
    );
}

#[ignore = "SEM014: cannot_infer_expression_type for compact closure; feature incomplete, placeholder until closure inference is implemented"]
#[test]
fn array_method_closure_argument_no_longer_reports_argument_type_mismatch() {
    let session = test_session_la(Target::HirRust);
    let source = r"incipit {
  sit _ numbers ← [1, 2, 3]
  nota numbers.map(clausura numerus x: x * 2)
}";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(result.diagnostics.iter().all(|d| {
        !matches!(
            d.diagnostic_id,
            Some(DiagnosticId::SemanticArgumentTypeMismatch | DiagnosticId::SemanticArgumentTypeMismatch011)
        )
    }));
}

#[ignore = "PARSE001: syntax errors in genus definition prevent compilation; feature incomplete, placeholder until ego field assignment is implemented"]
#[test]
fn self_field_assignment_no_longer_reports_assignment_type_mismatch() {
    let session = test_session_la(Target::HirRust);
    let source = r"genus Circulus {
  varia numerus diameter = 1
  functio crescere(numerus factor) → vacuum {
    ego.diameter ← ego.diameter * factor
  }
}

incipit {
  sit _ c ← {} ∷ Circulus
  c.crescere(2)
}";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(
        result
            .diagnostics
            .iter()
            .all(|d| d.diagnostic_id != Some(DiagnosticId::AssignmentTypeMismatch))
    );
}

#[ignore = "PARSE001: json_quoted_key in object literal; feature incomplete, placeholder until objectum return type is implemented"]
#[test]
fn object_return_type_no_longer_reports_unknown_type() {
    let session = test_session_la(Target::HirRust);
    let source = r#"functio getResponse() → objectum {
  redde { body = "ok" }
}

incipit {
  sit _ response ← getResponse()
  nota response
}"#;
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(
        result
            .diagnostics
            .iter()
            .all(|d| d.diagnostic_id != Some(DiagnosticId::UnknownType))
    );
}

// ── misc: quidlibet, conversion type params, verte_vel ──

#[cfg(feature = "hir-rust")]
#[test]
fn any_container_annotation_no_longer_reports_unknown_type() {
    let session = test_session_la(Target::HirRust);
    let source = r"incipit {
  sit lista<quidlibet> docs ← [] ∷ lista<quidlibet>
  nota docs
}";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(result.success(), "{:?}", result.diagnostics);
    assert!(
        result
            .diagnostics
            .iter()
            .all(|d| d.diagnostic_id != Some(DiagnosticId::UnknownType))
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn conversion_type_params_no_longer_report_unknown_type() {
    let session = test_session_la(Target::HirRust);
    let source = r#"incipit {
  sit _ n ← "ff" ↦ i32 via hex
  nota n
}"#;
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(result.success(), "{:?}", result.diagnostics);
    assert!(
        result
            .diagnostics
            .iter()
            .all(|d| d.diagnostic_id != Some(DiagnosticId::UnknownType))
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn rename_coalesce_no_longer_reports_invalid_cast() {
    let session = test_session_la(Target::HirRust);
    let source = r#"incipit {
  sit _ data ← 42
  sit _ asText ← data ∷ textus
  sit _ parsed ← "invalid" ↦ numerus ⊥ 0
  sit tabula<textus, numerus> cache ← { "alice": 95, "bob": 87 }
  sit lista<textus> items ← vacua
  nota asText, parsed, cache, items
}"#;
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(
        result
            .diagnostics
            .iter()
            .all(|d| d.diagnostic_id != Some(DiagnosticId::InvalidCast))
    );
    assert!(result.success(), "{:?}", result.diagnostics);
}

// ── Rust output patterns ──

#[cfg(feature = "hir-rust")]
#[test]
fn rust_output_converts_text_literals_to_owned_strings() {
    let session = test_session_la(Target::HirRust);
    let source = r#"functio pick(bivalens flag) → textus {
  si flag {
    redde "yes"
  }
  redde "no"
}

incipit {
  varia textus name ← "Marcus"
  sit lista<textus> words ← ["a", "b"]
  sit textus ∪ nihil maybe ← nulla
  sit _ fallback ← maybe vel "x"
  nota pick(verum), name, words, fallback
}"#;
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(result.success());
    let output = super::rust_output(result);
    assert!(
        output
            .code
            .contains("let l_name: String = \"Marcus\".to_string();")
    );
    assert!(output.code.contains("return \"yes\".to_string();"));
    assert!(
        output
            .code
            .contains("vec![\"a\".to_string(), \"b\".to_string()]")
    );
    assert!(output.code.contains("unwrap_or(\"x\".to_string())"));
}

#[cfg(feature = "hir-rust")]
#[test]
fn rust_output_wraps_optional_local_initializers_in_some() {
    let session = test_session_la(Target::HirRust);
    let source = r#"incipit {
  sit textus ∪ nihil actualName ← "Marcus"
  sit textus ∪ nihil maybe ← nulla
  nota actualName, maybe
}"#;
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(result.success());
    let output = super::rust_output(result);
    assert!(
        output
            .code
            .contains("let l_actualName: Option<String> = Some(\"Marcus\".to_string());")
    );
    assert!(output.code.contains("let l_maybe: Option<String> = None;"));
}

#[cfg(feature = "hir-rust")]
#[test]
fn rust_output_uses_or_for_option_coalesce() {
    let session = test_session_la(Target::HirRust);
    let source = r"incipit {
  sit textus ∪ nihil a ← nulla
  sit textus ∪ nihil b ← nulla
  sit _ first ← a vel b
  nota first
}";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(result.success());
    let output = super::rust_output(result);
    assert!(output.code.contains(".or("));
}

#[cfg(feature = "hir-rust")]
#[test]
fn rust_output_uses_debug_format_for_collection_write() {
    let session = test_session_la(Target::HirRust);
    let source = r#"incipit {
  sit lista<textus> names ← ["a", "b"]
  nota names
}"#;
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(result.success());
    let output = super::rust_output(result);
    assert!(output.code.contains("format_args!(\"{l_names:?}\")"));
}

#[cfg(feature = "hir-rust")]
#[test]
fn rust_output_uses_scalar_display_helpers_for_write() {
    let session = test_session_la(Target::HirRust);
    let source = r#"incipit {
  sit fractus f ← 1.0
  sit bivalens b ← verum
  sit ascii a ← 'ok'
  nota f, b, a
  nota "§ § §"(f, b, a)
}"#;
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(result.success());
    let output = super::rust_output(result);
    assert!(output.code.contains("faber::display::fractus(l_f)"));
    assert!(output.code.contains("faber::display::bivalens(l_b)"));
    assert!(
        output
            .code
            .contains("faber::display::text_payload((l_a).as_ref())")
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn rust_output_avoids_redundant_parentheses_in_common_contexts() {
    let session = test_session_la(Target::HirRust);
    let source = r"functio sum(numerus a, numerus b) → numerus {
  redde a + b
}

incipit {
  varia numerus x ← 1
  x ← x + 10
  itera ∞ dum x ≻ 0 {
    si x ≻ 5 {
      nota sum(x * 2, x + 1)
      rumpe
    }
    x ← x - 1
  }
}";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(result.success());
    let output = super::rust_output(result);
    // The emitted integer-helper prelude legitimately parenthesizes a range
    // before `.contains(..)` in a match guard; the guarantee is about the
    // lowered user code, so check from the first user item onward.
    let user_code = &output.code[output.code.find("fn sum").expect("user fn sum")..];
    assert!(!user_code.contains("if ("), "{user_code}");
    assert!(!user_code.contains("while ("));
    assert!(!user_code.contains("return (a + b);"));
    assert!(!user_code.contains("sum((x * 2), (x + 1))"));
}

#[cfg(feature = "hir-rust")]
#[test]
fn rust_output_normalizes_relative_import_paths() {
    let session = test_session_la(Target::HirRust);
    let source = r#"importa ex "./norma/consolum" publica consolum
importa ex "./commands/greet" publica greet

incipit {
  nota "ok"
}"#;
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(result.success());
    let output = super::rust_output(result);
    assert!(
        output
            .code
            .contains("use crate::norma::consolum::consolum;")
    );
    assert!(output.code.contains("use crate::commands::greet::greet;"));
    assert!(!output.code.contains("..::"));
    assert!(!output.code.contains(".::"));
}

#[cfg(feature = "hir-rust")]
#[test]
fn self_field_access_no_longer_reports_non_struct_member_error() {
    let session = test_session_la(Target::HirRust);
    let source = r"genus Counter {
  varia numerus count = 0
  functio inc() → numerus {
    ego.count ← ego.count + 1
    redde ego.count
  }
}

incipit {
  varia _ c ← Counter {}
  nota c.inc()
}";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(result.success(), "{:?}", result.diagnostics);
}

#[cfg(feature = "hir-rust")]
#[test]
fn typed_array_index_assignment_no_longer_reports_assignment_type_mismatch() {
    let session = test_session_la(Target::HirRust);
    let source = r"incipit {
  varia lista<numerus> numbers ← [3, 7]
  numbers[0] ← 9
  nota numbers[0]
}";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(result.success(), "{:?}", result.diagnostics);
    assert!(
        result
            .diagnostics
            .iter()
            .all(|d| d.diagnostic_id != Some(DiagnosticId::AssignmentTypeMismatch))
    );
}

// ── format/scriptum emission ──

#[cfg(feature = "hir-rust")]
#[test]
fn rust_output_uses_format_macro_for_format() {
    let session = test_session_la(Target::HirRust);
    let source = r#"incipit {
  sit _ value ← 7
  nota scriptum("valor: §", value)
}"#;
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(result.success());
    let output = super::rust_output(result);
    assert!(output.code.contains("format_args!(\"valor: {l_value}\")"));
}

#[cfg(feature = "hir-rust")]
#[test]
fn rust_output_uses_zero_based_numbered_format_placeholders() {
    let session = test_session_la(Target::HirRust);
    let source = r#"incipit {
  sit _ first ← "prima"
  sit _ second ← "secunda"
  nota scriptum("ordo: §1, §0", first, second)
}"#;
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(result.success());
    let output = super::rust_output(result);
    assert!(
        output
            .code
            .contains("format_args!(\"ordo: {l_second}, {l_first}\")")
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn rust_output_uses_string_literal_format_application() {
    let session = test_session_la(Target::HirRust);
    let source = r#"incipit {
  sit _ value ← 7
  nota "valor: §"(value)
}"#;
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(result.success());
    let output = super::rust_output(result);
    assert!(output.code.contains("format_args!(\"valor: {l_value}\")"));
}

#[cfg(feature = "hir-rust")]
#[test]
fn rust_output_uses_numbered_string_literal_format_application() {
    let session = test_session_la(Target::HirRust);
    let source = r#"incipit {
  sit _ first ← "prima"
  sit _ second ← "secunda"
  nota "ordo: §1, §0"(first, second)
}"#;
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(result.success());
    let output = super::rust_output(result);
    assert!(
        output
            .code
            .contains("format_args!(\"ordo: {l_second}, {l_first}\")")
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn rust_output_supports_unicode_text_index_and_range_slice() {
    let session = test_session_la(Target::HirRust);
    let source = r#"incipit {
  sit _ ch ← "Salve, §!"[7]
  sit _ prefix ← "hello world"[0‥5]
  sit _ whole ← "hello world"[0…10]
  sit _ stepped ← "abcdef"[0‥6 per 2]
  nota ch, prefix, whole, stepped
}"#;
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(result.success());
    let output = super::rust_output(result);
    assert!(output.code.contains(".chars().nth("));
    assert!(output.code.contains("faber::textus::char_window("));
}

#[cfg(feature = "hir-rust")]
#[test]
fn rust_compile_accepts_explicit_infer_type_marker() {
    let session = test_session_la(Target::HirRust);
    // Ruling g bans `→ _` signature holes; the return is pinned to `numerus`
    // and the legal binding holes (`fixum _` / `varia _`) stay the test's
    // subject.
    let source = r#"functio answer() → numerus {
  redde 42
}

incipit {
  sit _ name ← "Marcus"
  varia _ count ← answer()
  count ← count + 1
  nota "§: §"(name, count)
}"#;
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(
        result.success(),
        "expected compile success, got diagnostics: {:?}",
        result
            .diagnostics
            .iter()
            .map(|diag| diag.diagnostic_id)
            .collect::<Vec<_>>()
    );
    let output = super::rust_output(result);
    assert!(output.code.contains("fn answer() -> i64"));
    assert!(output.code.contains("let l_name: String"));
    assert!(output.code.contains("let mut l_count: i64"));
}

// ── smoke guards (slow, spawn external toolchains) ──

#[ignore = "slow: spawns external toolchain smoke (cargo/go/tsc); run with --ignored"]
#[test]
fn typescript_output_supports_unicode_text_index_and_range_slice() {
    let session = test_session_la(Target::HirTypeScript);
    let source = r#"incipit {
  sit _ ch ← "Salve, §!"[7]
  sit _ prefix ← "hello world"[0‥5]
  sit _ whole ← "hello world"[0…10]
  sit _ stepped ← "abcdef"[0‥6 per 2]
  nota ch, prefix, whole, stepped
}"#;
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(result.success());
    let Some(crate::Output::TypeScript(output)) = result.output else {
        panic!("expected TypeScript output");
    };
    assert!(output.code.contains("Array.from("));
    assert!(output.code.contains(".filter((_, n0)"));
    assert!(output.code.contains(".join(\"\")"));
    crate::backend_smoke::assert_hir_emitted_smoke(Target::HirTypeScript, &output.code, "ts-textus-slice");
}

#[ignore = "slow: spawns external toolchain smoke (cargo/go/tsc); run with --ignored"]
#[test]
fn go_output_supports_unicode_text_index_and_range_slice() {
    let session = test_session_la(Target::HirGo);
    let source = r#"incipit {
  sit _ ch ← "Salve, §!"[7]
  sit _ prefix ← "hello world"[0‥5]
  sit _ whole ← "hello world"[0…10]
  sit _ stepped ← "abcdef"[0‥6 per 2]
  nota ch, prefix, whole, stepped
}"#;
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(result.success());
    let Some(crate::Output::Go(output)) = result.output else {
        panic!("expected Go output");
    };
    assert!(output.code.contains("[]rune("));
    assert!(output.code.contains("d0 :="));
    assert!(output.code.contains("return string(out0)"));
    crate::backend_smoke::assert_hir_emitted_smoke(Target::HirGo, &output.code, "go-textus-slice");
}

/// The annotation exemplar imports `norma:console` whole-module and writes
/// through `console.out`. The Go route has no namespace binding for the
/// library's constants, so the dispatch seam must lower the sink write to the
/// raw stdout write instead of emitting an undeclared `console.out`.
#[test]
fn imported_console_sink_annotation_case_emits_raw_go_write() {
    let path =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/reference/annotation/faber/faber.fab");
    let result = crate::program::compile_cli_path(&path, false, Target::HirGo);

    assert!(result.success(), "Go emission failed: {:?}", result.diagnostics);
    let Some(crate::Output::Go(output)) = result.output else {
        panic!("expected Go output");
    };
    assert!(output.code.contains("fmt.Print("), "{}", output.code);
    assert!(!output.code.contains("console."), "{}", output.code);
    assert!(!output.code.contains(".Sink("), "{}", output.code);
}

/// An await binding whose awaited payload is an optional policy integer lands
/// in the destination optional slot through the Go pointer carrier the call
/// already returns, never through a second `*T` wrapper.
#[cfg(feature = "hir-go")]
#[test]
fn awaited_optional_policy_store_emits_one_go_pointer() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/reference/concept/store-policy/optional-policy-store.fab");
    let result = crate::program::compile_cli_path(&path, false, Target::HirGo);

    assert!(result.success(), "Go emission failed: {:?}", result.diagnostics);
    let Some(crate::Output::Go(output)) = result.output else {
        panic!("expected Go output");
    };
    assert!(!output.code.contains("**uint8"), "{}", output.code);
}

/// The generic identity call in the optional-policy-store case returns the
/// pointer carrier Go itself infers at the call site. Reading the declared
/// type parameter instead of the call's instantiation wrapped that pointer in
/// a plain `uint8` local, which Go refuses to build.
#[cfg(feature = "hir-go")]
#[test]
fn generic_optional_policy_store_emits_pointer_passthrough() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/reference/concept/store-policy/optional-policy-store.fab");
    let result = crate::program::compile_cli_path(&path, false, Target::HirGo);

    assert!(result.success(), "Go emission failed: {:?}", result.diagnostics);
    let Some(crate::Output::Go(output)) = result.output else {
        panic!("expected Go output");
    };
    assert!(output.code.contains("l_g := id(l_present)"), "{}", output.code);
    assert!(!output.code.contains("var v uint8 = id("), "{}", output.code);
}

/// A generic call whose recorded instantiation is a plain value still wraps
/// when it lands in an optional slot: only the instantiation moves the carrier,
/// never the destination alone.
#[cfg(feature = "hir-go")]
#[test]
fn generic_plain_value_into_optional_slot_still_wraps() {
    let session = test_session_en(Target::HirGo);
    let source = r#"fn pid<T>(T x) → T {
    return x
}

main {
    let u8 ∪ none y ← pid(5)
    print y
}"#;
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(result.success(), "Go emission failed: {:?}", result.diagnostics);
    let Some(crate::Output::Go(output)) = result.output else {
        panic!("expected Go output");
    };
    assert!(output.code.contains("func() *uint8 { var v uint8 = "), "{}", output.code);
    assert!(!output.code.contains("l_y := pid(5)"), "{}", output.code);
}

/// The stderr sibling of the annotation exemplar: `console.err ⇇ item` lowers
/// to the raw stderr write, never the unbound namespace receiver.
#[test]
fn imported_console_stderr_sink_behavior_case_emits_raw_go_write() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/behavior/textus/runner-runs-mone-to-stderr-buffer/main.fab");
    let result = crate::program::compile_cli_path(&path, false, Target::HirGo);

    assert!(result.success(), "Go emission failed: {:?}", result.diagnostics);
    let Some(crate::Output::Go(output)) = result.output else {
        panic!("expected Go output");
    };
    assert!(output.code.contains("fmt.Fprint(os.Stderr,"), "{}", output.code);
    assert!(!output.code.contains("console."), "{}", output.code);
    assert!(!output.code.contains(".Sink("), "{}", output.code);
}

#[ignore = "slow: spawns external toolchain smoke (cargo/go/tsc); run with --ignored"]
#[test]
fn hir_smoke_regression_guard_rust_rejects_mangled_emit() {
    if !crate::backend_smoke::rustc_available() {
        eprintln!("rustc not found on PATH; skipping rust smoke regression-guard");
        return;
    }
    let session = test_session_la(Target::HirRust);
    let result = compile(
        &session,
        "guard.fab",
        "incipit { nota \"salve\" }",
        ModuleCompileRequest::default(),
    );
    assert!(result.success());
    let emitted = super::rust_output(result).code;
    let mangled = crate::backend_smoke::mangle_emitted_text(&emitted);
    let failed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        crate::backend_smoke::assert_hir_emitted_smoke(Target::HirRust, &mangled, "regression-guard-rust");
    }));
    assert!(failed.is_err(), "mangled Rust emit must fail smoke when rustc is present");
}

#[ignore = "slow: spawns external toolchain smoke (cargo/go/tsc); run with --ignored"]
#[test]
fn hir_smoke_regression_guard_go_rejects_mangled_emit() {
    if !crate::backend_smoke::go_available() {
        eprintln!("go not found on PATH; skipping go smoke regression-guard");
        return;
    }
    let session = test_session_la(Target::HirGo);
    let result = compile(&session, "guard.fab", "incipit { nota 42 }", ModuleCompileRequest::default());
    assert!(result.success());
    let Some(crate::Output::Go(output)) = result.output else {
        panic!("expected Go output");
    };
    let mangled = crate::backend_smoke::mangle_emitted_text(&output.code);
    let failed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        crate::backend_smoke::assert_hir_emitted_smoke(Target::HirGo, &mangled, "regression-guard-go");
    }));
    assert!(failed.is_err(), "mangled Go emit must fail smoke when go is present");
}

#[ignore = "slow: spawns external toolchain smoke (cargo/go/tsc); run with --ignored"]
#[test]
fn hir_smoke_regression_guard_typescript_rejects_mangled_emit() {
    if !crate::backend_smoke::ts_typechecker_available() {
        eprintln!("tsc/deno not found on PATH; skipping typescript smoke regression-guard");
        return;
    }
    let session = test_session_la(Target::HirTypeScript);
    let result = compile(&session, "guard.fab", "incipit { nota 42 }", ModuleCompileRequest::default());
    assert!(result.success());
    let Some(crate::Output::TypeScript(output)) = result.output else {
        panic!("expected TypeScript output");
    };
    let mangled = crate::backend_smoke::mangle_emitted_text(&output.code);
    let failed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        crate::backend_smoke::assert_hir_emitted_smoke(Target::HirTypeScript, &mangled, "regression-guard-ts");
    }));
    assert!(
        failed.is_err(),
        "mangled TypeScript emit must fail smoke when tsc/deno is present"
    );
}

// ── tensor-returning calls in itera loops (SEM010 gate) ──

/// SEM010 regression pin: a `functio` returning `tensor<f32, [2,2]>` may be
#[test]
fn recovered_parse_co_reports_parse_and_semantic_errors() {
    // em-u3 continuation at the driver entry: a module whose parse recovers
    // keeps its successfully-parsed top-level items for semantic analysis, so
    // the corrupted item's PARSE030 and the clean item's SEM001 co-report in
    // one pass instead of the parse error masking the module. The corrupted
    // item (`broken`) is dropped (its span contains the parse-error spans);
    // the clean item (`uses_undefined`) is analyzed and emits its use-site
    // resolve error.
    let session = test_session_la(Target::HirRust);
    let source = r"
functio broken() → numerus {
    redde ∷ numerus
    redde ∷ numerus
}

functio uses_undefined() → numerus {
    redde definitely_not_defined
}
";
    let Err(diagnostics) =
        crate::driver::analyze_source(&session, "recovered-continuation.fab", source, AnalyzeRequest::default())
    else {
        panic!("recovered parse must fail analysis");
    };

    assert!(
        diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::ExpectedExpression)),
        "corrupted item's parse error must be reported, got: {diagnostics:?}"
    );
    assert!(
        diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::UnknownIdentifier)),
        "clean item's semantic error must co-report, got: {diagnostics:?}"
    );
}

#[cfg(feature = "mir-clif")]
#[test]
fn optional_cursor_persistence_lowers_on_clif() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/behavior/optional-cursor-persistence/main.fab");
    let result = crate::program::compile_cli_path(&path, false, Target::MirClif);
    assert!(
        result.success(),
        "optional cursor save/load must lower on clif: {:?}",
        result.diagnostics
    );
}

#[cfg(feature = "mir-clif")]
#[test]
fn optional_failable_return_lowers_on_clif() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/behavior/optional-failable-return/main.fab");
    let result = crate::program::compile_cli_path(&path, false, Target::MirClif);
    assert!(
        result.success(),
        "failable optional return must lower on clif: {:?}",
        result.diagnostics
    );
}

/// The gradus LM-cursor save/load call graph with local failable stand-ins:
/// a propagated failable call returned by a `none ⇥` writer wrapper, a
/// discarded failable call inside its do/catch, and a load whose catch arm
/// returns null while the success path returns an optional struct. The landed
/// corpus case (`optional-cursor-persistence`) covers the fall-through nil;
/// this pins the failable-call shapes around it on the clif target.
#[cfg(feature = "mir-clif")]
#[test]
fn gradus_lm_cursor_failable_shapes_lower_on_clif() {
    let source = r##"+++ toml
locale = "en"

+++ faber
class LmCursor {
    let string corpus
    let string split
    let int document
    let int window
}

fn versioned_wire(string version, list<string> fields) → string {
    mut string wire ← version

    for from fields let field {
        wire ← "§#§"(wire, field)
    }

    return wire
}

fn parse_versioned_wire(string wire, string version, int field_count) → list<string> ∪ none {
    let list<string> parts ← wire.split("#")

    if parts.length() ≢ field_count or parts.get(0) coalesce "" ≢ version then return null

    return parts
}

fn parse_integer(string text) → int ∪ none {
    if text.length() ≡ 0 then return null

    mut int value ← 0

    do {
        value ↤ text
    }
    catch err {
        return null
    }

    return value
}

fn lm_cursor_wire(LmCursor cursor) → string {
    return versioned_wire("lm-cursor-v1", [cursor.corpus, cursor.split, cursor.document ↦ string, cursor.window ↦ string])
}

fn lm_cursor_parse(string wire) → LmCursor ∪ none {
    let _ parts_value ← parse_versioned_wire(wire, "lm-cursor-v1", 4)

    if parts_value ⊨ none then return null

    let list<string> empty_strings ← empty
    let list<string> parts ← parts_value coalesce empty_strings
    let string corpus ← parts.get(0) coalesce ""
    let string split ← parts.get(1) coalesce ""
    let string document_text ← parts.get(2) coalesce ""
    let string window_text ← parts.get(3) coalesce ""
    let _ parsed_document ← parse_integer(document_text)
    let _ parsed_window ← parse_integer(window_text)

    if parsed_document ⊨ none or parsed_window ⊨ none then return null

    let int document ← parsed_document coalesce 0
    let int window ← parsed_window coalesce 0
    return LmCursor { corpus = corpus, split = split, document = document, window = window }
}

fn lm_cursor_read_text(string path) → string ⇥ string {
    if path ≡ "" then throw "io"

    return path
}

fn lm_cursor_write_text_impl(string path, string wire) → none ⇥ string {
    if path ≡ "" then throw "io"
}

fn lm_cursor_write_text(string path, string wire) → none ⇥ string {
    return lm_cursor_write_text_impl(path, wire)
}

fn lm_cursor_save(string path, LmCursor cursor) → bool {
    do {
        lm_cursor_write_text(path, lm_cursor_wire(cursor))
    }
    catch err {
        return false
    }

    return true
}

fn lm_cursor_load(string path) → LmCursor ∪ none ⇥ string {
    require path ≢ "invalid" throw "invalid"
    mut string wire ← ""

    do {
        wire ← lm_cursor_read_text(path)
    }
    catch err {
        return null
    }

    return lm_cursor_parse(wire)
}

main {
    let LmCursor cursor ← LmCursor { corpus = "lm-cursor-v1", split = "training", document = -1, window = 0 }
    print lm_cursor_save("cursor.tmp", cursor)
    do {
        let LmCursor ∪ none found ← lm_cursor_load("lm-cursor-v1")
        if found ⊨ none {
            print "none"
        }
        else {
            print found.corpus
        }
    }
    catch err {
        print "error"
    }
}
"##;
    let session = crate::driver::Session::new(
        crate::driver::Config::default()
            .with_target(Target::MirClif)
            .with_latin_locale()
            .with_dev_locale_root(),
    );
    let result = crate::driver::compile(
        &session,
        "lm_cursor_probe.fab",
        source,
        crate::driver::ModuleCompileRequest::default(),
    );
    assert!(
        result.success(),
        "gradus lm cursor shapes must lower on clif: {:?}",
        result.diagnostics
    );
}

/// The implied-range concept case reads every comparison through the canonical
/// glyphs (`≻`, `≡`), so the declared `en` locale analyzes it without
/// `PARSE030 comparison_ascii_retired`; the declared stdout oracle stays in
/// place for the per-target corpus runs.
///
/// Analysis is the right boundary here: the case's reductions are not lowered
/// for the Rust target (`E1765 rust_reduction_expression_reached_codegen`), a
/// backend gap unrelated to the retired-glyph parse regression this test pins.
#[test]
fn implied_range_concept_case_parses_with_canonical_comparison_glyphs() {
    let source = include_str!("../../../../corpus/reference/concept/range-head-sugar-en/mir-implied-ranges.fab");
    assert!(source.contains("+++ text stdout"), "declared stdout oracle");
    assert!(
        source.contains('≻') && source.contains('≡'),
        "comparisons use the canonical glyphs"
    );
    let diagnostics = analyze_source(
        &test_session_en(Target::HirRust),
        "mir-implied-ranges.fab",
        source,
        AnalyzeRequest::default(),
    )
    .err()
    .unwrap_or_default();
    assert!(
        !diagnostics
            .iter()
            .any(|diagnostic| diagnostic.diagnostic_id == Some(DiagnosticId::ComparisonAsciiRetired)),
        "the concept case must not carry a retired ASCII comparison: {diagnostics:?}"
    );
    assert!(diagnostics.is_empty(), "the concept case must analyze cleanly: {diagnostics:?}");
}

/// The same concept case at `HirTypeScript`: the parser and analysis are
/// target-independent for this regression, so this is the lane-provable
/// sibling of the edge-ts corpus run, which stays with the nightly reconciler.
///
/// Analysis only: the case's reductions reach `E1765` on this target too
/// (`wide_int_width_target_unsupported_not_yet`, no `i128` carrier), a
/// backend gap unrelated to the retired-glyph parse regression.
#[cfg(feature = "hir-ts")]
#[test]
fn implied_range_concept_case_analyzes_for_typescript() {
    let source = include_str!("../../../../corpus/reference/concept/range-head-sugar-en/mir-implied-ranges.fab");
    let diagnostics = analyze_source(
        &test_session_en(Target::HirTypeScript),
        "mir-implied-ranges.fab",
        source,
        AnalyzeRequest::default(),
    )
    .err()
    .unwrap_or_default();
    assert!(
        !diagnostics
            .iter()
            .any(|diagnostic| diagnostic.diagnostic_id == Some(DiagnosticId::ComparisonAsciiRetired)),
        "the concept case must not carry a retired ASCII comparison: {diagnostics:?}"
    );
    assert!(
        diagnostics.is_empty(),
        "the concept case must analyze cleanly on the ts target: {diagnostics:?}"
    );
}

/// Neighbour of the concept case: the same construct it used before the
/// canonical-glyph rewrite — an ASCII `>` inside a reduce body — still
/// refuses with the pinned identity (`PARSE030`, `comparison_ascii_retired`,
/// args `operator` as written and `glyph` as the canonical replacement).
#[test]
fn ascii_comparison_in_reduce_body_records_the_retirement_identity() {
    let source = r#"+++ toml
locale = "en"

+++ faber
fn negative() → int {
    return -3
}

main {
    print reduce via all inclusive negative() let i {
        return i > 0
    }
}
"#;
    let diagnostics = analyze_source(
        &test_session_en(Target::HirRust),
        "reduce-body-ascii.fab",
        source,
        AnalyzeRequest::default(),
    )
    .err()
    .expect("the retired ASCII comparison must refuse");
    assert!(
        diagnostics.iter().any(|diagnostic| {
            diagnostic.diagnostic_id == Some(DiagnosticId::ComparisonAsciiRetired)
                && radix_semantic::arg_value(&diagnostic.args, "operator") == Some(">")
                && radix_semantic::arg_value(&diagnostic.args, "glyph") == Some("≻")
        }),
        "no retirement identity in: {diagnostics:?}"
    );
}

#[test]
fn gelu_single_gradient_tuple_case_analyzes() {
    let source = include_str!(
        "../../../../corpus/behavior/ad-gelu-single-parameter-backward/indexes-one-element-gradient-tuple/main.fab"
    );
    let session = test_session_en(Target::MirClif);
    if let Err(diagnostics) = analyze_source(&session, "gelu.fab", source, AnalyzeRequest::default()) {
        panic!("GELU gradient case: {diagnostics:?}");
    }
}

#[cfg(feature = "mir-clif")]
#[test]
fn omitted_optional_parameter_nil_equality_compiles_on_clif() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/behavior/optional/omitted-parameter-nil-equality/main.fab");
    let result = crate::program::compile_cli_path(&path, false, crate::codegen::Target::MirClif);
    assert!(
        result.success(),
        "omitted optional parameter nil equality must compile on clif: {:?}",
        result.diagnostics
    );
}

/// Real corpus sources must lower through the device-aware JIT; execution is checked by corpus.
#[cfg(feature = "mir-clif")]
#[test]
fn optional_tensor_reassignment_emits_with_device_route() {
    let session = test_session_en(Target::MirClif);
    let runtime: Vec<_> = radix_mir_clif::abi::RUNTIME_SYMBOLS
        .iter()
        .map(|s| (s.name, unused_runtime_symbol as *const u8))
        .collect();
    for source in [
        include_str!("../../../../corpus/behavior/optional/composite-tensor-present-absent-fallback/main.fab"),
        include_str!("../../../../corpus/behavior/optional/tensor-copy-independence/main.fab"),
    ] {
        let unit = crate::program::analyze_prepared_program_name(&session, "main.fab", source).unwrap();
        let lowered =
            crate::mir::lower_analyzed_unit(unit.application_view(), crate::mir::MirLoweringOptions::default())
                .unwrap();
        let dump = radix_mir::dump::dump_program(lowered.validated.program());
        assert!(dump.contains("is_nil") && dump.contains("unwrap_assume"), "{dump}");
        assert!(!dump.contains("tensor_lift coalesce"), "{dump}");
        let result =
            radix_mir_clif::emit_jit_with_device(&lowered.validated, &lowered.interner, &runtime, &Default::default());
        assert!(result.is_ok(), "{:?}", result.err());
        let object =
            radix_mir_clif::emit_object_with_device(&lowered.validated, &lowered.interner, &Default::default())
                .expect("object emission");
        for symbol in [
            radix_mir_clif::abi::device::TENSOR_DUPLICATE.name,
            radix_mir_clif::abi::device::TENSOR_PIN.name,
        ] {
            assert!(
                object
                    .bytes
                    .windows(symbol.len())
                    .any(|bytes| bytes == symbol.as_bytes()),
                "missing {symbol}"
            );
        }
    }
}

/// A tensor of optional cells still uses the eager elementwise lift, not whole-value coalescing.
#[cfg(feature = "mir-clif")]
#[test]
fn tensor_optional_cells_coalesce_still_lifts() {
    let source = include_str!("../../../../corpus/behavior/tensor-lift/coalesce-fills-the-none-elements/main.fab");
    let session = Session::new(
        Config::default()
            .with_target(Target::MirClif)
            .with_latin_locale()
            .with_dev_locale_root(),
    );
    let unit = crate::program::analyze_prepared_program_name(&session, "main.fab", source).unwrap();
    let lowered =
        crate::mir::lower_analyzed_unit(unit.application_view(), crate::mir::MirLoweringOptions::default()).unwrap();
    let dump = radix_mir::dump::dump_program(lowered.validated.program());
    assert!(dump.contains("tensor_lift coalesce"), "{dump}");
}

/// Regression for #12509: synthesized `matmul` backward companions emit `TensorTranspose`
/// views (`dx = dy · w^T`, `dw = x^T · dy`) and must compile cleanly for `clif` AOT object
/// emission (both square with `.relu()` and non-square) without `E1765`.
#[cfg(all(feature = "mir-clif", feature = "device"))]
#[test]
fn matmul_backward_companion_transpose_compiles_for_clif_aot() {
    let square_reproducer = r#"+++ toml
locale = "en"

+++ faber
@ faber { lane = "air" }
@ faber backward "mm_bwd"
fn mm_energy(tf32[2, 2] x, tf32[2, 2] w) → f32 {
    let tf32[2, 2] y ← (x ⋅ w).relu()
    return (y ⊙ y).sum() * 0.5
}
fn nil() → void { pass }

main {
    let tf32[2, 2] x ↤ [[1.0, -2.0], [0.5, 1.0]]
    let tf32[2, 2] w ↤ [[2.0, 1.0], [1.0, 2.0]]
    let _ gs ← mm_bwd(x, w, nil(), 2.0)
    let _ ? ← gs[0][[1, 0]]
}
"#;
    let non_square_case = r#"+++ toml
locale = "en"

+++ faber
@ faber { lane = "air" }
@ faber backward "mm_rect_bwd"
fn mm_rect(tf32[2, 3] x, tf32[3, 4] w) → f32 {
    let tf32[2, 4] y ← x ⋅ w
    return (y ⊙ y).sum() * 0.5
}
fn nil() → void { pass }

main {
    let tf32[2, 3] x ↤ [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
    let tf32[3, 4] w ↤ [[1.0, 0.0, 2.0, -1.0], [0.5, 1.0, -1.0, 2.0], [2.0, -0.5, 1.0, 0.0]]
    let _ gs ← mm_rect_bwd(x, w, nil(), 1.0)
    let _ ? ← gs[0][[0, 1]]
    let _ ? ← gs[1][[2, 3]]
}
"#;
    let session = test_session_en(Target::MirClif);
    for (name, source) in [
        ("issue_12509_reproducer.fab", square_reproducer),
        ("matmul_non_square_backward.fab", non_square_case),
    ] {
        let result = compile(&session, name, source, ModuleCompileRequest::default());
        assert!(
            result.success(),
            "{name} must compile cleanly for clif AOT without E1765: {:?}",
            result.diagnostics
        );
        let crate::Output::ClifObject(object) = result.output.expect("clif object output") else {
            panic!("{name}: expected ClifObject output");
        };
        assert!(!object.bytes.is_empty(), "{name}: empty object");
        for symbol in [
            radix_mir_clif::abi::device::TENSOR_TRANSPOSE.name,
            radix_mir_clif::abi::device::TENSOR_MATMUL.name,
        ] {
            assert!(
                object
                    .bytes
                    .windows(symbol.len())
                    .any(|bytes| bytes == symbol.as_bytes()),
                "{name}: emitted object missing {symbol}"
            );
        }
    }
}

/// Execute a synthesized non-square `matmul` backward companion and explicit non-square
/// transpose views directly against the `runtime/clif` object-runtime symbols (without the
/// JIT device bridge) and verify every gradient element matches exact analytical values.
#[cfg(all(feature = "mir-clif", feature = "device"))]
#[test]
fn matmul_backward_non_square_executes_against_object_runtime() {
    const CHILD: &str = "RADIX_MATMUL_BWD_OBJECT_RT_CHILD";
    if std::env::var_os(CHILD).is_some() {
        let source = r#"+++ toml
locale = "en"

+++ faber
@ faber { lane = "air" }
@ faber backward "mm_sum_bwd"
fn mm_sum(tf32[2, 3] x, tf32[3, 4] w) → f32 {
    return (x ⋅ w).sum()
}
fn nil() → void { pass }

main {
    let tf32[2, 3] x ↤ [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
    let tf32[3, 4] w ↤ [[1.0, 0.0, 2.0, -1.0], [0.5, 1.0, -1.0, 2.0], [2.0, -0.5, 1.0, 0.0]]
    let _ gs ← mm_sum_bwd(x, w, nil(), 2.0)
    print gs[0][[0, 0]]
    print gs[0][[0, 1]]
    print gs[0][[1, 2]]
    print gs[1][[0, 0]]
    print gs[1][[1, 2]]
    print gs[1][[2, 3]]
    let tf32[2, 4] y ← x ⋅ w
    let tf32[2, 3] dx ← y ⋅ w.transpose()
    let tf32[3, 4] dw ← x.transpose() ⋅ y
    print dx[[0, 0]]
    print dx[[0, 1]]
    print dx[[0, 2]]
    print dx[[1, 0]]
    print dx[[1, 1]]
    print dx[[1, 2]]
    print dw[[0, 0]]
    print dw[[0, 3]]
    print dw[[1, 2]]
    print dw[[2, 1]]
    print dw[[2, 3]]
}
"#;
        faber_cli::package::register_clif_runtime();
        let pack = LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("installed en pack should load");
        let session = Session::new(
            Config::default()
                .with_target(Target::MirClif)
                .with_latin_locale()
                .with_locale_pack(pack)
                .with_clif_engine(crate::ClifEngine::Jit(crate::installed_clif_runtime().unwrap().clone())),
        );
        let result = compile(&session, "mm_sum_bwd.fab", source, ModuleCompileRequest::default());
        let Some(crate::Output::ClifJit(output)) = result.output else {
            panic!("CLIF execution build failed: {:?}", result.diagnostics);
        };
        match faber_cli::package::run_image_or_refuse(|| Ok(output.program)) {}
    }
    let child = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "driver::tests::regression_tests::matmul_backward_non_square_executes_against_object_runtime",
            "--nocapture",
        ])
        .env(CHILD, "1")
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&child.stderr);
    assert!(child.status.success(), "child failed: {stderr}");
    let stdout = String::from_utf8_lossy(&child.stdout);
    assert!(
        stdout.contains(
            "4.0\n5.0\n5.0\n10.0\n14.0\n18.0\n11.0\n7.5\n18.75\n30.5\n14.25\n45.0\n82.0\n27.0\n51.0\n13.5\n45.0\n"
        ),
        "unexpected gradient output:\n{stdout}"
    );
}
