//! Faber source re-emission tests extracted from the driver test suite.

use radix_module::codegen::Target;
use radix_module::diagnostics::DiagnosticId;
use radix_module::driver::{Config, Session};

use crate::{FaberReemitResult, reemit_faber};

fn faber_roundtrip(source: &str) -> String {
    let pack = radix_module::locale::latin_locale_pack();
    let session = Session::new(
        Config::default()
            .with_latin_locale()
            .with_resolved_locale_pack(pack.clone())
            .with_dev_locale_root(),
    );
    let first = reemit_faber(&session, &pack, "roundtrip.fab", source);
    assert!(
        first.success(),
        "first faber compile failed: {:?}",
        first
            .diagnostics
            .iter()
            .map(|diag| diag.diagnostic_id)
            .collect::<Vec<_>>()
    );
    let Some(first_output) = first.output else {
        panic!("expected faber output");
    };

    let second = reemit_faber(&session, &pack, "roundtrip.fab", &first_output.code);
    assert!(
        second.success(),
        "second faber compile failed: {:?}\n{}",
        second
            .diagnostics
            .iter()
            .map(|diag| diag.diagnostic_id)
            .collect::<Vec<_>>(),
        first_output.code
    );
    let Some(second_output) = second.output else {
        panic!("expected faber output");
    };

    assert_eq!(
        first_output.code, second_output.code,
        "faber emit should stabilize after one roundtrip"
    );
    second_output.code
}

fn faber_emit(name: &str, source: &str) -> FaberReemitResult {
    let pack = radix_module::locale::latin_locale_pack();
    let session = Session::new(
        Config::default()
            .with_latin_locale()
            .with_target(Target::HirFaber)
            .with_resolved_locale_pack(pack.clone())
            .with_dev_locale_root(),
    );
    reemit_faber(&session, &pack, name, source)
}

#[test]
fn reemit_preserves_inline_comments_on_their_syntax_boundaries() {
    let source = "functio f() → vacuum {\n  sit signatus x ← 1 # trailing\n}\n";
    let result = faber_emit("inline-comment.fab", source);
    assert!(
        result.success(),
        "comment-preserving re-emission failed: {:?}",
        result.diagnostics
    );
    let emitted = result.output.expect("emitted source").code;
    assert!(
        emitted.contains("x ← 1 # trailing"),
        "comment moved or dropped:\n{emitted}"
    );
}

#[test]
fn compile_faber_success_emits_output() {
    let result = faber_emit("test.fab", "incipit {}");
    assert!(result.success());
    assert!(result.output.is_some(), "expected some output, got none");
}

#[test]
fn user_defined_item_named_status_is_not_silently_dropped_from_faber_output() {
    let source = "incipit {\n  sit signatus custom_status ← 1\n}\n";

    let result = faber_emit("custom_status.fab", source);

    assert!(
        result.success(),
        "expected Faber emit success for user-defined item, got diagnostics: {:?}",
        result
            .diagnostics
            .iter()
            .map(|d| d.diagnostic_id)
            .collect::<Vec<_>>()
    );
    let Some(output) = result.output else {
        panic!("expected Faber output for user-defined item");
    };
    assert!(
        output.code.contains("custom_status"),
        "output must contain user-defined item, got:\n{}",
        output.code,
    );
}

// ── faber roundtrip / annotation ──

#[test]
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
    let result = faber_emit("nondum.fab", source);

    assert!(
        result.success(),
        "expected nondum interface method to compile with nondum annotation preserved: {:?}",
        result.diagnostics
    );
    let Some(output) = result.output else {
        panic!("expected faber output");
    };
    assert!(
        output.code.contains("@ nondum"),
        "output must preserve @ nondum annotation"
    );
}

#[test]
fn annotation_strings_with_quotes_and_newlines_roundtrip_through_faber_codegen() {
    let source = r#"@ verte "a \"hello\" world"
incipit {}"#;
    let result = faber_emit("test.fab", source);

    assert!(
        result.success(),
        "expected compile success: {:?}",
        result.diagnostics
    );
}

#[test]
fn template_rename_annotation_roundtrips_through_faber_codegen() {
    let source = r#"@ verte "auto"
incipit {
  sit _ x ← 42
  sit _ y ← x ∷ textus
}"#;
    let result = faber_emit("test.fab", source);

    assert!(
        result.success(),
        "expected compile success: {:?}",
        result.diagnostics
    );
}

// ── faber roundtrip (tuple types/literals, tensor long form) ──

#[test]
fn tuple_return_and_literal_roundtrip_losslessly_through_faber_codegen() {
    let source = r#"functio pair() → iuncta<signatus, textus> {
  redde iuncta<signatus, textus> [1, "salve"]
}"#;
    let output = faber_roundtrip(source);
    assert!(
        output.contains("→ iuncta<signatus, textus>"),
        "tuple return type must be preserved, got:\n{output}"
    );
    assert!(
        output.contains("redde iuncta<signatus, textus> [1, \"salve\"]"),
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
fn tensor_type_roundtrips_in_long_form_through_faber_codegen() {
    let source = r"functio forward(tensor<f32, [2,2]> input) → tensor<f32, [2,2]> {
  redde input
}";
    let output = faber_roundtrip(source);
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
    let output = faber_roundtrip(source);
    assert!(output.contains("itera ∞ dum first aut counter ≺ 3"));
    assert!(output.contains("counter ← counter + 1"));
}

#[test]
fn match_alias_and_multi_subject_roundtrip_through_faber_codegen() {
    let source = r#"discretio Res {
  Click { signatus x signatus y },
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
    let output = faber_roundtrip(source);
    assert!(output.contains("discerne left cum right"));
    assert!(output.contains("casu Click ut l cum Quit ut r"));
}

#[test]
fn faber_output_prefers_anonymous_fn_closure_syntax() {
    let source = r"incipit {
  sit _ double ← functio (signatus x) ∴ x * 2
}";
    let result = faber_emit("test.fab", source);

    let Some(output) = result.output else {
        panic!("expected Faber output");
    };
    assert!(output.code.contains("functio (signatus x) ∴ x * 2"));
    assert!(!output.code.contains("clausura signatus x"));
}

// ── incipit argumenta / custodi / fac topology ──

#[test]
fn main_args_compiles_for_faber_target() {
    let source = r"incipit argumenta args {
  sit _ first ← args.accipe(0)
}";
    let result = faber_emit("test.fab", source);

    assert!(result.success(), "{:?}", result.diagnostics);
    assert!(
        result.output.is_some(),
        "expected Faber output from Faber re-emission"
    );
}

#[test]
fn structured_catch_throw_do_guard_compile_for_faber_target() {
    let source = r#"functio probe(signatus n) → vacuum ⇥ textus {
  fac {
    si n ≡ 0 {
      iace "zero"
    }
    nota "ok"
  } cape err {
    nota err
  }
}"#;
    let result = faber_emit("test.fab", source);

    assert!(result.success(), "{:?}", result.diagnostics);
}

#[test]
fn then_throw_panic_and_pass_compile_for_faber_target() {
    let source = r#"functio probe(bivalens ok) → vacuum ⇥ textus {
  si ok ergo iace "nope"
  mori "end"
  tacet
}"#;
    let result = faber_emit("test.fab", source);

    assert!(result.success(), "{:?}", result.diagnostics);
}

#[test]
fn regex_conversion_no_longer_reports_unsupported_lowering_error() {
    let source = r#"incipit {
  sit _ pattern ← "(?g)\\d+" ↦ regex
  nota pattern
}"#;
    let result = faber_emit("test.fab", source);

    assert!(result.success());
    let Some(output) = result.output else {
        panic!("expected faber output");
    };
    let code = output.code;
    assert!(code.contains("\"(?g)\\\\d+\""));
    assert!(code.contains("↦ regex"));
    assert!(
        result
            .diagnostics
            .iter()
            .all(|d| d.diagnostic_id != Some(DiagnosticId::LoweringError))
    );
}

// ── roundtrip through faber codegen ──

#[test]
fn conversion_glyph_form_roundtrips_through_faber_codegen() {
    let source = r#"incipit {
  sit _ n ← "22" ↦ signatus
  nota n
}"#;
    let result = faber_emit("test.fab", source);

    assert!(result.success());
    let Some(output) = result.output else {
        panic!("expected faber output");
    };
    assert!(output.code.contains("↦ signatus"));
}

#[test]
fn conversion_with_recovery_roundtrips_through_faber_codegen() {
    let source = r#"incipit {
  sit _ n ← "bad" ↦ signatus ⊥ 0
  nota n
}"#;
    let result = faber_emit("test.fab", source);

    assert!(result.success());
    let Some(output) = result.output else {
        panic!("expected faber output");
    };
    assert!(output.code.contains("↦ signatus ⊥ 0"));
}

#[test]
fn json_value_literal_round_trips_through_faber_codegen() {
    let source = "incipit {\n    sit _ d ← { \"a\": 1, \"b\": true }\n    nota d\n}";
    let first = faber_emit("rt1.fab", source);
    assert!(
        first.success(),
        "first compile failed: {:?}",
        first.diagnostics
    );
    let Some(out) = first.output else {
        panic!("expected faber output")
    };
    assert!(
        out.code.contains("{ \"a\": 1"),
        "expected JSON round-trip, got:\n{}",
        out.code
    );
    assert!(
        out.code.contains("true"),
        "expected JSON true wire token, got:\n{}",
        out.code
    );
}
