//! Source-to-AIR coverage for the lazy `scaled` view and its fused `⋅`:
//! typechecking proof and refusals, and the preserved operand contract.

use super::{AirLowerError, lower_program};
use crate::air::AirExpr;
use crate::codegen::Target;
use crate::semantic::{self, PassConfig};
use radix_types::scaled_contraction::{GroupWidth, ScaledOrientation};

fn analyze(source: &str) -> semantic::SemanticResult {
    let la_pack = crate::locale::latin_locale_pack();
    let lex = crate::lexer::lex_with_locale_pack(source, &la_pack);
    let mut parse = crate::parser::parse(lex);
    let program = parse.program.expect("parse");
    let mut config = PassConfig::for_target(Target::MirWasm);
    config.locale_pack = Some(la_pack.clone());
    semantic::analyze(&program, &config, &mut parse.interner)
}

fn lower(source: &str) -> Result<crate::air::AirProgram, Vec<AirLowerError>> {
    let result = analyze(source);
    assert!(result.success(), "semantic analysis failed: {:?}", result.diagnostics);
    let la_pack = crate::locale::latin_locale_pack();
    let lex = crate::lexer::lex_with_locale_pack(source, &la_pack);
    let mut parse = crate::parser::parse(lex);
    let program = parse.program.expect("parse");
    let mut config = PassConfig::for_target(Target::MirWasm);
    config.locale_pack = Some(la_pack.clone());
    let result = semantic::analyze(&program, &config, &mut parse.interner);
    lower_program(
        result.hir.as_ref().expect("hir"),
        &result.radix_lanes,
        &parse.interner,
        &result.types,
    )
}

fn source(body: &str) -> String {
    typed_source("tf32[2]", body)
}

fn typed_source(result: &str, body: &str) -> String {
    format!(
        "@ radix lane \"air\"
functio f(ti8[2, 4] w, tf32[2, 2] s, tf32[2, 2] b, tf32[4] x, tf32[2, 4] p, tf32[3, 4] q, tf32[3, 2] m, tf32[2, 2, 4] t) → {result} {{
    redde {body}
}}
"
    )
}

fn scaled_contraction(air: &crate::air::AirProgram) -> (ScaledOrientation, usize, GroupWidth) {
    let binding = air.functions[0]
        .body
        .bindings
        .last()
        .expect("contraction binding");
    let AirExpr::ScaledContraction { contract, args } = &binding.expr else {
        panic!("expected scaled contraction, got {:?}", binding.expr);
    };
    assert_eq!(air.functions[0].body.result, Some(binding.value));
    (contract.orientation, args.len(), contract.evidence.group_width.clone())
}

fn diagnostic_codes(source: &str) -> Vec<String> {
    analyze(source)
        .diagnostics
        .iter()
        .filter_map(|d| d.diagnostic_id.map(|id| id.code().to_owned()))
        .collect()
}

#[test]
fn scaled_left_literal_groups_lowers_with_peer_weights_and_scales() {
    let air = lower(&source("w.scaled(s) ⋅ x")).expect("air lowering");
    assert_eq!(scaled_contraction(&air), (ScaledOrientation::Left, 3, GroupWidth::Literal(2)));
}

#[test]
fn scaled_with_bias_keeps_the_optional_fourth_operand() {
    let air = lower(&source("w.scaled(s, b) ⋅ x")).expect("air lowering");
    assert_eq!(scaled_contraction(&air), (ScaledOrientation::Left, 4, GroupWidth::Literal(2)));
}

#[test]
fn scaled_untransposed_right_contracts_the_weight_rows() {
    let air = lower(&typed_source("tf32[3, 4]", "m ⋅ w.scaled(s)")).expect("air lowering");
    assert_eq!(
        scaled_contraction(&air),
        (ScaledOrientation::UntransposedRight, 3, GroupWidth::Literal(2))
    );
}

#[test]
fn scaled_transposed_left_contracts_the_weight_rows() {
    let source = "@ radix lane \"air\"\nfunctio f(ti8[2, 4] w, tf32[2, 2] s, tf32[2] x2) → tf32[4] {\n    redde w.scaled(s).transpose() ⋅ x2\n}\n";
    let air = lower(source).expect("air lowering");
    assert_eq!(
        scaled_contraction(&air),
        (ScaledOrientation::TransposedLeft, 3, GroupWidth::Literal(2))
    );
}

#[test]
fn scaled_transposed_right_contracts_the_weight_rows() {
    let air = lower(&typed_source("tf32[3, 2]", "q ⋅ w.scaled(s).transpose()")).expect("air lowering");
    assert_eq!(
        scaled_contraction(&air),
        (ScaledOrientation::TransposedRight, 3, GroupWidth::Literal(2))
    );
}

#[test]
fn scaled_dominating_assert_records_quotient_group_width() {
    let source = "@ radix lane \"air\"\nfunctio f<magnitudo N, magnitudo K, magnitudo GW>(ti8[N, K] w, tf32[N, 2] s, tf32[K] x) → tf32[N] {\n    adfirma K == 2 * GW\n    redde w.scaled(s) ⋅ x\n}\n";
    let result = analyze(source);
    assert!(result.success(), "semantic analysis failed: {:?}", result.diagnostics);
    let widths: Vec<_> = result
        .types
        .scaled_contractions
        .values()
        .map(|c| c.evidence.group_width.clone())
        .collect();
    assert!(
        matches!(widths.as_slice(), [GroupWidth::Quotient(_)]),
        "expected one Quotient proof, got {widths:?}"
    );
}

#[test]
fn scaled_unproven_divisibility_is_refused_e1905() {
    let source = "@ radix lane \"air\"\nfunctio f<magnitudo N, magnitudo K>(ti8[N, K] w, tf32[N, 2] s, tf32[K] x) → tf32[N] {\n    redde w.scaled(s) ⋅ x\n}\n";
    let codes = diagnostic_codes(source);
    assert!(codes.contains(&"E1905".to_owned()), "{codes:?}");
}

#[test]
fn ordinary_product_beside_scaled_is_unchanged() {
    let air = lower(&typed_source("tf32[3, 4]", "m ⋅ p")).expect("air lowering");
    let binding = air.functions[0].body.bindings.last().expect("binding");
    assert!(
        matches!(binding.expr, AirExpr::TensorOp { .. }),
        "ordinary ⋅ stays a tensor op: {:?}",
        binding.expr
    );
}

fn refusal(body: &str, code: &str) {
    let source = source(body);
    let codes = diagnostic_codes(&source);
    assert!(codes.contains(&code.to_owned()), "{body}: wanted {code}, got {codes:?}");
}

#[test]
fn scaled_refusals_name_their_diagnostic() {
    refusal("x.scaled(s) ⋅ p", "E1893");
    refusal("w.scaled(x) ⋅ x", "E1895");
    refusal("w.scaled(w, w) ⋅ x", "E1896");
    refusal("w.scaled(q) ⋅ x", "E1897");
    refusal("w.scaled(s, x) ⋅ x", "E1899");
    refusal("w.scaled(s, w) ⋅ x", "E1900");
    refusal("w.scaled(s, q) ⋅ x", "E1901");
    refusal("w.scaled(s) ⋅ t", "E1902");
    refusal("w.scaled(s) ⋅ p.transpose()", "E1903");
}

#[test]
fn scaled_literal_groups_must_divide_the_weight_columns() {
    let source = "functio g(ti8[2, 3] w, tf32[2, 2] s, tf32[3] x) → tf32[2] {\n    redde w.scaled(s) ⋅ x\n}\n";
    let codes = diagnostic_codes(source);
    assert!(codes.contains(&"E1904".to_owned()), "{codes:?}");
}

#[test]
fn scaled_zero_groups_are_refused() {
    let source = "functio g(ti8[2, 4] w, tf32[2, 0] s, tf32[4] x) → tf32[2] {\n    redde w.scaled(s) ⋅ x\n}\n";
    let codes = diagnostic_codes(source);
    assert!(codes.contains(&"E1898".to_owned()), "{codes:?}");
}
