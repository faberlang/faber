//! Source-to-AIR coverage for the provenance split between an authored π and
//! a written decimal equal to its lexer digits.

use super::lower_program_with_origins;
use crate::air::{AirExpr, AirLiteral, AirSymConst, AirValueId};
use crate::codegen::Target;
use crate::semantic::{self, NumericWidth, PassConfig};
use radix_lexer::{Interner, MathAtom};

const PI_DIGITS: &str = "3.14159265358979323846264338328";

/// Lower with authored float literals kept, returning (AIR, interner).
fn lower_preserving_exact(source: &str) -> (crate::air::AirProgram, Interner) {
    let la_pack = crate::locale::latin_locale_pack();
    let lex = crate::lexer::lex_with_locale_pack(source, &la_pack);
    let mut parse = crate::parser::parse(lex);
    let program = parse.program.expect("parse");
    let mut config = PassConfig::for_target(Target::MirWasm);
    config.locale_pack = Some(la_pack.clone());
    config.fold_literal_floats = false;
    let result = semantic::analyze(&program, &config, &mut parse.interner);
    assert!(result.success(), "semantic analysis failed: {:?}", result.diagnostics);
    let air = lower_program_with_origins(
        result.hir.as_ref().expect("hir"),
        &result.radix_lanes,
        &parse.interner,
        &result.types,
        &result.air_forward_origins,
    )
    .expect("air lowering");
    (air, parse.interner)
}

/// The sole f32 `Materialize` of the function, and the leaf feeding it.
fn sole_f32_materialize(function: &crate::air::AirFunction) -> (AirValueId, &AirExpr, &AirExpr) {
    let materializes: Vec<_> = function
        .body
        .bindings
        .iter()
        .filter(|binding| matches!(binding.expr, AirExpr::Materialize { .. }))
        .collect();
    assert_eq!(materializes.len(), 1, "exactly one Materialize edge");
    let materialize = materializes[0];
    let AirExpr::Materialize { width, value } = materialize.expr else {
        unreachable!()
    };
    assert_eq!(width, NumericWidth::F32, "Materialize keeps float width f32");
    let leaf = function
        .body
        .bindings
        .iter()
        .find(|binding| binding.value == value)
        .expect("Materialize reads a bound leaf");
    (materialize.value, &materialize.expr, &leaf.expr)
}

#[test]
fn air_lower_distinguishes_pi_from_its_written_digits() {
    let (air, interner) = lower_preserving_exact(&format!(
        r#"
@ radix lane "air"
functio authored() → f32 {{
    redde π
}}

@ radix lane "air"
functio written() → f32 {{
    redde {PI_DIGITS}
}}
"#
    ));
    assert_eq!(air.functions.len(), 2);

    let (_authored_result, authored_edge, authored_leaf) = sole_f32_materialize(&air.functions[0]);
    assert!(
        matches!(authored_leaf, AirExpr::Literal(AirLiteral::SymConst(AirSymConst::Pi))),
        "authored π must be SymConst(Pi), got {:?}",
        authored_leaf
    );
    assert!(matches!(authored_edge, AirExpr::Materialize { .. }));

    let (_written_result, written_edge, written_leaf) = sole_f32_materialize(&air.functions[1]);
    let AirExpr::Literal(AirLiteral::ExactDec(text)) = written_leaf else {
        panic!("written digits must stay ExactDec, got {:?}", written_leaf);
    };
    assert_eq!(interner.resolve(*text), PI_DIGITS, "ExactDec keeps its own digits");
    assert!(matches!(written_edge, AirExpr::Materialize { .. }));

    // Both f32 results round the same digits once.
    let written_f32: f32 = PI_DIGITS.parse::<f64>().expect("decimal") as f32;
    assert_eq!(written_f32.to_bits(), (MathAtom::Pi.value() as f32).to_bits());
}
