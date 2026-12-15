//! Source-to-AIR routed contraction coverage.

use super::{AirExpr, lower_program};
use crate::codegen::Target;
use crate::semantic::{self, PassConfig};

#[test]
fn routed_source_validates_and_lowers() {
    let source = "@ radix lane \"air\"\nfunctio f(tf32[2, 2, 3] bank, ti32[2, 3] ids, tf32[2, 3] gates, tf32[2, 3] x) → tf32[2, 2] {\n    redde bank.routed(ids, gates, x)\n}\n";
    let pack = crate::locale::latin_locale_pack();
    let mut parsed = crate::parser::parse(crate::lexer::lex_with_locale_pack(source, &pack));
    let program = parsed.program.expect("parse");
    let mut config = PassConfig::for_target(Target::MirWasm);
    config.locale_pack = Some(pack);
    let result = semantic::analyze(&program, &config, &mut parsed.interner);
    assert!(result.success(), "{:?}", result.diagnostics);
    let air = lower_program(
        result.hir.as_ref().unwrap(),
        &result.radix_lanes,
        &parsed.interner,
        &result.types,
    )
    .unwrap();
    assert!(
        air.functions[0]
            .body
            .bindings
            .iter()
            .any(|b| matches!(&b.expr, AirExpr::RoutedContraction { args, .. } if args.len() == 4))
    );
}
