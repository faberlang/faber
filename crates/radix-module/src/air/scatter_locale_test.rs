//! Reader-local scatter admission and canonical AIR identities.

use super::lower_program;
use crate::air::{AirExpr, AirTensorOp, IndexedScatterPolicy};
use crate::codegen::Target;
use crate::driver::{Config, ModuleCompileRequest, Session, compile};
use crate::semantic::{self, PassConfig};

#[test]
fn scatter_reader_policy_admission_and_air() {
    for (locale, head, ret, tensor, via, axis, lane, sum, product, foreign) in [
        ("en", "fn", "return", "tensor", "via", "axis", "lane", "sum", "product", "summa"),
        (
            "la", "functio", "redde", "tensor", "via", "axis", "lane", "summa", "factum", "sum",
        ),
        (
            "ar",
            "دالة",
            "أعد",
            "موتر",
            "عبر",
            "محور",
            "مسار",
            "المجموع",
            "حاصل_الضرب",
            "summa",
        ),
    ] {
        let pack =
            crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(locale)).unwrap();
        let source = |word: &str| {
            format!(
                "@ radix {{ {lane} = \"air\" }}\n{head} update(tf32[2, 3] x, {tensor}<i32, [2]> ids, tf32[2, 2] values) → tf32[2, 3] {{\n {ret} x.scatter<{via} {word}>({axis} 1, ids, values)\n}}"
            )
        };
        let session = Session::new(
            Config::default()
                .with_target(Target::MirClif)
                .with_resolved_locale_pack(pack.clone()),
        );
        for word in [foreign, "bogus"] {
            let rejected = compile(&session, "policy.fab", &source(word), ModuleCompileRequest::default());
            assert!(
                rejected.diagnostics.iter().any(|d| d.code == Some("E1247")),
                "{locale} {word}: {:?}",
                rejected.diagnostics
            );
        }
        for (word, expected) in [
            (sum, IndexedScatterPolicy::Sum),
            (product, IndexedScatterPolicy::Product),
        ] {
            let text = source(word);
            let compiled = compile(&session, "policy.fab", &text, ModuleCompileRequest::default());
            assert!(compiled.output.is_some(), "{locale} {word}: {:?}", compiled.diagnostics);
            let mut parsed = crate::parser::parse(crate::lexer::lex_with_locale_pack(&text, &pack));
            let mut config = PassConfig::for_target(Target::MirWasm);
            config.locale_pack = Some(pack.clone());
            let result = semantic::analyze(parsed.program.as_ref().expect("parse"), &config, &mut parsed.interner);
            assert!(result.success(), "{locale} {word}: {:?}", result.diagnostics);
            let air = lower_program(
                result.hir.as_ref().unwrap(),
                &result.radix_lanes,
                &parsed.interner,
                &result.types,
            )
            .unwrap();
            assert!(air.functions.iter().flat_map(|f| &f.body.bindings).any(|b| matches!(b.expr, AirExpr::TensorOp { op: AirTensorOp::IndexedScatter { policy, .. }, .. } if policy == expected)), "{locale} {word}");
        }
    }
}

#[test]
fn scatter_arabic_gather_neighbour_remains_available() {
    let pack = crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("ar")).unwrap();
    let source = "@ radix { مسار = \"air\" }\nدالة select(tf32[2, 3] x, موتر<i32, [2]> ids) → tf32[2, 2] { أعد x.gather(محور 1, ids) }";
    let mut parsed = crate::parser::parse(crate::lexer::lex_with_locale_pack(source, &pack));
    let mut config = PassConfig::for_target(Target::MirWasm);
    config.locale_pack = Some(pack);
    let result = semantic::analyze(parsed.program.as_ref().expect("parse"), &config, &mut parsed.interner);
    assert!(result.success(), "{:?}", result.diagnostics);
    let air = lower_program(
        result.hir.as_ref().unwrap(),
        &result.radix_lanes,
        &parsed.interner,
        &result.types,
    )
    .unwrap();
    assert!(
        air.functions
            .iter()
            .flat_map(|f| &f.body.bindings)
            .any(|b| matches!(b.expr, AirExpr::TensorOp { op: AirTensorOp::IndexedGather { axis: 1 }, .. }))
    );
}
