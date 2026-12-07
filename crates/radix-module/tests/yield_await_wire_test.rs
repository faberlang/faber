//! Yield-await wire witnesses must describe the actual lowering, not authored locals.

use radix_module::driver::{AnalyzeRequest, Config, Session, analyze_source};
use radix_module::hir::artifact::load_fhir_sexp;

#[test]
fn yield_await_wire_accepts_lowering_and_rejects_authored_binding() {
    let source = "functio valor() fiet → numerus { redde 9 }\n\
                  functio flumen() fiet fiunt → numerus {\n\
                      cede exspecta valor()\n\
                      sit numerus x ← exspecta valor()\n\
                      cede x\n\
                      cede x\n\
                  }";
    let session = Session::new(Config::default().with_latin_locale());
    let unit =
        analyze_source(&session, "yield-wire.fab", source, AnalyzeRequest::default()).expect("analyze generator");
    let artifact = radix_module::hir::serialize::from_analyzed(&unit, "hash", "yield-wire.fab");
    let bytes = radix_hir_fhir::encode_sexp(&artifact).unwrap();
    let loaded = load_fhir_sexp(&bytes).expect("load synthetic expansion");
    let latin = radix_module::locale::latin_locale_pack();
    let surface = radix_module::locale::KeywordSurface::new(&latin);
    let output =
        radix_module::codegen::generate_from_analyzed(radix_module::codegen::Target::HirFaber, &loaded, &surface)
            .expect("emit loaded source");
    let radix_module::Output::Faber(output) = output else {
        panic!("expected Faber")
    };
    assert!(output.code.contains("cede exspecta valor()"), "{}", output.code);
    assert!(output.code.contains("cede x"), "{}", output.code);

    let mut forged = artifact;
    let local = forged
        .hir
        .items
        .iter()
        .find_map(|item| {
            let radix_hir::HirItemKind::Function(function) = &item.kind else {
                return None;
            };
            function.body.as_ref()?.statements.iter().find_map(|stmt| {
                let radix_hir::HirStatementKind::Local(local) = &stmt.kind else {
                    return None;
                };
                (forged.interner[local.name.0 as usize] == "x").then_some(local.def_id)
            })
        })
        .expect("authored local");
    forged
        .presentation
        .decls
        .mark(local, radix_hir::HirDefMarkKind::YieldAwait);
    let bytes = radix_hir_fhir::encode_sexp(&forged).unwrap();
    assert!(matches!(
        load_fhir_sexp(&bytes),
        Err(radix_hir_fhir::HirArtifactError::InvalidPresentation { issue: "invalid_yield_await_expansion", .. })
    ));

    // Mimic the synthetic spelling and spans too: the second use must still refuse it.
    let function = forged
        .hir
        .items
        .iter_mut()
        .find_map(|item| {
            let radix_hir::HirItemKind::Function(function) = &mut item.kind else {
                return None;
            };
            let body = function.body.as_mut()?;
            body.statements
                .iter()
                .any(|stmt| {
                    matches!(&stmt.kind,
            radix_hir::HirStatementKind::Local(binding) if binding.def_id == local)
                })
                .then_some(body)
        })
        .unwrap();
    let index = function
        .statements
        .iter()
        .position(|stmt| {
            matches!(&stmt.kind,
        radix_hir::HirStatementKind::Local(binding) if binding.def_id == local)
        })
        .unwrap();
    let radix_hir::HirStatementKind::Local(binding) = &function.statements[index].kind else {
        unreachable!()
    };
    forged.interner[binding.name.0 as usize] = format!("__yield_await_{}", local.0);
    let span = function.statements[index].span;
    function.statements[index + 1].span = span;
    let radix_hir::HirStatementKind::Expr(expr) = &mut function.statements[index + 1].kind else {
        unreachable!()
    };
    expr.span = span;
    let bytes = radix_hir_fhir::encode_sexp(&forged).unwrap();
    assert!(matches!(
        load_fhir_sexp(&bytes),
        Err(radix_hir_fhir::HirArtifactError::InvalidPresentation { issue: "invalid_yield_await_expansion", .. })
    ));
}
