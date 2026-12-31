//! design note–design note emission pins: `itera ex … apud` over a list/tabula and
//! composite `iuncta` keys on the HIR backends (Rust, Go, TypeScript) and
//! the Faber re-emitter. Behavior is proven by the corpus goldens
//! (`itera/apud-lista`, `itera/apud-tabula`, `tabula/composite-key`); these
//! pins name the carrier each backend must use.

use crate::codegen::Target;
use crate::driver::{Config, ModuleCompileRequest, Session, compile};
use crate::reemit_faber;

const COMPOSITE: &str = r#"
incipit {
    varia tabula<iuncta<textus, numerus>, numerus> sales ← vacua
    sit textus east ← "east"
    sales[[east, 2024]] ← 5
    sales[[east, 2025]] ← 9
    nota sales[[east, 2024]]
    itera ex sales apud [regio, annus] sit v {
        nota regio, annus, v
    }
}"#;

const LISTA: &str = r#"
incipit {
    sit lista<textus> xs ← ["a", "b"]
    itera ex xs apud [i] sit x {
        nota i, x
    }
}"#;

fn emit(target: Target, source: &str) -> String {
    let session = Session::new(Config::default().with_latin_locale().with_target(target));
    let result = compile(
        &session,
        "apud.fab",
        source,
        ModuleCompileRequest::default(),
    );
    assert!(result.success(), "{:?}", result.diagnostics);
    match result.output {
        Some(radix_module::Output::Rust(output)) => output.code,
        Some(radix_module::Output::Go(output)) => output.code,
        Some(radix_module::Output::TypeScript(output)) => output.code,
        _ => panic!("expected HIR backend output"),
    }
}

#[test]
fn faber_reemit_keeps_the_bracket_list_key() {
    let session = Session::new(Config::default().with_latin_locale().with_dev_locale_root());
    let pack = crate::locale::latin_locale_pack();
    let result = reemit_faber(&session, &pack, "apud.fab", COMPOSITE);
    assert!(result.success(), "{:?}", result.diagnostics);
    let code = result.output.expect("re-emit output").code;
    assert!(code.contains("sales[[east, 2024]]"), "{code}");
    assert!(!code.contains("iuncta<textus, numerus> ["), "{code}");
}
