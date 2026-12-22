//! Inferred set-cell bracket literals: bare `[..]` and `_ [..]` build the set.
//! Ruling 0ee37320e0; residual item 222376cb.

use super::compile;
use crate::codegen::Target;
use crate::diagnostics::DiagnosticId;
use crate::driver::{Config, ModuleCompileRequest, Session};
use crate::test_support::{assert_compile_fails_with_id, test_session};

const BARE_LITERAL: &str =
    "+++\nlocale = \"en\"\n+++\n\nmain {\n    let set<signed> s ← [1, 2, 2]\n    print s.length()\n}\n";
const HOLE_LITERAL: &str =
    "+++\nlocale = \"en\"\n+++\n\nmain {\n    let set<signed> s ← _ [1, 2]\n    print s.length()\n}\n";

#[cfg(all(feature = "mir-clif", feature = "private-tests"))]
#[test]
fn inferred_set_cell_bare_literal_runs_on_clif_jit() {
    use crate::mir::clif_harness_test::{ClifRunRequest, run_source_clif_jit};
    let out = run_source_clif_jit(&ClifRunRequest::new("set-bare-run.fab", BARE_LITERAL));
    assert_eq!(out.assert_ok(), &["2"], "duplicates must collapse into the set");
}

#[test]
fn inferred_set_cell_element_type_mismatch_is_named() {
    let session = test_session(Target::HirRust);
    let source = "+++\nlocale = \"en\"\n+++\n\nmain {\n    let set<signed> s ← [\"a\"]\n    print s.length()\n}\n";
    assert_compile_fails_with_id(&session, "set-mismatch.fab", source, DiagnosticId::ExpressionTypeMismatch);
}

#[cfg(feature = "hir-faber")]
fn emit_en(source: &str) -> String {
    let pack = crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
        .unwrap_or_else(|error| panic!("installed en pack loads: {error:?}"));
    let session = Session::new(
        Config::default()
            .with_resolved_locale_pack(pack.clone())
            .with_dev_locale_root(),
    );
    let result = crate::driver::reemit_faber(&session, &pack, "set-format.fab", source);
    assert!(
        result.success(),
        "format must succeed: {:?}",
        result
            .diagnostics
            .iter()
            .map(|diagnostic| diagnostic.diagnostic_id)
            .collect::<Vec<_>>()
    );
    result.output.expect("re-emitted program").code
}

#[cfg(feature = "hir-faber")]
#[test]
fn inferred_set_cell_bare_literal_round_trips_through_faber_format() {
    let first = emit_en(BARE_LITERAL);
    assert!(first.contains("[1, 2, 2]"), "bare set literal must print bare:\n{first}");
    assert_eq!(emit_en(&first), first, "bare set literal format is not idempotent");
}

#[cfg(feature = "hir-faber")]
#[test]
fn inferred_set_cell_hole_literal_round_trips_through_faber_format() {
    let first = emit_en(HOLE_LITERAL);
    assert!(first.contains("_ [1, 2]"), "hole set literal must print the hole:\n{first}");
    assert_eq!(emit_en(&first), first, "hole set literal format is not idempotent");
}
