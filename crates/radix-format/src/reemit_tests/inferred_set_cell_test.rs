//! Inferred set-cell bracket literals: bare `[..]` and `_ [..]` round-trip through `radix-format`.
//! Ruling 0ee37320e0; residual item 222376cb.

use radix_module::driver::{Config, Session};

const BARE_LITERAL: &str = "+++\nlocale = \"en\"\n+++\n\nmain {\n    let set<signed> s ← [1, 2, 2]\n    print s.length()\n}\n";
const HOLE_LITERAL: &str = "+++\nlocale = \"en\"\n+++\n\nmain {\n    let set<signed> s ← _ [1, 2]\n    print s.length()\n}\n";

fn emit_en(source: &str) -> String {
    let pack = radix_module::locale::LocalePack::from_toml_path(
        radix_module::locale::workspace_locale_pack_path("en"),
    )
    .unwrap_or_else(|error| panic!("installed en pack loads: {error:?}"));
    let session = Session::new(
        Config::default()
            .with_resolved_locale_pack(pack.clone())
            .with_dev_locale_root(),
    );
    let result = crate::reemit_faber(&session, &pack, "set-format.fab", source);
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

#[test]
fn inferred_set_cell_bare_literal_round_trips_through_faber_format() {
    let first = emit_en(BARE_LITERAL);
    assert!(
        first.contains("[1, 2, 2]"),
        "bare set literal must print bare:\n{first}"
    );
    assert_eq!(
        emit_en(&first),
        first,
        "bare set literal format is not idempotent"
    );
}

#[test]
fn inferred_set_cell_hole_literal_round_trips_through_faber_format() {
    let first = emit_en(HOLE_LITERAL);
    assert!(
        first.contains("_ [1, 2]"),
        "hole set literal must print the hole:\n{first}"
    );
    assert_eq!(
        emit_en(&first),
        first,
        "hole set literal format is not idempotent"
    );
}
