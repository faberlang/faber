//! Imported subsets retain their source coordinate and method identities.

use super::*;
use radix_hir::HirItemKind;
use radix_types::SpaceCardinality;

#[test]
fn imported_space_sets_preserve_provenance() {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("src");
    fs::create_dir(&src).unwrap();
    fs::write(dir.path().join("faber.toml"), "[package]\nname = \"space-sets\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n\n[locale]\nlocale = \"en\"\n").unwrap();
    fs::write(
        src.join("geom.fab"),
        r#"+++ toml
locale = "en"
+++ faber
@ public
space Grid { axis size x ∈ [1, 2] fn value() → size ∴ x }
@ public
space A = Grid { with x ≡ 1 }
@ public
space B = Grid { with x ≡ 2 }
@ public
space Other { axis size x ∈ [1, 2] fn value() → size ∴ x }
"#,
    )
    .unwrap();
    let entry = src.join("main.fab");
    fs::write(
        &entry,
        r#"+++ toml
locale = "en"
+++ faber
import from "./geom" let geom
@ public
space Combined = geom.A ∪ geom.B
@ public
fn member(point<geom.A> p) → bool { return p ∈ geom.B }
@ public
fn narrower() → bool { return geom.A ⊂ geom.Grid }
main {}
"#,
    )
    .unwrap();
    let config = Config::default()
        .with_target(radix_module::codegen::Target::HirFhir)
        .with_locale_pack(
            radix_module::locale::LocalePack::from_toml_path(
                radix_module::locale::workspace_locale_pack_path("en"),
            )
            .unwrap(),
        );
    let package = analyze_package(&config, &entry, &test_seams()).expect("related subsets combine");
    let unit = &package
        .nodes
        .values()
        .find(|node| node.is_entry)
        .unwrap()
        .analysis;
    let combined = unit.hir.items.iter().find(|item| matches!(&item.kind, HirItemKind::Space(space) if unit.interner.resolve(space.name) == "Combined")).unwrap();
    assert_eq!(
        unit.types
            .space_domain(combined.def_id)
            .unwrap()
            .metrics(&unit.types)
            .unwrap()
            .cardinality,
        SpaceCardinality::Exact(2.into())
    );
    fs::write(
        &entry,
        r#"+++ toml
locale = "en"
+++ faber
import from "./geom" let geom
space Bad = geom.A ∪ geom.Other
main {}
"#,
    )
    .unwrap();
    let Err(errors) = analyze_package(&config, &entry, &test_seams()) else {
        panic!("unrelated axes must be rejected")
    };
    assert!(
        errors
            .iter()
            .any(|error| error.diagnostic_id == Some(DiagnosticId::SpaceSetIncompatible)),
        "{errors:?}"
    );
}
