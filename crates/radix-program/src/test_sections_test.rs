//! Path helpers and self-import rendering for test-section units.

use crate::test_sections::{
    is_test_section_unit_path, program_path_of_test_unit, self_import_path,
    self_import_source_line, test_section_unit_path,
};
use std::path::Path;

#[test]
fn unit_paths_pair_with_their_file_and_keep_its_directory() {
    let file = Path::new("/pkg/src/dir/metrics.fab");
    let unit = test_section_unit_path(file);
    assert_eq!(unit, Path::new("/pkg/src/dir/metrics.fab::test"));
    assert!(is_test_section_unit_path(&unit));
    assert!(!is_test_section_unit_path(file));
    assert_eq!(program_path_of_test_unit(&unit).as_deref(), Some(file));
    assert_eq!(program_path_of_test_unit(file), None);
    // The parent survives the suffix, so relative imports resolve beside the file.
    assert_eq!(unit.parent(), file.parent());
}

#[test]
fn self_import_path_uses_the_sibling_spelling() {
    assert_eq!(
        self_import_path(Path::new("/pkg/src/metrics.fab")).as_deref(),
        Some("./metrics")
    );
    assert_eq!(
        self_import_path(Path::new("metrics.fab")).as_deref(),
        Some("./metrics")
    );
    assert_eq!(
        self_import_path(Path::new("/pkg/src/main.fab")).as_deref(),
        Some("./main")
    );
}

#[test]
fn self_import_renders_canonical_latin_without_a_pack() {
    let line = self_import_source_line(
        "./metrics",
        &["clamp".to_owned(), "double".to_owned()],
        None,
    )
    .expect("public names make an import");
    assert_eq!(line, "importa ex \"./metrics\" sit { clamp, double }");
}

#[test]
fn self_import_renders_the_reader_pack_spelling() {
    let pack = crate::test_support::test_locale_pack(Path::new("/pkg"), Some("en"))
        .expect("load the workspace en pack")
        .expect("english pack is present");
    let line = self_import_source_line(
        "./metrics",
        &["clamp".to_owned(), "double".to_owned()],
        Some(&pack),
    )
    .expect("public names make an import");
    assert_eq!(line, "import from \"./metrics\" let { clamp, double }");
}

#[test]
fn no_public_names_render_no_import() {
    assert!(self_import_source_line("./metrics", &[], None).is_none());
}

#[test]
fn safe_test_section_source_avoids_colons_and_collisions() {
    use std::collections::BTreeSet;
    let mut used = BTreeSet::new();
    used.insert("src/metrics.fab".to_owned());

    let first = crate::test_sections::safe_test_section_source("src/metrics.fab", &used);
    assert_eq!(first, "src/metrics.__test__.fab");
    assert!(!first.contains(':'));
    used.insert(first);

    let second = crate::test_sections::safe_test_section_source("src/metrics.fab", &used);
    assert_eq!(second, "src/metrics.__test__-2.fab");
    used.insert(second);

    let third = crate::test_sections::safe_test_section_source("src/metrics.fab", &used);
    assert_eq!(third, "src/metrics.__test__-3.fab");

    let bare = crate::test_sections::safe_test_section_source("main.fab", &BTreeSet::new());
    assert_eq!(bare, "main.__test__.fab");

    let dotted =
        crate::test_sections::safe_test_section_source("src/math.v2.fab", &BTreeSet::new());
    assert_eq!(dotted, "src/math.v2.__test__.fab");

    let other = crate::test_sections::safe_test_section_source("src/unit", &BTreeSet::new());
    assert_eq!(other, "src/unit.__test__");

    let mut test_only_used = BTreeSet::new();
    assert_eq!(
        crate::test_sections::safe_unique_test_source("src/only.fab", &test_only_used),
        "src/only.fab"
    );
    test_only_used.insert("src/only.fab".to_owned());
    assert_eq!(
        crate::test_sections::safe_unique_test_source("src/only.fab", &test_only_used),
        "src/only.__test__.fab"
    );
}
