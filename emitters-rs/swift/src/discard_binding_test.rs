//! Discard bindings and ordinary expression statements take different paths.

#[test]
fn swift_leaf_does_not_depend_on_presentation_types() {
    fn check(dir: &std::path::Path) {
        for entry in std::fs::read_dir(dir).expect("read Swift source directory") {
            let path = entry.expect("source entry").path();
            if path.is_dir() {
                check(&path);
            } else if path.extension().is_some_and(|ext| ext == "rs")
                && !path
                    .file_name()
                    .unwrap()
                    .to_string_lossy()
                    .ends_with("_test.rs")
            {
                let text = std::fs::read_to_string(&path).expect("read Swift source");
                for forbidden in [
                    concat!("Hir", "Presentation"),
                    concat!("Hir", "DiscardBinding"),
                ] {
                    assert!(
                        !text.contains(forbidden),
                        "{} references {forbidden}",
                        path.display()
                    );
                }
            }
        }
    }
    check(&std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src"));
}
