use super::*;

#[test]
fn assemble_crate_inserts_modules_after_leading_inner_attributes() {
    let entry = "// header\n#![allow(dead_code)]\n\nfn main() {}\n";
    let mut tree = ModuleNode::default();
    tree.insert(
        &["math".to_owned()],
        "pub fn add(a: i64, b: i64) -> i64 { a + b }".to_owned(),
    );
    let assembled = assemble_crate(entry, &tree.render(0));
    let attr_pos = assembled.find("#![allow(dead_code)]").unwrap();
    let mod_pos = assembled.find("pub mod math {").unwrap();
    let main_pos = assembled.find("fn main()").unwrap();
    assert!(attr_pos < mod_pos && mod_pos < main_pos, "{assembled}");
}

#[test]
fn manifest_field_name_policy_parses_build_table() {
    assert_eq!(
        manifest_field_name_policy(None).unwrap(),
        RustFieldNamePolicy::Preserve
    );
    assert_eq!(
        manifest_field_name_policy(Some("[build]\nrust_field_names = \"snake_case\"\n")).unwrap(),
        RustFieldNamePolicy::SnakeCase
    );
    assert!(manifest_field_name_policy(Some("[build]\nrust_field_names = \"bogus\"\n")).is_err());
}

#[test]
fn library_harness_places_crate_allows_before_nested_modules() {
    let mut tree = ModuleNode::default();
    tree.insert(
        &["leaf".to_owned()],
        "pub fn leaf_as_str() -> String { \"fs\".to_string() }".to_owned(),
    );
    let assembled = assemble_crate(LIBRARY_PACKAGE_HARNESS_ENTRY, &tree.render(0));
    let attr_pos = assembled.find("#![allow(").unwrap();
    let mod_pos = assembled.find("pub mod leaf {").unwrap();
    assert!(attr_pos < mod_pos, "{assembled}");
    assert!(assembled.contains("clippy::pedantic"), "{assembled}");
}

#[test]
fn read_confined_file_rejects_parent_escape() {
    let dir = tempfile::tempdir().unwrap();
    let root = fs::canonicalize(dir.path()).unwrap();
    let err = read_confined_file(&root, "../etc/passwd");
    assert!(err.is_err());
}
