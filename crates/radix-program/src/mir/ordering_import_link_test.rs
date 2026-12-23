use super::*;

fn check_case(relative: &str) {
    let dir = crate::test_support::test_temp_dir("ordering-import-link");
    let src = dir.join("src");
    std::fs::create_dir_all(&src).unwrap();
    std::fs::write(dir.join("faber.toml"), "[package]\nname = \"ordering-import\"\nversion = \"1.0.0\"\nedition = \"balbus\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n\n[build]\nkind = \"bin\"\n").unwrap();
    let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let file = std::fs::read_to_string(root.join(relative)).unwrap();
    let source = file
        .split("+++ faber\n")
        .nth(1)
        .unwrap()
        .split("+++ text stdout")
        .next()
        .unwrap();
    let entry = src.join("main.fab");
    std::fs::write(&entry, format!("+++\nlocale = \"en\"\n+++\n{source}")).unwrap();
    let config = Config::default().with_library_home(root.join("native"));
    with_check_lowered_package_mir(
        &config,
        &entry,
        &crate::test_support::test_mir_seams(),
        |_| (),
    )
    .unwrap_or_else(|errors| panic!("{relative}: {errors:?}"));
}

#[test]
fn imported_ordering_contract_links_corpus_programs() {
    check_case("corpus/reference/keyword/implet/implet-orderable.fab");
    check_case("corpus/behavior/generic-call/imported-ordering-reverse/main.fab");
}

#[test]
fn sibling_ordering_contract_links() {
    let dir = crate::test_support::test_temp_dir("ordering-sibling-link");
    let src = dir.join("src");
    std::fs::create_dir_all(&src).unwrap();
    std::fs::write(dir.join("faber.toml"), "[package]\nname = \"ordering-sibling\"\nversion = \"1.0.0\"\nedition = \"balbus\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n\n[build]\nkind = \"bin\"\n").unwrap();
    std::fs::write(
        src.join("order.fab"),
        r#"+++
locale = "en"
+++
@ public
@ radix contract "ordering"
interface LocalOrder<T> {
    fn compare(T other) → signed
}
"#,
    )
    .unwrap();
    let entry = src.join("main.fab");
    std::fs::write(
        &entry,
        r#"+++
locale = "en"
+++
import from "./order" let { LocalOrder }
class Score implements LocalOrder<Score> {
    mut signed value = 0
    fn compare(Score other) → signed { return self.value - other.value }
}
fn smaller<T implements LocalOrder<T>>(T a, T b) → T {
    if a.compare(b) ≺ 0 then return a
    return b
}
main { print smaller(Score { value = 7 }, Score { value = 2 }).value }
"#,
    )
    .unwrap();
    with_check_lowered_package_mir(
        &Config::default(),
        &entry,
        &crate::test_support::test_mir_seams(),
        |_| (),
    )
    .unwrap_or_else(|errors| panic!("sibling ordering: {errors:?}"));
}
