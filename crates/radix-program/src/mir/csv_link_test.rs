//! Exercise Norma CSV package linking and length-derived windows.

use super::*;
use radix_mir_interpreter::BufferHost;

#[test]
fn package_mir_norma_csv_links_and_executes() {
    let dir = crate::test_support::test_temp_dir("norma-csv-link");
    let src = dir.join("pkg/src");
    fs::create_dir_all(&src).unwrap();
    fs::write(
        dir.join("pkg/faber.toml"),
        r#"
[package]
name = "csv-link"
version = "1.0.0"
edition = "balbus"

[paths]
source = "src"
entry = "main.fab"

[build]
kind = "bin"

[locale]
locale = "en"
"#,
    )
    .unwrap();
    let entry = src.join("main.fab");
    fs::write(
        &entry,
        r#"+++
locale = "en"
+++

import from "norma:csv"

main {
    let list<list<string>> grid ← csv.parse("a,b\n")
    print grid.length()
    print csv.stringify(grid)
    print csv.stringify(csv.parse("a,b\r\n"))
}
"#,
    )
    .unwrap();
    let library_home = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../lib");
    let config = Config::default().with_library_home(library_home);
    let mut host = BufferHost::default();
    run_package_mir(
        &config,
        &entry,
        &crate::test_support::test_mir_seams(),
        &mut host,
    )
    .expect("CSV should link and execute");
    assert_eq!(host.stdout_lines, ["2", "a,b\n", "a,b\n"]);
}

#[test]
fn package_mir_text_slice_length_bounds() {
    let dir = crate::test_support::test_temp_dir("text-slice-length-bounds");
    let src = dir.join("src");
    fs::create_dir_all(&src).unwrap();
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "text-slice-bounds"
version = "1.0.0"
edition = "balbus"
[paths]
source = "src"
entry = "main.fab"
[build]
kind = "bin"
[locale]
locale = "en"
"#,
    )
    .unwrap();
    let entry = src.join("main.fab");
    let config = Config::default();
    for (slice, expected) in [
        ("row[row.length() - 1 ‥ row.length()]", "b"),
        ("row[0 ‥ row.length() - 1]", "a"),
        ("row[0 ‥ 1]", "a"),
    ] {
        fs::write(
            &entry,
            format!("+++\nlocale = \"en\"\n+++\nmain {{\n    let string row ← \"ab\"\n    print {slice}\n}}\n"),
        )
        .unwrap();
        let mut host = BufferHost::default();
        run_package_mir(
            &config,
            &entry,
            &crate::test_support::test_mir_seams(),
            &mut host,
        )
        .expect(slice);
        assert_eq!(host.stdout_lines, [expected]);
    }
}

#[test]
fn package_mir_text_slice_direct_length_bounds() {
    let dir = crate::test_support::test_temp_dir("text-slice-direct-length");
    let src = dir.join("src");
    fs::create_dir_all(&src).unwrap();
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "text-slice-direct-length"
version = "1.0.0"
edition = "balbus"
[paths]
source = "src"
entry = "main.fab"
[build]
kind = "bin"
[locale]
locale = "en"
"#,
    )
    .unwrap();
    let entry = src.join("main.fab");
    fs::write(
        &entry,
        r#"+++
locale = "en"
+++
main {
    let string row ← "ab"
    print row[0 ‥ row.length()]
    print row[row.length() ‥ row.length()]
    let list<int> values ← [10, 20, 30]
    print values[0 ‥ values.length() - 1].length()
}
"#,
    )
    .unwrap();
    let mut host = BufferHost::default();
    run_package_mir(
        &Config::default(),
        &entry,
        &crate::test_support::test_mir_seams(),
        &mut host,
    )
    .expect("direct length bounds should link and execute");
    assert_eq!(host.stdout_lines, ["ab", "", "2"]);
}

#[test]
fn package_mir_text_slice_wide_bound_out_of_range() {
    let dir = crate::test_support::test_temp_dir("text-slice-wide-bound");
    let src = dir.join("src");
    fs::create_dir_all(&src).unwrap();
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "text-slice-wide-bound"
version = "1.0.0"
edition = "balbus"
[paths]
source = "src"
entry = "main.fab"
[build]
kind = "bin"
[locale]
locale = "en"
"#,
    )
    .unwrap();
    let entry = src.join("main.fab");
    fs::write(
        &entry,
        r#"+++
locale = "en"
+++
main {
    let string row ← "ab"
    print row[0 ‥ row.length() + 9223372036854775807]
}
"#,
    )
    .unwrap();
    let mut host = BufferHost::default();
    let diagnostics = run_package_mir(
        &Config::default(),
        &entry,
        &crate::test_support::test_mir_seams(),
        &mut host,
    )
    .expect_err("a wide endpoint must not wrap into the index domain");
    assert_eq!(diagnostics.len(), 1, "{diagnostics:?}");
    assert_eq!(diagnostics[0].code.as_deref(), Some("E0470"));
    assert!(
        diagnostics[0]
            .args
            .iter()
            .any(|arg| arg.name == "exit_status" && arg.value == "65")
    );
    assert!(host.stdout_lines.is_empty());
}
