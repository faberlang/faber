//! Pin the current Norma CSV package-MIR refusal to its source slices.

use super::*;
use radix_mir_interpreter::BufferHost;

#[test]
fn package_mir_norma_csv_reports_slice_refusal() {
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
}
"#,
    )
    .unwrap();
    let library_home = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../lib");
    let config = Config::default().with_library_home(library_home);
    let mut host = BufferHost::default();
    let diagnostics = run_package_mir(
        &config,
        &entry,
        &crate::test_support::test_mir_seams(),
        &mut host,
    )
    .expect_err("CSV slices currently fail MIR validation");
    assert_eq!(diagnostics.len(), 2, "{diagnostics:?}");
    for (diagnostic, line) in diagnostics.iter().zip([18, 20]) {
        assert_eq!(diagnostic.code.as_deref(), Some("E0470"));
        assert!(diagnostic.args.iter().any(|arg| arg.name == "issue"
            && arg.value == "invalid_mir_textus_index_range_bounds_are_not_numerus"));
        assert!(diagnostic.file.ends_with("norma/src/csv.fab"));
        assert_eq!(diagnostic.line, Some(line));
    }
    assert!(host.stdout_lines.is_empty());
}

#[test]
fn package_mir_text_slice_length_bounds_refusal() {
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
    for (slice, refused) in [
        ("row[row.length() - 1 ‥ row.length()]", true),
        ("row[0 ‥ row.length() - 1]", true),
        ("row[0 ‥ 1]", false),
    ] {
        fs::write(
            &entry,
            format!("+++\nlocale = \"en\"\n+++\nmain {{\n    let string row ← \"ab\"\n    print {slice}\n}}\n"),
        )
        .unwrap();
        let mut host = BufferHost::default();
        let result = run_package_mir(
            &config,
            &entry,
            &crate::test_support::test_mir_seams(),
            &mut host,
        );
        if refused {
            let diagnostics = result.expect_err(slice);
            assert_eq!(diagnostics.len(), 1, "{diagnostics:?}");
            assert_eq!(diagnostics[0].code.as_deref(), Some("E0470"));
            assert!(diagnostics[0].args.iter().any(|arg| arg.name == "issue"
                && arg.value == "invalid_mir_textus_index_range_bounds_are_not_numerus"));
            assert!(host.stdout_lines.is_empty());
        } else {
            result.expect(slice);
            assert_eq!(host.stdout_lines, ["a"]);
        }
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
    assert_eq!(host.stdout_lines, ["ab", ""]);
}
