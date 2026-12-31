//! `faber format` canonicalizes range glyph spacing in type positions while
//! preserving the input reader locale and continuing to accept tight input.

use super::format_test::run_faber_format_stdout;
use std::fs;
use std::path::PathBuf;

const EN_SOURCE: &str = r#"+++
locale = "en"
+++
main {
    let trapping<i32, -2‥3> signed ← 2
    let saturating<u8, 0…255> whole ← 255
    let wrapping<u32, 0‥5> ring ← 4
    let list<signed, size 1…8> items ← [1, 2]
    let list<signed, size 2‥5> window ← [3, 4]
}
"#;

const LA_SOURCE: &str = r#"+++
locale = "la"
+++
incipit {
    sit exactus<i32, -2‥3> signatus ← 2
    sit saturatus<u8, 0…255> integer ← 255
    sit modulus<u32, 0‥5> circulus ← 4
    sit lista<signatus, magnitudo 1…8> res ← [1, 2]
    sit lista<signatus, magnitudo 2‥5> fenestra ← [3, 4]
}
"#;

fn temp_fixture(name: &str, source: &str) -> PathBuf {
    // The process id keeps concurrent test binaries from clobbering one
    // another's fixture in the shared temp directory.
    let stem = name.strip_suffix(".fab").unwrap_or(name);
    let path = std::env::temp_dir().join(format!("{stem}-{}.fab", std::process::id()));
    fs::write(&path, source).expect("write range-spacing fixture");
    path
}

fn assert_range_types_are_padded(name: &str, source: &str, expected: &[&str]) {
    let fixture = temp_fixture(name, source);
    // The input intentionally uses tight ranges. Successful format proves it
    // still parses, and the output is parsed again on the idempotence pass.
    let once = run_faber_format_stdout(&fixture);
    for form in expected {
        assert!(
            once.contains(form),
            "formatted output must contain `{form}`:\n{once}"
        );
    }
    fs::write(&fixture, &once).expect("rewrite formatted range fixture");
    let twice = run_faber_format_stdout(&fixture);
    let _ = fs::remove_file(&fixture);
    assert_eq!(once, twice, "format(format(x)) must equal format(x)");
}

#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn format_pads_policy_and_list_ranges_in_english() {
    assert_range_types_are_padded(
        "faber-type-range-spacing-en.fab",
        EN_SOURCE,
        &[
            "trapping<i32, -2 ‥ 3>",
            "saturating<u8, 0 … 255>",
            "wrapping<u32, 0 ‥ 5>",
            "list<signed, size 1 … 8>",
            "list<signed, size 2 ‥ 5>",
        ],
    );
}

#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn format_pads_policy_and_list_ranges_in_latin() {
    assert_range_types_are_padded(
        "faber-type-range-spacing-la.fab",
        LA_SOURCE,
        &[
            "exactus<i32, -2 ‥ 3>",
            "saturatus<u8, 0 … 255>",
            "modulus<u32, 0 ‥ 5>",
            "lista<signatus, magnitudo 1 … 8>",
            "lista<signatus, magnitudo 2 ‥ 5>",
        ],
    );
}
