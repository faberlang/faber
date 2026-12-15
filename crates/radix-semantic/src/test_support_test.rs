use crate::test_support::analyze_ok_la;

// Destructuring and output keywords exercise pack-aware parsing, not merely loading the pack.
#[test]
fn la_helpers_read_latin() {
    let unit = analyze_ok_la(
        "incipit {\n    sit [caput, ceteri cauda] \u{2190} [1, 2, 3, 4, 5]\n    nota caput\n    nota cauda\n}\n",
    );
    assert!(unit.is_ok(), "diagnostics: {:?}", unit.diagnostics);
}
