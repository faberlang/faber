//! Driver-to-Rust coverage for checked integer shifts.

use crate::Output;

#[test]
fn checked_shift_corpus_compiles_and_runs_on_rust() {
    let cases = [
        (
            "u64-shift-high-bit-smoke",
            include_str!("../../../corpus/reference/smoke/sinistrata/u64-shift-high-bit.fab"),
            "9223372036854775808\n9223372036854775808\n9223372036854775808\n77\n",
        ),
        (
            "u64-shift-high-bit-behavior",
            include_str!("../../../corpus/behavior/exact-integer/u64-shift-high-bit/main.fab"),
            "9223372036854775808\n9223372036854775808\n9223372036854775808\n77\n",
        ),
        (
            "checked-shift-neighbours",
            include_str!("../../../corpus/behavior/exact-integer/checked-shift-neighbours/main.fab"),
            "9223372036854775808\n2\n0\n73\n74\n71\n-2\n-1\n",
        ),
        (
            "shift-narrow-stores",
            include_str!(
                "../../../corpus/behavior/exact-integer/value-form-sinistrata-and-divisa-in-range-stores-pass/main.fab"
            ),
            "-64\n200\n800000\n",
        ),
        (
            "shift-word-widths",
            include_str!(
                "../../../corpus/behavior/exact-integer/power-and-shift-methods-hold-at-every-word-width/main.fab"
            ),
            "9\n9\n9\n9\n9\n9\n9\n9\n12\n12\n12\n12\n12\n12\n12\n12\n",
        ),
    ];
    for (name, source, expected) in cases {
        let result = crate::program::compile_cli_source(name, source, crate::codegen::Target::HirRust);
        assert!(
            result.diagnostics.iter().all(|d| !d.is_error()),
            "{name}: {:?}",
            result.diagnostics
        );
        let Some(Output::Rust(out)) = result.output else {
            panic!("no Rust output for {name}")
        };
        let binary = crate::backend_smoke::compile_emitted_rust_binary_release(&out.code, name);
        let output = std::process::Command::new(binary)
            .output()
            .expect("run emitted Rust");
        assert!(output.status.success(), "{name}: {}", String::from_utf8_lossy(&output.stderr));
        assert_eq!(String::from_utf8_lossy(&output.stdout), expected, "{name}");
    }
}
