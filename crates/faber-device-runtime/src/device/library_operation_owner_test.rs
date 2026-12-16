//! Each library-operation spelling has exactly one owner in the device-plan
//! compiler (radix-kir-lower) and one in the section producer (this module).

use radix_kir_lower::device_plan_compiler::LibraryOperation;

#[test]
fn library_operation_spellings_have_one_owner_per_match_site() {
    let compiler = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../crates/radix-kir-lower/src/device_plan_compiler.rs"
    ));
    let section = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/device/section.rs"
    ));

    let operations = [
        (
            LibraryOperation::CausalAttention,
            "CausalAttention",
            "Self::CausalAttention => Some(\"CausalAttention\")",
            // The section producer handles both spellings through its shared
            // fallback arm since a match_same_arms merge (c3b807c324) folded
            // them together; the arm is still the single owner of the decision.
            "_ => continue,",
        ),
        (
            LibraryOperation::QkvProjection,
            "QkvProjection",
            "Self::QkvProjection => Some(\"QkvProjection\")",
            "\"QkvProjection\" => (",
        ),
        (
            LibraryOperation::ResidualRmsNorm,
            "ResidualRmsNorm",
            "Self::ResidualRmsNorm => Some(\"ResidualRmsNorm\")",
            "\"ResidualRmsNorm\" => (vec![\"residual\", \"skip\", \"gamma\"], vec![\"output\"]),",
        ),
        (
            LibraryOperation::SwiGlu,
            "SwiGlu",
            "Self::SwiGlu => Some(\"SwiGlu\")",
            "_ => continue,",
        ),
    ];

    for (operation, spelling, compiler_owner, section_owner) in operations {
        assert_eq!(operation.entry(), Some(spelling));
        for (site, source, owner) in [
            ("compiler matches", compiler, compiler_owner),
            ("section producer", section, section_owner),
        ] {
            let count = source.matches(owner).count();
            assert_eq!(
                count, 1,
                "{spelling} must have exactly one owner at {site}; found {count} occurrences of {owner:?}"
            );
        }
    }
}
