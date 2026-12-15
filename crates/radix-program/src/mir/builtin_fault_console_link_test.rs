//! Built-in fault variants must survive a package MIR link that also pulls in
//! Norma console (and therefore frame `status` builtins).
//!
//! Fault families register only when a unit names them; frame types register
//! when a unit needs streams. Those subsets allocate different builtin-number
//! layouts, so an unmapped sibling builtin must not keep its source-local id
//! in the merged package — that used to overwrite the entry's
//! `ConversioFault.OutOfRange` parent metadata with a frame variant and refuse
//! as `enum variant does not belong to enum type` (corpus lean cluster L).

use radix_module::driver::Config;

use super::with_check_lowered_package_mir;

#[test]
fn conversio_fault_out_of_range_links_with_norma_console() {
    let source = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/behavior/conversio-runtime/fault-variant-display-on-clif/main.fab");
    let config = Config::default().with_target(radix_module::codegen::Target::MirClif);
    with_check_lowered_package_mir(
        &config,
        &source,
        &crate::test_support::test_mir_seams(),
        |_lowered| {},
    )
    .unwrap_or_else(|errors| {
        panic!("ConversioFault.OutOfRange with norma:console must link: {errors:?}")
    });
}

#[test]
fn conversion_fault_constructs_and_matches_links_with_norma_console() {
    let source = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(
        "../../corpus/behavior/fault-prelude/conversion-fault-constructs-and-matches-en/main.fab",
    );
    let config = Config::default().with_target(radix_module::codegen::Target::MirClif);
    with_check_lowered_package_mir(
        &config,
        &source,
        &crate::test_support::test_mir_seams(),
        |_lowered| {},
    )
    .unwrap_or_else(|errors| {
        panic!("ConversionFault match/construct with norma:console must link: {errors:?}")
    });
}

#[test]
fn inbound_finish_preserves_outbound_links() {
    let source = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/behavior/ad-serve/inbound-finish-preserves-outbound/main.fab");
    let config = Config::default().with_target(radix_module::codegen::Target::MirClif);
    super::with_interpreted_lowered_package_mir(
        &config,
        &source,
        &crate::test_support::test_mir_seams(),
        |lowered| {
            let result = radix_mir_clif::emit_object(&lowered.validated, &lowered.interner);
            assert!(result.is_ok(), "{:?}", result.err());
        },
    )
    .unwrap_or_else(|errors| panic!("inbound finish must link: {errors:?}"));
}

#[test]
fn imported_field_maps_lower_through_package_mir() {
    for case in ["imported-generic", "selective-nested"] {
        let source = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join(format!("../../corpus/behavior/map-fields/{case}/main.fab"));
        let config = Config::default().with_target(radix_module::codegen::Target::MirClif);
        with_check_lowered_package_mir(
            &config,
            &source,
            &crate::test_support::test_mir_seams(),
            |lowered| {
                radix_mir_clif::emit_object(&lowered.validated, &lowered.interner)
                    .unwrap_or_else(|error| panic!("{case}: {error:?}"));
            },
        )
        .unwrap_or_else(|errors| panic!("{case}: {errors:?}"));
    }
}
