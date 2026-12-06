use super::*;

#[test]
fn affected_imported_corpus_programs_analyze() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let session = crate::driver::Session::new(english_config().with_target(crate::codegen::Target::MirClif));
    for case in [
        "corpus/behavior/import-declaration/package-loop-guard-linking/main.fab",
        "corpus/behavior/import-declaration/package-loop-guard-linking/guards.fab",
        "corpus/behavior/kernel-carrier/imported-generic-device/main.fab",
        "corpus/behavior/kernel-carrier/imported-generic-device/math.fab",
    ] {
        let path = root.join(case);
        let source = fs::read_to_string(&path).expect("corpus source");
        match super::super::analyze_prepared_program_path(&session, &path, &source) {
            Ok(_) => {}
            Err(errors) => panic!("{case}: {errors:?}"),
        }
    }
}

#[test]
fn affected_single_file_corpus_programs_lower_to_mir() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let session = crate::driver::Session::new(english_config().with_target(crate::codegen::Target::MirClif));
    for case in [
        "corpus/behavior/complex/reject-vector-create-clif/main.fab",
        "corpus/behavior/complex/tensor-byte-encode/main.fab",
        "corpus/behavior/complex/tensor-optional-formatted-reads/main.fab",
        "corpus/behavior/cross-entropy-batch-precision/main.fab",
        "corpus/behavior/device-programs/scan-fault-relay/main.fab",
        "corpus/behavior/kernel-launch/fixed-stride-row-writes-run-per-lane/main.fab",
    ] {
        let path = root.join(case);
        let source = fs::read_to_string(&path).expect("corpus source");
        let unit = super::super::analyze_prepared_program_path(&session, &path, &source)
            .unwrap_or_else(|errors| panic!("{case}: {errors:?}"));
        crate::mir::lower_analyzed_unit(unit.application_view(), crate::mir::MirLoweringOptions::default())
            .unwrap_or_else(|errors| panic!("{case}: {errors:?}"));
    }
}

#[test]
fn ranged_lane_index_accepts_literal_on_either_side() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let path = root.join("corpus/behavior/kernel-launch/fixed-stride-row-writes-run-per-lane/main.fab");
    let source = fs::read_to_string(&path)
        .expect("corpus source")
        .replace("i * 4", "4 * i");
    let session = crate::driver::Session::new(english_config().with_target(crate::codegen::Target::MirClif));
    let unit = super::super::analyze_prepared_program_path(&session, &path, &source)
        .unwrap_or_else(|errors| panic!("{errors:?}"));
    crate::mir::lower_analyzed_unit(unit.application_view(), crate::mir::MirLoweringOptions::default())
        .unwrap_or_else(|errors| panic!("{errors:?}"));
}
