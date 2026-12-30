//! Grouped extremum fallback through source analysis and device construction.

use radix_hir::LibraryRegistry;
use radix_kir::{Determinism, KernelTier, ScalarType};
use radix_kir_lower::CollectionKernelPlan;
use radix_kir_lower::LowerError;
use radix_kir_lower::device_program::{DeviceProgramBuildOptions, DeviceProgramLifetime};
use radix_kir_lower::grid_recipe::{GridOperands, grid_operands, lower_grid_kernel};
#[path = "common/cpu_scan_extrema.rs"]
mod cpu_scan_extrema;
#[path = "common/main_without_prints.rs"]
mod main_without_prints;
use radix_mir_lower::lower::{MirLoweringOptions, lower_analyzed_unit};
use radix_runtime_contract::display_tokens::DisplayTokens;
use radix_semantic::analyzed_application::{AnalysisStamp, AnalyzedModuleApplicationView};
use radix_semantic::capability::FunctionProvenanceTable;
use radix_semantic::locale::{LocalePack, workspace_locale_pack_path};
use radix_semantic::{FunctionFactTable, PassConfig, QualifiedIdentityTable, ResolvedUseIndex};
use radix_target::Target as CodegenTarget;
use std::collections::BTreeMap;
use std::path::Path;

/// The `+++ faber` section of a corpus case, stripped of Norma console prints
/// for the single-module lowering harness.
fn case_source(case: &str) -> String {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus")
        .join(case);
    let text = std::fs::read_to_string(&path).unwrap_or_else(|error| panic!("{case}: {error}"));
    main_without_prints::body(&text)
}

/// Parse and analyze the case's `+++ faber` section with its locale pack.
fn analyzed(
    case: &str,
    source: &str,
    locale: &str,
) -> (radix_semantic::SemanticResult, radix_lexer::Interner) {
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path(locale)).expect("locale pack");
    let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(source, &pack));
    assert!(
        parsed.errors.is_empty(),
        "{case}: source parse failed: {:?}",
        parsed.errors
    );
    let mut config = PassConfig::for_target(CodegenTarget::MirClif);
    config.locale_pack = Some(pack);
    let program = parsed.program.as_ref().expect("parsed source");
    let analysis = radix_semantic::analyze(program, &config, &mut parsed.interner);
    (analysis, parsed.interner)
}

/// The grid operands read from the named source kernel,
/// through parse, semantic analysis, MIR lowering, and device construction.
fn grid_operands_of(
    case: &str,
    source: &str,
    entry: &str,
) -> Result<(GridOperands, CollectionKernelPlan), LowerError> {
    let (analysis, interner) = analyzed(case, source, "en");
    assert!(
        analysis.success(),
        "{case}: semantic analysis failed: {:?}",
        analysis.diagnostics
    );
    let hir = analysis.hir.as_ref().expect("analyzed HIR");
    let libraries = LibraryRegistry::default();
    let function_facts = FunctionFactTable::default();
    let resolved_uses = ResolvedUseIndex::default();
    let qualified_identities = QualifiedIdentityTable::default();
    let provenance = FunctionProvenanceTable::default();
    let display_tokens = DisplayTokens::latin();
    let view = AnalyzedModuleApplicationView {
        stamp: AnalysisStamp::from_persisted(1),
        hir,
        types: &analysis.types,
        shape_obligations: &analysis.shape_obligations,
        kernel_requirements: &analysis.kernel_requirements,
        kernel_eligibility: &analysis.kernel_eligibility,
        tensor_edge_policies: &analysis.tensor_edge_policies,
        resolver: &analysis.resolver,
        annotation_contracts: &analysis.annotation_contracts,
        libraries: &libraries,
        function_facts: &function_facts,
        resolved_uses: &resolved_uses,
        qualified_identities: &qualified_identities,
        package_import_identities: None,
        provenance: &provenance,
        radix_lanes: &analysis.radix_lanes,
        gpu_builtins: &analysis.gpu_builtins,
        cli_program: None,
        display_tokens: &display_tokens,
        interner: &interner,
    };
    let lowered = lower_analyzed_unit(view, MirLoweringOptions::default())
        .unwrap_or_else(|errors| panic!("{case}: MIR lowering failed: {errors:?}"));
    let (device_program, _, emissions) =
        radix_kir_lower::device_program::build_device_program_with_emissions(
            &lowered.validated,
            &lowered.interner,
            &lowered.companions,
            None,
            DeviceProgramLifetime::SingleRun,
            &lowered.device_function_metadata,
            &DeviceProgramBuildOptions::default(),
            None,
        )
        .unwrap_or_else(|error| panic!("{case}: device program failed: {error:?}"));
    let emissions: BTreeMap<&str, &radix_kir_lower::KernelEmission> = device_program
        .kernels
        .iter()
        .zip(&emissions)
        .map(|(unit, emission)| (unit.entry.as_str(), emission))
        .collect();
    let grids: Vec<_> = device_program
        .kernels
        .iter()
        .filter(|unit| {
            matches!(unit.plan, CollectionKernelPlan::GridReduce { .. })
                && lowered
                    .validated
                    .program()
                    .functions
                    .iter()
                    .any(|function| {
                        function.id == unit.function
                            && function
                                .name
                                .is_some_and(|name| lowered.interner.resolve(name) == entry)
                    })
        })
        .collect();
    let [unit] = grids.as_slice() else {
        panic!(
            "{case}: one grid kernel expected, found {}; entries: {:?}",
            grids.len(),
            device_program
                .kernels
                .iter()
                .map(|unit| (&unit.entry, &unit.plan))
                .collect::<Vec<_>>()
        );
    };
    let emission = emissions
        .get(unit.entry.as_str())
        .unwrap_or_else(|| panic!("{case}: no emitted body for `{}`", unit.entry));
    let operands = grid_operands(
        emission,
        &unit.plan,
        &lowered.validated.program().functions,
        lowered.validated.validation(),
    )?;
    Ok((operands, unit.plan.clone()))
}

#[test]
fn grouped_extremum_source_reaches_cpu_kir_with_its_empty_fallback() {
    let case =
        "behavior/device-programs/grouped-extrema-use-fallback-only-for-empty-buckets/main.fab";
    for (name, fallback, expected) in [
        ("largest", 99.0, [-2.0_f32, -4.0, 99.0]),
        ("smallest", -99.0, [-3.0_f32, -5.0, -99.0]),
    ] {
        let (operands, _) =
            grid_operands_of(case, &case_source(case), name).expect("source grid operands");
        assert_eq!(operands.group_empty, Some(fallback));
        assert_eq!((operands.source, operands.output), (Some(0), 1));
        let elems = BTreeMap::from([
            (operands.source.expect("source binding"), ScalarType::F32),
            (operands.output, ScalarType::F32),
        ]);
        let programs = lower_grid_kernel(
            name,
            &operands,
            &elems,
            &radix_kir::Target::cranelift(),
            KernelTier::Default,
            Determinism::Bounded,
        )
        .expect("CPU grid lowering");
        assert_eq!(programs.len(), 1);
        assert_eq!(
            cpu_scan_extrema::run_cpu(&programs[0], &[-2.0, -5.0, -3.0, -4.0], 3),
            expected.map(f32::to_bits)
        );
    }
}

#[test]
fn grouped_integer_extremum_lowers_and_runs_on_cpu_kir() {
    let case =
        "behavior/device-programs/grouped-extrema-use-fallback-only-for-empty-buckets/main.fab";
    let source = case_source(case)
        .replace("tensor<f32, [4]>", "tensor<i32, [4]>")
        .replace("tensor<f32, [3]>", "tensor<i32, [3]>")
        .replace("coalesce each 99.0", "coalesce each 99")
        .replace("coalesce each -99.0", "coalesce each -99")
        .replace("[-2.0, -5.0, -3.0, -4.0]", "[-2, -5, -3, -4]");
    for (name, fallback, expected) in [
        ("largest", 99.0, [-2_i32, -4, 99]),
        ("smallest", -99.0, [-3_i32, -5, -99]),
    ] {
        let (operands, _) =
            grid_operands_of(case, &source, name).expect("integer source grid operands");
        assert_eq!(operands.group_empty, Some(fallback));
        let elems = BTreeMap::from([
            (operands.source.expect("source binding"), ScalarType::I32),
            (operands.output, ScalarType::I32),
        ]);
        let programs = lower_grid_kernel(
            name,
            &operands,
            &elems,
            &radix_kir::Target::cranelift(),
            KernelTier::Default,
            Determinism::Bounded,
        )
        .expect("CPU grid lowering");
        assert_eq!(programs.len(), 1);
        // The CPU lane entry moves raw bytes: the i32 cells enter as their
        // bit patterns and leave the same way.
        let input: Vec<f32> = [-2_i32, -5, -3, -4]
            .iter()
            .map(|value| f32::from_bits(*value as u32))
            .collect();
        assert_eq!(
            cpu_scan_extrema::run_cpu(&programs[0], &input, 3),
            expected.map(|value| value as u32)
        );
    }
    // A GPU target keeps its refusal: an integer extremum's `coalesce`
    // constant is never the fold identity its GPU form requires.
    let (operands, _) = grid_operands_of(case, &source, "largest").unwrap();
    let elems = BTreeMap::from([
        (operands.source.expect("source binding"), ScalarType::I32),
        (operands.output, ScalarType::I32),
    ]);
    let error = lower_grid_kernel(
        "largest",
        &operands,
        &elems,
        &radix_kir::Target::metal(),
        KernelTier::Default,
        Determinism::Bounded,
    )
    .expect_err("the GPU integer-extremum refusal remains");
    assert!(
        matches!(error, LowerError::NotYet { recipe } if recipe
            == "a grouped grid extremum with another empty-bucket value"),
        "{error:?}"
    );
}

#[test]
fn grouped_extremum_inexact_fallback_constant_stays_a_named_refusal() {
    let case =
        "behavior/device-programs/grouped-extrema-use-fallback-only-for-empty-buckets/main.fab";
    // An `i64` fallback beyond the `f64` carrier's exact range is refused by
    // name rather than silently rounded into the fold.
    let oversized = case_source(case)
        .replace("tensor<f32, [4]>", "tensor<i64, [4]>")
        .replace("tensor<f32, [3]>", "tensor<i64, [3]>")
        .replace("coalesce each 99.0", "coalesce each 9223372036854775807")
        .replace("coalesce each -99.0", "coalesce each -99")
        .replace("[-2.0, -5.0, -3.0, -4.0]", "[-2, -5, -3, -4]");
    let error = grid_operands_of(case, &oversized, "largest")
        .expect_err("an inexact fallback constant must not be baked");
    assert!(
        matches!(
            error,
            LowerError::NotYet {
                recipe: "a grouped grid extremum with a non-constant empty-bucket value"
            }
        ),
        "{error:?}"
    );
}

#[test]
fn grouped_extremum_runtime_fallback_stays_a_named_refusal() {
    let case =
        "behavior/device-programs/grouped-extrema-use-fallback-only-for-empty-buckets/main.fab";
    let source = case_source(case)
        .replace(
            "fn largest(tensor<f32, [4]> values)",
            "fn largest(tensor<f32, [4]> values, f32 fallback)",
        )
        .replace("coalesce each 99.0", "coalesce each fallback")
        .replace("largest(values)", "largest(values, 99.0)");
    let error = grid_operands_of(case, &source, "largest")
        .expect_err("dynamic fallback must not be baked into KIR");
    assert!(
        matches!(
            error,
            LowerError::NotYet {
                recipe: "a grouped grid extremum with a non-constant empty-bucket value"
            }
        ),
        "{error:?}"
    );
}

#[test]
fn grouped_reductions_copy_to_mutable_output_through_cpu_kir() {
    let case = "behavior/device-programs/a-grouped-reduction-copies-into-a-mut-output/main.fab";
    let values: Vec<f32> = (0..12).map(|i| ((i * 7 + 3) % 11) as f32 * 0.5).collect();
    for (name, expected) in [
        ("largest", [1.5_f32, 5.0, 3.0, -1.0]),
        ("totals", [3.0_f32, 17.0, 9.0, 0.0]),
    ] {
        let (operands, _) =
            grid_operands_of(case, &case_source(case), name).expect("copy-into operands");
        assert_eq!((operands.source, operands.output), (Some(0), 1));
        let elems = BTreeMap::from([
            (operands.source.expect("source binding"), ScalarType::F32),
            (operands.output, ScalarType::F32),
        ]);
        let programs = lower_grid_kernel(
            name,
            &operands,
            &elems,
            &radix_kir::Target::cranelift(),
            KernelTier::Default,
            Determinism::Bounded,
        )
        .expect("CPU grid lowering");
        assert_eq!(programs.len(), 1);
        if name == "totals" {
            // The source tensor can alias the destination. The exact sum must finish
            // all bucket reads before any stage writes the mutable output.
            assert_eq!(programs[0].stages.len(), 2);
            let first = programs[0].stages[0].kernel().expect("exact stage");
            assert!(!first.params.iter().any(|param| matches!(
                param,
                radix_kir::Param::Buffer { name, .. } if name == "b1"
            )));
        }
        assert_eq!(
            cpu_scan_extrema::run_cpu(&programs[0], &values, 4),
            expected.map(f32::to_bits)
        );
    }
}

#[test]
fn grouped_copy_followed_by_another_write_is_not_a_whole_reduction() {
    let case = "behavior/device-programs/a-grouped-reduction-copies-into-a-mut-output/main.fab";
    let source = case_source(case).replace(
        "out ⇇ reduce via max from w at [i] per [i % 3] coalesce each -1.0",
        "out ⇇ reduce via max from w at [i] per [i % 3] coalesce each -1.0\n    out[[0]] ← 42.0",
    );
    let error = grid_operands_of(case, &source, "largest")
        .expect_err("the later write must not be discarded");
    assert!(
        matches!(
            error,
            LowerError::NotYet {
                recipe: "a grid reduction inside a larger kernel body"
            }
        ),
        "{error:?}"
    );
}
#[test]
fn grouped_exact_sum_accepts_a_proven_quotient_key() {
    let case = "behavior/device-programs/a-float-sum-bucket-is-the-exact-sum-rounded-once/main.fab";
    let (operands, _) = grid_operands_of(case, &case_source(case), "halves")
        .expect("quotient key fits the two buckets");
    let elems = BTreeMap::from([
        (operands.source.expect("source binding"), ScalarType::F32),
        (operands.output, ScalarType::F32),
    ]);
    let programs = lower_grid_kernel(
        "halves",
        &operands,
        &elems,
        &radix_kir::Target::cranelift(),
        KernelTier::Default,
        Determinism::Bounded,
    )
    .expect("CPU exact bucket sum");
    assert_eq!(
        cpu_scan_extrema::run_cpu(&programs[0], &[1.0e16, 1.0, -1.0e16, 1.5, 2.0, 2.5], 2),
        [1.0_f32, 6.0].map(f32::to_bits)
    );
}

#[test]
fn returned_quotient_sum_uses_direct_exact_output() {
    let case = "behavior/device-programs/a-float-sum-bucket-is-the-exact-sum-rounded-once/main.fab";
    let source = case_source(case)
        .replace(
            "fn halves(tensor<f32, [6]> w, mut tensor<f32, [2]> out) → void {\n    out ⇇ reduce",
            "fn halves(tensor<f32, [6]> w) → tensor<f32, [2]> {\n    return reduce",
        )
        .replace("    mut tensor<f32, [2]> h ← tf32[2] {}\n", "")
        .replace(
            "    halves(w, mut h)",
            "    let tensor<f32, [2]> h ← halves(w)",
        );
    let (operands, _) = grid_operands_of(case, &source, "halves").unwrap();
    assert!(!operands.cpu_only_group_copy && operands.cpu_only_group_key);
    let elems = BTreeMap::from([
        (operands.source.expect("source binding"), ScalarType::F32),
        (operands.output, ScalarType::F32),
    ]);
    let programs = lower_grid_kernel(
        "halves",
        &operands,
        &elems,
        &radix_kir::Target::cranelift(),
        KernelTier::Default,
        Determinism::Bounded,
    )
    .expect("direct exact sum");
    assert_eq!(programs[0].stages.len(), 1);
    assert_eq!(
        cpu_scan_extrema::run_cpu(&programs[0], &[1.0e16, 1.0, -1.0e16, 1.5, 2.0, 2.5], 2),
        [1.0_f32, 6.0].map(f32::to_bits)
    );
    for target in [
        radix_kir::Target::metal(),
        radix_kir::Target::nvptx_sm80(),
        radix_kir::Target::amdgcn_gfx942(),
    ] {
        assert!(matches!(
            lower_grid_kernel(
                "halves",
                &operands,
                &elems,
                &target,
                KernelTier::Default,
                Determinism::Bounded
            ),
            Err(LowerError::NotYet {
                recipe: "a grouped grid reduction whose key is not proven to land in its bucket"
            })
        ));
    }
}

#[test]
fn returned_identity_sum_keeps_the_staged_high_cardinality_path() {
    let case = "behavior/device-programs/a-returned-grouped-sum-with-many-buckets/main.fab";
    let (operands, _) = grid_operands_of(case, &case_source(case), "totals").unwrap();
    assert!(!operands.declared_body);
    assert!(!operands.cpu_only_group_copy && !operands.cpu_only_group_key);
    let elems = BTreeMap::from([
        (operands.source.expect("source binding"), ScalarType::F32),
        (operands.output, ScalarType::F32),
    ]);
    let programs = lower_grid_kernel(
        "totals",
        &operands,
        &elems,
        &radix_kir::Target::cranelift(),
        KernelTier::Default,
        Determinism::Bounded,
    )
    .expect("previously supported sum");
    assert_eq!(
        programs[0]
            .stages
            .iter()
            .map(|stage| stage.name())
            .collect::<Vec<_>>(),
        ["totals.init", "totals.chunks", "totals.combine"]
    );
    let input: Vec<f32> = (0..32).map(|n| n as f32).collect();
    let expected: Vec<u32> = (0..16).map(|n| ((2 * n + 16) as f32).to_bits()).collect();
    assert_eq!(
        cpu_scan_extrema::run_cpu(&programs[0], &input, 16),
        expected
    );
}

#[test]
fn newly_admitted_exact_copy_sum_limits_bucket_rescans() {
    let case = "behavior/device-programs/a-float-sum-bucket-is-the-exact-sum-rounded-once/main.fab";
    for buckets in [8, 9] {
        let source = case_source(case)
            .replace(
                "mut tensor<f32, [2]> out",
                &format!("mut tensor<f32, [{buckets}]> out"),
            )
            .replace(
                "mut tensor<f32, [2]> h",
                &format!("mut tensor<f32, [{buckets}]> h"),
            )
            .replace("tf32[2]", &format!("tf32[{buckets}]"));
        let (operands, _) = grid_operands_of(case, &source, "halves").unwrap();
        assert!(operands.cpu_only_group_copy && operands.cpu_only_group_key);
        let elems = BTreeMap::from([
            (operands.source.expect("source binding"), ScalarType::F32),
            (operands.output, ScalarType::F32),
        ]);
        let result = lower_grid_kernel(
            "halves",
            &operands,
            &elems,
            &radix_kir::Target::cranelift(),
            KernelTier::Default,
            Determinism::Bounded,
        );
        if buckets == 8 {
            let programs = result.expect("bounded exact copy");
            let mut expected = vec![0.0_f32; buckets];
            expected[0] = 1.0;
            expected[1] = 6.0;
            assert_eq!(
                cpu_scan_extrema::run_cpu(
                    &programs[0],
                    &[1.0e16, 1.0, -1.0e16, 1.5, 2.0, 2.5],
                    buckets
                ),
                expected.into_iter().map(f32::to_bits).collect::<Vec<_>>()
            );
        } else {
            assert!(matches!(
                result,
                Err(LowerError::NotYet {
                    recipe: "an exact grouped sum with too many buckets for CPU rescans"
                })
            ));
        }
    }
}

#[test]
fn exact_rescan_limit_applies_to_copy_and_quotient_independently() {
    let copy_case =
        "behavior/device-programs/a-grouped-reduction-copies-into-a-mut-output/main.fab";
    let returned_case =
        "behavior/device-programs/a-float-sum-bucket-is-the-exact-sum-rounded-once/main.fab";
    let returned_source = case_source(returned_case)
        .replace(
            "fn halves(tensor<f32, [6]> w, mut tensor<f32, [2]> out) → void {\n    out ⇇ reduce",
            "fn halves(tensor<f32, [6]> w) → tensor<f32, [9]> {\n    return reduce",
        )
        .replace("    mut tensor<f32, [2]> h ← tf32[2] {}\n", "")
        .replace(
            "    halves(w, mut h)",
            "    let tensor<f32, [9]> h ← halves(w)",
        );
    for (case, source, name, copy, quotient) in [
        (
            copy_case,
            case_source(copy_case).replace("[4]", "[9]"),
            "totals",
            true,
            false,
        ),
        (returned_case, returned_source, "halves", false, true),
    ] {
        let (operands, _) = grid_operands_of(case, &source, name).unwrap();
        assert_eq!(
            (operands.cpu_only_group_copy, operands.cpu_only_group_key),
            (copy, quotient)
        );
        let elems = BTreeMap::from([
            (operands.source.expect("source binding"), ScalarType::F32),
            (operands.output, ScalarType::F32),
        ]);
        assert!(matches!(
            lower_grid_kernel(
                name,
                &operands,
                &elems,
                &radix_kir::Target::cranelift(),
                KernelTier::Default,
                Determinism::Bounded
            ),
            Err(LowerError::NotYet {
                recipe: "an exact grouped sum with too many buckets for CPU rescans"
            })
        ));
    }
}

#[test]
fn grouped_quotient_key_that_can_leave_the_bucket_is_refused() {
    let case = "behavior/device-programs/a-float-sum-bucket-is-the-exact-sum-rounded-once/main.fab";
    let source = case_source(case).replace("per [i / 3]", "per [i / 2]");
    let error = grid_operands_of(case, &source, "halves")
        .expect_err("coordinate 4 maps outside two buckets");
    assert!(
        matches!(
            error,
            LowerError::NotYet {
                recipe: "a grouped grid reduction whose key is not proven to land in its bucket"
            }
        ),
        "{error:?}"
    );
}

#[test]
fn cpu_only_grouped_forms_keep_their_gpu_refusals() {
    for (case, name, reason) in [
        (
            "behavior/device-programs/a-float-sum-bucket-is-the-exact-sum-rounded-once/main.fab",
            "halves",
            "a grouped or arg grid reduction followed by more body",
        ),
        (
            "behavior/device-programs/a-grouped-reduction-copies-into-a-mut-output/main.fab",
            "largest",
            "a grouped or arg grid reduction followed by more body",
        ),
        (
            "behavior/device-programs/grouped-extrema-use-fallback-only-for-empty-buckets/main.fab",
            "largest",
            "a grouped grid extremum with another empty-bucket value",
        ),
    ] {
        let (operands, _) = grid_operands_of(case, &case_source(case), name).unwrap();
        let elems = BTreeMap::from([
            (operands.source.expect("source binding"), ScalarType::F32),
            (operands.output, ScalarType::F32),
        ]);
        for target in [
            radix_kir::Target::metal(),
            radix_kir::Target::nvptx_sm80(),
            radix_kir::Target::amdgcn_gfx942(),
        ] {
            let error = lower_grid_kernel(
                name,
                &operands,
                &elems,
                &target,
                KernelTier::Default,
                Determinism::Bounded,
            )
            .expect_err("the previous GPU refusal remains");
            assert!(
                matches!(error, LowerError::NotYet { recipe } if recipe == reason),
                "{}: {error:?}",
                target.id
            );
        }
    }
}

#[test]
fn returned_quotient_extremum_stays_refused_on_gpu() {
    let case =
        "behavior/device-programs/grouped-extrema-use-fallback-only-for-empty-buckets/main.fab";
    let source = case_source(case).replace("per [i % 2]", "per [i / 3]");
    let (operands, _) = grid_operands_of(case, &source, "smallest").expect("bounded quotient");
    assert!(operands.cpu_only_group_key);
    assert!(!operands.cpu_only_group_copy);
    let elems = BTreeMap::from([
        (operands.source.expect("source binding"), ScalarType::F32),
        (operands.output, ScalarType::F32),
    ]);
    let cpu = lower_grid_kernel(
        "smallest",
        &operands,
        &elems,
        &radix_kir::Target::cranelift(),
        KernelTier::Default,
        Determinism::Bounded,
    )
    .unwrap();
    assert_eq!(
        cpu_scan_extrema::run_cpu(&cpu[0], &[-2.0, -5.0, -3.0, -4.0], 3),
        [-5.0_f32, -4.0, -99.0].map(f32::to_bits)
    );
    for target in [
        radix_kir::Target::metal(),
        radix_kir::Target::nvptx_sm80(),
        radix_kir::Target::amdgcn_gfx942(),
    ] {
        let error = lower_grid_kernel(
            "smallest",
            &operands,
            &elems,
            &target,
            KernelTier::Default,
            Determinism::Bounded,
        )
        .expect_err("quotient admission remains CPU-only");
        assert!(
            matches!(
                error,
                LowerError::NotYet {
                    recipe: "a grouped grid reduction whose key is not proven to land in its bucket"
                }
            ),
            "{error:?}"
        );
    }
}

/// Run every stage of `program` on the CPU over named `buffers` (mutated in
/// place), with `extents` resolving launches and scratch sizes. Returns
/// whether any stage ended in a fault status.
fn run_cpu_named_faulted(
    program: &radix_kir::Program,
    buffers: &mut BTreeMap<String, Vec<u8>>,
    extents: &radix_kir::NamedExtents,
) -> bool {
    use radix_kir::printer::BindingSource;
    use radix_kir::{ConstantValue, Target as KirTarget};
    use radix_kir_clif::{PackedArgRepr, kir::compile_lane_stage};
    for scratch in &program.scratch {
        let radix_kir::Type::Scalar(ty) = scratch.elem else {
            panic!("scalar scratch")
        };
        let len = scratch.len.eval(extents).unwrap() as usize * ty.size_bytes() as usize;
        buffers
            .entry(scratch.name.clone())
            .or_insert_with(|| vec![0; len.max(4)]);
    }
    let mut faulted = false;
    for stage in 0..program.stages.len() {
        let compiled = compile_lane_stage(program, &KirTarget::cranelift(), stage).unwrap();
        let snapshots = buffers.clone();
        let mut inline: Vec<Vec<u8>> = compiled
            .stage
            .bindings
            .iter()
            .map(|binding| match &binding.source {
                BindingSource::Constants(block) => block
                    .pack(|value| match value {
                        ConstantValue::Window(_) => {
                            Ok::<_, String>([0u32.to_le_bytes(), u32::MAX.to_le_bytes()].concat())
                        }
                        ConstantValue::Extent { buffer, axis } => {
                            Ok((extents.get(buffer, *axis).unwrap() as u32)
                                .to_le_bytes()
                                .to_vec())
                        }
                        other => panic!("unexpected constant {other:?}"),
                    })
                    .unwrap(),
                BindingSource::FaultRecord => vec![0; 16],
                _ => vec![],
            })
            .collect();
        let mut args = Vec::new();
        for (i, binding) in compiled.stage.bindings.iter().enumerate() {
            let name = match &binding.source {
                BindingSource::Param(param) => Some(param.name()),
                BindingSource::Scratch(name) => Some(name.as_str()),
                _ => None,
            };
            let (read, write) = if let Some(name) = name {
                (
                    &snapshots[name][..],
                    &mut buffers.get_mut(name).unwrap()[..],
                )
            } else {
                let bytes = &mut inline[i];
                // Constants are immutable and are not aliased with a writable buffer.
                let ptr = bytes.as_mut_ptr();
                args.push(PackedArgRepr {
                    read: ptr,
                    scratch: std::ptr::null_mut(),
                    len: bytes.len(),
                    element: 4,
                });
                continue;
            };
            args.push(PackedArgRepr {
                read: read.as_ptr(),
                scratch: write.as_mut_ptr(),
                len: write.len(),
                element: 4,
            });
        }
        let (workgroup, grid) = compiled.stage.launch.eval(extents).unwrap();
        let mut status = [0; 4];
        // SAFETY: argument rows and buffers remain alive for this synchronous call.
        unsafe {
            (compiled.entry())(
                0,
                workgroup[0] * grid[0],
                args.as_ptr(),
                args.len(),
                status.as_mut_ptr(),
            );
        }
        faulted |= status[0] != 0;
    }
    faulted
}

/// The flagship captured-key case: `per [kk[i]]` selects buckets from a
/// read-only tensor captured by the key helper. Float and integer extrema
/// fold through the grouped stages, and the identity-term sum takes the exact
/// per-bucket path — all with the key's value checked at run time.
#[test]
fn grouped_captured_keys_lower_and_run_on_cpu_kir() {
    let case =
        "behavior/device-programs/grouped-extremum-and-sum-reductions-over-many-lanes/main.fab";
    let source = case_source(case);
    const LANES: usize = 5000;
    let w: Vec<f32> = (0..LANES)
        .map(|i| (((i * 37 + 11) % 101) as f32) * 0.25 - 12.5)
        .collect();
    let v: Vec<i32> = (0..LANES)
        .map(|i| ((i * 53 + 7) % 997) as i32 - 500)
        .collect();
    let kk: Vec<i32> = (0..LANES).map(|i| (i * 13 % 7) as i32).collect();
    for (entry, input, elem, expected) in [
        (
            "top",
            Input::Float(&w),
            ScalarType::F32,
            Expected::Float(&[12.5, 12.5, 12.5, 12.5, 12.5, 12.5, 12.5, -99.0]),
        ),
        (
            "itop",
            Input::Int(&v),
            ScalarType::I32,
            Expected::Int(&[496, 490, 496, 496, 494, 496, 496, 0]),
        ),
    ] {
        let (operands, _) = grid_operands_of(case, &source, entry).expect("captured-key operands");
        assert!(
            operands.cpu_only_group_key,
            "{entry}: the captured key is a CPU form"
        );
        assert_eq!(
            operands.group_captures,
            vec![radix_kir_lower::grid_reduce::TermCapture::Tensor {
                name: "b1".to_owned(),
                elem: ScalarType::I32,
                axes: vec![0],
                static_count: Some(LANES as u64),
                static_extents: Some(vec![LANES as u64]),
            }],
            "{entry}: the key captures the read-only key tensor"
        );
        let elems = BTreeMap::from([
            (operands.source.expect("source binding"), elem),
            (operands.output, elem),
            (1, ScalarType::I32),
        ]);
        let programs = lower_grid_kernel(
            entry,
            &operands,
            &elems,
            &radix_kir::Target::cranelift(),
            KernelTier::Default,
            Determinism::Bounded,
        )
        .expect("CPU grid lowering");
        assert_eq!(programs.len(), 1);
        let mut buffers = BTreeMap::new();
        buffers.insert("b0".to_owned(), input.bytes(LANES).collect::<Vec<u8>>());
        buffers.insert(
            "b1".to_owned(),
            kk.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>(),
        );
        buffers.insert("b2".to_owned(), vec![0; 8 * elem.size_bytes() as usize]);
        let extents = radix_kir::NamedExtents::new()
            .with("b0", 0, LANES as u64)
            .with("b1", 0, LANES as u64);
        assert!(!run_cpu_named_faulted(&programs[0], &mut buffers, &extents));
        let out: Vec<u8> = buffers.remove("b2").unwrap();
        let got: Vec<u32> = out
            .chunks_exact(4)
            .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        assert_eq!(got, expected.words(), "{entry}");
        // A GPU target keeps the named refusal: the key's bucket is not proven.
        let error = lower_grid_kernel(
            entry,
            &operands,
            &elems,
            &radix_kir::Target::metal(),
            KernelTier::Default,
            Determinism::Bounded,
        )
        .expect_err("captured keys stay CPU-only");
        assert!(
            matches!(
                error,
                LowerError::NotYet {
                    recipe: "a grouped grid reduction whose key is not proven to land in its bucket"
                }
            ),
            "{entry}: {error:?}"
        );
    }
    // The identity-term grouped sum takes the exact per-bucket path.
    let (operands, _) = grid_operands_of(case, &source, "total").expect("sum operands");
    assert_eq!(operands.group_captures.len(), 1);
    let elems = BTreeMap::from([
        (operands.source.expect("source binding"), ScalarType::F32),
        (operands.output, ScalarType::F32),
        (1, ScalarType::I32),
    ]);
    let programs = lower_grid_kernel(
        "total",
        &operands,
        &elems,
        &radix_kir::Target::cranelift(),
        KernelTier::Default,
        Determinism::Bounded,
    )
    .expect("exact grouped sum lowering");
    assert_eq!(programs.len(), 1);
    let mut buffers = BTreeMap::new();
    buffers.insert(
        "b0".to_owned(),
        w.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>(),
    );
    buffers.insert(
        "b1".to_owned(),
        kk.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>(),
    );
    buffers.insert("b2".to_owned(), vec![0; 8 * 4]);
    let extents = radix_kir::NamedExtents::new()
        .with("b0", 0, LANES as u64)
        .with("b1", 0, LANES as u64);
    assert!(!run_cpu_named_faulted(&programs[0], &mut buffers, &extents));
    let out = buffers.remove("b2").unwrap();
    let got: Vec<f32> = out
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    let expected: Vec<f32> = (0..8)
        .map(|bucket| {
            let sum: f64 = (0..LANES)
                .filter(|&i| kk[i] == bucket)
                .map(|i| f64::from(w[i]))
                .sum();
            sum as f32
        })
        .collect();
    assert_eq!(got, expected);
}

/// A captured key whose value lands outside its bucket extent faults the run,
/// as an index outside its bucket tensor would.
#[test]
fn captured_key_outside_its_bucket_faults() {
    let case =
        "behavior/device-programs/grouped-extremum-and-sum-reductions-over-many-lanes/main.fab";
    let (operands, _) = grid_operands_of(case, &case_source(case), "top").expect("operands");
    let elems = BTreeMap::from([
        (operands.source.expect("source binding"), ScalarType::F32),
        (operands.output, ScalarType::F32),
        (1, ScalarType::I32),
    ]);
    let programs = lower_grid_kernel(
        "top",
        &operands,
        &elems,
        &radix_kir::Target::cranelift(),
        KernelTier::Default,
        Determinism::Bounded,
    )
    .expect("CPU grid lowering");
    let w: Vec<f32> = (0..16u32).map(|i| i as f32).collect();
    let kk: Vec<i32> = (0..16u32)
        .map(|i| if i == 15 { 8 } else { (i % 7) as i32 })
        .collect();
    let mut buffers = BTreeMap::new();
    buffers.insert(
        "b0".to_owned(),
        w.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>(),
    );
    buffers.insert(
        "b1".to_owned(),
        kk.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>(),
    );
    buffers.insert("b2".to_owned(), vec![0; 8 * 4]);
    let extents = radix_kir::NamedExtents::new()
        .with("b0", 0, 16)
        .with("b1", 0, 16);
    assert!(
        run_cpu_named_faulted(&programs[0], &mut buffers, &extents),
        "a key of 8 outside the eight buckets must fault"
    );
}

enum Input<'a> {
    Float(&'a [f32]),
    Int(&'a [i32]),
}

impl Input<'_> {
    fn bytes(&self, lanes: usize) -> Box<dyn Iterator<Item = u8> + '_> {
        match self {
            Input::Float(values) => Box::new(values[..lanes].iter().flat_map(|v| v.to_le_bytes())),
            Input::Int(values) => Box::new(values[..lanes].iter().flat_map(|v| v.to_le_bytes())),
        }
    }
}

enum Expected<'a> {
    Float(&'a [f32]),
    Int(&'a [i32]),
}

impl Expected<'_> {
    fn words(&self) -> Vec<u32> {
        match self {
            Expected::Float(values) => values.iter().map(|v| v.to_bits()).collect(),
            Expected::Int(values) => values.iter().map(|v| *v as u32).collect(),
        }
    }
}
