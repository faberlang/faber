//! Scan term conversion admission through the production pipeline: a corpus
//! case is parsed, analyzed, lowered to MIR, built into a device program, and
//! its scan kernel is read by `scan_operands`, the entry the device route uses.
//!
//! The converted binder reaches KIR, while a computed floating-point sum is
//! refused at kernel construction and fallbacks are rejected semantically.

use radix_hir::LibraryRegistry;
use radix_kir::{Determinism, KernelTier, ScalarType};
use radix_kir_lower::CollectionKernelPlan;
use radix_kir_lower::LowerError;
use radix_kir_lower::device_program::{DeviceProgramBuildOptions, DeviceProgramLifetime};
use radix_kir_lower::scan::{ScanOperands, lower_scan_kernel, scan_operands};
use radix_mir_lower::lower::{LoweredMirUnit, MirLoweringOptions, lower_analyzed_unit};
use radix_runtime_contract::display_tokens::DisplayTokens;
use radix_semantic::analyzed_application::{AnalysisStamp, AnalyzedModuleApplicationView};
use radix_semantic::capability::FunctionProvenanceTable;
use radix_semantic::locale::{LocalePack, workspace_locale_pack_path};
use radix_semantic::{FunctionFactTable, PassConfig, QualifiedIdentityTable, ResolvedUseIndex};
use radix_target::Target as CodegenTarget;
use std::collections::BTreeMap;
use std::path::Path;

/// The `+++ faber` section of a corpus case.
fn case_source(case: &str) -> String {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus")
        .join(case);
    let text = std::fs::read_to_string(&path).unwrap_or_else(|error| panic!("{case}: {error}"));
    let start = text
        .find("+++ faber\n")
        .unwrap_or_else(|| panic!("{case}: no faber section"))
        + "+++ faber\n".len();
    let body = &text[start..];
    let end = body.find("\n+++ ").map_or(body.len(), |end| end + 1);
    body[..end].to_owned()
}

/// Parse and analyze the case's `+++ faber` section with its locale pack.
fn analyzed(case: &str, locale: &str) -> (radix_semantic::SemanticResult, radix_lexer::Interner) {
    let source = case_source(case);
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path(locale)).expect("locale pack");
    let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(&source, &pack));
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

/// Build a device program and lend its coherent MIR and kernel bodies to a test.
fn with_device_program<R>(
    case: &str,
    run: impl FnOnce(
        &LoweredMirUnit<'_>,
        &radix_kir_lower::device_program::DeviceProgram,
        &[radix_kir_lower::KernelEmission],
    ) -> R,
) -> R {
    let (analysis, interner) = analyzed(case, "en");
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
    run(&lowered, &device_program, &emissions)
}

/// The scan operands `scan_operands` reads from the named source kernel,
/// through parse, semantic analysis, MIR lowering, and device construction.
fn scan_operands_of(
    case: &str,
    entry: &str,
) -> Result<(ScanOperands, CollectionKernelPlan), LowerError> {
    with_device_program(case, |lowered, device_program, emissions| {
        let validated = &lowered.validated;
        let interner = &lowered.interner;
        let emissions: BTreeMap<&str, &radix_kir_lower::KernelEmission> = device_program
            .kernels
            .iter()
            .zip(emissions)
            .map(|(unit, emission)| (unit.entry.as_str(), emission))
            .collect();
        let scans: Vec<_> = device_program
            .kernels
            .iter()
            .filter(|unit| {
                matches!(unit.plan, CollectionKernelPlan::Scan { .. })
                    && validated.program().functions.iter().any(|function| {
                        function.id == unit.function
                            && function
                                .name
                                .is_some_and(|name| interner.resolve(name) == entry)
                    })
            })
            .collect();
        let [unit] = scans.as_slice() else {
            panic!(
                "{case}: one scan kernel expected, found {}; entries: {:?}",
                scans.len(),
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
        let operands = scan_operands(
            emission,
            &unit.plan,
            &validated.program().functions,
            validated.validation(),
        )?;
        Ok((operands, unit.plan.clone()))
    })
}

#[test]
fn a_converted_scan_term_reaches_kir_through_the_pipeline() {
    let (operands, plan) = scan_operands_of(
        "reference/keyword/scan/binder-conversio-scan.fab",
        "integer_prefixes",
    )
    .expect("a total i32-to-f32 term is admitted");
    assert_eq!(
        operands.term_conversion,
        Some((ScalarType::I32, ScalarType::F32))
    );
    assert!(operands.term.is_none());
    let elems = BTreeMap::from([
        (operands.source, ScalarType::I32),
        (operands.output, ScalarType::F32),
    ]);
    let programs = lower_scan_kernel(
        "summa",
        &plan,
        &operands,
        &elems,
        &radix_kir::Target::metal(),
        KernelTier::Default,
        Determinism::Bounded,
    )
    .expect("the admitted conversion lowers");
    assert_eq!(programs.len(), 1);
    let spec =
        radix_kir_lower::scan::scan_spec("summa", &plan, &operands, &elems, Determinism::Bounded)
            .unwrap();
    assert_eq!(spec.carrier, ScalarType::F32);
    assert!(
        programs[0].stages.iter().any(|stage| match &stage.work {
            radix_kir::program::StageWork::Kernel(kernel) =>
                kernel.shared.iter().any(|shared| shared.name == "scan_tile"
                    && shared.elem == radix_kir::Type::Scalar(ScalarType::F32)),
            _ => false,
        }),
        "KIR scan tile must use the F32 carrier"
    );
}

#[test]
fn a_source_scan_emits_a_canonical_kir_profile_document() {
    with_device_program(
        "reference/keyword/scan/binder-conversio-scan.fab",
        |lowered, device, emissions| {
            let target = radix_kir::Target::metal();
            let document = radix_kir_lower::profile::emit_document(
                &lowered.validated,
                &lowered.device_function_metadata,
                &device.kernels,
                emissions,
                &target,
                Determinism::Bounded,
            )
            .expect("source scan must emit without a target printer");
            let body = document
                .strip_prefix("+++ toml\n\n+++ sexp kir\n")
                .and_then(|body| body.strip_suffix('\n'))
                .expect("IR-only .fab framing");
            let programs = radix_kir::program_codec::decode_programs(body).expect("canonical KIR");
            assert!(programs.iter().all(|(_, profile)| profile == &target));
            assert!(
                programs
                    .iter()
                    .any(|(program, _)| program.stages.iter().any(|stage| {
                        matches!(&stage.work, radix_kir::program::StageWork::Kernel(kernel)
                    if kernel.shared.iter().any(|shared| shared.name == "scan_tile"
                        && shared.elem == radix_kir::Type::Scalar(ScalarType::F32)))
                    }))
            );
            assert_eq!(
                radix_kir::program_codec::encode_programs(&programs).unwrap(),
                body
            );
            let refusal = radix_kir_lower::profile::emit_document(
                &lowered.validated,
                &lowered.device_function_metadata,
                &device.kernels,
                &[],
                &target,
                Determinism::Bounded,
            )
            .expect_err("missing kernel bodies must not yield a partial document");
            assert_eq!(refusal.kernel, "<package>");
            assert_eq!(refusal.reason, "kernel and emission counts differ");
        },
    );
}

#[test]
fn a_computing_scan_term_keeps_its_named_refusal() {
    let (operands, plan) = scan_operands_of(
        "reference/concept/reduction-outer-locals/reduction-outer-locals.fab",
        "shifted_prefixes",
    )
    .expect("supported computation reaches operand extraction");
    assert!(operands.term.is_some());
    let elems = BTreeMap::from([
        (operands.source, ScalarType::F32),
        (operands.output, ScalarType::F32),
    ]);
    match lower_scan_kernel(
        "shifted",
        &plan,
        &operands,
        &elems,
        &radix_kir::Target::metal(),
        KernelTier::Default,
        Determinism::Bounded,
    ) {
        Err(LowerError::NotYet { recipe }) => assert_eq!(
            recipe,
            "a computed floating-point scan sum without an exact accumulator"
        ),
        Err(other) => panic!("wrong refusal: {other:?}"),
        Ok(_) => panic!("the computed sum was admitted"),
    }
}

/// Semantic analysis rejects an inline fallback before device lowering.
#[test]
fn a_fallback_scan_term_is_rejected_by_semantic_analysis() {
    for case in [
        "behavior/scan/fallback-scan-term-keeps-its-named-refusal/main.fab",
        "behavior/scan/fallback-in-scan-term-body-is-an-alternate-exit/main.fab",
    ] {
        let (analysis, _interner) = analyzed(case, "la");
        assert!(
            analysis.diagnostics.iter().all(|diagnostic| diagnostic
                .diagnostic_id
                .is_some_and(|id| id.code() == "E0992")),
            "{case}: {:?}",
            analysis.diagnostics
        );
        assert!(
            analysis.diagnostics.iter().any(|diagnostic| diagnostic
                .diagnostic_id
                .is_some_and(|id| id.code() == "E0992")
                && diagnostic
                    .args
                    .iter()
                    .any(|arg| arg.name == "reason" && arg.value == "alternate_exit")),
            "{case}: {:?}",
            analysis.diagnostics
        );
    }
}

#[test]
fn empty_scan_checks_shapes_before_omitting_all_stages() {
    use radix_kir_lower::device_program::launch_geometry::{LaunchStages, launch_stages_for_call};
    with_device_program(
        "behavior/scan/empty-scan-geometry/main.fab",
        |_, program, _| {
            let unit = program
                .kernels
                .iter()
                .find(|unit| matches!(unit.plan, CollectionKernelPlan::Scan { .. }))
                .expect("scan");
            let shapes: Vec<_> = unit.resources.iter().map(|_| vec![0]).collect();
            assert_eq!(
                launch_stages_for_call(unit, &shapes),
                Ok(LaunchStages::Empty)
            );
            let mut wrong = shapes.clone();
            let output = unit
                .resources
                .iter()
                .position(|resource| {
                    resource.access != radix_mir::abi::MirKernelResourceAccess::Read
                })
                .expect("output");
            wrong[output] = vec![1];
            assert!(launch_stages_for_call(unit, &wrong).is_err());
        },
    );
}
