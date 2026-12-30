//! End-to-end verification of the #3161 interleaved two-axis lane write
//! reproducer (`dst[[r, w * 3 + s]]`) on CPU KIR execution and Metal MSL
//! emission (issue #3994).

use super::{AnalyzedModuleApplicationView, MirLoweringOptions, lower_analyzed_unit};
use radix_hir::LibraryRegistry;
use radix_kir::printer::Printer;
use radix_runtime_contract::display_tokens::DisplayTokens;
use radix_semantic::capability::FunctionProvenanceTable;
use radix_semantic::locale::{LocalePack, workspace_locale_pack_path};
use radix_semantic::{FunctionFactTable, PassConfig, QualifiedIdentityTable, ResolvedUseIndex};
use radix_target::Target;

const INTERLEAVED_CASE: &str =
    include_str!("../../../../corpus/behavior/k8-filum-independence/interleaved-two-axis-lane-writes/main.fab");

const EXPECTED_CELLS: [i32; 24] = [1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4];

fn corpus_body(case: &str) -> &str {
    let (_, rest) = case
        .split_once("+++ faber\n")
        .expect("behavior case has a Faber source section");
    let end = rest.find("\n+++ ").unwrap_or(rest.len());
    &rest[..end]
}

fn lower_interleave_kir(target: &radix_kir::Target) -> radix_kir::Program {
    let source = corpus_body(INTERLEAVED_CASE);
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path("en")).expect("load English locale pack");
    let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(source, &pack));
    assert!(parsed.errors.is_empty(), "source parse failed: {:?}", parsed.errors);
    let ast = parsed.program.as_ref().expect("parsed source");
    let mut config = PassConfig::for_target(Target::MirClif);
    config.locale_pack = Some(pack);
    let analysis = radix_semantic::analyze(ast, &config, &mut parsed.interner);
    assert!(analysis.success(), "semantic analysis failed: {:?}", analysis.diagnostics);
    let hir = analysis.hir.as_ref().expect("analyzed HIR");
    let libraries = LibraryRegistry::default();
    let function_facts = FunctionFactTable::default();
    let resolved_uses = ResolvedUseIndex::default();
    let qualified_identities = QualifiedIdentityTable::default();
    let provenance = FunctionProvenanceTable::default();
    let display_tokens = DisplayTokens::latin();
    let view = AnalyzedModuleApplicationView {
        stamp: radix_semantic::analyzed_application::AnalysisStamp::from_persisted(1),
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
        interner: &parsed.interner,
    };
    let lowered = lower_analyzed_unit(view, MirLoweringOptions::default())
        .unwrap_or_else(|errors| panic!("interleaved case failed to lower: {errors:?}"));
    let (device, _, emissions) = radix_kir_lower::device_program::build_device_program_with_emissions(
        &lowered.validated,
        &lowered.interner,
        &radix_mir::device::MirCompanionMap::default(),
        None,
        radix_kir_lower::device_program::DeviceProgramLifetime::SingleRun,
        &lowered.device_function_metadata,
        &radix_kir_lower::device_program::DeviceProgramBuildOptions::default(),
        None,
    )
    .expect("device program builds");
    assert_eq!(device.kernels.len(), 1);
    let unit = &device.kernels[0];
    let radix_kir_lower::CollectionKernelPlan::LaneGrid { source_resource, rank, nested_workgroup, .. } = &unit.plan
    else {
        panic!("expected LaneGrid plan, got {:?}", unit.plan);
    };
    assert_eq!(*rank, 2, "expected 2D lane grid");
    let lane = radix_kir_lower::lane::LaneKernel {
        name: &unit.entry,
        function: &emissions[0].function,
        signature: &emissions[0].signature,
        context: lowered.validated.validation(),
        domain: *source_resource,
        rank: *rank,
        nested_workgroup: *nested_workgroup,
        functions: &lowered.validated.program().functions,
        recoverable: &[],
        checked_slots: &[],
    };
    let kir = radix_kir_lower::lane::lower_lane_kernel(
        &lane,
        target,
        radix_kir::KernelTier::Default,
        radix_kir::Determinism::Bounded,
    )
    .expect("interleaved kernel lowers to KIR");
    let report = radix_kir::capability::report(&kir, target);
    assert!(report.is_supported(), "{report:?}");
    radix_kir::validate(&kir, target).expect("KIR validates");
    kir
}

#[test]
fn interleaved_two_axis_runs_on_cpu_and_emits_metal_msl() {
    // 1. CPU KIR execution via Cranelift JIT: every destination cell must match
    // the independent serial control (pre-filled with -1 so unwritten cells fail).
    let cpu_target = radix_kir::Target::cranelift();
    let cpu_kir = lower_interleave_kir(&cpu_target);
    let stage = radix_kir_clif::kir::compile_lane_stage(&cpu_kir, &cpu_target, 0).expect("CPU KIR stage compiles");

    use radix_kir::printer::BindingSource;
    use radix_kir::{Access, BoundParam};
    use radix_kir_clif::abi::PackedArgRepr;

    let src = vec![0_u8; 2 * 3 * 4];
    let snapshot: Vec<u8> = std::iter::repeat_n((-1_i32).to_le_bytes(), 2 * 12)
        .flatten()
        .collect();
    let mut dst = snapshot.clone();
    let mut fault = [0_u8; 16];
    let rows: Vec<_> = stage
        .stage
        .bindings
        .iter()
        .map(|binding| match &binding.source {
            BindingSource::Param(BoundParam::Buffer { access: Access::Read, .. }) => {
                PackedArgRepr { read: src.as_ptr(), scratch: std::ptr::null_mut(), len: src.len(), element: 4 }
            }
            BindingSource::Param(BoundParam::Buffer { .. }) => {
                PackedArgRepr { read: snapshot.as_ptr(), scratch: dst.as_mut_ptr(), len: dst.len(), element: 4 }
            }
            BindingSource::FaultRecord => {
                PackedArgRepr { read: fault.as_ptr(), scratch: fault.as_mut_ptr(), len: fault.len(), element: 4 }
            }
            other => panic!("unexpected binding {other:?}"),
        })
        .collect();
    let mut status = [u32::MAX; 4];
    // SAFETY: each binding has valid, live views of the declared lengths.
    unsafe { (stage.entry())(0, 6, rows.as_ptr(), rows.len(), status.as_mut_ptr()) };
    assert_eq!(status[0], radix_kir_clif::abi::STATUS_OK, "{status:?}");

    let actual: Vec<i32> = dst
        .chunks_exact(4)
        .map(|bytes| i32::from_le_bytes(bytes.try_into().unwrap()))
        .collect();
    assert_eq!(actual, EXPECTED_CELLS);

    // 2. Metal MSL emission (no physical GPU run).
    let metal_target = radix_kir::Target::metal();
    let metal_kir = lower_interleave_kir(&metal_target);
    let printed = faber_emit_metal::kir::MetalPrinter
        .print(&metal_kir, &metal_target)
        .expect("Metal MSL prints");
    let msl = printed.artifact.text().expect("Metal MSL text");
    assert_eq!(msl.matches("kernel void ").count(), 1, "{msl}");
    assert!(msl.contains("device const int*"), "missing src buffer:\n{msl}");
    assert!(msl.contains("device int*"), "missing dst buffer:\n{msl}");
    assert!(msl.contains(">= 6ul"), "missing 2x3 lane grid guard:\n{msl}");
    assert!(msl.contains("/ 3u"), "missing row coordinate r = lane / 3:\n{msl}");
    assert!(msl.contains("% 3u"), "missing lane coordinate s = lane % 3:\n{msl}");
    assert!(msl.contains("while (true)"), "missing inner serial loop:\n{msl}");
    assert!(msl.contains("< 4l"), "missing 4-iteration loop bound:\n{msl}");
    assert!(msl.contains("* (uint)3l"), "missing interleaved pitch 3:\n{msl}");
    assert!(msl.contains("* (uint)12l"), "missing destination row stride 12:\n{msl}");
    assert!(msl.contains("b_b1["), "missing destination store:\n{msl}");
    assert!(
        !msl.contains("kir_fault_write"),
        "unexpected fault write in emitted MSL:\n{msl}"
    );
}
