//! Independent whole-tensor `⇇` stores through source analysis, device construction, KIR
//! and the oracle: one kernel writes every same-domain output, and a read of a stored
//! output still refuses.

use radix_hir::LibraryRegistry;
use radix_kir_lower::device_program::{
    DeviceProgram, DeviceProgramBuildError, DeviceProgramBuildOptions, DeviceProgramLifetime,
    build_device_program_with_emissions,
};
use radix_mir::abi::MirKernelResourceAccess;
use radix_mir_lower::lower::{MirLoweringOptions, lower_analyzed_unit};
use radix_runtime_contract::display_tokens::DisplayTokens;
use radix_semantic::analyzed_application::{AnalysisStamp, AnalyzedModuleApplicationView};
use radix_semantic::capability::FunctionProvenanceTable;
use radix_semantic::locale::{LocalePack, workspace_locale_pack_path};
use radix_semantic::{FunctionFactTable, PassConfig, QualifiedIdentityTable, ResolvedUseIndex};
use radix_target::Target as CodegenTarget;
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

/// Analyze the case's `+++ faber` section, lower it to MIR and build its device program with
/// the CPU KIR of every kernel, in emission order.
fn cpu_programs(
    case: &str,
) -> Result<(DeviceProgram, Vec<Vec<radix_kir::Program>>), DeviceProgramBuildError> {
    let source = case_source(case);
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path("en")).expect("locale pack");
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
        interner: &parsed.interner,
    };
    let lowered = lower_analyzed_unit(view, MirLoweringOptions::default())
        .unwrap_or_else(|errors| panic!("{case}: MIR lowering failed: {errors:?}"));
    let (device_program, _, emissions) = build_device_program_with_emissions(
        &lowered.validated,
        &lowered.interner,
        &lowered.companions,
        None,
        DeviceProgramLifetime::SingleRun,
        &lowered.device_function_metadata,
        &DeviceProgramBuildOptions::default(),
        None,
    )?;
    let programs = device_program
        .kernels
        .iter()
        .zip(&emissions)
        .map(|(kernel, emission)| {
            radix_kir_lower::profile::lower_kernel(
                &lowered.validated,
                &lowered.device_function_metadata,
                kernel,
                emission,
                &radix_kir::Target::cranelift(),
                radix_kir::Determinism::Bounded,
            )
            .unwrap_or_else(|error| panic!("{case}: kernel does not lower to CPU KIR: {error}"))
        })
        .collect();
    Ok((device_program, programs))
}

/// The buffer names a kernel writes, in resource order.
fn writes(device_program: &DeviceProgram, kernel: usize) -> Vec<&str> {
    device_program.kernels[kernel]
        .resources
        .iter()
        .filter(|resource| resource.access == MirKernelResourceAccess::Write)
        .map(|resource| resource.buffer.name.as_str())
        .collect()
}

fn floats(memory: &radix_kir_oracle::Memory, name: &str) -> Vec<f32> {
    memory
        .buffer(name)
        .unwrap_or_else(|| panic!("buffer {name}"))
        .bytes()
        .chunks(4)
        .map(|chunk| f32::from_le_bytes(chunk.try_into().expect("f32 chunk")))
        .collect()
}

/// Two independent stores to `mut` outputs of one domain are one kernel with both write
/// bindings, and that kernel writes both values.
#[test]
fn same_domain_output_stores_run_as_one_kernel_writing_both() {
    let (device_program, programs) = cpu_programs(
        "behavior/kernel-launch/two-whole-tensor-outputs-run-one-kernel-per-output/main.fab",
    )
    .expect("same-domain output stores build one device program");
    assert_eq!(device_program.kernels.len(), 1, "one emitted kernel");
    assert_eq!(programs.len(), 1, "one KIR lowering");
    assert_eq!(
        writes(&device_program, 0),
        vec!["m", "v"],
        "both write bindings"
    );

    let mut memory = radix_kir_oracle::Memory::new()
        .with_buffer("b0", f32s(&[1.0, 2.0, 3.0, 4.0]))
        .with_buffer(
            "b1",
            radix_kir_oracle::Buffer::zeroed(radix_kir::ScalarType::F32, 4),
        )
        .with_buffer(
            "b2",
            radix_kir_oracle::Buffer::zeroed(radix_kir::ScalarType::F32, 4),
        );
    for program in &programs[0] {
        let result = radix_kir_oracle::run(program, &mut memory).expect("KIR executes");
        assert_eq!(result.fault, None);
    }
    assert_eq!(floats(&memory, "b1"), [2.0, 4.0, 6.0, 8.0], "`m` = x + x");
    assert_eq!(floats(&memory, "b2"), [1.0, 4.0, 9.0, 16.0], "`v` = x ⊙ x");
}

/// A scalar entry return beside two independent stores of one domain: the stores are one
/// kernel with both write bindings, the scalar keeps its own kernel with a one-cell result,
/// and both outputs and the return value come out right.
#[test]
fn output_stores_beside_a_scalar_entry_return_run_as_one_kernel_then_the_scalar() {
    let (device_program, programs) = cpu_programs(
        "behavior/kernel-launch/scalar-entry-return-with-independent-outputs/main.fab",
    )
    .expect("a scalar return beside independent output stores builds one device program");
    assert_eq!(
        device_program.kernels.len(),
        2,
        "one fused store kernel and the scalar"
    );
    assert_eq!(programs.len(), 2, "one KIR lowering per kernel");
    assert_eq!(
        writes(&device_program, 0),
        vec!["m", "v"],
        "both write bindings"
    );
    let scalar = writes(&device_program, 1);
    assert_eq!(
        scalar.len(),
        1,
        "the scalar kernel writes one result buffer"
    );

    // The oracle maps binding slots to `b<binding>` buffers, and each kernel binds its
    // output right after `x`, so the store kernel and the scalar kernel run against
    // separate memories of the same `x`.
    let mut memory = radix_kir_oracle::Memory::new()
        .with_buffer("b0", f32s(&[1.0, 2.0, 3.0, 4.0]))
        .with_buffer(
            "b1",
            radix_kir_oracle::Buffer::zeroed(radix_kir::ScalarType::F32, 4),
        )
        .with_buffer(
            "b2",
            radix_kir_oracle::Buffer::zeroed(radix_kir::ScalarType::F32, 4),
        );
    for program in &programs[0] {
        let result = radix_kir_oracle::run(program, &mut memory).expect("KIR executes");
        assert_eq!(result.fault, None);
    }
    assert_eq!(floats(&memory, "b1"), [2.0, 4.0, 6.0, 8.0], "`m` = x + x");
    assert_eq!(floats(&memory, "b2"), [1.0, 4.0, 9.0, 16.0], "`v` = x ⊙ x");

    let mut memory = radix_kir_oracle::Memory::new()
        .with_buffer("b0", f32s(&[1.0, 2.0, 3.0, 4.0]))
        .with_buffer(
            "b1",
            radix_kir_oracle::Buffer::zeroed(radix_kir::ScalarType::F32, 1),
        );
    for program in &programs[1] {
        let result = radix_kir_oracle::run(program, &mut memory).expect("KIR executes");
        assert_eq!(result.fault, None);
    }
    assert_eq!(floats(&memory, "b1"), [10.0], "the return value is x.sum()");
}

/// A store whose value reads another stored output is not independent: the whole-function
/// ABI binds both outputs, but the body still refuses at the named output-read barrier.
#[test]
fn reading_a_stored_output_parameter_still_refuses_with_two_outputs() {
    let error = cpu_programs(
        "behavior/kernel-launch/reading-a-whole-tensor-output-parameter-is-refused/main.fab",
    )
    .expect_err("a read of a stored output parameter must not build");
    let text = format!("{error:?}");
    assert!(
        text.contains("reads its output parameter"),
        "named refusal: {text}"
    );
}

fn f32s(values: &[f32]) -> radix_kir_oracle::Buffer {
    let bytes: Vec<u8> = values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    radix_kir_oracle::Buffer::from_bytes(radix_kir::ScalarType::F32, bytes)
}
