//! Dependent output residual and RMS normalization pipeline regressions.

use radix_hir::LibraryRegistry;
use radix_kir::printer::Printer;
use radix_kir::{Determinism, Program, Target};
use radix_kir_clif::kir::ClifPrinter;
use radix_kir_lower::device_program::{
    DeviceProgramBuildOptions, DeviceProgramLifetime, KernelUnit,
    build_device_program_with_emissions,
};
use radix_mir_lower::lower::{MirLoweringOptions, lower_analyzed_unit};
use radix_runtime_contract::display_tokens::DisplayTokens;
use radix_semantic::analyzed_application::{AnalysisStamp, AnalyzedModuleApplicationView};
use radix_semantic::capability::FunctionProvenanceTable;
use radix_semantic::locale::{LocalePack, workspace_locale_pack_path};
use radix_semantic::{FunctionFactTable, PassConfig, QualifiedIdentityTable, ResolvedUseIndex};
use radix_target::Target as CodegenTarget;

fn lower_for_targets(
    name: &str,
    source: &str,
    inspect_gpu: bool,
) -> Vec<(String, KernelUnit, Vec<Program>)> {
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path("en")).expect("locale");
    let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(source, &pack));
    assert!(
        parsed.errors.is_empty(),
        "{name}: parse errors: {:?}",
        parsed.errors
    );
    let mut config = PassConfig::for_target(CodegenTarget::MirClif);
    config.locale_pack = Some(pack);
    let analysis = radix_semantic::analyze(
        parsed.program.as_ref().expect("parsed program"),
        &config,
        &mut parsed.interner,
    );
    assert!(
        analysis.success(),
        "{name}: semantic errors: {:?}",
        analysis.diagnostics
    );
    let libraries = LibraryRegistry::default();
    let function_facts = FunctionFactTable::default();
    let resolved_uses = ResolvedUseIndex::default();
    let qualified_identities = QualifiedIdentityTable::default();
    let provenance = FunctionProvenanceTable::default();
    let display_tokens = DisplayTokens::latin();
    let view = AnalyzedModuleApplicationView {
        stamp: AnalysisStamp::from_persisted(1),
        hir: analysis.hir.as_ref().expect("analyzed HIR"),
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
        .unwrap_or_else(|errors| panic!("{name}: MIR lowering failed: {errors:?}"));
    let (device_program, _, emissions) = build_device_program_with_emissions(
        &lowered.validated,
        &lowered.interner,
        &lowered.companions,
        None,
        DeviceProgramLifetime::SingleRun,
        &lowered.device_function_metadata,
        &DeviceProgramBuildOptions::default(),
        None,
    )
    .unwrap_or_else(|error| panic!("{name}: device program failed: {error:?}"));
    assert!(
        !device_program.kernels.is_empty(),
        "{name}: expected at least one device kernel"
    );

    let target = Target::cranelift();
    let mut lowered_kernels = Vec::with_capacity(device_program.kernels.len());
    for (unit, emission) in device_program.kernels.iter().zip(&emissions) {
        let programs = radix_kir_lower::profile::lower_kernel(
            &lowered.validated,
            &lowered.device_function_metadata,
            unit,
            emission,
            &target,
            Determinism::Bounded,
        )
        .unwrap_or_else(|error| panic!("{name}: kernel {} refused: {error:?}", unit.entry));
        for program in &programs {
            radix_kir::validate::validate(program, &target).unwrap_or_else(|errors| {
                panic!(
                    "{name}: kernel {} validation failed: {errors:?}",
                    unit.entry
                )
            });
            let report = radix_kir::capability::report(program, &target);
            assert!(
                report.is_supported(),
                "{name}: kernel {} refused on CPU: {}",
                unit.entry,
                report.render()
            );
            ClifPrinter.print(program, &target).unwrap_or_else(|error| {
                panic!("{name}: kernel {} CLIF print failed: {error:?}", unit.entry)
            });
        }
        if inspect_gpu {
            for target in [Target::metal(), Target::nvptx_sm80()] {
                let programs = radix_kir_lower::profile::lower_kernel(
                    &lowered.validated,
                    &lowered.device_function_metadata,
                    unit,
                    emission,
                    &target,
                    Determinism::Bounded,
                )
                .unwrap_or_else(|error| panic!("{}: {error:?}", target.id));
                for program in &programs {
                    radix_kir::validate::validate(program, &target).expect("target validation");
                    assert!(radix_kir::capability::report(program, &target).is_supported());
                }
            }
        }
        let symbol = lowered
            .validated
            .program()
            .functions
            .iter()
            .find(|f| f.id == unit.function)
            .and_then(|f| f.name)
            .map(|sym| lowered.interner.resolve(sym).to_owned())
            .unwrap_or_else(|| unit.entry.clone());
        lowered_kernels.push((symbol, unit.clone(), programs));
    }
    lowered_kernels
}

fn read_f32s(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes(chunk.try_into().unwrap()))
        .collect()
}

#[test]
fn dependent_residual_rmsnorm_admission() {
    let source = r#"
@ public
kernel residual_add_rmsnorm<size D>(tensor<f32, [D]> left, tensor<f32, [D]> right, tensor<f32, [D]> weight, mut tensor<f32, [D]> residual, mut tensor<f32, [D]> normalized, f32 eps) → void {
    let tensor<f32, [D]> sum_x ← left + right
    residual ⇇ sum_x
    normalized ⇇ sum_x.rms_norm(axis 0, eps, weight)
}
@ public
kernel residual_batch<size B, size D>(tensor<f32, [B, D]> left, tensor<f32, [B, D]> right, tensor<f32, [D]> weight, mut tensor<f32, [B, D]> residual, mut tensor<f32, [B, D]> normalized, f32 eps) → void {
    let tensor<f32, [B, D]> sum_x ← left + right
    residual ⇇ sum_x
    normalized ⇇ sum_x.rms_norm(axis 1, eps, weight)
}
main {
    let tf32[4] x ← tf32[4] {}
    let tf32[4] y ← tf32[4] {}
    let tf32[4] w ← tf32[4] {}
    mut tf32[4] z ← tf32[4] {}
    mut tf32[4] n ← tf32[4] {}
    residual_add_rmsnorm(x, y, w, mut z, mut n, 0.01)
    let tf32[2, 4] a ← tf32[2, 4] {}
    mut tf32[2, 4] b ← tf32[2, 4] {}
    mut tf32[2, 4] c ← tf32[2, 4] {}
    residual_batch(a, a, w, mut b, mut c, 0.01)
}
"#;
    let kernels = lower_for_targets("dependent residual rmsnorm", source, true);
    for name in ["residual_add_rmsnorm", "residual_batch"] {
        let stages: Vec<_> = kernels
            .iter()
            .filter(|(symbol, _, _)| symbol == name)
            .collect();
        assert_eq!(stages.len(), 3, "{name}: three physical stages");
        assert!(stages.iter().all(|(_, _, programs)| programs.len() == 1));
        assert!(matches!(
            stages[0].1.plan,
            radix_kir_lower::CollectionKernelPlan::Elementwise
        ));
        assert!(matches!(
            stages[1].1.plan,
            radix_kir_lower::CollectionKernelPlan::Elementwise
        ));
        assert!(matches!(
            stages[2].1.plan,
            radix_kir_lower::CollectionKernelPlan::RmsNormalization(_)
        ));
    }
}

fn run_residual_clif(
    program: &Program,
    mut buffers: std::collections::BTreeMap<String, Vec<u8>>,
) -> std::collections::BTreeMap<String, Vec<u8>> {
    use radix_kir::{NamedExtents, Type, printer::BindingSource};
    use radix_kir_clif::{PackedArgRepr, kir::compile_lane_stage};
    let extents = NamedExtents::new();
    for scratch in &program.scratch {
        let Type::Scalar(ty) = scratch.elem else {
            panic!("scalar scratch")
        };
        let len = scratch.len.eval(&extents).unwrap() as usize * ty.size_bytes() as usize;
        buffers.insert(scratch.name.clone(), vec![0; len.max(4)]);
    }
    for index in 0..program.stages.len() {
        let compiled = compile_lane_stage(program, &Target::cranelift(), index).unwrap();
        let snapshots = buffers.clone();
        let mut inline: Vec<Vec<u8>> = compiled
            .stage
            .bindings
            .iter()
            .map(|binding| match &binding.source {
                BindingSource::FaultRecord => vec![0; 16],
                BindingSource::Constants(block) => block
                    .pack(|value| match value {
                        radix_kir::ConstantValue::Scalar { name, .. } => {
                            Ok::<_, String>(buffers[name].clone())
                        }
                        radix_kir::ConstantValue::Window(_) => {
                            Ok::<_, String>([0u32.to_le_bytes(), u32::MAX.to_le_bytes()].concat())
                        }
                        other => panic!("unexpected constant {other:?}"),
                    })
                    .unwrap(),
                _ => Vec::new(),
            })
            .collect();
        let mut args = Vec::new();
        for (i, binding) in compiled.stage.bindings.iter().enumerate() {
            let name = match &binding.source {
                BindingSource::Param(param) => Some(param.name()),
                BindingSource::Scratch(name) => Some(name.as_str()),
                _ => None,
            };
            if let Some(name) = name {
                let write = buffers.get_mut(name).unwrap();
                args.push(PackedArgRepr {
                    read: snapshots[name].as_ptr(),
                    scratch: write.as_mut_ptr(),
                    len: write.len(),
                    element: 4,
                });
            } else {
                args.push(PackedArgRepr {
                    read: inline[i].as_ptr(),
                    scratch: inline[i].as_mut_ptr(),
                    len: inline[i].len(),
                    element: 4,
                });
            }
        }
        let (workgroup, grid) = compiled.stage.launch.eval(&extents).unwrap();
        let mut status = [0; 4];
        // SAFETY: all packed buffers and snapshots live through the synchronous call.
        unsafe {
            (compiled.entry())(
                0,
                workgroup[0] * grid[0],
                args.as_ptr(),
                args.len(),
                status.as_mut_ptr(),
            )
        };
        assert_eq!(status[0], 0, "{status:?}");
    }
    buffers
}

#[test]
fn dependent_residual_rmsnorm_numerical_cpu() {
    let case = include_str!(
        "../../../corpus/behavior/device-programs/dependent-residual-rmsnorm/main.fab"
    );
    let source = case.split_once("+++ faber\n").unwrap().1;
    let kernels = lower_for_targets("dependent residual rmsnorm", source, true);
    for (name, x, y) in [
        (
            "vector",
            vec![1.0, 2.0, 3.0, 4.0],
            vec![0.5, -1.0, 2.0, -2.0],
        ),
        (
            "batch",
            vec![1.0, 2.0, 3.0, 4.0, 2.0, -1.0, 0.5, 3.0],
            vec![0.5, -1.0, 2.0, -2.0, -1.0, 2.0, 1.5, 1.0],
        ),
    ] {
        let stages: Vec<_> = kernels
            .iter()
            .filter(|(symbol, _, _)| symbol == name)
            .collect();
        assert_eq!(stages.len(), 3);
        let weights = [1.0, 2.0, 0.5, 3.0];
        let count = x.len();
        let to_bytes = |values: &[f32]| {
            values
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>()
        };
        let mut device = std::collections::BTreeMap::new();
        for (_, unit, _) in &stages {
            for resource in &unit.resources {
                device.entry(resource.buffer.id).or_insert_with(|| {
                    match resource.buffer.name.as_str() {
                        "x" => to_bytes(&x),
                        "y" => to_bytes(&y),
                        "w" => to_bytes(&weights),
                        _ => vec![0; count * 4],
                    }
                });
            }
        }
        for (_, unit, programs) in &stages {
            let bindings = unit
                .resources
                .iter()
                .map(|resource| {
                    (
                        format!("b{}", resource.binding.binding),
                        device[&resource.buffer.id].clone(),
                    )
                })
                .collect();
            let actual = run_residual_clif(&programs[0], bindings);
            for resource in &unit.resources {
                if resource.access != radix_mir::MirKernelResourceAccess::Read {
                    device.insert(
                        resource.buffer.id,
                        actual[&format!("b{}", resource.binding.binding)].clone(),
                    );
                }
            }
        }
        let output = |name: &str| {
            let resource = stages
                .iter()
                .flat_map(|(_, unit, _)| &unit.resources)
                .find(|resource| resource.buffer.name == name)
                .unwrap();
            read_f32s(&device[&resource.buffer.id])
        };
        let residual = output("z");
        let normalized = output("n");
        for row in 0..count / 4 {
            let denom = ((0..4)
                .map(|j| (x[4 * row + j] + y[4 * row + j]).powi(2))
                .sum::<f32>()
                / 4.0
                + 0.01)
                .sqrt();
            for j in 0..4 {
                let i = 4 * row + j;
                let expected = x[i] + y[i];
                assert!((residual[i] - expected).abs() < 0.0001);
                assert!(
                    (normalized[i] - expected * weights[j] / denom).abs() < 0.0001,
                    "{name} {i}: {:?}",
                    normalized
                );
            }
        }
    }
}

#[test]
fn dependent_residual_rmsnorm_alias_outputs_rejected() {
    let case = include_str!(
        "../../../corpus/behavior/device-programs/dependent-residual-rmsnorm/main.fab"
    );
    let source = case.split_once("+++ faber\n").unwrap().1;
    for (call, code) in [
        ("vector(x, y, w, mut z, mut z)", "E1532"),
        ("vector(z, y, w, mut z, mut n)", "E1559"),
    ] {
        let source = source.replace("vector(x, y, w, mut z, mut n)", call);
        let pack = LocalePack::from_toml_path(workspace_locale_pack_path("en")).unwrap();
        let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(&source, &pack));
        assert!(parsed.errors.is_empty());
        let mut config = PassConfig::for_target(CodegenTarget::MirClif);
        config.locale_pack = Some(pack);
        let analysis = radix_semantic::analyze(
            parsed.program.as_ref().unwrap(),
            &config,
            &mut parsed.interner,
        );
        assert!(
            analysis
                .diagnostics
                .iter()
                .any(|diagnostic| diagnostic.diagnostic_id.is_some_and(|id| id.code() == code)),
            "expected {code}: {:?}",
            analysis.diagnostics
        );
    }
}
