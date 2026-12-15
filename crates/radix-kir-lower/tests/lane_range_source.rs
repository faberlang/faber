//! Size-generic range lanes through the real device pipeline and KIR oracle.
use radix_hir::LibraryRegistry;
use radix_kir::ScalarType;
use radix_kir::ir::StorePolicy;
use radix_kir_lower::CollectionKernelPlan;
use radix_kir_lower::device_program::{
    DeviceProgramBuildOptions, DeviceProgramLifetime, build_device_program_with_emissions,
};
use radix_kir_oracle::{Buffer, Memory, Value};
use radix_mir_lower::lower::{MirLoweringOptions, lower_analyzed_unit};
use radix_runtime_contract::display_tokens::DisplayTokens;
use radix_semantic::analyzed_application::{AnalysisStamp, AnalyzedModuleApplicationView};
use radix_semantic::capability::FunctionProvenanceTable;
use radix_semantic::locale::{LocalePack, workspace_locale_pack_path};
use radix_semantic::{FunctionFactTable, PassConfig, QualifiedIdentityTable, ResolvedUseIndex};

const SOURCE: &str = r#"
@ public
kernel prefix<size H, size C>(tensor<f32, [H,C]> x, mut tensor<f32, [H,C]> y) → void {
    for exclusive H thread lane let h {
        for exclusive C let c {
            y[[h,c]] ← x[[h,c]]
        }
    }
}
main {
    let tensor<f32, [129,7]> x ← tf32[129,7] {}
    mut tensor<f32, [129,7]> y ← tf32[129,7] {}
    prefix(x, mut y)
}
"#;
const SHAPE: [usize; 2] = [129, 7];

/// Lower the source through the device pipeline.
fn with_range_kernel<R>(
    source: &str,
    f: impl for<'a> FnOnce(
        &'a radix_mir::ValidatedMir<'a>,
        &'a radix_lexer::Interner,
        &'a radix_mir::device::MirDeviceFunctionMetadataMap,
        &'a radix_kir_lower::KernelUnit,
        &'a radix_kir_lower::KernelEmission,
    ) -> R,
) -> R {
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path("en")).expect("locale");
    let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(source, &pack));
    assert!(parsed.errors.is_empty(), "parse: {:?}", parsed.errors);
    let mut config = PassConfig::for_target(radix_target::Target::MirClif);
    config.locale_pack = Some(pack);
    let analysis = radix_semantic::analyze(
        parsed.program.as_ref().unwrap(),
        &config,
        &mut parsed.interner,
    );
    assert!(analysis.success(), "semantic: {:?}", analysis.diagnostics);
    let libraries = LibraryRegistry::default();
    let view = AnalyzedModuleApplicationView {
        stamp: AnalysisStamp::from_persisted(1),
        hir: analysis.hir.as_ref().unwrap(),
        types: &analysis.types,
        shape_obligations: &analysis.shape_obligations,
        kernel_requirements: &analysis.kernel_requirements,
        kernel_eligibility: &analysis.kernel_eligibility,
        tensor_edge_policies: &analysis.tensor_edge_policies,
        resolver: &analysis.resolver,
        annotation_contracts: &analysis.annotation_contracts,
        libraries: &libraries,
        function_facts: &FunctionFactTable::default(),
        resolved_uses: &ResolvedUseIndex::default(),
        qualified_identities: &QualifiedIdentityTable::default(),
        package_import_identities: None,
        provenance: &FunctionProvenanceTable::default(),
        radix_lanes: &analysis.radix_lanes,
        gpu_builtins: &analysis.gpu_builtins,
        cli_program: None,
        display_tokens: &DisplayTokens::latin(),
        interner: &parsed.interner,
    };
    let lowered = lower_analyzed_unit(view, MirLoweringOptions::default()).expect("MIR lowering");
    let (device, _, emissions) = build_device_program_with_emissions(
        &lowered.validated,
        &lowered.interner,
        &lowered.companions,
        None,
        DeviceProgramLifetime::SingleRun,
        &lowered.device_function_metadata,
        &DeviceProgramBuildOptions::default(),
        None,
    )
    .expect("device program");
    assert_eq!(
        device.kernels.len(),
        1,
        "the package lowers its one lane kernel: {:?}",
        device
            .kernels
            .iter()
            .map(|unit| &unit.entry)
            .collect::<Vec<_>>()
    );
    let lowers_prefix = lowered
        .validated
        .program()
        .functions
        .iter()
        .any(|function| {
            function.id == device.kernels[0].function
                && function
                    .name
                    .is_some_and(|name| lowered.interner.resolve(name) == "prefix")
        });
    assert!(lowers_prefix, "the one kernel is `prefix`");
    f(
        &lowered.validated,
        &lowered.interner,
        &lowered.device_function_metadata,
        &device.kernels[0],
        &emissions[0],
    )
}

fn f32_buffer(values: &[f32]) -> Buffer {
    let mut buffer = Buffer::zeroed(ScalarType::F32, values.len());
    for (index, value) in values.iter().enumerate() {
        buffer
            .write(index as i128, &Value::F32(*value), StorePolicy::Plain)
            .unwrap();
    }
    buffer
}

#[test]
fn generic_range_lane_launch_and_oracle() {
    use radix_kir::{Determinism, Target};
    with_range_kernel(SOURCE, |validated, _, metadata, kernel, emission| {
        assert!(
            matches!(&kernel.plan, CollectionKernelPlan::LaneGrid { head_axes, .. } if head_axes.len() == 1),
            "{:?}",
            kernel.plan
        );
        let shape = SHAPE.map(|x| x as u64).to_vec();
        let geometry = radix_kir_lower::device_program::launch_geometry::geometry_for_call(
            kernel,
            &[shape.clone(), shape],
        )
        .unwrap();
        assert!(geometry.block[0] > 1, "{geometry:?}");
        assert!(
            u64::from(geometry.block[0]) * u64::from(geometry.grid[0]) >= SHAPE[0] as u64,
            "{geometry:?}"
        );
        assert!(
            u64::from(geometry.block[0]) * u64::from(geometry.grid[0])
                < (SHAPE[0] * SHAPE[1]) as u64,
            "{geometry:?}"
        );
        let input: Vec<f32> = (0..SHAPE[0] * SHAPE[1])
            .map(|i| (i as f32) * 0.25 - 13.0)
            .collect();
        for target in [Target::metal(), Target::nvptx_sm80()] {
            let programs = radix_kir_lower::profile::lower_kernel(
                validated,
                metadata,
                kernel,
                emission,
                &target,
                Determinism::Bounded,
            )
            .unwrap();
            assert_eq!(programs.len(), 1);
            radix_kir::validate(&programs[0], &target).unwrap();
            fn has_loop(block: &radix_kir::ir::Block) -> bool {
                block.iter().any(|stmt| match stmt {
                    radix_kir::ir::Stmt::Loop { .. } | radix_kir::ir::Stmt::For { .. } => true,
                    radix_kir::ir::Stmt::If {
                        then_block,
                        else_block,
                        ..
                    } => has_loop(then_block) || has_loop(else_block),
                    _ => false,
                })
            }
            assert!(
                has_loop(&programs[0].stages[0].kernel().unwrap().body),
                "inner loop remains sequential"
            );
            let extents = radix_kir::NamedExtents::new()
                .with("b0", 0, SHAPE[0] as u64)
                .with("b0", 1, SHAPE[1] as u64)
                .with("b1", 0, SHAPE[0] as u64)
                .with("b1", 1, SHAPE[1] as u64);
            let (block, grid) = programs[0].stages[0].launch.eval(&extents).unwrap();
            assert!(block[0] > 1, "{} {block:?} {grid:?}", target.id);
            assert!(
                block[0] * grid[0] >= SHAPE[0] as u64
                    && block[0] * grid[0] < (SHAPE[0] * SHAPE[1]) as u64,
                "{} {block:?} {grid:?}",
                target.id
            );
            let mut memory = Memory::new()
                .with_buffer("b0", f32_buffer(&input))
                .with_buffer("b1", Buffer::zeroed(ScalarType::F32, input.len()));
            for name in ["b0", "b1"] {
                memory = memory.with_extent(name, 0, SHAPE[0] as u64).with_extent(
                    name,
                    1,
                    SHAPE[1] as u64,
                );
            }
            let run = radix_kir_oracle::run_legalized(&programs[0], &target, &mut memory).unwrap();
            assert_eq!(run.fault, None);
            let actual: Vec<_> = (0..input.len())
                .map(
                    |i| match memory.buffer("b1").unwrap().read(i as i128).unwrap() {
                        Value::F32(v) => v,
                        v => panic!("{v:?}"),
                    },
                )
                .collect();
            assert_eq!(actual, input, "{}", target.id);
        }
    });
}

#[test]
fn generic_range_lane_preserves_sequential_prefix_order() {
    let source = SOURCE.replace("y[[h,c]] ← x[[h,c]]", "if c ≻ 0 {\n                y[[h,c]] ← y[[h,c - 1]] + x[[h,c]]\n            } else {\n                y[[h,c]] ← x[[h,c]]\n            }");
    with_range_kernel(&source, |validated, _, metadata, kernel, emission| {
        let input: Vec<f32> = (0..SHAPE[0] * SHAPE[1])
            .map(|i| (i % 17) as f32 - 8.0)
            .collect();
        let expected: Vec<f32> = input
            .chunks(SHAPE[1])
            .flat_map(|row| {
                let mut sum = 0.0;
                row.iter().map(move |x| {
                    sum += x;
                    sum
                })
            })
            .collect();
        for target in [radix_kir::Target::metal(), radix_kir::Target::nvptx_sm80()] {
            let programs = radix_kir_lower::profile::lower_kernel(
                validated,
                metadata,
                kernel,
                emission,
                &target,
                radix_kir::Determinism::Bounded,
            )
            .unwrap();
            let mut memory = Memory::new()
                .with_buffer("b0", f32_buffer(&input))
                .with_buffer("b1", Buffer::zeroed(ScalarType::F32, input.len()));
            for name in ["b0", "b1"] {
                memory = memory.with_extent(name, 0, SHAPE[0] as u64).with_extent(
                    name,
                    1,
                    SHAPE[1] as u64,
                );
            }
            let run = radix_kir_oracle::run_legalized(&programs[0], &target, &mut memory).unwrap();
            assert_eq!(run.fault, None);
            let actual: Vec<_> = (0..input.len())
                .map(
                    |i| match memory.buffer("b1").unwrap().read(i as i128).unwrap() {
                        Value::F32(v) => v,
                        v => panic!("{v:?}"),
                    },
                )
                .collect();
            assert_eq!(actual, expected, "{}", target.id);
        }
    });
}

#[test]
fn generic_range_lane_singleton_domains() {
    for shape in [[1_usize, 7_usize], [65, 1]] {
        let source = SOURCE.replace("129,7", &format!("{},{}", shape[0], shape[1]));
        with_range_kernel(&source, |validated, _, metadata, kernel, emission| {
            let shape64 = shape.map(|n| n as u64).to_vec();
            let geometry = radix_kir_lower::device_program::launch_geometry::geometry_for_call(
                kernel,
                &[shape64.clone(), shape64],
            )
            .unwrap();
            assert!(u64::from(geometry.block[0]) * u64::from(geometry.grid[0]) >= shape[0] as u64);
            let input: Vec<f32> = (0..shape[0] * shape[1]).map(|i| i as f32 + 1.0).collect();
            for target in [radix_kir::Target::metal(), radix_kir::Target::nvptx_sm80()] {
                let programs = radix_kir_lower::profile::lower_kernel(
                    validated,
                    metadata,
                    kernel,
                    emission,
                    &target,
                    radix_kir::Determinism::Bounded,
                )
                .unwrap();
                let mut memory = Memory::new()
                    .with_buffer("b0", f32_buffer(&input))
                    .with_buffer("b1", Buffer::zeroed(ScalarType::F32, input.len()));
                for name in ["b0", "b1"] {
                    memory = memory.with_extent(name, 0, shape[0] as u64).with_extent(
                        name,
                        1,
                        shape[1] as u64,
                    );
                }
                let run =
                    radix_kir_oracle::run_legalized(&programs[0], &target, &mut memory).unwrap();
                assert_eq!(run.fault, None, "{} {shape:?}", target.id);
                let actual: Vec<_> = (0..input.len())
                    .map(
                        |i| match memory.buffer("b1").unwrap().read(i as i128).unwrap() {
                            Value::F32(v) => v,
                            v => panic!("{v:?}"),
                        },
                    )
                    .collect();
                assert_eq!(actual, input, "{} {shape:?}", target.id);
            }
        });
    }
}
