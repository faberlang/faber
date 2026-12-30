//! End-to-end device-program and KIR lowering proofs for size-generic
//! shared-input GEMV (`qkv_proj`) on NVPTX, AMDGCN, WGSL, Metal, and CPU,
//! including refusal to decomposed per-output launches when disabled or when
//! the fused launch exceeds a profile's grid limit.

use radix_hir::LibraryRegistry;
use radix_kir::ir::Rounding;
use radix_kir::printer::Printer;
use radix_kir::semantics::{bf16_to_f32, f32_to_bf16, f32_to_f16, half_to_f32};
use radix_kir::{Determinism, KernelTier, ScalarType, Size, Target as KirTarget, validate};
use radix_kir_clif::kir::ClifPrinter;
use radix_kir_lower::CollectionKernelPlan;
use radix_kir_lower::LowerError;
use radix_kir_lower::device_program::{
    DeviceProgramBuildOptions, DeviceProgramLifetime, SharedInputGemvGridLimit,
    build_device_program_with_emissions,
};
use radix_kir_lower::gemv::{CrossLaneFold, GemvProduct, GemvSpec, build as build_gemv};
use radix_kir_lower::gemv_recipe::{gemv_operands, lower_gemv_kernel};
use radix_kir_lower::profile::lower_kernel as lower_profile_kernel;
use radix_kir_lower::profile_resources::resource_elems;
use radix_kir_lower::recipes::buffer_name;
use radix_kir_oracle::{Buffer, Memory, run as run_oracle};
use radix_mir::abi::MirKernelResourceKind;
use radix_mir_lower::lower::{LoweredMirUnit, MirLoweringOptions, lower_analyzed_unit};
use radix_runtime_contract::display_tokens::DisplayTokens;
use radix_semantic::analyzed_application::{AnalysisStamp, AnalyzedModuleApplicationView};
use radix_semantic::capability::FunctionProvenanceTable;
use radix_semantic::locale::{LocalePack, workspace_locale_pack_path};
use radix_semantic::{FunctionFactTable, PassConfig, QualifiedIdentityTable, ResolvedUseIndex};
use radix_target::Target;

const QKV_CASE: &str = include_str!(
    "../../../corpus/behavior/device-programs/shared-input-qkv-matches-three-launches/main.fab"
);

fn console_free_body(case: &str) -> String {
    case.split_once("+++ faber\n")
        .unwrap()
        .1
        .split("\n+++ ")
        .next()
        .unwrap()
        .replace("import from \"norma:console\"\n\n", "")
        .replace("console.out ⇇ \"§\\n\"(misses)", "assert misses ≡ 0")
        .to_owned()
}

fn with_lowered_source<R>(source: &str, f: impl FnOnce(&LoweredMirUnit<'_>) -> R) -> R {
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path("en")).expect("locale");
    let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(source, &pack));
    assert!(parsed.errors.is_empty(), "parse: {:?}", parsed.errors);
    let mut config = PassConfig::for_target(Target::MirClif);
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
    f(&lowered)
}

fn qkv_units<'a>(
    lowered: &'a LoweredMirUnit<'_>,
    program: &'a radix_kir_lower::device_program::DeviceProgram,
    emissions: &'a [radix_kir_lower::KernelEmission],
) -> Vec<(
    &'a radix_kir_lower::KernelUnit,
    &'a radix_kir_lower::KernelEmission,
)> {
    program
        .kernels
        .iter()
        .zip(emissions)
        .filter(|(unit, _)| {
            lowered
                .validated
                .program()
                .functions
                .iter()
                .find(|f| f.id == unit.function)
                .and_then(|f| f.name)
                .map(|sym| lowered.interner.resolve(sym))
                .is_some_and(|name| name.starts_with("qkv_proj"))
        })
        .collect()
}

/// A size-generic three-contraction `qkv_proj` from real Faber source fuses
/// into one `SharedInputGemv` device-program unit carrying every output and one
/// shared input binding on NVPTX, AMDGCN, WGSL, Metal, and Cranelift, with no
/// runtime-extent bindings; when refused (option off or grid limit exceeded),
/// it decomposes cleanly into three `TiledMatMul` units with no dropped output.
#[test]
fn generic_qkv_proj_fuses_on_nvptx_amdgcn_wgsl_and_decomposes_when_refused() {
    with_lowered_source(&console_free_body(QKV_CASE), |lowered| {
        for target in [
            KirTarget::nvptx_sm80(),
            KirTarget::amdgcn_gfx942(),
            KirTarget::wgsl(),
            KirTarget::metal(),
            KirTarget::cranelift(),
        ] {
            let limit = SharedInputGemvGridLimit::for_target(&target).expect("GEMV-capable target");
            let options = DeviceProgramBuildOptions {
                shared_input_gemv: true,
                shared_input_gemv_grid_limit: Some(limit),
                split_recipes: true,
                ..DeviceProgramBuildOptions::default()
            };
            let (device, _, emissions) = build_device_program_with_emissions(
                &lowered.validated,
                &lowered.interner,
                &lowered.companions,
                None,
                DeviceProgramLifetime::SingleRun,
                &lowered.device_function_metadata,
                &options,
                None,
            )
            .expect("fused device program");
            let units = qkv_units(lowered, &device, &emissions);
            assert_eq!(
                units.len(),
                1,
                "{}: expected 1 fused unit for qkv_proj, got {:?}",
                target.id,
                units.iter().map(|(u, _)| &u.entry).collect::<Vec<_>>()
            );
            let (unit, emission) = units[0];
            assert!(
                !unit.entry.contains("__"),
                "{}: fused unit must not carry decomposed suffix: {}",
                target.id,
                unit.entry
            );
            let CollectionKernelPlan::SharedInputGemv(plan) = &unit.plan else {
                panic!(
                    "{}: expected SharedInputGemv plan, got {:?}",
                    target.id, unit.plan
                );
            };
            assert_eq!(plan.width, 7);
            assert_eq!(
                plan.products.iter().map(|p| p.rows).collect::<Vec<_>>(),
                vec![10, 5, 5],
                "{}: every output must be carried in source order",
                target.id
            );
            assert_eq!(
                unit.resources.len(),
                7,
                "{}: 3 weights + 1 input + 3 outputs",
                target.id
            );
            assert!(
                emission
                    .signature
                    .resources()
                    .all(|r| r.kind == MirKernelResourceKind::StorageBuffer),
                "{}: shared-input GEMV must never gain a runtime-extent binding",
                target.id
            );

            let elems = resource_elems(unit, lowered.validated.validation().types.as_table());
            let kir = lower_gemv_kernel(
                &unit.entry,
                &unit.plan,
                None,
                &elems,
                &target,
                KernelTier::Default,
                Determinism::Bounded,
            )
            .unwrap_or_else(|e| panic!("{}: lower_gemv_kernel failed: {e}", target.id));
            assert_eq!(kir.stages.len(), 1, "{}", target.id);

            match target.kind {
                radix_kir::TargetKind::Nvptx => {
                    validate(&kir, &target).expect("nvptx KIR validates");
                }
                radix_kir::TargetKind::Amdgcn(_) => {
                    validate(&kir, &target).expect("amdgcn KIR validates");
                }
                radix_kir::TargetKind::Metal => {
                    validate(&kir, &target).expect("metal KIR validates");
                    assert_eq!(kir.stages.len(), 1);
                }
                radix_kir::TargetKind::Cranelift => {
                    validate(&kir, &target).expect("cranelift KIR validates");
                    let clif = ClifPrinter.print(&kir, &target).expect("CLIF prints");
                    assert_eq!(clif.stages.len(), 1);
                }
                radix_kir::TargetKind::Wgsl => {
                    let kernel = kir.stages[0].kernel().expect("kernel stage");
                    let buffers: Vec<&str> = kernel
                        .params
                        .iter()
                        .filter_map(|p| match p {
                            radix_kir::Param::Buffer { name, .. } => Some(name.as_str()),
                            _ => None,
                        })
                        .collect();
                    assert_eq!(
                        buffers.len(),
                        7,
                        "wgsl fused stage must carry all 7 buffers"
                    );
                }
            }
        }

        // Refusal via `shared_input_gemv: false` and via a tight grid limit both
        // preserve every output as three decomposed `TiledMatMul` units.
        for (label, options) in [
            (
                "fold disabled",
                DeviceProgramBuildOptions {
                    shared_input_gemv: false,
                    split_recipes: true,
                    ..DeviceProgramBuildOptions::default()
                },
            ),
            (
                "grid limit exceeded",
                DeviceProgramBuildOptions {
                    shared_input_gemv: true,
                    // `[10, 5, 5]` at 4 rows/workgroup needs 3 + 2 + 2 = 7 tiles > 4.
                    shared_input_gemv_grid_limit: Some(SharedInputGemvGridLimit {
                        rows_per_group: 4,
                        max_grid: 4,
                        max_storage_buffers: 31,
                    }),
                    split_recipes: true,
                    ..DeviceProgramBuildOptions::default()
                },
            ),
            (
                "binding limit exceeded",
                DeviceProgramBuildOptions {
                    shared_input_gemv: true,
                    // 3 outputs + 3 weights + 1 shared input = 7 storage buffers > 6.
                    shared_input_gemv_grid_limit: Some(SharedInputGemvGridLimit {
                        rows_per_group: 4,
                        max_grid: 65_535,
                        max_storage_buffers: 6,
                    }),
                    split_recipes: true,
                    ..DeviceProgramBuildOptions::default()
                },
            ),
        ] {
            let (device, _, emissions) = build_device_program_with_emissions(
                &lowered.validated,
                &lowered.interner,
                &lowered.companions,
                None,
                DeviceProgramLifetime::SingleRun,
                &lowered.device_function_metadata,
                &options,
                None,
            )
            .unwrap_or_else(|e| panic!("{label}: device program failed: {e:?}"));
            let units = qkv_units(lowered, &device, &emissions);
            assert_eq!(units.len(), 3, "{label}: expected 3 decomposed units");
            assert!(
                units
                    .iter()
                    .all(|(u, _)| matches!(u.plan, CollectionKernelPlan::TiledMatMul(_))),
                "{label}: expected all decomposed units to be TiledMatMul"
            );
        }
    });
}

/// A shared-input contraction whose fused workgroup count overflows WGSL's
/// 65,535 grid limit (while each individual output fits) keeps decomposition
/// under WGSL's profile limit and fuses into one unit on NVPTX and AMDGCN.
#[test]
fn shared_input_gemv_overflowing_wgsl_grid_limit_decomposes_on_wgsl_and_fuses_on_nvptx_amdgcn() {
    let source = r#"
@ public
kernel huge_pair(tensor<f32, [5000000, 2]> a, tensor<f32, [5000000, 2]> b, tensor<f32, [2]> x, mut tensor<f32, [5000000]> y, mut tensor<f32, [5000000]> z) → void {
    y ⇇ a ⋅ x
    z ⇇ b ⋅ x
}

main {
    let tensor<f32, [5000000, 2]> a ← empty
    let tensor<f32, [5000000, 2]> b ← empty
    let tensor<f32, [2]> x ← empty
    mut tensor<f32, [5000000]> y ← empty
    mut tensor<f32, [5000000]> z ← empty
    huge_pair(a, b, x, mut y, mut z)
}
"#;
    with_lowered_source(source, |lowered| {
        let wgsl_options = DeviceProgramBuildOptions {
            shared_input_gemv: true,
            shared_input_gemv_grid_limit: SharedInputGemvGridLimit::for_target(&KirTarget::wgsl()),
            split_recipes: true,
            ..DeviceProgramBuildOptions::default()
        };
        let (wgsl_device, _, _) = build_device_program_with_emissions(
            &lowered.validated,
            &lowered.interner,
            &lowered.companions,
            None,
            DeviceProgramLifetime::SingleRun,
            &lowered.device_function_metadata,
            &wgsl_options,
            None,
        )
        .expect("wgsl decomposed device program");
        assert_eq!(
            wgsl_device.kernels.len(),
            2,
            "wgsl must decompose when fused workgroups (78,126) exceed max_grid[0] (65,535)"
        );
        assert!(
            wgsl_device
                .kernels
                .iter()
                .all(|u| matches!(u.plan, CollectionKernelPlan::TiledMatMul(_))),
            "wgsl decomposed kernels must be TiledMatMul"
        );

        for target in [KirTarget::nvptx_sm80(), KirTarget::amdgcn_gfx942()] {
            let options = DeviceProgramBuildOptions {
                shared_input_gemv: true,
                shared_input_gemv_grid_limit: SharedInputGemvGridLimit::for_target(&target),
                split_recipes: true,
                ..DeviceProgramBuildOptions::default()
            };
            let (device, _, _) = build_device_program_with_emissions(
                &lowered.validated,
                &lowered.interner,
                &lowered.companions,
                None,
                DeviceProgramLifetime::SingleRun,
                &lowered.device_function_metadata,
                &options,
                None,
            )
            .expect("gpu fused device program");
            assert_eq!(
                device.kernels.len(),
                1,
                "{}: must fuse within its max_grid[0]",
                target.id
            );
            assert!(matches!(
                device.kernels[0].plan,
                CollectionKernelPlan::SharedInputGemv(_)
            ));
        }
    });
}

/// A four-output shared-input contraction needs 9 storage buffers (1 input +
/// 4 weights + 4 outputs), exceeding WGSL's 8-storage-buffer default limit:
/// WGSL refuses the fold and decomposes into 4 `TiledMatMul` units while
/// NVPTX and AMDGCN fuse it into 1 `SharedInputGemv` unit.
#[test]
fn shared_input_gemv_overflowing_wgsl_binding_limit_decomposes_on_wgsl_and_fuses_on_nvptx_amdgcn() {
    let source = r#"
@ public
kernel quad_proj(
    tensor<f32, [8, 4]> w0,
    tensor<f32, [8, 4]> w1,
    tensor<f32, [8, 4]> w2,
    tensor<f32, [8, 4]> w3,
    tensor<f32, [4]> x,
    mut tensor<f32, [8]> y0,
    mut tensor<f32, [8]> y1,
    mut tensor<f32, [8]> y2,
    mut tensor<f32, [8]> y3
) → void {
    y0 ⇇ w0 ⋅ x
    y1 ⇇ w1 ⋅ x
    y2 ⇇ w2 ⋅ x
    y3 ⇇ w3 ⋅ x
}

main {
    let tensor<f32, [8, 4]> w0 ← empty
    let tensor<f32, [8, 4]> w1 ← empty
    let tensor<f32, [8, 4]> w2 ← empty
    let tensor<f32, [8, 4]> w3 ← empty
    let tensor<f32, [4]> x ← empty
    mut tensor<f32, [8]> y0 ← empty
    mut tensor<f32, [8]> y1 ← empty
    mut tensor<f32, [8]> y2 ← empty
    mut tensor<f32, [8]> y3 ← empty
    quad_proj(w0, w1, w2, w3, x, mut y0, mut y1, mut y2, mut y3)
}
"#;
    with_lowered_source(source, |lowered| {
        let wgsl_options = DeviceProgramBuildOptions {
            shared_input_gemv: true,
            shared_input_gemv_grid_limit: SharedInputGemvGridLimit::for_target(&KirTarget::wgsl()),
            split_recipes: true,
            ..DeviceProgramBuildOptions::default()
        };
        let (wgsl_device, _, _) = build_device_program_with_emissions(
            &lowered.validated,
            &lowered.interner,
            &lowered.companions,
            None,
            DeviceProgramLifetime::SingleRun,
            &lowered.device_function_metadata,
            &wgsl_options,
            None,
        )
        .expect("wgsl decomposed device program");
        assert_eq!(
            wgsl_device.kernels.len(),
            4,
            "wgsl must decompose when 9 storage buffers exceed maxStorageBuffersPerShaderStage (8)"
        );
        assert!(
            wgsl_device
                .kernels
                .iter()
                .all(|u| matches!(u.plan, CollectionKernelPlan::TiledMatMul(_))),
            "wgsl decomposed kernels must be TiledMatMul"
        );

        for target in [KirTarget::nvptx_sm80(), KirTarget::amdgcn_gfx942()] {
            let options = DeviceProgramBuildOptions {
                shared_input_gemv: true,
                shared_input_gemv_grid_limit: SharedInputGemvGridLimit::for_target(&target),
                split_recipes: true,
                ..DeviceProgramBuildOptions::default()
            };
            let (device, _, _) = build_device_program_with_emissions(
                &lowered.validated,
                &lowered.interner,
                &lowered.companions,
                None,
                DeviceProgramLifetime::SingleRun,
                &lowered.device_function_metadata,
                &options,
                None,
            )
            .expect("gpu fused device program");
            assert_eq!(
                device.kernels.len(),
                1,
                "{}: must fuse 4 outputs within its 31-buffer limit",
                target.id
            );
            assert!(matches!(
                device.kernels[0].plan,
                CollectionKernelPlan::SharedInputGemv(_)
            ));
        }
    });
}

fn shared_gemv_case_source(outputs: usize) -> String {
    use std::fmt::Write as _;
    let mut src = String::from("@ public\nkernel proj(\n");
    for i in 0..outputs {
        writeln!(&mut src, "    tensor<f32, [9, 7]> w{i},").unwrap();
    }
    writeln!(&mut src, "    tensor<f32, [7]> x,").unwrap();
    for i in 0..outputs {
        let comma = if i + 1 == outputs { "" } else { "," };
        writeln!(&mut src, "    mut tensor<f32, [9]> y{i}{comma}").unwrap();
    }
    writeln!(&mut src, ") → void {{").unwrap();
    for i in 0..outputs {
        writeln!(&mut src, "    y{i} ⇇ w{i} ⋅ x").unwrap();
    }
    writeln!(&mut src, "}}\n\nmain {{").unwrap();
    for i in 0..outputs {
        writeln!(&mut src, "    let tensor<f32, [9, 7]> w{i} ← empty").unwrap();
    }
    writeln!(&mut src, "    let tensor<f32, [7]> x ← empty").unwrap();
    for i in 0..outputs {
        writeln!(&mut src, "    mut tensor<f32, [9]> y{i} ← empty").unwrap();
    }
    write!(&mut src, "    proj(").unwrap();
    for i in 0..outputs {
        write!(&mut src, "w{i}, ").unwrap();
    }
    write!(&mut src, "x").unwrap();
    for i in 0..outputs {
        write!(&mut src, ", mut y{i}").unwrap();
    }
    writeln!(&mut src, ")\n}}").unwrap();
    src
}

fn direct_gemv_spec(outputs: usize, width: u64) -> GemvSpec {
    GemvSpec {
        name: format!("proj_{outputs}_{width}"),
        input: ("x".to_owned(), radix_kir::ScalarType::F32),
        width: radix_kir::Size::lit(width),
        products: (0..outputs)
            .map(|i| GemvProduct {
                weight: (format!("w{i}"), radix_kir::ScalarType::F32),
                output: (format!("y{i}"), radix_kir::ScalarType::F32),
                rows: radix_kir::Size::lit(9),
            })
            .collect(),
        cross_lane: CrossLaneFold::Defined,
        determinism: Determinism::Bounded,
        scaled: None,
    }
}

/// On Metal and Metal 4, the 31 buffer slots (0..=30) must accommodate data
/// buffers, the mandatory `ROW_WINDOW` constants block (`k_stage`), and any
/// required fault record (`kir_fault`). Fourteen outputs (29 data buffers +
/// constants + fault = 31) fuse into one launch; fifteen outputs (31 data
/// buffers) exceed the Metal binding limit, decompose into 15 lowerable
/// per-output units with every printed slot below 31, and are rejected by
/// direct fused construction. NVPTX still admits 15 fused outputs.
#[test]
fn shared_input_gemv_metal_binding_boundary() {
    let source_14 = shared_gemv_case_source(14);
    with_lowered_source(&source_14, |lowered| {
        for target in [KirTarget::metal(), KirTarget::metal4()] {
            let options = DeviceProgramBuildOptions {
                shared_input_gemv: true,
                shared_input_gemv_grid_limit: SharedInputGemvGridLimit::for_target(&target),
                split_recipes: true,
                ..DeviceProgramBuildOptions::default()
            };
            let (device, _, emissions) = build_device_program_with_emissions(
                &lowered.validated,
                &lowered.interner,
                &lowered.companions,
                None,
                DeviceProgramLifetime::SingleRun,
                &lowered.device_function_metadata,
                &options,
                None,
            )
            .expect("14-output Metal device program");
            assert_eq!(
                device.kernels.len(),
                1,
                "{}: 14 products (29 data buffers) must fuse",
                target.id
            );
            let CollectionKernelPlan::SharedInputGemv(plan) = &device.kernels[0].plan else {
                panic!("{}: expected SharedInputGemv plan", target.id);
            };
            assert_eq!(plan.products.len(), 14, "{}", target.id);

            let programs = lower_profile_kernel(
                &lowered.validated,
                &lowered.device_function_metadata,
                &device.kernels[0],
                &emissions[0],
                &target,
                Determinism::Bounded,
            )
            .unwrap_or_else(|e| panic!("{}: 14-output KIR lowering failed: {e}", target.id));
            assert!(!programs.is_empty(), "{}", target.id);
            for kir in &programs {
                validate(kir, &target).expect("14-output Metal KIR validates");
            }
        }
    });

    let source_15 = shared_gemv_case_source(15);
    with_lowered_source(&source_15, |lowered| {
        for target in [KirTarget::metal(), KirTarget::metal4()] {
            let options = DeviceProgramBuildOptions {
                shared_input_gemv: true,
                shared_input_gemv_grid_limit: SharedInputGemvGridLimit::for_target(&target),
                split_recipes: true,
                ..DeviceProgramBuildOptions::default()
            };
            let (device, _, emissions) = build_device_program_with_emissions(
                &lowered.validated,
                &lowered.interner,
                &lowered.companions,
                None,
                DeviceProgramLifetime::SingleRun,
                &lowered.device_function_metadata,
                &options,
                None,
            )
            .expect("15-output Metal decomposed device program");
            assert_eq!(
                device.kernels.len(),
                15,
                "{}: 15 products must decompose into 15 units",
                target.id
            );
            assert!(
                device
                    .kernels
                    .iter()
                    .all(|unit| matches!(unit.plan, CollectionKernelPlan::TiledMatMul(_))),
                "{}: decomposed units must all be TiledMatMul",
                target.id
            );
            let mut output_buffers = Vec::new();
            for unit in &device.kernels {
                for res in &unit.resources {
                    if res.access != radix_mir::abi::MirKernelResourceAccess::Read
                        && !output_buffers.contains(&&res.buffer)
                    {
                        output_buffers.push(&res.buffer);
                    }
                }
            }
            assert_eq!(
                output_buffers.len(),
                15,
                "{}: decomposition must retain all 15 distinct outputs",
                target.id
            );
            for (unit, emission) in device.kernels.iter().zip(&emissions) {
                let programs = lower_profile_kernel(
                    &lowered.validated,
                    &lowered.device_function_metadata,
                    unit,
                    emission,
                    &target,
                    Determinism::Bounded,
                )
                .unwrap_or_else(|e| {
                    panic!("{}: decomposed unit {} failed: {e}", target.id, unit.entry)
                });
                assert!(!programs.is_empty(), "{}: {}", target.id, unit.entry);
                for kir in &programs {
                    validate(kir, &target).expect("decomposed Metal KIR validates");
                }
            }
        }

        // Direct fused KIR construction must reject 15 products on Metal and Metal 4.
        let unfiltered_options = DeviceProgramBuildOptions {
            shared_input_gemv: true,
            shared_input_gemv_grid_limit: None,
            split_recipes: true,
            ..DeviceProgramBuildOptions::default()
        };
        let (unfiltered_device, _, _) = build_device_program_with_emissions(
            &lowered.validated,
            &lowered.interner,
            &lowered.companions,
            None,
            DeviceProgramLifetime::SingleRun,
            &lowered.device_function_metadata,
            &unfiltered_options,
            None,
        )
        .expect("unfiltered 15-output shared-input GEMV plan");
        assert_eq!(unfiltered_device.kernels.len(), 1);
        let elems = resource_elems(
            &unfiltered_device.kernels[0],
            lowered.validated.validation().types.as_table(),
        );
        for target in [KirTarget::metal(), KirTarget::metal4()] {
            assert!(
                matches!(
                    lower_gemv_kernel(
                        &unfiltered_device.kernels[0].entry,
                        &unfiltered_device.kernels[0].plan,
                        None,
                        &elems,
                        &target,
                        KernelTier::Default,
                        Determinism::Bounded,
                    ),
                    Err(LowerError::Shape { .. })
                ),
                "{}: lower_gemv_kernel must reject 15 fused products",
                target.id
            );
            for width in [7u64, 8u64] {
                assert!(
                    matches!(
                        build_gemv(&direct_gemv_spec(15, width), &target, KernelTier::Default),
                        Err(LowerError::Shape { .. })
                    ),
                    "{}: direct gemv::build must reject 15 products (K={width})",
                    target.id
                );
                assert!(
                    build_gemv(&direct_gemv_spec(14, width), &target, KernelTier::Default).is_ok(),
                    "{}: direct gemv::build must accept 14 products (K={width})",
                    target.id
                );
            }
        }

        // NVPTX still admits all 15 products in one fused launch.
        let nvptx = KirTarget::nvptx_sm80();
        let nvptx_options = DeviceProgramBuildOptions {
            shared_input_gemv: true,
            shared_input_gemv_grid_limit: SharedInputGemvGridLimit::for_target(&nvptx),
            split_recipes: true,
            ..DeviceProgramBuildOptions::default()
        };
        let (nvptx_device, _, nvptx_emissions) = build_device_program_with_emissions(
            &lowered.validated,
            &lowered.interner,
            &lowered.companions,
            None,
            DeviceProgramLifetime::SingleRun,
            &lowered.device_function_metadata,
            &nvptx_options,
            None,
        )
        .expect("15-output NVPTX fused device program");
        assert_eq!(
            nvptx_device.kernels.len(),
            1,
            "nvptx must still fuse 15 products (31 data buffers)"
        );
        let CollectionKernelPlan::SharedInputGemv(plan) = &nvptx_device.kernels[0].plan else {
            panic!("nvptx: expected SharedInputGemv plan");
        };
        assert_eq!(plan.products.len(), 15);
        let programs = lower_profile_kernel(
            &lowered.validated,
            &lowered.device_function_metadata,
            &nvptx_device.kernels[0],
            &nvptx_emissions[0],
            &nvptx,
            Determinism::Bounded,
        )
        .expect("nvptx 15-output KIR lowers");
        assert!(!programs.is_empty());
        for kir in &programs {
            validate(kir, &nvptx).expect("nvptx 15-output KIR validates");
        }
        assert!(
            build_gemv(&direct_gemv_spec(15, 7), &nvptx, KernelTier::Default).is_ok(),
            "nvptx direct gemv::build must accept 15 products"
        );
    });
}

#[test]
fn shared_input_gemv_repeated_weight_decomposes() {
    for (repeated, source) in [
        (
            true,
            r#"
@ public
kernel shared(tf32[7] x, tf32[9, 7] w, mut tf32[9] y, mut tf32[9] z) → void {
    y ⇇ w ⋅ x
    z ⇇ w ⋅ x
}
main {}
"#,
        ),
        (
            false,
            r#"
@ public
kernel shared(tf32[7] x, tf32[9, 7] w, tf32[9, 7] v, mut tf32[9] y, mut tf32[9] z) → void {
    y ⇇ w ⋅ x
    z ⇇ v ⋅ x
}
main {}
"#,
        ),
    ] {
        with_lowered_source(source, |lowered| {
            for target in [
                KirTarget::nvptx_sm80(),
                KirTarget::amdgcn_gfx942(),
                KirTarget::wgsl(),
                KirTarget::metal(),
                KirTarget::cranelift(),
            ] {
                // Metal text also constructs without a target grid limit.
                let limit = if target.kind == radix_kir::TargetKind::Metal {
                    None
                } else {
                    SharedInputGemvGridLimit::for_target(&target)
                };
                let options = DeviceProgramBuildOptions {
                    shared_input_gemv: true,
                    shared_input_gemv_grid_limit: limit,
                    split_recipes: true,
                    ..DeviceProgramBuildOptions::default()
                };
                let (device, _, emissions) = build_device_program_with_emissions(
                    &lowered.validated,
                    &lowered.interner,
                    &lowered.companions,
                    None,
                    DeviceProgramLifetime::SingleRun,
                    &lowered.device_function_metadata,
                    &options,
                    None,
                )
                .expect("device program");
                assert_eq!(
                    device.kernels.len(),
                    if repeated { 2 } else { 1 },
                    "{}",
                    target.id
                );
                if repeated {
                    let mut outputs = Vec::new();
                    for (unit, emission) in device.kernels.iter().zip(&emissions) {
                        assert!(matches!(unit.plan, CollectionKernelPlan::TiledMatMul(_)));
                        outputs.push(
                            unit.resources
                                .iter()
                                .find(|r| r.binding.binding == emission.signature.output.binding)
                                .unwrap()
                                .buffer
                                .name
                                .clone(),
                        );
                        assert!(unit.resources.iter().any(|r| r.buffer.name == "x"));
                        assert!(unit.resources.iter().any(|r| r.buffer.name == "w"));
                        let operands =
                            radix_kir_lower::gemv_recipe::gemv_operands(emission, &unit.plan)
                                .expect("product operands");
                        let elems =
                            resource_elems(unit, lowered.validated.validation().types.as_table());
                        let kir = lower_gemv_kernel(
                            &unit.entry,
                            &unit.plan,
                            Some(operands),
                            &elems,
                            &target,
                            KernelTier::Default,
                            Determinism::Bounded,
                        )
                        .expect("product lowers");
                        if target.kind == radix_kir::TargetKind::Metal {
                            validate(&kir, &target).expect("metal KIR validates");
                            assert_eq!(kir.stages.len(), 1);
                        }
                    }
                    outputs.sort();
                    assert_eq!(outputs, ["y", "z"], "{}", target.id);
                } else {
                    assert!(
                        matches!(
                            device.kernels[0].plan,
                            CollectionKernelPlan::SharedInputGemv(_)
                        ),
                        "{}",
                        target.id
                    );
                    let unit = &device.kernels[0];
                    let elems =
                        resource_elems(unit, lowered.validated.validation().types.as_table());
                    lower_gemv_kernel(
                        &unit.entry,
                        &unit.plan,
                        None,
                        &elems,
                        &target,
                        KernelTier::Default,
                        Determinism::Bounded,
                    )
                    .expect("distinct weights lower fused");
                }
            }
        });
    }
}

/// BF16 and F16 shared-input GEMV (`qkv_proj_bf16`) fuses into one
/// `SharedInputGemv` unit across Metal, NVPTX, AMDGCN, and Cranelift, and
/// both direct and shared-input GEMV programs emit zero fault sites (no
/// `kir_fault` record binding or per-thread checked-subtraction branches).
#[test]
fn bf16_shared_gemv_fuses_and_all_gemv_forms_emit_zero_fault_sites() {
    let source = r#"
@ public
kernel qkv_proj_bf16<size NQ, size NK, size K>(tensor<bf16, [NQ, K]> wq, tensor<bf16, [NK, K]> wk, tensor<bf16, [NK, K]> wv, tensor<f32, [K]> x, mut tensor<f32, [NQ]> q, mut tensor<f32, [NK]> k, mut tensor<f32, [NK]> v) → void {
    q ⇇ wq ⋅ x
    k ⇇ wk ⋅ x
    v ⇇ wv ⋅ x
}

main {
    let tensor<bf16, [16, 16]> wq ← tbf16[16, 16] {}
    let tensor<bf16, [8, 16]> wk ← tbf16[8, 16] {}
    let tensor<bf16, [8, 16]> wv ← tbf16[8, 16] {}
    let tensor<f32, [16]> x ← tf32[16] {}
    mut tensor<f32, [16]> q ← tf32[16] {}
    mut tensor<f32, [8]> k ← tf32[8] {}
    mut tensor<f32, [8]> v ← tf32[8] {}
    qkv_proj_bf16(wq, wk, wv, x, mut q, mut k, mut v)
}
"#;
    with_lowered_source(source, |lowered| {
        for target in [
            KirTarget::metal(),
            KirTarget::nvptx_sm80(),
            KirTarget::amdgcn_gfx942(),
            KirTarget::cranelift(),
        ] {
            let limit = SharedInputGemvGridLimit::for_target(&target).expect("GEMV-capable target");
            let options = DeviceProgramBuildOptions {
                shared_input_gemv: true,
                shared_input_gemv_grid_limit: Some(limit),
                split_recipes: true,
                ..DeviceProgramBuildOptions::default()
            };
            let (device, _, emissions) = build_device_program_with_emissions(
                &lowered.validated,
                &lowered.interner,
                &lowered.companions,
                None,
                DeviceProgramLifetime::SingleRun,
                &lowered.device_function_metadata,
                &options,
                None,
            )
            .expect("fused bf16 device program");
            let units = qkv_units(lowered, &device, &emissions);
            assert_eq!(
                units.len(),
                1,
                "{}: expected 1 fused bf16 QKV unit",
                target.id
            );
            let (unit, _) = units[0];
            assert!(
                matches!(unit.plan, CollectionKernelPlan::SharedInputGemv(_)),
                "{}: expected SharedInputGemv plan, got {:?}",
                target.id,
                unit.plan
            );
            let elems = resource_elems(unit, lowered.validated.validation().types.as_table());
            let kir = lower_gemv_kernel(
                &unit.entry,
                &unit.plan,
                None,
                &elems,
                &target,
                KernelTier::Default,
                Determinism::Bounded,
            )
            .expect("bf16 shared GEMV lowers");
            validate(&kir, &target).expect("bf16 shared GEMV KIR validates");
            for stage in &kir.stages {
                assert!(
                    !stage
                        .kernel()
                        .expect("kernel stage")
                        .faults_with_scratch(&kir.scratch),
                    "{}: shared bf16 GEMV stage must not bind kir_fault",
                    target.id
                );
            }
        }
    });

    // Direct single-product GEMV (with partition slab origins) must also have
    // zero fault sites across f32/f16/bf16 and aligned/unaligned widths.
    for target in [KirTarget::metal(), KirTarget::cranelift()] {
        for weight_ty in [
            radix_kir::ScalarType::F32,
            radix_kir::ScalarType::F16,
            radix_kir::ScalarType::Bf16,
        ] {
            for width in [16u64, 7u64] {
                let spec = GemvSpec {
                    name: format!("gemv_{weight_ty:?}_{width}"),
                    input: ("x".to_owned(), radix_kir::ScalarType::F32),
                    width: radix_kir::Size::lit(width),
                    products: vec![GemvProduct {
                        weight: ("w".to_owned(), weight_ty),
                        output: ("y".to_owned(), radix_kir::ScalarType::F32),
                        rows: radix_kir::Size::lit(32),
                    }],
                    cross_lane: CrossLaneFold::Defined,
                    determinism: Determinism::Bounded,
                    scaled: None,
                };
                let kir = build_gemv(&spec, &target, KernelTier::Default).expect("direct GEMV");
                validate(&kir, &target).expect("direct GEMV KIR validates");
                for stage in &kir.stages {
                    assert!(
                        !stage
                            .kernel()
                            .expect("kernel stage")
                            .faults_with_scratch(&kir.scratch),
                        "{}: direct {weight_ty:?} K={width} GEMV must not bind kir_fault",
                        target.id
                    );
                }
            }
        }
    }
}

fn encode_float_buffer(elem: ScalarType, values: &[f32]) -> Buffer {
    let mut bytes = Vec::with_capacity(values.len() * elem.size_bytes() as usize);
    for &value in values {
        match elem {
            ScalarType::F32 => bytes.extend_from_slice(&value.to_le_bytes()),
            ScalarType::F16 => {
                bytes.extend_from_slice(&f32_to_f16(value, Rounding::NearestEven).to_le_bytes());
            }
            ScalarType::Bf16 => {
                bytes.extend_from_slice(&f32_to_bf16(value, Rounding::NearestEven).to_le_bytes());
            }
            other => panic!("unexpected GEMV element type: {other:?}"),
        }
    }
    Buffer::from_bytes(elem, bytes)
}

fn decode_float_buffer(buffer: &Buffer) -> Vec<f32> {
    match buffer.elem() {
        ScalarType::F32 => buffer
            .bytes()
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect(),
        ScalarType::F16 => buffer
            .bytes()
            .chunks_exact(2)
            .map(|b| half_to_f32(u16::from_le_bytes([b[0], b[1]])))
            .collect(),
        ScalarType::Bf16 => buffer
            .bytes()
            .chunks_exact(2)
            .map(|b| bf16_to_f32(u16::from_le_bytes([b[0], b[1]])))
            .collect(),
        other => panic!("unexpected GEMV element type: {other:?}"),
    }
}

fn gemv_cpu_reference(
    weights: &Buffer,
    input: &Buffer,
    rows: usize,
    width: usize,
    out_elem: ScalarType,
) -> Vec<u8> {
    let w = decode_float_buffer(weights);
    let x = decode_float_buffer(input);
    let out: Vec<f32> = (0..rows)
        .map(|row| {
            let start = row * width;
            (0..width).fold(0.0_f32, |acc, col| acc + w[start + col] * x[col])
        })
        .collect();
    encode_float_buffer(out_elem, &out).bytes().to_vec()
}

/// Numerical oracle equivalence for `f16` and `bf16` shared-input GEMV:
/// 1. End-to-end Faber source (`qkv_proj_bf16`, `qkv_proj_f16`) with ragged
///    row counts (`NQ=5, NK=3`) and unaligned width (`K=13`) produces the
///    exact same output bytes fused (`SharedInputGemv`) as decomposed into
///    three `TiledMatMul` launches, and matches the widened `f32` reference.
/// 2. Direct `GemvSpec` with `f16`/`bf16` weights, input, and outputs (aligned
///    `K=8` and unaligned `K=13`, plus round-to-even tie and two-half-ULP
///    `f32` accumulation rows) matches three single-product launches and the
///    exact `f32`-accumulated, nearest-even-narrowed reference byte-for-byte on
///    both `metal` (four-wide `Dot` + scalar tail) and `nvptx_sm80` (scalar
///    fold).
#[test]
fn f16_and_bf16_shared_gemv_oracle_matches_decomposed_products() {
    const NQ: usize = 5;
    const NK: usize = 3;
    const K: usize = 13;

    // 1. Real Faber source: bf16/f16 weights with f32 input and outputs.
    for (ty_name, weight_ty) in [("bf16", ScalarType::Bf16), ("f16", ScalarType::F16)] {
        let source = format!(
            r#"
@ public
kernel qkv_proj_{ty_name}<size NQ, size NK, size K>(tensor<{ty_name}, [NQ, K]> wq, tensor<{ty_name}, [NK, K]> wk, tensor<{ty_name}, [NK, K]> wv, tensor<f32, [K]> x, mut tensor<f32, [NQ]> q, mut tensor<f32, [NK]> k, mut tensor<f32, [NK]> v) → void {{
    q ⇇ wq ⋅ x
    k ⇇ wk ⋅ x
    v ⇇ wv ⋅ x
}}

main {{
    let tensor<{ty_name}, [{NQ}, {K}]> wq ← t{ty_name}[{NQ}, {K}] {{}}
    let tensor<{ty_name}, [{NK}, {K}]> wk ← t{ty_name}[{NK}, {K}] {{}}
    let tensor<{ty_name}, [{NK}, {K}]> wv ← t{ty_name}[{NK}, {K}] {{}}
    let tensor<f32, [{K}]> x ← tf32[{K}] {{}}
    mut tensor<f32, [{NQ}]> q ← tf32[{NQ}] {{}}
    mut tensor<f32, [{NK}]> k ← tf32[{NK}] {{}}
    mut tensor<f32, [{NK}]> v ← tf32[{NK}] {{}}
    qkv_proj_{ty_name}(wq, wk, wv, x, mut q, mut k, mut v)
}}
"#
        );

        let weight_values = |rows: usize, seed: usize| -> Vec<f32> {
            (0..rows * K)
                .map(|i| {
                    let r = i / K;
                    let c = i % K;
                    (((seed + r * 7 + c * 3) % 13) as i32 - 6) as f32 * 0.25
                })
                .collect()
        };
        let x_values: Vec<f32> = (0..K).map(|c| ((c % 9) as i32 - 4) as f32 * 0.5).collect();
        let buffers_by_name: std::collections::BTreeMap<&'static str, Buffer> = [
            ("wq", encode_float_buffer(weight_ty, &weight_values(NQ, 1))),
            ("wk", encode_float_buffer(weight_ty, &weight_values(NK, 5))),
            ("wv", encode_float_buffer(weight_ty, &weight_values(NK, 9))),
            ("x", encode_float_buffer(ScalarType::F32, &x_values)),
        ]
        .into_iter()
        .collect();
        let rows_by_out: std::collections::BTreeMap<&'static str, usize> =
            [("q", NQ), ("k", NK), ("v", NK)].into_iter().collect();
        let expected_by_out: std::collections::BTreeMap<&'static str, Vec<u8>> = [
            (
                "q",
                gemv_cpu_reference(
                    &buffers_by_name["wq"],
                    &buffers_by_name["x"],
                    NQ,
                    K,
                    ScalarType::F32,
                ),
            ),
            (
                "k",
                gemv_cpu_reference(
                    &buffers_by_name["wk"],
                    &buffers_by_name["x"],
                    NK,
                    K,
                    ScalarType::F32,
                ),
            ),
            (
                "v",
                gemv_cpu_reference(
                    &buffers_by_name["wv"],
                    &buffers_by_name["x"],
                    NK,
                    K,
                    ScalarType::F32,
                ),
            ),
        ]
        .into_iter()
        .collect();

        with_lowered_source(&source, |lowered| {
            let types = lowered.validated.validation().types.as_table();
            for target in [KirTarget::metal(), KirTarget::nvptx_sm80()] {
                let limit =
                    SharedInputGemvGridLimit::for_target(&target).expect("GEMV-capable target");

                // Fused SharedInputGemv launch.
                let fused_opts = DeviceProgramBuildOptions {
                    shared_input_gemv: true,
                    shared_input_gemv_grid_limit: Some(limit),
                    split_recipes: true,
                    ..DeviceProgramBuildOptions::default()
                };
                let (fused_dev, _, fused_emissions) = build_device_program_with_emissions(
                    &lowered.validated,
                    &lowered.interner,
                    &lowered.companions,
                    None,
                    DeviceProgramLifetime::SingleRun,
                    &lowered.device_function_metadata,
                    &fused_opts,
                    None,
                )
                .expect("fused device program");
                let fused_units = qkv_units(lowered, &fused_dev, &fused_emissions);
                assert_eq!(
                    fused_units.len(),
                    1,
                    "{} {ty_name}: expected 1 fused unit",
                    target.id
                );
                let (fused_unit, _) = fused_units[0];
                assert!(matches!(
                    fused_unit.plan,
                    CollectionKernelPlan::SharedInputGemv(_)
                ));
                let fused_elems = resource_elems(fused_unit, types);
                let fused_kir = lower_gemv_kernel(
                    &fused_unit.entry,
                    &fused_unit.plan,
                    None,
                    &fused_elems,
                    &target,
                    KernelTier::Default,
                    Determinism::Bounded,
                )
                .expect("fused KIR lowers");
                validate(&fused_kir, &target).expect("fused KIR validates");

                let mut fused_mem = Memory::new().with_range("rows", 0, u32::MAX);
                let mut fused_out_names = std::collections::BTreeMap::new();
                for resource in &fused_unit.resources {
                    let bname = buffer_name(resource.binding.binding);
                    let rname = resource.buffer.name.as_str();
                    if let Some(&rows) = rows_by_out.get(rname) {
                        fused_mem =
                            fused_mem.with_buffer(&bname, Buffer::zeroed(ScalarType::F32, rows));
                        fused_out_names.insert(rname.to_owned(), bname);
                    } else {
                        fused_mem = fused_mem.with_buffer(&bname, buffers_by_name[rname].clone());
                    }
                }
                let fused_exec = run_oracle(&fused_kir, &mut fused_mem).expect("fused oracle runs");
                assert_eq!(
                    fused_exec.fault, None,
                    "{} {ty_name}: fused fault",
                    target.id
                );

                // Decomposed three-launch TiledMatMul baseline on identical buffers.
                let split_opts = DeviceProgramBuildOptions {
                    shared_input_gemv: false,
                    split_recipes: true,
                    ..DeviceProgramBuildOptions::default()
                };
                let (split_dev, _, split_emissions) = build_device_program_with_emissions(
                    &lowered.validated,
                    &lowered.interner,
                    &lowered.companions,
                    None,
                    DeviceProgramLifetime::SingleRun,
                    &lowered.device_function_metadata,
                    &split_opts,
                    None,
                )
                .expect("decomposed device program");
                let split_units = qkv_units(lowered, &split_dev, &split_emissions);
                assert_eq!(
                    split_units.len(),
                    3,
                    "{} {ty_name}: expected 3 decomposed units",
                    target.id
                );

                let mut seen_outputs = std::collections::BTreeSet::new();
                for (unit, emission) in split_units {
                    assert!(matches!(unit.plan, CollectionKernelPlan::TiledMatMul(_)));
                    let operands =
                        gemv_operands(emission, &unit.plan).expect("decomposed operands");
                    let elems = resource_elems(unit, types);
                    let kir = lower_gemv_kernel(
                        &unit.entry,
                        &unit.plan,
                        Some(operands),
                        &elems,
                        &target,
                        KernelTier::Default,
                        Determinism::Bounded,
                    )
                    .expect("decomposed KIR lowers");
                    validate(&kir, &target).expect("decomposed KIR validates");

                    let mut mem = Memory::new().with_range("rows", 0, u32::MAX);
                    let mut out_info = None;
                    for resource in &unit.resources {
                        let bname = buffer_name(resource.binding.binding);
                        let rname = resource.buffer.name.as_str();
                        if resource.binding.binding == emission.signature.output.binding {
                            let rows = rows_by_out[rname];
                            mem = mem.with_buffer(&bname, Buffer::zeroed(ScalarType::F32, rows));
                            out_info = Some((rname.to_owned(), bname));
                        } else {
                            mem = mem.with_buffer(&bname, buffers_by_name[rname].clone());
                        }
                    }
                    let (out_rname, out_bname) = out_info.expect("output binding");
                    seen_outputs.insert(out_rname.clone());
                    let exec = run_oracle(&kir, &mut mem).expect("decomposed oracle runs");
                    assert_eq!(
                        exec.fault, None,
                        "{} {ty_name} {out_rname}: decomposed fault",
                        target.id
                    );

                    let fused_bytes = fused_mem
                        .buffer(&fused_out_names[&out_rname])
                        .expect("fused output")
                        .bytes();
                    let split_bytes = mem.buffer(&out_bname).expect("decomposed output").bytes();
                    assert_eq!(
                        fused_bytes, split_bytes,
                        "{} {ty_name} {out_rname}: fused output bytes differ from decomposed launch",
                        target.id
                    );
                    assert_eq!(
                        fused_bytes,
                        expected_by_out[out_rname.as_str()].as_slice(),
                        "{} {ty_name} {out_rname}: output differs from exact widened f32 reference",
                        target.id
                    );
                }
                assert_eq!(seen_outputs.len(), 3, "all three outputs must be checked");
            }
        });
    }

    // 2. All-f16 and all-bf16 SharedInputGemv (half-precision weights, input,
    //    and outputs): exercises load widening, f32 accumulation (two half-ULP
    //    increments on 1.0 must add up to 1.0 + 1 ULP rather than rounding off),
    //    nearest-even store rounding, and 2-byte output buffer element sizes.
    for (elem, ulp) in [
        (ScalarType::F16, 1.0_f32 / 1024.0),
        (ScalarType::Bf16, 1.0_f32 / 128.0),
    ] {
        let half_ulp = ulp * 0.5;
        for width in [8usize, 13usize] {
            let mut x_vals = vec![0.0_f32; width];
            x_vals[0] = 1.0;
            x_vals[1] = half_ulp;
            x_vals[2] = half_ulp;
            x_vals[3] = 0.5;
            for (c, slot) in x_vals.iter_mut().enumerate().skip(4) {
                *slot = if c % 2 == 0 { 0.25 } else { -0.25 };
            }
            let x_buf = encode_float_buffer(elem, &x_vals);

            let make_weights = |rows: usize, seed: usize| -> Buffer {
                let mut vals = vec![0.0_f32; rows * width];
                for row in 0..rows {
                    let base = row * width;
                    match (seed + row) % 5 {
                        // 1.0 + half_ulp: exact tie -> rounds to even (1.0).
                        0 => {
                            vals[base] = 1.0;
                            vals[base + 1] = 1.0;
                        }
                        // 1.0 + half_ulp + half_ulp: requires f32 accumulation -> 1.0 + ulp.
                        1 => {
                            vals[base] = 1.0;
                            vals[base + 1] = 1.0;
                            vals[base + 2] = 1.0;
                        }
                        // 1.0 + ulp + half_ulp: odd tie -> rounds up to 1.0 + 2 * ulp.
                        2 => {
                            vals[base] = 1.0;
                            vals[base + 1] = 1.0;
                            vals[base + 2] = 2.0;
                        }
                        // Negative fractional row spanning the whole width (including K % 4 tail).
                        3 => {
                            for col in 0..width {
                                vals[base + col] = if col < 3 { -1.0 } else { 0.5 };
                            }
                        }
                        // Distinct weights touching the tail lanes as well.
                        _ => {
                            for col in 0..width {
                                vals[base + col] = if col >= 4 {
                                    ((seed + row + col) % 3) as f32 * 0.5 - 0.5
                                } else {
                                    0.0
                                };
                            }
                        }
                    }
                }
                encode_float_buffer(elem, &vals)
            };

            let w_specs = [
                ("wq", "q", NQ, make_weights(NQ, 0)),
                ("wk", "k", NK, make_weights(NK, 2)),
                ("wv", "v", NK, make_weights(NK, 4)),
            ];

            for target in [KirTarget::metal(), KirTarget::nvptx_sm80()] {
                let fused_spec = GemvSpec {
                    name: format!("shared_{elem:?}_{width}"),
                    input: ("x".to_owned(), elem),
                    width: Size::lit(width as u64),
                    products: w_specs
                        .iter()
                        .map(|(w, o, rows, _)| GemvProduct {
                            weight: ((*w).to_owned(), elem),
                            output: ((*o).to_owned(), elem),
                            rows: Size::lit(*rows as u64),
                        })
                        .collect(),
                    cross_lane: CrossLaneFold::Defined,
                    determinism: Determinism::Bounded,
                    scaled: None,
                };
                let fused_kir =
                    build_gemv(&fused_spec, &target, KernelTier::Default).expect("fused half GEMV");
                validate(&fused_kir, &target).expect("fused half GEMV validates");

                let mut fused_mem = Memory::new()
                    .with_range("rows", 0, u32::MAX)
                    .with_buffer("x", x_buf.clone());
                for (w, o, rows, w_buf) in &w_specs {
                    fused_mem = fused_mem
                        .with_buffer(*w, w_buf.clone())
                        .with_buffer(*o, Buffer::zeroed(elem, *rows));
                }
                let fused_exec = run_oracle(&fused_kir, &mut fused_mem).expect("fused half runs");
                assert_eq!(
                    fused_exec.fault, None,
                    "{} {elem:?} K={width}: fused fault",
                    target.id
                );

                for (w, o, rows, w_buf) in &w_specs {
                    let single_spec = GemvSpec {
                        name: format!("single_{elem:?}_{o}_{width}"),
                        input: ("x".to_owned(), elem),
                        width: Size::lit(width as u64),
                        products: vec![GemvProduct {
                            weight: ((*w).to_owned(), elem),
                            output: ((*o).to_owned(), elem),
                            rows: Size::lit(*rows as u64),
                        }],
                        cross_lane: CrossLaneFold::Defined,
                        determinism: Determinism::Bounded,
                        scaled: None,
                    };
                    let single_kir = build_gemv(&single_spec, &target, KernelTier::Default)
                        .expect("single half GEMV");
                    validate(&single_kir, &target).expect("single half GEMV validates");

                    let mut single_mem = Memory::new()
                        .with_range("rows", 0, u32::MAX)
                        .with_buffer("x", x_buf.clone())
                        .with_buffer(*w, w_buf.clone())
                        .with_buffer(*o, Buffer::zeroed(elem, *rows));
                    let single_exec =
                        run_oracle(&single_kir, &mut single_mem).expect("single half runs");
                    assert_eq!(
                        single_exec.fault, None,
                        "{} {elem:?} {o} K={width}: single fault",
                        target.id
                    );

                    let fused_out = fused_mem.buffer(o).expect("fused half output");
                    let single_out = single_mem.buffer(o).expect("single half output");
                    assert_eq!(fused_out.bytes().len(), rows * elem.size_bytes() as usize);
                    assert_eq!(
                        fused_out.bytes(),
                        single_out.bytes(),
                        "{} {elem:?} {o} K={width}: fused output bytes differ from single launch",
                        target.id
                    );
                    let expected = gemv_cpu_reference(w_buf, &x_buf, *rows, width, elem);
                    assert_eq!(
                        fused_out.bytes(),
                        expected.as_slice(),
                        "{} {elem:?} {o} K={width}: output differs from f32-accumulated nearest-even reference",
                        target.id
                    );
                }
            }
        }
    }
}
