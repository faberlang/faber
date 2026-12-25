//! End-to-end device-program and KIR lowering proofs for size-generic
//! shared-input GEMV (`qkv_proj`) on NVPTX, AMDGCN, WGSL, Metal, and CPU,
//! including refusal to decomposed per-output launches when disabled or when
//! the fused launch exceeds a profile's grid limit.

use radix_hir::LibraryRegistry;
use radix_kir::printer::Printer;
use radix_kir::{Determinism, KernelTier, Target as KirTarget, validate};
use radix_kir_clif::kir::ClifPrinter;
use radix_kir_lower::CollectionKernelPlan;
use radix_kir_lower::LowerError;
use radix_kir_lower::device_program::{
    DeviceProgramBuildOptions, DeviceProgramLifetime, SharedInputGemvGridLimit,
    build_device_program_with_emissions,
};
use radix_kir_lower::gemv::{CrossLaneFold, GemvProduct, GemvSpec, build as build_gemv};
use radix_kir_lower::gemv_recipe::lower_gemv_kernel;
use radix_kir_lower::profile::lower_kernel as lower_profile_kernel;
use radix_kir_lower::profile_resources::resource_elems;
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
