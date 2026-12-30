//! Unwitnessed explicit `size` parameters used only as device loop bounds
//! travel as hidden scalar carrier formals through MIR, prelaunch companions,
//! device-program construction, and Metal/CUDA KIR lowering.

use radix_hir::LibraryRegistry;
use radix_kir::{Determinism, ScalarType, Target as KirTarget};
use radix_kir_lower::device_program::{
    DeviceProgramBuildOptions, DeviceProgramLifetime, build_device_program_with_emissions,
    launch_geometry,
};
use radix_kir_oracle::{Buffer, Memory, Value};
use radix_mir::{
    MirCallee, MirConstant, MirFunction, MirOperand, MirParamMode, MirPlace, MirStatementKind,
    MirType, validate_program,
};
use radix_mir_lower::lower::{MirLoweringOptions, lower_analyzed_unit};
use radix_runtime_contract::display_tokens::DisplayTokens;
use radix_semantic::analyzed_application::{AnalysisStamp, AnalyzedModuleApplicationView};
use radix_semantic::capability::FunctionProvenanceTable;
use radix_semantic::locale::{LocalePack, workspace_locale_pack_path};
use radix_semantic::{
    FunctionFactTable, PassConfig, Primitive, QualifiedIdentityTable, ResolvedUseIndex,
};

const SOURCE: &str = r#"
@ kernel
@ public
fn accumulate_bounds<size Out, size Rows, size Cols>(mut tensor<f32, [Out]> out) → void {
    assert Out ≻ 0 panic "bad-out"
    for from out at [i] thread lane let v {
        mut f32 acc ← 0.0
        for exclusive Rows let r {
            for exclusive Cols let c {
                acc ← acc + ((r * 10 + c) ↦ f32)
            }
        }
        out[[i]] ← acc
    }
}

@ kernel
@ public
fn witnessed_only<size Out>(mut tensor<f32, [Out]> out) → void {
    for from out at [i] thread lane let v {
        out[[i]] ← v + 1.0
    }
}

fn forward_bounds<size Out, size Rows, size Cols>(mut tensor<f32, [Out]> out) → void {
    accumulate_bounds<size Out, size Rows, size Cols>(mut out)
}

fn call_runtime(mut tensor<f32, [2]> out, signed rows, signed cols) → void {
    let size r ← rows
    let size c ← cols
    forward_bounds<size 2, size r, size c>(mut out)
}

main {
    mut tensor<f32, [2]> out ← tf32[2] {}
    accumulate_bounds<size 2, size 3, size 5>(mut out)
    accumulate_bounds<size 2, size 5, size 3>(mut out)
    call_runtime(mut out, 4, 7)
    witnessed_only(mut out)
}
"#;

fn contains_shape_size(function: &MirFunction) -> bool {
    function.blocks.iter().any(|block| {
        block.statements.iter().any(|stmt| match &stmt.kind {
            MirStatementKind::Assign { value, .. } => format!("{value:?}").contains("ShapeSize"),
            MirStatementKind::Call { args, .. } => args
                .iter()
                .any(|arg| matches!(arg, MirOperand::Constant(MirConstant::ShapeSize { .. }))),
            MirStatementKind::RuntimeCall { call, .. } => call
                .args
                .iter()
                .any(|arg| matches!(arg, MirOperand::Constant(MirConstant::ShapeSize { .. }))),
            _ => false,
        })
    })
}

fn expected_sum(rows: i64, cols: i64) -> f32 {
    let mut acc = 0.0_f32;
    for r in 0..rows {
        for c in 0..cols {
            acc += (r * 10 + c) as f32;
        }
    }
    acc
}

#[test]
fn unwitnessed_kernel_size_bounds_carry_independent_scalar_formals() {
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path("en")).expect("locale");
    let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(SOURCE, &pack));
    assert!(parsed.errors.is_empty(), "parse: {:?}", parsed.errors);
    let mut config = PassConfig::for_target(radix_target::Target::MirClif);
    config.locale_pack = Some(pack);
    let analysis = radix_semantic::analyze(
        parsed.program.as_ref().expect("parsed program"),
        &config,
        &mut parsed.interner,
    );
    assert!(analysis.success(), "semantic: {:?}", analysis.diagnostics);
    let libraries = LibraryRegistry::default();
    let view = AnalyzedModuleApplicationView {
        stamp: AnalysisStamp::from_persisted(1),
        hir: analysis.hir.as_ref().expect("hir"),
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
    let lowered = lower_analyzed_unit(view, MirLoweringOptions::default())
        .expect("MIR lowering succeeds for unwitnessed kernel size parameters");
    let program = lowered.validated.program();
    let validation = lowered.validated.validation();
    validate_program(program, validation).expect("lowered MIR validates");
    let interner = &lowered.interner;
    let int_ty = MirType::semantic(validation.types.primitive(Primitive::Int));

    let fn_by_id = |id| {
        program
            .functions
            .iter()
            .find(|function| function.id == id)
            .expect("function id exists")
    };
    let fn_name =
        |function: &MirFunction| function.name.map(|name| interner.resolve(name).to_owned());
    let param_names = |function: &MirFunction| {
        function
            .params
            .iter()
            .map(|param| param.name.map(|name| interner.resolve(name).to_owned()))
            .collect::<Vec<_>>()
    };

    // (i) Specialized kernel bodies carry hidden Owned Int formals for Rows and Cols only.
    let kernel_instances: Vec<_> = program
        .functions
        .iter()
        .filter(|function| {
            function.shader_stage.is_some()
                && fn_name(function).as_deref() == Some("accumulate_bounds")
                && function.source.is_some()
        })
        .collect();
    assert!(
        !kernel_instances.is_empty(),
        "expected accumulate_bounds kernel"
    );
    for kernel in &kernel_instances {
        assert!(!contains_shape_size(kernel), "ShapeSize survived in kernel");
        // Authored `out`, hidden carriers `Rows` and `Cols`, then the unnamed `thread lane` word.
        assert_eq!(
            kernel.params.len(),
            4,
            "expected [out, Rows, Cols, lane], got {:?}",
            param_names(kernel)
        );
        for index in [1, 2] {
            assert_eq!(kernel.params[index].mode, MirParamMode::Owned);
            assert_eq!(kernel.params[index].ty, int_ty);
        }
        assert_eq!(
            param_names(kernel)[1..],
            [Some("Rows".to_owned()), Some("Cols".to_owned()), None]
        );

        // Prelaunch companion matches main kernel authored + hidden carrier positions, types, and modes.
        let metadata = lowered
            .device_function_metadata
            .get(&kernel.id)
            .expect("kernel device metadata");
        let prelaunch_id = metadata.prelaunch.expect("kernel prelaunch companion");
        let prelaunch = fn_by_id(prelaunch_id);
        assert!(
            !contains_shape_size(prelaunch),
            "ShapeSize survived in prelaunch companion"
        );
        assert_eq!(
            prelaunch.params.len(),
            3,
            "prelaunch carries [out, Rows, Cols] (no device lane param), got {:?}",
            param_names(prelaunch)
        );
        for (pre, body) in prelaunch.params.iter().zip(&kernel.params).skip(1) {
            assert_eq!(pre.name, body.name);
            assert_eq!(pre.ty, body.ty);
            assert_eq!(pre.mode, body.mode);
        }
    }

    // (ii) Axis-witnessed kernel gains no hidden scalar formal (only authored `out` + unnamed lane).
    let witnessed: Vec<_> = program
        .functions
        .iter()
        .filter(|function| {
            function.shader_stage.is_some()
                && fn_name(function).as_deref() == Some("witnessed_only")
                && function.source.is_some()
        })
        .collect();
    assert!(!witnessed.is_empty(), "expected witnessed_only kernel");
    for kernel in witnessed {
        assert_eq!(
            param_names(kernel),
            vec![Some("out".to_owned()), None],
            "axis-witnessed kernel must not gain hidden formals: {:?}",
            param_names(kernel)
        );
    }

    // (iii) Literal caller passes distinct counts in source order; swapping swaps operands.
    let prelaunch_ids: std::collections::BTreeSet<_> = lowered
        .device_function_metadata
        .values()
        .filter_map(|metadata| metadata.prelaunch)
        .collect();
    let main_fn = program
        .functions
        .iter()
        .find(|function| {
            function.name.is_none()
                && function.source.is_none()
                && function.shader_stage.is_none()
                && !prelaunch_ids.contains(&function.id)
        })
        .expect("entry function");
    let literal_pairs: Vec<(i64, i64)> = main_fn
        .blocks
        .iter()
        .flat_map(|block| &block.statements)
        .filter_map(|stmt| match &stmt.kind {
            MirStatementKind::Call {
                callee: MirCallee::Function(callee),
                args,
                ..
            } if fn_name(fn_by_id(*callee)).as_deref() == Some("accumulate_bounds")
                && args.len() == 3 =>
            {
                match (&args[1], &args[2]) {
                    (
                        MirOperand::Constant(MirConstant::Int(rows)),
                        MirOperand::Constant(MirConstant::Int(cols)),
                    ) => Some((*rows, *cols)),
                    _ => None,
                }
            }
            _ => None,
        })
        .collect();
    assert_eq!(
        literal_pairs,
        vec![(3, 5), (5, 3)],
        "literal carrier operands must preserve order and swap when arguments swap"
    );

    // (iv) Generic host wrapper forwards its own hidden carrier formals in order.
    let wrapper = program
        .functions
        .iter()
        .find(|function| {
            fn_name(function).as_deref() == Some("forward_bounds") && function.source.is_some()
        })
        .expect("forward_bounds wrapper");
    assert_eq!(wrapper.params.len(), 3, "wrapper carries [out, Rows, Cols]");
    let forwarded_pairs: Vec<_> = wrapper
        .blocks
        .iter()
        .flat_map(|block| &block.statements)
        .filter_map(|stmt| match &stmt.kind {
            MirStatementKind::Call {
                callee: MirCallee::Function(callee),
                args,
                ..
            } if fn_name(fn_by_id(*callee)).as_deref() == Some("accumulate_bounds")
                && args.len() == 3 =>
            {
                Some((args[1].clone(), args[2].clone()))
            }
            _ => None,
        })
        .collect();
    assert_eq!(
        forwarded_pairs,
        vec![(
            MirOperand::Place(MirPlace::local(wrapper.params[1].local)),
            MirOperand::Place(MirPlace::local(wrapper.params[2].local)),
        )],
        "wrapper must forward its own hidden carrier formals"
    );

    // (v) Device-program construction, Metal/CUDA KIR lowering, and oracle execution.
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
    .expect("device program builds with hidden size carrier formals");
    let positions: Vec<_> = device
        .kernels
        .iter()
        .enumerate()
        .filter(|(_, unit)| {
            fn_name(fn_by_id(unit.function)).as_deref() == Some("accumulate_bounds")
        })
        .map(|(index, _)| index)
        .collect();
    assert_eq!(
        positions.len(),
        3,
        "expected three specialized accumulate_bounds kernels (two literal + one runtime-forwarded)"
    );
    for (unit_idx, position) in positions.into_iter().enumerate() {
        let kernel_unit = &device.kernels[position];
        let emission = &emissions[position];
        // One rank-1 tensor argument (`out`) plus the two scalar carrier formals (`Rows`, `Cols`).
        launch_geometry::geometry_for_call(kernel_unit, &[vec![2], vec![], vec![]])
            .expect("launch geometry accepts kernel with hidden scalar carrier formals");
        let is_forwarded = unit_idx == 2;

        for target in [KirTarget::metal(), KirTarget::nvptx_sm80()] {
            let kir_programs = radix_kir_lower::profile::lower_kernel(
                &lowered.validated,
                &lowered.device_function_metadata,
                kernel_unit,
                emission,
                &target,
                Determinism::Bounded,
            )
            .unwrap_or_else(|error| {
                panic!(
                    "{}: accumulate_bounds[{unit_idx}] lowers without E1741 refusal: {error:?}",
                    target.id
                )
            });
            assert_eq!(kir_programs.len(), 1);
            let kir = &kir_programs[0];
            let [stage] = kir.stages.as_slice() else {
                panic!(
                    "{}: expected single stage, got {}",
                    target.id,
                    kir.stages.len()
                );
            };
            let radix_kir::StageWork::Kernel(kernel) = &stage.work else {
                panic!("{}: expected kernel stage", target.id);
            };
            let scalar_params: Vec<String> = kernel
                .params
                .iter()
                .filter_map(|param| match param {
                    radix_kir::Param::Scalar { name, .. } => Some(name.clone()),
                    _ => None,
                })
                .collect();
            assert_eq!(
                scalar_params.len(),
                2,
                "{}: expected two distinct scalar carrier params, got {:?}",
                target.id,
                kernel.params
            );
            let out_name = kernel
                .params
                .iter()
                .find_map(|param| match param {
                    radix_kir::Param::Buffer { name, .. } => Some(name.clone()),
                    _ => None,
                })
                .expect("output buffer param");

            // The two literal instances keep their own baked values (3, 5) and (5, 3) via
            // constant-arg specialization; the runtime-forwarded instance reads both scalar
            // params dynamically on every launch.
            let cases: &[(i64, i64, f32)] = match unit_idx {
                0 => &[(3, 5, expected_sum(3, 5))],
                1 => &[(5, 3, expected_sum(5, 3))],
                _ => &[
                    (3, 5, expected_sum(3, 5)),
                    (5, 3, expected_sum(5, 3)),
                    (4, 7, expected_sum(4, 7)),
                ],
            };
            for &(rows, cols, want) in cases {
                let mut memory = Memory::new()
                    .with_buffer(&out_name, Buffer::zeroed(ScalarType::F32, 2))
                    .with_extent(&out_name, 0, 2)
                    .with_scalar(&scalar_params[0], Value::Int(i128::from(rows)))
                    .with_scalar(&scalar_params[1], Value::Int(i128::from(cols)));
                let run = radix_kir_oracle::run_legalized(kir, &target, &mut memory)
                    .unwrap_or_else(|error| panic!("{}: oracle failed: {error:?}", target.id));
                assert_eq!(run.fault, None, "{}: unexpected fault", target.id);
                for lane in 0..2_i128 {
                    let got = memory
                        .buffer(&out_name)
                        .expect("output buffer")
                        .read(lane)
                        .expect("cell");
                    match got {
                        Value::F32(value) => assert_eq!(
                            value, want,
                            "{}: unit={unit_idx} forwarded={is_forwarded} rows={rows}, cols={cols}, lane={lane}",
                            target.id
                        ),
                        other => panic!("unexpected output value: {other:?}"),
                    }
                }
            }
        }
    }
}

#[test]
fn wgsl_accepts_literal_size_carriers_and_gates_runtime_forwarded_instance() {
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path("en")).expect("locale");
    let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(SOURCE, &pack));
    assert!(parsed.errors.is_empty(), "parse: {:?}", parsed.errors);
    let mut config = PassConfig::for_target(radix_target::Target::MirClif);
    config.locale_pack = Some(pack);
    let analysis = radix_semantic::analyze(
        parsed.program.as_ref().expect("parsed program"),
        &config,
        &mut parsed.interner,
    );
    assert!(analysis.success(), "semantic: {:?}", analysis.diagnostics);
    let libraries = LibraryRegistry::default();
    let view = AnalyzedModuleApplicationView {
        stamp: AnalysisStamp::from_persisted(1),
        hir: analysis.hir.as_ref().expect("hir"),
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
    let lowered = lower_analyzed_unit(view, MirLoweringOptions::default())
        .expect("MIR lowering succeeds for unwitnessed kernel size parameters");
    let interner = &lowered.interner;
    let fn_by_id = |id| {
        lowered
            .validated
            .program()
            .functions
            .iter()
            .find(|function| function.id == id)
            .expect("function id exists")
    };
    let fn_name =
        |function: &MirFunction| function.name.map(|name| interner.resolve(name).to_owned());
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
    .expect("device program builds with hidden size carrier formals");
    let positions: Vec<_> = device
        .kernels
        .iter()
        .enumerate()
        .filter(|(_, unit)| {
            fn_name(fn_by_id(unit.function)).as_deref() == Some("accumulate_bounds")
        })
        .map(|(index, _)| index)
        .collect();
    assert_eq!(
        positions.len(),
        3,
        "expected three specialized accumulate_bounds kernels (two literal + one runtime-forwarded)"
    );

    let wgsl = KirTarget::wgsl();
    for (unit_idx, position) in positions.into_iter().enumerate() {
        let kernel_unit = &device.kernels[position];
        let emission = &emissions[position];
        if unit_idx < 2 {
            // Literal instances constant-specialize both hidden size carriers away,
            // so WGSL drops the dead `i64` carrier formals and emits valid 32-bit KIR.
            radix_kir_lower::profile::emit_document(
                &lowered.validated,
                &lowered.device_function_metadata,
                std::slice::from_ref(kernel_unit),
                std::slice::from_ref(emission),
                &wgsl,
                Determinism::Bounded,
            )
            .unwrap_or_else(|error| {
                panic!("wgsl: literal accumulate_bounds[{unit_idx}] must emit without refusal: {error:?}")
            });
            let kir_programs = radix_kir_lower::profile::lower_kernel(
                &lowered.validated,
                &lowered.device_function_metadata,
                kernel_unit,
                emission,
                &wgsl,
                Determinism::Bounded,
            )
            .expect("literal accumulate_bounds lowers for wgsl");
            assert_eq!(kir_programs.len(), 1);
            let kir = &kir_programs[0];
            let cap = radix_kir::capability::report(kir, &wgsl);
            assert!(
                cap.is_supported(),
                "wgsl: literal accumulate_bounds[{unit_idx}] capability report: {}",
                cap.render()
            );
            radix_kir::validate(kir, &wgsl).unwrap_or_else(|errors| {
                panic!("wgsl: literal accumulate_bounds[{unit_idx}] failed validation: {errors:?}")
            });
            let radix_kir::StageWork::Kernel(kernel) = &kir.stages[0].work else {
                panic!("wgsl: expected kernel stage");
            };
            assert!(
                !kernel
                    .params
                    .iter()
                    .any(|param| matches!(param, radix_kir::Param::Scalar { .. })),
                "wgsl: dead hidden size carrier params must be dropped, got {:?}",
                kernel.params
            );
            let out_name = kernel
                .params
                .iter()
                .find_map(|param| match param {
                    radix_kir::Param::Buffer { name, .. } => Some(name.clone()),
                    _ => None,
                })
                .expect("output buffer param");
            let want = if unit_idx == 0 {
                expected_sum(3, 5)
            } else {
                expected_sum(5, 3)
            };
            let mut memory = Memory::new()
                .with_buffer(&out_name, Buffer::zeroed(ScalarType::F32, 2))
                .with_extent(&out_name, 0, 2);
            let run = radix_kir_oracle::run_legalized(kir, &wgsl, &mut memory)
                .unwrap_or_else(|error| panic!("wgsl: oracle failed: {error:?}"));
            assert_eq!(run.fault, None, "wgsl: unexpected fault");
            for lane in 0..2_i128 {
                let got = memory
                    .buffer(&out_name)
                    .expect("output buffer")
                    .read(lane)
                    .expect("cell");
                match got {
                    Value::F32(value) => assert_eq!(
                        value, want,
                        "wgsl: unit={unit_idx}, lane={lane}, want={want}, got={value}"
                    ),
                    other => panic!("unexpected output value: {other:?}"),
                }
            }
        } else {
            // The runtime-forwarded instance reads both hidden carriers dynamically and
            // evaluates `r * 10 + c`, which can exceed 32-bit range for valid `i32` bounds;
            // WGSL must keep those carriers declared and refuse via `Feature::Int64`.
            let err = radix_kir_lower::profile::emit_document(
                &lowered.validated,
                &lowered.device_function_metadata,
                std::slice::from_ref(kernel_unit),
                std::slice::from_ref(emission),
                &wgsl,
                Determinism::Bounded,
            )
            .expect_err("wgsl: runtime-forwarded accumulate_bounds must stay gated on Int64");
            assert!(
                err.reason.contains("Int64") || err.reason.contains("int64"),
                "wgsl: expected Int64 refusal for runtime-forwarded instance, got: {}",
                err.reason
            );
        }
    }
}
