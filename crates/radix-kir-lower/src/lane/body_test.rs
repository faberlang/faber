//! Focused unit tests for lane body state types, range checks, pure term
//! extraction, and helper invariants.

use super::convert::int_bounds;
use super::math::intrinsic_name;
use super::nested_reduce::pure_term_expr;
use super::state::{ConstTrack, IndexBounds, LaunchMode};
use super::store::{landing, out_of_range};
use super::tensor::TempAggregate;
use super::term::faults;
use super::{Val, reduced_result_is_narrower};
use crate::lane::LoweredTerm;
use crate::lane::types::Carrier;
use radix_kir::build::expr;
use radix_kir::ir::{ArithOp, Constant, FaultRecord, RangeStorePolicy, StorePolicy};
use radix_kir::{Expr, ScalarType, Stmt, VarId};
use radix_mir::{MirCollectionOp, MirIntrinsic, MirTempId, MirType};
use radix_types::{MirMathFunction, NumericWidth, Primitive, Type, TypeTable};
use std::collections::HashMap;

#[test]
fn index_bounds_variants_keep_gpu_and_printer_semantics_distinct() {
    let printer = IndexBounds::Printer;
    assert!(!printer.has_body_counts());
    assert!(!printer.emits_checks());
    assert!(!printer.is_unchecked());
    assert!(printer.count_of("b0").is_none());

    let checked = IndexBounds::Checked(HashMap::from([("b0".to_owned(), expr::lit_i32(8))]));
    assert!(checked.has_body_counts());
    assert!(checked.emits_checks());
    assert!(!checked.is_unchecked());
    assert!(checked.count_of("b0").is_some());
    assert!(checked.count_of("b1").is_none());

    let unchecked = IndexBounds::Unchecked;
    assert!(unchecked.has_body_counts());
    assert!(!unchecked.emits_checks());
    assert!(unchecked.is_unchecked());
    assert!(unchecked.count_of("b0").is_none());
}

#[test]
fn launch_mode_helpers_distinguish_windowed_and_cooperative() {
    let std = LaunchMode::Standard;
    assert!(!std.is_cooperative());
    assert_eq!(std.window_name(), None);
    assert_eq!(std.for_inline_call(), LaunchMode::Standard);

    let win = LaunchMode::Windowed {
        window: "lane_window".to_owned(),
    };
    assert!(!win.is_cooperative());
    assert_eq!(win.window_name(), Some("lane_window"));
    assert_eq!(win.for_inline_call(), LaunchMode::Standard);

    let coop = LaunchMode::Cooperative { width: 64 };
    assert!(coop.is_cooperative());
    assert_eq!(coop.window_name(), None);
    assert_eq!(
        coop.for_inline_call(),
        LaunchMode::Cooperative { width: 64 }
    );
}

#[test]
fn out_of_range_handles_full_disjoint_and_bounded_ranges() {
    let signed = Val {
        expr: Expr::Var(VarId(0)),
        carrier: Carrier::Int,
    };
    // Full i64 range never leaves the carrier.
    assert!(out_of_range(&signed, i128::from(i64::MIN), i128::from(i64::MAX)).is_none());
    // Disjoint range always faults.
    assert_eq!(
        out_of_range(&signed, i128::from(i64::MAX) + 1, i128::from(i64::MAX) + 10),
        Some(Expr::Const(Constant::Bool(true)))
    );
    // Two-sided range emits an `or` guard.
    assert!(matches!(
        out_of_range(&signed, 0, 255),
        Some(Expr::Arith(ArithOp::Or, _, _))
    ));

    let unsigned = Val {
        expr: Expr::Var(VarId(1)),
        carrier: Carrier::UInt,
    };
    assert!(out_of_range(&unsigned, 0, i128::from(u64::MAX)).is_none());
    assert_eq!(
        out_of_range(&unsigned, -10, -1),
        Some(Expr::Const(Constant::Bool(true)))
    );
    assert!(out_of_range(&unsigned, 0, 100).is_some());

    // Non-integer carriers have no integer range check.
    let float_val = Val {
        expr: Expr::Var(VarId(2)),
        carrier: Carrier::F32,
    };
    assert!(out_of_range(&float_val, 0, 10).is_none());
}

#[test]
fn landing_policy_maps_wrapping_and_saturating_and_flattens_trapping() {
    assert_eq!(landing(StorePolicy::Plain), StorePolicy::Plain);
    assert_eq!(landing(StorePolicy::Trapping), StorePolicy::Plain);
    assert_eq!(landing(StorePolicy::Wrapping), StorePolicy::Wrapping);
    assert_eq!(landing(StorePolicy::Saturating), StorePolicy::Saturating);
    assert_eq!(
        landing(StorePolicy::Ranged {
            policy: RangeStorePolicy::Trapping,
            lo: 0,
            hi: 10,
        }),
        StorePolicy::Plain
    );
    assert_eq!(
        landing(StorePolicy::Ranged {
            policy: RangeStorePolicy::Saturating,
            lo: 0,
            hi: 10,
        }),
        StorePolicy::Saturating
    );
}

#[test]
fn int_bounds_covers_every_native_width_and_refuses_wide() {
    assert_eq!(int_bounds(NumericWidth::I8).ok(), Some((-128.0, 128.0)));
    assert_eq!(int_bounds(NumericWidth::U8).ok(), Some((0.0, 256.0)));
    assert_eq!(
        int_bounds(NumericWidth::I32).ok(),
        Some((-2_147_483_648.0, 2_147_483_648.0))
    );
    assert_eq!(
        int_bounds(NumericWidth::U32).ok(),
        Some((0.0, 4_294_967_296.0))
    );
    assert!(int_bounds(NumericWidth::F32).is_err());
}

#[test]
fn pure_term_expr_accepts_single_assignment_and_defers_effects() {
    let ok_term = LoweredTerm {
        block: vec![
            Stmt::Var {
                var: VarId(3),
                ty: radix_kir::Type::Scalar(ScalarType::F32),
            },
            Stmt::Assign {
                var: VarId(3),
                value: expr::lit_f32(2.5),
            },
        ],
        value: Expr::Var(VarId(3)),
        scalar: ScalarType::F32,
        params: Vec::new(),
        vars: 1,
        private_arrays: Vec::new(),
        next_private: 0,
    };
    assert_eq!(pure_term_expr(&ok_term), Some(expr::lit_f32(2.5)));

    // A faulting term is staged, not inlined.
    let faulting = LoweredTerm {
        block: vec![
            Stmt::Fault(FaultRecord {
                code: 1,
                detail: None,
            }),
            Stmt::Assign {
                var: VarId(3),
                value: expr::lit_f32(1.0),
            },
        ],
        value: Expr::Var(VarId(3)),
        scalar: ScalarType::F32,
        params: Vec::new(),
        vars: 1,
        private_arrays: Vec::new(),
        next_private: 0,
    };
    assert!(pure_term_expr(&faulting).is_none());

    // Multiple assignments to the result variable are staged.
    let double_assign = LoweredTerm {
        block: vec![
            Stmt::Assign {
                var: VarId(3),
                value: expr::lit_f32(1.0),
            },
            Stmt::Assign {
                var: VarId(3),
                value: expr::lit_f32(2.0),
            },
        ],
        value: Expr::Var(VarId(3)),
        scalar: ScalarType::F32,
        params: Vec::new(),
        vars: 1,
        private_arrays: Vec::new(),
        next_private: 0,
    };
    assert!(pure_term_expr(&double_assign).is_none());

    // Extra statements are staged.
    let extra_stmt = LoweredTerm {
        block: vec![
            Stmt::Let {
                var: VarId(4),
                value: expr::lit_f32(1.0),
            },
            Stmt::Assign {
                var: VarId(3),
                value: Expr::Var(VarId(4)),
            },
        ],
        value: Expr::Var(VarId(3)),
        scalar: ScalarType::F32,
        params: Vec::new(),
        vars: 2,
        private_arrays: Vec::new(),
        next_private: 0,
    };
    assert!(pure_term_expr(&extra_stmt).is_none());
}

#[test]
fn faults_detects_nested_control_flow_faults() {
    let clean = vec![Stmt::If {
        cond: Expr::Const(Constant::Bool(true)),
        then_block: vec![Stmt::Return],
        else_block: Vec::new(),
    }];
    assert!(!faults(&clean));

    let nested_fault = vec![Stmt::Loop {
        body: vec![Stmt::If {
            cond: Expr::Const(Constant::Bool(true)),
            then_block: Vec::new(),
            else_block: vec![Stmt::Fault(FaultRecord {
                code: 0,
                detail: None,
            })],
        }],
    }];
    assert!(faults(&nested_fault));
}

#[test]
fn const_track_temp_aggregates_are_mutually_exclusive_by_kind() {
    let mut track = ConstTrack::default();
    let t0 = MirTempId(0);
    let t1 = MirTempId(1);
    let t2 = MirTempId(2);
    let t3 = MirTempId(3);
    let dummy_ty = MirType::semantic(radix_types::TypeId(0));

    track.temp_aggregates.insert(t0, TempAggregate::DeadArray);
    track.temp_aggregates.insert(
        t1,
        TempAggregate::EmptyTensor {
            ty: dummy_ty,
            fill: None,
        },
    );
    track.temp_aggregates.insert(
        t2,
        TempAggregate::ConstTensor {
            ty: dummy_ty,
            values: vec![Constant::Bool(true)],
        },
    );
    track.temp_aggregates.insert(
        t3,
        TempAggregate::Operands {
            ty: dummy_ty,
            cell: crate::lane::types::Cell {
                scalar: ScalarType::F32,
                policy: StorePolicy::Plain,
                carrier: Carrier::F32,
                range: None,
            },
            items: Vec::new(),
        },
    );

    assert!(track.is_array_temp(t0));
    assert!(!track.is_materializable_tensor_temp(t0));
    assert!(track.take_vacua_tensor(t0).is_none());
    // Failed take must leave DeadArray intact.
    assert!(track.is_array_temp(t0));

    // An operands array temp is an array temp (a scalar read refuses) but
    // not a const one; its take yields the retained operands and consumes
    // the state, while a const take must leave it intact.
    assert!(track.is_array_temp(t3));
    assert!(!track.is_const_array_temp(t3));
    assert!(track.is_operand_array_temp(t3));
    assert!(!track.is_materializable_tensor_temp(t3));
    assert!(track.take_const_array(t3).is_none());
    assert!(track.is_operand_array_temp(t3));
    assert!(track.take_operands_array(t3).is_some());
    assert!(!track.is_array_temp(t3));

    assert!(track.is_materializable_tensor_temp(t1));
    assert!(track.take_const_tensor(t1).is_none());
    assert!(track.take_vacua_tensor(t1).is_some());
    assert!(!track.is_materializable_tensor_temp(t1));

    assert!(track.take_const_tensor(t2).is_some());
    assert!(!track.is_materializable_tensor_temp(t2));
}

#[test]
fn reduced_result_narrowing_and_intrinsic_name_strip_fields() {
    let mut types = TypeTable::new();
    let i32_id = types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::I32));
    let i64_id = types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::I64));
    assert!(reduced_result_is_narrower(
        &types,
        MirType::semantic(i32_id),
        Carrier::Int,
        ScalarType::I64
    ));
    assert!(!reduced_result_is_narrower(
        &types,
        MirType::semantic(i64_id),
        Carrier::Int,
        ScalarType::I64
    ));
    assert!(!reduced_result_is_narrower(
        &types,
        MirType::semantic(i64_id),
        Carrier::F32,
        ScalarType::F32
    ));
    assert!(reduced_result_is_narrower(
        &types,
        MirType::semantic(i64_id),
        Carrier::F32,
        ScalarType::F64
    ));

    // The math intrinsics name their operation as the source spells it, so a
    // lane refusal names `atan2` / `expm1`, never the variant Debug.
    assert_eq!(
        intrinsic_name(&MirIntrinsic::Collection(MirCollectionOp::Atan2)),
        "atan2"
    );
    assert_eq!(
        intrinsic_name(&MirIntrinsic::Collection(MirCollectionOp::TensorMath(
            MirMathFunction::Expm1
        ))),
        "tensor math `expm1`"
    );
    assert_eq!(
        intrinsic_name(&MirIntrinsic::Collection(MirCollectionOp::ScalarMath(
            MirMathFunction::Log1p
        ))),
        "scalar math `log1p`"
    );
    // Unrelated intrinsics keep their variant path.
    assert_eq!(
        intrinsic_name(&MirIntrinsic::Collection(MirCollectionOp::ArrayAdd)),
        "Collection(ArrayAdd)"
    );
}

#[test]
fn conv_shift_inplace_channel_disjoint_lowers_and_runs_in_parallel_lanes() {
    use crate::CollectionKernelPlan;
    use crate::device_program::{
        DeviceProgramBuildOptions, DeviceProgramLifetime, build_device_program_with_emissions,
    };
    use radix_hir::LibraryRegistry;
    use radix_kir::Determinism;
    use radix_kir::param::Param;
    use radix_kir_oracle::{Buffer, Memory, Value};
    use radix_mir_lower::lower::{MirLoweringOptions, lower_analyzed_unit};
    use radix_runtime_contract::display_tokens::DisplayTokens;
    use radix_semantic::analyzed_application::{AnalysisStamp, AnalyzedModuleApplicationView};
    use radix_semantic::capability::FunctionProvenanceTable;
    use radix_semantic::locale::{LocalePack, workspace_locale_pack_path};
    use radix_semantic::{FunctionFactTable, PassConfig, QualifiedIdentityTable, ResolvedUseIndex};

    let source = r"@ public
kernel conv_shift_inplace<size T, size C>(
    mut tensor<f32, [T, C]> buf,
    ref tensor<f32, [C]> new_row,
    i32 site_start,
    i32 site_end
) → void {
    for from new_row at [c] thread lane {
        let i32 max_rows ← T ↦ i32 ⊥ 0
        if site_start ≽ 0 and site_start ≺ site_end and site_end ≼ max_rows {
            for range site_start ‥ site_end - 1 let r {
                buf[[r, c]] ← buf[[r + 1, c]]
            }
            buf[[site_end - 1, c]] ← new_row[[c]]
        }
    }
}

@ public
fn host_call() → void {
    mut tensor<f32, [4, 3]> buf ← tf32[4, 3] {}
    let tensor<f32, [3]> new_row ← tf32[3] {}
    conv_shift_inplace<size 4, size 3>(mut buf, ref new_row, 1, 4)
}
";
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path("en")).expect("locale");
    let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(source, &pack));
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
        hir: analysis.hir.as_ref().expect("analyzed HIR"),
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
    assert_eq!(device.kernels.len(), 1, "expected one lowered lane kernel");
    assert!(
        matches!(
            &device.kernels[0].plan,
            CollectionKernelPlan::LaneGrid { .. }
        ),
        "expected LaneGrid plan, got {:?}",
        device.kernels[0].plan
    );

    let target = radix_kir::Target::metal();
    let programs = crate::profile::lower_kernel(
        &lowered.validated,
        &lowered.device_function_metadata,
        &device.kernels[0],
        &emissions[0],
        &target,
        Determinism::Bounded,
    )
    .expect("KIR lowering for Metal");
    assert_eq!(programs.len(), 1, "expected one KIR launch stage");
    radix_kir::validate(&programs[0], &target).expect("KIR validates for Metal");

    let initial_buf: [f32; 12] = [
        1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
    ];
    let new_row_vals: [f32; 3] = [13.0, 14.0, 15.0];
    let make_buf = |values: &[f32]| {
        let mut buf = Buffer::zeroed(ScalarType::F32, values.len());
        for (idx, value) in values.iter().enumerate() {
            buf.write(idx as i128, &Value::F32(*value), StorePolicy::Trapping)
                .expect("write fixture cell");
        }
        buf
    };

    let mut buffer_names = Vec::new();
    let mut scalar_names = Vec::new();
    for param in programs[0].stages[0].params() {
        match param {
            Param::Buffer { name, .. } => buffer_names.push(name.clone()),
            Param::Scalar { name, .. } => scalar_names.push(name.clone()),
            _ => {}
        }
    }
    assert_eq!(buffer_names.len(), 2, "buf and new_row buffers");
    assert_eq!(scalar_names.len(), 2, "site_start and site_end scalars");

    let mut memory = Memory::new()
        .with_buffer(&buffer_names[0], make_buf(&initial_buf))
        .with_buffer(&buffer_names[1], make_buf(&new_row_vals))
        .with_extent(&buffer_names[0], 0, 4)
        .with_extent(&buffer_names[0], 1, 3)
        .with_extent(&buffer_names[1], 0, 3)
        .with_scalar(&scalar_names[0], Value::Int(1))
        .with_scalar(&scalar_names[1], Value::Int(4));

    let run = radix_kir_oracle::run_legalized(&programs[0], &target, &mut memory)
        .expect("KIR oracle executes parallel channel lanes");
    assert_eq!(run.fault, None, "oracle execution must not fault");

    let actual: Vec<f32> = (0..12)
        .map(|idx| {
            match memory
                .buffer(&buffer_names[0])
                .expect("buf")
                .read(idx as i128)
                .expect("cell")
            {
                Value::F32(v) => v,
                other => panic!("unexpected cell value: {other:?}"),
            }
        })
        .collect();
    assert_eq!(
        actual,
        vec![
            1.0, 2.0, 3.0, // row 0 preserved
            7.0, 8.0, 9.0, // row 1 <- row 2
            10.0, 11.0, 12.0, // row 2 <- row 3
            13.0, 14.0, 15.0, // row 3 <- new_row
        ]
    );
}

#[test]
fn multi_axis_leading_prefix_3d_lowers_and_runs_in_parallel_lanes() {
    use crate::CollectionKernelPlan;
    use crate::device_program::{
        DeviceProgramBuildOptions, DeviceProgramLifetime, build_device_program_with_emissions,
    };
    use radix_hir::LibraryRegistry;
    use radix_kir::Determinism;
    use radix_kir::param::Param;
    use radix_kir_oracle::{Buffer, Memory, Value};
    use radix_mir_lower::lower::{MirLoweringOptions, lower_analyzed_unit};
    use radix_runtime_contract::display_tokens::DisplayTokens;
    use radix_semantic::analyzed_application::{AnalysisStamp, AnalyzedModuleApplicationView};
    use radix_semantic::capability::FunctionProvenanceTable;
    use radix_semantic::locale::{LocalePack, workspace_locale_pack_path};
    use radix_semantic::{FunctionFactTable, PassConfig, QualifiedIdentityTable, ResolvedUseIndex};

    let source = r"@ public
kernel scatter_3d<size P, size KH, size D, size G>(
    mut tensor<f32, [P, KH, D, G]> part,
    ref tensor<f32, [P, KH, D]> dom
) → void {
    for from dom at [p, kh, d] thread lane let val {
        let i32 g_count ← G ↦ i32 ⊥ 0
        for exclusive g_count let g {
            part[[p, kh, d, g]] ← val + (g ↦ f32 ⊥ 0.0)
        }
    }
}

@ public
fn host_call() → void {
    mut tensor<f32, [2, 2, 2, 3]> part ← tf32[2, 2, 2, 3] {}
    let tensor<f32, [2, 2, 2]> dom ← tf32[2, 2, 2] {}
    scatter_3d<size 2, size 2, size 2, size 3>(mut part, ref dom)
}
";
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path("en")).expect("locale");
    let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(source, &pack));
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
        hir: analysis.hir.as_ref().expect("analyzed HIR"),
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
    assert_eq!(device.kernels.len(), 1, "expected one lowered lane kernel");
    assert!(
        matches!(
            &device.kernels[0].plan,
            CollectionKernelPlan::LaneGrid { rank: 3, .. }
        ),
        "expected 3D LaneGrid plan, got {:?}",
        device.kernels[0].plan
    );

    let target = radix_kir::Target::metal();
    let programs = crate::profile::lower_kernel(
        &lowered.validated,
        &lowered.device_function_metadata,
        &device.kernels[0],
        &emissions[0],
        &target,
        Determinism::Bounded,
    )
    .expect("KIR lowering for Metal");
    assert_eq!(programs.len(), 1, "expected one KIR launch stage");
    radix_kir::validate(&programs[0], &target).expect("KIR validates for Metal");

    let dom_vals: [f32; 8] = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0];
    let make_buf = |values: &[f32]| {
        let mut buf = Buffer::zeroed(ScalarType::F32, values.len());
        for (idx, value) in values.iter().enumerate() {
            buf.write(idx as i128, &Value::F32(*value), StorePolicy::Trapping)
                .expect("write fixture cell");
        }
        buf
    };

    let buffer_names: Vec<String> = programs[0].stages[0]
        .params()
        .iter()
        .filter_map(|param| match param {
            Param::Buffer { name, .. } => Some(name.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(buffer_names.len(), 2, "part and dom buffers");

    let mut memory = Memory::new()
        .with_buffer(&buffer_names[0], make_buf(&[0.0; 24]))
        .with_buffer(&buffer_names[1], make_buf(&dom_vals))
        .with_extent(&buffer_names[0], 0, 2)
        .with_extent(&buffer_names[0], 1, 2)
        .with_extent(&buffer_names[0], 2, 2)
        .with_extent(&buffer_names[0], 3, 3)
        .with_extent(&buffer_names[1], 0, 2)
        .with_extent(&buffer_names[1], 1, 2)
        .with_extent(&buffer_names[1], 2, 2);

    let run = radix_kir_oracle::run_legalized(&programs[0], &target, &mut memory)
        .expect("KIR oracle executes 3D leading-prefix lanes");
    assert_eq!(run.fault, None, "oracle execution must not fault");

    let actual: Vec<f32> = (0..24)
        .map(|idx| {
            match memory
                .buffer(&buffer_names[0])
                .expect("part")
                .read(idx as i128)
                .expect("cell")
            {
                Value::F32(v) => v,
                other => panic!("unexpected cell value: {other:?}"),
            }
        })
        .collect();
    let expected: Vec<f32> = dom_vals
        .iter()
        .flat_map(|base| [base + 0.0, base + 1.0, base + 2.0])
        .collect();
    assert_eq!(actual, expected);
}
