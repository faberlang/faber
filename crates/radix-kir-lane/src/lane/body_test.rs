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
