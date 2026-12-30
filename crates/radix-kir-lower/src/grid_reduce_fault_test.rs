use super::contains_fault;
use radix_kir::build::expr::{lit_bool, lit_u32};
use radix_kir::ir::{FaultRecord, Stmt};
use radix_kir::{Size, VarId};

#[test]
fn finds_faults_in_both_branches_and_nested_loops() {
    let fault = Stmt::Fault(FaultRecord {
        code: 1,
        detail: None,
    });
    let branch = |then_block, else_block| Stmt::If {
        cond: lit_bool(true),
        then_block,
        else_block,
    };
    let counted = |body| Stmt::For {
        var: VarId(1),
        from: lit_u32(0),
        to: lit_u32(1),
        step: Size::lit(1),
        law: None,
        body,
    };
    assert!(!contains_fault(&[branch(vec![counted(vec![])], vec![])]));
    assert!(contains_fault(&[branch(vec![fault.clone()], vec![])]));
    assert!(contains_fault(&[branch(
        vec![],
        vec![counted(vec![Stmt::Loop { body: vec![fault] }])],
    )]));
}

#[test]
fn statement_fusion_prerequisite_checks_captures_and_nested_faults() {
    use super::{TermCapture, TermStage, no_fault_or_tensor_capture};
    use radix_kir::{Record, ScalarType};

    let mut term = TermStage {
        coords: vec![],
        element: VarId(10),
        element_scalar: ScalarType::F32,
        element_lanes: 1,
        block: vec![Stmt::If {
            cond: lit_bool(true),
            then_block: vec![],
            else_block: vec![Stmt::Loop { body: vec![] }],
        }],
        value: radix_kir::Expr::Var(VarId(10)),
        value_scalar: ScalarType::F32,
        captures: vec![TermCapture::Scalar {
            name: "p".into(),
            ty: ScalarType::F32,
        }],
    };
    term.captures.push(TermCapture::Record {
        name: "params".into(),
        record: Record {
            name: "Params".into(),
            size: 0,
            align: 1,
            fields: vec![],
        },
    });
    assert!(no_fault_or_tensor_capture(&term));
    term.captures.push(TermCapture::Tensor {
        name: "t".into(),
        elem: ScalarType::F32,
        axes: vec![],
        static_count: None,
        static_extents: None,
    });
    assert!(!no_fault_or_tensor_capture(&term));
    term.captures.pop();
    term.block.push(Stmt::Loop {
        body: vec![Stmt::Fault(FaultRecord {
            code: 1,
            detail: None,
        })],
    });
    assert!(!no_fault_or_tensor_capture(&term));
}

#[test]
fn record_integer_widening_is_safe_but_narrowing_is_not() {
    use super::{TermCapture, TermStage, safe_statement_term};
    use radix_kir::ir::{Rounding, StorePolicy};
    use radix_kir::types::Field;
    use radix_kir::{Expr, Record, ScalarType, Type};

    let mut term = TermStage {
        coords: vec![],
        element: VarId(10),
        element_scalar: ScalarType::F32,
        element_lanes: 1,
        block: vec![],
        value: Expr::Var(VarId(10)),
        value_scalar: ScalarType::F32,
        captures: vec![TermCapture::Record {
            name: "p".into(),
            record: Record {
                name: "P".into(),
                size: 4,
                align: 4,
                fields: vec![Field {
                    name: "n".into(),
                    offset: 0,
                    ty: Type::Scalar(ScalarType::I32),
                }],
            },
        }],
    };
    let conversion = |to| Expr::Convert {
        value: Box::new(Expr::FieldOf {
            param: "p".into(),
            field: "n".into(),
        }),
        to,
        policy: StorePolicy::Plain,
        rounding: Rounding::NearestEven,
    };
    term.block.push(Stmt::Let {
        var: VarId(11),
        value: conversion(ScalarType::I64),
    });
    assert!(safe_statement_term(&term));
    term.block[0] = Stmt::Let {
        var: VarId(11),
        value: conversion(ScalarType::I16),
    };
    assert!(!safe_statement_term(&term));
    term.block[0] = Stmt::Let {
        var: VarId(11),
        value: conversion(ScalarType::U64),
    };
    assert!(!safe_statement_term(&term));
}

#[test]
fn boolean_grid_identities_and_type_checks() {
    use super::{ArgCoords, GridCombine, GridReduceSpec, OutIndex, build, fold_type, identity};
    use crate::lane::ReduceValue;
    use radix_kir::ir::StorePolicy;
    use radix_kir::{Determinism, FoldOp, KernelTier, ScalarType, Target};

    assert_eq!(fold_type(ScalarType::Bool), Some(ScalarType::Bool));
    assert_eq!(
        identity(FoldOp::All, ScalarType::Bool),
        Some(lit_bool(true))
    );
    assert_eq!(
        identity(FoldOp::Any, ScalarType::Bool),
        Some(lit_bool(false))
    );
    assert_eq!(identity(FoldOp::Sum, ScalarType::Bool), None);
    assert_eq!(fold_type(ScalarType::I32), Some(ScalarType::I64));
    assert_eq!(
        identity(FoldOp::Sum, ScalarType::F32),
        Some(radix_kir::build::expr::lit_f32(0.0))
    );
    for op in [FoldOp::All, FoldOp::Any, FoldOp::Sum] {
        let spec = GridReduceSpec {
            virtual_domain: None,
            ordered: false,
            name: "bool_grid".into(),
            op,
            elem: ScalarType::Bool,
            value: ReduceValue::Number,
            term: None,
            group: None,
            group_captures: Vec::new(),
            group_empty: None,
            input: "input".into(),
            output: "output".into(),
            output_elem: ScalarType::Bool,
            output_policy: StorePolicy::Plain,
            out_index: OutIndex::Const(0),
            arg_coords: ArgCoords::Flat,
            count: Size::lit(777),
            determinism: Determinism::Bounded,
            combine: GridCombine::TwoStage,
        };
        assert_eq!(
            build(&spec, &Target::metal(), KernelTier::Default).is_ok(),
            op != FoldOp::Sum
        );
        if op != FoldOp::Sum {
            let mut invalid = spec.clone();
            invalid.output_elem = ScalarType::I32;
            assert!(build(&invalid, &Target::metal(), KernelTier::Default).is_err());
            invalid = spec.clone();
            invalid.elem = ScalarType::I32;
            assert!(build(&invalid, &Target::metal(), KernelTier::Default).is_err());
        }
    }
}
