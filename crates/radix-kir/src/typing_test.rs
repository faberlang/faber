//! Focused unit tests for KIR lexical typing, operand domain validation,
//! Raw vs. Legal mode checks, and signed-64 overflow site collection.

use super::{TypingMode, check, check_mode, signed_arithmetic_faults, signed_word_sites};
use crate::build::expr;
use crate::fold::{Domain, Fold, FoldOp, FoldOrder, FoldScope, SlotOrder};
use crate::fragment::{FragId, FragShape, FragmentSpec};
use crate::ir::{
    ArithOp, AtomicOp, CompareOp, Constant, DecimalOp, DotOrder, Expr, MathFn, MemoryOrder, Place,
    Rounding, Scope, Stmt, StorePolicy, UnaryOp, VarId, WordOp,
};
use crate::param::{Access, AlignFact, ConstantSlot, ExtentMap, Param};
use crate::program::{
    Determinism, Kernel, KernelDomain, Launch, PrivateArray, Program, Scratch, ScratchInit, Stage,
    StageSpan, StageWork,
};
use crate::scan::{Scan, ScanOp, ScanOrder, ScanTotal};
use crate::size::Size;
use crate::target::TargetId;
use crate::types::{AccessWidth, ElemType, Field, Packed, Record, ScalarType, Type};
use crate::validate::ValidationError;
use radix_syntax::KernelTier;

fn kernel_with(params: Vec<Param>, body: Vec<Stmt>) -> (Program, Kernel) {
    let kernel = Kernel {
        signature: params.clone(),
        domain: KernelDomain::Cooperative,
        name: "k".to_owned(),
        params,
        shared: Vec::new(),
        private: Vec::new(),
        body,
        assumptions: Vec::new(),
    };
    let program = Program {
        name: "p".to_owned(),
        target: TargetId("metal".to_owned()),
        tier: KernelTier::Default,
        determinism: Determinism::Bounded,
        selection: None,
        extent_map: ExtentMap::default(),
        scratch: Vec::new(),
        stages: vec![Stage {
            wide_buffers: Vec::new(),
            work: StageWork::Kernel(kernel.clone()),
            launch: Launch::linear(Size::lit(1), Size::lit(1)),
            span: StageSpan::default(),
        }],
    };
    (program, kernel)
}

fn type_errors(program: &Program, kernel: &Kernel, mode: TypingMode) -> Vec<ValidationError> {
    let mut errors = Vec::new();
    check_mode(program, kernel, mode, &mut errors);
    errors
}

fn has_type_error(errors: &[ValidationError], context: &str, reason: &str) -> bool {
    errors.iter().any(|err| {
        matches!(
            err,
            ValidationError::TypeChecking {
                context: c,
                reason: r,
                ..
            } if c == context && r == reason
        )
    })
}

fn spec_f32() -> FragmentSpec {
    FragmentSpec {
        elem: ScalarType::F32,
        shape: FragShape { m: 8, n: 8, k: 8 },
    }
}

fn spec_f16() -> FragmentSpec {
    FragmentSpec {
        elem: ScalarType::F16,
        shape: FragShape { m: 8, n: 8, k: 8 },
    }
}

#[test]
fn raw_mode_refuses_legal_only_nodes_and_legal_mode_validates_carrier() {
    let word = Expr::Word {
        op: WordOp::Add,
        carrier: ScalarType::I64,
        a: Box::new(expr::lit_int(ScalarType::I64, 1)),
        b: Box::new(expr::lit_int(ScalarType::I64, 2)),
    };
    let ovf = Expr::Overflows {
        op: WordOp::Mul,
        carrier: ScalarType::I64,
        a: Box::new(expr::lit_int(ScalarType::I64, 3)),
        b: Box::new(expr::lit_int(ScalarType::I32, 4)),
    };
    let (program, kernel) = kernel_with(
        vec![],
        vec![
            Stmt::Let {
                var: VarId(0),
                value: word,
            },
            Stmt::Let {
                var: VarId(1),
                value: ovf,
            },
        ],
    );

    let mut raw_errors = Vec::new();
    check(&program, &kernel, &mut raw_errors);
    assert!(
        raw_errors
            .iter()
            .any(|e| matches!(e, ValidationError::LegalOnlyNode { node: "word", .. }))
    );
    assert!(raw_errors.iter().any(|e| matches!(
        e,
        ValidationError::LegalOnlyNode {
            node: "overflows",
            ..
        }
    )));

    let legal_errors = type_errors(&program, &kernel, TypingMode::Legal);
    assert_eq!(legal_errors.len(), 1);
    assert!(has_type_error(
        &legal_errors,
        "overflows",
        "the operands are exactly i64"
    ));
}

#[test]
fn legal_mode_widens_narrow_negation_and_i32_division() {
    let neg_i32 = Expr::Unary(UnaryOp::Neg, Box::new(expr::lit_int(ScalarType::I32, 5)));
    let div_i32 = Expr::Arith(
        ArithOp::Div,
        Box::new(expr::lit_int(ScalarType::I32, 10)),
        Box::new(expr::lit_int(ScalarType::I32, 3)),
    );
    let check_neg = Expr::Word {
        op: WordOp::Add,
        carrier: ScalarType::I64,
        a: Box::new(neg_i32),
        b: Box::new(div_i32),
    };
    let (program, kernel) = kernel_with(
        vec![],
        vec![Stmt::Let {
            var: VarId(0),
            value: check_neg,
        }],
    );
    let legal_errors = type_errors(&program, &kernel, TypingMode::Legal);
    assert!(
        legal_errors.is_empty(),
        "unexpected errors: {legal_errors:?}"
    );
}

#[test]
fn parameter_validation_checks_duplicates_constants_bf16_and_packed_layouts() {
    let (program, kernel) = kernel_with(
        vec![
            Param::Scalar {
                name: "x".to_owned(),
                ty: ScalarType::Bf16.into(),
            },
            Param::Scalar {
                name: "x".to_owned(),
                ty: ScalarType::F32.into(),
            },
            Param::Constants {
                name: "c1".to_owned(),
                slots: vec![],
            },
            Param::Constants {
                name: "c2".to_owned(),
                slots: vec![
                    ConstantSlot::Window("w".to_owned()),
                    ConstantSlot::Window("w".to_owned()),
                ],
            },
            Param::Buffer {
                name: "q".to_owned(),
                elem: ElemType::Packed(Packed { bits: 0, block: 32 }),
                access: Access::Read,
                align: AlignFact::Element,
            },
        ],
        vec![],
    );

    let errors = type_errors(&program, &kernel, TypingMode::Raw);
    assert!(has_type_error(
        &errors,
        "parameter",
        "only one constants block is allowed"
    ));
    assert!(has_type_error(
        &errors,
        "parameter",
        "duplicate parameter identity"
    ));
    assert!(has_type_error(
        &errors,
        "parameter",
        "bf16 is storage only: a scalar parameter is f32"
    ));
    assert!(has_type_error(
        &errors,
        "parameter",
        "constants block has no slots"
    ));
    assert!(has_type_error(
        &errors,
        "parameter",
        "duplicate constants slot"
    ));
    assert!(has_type_error(
        &errors,
        "parameter",
        "invalid packed element layout"
    ));
}

#[test]
fn private_array_initializer_allows_f16_and_bf16_storage_literals_and_rejects_mismatches() {
    let (mut program, mut kernel) = kernel_with(vec![], vec![]);
    kernel.private.push(PrivateArray {
        name: "lut_f16".to_owned(),
        elem: ScalarType::F16.into(),
        len: Size::lit(2),
        max_len: None,
        init: Some(vec![
            Constant::Float {
                ty: ScalarType::F32,
                value: 1.0,
            },
            Constant::Float {
                ty: ScalarType::F64,
                value: 2.0,
            },
        ]),
    });
    kernel.private.push(PrivateArray {
        name: "bad_len".to_owned(),
        elem: ScalarType::I32.into(),
        len: Size::lit(2),
        max_len: None,
        init: Some(vec![Constant::Int {
            ty: ScalarType::I32,
            value: 1,
        }]),
    });
    program.stages[0] = Stage {
        wide_buffers: Vec::new(),
        work: StageWork::Kernel(kernel.clone()),
        launch: Launch::linear(Size::lit(1), Size::lit(1)),
        span: StageSpan::default(),
    };

    let errors = type_errors(&program, &kernel, TypingMode::Raw);
    assert_eq!(errors.len(), 1);
    assert!(has_type_error(
        &errors,
        "private array",
        "constant private array length must match initializer count"
    ));
}

#[test]
fn signed_64_overflow_tracking_respects_literal_subtraction_and_multiplication() {
    let (_, safe_kernel) = kernel_with(
        vec![Param::Scalar {
            name: "n".to_owned(),
            ty: ScalarType::I32.into(),
        }],
        vec![
            Stmt::Let {
                var: VarId(0),
                value: Expr::Arith(
                    ArithOp::Add,
                    Box::new(Expr::ScalarOf("n".to_owned())),
                    Box::new(expr::lit_int(ScalarType::I64, 1)),
                ),
            },
            Stmt::Let {
                var: VarId(1),
                value: Expr::Arith(
                    ArithOp::Sub,
                    Box::new(expr::lit_int(ScalarType::I64, 10)),
                    Box::new(Expr::ScalarOf("n".to_owned())),
                ),
            },
        ],
    );
    assert!(!signed_arithmetic_faults(&safe_kernel, &[]));
    assert!(signed_word_sites(&safe_kernel, &[]).is_empty());

    let (_, unsafe_kernel) = kernel_with(
        vec![
            Param::Scalar {
                name: "x".to_owned(),
                ty: ScalarType::U32.into(),
            },
            Param::Scalar {
                name: "y".to_owned(),
                ty: ScalarType::I64.into(),
            },
        ],
        vec![Stmt::If {
            cond: Expr::Const(Constant::Bool(true)),
            then_block: vec![
                Stmt::Let {
                    var: VarId(0),
                    value: Expr::Arith(
                        ArithOp::Mul,
                        Box::new(Expr::ScalarOf("x".to_owned())),
                        Box::new(Expr::ScalarOf("x".to_owned())),
                    ),
                },
                Stmt::Let {
                    var: VarId(1),
                    value: Expr::Arith(
                        ArithOp::Sub,
                        Box::new(expr::lit_int(ScalarType::I64, i128::from(i64::MAX))),
                        Box::new(Expr::ScalarOf("y".to_owned())),
                    ),
                },
            ],
            else_block: vec![],
        }],
    );
    assert!(signed_arithmetic_faults(&unsafe_kernel, &[]));
    let sites = signed_word_sites(&unsafe_kernel, &[]);
    assert_eq!(sites.len(), 2);
    let details: Vec<&str> = sites.values().copied().collect();
    assert!(details.contains(&"u32 mul"));
    assert!(details.contains(&"i64 sub"));
}

#[test]
fn scoped_bindings_and_fragment_specs_restore_across_nested_blocks() {
    let (program, kernel) = kernel_with(
        vec![Param::Buffer {
            name: "out".to_owned(),
            elem: ElemType::Value(ScalarType::F32.into()),
            access: Access::Write,
            align: AlignFact::Element,
        }],
        vec![
            Stmt::Var {
                var: VarId(0),
                ty: ScalarType::I32.into(),
            },
            Stmt::FragFill {
                frag: FragId(0),
                spec: spec_f32(),
                value: Expr::Const(Constant::Float {
                    ty: ScalarType::F32,
                    value: 0.0,
                }),
            },
            Stmt::If {
                cond: Expr::Const(Constant::Bool(true)),
                then_block: vec![
                    // Shadow VarId(0) with f32 inside the `then` branch.
                    Stmt::Var {
                        var: VarId(0),
                        ty: ScalarType::F32.into(),
                    },
                    Stmt::Assign {
                        var: VarId(0),
                        value: Expr::Const(Constant::Float {
                            ty: ScalarType::F32,
                            value: 0.0,
                        }),
                    },
                    // Rebind FragId(0) with a different spec inside the branch -> error.
                    Stmt::FragFill {
                        frag: FragId(0),
                        spec: spec_f16(),
                        value: Expr::Const(Constant::Float {
                            ty: ScalarType::F32,
                            value: 0.0,
                        }),
                    },
                ],
                else_block: vec![],
            },
            // After exiting `then`, VarId(0) is i32 again and FragId(0) is spec_f32 again.
            Stmt::Assign {
                var: VarId(0),
                value: expr::lit_int(ScalarType::I32, 7),
            },
            Stmt::TileMma {
                spec: spec_f32(),
                a: FragId(0),
                b: FragId(0),
                acc: FragId(0),
            },
            Stmt::FragStore {
                frag: FragId(0),
                to: Place::Buffer {
                    param: "out".to_owned(),
                    index: Box::new(expr::lit_int(ScalarType::U32, 0)),
                },
                pitch: expr::lit_int(ScalarType::U32, 8),
                epilogue: None,
            },
        ],
    );

    let errors = type_errors(&program, &kernel, TypingMode::Raw);
    assert!(has_type_error(&errors, "fragment", "fragment type changed"));
    assert!(!has_type_error(
        &errors,
        "assign",
        "value does not match local type"
    ));
    assert!(!has_type_error(
        &errors,
        "tile mma",
        "incompatible fragment type or shape"
    ));
}

#[test]
fn convert_math_ldexp_wide_bf16_load_and_determinism_checks() {
    let f32_val = Expr::Const(Constant::Float {
        ty: ScalarType::F32,
        value: 1.0,
    });
    let (mut program, kernel) = kernel_with(
        vec![
            Param::Buffer {
                name: "bf".to_owned(),
                elem: ElemType::Value(ScalarType::Bf16.into()),
                access: Access::Read,
                align: AlignFact::Element,
            },
            Param::Buffer {
                name: "out".to_owned(),
                elem: ElemType::Value(ScalarType::F32.into()),
                access: Access::Write,
                align: AlignFact::Element,
            },
        ],
        vec![
            // Wide bf16 load widens to vector<f32, 4>.
            Stmt::Let {
                var: VarId(0),
                value: Expr::Load {
                    from: Place::Buffer {
                        param: "bf".to_owned(),
                        index: Box::new(expr::lit_int(ScalarType::U32, 0)),
                    },
                    width: AccessWidth::W4,
                    align: AlignFact::Element,
                },
            },
            // Deterministic float dot triggers NondeterministicOperation.
            Stmt::Let {
                var: VarId(1),
                value: Expr::Dot {
                    a: Box::new(Expr::Var(VarId(0))),
                    b: Box::new(Expr::Var(VarId(0))),
                    width: AccessWidth::W4,
                    order: DotOrder::Target,
                },
            },
            // ldexp takes (f32, integer).
            Stmt::Let {
                var: VarId(2),
                value: Expr::Math {
                    func: MathFn::Ldexp,
                    args: vec![f32_val.clone(), expr::lit_int(ScalarType::I32, 2)],
                },
            },
            // bf16 <-> f16 direct convert is refused.
            Stmt::Let {
                var: VarId(3),
                value: Expr::Convert {
                    value: Box::new(Expr::Convert {
                        value: Box::new(f32_val),
                        to: ScalarType::Bf16,
                        policy: StorePolicy::Plain,
                        rounding: Rounding::NearestEven,
                    }),
                    to: ScalarType::F16,
                    policy: StorePolicy::Plain,
                    rounding: Rounding::NearestEven,
                },
            },
        ],
    );
    program.determinism = Determinism::Deterministic;

    let errors = type_errors(&program, &kernel, TypingMode::Raw);
    assert!(errors.iter().any(|e| matches!(
        e,
        ValidationError::NondeterministicOperation {
            op: "dot",
            ty: ScalarType::F32,
            ..
        }
    )));
    assert!(has_type_error(
        &errors,
        "convert",
        "conversion between these domains is not supported"
    ));
    assert_eq!(errors.len(), 2, "unexpected errors: {errors:?}");
}

#[test]
fn fold_scan_atomic_and_decimal_typing_rules() {
    let (mut program, kernel) = kernel_with(
        vec![
            Param::Buffer {
                name: "buf".to_owned(),
                elem: ElemType::Value(ScalarType::F32.into()),
                access: Access::ReadWrite,
                align: AlignFact::Element,
            },
            Param::Scalar {
                name: "rec".to_owned(),
                ty: Type::Record(Record {
                    name: "pair".to_owned(),
                    size: 8,
                    align: 8,
                    fields: vec![Field {
                        name: "a".to_owned(),
                        ty: ScalarType::I64.into(),
                        offset: 0,
                    }],
                }),
            },
        ],
        vec![
            Stmt::Fold(Fold {
                op: FoldOp::Count,
                ty: ScalarType::U32,
                domain: Domain {
                    count: Size::lit(4),
                    index: VarId(10),
                    elem: Box::new(Expr::Compare(
                        CompareOp::Gt,
                        Box::new(Expr::Var(VarId(10))),
                        Box::new(expr::lit_int(ScalarType::U32, 0)),
                    )),
                },
                scope: FoldScope::Serial,
                order: FoldOrder::Target,
                result: VarId(11),
            }),
            Stmt::Scan(Scan {
                op: ScanOp::Sum,
                total: ScanTotal::Inclusive,
                domain: Domain {
                    count: Size::lit(4),
                    index: VarId(12),
                    elem: Box::new(Expr::Const(Constant::Float {
                        ty: ScalarType::F32,
                        value: 0.0,
                    })),
                },
                output: Place::Buffer {
                    param: "buf".to_owned(),
                    index: Box::new(Expr::Var(VarId(12))),
                },
                order: ScanOrder::Blocked {
                    block: Size::lit(4),
                    carry_order: SlotOrder::Ascending,
                },
            }),
            Stmt::Atomic {
                op: AtomicOp::Add,
                target: Place::Scratch {
                    name: "sc".to_owned(),
                    index: Box::new(Expr::Var(VarId(11))),
                },
                value: expr::lit_int(ScalarType::I32, 1),
                expected: None,
                scope: Scope::Device,
                order: MemoryOrder::Relaxed,
                result: Some(VarId(13)),
            },
            Stmt::Let {
                var: VarId(14),
                value: Expr::Decimal {
                    op: DecimalOp::Widen,
                    args: vec![Expr::FieldOf {
                        param: "rec".to_owned(),
                        field: "a".to_owned(),
                    }],
                },
            },
            Stmt::Let {
                var: VarId(15),
                value: Expr::Decimal {
                    op: DecimalOp::Mantissa(ScalarType::I64),
                    args: vec![Expr::Var(VarId(14))],
                },
            },
            Stmt::Let {
                var: VarId(16),
                value: Expr::SubgroupBroadcast {
                    value: Box::new(Expr::Var(VarId(15))),
                    lane: Box::new(expr::lit_int(ScalarType::U32, 0)),
                },
            },
        ],
    );
    program.scratch.push(Scratch {
        name: "sc".to_owned(),
        elem: ScalarType::I32.into(),
        len: Size::lit(8),
        init: ScratchInit::Zero,
    });
    let errors = type_errors(&program, &kernel, TypingMode::Raw);
    assert!(errors.is_empty(), "unexpected errors: {errors:?}");
}

#[test]
fn storage_float_conversion_domains() {
    use super::convert_supported;
    for storage in [ScalarType::F16, ScalarType::Bf16] {
        for (other, outward, inward) in [
            (storage, true, true),
            (ScalarType::F32, true, true),
            (ScalarType::F64, true, false),
            (ScalarType::I32, false, false),
        ] {
            assert_eq!(convert_supported(&storage.into(), other), outward);
            assert_eq!(convert_supported(&other.into(), storage), inward);
        }
        let other = if storage == ScalarType::F16 {
            ScalarType::Bf16
        } else {
            ScalarType::F16
        };
        assert!(!convert_supported(&storage.into(), other));
        assert!(!convert_supported(&other.into(), storage));
    }
    assert!(convert_supported(&ScalarType::I32.into(), ScalarType::F64));
    assert!(!convert_supported(
        &Type::Vector {
            elem: ScalarType::F32,
            width: crate::types::VectorWidth::W2
        },
        ScalarType::F16
    ));
}
