//! Deterministic AIR dump rendering for inspection and test assertions.

use super::{AirInspectionDump, dump_inspection, dump_program};
use crate::{
    AirBinding, AirBlock, AirExpr, AirFunction, AirFunctionId, AirOriginRole, AirParam, AirProgram,
    AirTensorOp, AirValueId,
};
use radix_hir::DefId;
use radix_lexer::{Interner, Span, Symbol};
use radix_types::TypeId;

#[test]
fn air_dump_is_deterministic() {
    let program = AirProgram {
        functions: vec![AirFunction {
            id: AirFunctionId(0),
            source: DefId(1),
            name: Symbol(1),
            params: vec![AirParam {
                value: AirValueId(0),
                source: DefId(2),
                name: Some(Symbol(2)),
                ty: TypeId(3),
                mode: radix_hir::HirParamMode::Owned,
                span: Span::default(),
            }],
            body: AirBlock::new(
                vec![AirBinding {
                    value: AirValueId(1),
                    expr: AirExpr::Copy(AirValueId(0)),
                    ty: TypeId(3),
                    span: Span::default(),
                    role: AirOriginRole::Primal,
                }],
                Some(AirValueId(1)),
                Span::default(),
            ),
            return_ty: TypeId(3),
            span: Span::default(),
            device: false,
            role: AirOriginRole::Primal,
        }],
    };

    assert_eq!(
        dump_program(&program),
        "air fn f0 def#1 -> ty#3\n  param a0 def#2 ty#3\n  a1: ty#3 = copy a0\n  result a1\n"
    );
}

#[test]
fn air_dump_empty_program() {
    let program = AirProgram { functions: vec![] };
    assert_eq!(dump_program(&program), "");
}

#[test]
fn air_dump_function_with_no_bindings() {
    let program = AirProgram {
        functions: vec![AirFunction {
            id: AirFunctionId(0),
            source: DefId(1),
            name: Symbol(1),
            params: vec![],
            body: AirBlock::new(vec![], None, Span::default()),
            return_ty: TypeId(3),
            span: Span::default(),
            device: false,
            role: AirOriginRole::Primal,
        }],
    };
    assert_eq!(dump_program(&program), "air fn f0 def#1 -> ty#3\n");
}

#[test]
fn air_inspection_dump_empty_reports_no_air_functions() {
    let interner = Interner::new();
    let dump = AirInspectionDump {
        primals: &[],
        annotated_companions: &[],
        forward_saved_companions: &[],
        unannotated_companions: &[],
    };
    assert_eq!(dump_inspection(&dump, &interner), "no air functions\n");
}

#[test]
fn air_inspection_dump_renders_named_primals_and_companions() {
    let mut interner = Interner::new();
    let f_name = interner.intern("loss");
    let bwd_name = interner.intern("loss_bwd");
    let x_name = interner.intern("x");
    let dy_name = interner.intern("dy");

    let primal = AirFunction {
        id: AirFunctionId(0),
        source: DefId(10),
        name: f_name,
        params: vec![AirParam {
            value: AirValueId(0),
            source: DefId(11),
            name: Some(x_name),
            ty: TypeId(3),
            mode: radix_hir::HirParamMode::Owned,
            span: Span::default(),
        }],
        body: AirBlock::new(
            vec![AirBinding {
                value: AirValueId(1),
                expr: AirExpr::TensorOp {
                    op: AirTensorOp::Sum,
                    args: vec![AirValueId(0)],
                },
                ty: TypeId(4),
                span: Span::default(),
                role: AirOriginRole::Primal,
            }],
            Some(AirValueId(1)),
            Span::default(),
        ),
        return_ty: TypeId(4),
        span: Span::default(),
        device: false,
        role: AirOriginRole::Primal,
    };

    let companion = AirFunction {
        id: AirFunctionId(1),
        source: DefId(12),
        name: bwd_name,
        params: vec![
            AirParam {
                value: AirValueId(0),
                source: DefId(11),
                name: Some(x_name),
                ty: TypeId(3),
                mode: radix_hir::HirParamMode::Owned,
                span: Span::default(),
            },
            AirParam {
                value: AirValueId(1),
                source: DefId(13),
                name: Some(dy_name),
                ty: TypeId(4),
                mode: radix_hir::HirParamMode::Owned,
                span: Span::default(),
            },
        ],
        body: AirBlock::new(
            vec![AirBinding {
                value: AirValueId(2),
                expr: AirExpr::Copy(AirValueId(1)),
                ty: TypeId(4),
                span: Span::default(),
                role: AirOriginRole::Primal,
            }],
            Some(AirValueId(2)),
            Span::default(),
        ),
        return_ty: TypeId(4),
        span: Span::default(),
        device: false,
        role: AirOriginRole::Primal,
    };

    let dump = AirInspectionDump {
        primals: &[primal],
        annotated_companions: &[companion],
        forward_saved_companions: &[],
        unannotated_companions: &[],
    };
    let rendered = dump_inspection(&dump, &interner);
    assert_eq!(
        rendered,
        concat!(
            "; primal graphs\n",
            "air fn loss (f0 def#10) -> ty#4\n",
            "  param a0 (x def#11) : ty#3\n",
            "  a1: ty#4 = tensor.summa(a0)\n",
            "  result a1\n",
            "\n",
            "; backward companions\n",
            "air fn loss_bwd (f1 def#12) -> ty#4\n",
            "  param a0 (x def#11) : ty#3\n",
            "  param a1 (dy def#13) : ty#4\n",
            "  a2: ty#4 = copy a1\n",
            "  result a2\n",
        )
    );
}

#[test]
fn air_inspection_dump_tensor_static_attributes() {
    let mut interner = Interner::new();
    let name = interner.intern("reduce");
    let make_function = |op| AirFunction {
        id: AirFunctionId(0),
        source: DefId(1),
        name,
        params: vec![],
        body: AirBlock::new(
            vec![AirBinding {
                value: AirValueId(1),
                expr: AirExpr::TensorOp {
                    op,
                    args: vec![AirValueId(0)],
                },
                ty: TypeId(42),
                span: Span::default(),
                role: AirOriginRole::Primal,
            }],
            Some(AirValueId(1)),
            Span::default(),
        ),
        return_ty: TypeId(42),
        span: Span::default(),
        device: false,
        role: AirOriginRole::Primal,
    };
    let render = |op| {
        let functions = [make_function(op)];
        let dump = AirInspectionDump {
            primals: &functions,
            annotated_companions: &[],
            forward_saved_companions: &[],
            unannotated_companions: &[],
        };
        let result = dump_inspection(&dump, &interner);
        assert_eq!(result, dump_inspection(&dump, &interner));
        result
    };
    let axis0 = render(AirTensorOp::LogSumExp { axis: 0 });
    let axis1 = render(AirTensorOp::LogSumExp { axis: 1 });
    assert!(axis0.contains("a1: ty#42 = tensor.logsumexp[axis=0](a0)\n"));
    assert!(axis1.contains("a1: ty#42 = tensor.logsumexp[axis=1](a0)\n"));
    assert_ne!(axis0, axis1);
    let cases = [
        (AirTensorOp::Concat { axis: 2 }, "concat[axis=2]"),
        (
            AirTensorOp::SliceAxis { axis: 3, index: 4 },
            "slice_axis[axis=3, index=4]",
        ),
        (
            AirTensorOp::LogSumExpVjp { axis: -1 },
            "logsumexp_vjp[axis=-1]",
        ),
        (AirTensorOp::SumAxis { axis: 1 }, "summa_axis[axis=1]"),
        (
            AirTensorOp::LayerNorm {
                axis: -1,
                epsilon_bits: 42,
                has_gamma: true,
                has_beta: false,
            },
            "layer_norm[axis=-1, epsilon_bits=42, has_gamma=true, has_beta=false]",
        ),
        (
            AirTensorOp::RmsNorm {
                axis: 0,
                epsilon_bits: None,
            },
            "rms_norm[axis=0, epsilon_bits=None]",
        ),
        (
            AirTensorOp::RmsNorm {
                axis: 0,
                epsilon_bits: Some(42),
            },
            "rms_norm[axis=0, epsilon_bits=Some(42)]",
        ),
        (AirTensorOp::Rope { pos: 3, dim: 8 }, "rope[pos=3, dim=8]"),
        (
            AirTensorOp::BatchedAttention {
                policy: radix_types::BuiltinAttentionPolicy::Causal,
                kv_heads: 1,
                q_per_kv: 2,
                seq: 3,
                head_dim: 4,
                hidden: 5,
            },
            "attention[policy=Causal, kv_heads=1, q_per_kv=2, seq=3, head_dim=4, hidden=5]",
        ),
        (
            AirTensorOp::IndexedGather { axis: 2 },
            "indexed_gather[axis=2]",
        ),
        (
            AirTensorOp::IndexedScatter {
                axis: 2,
                policy: crate::IndexedScatterPolicy::Sum,
            },
            "indexed_scatter[axis=2, policy=Sum]",
        ),
        (
            AirTensorOp::Scan { combine: DefId(7) },
            "cumulata[combine=def#7]",
        ),
    ];
    for (op, label) in cases {
        assert!(
            render(op).contains(&format!("a1: ty#42 = tensor.{label}(a0)\n")),
            "{label}"
        );
    }
    let program = AirProgram {
        functions: vec![make_function(AirTensorOp::LogSumExp { axis: 1 })],
    };
    assert_eq!(
        dump_program(&program),
        "air fn f0 def#1 -> ty#42\n  a1: ty#42 = tensor.logsumexp 1\n  result a1\n"
    );
    let permutation = crate::AirPermutation::new(&[1, 0]).unwrap();
    assert!(
        render(AirTensorOp::Permute(permutation))
            .contains("a1: ty#42 = tensor.permute[map=[1, 0]](a0)\n")
    );
}

#[test]
fn air_inspection_dump_match_patterns_follow_arms() {
    use crate::{AirLiteral, AirMatchArm, AirPattern};

    let mut interner = Interner::new();
    let name = interner.intern("match_test");
    let binding = interner.intern("bound");
    let alias = interner.intern("whole");
    let text = interner.intern("hello");
    let pair = |second| {
        vec![
            AirPattern::Literal(AirLiteral::Int(1)),
            AirPattern::Literal(AirLiteral::Int(second)),
        ]
    };
    let arm = |patterns, value, op| AirMatchArm {
        patterns,
        body: AirBlock::new(
            vec![AirBinding {
                value: AirValueId(value),
                expr: AirExpr::TensorOp {
                    op,
                    args: vec![AirValueId(0), AirValueId(0)],
                },
                ty: TypeId(3),
                span: Span::default(),
                role: AirOriginRole::Primal,
            }],
            Some(AirValueId(value)),
            Span::default(),
        ),
        span: Span::default(),
    };
    let mut function = AirFunction {
        id: AirFunctionId(0),
        source: DefId(1),
        name,
        params: vec![],
        body: AirBlock::new(
            vec![AirBinding {
                value: AirValueId(3),
                ty: TypeId(3),
                span: Span::default(),
                role: AirOriginRole::Primal,
                expr: AirExpr::Match {
                    scrutinees: vec![AirValueId(1), AirValueId(2)],
                    arms: vec![
                        arm(pair(2), 4, AirTensorOp::Mul),
                        arm(pair(9), 5, AirTensorOp::Add),
                        arm(
                            vec![AirPattern::Wildcard, AirPattern::Wildcard],
                            6,
                            AirTensorOp::Sub,
                        ),
                        arm(
                            vec![
                                AirPattern::Alias(
                                    DefId(7),
                                    alias,
                                    Box::new(AirPattern::Variant(
                                        DefId(8),
                                        vec![
                                            AirPattern::Binding(DefId(9), binding),
                                            AirPattern::Literal(AirLiteral::String(text)),
                                        ],
                                    )),
                                ),
                                AirPattern::Wildcard,
                            ],
                            7,
                            AirTensorOp::Add,
                        ),
                    ],
                },
            }],
            Some(AirValueId(3)),
            Span::default(),
        ),
        return_ty: TypeId(3),
        span: Span::default(),
        device: false,
        role: AirOriginRole::Primal,
    };
    let render = |function: &AirFunction| {
        dump_inspection(
            &AirInspectionDump {
                primals: std::slice::from_ref(function),
                annotated_companions: &[],
                forward_saved_companions: &[],
                unannotated_companions: &[],
            },
            &interner,
        )
    };
    let before = render(&function);
    assert!(before.contains("arm#0 [1, 2] {\n      a4: ty#3 = tensor."));
    assert!(before.contains("arm#1 [1, 9] {\n      a5: ty#3 = tensor."));
    assert!(before.contains("arm#2 [_, _] {"));
    assert!(before.contains("arm#3 [whole def#7 @ variant def#8(bound def#9, \"hello\"), _] {"));
    let program_before = dump_program(&AirProgram {
        functions: vec![function.clone()],
    });
    if let AirExpr::Match { arms, .. } = &mut function.body.bindings[0].expr {
        let (first, rest) = arms.split_at_mut(1);
        std::mem::swap(&mut first[0].patterns, &mut rest[0].patterns);
    } else {
        panic!("expected match");
    }
    let after = render(&function);
    assert!(after.contains("arm#0 [1, 9] {\n      a4: ty#3 = tensor."));
    assert!(after.contains("arm#1 [1, 2] {\n      a5: ty#3 = tensor."));
    assert_eq!(
        before
            .replace("arm#0 [1, 2]", "arm#0 [1, 9]")
            .replace("arm#1 [1, 9]", "arm#1 [1, 2]"),
        after
    );
    assert_eq!(
        program_before,
        dump_program(&AirProgram {
            functions: vec![function]
        })
    );
}
