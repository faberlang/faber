use super::{ExprCodecError, decode_expr, encode_expr};
use crate::nodes::{
    AirBinOp, AirExpr, AirFieldKey, AirLiteral, AirPermutation, AirStructField, AirSymConst,
    AirTensorOp, AirUnOp, AirValueId, IndexedScatterPolicy,
};
use crate::sexp::{
    AirType, DOCUMENT_SECTIONS, TypeElement, assemble_document, decode_types, encode_types,
    parse_document_sections,
};
use radix_hir::DefId;
use radix_lexer::Interner;
use radix_sexp::sexp::Sexp;
use radix_types::{
    BuiltinAttentionPolicy, IndexId, NumericWidth, TypeId,
    scaled_contraction::{
        AxisSize, CountTerm, GroupWidth, ScaledContraction, ScaledEvidence, ScaledOperand,
        ScaledOrientation,
    },
};

fn round_trip(expr: &AirExpr, interner: &mut Interner) -> AirExpr {
    let encoded = encode_expr(expr, interner).expect("encode");
    decode_expr(&encoded, interner).expect("decode")
}

#[test]
fn sexp_expr_round_trip_scalar_leaves() {
    let mut interner = Interner::new();
    let name = interner.intern("payload");
    let pattern = interner.intern("a+");
    let flags = interner.intern("i");
    let exact = interner.intern("0.1");
    let cases = [
        AirExpr::Copy(AirValueId(3)),
        AirExpr::Unit,
        AirExpr::Literal(AirLiteral::Int(0)),
        AirExpr::Literal(AirLiteral::Int(-7)),
        AirExpr::Literal(AirLiteral::Int(i64::MAX)),
        AirExpr::Literal(AirLiteral::Float(0.0)),
        AirExpr::Literal(AirLiteral::Float(-0.0)),
        AirExpr::Literal(AirLiteral::Float(f64::from_bits(0x3FF0_0000_0000_0000))),
        AirExpr::Literal(AirLiteral::ExactDec(exact)),
        AirExpr::Literal(AirLiteral::SymConst(AirSymConst::Pi)),
        AirExpr::Literal(AirLiteral::SymConst(AirSymConst::Tau)),
        AirExpr::Literal(AirLiteral::SymConst(AirSymConst::E)),
        AirExpr::Literal(AirLiteral::SymConst(AirSymConst::PosInf)),
        AirExpr::Literal(AirLiteral::SymConst(AirSymConst::NegInf)),
        AirExpr::Literal(AirLiteral::SymConst(AirSymConst::Nan)),
        AirExpr::Literal(AirLiteral::String(name)),
        AirExpr::Literal(AirLiteral::Ascii(name)),
        AirExpr::Literal(AirLiteral::Bytes(name)),
        AirExpr::Literal(AirLiteral::Regex {
            pattern,
            flags: None,
        }),
        AirExpr::Literal(AirLiteral::Regex {
            pattern,
            flags: Some(flags),
        }),
        AirExpr::Literal(AirLiteral::Bool(true)),
        AirExpr::Literal(AirLiteral::Bool(false)),
        AirExpr::Literal(AirLiteral::Nil),
        AirExpr::Unary {
            op: AirUnOp::Neg,
            operand: AirValueId(1),
        },
        AirExpr::Unary {
            op: AirUnOp::Not,
            operand: AirValueId(2),
        },
        AirExpr::Unary {
            op: AirUnOp::Tanh,
            operand: AirValueId(0),
        },
        AirExpr::Unary {
            op: AirUnOp::BitNot,
            operand: AirValueId(0),
        },
        AirExpr::Binary {
            op: AirBinOp::Mul,
            lhs: AirValueId(0),
            rhs: AirValueId(1),
        },
        AirExpr::Binary {
            op: AirBinOp::NotBetween,
            lhs: AirValueId(4),
            rhs: AirValueId(5),
        },
        AirExpr::Field {
            object: AirValueId(0),
            field: AirFieldKey::Name(name),
        },
        AirExpr::Field {
            object: AirValueId(1),
            field: AirFieldKey::Position(2),
        },
        AirExpr::Index {
            object: AirValueId(0),
            index: AirValueId(1),
        },
        AirExpr::Range {
            start: AirValueId(0),
            end: AirValueId(1),
            step: None,
        },
        AirExpr::Range {
            start: AirValueId(0),
            end: AirValueId(1),
            step: Some(AirValueId(2)),
        },
        AirExpr::Materialize {
            width: NumericWidth::F32,
            value: AirValueId(0),
        },
        AirExpr::Materialize {
            width: NumericWidth::F64,
            value: AirValueId(3),
        },
        AirExpr::Materialize {
            width: NumericWidth::D64,
            value: AirValueId(1),
        },
    ];
    for expr in &cases {
        assert_eq!(&round_trip(expr, &mut interner), expr);
    }
}

#[test]
fn sexp_expr_scalar_canonical_forms() {
    let mut interner = Interner::new();
    let exact = interner.intern("1e-5");
    let float = AirExpr::Literal(AirLiteral::Float(1.0));
    let float_text = encode_expr(&float, &interner).unwrap().to_string_compact();
    assert_eq!(float_text, "(literal (float (bits |#x3FF0000000000000|)))");

    let sym = AirExpr::Literal(AirLiteral::SymConst(AirSymConst::Pi));
    assert_eq!(
        encode_expr(&sym, &interner).unwrap().to_string_compact(),
        "(literal (sym_const pi))"
    );

    let exact_expr = AirExpr::Literal(AirLiteral::ExactDec(exact));
    assert_eq!(
        encode_expr(&exact_expr, &interner)
            .unwrap()
            .to_string_compact(),
        "(literal (exact_dec \"1e-5\"))"
    );

    let materialize = AirExpr::Materialize {
        width: NumericWidth::F32,
        value: AirValueId(7),
    };
    assert_eq!(
        encode_expr(&materialize, &interner)
            .unwrap()
            .to_string_compact(),
        "(materialize f32 v7)"
    );

    let field = AirExpr::Field {
        object: AirValueId(0),
        field: AirFieldKey::Position(1),
    };
    assert_eq!(
        encode_expr(&field, &interner).unwrap().to_string_compact(),
        "(field-proj v0 (field-index 1))"
    );
}

#[test]
fn sexp_expr_rejects_scalar_malformed_payloads() {
    let mut interner = Interner::new();

    let unknown_head = decode_expr(
        &Sexp::List(vec![Sexp::Symbol("negate".into()), encode_v(0)]),
        &mut interner,
    );
    assert!(matches!(
        unknown_head,
        Err(ExprCodecError::UnsupportedExpr { .. })
    ));

    let extra_unit = decode_expr(
        &Sexp::List(vec![Sexp::Symbol("unit".into()), encode_v(0)]),
        &mut interner,
    );
    assert!(matches!(extra_unit, Err(ExprCodecError::Malformed { .. })));

    let bad_unary = decode_expr(
        &Sexp::List(vec![
            Sexp::Symbol("unary".into()),
            Sexp::Symbol("neg".into()),
            encode_v(0),
            encode_v(1),
        ]),
        &mut interner,
    );
    assert!(matches!(bad_unary, Err(ExprCodecError::Malformed { .. })));

    let unknown_bin = decode_expr(
        &Sexp::List(vec![
            Sexp::Symbol("binary".into()),
            Sexp::Symbol("power".into()),
            encode_v(0),
            encode_v(1),
        ]),
        &mut interner,
    );
    assert!(matches!(unknown_bin, Err(ExprCodecError::Malformed { .. })));

    let bare_float = decode_expr(
        &Sexp::List(vec![
            Sexp::Symbol("literal".into()),
            Sexp::List(vec![Sexp::Symbol("float".into()), Sexp::Float(0.1)]),
        ]),
        &mut interner,
    );
    assert!(matches!(bare_float, Err(ExprCodecError::Malformed { .. })));

    let unknown_sym = decode_expr(
        &Sexp::List(vec![
            Sexp::Symbol("literal".into()),
            Sexp::List(vec![
                Sexp::Symbol("sym_const".into()),
                Sexp::Symbol("phi".into()),
            ]),
        ]),
        &mut interner,
    );
    assert!(matches!(unknown_sym, Err(ExprCodecError::Malformed { .. })));

    let bad_exact = decode_expr(
        &Sexp::List(vec![
            Sexp::Symbol("literal".into()),
            Sexp::List(vec![
                Sexp::Symbol("exact_dec".into()),
                Sexp::Str("0x1".into()),
            ]),
        ]),
        &mut interner,
    );
    assert!(matches!(bad_exact, Err(ExprCodecError::Malformed { .. })));

    let underscored = decode_expr(
        &Sexp::List(vec![
            Sexp::Symbol("literal".into()),
            Sexp::List(vec![
                Sexp::Symbol("exact_dec".into()),
                Sexp::Str("0_1".into()),
            ]),
        ]),
        &mut interner,
    );
    assert!(matches!(underscored, Err(ExprCodecError::Malformed { .. })));

    let nested_materialize = decode_expr(
        &Sexp::List(vec![
            Sexp::Symbol("materialize".into()),
            Sexp::Symbol("f32".into()),
            Sexp::List(vec![
                Sexp::Symbol("binary".into()),
                Sexp::Symbol("mul".into()),
                encode_v(0),
                encode_v(1),
            ]),
        ]),
        &mut interner,
    );
    assert!(matches!(
        nested_materialize,
        Err(ExprCodecError::Malformed { .. })
    ));

    let int_width = encode_expr(
        &AirExpr::Materialize {
            width: NumericWidth::I64,
            value: AirValueId(0),
        },
        &interner,
    );
    assert!(matches!(int_width, Err(ExprCodecError::Malformed { .. })));

    let int_width_decode = decode_expr(
        &Sexp::List(vec![
            Sexp::Symbol("materialize".into()),
            Sexp::Symbol("i64".into()),
            encode_v(0),
        ]),
        &mut interner,
    );
    assert!(matches!(
        int_width_decode,
        Err(ExprCodecError::Malformed { .. })
    ));

    let control = decode_expr(
        &Sexp::List(vec![Sexp::Symbol("block".into())]),
        &mut interner,
    );
    assert!(matches!(
        control,
        Err(ExprCodecError::UnsupportedExpr { .. })
    ));
}

#[test]
fn sexp_expr_round_trip_aggregates_and_call() {
    let mut interner = Interner::new();
    let x = interner.intern("x");
    let y = interner.intern("y");
    let cases = [
        AirExpr::Array(vec![AirValueId(0), AirValueId(1)]),
        AirExpr::Array(vec![]),
        AirExpr::Tuple(vec![AirValueId(2), AirValueId(3), AirValueId(4)]),
        AirExpr::Record {
            fields: vec![
                AirStructField {
                    name: x,
                    value: AirValueId(0),
                },
                AirStructField {
                    name: y,
                    value: AirValueId(1),
                },
            ],
        },
        AirExpr::Struct {
            def_id: DefId(42),
            fields: vec![AirStructField {
                name: x,
                value: AirValueId(7),
            }],
        },
        AirExpr::Call {
            callee: DefId(9),
            args: vec![AirValueId(0), AirValueId(1)],
        },
        AirExpr::Call {
            callee: DefId(0),
            args: vec![],
        },
    ];
    for expr in &cases {
        assert_eq!(&round_trip(expr, &mut interner), expr);
    }
}

#[test]
fn sexp_expr_record_and_struct_wire_fixtures() {
    let record_wire = r#"(record (("y" v3) ("x" v0)))"#;
    let parsed_record = radix_sexp::sexp::parse(record_wire).expect("parse record fixture");
    let mut record_interner = Interner::new();
    let decoded_record = decode_expr(&parsed_record, &mut record_interner).expect("decode record");
    let AirExpr::Record { ref fields } = decoded_record else {
        panic!("expected Record, got {decoded_record:?}");
    };
    let resolved_record: Vec<(&str, AirValueId)> = fields
        .iter()
        .map(|f| (record_interner.resolve(f.name), f.value))
        .collect();
    assert_eq!(
        resolved_record,
        vec![("y", AirValueId(3)), ("x", AirValueId(0))]
    );
    let encoded_record = encode_expr(&decoded_record, &record_interner).expect("encode record");
    assert_eq!(encoded_record, parsed_record);
    assert_eq!(encoded_record.to_string_compact(), record_wire);

    let struct_wire = r#"(struct (def 7) (("second" v4) ("first" v1)))"#;
    let parsed_struct = radix_sexp::sexp::parse(struct_wire).expect("parse struct fixture");
    let mut struct_interner = Interner::new();
    let decoded_struct = decode_expr(&parsed_struct, &mut struct_interner).expect("decode struct");
    let AirExpr::Struct { def_id, ref fields } = decoded_struct else {
        panic!("expected Struct, got {decoded_struct:?}");
    };
    assert_eq!(def_id, DefId(7));
    let resolved_struct: Vec<(&str, AirValueId)> = fields
        .iter()
        .map(|f| (struct_interner.resolve(f.name), f.value))
        .collect();
    assert_eq!(
        resolved_struct,
        vec![("second", AirValueId(4)), ("first", AirValueId(1))]
    );
    let encoded_struct = encode_expr(&decoded_struct, &struct_interner).expect("encode struct");
    assert_eq!(encoded_struct, parsed_struct);
    assert_eq!(encoded_struct.to_string_compact(), struct_wire);
}

#[test]
fn sexp_expr_rejects_noncanonical_aggregate_field_shapes() {
    let mut interner = Interner::new();
    let rejected = [
        r#"(record ((name "x" v0)))"#,
        r#"(struct (def 7) ((name "x" v0)))"#,
        r#"(record (("y" v3) (name "x" v0)))"#,
        r#"(struct (def 7) (("y" v3) (name "x" v0)))"#,
        r#"(record ((x v0)))"#,
        r#"(struct (def 7) ((x v0)))"#,
    ];
    for wire in rejected {
        let parsed = radix_sexp::sexp::parse(wire).expect("parse rejected wire fixture");
        assert!(
            matches!(
                decode_expr(&parsed, &mut interner),
                Err(ExprCodecError::Malformed { .. })
            ),
            "expected Malformed for {wire}"
        );
    }
}

#[test]
fn sexp_expr_round_trip_tensor_ops() {
    let mut interner = Interner::new();
    let perm = AirPermutation::new(&[1, 0, 2]).expect("bijection");
    // One row per `AirTensorOp` variant (`rms-norm` twice: both epsilon
    // payload shapes), recording the wire spelling the schema fixes. The loop
    // checks that spelling against `tensor_op_wire_spelling` and the encoder,
    // so a wire form renamed on one side only fails here, and the round trip
    // proves encode and decode reconstruct every payload exactly.
    let cases: [(&str, AirTensorOp, &[AirValueId]); 54] = [
        ("cast", AirTensorOp::Cast, &[AirValueId(0)]),
        ("add", AirTensorOp::Add, &[AirValueId(0), AirValueId(1)]),
        ("sub", AirTensorOp::Sub, &[AirValueId(0), AirValueId(1)]),
        ("mul", AirTensorOp::Mul, &[AirValueId(0), AirValueId(1)]),
        ("div", AirTensorOp::Div, &[AirValueId(0), AirValueId(1)]),
        ("neg", AirTensorOp::Neg, &[AirValueId(0)]),
        ("abs", AirTensorOp::Abs, &[AirValueId(0)]),
        ("round", AirTensorOp::Round, &[AirValueId(0)]),
        ("sum", AirTensorOp::Sum, &[AirValueId(0)]),
        ("mean", AirTensorOp::Mean, &[AirValueId(0)]),
        ("max", AirTensorOp::Max, &[AirValueId(0)]),
        ("min", AirTensorOp::Min, &[AirValueId(0)]),
        (
            "matmul",
            AirTensorOp::MatMul,
            &[AirValueId(0), AirValueId(1)],
        ),
        ("transpose", AirTensorOp::Transpose, &[AirValueId(0)]),
        ("permute", AirTensorOp::Permute(perm), &[AirValueId(0)]),
        (
            "concat",
            AirTensorOp::Concat { axis: 1 },
            &[AirValueId(0), AirValueId(1), AirValueId(2)],
        ),
        (
            "slice-axis",
            AirTensorOp::SliceAxis { axis: 0, index: 2 },
            &[AirValueId(3), AirValueId(0), AirValueId(1)],
        ),
        ("fill", AirTensorOp::Fill, &[AirValueId(0), AirValueId(1)]),
        ("reshape", AirTensorOp::Reshape, &[AirValueId(0)]),
        (
            "expand",
            AirTensorOp::Expand,
            &[AirValueId(0), AirValueId(1)],
        ),
        ("exp", AirTensorOp::Exp, &[AirValueId(0)]),
        ("log", AirTensorOp::Log, &[AirValueId(0)]),
        ("relu", AirTensorOp::Relu, &[AirValueId(0)]),
        ("sqrt", AirTensorOp::Sqrt, &[AirValueId(0)]),
        ("gelu", AirTensorOp::Gelu, &[AirValueId(0)]),
        ("tanh", AirTensorOp::Tanh, &[AirValueId(0)]),
        ("softmax", AirTensorOp::Softmax, &[AirValueId(0)]),
        (
            "log-sum-exp",
            AirTensorOp::LogSumExp { axis: -1 },
            &[AirValueId(0)],
        ),
        (
            "log-sum-exp-vjp",
            AirTensorOp::LogSumExpVjp { axis: -1 },
            &[AirValueId(0), AirValueId(1)],
        ),
        (
            "layer-norm",
            AirTensorOp::LayerNorm {
                axis: -1,
                epsilon_bits: 1.0f64.to_bits(),
                has_gamma: true,
                has_beta: false,
            },
            &[AirValueId(0), AirValueId(1)],
        ),
        (
            "sum-axis",
            AirTensorOp::SumAxis { axis: 2 },
            &[AirValueId(0)],
        ),
        (
            "cross-entropy",
            AirTensorOp::CrossEntropy,
            &[AirValueId(0), AirValueId(1)],
        ),
        (
            "cross-entropy-integer",
            AirTensorOp::CrossEntropyInteger,
            &[AirValueId(0), AirValueId(1)],
        ),
        (
            "cross-entropy-integer-vjp",
            AirTensorOp::CrossEntropyIntegerVjp,
            &[AirValueId(0), AirValueId(1), AirValueId(2), AirValueId(3)],
        ),
        (
            "rms-norm",
            AirTensorOp::RmsNorm {
                axis: 0,
                epsilon_bits: Some(0),
            },
            &[AirValueId(0), AirValueId(1)],
        ),
        (
            "rms-norm",
            AirTensorOp::RmsNorm {
                axis: 1,
                epsilon_bits: None,
            },
            &[AirValueId(0), AirValueId(1), AirValueId(2)],
        ),
        (
            "rope",
            AirTensorOp::Rope { pos: 3, dim: 64 },
            &[AirValueId(0), AirValueId(1)],
        ),
        (
            "batched-attention",
            AirTensorOp::BatchedAttention {
                policy: BuiltinAttentionPolicy::Causal,
                kv_heads: 8,
                q_per_kv: 4,
                seq: 16,
                head_dim: 64,
                hidden: 256,
            },
            &[AirValueId(0), AirValueId(1), AirValueId(2), AirValueId(3)],
        ),
        ("lt", AirTensorOp::Lt, &[AirValueId(0), AirValueId(1)]),
        ("gt", AirTensorOp::Gt, &[AirValueId(0), AirValueId(1)]),
        ("lt-eq", AirTensorOp::LtEq, &[AirValueId(0), AirValueId(1)]),
        ("gt-eq", AirTensorOp::GtEq, &[AirValueId(0), AirValueId(1)]),
        ("eq", AirTensorOp::Eq, &[AirValueId(0), AirValueId(1)]),
        (
            "not-eq",
            AirTensorOp::NotEq,
            &[AirValueId(0), AirValueId(1)],
        ),
        ("and", AirTensorOp::And, &[AirValueId(0), AirValueId(1)]),
        ("or", AirTensorOp::Or, &[AirValueId(0), AirValueId(1)]),
        ("not", AirTensorOp::Not, &[AirValueId(0)]),
        (
            "select",
            AirTensorOp::Select,
            &[AirValueId(0), AirValueId(1), AirValueId(2)],
        ),
        (
            "gather",
            AirTensorOp::Gather,
            &[AirValueId(0), AirValueId(1)],
        ),
        (
            "scatter-add",
            AirTensorOp::ScatterAdd,
            &[AirValueId(0), AirValueId(1)],
        ),
        (
            "indexed-gather",
            AirTensorOp::IndexedGather { axis: 2 },
            &[AirValueId(0), AirValueId(1)],
        ),
        (
            "indexed-scatter",
            AirTensorOp::IndexedScatter {
                axis: 1,
                policy: IndexedScatterPolicy::Sum,
            },
            &[AirValueId(0), AirValueId(1), AirValueId(2)],
        ),
        (
            "scan",
            AirTensorOp::Scan { combine: DefId(11) },
            &[AirValueId(0), AirValueId(1)],
        ),
        ("detach", AirTensorOp::Detach, &[AirValueId(0)]),
    ];
    for (spelling, op, args) in &cases {
        let expr = AirExpr::TensorOp {
            op: *op,
            args: args.to_vec(),
        };
        assert_eq!(tensor_op_wire_spelling(*op), *spelling);
        let encoded = encode_expr(&expr, &interner).expect("encode");
        let Sexp::List(parts) = &encoded else {
            panic!("tensor encoding must be a list");
        };
        let Sexp::Symbol(encoded_op) = &parts[1] else {
            panic!("tensor encoding must name its op");
        };
        assert_eq!(encoded_op, *spelling);
        assert_eq!(&round_trip(&expr, &mut interner), &expr);
    }
}

/// The wire spelling each [`AirTensorOp`] variant must keep. The match has no
/// wildcard arm, so adding a variant without an arm here — and a matching row
/// in `sexp_expr_round_trip_tensor_ops` — fails to compile instead of leaving
/// the new op out of the round-trip table.
fn tensor_op_wire_spelling(op: AirTensorOp) -> &'static str {
    match op {
        AirTensorOp::Cast => "cast",
        AirTensorOp::Add => "add",
        AirTensorOp::Sub => "sub",
        AirTensorOp::Mul => "mul",
        AirTensorOp::Div => "div",
        AirTensorOp::Neg => "neg",
        AirTensorOp::Abs => "abs",
        AirTensorOp::Round => "round",
        AirTensorOp::Sum => "sum",
        AirTensorOp::Mean => "mean",
        AirTensorOp::Max => "max",
        AirTensorOp::Min => "min",
        AirTensorOp::MatMul => "matmul",
        AirTensorOp::Transpose => "transpose",
        AirTensorOp::Permute(_) => "permute",
        AirTensorOp::Concat { .. } => "concat",
        AirTensorOp::SliceAxis { .. } => "slice-axis",
        AirTensorOp::Fill => "fill",
        AirTensorOp::Expand => "expand",
        AirTensorOp::Reshape => "reshape",
        AirTensorOp::Exp => "exp",
        AirTensorOp::Log => "log",
        AirTensorOp::Relu => "relu",
        AirTensorOp::Sqrt => "sqrt",
        AirTensorOp::Gelu => "gelu",
        AirTensorOp::Tanh => "tanh",
        AirTensorOp::Softmax => "softmax",
        AirTensorOp::LogSumExp { .. } => "log-sum-exp",
        AirTensorOp::LogSumExpVjp { .. } => "log-sum-exp-vjp",
        AirTensorOp::LayerNorm { .. } => "layer-norm",
        AirTensorOp::SumAxis { .. } => "sum-axis",
        AirTensorOp::CrossEntropy => "cross-entropy",
        AirTensorOp::CrossEntropyInteger => "cross-entropy-integer",
        AirTensorOp::CrossEntropyIntegerVjp => "cross-entropy-integer-vjp",
        AirTensorOp::RmsNorm { .. } => "rms-norm",
        AirTensorOp::Rope { .. } => "rope",
        AirTensorOp::BatchedAttention { .. } => "batched-attention",
        AirTensorOp::Lt => "lt",
        AirTensorOp::Gt => "gt",
        AirTensorOp::LtEq => "lt-eq",
        AirTensorOp::GtEq => "gt-eq",
        AirTensorOp::Eq => "eq",
        AirTensorOp::NotEq => "not-eq",
        AirTensorOp::And => "and",
        AirTensorOp::Or => "or",
        AirTensorOp::Not => "not",
        AirTensorOp::Select => "select",
        AirTensorOp::Gather => "gather",
        AirTensorOp::ScatterAdd => "scatter-add",
        AirTensorOp::IndexedGather { .. } => "indexed-gather",
        AirTensorOp::IndexedScatter { .. } => "indexed-scatter",
        AirTensorOp::Scan { .. } => "scan",
        AirTensorOp::Detach => "detach",
    }
}

#[test]
fn sexp_expr_round_trip_shape_size_and_scaled_contraction() {
    let mut interner = Interner::new();
    let n = interner.intern("N");
    let k = interner.intern("K");
    let g = interner.intern("G");

    let shape_only = AirExpr::ShapeSize {
        shape: IndexId(3),
        axis: None,
    };
    let shape_axis = AirExpr::ShapeSize {
        shape: IndexId(3),
        axis: Some(-1),
    };
    assert_eq!(&round_trip(&shape_only, &mut interner), &shape_only);
    assert_eq!(&round_trip(&shape_axis, &mut interner), &shape_axis);

    let literal_contract = ScaledContraction {
        operand: ScaledOperand {
            weights: TypeId(1),
            scales: TypeId(2),
            biases: Some(TypeId(3)),
        },
        peer: TypeId(0),
        element: TypeId(4),
        orientation: ScaledOrientation::TransposedLeft,
        evidence: ScaledEvidence {
            rows: AxisSize::Literal(32),
            contracted: AxisSize::Literal(128),
            groups: 4,
            group_width: GroupWidth::Literal(32),
        },
    };
    let literal_expr = AirExpr::ScaledContraction {
        contract: Box::new(literal_contract.clone()),
        args: vec![AirValueId(0), AirValueId(1), AirValueId(2), AirValueId(3)],
    };
    assert_eq!(&round_trip(&literal_expr, &mut interner), &literal_expr);

    let symbolic = ScaledContraction {
        operand: ScaledOperand {
            weights: TypeId(1),
            scales: TypeId(2),
            biases: None,
        },
        peer: TypeId(0),
        element: TypeId(4),
        orientation: ScaledOrientation::Left,
        evidence: ScaledEvidence {
            rows: AxisSize::Parameter(n),
            contracted: AxisSize::Parameter(k),
            groups: 8,
            group_width: GroupWidth::Quotient(CountTerm {
                coefficient: 1,
                factors: vec![g],
            }),
        },
    };
    let symbolic_expr = AirExpr::ScaledContraction {
        contract: Box::new(symbolic),
        args: vec![AirValueId(0), AirValueId(1), AirValueId(2)],
    };
    assert_eq!(&round_trip(&symbolic_expr, &mut interner), &symbolic_expr);
}

#[test]
fn sexp_expr_composes_with_envelope_and_types() {
    let mut interner = Interner::new();
    let types = vec![
        AirType::Width(NumericWidth::F32),
        AirType::Tensor {
            element: TypeElement::Width(NumericWidth::F32),
            dims: vec![4, 8],
        },
        AirType::Tensor {
            element: TypeElement::Width(NumericWidth::F32),
            dims: vec![4, 2],
        },
        AirType::Width(NumericWidth::F32),
    ];
    let types_body = encode_types(&types).expect("encode types");

    let n = interner.intern("N");
    let expr = AirExpr::ScaledContraction {
        contract: Box::new(ScaledContraction {
            operand: ScaledOperand {
                weights: TypeId(1),
                scales: TypeId(2),
                biases: None,
            },
            peer: TypeId(0),
            element: TypeId(3),
            orientation: ScaledOrientation::UntransposedRight,
            evidence: ScaledEvidence {
                rows: AxisSize::Parameter(n),
                contracted: AxisSize::Literal(64),
                groups: 2,
                group_width: GroupWidth::Literal(32),
            },
        }),
        args: vec![AirValueId(0), AirValueId(1), AirValueId(2)],
    };
    let expr_sexp = encode_expr(&expr, &interner).expect("encode expr");

    // Park the expression payload inside companions until the functions codec lands.
    let empty: &[Sexp] = &[];
    let companions = [expr_sexp.clone()];
    let document = assemble_document([types_body.as_slice(), empty, empty, companions.as_slice()]);
    let text = document.to_string_pretty();

    let sections = parse_document_sections(&text).expect("document sections");
    assert_eq!(sections.len(), DOCUMENT_SECTIONS.len());
    let decoded_types = decode_types(&sections[0]).expect("decode types");
    assert_eq!(decoded_types, types);

    let decoded_expr = decode_expr(&sections[3][0], &mut interner).expect("decode expr");
    assert_eq!(decoded_expr, expr);

    // Type handles on the contraction stay inside the types-table range.
    let AirExpr::ScaledContraction { contract, .. } = decoded_expr else {
        panic!("expected scaled contraction");
    };
    for id in [
        contract.peer,
        contract.element,
        contract.operand.weights,
        contract.operand.scales,
    ] {
        assert!((id.0 as usize) < decoded_types.len());
    }
}

#[test]
fn sexp_expr_rejects_malformed_payloads() {
    let mut interner = Interner::new();

    let unknown = decode_expr(
        &Sexp::List(vec![Sexp::Symbol("matmul".into()), encode_v(0)]),
        &mut interner,
    );
    assert!(matches!(
        unknown,
        Err(ExprCodecError::UnsupportedExpr { .. })
    ));

    let bad_tensor = decode_expr(
        &Sexp::List(vec![
            Sexp::Symbol("tensor".into()),
            Sexp::Symbol("no-such-op".into()),
            encode_v(0),
        ]),
        &mut interner,
    );
    assert!(matches!(
        bad_tensor,
        Err(ExprCodecError::UnsupportedExpr { .. })
    ));

    let collapsed = decode_expr(
        &Sexp::List(vec![
            Sexp::Symbol("tensor".into()),
            Sexp::Symbol("cross_entropy".into()),
            encode_v(0),
            encode_v(1),
        ]),
        &mut interner,
    );
    assert!(matches!(collapsed, Err(ExprCodecError::Malformed { .. })));

    let bad_perm = decode_expr(
        &Sexp::List(vec![
            Sexp::Symbol("tensor".into()),
            Sexp::Symbol("permute".into()),
            encode_v(0),
            Sexp::List(vec![
                Sexp::Symbol("axes".into()),
                Sexp::Uint(0),
                Sexp::Uint(0),
            ]),
        ]),
        &mut interner,
    );
    assert!(matches!(bad_perm, Err(ExprCodecError::Malformed { .. })));

    let bad_policy = decode_expr(
        &Sexp::List(vec![
            Sexp::Symbol("tensor".into()),
            Sexp::Symbol("indexed-scatter".into()),
            encode_v(0),
            encode_v(1),
            encode_v(2),
            Sexp::List(vec![Sexp::Symbol("axis".into()), Sexp::Uint(0)]),
            Sexp::List(vec![
                Sexp::Symbol("policy".into()),
                Sexp::Symbol("average".into()),
            ]),
        ]),
        &mut interner,
    );
    assert!(matches!(bad_policy, Err(ExprCodecError::Malformed { .. })));

    let control = decode_expr(
        &Sexp::List(vec![Sexp::Symbol("block".into())]),
        &mut interner,
    );
    assert!(matches!(
        control,
        Err(ExprCodecError::UnsupportedExpr { .. })
    ));

    let bad_contract = decode_expr(
        &Sexp::List(vec![
            Sexp::Symbol("scaled-contraction".into()),
            Sexp::List(vec![
                Sexp::Symbol("orientation".into()),
                Sexp::Symbol("diagonal".into()),
            ]),
            Sexp::List(vec![Sexp::Symbol("peer".into()), Sexp::Symbol("t0".into())]),
            Sexp::List(vec![
                Sexp::Symbol("element".into()),
                Sexp::Symbol("t1".into()),
            ]),
            Sexp::List(vec![
                Sexp::Symbol("operand".into()),
                Sexp::List(vec![
                    Sexp::Symbol("weights".into()),
                    Sexp::Symbol("t2".into()),
                ]),
                Sexp::List(vec![
                    Sexp::Symbol("scales".into()),
                    Sexp::Symbol("t3".into()),
                ]),
            ]),
            Sexp::List(vec![
                Sexp::Symbol("evidence".into()),
                Sexp::List(vec![
                    Sexp::Symbol("rows".into()),
                    Sexp::List(vec![Sexp::Symbol("literal".into()), Sexp::Uint(1)]),
                ]),
                Sexp::List(vec![
                    Sexp::Symbol("contracted".into()),
                    Sexp::List(vec![Sexp::Symbol("literal".into()), Sexp::Uint(1)]),
                ]),
                Sexp::List(vec![Sexp::Symbol("groups".into()), Sexp::Uint(1)]),
                Sexp::List(vec![
                    Sexp::Symbol("group-width".into()),
                    Sexp::List(vec![Sexp::Symbol("literal".into()), Sexp::Uint(1)]),
                ]),
            ]),
            encode_v(0),
            encode_v(1),
            encode_v(2),
        ]),
        &mut interner,
    );
    assert!(matches!(
        bad_contract,
        Err(ExprCodecError::Malformed { .. })
    ));

    let bad_handle = decode_expr(
        &Sexp::List(vec![
            Sexp::Symbol("array".into()),
            Sexp::Symbol("v01".into()),
        ]),
        &mut interner,
    );
    assert!(matches!(bad_handle, Err(ExprCodecError::Malformed { .. })));
}

#[test]
fn sexp_expr_enforces_fixed_tensor_operand_counts() {
    let mut interner = Interner::new();
    let args = |n: u32| (0..n).map(AirValueId).collect::<Vec<_>>();

    // Hand-written valid forms for unary max/min, binary add, ternary select,
    // binary scan, and attribute-determined fixed ops round-trip cleanly.
    let valid_wire = [
        "(tensor max v0)",
        "(tensor min v0)",
        "(tensor add v0 v1)",
        "(tensor select v0 v1 v2)",
        "(tensor scan v0 v1 (combine (def 11)))",
        "(tensor fill v0 v1)",
        "(tensor layer-norm v0 (axis -1) (epsilon-bits 0) (gamma false) (beta false))",
        "(tensor layer-norm v0 v1 (axis -1) (epsilon-bits 0) (gamma true) (beta false))",
        "(tensor layer-norm v0 v1 v2 (axis -1) (epsilon-bits 0) (gamma true) (beta true))",
        "(tensor rms-norm v0 v1 (axis +0) (epsilon-bits 0))",
        "(tensor rms-norm v0 v1 v2 (axis +0) (epsilon-operand))",
    ];
    for wire in valid_wire {
        let parsed = radix_sexp::sexp::parse(wire).expect("parse valid wire");
        let decoded = decode_expr(&parsed, &mut interner).expect(wire);
        let reencoded = encode_expr(&decoded, &interner).expect(wire);
        assert_eq!(reencoded, parsed, "round-trip mismatch for {wire}");
    }

    // Hand-written short and long wire forms are rejected by decode_expr.
    let rejected_wire = [
        "(tensor expand v0)",
        "(tensor expand v0 v1 v2)",
        "(tensor max)",
        "(tensor max v0 v1)",
        "(tensor min)",
        "(tensor min v0 v1)",
        "(tensor add)",
        "(tensor add v0)",
        "(tensor add v0 v1 v2)",
        "(tensor select v0 v1)",
        "(tensor select v0 v1 v2 v3)",
        "(tensor scan v0 (combine (def 11)))",
        "(tensor scan v0 v1 v2 (combine (def 11)))",
        "(tensor fill v0)",
        "(tensor fill v0 v1 v2)",
        "(tensor layer-norm v0 (axis -1) (epsilon-bits 0) (gamma true) (beta false))",
        "(tensor layer-norm v0 v1 v2 (axis -1) (epsilon-bits 0) (gamma true) (beta false))",
        "(tensor rms-norm v0 (axis +0) (epsilon-bits 0))",
        "(tensor rms-norm v0 v1 v2 (axis +0) (epsilon-bits 0))",
        "(tensor rms-norm v0 v1 (axis +0) (epsilon-operand))",
        "(tensor rms-norm v0 v1 v2 v3 (axis +0) (epsilon-operand))",
        "(tensor batched-attention v0 v1 v2 (policy causal) (kv-heads +8) (q-per-kv +4) (seq +16) (head-dim +64) (hidden +256))",
        "(tensor batched-attention v0 v1 v2 v3 v4 (policy causal) (kv-heads +8) (q-per-kv +4) (seq +16) (head-dim +64) (hidden +256))",
    ];
    for wire in rejected_wire {
        let parsed = radix_sexp::sexp::parse(wire).expect("parse rejected wire");
        let err = decode_expr(&parsed, &mut interner)
            .expect_err(&format!("expected Malformed on decode for {wire}"));
        assert!(
            matches!(&err, ExprCodecError::Malformed { detail } if detail.contains("value args")),
            "expected arity Malformed on decode for {wire}, got {err:?}"
        );
    }

    // Matching in-memory encode_expr rejections for both short and long mismatches.
    let rejected_encode: [(AirTensorOp, u32); 18] = [
        (AirTensorOp::Max, 0),
        (AirTensorOp::Max, 2),
        (AirTensorOp::Min, 0),
        (AirTensorOp::Min, 2),
        (AirTensorOp::Add, 0),
        (AirTensorOp::Add, 1),
        (AirTensorOp::Add, 3),
        (AirTensorOp::Select, 2),
        (AirTensorOp::Select, 4),
        (AirTensorOp::Scan { combine: DefId(11) }, 1),
        (AirTensorOp::Scan { combine: DefId(11) }, 3),
        (AirTensorOp::Fill, 1),
        (AirTensorOp::Fill, 3),
        (
            AirTensorOp::LayerNorm {
                axis: -1,
                epsilon_bits: 0,
                has_gamma: true,
                has_beta: false,
            },
            1,
        ),
        (
            AirTensorOp::LayerNorm {
                axis: -1,
                epsilon_bits: 0,
                has_gamma: true,
                has_beta: false,
            },
            3,
        ),
        (
            AirTensorOp::RmsNorm {
                axis: 0,
                epsilon_bits: Some(0),
            },
            1,
        ),
        (
            AirTensorOp::RmsNorm {
                axis: 0,
                epsilon_bits: None,
            },
            2,
        ),
        (
            AirTensorOp::IndexedScatter {
                axis: 0,
                policy: IndexedScatterPolicy::Sum,
            },
            2,
        ),
    ];
    for (op, count) in rejected_encode {
        let expr = AirExpr::TensorOp {
            op,
            args: args(count),
        };
        let err = encode_expr(&expr, &interner).expect_err(&format!(
            "expected Malformed on encode for {op:?} with {count} args"
        ));
        assert!(
            matches!(&err, ExprCodecError::Malformed { detail } if detail.contains("value args")),
            "expected arity Malformed on encode for {op:?} with {count} args, got {err:?}"
        );
    }

    // Variable-arity forms stay unconstrained across valid counts.
    let variable_wire = [
        "(tensor concat v0 v1 (axis 0))",
        "(tensor concat v0 v1 v2 v3 (axis 0))",
        "(tensor slice-axis v0 v1 v2 (axis 0) (index 0))",
        "(tensor slice-axis v0 v1 v2 v3 (axis 0) (index 1))",
        "(tensor reshape v0)",
        "(tensor reshape v0 v1)",
        "(tensor cross-entropy-integer v0 v1)",
        "(tensor cross-entropy-integer v0 v1 v2)",
        "(tensor cross-entropy-integer-vjp v0 v1 v2)",
        "(tensor cross-entropy-integer-vjp v0 v1 v2 v3)",
    ];
    for wire in variable_wire {
        let parsed = radix_sexp::sexp::parse(wire).expect("parse variable wire");
        let decoded = decode_expr(&parsed, &mut interner).expect(wire);
        let reencoded = encode_expr(&decoded, &interner).expect(wire);
        assert_eq!(reencoded, parsed, "variable round-trip mismatch for {wire}");
    }
}

#[test]
fn sexp_expr_deterministic_encode_text() {
    let interner = Interner::new();
    let expr = AirExpr::TensorOp {
        op: AirTensorOp::LayerNorm {
            axis: -1,
            epsilon_bits: 0,
            has_gamma: false,
            has_beta: true,
        },
        args: vec![AirValueId(0), AirValueId(1)],
    };
    let a = encode_expr(&expr, &interner).unwrap().to_string_compact();
    let b = encode_expr(&expr, &interner).unwrap().to_string_compact();
    assert_eq!(a, b);
    assert!(a.contains("layer-norm"));
    assert!(a.contains("epsilon-bits"));
    assert!(a.contains("gamma false"));
    assert!(a.contains("beta true"));

    let shape = AirExpr::ShapeSize {
        shape: IndexId(2),
        axis: Some(0),
    };
    let text = encode_expr(&shape, &interner).unwrap().to_string_compact();
    assert_eq!(text, "(shape-size i2 (axis +0))");
}

fn encode_v(id: u32) -> Sexp {
    Sexp::Symbol(format!("v{id}"))
}
