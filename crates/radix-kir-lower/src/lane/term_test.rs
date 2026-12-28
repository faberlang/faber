//! Lane body forms lowered from hand-written MIR through the term seam (a body
//! with no loops and no faults) and run on the oracle: a literal's type from
//! its peer, a record built from itself, a record with vector fields, and raw
//! bits at their width.

use super::{LaneKernel, LoweredTerm, TermParam, lower_lane_kernel, lower_term};
use radix_hir::DefId;
use radix_kir::build::expr::{lit_f32, lit_u64};
use radix_kir::param::Param;
use radix_kir::program::KernelDomain;
use radix_kir::types::AccessWidth;
use radix_kir::{
    Access, Expr, Kernel, KernelTier, Launch, Place, Program, ScalarType, Size, Stmt, Target,
};
use radix_kir_oracle::{Buffer, Memory, Value};
use radix_lexer::{Interner, Span, Symbol};
use radix_mir::{
    MirAggregate, MirAggregateFields, MirAggregateItem, MirAggregateKind, MirBinOp, MirBlock,
    MirBlockId, MirCollectionOp, MirConstant, MirConversion, MirConversionFlavor, MirFunction,
    MirFunctionId, MirIntrinsic, MirKernelDispatchSize, MirKernelResource, MirKernelResourceAccess,
    MirKernelResourceKind, MirKernelResourceRole, MirKernelSignature, MirLocal, MirLocalId,
    MirNamedOperand, MirOperand, MirParam, MirParamMode, MirPlace, MirProjection, MirRuntimeCall,
    MirStatement, MirStatementKind, MirTerminator, MirTerminatorKind, MirType,
    MirValidationContext, MirValue, MirValueId, MirValueKind, MirWorkgroupSize,
};
use radix_types::{BitsWidth, IndexExpr, NumericWidth, Primitive, Type, TypeId, TypeTable};

const RECORD: DefId = DefId(7);

struct Fixture {
    table: TypeTable,
    interner: Interner,
    names: Vec<Symbol>,
    fields: Vec<TypeId>,
}

impl Fixture {
    fn new() -> Self {
        Self {
            table: TypeTable::new(),
            interner: Interner::new(),
            names: Vec::new(),
            fields: Vec::new(),
        }
    }

    fn numeric(&mut self, primitive: Primitive, width: NumericWidth) -> MirType {
        MirType::semantic(self.table.sized_numeric(primitive, width))
    }

    fn bits(&mut self, width: BitsWidth) -> MirType {
        MirType::semantic(self.table.intern(Type::Bits(width)))
    }

    /// The record `{ x, y }` of two fields of type `field`.
    fn record(&mut self, field: MirType) -> MirType {
        self.names = vec![self.interner.intern("x"), self.interner.intern("y")];
        self.fields = vec![field.semantic_id(); 2];
        MirType::semantic(self.table.intern(Type::Struct(RECORD)))
    }

    fn context(&self) -> MirValidationContext<'_> {
        let mut context = MirValidationContext::new(&self.table);
        if !self.names.is_empty() {
            context.struct_fields.insert(
                RECORD,
                self.names
                    .iter()
                    .zip(&self.fields)
                    .map(|(name, ty)| (*name, MirType::semantic(*ty)))
                    .collect(),
            );
            context
                .struct_field_order
                .insert(RECORD, self.names.clone());
        }
        context
    }
}

fn local(id: u32) -> MirPlace {
    MirPlace::local(MirLocalId(id))
}

fn read(id: u32) -> MirOperand {
    MirOperand::Place(local(id))
}

fn field(id: u32, name: Symbol) -> MirOperand {
    MirOperand::Place(MirPlace {
        projections: vec![MirProjection::Field(name)],
        ..local(id)
    })
}

fn statement(kind: MirStatementKind) -> MirStatement {
    MirStatement {
        kind,
        span: Span::default(),
    }
}

fn call(
    destination: u32,
    intrinsic: MirIntrinsic,
    args: Vec<MirOperand>,
    ty: MirType,
) -> MirStatement {
    statement(MirStatementKind::RuntimeCall {
        destination: Some(local(destination)),
        call: MirRuntimeCall {
            intrinsic,
            args,
            return_ty: ty,
        },
    })
}

fn binary(
    destination: u32,
    op: MirBinOp,
    lhs: MirOperand,
    rhs: MirOperand,
    ty: MirType,
) -> MirStatement {
    statement(MirStatementKind::Assign {
        place: local(destination),
        value: MirValue {
            id: MirValueId(destination),
            kind: MirValueKind::Binary { op, lhs, rhs },
            ty,
            span: Span::default(),
        },
    })
}

/// A helper `f(params...) -> result` over the locals `0..params.len()` (its
/// parameters) and the further `locals` (id, type, mutable), whose one block
/// runs `statements` and returns `result`.
fn function(
    params: &[MirType],
    locals: &[(MirType, bool)],
    statements: Vec<MirStatement>,
    result: u32,
    result_ty: MirType,
) -> MirFunction {
    let local_of = |id: usize, ty: MirType, mutable: bool| MirLocal {
        id: MirLocalId(id as u32),
        name: None,
        ty,
        mutable,
        span: Span::default(),
    };
    MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: params
            .iter()
            .enumerate()
            .map(|(id, ty)| MirParam {
                local: MirLocalId(id as u32),
                name: None,
                ty: *ty,
                mode: MirParamMode::Owned,
                span: Span::default(),
            })
            .collect(),
        locals: locals
            .iter()
            .enumerate()
            .map(|(offset, (ty, mutable))| local_of(params.len() + offset, *ty, *mutable))
            .collect(),
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements,
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(read(result))),
                span: Span::default(),
            },
            span: Span::default(),
        }],
        return_ty: result_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: Span::default(),
    }
}

/// A signature the term seam never reads.
fn signature(ty: MirType) -> MirKernelSignature {
    let resource = |binding| MirKernelResource {
        group: 0,
        binding,
        kind: MirKernelResourceKind::StorageBuffer,
        role: MirKernelResourceRole::Input,
        access: MirKernelResourceAccess::Read,
        element_ty: ty,
        element_count: 1,
        source_local: None,
        source_name: None,
        reduced_projection: None,
        class_origin: None,
    };
    MirKernelSignature {
        function: MirFunctionId(0),
        input: resource(0),
        extra_inputs: Vec::new(),
        output: resource(1),
        extra_outputs: Vec::new(),
        accumulation_buffers: Vec::new(),
        builtin_inputs: Vec::new(),
        called_builtins: Vec::new(),
        workgroup: MirWorkgroupSize { x: 1, y: 1, z: 1 },
        dispatch_size: MirKernelDispatchSize { x: 1, y: 1, z: 1 },
    }
}

fn arg(expr: Expr) -> TermParam {
    TermParam::Scalar { expr, scalar: None }
}

fn lower(
    fixture: &Fixture,
    function: &MirFunction,
    args: Vec<TermParam>,
) -> Result<LoweredTerm, crate::LowerError> {
    let context = fixture.context();
    lower_term(
        function,
        &[],
        &signature(function.return_ty),
        &context,
        args,
        false,
        0,
    )
}

/// The value the term computes, run on the oracle.
fn run(term: &LoweredTerm) -> Value {
    let mut body = term.block.clone();
    body.push(Stmt::Store {
        target: Place::Buffer {
            param: "out".into(),
            index: Box::new(lit_u64(0)),
        },
        value: term.value.clone(),
        width: AccessWidth::W1,
        policy: radix_kir::ir::StorePolicy::Plain,
        align: radix_kir::AlignFact::Element,
    });
    let params = vec![Param::buffer("out", term.scalar, Access::Write)];
    let stage = Kernel {
        signature: params.clone(),
        domain: KernelDomain::Cooperative,
        name: "term".into(),
        params,
        shared: Vec::new(),
        private: Vec::new(),
        body,
        assumptions: Vec::new(),
    };
    let target = Target::metal();
    let mut builder = radix_kir::build::ProgramBuilder::new("term", &target, KernelTier::Default);
    builder.stage(stage, Launch::linear(Size::lit(1), Size::lit(1)));
    let program: Program = builder.build();
    let mut memory = Memory::new().with_buffer("out", Buffer::zeroed(term.scalar, 1));
    radix_kir_oracle::run(&program, &mut memory).expect("the oracle runs the term");
    memory.buffer("out").unwrap().read(0).unwrap()
}

#[test]
fn a_literal_lhs_of_an_extremum_takes_the_type_of_its_peer() {
    let mut fixture = Fixture::new();
    let u64_ty = fixture.numeric(Primitive::Int, NumericWidth::U64);
    let f32_ty = fixture.numeric(Primitive::Float, NumericWidth::F32);
    for (op, expected) in [
        (MirCollectionOp::Maximum, u64::MAX - 5),
        (MirCollectionOp::Minimum, 3),
    ] {
        // `3.max(x)` and `3.min(x)` over a `u64` past `2^63`: the literal is an
        // unsigned value, not a signed one the peer has to be squeezed into.
        let f = function(
            &[u64_ty],
            &[(u64_ty, true)],
            vec![call(
                1,
                MirIntrinsic::Collection(op),
                vec![MirOperand::Constant(MirConstant::Int(3)), read(0)],
                u64_ty,
            )],
            1,
            u64_ty,
        );
        let term = lower(&fixture, &f, vec![arg(lit_u64(u64::MAX - 5))]).unwrap();
        assert_eq!(run(&term), Value::Int(i128::from(expected)), "{op:?}");
    }
    // `1.max(x)` over an `f32`.
    let f = function(
        &[f32_ty],
        &[(f32_ty, true)],
        vec![call(
            1,
            MirIntrinsic::Collection(MirCollectionOp::Maximum),
            vec![MirOperand::Constant(MirConstant::Int(1)), read(0)],
            f32_ty,
        )],
        1,
        f32_ty,
    );
    let term = lower(&fixture, &f, vec![arg(lit_f32(0.5))]).unwrap();
    assert_eq!(run(&term), Value::F32(1.0));
}

#[test]
fn an_extremum_of_a_signed_and_an_unsigned_integer_is_refused() {
    let mut fixture = Fixture::new();
    let u64_ty = fixture.numeric(Primitive::Int, NumericWidth::U64);
    let i64_ty = fixture.numeric(Primitive::Int, NumericWidth::I64);
    let f = function(
        &[u64_ty, i64_ty],
        &[(u64_ty, true)],
        vec![call(
            2,
            MirIntrinsic::Collection(MirCollectionOp::Maximum),
            vec![read(0), read(1)],
            u64_ty,
        )],
        2,
        u64_ty,
    );
    let args = vec![
        arg(lit_u64(1 << 63)),
        arg(radix_kir::build::expr::lit_int(ScalarType::I64, -1)),
    ];
    assert!(lower(&fixture, &f, args).is_err());
}

#[test]
fn lane_sign_preserves_float_sign_and_nan_and_handles_integer_zero() {
    let mut fixture = Fixture::new();
    let f32_ty = fixture.numeric(Primitive::Float, NumericWidth::F32);
    let f = function(
        &[f32_ty],
        &[(f32_ty, true)],
        vec![call(
            1,
            MirIntrinsic::Collection(MirCollectionOp::Signum),
            vec![read(0)],
            f32_ty,
        )],
        1,
        f32_ty,
    );
    for (input, expected) in [(-3.0_f32, -1.0_f32), (2.0, 1.0), (0.0, 1.0), (-0.0, -1.0)] {
        let term = lower(&fixture, &f, vec![arg(lit_f32(input))]).unwrap();
        assert_eq!(run(&term), Value::F32(expected), "{input:?}");
    }
    let term = lower(&fixture, &f, vec![arg(lit_f32(f32::NAN))]).unwrap();
    assert!(matches!(run(&term), Value::F32(v) if v.is_nan()));

    let f64_ty = fixture.numeric(Primitive::Float, NumericWidth::F64);
    let f = function(
        &[f64_ty],
        &[(f64_ty, true)],
        vec![call(
            1,
            MirIntrinsic::Collection(MirCollectionOp::Signum),
            vec![read(0)],
            f64_ty,
        )],
        1,
        f64_ty,
    );
    for (input, expected) in [(-0.0_f64, -1.0_f64), (0.0, 1.0), (f64::NEG_INFINITY, -1.0)] {
        let term = lower(
            &fixture,
            &f,
            vec![arg(radix_kir::build::expr::lit_f64(input))],
        )
        .unwrap();
        assert_eq!(run(&term), Value::F64(expected));
    }
    let term = lower(
        &fixture,
        &f,
        vec![arg(radix_kir::build::expr::lit_f64(f64::NAN))],
    )
    .unwrap();
    assert!(matches!(run(&term), Value::F64(v) if v.is_nan()));

    let i64_ty = fixture.numeric(Primitive::Int, NumericWidth::I64);
    let f = function(
        &[i64_ty],
        &[(i64_ty, true)],
        vec![call(
            1,
            MirIntrinsic::Collection(MirCollectionOp::Signum),
            vec![read(0)],
            i64_ty,
        )],
        1,
        i64_ty,
    );
    for (input, expected) in [(i64::MIN, -1), (0, 0), (i64::MAX, 1)] {
        let term = lower(
            &fixture,
            &f,
            vec![arg(radix_kir::build::expr::lit_int(
                ScalarType::I64,
                i128::from(input),
            ))],
        )
        .unwrap();
        assert_eq!(run(&term), Value::Int(expected));
    }
    let u64_ty = fixture.numeric(Primitive::Int, NumericWidth::U64);
    let f = function(
        &[u64_ty],
        &[(u64_ty, true)],
        vec![call(
            1,
            MirIntrinsic::Collection(MirCollectionOp::Signum),
            vec![read(0)],
            u64_ty,
        )],
        1,
        u64_ty,
    );
    for (input, expected) in [(0, 0), (u64::MAX, 1)] {
        let term = lower(&fixture, &f, vec![arg(lit_u64(input))]).unwrap();
        assert_eq!(run(&term), Value::Int(expected));
    }
}

#[test]
fn a_literal_first_operand_of_atan2_takes_the_type_of_its_peer() {
    let mut fixture = Fixture::new();
    let f32_ty = fixture.numeric(Primitive::Float, NumericWidth::F32);
    let f = function(
        &[f32_ty],
        &[(f32_ty, true)],
        vec![call(
            1,
            MirIntrinsic::Collection(MirCollectionOp::Atan2),
            vec![MirOperand::Constant(MirConstant::Int(1)), read(0)],
            f32_ty,
        )],
        1,
        f32_ty,
    );
    let term = lower(&fixture, &f, vec![arg(lit_f32(2.0))]).unwrap();
    let Value::F32(got) = run(&term) else {
        panic!("an f32");
    };
    assert!((got - 1.0f32.atan2(2.0)).abs() < 1e-6, "{got}");
}

#[test]
fn fma_lowers_to_explicit_kir_fma_and_preserves_cancellation() {
    // f32 cancellation: (1 + 2^-23)*(1 - 2^-23) - 1 = -2^-46 (unfused produces 0.0).
    let mut fixture = Fixture::new();
    let f32_ty = fixture.numeric(Primitive::Float, NumericWidth::F32);
    let f = function(
        &[f32_ty, f32_ty, f32_ty],
        &[(f32_ty, true)],
        vec![call(
            3,
            MirIntrinsic::Collection(MirCollectionOp::Fma),
            vec![read(0), read(1), read(2)],
            f32_ty,
        )],
        3,
        f32_ty,
    );
    let a = 1.0_f32 + f32::EPSILON;
    let b = 1.0_f32 - f32::EPSILON;
    let c = -1.0_f32;
    let term = lower(
        &fixture,
        &f,
        vec![arg(lit_f32(a)), arg(lit_f32(b)), arg(lit_f32(c))],
    )
    .expect("f32 fma lowers to KIR");
    let has_explicit_fma = term.block.iter().any(|stmt| {
        matches!(
            stmt,
            radix_kir::Stmt::Assign {
                value: radix_kir::Expr::Fma(..),
                ..
            } | radix_kir::Stmt::Let {
                value: radix_kir::Expr::Fma(..),
                ..
            }
        )
    }) || matches!(term.value, radix_kir::Expr::Fma(..));
    assert!(
        has_explicit_fma,
        "expected explicit KIR Expr::Fma, got block={:?} value={:?}",
        term.block, term.value
    );
    let Value::F32(got) = run(&term) else {
        panic!("expected f32 result");
    };
    let expected = a.mul_add(b, c);
    assert_ne!(expected, a * b + c);
    assert_eq!(got.to_bits(), expected.to_bits());
}

#[test]
fn fma_refuses_bf16_in_kir() {
    for width in [NumericWidth::BF16] {
        let mut fixture = Fixture::new();
        let narrow_ty = fixture.numeric(Primitive::Float, width);
        let f = function(
            &[narrow_ty, narrow_ty, narrow_ty],
            &[(narrow_ty, true)],
            vec![call(
                3,
                MirIntrinsic::Collection(MirCollectionOp::Fma),
                vec![read(0), read(1), read(2)],
                narrow_ty,
            )],
            3,
            narrow_ty,
        );
        let Err(err) = lower(
            &fixture,
            &f,
            vec![
                arg(lit_f32(1.0078125)),
                arg(lit_f32(1.5)),
                arg(lit_f32(-2.0_f32.powi(-30))),
            ],
        ) else {
            panic!("narrow float fma must fail closed rather than double-round through f32");
        };
        assert!(
            matches!(err, crate::LowerError::Unsupported { .. }),
            "expected Unsupported for {width:?}, got {err:?}"
        );
    }
}

#[test]
fn rsqrt_lowers_to_kir_math_rsqrt() {
    let mut fixture = Fixture::new();
    let f32_ty = fixture.numeric(Primitive::Float, NumericWidth::F32);
    let f = function(
        &[f32_ty],
        &[(f32_ty, true)],
        vec![call(
            1,
            MirIntrinsic::Collection(MirCollectionOp::ScalarMath(
                radix_types::MirMathFunction::Rsqrt,
            )),
            vec![read(0)],
            f32_ty,
        )],
        1,
        f32_ty,
    );
    let term = lower(&fixture, &f, vec![arg(lit_f32(4.0))]).expect("f32 rsqrt lowers to KIR");
    let Value::F32(got) = run(&term) else {
        panic!("expected f32 result");
    };
    assert!((got - 0.5_f32).abs() < 1e-6, "{got}");
}

#[test]
fn a_record_built_from_itself_reads_every_field_before_writing_any() {
    let mut fixture = Fixture::new();
    let i64_ty = fixture.numeric(Primitive::Int, NumericWidth::I64);
    let record = fixture.record(i64_ty);
    let (x, y) = (fixture.names[0], fixture.names[1]);
    let construct = |fields: Vec<(Symbol, MirOperand)>| {
        statement(MirStatementKind::Construct {
            destination: local(2),
            aggregate: MirAggregate {
                kind: MirAggregateKind::Struct(RECORD),
                ty: record,
                fields: MirAggregateFields::Named(
                    fields
                        .into_iter()
                        .map(|(name, value)| MirNamedOperand { name, value })
                        .collect(),
                ),
            },
        })
    };
    // `p ← Point { x: a, y: b }`, then `p ← Point { x: p.y, y: p.x }`, then
    // `r ← p.y * 10 + p.x` (the old `x`, then the old `y`).
    let f = function(
        &[i64_ty, i64_ty],
        &[(record, true), (i64_ty, true), (i64_ty, true)],
        vec![
            construct(vec![(x, read(0)), (y, read(1))]),
            construct(vec![(x, field(2, y)), (y, field(2, x))]),
            binary(
                3,
                MirBinOp::Mul,
                field(2, y),
                MirOperand::Constant(MirConstant::Int(10)),
                i64_ty,
            ),
            binary(4, MirBinOp::Add, read(3), field(2, x), i64_ty),
        ],
        4,
        i64_ty,
    );
    let int = |value| arg(radix_kir::build::expr::lit_int(ScalarType::I64, value));
    let term = lower(&fixture, &f, vec![int(3), int(5)]).unwrap();
    // After the swap `p.x = 5` and `p.y = 3`.
    assert_eq!(run(&term), Value::Int(3 * 10 + 5));
}

#[test]
fn a_record_with_vector_fields_is_read_whole_and_by_lane() {
    let mut fixture = Fixture::new();
    let f32_ty = fixture.numeric(Primitive::Float, NumericWidth::F32);
    let width = fixture.table.intern_index(IndexExpr::Literal(2));
    let v2 = MirType::semantic(
        fixture
            .table
            .intern(Type::Vector(f32_ty.semantic_id(), width)),
    );
    let record = fixture.record(v2);
    let (x, y) = (fixture.names[0], fixture.names[1]);
    let vector = |destination: u32, lanes: [u32; 2]| {
        statement(MirStatementKind::Construct {
            destination: local(destination),
            aggregate: MirAggregate {
                kind: MirAggregateKind::Vector,
                ty: v2,
                fields: MirAggregateFields::Ordered(
                    lanes
                        .into_iter()
                        .map(|lane| MirAggregateItem::Operand(read(lane)))
                        .collect(),
                ),
            },
        })
    };
    let lane = |id: u32, name: Symbol, lane: u8| {
        MirOperand::Place(MirPlace {
            projections: vec![MirProjection::Field(name), MirProjection::VectorLane(lane)],
            ..local(id)
        })
    };
    // `v ← [a, b]`, `w ← [b, a]`, `p ← Pair { x = v, y = w }`, `t ← p.y` (the
    // whole vector field), then `p.x[1] * 10 + t[1]`: `b * 10 + a`.
    let f = function(
        &[f32_ty, f32_ty],
        &[
            (v2, false),
            (v2, false),
            (record, false),
            (v2, false),
            (f32_ty, false),
            (f32_ty, false),
        ],
        vec![
            vector(2, [0, 1]),
            vector(3, [1, 0]),
            statement(MirStatementKind::Construct {
                destination: local(4),
                aggregate: MirAggregate {
                    kind: MirAggregateKind::Struct(RECORD),
                    ty: record,
                    fields: MirAggregateFields::Named(vec![
                        MirNamedOperand {
                            name: x,
                            value: read(2),
                        },
                        MirNamedOperand {
                            name: y,
                            value: read(3),
                        },
                    ]),
                },
            }),
            statement(MirStatementKind::Assign {
                place: local(5),
                value: MirValue {
                    id: MirValueId(40),
                    kind: MirValueKind::Operand(field(4, y)),
                    ty: v2,
                    span: Span::default(),
                },
            }),
            binary(
                6,
                MirBinOp::Mul,
                lane(4, x, 1),
                MirOperand::Constant(MirConstant::Float(10.0)),
                f32_ty,
            ),
            binary(
                7,
                MirBinOp::Add,
                read(6),
                MirOperand::Place(MirPlace {
                    projections: vec![MirProjection::VectorLane(1)],
                    ..local(5)
                }),
                f32_ty,
            ),
        ],
        7,
        f32_ty,
    );
    let float = |value| arg(lit_f32(value));
    let term = lower(&fixture, &f, vec![float(3.0), float(5.0)]).unwrap();
    assert_eq!(run(&term), Value::F32(5.0 * 10.0 + 3.0));
}

#[test]
fn a_b64_left_shift_into_the_top_bit_is_an_unsigned_pattern() {
    let mut fixture = Fixture::new();
    let b64 = fixture.bits(BitsWidth::B64);
    let i64_ty = fixture.numeric(Primitive::Int, NumericWidth::I64);
    let flag = MirType::semantic(fixture.table.primitive(Primitive::Bool));
    // `(a << n) > 5`: ordering is the unsigned compare of the pattern, so
    // `1 << 63` is above five.
    let f = function(
        &[b64, i64_ty],
        &[(b64, true), (flag, true)],
        vec![
            binary(2, MirBinOp::Shl, read(0), read(1), b64),
            binary(
                3,
                MirBinOp::Gt,
                read(2),
                MirOperand::Constant(MirConstant::UInt(5)),
                flag,
            ),
        ],
        3,
        flag,
    );
    let args = vec![
        arg(lit_u64(1)),
        arg(radix_kir::build::expr::lit_int(ScalarType::I64, 63)),
    ];
    let term = lower(&fixture, &f, args).unwrap();
    assert_eq!(run(&term), Value::Bool(true));
}

/// `out[0] = (a + b) ↦ b8` over two `u8` scalars, lowered as a lane kernel and
/// run: the oracle's fault, or the byte written.
fn convert_sum_to_b8(a: i128, b: i128) -> (Option<radix_kir_oracle::FaultReport>, Value) {
    let mut fixture = Fixture::new();
    let u8_ty = fixture.numeric(Primitive::Int, NumericWidth::U8);
    let b8 = fixture.bits(BitsWidth::B8);
    let shape = fixture.table.intern_index(IndexExpr::Literal(1));
    let out_ty = MirType::semantic(fixture.table.intern(Type::Tensor(b8.semantic_id(), shape)));
    let unit = MirType::semantic(fixture.table.primitive(Primitive::Void));
    // Parameters: `out` (l0), `a` (l1), `b` (l2); `sum` (l3) and `pattern` (l4).
    let convert = statement(MirStatementKind::RuntimeCall {
        destination: Some(local(4)),
        call: MirRuntimeCall {
            intrinsic: MirIntrinsic::Convert(MirConversion {
                store: None,
                flavor: MirConversionFlavor::Cast,
                source_ty: u8_ty,
                target_ty: b8,
                params: Vec::new(),
                recovery: None,
                recovery_block: None,
                struct_defaults: Vec::new(),
            }),
            args: vec![read(3)],
            return_ty: b8,
        },
    });
    let store = statement(MirStatementKind::Assign {
        place: MirPlace {
            projections: vec![MirProjection::ProvenIndex(MirOperand::Constant(
                MirConstant::Int(0),
            ))],
            ..local(0)
        },
        value: MirValue {
            id: MirValueId(9),
            kind: MirValueKind::Operand(read(4)),
            ty: b8,
            span: Span::default(),
        },
    });
    let mut function = function(
        &[out_ty, u8_ty, u8_ty],
        &[(u8_ty, true), (b8, true)],
        vec![
            binary(3, MirBinOp::Add, read(1), read(2), u8_ty),
            convert,
            store,
        ],
        4,
        unit,
    );
    function.blocks[0].terminator.kind = MirTerminatorKind::Return(None);
    let resource =
        |binding: u32, local: u32, ty: MirType, count: u64, role, access| MirKernelResource {
            group: 0,
            binding,
            kind: MirKernelResourceKind::StorageBuffer,
            role,
            access,
            element_ty: ty,
            element_count: count,
            source_local: Some(MirLocalId(local)),
            source_name: None,
            reduced_projection: None,
            class_origin: None,
        };
    let mut signature = signature(u8_ty);
    signature.input = resource(
        0,
        1,
        u8_ty,
        1,
        MirKernelResourceRole::Input,
        MirKernelResourceAccess::Read,
    );
    signature.extra_inputs = vec![resource(
        1,
        2,
        u8_ty,
        1,
        MirKernelResourceRole::Input,
        MirKernelResourceAccess::Read,
    )];
    signature.output = resource(
        2,
        0,
        b8,
        1,
        MirKernelResourceRole::Output,
        MirKernelResourceAccess::Write,
    );
    let context = fixture.context();
    let kernel = LaneKernel {
        name: "convert",
        function: &function,
        signature: &signature,
        context: &context,
        // The storage buffers in binding order: `a`, `b`, `out`.
        domain: Some(2),
        rank: 1,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    let program = lower_lane_kernel(
        &kernel,
        &Target::cranelift(),
        KernelTier::Default,
        radix_kir::Determinism::Bounded,
    )
    .expect("the kernel lowers");
    let mut memory = Memory::new()
        .with_scalar("b0", Value::Int(a))
        .with_scalar("b1", Value::Int(b))
        .with_buffer("b2", Buffer::zeroed(ScalarType::U8, 1));
    let execution = radix_kir_oracle::run(&program, &mut memory).expect("the oracle runs it");
    (
        execution.fault,
        memory.buffer("b2").unwrap().read(0).unwrap(),
    )
}

#[test]
fn a_number_converted_to_raw_bits_must_fit_the_width() {
    // In range: the pattern is the value.
    let (fault, byte) = convert_sum_to_b8(100, 100);
    assert!(fault.is_none());
    assert_eq!(byte, Value::Int(200));
    // `200 + 100` was never stored into a `u8`: it is not a `b8` pattern.
    let (fault, byte) = convert_sum_to_b8(200, 100);
    assert!(fault.is_some(), "a value of 300 is not eight bits");
    assert_eq!(byte, Value::Int(0), "and nothing is written");
}

#[test]
fn float_literal_cast_lane_kernel_needs_no_float64_on_metal() {
    let mut fixture = Fixture::new();
    let f32_ty = fixture.numeric(Primitive::Float, NumericWidth::F32);
    let f64_ty = fixture.numeric(Primitive::Float, NumericWidth::F64);
    let shape = fixture.table.intern_index(IndexExpr::Literal(1));
    let out_ty = MirType::semantic(
        fixture
            .table
            .intern(Type::Tensor(f32_ty.semantic_id(), shape)),
    );
    let unit = MirType::semantic(fixture.table.primitive(Primitive::Void));
    let convert = statement(MirStatementKind::RuntimeCall {
        destination: Some(local(2)),
        call: MirRuntimeCall {
            intrinsic: MirIntrinsic::Convert(MirConversion {
                store: None,
                flavor: MirConversionFlavor::Cast,
                source_ty: f64_ty,
                target_ty: f32_ty,
                params: Vec::new(),
                recovery: None,
                recovery_block: None,
                struct_defaults: Vec::new(),
            }),
            args: vec![MirOperand::Constant(MirConstant::Float(0.0))],
            return_ty: f32_ty,
        },
    });
    let store = statement(MirStatementKind::Assign {
        place: MirPlace {
            projections: vec![MirProjection::ProvenIndex(MirOperand::Constant(
                MirConstant::Int(0),
            ))],
            ..local(0)
        },
        value: MirValue {
            id: MirValueId(9),
            kind: MirValueKind::Operand(read(2)),
            ty: f32_ty,
            span: Span::default(),
        },
    });
    let mut function = function(
        &[out_ty, f32_ty],
        &[(f32_ty, true)],
        vec![convert, store],
        2,
        unit,
    );
    function.blocks[0].terminator.kind = MirTerminatorKind::Return(None);
    let resource = |binding, local, role, access| MirKernelResource {
        group: 0,
        binding,
        kind: MirKernelResourceKind::StorageBuffer,
        role,
        access,
        element_ty: f32_ty,
        element_count: 1,
        source_local: Some(MirLocalId(local)),
        source_name: None,
        reduced_projection: None,
        class_origin: None,
    };
    let mut signature = signature(f32_ty);
    signature.input = resource(
        0,
        1,
        MirKernelResourceRole::Input,
        MirKernelResourceAccess::Read,
    );
    signature.output = resource(
        1,
        0,
        MirKernelResourceRole::Output,
        MirKernelResourceAccess::Write,
    );
    let context = fixture.context();
    let kernel = LaneKernel {
        name: "float_literal_cast",
        function: &function,
        signature: &signature,
        context: &context,
        domain: Some(1),
        rank: 1,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    let target = Target::metal();
    let program = lower_lane_kernel(
        &kernel,
        &target,
        KernelTier::Default,
        radix_kir::Determinism::Bounded,
    )
    .expect("the kernel lowers on Metal");
    assert!(
        !radix_kir::capability::required(&program)
            .iter()
            .any(|req| req.feature == radix_kir::Feature::Float64)
    );
}

#[path = "tensor_fixture_test.rs"]
mod alignment_fixture;

#[test]
fn lane_lowering_does_not_invent_buffer_alignment_for_contiguous_reads() {
    let (mut function, mut signature, mut types) = alignment_fixture::elementwise_neg_fixture(4);
    let f32_ty = signature.input.element_ty;
    let int_ty = MirType::semantic(types.primitive(Primitive::Int));
    let shape = types.intern_index(IndexExpr::Literal(24));
    let input_ty = MirType::semantic(types.tensor_with_shape(f32_ty.semantic_id(), shape));
    function.params[0].ty = input_ty;
    function.locals[0].ty = input_ty;
    signature.input.element_count = 24;
    let span = Span::default();
    for id in 2..6 {
        function.locals.push(MirLocal {
            id: MirLocalId(id),
            name: None,
            ty: f32_ty,
            mutable: true,
            span,
        });
    }
    for id in 6..10 {
        function.locals.push(MirLocal {
            id: MirLocalId(id),
            name: None,
            ty: int_ty,
            mutable: true,
            span,
        });
    }
    function.locals.push(MirLocal {
        id: MirLocalId(11),
        name: None,
        ty: int_ty,
        mutable: true,
        span,
    });
    signature
        .builtin_inputs
        .push(radix_mir::MirKernelBuiltinInput {
            local: MirLocalId(10),
            source_name: None,
            builtin: radix_mir::MirKernelBuiltin::GlobalInvocationX,
            ty: int_ty,
        });
    let indexed = |local_id, index| MirPlace {
        projections: vec![MirProjection::ProvenIndex(index)],
        ..local(local_id)
    };
    // Keep the word coordinate mutable so simplification cannot fold the
    // aligned index into the launch builtin.
    let mut statements = vec![
        binary(
            11,
            MirBinOp::Add,
            read(10),
            MirOperand::Constant(MirConstant::Int(1)),
            int_ty,
        ),
        binary(
            11,
            MirBinOp::Add,
            read(11),
            MirOperand::Constant(MirConstant::Int(1)),
            int_ty,
        ),
        binary(
            6,
            MirBinOp::Mul,
            read(11),
            MirOperand::Constant(MirConstant::Int(4)),
            int_ty,
        ),
    ];
    for i in 1..4 {
        statements.push(binary(
            6 + i,
            MirBinOp::Add,
            read(6),
            MirOperand::Constant(MirConstant::Int(i.into())),
            int_ty,
        ));
    }
    for i in 0..4 {
        statements.push(statement(MirStatementKind::Assign {
            place: local(2 + i),
            value: MirValue {
                id: MirValueId(i),
                kind: MirValueKind::Operand(MirOperand::Place(indexed(0, read(6 + i)))),
                ty: f32_ty,
                span,
            },
        }));
    }
    for i in 0..4 {
        statements.push(statement(MirStatementKind::Assign {
            place: indexed(1, MirOperand::Constant(MirConstant::Int(i.into()))),
            value: MirValue {
                id: MirValueId(4 + i),
                kind: MirValueKind::Operand(read(2 + i)),
                ty: f32_ty,
                span,
            },
        }));
    }
    function.blocks[0].statements = statements;
    let context = MirValidationContext::new(&types);
    let kernel = LaneKernel {
        name: "contiguous",
        function: &function,
        signature: &signature,
        context: &context,
        domain: Some(1),
        rank: 1,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    let program = lower_lane_kernel(
        &kernel,
        &Target::metal(),
        KernelTier::Default,
        radix_kir::Determinism::Bounded,
    )
    .unwrap();
    let stage = program.stages[0].kernel().unwrap();
    assert!(stage.params.iter().any(|p| matches!(p,
        Param::Buffer { name, align: radix_kir::AlignFact::Element, .. } if name == "b0"
    )));
    let mut loads = Vec::new();
    radix_kir::for_each_expr_in_block(&stage.body, &mut |e| {
        if let Expr::Load {
            from: Place::Buffer { param, .. },
            width,
            align,
        } = e
        {
            if param == "b0" {
                loads.push((*width, *align));
            }
        }
    });
    assert_eq!(
        loads,
        vec![(AccessWidth::W1, radix_kir::AlignFact::Element); 4]
    );

    let aligned_program = super::lower_lane_kernel_with_prelaunch_and_buffer_alignment(
        &kernel,
        None,
        &Target::metal(),
        KernelTier::Default,
        radix_kir::Determinism::Bounded,
        16,
    )
    .unwrap();
    let aligned_stage = aligned_program.stages[0].kernel().unwrap();
    assert!(aligned_stage.params.iter().any(|p| matches!(
        p,
        Param::Buffer {
            name,
            align: radix_kir::AlignFact::Bytes(16),
            ..
        } if name == "b0"
    )));
}

/// `out = a ↦ f32` where `a` is an integer parameter: the term's return
/// coerces the integer carrier to the element type.
fn integer_to_f32_term(ty: MirType, f32_ty: MirType) -> MirFunction {
    function(&[ty], &[], Vec::new(), 0, f32_ty)
}

#[test]
fn a_term_returning_an_integer_as_f32_converts_in_one_rounding() {
    let mut fixture = Fixture::new();
    let f32_ty = fixture.numeric(Primitive::Float, NumericWidth::F32);
    let i32_ty = fixture.numeric(Primitive::Int, NumericWidth::I32);
    let i64_ty = fixture.numeric(Primitive::Int, NumericWidth::I64);
    let u64_ty = fixture.numeric(Primitive::Int, NumericWidth::U64);
    // `2^53 + 2^29 + 1` is not representable in binary64: through binary64 it
    // rounds down to the midpoint and its tie goes to `2^53`, while the one
    // rounding of the integer goes up to `2^53 + 2^30`.
    let midpoint = (1_i64 << 53) + (1 << 29) + 1;
    let cases = [
        (
            i32_ty,
            radix_kir::build::expr::lit_int(ScalarType::I32, 3),
            3.0_f32,
        ),
        (
            i64_ty,
            radix_kir::build::expr::lit_int(ScalarType::I64, i128::from(midpoint)),
            midpoint as f32,
        ),
        (u64_ty, lit_u64(3), 3.0_f32),
    ];
    for (ty, literal, expected) in cases {
        let f = integer_to_f32_term(ty, f32_ty);
        let term = lower(&fixture, &f, vec![arg(literal)]).unwrap();
        let converted = term
            .block
            .iter()
            .find_map(|statement| match statement {
                Stmt::Assign {
                    value:
                        Expr::Convert {
                            to: ScalarType::F32,
                            value,
                            ..
                        },
                    ..
                } => Some(value.as_ref()),
                _ => None,
            })
            .expect("the term return converts the integer to the element type");
        assert!(
            !matches!(
                converted,
                Expr::Convert {
                    to: ScalarType::F64,
                    ..
                }
            ),
            "the integer to f32 conversion has no binary64 step: {converted:?}"
        );
        assert_eq!(run(&term), Value::F32(expected), "{ty:?}");
    }
}
