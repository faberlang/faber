//! Hand-built MIR fixtures for native lowering: supported runtime boundaries
//! name their imports in the emitted object, and unsupported representations
//! decline before an executable or in-memory image can be produced.

#[path = "union_display_test.rs"]
mod union_display_test;

use crate::lower::{ProgramInput, Rep, lower_program};
use crate::{StructMeta, emit_program};
use radix_lexer::{Interner, Span};
use radix_mir::*;
use radix_runtime_contract::trap::text as trap_text;
use radix_types::{BitsWidth, IndexExpr, IntPolicy, NumericWidth, Primitive, Type, TypeTable};

#[test]
fn immutable_byte_list_ref_classification() {
    use radix_types::SemanticMutability::{Immutable, Mutable};

    let mut types = TypeTable::new();
    let byte = types.bits(BitsWidth::B8);
    let byte_alias = types.intern(Type::Alias(radix_hir::DefId(100), byte));
    let list = types.array(byte_alias);
    let list_alias = types.intern(Type::Alias(radix_hir::DefId(101), list));
    let reference = types.reference(Immutable, list_alias);
    let reference_alias = types.intern(Type::Alias(radix_hir::DefId(102), reference));
    assert!(super::is_immutable_byte_list_ref(&types, reference_alias));

    let mutable = types.reference(Mutable, list);
    let wide = types.bits(BitsWidth::B16);
    let wide_list = types.array(wide);
    let wide_ref = types.reference(Immutable, wide_list);
    let scalar_ref = types.reference(Immutable, byte);
    for other in [list, mutable, wide_ref, scalar_ref] {
        assert!(!super::is_immutable_byte_list_ref(&types, other));
    }
}

#[test]
fn non_native_scalar_carrier_validates_and_selects_each_band() {
    use cranelift_codegen::ir::types;

    for bits in 0..=u8::MAX {
        let expected = match bits {
            1..=8 => Some(types::I8),
            9..=16 => Some(types::I16),
            17..=32 => Some(types::I32),
            33..=63 => Some(types::I64),
            _ => None,
        };
        assert_eq!(
            super::non_native_scalar_carrier(NumericWidth::UnsignedBits(u16::from(bits))),
            expected
        );
        assert_eq!(
            super::non_native_scalar_carrier(NumericWidth::SignedBits(u16::from(bits))),
            if bits == 1 { None } else { expected },
        );
    }
    assert_eq!(super::non_native_scalar_carrier(NumericWidth::I8), None);
    assert_eq!(super::non_native_scalar_carrier(NumericWidth::F32), None);
}

fn sample_span() -> Span {
    Span::default()
}

fn ty(types: &TypeTable, primitive: Primitive) -> MirType {
    MirType::semantic(types.primitive(primitive))
}

struct FunctionShape {
    params: Vec<MirParam>,
    locals: Vec<MirLocal>,
    temps: Vec<MirTemp>,
    statements: Vec<MirStatement>,
    terminator: MirTerminatorKind,
    return_ty: MirType,
    error_ty: Option<MirType>,
    is_async: bool,
    is_generator: bool,
}

#[allow(clippy::too_many_lines)]
fn single_function(shape: FunctionShape) -> MirProgram {
    MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: shape.params,
            locals: shape.locals,
            temps: shape.temps,
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: shape.statements,
                terminator: MirTerminator {
                    kind: shape.terminator,
                    span: sample_span(),
                },
                span: sample_span(),
            }],
            return_ty: shape.return_ty,
            error_ty: shape.error_ty,
            is_async: shape.is_async,
            is_generator: shape.is_generator,
            shader_stage: None,
            span: sample_span(),
        }],
    }
}

fn local(id: u32, ty: MirType) -> MirLocal {
    MirLocal {
        id: MirLocalId(id),
        name: None,
        ty,
        mutable: false,
        span: sample_span(),
    }
}

fn mutable_u64_parameter_program(types: &mut TypeTable) -> MirProgram {
    let u64_ty = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::U64));
    let vacuum = ty(types, Primitive::Void);
    let callee = MirFunction {
        id: MirFunctionId(1),
        source: None,
        name: None,
        params: vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty: u64_ty,
            mode: MirParamMode::MutRef,
            span: sample_span(),
        }],
        locals: vec![local(0, u64_ty)],
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![MirStatement {
                kind: MirStatementKind::Assign {
                    place: MirPlace::local(MirLocalId(0)),
                    value: MirValue {
                        id: MirValueId(0),
                        kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::UInt(
                            u64::MAX,
                        ))),
                        ty: u64_ty,
                        span: sample_span(),
                    },
                },
                span: sample_span(),
            }],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span: sample_span(),
            },
            span: sample_span(),
        }],
        return_ty: vacuum,
        error_ty: None,
        is_async: false,
        is_generator: false,
        shader_stage: None,
        span: sample_span(),
    };
    let mut caller_local = local(0, u64_ty);
    caller_local.mutable = true;
    let mut program = single_function(FunctionShape {
        params: Vec::new(),
        locals: vec![caller_local],
        temps: Vec::new(),
        statements: vec![MirStatement {
            kind: MirStatementKind::Call {
                destination: None,
                callee: MirCallee::Function(MirFunctionId(1)),
                args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
            },
            span: sample_span(),
        }],
        terminator: MirTerminatorKind::Return(None),
        return_ty: vacuum,
        error_ty: None,
        is_async: false,
        is_generator: false,
    });
    program.functions.push(callee);
    program
}

/// `sermo` is a builtin frame struct: one builtin struct identity stands in
/// for the conversation handle.
fn conversation_handle(types: &mut TypeTable) -> MirType {
    MirType::semantic(types.intern(Type::Struct(radix_hir::DefId(1))))
}

/// An applied directional view type (`meus`/`tuus` shape) over the given builtin definition.
fn directional_view(types: &mut TypeTable, def: radix_hir::DefId) -> MirType {
    let base = types.intern(Type::Struct(def));
    let text = types.intern(Type::Primitive(Primitive::String));
    MirType::semantic(types.intern(Type::Applied(
        base,
        vec![radix_types::AppliedArg::Type(text)],
    )))
}

fn runtime_call(
    intrinsic: MirIntrinsic,
    args: Vec<MirOperand>,
    destination: Option<MirPlace>,
    return_ty: MirType,
) -> MirStatement {
    MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination,
            call: MirRuntimeCall {
                intrinsic,
                args,
                return_ty,
            },
        },
        span: sample_span(),
    }
}

fn list_access_program(
    types: &TypeTable,
    list: MirType,
    element: MirType,
    projection: &MirProjection,
) -> MirProgram {
    let vacuum = ty(types, Primitive::Void);
    let (initial, stored) = match types.get(element.semantic_id()) {
        Type::Primitive(Primitive::Int) | Type::SizedNumeric(Primitive::Int, _) => {
            (MirConstant::Int(-7), MirConstant::Int(-4))
        }
        Type::Primitive(Primitive::Bool) => (MirConstant::Bool(false), MirConstant::Bool(true)),
        _ => (MirConstant::Float(1.0), MirConstant::Float(9.0)),
    };
    let projected = || MirPlace {
        base: MirPlaceBase::Local(MirLocalId(0)),
        projections: vec![projection.to_owned()],
    };
    single_function(FunctionShape {
        params: Vec::new(),
        locals: vec![local(0, list), local(1, element)],
        temps: Vec::new(),
        statements: vec![
            MirStatement {
                kind: MirStatementKind::Construct {
                    destination: MirPlace::local(MirLocalId(0)),
                    aggregate: MirAggregate {
                        kind: MirAggregateKind::Array,
                        ty: list,
                        fields: MirAggregateFields::Ordered(vec![MirAggregateItem::Operand(
                            MirOperand::Constant(initial),
                        )]),
                    },
                },
                span: sample_span(),
            },
            MirStatement {
                kind: MirStatementKind::Assign {
                    place: MirPlace::local(MirLocalId(1)),
                    value: MirValue {
                        id: MirValueId(0),
                        kind: MirValueKind::Operand(MirOperand::Place(projected())),
                        ty: element,
                        span: sample_span(),
                    },
                },
                span: sample_span(),
            },
            MirStatement {
                kind: MirStatementKind::Assign {
                    place: projected(),
                    value: MirValue {
                        id: MirValueId(1),
                        kind: MirValueKind::Operand(MirOperand::Constant(stored)),
                        ty: element,
                        span: sample_span(),
                    },
                },
                span: sample_span(),
            },
        ],
        terminator: MirTerminatorKind::Return(None),
        return_ty: vacuum,
        error_ty: None,
        is_async: false,
        is_generator: false,
    })
}

fn emit_list_access(
    types: &TypeTable,
    list: MirType,
    element: MirType,
    projection: &MirProjection,
) -> Vec<u8> {
    emit_program(
        &list_access_program(types, list, element, projection),
        types,
        &Interner::new(),
        Some(MirFunctionId(0)),
        ["true", "false", "none", "tuple"].map(str::to_owned),
        &StructMeta::default(),
    )
    .expect("list access lowers")
    .bytes
}

fn names(object: &[u8], symbol: &str) -> bool {
    object
        .windows(symbol.len())
        .any(|window| window == symbol.as_bytes())
}

#[test]
fn bounded_queue_and_stack_appends_emit_capacity_guards() {
    let mut types = TypeTable::new();
    let numerus_id = types.primitive(Primitive::Int);
    let capacity = types.intern_index(radix_types::IndexExpr::Literal(2));
    let queue = MirType::semantic(types.bounded_queue(numerus_id, capacity));
    let stack = MirType::semantic(types.bounded_stack(numerus_id, capacity));
    let vacuum = ty(&types, Primitive::Void);
    let program = single_function(FunctionShape {
        params: Vec::new(),
        locals: vec![local(0, queue), local(1, stack)],
        temps: Vec::new(),
        statements: vec![
            MirStatement {
                kind: MirStatementKind::Construct {
                    destination: MirPlace::local(MirLocalId(0)),
                    aggregate: MirAggregate {
                        kind: MirAggregateKind::Array,
                        ty: queue,
                        fields: MirAggregateFields::Ordered(Vec::new()),
                    },
                },
                span: sample_span(),
            },
            MirStatement {
                kind: MirStatementKind::Construct {
                    destination: MirPlace::local(MirLocalId(1)),
                    aggregate: MirAggregate {
                        kind: MirAggregateKind::Array,
                        ty: stack,
                        fields: MirAggregateFields::Ordered(Vec::new()),
                    },
                },
                span: sample_span(),
            },
            runtime_call(
                MirIntrinsic::Collection(MirCollectionOp::Append),
                vec![
                    MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    MirOperand::Constant(MirConstant::Int(1)),
                ],
                None,
                vacuum,
            ),
            runtime_call(
                MirIntrinsic::Collection(MirCollectionOp::Append),
                vec![
                    MirOperand::Place(MirPlace::local(MirLocalId(1))),
                    MirOperand::Constant(MirConstant::Int(1)),
                ],
                None,
                vacuum,
            ),
        ],
        terminator: MirTerminatorKind::Return(None),
        return_ty: vacuum,
        error_ty: None,
        is_async: false,
        is_generator: false,
    });
    let object = emit_program(
        &program,
        &types,
        &Interner::new(),
        Some(MirFunctionId(0)),
        ["true", "false", "none", "tuple"].map(str::to_owned),
        &StructMeta::default(),
    )
    .expect("bounded queue and stack appends lower");

    assert!(names(&object.bytes, crate::abi::LIST_LEN.name));
    assert!(names(&object.bytes, crate::abi::TRAP.name));
}

#[test]
fn mutable_u64_parameter_with_large_unsigned_assignment_declines_cleanly() {
    let mut types = TypeTable::new();
    let program = mutable_u64_parameter_program(&mut types);
    let error = emit_program(
        &program,
        &types,
        &Interner::new(),
        Some(MirFunctionId(0)),
        ["true", "false", "none", "tuple"].map(str::to_owned),
        &StructMeta::default(),
    )
    .expect_err("a mutable u64 parameter cannot hold the wide local carrier");

    assert_eq!(error.shape, "integer constant beyond i64");
    assert_eq!(error.category, "clif_integer_constant_beyond_i64_not_yet");
}

/// A not-yet decline carries its construct slug; `Decline::new` remains unnamed.
#[test]
fn named_not_yet_decline_carries_its_construct_slug() {
    let named = crate::lower::decline_not_yet!("sized_numeric", "sized numeric value");
    assert_eq!(named.shape, "sized numeric value");
    assert_eq!(named.slug, Some("clif_sized_numeric_not_yet"));

    let unnamed = crate::lower::Decline::new("late failure");
    assert_eq!(unnamed.slug, None);
}

/// A never-typed storage slot has no physical value. A projection from a tuple element of
/// that type yields the runtime cell but a unit representation, so assigning it must drop the
/// store rather than define the slot's dummy unit variable with the cell's `i64` carrier, which
/// handed Cranelift a variable/value type mismatch and panicked inside `cranelift-frontend`.
#[test]
fn never_typed_destination_keeps_its_unit_slot_undefined() {
    let mut types = TypeTable::new();
    let never = ty(&types, Primitive::Never);
    let tuple = MirType::semantic(types.intern(Type::Tuple(vec![never.semantic_id()])));
    let vacuum = ty(&types, Primitive::Void);
    let program = single_function(FunctionShape {
        params: Vec::new(),
        locals: vec![local(0, tuple), local(1, never)],
        temps: Vec::new(),
        statements: vec![MirStatement {
            kind: MirStatementKind::Assign {
                place: MirPlace::local(MirLocalId(1)),
                value: MirValue {
                    id: MirValueId(0),
                    kind: MirValueKind::Operand(MirOperand::Place(MirPlace {
                        base: MirPlaceBase::Local(MirLocalId(0)),
                        projections: vec![MirProjection::Index(MirOperand::Constant(
                            MirConstant::Int(0),
                        ))],
                    })),
                    ty: never,
                    span: sample_span(),
                },
            },
            span: sample_span(),
        }],
        terminator: MirTerminatorKind::Return(None),
        return_ty: vacuum,
        error_ty: None,
        is_async: false,
        is_generator: false,
    });
    let object = emit_program(
        &program,
        &types,
        &Interner::new(),
        Some(MirFunctionId(0)),
        ["true", "false", "none", "tuple"].map(str::to_owned),
        &StructMeta::default(),
    )
    .expect("a never-typed assignment lowers without defining its unit slot");
    assert!(!object.bytes.is_empty());
}

#[test]
fn plain_wrapping_u64_product_keeps_the_exact_wide_multiply_path() {
    let mut types = TypeTable::new();
    let word = MirType::semantic(types.intern(Type::ModularWord(NumericWidth::U64)));
    let number = ty(&types, Primitive::Int);
    let vacuum = ty(&types, Primitive::Void);
    let callee = single_function(FunctionShape {
        params: vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty: word,
            mode: MirParamMode::Owned,
            span: sample_span(),
        }],
        locals: vec![local(0, word)],
        temps: vec![MirTemp {
            id: MirTempId(0),
            ty: number,
            span: sample_span(),
        }],
        statements: vec![MirStatement {
            kind: MirStatementKind::Assign {
                place: MirPlace::temp(MirTempId(0)),
                value: MirValue {
                    id: MirValueId(0),
                    kind: MirValueKind::Binary {
                        op: MirBinOp::Mul,
                        lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        rhs: MirOperand::Constant(MirConstant::Int(3)),
                    },
                    ty: number,
                    span: sample_span(),
                },
            },
            span: sample_span(),
        }],
        terminator: MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(0)))),
        return_ty: number,
        error_ty: None,
        is_async: false,
        is_generator: false,
    });
    let mut entry = single_function(FunctionShape {
        params: Vec::new(),
        locals: Vec::new(),
        temps: vec![MirTemp {
            id: MirTempId(0),
            ty: number,
            span: sample_span(),
        }],
        statements: vec![MirStatement {
            kind: MirStatementKind::Call {
                destination: Some(MirPlace::temp(MirTempId(0))),
                callee: MirCallee::Function(MirFunctionId(1)),
                args: vec![MirOperand::Constant(MirConstant::Int(i64::MAX))],
            },
            span: sample_span(),
        }],
        terminator: MirTerminatorKind::Return(None),
        return_ty: vacuum,
        error_ty: None,
        is_async: false,
        is_generator: false,
    });
    let mut callee = callee
        .functions
        .into_iter()
        .next()
        .expect("callee function");
    callee.id = MirFunctionId(1);
    entry.functions.push(callee);
    let interner = Interner::new();
    let object = emit_program(
        &entry,
        &types,
        &interner,
        Some(MirFunctionId(0)),
        ["true", "false", "none", "tuple"].map(str::to_owned),
        &StructMeta::default(),
    )
    .expect("plain multiplication lowers");
    assert!(
        names(&object.bytes, crate::abi::WIDE_MUL.name),
        "a plain result must use checked exact wide multiplication"
    );
}

#[test]
fn proven_flat_f64_list_accesses_use_typed_cells() {
    let mut types = TypeTable::new();
    let element = ty(&types, Primitive::Float);
    let list = MirType::semantic(types.array(element.semantic_id()));
    let object = emit_list_access(
        &types,
        list,
        element,
        &MirProjection::ProvenIndex(MirOperand::Constant(MirConstant::Int(0))),
    );
    assert!(names(&object, "__faber_clif_v1_list_f64_cell"));
    assert!(!names(&object, "__faber_clif_v1_list_get"));
    assert!(!names(&object, "__faber_clif_v1_list_set"));
}

#[test]
fn flat_i64_list_accesses_keep_checked_get_and_set() {
    let mut types = TypeTable::new();
    let integer = ty(&types, Primitive::Int);
    let explicit =
        MirType::semantic(types.sized_numeric(Primitive::Int, radix_types::NumericWidth::I64));
    for element in [integer, explicit] {
        let list = MirType::semantic(types.array(element.semantic_id()));
        let object = emit_list_access(
            &types,
            list,
            element,
            &MirProjection::ProvenIndex(MirOperand::Constant(MirConstant::Int(0))),
        );
        assert!(names(&object, "__faber_clif_v1_list_get"));
        assert!(names(&object, "__faber_clif_v1_list_set"));
        assert!(!names(&object, "__faber_clif_v1_list_i64_cell"));
    }
}

#[test]
fn unproven_flat_scalar_list_accesses_keep_checked_get_and_set() {
    let mut types = TypeTable::new();
    let f64 = ty(&types, Primitive::Float);
    let integer = ty(&types, Primitive::Int);
    let boolean = ty(&types, Primitive::Bool);
    let flat = MirType::semantic(types.array(f64.semantic_id()));
    let integers = MirType::semantic(types.array(integer.semantic_id()));
    let bools = MirType::semantic(types.array(boolean.semantic_id()));
    let index = || MirOperand::Constant(MirConstant::Int(0));
    for (list, element) in [(flat, f64), (integers, integer), (bools, boolean)] {
        let object = emit_list_access(&types, list, element, &MirProjection::Index(index()));
        assert!(names(&object, "__faber_clif_v1_list_get"));
        assert!(names(&object, "__faber_clif_v1_list_set"));
        assert!(!names(&object, "__faber_clif_v1_list_f64_cell"));
        assert!(!names(&object, "__faber_clif_v1_list_i64_cell"));
        assert!(!names(&object, "__faber_clif_v1_list_bool_cell"));
    }
    let proven_bool =
        emit_list_access(&types, bools, boolean, &MirProjection::ProvenIndex(index()));
    assert!(names(&proven_bool, "__faber_clif_v1_list_get"));
    assert!(names(&proven_bool, "__faber_clif_v1_list_set"));
    assert!(!names(&proven_bool, "__faber_clif_v1_list_bool_cell"));
}

#[test]
fn other_list_accesses_keep_checked_get_and_set() {
    let mut types = TypeTable::new();
    let f64 = ty(&types, Primitive::Float);
    let f32 =
        MirType::semantic(types.sized_numeric(Primitive::Float, radix_types::NumericWidth::F32));
    let i32 =
        MirType::semantic(types.sized_numeric(Primitive::Int, radix_types::NumericWidth::I32));
    let u64 =
        MirType::semantic(types.sized_numeric(Primitive::Int, radix_types::NumericWidth::U64));
    let narrow = MirType::semantic(types.array(f32.semantic_id()));
    let i32s = MirType::semantic(types.array(i32.semantic_id()));
    let u64s = MirType::semantic(types.array(u64.semantic_id()));
    let extent = types.intern_index(radix_types::IndexExpr::Literal(4));
    let vector = MirType::semantic(types.intern(Type::Vector(f64.semantic_id(), extent)));
    let bounded = MirType::semantic(types.bounded_array(f64.semantic_id(), extent));
    let index = || MirOperand::Constant(MirConstant::Int(0));
    for (list, element, projection) in [
        (narrow, f32, MirProjection::ProvenIndex(index())),
        (i32s, i32, MirProjection::ProvenIndex(index())),
        (u64s, u64, MirProjection::ProvenIndex(index())),
        (vector, f64, MirProjection::ProvenIndex(index())),
        (bounded, f64, MirProjection::ProvenIndex(index())),
    ] {
        let object = emit_list_access(&types, list, element, &projection);
        assert!(!names(&object, "__faber_clif_v1_list_f64_cell"));
        assert!(!names(&object, "__faber_clif_v1_list_i64_cell"));
        assert!(!names(&object, "__faber_clif_v1_list_bool_cell"));
        assert!(names(&object, "__faber_clif_v1_list_get"));
        assert!(names(&object, "__faber_clif_v1_list_set"));
    }
}

#[test]
fn vector_tensor_element_read_lowers_and_optional_read_declines_on_host() {
    let mut types = TypeTable::new();
    let float = types.primitive(Primitive::Float);
    let integer = types.primitive(Primitive::Int);
    let vector_width = types.intern_index(radix_types::IndexExpr::Literal(2));
    let extent = types.intern_index(radix_types::IndexExpr::Literal(4));
    let vector_id = types.intern(Type::Vector(float, vector_width));
    let vector = MirType::semantic(vector_id);
    let tensor = MirType::semantic(types.intern(Type::Tensor(vector_id, extent)));
    let index_list = MirType::semantic(types.array(integer));
    let optional_vector = MirType::semantic(types.intern(Type::Option(vector_id)));
    let vacuum = ty(&types, Primitive::Void);
    let route = crate::capability::DeviceRoute::default();
    let interner = Interner::new();

    for result_ty in [vector, optional_vector] {
        let program = single_function(FunctionShape {
            params: Vec::new(),
            locals: vec![local(0, tensor), local(1, index_list), local(2, result_ty)],
            temps: Vec::new(),
            statements: vec![runtime_call(
                MirIntrinsic::Collection(MirCollectionOp::TensorGet),
                vec![
                    MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    MirOperand::Place(MirPlace::local(MirLocalId(1))),
                ],
                Some(MirPlace::local(MirLocalId(2))),
                result_ty,
            )],
            terminator: MirTerminatorKind::Return(None),
            return_ty: vacuum,
            error_ty: None,
            is_async: false,
            is_generator: false,
        });
        let verdict = crate::capability::classify_with_types_and_device(&program, &types, &route);
        assert!(
            verdict.is_capable(),
            "tensor and vector carriers are admitted: {verdict:?}"
        );

        let input = ProgramInput {
            structs: &StructMeta::default(),
            program: &program,
            types: &types,
            interner: &interner,
            entry: Some(MirFunctionId(0)),
            tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
            cli_help: None,
            device: Some(&route),
        };
        if result_ty == vector {
            lower_program(&input).expect("a vector cell reads as a fresh lane list");
        } else {
            let error = lower_program(&input).expect_err("optional vector reads must decline");
            assert_eq!(error.shape, "vector tensor element read");
        }
    }
}

#[test]
fn interval_materialization_builds_a_tensor_through_the_jit_device_bridge() {
    let mut types = TypeTable::new();
    let integer_id = types.primitive(Primitive::Int);
    let interval = MirType::semantic(types.intervallum(integer_id));
    let extent = types.intern_index(radix_types::IndexExpr::Literal(10));
    let shape = types.intern_index(radix_types::IndexExpr::Tuple(vec![extent]));
    let tensor = MirType::semantic(types.tensor_with_shape(integer_id, shape));
    let list = MirType::semantic(types.array(integer_id));
    let vacuum = ty(&types, Primitive::Void);
    let program = single_function(FunctionShape {
        params: Vec::new(),
        locals: vec![local(0, interval), local(1, tensor), local(2, list)],
        temps: Vec::new(),
        statements: vec![
            MirStatement {
                kind: MirStatementKind::Construct {
                    destination: MirPlace::local(MirLocalId(0)),
                    aggregate: MirAggregate {
                        kind: MirAggregateKind::Interval { inclusive: false },
                        ty: interval,
                        fields: MirAggregateFields::Ordered(vec![
                            MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(0))),
                            MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(10))),
                        ]),
                    },
                },
                span: sample_span(),
            },
            runtime_call(
                MirIntrinsic::Collection(MirCollectionOp::IntervalMaterialize),
                vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                Some(MirPlace::local(MirLocalId(1))),
                tensor,
            ),
            runtime_call(
                MirIntrinsic::Collection(MirCollectionOp::TensorFlatten),
                vec![MirOperand::Place(MirPlace::local(MirLocalId(1)))],
                Some(MirPlace::local(MirLocalId(2))),
                list,
            ),
        ],
        terminator: MirTerminatorKind::Return(None),
        return_ty: vacuum,
        error_ty: None,
        is_async: false,
        is_generator: false,
    });
    let interner = Interner::new();
    let route = crate::capability::DeviceRoute::default();
    let input = ProgramInput {
        structs: &StructMeta::default(),
        program: &program,
        types: &types,
        interner: &interner,
        entry: Some(MirFunctionId(0)),
        tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
        cli_help: None,
        device: Some(&route),
    };

    let object =
        lower_program(&input).expect("JIT device route lowers interval-to-tensor materialization");
    for symbol in [
        crate::abi::INTERVAL_MATERIALIZE.name,
        crate::abi::device::TENSOR_FROM_FLAT.name,
        crate::abi::device::TENSOR_FLATTEN.name,
    ] {
        assert!(names(&object, symbol), "missing {symbol}");
    }

    let object_input = ProgramInput {
        structs: &StructMeta::default(),
        program: &program,
        types: &types,
        interner: &interner,
        entry: Some(MirFunctionId(0)),
        tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
        cli_help: None,
        device: None,
    };
    let refusal = lower_program(&object_input).expect_err("object route has no tensor bridge");
    assert_eq!(refusal.shape, "interval materialized as a non-list");
}

#[test]
fn tensor_fill_declines_record_elements_but_keeps_scalar_fill_supported() {
    fn fill_program(types: &mut TypeTable, element: radix_types::TypeId) -> MirProgram {
        let extent = types.intern_index(IndexExpr::Literal(2));
        let tensor = MirType::semantic(types.intern(Type::Tensor(element, extent)));
        let element = MirType::semantic(element);
        let vacuum = ty(types, Primitive::Void);
        single_function(FunctionShape {
            params: Vec::new(),
            locals: vec![local(0, tensor), local(1, element)],
            temps: Vec::new(),
            statements: vec![runtime_call(
                MirIntrinsic::Collection(MirCollectionOp::TensorFill),
                vec![
                    MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    MirOperand::Place(MirPlace::local(MirLocalId(1))),
                ],
                None,
                vacuum,
            )],
            terminator: MirTerminatorKind::Return(None),
            return_ty: vacuum,
            error_ty: None,
            is_async: false,
            is_generator: false,
        })
    }

    let interner = Interner::new();
    let route = crate::capability::DeviceRoute::default();
    let mut record_types = TypeTable::new();
    let record = record_types.intern(Type::Struct(radix_hir::DefId(42)));
    let record_program = fill_program(&mut record_types, record);
    let record_input = ProgramInput {
        structs: &StructMeta::default(),
        program: &record_program,
        types: &record_types,
        interner: &interner,
        entry: Some(MirFunctionId(0)),
        tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
        cli_help: None,
        device: Some(&route),
    };
    let refusal = lower_program(&record_input).expect_err("record tensor fill must be refused");
    assert_eq!(refusal.shape, "tensor fill record element");

    let mut scalar_types = TypeTable::new();
    let scalar = scalar_types.primitive(Primitive::Int);
    let scalar_program = fill_program(&mut scalar_types, scalar);
    let scalar_input = ProgramInput {
        structs: &StructMeta::default(),
        program: &scalar_program,
        types: &scalar_types,
        interner: &interner,
        entry: Some(MirFunctionId(0)),
        tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
        cli_help: None,
        device: Some(&route),
    };
    let object = lower_program(&scalar_input).expect("scalar tensor fill remains supported");
    assert!(names(&object, crate::abi::device::TENSOR_FILL.name));
}

#[test]
fn dense_tensor_bridge_shapes_lower_to_their_runtime_symbols() {
    let mut types = TypeTable::new();
    let element_id = types.primitive(Primitive::Float);
    let integer_id = types.primitive(Primitive::Int);
    let extent = types.intern_index(radix_types::IndexExpr::Literal(4));
    let tensor = MirType::semantic(types.intern(Type::Tensor(element_id, extent)));
    let index_list = MirType::semantic(types.array(integer_id));
    let element = MirType::semantic(element_id);
    let optional_element = MirType::semantic(types.intern(Type::Option(element_id)));
    let vacuum = ty(&types, Primitive::Void);
    let program = single_function(FunctionShape {
        params: Vec::new(),
        locals: vec![
            local(0, tensor),
            local(1, index_list),
            local(2, element),
            local(3, ty(&types, Primitive::Int)),
            local(4, optional_element),
        ],
        temps: Vec::new(),
        statements: vec![
            MirStatement {
                kind: MirStatementKind::Construct {
                    destination: MirPlace::local(MirLocalId(0)),
                    aggregate: MirAggregate {
                        kind: MirAggregateKind::Tensor,
                        ty: tensor,
                        fields: MirAggregateFields::Ordered(Vec::new()),
                    },
                },
                span: sample_span(),
            },
            runtime_call(
                MirIntrinsic::Collection(MirCollectionOp::TensorCreate),
                vec![
                    MirOperand::Place(MirPlace::local(MirLocalId(3))),
                    MirOperand::Place(MirPlace::local(MirLocalId(2))),
                    MirOperand::Place(MirPlace::local(MirLocalId(1))),
                ],
                Some(MirPlace::local(MirLocalId(0))),
                tensor,
            ),
            runtime_call(
                MirIntrinsic::Collection(MirCollectionOp::TensorGet),
                vec![
                    MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    MirOperand::Place(MirPlace::local(MirLocalId(1))),
                ],
                Some(MirPlace::local(MirLocalId(2))),
                element,
            ),
            runtime_call(
                MirIntrinsic::Collection(MirCollectionOp::TensorGet),
                vec![
                    MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    MirOperand::Place(MirPlace::local(MirLocalId(1))),
                ],
                Some(MirPlace::local(MirLocalId(4))),
                optional_element,
            ),
            runtime_call(
                MirIntrinsic::Collection(MirCollectionOp::TensorSet),
                vec![
                    MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    MirOperand::Place(MirPlace::local(MirLocalId(1))),
                    MirOperand::Place(MirPlace::local(MirLocalId(2))),
                ],
                None,
                vacuum,
            ),
            runtime_call(
                MirIntrinsic::Collection(MirCollectionOp::TensorCopyInto),
                vec![
                    MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    MirOperand::Place(MirPlace::local(MirLocalId(0))),
                ],
                None,
                vacuum,
            ),
            runtime_call(
                MirIntrinsic::Collection(MirCollectionOp::Sum),
                vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                Some(MirPlace::local(MirLocalId(2))),
                element,
            ),
        ],
        terminator: MirTerminatorKind::Return(None),
        return_ty: vacuum,
        error_ty: None,
        is_async: false,
        is_generator: false,
    });
    let interner = Interner::new();
    let route = crate::capability::DeviceRoute::default();
    let input = ProgramInput {
        structs: &StructMeta::default(),
        program: &program,
        types: &types,
        interner: &interner,
        entry: Some(MirFunctionId(0)),
        tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
        cli_help: None,
        device: Some(&route),
    };
    let bytes = lower_program(&input).expect("host tensor operations lower");
    for symbol in [
        crate::abi::device::TENSOR_CREATE.name,
        crate::abi::device::TENSOR_EMPTY.name,
        crate::abi::device::TENSOR_GET.name,
        crate::abi::device::TENSOR_GET_OPT.name,
        crate::abi::device::TENSOR_SET.name,
        crate::abi::device::TENSOR_COPY_INTO.name,
        crate::abi::device::TENSOR_SUM.name,
    ] {
        assert!(
            bytes
                .windows(symbol.len())
                .any(|window| window == symbol.as_bytes()),
            "missing {symbol}"
        );
    }
}

/// Packed (`uK|iK`) tensor cells lower through the same bridge symbols under their
/// packed kind code, the optional read keeps its named decline, and the index projection
/// reads without a coordinate list.
#[test]
fn packed_tensor_cells_lower_to_the_bridge_symbols_and_optional_reads_decline() {
    let mut types = TypeTable::new();
    let element_id = types.sized_numeric(Primitive::Int, NumericWidth::UnsignedBits(4));
    let integer = types.primitive(Primitive::Int);
    let extent = types.intern_index(radix_types::IndexExpr::Literal(4));
    let packed = MirType::semantic(element_id);
    let tensor = MirType::semantic(types.intern(Type::Tensor(element_id, extent)));
    let index_list = MirType::semantic(types.array(integer));
    let optional_element = MirType::semantic(types.intern(Type::Option(element_id)));
    let vacuum = ty(&types, Primitive::Void);
    let route = crate::capability::DeviceRoute::default();
    let interner = Interner::new();

    // The packed kind code rides above the sparse table: no sparse admission changed.
    let code = crate::lower::packed_tensor_kind_code(&types, element_id).expect("u4 packs");
    assert_eq!(
        code,
        crate::abi::device::packed_kind_code(4, false).unwrap()
    );
    assert!(code > crate::abi::device::TENSOR_KIND_F16);
    assert_eq!(crate::lower::tensor_kind_code(&types, element_id), None);

    for (result_ty, optional) in [(packed, false), (optional_element, true)] {
        let program = single_function(FunctionShape {
            params: Vec::new(),
            locals: vec![
                local(0, tensor),
                local(1, index_list),
                local(2, result_ty),
                local(3, ty(&types, Primitive::Int)),
            ],
            temps: Vec::new(),
            statements: vec![
                MirStatement {
                    kind: MirStatementKind::Construct {
                        destination: MirPlace::local(MirLocalId(0)),
                        aggregate: MirAggregate {
                            kind: MirAggregateKind::Tensor,
                            ty: tensor,
                            fields: MirAggregateFields::Ordered(Vec::new()),
                        },
                    },
                    span: sample_span(),
                },
                runtime_call(
                    MirIntrinsic::Collection(MirCollectionOp::TensorCreate),
                    vec![
                        MirOperand::Place(MirPlace::local(MirLocalId(3))),
                        MirOperand::Place(MirPlace::local(MirLocalId(3))),
                        MirOperand::Place(MirPlace::local(MirLocalId(1))),
                    ],
                    Some(MirPlace::local(MirLocalId(0))),
                    tensor,
                ),
                runtime_call(
                    MirIntrinsic::Collection(MirCollectionOp::TensorGet),
                    vec![
                        MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        MirOperand::Place(MirPlace::local(MirLocalId(1))),
                    ],
                    Some(MirPlace::local(MirLocalId(2))),
                    result_ty,
                ),
                runtime_call(
                    MirIntrinsic::Collection(MirCollectionOp::TensorSet),
                    vec![
                        MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        MirOperand::Place(MirPlace::local(MirLocalId(1))),
                        MirOperand::Place(MirPlace::local(MirLocalId(2))),
                    ],
                    None,
                    vacuum,
                ),
            ],
            terminator: MirTerminatorKind::Return(None),
            return_ty: vacuum,
            error_ty: None,
            is_async: false,
            is_generator: false,
        });
        if !optional {
            let verdict =
                crate::capability::classify_with_types_and_device(&program, &types, &route);
            assert!(verdict.is_capable(), "packed tensor bridge: {verdict:?}");
        }
        let input = ProgramInput {
            structs: &StructMeta::default(),
            program: &program,
            types: &types,
            interner: &interner,
            entry: Some(MirFunctionId(0)),
            tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
            cli_help: None,
            device: Some(&route),
        };
        if optional {
            let error = lower_program(&input).expect_err("optional packed reads must decline");
            assert_eq!(error.shape, "packed tensor optional read");
        } else {
            let bytes = lower_program(&input).expect("packed tensor cells lower");
            for symbol in [
                crate::abi::device::TENSOR_CREATE.name,
                crate::abi::device::TENSOR_EMPTY.name,
                crate::abi::device::TENSOR_GET.name,
                crate::abi::device::TENSOR_SET.name,
            ] {
                assert!(
                    bytes
                        .windows(symbol.len())
                        .any(|window| window == symbol.as_bytes()),
                    "missing {symbol}"
                );
            }
        }
    }

    // A linear index projection on a packed tensor lowers through `TENSOR_INDEX` without
    // a coordinate list: the widened integer carrier needs no element-kind decode.
    let index = MirOperand::Constant(MirConstant::Int(2));
    let projection = single_function(FunctionShape {
        params: Vec::new(),
        locals: vec![local(0, tensor), local(1, packed)],
        temps: Vec::new(),
        statements: vec![MirStatement {
            kind: MirStatementKind::Assign {
                place: MirPlace::local(MirLocalId(1)),
                value: MirValue {
                    id: MirValueId(0),
                    kind: MirValueKind::Operand(MirOperand::Place(MirPlace {
                        base: MirPlaceBase::Local(MirLocalId(0)),
                        projections: vec![MirProjection::Index(index)],
                    })),
                    ty: packed,
                    span: sample_span(),
                },
            },
            span: sample_span(),
        }],
        terminator: MirTerminatorKind::Return(None),
        return_ty: vacuum,
        error_ty: None,
        is_async: false,
        is_generator: false,
    });
    let input = ProgramInput {
        structs: &StructMeta::default(),
        program: &projection,
        types: &types,
        interner: &interner,
        entry: Some(MirFunctionId(0)),
        tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
        cli_help: None,
        device: Some(&route),
    };
    let bytes = lower_program(&input).expect("a packed index projection reads its cell");
    let symbol = crate::abi::device::TENSOR_INDEX.name;
    assert!(
        bytes
            .windows(symbol.len())
            .any(|window| window == symbol.as_bytes()),
        "missing {symbol}"
    );
}

/// A projection fixture whose imports expose accidental per-element list allocation.
fn tensor_projection_program(types: &mut TypeTable, element_id: radix_types::TypeId) -> MirProgram {
    let extent = types.intern_index(radix_types::IndexExpr::Literal(4));
    let shape = types.intern_index(radix_types::IndexExpr::Tuple(vec![extent]));
    let tensor = MirType::semantic(types.intern(Type::Tensor(element_id, shape)));
    let element = MirType::semantic(element_id);
    let index = MirOperand::Constant(MirConstant::Int(2));
    let mut statements: Vec<_> = [
        MirProjection::Index(index.clone()),
        MirProjection::ProvenIndex(index),
    ]
    .into_iter()
    .enumerate()
    .map(|(id, projection)| MirStatement {
        kind: MirStatementKind::Assign {
            place: MirPlace::local(MirLocalId(1)),
            value: MirValue {
                id: MirValueId(u32::try_from(id).unwrap()),
                kind: MirValueKind::Operand(MirOperand::Place(MirPlace {
                    base: MirPlaceBase::Local(MirLocalId(0)),
                    projections: vec![projection],
                })),
                ty: element,
                span: sample_span(),
            },
        },
        span: sample_span(),
    })
    .collect();
    statements.insert(
        0,
        MirStatement {
            kind: MirStatementKind::Construct {
                destination: MirPlace::local(MirLocalId(0)),
                aggregate: MirAggregate {
                    kind: MirAggregateKind::Tensor,
                    ty: tensor,
                    fields: MirAggregateFields::Ordered(Vec::new()),
                },
            },
            span: sample_span(),
        },
    );
    single_function(FunctionShape {
        params: Vec::new(),
        locals: vec![local(0, tensor), local(1, element)],
        temps: Vec::new(),
        statements,
        terminator: MirTerminatorKind::Return(None),
        return_ty: ty(types, Primitive::Void),
        error_ty: None,
        is_async: false,
        is_generator: false,
    })
}

#[test]
fn tensor_index_projection_uses_the_device_bridge_without_coordinate_lists() {
    let mut types = TypeTable::new();
    let elements = [
        types.intern(Type::SizedNumeric(Primitive::Float, NumericWidth::F32)),
        types.intern(Type::SizedNumeric(Primitive::Float, NumericWidth::F64)),
        types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::I32)),
        types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::U64)),
        types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::D64)),
        types.primitive(Primitive::Bool),
    ];
    for element in elements {
        let program = tensor_projection_program(&mut types, element);
        let interner = Interner::new();
        let route = crate::capability::DeviceRoute::default();
        let input = ProgramInput {
            structs: &StructMeta::default(),
            program: &program,
            types: &types,
            interner: &interner,
            entry: Some(MirFunctionId(0)),
            tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
            cli_help: None,
            device: Some(&route),
        };
        let object = lower_program(&input).expect("scalar tensor index projection lowers");
        assert!(names(&object, crate::abi::device::TENSOR_INDEX.name));
        assert!(!names(&object, crate::abi::device::TENSOR_GET.name));
        assert!(!names(&object, crate::abi::LIST_NEW.name));
        assert!(!names(&object, crate::abi::LIST_PUSH.name));
    }
}

/// The lane, vector, tensor-of-two-vectors and list-of-vectors types of the register-store tests.
fn register_vector_types(types: &mut TypeTable) -> (MirType, MirType, MirType, MirType) {
    let lane = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let width = types.intern_index(radix_types::IndexExpr::Literal(4));
    let vector = types.intern(Type::Vector(lane, width));
    let extent = types.intern_index(radix_types::IndexExpr::Literal(2));
    let rows = types.intern_index(radix_types::IndexExpr::Tuple(vec![extent]));
    let tensor = types.intern(Type::Tensor(vector, rows));
    let list = types.intern(Type::Array(vector));
    (
        MirType::semantic(lane),
        MirType::semantic(vector),
        MirType::semantic(tensor),
        MirType::semantic(list),
    )
}

#[test]
fn a_lane_store_into_a_tensor_row_is_written_back_to_the_tensor() {
    let mut types = TypeTable::new();
    let (lane, _vector, tensor, _list) = register_vector_types(&mut types);
    let program = single_function(FunctionShape {
        params: Vec::new(),
        locals: vec![local(0, tensor)],
        temps: Vec::new(),
        statements: vec![
            MirStatement {
                kind: MirStatementKind::Construct {
                    destination: MirPlace::local(MirLocalId(0)),
                    aggregate: MirAggregate {
                        kind: MirAggregateKind::Tensor,
                        ty: tensor,
                        fields: MirAggregateFields::Ordered(Vec::new()),
                    },
                },
                span: sample_span(),
            },
            MirStatement {
                kind: MirStatementKind::Assign {
                    place: MirPlace {
                        base: MirPlaceBase::Local(MirLocalId(0)),
                        projections: vec![
                            MirProjection::Index(MirOperand::Constant(MirConstant::Int(0))),
                            MirProjection::VectorLane(3),
                        ],
                    },
                    value: MirValue {
                        id: MirValueId(0),
                        kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Float(9.0))),
                        ty: lane,
                        span: sample_span(),
                    },
                },
                span: sample_span(),
            },
        ],
        terminator: MirTerminatorKind::Return(None),
        return_ty: ty(&types, Primitive::Void),
        error_ty: None,
        is_async: false,
        is_generator: false,
    });
    let interner = Interner::new();
    let route = crate::capability::DeviceRoute::default();
    let input = ProgramInput {
        structs: &StructMeta::default(),
        program: &program,
        types: &types,
        interner: &interner,
        entry: Some(MirFunctionId(0)),
        tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
        cli_help: None,
        device: Some(&route),
    };
    let object = lower_program(&input).expect("a lane store into a tensor row lowers");
    // The row is read as a fresh lane list, so the written lane list must be stored back.
    assert!(names(&object, crate::abi::device::TENSOR_INDEX.name));
    assert!(names(&object, crate::abi::LIST_SET.name));
    assert!(
        names(&object, crate::abi::device::TENSOR_SET.name),
        "the changed row is written back into the tensor"
    );
}

#[test]
fn a_list_literal_of_one_vector_twice_copies_each_element() {
    let mut types = TypeTable::new();
    let (_lane, vector, _tensor, list) = register_vector_types(&mut types);
    let lanes = (0..4)
        .map(|lane| {
            MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Float(f64::from(lane))))
        })
        .collect();
    let one = || MirAggregateItem::Operand(MirOperand::Place(MirPlace::local(MirLocalId(0))));
    let program = single_function(FunctionShape {
        params: Vec::new(),
        locals: vec![local(0, vector), local(1, list)],
        temps: Vec::new(),
        statements: vec![
            MirStatement {
                kind: MirStatementKind::Construct {
                    destination: MirPlace::local(MirLocalId(0)),
                    aggregate: MirAggregate {
                        kind: MirAggregateKind::Vector,
                        ty: vector,
                        fields: MirAggregateFields::Ordered(lanes),
                    },
                },
                span: sample_span(),
            },
            MirStatement {
                kind: MirStatementKind::Construct {
                    destination: MirPlace::local(MirLocalId(1)),
                    aggregate: MirAggregate {
                        kind: MirAggregateKind::Array,
                        ty: list,
                        fields: MirAggregateFields::Ordered(vec![one(), one()]),
                    },
                },
                span: sample_span(),
            },
        ],
        terminator: MirTerminatorKind::Return(None),
        return_ty: ty(&types, Primitive::Void),
        error_ty: None,
        is_async: false,
        is_generator: false,
    });
    let object = emit_program(
        &program,
        &types,
        &Interner::new(),
        Some(MirFunctionId(0)),
        ["true", "false", "none", "tuple"].map(str::to_owned),
        &StructMeta::default(),
    )
    .expect("a list of register vectors lowers");
    // Nothing else in this program copies: the only duplicates are the stored elements.
    assert!(
        names(&object.bytes, crate::abi::DUPLICATE.name),
        "each stored vector element is a copy, so two rows never share lanes"
    );
}

#[test]
fn stepped_list_window_lowers_through_checked_list_range() {
    let mut types = TypeTable::new();
    let number = ty(&types, Primitive::Int);
    let list = MirType::semantic(types.array(number.semantic_id()));
    let interval = MirType::semantic(types.intervallum(number.semantic_id()));
    let vacuum = ty(&types, Primitive::Void);
    let program = single_function(FunctionShape {
        params: Vec::new(),
        locals: vec![local(0, list), local(1, list)],
        temps: vec![MirTemp {
            id: MirTempId(0),
            ty: interval,
            span: sample_span(),
        }],
        statements: vec![
            MirStatement {
                kind: MirStatementKind::Construct {
                    destination: MirPlace::temp(MirTempId(0)),
                    aggregate: MirAggregate {
                        kind: MirAggregateKind::Interval { inclusive: false },
                        ty: interval,
                        fields: MirAggregateFields::Ordered(vec![
                            MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(0))),
                            MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(6))),
                            MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(2))),
                        ]),
                    },
                },
                span: sample_span(),
            },
            MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::local(MirLocalId(1))),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Collection(MirCollectionOp::Index),
                        args: vec![
                            MirOperand::Place(MirPlace::local(MirLocalId(0))),
                            MirOperand::Temp(MirTempId(0)),
                        ],
                        return_ty: list,
                    },
                },
                span: sample_span(),
            },
        ],
        terminator: MirTerminatorKind::Return(None),
        return_ty: vacuum,
        error_ty: None,
        is_async: false,
        is_generator: false,
    });
    let interner = Interner::new();
    let input = ProgramInput {
        structs: &StructMeta::default(),
        program: &program,
        types: &types,
        interner: &interner,
        entry: Some(MirFunctionId(0)),
        tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
        cli_help: None,
        device: None,
    };
    let object = lower_program(&input).expect("stepped list window lowers");
    assert!(names(&object, crate::abi::LIST_RANGE.name));
}

#[test]
fn byte_view_lowers_to_a_checked_byte_view_without_a_list_copy() {
    let mut types = TypeTable::new();
    let byte = types.bits(BitsWidth::B8);
    let raw = MirType::semantic(types.array(byte));
    let size = types.intern_index(IndexExpr::Literal(2));
    let bounded = types.bounded_array(byte, size);
    let view =
        MirType::semantic(types.reference(radix_types::SemanticMutability::Immutable, bounded));
    let byte = MirType::semantic(byte);
    let vacuum = ty(&types, Primitive::Void);
    let text = ty(&types, Primitive::String);
    let program = single_function(FunctionShape {
        params: Vec::new(),
        locals: vec![
            local(0, raw),
            local(1, view),
            local(2, byte),
            local(3, byte),
        ],
        temps: Vec::new(),
        statements: vec![
            MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::local(MirLocalId(1))),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Collection(MirCollectionOp::ByteView),
                        args: vec![
                            MirOperand::Place(MirPlace::local(MirLocalId(0))),
                            MirOperand::Constant(MirConstant::Int(1)),
                        ],
                        return_ty: view,
                    },
                },
                span: sample_span(),
            },
            MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::local(MirLocalId(2))),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Collection(MirCollectionOp::Index),
                        args: vec![
                            MirOperand::Place(MirPlace::local(MirLocalId(1))),
                            MirOperand::Constant(MirConstant::Int(1)),
                        ],
                        return_ty: byte,
                    },
                },
                span: sample_span(),
            },
            MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::local(MirLocalId(3))),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Collection(MirCollectionOp::Index),
                        args: vec![
                            MirOperand::Place(MirPlace::local(MirLocalId(1))),
                            MirOperand::Constant(MirConstant::Int(2)),
                        ],
                        return_ty: byte,
                    },
                },
                span: sample_span(),
            },
        ],
        terminator: MirTerminatorKind::Return(None),
        return_ty: vacuum,
        error_ty: Some(text),
        is_async: false,
        is_generator: false,
    });
    let interner = Interner::new();
    let input = ProgramInput {
        structs: &StructMeta::default(),
        program: &program,
        types: &types,
        interner: &interner,
        entry: Some(MirFunctionId(0)),
        tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
        cli_help: None,
        device: None,
    };
    let object = lower_program(&input).expect("byte view lowers");
    assert!(names(&object, crate::abi::BYTE_VIEW.name));
    assert!(names(&object, crate::abi::BYTE_VIEW_GET.name));
    assert!(
        names(&object, crate::abi::TRAP.name),
        "an index past the view's static length must trap before the helper reads the source"
    );
    assert!(
        names(&object, trap_text::LIST_INDEX_OUT_OF_BOUNDS),
        "the view-length check must carry the list index trap text"
    );
    assert!(!names(&object, crate::abi::LIST_RANGE.name));
    assert!(!names(&object, crate::abi::LIST_SLICE.name));
}

#[path = "lower_test/byte_view_conversion_test.rs"]
mod byte_view_conversion_test;

#[path = "lower_test/complex_tensor_test.rs"]
mod complex_tensor_test;

#[path = "lower_test/indexed_rows_test.rs"]
mod indexed_rows_test;

#[test]
fn vector_tensor_index_projection_reads_a_fresh_lane_list() {
    let mut types = TypeTable::new();
    let lane = types.intern(Type::SizedNumeric(Primitive::Float, NumericWidth::F32));
    let lanes = types.intern_index(radix_types::IndexExpr::Literal(2));
    let element = types.intern(Type::Vector(lane, lanes));
    let program = tensor_projection_program(&mut types, element);
    let interner = Interner::new();
    let route = crate::capability::DeviceRoute::default();
    let input = ProgramInput {
        structs: &StructMeta::default(),
        program: &program,
        types: &types,
        interner: &interner,
        entry: Some(MirFunctionId(0)),
        tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
        cli_help: None,
        device: Some(&route),
    };
    lower_program(&input).expect("a vector element projects as a fresh lane list");
}

#[test]
fn byte_list_to_value_uses_the_dynamic_box_runtime() {
    let mut types = TypeTable::new();
    let byte = types.bits(BitsWidth::B8);
    let bytes = MirType::semantic(types.array(byte));
    let value = ty(&types, Primitive::Value);
    let vacuum = ty(&types, Primitive::Void);
    let program = single_function(FunctionShape {
        params: Vec::new(),
        locals: vec![local(0, bytes), local(1, value)],
        temps: Vec::new(),
        statements: vec![
            MirStatement {
                kind: MirStatementKind::Construct {
                    destination: MirPlace::local(MirLocalId(0)),
                    aggregate: MirAggregate {
                        kind: MirAggregateKind::Array,
                        ty: bytes,
                        fields: MirAggregateFields::Ordered(Vec::new()),
                    },
                },
                span: sample_span(),
            },
            runtime_call(
                MirIntrinsic::Convert(MirConversion {
                    store: None,
                    flavor: MirConversionFlavor::Runtime,
                    source_ty: bytes,
                    target_ty: value,
                    params: Vec::new(),
                    recovery: None,
                    recovery_block: None,
                    struct_defaults: Vec::new(),
                }),
                vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                Some(MirPlace::local(MirLocalId(1))),
                value,
            ),
        ],
        terminator: MirTerminatorKind::Return(None),
        return_ty: vacuum,
        error_ty: None,
        is_async: false,
        is_generator: false,
    });
    let object = emit_program(
        &program,
        &types,
        &Interner::new(),
        Some(MirFunctionId(0)),
        ["true", "false", "none", "tuple"].map(str::to_owned),
        &StructMeta::default(),
    )
    .expect("byte-list valor conversion lowers");
    let name = b"__faber_clif_v1_dyn_box";
    assert!(
        object
            .bytes
            .windows(name.len())
            .any(|window| window == name),
        "byte-list conversion uses the runtime open-data boxing policy"
    );
}

#[path = "lower_ad_opener_test.rs"]
mod lower_ad_opener_test;

#[test]
fn conversation_close_family_lowers_through_runtime_entry_points() {
    let mut types = TypeTable::new();
    let handle = conversation_handle(&mut types);
    let bivalens = ty(&types, Primitive::Bool);
    let text = ty(&types, Primitive::String);
    let vacuum = ty(&types, Primitive::Void);
    let mut interner = Interner::new();
    let route = interner.intern("tempus:monotonicum");
    let receiver = MirOperand::Place(MirPlace::local(MirLocalId(0)));
    let program = single_function(FunctionShape {
        params: Vec::new(),
        locals: vec![local(0, handle), local(1, bivalens), local(2, text)],
        temps: Vec::new(),
        statements: vec![
            runtime_call(
                MirIntrinsic::ChannelOpen,
                vec![MirOperand::Constant(MirConstant::String(route))],
                Some(MirPlace::local(MirLocalId(0))),
                handle,
            ),
            runtime_call(
                MirIntrinsic::Channel(MirSermoOp::Close),
                vec![receiver.clone()],
                Some(MirPlace::local(MirLocalId(1))),
                bivalens,
            ),
            runtime_call(
                MirIntrinsic::Channel(MirSermoOp::CloseFailed),
                vec![receiver.clone()],
                Some(MirPlace::local(MirLocalId(1))),
                bivalens,
            ),
            runtime_call(
                MirIntrinsic::Channel(MirSermoOp::CloseError),
                vec![receiver],
                Some(MirPlace::local(MirLocalId(2))),
                text,
            ),
        ],
        terminator: MirTerminatorKind::Return(None),
        return_ty: vacuum,
        error_ty: None,
        is_async: false,
        is_generator: false,
    });

    let object = emit_program(
        &program,
        &types,
        &interner,
        Some(MirFunctionId(0)),
        ["true", "false", "none", "tuple"].map(str::to_owned),
        &StructMeta::default(),
    )
    .expect("the conversation close family lowers");

    for name in [
        "__faber_clif_v1_sermo_close",
        "__faber_clif_v1_sermo_close_failed",
        "__faber_clif_v1_sermo_close_error",
    ] {
        let named = object
            .bytes
            .windows(name.len())
            .any(|window| window == name.as_bytes());
        assert!(named, "the object names {name}");
    }
}

#[test]
fn conversation_outbound_family_lowers_through_runtime_entry_points() {
    let mut types = TypeTable::new();
    let handle = conversation_handle(&mut types);
    let vacuum = ty(&types, Primitive::Void);
    // The builtin conversation status enum: `done`, `error` and `cancel` sit at
    // positions 4, 5 and 6 behind the request/item/... variants before them.
    let enum_def = radix_hir::DefId(7);
    let status = MirType::semantic(types.intern(Type::Enum(enum_def)));
    let mut interner = Interner::new();
    let route = interner.intern("runtime:echo");
    let payload = interner.intern("salve");
    // The outbound view the finish admits: applied over the outbound view definition.
    let view = directional_view(&mut types, radix_hir::DefId(2));
    let receiver = MirOperand::Place(MirPlace::local(MirLocalId(1)));
    let program = single_function(FunctionShape {
        params: Vec::new(),
        locals: vec![local(0, handle), local(1, view), local(2, status)],
        temps: Vec::new(),
        statements: vec![
            runtime_call(
                MirIntrinsic::ChannelOpen,
                vec![MirOperand::Constant(MirConstant::String(route))],
                Some(MirPlace::local(MirLocalId(0))),
                handle,
            ),
            runtime_call(
                MirIntrinsic::Channel(MirSermoOp::SendView),
                vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                Some(MirPlace::local(MirLocalId(1))),
                view,
            ),
            runtime_call(
                MirIntrinsic::Channel(MirSermoOp::Send),
                vec![
                    receiver.clone(),
                    MirOperand::Constant(MirConstant::String(payload)),
                ],
                None,
                vacuum,
            ),
            runtime_call(
                MirIntrinsic::Channel(MirSermoOp::Flush),
                vec![receiver.clone()],
                None,
                vacuum,
            ),
            runtime_call(
                MirIntrinsic::Channel(MirSermoOp::Finish),
                vec![receiver],
                Some(MirPlace::local(MirLocalId(2))),
                status,
            ),
        ],
        terminator: MirTerminatorKind::Return(None),
        return_ty: vacuum,
        error_ty: None,
        is_async: false,
        is_generator: false,
    });
    let mut structs = StructMeta::default();
    structs.enum_variants.insert(
        enum_def,
        vec![
            radix_hir::DefId(20),
            radix_hir::DefId(21),
            radix_hir::DefId(22),
            radix_hir::DefId(23),
            radix_hir::DefId(11),
            radix_hir::DefId(12),
            radix_hir::DefId(13),
        ],
    );
    for (variant, name) in [
        (radix_hir::DefId(11), "status.done"),
        (radix_hir::DefId(12), "status.error"),
        (radix_hir::DefId(13), "status.cancel"),
    ] {
        structs.names.insert(variant, name.to_owned());
    }

    let object = emit_program(
        &program,
        &types,
        &interner,
        Some(MirFunctionId(0)),
        ["true", "false", "none", "tuple"].map(str::to_owned),
        &structs,
    )
    .expect("the conversation outbound family lowers");

    for name in [
        "__faber_clif_v1_sermo_send",
        "__faber_clif_v1_sermo_flush",
        "__faber_clif_v1_sermo_finish",
        "__faber_clif_v1_record_new",
    ] {
        let named = object
            .bytes
            .windows(name.len())
            .any(|window| window == name.as_bytes());
        assert!(named, "the object names {name}");
    }
    let status_done = b"status.done";
    assert!(
        object
            .bytes
            .windows(status_done.len())
            .any(|window| window == status_done),
        "finish wraps the terminal as the status enum's variant record"
    );
}

#[test]
fn echo_cursor_break_pulls_only_the_first_available_frame() {
    use std::ffi::c_void;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    #[repr(C)]
    struct StubPresent {
        tag: i32,
        bits: i64,
    }

    static ECHO_PRESENT: StubPresent = StubPresent { tag: 0, bits: 0 };
    static ECHO_OPENED: AtomicBool = AtomicBool::new(false);
    static RECEIVE_CALLS: AtomicUsize = AtomicUsize::new(0);
    static BODY_SENDS: AtomicUsize = AtomicUsize::new(0);

    unsafe extern "C" fn boundary(_: *const c_void) {}
    unsafe extern "C" fn set_tokens(
        _: *const c_void,
        _: *const u8,
        _: i64,
        _: *const u8,
        _: i64,
        _: *const u8,
        _: i64,
        _: *const u8,
        _: i64,
    ) {
    }
    unsafe extern "C" fn open_echo(_: *const c_void, route: *const u8, length: i64) -> i64 {
        let route = usize::try_from(length)
            .ok()
            .map(|length| unsafe { std::slice::from_raw_parts(route, length) });
        ECHO_OPENED.store(route == Some(b"runtime:echo"), Ordering::Relaxed);
        17
    }
    unsafe extern "C" fn receive_echo(_: *const c_void, handle: i64) -> *mut c_void {
        if handle != 17 {
            return std::ptr::null_mut();
        }
        let call = RECEIVE_CALLS.fetch_add(1, Ordering::Relaxed);
        if call < 2 {
            (&raw const ECHO_PRESENT).cast_mut().cast()
        } else {
            std::ptr::null_mut()
        }
    }
    unsafe extern "C" fn record_new(_: *const c_void, _: *const u8, _: i32) -> *mut c_void {
        (&raw const ECHO_PRESENT).cast_mut().cast()
    }
    unsafe extern "C" fn opt_some(_: *const c_void, _: i32, _: i64) -> *mut c_void {
        (&raw const ECHO_PRESENT).cast_mut().cast()
    }
    unsafe extern "C" fn send_echo(_: *const c_void, handle: i64) {
        if handle == 17 {
            BODY_SENDS.fetch_add(1, Ordering::Relaxed);
        }
    }
    unsafe extern "C" fn trap(_: *const c_void, _: *const u8, _: i64) {}

    ECHO_OPENED.store(false, Ordering::Relaxed);
    RECEIVE_CALLS.store(0, Ordering::Relaxed);
    BODY_SENDS.store(0, Ordering::Relaxed);

    let mut types = TypeTable::new();
    let handle = conversation_handle(&mut types);
    let tuus = directional_view(&mut types, radix_hir::DefId(3));
    let meus = directional_view(&mut types, radix_hir::DefId(2));
    let frame_def = radix_hir::DefId(9);
    let frame = MirType::semantic(types.intern(Type::Struct(frame_def)));
    let cursor = MirType::semantic(types.intern(Type::Cursor(frame.semantic_id())));
    let option_frame = MirType::semantic(types.option(frame.semantic_id()));
    let boolean = ty(&types, Primitive::Bool);
    let vacuum = ty(&types, Primitive::Void);
    let mut interner = Interner::new();
    let route = interner.intern("runtime:echo");
    let locals = vec![
        local(0, handle),
        local(1, tuus),
        local(2, meus),
        local(3, cursor),
        local(4, option_frame),
    ];
    let program = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: Vec::new(),
            locals,
            temps: vec![MirTemp {
                id: MirTempId(0),
                ty: boolean,
                span: sample_span(),
            }],
            blocks: vec![
                MirBlock {
                    id: MirBlockId(0),
                    statements: vec![
                        runtime_call(
                            MirIntrinsic::ChannelOpen,
                            vec![MirOperand::Constant(MirConstant::String(route))],
                            Some(MirPlace::local(MirLocalId(0))),
                            handle,
                        ),
                        runtime_call(
                            MirIntrinsic::Channel(MirSermoOp::ReceiveView),
                            vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                            Some(MirPlace::local(MirLocalId(1))),
                            tuus,
                        ),
                        runtime_call(
                            MirIntrinsic::Channel(MirSermoOp::SendView),
                            vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                            Some(MirPlace::local(MirLocalId(2))),
                            meus,
                        ),
                        runtime_call(
                            MirIntrinsic::Channel(MirSermoOp::Cursor { frame: frame_def }),
                            vec![MirOperand::Place(MirPlace::local(MirLocalId(1)))],
                            Some(MirPlace::local(MirLocalId(3))),
                            cursor,
                        ),
                    ],
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Goto(MirBlockId(1)),
                        span: sample_span(),
                    },
                    span: sample_span(),
                },
                MirBlock {
                    id: MirBlockId(1),
                    statements: vec![
                        runtime_call(
                            MirIntrinsic::Channel(MirSermoOp::Receive { frame: frame_def }),
                            vec![MirOperand::Place(MirPlace::local(MirLocalId(1)))],
                            Some(MirPlace::local(MirLocalId(4))),
                            option_frame,
                        ),
                        MirStatement {
                            kind: MirStatementKind::Assign {
                                place: MirPlace::temp(MirTempId(0)),
                                value: MirValue {
                                    id: MirValueId(0),
                                    kind: MirValueKind::Option(MirOptionOp::IsNotNil(
                                        MirOperand::Place(MirPlace::local(MirLocalId(4))),
                                    )),
                                    ty: boolean,
                                    span: sample_span(),
                                },
                            },
                            span: sample_span(),
                        },
                    ],
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Branch {
                            condition: MirOperand::Temp(MirTempId(0)),
                            then_block: MirBlockId(2),
                            else_block: MirBlockId(3),
                        },
                        span: sample_span(),
                    },
                    span: sample_span(),
                },
                MirBlock {
                    id: MirBlockId(2),
                    statements: vec![runtime_call(
                        MirIntrinsic::Channel(MirSermoOp::Send),
                        vec![
                            MirOperand::Place(MirPlace::local(MirLocalId(2))),
                            MirOperand::Constant(MirConstant::Unit),
                        ],
                        None,
                        vacuum,
                    )],
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Goto(MirBlockId(3)),
                        span: sample_span(),
                    },
                    span: sample_span(),
                },
                MirBlock {
                    id: MirBlockId(3),
                    statements: Vec::new(),
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Return(None),
                        span: sample_span(),
                    },
                    span: sample_span(),
                },
            ],
            return_ty: vacuum,
            error_ty: None,
            is_async: false,
            is_generator: false,
            shader_stage: None,
            span: sample_span(),
        }],
    };
    let mut structs = StructMeta::default();
    structs.names.insert(frame_def, "frame".to_owned());
    structs.order.insert(frame_def, Vec::new());
    let input = ProgramInput {
        structs: &structs,
        program: &program,
        types: &types,
        interner: &interner,
        entry: Some(MirFunctionId(0)),
        tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
        cli_help: None,
        device: None,
    };
    let runtime = [
        (crate::abi::SET_DISPLAY_TOKENS.name, set_tokens as *const u8),
        (crate::abi::CALL_ENTER.name, boundary as *const u8),
        (crate::abi::CALL_LEAVE.name, boundary as *const u8),
        (crate::abi::SERMO_OPEN.name, open_echo as *const u8),
        (crate::abi::SERMO_RECEIVE.name, receive_echo as *const u8),
        (crate::abi::SERMO_SEND.name, send_echo as *const u8),
        (crate::abi::RECORD_NEW.name, record_new as *const u8),
        (crate::abi::OPT_SOME.name, opt_some as *const u8),
        (crate::abi::TRAP.name, trap as *const u8),
    ];
    let jit = crate::lower::lower_program_jit(&input, &runtime).expect("echo cursor MIR lowers");
    // SAFETY: every runtime entry used here is a local stub with the declared ABI, and it only
    // observes atomics or the live MIR image during this invocation.
    assert_eq!(unsafe { (jit.incipit())(std::ptr::null()) }, 0);
    assert!(
        ECHO_OPENED.load(Ordering::Relaxed),
        "the conversation route is runtime:echo"
    );
    assert_eq!(
        BODY_SENDS.load(Ordering::Relaxed),
        1,
        "the first received frame enters the loop body"
    );
    assert_eq!(
        RECEIVE_CALLS.load(Ordering::Relaxed),
        1,
        "break leaves before the next pull, although another echo frame is available"
    );
}

#[test]
fn conversation_receive_builds_the_resolved_typed_frame() {
    let mut types = TypeTable::new();
    let handle = conversation_handle(&mut types);
    let vacuum = ty(&types, Primitive::Void);
    let text = ty(&types, Primitive::String);
    let number = ty(&types, Primitive::Int);
    let optional_text = MirType::semantic(types.option(text.semantic_id()));
    let optional_number = MirType::semantic(types.option(number.semantic_id()));
    let frame_def = radix_hir::DefId(9);
    let status_def = radix_hir::DefId(7);
    let mut interner = Interner::new();
    let type_param = interner.intern("T");
    let frame_base = types.intern(Type::Struct(frame_def));
    let frame_param = types.intern(Type::Param(type_param));
    let frame_type = types.intern(Type::Applied(
        frame_base,
        vec![radix_types::AppliedArg::Type(text.semantic_id())],
    ));
    let optional_frame = MirType::semantic(types.option(frame_type));
    let view = directional_view(&mut types, radix_hir::DefId(3));
    let route = interner.intern("runtime:echo");
    let fields = [
        ("data", MirType::semantic(frame_param)),
        ("call", text),
        ("parent_id", text),
        (
            "status",
            MirType::semantic(types.intern(Type::Enum(status_def))),
        ),
        ("id", optional_text),
        ("created_ms", optional_number),
        ("from", optional_text),
        ("trace", optional_text),
    ];
    let order = fields
        .iter()
        .map(|(name, _)| interner.intern(name))
        .collect::<Vec<_>>();
    let field_types = fields
        .iter()
        .map(|(name, ty)| (interner.intern(name), *ty))
        .collect::<handroll::FxHashMap<_, _>>();
    let program = single_function(FunctionShape {
        params: Vec::new(),
        locals: vec![local(0, handle), local(1, view), local(2, optional_frame)],
        temps: Vec::new(),
        statements: vec![
            runtime_call(
                MirIntrinsic::ChannelOpen,
                vec![MirOperand::Constant(MirConstant::String(route))],
                Some(MirPlace::local(MirLocalId(0))),
                handle,
            ),
            runtime_call(
                MirIntrinsic::Channel(MirSermoOp::ReceiveView),
                vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                Some(MirPlace::local(MirLocalId(1))),
                view,
            ),
            runtime_call(
                MirIntrinsic::Channel(MirSermoOp::Receive { frame: frame_def }),
                vec![MirOperand::Place(MirPlace::local(MirLocalId(1)))],
                Some(MirPlace::local(MirLocalId(2))),
                optional_frame,
            ),
        ],
        terminator: MirTerminatorKind::Return(None),
        return_ty: vacuum,
        error_ty: None,
        is_async: false,
        is_generator: false,
    });
    let mut structs = StructMeta::default();
    structs.order.insert(frame_def, order);
    structs.fields.insert(frame_def, field_types);
    structs.type_params.insert(frame_def, vec![type_param]);
    structs.names.insert(frame_def, "frame".to_owned());
    structs.enum_variants.insert(
        status_def,
        vec![
            radix_hir::DefId(20),
            radix_hir::DefId(21),
            radix_hir::DefId(22),
        ],
    );
    structs
        .names
        .insert(radix_hir::DefId(21), "status.item".to_owned());

    let object = emit_program(
        &program,
        &types,
        &interner,
        Some(MirFunctionId(0)),
        ["true", "false", "none", "tuple"].map(str::to_owned),
        &structs,
    )
    .expect("the typed inbound frame lowers");
    for name in [
        "__faber_clif_v1_sermo_receive",
        "__faber_clif_v1_sermo_route",
        "__faber_clif_v1_sermo_id",
        "__faber_clif_v1_record_set",
        "__faber_clif_v1_opt_some",
    ] {
        assert!(
            object
                .bytes
                .windows(name.len())
                .any(|window| window == name.as_bytes()),
            "the object names {name}"
        );
    }
}

/// The scrinium envelope's nihil-union fields lower as optionals, the same representation
/// `Option(T)` fields take, so the receive fill stores them as the box's null.
#[test]
fn conversation_receive_lowers_nihil_union_envelope_fields() {
    let mut types = TypeTable::new();
    let handle = conversation_handle(&mut types);
    let vacuum = ty(&types, Primitive::Void);
    let text = ty(&types, Primitive::String);
    let number = ty(&types, Primitive::Int);
    let nihil = MirType::semantic(types.primitive(Primitive::None));
    let value = ty(&types, Primitive::Value);
    let text_nihil =
        MirType::semantic(types.intern(Type::Union(vec![text.semantic_id(), nihil.semantic_id()])));
    let value_nihil = MirType::semantic(
        types.intern(Type::Union(vec![value.semantic_id(), nihil.semantic_id()])),
    );
    let optional_text = MirType::semantic(types.option(text.semantic_id()));
    let optional_number = MirType::semantic(types.option(number.semantic_id()));
    let frame_def = radix_hir::DefId(9);
    let status_def = radix_hir::DefId(7);
    let mut interner = Interner::new();
    let type_param = interner.intern("T");
    let frame_base = types.intern(Type::Struct(frame_def));
    let frame_param = types.intern(Type::Param(type_param));
    let frame_type = types.intern(Type::Applied(
        frame_base,
        vec![radix_types::AppliedArg::Type(text.semantic_id())],
    ));
    let optional_frame = MirType::semantic(types.option(frame_type));
    let view = directional_view(&mut types, radix_hir::DefId(3));
    let route = interner.intern("runtime:echo");
    let fields = [
        ("data", MirType::semantic(frame_param)),
        ("call", text),
        ("parent_id", text_nihil),
        (
            "status",
            MirType::semantic(types.intern(Type::Enum(status_def))),
        ),
        ("id", optional_text),
        ("created_ms", optional_number),
        ("from", text_nihil),
        ("trace", value_nihil),
    ];
    let order = fields
        .iter()
        .map(|(name, _)| interner.intern(name))
        .collect::<Vec<_>>();
    let field_types = fields
        .iter()
        .map(|(name, ty)| (interner.intern(name), *ty))
        .collect::<handroll::FxHashMap<_, _>>();
    let program = single_function(FunctionShape {
        params: Vec::new(),
        locals: vec![local(0, handle), local(1, view), local(2, optional_frame)],
        temps: Vec::new(),
        statements: vec![
            runtime_call(
                MirIntrinsic::ChannelOpen,
                vec![MirOperand::Constant(MirConstant::String(route))],
                Some(MirPlace::local(MirLocalId(0))),
                handle,
            ),
            runtime_call(
                MirIntrinsic::Channel(MirSermoOp::ReceiveView),
                vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                Some(MirPlace::local(MirLocalId(1))),
                view,
            ),
            runtime_call(
                MirIntrinsic::Channel(MirSermoOp::Receive { frame: frame_def }),
                vec![MirOperand::Place(MirPlace::local(MirLocalId(1)))],
                Some(MirPlace::local(MirLocalId(2))),
                optional_frame,
            ),
        ],
        terminator: MirTerminatorKind::Return(None),
        return_ty: vacuum,
        error_ty: None,
        is_async: false,
        is_generator: false,
    });
    let mut structs = StructMeta::default();
    structs.order.insert(frame_def, order);
    structs.fields.insert(frame_def, field_types);
    structs.type_params.insert(frame_def, vec![type_param]);
    structs.names.insert(frame_def, "frame".to_owned());
    structs.enum_variants.insert(
        status_def,
        vec![
            radix_hir::DefId(20),
            radix_hir::DefId(21),
            radix_hir::DefId(22),
        ],
    );
    structs
        .names
        .insert(radix_hir::DefId(21), "status.item".to_owned());

    let object = emit_program(
        &program,
        &types,
        &interner,
        Some(MirFunctionId(0)),
        ["true", "false", "none", "tuple"].map(str::to_owned),
        &structs,
    )
    .expect("the nihil-union envelope fields lower as optionals");
    for name in [
        "__faber_clif_v1_sermo_receive",
        "__faber_clif_v1_record_set",
    ] {
        assert!(
            object
                .bytes
                .windows(name.len())
                .any(|window| window == name.as_bytes()),
            "the object names {name}"
        );
    }
}

/// The inbound view uses the same finish lowering and terminal representation as the outbound view.
#[test]
fn conversation_inbound_finish_lowers_with_the_shared_finish_rule() {
    let mut types = TypeTable::new();
    let handle = conversation_handle(&mut types);
    let vacuum = ty(&types, Primitive::Void);
    let status = MirType::semantic(types.intern(Type::Enum(radix_hir::DefId(7))));
    let view = directional_view(&mut types, radix_hir::DefId(3));
    let mut interner = Interner::new();
    let route = interner.intern("runtime:echo");
    let program = single_function(FunctionShape {
        params: Vec::new(),
        locals: vec![local(0, handle), local(1, view), local(2, status)],
        temps: Vec::new(),
        statements: vec![
            runtime_call(
                MirIntrinsic::ChannelOpen,
                vec![MirOperand::Constant(MirConstant::String(route))],
                Some(MirPlace::local(MirLocalId(0))),
                handle,
            ),
            runtime_call(
                MirIntrinsic::Channel(MirSermoOp::ReceiveView),
                vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                Some(MirPlace::local(MirLocalId(1))),
                view,
            ),
            runtime_call(
                MirIntrinsic::Channel(MirSermoOp::Finish),
                vec![MirOperand::Place(MirPlace::local(MirLocalId(1)))],
                Some(MirPlace::local(MirLocalId(2))),
                status,
            ),
        ],
        terminator: MirTerminatorKind::Return(None),
        return_ty: vacuum,
        error_ty: None,
        is_async: false,
        is_generator: false,
    });

    let mut structs = StructMeta::default();
    structs.enum_variants.insert(
        radix_hir::DefId(7),
        vec![
            radix_hir::DefId(20),
            radix_hir::DefId(21),
            radix_hir::DefId(22),
            radix_hir::DefId(23),
            radix_hir::DefId(11),
            radix_hir::DefId(12),
            radix_hir::DefId(13),
        ],
    );
    for (variant, name) in [
        (radix_hir::DefId(11), "status.done"),
        (radix_hir::DefId(12), "status.error"),
        (radix_hir::DefId(13), "status.cancel"),
    ] {
        structs.names.insert(variant, name.to_owned());
    }
    let object = emit_program(
        &program,
        &types,
        &interner,
        Some(MirFunctionId(0)),
        ["true", "false", "none", "tuple"].map(str::to_owned),
        &structs,
    )
    .expect("the inbound finish uses the common finish lowering");
    let finish_name = b"__faber_clif_v1_sermo_finish";
    assert!(
        object
            .bytes
            .windows(finish_name.len())
            .any(|window| window == finish_name)
    );
}

/// The 8.1 program plus a materializing conversion out of the handle.
fn open_then_convert(target: Primitive) -> (MirProgram, TypeTable, Interner) {
    let mut types = TypeTable::new();
    let handle = conversation_handle(&mut types);
    let vacuum = ty(&types, Primitive::Void);
    let target_ty = ty(&types, target);
    let mut interner = Interner::new();
    let route = interner.intern("tempus:monotonicum");
    let program = single_function(FunctionShape {
        params: Vec::new(),
        locals: vec![local(0, handle), local(1, target_ty)],
        temps: Vec::new(),
        statements: vec![
            runtime_call(
                MirIntrinsic::ChannelOpen,
                vec![MirOperand::Constant(MirConstant::String(route))],
                Some(MirPlace::local(MirLocalId(0))),
                handle,
            ),
            runtime_call(
                MirIntrinsic::ChannelSetOpener,
                vec![
                    MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    MirOperand::Constant(MirConstant::Int(0)),
                ],
                None,
                vacuum,
            ),
            runtime_call(
                MirIntrinsic::Convert(MirConversion {
                    store: None,
                    flavor: MirConversionFlavor::Runtime,
                    source_ty: handle,
                    target_ty,
                    params: Vec::new(),
                    recovery: Some(MirOperand::Constant(MirConstant::Int(0))),
                    recovery_block: None,
                    struct_defaults: Vec::new(),
                }),
                vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                Some(MirPlace::local(MirLocalId(1))),
                target_ty,
            ),
        ],
        terminator: MirTerminatorKind::Return(None),
        return_ty: vacuum,
        error_ty: None,
        is_async: false,
        is_generator: false,
    });
    (program, types, interner)
}

#[test]
fn conversation_lower_value_opener_emits_the_tagged_set_opener() {
    let mut types = TypeTable::new();
    let handle = conversation_handle(&mut types);
    let number = ty(&types, Primitive::Int);
    let value = ty(&types, Primitive::Value);
    let vacuum = ty(&types, Primitive::Void);
    let mut interner = Interner::new();
    let route = interner.intern("tempus:dormiet");
    let program = single_function(FunctionShape {
        params: Vec::new(),
        locals: vec![local(0, handle)],
        temps: vec![MirTemp {
            id: MirTempId(0),
            ty: value,
            span: sample_span(),
        }],
        statements: vec![
            runtime_call(
                MirIntrinsic::ChannelOpen,
                vec![MirOperand::Constant(MirConstant::String(route))],
                Some(MirPlace::local(MirLocalId(0))),
                handle,
            ),
            runtime_call(
                MirIntrinsic::Convert(MirConversion {
                    store: None,
                    flavor: MirConversionFlavor::Runtime,
                    source_ty: number,
                    target_ty: value,
                    params: Vec::new(),
                    recovery: None,
                    recovery_block: None,
                    struct_defaults: Vec::new(),
                }),
                vec![MirOperand::Constant(MirConstant::Int(7))],
                Some(MirPlace::temp(MirTempId(0))),
                value,
            ),
            runtime_call(
                MirIntrinsic::ChannelSetOpener,
                vec![
                    MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    MirOperand::Temp(MirTempId(0)),
                ],
                None,
                vacuum,
            ),
        ],
        terminator: MirTerminatorKind::Return(None),
        return_ty: vacuum,
        error_ty: None,
        is_async: false,
        is_generator: false,
    });
    let object = emit_program(
        &program,
        &types,
        &interner,
        Some(MirFunctionId(0)),
        ["true", "false", "none", "tuple"].map(str::to_owned),
        &StructMeta::default(),
    )
    .expect("the boxed valor opener lowers");

    let valor_name = b"__faber_clif_v1_sermo_set_opener_valor";
    let named = object
        .bytes
        .windows(valor_name.len())
        .any(|window| window == valor_name);
    assert!(named, "the object names the tagged set-opener call");
    let i64_name = b"__faber_clif_v1_sermo_set_opener_i64";
    let untagged = object
        .bytes
        .windows(i64_name.len())
        .any(|window| window == i64_name);
    assert!(!untagged, "the object names no untagged set-opener call");
}

#[test]
fn conversation_lower_byte_list_opener_uses_the_byte_specific_set_opener() {
    // A positional frame of small integers and a `lista<b8>` payload box into
    // the same tagged cells, so only the conversion's static source type can
    // tell them apart. The byte list takes the byte-specific set-opener; a
    // number list stays on the positional crossing.
    let mut types = TypeTable::new();
    let handle = conversation_handle(&mut types);
    let number = ty(&types, Primitive::Int);
    let byte = MirType::semantic(types.bits(BitsWidth::B8));
    let bytes = MirType::semantic(types.array(byte.semantic_id()));
    let numbers = MirType::semantic(types.array(number.semantic_id()));
    let value = ty(&types, Primitive::Value);
    let vacuum = ty(&types, Primitive::Void);
    let mut interner = Interner::new();
    let route = interner.intern("consolum:funde");
    let shape = |source: MirType| {
        single_function(FunctionShape {
            params: Vec::new(),
            locals: vec![local(0, handle), local(1, source)],
            temps: vec![MirTemp {
                id: MirTempId(0),
                ty: value,
                span: sample_span(),
            }],
            statements: vec![
                runtime_call(
                    MirIntrinsic::ChannelOpen,
                    vec![MirOperand::Constant(MirConstant::String(route))],
                    Some(MirPlace::local(MirLocalId(0))),
                    handle,
                ),
                runtime_call(
                    MirIntrinsic::Convert(MirConversion {
                        store: None,
                        flavor: MirConversionFlavor::Runtime,
                        source_ty: source,
                        target_ty: value,
                        params: Vec::new(),
                        recovery: None,
                        recovery_block: None,
                        struct_defaults: Vec::new(),
                    }),
                    vec![MirOperand::Place(MirPlace::local(MirLocalId(1)))],
                    Some(MirPlace::temp(MirTempId(0))),
                    value,
                ),
                runtime_call(
                    MirIntrinsic::ChannelSetOpener,
                    vec![
                        MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        MirOperand::Temp(MirTempId(0)),
                    ],
                    None,
                    vacuum,
                ),
            ],
            terminator: MirTerminatorKind::Return(None),
            return_ty: vacuum,
            error_ty: None,
            is_async: false,
            is_generator: false,
        })
    };
    let emit = |program: &MirProgram| {
        emit_program(
            program,
            &types,
            &interner,
            Some(MirFunctionId(0)),
            ["true", "false", "none", "tuple"].map(str::to_owned),
            &StructMeta::default(),
        )
        .expect("the boxed list opener lowers")
    };
    let names = |object: &crate::ClifObject, name: &str| {
        object
            .bytes
            .windows(name.len())
            .any(|window| window == name.as_bytes())
    };
    let bytes_object = emit(&shape(bytes));
    assert!(
        names(&bytes_object, "__faber_clif_v1_sermo_set_opener_bytes"),
        "a lista<b8> opener names the byte-specific set-opener"
    );
    assert!(
        !names(&bytes_object, "__faber_clif_v1_sermo_set_opener_valor"),
        "a lista<b8> opener does not use the positional valor set-opener"
    );
    let numbers_object = emit(&shape(numbers));
    assert!(
        names(&numbers_object, "__faber_clif_v1_sermo_set_opener_valor"),
        "a number-list opener keeps the positional crossing"
    );
    assert!(
        !names(&numbers_object, "__faber_clif_v1_sermo_set_opener_bytes"),
        "a number-list opener is not a byte payload"
    );
}

#[test]
fn conversation_lower_identity_value_opener_boxes_the_scalar() {
    // A leaf opener is typed `value` in HIR while the operand keeps its
    // own scalar representation, so the conversion is an identity at the
    // type table. The lowering boxes what the operand carries instead of
    // copying a box that is not there.
    let mut types = TypeTable::new();
    let handle = conversation_handle(&mut types);
    let number = ty(&types, Primitive::Int);
    let value = ty(&types, Primitive::Value);
    let vacuum = ty(&types, Primitive::Void);
    let mut interner = Interner::new();
    let route = interner.intern("tempus:dormiet");
    let program = single_function(FunctionShape {
        params: Vec::new(),
        locals: vec![local(0, handle), local(1, number)],
        temps: vec![MirTemp {
            id: MirTempId(0),
            ty: value,
            span: sample_span(),
        }],
        statements: vec![
            runtime_call(
                MirIntrinsic::ChannelOpen,
                vec![MirOperand::Constant(MirConstant::String(route))],
                Some(MirPlace::local(MirLocalId(0))),
                handle,
            ),
            runtime_call(
                MirIntrinsic::Convert(MirConversion {
                    store: None,
                    flavor: MirConversionFlavor::Runtime,
                    source_ty: value,
                    target_ty: value,
                    params: Vec::new(),
                    recovery: None,
                    recovery_block: None,
                    struct_defaults: Vec::new(),
                }),
                vec![MirOperand::Place(MirPlace::local(MirLocalId(1)))],
                Some(MirPlace::temp(MirTempId(0))),
                value,
            ),
            runtime_call(
                MirIntrinsic::ChannelSetOpener,
                vec![
                    MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    MirOperand::Temp(MirTempId(0)),
                ],
                None,
                vacuum,
            ),
        ],
        terminator: MirTerminatorKind::Return(None),
        return_ty: vacuum,
        error_ty: None,
        is_async: false,
        is_generator: false,
    });
    let object = emit_program(
        &program,
        &types,
        &interner,
        Some(MirFunctionId(0)),
        ["true", "false", "none", "tuple"].map(str::to_owned),
        &StructMeta::default(),
    )
    .expect("the identity valor opener boxes and lowers");

    for name in [
        "__faber_clif_v1_dyn_box",
        "__faber_clif_v1_sermo_set_opener_valor",
    ] {
        let named = object
            .bytes
            .windows(name.len())
            .any(|window| window == name.as_bytes());
        assert!(named, "the object names {name}");
    }
}

/// A nihil box unboxed into a map uses the runtime's null-safe scalar-map decoder, which returns
/// a null handle for absent input instead of unwrapping the open-data payload.
#[test]
fn conversation_lower_nil_value_to_map_unbox_uses_null_safe_map_decode() {
    let mut types = TypeTable::new();
    let value = ty(&types, Primitive::Value);
    let text = types.primitive(Primitive::String);
    let map = MirType::semantic(types.map(text, text));
    let program = single_function(FunctionShape {
        params: Vec::new(),
        locals: vec![local(0, value), local(1, map)],
        temps: Vec::new(),
        statements: vec![
            MirStatement {
                kind: MirStatementKind::Assign {
                    place: MirPlace::local(MirLocalId(0)),
                    value: MirValue {
                        id: MirValueId(0),
                        kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Nil)),
                        ty: value,
                        span: sample_span(),
                    },
                },
                span: sample_span(),
            },
            runtime_call(
                MirIntrinsic::Convert(MirConversion {
                    store: None,
                    flavor: MirConversionFlavor::Runtime,
                    source_ty: value,
                    target_ty: map,
                    params: Vec::new(),
                    recovery: None,
                    recovery_block: None,
                    struct_defaults: Vec::new(),
                }),
                vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                Some(MirPlace::local(MirLocalId(1))),
                map,
            ),
        ],
        terminator: MirTerminatorKind::Return(None),
        return_ty: ty(&types, Primitive::Void),
        error_ty: None,
        is_async: false,
        is_generator: false,
    });
    let interner = Interner::new();
    let object = emit_program(
        &program,
        &types,
        &interner,
        Some(MirFunctionId(0)),
        ["true", "false", "none", "tuple"].map(str::to_owned),
        &StructMeta::default(),
    )
    .expect("the nihil valor-to-map unbox lowers");

    let name = b"__faber_clif_v1_dyn_scalar_map";
    let named = object
        .bytes
        .windows(name.len())
        .any(|window| window == name);
    assert!(named, "the object names the null-safe scalar map decoder");
}

#[test]
fn bounded_conversation_string_list_materialization_checks_capacity() {
    let mut types = TypeTable::new();
    let handle = conversation_handle(&mut types);
    let vacuum = ty(&types, Primitive::Void);
    let text = types.primitive(Primitive::String);
    let capacity = types.intern_index(radix_types::IndexExpr::Literal(1));
    let bounded = MirType::semantic(types.bounded_array(text, capacity));
    let mut interner = Interner::new();
    let route = interner.intern("solum:carpe");
    let program = single_function(FunctionShape {
        params: Vec::new(),
        locals: vec![local(0, handle), local(1, bounded)],
        temps: Vec::new(),
        statements: vec![
            runtime_call(
                MirIntrinsic::ChannelOpen,
                vec![MirOperand::Constant(MirConstant::String(route))],
                Some(MirPlace::local(MirLocalId(0))),
                handle,
            ),
            runtime_call(
                MirIntrinsic::Convert(MirConversion {
                    store: None,
                    flavor: MirConversionFlavor::Runtime,
                    source_ty: handle,
                    target_ty: bounded,
                    params: Vec::new(),
                    recovery: None,
                    recovery_block: None,
                    struct_defaults: Vec::new(),
                }),
                vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                Some(MirPlace::local(MirLocalId(1))),
                bounded,
            ),
        ],
        terminator: MirTerminatorKind::Return(None),
        return_ty: vacuum,
        error_ty: None,
        is_async: false,
        is_generator: false,
    });
    let object = emit_program(
        &program,
        &types,
        &interner,
        Some(MirFunctionId(0)),
        ["true", "false", "none", "tuple"].map(str::to_owned),
        &StructMeta::default(),
    )
    .expect("bounded string-list materialization lowers");

    for name in [
        "__faber_clif_v1_sermo_materialize_strs",
        "__faber_clif_v1_list_len",
        "__faber_clif_v1_trap",
    ] {
        assert!(
            object
                .bytes
                .windows(name.len())
                .any(|window| window == name.as_bytes()),
            "bounded materialization must name {name}"
        );
    }
}

#[test]
fn conversation_region_recovery_checks_faults_for_every_reply_kind() {
    let mut types = TypeTable::new();
    let text = types.primitive(Primitive::String);
    let bits = types.bits(BitsWidth::B8);
    let reply_types = [
        (
            ty(&types, Primitive::Int),
            "__faber_clif_v1_sermo_materialize_i64",
        ),
        (
            ty(&types, Primitive::Float),
            "__faber_clif_v1_sermo_materialize_f64",
        ),
        (
            ty(&types, Primitive::Bool),
            "__faber_clif_v1_sermo_materialize_i8",
        ),
        (
            ty(&types, Primitive::String),
            "__faber_clif_v1_sermo_materialize_text",
        ),
        (
            MirType::semantic(types.array(bits)),
            "__faber_clif_v1_sermo_materialize_bytes",
        ),
        (
            MirType::semantic(types.array(text)),
            "__faber_clif_v1_sermo_materialize_strs",
        ),
        (
            ty(&types, Primitive::Value),
            "__faber_clif_v1_sermo_materialize_valor",
        ),
        (
            ty(&types, Primitive::Instant),
            "__faber_clif_v1_sermo_materialize_i64",
        ),
    ];
    for (target_ty, materialize) in reply_types {
        let (program, types, interner) = region_recovery_program(target_ty, types.clone());
        let object = emit_program(
            &program,
            &types,
            &interner,
            Some(MirFunctionId(0)),
            ["true", "false", "none", "tuple"].map(str::to_owned),
            &StructMeta::default(),
        )
        .expect("a region-form sermo recovery lowers");
        for symbol in [materialize, "__faber_clif_v1_sermo_failed"] {
            assert!(
                object
                    .bytes
                    .windows(symbol.len())
                    .any(|window| window == symbol.as_bytes()),
                "the object names {symbol} for target {target_ty:?}"
            );
        }
    }
}

fn region_recovery_program(
    target_ty: MirType,
    mut types: TypeTable,
) -> (MirProgram, TypeTable, Interner) {
    let handle = conversation_handle(&mut types);
    let vacuum = ty(&types, Primitive::Void);
    let mut interner = Interner::new();
    let route = interner.intern("tempus:monotonicum");
    let temp = MirTemp {
        id: MirTempId(0),
        ty: target_ty,
        span: sample_span(),
    };
    let fallback = MirValue {
        id: MirValueId(0),
        kind: MirValueKind::Operand(MirOperand::Place(MirPlace::local(MirLocalId(1)))),
        ty: target_ty,
        span: sample_span(),
    };
    let program = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: Vec::new(),
            locals: vec![local(0, handle), local(1, target_ty)],
            temps: vec![temp],
            blocks: vec![
                MirBlock {
                    id: MirBlockId(0),
                    statements: vec![
                        runtime_call(
                            MirIntrinsic::ChannelOpen,
                            vec![MirOperand::Constant(MirConstant::String(route))],
                            Some(MirPlace::local(MirLocalId(0))),
                            handle,
                        ),
                        runtime_call(
                            MirIntrinsic::ChannelSetOpener,
                            vec![
                                MirOperand::Place(MirPlace::local(MirLocalId(0))),
                                MirOperand::Constant(MirConstant::Int(0)),
                            ],
                            None,
                            vacuum,
                        ),
                        runtime_call(
                            MirIntrinsic::Convert(MirConversion {
                                store: None,
                                flavor: MirConversionFlavor::Runtime,
                                source_ty: handle,
                                target_ty,
                                params: Vec::new(),
                                recovery: Some(MirOperand::Temp(MirTempId(0))),
                                recovery_block: None,
                                struct_defaults: Vec::new(),
                            }),
                            vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                            Some(MirPlace::temp(MirTempId(0))),
                            target_ty,
                        ),
                    ],
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Goto(MirBlockId(2)),
                        span: sample_span(),
                    },
                    span: sample_span(),
                },
                MirBlock {
                    id: MirBlockId(1),
                    statements: vec![MirStatement {
                        kind: MirStatementKind::Assign {
                            place: MirPlace::temp(MirTempId(0)),
                            value: fallback,
                        },
                        span: sample_span(),
                    }],
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Goto(MirBlockId(2)),
                        span: sample_span(),
                    },
                    span: sample_span(),
                },
                MirBlock {
                    id: MirBlockId(2),
                    statements: Vec::new(),
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Return(None),
                        span: sample_span(),
                    },
                    span: sample_span(),
                },
            ],
            return_ty: vacuum,
            error_ty: None,
            is_async: false,
            is_generator: false,
            shader_stage: None,
            span: sample_span(),
        }],
    };
    (program, types, interner)
}

#[test]
fn conversation_lower_scalar_materialization_emits_the_leaf_call() {
    let (program, types, interner) = open_then_convert(Primitive::Int);
    let object = emit_program(
        &program,
        &types,
        &interner,
        Some(MirFunctionId(0)),
        ["true", "false", "none", "tuple"].map(str::to_owned),
        &StructMeta::default(),
    )
    .expect("the sync scalar materialization lowers");

    let name = b"__faber_clif_v1_sermo_materialize_i64";
    let named = object
        .bytes
        .windows(name.len())
        .any(|window| window == name);
    assert!(named, "the object names the materialize call");
}

#[test]
fn conversation_lower_unit_materialization_emits_the_drain_call() {
    let (program, types, interner) = open_then_convert(Primitive::Void);
    let object = emit_program(
        &program,
        &types,
        &interner,
        Some(MirFunctionId(0)),
        ["true", "false", "none", "tuple"].map(str::to_owned),
        &StructMeta::default(),
    )
    .expect("the sync unit materialization lowers");

    let name = b"__faber_clif_v1_sermo_drain";
    let named = object
        .bytes
        .windows(name.len())
        .any(|window| window == name);
    assert!(named, "the object names the drain call");
}

#[test]
fn conversation_lower_release_storage_marker_emits_no_runtime_call() {
    let mut types = TypeTable::new();
    let handle = conversation_handle(&mut types);
    let vacuum = ty(&types, Primitive::Void);
    let program = single_function(FunctionShape {
        params: Vec::new(),
        locals: vec![local(0, handle)],
        temps: Vec::new(),
        statements: vec![runtime_call(
            MirIntrinsic::Channel(MirSermoOp::ReleaseStorage),
            vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
            None,
            vacuum,
        )],
        terminator: MirTerminatorKind::Return(None),
        return_ty: vacuum,
        error_ty: None,
        is_async: false,
        is_generator: false,
    });
    let object = emit_program(
        &program,
        &types,
        &Interner::new(),
        Some(MirFunctionId(0)),
        ["true", "false", "none", "tuple"].map(str::to_owned),
        &StructMeta::default(),
    )
    .expect("storage marker lowers");
    assert!(
        !object
            .bytes
            .windows(b"release_storage".len())
            .any(|window| { window == b"release_storage" })
    );
}

#[test]
fn conversation_lower_void_materialization_needs_no_destination() {
    // The unit conversation is consumed for effects, so the drain
    // statement carries no destination in the MIR the package lowering
    // produces.
    let mut types = TypeTable::new();
    let handle = conversation_handle(&mut types);
    let vacuum = ty(&types, Primitive::Void);
    let mut interner = Interner::new();
    let route = interner.intern("tempus:dormiet");
    let program = single_function(FunctionShape {
        params: Vec::new(),
        locals: vec![local(0, handle)],
        temps: Vec::new(),
        statements: vec![
            runtime_call(
                MirIntrinsic::ChannelOpen,
                vec![MirOperand::Constant(MirConstant::String(route))],
                Some(MirPlace::local(MirLocalId(0))),
                handle,
            ),
            runtime_call(
                MirIntrinsic::Convert(MirConversion {
                    store: None,
                    flavor: MirConversionFlavor::Runtime,
                    source_ty: handle,
                    target_ty: vacuum,
                    params: Vec::new(),
                    recovery: None,
                    recovery_block: None,
                    struct_defaults: Vec::new(),
                }),
                vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                None,
                vacuum,
            ),
        ],
        terminator: MirTerminatorKind::Return(None),
        return_ty: vacuum,
        error_ty: None,
        is_async: false,
        is_generator: false,
    });
    let object = emit_program(
        &program,
        &types,
        &interner,
        Some(MirFunctionId(0)),
        ["true", "false", "none", "tuple"].map(str::to_owned),
        &StructMeta::default(),
    )
    .expect("a destination-less drain lowers");

    let name = b"__faber_clif_v1_sermo_drain";
    let named = object
        .bytes
        .windows(name.len())
        .any(|window| window == name);
    assert!(named, "the object names the drain call");
}

#[test]
fn conversation_lower_instant_materialization_emits_from_epoch() {
    let (program, types, interner) = open_then_convert(Primitive::Instant);
    let object = emit_program(
        &program,
        &types,
        &interner,
        Some(MirFunctionId(0)),
        ["true", "false", "none", "tuple"].map(str::to_owned),
        &StructMeta::default(),
    )
    .expect("the sync instant materialization lowers");

    for name in [
        "__faber_clif_v1_sermo_materialize_i64",
        "__faber_clif_v1_ins_from_epoch",
    ] {
        let named = object
            .bytes
            .windows(name.len())
            .any(|window| window == name.as_bytes());
        assert!(named, "the object names {name}");
    }
}

#[test]
fn format_string_newline_escape_emits_a_real_newline() {
    let types = TypeTable::new();
    let text = ty(&types, Primitive::String);
    let mut interner = Interner::new();
    let template = interner.intern(r"x,§\ny");
    let slot = interner.intern("slot");
    let program = single_function(FunctionShape {
        params: Vec::new(),
        locals: vec![local(0, text)],
        temps: Vec::new(),
        statements: vec![runtime_call(
            MirIntrinsic::FormatString { template },
            vec![MirOperand::Constant(MirConstant::String(slot))],
            Some(MirPlace::local(MirLocalId(0))),
            text,
        )],
        terminator: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
            MirLocalId(0),
        )))),
        return_ty: text,
        error_ty: None,
        is_async: false,
        is_generator: false,
    });
    let object = emit_program(
        &program,
        &types,
        &interner,
        Some(MirFunctionId(0)),
        ["true", "false", "none", "tuple"].map(str::to_owned),
        &StructMeta::default(),
    )
    .expect("format string lowers");

    assert!(
        object.bytes.windows(2).any(|window| window == b"\ny"),
        "the emitted literal contains a newline before y"
    );
    assert!(
        !object.bytes.windows(3).any(|window| window == b"\\ny"),
        "the emitted literal does not retain the backslash-n escape"
    );
}

#[test]
fn format_string_joins_pieces_with_one_runtime_call() {
    let types = TypeTable::new();
    let text = ty(&types, Primitive::String);
    let mut interner = Interner::new();
    let template = interner.intern(r"a§b§c");
    let left = interner.intern("salve");
    let right = interner.intern("vale");
    let slot = interner.intern("slot");
    let program = single_function(FunctionShape {
        params: Vec::new(),
        locals: vec![local(0, text)],
        temps: Vec::new(),
        statements: vec![runtime_call(
            MirIntrinsic::FormatString { template },
            vec![
                MirOperand::Constant(MirConstant::String(left)),
                MirOperand::Constant(MirConstant::String(right)),
            ],
            Some(MirPlace::local(MirLocalId(0))),
            text,
        )],
        terminator: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
            MirLocalId(0),
        )))),
        return_ty: text,
        error_ty: None,
        is_async: false,
        is_generator: false,
    });
    let object = emit_program(
        &program,
        &types,
        &interner,
        Some(MirFunctionId(0)),
        ["true", "false", "none", "tuple"].map(str::to_owned),
        &StructMeta::default(),
    )
    .expect("format string lowers");

    let names = |name: &str| {
        object
            .bytes
            .windows(name.len())
            .any(|window| window == name.as_bytes())
    };
    assert!(
        names("__faber_clif_v1_text_join"),
        "the pieces join in one runtime call"
    );
    assert!(
        !names("__faber_clif_v1_text_concat"),
        "no pair concat fold remains"
    );
}

#[test]
fn conversation_lower_text_materialization_lowers() {
    let (program, types, interner) = open_then_convert(Primitive::String);
    let lowered = emit_program(
        &program,
        &types,
        &interner,
        Some(MirFunctionId(0)),
        ["true", "false", "none", "tuple"].map(str::to_owned),
        &StructMeta::default(),
    );

    lowered.expect("a textus materialization lowers to the runtime symbol");
}

#[test]
fn entry_status_range_check_imports_the_logic_trap() {
    let types = TypeTable::new();
    let numerus = ty(&types, Primitive::Int);
    let program = single_function(FunctionShape {
        params: Vec::new(),
        locals: Vec::new(),
        temps: Vec::new(),
        statements: Vec::new(),
        terminator: MirTerminatorKind::Return(Some(MirOperand::Constant(MirConstant::Int(256)))),
        return_ty: numerus,
        error_ty: None,
        is_async: false,
        is_generator: false,
    });
    let object = emit_program(
        &program,
        &types,
        &Interner::new(),
        Some(MirFunctionId(0)),
        ["true", "false", "none", "tuple"].map(str::to_owned),
        &StructMeta::default(),
    )
    .expect("entry status check lowers");
    assert!(
        object
            .bytes
            .windows(b"__faber_clif_v1_trap".len())
            .any(|window| { window == b"__faber_clif_v1_trap" }),
        "logic-trap runtime import must be present"
    );
    assert!(
        object
            .bytes
            .windows(b"main exit code outside 0..255".len())
            .any(|window| { window == b"main exit code outside 0..255" }),
        "status guard must carry its runtime fault text"
    );
}

#[test]
fn registered_call_handler_refuses_before_opening_a_native_conversation() {
    let (program, types, interner) = open_then_convert(Primitive::Int);
    let mut structs = StructMeta::default();
    structs
        .handler_routes
        .insert("tempus:monotonicum".to_owned());
    let error = emit_program(
        &program,
        &types,
        &interner,
        Some(MirFunctionId(0)),
        ["true", "false", "none", "tuple"].map(str::to_owned),
        &structs,
    )
    .expect_err("a handler route without a resolved body remains fail-closed");
    assert_eq!(
        error.shape,
        "Faber handler conversation route (no CLIF handler dispatch table)"
    );
}

#[test]
fn resolved_call_handler_lowers_to_a_native_conversation_and_direct_call() {
    let mut types = TypeTable::new();
    let handle = conversation_handle(&mut types);
    let text = ty(&types, Primitive::String);
    let vacuum = ty(&types, Primitive::Void);
    let mut interner = Interner::new();
    let route = interner.intern("salutatio:saluta");
    let opener = interner.intern("munde");
    let handler_name = interner.intern("saluta");
    let mut program = single_function(FunctionShape {
        params: Vec::new(),
        locals: vec![local(0, handle), local(1, text)],
        temps: Vec::new(),
        statements: vec![
            runtime_call(
                MirIntrinsic::ChannelOpen,
                vec![MirOperand::Constant(MirConstant::String(route))],
                Some(MirPlace::local(MirLocalId(0))),
                handle,
            ),
            runtime_call(
                MirIntrinsic::ChannelSetOpener,
                vec![
                    MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    MirOperand::Constant(MirConstant::String(opener)),
                ],
                None,
                vacuum,
            ),
            runtime_call(
                MirIntrinsic::Convert(MirConversion {
                    store: None,
                    flavor: MirConversionFlavor::Runtime,
                    source_ty: handle,
                    target_ty: text,
                    params: Vec::new(),
                    recovery: None,
                    recovery_block: None,
                    struct_defaults: Vec::new(),
                }),
                vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                Some(MirPlace::local(MirLocalId(1))),
                text,
            ),
        ],
        terminator: MirTerminatorKind::Return(None),
        return_ty: vacuum,
        error_ty: None,
        is_async: false,
        is_generator: false,
    });
    program.functions[0].id = MirFunctionId(1);
    let handler = MirFunction {
        id: MirFunctionId(0),
        source: Some(radix_hir::DefId(7)),
        name: Some(handler_name),
        params: vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty: text,
            mode: MirParamMode::Owned,
            span: sample_span(),
        }],
        locals: vec![local(0, text)],
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: Vec::new(),
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(0),
                )))),
                span: sample_span(),
            },
            span: sample_span(),
        }],
        return_ty: text,
        error_ty: Some(text),
        is_async: false,
        is_generator: false,
        shader_stage: None,
        span: sample_span(),
    };
    program.functions.push(handler);
    let mut structs = StructMeta::default();
    structs.handler_routes.insert("salutatio:saluta".to_owned());
    structs
        .handler_targets
        .insert("salutatio:saluta".to_owned(), MirFunctionId(0));
    let object = emit_program(
        &program,
        &types,
        &interner,
        Some(MirFunctionId(1)),
        ["true", "false", "none", "tuple"].map(str::to_owned),
        &structs,
    )
    .expect("a resolved static handler and its text reply lower");
    for name in [
        "__faber_clif_v1_sermo_open_handler",
        "__faber_clif_v1_sermo_set_handler_reply",
        "__faber_clif_v1_sermo_set_handler_error",
    ] {
        assert!(
            object
                .bytes
                .windows(name.len())
                .any(|window| window == name.as_bytes()),
            "the object references {name}"
        );
    }
}

/// A callee whose parameter 0 is a plain `number` the metadata marks optional, plus an entry
/// that runs `statements` with `temps`. The callee's body is empty.
fn optional_parameter_program(
    types: &TypeTable,
    temps: Vec<MirTemp>,
    statements: Vec<MirStatement>,
) -> MirProgram {
    let number = types.primitive(Primitive::Int);
    let vacuum = ty(types, Primitive::Void);
    let param_ty = MirType::semantic(number);
    let mut program = single_function(FunctionShape {
        params: vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty: param_ty,
            mode: MirParamMode::Owned,
            span: sample_span(),
        }],
        locals: vec![local(0, param_ty)],
        temps: Vec::new(),
        statements: Vec::new(),
        terminator: MirTerminatorKind::Return(None),
        return_ty: vacuum,
        error_ty: None,
        is_async: false,
        is_generator: false,
    });
    let mut entry = program.functions[0].clone();
    entry.id = MirFunctionId(1);
    entry.params.clear();
    entry.locals.clear();
    entry.temps = temps;
    entry.blocks[0].statements = statements;
    program.functions.push(entry);
    program
}

fn emit_with_optional_parameter(
    program: &MirProgram,
    types: &mut TypeTable,
) -> Result<crate::ClifObject, crate::ClifError> {
    let number = types.primitive(Primitive::Int);
    let optional = MirType::semantic(types.option(number));
    let mut structs = StructMeta::default();
    structs
        .optional_params
        .insert((MirFunctionId(0), 0), optional);
    emit_program(
        program,
        types,
        &Interner::new(),
        Some(MirFunctionId(1)),
        ["true", "false", "none", "tuple"].map(str::to_owned),
        &structs,
    )
}

#[test]
fn optional_parameter_metadata_passes_none_as_the_parameter_box() {
    let mut types = TypeTable::new();
    let program = optional_parameter_program(
        &types,
        Vec::new(),
        vec![MirStatement {
            kind: MirStatementKind::Call {
                destination: None,
                callee: MirCallee::Function(MirFunctionId(0)),
                args: vec![MirOperand::Constant(MirConstant::Nil)],
            },
            span: sample_span(),
        }],
    );
    emit_with_optional_parameter(&program, &mut types)
        .expect("an optional parameter crosses and lives as its box");
}

#[test]
fn optional_parameter_function_value_declines() {
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let vacuum = types.primitive(Primitive::Void);
    let function_ty = MirType::semantic(types.function(radix_types::FuncSig {
        type_params: Vec::new(),
        params: vec![radix_types::ParamType {
            ty: number,
            mode: radix_types::SemanticParamMode::Owned,
            optional: true,
            sponte: true,
        }],
        ret: vacuum,
        err: None,
        is_async: false,
        is_generator: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    }));
    let program = optional_parameter_program(
        &types,
        vec![MirTemp {
            id: MirTempId(0),
            ty: function_ty,
            span: sample_span(),
        }],
        vec![MirStatement {
            kind: MirStatementKind::Assign {
                place: MirPlace {
                    base: MirPlaceBase::Temp(MirTempId(0)),
                    projections: Vec::new(),
                },
                value: MirValue {
                    id: MirValueId(0),
                    kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Function(
                        MirFunctionId(0),
                    ))),
                    ty: function_ty,
                    span: sample_span(),
                },
            },
            span: sample_span(),
        }],
    );
    let error = emit_with_optional_parameter(&program, &mut types)
        .expect_err("optional boxes are inferred from direct calls, not function values");
    assert_eq!(error.shape, "function value with an optional parameter");
}

/// A dispatch-target callee (id 0) returning `return_ty`, plus an entry (id 1) that calls it
/// into `destination_ty` and returns void.
fn device_call_program(
    types: &TypeTable,
    destination_ty: MirType,
    return_ty: MirType,
) -> MirProgram {
    let vacuum = ty(types, Primitive::Void);
    let mut program = single_function(FunctionShape {
        params: Vec::new(),
        locals: Vec::new(),
        temps: Vec::new(),
        statements: Vec::new(),
        terminator: MirTerminatorKind::Return(None),
        return_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
    });
    let mut entry = program.functions[0].clone();
    entry.id = MirFunctionId(1);
    entry.locals = vec![local(0, destination_ty)];
    entry.blocks[0].statements = vec![MirStatement {
        kind: MirStatementKind::Call {
            destination: Some(MirPlace::local(MirLocalId(0))),
            callee: MirCallee::Function(MirFunctionId(0)),
            args: Vec::new(),
        },
        span: sample_span(),
    }];
    entry.return_ty = vacuum;
    program.functions.push(entry);
    program
}

fn lower_device_call(
    program: &MirProgram,
    types: &TypeTable,
    route: &crate::capability::DeviceRoute,
) -> Result<Vec<u8>, crate::lower::Decline> {
    let interner = Interner::new();
    let input = ProgramInput {
        structs: &StructMeta::default(),
        program,
        types,
        interner: &interner,
        entry: Some(MirFunctionId(1)),
        tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
        cli_help: None,
        device: Some(route),
    };
    lower_program(&input)
}

#[test]
fn device_call_optional_scalar_result_still_refuses_an_unlisted_payload() {
    let mut types = TypeTable::new();
    let text_id = types.primitive(Primitive::String);
    let optional_text = MirType::semantic(types.option(text_id));
    let program = device_call_program(&types, optional_text, optional_text);
    let mut route = crate::capability::DeviceRoute::default();
    route.dispatch_targets.insert(MirFunctionId(0));

    let error = lower_device_call(&program, &types, &route)
        .expect_err("an optional text result is not a cell the bridge boxes");
    assert_eq!(error.shape, "device call optional scalar result");
}

#[test]
fn decimal_tensor_cells_lower_through_the_raw_carrier() {
    // A stored d64 cell is its i64 mantissa: the element set applies the d64
    // store policy through DEC_CELL and the read rebuilds the decimal handle
    // through DEC_STORED around the raw carrier the bridge exchanges.
    let mut types = TypeTable::new();
    let decimal_id = types.sized_numeric(Primitive::Int, NumericWidth::D64);
    let integer_id = types.primitive(Primitive::Int);
    let extent = types.intern_index(radix_types::IndexExpr::Literal(4));
    let tensor = MirType::semantic(types.intern(Type::Tensor(decimal_id, extent)));
    let index_list = MirType::semantic(types.array(integer_id));
    let element = MirType::semantic(decimal_id);
    let vacuum = ty(&types, Primitive::Void);
    let program = single_function(FunctionShape {
        params: Vec::new(),
        locals: vec![
            local(0, tensor),
            local(1, index_list),
            local(2, element),
            local(3, ty(&types, Primitive::Int)),
        ],
        temps: Vec::new(),
        statements: vec![
            runtime_call(
                MirIntrinsic::Collection(MirCollectionOp::TensorCreate),
                vec![
                    MirOperand::Place(MirPlace::local(MirLocalId(3))),
                    MirOperand::Place(MirPlace::local(MirLocalId(2))),
                    MirOperand::Place(MirPlace::local(MirLocalId(1))),
                ],
                Some(MirPlace::local(MirLocalId(0))),
                tensor,
            ),
            runtime_call(
                MirIntrinsic::Collection(MirCollectionOp::TensorGet),
                vec![
                    MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    MirOperand::Place(MirPlace::local(MirLocalId(1))),
                ],
                Some(MirPlace::local(MirLocalId(2))),
                element,
            ),
            runtime_call(
                MirIntrinsic::Collection(MirCollectionOp::TensorSet),
                vec![
                    MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    MirOperand::Place(MirPlace::local(MirLocalId(1))),
                    MirOperand::Place(MirPlace::local(MirLocalId(2))),
                ],
                None,
                vacuum,
            ),
        ],
        terminator: MirTerminatorKind::Return(None),
        return_ty: vacuum,
        error_ty: None,
        is_async: false,
        is_generator: false,
    });
    let interner = Interner::new();
    let route = crate::capability::DeviceRoute::default();
    let input = ProgramInput {
        structs: &StructMeta::default(),
        program: &program,
        types: &types,
        interner: &interner,
        entry: Some(MirFunctionId(0)),
        tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
        cli_help: None,
        device: Some(&route),
    };
    let bytes = lower_program(&input).expect("decimal tensor operations lower");
    for symbol in [
        crate::abi::DEC_CELL.name,
        crate::abi::DEC_STORED.name,
        crate::abi::device::TENSOR_CREATE.name,
        crate::abi::device::TENSOR_GET.name,
        crate::abi::device::TENSOR_SET.name,
    ] {
        assert!(
            bytes
                .windows(symbol.len())
                .any(|window| window == symbol.as_bytes()),
            "missing {symbol}"
        );
    }
}

#[test]
fn decimal_tensor_sum_stays_declined_by_name() {
    // The bridge sums i64 carriers with wrapping adds; the interpreter sums
    // decimals exactly past that carrier, so the JIT declines by name instead
    // of quietly diverging.
    let mut types = TypeTable::new();
    let decimal_id = types.sized_numeric(Primitive::Int, NumericWidth::D64);
    let integer_id = types.primitive(Primitive::Int);
    let extent = types.intern_index(radix_types::IndexExpr::Literal(4));
    let tensor = MirType::semantic(types.intern(Type::Tensor(decimal_id, extent)));
    let index_list = MirType::semantic(types.array(integer_id));
    let element = MirType::semantic(decimal_id);
    let vacuum = ty(&types, Primitive::Void);
    let program = single_function(FunctionShape {
        params: Vec::new(),
        locals: vec![
            local(0, tensor),
            local(1, index_list),
            local(2, element),
            local(3, ty(&types, Primitive::Int)),
        ],
        temps: Vec::new(),
        statements: vec![
            runtime_call(
                MirIntrinsic::Collection(MirCollectionOp::TensorCreate),
                vec![
                    MirOperand::Place(MirPlace::local(MirLocalId(3))),
                    MirOperand::Place(MirPlace::local(MirLocalId(2))),
                    MirOperand::Place(MirPlace::local(MirLocalId(1))),
                ],
                Some(MirPlace::local(MirLocalId(0))),
                tensor,
            ),
            runtime_call(
                MirIntrinsic::Collection(MirCollectionOp::Sum),
                vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                Some(MirPlace::local(MirLocalId(2))),
                element,
            ),
        ],
        terminator: MirTerminatorKind::Return(None),
        return_ty: vacuum,
        error_ty: None,
        is_async: false,
        is_generator: false,
    });
    let interner = Interner::new();
    let route = crate::capability::DeviceRoute::default();
    let input = ProgramInput {
        structs: &StructMeta::default(),
        program: &program,
        types: &types,
        interner: &interner,
        entry: Some(MirFunctionId(0)),
        tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
        cli_help: None,
        device: Some(&route),
    };
    let error = lower_program(&input).expect_err("a decimal tensor sum declines");
    assert_eq!(error.shape, "decimal tensor sum");
}

/// The carrier alone is not a root policy: intervals and scalar tuples use lists too, but
/// publishing them would add frame entry/exit and stores to ordinary device host loops.
#[test]
fn only_tensor_bearing_tuples_open_aggregate_root_frames() {
    let mut types = TypeTable::new();
    let integer = types.primitive(Primitive::Int);
    let scalar_tuple = types.intern(Type::Tuple(vec![integer, integer]));
    let nested_scalar = types.intern(Type::Tuple(vec![scalar_tuple]));
    let scalar_list = types.array(scalar_tuple);
    let tuple_scalar_list = types.intern(Type::Tuple(vec![scalar_list]));
    let interval = types.intervallum(integer);
    let extent = types.intern_index(radix_types::IndexExpr::Literal(4));
    let tensor = types.intern(Type::Tensor(integer, extent));
    let tensor_tuple = types.intern(Type::Tuple(vec![tensor, integer]));
    let nested_tensor = types.intern(Type::Tuple(vec![scalar_tuple, tensor_tuple]));
    let tensor_list = types.array(nested_tensor);
    let tuple_tensor_list = types.intern(Type::Tuple(vec![tensor_list]));
    let alias = types.intern(Type::Alias(radix_hir::DefId(42), nested_tensor));
    let vacuum = ty(&types, Primitive::Void);
    for (tuple, expected_frame) in [
        (scalar_tuple, false),
        (nested_scalar, false),
        (tuple_scalar_list, false),
        (interval, false),
        (tensor_tuple, true),
        (nested_tensor, true),
        (tuple_tensor_list, true),
        (alias, true),
    ] {
        // No standalone tensor slot can accidentally supply the frame this test observes.
        let program = single_function(FunctionShape {
            params: Vec::new(),
            locals: vec![local(0, MirType::semantic(tuple))],
            temps: Vec::new(),
            statements: Vec::new(),
            terminator: MirTerminatorKind::Return(None),
            return_ty: vacuum,
            error_ty: None,
            is_async: false,
            is_generator: false,
        });
        let interner = Interner::new();
        let route = crate::capability::DeviceRoute::default();
        let input = ProgramInput {
            structs: &StructMeta::default(),
            program: &program,
            types: &types,
            interner: &interner,
            entry: Some(MirFunctionId(0)),
            tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
            cli_help: None,
            device: Some(&route),
        };
        let bytes = lower_program(&input).expect("tuple-only function lowers");
        for symbol in [
            crate::abi::device::FRAME_ENTER.name,
            crate::abi::device::FRAME_LEAVE.name,
        ] {
            assert_eq!(
                bytes
                    .windows(symbol.len())
                    .any(|window| window == symbol.as_bytes()),
                expected_frame,
                "type {:?}, import {symbol}",
                types.get(tuple)
            );
        }
    }
}

thread_local! {
    static CAPTURED_IR: std::cell::RefCell<Option<Vec<String>>> = const {
        std::cell::RefCell::new(None)
    };
}

pub(super) fn capture_ir(function: &cranelift_codegen::ir::Function) {
    CAPTURED_IR.with_borrow_mut(|captured| {
        if let Some(functions) = captured {
            functions.push(function.display().to_string());
        }
    });
}

pub(crate) fn with_captured_ir<T>(run: impl FnOnce() -> T) -> (T, Vec<String>) {
    CAPTURED_IR.with_borrow_mut(|captured| *captured = Some(Vec::new()));
    let value = run();
    let captured = CAPTURED_IR
        .with_borrow_mut(Option::take)
        .unwrap_or_default();
    (value, captured)
}

/// A tuple parameter is published once on entry and a copied tuple once on assignment,
/// regardless of the number of collecting calls between assignments.
#[test]
fn tuple_roots_update_on_assignment_not_collecting_calls() {
    let mut types = TypeTable::new();
    let integer = types.primitive(Primitive::Int);
    let extent = types.intern_index(radix_types::IndexExpr::Literal(4));
    let tensor = types.intern(Type::Tensor(integer, extent));
    let tuple = MirType::semantic(types.intern(Type::Tuple(vec![tensor])));
    let tensor = MirType::semantic(tensor);
    let vacuum = ty(&types, Primitive::Void);
    for calls in [1, 4] {
        let mut program = single_function(FunctionShape {
            params: Vec::new(),
            locals: vec![local(0, tuple)],
            temps: Vec::new(),
            statements: vec![MirStatement {
                kind: MirStatementKind::Call {
                    destination: None,
                    callee: MirCallee::Function(MirFunctionId(1)),
                    args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                },
                span: sample_span(),
            }],
            terminator: MirTerminatorKind::Return(None),
            return_ty: vacuum,
            error_ty: None,
            is_async: false,
            is_generator: false,
        });
        let mut callee = program.functions[0].clone();
        callee.id = MirFunctionId(1);
        callee.locals.push(local(1, tuple));
        callee.locals.push(local(2, tensor));
        callee.params = vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty: tuple,
            mode: MirParamMode::Owned,
            span: sample_span(),
        }];
        callee.blocks[0].statements = vec![MirStatement {
            kind: MirStatementKind::Assign {
                place: MirPlace::local(MirLocalId(1)),
                value: MirValue {
                    id: MirValueId(0),
                    kind: MirValueKind::Operand(MirOperand::Place(MirPlace::local(MirLocalId(0)))),
                    ty: tuple,
                    span: sample_span(),
                },
            },
            span: sample_span(),
        }];
        for _ in 0..calls {
            callee.blocks[0].statements.push(MirStatement {
                kind: MirStatementKind::Construct {
                    destination: MirPlace::local(MirLocalId(2)),
                    aggregate: MirAggregate {
                        kind: MirAggregateKind::Tensor,
                        ty: tensor,
                        fields: MirAggregateFields::Ordered(Vec::new()),
                    },
                },
                span: sample_span(),
            });
        }
        program.functions.push(callee);
        let interner = Interner::new();
        let route = crate::capability::DeviceRoute::default();
        let input = ProgramInput {
            structs: &StructMeta::default(),
            program: &program,
            types: &types,
            interner: &interner,
            entry: Some(MirFunctionId(0)),
            tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
            cli_help: None,
            device: Some(&route),
        };
        CAPTURED_IR.with_borrow_mut(|captured| *captured = Some(Vec::new()));
        lower_program(&input).expect("tuple parameter and assignment lower");
        let functions = CAPTURED_IR.with_borrow_mut(|captured| captured.take().unwrap());
        let callee = &functions[1];
        assert_eq!(callee.matches(" = bor.").count(), 2, "{callee}");
        let stores = callee
            .lines()
            .filter(|line| line.trim_start().starts_with("store"))
            .count();
        assert_eq!(stores, calls + 2, "{callee}");
    }
}

#[test]
fn decimal_switch_promotes_exact_literals_to_the_decimal_carrier() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let decimal = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::D64));
    let vacuum = ty(&types, Primitive::Void);
    let blocks = vec![
        MirBlock {
            id: MirBlockId(0),
            statements: vec![MirStatement {
                kind: MirStatementKind::Assign {
                    place: MirPlace::local(MirLocalId(0)),
                    value: MirValue {
                        id: MirValueId(0),
                        ty: decimal,
                        kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(123))),
                        span: sample_span(),
                    },
                },
                span: sample_span(),
            }],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Switch {
                    value: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    cases: vec![
                        MirSwitchCase {
                            value: MirConstant::Int(123),
                            target: MirBlockId(1),
                        },
                        MirSwitchCase {
                            value: MirConstant::Float(1.23),
                            target: MirBlockId(2),
                        },
                    ],
                    default: MirBlockId(3),
                },
                span: sample_span(),
            },
            span: sample_span(),
        },
        MirBlock {
            id: MirBlockId(1),
            statements: Vec::new(),
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span: sample_span(),
            },
            span: sample_span(),
        },
        MirBlock {
            id: MirBlockId(2),
            statements: Vec::new(),
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span: sample_span(),
            },
            span: sample_span(),
        },
        MirBlock {
            id: MirBlockId(3),
            statements: Vec::new(),
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span: sample_span(),
            },
            span: sample_span(),
        },
    ];
    let program = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: Vec::new(),
            locals: vec![local(0, decimal)],
            temps: Vec::new(),
            blocks,
            return_ty: vacuum,
            error_ty: None,
            is_async: false,
            is_generator: false,
            shader_stage: None,
            span: sample_span(),
        }],
    };
    let input = ProgramInput {
        structs: &StructMeta::default(),
        program: &program,
        types: &types,
        interner: &interner,
        entry: Some(MirFunctionId(0)),
        tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
        cli_help: None,
        device: None,
    };

    let bytes = lower_program(&input).expect("decimal literal switch lowers");
    for symbol in [
        crate::abi::DEC_COMPARE.name,
        crate::abi::DEC_STORED.name,
        crate::abi::DEC_FROM_FLOAT.name,
    ] {
        assert!(
            bytes
                .windows(symbol.len())
                .any(|window| window == symbol.as_bytes()),
            "decimal switch should import {symbol}"
        );
    }
}

#[test]
fn record_print_imports_fault_renderer_and_ordinary_fallback() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let owner = radix_hir::DefId(900);
    let variant = radix_hir::DefId(901);
    let record = MirType::semantic(types.intern(Type::Enum(owner)));
    let vacuum = ty(&types, Primitive::Void);
    let program = single_function(FunctionShape {
        params: Vec::new(),
        locals: vec![local(0, record)],
        temps: Vec::new(),
        statements: vec![
            MirStatement {
                kind: MirStatementKind::Construct {
                    destination: MirPlace::local(MirLocalId(0)),
                    aggregate: MirAggregate {
                        kind: MirAggregateKind::EnumVariant(variant),
                        ty: record,
                        fields: MirAggregateFields::Named(Vec::new()),
                    },
                },
                span: sample_span(),
            },
            runtime_call(
                MirIntrinsic::Diagnostic(MirDiagnosticKind::Print),
                vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                None,
                vacuum,
            ),
        ],
        terminator: MirTerminatorKind::Return(None),
        return_ty: vacuum,
        error_ty: None,
        is_async: false,
        is_generator: false,
    });
    let mut structs = StructMeta::default();
    structs.names.insert(variant, "A.One".to_owned());
    structs.enum_variants.insert(owner, vec![variant]);
    let bytes = emit_program(
        &program,
        &types,
        &interner,
        Some(MirFunctionId(0)),
        ["true", "false", "none", "tuple"].map(str::to_owned),
        &structs,
    )
    .expect("record print lowers")
    .bytes;
    for symbol in [
        crate::abi::FAULT_RECORD_TEXT.name,
        crate::abi::TEXT_FROM_RECORD.name,
        crate::abi::PRINT_TEXT.name,
    ] {
        assert!(
            bytes
                .windows(symbol.len())
                .any(|part| part == symbol.as_bytes()),
            "missing {symbol}"
        );
    }
}

#[test]
fn tuple_print_uses_element_typed_rendering() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let number = ty(&types, Primitive::Int);
    let text = ty(&types, Primitive::String);
    let tuple = MirType::semantic(
        types.intern(Type::Tuple(vec![number.semantic_id(), text.semantic_id()])),
    );
    let text_literal = interner.intern("hello");
    let vacuum = ty(&types, Primitive::Void);
    let program = single_function(FunctionShape {
        params: Vec::new(),
        locals: vec![local(0, tuple)],
        temps: Vec::new(),
        statements: vec![
            MirStatement {
                kind: MirStatementKind::Construct {
                    destination: MirPlace::local(MirLocalId(0)),
                    aggregate: MirAggregate {
                        kind: MirAggregateKind::Tuple,
                        ty: tuple,
                        fields: MirAggregateFields::Ordered(vec![
                            MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(7))),
                            MirAggregateItem::Operand(MirOperand::Constant(MirConstant::String(
                                text_literal,
                            ))),
                        ]),
                    },
                },
                span: sample_span(),
            },
            runtime_call(
                MirIntrinsic::Diagnostic(MirDiagnosticKind::Print),
                vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                None,
                vacuum,
            ),
        ],
        terminator: MirTerminatorKind::Return(None),
        return_ty: vacuum,
        error_ty: None,
        is_async: false,
        is_generator: false,
    });
    let input = ProgramInput {
        structs: &StructMeta::default(),
        program: &program,
        types: &types,
        interner: &interner,
        entry: Some(MirFunctionId(0)),
        tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
        cli_help: None,
        device: None,
    };

    let bytes = lower_program(&input).expect("typed tuple display lowers");
    for symbol in [crate::abi::TEXT_DEBUG.name, crate::abi::TEXT_CONCAT.name] {
        assert!(
            bytes
                .windows(symbol.len())
                .any(|window| window == symbol.as_bytes()),
            "tuple display should import {symbol}"
        );
    }
}

#[path = "lower_test/optional_tuple_test.rs"]
mod optional_tuple_test;

#[test]
fn applied_enum_variant_field_uses_the_concrete_carrier() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let parameter = interner.intern("T");
    let field = interner.intern("value");
    let enum_def = radix_hir::DefId(13);
    let variant = radix_hir::DefId(14);
    let raw = MirType::semantic(types.intern(Type::Param(parameter)));
    let number = ty(&types, Primitive::Int);
    let enum_base = types.intern(Type::Enum(enum_def));
    let applied = MirType::semantic(types.intern(Type::Applied(
        enum_base,
        vec![radix_types::AppliedArg::Type(number.semantic_id())],
    )));
    let vacuum = ty(&types, Primitive::Void);
    let program = single_function(FunctionShape {
        params: Vec::new(),
        locals: vec![local(0, applied), local(1, number)],
        temps: Vec::new(),
        statements: vec![
            MirStatement {
                kind: MirStatementKind::Construct {
                    destination: MirPlace::local(MirLocalId(0)),
                    aggregate: MirAggregate {
                        kind: MirAggregateKind::EnumVariant(variant),
                        ty: applied,
                        fields: MirAggregateFields::Named(vec![MirNamedOperand {
                            name: field,
                            value: MirOperand::Constant(MirConstant::Int(7)),
                        }]),
                    },
                },
                span: sample_span(),
            },
            MirStatement {
                kind: MirStatementKind::Assign {
                    place: MirPlace::local(MirLocalId(1)),
                    value: MirValue {
                        id: MirValueId(0),
                        ty: number,
                        kind: MirValueKind::Operand(MirOperand::Place(MirPlace {
                            base: MirPlaceBase::Local(MirLocalId(0)),
                            projections: vec![MirProjection::VariantField { variant, field }],
                        })),
                        span: sample_span(),
                    },
                },
                span: sample_span(),
            },
        ],
        terminator: MirTerminatorKind::Return(None),
        return_ty: vacuum,
        error_ty: None,
        is_async: false,
        is_generator: false,
    });
    let mut structs = StructMeta::default();
    structs.order.insert(variant, vec![field]);
    structs
        .fields
        .insert(variant, [(field, raw)].into_iter().collect());
    structs.enum_variants.insert(enum_def, vec![variant]);
    structs.enum_type_params.insert(enum_def, vec![parameter]);
    let input = ProgramInput {
        structs: &structs,
        program: &program,
        types: &types,
        interner: &interner,
        entry: Some(MirFunctionId(0)),
        tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
        cli_help: None,
        device: None,
    };

    lower_program(&input).expect("applied enum field substitutes T before selecting its carrier");
}

#[test]
fn applied_struct_field_uses_the_concrete_carrier() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let parameter = interner.intern("T");
    let field = interner.intern("value");
    let definition = radix_hir::DefId(12);
    let raw = MirType::semantic(types.intern(Type::Param(parameter)));
    let number = ty(&types, Primitive::Int);
    let nominal = types.intern(Type::Struct(definition));
    let applied = MirType::semantic(types.intern(Type::Applied(
        nominal,
        vec![radix_types::AppliedArg::Type(number.semantic_id())],
    )));
    let program = single_function(FunctionShape {
        params: Vec::new(),
        locals: vec![local(0, applied), local(1, number)],
        temps: Vec::new(),
        statements: vec![
            MirStatement {
                kind: MirStatementKind::Construct {
                    destination: MirPlace::local(MirLocalId(0)),
                    aggregate: MirAggregate {
                        kind: MirAggregateKind::Struct(definition),
                        ty: applied,
                        fields: MirAggregateFields::Named(vec![MirNamedOperand {
                            name: field,
                            value: MirOperand::Constant(MirConstant::Int(7)),
                        }]),
                    },
                },
                span: sample_span(),
            },
            MirStatement {
                kind: MirStatementKind::Assign {
                    place: MirPlace::local(MirLocalId(1)),
                    value: MirValue {
                        id: MirValueId(0),
                        ty: number,
                        kind: MirValueKind::Operand(MirOperand::Place(MirPlace {
                            base: MirPlaceBase::Local(MirLocalId(0)),
                            projections: vec![MirProjection::Field(field)],
                        })),
                        span: sample_span(),
                    },
                },
                span: sample_span(),
            },
        ],
        terminator: MirTerminatorKind::Return(None),
        return_ty: ty(&types, Primitive::Void),
        error_ty: None,
        is_async: false,
        is_generator: false,
    });
    assert!(matches!(
        crate::capability::classify_with_types(&program, &types),
        radix_types::vocabulary::Lowerability::Capable
    ));
    let mut structs = StructMeta::default();
    structs.order.insert(definition, vec![field]);
    structs
        .fields
        .insert(definition, [(field, raw)].into_iter().collect());
    structs.type_params.insert(definition, vec![parameter]);
    emit_program(
        &program,
        &types,
        &interner,
        Some(MirFunctionId(0)),
        ["true", "false", "none", "tuple"].map(str::to_owned),
        &structs,
    )
    .expect("an applied field substitutes T before selecting its record-cell carrier");
}

#[test]
fn nested_json_struct_decode_builds_a_safe_map_fallback() {
    let mut types = TypeTable::new();
    let json = ty(&types, Primitive::Json);
    let number = ty(&types, Primitive::Int);
    let inner_def = radix_hir::DefId(71);
    let outer_def = radix_hir::DefId(72);
    let inner = MirType::semantic(types.intern(Type::Struct(inner_def)));
    let outer = MirType::semantic(types.intern(Type::Struct(outer_def)));
    let mut interner = Interner::new();
    let child = interner.intern("child");
    let ratio = interner.intern("ratio");
    let program = single_function(FunctionShape {
        params: Vec::new(),
        locals: vec![local(0, json), local(1, outer)],
        temps: Vec::new(),
        statements: vec![runtime_call(
            MirIntrinsic::Convert(MirConversion {
                store: None,
                flavor: MirConversionFlavor::Runtime,
                source_ty: json,
                target_ty: outer,
                params: Vec::new(),
                recovery: None,
                recovery_block: None,
                struct_defaults: Vec::new(),
            }),
            vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
            Some(MirPlace::local(MirLocalId(1))),
            outer,
        )],
        terminator: MirTerminatorKind::Return(None),
        return_ty: ty(&types, Primitive::Void),
        error_ty: None,
        is_async: false,
        is_generator: false,
    });
    let mut structs = StructMeta::default();
    structs.order.insert(outer_def, vec![child]);
    structs
        .fields
        .insert(outer_def, [(child, inner)].into_iter().collect());
    structs.order.insert(inner_def, vec![ratio]);
    structs
        .fields
        .insert(inner_def, [(ratio, number)].into_iter().collect());

    let object = emit_program(
        &program,
        &types,
        &interner,
        Some(MirFunctionId(0)),
        ["true", "false", "none", "tuple"].map(str::to_owned),
        &structs,
    )
    .expect("nested json struct conversion lowers");
    let symbol = crate::abi::MAP_NEW.name;
    assert!(
        object
            .bytes
            .windows(symbol.len())
            .any(|window| window == symbol.as_bytes()),
        "nested decoding must establish a valid map for a missing or wrong-kind root"
    );
}

#[test]
fn register_matrix_construct_read_write_and_copy_lower_without_a_device() {
    let mut types = TypeTable::new();
    let element = ty(&types, Primitive::Float);
    let axis = types.intern_index(radix_types::IndexExpr::Literal(1));
    let shape = types.intern_index(radix_types::IndexExpr::Tuple(vec![axis, axis]));
    let matrix = MirType::semantic(types.intern(Type::Matrix(element.semantic_id(), shape)));
    let mut program = list_access_program(
        &types,
        matrix,
        element,
        &MirProjection::MatrixCell { row: 0, column: 0 },
    );
    if let MirStatementKind::Construct { aggregate, .. } =
        &mut program.functions[0].blocks[0].statements[0].kind
    {
        aggregate.kind = MirAggregateKind::Matrix;
    }
    program.functions[0].locals.push(local(2, matrix));
    program.functions[0].blocks[0]
        .statements
        .push(MirStatement {
            kind: MirStatementKind::Assign {
                place: MirPlace::local(MirLocalId(2)),
                value: MirValue {
                    id: MirValueId(2),
                    kind: MirValueKind::Operand(MirOperand::Place(MirPlace::local(MirLocalId(0)))),
                    ty: matrix,
                    span: sample_span(),
                },
            },
            span: sample_span(),
        });
    let object = emit_program(
        &program,
        &types,
        &Interner::new(),
        Some(MirFunctionId(0)),
        ["true", "false", "none", "tuple"].map(str::to_owned),
        &StructMeta::default(),
    )
    .expect("register matrix lowers natively without a bridge");
    for symbol in [
        crate::abi::LIST_NEW.name,
        crate::abi::LIST_GET.name,
        crate::abi::LIST_SET.name,
        crate::abi::DUPLICATE.name,
    ] {
        assert!(names(&object.bytes, symbol), "missing {symbol}");
    }
}

#[test]
fn f16_value_conversion_uses_binary16_runtime_helpers() {
    let mut types = TypeTable::new();
    let source_ty = ty(&types, Primitive::Float);
    let target_ty = MirType::semantic(types.sized_numeric(Primitive::Float, NumericWidth::F16));
    let vacuum = ty(&types, Primitive::Void);
    let program = single_function(FunctionShape {
        params: Vec::new(),
        locals: vec![local(0, source_ty), local(1, target_ty)],
        temps: Vec::new(),
        statements: vec![
            MirStatement {
                kind: MirStatementKind::Assign {
                    place: MirPlace::local(MirLocalId(0)),
                    value: MirValue {
                        id: MirValueId(0),
                        kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Float(
                            65536.0,
                        ))),
                        ty: source_ty,
                        span: sample_span(),
                    },
                },
                span: sample_span(),
            },
            runtime_call(
                MirIntrinsic::Convert(MirConversion {
                    store: None,
                    flavor: MirConversionFlavor::Runtime,
                    source_ty,
                    target_ty,
                    params: Vec::new(),
                    recovery: None,
                    recovery_block: None,
                    struct_defaults: Vec::new(),
                }),
                vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                Some(MirPlace::local(MirLocalId(1))),
                target_ty,
            ),
        ],
        terminator: MirTerminatorKind::Return(None),
        return_ty: vacuum,
        error_ty: None,
        is_async: false,
        is_generator: false,
    });
    let object = emit_program(
        &program,
        &types,
        &Interner::new(),
        Some(MirFunctionId(0)),
        ["true", "false", "none", "tuple"].map(str::to_owned),
        &StructMeta::default(),
    )
    .expect("binary16 conversion lowers through runtime format conversion");
    for symbol in [crate::abi::F16_TO_BITS.name, crate::abi::F16_FROM_BITS.name] {
        assert!(names(&object.bytes, symbol), "missing {symbol}");
    }
}

#[test]
fn matrix_float_conversion_checks_shape_and_rounds_cells_with_valid_control_flow() {
    let mut types = TypeTable::new();
    let float = ty(&types, Primitive::Float);
    let narrow = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let list = MirType::semantic(types.array(float.semantic_id()));
    let rows = types.intern_index(radix_types::IndexExpr::Literal(1));
    let columns = types.intern_index(radix_types::IndexExpr::Literal(2));
    let shape = types.intern_index(radix_types::IndexExpr::Tuple(vec![rows, columns]));
    let matrix = MirType::semantic(types.intern(Type::Matrix(narrow, shape)));
    let program = single_function(FunctionShape {
        params: Vec::new(),
        locals: vec![local(0, list), local(1, matrix)],
        temps: Vec::new(),
        statements: vec![
            MirStatement {
                kind: MirStatementKind::Construct {
                    destination: MirPlace::local(MirLocalId(0)),
                    aggregate: MirAggregate {
                        kind: MirAggregateKind::Array,
                        ty: list,
                        fields: MirAggregateFields::Ordered(vec![
                            MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Float(
                                1.1,
                            ))),
                            MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Float(
                                2.2,
                            ))),
                        ]),
                    },
                },
                span: sample_span(),
            },
            runtime_call(
                MirIntrinsic::Convert(MirConversion {
                    store: None,
                    flavor: MirConversionFlavor::Runtime,
                    source_ty: list,
                    target_ty: matrix,
                    params: Vec::new(),
                    recovery: None,
                    recovery_block: None,
                    struct_defaults: Vec::new(),
                }),
                vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                Some(MirPlace::local(MirLocalId(1))),
                matrix,
            ),
        ],
        terminator: MirTerminatorKind::Return(None),
        return_ty: ty(&types, Primitive::Void),
        error_ty: None,
        is_async: false,
        is_generator: false,
    });
    emit_program(
        &program,
        &types,
        &Interner::new(),
        Some(MirFunctionId(0)),
        ["true", "false", "none", "tuple"].map(str::to_owned),
        &StructMeta::default(),
    )
    .expect("both shape failure and float-loop success paths verify");
}

#[test]
fn extended_tensor_arithmetic_uses_a_distinct_collecting_bridge() {
    let mut types = TypeTable::new();
    let element = types.primitive(Primitive::Int);
    let extent = types.intern_index(radix_types::IndexExpr::Literal(2));
    let tensor = MirType::semantic(types.intern(Type::Tensor(element, extent)));
    let vacuum = ty(&types, Primitive::Void);
    for op in [
        MirLiftOp::Add,
        MirLiftOp::Div,
        MirLiftOp::Mod,
        MirLiftOp::Neg,
        MirLiftOp::TrueDiv,
        MirLiftOp::Max,
        MirLiftOp::Min,
    ] {
        let args = if op == MirLiftOp::Neg {
            vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))]
        } else {
            vec![
                MirOperand::Place(MirPlace::local(MirLocalId(0))),
                MirOperand::Constant(MirConstant::Int(2)),
            ]
        };
        let program = single_function(FunctionShape {
            params: Vec::new(),
            locals: vec![local(0, tensor), local(1, tensor)],
            temps: Vec::new(),
            statements: vec![runtime_call(
                MirIntrinsic::TensorLift(op),
                args,
                Some(MirPlace::local(MirLocalId(1))),
                tensor,
            )],
            terminator: MirTerminatorKind::Return(None),
            return_ty: vacuum,
            error_ty: None,
            is_async: false,
            is_generator: false,
        });
        let interner = Interner::new();
        let route = crate::capability::DeviceRoute::default();
        let input = ProgramInput {
            structs: &StructMeta::default(),
            program: &program,
            types: &types,
            interner: &interner,
            entry: Some(MirFunctionId(0)),
            tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
            cli_help: None,
            device: Some(&route),
        };
        let bytes = lower_program(&input).expect("extended tensor arithmetic lowers");
        let symbol = if op == MirLiftOp::Add {
            &crate::abi::device::TENSOR_LIFT
        } else {
            &crate::abi::device::TENSOR_ARITHMETIC
        };
        assert!(
            bytes
                .windows(symbol.name.len())
                .any(|window| window == symbol.name.as_bytes())
        );
        assert!(crate::abi::device::collects_tensors(symbol));
    }
}

/// Mixed-width tensor arithmetic joins at the widest element before its narrowing
/// store: `tensor<i32> + tensor<i64>` runs through the collecting method bridge with the
/// joined element kind, and storing the joined tensor into a `tensor<i32>` slot narrows
/// through the tensor store row, exactly the shape the mixed-width corpus cases lower to.
#[test]
fn mixed_width_tensor_arithmetic_joins_before_its_narrowing_store() {
    let mut types = TypeTable::new();
    let narrow = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let wide = types.sized_numeric(Primitive::Int, NumericWidth::I64);
    let extent = types.intern_index(radix_types::IndexExpr::Literal(2));
    let shape = types.intern_index(radix_types::IndexExpr::Tuple(vec![extent]));
    let narrow_tensor = MirType::semantic(types.intern(Type::Tensor(narrow, shape)));
    let wide_tensor = MirType::semantic(types.intern(Type::Tensor(wide, shape)));
    let vacuum = ty(&types, Primitive::Void);
    let program = single_function(FunctionShape {
        params: Vec::new(),
        locals: vec![
            local(0, narrow_tensor),
            local(1, wide_tensor),
            local(2, wide_tensor),
            local(3, narrow_tensor),
        ],
        temps: Vec::new(),
        statements: vec![
            runtime_call(
                MirIntrinsic::Collection(MirCollectionOp::TensorAdd),
                vec![
                    MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    MirOperand::Place(MirPlace::local(MirLocalId(1))),
                ],
                Some(MirPlace::local(MirLocalId(2))),
                wide_tensor,
            ),
            runtime_call(
                MirIntrinsic::Convert(MirConversion {
                    store: Some(radix_hir::HirStoreSite {
                        kind: radix_hir::HirStoreKind::Declaration,
                        slot: None,
                        inferred_from: None,
                        inferred_text: None,
                    }),
                    flavor: MirConversionFlavor::Runtime,
                    source_ty: wide_tensor,
                    target_ty: narrow_tensor,
                    params: Vec::new(),
                    recovery: None,
                    recovery_block: None,
                    struct_defaults: Vec::new(),
                }),
                vec![MirOperand::Place(MirPlace::local(MirLocalId(2)))],
                Some(MirPlace::local(MirLocalId(3))),
                narrow_tensor,
            ),
        ],
        terminator: MirTerminatorKind::Return(None),
        return_ty: vacuum,
        error_ty: None,
        is_async: false,
        is_generator: false,
    });
    let interner = Interner::new();
    let route = crate::capability::DeviceRoute::default();
    let input = ProgramInput {
        structs: &StructMeta::default(),
        program: &program,
        types: &types,
        interner: &interner,
        entry: Some(MirFunctionId(0)),
        tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
        cli_help: None,
        device: Some(&route),
    };
    let bytes = lower_program(&input).expect("mixed-width tensor arithmetic lowers");
    for symbol in [
        &crate::abi::device::TENSOR_METHOD,
        &crate::abi::device::TENSOR_STORE,
    ] {
        assert!(
            bytes
                .windows(symbol.name.len())
                .any(|window| window == symbol.name.as_bytes()),
            "{} joins the mixed-width shape",
            symbol.name
        );
        assert!(crate::abi::device::collects_tensors(symbol));
    }
}

/// An explicit integer tensor narrowing (`n / 2 ↦ tensor<i16, [4]>`, the shape the
/// `lift-arith` corpus case lowers to) retags the widened quotient handle instead of
/// checking it: the runner passes the shared cell through unchanged, and the range check
/// lands only where a sized cell is stored, as in the implicit-store test above.
#[test]
fn explicit_integer_tensor_narrowing_retags_without_a_store_check() {
    let mut types = TypeTable::new();
    let narrow = types.sized_numeric(Primitive::Int, NumericWidth::I16);
    let wide = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let extent = types.intern_index(radix_types::IndexExpr::Literal(2));
    let shape = types.intern_index(radix_types::IndexExpr::Tuple(vec![extent]));
    let narrow_tensor = MirType::semantic(types.intern(Type::Tensor(narrow, shape)));
    let wide_tensor = MirType::semantic(types.intern(Type::Tensor(wide, shape)));
    let vacuum = ty(&types, Primitive::Void);
    let program = single_function(FunctionShape {
        params: Vec::new(),
        locals: vec![
            local(0, narrow_tensor),
            local(1, wide_tensor),
            local(2, narrow_tensor),
        ],
        temps: Vec::new(),
        statements: vec![
            runtime_call(
                MirIntrinsic::TensorLift(MirLiftOp::Div),
                vec![
                    MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    MirOperand::Constant(MirConstant::Int(2)),
                ],
                Some(MirPlace::local(MirLocalId(1))),
                wide_tensor,
            ),
            runtime_call(
                MirIntrinsic::Convert(MirConversion {
                    store: None,
                    flavor: MirConversionFlavor::Runtime,
                    source_ty: wide_tensor,
                    target_ty: narrow_tensor,
                    params: Vec::new(),
                    recovery: None,
                    recovery_block: None,
                    struct_defaults: Vec::new(),
                }),
                vec![MirOperand::Place(MirPlace::local(MirLocalId(1)))],
                Some(MirPlace::local(MirLocalId(2))),
                narrow_tensor,
            ),
        ],
        terminator: MirTerminatorKind::Return(None),
        return_ty: vacuum,
        error_ty: None,
        is_async: false,
        is_generator: false,
    });
    let interner = Interner::new();
    let route = crate::capability::DeviceRoute::default();
    let input = ProgramInput {
        structs: &StructMeta::default(),
        program: &program,
        types: &types,
        interner: &interner,
        entry: Some(MirFunctionId(0)),
        tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
        cli_help: None,
        device: Some(&route),
    };
    let bytes = lower_program(&input).expect("explicit integer tensor narrowing lowers");
    let lift = &crate::abi::device::TENSOR_ARITHMETIC;
    assert!(
        bytes
            .windows(lift.name.len())
            .any(|window| window == lift.name.as_bytes()),
        "the quotient still runs through the collecting lift entry"
    );
    let store = &crate::abi::device::TENSOR_STORE;
    assert!(
        !bytes
            .windows(store.name.len())
            .any(|window| window == store.name.as_bytes()),
        "the retag adds no store check"
    );
}

/// Lower one statement over declared locals on a device route, returning the emitted object bytes.
/// Tensor lifts are device-bridge operations, so the fixture always carries a route.
fn try_lower_device_statement(
    types: &TypeTable,
    locals: Vec<MirLocal>,
    statement: MirStatement,
) -> Result<Vec<u8>, crate::lower::Decline> {
    let vacuum = ty(types, Primitive::Void);
    let program = single_function(FunctionShape {
        params: Vec::new(),
        locals,
        temps: Vec::new(),
        statements: vec![statement],
        terminator: MirTerminatorKind::Return(None),
        return_ty: vacuum,
        error_ty: None,
        is_async: false,
        is_generator: false,
    });
    let interner = Interner::new();
    let route = crate::capability::DeviceRoute::default();
    let input = ProgramInput {
        structs: &StructMeta::default(),
        program: &program,
        types,
        interner: &interner,
        entry: Some(MirFunctionId(0)),
        tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
        cli_help: None,
        device: Some(&route),
    };
    lower_program(&input)
}

fn lower_device_statement(
    types: &TypeTable,
    locals: Vec<MirLocal>,
    statement: MirStatement,
) -> Vec<u8> {
    try_lower_device_statement(types, locals, statement).expect("device tensor statement lowers")
}

/// Comparison lifts yield a boolean mask of the operands' shape: every equality and
/// ordered code crosses through the extended arithmetic bridge under the boolean kind.
#[test]
fn tensor_comparison_lifts_store_a_boolean_mask() {
    let mut types = TypeTable::new();
    let element = types.primitive(Primitive::Float);
    let extent = types.intern_index(radix_types::IndexExpr::Literal(2));
    let shape = types.intern_index(radix_types::IndexExpr::Tuple(vec![extent]));
    let floats = MirType::semantic(types.intern(Type::Tensor(element, shape)));
    let flags =
        MirType::semantic(types.intern(Type::Tensor(types.primitive(Primitive::Bool), shape)));
    for op in [
        MirLiftOp::Eq,
        MirLiftOp::NotEq,
        MirLiftOp::Lt,
        MirLiftOp::Gt,
        MirLiftOp::LtEq,
        MirLiftOp::GtEq,
    ] {
        let statement = runtime_call(
            MirIntrinsic::TensorLift(op),
            vec![
                MirOperand::Place(MirPlace::local(MirLocalId(0))),
                MirOperand::Place(MirPlace::local(MirLocalId(1))),
            ],
            Some(MirPlace::local(MirLocalId(2))),
            flags,
        );
        let bytes = lower_device_statement(
            &types,
            vec![local(0, floats), local(1, floats), local(2, flags)],
            statement,
        );
        let symbol = &crate::abi::device::TENSOR_ARITHMETIC;
        assert!(names(&bytes, symbol.name), "{} stores a mask", symbol.name);
        assert!(crate::abi::device::collects_tensors(symbol));
    }
}

/// Mask logic combines boolean masks through the same extended bridge: `non` is unary,
/// and `et`/`aut` pair a mask tensor with a second mask or a boolean scalar broadcast.
#[test]
fn tensor_logic_lifts_combine_boolean_masks() {
    let mut types = TypeTable::new();
    let element = types.primitive(Primitive::Bool);
    let extent = types.intern_index(radix_types::IndexExpr::Literal(2));
    let shape = types.intern_index(radix_types::IndexExpr::Tuple(vec![extent]));
    let flags = MirType::semantic(types.intern(Type::Tensor(element, shape)));
    for (op, args) in [
        (
            MirLiftOp::Not,
            vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
        ),
        (
            MirLiftOp::And,
            vec![
                MirOperand::Place(MirPlace::local(MirLocalId(0))),
                MirOperand::Constant(MirConstant::Bool(true)),
            ],
        ),
        (
            MirLiftOp::Or,
            vec![
                MirOperand::Place(MirPlace::local(MirLocalId(0))),
                MirOperand::Place(MirPlace::local(MirLocalId(1))),
            ],
        ),
    ] {
        let statement = runtime_call(
            MirIntrinsic::TensorLift(op),
            args,
            Some(MirPlace::local(MirLocalId(2))),
            flags,
        );
        let bytes = lower_device_statement(
            &types,
            vec![local(0, flags), local(1, flags), local(2, flags)],
            statement,
        );
        let symbol = &crate::abi::device::TENSOR_ARITHMETIC;
        assert!(names(&bytes, symbol.name), "{} combines masks", symbol.name);
    }
}

/// Unary minus over u8 lanes keeps the operand's u8 element at the result store: the
/// negation crosses to the widening arithmetic bridge, whose runtime negates each lane in
/// the exact domain and checks the finished cell at the declared width, and is never an
/// inline negation at the lane width. This is the lowering half of the corpus case
/// `unary-minus-on-u8-lanes-traps-at-the-store`, whose trap wording the JIT bridge owns.
#[test]
fn unary_minus_over_u8_lanes_crosses_to_the_widening_arithmetic_bridge() {
    let mut types = TypeTable::new();
    let element = types.sized_numeric(Primitive::Int, NumericWidth::U8);
    let extent = types.intern_index(radix_types::IndexExpr::Literal(3));
    let shape = types.intern_index(radix_types::IndexExpr::Tuple(vec![extent]));
    let lanes = MirType::semantic(types.intern(Type::Tensor(element, shape)));
    let statement = runtime_call(
        MirIntrinsic::TensorLift(MirLiftOp::Neg),
        vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
        Some(MirPlace::local(MirLocalId(1))),
        lanes,
    );
    let bytes = lower_device_statement(&types, vec![local(0, lanes), local(1, lanes)], statement);
    let symbol = &crate::abi::device::TENSOR_ARITHMETIC;
    assert!(
        names(&bytes, symbol.name),
        "{} widens before negating",
        symbol.name
    );
    assert!(crate::abi::device::collects_tensors(symbol));
}

/// A mask select crosses one dedicated bridge entry: the mask carries its handle, each
/// branch a tensor of the same shape or a broadcast scalar cell, and the entry collects
/// tensors so operand roots are published before the call.
#[test]
fn tensor_select_picks_lanes_through_the_mask_bridge() {
    let mut types = TypeTable::new();
    let float = types.primitive(Primitive::Float);
    let flag = types.primitive(Primitive::Bool);
    let extent = types.intern_index(radix_types::IndexExpr::Literal(2));
    let shape = types.intern_index(radix_types::IndexExpr::Tuple(vec![extent]));
    let mask = MirType::semantic(types.intern(Type::Tensor(flag, shape)));
    let floats = MirType::semantic(types.intern(Type::Tensor(float, shape)));
    let locals = || {
        vec![
            local(0, mask),
            local(1, floats),
            local(2, floats),
            local(3, floats),
        ]
    };
    let tensor_branches = runtime_call(
        MirIntrinsic::TensorLift(MirLiftOp::Select),
        vec![
            MirOperand::Place(MirPlace::local(MirLocalId(0))),
            MirOperand::Place(MirPlace::local(MirLocalId(1))),
            MirOperand::Place(MirPlace::local(MirLocalId(2))),
        ],
        Some(MirPlace::local(MirLocalId(3))),
        floats,
    );
    let bytes = lower_device_statement(&types, locals(), tensor_branches);
    let symbol = &crate::abi::device::TENSOR_SELECT;
    assert!(names(&bytes, symbol.name), "{} picks lanes", symbol.name);
    assert!(crate::abi::device::collects_tensors(symbol));
    let scalar_branches = runtime_call(
        MirIntrinsic::TensorLift(MirLiftOp::Select),
        vec![
            MirOperand::Place(MirPlace::local(MirLocalId(0))),
            MirOperand::Constant(MirConstant::Float(1.0)),
            MirOperand::Constant(MirConstant::Float(0.0)),
        ],
        Some(MirPlace::local(MirLocalId(3))),
        floats,
    );
    let bytes = lower_device_statement(&types, locals(), scalar_branches);
    assert!(
        names(&bytes, symbol.name),
        "{} broadcasts scalars",
        symbol.name
    );
}

/// Coalescing crosses the same extended arithmetic entry as the mask codes: the left
/// cell is a tensor of optional elements (a handle like any other tensor), the right a
/// broadcast scalar of the inner carrier, and the result stores under the declared
/// inner element kind.
#[test]
fn tensor_coalesce_lift_fills_none_cells_through_the_arithmetic_bridge() {
    let mut types = TypeTable::new();
    let integer = types.primitive(Primitive::Int);
    let optional_integer = types.intern(Type::Option(integer));
    let extent = types.intern_index(radix_types::IndexExpr::Literal(2));
    let holey = MirType::semantic(types.intern(Type::Tensor(optional_integer, extent)));
    let whole = MirType::semantic(types.intern(Type::Tensor(integer, extent)));
    let statement = runtime_call(
        MirIntrinsic::TensorLift(MirLiftOp::Coalesce),
        vec![
            MirOperand::Place(MirPlace::local(MirLocalId(0))),
            MirOperand::Constant(MirConstant::Int(0)),
        ],
        Some(MirPlace::local(MirLocalId(1))),
        whole,
    );
    let bytes = lower_device_statement(&types, vec![local(0, holey), local(1, whole)], statement);
    let symbol = &crate::abi::device::TENSOR_ARITHMETIC;
    assert!(
        names(&bytes, symbol.name),
        "{} fills none cells",
        symbol.name
    );
    assert!(crate::abi::device::collects_tensors(symbol));
}

/// A shift and its built-in edge resolution stay lazy host views: the displacement crosses
/// the shift entry with its signed list, and `edge<clamp>` resolves the newest optional shift
/// through the built-in policy entry, so reads apply the runner's descriptor mapping instead of
/// copying or clamping in generated code.
#[test]
fn tensor_shift_and_builtin_edge_resolution_stay_lazy_bridge_views() {
    let mut types = TypeTable::new();
    let float = types.primitive(Primitive::Float);
    let integer = types.primitive(Primitive::Int);
    let extent = types.intern_index(radix_types::IndexExpr::Literal(4));
    let shape = types.intern_index(radix_types::IndexExpr::Tuple(vec![extent]));
    let tensor = MirType::semantic(types.intern(Type::Tensor(float, shape)));
    let offsets = MirType::semantic(types.array(integer));
    let locals = || vec![local(0, tensor), local(1, tensor), local(2, offsets)];
    let shift = runtime_call(
        MirIntrinsic::Collection(MirCollectionOp::TensorShift),
        vec![
            MirOperand::Place(MirPlace::local(MirLocalId(0))),
            MirOperand::Place(MirPlace::local(MirLocalId(2))),
        ],
        Some(MirPlace::local(MirLocalId(1))),
        tensor,
    );
    let bytes = lower_device_statement(&types, locals(), shift);
    let symbol = &crate::abi::device::TENSOR_SHIFT;
    assert!(names(&bytes, symbol.name), "{} shifts a view", symbol.name);
    assert!(crate::abi::device::collects_tensors(symbol));

    for policy in [
        MirBuiltinEdgePolicy::Clamp,
        MirBuiltinEdgePolicy::Reflect,
        MirBuiltinEdgePolicy::Wrap,
    ] {
        let limes = runtime_call(
            MirIntrinsic::TensorEdgePolicy(MirEdgePolicy::Builtin(policy)),
            vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
            Some(MirPlace::local(MirLocalId(1))),
            tensor,
        );
        let bytes = lower_device_statement(&types, locals(), limes);
        let symbol = &crate::abi::device::TENSOR_LIMES_BUILTIN;
        assert!(
            names(&bytes, symbol.name),
            "{} resolves {policy:?}",
            symbol.name
        );
        assert!(crate::abi::device::collects_tensors(symbol));
    }
}

/// A user edge policy crosses as two callback addresses: the remap and transform shims are
/// materialized for the bridge, which keeps both with the resolved view so an in-bounds read
/// bypasses them. The policy never resolves through the built-in symbol.
#[test]
fn custom_edge_policy_resolution_crosses_both_callback_addresses() {
    let mut types = TypeTable::new();
    let float = types.primitive(Primitive::Float);
    let integer = types.primitive(Primitive::Int);
    let offsets = types.array(integer);
    let extent = types.intern_index(IndexExpr::Literal(3));
    let shape = types.intern_index(IndexExpr::Tuple(vec![extent]));
    let tensor = MirType::semantic(types.intern(Type::Tensor(float, shape)));
    let floats = MirType::semantic(float);
    let coordinates = MirType::semantic(offsets);
    let receiver = MirType::semantic(types.intern(Type::Struct(radix_hir::DefId(9))));
    let parameter = |id: u32, ty: MirType| MirParam {
        local: MirLocalId(id),
        name: None,
        ty,
        mode: MirParamMode::Owned,
        span: sample_span(),
    };
    let callback = |id: u32, params: Vec<MirParam>, return_ty: MirType| {
        let result = params.last().map_or(MirLocalId(0), |param| param.local);
        MirFunction {
            id: MirFunctionId(id),
            source: None,
            name: None,
            locals: params
                .iter()
                .map(|param| local(param.local.0, param.ty))
                .collect(),
            params,
            temps: Vec::new(),
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: Vec::new(),
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                        result,
                    )))),
                    span: sample_span(),
                },
                span: sample_span(),
            }],
            return_ty,
            error_ty: None,
            is_async: false,
            is_generator: false,
            shader_stage: None,
            span: sample_span(),
        }
    };
    // A policy without a value transform passes a zero code pointer, not a second shim.
    let program_for = |transform: Option<MirFunctionId>| {
        let mut program = single_function(FunctionShape {
            params: Vec::new(),
            locals: vec![
                local(0, tensor),
                local(1, tensor),
                local(2, coordinates),
                local(3, tensor),
            ],
            temps: Vec::new(),
            statements: vec![
                runtime_call(
                    MirIntrinsic::Collection(MirCollectionOp::TensorShift),
                    vec![
                        MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        MirOperand::Place(MirPlace::local(MirLocalId(2))),
                    ],
                    Some(MirPlace::local(MirLocalId(1))),
                    tensor,
                ),
                runtime_call(
                    MirIntrinsic::TensorEdgePolicy(MirEdgePolicy::Custom {
                        policy_def: radix_hir::DefId(9),
                        remap: MirFunctionId(1),
                        transform,
                    }),
                    vec![MirOperand::Place(MirPlace::local(MirLocalId(1)))],
                    Some(MirPlace::local(MirLocalId(3))),
                    tensor,
                ),
            ],
            terminator: MirTerminatorKind::Return(None),
            return_ty: ty(&types, Primitive::Void),
            error_ty: None,
            is_async: false,
            is_generator: false,
        });
        program.functions.push(callback(
            1,
            vec![parameter(0, receiver), parameter(1, coordinates)],
            coordinates,
        ));
        if transform.is_some() {
            program.functions.push(callback(
                2,
                vec![
                    parameter(0, receiver),
                    parameter(1, coordinates),
                    parameter(2, floats),
                ],
                floats,
            ));
        }
        program
    };
    let interner = Interner::new();
    let route = crate::capability::DeviceRoute::default();
    let symbol = &crate::abi::device::TENSOR_LIMES_CUSTOM;
    for transform in [None, Some(MirFunctionId(2))] {
        let program = program_for(transform);
        let input = ProgramInput {
            structs: &StructMeta::default(),
            program: &program,
            types: &types,
            interner: &interner,
            entry: Some(MirFunctionId(0)),
            tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
            cli_help: None,
            device: Some(&route),
        };
        let bytes = lower_program(&input).expect("a custom edge policy lowers");
        assert!(
            names(&bytes, symbol.name),
            "{} resolves the custom policy {transform:?}",
            symbol.name
        );
        assert!(crate::abi::device::collects_tensors(symbol));
        assert!(
            !names(&bytes, crate::abi::device::TENSOR_LIMES_BUILTIN.name),
            "a custom policy does not resolve as a built-in"
        );
    }

    // These signatures cannot be called using the bridge ABI. In particular, a missing
    // receiver shifts every argument, and a failable callback returns an extra status.
    for invalid in 0..6 {
        let mut program = program_for(Some(MirFunctionId(2)));
        match invalid {
            0 => {
                program.functions[1].params.remove(0);
            }
            1 => program.functions[1].error_ty = Some(ty(&types, Primitive::Int)),
            2 => program.functions[1].is_generator = true,
            3 => program.functions[2].return_ty = ty(&types, Primitive::Int),
            4 => program.functions[1].is_async = true,
            _ => program.functions[2].is_async = true,
        }
        let input = ProgramInput {
            structs: &StructMeta::default(),
            program: &program,
            types: &types,
            interner: &interner,
            entry: Some(MirFunctionId(0)),
            tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
            cli_help: None,
            device: Some(&route),
        };
        let error = lower_program(&input).expect_err("invalid callback ABI must be declined");
        assert_eq!(error.shape, "tensor edge callback signature");
    }
}

/// A flat list of optional cells fills a tensor under the optional bridge kind: the
/// scalar from-flat symbol carries the list handle, so each optional cell crosses for
/// the bridge to decode, and the lanes symbol must not join.
#[test]
fn optional_tensor_from_flat_crosses_the_scalar_bridge_symbol() {
    let mut types = TypeTable::new();
    let integer = types.primitive(Primitive::Int);
    let optional_integer = types.intern(Type::Option(integer));
    let extent = types.intern_index(radix_types::IndexExpr::Literal(2));
    let holey = MirType::semantic(types.intern(Type::Tensor(optional_integer, extent)));
    let flat = MirType::semantic(types.intern(Type::Array(optional_integer)));
    let statement = runtime_call(
        MirIntrinsic::Collection(MirCollectionOp::TensorFromFlat),
        vec![
            MirOperand::Place(MirPlace::local(MirLocalId(0))),
            MirOperand::Place(MirPlace::local(MirLocalId(0))),
            MirOperand::Place(MirPlace::local(MirLocalId(0))),
        ],
        Some(MirPlace::local(MirLocalId(1))),
        holey,
    );
    let bytes = lower_device_statement(&types, vec![local(0, flat), local(1, holey)], statement);
    let symbol = &crate::abi::device::TENSOR_FROM_FLAT;
    assert!(
        names(&bytes, symbol.name),
        "{} carries the cells",
        symbol.name
    );
    let lanes = &crate::abi::device::TENSOR_FROM_FLAT_LANES;
    assert!(
        !names(&bytes, lanes.name),
        "optional cells are not register lanes"
    );
}

#[test]
fn optional_chain_calls_a_direct_method_only_on_the_present_path() {
    let mut types = TypeTable::new();
    let object_def = radix_hir::DefId(71);
    let object = MirType::semantic(types.intern(Type::Struct(object_def)));
    let optional_object = MirType::semantic(types.option(object.semantic_id()));
    let text = ty(&types, Primitive::String);
    let optional_text = MirType::semantic(types.option(text.semantic_id()));
    let vacuum = ty(&types, Primitive::Void);
    let mut interner = Interner::new();
    let result_text = interner.intern("present");

    let mut entry = single_function(FunctionShape {
        params: Vec::new(),
        locals: vec![local(0, optional_object), local(1, optional_text)],
        temps: Vec::new(),
        statements: vec![
            MirStatement {
                kind: MirStatementKind::Assign {
                    place: MirPlace::local(MirLocalId(0)),
                    value: MirValue {
                        id: MirValueId(0),
                        kind: MirValueKind::Option(MirOptionOp::None),
                        ty: optional_object,
                        span: sample_span(),
                    },
                },
                span: sample_span(),
            },
            MirStatement {
                kind: MirStatementKind::Assign {
                    place: MirPlace::local(MirLocalId(1)),
                    value: MirValue {
                        id: MirValueId(1),
                        kind: MirValueKind::Option(MirOptionOp::Chain {
                            base: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                            link: MirOptionChainLink::Call {
                                callee: MirCallee::definition(object_def),
                                args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                            },
                        }),
                        ty: optional_text,
                        span: sample_span(),
                    },
                },
                span: sample_span(),
            },
        ],
        terminator: MirTerminatorKind::Return(None),
        return_ty: vacuum,
        error_ty: None,
        is_async: false,
        is_generator: false,
    });
    entry.functions.push(MirFunction {
        id: MirFunctionId(1),
        source: Some(object_def),
        name: None,
        params: vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty: object,
            mode: MirParamMode::Owned,
            span: sample_span(),
        }],
        locals: vec![local(0, object)],
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: Vec::new(),
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Constant(MirConstant::String(
                    result_text,
                )))),
                span: sample_span(),
            },
            span: sample_span(),
        }],
        return_ty: text,
        error_ty: None,
        is_async: false,
        is_generator: false,
        shader_stage: None,
        span: sample_span(),
    });
    let object_file = emit_program(
        &entry,
        &types,
        &interner,
        Some(MirFunctionId(0)),
        ["true", "false", "none", "tuple"].map(str::to_owned),
        &StructMeta::default(),
    )
    .expect("optional direct method call lowers");
    assert_ne!(object_file.bytes.len(), 0);
}

#[test]
fn ledger_literals_index_store_lookup_and_equality_lower_to_ordered_runtime() {
    let mut types = TypeTable::new();
    let text = types.primitive(Primitive::String);
    let number = ty(&types, Primitive::Int);
    let boolean = ty(&types, Primitive::Bool);
    let vacuum = ty(&types, Primitive::Void);
    let ledger = MirType::semantic(types.intern(Type::Ledger(text, number.semantic_id())));
    let mut interner = Interner::new();
    let key = MirOperand::Constant(MirConstant::String(interner.intern("a")));
    let projected = MirPlace {
        base: MirPlaceBase::Local(MirLocalId(0)),
        projections: vec![MirProjection::Index(key.clone())],
    };
    let mut statements: Vec<_> = (0..2)
        .map(|id| MirStatement {
            kind: MirStatementKind::Construct {
                destination: MirPlace::local(MirLocalId(id)),
                aggregate: MirAggregate {
                    kind: MirAggregateKind::Map,
                    ty: ledger,
                    fields: MirAggregateFields::Keyed(vec![MirKeyValueOperand {
                        key: key.clone(),
                        value: MirOperand::Constant(MirConstant::Int(1)),
                    }]),
                },
            },
            span: sample_span(),
        })
        .collect();
    statements.push(MirStatement {
        kind: MirStatementKind::Assign {
            place: projected.clone(),
            value: MirValue {
                id: MirValueId(0),
                kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(3))),
                ty: number,
                span: sample_span(),
            },
        },
        span: sample_span(),
    });
    statements.push(runtime_call(
        MirIntrinsic::Diagnostic(MirDiagnosticKind::Print),
        vec![MirOperand::Place(projected)],
        None,
        vacuum,
    ));
    for (id, op) in [(1, MirBinOp::Eq), (2, MirBinOp::NotEq)] {
        statements.push(MirStatement {
            kind: MirStatementKind::Assign {
                place: MirPlace::local(MirLocalId(2)),
                value: MirValue {
                    id: MirValueId(id),
                    kind: MirValueKind::Binary {
                        op,
                        lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        rhs: MirOperand::Place(MirPlace::local(MirLocalId(1))),
                    },
                    ty: boolean,
                    span: sample_span(),
                },
            },
            span: sample_span(),
        });
    }
    let program = single_function(FunctionShape {
        params: Vec::new(),
        locals: vec![local(0, ledger), local(1, ledger), local(2, boolean)],
        temps: Vec::new(),
        statements,
        terminator: MirTerminatorKind::Return(None),
        return_ty: vacuum,
        error_ty: None,
        is_async: false,
        is_generator: false,
    });
    let verdict = crate::capability::classify_with_types(&program, &types);
    assert!(verdict.is_capable(), "{verdict:?}");
    let object = emit_program(
        &program,
        &types,
        &interner,
        Some(MirFunctionId(0)),
        ["true", "false", "none", "tuple"].map(str::to_owned),
        &StructMeta::default(),
    )
    .expect("ledger operations lower");
    for symbol in [
        crate::abi::MAP_NEW,
        crate::abi::MAP_SET,
        crate::abi::MAP_GET,
        crate::abi::LEDGER_EQ,
    ] {
        assert!(
            object
                .bytes
                .windows(symbol.name.len())
                .any(|window| window == symbol.name.as_bytes()),
            "missing {}",
            symbol.name
        );
    }
}

#[test]
fn tensor_extremum_reductions_lower_through_the_optional_result_bridge() {
    let mut types = TypeTable::new();
    let float = types.primitive(Primitive::Float);
    let extent = types.intern_index(radix_types::IndexExpr::Literal(4));
    let tensor = MirType::semantic(types.intern(Type::Tensor(float, extent)));
    let optional_float = MirType::semantic(types.intern(Type::Option(float)));
    let program = single_function(FunctionShape {
        params: Vec::new(),
        locals: vec![local(0, tensor), local(1, optional_float)],
        temps: Vec::new(),
        statements: vec![runtime_call(
            MirIntrinsic::Collection(MirCollectionOp::TensorMax),
            vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
            Some(MirPlace::local(MirLocalId(1))),
            optional_float,
        )],
        terminator: MirTerminatorKind::Return(None),
        return_ty: ty(&types, Primitive::Void),
        error_ty: None,
        is_async: false,
        is_generator: false,
    });
    let interner = Interner::new();
    let route = crate::capability::DeviceRoute::default();
    let input = ProgramInput {
        structs: &StructMeta::default(),
        program: &program,
        types: &types,
        interner: &interner,
        entry: Some(MirFunctionId(0)),
        tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
        cli_help: None,
        device: Some(&route),
    };
    let bytes = lower_program(&input).expect("tensor extrema lower to the host bridge");
    let symbol = crate::abi::device::TENSOR_EXTREMUM.name;
    assert!(
        bytes
            .windows(symbol.len())
            .any(|window| window == symbol.as_bytes())
    );
}

#[test]
fn mixed_decimal_float_comparisons_lower_in_both_operand_orders() {
    let mut types = TypeTable::new();
    let decimal = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::D64));
    let float = ty(&types, Primitive::Float);
    let boolean = ty(&types, Primitive::Bool);
    for op in [
        MirBinOp::Eq,
        MirBinOp::NotEq,
        MirBinOp::Lt,
        MirBinOp::Gt,
        MirBinOp::LtEq,
        MirBinOp::GtEq,
    ] {
        for flipped in [false, true] {
            let left = MirOperand::Place(MirPlace::local(MirLocalId(u32::from(flipped))));
            let right = MirOperand::Place(MirPlace::local(MirLocalId(u32::from(!flipped))));
            let program = single_function(FunctionShape {
                params: Vec::new(),
                locals: vec![local(0, decimal), local(1, float)],
                temps: vec![MirTemp {
                    id: MirTempId(0),
                    ty: boolean,
                    span: sample_span(),
                }],
                statements: vec![
                    MirStatement {
                        kind: MirStatementKind::Assign {
                            place: MirPlace::local(MirLocalId(0)),
                            value: MirValue {
                                id: MirValueId(0),
                                kind: MirValueKind::Operand(MirOperand::Constant(
                                    MirConstant::Int(10_000_000),
                                )),
                                ty: decimal,
                                span: sample_span(),
                            },
                        },
                        span: sample_span(),
                    },
                    MirStatement {
                        kind: MirStatementKind::Assign {
                            place: MirPlace::local(MirLocalId(1)),
                            value: MirValue {
                                id: MirValueId(1),
                                kind: MirValueKind::Operand(MirOperand::Constant(
                                    MirConstant::Float(0.1),
                                )),
                                ty: float,
                                span: sample_span(),
                            },
                        },
                        span: sample_span(),
                    },
                    MirStatement {
                        kind: MirStatementKind::Assign {
                            place: MirPlace::temp(MirTempId(0)),
                            value: MirValue {
                                id: MirValueId(2),
                                kind: MirValueKind::Binary {
                                    op,
                                    lhs: left,
                                    rhs: right,
                                },
                                ty: boolean,
                                span: sample_span(),
                            },
                        },
                        span: sample_span(),
                    },
                ],
                terminator: MirTerminatorKind::Return(None),
                return_ty: ty(&types, Primitive::Void),
                error_ty: None,
                is_async: false,
                is_generator: false,
            });
            let object = emit_program(
                &program,
                &types,
                &Interner::new(),
                Some(MirFunctionId(0)),
                ["true", "false", "none", "tuple"].map(str::to_owned),
                &StructMeta::default(),
            )
            .expect("mixed decimal comparisons lower");
            assert!(
                object
                    .bytes
                    .windows(crate::abi::DEC_FLOAT_COMPARE.name.len())
                    .any(|bytes| bytes == crate::abi::DEC_FLOAT_COMPARE.name.as_bytes())
            );
        }
    }
}

/// The oracle preserves the tensor cell even across declared element types. A handle move
/// must not introduce a flatten/rebuild, allocation, or conversion loop.
#[test]
fn tensor_conversion_preserves_the_handle_without_runtime_work() {
    let mut types = TypeTable::new();
    let shape = types.intern_index(radix_types::IndexExpr::Tuple(Vec::new()));
    let integer = types.primitive(Primitive::Int);
    let float = types.primitive(Primitive::Float);
    let tensors = [integer, float]
        .map(|element| MirType::semantic(types.intern(Type::Tensor(element, shape))));
    let route = crate::capability::DeviceRoute::default();
    let interner = Interner::new();
    for (source, target) in [(tensors[0], tensors[1]), (tensors[1], tensors[0])] {
        let mut program = single_function(FunctionShape {
            params: vec![MirParam {
                local: MirLocalId(0),
                name: None,
                ty: source,
                mode: MirParamMode::Owned,
                span: sample_span(),
            }],
            locals: vec![local(0, source), local(1, target)],
            temps: Vec::new(),
            statements: vec![runtime_call(
                MirIntrinsic::Convert(MirConversion {
                    store: None,
                    flavor: MirConversionFlavor::Runtime,
                    source_ty: source,
                    target_ty: target,
                    params: Vec::new(),
                    recovery: None,
                    recovery_block: None,
                    struct_defaults: Vec::new(),
                }),
                vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                Some(MirPlace::local(MirLocalId(1))),
                target,
            )],
            terminator: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                MirLocalId(1),
            )))),
            return_ty: target,
            error_ty: None,
            is_async: false,
            is_generator: false,
        });
        let mut entry = program.functions[0].clone();
        entry.id = MirFunctionId(1);
        entry.params.clear();
        entry.return_ty = ty(&types, Primitive::Void);
        entry.blocks[0].terminator.kind = MirTerminatorKind::Return(None);
        entry.blocks[0].statements = vec![
            MirStatement {
                kind: MirStatementKind::Construct {
                    destination: MirPlace::local(MirLocalId(0)),
                    aggregate: MirAggregate {
                        kind: MirAggregateKind::Tensor,
                        ty: source,
                        fields: MirAggregateFields::Ordered(Vec::new()),
                    },
                },
                span: sample_span(),
            },
            MirStatement {
                kind: MirStatementKind::Call {
                    destination: Some(MirPlace::local(MirLocalId(1))),
                    callee: MirCallee::Function(MirFunctionId(0)),
                    args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                },
                span: sample_span(),
            },
        ];
        program.functions.push(entry);
        let verdict = crate::capability::classify_with_types_and_device(&program, &types, &route);
        assert!(verdict.is_capable(), "{verdict:?}");
        assert!(!crate::capability::classify_with_types(&program, &types).is_capable());
        let input = ProgramInput {
            structs: &StructMeta::default(),
            program: &program,
            types: &types,
            interner: &interner,
            entry: Some(MirFunctionId(1)),
            tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
            cli_help: None,
            device: Some(&route),
        };
        CAPTURED_IR.with_borrow_mut(|captured| *captured = Some(Vec::new()));
        let object = lower_program(&input).expect("tensor handle conversion lowers");
        assert!(!names(&object, crate::abi::device::TENSOR_FROM_FLAT.name));
        assert!(!names(&object, crate::abi::device::TENSOR_FLATTEN.name));
        let functions = CAPTURED_IR.with_borrow_mut(|captured| captured.take().unwrap());
        let body = &functions[1];
        // Only root-frame bookkeeping and the return pin are needed, not tensor data access.
        let return_line = body
            .lines()
            .find(|line| line.trim_start().starts_with("return "))
            .expect("the function returns its tensor handle");
        let returned = return_line.trim().strip_prefix("return ").unwrap();
        assert!(
            returned == "v1" || body.contains(&format!("{returned} -> v1")),
            "{body}"
        );
    }
}

/// Vectors use the list carrier already: construction and conversion must not add a lane loop,
/// another list, or extra bridge calls compared with the existing flat-list route.
#[test]
fn vector_tensor_conversion_emits_the_existing_flat_list_path() {
    let mut bodies = Vec::new();
    for vector in [false, true] {
        let mut types = TypeTable::new();
        let element = types.sized_numeric(Primitive::Int, NumericWidth::I32);
        let extent = types.intern_index(radix_types::IndexExpr::Literal(2));
        let shape = types.intern_index(radix_types::IndexExpr::Tuple(vec![extent]));
        let source = if vector {
            types.intern(Type::Vector(element, extent))
        } else {
            types.array(element)
        };
        let source = MirType::semantic(source);
        let tensor = MirType::semantic(types.intern(Type::Tensor(element, shape)));
        let construct = |id, kind, ty, fields| MirStatement {
            kind: MirStatementKind::Construct {
                destination: MirPlace::local(MirLocalId(id)),
                aggregate: MirAggregate {
                    kind,
                    ty,
                    fields: MirAggregateFields::Ordered(fields),
                },
            },
            span: sample_span(),
        };
        let program = single_function(FunctionShape {
            params: Vec::new(),
            locals: vec![local(0, source), local(1, tensor), local(2, tensor)],
            temps: Vec::new(),
            statements: vec![
                construct(
                    0,
                    if vector {
                        MirAggregateKind::Vector
                    } else {
                        MirAggregateKind::Array
                    },
                    source,
                    [7, 42]
                        .map(|value| {
                            MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(value)))
                        })
                        .to_vec(),
                ),
                construct(2, MirAggregateKind::Tensor, tensor, Vec::new()),
                runtime_call(
                    MirIntrinsic::Convert(MirConversion {
                        store: None,
                        flavor: MirConversionFlavor::Runtime,
                        source_ty: source,
                        target_ty: tensor,
                        params: Vec::new(),
                        // Recovery keeps the source-specific diagnostic bytes out of the
                        // comparison while retaining the count-check branch itself.
                        recovery: Some(MirOperand::Place(MirPlace::local(MirLocalId(2)))),
                        recovery_block: None,
                        struct_defaults: Vec::new(),
                    }),
                    vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                    Some(MirPlace::local(MirLocalId(1))),
                    tensor,
                ),
            ],
            terminator: MirTerminatorKind::Return(None),
            return_ty: ty(&types, Primitive::Void),
            error_ty: None,
            is_async: false,
            is_generator: false,
        });
        let interner = Interner::new();
        let route = crate::capability::DeviceRoute::default();
        let input = ProgramInput {
            structs: &StructMeta::default(),
            program: &program,
            types: &types,
            interner: &interner,
            entry: Some(MirFunctionId(0)),
            tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
            cli_help: None,
            device: Some(&route),
        };
        CAPTURED_IR.with_borrow_mut(|captured| *captured = Some(Vec::new()));
        let object = lower_program(&input).expect("flat tensor conversion lowers");
        assert!(names(&object, crate::abi::device::TENSOR_FROM_FLAT.name));
        bodies.push(CAPTURED_IR.with_borrow_mut(|captured| captured.take().unwrap()));
    }
    assert_eq!(
        bodies[0], bodies[1],
        "vectors must reuse the list's bulk path"
    );
}

fn matrix_access_fixture(rows: u8, columns: u8) -> (MirProgram, TypeTable) {
    let mut types = TypeTable::new();
    let number = ty(&types, Primitive::Int);
    let row_count = types.intern_index(radix_types::IndexExpr::Literal(u64::from(rows)));
    let column_count = types.intern_index(radix_types::IndexExpr::Literal(u64::from(columns)));
    let shape = types.intern_index(radix_types::IndexExpr::Tuple(vec![row_count, column_count]));
    let matrix = MirType::semantic(types.intern(Type::Matrix(number.semantic_id(), shape)));
    let projection = MirProjection::MatrixCell {
        row: rows.saturating_sub(1),
        column: columns.saturating_sub(1),
    };
    let mut program = list_access_program(&types, matrix, number, &projection);
    let MirStatementKind::Construct { aggregate, .. } =
        &mut program.functions[0].blocks[0].statements[0].kind
    else {
        unreachable!();
    };
    aggregate.kind = MirAggregateKind::Matrix;
    aggregate.fields = MirAggregateFields::Ordered(
        (0..u64::from(rows) * u64::from(columns))
            .map(|n| {
                MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(
                    i64::try_from(n).unwrap(),
                )))
            })
            .collect(),
    );
    if rows == 0 || columns == 0 {
        program.functions[0].blocks[0].statements.truncate(1);
    }
    (program, types)
}

#[test]
fn rectangular_matrix_cells_and_empty_axes_lower_without_a_device_bridge() {
    for (rows, columns) in [(2, 3), (0, 3), (2, 0)] {
        let (program, types) = matrix_access_fixture(rows, columns);
        let object = emit_program(
            &program,
            &types,
            &Interner::new(),
            Some(MirFunctionId(0)),
            ["true", "false", "none", "tuple"].map(str::to_owned),
            &StructMeta::default(),
        )
        .expect("host matrix lowers");
        assert!(names(&object.bytes, "__faber_clif_v1_list_new"));
        if rows > 0 && columns > 0 {
            assert!(names(&object.bytes, "__faber_clif_v1_list_get"));
            assert!(names(&object.bytes, "__faber_clif_v1_list_set"));
        }
        assert!(!names(&object.bytes, "__faber_clif_v1_tensor"));
    }
}

#[test]
fn matrix_fixture_boundary_refuses_bad_cell_counts_and_out_of_shape_cells() {
    for bad_count in [true, false] {
        let (mut program, types) = matrix_access_fixture(2, 3);
        let statements = &mut program.functions[0].blocks[0].statements;
        if bad_count {
            let MirStatementKind::Construct { aggregate, .. } = &mut statements[0].kind else {
                unreachable!()
            };
            aggregate.fields = MirAggregateFields::Ordered(Vec::new());
        } else {
            let MirStatementKind::Assign { place, .. } = &mut statements[2].kind else {
                unreachable!()
            };
            place.projections = vec![MirProjection::MatrixCell { row: 2, column: 0 }];
        }
        let error = emit_program(
            &program,
            &types,
            &Interner::new(),
            Some(MirFunctionId(0)),
            ["true", "false", "none", "tuple"].map(str::to_owned),
            &StructMeta::default(),
        )
        .expect_err("malformed matrix fixture declines");
        let wanted = if bad_count {
            "matrix construct cell count"
        } else {
            "matrix cell outside shape"
        };
        assert!(format!("{error:?}").contains(wanted));
    }
}

#[test]
fn explicit_numeric_tensor_conversions_lower_through_tensor_map() {
    let mut types = TypeTable::new();
    let i8_ty = types.sized_numeric(Primitive::Int, NumericWidth::I8);
    let i32_ty = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let i64_ty = types.sized_numeric(Primitive::Int, NumericWidth::I64);
    let f64_ty = types.primitive(Primitive::Float);
    let extent = types.intern_index(radix_types::IndexExpr::Literal(2));
    let shape = types.intern_index(radix_types::IndexExpr::Tuple(vec![extent]));

    let ti8 = MirType::semantic(types.intern(Type::Tensor(i8_ty, shape)));
    let ti32 = MirType::semantic(types.intern(Type::Tensor(i32_ty, shape)));
    let ti64 = MirType::semantic(types.intern(Type::Tensor(i64_ty, shape)));
    let tf64 = MirType::semantic(types.intern(Type::Tensor(f64_ty, shape)));

    // Widening (i32 -> i64), float/int (i32 -> f64, f64 -> i32), checked narrowing (i64 -> i8).
    for (source, target) in [(ti32, ti64), (ti32, tf64), (tf64, ti32), (ti64, ti8)] {
        let statement = runtime_call(
            MirIntrinsic::Convert(MirConversion {
                store: None,
                flavor: MirConversionFlavor::Runtime,
                source_ty: source,
                target_ty: target,
                params: Vec::new(),
                recovery: None,
                recovery_block: None,
                struct_defaults: Vec::new(),
            }),
            vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
            Some(MirPlace::local(MirLocalId(1))),
            target,
        );
        let bytes =
            lower_device_statement(&types, vec![local(0, source), local(1, target)], statement);
        assert!(
            names(&bytes, crate::abi::device::TENSOR_MAP.name),
            "explicit numeric tensor conversion must lower through TENSOR_MAP"
        );
    }
}

#[test]
fn tensor_unary_activations_lower_through_tensor_map_and_refuse_mismatched_math() {
    let mut types = TypeTable::new();
    let element = types.primitive(Primitive::Float);
    let extent = types.intern_index(IndexExpr::Literal(2));
    let shape = types.intern_index(IndexExpr::Tuple(vec![extent]));
    let tensor = MirType::semantic(types.intern(Type::Tensor(element, shape)));

    let statement = |op| MirStatement {
        kind: MirStatementKind::Assign {
            place: MirPlace::local(MirLocalId(1)),
            value: MirValue {
                id: MirValueId(0),
                kind: MirValueKind::Unary {
                    op,
                    operand: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                },
                ty: tensor,
                span: sample_span(),
            },
        },
        span: sample_span(),
    };
    let locals = || vec![local(0, tensor), local(1, tensor)];

    for op in [
        MirUnOp::Gelu,
        MirUnOp::Tanh,
        MirUnOp::Relu,
        MirUnOp::Exp,
        MirUnOp::Log,
        MirUnOp::Sqrt,
    ] {
        let bytes = lower_device_statement(&types, locals(), statement(op));
        assert!(
            names(&bytes, crate::abi::device::TENSOR_MAP.name),
            "tensor unary {op:?} must lower through TENSOR_MAP"
        );
    }

    for op in [MirUnOp::F16Round] {
        let error = try_lower_device_statement(&types, locals(), statement(op))
            .expect_err("tensor unary with mismatched or absent map semantics must decline");
        assert_eq!(error.slug, Some("clif_unary_operation_on_not_yet"));
    }
}

#[test]
fn tensor_unary_sqrt_refuses_integer_elements() {
    let mut types = TypeTable::new();
    let extent = types.intern_index(IndexExpr::Literal(2));
    let shape = types.intern_index(IndexExpr::Tuple(vec![extent]));
    let integer = types.primitive(Primitive::Int);
    let float = types.primitive(Primitive::Float);
    let input = MirType::semantic(types.intern(Type::Tensor(integer, shape)));
    let output = MirType::semantic(types.intern(Type::Tensor(float, shape)));
    let statement = MirStatement {
        kind: MirStatementKind::Assign {
            place: MirPlace::local(MirLocalId(1)),
            value: MirValue {
                id: MirValueId(0),
                kind: MirValueKind::Unary {
                    op: MirUnOp::Sqrt,
                    operand: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                },
                ty: output,
                span: sample_span(),
            },
        },
        span: sample_span(),
    };
    let error =
        try_lower_device_statement(&types, vec![local(0, input), local(1, output)], statement)
            .expect_err("integer tensor sqrt must not use the input kind for a float result");
    assert_eq!(error.slug, Some("clif_tensor_unary_element_kind_not_yet"));
}

/// Reverse-AD VJPs bind their scalar float constants at the tensor element type, so
/// clif-jit lowers the binding; a constant bound at the tensor type itself still
/// declines, keeping the host-half refusal that caught tensor-typed VJP literals.
#[test]
fn scalar_float_constants_lower_to_element_slots_and_refuse_tensor_places() {
    let mut types = TypeTable::new();
    let element = types.primitive(Primitive::Float);
    let float = MirType::semantic(element);
    let extent = types.intern_index(IndexExpr::Literal(2));
    let tensor = MirType::semantic(types.intern(Type::Tensor(element, extent)));
    let assign = |ty| MirStatement {
        kind: MirStatementKind::Assign {
            place: MirPlace::local(MirLocalId(1)),
            value: MirValue {
                id: MirValueId(0),
                kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Float(7.5))),
                ty,
                span: sample_span(),
            },
        },
        span: sample_span(),
    };

    lower_device_statement(
        &types,
        vec![local(0, tensor), local(1, float)],
        assign(float),
    );

    let error = try_lower_device_statement(
        &types,
        vec![local(0, tensor), local(1, tensor)],
        assign(tensor),
    )
    .expect_err("a float constant bound at the tensor type must decline");
    assert_eq!(error.slug, None);
    assert!(error.shape.contains("Float to Tensor"));
}

#[test]
fn a_witness_ended_range_uses_its_integer_carrier() {
    let mut types = TypeTable::new();
    let zero = types.intern_index(IndexExpr::Literal(0));
    let n = types.intern_index(IndexExpr::Param(radix_lexer::Symbol(1)));
    let witness = types.witness_ranged_int(IntPolicy::Trapping, NumericWidth::I32, zero, n);
    assert_eq!(
        crate::lower::rep_of(&types, MirType::semantic(witness)),
        Ok(Rep::Int),
        "the store applies the run-time witness check on top of the width carrier"
    );
}

#[test]
fn text_to_ranged_float_conversion_imports_both_conversion_and_float_store_traps() {
    let mut types = TypeTable::new();
    let text = MirType::semantic(types.primitive(Primitive::String));
    let ranged = MirType::semantic(types.ranged_float(
        radix_types::FloatPolicy::Trapping,
        NumericWidth::F32,
        0.0,
        1.0,
        true,
    ));
    let mut interner = Interner::new();
    let raw = interner.intern("1.5");
    let program = single_function(FunctionShape {
        params: Vec::new(),
        locals: vec![local(0, ranged)],
        temps: Vec::new(),
        statements: vec![runtime_call(
            MirIntrinsic::Convert(MirConversion {
                store: None,
                flavor: MirConversionFlavor::Runtime,
                source_ty: text,
                target_ty: ranged,
                params: Vec::new(),
                recovery: None,
                recovery_block: None,
                struct_defaults: Vec::new(),
            }),
            vec![MirOperand::Constant(MirConstant::String(raw))],
            Some(MirPlace::local(MirLocalId(0))),
            ranged,
        )],
        terminator: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
            MirLocalId(0),
        )))),
        return_ty: ranged,
        error_ty: None,
        is_async: false,
        is_generator: false,
    });
    let object = emit_program(
        &program,
        &types,
        &interner,
        Some(MirFunctionId(0)),
        ["true", "false", "none", "tuple"].map(str::to_owned),
        &StructMeta::default(),
    )
    .expect("text-to-ranged-float conversion lowers");

    assert!(
        names(&object.bytes, crate::abi::TRAP_CONVERSION_STATUS.name),
        "an uncaught parse failure traps with its status-mapped coded line"
    );
    assert!(
        names(&object.bytes, crate::abi::TRAP_FLOAT_STORE.name),
        "valid parsed out-of-range values must take the exit-70 float-store trap"
    );
}

#[test]
fn an_uncaught_familied_conversion_imports_the_fault_trap() {
    let mut types = TypeTable::new();
    let text = ty(&types, Primitive::String);
    let ascii = ty(&types, Primitive::Ascii);
    let mut interner = Interner::new();
    let raw = interner.intern("abc");
    let program = single_function(FunctionShape {
        params: Vec::new(),
        locals: vec![local(0, ascii)],
        temps: Vec::new(),
        statements: vec![runtime_call(
            MirIntrinsic::Convert(MirConversion {
                store: None,
                flavor: MirConversionFlavor::Runtime,
                source_ty: text,
                target_ty: ascii,
                params: Vec::new(),
                recovery: None,
                recovery_block: None,
                struct_defaults: Vec::new(),
            }),
            vec![MirOperand::Constant(MirConstant::String(raw))],
            Some(MirPlace::local(MirLocalId(0))),
            ascii,
        )],
        terminator: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
            MirLocalId(0),
        )))),
        return_ty: ascii,
        error_ty: None,
        is_async: false,
        is_generator: false,
    });
    let object = emit_program(
        &program,
        &types,
        &interner,
        Some(MirFunctionId(0)),
        ["true", "false", "none", "tuple"].map(str::to_owned),
        &StructMeta::default(),
    )
    .expect("text-to-ascii conversion lowers");

    assert!(
        names(&object.bytes, crate::abi::TRAP_CONVERSION_FAULT.name),
        "an uncaught familied conversion traps with the coded fault symbol"
    );
}

/// Build a store-conversion statement that lands `value` in `cell` through a
/// checked store site (`kind` naming `slot`), the shape mir-lower emits for a
/// value stored into a typed integer cell. A `Some` symbol must be interned in
/// the interner the program is emitted with.
fn non_native_store_statement(
    types: &mut TypeTable,
    cell_ty: MirType,
    destination: MirLocalId,
    kind: radix_hir::HirStoreKind,
    slot: Option<radix_lexer::Symbol>,
    value: i64,
) -> MirStatement {
    let number = ty(types, Primitive::Int);
    let site = radix_hir::HirStoreSite {
        kind,
        slot,
        inferred_from: None,
        inferred_text: None,
    };
    runtime_call(
        MirIntrinsic::Convert(MirConversion {
            store: Some(site),
            flavor: MirConversionFlavor::Runtime,
            source_ty: number,
            target_ty: cell_ty,
            params: Vec::new(),
            recovery: None,
            recovery_block: None,
            struct_defaults: Vec::new(),
        }),
        vec![MirOperand::Constant(MirConstant::Int(value))],
        Some(MirPlace::local(destination)),
        cell_ty,
    )
}

/// The instruction code of one CLIF line, comment stripped and trimmed.
fn clif_code(line: &str) -> &str {
    line.split(';').next().unwrap_or(line).trim()
}

/// The `vN` result a value instruction line defines.
fn clif_result(line: &str) -> &str {
    clif_code(line)
        .split_once(" = ")
        .map(|(result, _)| result)
        .unwrap_or_else(|| panic!("no result value in {line}"))
}

/// The defining line of `vN` in a captured body, if present.
fn clif_def<'b>(body: &'b str, value: &str) -> Option<&'b str> {
    body.lines()
        .find(|line| clif_code(line).starts_with(&format!("{value} = ")))
}

/// Parse one CLIF integer constant: hexadecimal with underscore separators, or decimal.
fn clif_int(literal: &str) -> i64 {
    let literal = literal.trim();
    if let Some(hex) = literal.strip_prefix("0x") {
        i64::from_str_radix(&hex.replace('_', ""), 16)
            .unwrap_or_else(|_| panic!("malformed CLIF hex constant {literal}"))
    } else {
        literal
            .replace('_', "")
            .parse()
            .unwrap_or_else(|_| panic!("malformed CLIF constant {literal}"))
    }
}

/// The integer constant the defining `iconst` of `vN` carries.
fn clif_const(body: &str, value: &str) -> i64 {
    let definition =
        clif_def(body, value).unwrap_or_else(|| panic!("no definition of {value} in {body}"));
    let after = definition
        .split_once(" = ")
        .map(|(_, rest)| rest)
        .unwrap_or_else(|| panic!("no constant in {definition}"));
    let constant = after
        .strip_prefix("iconst.i64 ")
        .or_else(|| after.strip_prefix("iconst.i8 "))
        .unwrap_or_else(|| panic!("{value} is not an iconst: {definition}"));
    clif_int(constant)
}

/// The operand pair of an `icmp` line, as (first, second).
fn icmp_operands(line: &str) -> Option<(&str, &str)> {
    let code = clif_code(line);
    let rest = code.split_once(" = ")?.1.strip_prefix("icmp ")?;
    let (_, operands) = rest.split_once(' ')?;
    let (first, second) = operands.split_once(", ")?;
    Some((first.trim(), second.trim()))
}

/// The `icmp <cond>` line in `body` whose operands are defined by `iconst`s
/// equal to `value` and `bound`, in that order: the exact comparison of
/// `value` against `bound`.
fn exact_icmp<'b>(body: &'b str, cond: &str, value: i64, bound: i64) -> &'b str {
    body.lines()
        .find(|line| {
            let Some((value_operand, bound_operand)) = icmp_operands(line) else {
                return false;
            };
            clif_code(line).contains(&format!("icmp {cond} "))
                && clif_const(body, value_operand) == value
                && clif_const(body, bound_operand) == bound
        })
        .unwrap_or_else(|| panic!("missing icmp {cond} of {value} against {bound}\n{body}"))
}

/// The operand pair of a `bor` line.
fn bor_operands(line: &str) -> Option<(&str, &str)> {
    let code = clif_code(line);
    let operands = code.split_once(" = ")?.1.strip_prefix("bor ")?;
    let (first, second) = operands.split_once(", ")?;
    Some((first, second))
}

/// The (condition, taken, fallthrough) blocks of a `brif` line.
fn brif_parts(line: &str) -> Option<(&str, &str, &str)> {
    let rest = clif_code(line).strip_prefix("brif ")?;
    let mut parts = rest.split(',').map(str::trim);
    let condition = parts.next()?;
    let taken = parts.next()?;
    let fallthrough = parts.next()?;
    Some((condition, taken, fallthrough))
}

/// The argument list of a `call` line.
fn call_args(line: &str) -> Vec<&str> {
    let code = clif_code(line);
    let inside = code
        .split_once('(')
        .and_then(|(_, rest)| rest.split_once(')'))
        .map(|(arguments, _)| arguments)
        .unwrap_or_else(|| panic!("malformed call line {line}"));
    inside.split(',').map(str::trim).collect()
}

/// The `(header, lines)` blocks of a captured body, preamble skipped.
fn clif_blocks(body: &str) -> Vec<(&str, Vec<&str>)> {
    let mut blocks = Vec::new();
    for line in body.lines() {
        if line.starts_with("block") && line.ends_with(':') {
            blocks.push((line.trim_end_matches(':'), Vec::new()));
        } else if let Some((_, lines)) = blocks.last_mut() {
            lines.push(line);
        }
    }
    blocks
}

/// The two comparisons combine and branch into the cold block whose store-trap
/// call carries `value`, the byte length of `suffix` and `unsigned`, with the
/// backstop `trap` after the call.
fn assert_reaches_trap_block(
    body: &str,
    below: &str,
    above: &str,
    value: i64,
    suffix: &str,
    unsigned: i64,
) {
    let below_result = clif_result(below);
    let above_result = clif_result(above);
    let combined = body
        .lines()
        .find(|line| {
            bor_operands(line).is_some_and(|(left, right)| {
                (left, right) == (below_result, above_result)
                    || (left, right) == (above_result, below_result)
            })
        })
        .unwrap_or_else(|| {
            panic!("no combined comparison of {below_result} and {above_result}\n{body}")
        });
    let combined_result = clif_result(combined);
    let branch = body
        .lines()
        .find(|line| brif_parts(line).is_some_and(|(condition, _, _)| condition == combined_result))
        .unwrap_or_else(|| panic!("the combined comparison must branch\n{body}"));
    let (_, taken, _) = brif_parts(branch).expect("the branch parses");
    let (header, lines) = clif_blocks(body)
        .into_iter()
        .find(|(header, _)| header.split(['(', ' ']).next().unwrap_or(header) == taken)
        .unwrap_or_else(|| panic!("the taken block {taken} must exist\n{body}"));
    assert!(
        header.contains("cold"),
        "the trap block must be cold: {header}"
    );
    let call = lines
        .iter()
        .find(|line| clif_code(line).starts_with("call "))
        .unwrap_or_else(|| panic!("the trap block must call the store trap\n{body}"));
    let arguments = call_args(call);
    assert_eq!(
        arguments.len(),
        5,
        "the store trap takes (arena, value, suffix, length, unsigned): {call}"
    );
    assert_eq!(
        clif_const(body, arguments[1]),
        value,
        "the out-of-range value reaches the trap call"
    );
    assert_eq!(
        clif_const(body, arguments[3]),
        suffix.len() as i64,
        "the trap call carries the byte length of {suffix:?}"
    );
    assert_eq!(
        clif_const(body, arguments[4]),
        unsigned,
        "the trap call carries the unsigned-slot flag"
    );
    assert!(
        lines.iter().any(|line| clif_code(line) == "trap user1"),
        "the backstop trap follows the store-trap call"
    );
}

/// A trapping non-native store keeps the exact K-bit boundary: one past each
/// edge of `u24` and `i40` is compared against that width's exact bounds,
/// and the out-of-range value flows through the combined comparison into the
/// cold block that hands it to the store trap with the exact-width suffix.
/// The emitted object pins the suffix bytes; the captured CLIF pins the
/// comparison constants and the control flow. The in-range extremes store
/// unchanged in `non_native_cells_store_their_exact_boundary_values`, and the
/// executable confirmation that these out-of-range values reach the trap is
/// `non_native_out_of_range_stores_reach_the_store_trap` in `jit_test`.
#[test]
fn non_native_trapping_stores_emit_the_exact_width_boundary() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let cell_slot = interner.intern("cell");
    let moved_slot = interner.intern("moved");
    let u24 =
        MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::UnsignedBits(24)));
    let i40 = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::SignedBits(40)));
    let number = ty(&types, Primitive::Int);
    let vacuum = ty(&types, Primitive::Void);
    let program = single_function(FunctionShape {
        params: Vec::new(),
        locals: vec![local(0, u24.clone()), local(1, i40.clone())],
        temps: vec![MirTemp {
            id: MirTempId(0),
            ty: number.clone(),
            span: sample_span(),
        }],
        statements: vec![
            // One past the `u24` upper edge, through a declaration site.
            non_native_store_statement(
                &mut types,
                u24.clone(),
                MirLocalId(0),
                radix_hir::HirStoreKind::Declaration,
                Some(cell_slot),
                16_777_216,
            ),
            // One past the `i40` lower edge, through an assignment site.
            non_native_store_statement(
                &mut types,
                i40.clone(),
                MirLocalId(1),
                radix_hir::HirStoreKind::Assignment,
                Some(moved_slot),
                -(1_i64 << 39) - 1,
            ),
        ],
        terminator: MirTerminatorKind::Return(None),
        return_ty: vacuum,
        error_ty: None,
        is_async: false,
        is_generator: false,
    });
    CAPTURED_IR.with_borrow_mut(|captured| *captured = Some(Vec::new()));
    let object = emit_program(
        &program,
        &types,
        &mut interner,
        Some(MirFunctionId(0)),
        ["true", "false", "none", "tuple"].map(str::to_owned),
        &StructMeta::default(),
    )
    .expect("non-native scalar stores lower to their i64 carrier");
    let functions = CAPTURED_IR.with_borrow_mut(|captured| captured.take().unwrap());
    assert_eq!(
        functions.len(),
        1,
        "one MIR function carries both boundary stores"
    );
    let body = &functions[0];

    let u24_suffix = " does not fit in `u24` (declaration of `cell`)";
    let i40_suffix = " does not fit in `i40` (assignment to `moved`)";
    assert!(
        names(&object.bytes, u24_suffix),
        "the u24 upper-edge store must carry its exact-width trap"
    );
    assert!(
        names(&object.bytes, i40_suffix),
        "the i40 lower-edge store must carry its exact-width trap"
    );

    // The `u24` upper-edge store: one past the edge is compared against the
    // exact 24-bit bounds, 16_777_215 above and 0 below.
    let u24_value = 16_777_216_i64;
    let u24_above = exact_icmp(body, "sgt", u24_value, 16_777_215);
    let u24_below = exact_icmp(body, "slt", u24_value, 0);
    assert_reaches_trap_block(body, u24_below, u24_above, u24_value, u24_suffix, 1);

    // The `i40` lower-edge store: one past the edge is compared against the
    // exact 40-bit bounds, -2^39 below and 2^39 - 1 above.
    let i40_value = -(1_i64 << 39) - 1;
    let i40_below = exact_icmp(body, "slt", i40_value, -(1_i64 << 39));
    let i40_above = exact_icmp(body, "sgt", i40_value, (1_i64 << 39) - 1);
    assert_reaches_trap_block(body, i40_below, i40_above, i40_value, i40_suffix, 0);
}

/// A malformed signed width the frontend never interns (`i1`) stays refused by
/// name: the non-native admission never widens to widths without a carrier.
#[test]
fn a_malformed_one_bit_width_stays_refused_by_name() {
    let mut types = TypeTable::new();
    let i1 = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::SignedBits(1)));
    let vacuum = ty(&types, Primitive::Void);
    let program = single_function(FunctionShape {
        params: Vec::new(),
        locals: vec![local(0, i1.clone())],
        temps: Vec::new(),
        statements: vec![non_native_store_statement(
            &mut types,
            i1,
            MirLocalId(0),
            radix_hir::HirStoreKind::Declaration,
            None,
            1,
        )],
        terminator: MirTerminatorKind::Return(None),
        return_ty: vacuum,
        error_ty: None,
        is_async: false,
        is_generator: false,
    });
    let error = emit_program(
        &program,
        &types,
        &Interner::new(),
        Some(MirFunctionId(0)),
        ["true", "false", "none", "tuple"].map(str::to_owned),
        &StructMeta::default(),
    )
    .expect_err("i1 has no admitted carrier");
    assert_eq!(error.shape, "sized integer value");
    assert_eq!(error.category, "clif_sized_integer_value_not_yet");
}

#[path = "lower_tensor_fill_test.rs"]
mod lower_tensor_fill_test;

/// Execute packed cell lowering against ABI probes, including signed carriers and kind codes.
#[test]
fn packed_tensor_jit_passes_kind_and_cell_carriers_to_bridge() {
    use std::ffi::c_void;
    use std::sync::Mutex;
    static CALLS: Mutex<Vec<(i64, i64, i64)>> = Mutex::new(Vec::new());
    static CELL: std::sync::atomic::AtomicI64 = std::sync::atomic::AtomicI64::new(0);
    thread_local! { static FRAME: std::cell::RefCell<Vec<i64>> = const { std::cell::RefCell::new(Vec::new()) }; }
    unsafe extern "C" fn frame_enter(_: *const c_void, count: i64) -> *mut i64 {
        FRAME.with(|frame| {
            let mut frame = frame.borrow_mut();
            frame.resize(count as usize, 0);
            frame.as_mut_ptr()
        })
    }
    unsafe extern "C" fn frame_leave(_: *const c_void, _: *mut i64) {}
    unsafe extern "C" fn boundary(_: *const c_void) {}
    unsafe extern "C" fn set_tokens(
        _: *const c_void,
        _: *const u8,
        _: i64,
        _: *const u8,
        _: i64,
        _: *const u8,
        _: i64,
        _: *const u8,
        _: i64,
    ) {
    }
    unsafe extern "C" fn trap(_: *const c_void, _: *const u8, _: i64) {
        std::process::abort()
    }
    unsafe extern "C" fn create(
        _: *const c_void,
        tag: i32,
        fill: i64,
        _: *mut c_void,
        kind: i64,
    ) -> i64 {
        CALLS.lock().unwrap().push((i64::from(tag), fill, kind));
        42
    }
    unsafe extern "C" fn get(_: *const c_void, handle: i64, _: *mut c_void) -> i64 {
        CALLS.lock().unwrap().push((handle, 0, 0));
        CELL.load(std::sync::atomic::Ordering::Relaxed)
    }
    unsafe extern "C" fn set(_: *const c_void, handle: i64, _: *mut c_void, tag: i32, bits: i64) {
        CALLS.lock().unwrap().push((handle, i64::from(tag), bits));
    }
    let runtime = [
        (crate::abi::SET_DISPLAY_TOKENS.name, set_tokens as *const u8),
        (crate::abi::CALL_ENTER.name, boundary as *const u8),
        (crate::abi::CALL_LEAVE.name, boundary as *const u8),
        (crate::abi::TRAP.name, trap as *const u8),
        (
            crate::abi::device::FRAME_ENTER.name,
            frame_enter as *const u8,
        ),
        (
            crate::abi::device::FRAME_LEAVE.name,
            frame_leave as *const u8,
        ),
        (
            crate::abi::device::DEVICE_FINISH.name,
            boundary as *const u8,
        ),
        (crate::abi::device::TENSOR_CREATE.name, create as *const u8),
        (crate::abi::device::TENSOR_GET.name, get as *const u8),
        (crate::abi::device::TENSOR_SET.name, set as *const u8),
    ];
    for (width, signed) in [
        (NumericWidth::UnsignedBits(1), false),
        (NumericWidth::SignedBits(63), true),
    ] {
        let mut types = TypeTable::new();
        let element = types.sized_numeric(Primitive::Int, width);
        let integer = types.primitive(Primitive::Int);
        let extent = types.intern_index(IndexExpr::Literal(0));
        let tensor = MirType::semantic(types.intern(Type::Tensor(element, extent)));
        let packed = MirType::semantic(element);
        let list = MirType::semantic(types.array(integer));
        let vacuum = ty(&types, Primitive::Void);
        let place = |id| MirPlace::local(MirLocalId(id));
        let operand = |id| MirOperand::Place(place(id));
        let program = single_function(FunctionShape {
            params: vec![],
            locals: vec![
                local(0, tensor),
                local(1, list),
                local(2, packed),
                local(3, ty(&types, Primitive::Int)),
            ],
            temps: vec![],
            statements: vec![
                runtime_call(
                    MirIntrinsic::Collection(MirCollectionOp::TensorCreate),
                    vec![operand(3), operand(3), operand(1)],
                    Some(place(0)),
                    tensor,
                ),
                runtime_call(
                    MirIntrinsic::Collection(MirCollectionOp::TensorGet),
                    vec![operand(0), operand(1)],
                    Some(place(2)),
                    packed,
                ),
                runtime_call(
                    MirIntrinsic::Collection(MirCollectionOp::TensorSet),
                    vec![operand(0), operand(1), operand(2)],
                    None,
                    vacuum,
                ),
            ],
            terminator: MirTerminatorKind::Return(None),
            return_ty: vacuum,
            error_ty: None,
            is_async: false,
            is_generator: false,
        });
        let interner = Interner::new();
        let route = crate::capability::DeviceRoute::default();
        let input = ProgramInput {
            structs: &StructMeta::default(),
            program: &program,
            types: &types,
            interner: &interner,
            entry: Some(MirFunctionId(0)),
            tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
            cli_help: None,
            device: Some(&route),
        };
        CALLS.lock().unwrap().clear();
        let cell = if signed { -7 } else { 1 };
        CELL.store(cell, std::sync::atomic::Ordering::Relaxed);
        let jit = crate::lower::lower_program_jit(&input, &runtime).expect("packed cells lower");
        // SAFETY: probes implement the runtime ABI and do not dereference the null arena or lists.
        assert_eq!(unsafe { (jit.incipit())(std::ptr::null()) }, 0);
        let bits = if signed { 63 } else { 1 };
        assert_eq!(
            *CALLS.lock().unwrap(),
            vec![
                (
                    crate::abi::TAG_INT,
                    0,
                    crate::abi::device::packed_kind_code(bits, signed).unwrap()
                ),
                (42, 0, 0),
                (42, crate::abi::TAG_INT, cell)
            ]
        );
    }
}

#[test]
fn complex_tensor_bytes_declines_by_name() {
    let mut types = TypeTable::new();
    let shape = types.intern_index(IndexExpr::Literal(1));
    let float = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let complex = types.complex(float);
    let tensor = MirType::semantic(types.intern(Type::Tensor(complex, shape)));
    let byte = types.bits(BitsWidth::B8);
    let bytes = MirType::semantic(types.array(byte));
    for (source, target) in [(bytes, tensor), (tensor, bytes)] {
        let mut program = single_function(FunctionShape {
            params: vec![MirParam {
                local: MirLocalId(0),
                name: None,
                ty: source,
                mode: MirParamMode::Owned,
                span: sample_span(),
            }],
            locals: vec![local(0, source), local(1, target)],
            temps: Vec::new(),
            statements: vec![runtime_call(
                MirIntrinsic::Convert(MirConversion {
                    store: None,
                    flavor: MirConversionFlavor::Runtime,
                    source_ty: source,
                    target_ty: target,
                    params: Vec::new(),
                    recovery: None,
                    recovery_block: None,
                    struct_defaults: Vec::new(),
                }),
                vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                Some(MirPlace::local(MirLocalId(1))),
                target,
            )],
            terminator: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                MirLocalId(1),
            )))),
            return_ty: target,
            error_ty: None,
            is_async: false,
            is_generator: false,
        });
        // The entry body is the conversion itself: an entry function takes no parameters, so the
        // operand is its own local and the byte route is exercised in the reachable body.
        program.functions[0].params.clear();
        program.functions[0].return_ty = ty(&types, Primitive::Void);
        program.functions[0].blocks[0].terminator.kind = MirTerminatorKind::Return(None);
        let interner = Interner::new();
        let structs = StructMeta::default();
        let input = ProgramInput {
            structs: &structs,
            program: &program,
            types: &types,
            interner: &interner,
            entry: Some(MirFunctionId(0)),
            tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
            cli_help: None,
            device: None,
        };
        let error = lower_program(&input).expect_err("complex tensor byte conversion must decline");
        assert_eq!(error.slug, Some("clif_complex_tensor_bytes_not_yet"));
        assert!(!crate::capability::classify_with_types(&program, &types).is_capable());
    }
}

#[test]
fn verifier_decline_names_function_and_id() {
    let mut types = TypeTable::new();
    let value = types.primitive(Primitive::Int);
    let nil = types.primitive(Primitive::None);
    let optional = MirType::semantic(types.intern(Type::Union(vec![value, nil])));
    let mut interner = Interner::new();
    let name = interner.intern("cursor_load");
    let mut program = single_function(FunctionShape {
        params: vec![],
        locals: vec![],
        temps: vec![],
        statements: vec![],
        terminator: MirTerminatorKind::Return(None),
        return_ty: optional,
        error_ty: None,
        is_async: false,
        is_generator: false,
    });
    for named in [true, false] {
        program.functions[0].name = named.then_some(name);
        let input = ProgramInput {
            structs: &StructMeta::default(),
            program: &program,
            types: &types,
            interner: &interner,
            entry: Some(MirFunctionId(0)),
            tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
            cli_help: None,
            device: None,
        };
        let error = lower_program(&input).expect_err("missing return value must fail verification");
        assert!(error.shape.contains("Verifier"), "{error:?}");
        assert!(
            error
                .shape
                .contains(if named { "cursor_load (f0)" } else { "in f0" }),
            "{error:?}"
        );
    }
}

#[test]
fn packed_image_conversions_lower_and_require_byte_order() {
    let mut types = TypeTable::new();
    let extent = types.intern_index(IndexExpr::Literal(4));
    let shape = types.intern_index(IndexExpr::Tuple(vec![extent]));
    let element = types.sized_numeric(Primitive::Int, NumericWidth::UnsignedBits(6));
    let tensor = MirType::semantic(types.intern(Type::Tensor(element, shape)));
    let byte = types.bits(BitsWidth::B8);
    let bytes = MirType::semantic(types.array(byte));
    let mut interner = Interner::new();
    let le = interner.intern("le");
    let be = interner.intern("be");
    for (source, target, symbol, missing) in [
        (
            tensor,
            bytes,
            crate::abi::device::PACKED_TENSOR_TO_BYTES.name,
            "tensor byte conversion without a byte order",
        ),
        (
            bytes,
            tensor,
            crate::abi::device::PACKED_TENSOR_FROM_BYTES.name,
            "tensor from bytes without a byte order",
        ),
    ] {
        for hint in [None, Some(le), Some(be)] {
            let program = single_function(FunctionShape {
                params: Vec::new(),
                locals: vec![local(0, source), local(1, target)],
                temps: Vec::new(),
                statements: vec![runtime_call(
                    MirIntrinsic::Convert(MirConversion {
                        store: None,
                        flavor: MirConversionFlavor::Runtime,
                        source_ty: source,
                        target_ty: target,
                        params: hint.into_iter().collect(),
                        recovery: None,
                        recovery_block: None,
                        struct_defaults: Vec::new(),
                    }),
                    vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                    Some(MirPlace::local(MirLocalId(1))),
                    target,
                )],
                terminator: MirTerminatorKind::Return(None),
                return_ty: ty(&types, Primitive::Void),
                error_ty: None,
                is_async: false,
                is_generator: false,
            });
            let route = crate::capability::DeviceRoute::default();
            let verdict =
                crate::capability::classify_with_types_and_device(&program, &types, &route);
            assert!(verdict.is_capable(), "packed image capability: {verdict:?}");
            let structs = StructMeta::default();
            let input = ProgramInput {
                structs: &structs,
                program: &program,
                types: &types,
                interner: &interner,
                entry: Some(MirFunctionId(0)),
                tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
                cli_help: None,
                device: None,
            };
            match hint {
                Some(_) => {
                    let object = lower_program(&input).expect("packed image conversion lowers");
                    assert!(names(&object, symbol));
                    if source == bytes {
                        assert!(names(&object, trap_text::BYTES_TENSOR_LENGTH_MISMATCH));
                    }
                }
                None => assert_eq!(lower_program(&input).unwrap_err().shape, missing),
            }
        }
    }
}

#[test]
fn fault_family_metadata_requires_consistent_builtin_variants() {
    let mut meta = StructMeta::default();
    let family = radix_hir::DefId(700);
    let first = radix_hir::DefId(701);
    let second = radix_hir::DefId(702);
    meta.enum_variants.insert(family, vec![first, second]);
    meta.names.insert(first, "IndexFault.NegativeIndex".into());
    assert!(!meta.is_builtin_fault_enum(family));
    meta.names
        .insert(second, "IndexFault.ListWindowOutOfBounds".into());
    assert!(meta.is_builtin_fault_enum(family));
    meta.names.insert(second, "ConversioFault.Failed".into());
    assert!(!meta.is_builtin_fault_enum(family));
    meta.names.insert(first, "Other.NegativeIndex".into());
    meta.names.insert(second, "Other.Second".into());
    assert!(!meta.is_builtin_fault_enum(family));
    meta.enum_variants.insert(family, vec![]);
    assert!(!meta.is_builtin_fault_enum(family));
}

#[test]
fn fault_message_projection_imports_renderer_only_for_fault_enums() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let field = interner.intern("nuntius");
    let definition = radix_hir::DefId(710);
    let variant = radix_hir::DefId(711);
    let fault = MirType::semantic(types.intern(Type::Enum(definition)));
    let text = ty(&types, Primitive::String);
    let program = single_function(FunctionShape {
        params: vec![],
        locals: vec![local(0, fault), local(1, text)],
        temps: vec![],
        statements: vec![
            MirStatement {
                kind: MirStatementKind::Construct {
                    destination: MirPlace::local(MirLocalId(0)),
                    aggregate: MirAggregate {
                        kind: MirAggregateKind::EnumVariant(variant),
                        ty: fault,
                        fields: MirAggregateFields::Named(vec![MirNamedOperand {
                            name: field,
                            value: MirOperand::Constant(MirConstant::String(field)),
                        }]),
                    },
                },
                span: sample_span(),
            },
            MirStatement {
                kind: MirStatementKind::Assign {
                    place: MirPlace::local(MirLocalId(1)),
                    value: MirValue {
                        id: MirValueId(0),
                        ty: text,
                        kind: MirValueKind::Operand(MirOperand::Place(MirPlace {
                            base: MirPlaceBase::Local(MirLocalId(0)),
                            projections: vec![MirProjection::Field(field)],
                        })),
                        span: sample_span(),
                    },
                },
                span: sample_span(),
            },
        ],
        terminator: MirTerminatorKind::Return(None),
        return_ty: ty(&types, Primitive::Void),
        error_ty: None,
        is_async: false,
        is_generator: false,
    });
    let mut meta = StructMeta::default();
    meta.enum_variants.insert(definition, vec![variant]);
    meta.names
        .insert(variant, "IndexFault.NegativeIndex".into());
    meta.order.insert(variant, vec![field]);
    meta.fields
        .insert(variant, [(field, text)].into_iter().collect());
    let emit = |meta: &StructMeta| {
        emit_program(
            &program,
            &types,
            &interner,
            Some(MirFunctionId(0)),
            ["true", "false", "none", "tuple"].map(str::to_owned),
            meta,
        )
    };
    let object = emit(&meta).expect("fault message projection lowers");
    assert!(names(&object.bytes, crate::abi::FAULT_RECORD_MESSAGE.name));
    meta.names.insert(variant, "Ordinary.First".into());
    meta.order.insert(variant, vec![field]);
    meta.fields
        .insert(variant, [(field, text)].into_iter().collect());
    let object = emit(&meta).expect("ordinary enum field lowers");
    assert!(!names(&object.bytes, crate::abi::FAULT_RECORD_MESSAGE.name));
}

#[test]
fn fault_union_message_projection_checks_all_members() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let field = interner.intern("nuntius");
    let definition = radix_hir::DefId(710);
    let variant = radix_hir::DefId(711);
    let fault = MirType::semantic(types.intern(Type::Enum(definition)));
    let text = ty(&types, Primitive::String);
    let union =
        MirType::semantic(types.intern(Type::Union(vec![fault.semantic_id(), text.semantic_id()])));
    let program = single_function(FunctionShape {
        params: vec![],
        locals: vec![local(0, union), local(1, text)],
        temps: vec![],
        statements: vec![MirStatement {
            kind: MirStatementKind::Assign {
                place: MirPlace::local(MirLocalId(1)),
                value: MirValue {
                    id: MirValueId(0),
                    ty: text,
                    kind: MirValueKind::Operand(MirOperand::Place(MirPlace {
                        base: MirPlaceBase::Local(MirLocalId(0)),
                        projections: vec![MirProjection::Field(field)],
                    })),
                    span: sample_span(),
                },
            },
            span: sample_span(),
        }],
        terminator: MirTerminatorKind::Return(None),
        return_ty: ty(&types, Primitive::Void),
        error_ty: None,
        is_async: false,
        is_generator: false,
    });
    let mut meta = StructMeta::default();
    meta.enum_variants.insert(definition, vec![variant]);
    meta.names
        .insert(variant, "IndexFault.NegativeIndex".into());
    meta.order.insert(variant, vec![field]);
    meta.fields
        .insert(variant, [(field, text)].into_iter().collect());
    let emit = |meta: &StructMeta| {
        emit_program(
            &program,
            &types,
            &interner,
            Some(MirFunctionId(0)),
            ["true", "false", "none", "tuple"].map(str::to_owned),
            meta,
        )
    };
    let object = emit(&meta).expect("fault union message projection lowers");
    assert!(names(&object.bytes, crate::abi::FAULT_RECORD_MESSAGE.name));
    assert!(names(&object.bytes, crate::abi::UNION_HAS_TAG.name));
    meta.names.insert(variant, "Ordinary.First".into());
    assert!(
        emit(&meta).is_err(),
        "ordinary enum unions must not use fault projection"
    );
}
