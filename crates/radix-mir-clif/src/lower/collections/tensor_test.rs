//! Companion unit tests for tensor collection lowering helpers and decline paths.

use radix_lexer::{Interner, Span};
use radix_mir::{
    MirBlock, MirBlockId, MirCollectionOp, MirConstant, MirFunction, MirFunctionId, MirIntrinsic,
    MirLocal, MirLocalId, MirOperand, MirPlace, MirProgram, MirRuntimeCall, MirStatement,
    MirStatementKind, MirTerminator, MirTerminatorKind, MirType,
};
use radix_types::{IndexExpr, NumericWidth, Primitive, Type, TypeTable};

use crate::StructMeta;
use crate::capability::DeviceRoute;
use crate::lower::{FunctionLower, ProgramInput, lower_program};

#[test]
fn element_is_decimal_matches_only_d64() {
    let mut types = TypeTable::new();
    let d64_ty = types.intern(Type::SizedNumeric(Primitive::Numerus, NumericWidth::D64));
    let i64_ty = types.intern(Type::SizedNumeric(Primitive::Numerus, NumericWidth::I64));
    let f64_ty = types.intern(Type::SizedNumeric(Primitive::Fractus, NumericWidth::F64));
    let int_ty = types.primitive(Primitive::Numerus);

    assert!(FunctionLower::element_is_decimal(&types, d64_ty));
    assert!(!FunctionLower::element_is_decimal(&types, i64_ty));
    assert!(!FunctionLower::element_is_decimal(&types, f64_ty));
    assert!(!FunctionLower::element_is_decimal(&types, int_ty));
}

fn tensor_call_program(
    locals: Vec<MirLocal>,
    destination: Option<MirPlace>,
    op: MirCollectionOp,
    args: Vec<MirOperand>,
    call_return_ty: MirType,
    unit_ty: MirType,
) -> MirProgram {
    MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: Vec::new(),
            locals,
            temps: Vec::new(),
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination,
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Collection(op),
                            args,
                            return_ty: call_return_ty,
                        },
                    },
                    span: Span::default(),
                }],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(None),
                    span: Span::default(),
                },
                span: Span::default(),
            }],
            return_ty: unit_ty,
            error_ty: None,
            is_async: false,
            is_generator: false,
            shader_stage: None,
            span: Span::default(),
        }],
    }
}

#[test]
fn decimal_tensor_sum_declines_with_named_slug() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let unit_ty = MirType::semantic(types.primitive(Primitive::Vacuum));
    let d64_id = types.intern(Type::SizedNumeric(Primitive::Numerus, NumericWidth::D64));
    let shape = types.intern_index(IndexExpr::Literal(4));
    let tensor_ty = MirType::semantic(types.intern(Type::Tensor(d64_id, shape)));
    let local = MirLocalId(0);
    let out = MirLocalId(1);
    let program = tensor_call_program(
        vec![
            MirLocal {
                id: local,
                name: None,
                ty: tensor_ty,
                mutable: false,
                span: Span::default(),
            },
            MirLocal {
                id: out,
                name: None,
                ty: MirType::semantic(d64_id),
                mutable: true,
                span: Span::default(),
            },
        ],
        Some(MirPlace::local(out)),
        MirCollectionOp::Sum,
        vec![MirOperand::Place(MirPlace::local(local))],
        MirType::semantic(d64_id),
        unit_ty,
    );
    let route = DeviceRoute::default();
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
    let error = lower_program(&input).expect_err("d64 tensor sum must decline");
    assert_eq!(error.slug, Some("clif_decimal_tensor_sum_not_yet"));
}

#[test]
fn tensor_create_without_destination_declines_without_panicking() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let unit_ty = MirType::semantic(types.primitive(Primitive::Vacuum));
    let f64_id = types.primitive(Primitive::Fractus);
    let shape = types.intern_index(IndexExpr::Literal(4));
    let tensor_ty = MirType::semantic(types.intern(Type::Tensor(f64_id, shape)));
    let int_id = types.primitive(Primitive::Numerus);
    let shape_list_ty = MirType::semantic(types.array(int_id));
    let shape_local = MirLocalId(0);
    let program = tensor_call_program(
        vec![MirLocal {
            id: shape_local,
            name: None,
            ty: shape_list_ty,
            mutable: false,
            span: Span::default(),
        }],
        None,
        MirCollectionOp::TensorCreate,
        vec![
            MirOperand::Constant(MirConstant::Unit),
            MirOperand::Constant(MirConstant::Float(0.0)),
            MirOperand::Place(MirPlace::local(shape_local)),
        ],
        tensor_ty,
        unit_ty,
    );
    let route = DeviceRoute::default();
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
    let error = lower_program(&input).expect_err("tensor create without destination must decline");
    assert_eq!(error.shape, "tensor create without destination");
}

/// A bare-`fractus` receiver filled from a float constant lowers in both destination
/// modes: the constant is never a tensor or vector fill source, so it is the scalar
/// mode without a storage slot to consult. The bound fill binds a fresh result; the
/// dropped fill keeps the receiver's mutation mode.
#[test]
fn tensor_fill_row_broadcast_constant_scalar_operand_lowers_both_modes() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let unit_ty = MirType::semantic(types.primitive(Primitive::Vacuum));
    let float_id = types.primitive(Primitive::Fractus);
    let row = types.intern_index(IndexExpr::Literal(2));
    let column = types.intern_index(IndexExpr::Literal(3));
    let shape = types.intern_index(IndexExpr::Tuple(vec![row, column]));
    let tensor_ty = MirType::semantic(types.intern(Type::Tensor(float_id, shape)));
    let receiver = MirLocalId(0);
    let out = MirLocalId(1);
    let locals = |out_bound: bool| {
        let mut locals = vec![MirLocal {
            id: receiver,
            name: None,
            ty: tensor_ty,
            mutable: false,
            span: Span::default(),
        }];
        if out_bound {
            locals.push(MirLocal {
                id: out,
                name: None,
                ty: tensor_ty,
                mutable: true,
                span: Span::default(),
            });
        }
        locals
    };
    for (mode, destination) in [("bound", true), ("dropped", false)] {
        let program = tensor_call_program(
            locals(destination),
            destination.then(|| MirPlace::local(out)),
            MirCollectionOp::TensorFill,
            vec![
                MirOperand::Place(MirPlace::local(receiver)),
                MirOperand::Constant(MirConstant::Float(7.5)),
            ],
            tensor_ty,
            unit_ty,
        );
        let route = DeviceRoute::default();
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
        lower_program(&input)
            .unwrap_or_else(|error| panic!("{mode} constant scalar fill must lower: {error:?}"));
    }
}
