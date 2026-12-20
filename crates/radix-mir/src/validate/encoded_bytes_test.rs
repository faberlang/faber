//! Validation of the fused direct encode `MirCollectionOp::AppendEncodedBytes`.

use super::validate_program;
use crate::{
    MirBlock, MirBlockId, MirFunction, MirFunctionId, MirIntrinsic, MirLocal, MirLocalId,
    MirOperand, MirPlace, MirProgram, MirRuntimeCall, MirStatement, MirStatementKind,
    MirTerminator, MirTerminatorKind, MirType, MirValidationContext,
};
use radix_lexer::Span;
use radix_types::{BitsWidth, NumericWidth, Primitive, TypeTable};

fn issues(
    types: &TypeTable,
    locals: Vec<(u32, MirType)>,
    args: Vec<u32>,
    return_ty: MirType,
) -> Vec<String> {
    let locals = locals
        .into_iter()
        .map(|(id, ty)| MirLocal {
            id: MirLocalId(id),
            ty,
            name: None,
            mutable: true,
            span: Span::default(),
        })
        .collect();
    let program = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals,
            temps: vec![],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: None,
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Collection(
                                crate::MirCollectionOp::AppendEncodedBytes { big: false },
                            ),
                            args: args
                                .into_iter()
                                .map(|id| MirOperand::Place(MirPlace::local(MirLocalId(id))))
                                .collect(),
                            return_ty,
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
            return_ty: return_ty.clone(),
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: Span::default(),
        }],
    };
    validate_program(&program, &MirValidationContext::new(types))
        .err()
        .unwrap_or_default()
        .into_iter()
        .map(|error| error.issue)
        .collect()
}

#[test]
fn append_encoded_bytes_accepts_a_byte_list_and_a_two_four_or_eight_byte_number() {
    let mut types = TypeTable::new();
    let byte = MirType::semantic(types.bits(BitsWidth::B8));
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));
    let b8 = types.bits(BitsWidth::B8);
    let bytes = MirType::semantic(types.array(b8));
    for width in [
        NumericWidth::I16,
        NumericWidth::U16,
        NumericWidth::I32,
        NumericWidth::U32,
        NumericWidth::I64,
        NumericWidth::U64,
        NumericWidth::F32,
        NumericWidth::F64,
    ] {
        let kind = if matches!(width, NumericWidth::F32 | NumericWidth::F64) {
            Primitive::Float
        } else {
            Primitive::Int
        };
        let scalar = MirType::semantic(types.sized_numeric(kind, width));
        assert_eq!(
            issues(
                &types,
                vec![(0, bytes.clone()), (1, scalar)],
                vec![0, 1],
                vacuum.clone()
            ),
            Vec::<String>::new(),
            "{width:?}"
        );
    }
    // A lone byte, an eight-bit number and an unsized number have no fixed width to encode.
    for (kind, width) in [
        (Primitive::Int, NumericWidth::U8),
        (Primitive::Int, NumericWidth::I8),
    ] {
        let narrow = MirType::semantic(types.sized_numeric(kind, width));
        assert_eq!(
            issues(
                &types,
                vec![(0, bytes.clone()), (1, narrow)],
                vec![0, 1],
                vacuum.clone()
            ),
            ["mir_validation_encoded_byte_append_value_is_not_a_2_4_or_8_byte_sized_number"],
            "{width:?}"
        );
    }
    let plain = MirType::semantic(types.primitive(Primitive::Int));
    assert_eq!(
        issues(
            &types,
            vec![(0, bytes.clone()), (1, plain)],
            vec![0, 1],
            vacuum.clone()
        ),
        ["mir_validation_encoded_byte_append_value_is_not_a_2_4_or_8_byte_sized_number"]
    );
}

#[test]
fn append_encoded_bytes_requires_a_byte_list_receiver_a_vacuum_result_and_two_operands() {
    let mut types = TypeTable::new();
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));
    let scalar = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::U32));
    let words = MirType::semantic(types.array(types.primitive(Primitive::Int)));
    assert_eq!(
        issues(
            &types,
            vec![(0, words), (1, scalar.clone())],
            vec![0, 1],
            vacuum.clone()
        ),
        ["mir_validation_encoded_byte_append_receiver_is_not_a_list_of_b8"]
    );
    let lone = MirType::semantic(types.bits(BitsWidth::B8));
    assert_eq!(
        issues(
            &types,
            vec![(0, lone), (1, scalar.clone())],
            vec![0, 1],
            vacuum.clone()
        ),
        ["mir_validation_encoded_byte_append_receiver_is_not_a_list"]
    );
    // A non-vacuum result is refused by the generic runtime-call rules beside the receiver rule.
    assert_eq!(
        issues(
            &types,
            vec![(0, scalar.clone()), (1, scalar.clone())],
            vec![0, 1],
            scalar.clone()
        ),
        [
            "mir_validation_encoded_byte_append_receiver_is_not_a_list",
            "mir_validation_non_vacuum_result_has_no_destination",
            "mir_validation_no_value_return_in_value_returning_function",
        ]
    );
    // One operand is an arity fault (the generic rule names the op), beside the receiver rule.
    let arity = issues(
        &types,
        vec![(0, scalar.clone()), (1, scalar)],
        vec![0],
        vacuum,
    );
    assert_eq!(arity.len(), 2, "{arity:?}");
    assert!(
        arity[0].starts_with("mir_validation_collection_appendencodedbytes"),
        "{arity:?}"
    );
}
