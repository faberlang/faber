//! CLIF lowering of the fused direct encode `buf ⇇ (val ↦ list<b8, [K]> via le|be)`.

use super::super::super::{ProgramInput, lower_program};
use crate::StructMeta;
use radix_lexer::{Interner, Span};
use radix_mir::{
    MirBlock, MirBlockId, MirCollectionOp, MirFunction, MirFunctionId, MirIntrinsic, MirLocal,
    MirLocalId, MirOperand, MirPlace, MirProgram, MirRuntimeCall, MirStatement, MirStatementKind,
    MirTerminator, MirTerminatorKind, MirType,
};
use radix_types::{BitsWidth, NumericWidth, Primitive, TypeTable};

fn program(
    list: MirType,
    vacuum: MirType,
    scalar: MirType,
    op: MirCollectionOp,
    big: bool,
) -> MirProgram {
    let op = match op {
        MirCollectionOp::AppendEncodedBytes { .. } => MirCollectionOp::AppendEncodedBytes { big },
        other => other,
    };
    let local = |id: usize, ty| MirLocal {
        id: MirLocalId(u32::try_from(id).expect("local id")),
        name: None,
        ty,
        mutable: true,
        span: Span::default(),
    };
    MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: Vec::new(),
            locals: vec![local(0, list), local(1, scalar)],
            temps: Vec::new(),
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: None,
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Collection(op),
                            args: vec![
                                MirOperand::Place(MirPlace::local(MirLocalId(0))),
                                MirOperand::Place(MirPlace::local(MirLocalId(1))),
                            ],
                            return_ty: vacuum,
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
            return_ty: vacuum,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: Span::default(),
        }],
    }
}

fn object_bytes(
    types: &TypeTable,
    list: MirType,
    vacuum: MirType,
    scalar: MirType,
    op: MirCollectionOp,
    big: bool,
) -> Vec<u8> {
    let program = program(list, vacuum, scalar, op, big);
    let interner = Interner::new();
    let structs = StructMeta::default();
    let input = ProgramInput {
        structs: &structs,
        program: &program,
        types,
        interner: &interner,
        entry: Some(MirFunctionId(0)),
        tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
        cli_help: None,
        device: None,
    };
    lower_program(&input).expect("lowers to CLIF")
}

fn references(bytes: &[u8], symbol: &str) -> bool {
    bytes
        .windows(symbol.len())
        .any(|window| window == symbol.as_bytes())
}

#[test]
fn direct_byte_sink_lowers_to_one_in_place_encoded_append_without_an_encoded_list() {
    let mut types = TypeTable::new();
    let b8 = types.bits(BitsWidth::B8);
    let list = MirType::semantic(types.array(b8));
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));
    for (primitive, width) in [
        (Primitive::Int, NumericWidth::U16),
        (Primitive::Int, NumericWidth::I32),
        (Primitive::Int, NumericWidth::I64),
        (Primitive::Float, NumericWidth::F32),
        (Primitive::Float, NumericWidth::F64),
    ] {
        for big in [false, true] {
            let scalar = MirType::semantic(types.sized_numeric(primitive, width));
            let bytes = object_bytes(
                &types,
                list.clone(),
                vacuum.clone(),
                scalar,
                MirCollectionOp::AppendEncodedBytes { big },
                big,
            );
            assert!(
                references(
                    &bytes,
                    crate::abi::PACKED_BYTE_LIST_APPEND_ENCODED_BYTES.name
                ),
                "{primitive:?} {width:?} big={big}: the fused append is called"
            );
            assert!(
                !references(&bytes, crate::abi::PACKED_BYTE_LIST_SCALAR_BYTES.name),
                "{primitive:?} {width:?} big={big}: no encoded list is allocated"
            );
            assert!(
                !references(&bytes, crate::abi::PACKED_BYTE_LIST_ENCODE_BYTES.name),
                "{primitive:?} {width:?} big={big}: no bulk list encode is called"
            );
        }
    }
}

#[test]
fn an_ordinary_byte_append_never_takes_the_fused_encode() {
    let mut types = TypeTable::new();
    let b8 = types.bits(BitsWidth::B8);
    let list = MirType::semantic(types.array(b8));
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));
    let byte = MirType::semantic(b8);
    let bytes = object_bytes(&types, list, vacuum, byte, MirCollectionOp::Append, false);
    assert!(!references(
        &bytes,
        crate::abi::PACKED_BYTE_LIST_APPEND_ENCODED_BYTES.name
    ));
}
