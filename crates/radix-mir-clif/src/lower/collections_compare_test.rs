//! Exercise the collection comparison emitted for list bisect.
use crate::lower::{ProgramInput, lower_program_jit_value};
use crate::{StructMeta, abi};
use radix_lexer::{Interner, Span};
use radix_mir::{
    MirBlock, MirBlockId, MirCollectionOp, MirConstant, MirFunction, MirFunctionId, MirIntrinsic,
    MirLocal, MirLocalId, MirOperand, MirPlace, MirProgram, MirRuntimeCall, MirStatement,
    MirStatementKind, MirTerminator, MirTerminatorKind, MirType,
};
use radix_types::{Primitive, TypeTable};

unsafe extern "C" fn tokens(
    _: *const u8,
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
unsafe extern "C" fn boundary(_: *const u8) {}

#[test]
fn collection_compare_float_total_order_and_integer_neighbor() {
    let types = TypeTable::new();
    let interner = Interner::new();
    let structs = StructMeta::default();
    let int = MirType::semantic(types.primitive(Primitive::Int));
    let nan = f64::from_bits(0x7ff8000000000001);
    let negative_nan = f64::from_bits(0xfff8000000000001);
    let cases = [
        (MirConstant::Float(-2.0), MirConstant::Float(-1.0), -1),
        (
            MirConstant::Float(negative_nan),
            MirConstant::Float(-2.0),
            -1,
        ),
        (MirConstant::Float(-0.0), MirConstant::Float(0.0), -1),
        (MirConstant::Float(0.0), MirConstant::Float(-0.0), 1),
        (MirConstant::Float(nan), MirConstant::Float(1.0), 1),
        (MirConstant::Float(1.0), MirConstant::Float(nan), -1),
        (MirConstant::Float(nan), MirConstant::Float(nan), 0),
        (MirConstant::Int(-1), MirConstant::Int(1), -1),
    ];
    let symbols = [
        (abi::SET_DISPLAY_TOKENS.name, tokens as *const u8),
        (abi::CALL_ENTER.name, boundary as *const u8),
        (abi::CALL_LEAVE.name, boundary as *const u8),
    ];
    for (left, right, expected) in cases {
        let program = MirProgram {
            functions: vec![MirFunction {
                id: MirFunctionId(0),
                source: None,
                name: None,
                params: vec![],
                locals: vec![MirLocal {
                    id: MirLocalId(0),
                    name: None,
                    ty: int,
                    mutable: true,
                    span: Span::default(),
                }],
                temps: vec![],
                blocks: vec![MirBlock {
                    id: MirBlockId(0),
                    statements: vec![MirStatement {
                        kind: MirStatementKind::RuntimeCall {
                            destination: Some(MirPlace::local(MirLocalId(0))),
                            call: MirRuntimeCall {
                                intrinsic: MirIntrinsic::Collection(MirCollectionOp::Compare),
                                args: vec![MirOperand::Constant(left), MirOperand::Constant(right)],
                                return_ty: int,
                            },
                        },
                        span: Span::default(),
                    }],
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                            MirLocalId(0),
                        )))),
                        span: Span::default(),
                    },
                    span: Span::default(),
                }],
                return_ty: int,
                error_ty: None,
                is_async: false,
                is_generator: false,
                is_arena: false,
                shader_stage: None,
                span: Span::default(),
            }],
        };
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
        let jit = lower_program_jit_value(&input, &symbols).expect("compare image");
        let mut cell = [0_i64; 2];
        // SAFETY: the callbacks do not access the arena, and the result cell has two words.
        let status = unsafe { (jit.value_entry())(std::ptr::null(), cell.as_mut_ptr()) };
        assert_eq!(status, 0);
        assert_eq!(cell, [abi::TAG_INT, expected]);
    }
}
