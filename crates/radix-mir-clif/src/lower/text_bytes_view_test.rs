//! Verify CLIF lowering of `MirIntrinsic::TextBytesView` onto the two-word
//! non-owning `(TEXT, handle)` `Rep::ByteRef` carrier for unbounded and bounded
//! text receivers, including checked indexing and non-owning destruction.

use std::cell::Cell;

use radix_lexer::{Interner, Span};
use radix_mir::{
    MirBlock, MirBlockId, MirCollectionOp, MirConstant, MirFunction, MirFunctionId, MirIntrinsic,
    MirLocal, MirLocalId, MirOperand, MirPlace, MirProgram, MirRuntimeCall, MirStatement,
    MirStatementKind, MirTerminator, MirTerminatorKind, MirType, MirValue, MirValueId,
    MirValueKind,
};
use radix_types::{BitsWidth, IndexExpr, Primitive, SemanticMutability, Type, TypeTable};

use super::{ProgramInput, lower_program_jit};
use crate::{StructMeta, abi};

const TEXT_KIND: i64 = 1;

#[derive(Clone, Copy)]
enum TextReceiverKind {
    String,
    Ascii,
    BoundedString,
    BoundedAscii,
}

thread_local! {
    static SAW_TEXT_KIND_LEN: Cell<usize> = const { Cell::new(0) };
    static SAW_TEXT_KIND_GET: Cell<usize> = const { Cell::new(0) };
    static LAST_BYTE: Cell<i64> = const { Cell::new(-99) };
    static LAST_CHAR_LEN: Cell<i64> = const { Cell::new(-99) };
    static SAW_TRAP: Cell<bool> = const { Cell::new(false) };
}

extern "C" fn stub_boundary(_: *const u8) {}
extern "C" fn stub_trap(_: *const u8, _: *const u8, _: i64) -> ! {
    std::process::abort()
}
extern "C" fn stub_tokens(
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

unsafe fn decode_text_handle<'a>(handle: *const u8) -> &'a [u8] {
    // SAFETY: CLIF text handles store `{ len: i64, utf8_bytes: [u8; len] }` inline.
    let len = unsafe { *(handle.cast::<i64>()) } as usize;
    unsafe { std::slice::from_raw_parts(handle.add(8), len) }
}

extern "C" fn stub_text_bytes_len(_: *const u8, kind: i64, handle: *const u8) -> i64 {
    assert_eq!(kind, TEXT_KIND, "expected ByteListCarrier::TEXT (kind = 1)");
    SAW_TEXT_KIND_LEN.with(|count| count.set(count.get() + 1));
    // SAFETY: `handle` points to a CLIF literal text handle.
    unsafe { decode_text_handle(handle).len() as i64 }
}

extern "C" fn stub_text_bytes_get(_: *const u8, kind: i64, handle: *const u8, index: i64) -> i64 {
    assert_eq!(kind, TEXT_KIND, "expected ByteListCarrier::TEXT (kind = 1)");
    SAW_TEXT_KIND_GET.with(|count| count.set(count.get() + 1));
    // SAFETY: `handle` points to a CLIF literal text handle.
    let bytes = unsafe { decode_text_handle(handle) };
    let Some(value) = usize::try_from(index)
        .ok()
        .and_then(|idx| bytes.get(idx).copied())
    else {
        SAW_TRAP.with(|flag| flag.set(true));
        LAST_BYTE.with(|b| b.set(-1));
        return 0;
    };
    let value = i64::from(value);
    LAST_BYTE.with(|b| b.set(value));
    value
}

extern "C" fn stub_text_len(_: *const u8, handle: *const u8) -> i64 {
    // SAFETY: `handle` points to a CLIF literal text handle.
    let slice = unsafe { decode_text_handle(handle) };
    let chars = std::str::from_utf8(slice)
        .expect("valid utf-8")
        .chars()
        .count() as i64;
    LAST_CHAR_LEN.with(|n| n.set(chars));
    chars
}

fn stmt(kind: MirStatementKind) -> MirStatement {
    MirStatement {
        kind,
        span: Span::default(),
    }
}

fn run_text_view(kind: TextReceiverKind, literal: &str, index: i64) -> (i32, i64, i64) {
    let mut types = TypeTable::new();
    let byte = types.bits(BitsWidth::B8);
    let byte_list = types.array(byte);
    let view_ty = MirType::semantic(types.reference(SemanticMutability::Immutable, byte_list));
    let int_ty = MirType::semantic(types.primitive(Primitive::Int));
    let byte_ty = MirType::semantic(byte);
    let cap = types.intern_index(IndexExpr::Literal(8));
    let receiver_ty = match kind {
        TextReceiverKind::String => MirType::semantic(types.primitive(Primitive::String)),
        TextReceiverKind::Ascii => MirType::semantic(types.primitive(Primitive::Ascii)),
        TextReceiverKind::BoundedString => {
            MirType::semantic(types.intern(Type::BoundedString { capacity: cap }))
        }
        TextReceiverKind::BoundedAscii => MirType::semantic(types.bounded_ascii(cap)),
    };
    let mut interner = Interner::new();
    let sym = interner.intern(literal);
    let constant = match kind {
        TextReceiverKind::Ascii | TextReceiverKind::BoundedAscii => MirConstant::Ascii(sym),
        TextReceiverKind::String | TextReceiverKind::BoundedString => MirConstant::String(sym),
    };

    // local 0: text receiver
    // local 1: ref list<b8> view = TextBytesView(local 0)
    // local 2: int byte_len = Length(local 1)
    // local 3: b8 byte = Index(local 1, index)
    // local 4: int char_len = Length(local 0) — proves non-owning view keeps receiver alive
    let func = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: Some(interner.intern("entry")),
        params: vec![],
        locals: vec![
            MirLocal {
                id: MirLocalId(0),
                name: None,
                ty: receiver_ty,
                mutable: false,
                span: Span::default(),
            },
            MirLocal {
                id: MirLocalId(1),
                name: None,
                ty: view_ty,
                mutable: false,
                span: Span::default(),
            },
            MirLocal {
                id: MirLocalId(2),
                name: None,
                ty: int_ty,
                mutable: false,
                span: Span::default(),
            },
            MirLocal {
                id: MirLocalId(3),
                name: None,
                ty: byte_ty,
                mutable: false,
                span: Span::default(),
            },
            MirLocal {
                id: MirLocalId(4),
                name: None,
                ty: int_ty,
                mutable: false,
                span: Span::default(),
            },
        ],
        temps: vec![],
        return_ty: int_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                stmt(MirStatementKind::Assign {
                    place: MirPlace::local(MirLocalId(0)),
                    value: MirValue {
                        id: MirValueId(0),
                        kind: MirValueKind::Operand(MirOperand::Constant(constant)),
                        ty: receiver_ty,
                        span: Span::default(),
                    },
                }),
                stmt(MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::local(MirLocalId(1))),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::TextBytesView,
                        args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                        return_ty: view_ty,
                    },
                }),
                stmt(MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::local(MirLocalId(2))),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Collection(MirCollectionOp::Length),
                        args: vec![MirOperand::Place(MirPlace::local(MirLocalId(1)))],
                        return_ty: int_ty,
                    },
                }),
                stmt(MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::local(MirLocalId(3))),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Collection(MirCollectionOp::Index),
                        args: vec![
                            MirOperand::Place(MirPlace::local(MirLocalId(1))),
                            MirOperand::Constant(MirConstant::Int(index)),
                        ],
                        return_ty: byte_ty,
                    },
                }),
                stmt(MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::local(MirLocalId(4))),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Collection(MirCollectionOp::Length),
                        args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                        return_ty: int_ty,
                    },
                }),
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(2),
                )))),
                span: Span::default(),
            },
            span: Span::default(),
        }],
        span: Span::default(),
    };

    let program = MirProgram {
        functions: vec![func],
    };
    assert_eq!(
        crate::capability::classify_with_types(&program, &types),
        radix_types::vocabulary::Lowerability::Capable,
        "capability must admit MirIntrinsic::TextBytesView"
    );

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
    let runtime = [
        (abi::SET_DISPLAY_TOKENS.name, stub_tokens as *const u8),
        (abi::CALL_ENTER.name, stub_boundary as *const u8),
        (abi::CALL_LEAVE.name, stub_boundary as *const u8),
        (abi::BYTE_LIST_LEN.name, stub_text_bytes_len as *const u8),
        (abi::BYTE_LIST_GET.name, stub_text_bytes_get as *const u8),
        (abi::TEXT_LEN.name, stub_text_len as *const u8),
        (abi::TRAP.name, stub_trap as *const u8),
    ];
    let jit = lower_program_jit(&input, &runtime).expect("TextBytesView lowers to CLIF JIT");
    // SAFETY: literal text handles live in the JIT module for the duration of this call.
    let byte_len = unsafe { (jit.incipit())(std::ptr::null()) };
    (
        byte_len,
        LAST_BYTE.with(Cell::get),
        LAST_CHAR_LEN.with(Cell::get),
    )
}

#[test]
fn clif_lowers_text_bytes_view_for_unbounded_and_bounded_text_with_text_kind() {
    SAW_TEXT_KIND_LEN.with(|c| c.set(0));
    SAW_TEXT_KIND_GET.with(|c| c.set(0));
    SAW_TRAP.with(|f| f.set(false));

    // Multibyte UTF-8: "Aé" = [0x41 (65), 0xC3 (195), 0xA9 (169)], 3 UTF-8 bytes, 2 chars.
    assert_eq!(
        run_text_view(TextReceiverKind::String, "Aé", 1),
        (3, 195, 2)
    );
    assert_eq!(
        run_text_view(TextReceiverKind::BoundedString, "Aé", 2),
        (3, 169, 2)
    );
    // ASCII unbounded and bounded: "abc" = 3 bytes, 3 chars; byte[1] = 98, byte[0] = 97.
    assert_eq!(run_text_view(TextReceiverKind::Ascii, "abc", 1), (3, 98, 3));
    assert_eq!(
        run_text_view(TextReceiverKind::BoundedAscii, "abc", 0),
        (3, 97, 3)
    );
    assert_eq!(SAW_TEXT_KIND_LEN.with(Cell::get), 4);
    assert_eq!(SAW_TEXT_KIND_GET.with(Cell::get), 4);
    assert!(!SAW_TRAP.with(Cell::get));

    // Bounds check: index past the UTF-8 byte length is checked by BYTE_LIST_GET.
    assert_eq!(run_text_view(TextReceiverKind::String, "é", 2), (2, -1, 1));
    assert!(SAW_TRAP.with(Cell::get));
}
