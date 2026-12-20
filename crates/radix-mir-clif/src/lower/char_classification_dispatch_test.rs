use crate::lower::{ProgramInput, lower_program_jit};
use crate::{StructMeta, abi};
use radix_lexer::{Interner, Span};
use radix_mir::*;
use radix_types::{CharClassification as C, Primitive, TypeTable};
use std::ffi::c_void;
use std::sync::Mutex;

type Observation = (C, char, bool);
static OBSERVATIONS: Mutex<Vec<Observation>> = Mutex::new(Vec::new());

fn classify(predicate: C, value: char) -> bool {
    match predicate {
        C::Digit => matches!(value, '٣' | '５'),
        C::Letter => value.is_alphabetic(),
        C::Space => value.is_whitespace(),
        C::Upper => value.is_uppercase(),
        C::Lower => value.is_lowercase(),
        C::Control => value.is_control(),
        C::Ascii => value.is_ascii(),
    }
}

unsafe fn invoke(text: *const u8, predicate: C) -> i8 {
    // Runtime text literals use [i64 byte length][UTF-8 bytes].
    let length = usize::try_from(unsafe { std::ptr::read_unaligned(text.cast::<i64>()) })
        .expect("nonnegative text length");
    let bytes = unsafe { std::slice::from_raw_parts(text.add(8), length) };
    let text = std::str::from_utf8(bytes).expect("valid UTF-8 char literal");
    let mut chars = text.chars();
    let Some(value) = chars.next() else {
        return 0;
    };
    let result = classify(predicate, value);
    OBSERVATIONS
        .lock()
        .expect("classification observations")
        .push((predicate, value, result));
    i8::from(result)
}

macro_rules! callback {
    ($name:ident, $predicate:expr) => {
        unsafe extern "C" fn $name(_: *const c_void, text: *const u8) -> i8 {
            unsafe { invoke(text, $predicate) }
        }
    };
}
callback!(digit, C::Digit);
callback!(letter, C::Letter);
callback!(space, C::Space);
callback!(upper, C::Upper);
callback!(lower, C::Lower);
callback!(control, C::Control);
callback!(ascii, C::Ascii);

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

fn local(id: u32, ty: MirType) -> MirLocal {
    MirLocal {
        id: MirLocalId(id),
        name: None,
        ty,
        mutable: false,
        span: Span::default(),
    }
}

#[test]
fn char_classification_dispatches_and_executes_unicode_cases() {
    let cases: &[(C, &str, char, bool)] = &[
        (C::Digit, "٣", '٣', true),
        (C::Digit, "５", '５', true),
        (C::Digit, "²", '²', false),
        (C::Digit, "Ⅻ", 'Ⅻ', false),
        (C::Letter, "Ω", 'Ω', true),
        (C::Letter, "7", '7', false),
        (C::Space, "\\u{2003}", '\u{2003}', true),
        (C::Space, "\\u{00a0}", '\u{00a0}', true),
        (C::Space, "A", 'A', false),
        (C::Upper, "A", 'A', true),
        (C::Upper, "é", 'é', false),
        (C::Lower, "é", 'é', true),
        (C::Lower, "A", 'A', false),
        (C::Control, "\\u{007f}", '\u{007f}', true),
        (C::Control, "A", 'A', false),
        (C::Ascii, "\\u{007f}", '\u{007f}', true),
        (C::Ascii, "A", 'A', true),
        (C::Ascii, "é", 'é', false),
    ];
    let mut types = TypeTable::new();
    let one = types.intern_index(radix_types::IndexExpr::Literal(1));
    let character =
        MirType::semantic(types.intern(radix_types::Type::BoundedString { capacity: one }));
    let boolean = MirType::semantic(types.primitive(Primitive::Bool));
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));
    let mut interner = Interner::new();
    let mut locals = Vec::new();
    let mut temps = Vec::new();
    let mut statements = Vec::new();
    for (i, (predicate, literal, _, _)) in cases.iter().enumerate() {
        let id = u32::try_from(i).unwrap();
        let span = Span::default();
        locals.push(local(id, character));
        temps.push(MirTemp {
            id: MirTempId(id),
            ty: boolean,
            span,
        });
        let symbol = interner.intern_raw(literal);
        statements.push(MirStatement {
            kind: MirStatementKind::Assign {
                place: MirPlace::local(MirLocalId(id)),
                value: MirValue {
                    id: MirValueId(id),
                    kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::String(symbol))),
                    ty: character,
                    span,
                },
            },
            span,
        });
        statements.push(MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::temp(MirTempId(id))),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::CharClassification(*predicate),
                    args: vec![MirOperand::Place(MirPlace::local(MirLocalId(id)))],
                    return_ty: boolean,
                },
            },
            span,
        });
    }
    let program = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: Vec::new(),
            locals,
            temps,
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements,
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
    };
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
        (
            abi::SET_DISPLAY_TOKENS.name,
            (set_tokens as *const ()).cast::<u8>(),
        ),
        (abi::CALL_ENTER.name, (boundary as *const ()).cast::<u8>()),
        (abi::CALL_LEAVE.name, (boundary as *const ()).cast::<u8>()),
        (
            abi::char_classification_symbol(C::Digit).name,
            (digit as *const ()).cast::<u8>(),
        ),
        (
            abi::char_classification_symbol(C::Letter).name,
            (letter as *const ()).cast::<u8>(),
        ),
        (
            abi::char_classification_symbol(C::Space).name,
            (space as *const ()).cast::<u8>(),
        ),
        (
            abi::char_classification_symbol(C::Upper).name,
            (upper as *const ()).cast::<u8>(),
        ),
        (
            abi::char_classification_symbol(C::Lower).name,
            (lower as *const ()).cast::<u8>(),
        ),
        (
            abi::char_classification_symbol(C::Control).name,
            (control as *const ()).cast::<u8>(),
        ),
        (
            abi::char_classification_symbol(C::Ascii).name,
            (ascii as *const ()).cast::<u8>(),
        ),
    ];
    OBSERVATIONS
        .lock()
        .expect("classification observations")
        .clear();
    let jit = lower_program_jit(&input, &runtime).expect("classification MIR lowers");
    // SAFETY: Test callbacks inspect only the immutable text literal passed by the JIT.
    assert_eq!(unsafe { (jit.incipit())(std::ptr::null()) }, 0);
    let expected: Vec<_> = cases
        .iter()
        .map(|(p, _, ch, result)| (*p, *ch, *result))
        .collect();
    assert_eq!(
        *OBSERVATIONS.lock().expect("classification observations"),
        expected
    );
}
