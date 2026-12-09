//! Multi-entry `JitBundle` lowering, shared helper deduplication, per-entry tokens, and memory
//! release tests.

use super::*;
use radix_lexer::{Interner, Span};
use radix_mir::{
    MirBlock, MirBlockId, MirCallee, MirConstant, MirFunction, MirFunctionId, MirOperand, MirParam,
    MirParamMode, MirPlace, MirPlaceBase, MirProgram, MirStatement, MirStatementKind, MirTemp,
    MirTempId, MirTerminator, MirTerminatorKind, MirType,
};
use radix_types::{Primitive, TypeTable};

#[derive(Default)]
struct TokenProbe {
    last_true: String,
    calls: usize,
}

unsafe extern "C" fn capture_tokens(
    arena: *mut TokenProbe,
    true_ptr: *const u8,
    true_len: i64,
    _false_ptr: *const u8,
    _false_len: i64,
    _none_ptr: *const u8,
    _none_len: i64,
    _tuple_ptr: *const u8,
    _tuple_len: i64,
) {
    // SAFETY: the test passes a live, exclusively borrowed `TokenProbe` as the arena pointer and
    // Cranelift emits valid UTF-8 token slices.
    let bytes =
        unsafe { std::slice::from_raw_parts(true_ptr, usize::try_from(true_len).unwrap_or(0)) };
    let text = std::str::from_utf8(bytes).unwrap_or("").to_owned();
    unsafe {
        (*arena).last_true = text;
        (*arena).calls += 1;
    }
}

unsafe extern "C" fn noop_trap(_arena: *const std::ffi::c_void, _ptr: *const u8, _len: i64) {}

unsafe extern "C" fn noop_call_hook(_arena: *const std::ffi::c_void) {}

fn make_helper_and_entries() -> (TypeTable, Interner, MirProgram) {
    let types = TypeTable::new();
    let interner = Interner::new();
    let integer = MirType::semantic(types.primitive(Primitive::Int));
    let span = Span::new(0, 0);

    // Helper: fn helper(x: int) -> int { return x + 10 }
    let param_x = radix_mir::MirLocalId(0);
    let temp_sum = MirTempId(0);
    let helper = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![MirParam {
            local: param_x,
            name: None,
            ty: integer,
            mode: MirParamMode::Owned,
            span,
        }],
        return_ty: integer,
        error_ty: None,
        is_async: false,
        is_generator: false,
        shader_stage: None,
        locals: vec![radix_mir::MirLocal {
            id: param_x,
            name: None,
            ty: integer,
            mutable: false,
            span,
        }],
        temps: vec![MirTemp {
            id: temp_sum,
            ty: integer,
            span,
        }],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![MirStatement {
                kind: MirStatementKind::Assign {
                    place: MirPlace {
                        base: MirPlaceBase::Temp(temp_sum),
                        projections: Vec::new(),
                    },
                    value: radix_mir::MirValue {
                        id: radix_mir::MirValueId(0),
                        ty: integer,
                        kind: radix_mir::MirValueKind::Binary {
                            op: radix_mir::MirBinOp::Add,
                            lhs: MirOperand::Place(MirPlace {
                                base: MirPlaceBase::Local(param_x),
                                projections: Vec::new(),
                            }),
                            rhs: MirOperand::Constant(MirConstant::Int(10)),
                        },
                        span,
                    },
                },
                span,
            }],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Temp(temp_sum))),
                span,
            },
            span,
        }],
        span,
    };

    let make_entry = |id: u32, arg: i64| MirFunction {
        id: MirFunctionId(id),
        source: None,
        name: None,
        params: Vec::new(),
        return_ty: integer,
        error_ty: None,
        is_async: false,
        is_generator: false,
        shader_stage: None,
        locals: Vec::new(),
        temps: vec![MirTemp {
            id: MirTempId(0),
            ty: integer,
            span,
        }],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![MirStatement {
                kind: MirStatementKind::Call {
                    callee: MirCallee::Function(MirFunctionId(0)),
                    args: vec![MirOperand::Constant(MirConstant::Int(arg))],
                    destination: Some(MirPlace {
                        base: MirPlaceBase::Temp(MirTempId(0)),
                        projections: Vec::new(),
                    }),
                },
                span,
            }],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(0)))),
                span,
            },
            span,
        }],
        span,
    };

    let program = MirProgram {
        functions: vec![helper, make_entry(1, 5), make_entry(2, 32)],
    };
    (types, interner, program)
}

#[test]
fn multi_entry_jit_bundle_compiles_shared_helper_once_and_runs_each_entry() {
    let (types, interner, program) = make_helper_and_entries();
    let structs = crate::StructMeta::default();
    let input = ProgramInput {
        structs: &structs,
        program: &program,
        types: &types,
        interner: &interner,
        entry: None,
        tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
        cli_help: None,
        device: None,
    };
    let symbols = [
        (
            crate::abi::SET_DISPLAY_TOKENS.name,
            capture_tokens as *const u8,
        ),
        (crate::abi::TRAP.name, noop_trap as *const u8),
        (crate::abi::CALL_ENTER.name, noop_call_hook as *const u8),
        (crate::abi::CALL_LEAVE.name, noop_call_hook as *const u8),
    ];
    let entries = vec![
        (
            MirFunctionId(1),
            ["true", "false", "none", "tuple"].map(str::to_owned),
        ),
        (
            MirFunctionId(2),
            ["verum", "falsum", "nihil", "iuncta"].map(str::to_owned),
        ),
        // Duplicate entry IDs are deduplicated cleanly.
        (
            MirFunctionId(1),
            ["ignored", "false", "none", "tuple"].map(str::to_owned),
        ),
    ];

    let bundle =
        lower_program_jit_entries(&input, &symbols, &entries).expect("bundle emits cleanly");
    assert_eq!(bundle.len(), 2);
    assert!(!bundle.is_empty());
    assert!(bundle.entry_for(MirFunctionId(99)).is_none());

    let entry1 = bundle.entry_for(MirFunctionId(1)).expect("entry 1 exists");
    let entry2 = bundle.entry_for(MirFunctionId(2)).expect("entry 2 exists");

    let mut probe = TokenProbe::default();
    // SAFETY: `bundle` is live and `probe` serves as the test arena for `capture_tokens`.
    let status1 = unsafe { entry1((&raw mut probe).cast()) };
    assert_eq!(status1, 15);
    assert_eq!(probe.last_true, "true");

    // SAFETY: `bundle` is live and `probe` serves as the test arena for `capture_tokens`.
    let status2 = unsafe { entry2((&raw mut probe).cast()) };
    assert_eq!(status2, 42);
    assert_eq!(probe.last_true, "verum");
    assert_eq!(probe.calls, 2);

    // SAFETY: no entry pointers are invoked after this release.
    unsafe { bundle.free_memory() };
}

#[test]
fn multi_entry_jit_bundle_declines_entry_with_parameters() {
    let (types, interner, program) = make_helper_and_entries();
    let structs = crate::StructMeta::default();
    let input = ProgramInput {
        structs: &structs,
        program: &program,
        types: &types,
        interner: &interner,
        entry: None,
        tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
        cli_help: None,
        device: None,
    };
    let symbols = [(
        crate::abi::SET_DISPLAY_TOKENS.name,
        capture_tokens as *const u8,
    )];
    let entries = vec![(
        MirFunctionId(0),
        ["true", "false", "none", "tuple"].map(str::to_owned),
    )];
    let err = lower_program_jit_entries(&input, &symbols, &entries)
        .err()
        .expect("entry with params must decline");
    assert_eq!(err.shape, "entry with parameters");
}
