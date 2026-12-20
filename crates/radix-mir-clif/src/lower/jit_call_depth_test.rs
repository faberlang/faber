use super::*;

#[derive(Default)]
struct Probe {
    entered: usize,
    left: usize,
}

unsafe extern "C" fn enter(probe: *mut Probe) {
    unsafe { (*probe).entered += 1 };
}

unsafe extern "C" fn leave(probe: *mut Probe) {
    unsafe { (*probe).left += 1 };
}

unsafe extern "C" fn tokens(
    _: *mut Probe,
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

#[test]
fn jit_embedding_keeps_frame_callbacks() {
    let types = TypeTable::new();
    let function = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![],
        locals: vec![],
        temps: vec![],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span: Span::default(),
            },
            span: Span::default(),
        }],
        return_ty: MirType::semantic(types.primitive(Primitive::Void)),
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: Span::default(),
    };
    let program = MirProgram {
        functions: vec![function],
    };
    let structs = crate::StructMeta::default();
    let interner = Interner::new();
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
    let symbols = [
        (crate::abi::SET_DISPLAY_TOKENS.name, tokens as *const u8),
        (crate::abi::CALL_ENTER.name, enter as *const u8),
        (crate::abi::CALL_LEAVE.name, leave as *const u8),
    ];
    let jit = lower_program_jit(&input, &symbols).expect("JIT image");
    let mut probe = Probe::default();
    // SAFETY: the callbacks use this live probe, not a runtime arena.
    assert_eq!(unsafe { (jit.incipit())((&raw mut probe).cast()) }, 0);
    assert_eq!((probe.entered, probe.left), (1, 1));
}
