//! Unit tests for single-use (`one_shot_sermo_handles`) detection and `SERMO_RELEASE` lowering.

use radix_hir::DefId;
use radix_lexer::{Interner, Span};
use radix_mir::{
    MirBlock, MirBlockId, MirConstant, MirConversion, MirConversionFlavor, MirFunction,
    MirFunctionId, MirIntrinsic, MirLocal, MirLocalId, MirOperand, MirPlace, MirProgram,
    MirRuntimeCall, MirSermoOp, MirStatement, MirStatementKind, MirTemp, MirTempId, MirTerminator,
    MirTerminatorKind, MirType, MirValue, MirValueId, MirValueKind,
};
use radix_types::{BitsWidth, Primitive, Type, TypeTable};

use super::super::Slot;
use super::one_shot_sermo_handles;
use crate::{StructMeta, emit_program};

fn span() -> Span {
    Span::default()
}

fn handle_ty(types: &mut TypeTable) -> MirType {
    MirType::semantic(types.intern(Type::Struct(DefId(900))))
}

fn bytes_ty(types: &mut TypeTable) -> MirType {
    let b8 = types.intern(Type::Bits(BitsWidth::B8));
    MirType::semantic(types.intern(Type::Array(b8)))
}

fn rt_stmt(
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
        span: span(),
    }
}

fn conv_stmt(
    source: MirOperand,
    source_ty: MirType,
    target_ty: MirType,
    destination: MirPlace,
    recovery: Option<MirOperand>,
) -> MirStatement {
    let conversion = MirConversion {
        source_ty,
        target_ty,
        flavor: MirConversionFlavor::Runtime,
        params: Vec::new(),
        recovery,
        recovery_block: None,
        store: None,
        struct_defaults: Vec::new(),
    };
    rt_stmt(
        MirIntrinsic::Convert(conversion),
        vec![source],
        Some(destination),
        target_ty,
    )
}

fn mk_block(id: u32, statements: Vec<MirStatement>, kind: MirTerminatorKind) -> MirBlock {
    MirBlock {
        id: MirBlockId(id),
        statements,
        terminator: MirTerminator { kind, span: span() },
        span: span(),
    }
}

fn mk_fn(
    locals: Vec<MirLocal>,
    temps: Vec<MirTemp>,
    blocks: Vec<MirBlock>,
    return_ty: MirType,
    error_ty: Option<MirType>,
) -> MirFunction {
    MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: Vec::new(),
        locals,
        temps,
        blocks,
        return_ty,
        error_ty,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    }
}

fn local(id: u32, ty: MirType) -> MirLocal {
    MirLocal {
        id: MirLocalId(id),
        name: None,
        ty,
        mutable: false,
        span: span(),
    }
}

fn temp(id: u32, ty: MirType) -> MirTemp {
    MirTemp {
        id: MirTempId(id),
        ty,
        span: span(),
    }
}

fn object_names_symbol(object: &[u8], name: &str) -> bool {
    object.windows(name.len()).any(|w| w == name.as_bytes())
}

#[test]
fn async_clock_drain_uses_host_marker_but_sync_clock_does_not() {
    let mut types = TypeTable::new();
    let handle = handle_ty(&mut types);
    let void = MirType::semantic(types.primitive(Primitive::Void));
    let mut interner = Interner::new();
    let route = interner.intern("faber:clock/dormiet");
    let conversion = MirConversion {
        source_ty: handle,
        target_ty: void,
        flavor: MirConversionFlavor::Runtime,
        params: Vec::new(),
        recovery: None,
        recovery_block: None,
        store: None,
        struct_defaults: Vec::new(),
    };
    let mut function = mk_fn(
        Vec::new(),
        vec![temp(0, handle)],
        vec![mk_block(
            0,
            vec![
                rt_stmt(
                    MirIntrinsic::ChannelOpen,
                    vec![MirOperand::Constant(MirConstant::String(route))],
                    Some(MirPlace::temp(MirTempId(0))),
                    handle,
                ),
                rt_stmt(
                    MirIntrinsic::ChannelSetOpener,
                    vec![
                        MirOperand::Temp(MirTempId(0)),
                        MirOperand::Constant(MirConstant::Int(1)),
                    ],
                    None,
                    void,
                ),
                rt_stmt(
                    MirIntrinsic::Convert(conversion),
                    vec![MirOperand::Temp(MirTempId(0))],
                    None,
                    void,
                ),
            ],
            MirTerminatorKind::Return(None),
        )],
        void,
        None,
    );
    for (is_async, expected) in [
        (false, "__faber_clif_v1_sermo_drain"),
        (true, "__faber_clif_v1_async_timer_drain"),
    ] {
        function.is_async = is_async;
        let program = MirProgram {
            functions: vec![function.clone()],
        };
        let object = emit_program(
            &program,
            &types,
            &interner,
            Some(MirFunctionId(0)),
            ["true", "false", "none", "tuple"].map(str::to_owned),
            &StructMeta::default(),
        )
        .expect("clock drain lowers");
        assert!(object_names_symbol(&object.bytes, expected));
    }
}

#[test]
fn one_shot_open_opener_convert_emits_sermo_release() {
    let mut types = TypeTable::new();
    let h = handle_ty(&mut types);
    let b = bytes_ty(&mut types);
    let void_ty = MirType::semantic(types.primitive(Primitive::Void));
    let err_ty = MirType::semantic(types.primitive(Primitive::String));
    let mut interner = Interner::new();
    let route = interner.intern("solum:partem");

    let function = mk_fn(
        vec![local(0, b)],
        vec![temp(0, h)],
        vec![mk_block(
            0,
            vec![
                rt_stmt(
                    MirIntrinsic::ChannelOpen,
                    vec![MirOperand::Constant(MirConstant::String(route))],
                    Some(MirPlace::temp(MirTempId(0))),
                    h,
                ),
                rt_stmt(
                    MirIntrinsic::ChannelSetOpener,
                    vec![
                        MirOperand::Temp(MirTempId(0)),
                        MirOperand::Constant(MirConstant::Int(1)),
                    ],
                    None,
                    void_ty,
                ),
                conv_stmt(
                    MirOperand::Temp(MirTempId(0)),
                    h,
                    b,
                    MirPlace::local(MirLocalId(0)),
                    None,
                ),
                rt_stmt(
                    MirIntrinsic::Channel(MirSermoOp::ReleaseStorage),
                    vec![MirOperand::Temp(MirTempId(0))],
                    None,
                    void_ty,
                ),
            ],
            MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(MirLocalId(0))))),
        )],
        b,
        Some(err_ty),
    );

    assert!(one_shot_sermo_handles(&function).contains(&Slot::Temp(MirTempId(0))));

    let program = MirProgram {
        functions: vec![function],
    };
    let object = emit_program(
        &program,
        &types,
        &interner,
        Some(MirFunctionId(0)),
        ["true", "false", "none", "tuple"].map(str::to_owned),
        &StructMeta::default(),
    )
    .expect("one-shot sermo convert lowers");
    assert!(
        object_names_symbol(&object.bytes, "__faber_clif_v1_sermo_release"),
        "expected __faber_clif_v1_sermo_release in emitted object"
    );
}

#[test]
fn reused_conversation_handle_does_not_emit_sermo_release() {
    let mut types = TypeTable::new();
    let h = handle_ty(&mut types);
    let b = bytes_ty(&mut types);
    let bool_ty = MirType::semantic(types.primitive(Primitive::Bool));
    let err_ty = MirType::semantic(types.primitive(Primitive::String));
    let mut interner = Interner::new();
    let route = interner.intern("runtime:echo");

    let function = mk_fn(
        vec![local(0, h), local(1, b), local(2, bool_ty)],
        vec![],
        vec![mk_block(
            0,
            vec![
                rt_stmt(
                    MirIntrinsic::ChannelOpen,
                    vec![MirOperand::Constant(MirConstant::String(route))],
                    Some(MirPlace::local(MirLocalId(0))),
                    h,
                ),
                conv_stmt(
                    MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    h,
                    b,
                    MirPlace::local(MirLocalId(1)),
                    None,
                ),
                rt_stmt(
                    MirIntrinsic::Channel(MirSermoOp::Close),
                    vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                    Some(MirPlace::local(MirLocalId(2))),
                    bool_ty,
                ),
            ],
            MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(MirLocalId(1))))),
        )],
        b,
        Some(err_ty),
    );

    assert!(one_shot_sermo_handles(&function).is_empty());

    let program = MirProgram {
        functions: vec![function],
    };
    let object = emit_program(
        &program,
        &types,
        &interner,
        Some(MirFunctionId(0)),
        ["true", "false", "none", "tuple"].map(str::to_owned),
        &StructMeta::default(),
    )
    .expect("reused sermo convert lowers");
    assert!(
        !object_names_symbol(&object.bytes, "__faber_clif_v1_sermo_release"),
        "reused handle must not emit __faber_clif_v1_sermo_release"
    );
}

#[test]
fn hoisted_open_outside_loop_is_not_one_shot_while_in_loop_open_is() {
    let mut types = TypeTable::new();
    let h = handle_ty(&mut types);
    let b = bytes_ty(&mut types);
    let mut interner = Interner::new();
    let route = interner.intern("solum:partem");

    // Open in block 0, convert in block 1 looping back to block 1: NOT one-shot.
    let hoisted = mk_fn(
        vec![local(0, h), local(1, b)],
        vec![],
        vec![
            mk_block(
                0,
                vec![rt_stmt(
                    MirIntrinsic::ChannelOpen,
                    vec![MirOperand::Constant(MirConstant::String(route))],
                    Some(MirPlace::local(MirLocalId(0))),
                    h,
                )],
                MirTerminatorKind::Goto(MirBlockId(1)),
            ),
            mk_block(
                1,
                vec![conv_stmt(
                    MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    h,
                    b,
                    MirPlace::local(MirLocalId(1)),
                    None,
                )],
                MirTerminatorKind::Goto(MirBlockId(1)),
            ),
        ],
        b,
        None,
    );
    assert!(one_shot_sermo_handles(&hoisted).is_empty());

    // Open and convert inside the same loop block: IS one-shot.
    let in_loop = mk_fn(
        vec![local(0, b)],
        vec![temp(0, h)],
        vec![mk_block(
            0,
            vec![
                rt_stmt(
                    MirIntrinsic::ChannelOpen,
                    vec![MirOperand::Constant(MirConstant::String(route))],
                    Some(MirPlace::temp(MirTempId(0))),
                    h,
                ),
                conv_stmt(
                    MirOperand::Temp(MirTempId(0)),
                    h,
                    b,
                    MirPlace::local(MirLocalId(0)),
                    None,
                ),
            ],
            MirTerminatorKind::Goto(MirBlockId(0)),
        )],
        b,
        None,
    );
    assert!(one_shot_sermo_handles(&in_loop).contains(&Slot::Temp(MirTempId(0))));

    // Handle copied to another local escapes: NOT one-shot.
    let escaped = mk_fn(
        vec![local(0, h), local(1, h), local(2, b)],
        vec![],
        vec![mk_block(
            0,
            vec![
                rt_stmt(
                    MirIntrinsic::ChannelOpen,
                    vec![MirOperand::Constant(MirConstant::String(route))],
                    Some(MirPlace::local(MirLocalId(0))),
                    h,
                ),
                MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::local(MirLocalId(1)),
                        value: MirValue {
                            id: MirValueId(0),
                            ty: h,
                            kind: MirValueKind::Operand(MirOperand::Place(MirPlace::local(
                                MirLocalId(0),
                            ))),
                            span: span(),
                        },
                    },
                    span: span(),
                },
                conv_stmt(
                    MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    h,
                    b,
                    MirPlace::local(MirLocalId(2)),
                    None,
                ),
            ],
            MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(MirLocalId(2))))),
        )],
        b,
        None,
    );
    assert!(one_shot_sermo_handles(&escaped).is_empty());
}

#[test]
fn recovery_block_loop_is_not_one_shot() {
    let mut types = TypeTable::new();
    let h = handle_ty(&mut types);
    let b = bytes_ty(&mut types);
    let mut interner = Interner::new();
    let route = interner.intern("solum:partem");

    let conv_with_recovery_block = |source: MirOperand,
                                    source_ty: MirType,
                                    target_ty: MirType,
                                    destination: MirPlace,
                                    recovery_block: MirBlockId| {
        let mut stmt = conv_stmt(source, source_ty, target_ty, destination, None);
        if let MirStatementKind::RuntimeCall { call, .. } = &mut stmt.kind
            && let MirIntrinsic::Convert(conversion) = &mut call.intrinsic
        {
            conversion.recovery_block = Some(recovery_block);
        }
        stmt
    };

    // Cycle formed solely through the convert statement's own recovery_block edge: NOT one-shot.
    let direct_recovery_loop = mk_fn(
        vec![local(0, h), local(1, b)],
        vec![],
        vec![
            mk_block(
                0,
                vec![rt_stmt(
                    MirIntrinsic::ChannelOpen,
                    vec![MirOperand::Constant(MirConstant::String(route))],
                    Some(MirPlace::local(MirLocalId(0))),
                    h,
                )],
                MirTerminatorKind::Goto(MirBlockId(1)),
            ),
            mk_block(
                1,
                vec![conv_with_recovery_block(
                    MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    h,
                    b,
                    MirPlace::local(MirLocalId(1)),
                    MirBlockId(2),
                )],
                MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(MirLocalId(1))))),
            ),
            mk_block(2, vec![], MirTerminatorKind::Goto(MirBlockId(1))),
        ],
        b,
        None,
    );
    assert!(one_shot_sermo_handles(&direct_recovery_loop).is_empty());

    // Cycle formed through a downstream block's recovery_block edge: NOT one-shot.
    let indirect_recovery_loop = mk_fn(
        vec![local(0, h), local(1, b)],
        vec![],
        vec![
            mk_block(
                0,
                vec![rt_stmt(
                    MirIntrinsic::ChannelOpen,
                    vec![MirOperand::Constant(MirConstant::String(route))],
                    Some(MirPlace::local(MirLocalId(0))),
                    h,
                )],
                MirTerminatorKind::Goto(MirBlockId(1)),
            ),
            mk_block(
                1,
                vec![conv_stmt(
                    MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    h,
                    b,
                    MirPlace::local(MirLocalId(1)),
                    None,
                )],
                MirTerminatorKind::Goto(MirBlockId(2)),
            ),
            mk_block(
                2,
                vec![conv_with_recovery_block(
                    MirOperand::Place(MirPlace::local(MirLocalId(1))),
                    b,
                    b,
                    MirPlace::local(MirLocalId(1)),
                    MirBlockId(1),
                )],
                MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(MirLocalId(1))))),
            ),
        ],
        b,
        None,
    );
    assert!(one_shot_sermo_handles(&indirect_recovery_loop).is_empty());

    // Acyclic recovery_block exiting without revisiting the convert block: IS one-shot.
    let acyclic_recovery = mk_fn(
        vec![local(0, h), local(1, b)],
        vec![],
        vec![
            mk_block(
                0,
                vec![rt_stmt(
                    MirIntrinsic::ChannelOpen,
                    vec![MirOperand::Constant(MirConstant::String(route))],
                    Some(MirPlace::local(MirLocalId(0))),
                    h,
                )],
                MirTerminatorKind::Goto(MirBlockId(1)),
            ),
            mk_block(
                1,
                vec![conv_with_recovery_block(
                    MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    h,
                    b,
                    MirPlace::local(MirLocalId(1)),
                    MirBlockId(2),
                )],
                MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(MirLocalId(1))))),
            ),
            mk_block(
                2,
                vec![],
                MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(MirLocalId(1))))),
            ),
        ],
        b,
        None,
    );
    assert!(one_shot_sermo_handles(&acyclic_recovery).contains(&Slot::Local(MirLocalId(0))));
}
