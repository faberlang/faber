//! inf track U4: a serialized MIR program carries the `inf` type and a
//! `Magnus` constant through the postcard and JSON carriers, and the appended
//! serde indices of the new MIR variants are pinned (inf-delivery rulings 34,
//! 46; the append-only rule of the spec's §2 runner row).

use radix_hir::DefId;
use radix_lexer::Span;
use radix_mir_core::{
    MirBlock, MirBlockId, MirConstant, MirFunction, MirFunctionId, MirOperand, MirProgram,
    MirScalarLayout, MirSermoOp, MirTerminator, MirTerminatorKind, MirType,
};
use radix_types::{NumericWidth, Primitive, Type, TypeTable};

const TWO_64: &str = "18446744073709551616";

fn program_returning(constants: &[MirConstant]) -> (MirProgram, radix_types::TypeId, TypeTable) {
    let mut types = TypeTable::new();
    let inf = types.sized_numeric(Primitive::Int, NumericWidth::Inf);
    let mut program = MirProgram::new();
    for (index, constant) in constants.iter().enumerate() {
        program.functions.push(MirFunction {
            id: MirFunctionId(u32::try_from(index).expect("small")),
            source: None,
            name: None,
            params: vec![],
            locals: vec![],
            temps: vec![],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Constant(constant.clone()))),
                    span: Span::default(),
                },
                span: Span::default(),
            }],
            return_ty: MirType::semantic(inf),
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: Span::default(),
        });
    }
    (program, inf, types)
}

#[test]
fn an_inf_constant_round_trips_through_the_postcard_program() {
    let constants = [
        MirConstant::Magnus(TWO_64.to_owned()),
        MirConstant::Magnus(format!("-{TWO_64}")),
        MirConstant::Magnus("1".repeat(400)),
        MirConstant::UInt(u64::MAX),
        MirConstant::Int(i64::MIN),
    ];
    let (program, inf, types) = program_returning(&constants);
    let bytes = postcard::to_allocvec(&program).expect("encode");
    let decoded: MirProgram = postcard::from_bytes(&bytes).expect("decode");
    assert_eq!(decoded, program, "every constant comes back byte for byte");
    let restored: Vec<&MirConstant> = decoded
        .functions
        .iter()
        .map(|function| match &function.blocks[0].terminator.kind {
            MirTerminatorKind::Return(Some(MirOperand::Constant(constant))) => constant,
            other => panic!("not a constant return: {other:?}"),
        })
        .collect();
    assert_eq!(restored[0], &MirConstant::Magnus(TWO_64.to_owned()));
    assert_eq!(restored[2], &MirConstant::Magnus("1".repeat(400)));
    // The type table snapshot carries the `inf` width too.
    let snapshot_bytes = postcard::to_allocvec(&types.snapshot()).expect("encode snapshot");
    let snapshot = postcard::from_bytes(&snapshot_bytes).expect("decode snapshot");
    let table = TypeTable::from_snapshot(snapshot).expect("snapshot");
    assert_eq!(
        *table.get(inf),
        Type::SizedNumeric(Primitive::Int, NumericWidth::Inf)
    );
}

#[test]
fn an_inf_constant_round_trips_through_the_text_program_json() {
    let (program, _, _) = program_returning(&[MirConstant::Magnus(format!("-{TWO_64}"))]);
    let json = serde_json::to_string(&program).expect("json");
    let back: MirProgram = serde_json::from_str(&json).expect("decode");
    assert_eq!(back, program);
}

#[test]
fn the_new_variants_are_appended_so_every_earlier_index_is_unchanged() {
    // Postcard encodes a variant as its position.
    let index = |bytes: Vec<u8>| bytes[0];
    assert_eq!(
        index(postcard::to_allocvec(&MirConstant::Int(1)).expect("postcard")),
        0
    );
    assert_eq!(
        index(
            postcard::to_allocvec(&MirConstant::ShapeSize {
                shape: radix_types::IndexId(0),
                axis: None
            })
            .expect("postcard")
        ),
        11,
        "ShapeSize was the last constant before `inf`"
    );
    assert_eq!(
        index(postcard::to_allocvec(&MirConstant::Magnus(TWO_64.to_owned())).expect("postcard")),
        12
    );
    assert_eq!(
        index(postcard::to_allocvec(&MirScalarLayout::F64).expect("postcard")),
        13
    );
    assert_eq!(
        index(postcard::to_allocvec(&MirScalarLayout::Magnus).expect("postcard")),
        14
    );
}

#[test]
fn sermo_variants_append_without_shifting_the_existing_wire_indices() {
    let index = |value: MirSermoOp| postcard::to_allocvec(&value).expect("postcard")[0];
    assert_eq!(index(MirSermoOp::SendView), 0);
    assert_eq!(index(MirSermoOp::ReceiveView), 1);
    assert_eq!(index(MirSermoOp::Send), 2);
    assert_eq!(index(MirSermoOp::Flush), 3);
    assert_eq!(index(MirSermoOp::Finish), 4);
    assert_eq!(index(MirSermoOp::Close), 5);
    assert_eq!(index(MirSermoOp::CloseFailed), 6);
    assert_eq!(index(MirSermoOp::CloseError), 7);
    assert_eq!(index(MirSermoOp::Receive { frame: DefId(7) }), 8);
    assert_eq!(index(MirSermoOp::Cursor { frame: DefId(7) }), 9);
    assert_eq!(index(MirSermoOp::DrainCursor), 10);
    assert_eq!(index(MirSermoOp::ReleaseStorage), 11);
    assert_eq!(index(MirSermoOp::ResourceId), 12);
    assert_eq!(index(MirSermoOp::ResourceIdFailed), 13);
    assert_eq!(index(MirSermoOp::ResourceIdError), 14);
}
