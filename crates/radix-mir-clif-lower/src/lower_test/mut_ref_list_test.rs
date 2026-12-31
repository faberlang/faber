//! CLIF lowering of list operations received through a mutable reference local,
//! the carrier a `mut mut list<int> x ← b` binding lowers to.

use super::*;
use radix_types::SemanticMutability::Mutable;

/// Lower a program whose only statements act on local 0 through the given
/// collection operations, each storing its integer result into local 1; `Err`
/// carries the decline reason.
fn lower_receiver_ops(
    types: &mut TypeTable,
    receiver: MirType,
    ops: &[MirCollectionOp],
) -> Result<Vec<u8>, String> {
    let numerus = ty(types, Primitive::Int);
    let statements = ops
        .iter()
        .map(|op| {
            runtime_call(
                MirIntrinsic::Collection(*op),
                vec![
                    MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    MirOperand::Constant(MirConstant::Int(4)),
                ],
                Some(MirPlace::local(MirLocalId(1))),
                numerus,
            )
        })
        .collect();
    lower_statements(
        types,
        vec![local(0, receiver), local(1, numerus)],
        statements,
    )
}

fn lower_statements(
    types: &mut TypeTable,
    locals: Vec<MirLocal>,
    statements: Vec<MirStatement>,
) -> Result<Vec<u8>, String> {
    let program = single_function(FunctionShape {
        params: Vec::new(),
        locals,
        temps: Vec::new(),
        statements,
        terminator: MirTerminatorKind::Return(None),
        return_ty: ty(types, Primitive::Void),
        error_ty: None,
        is_async: false,
        is_generator: false,
    });
    let interner = Interner::new();
    let input = ProgramInput {
        structs: &StructMeta::default(),
        program: &program,
        types,
        interner: &interner,
        entry: Some(MirFunctionId(0)),
        tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
        cli_help: None,
        device: None,
    };
    lower_program(&input).map_err(|decline| decline.shape)
}

/// `list<int>` wrapped in `depth` mutable references.
fn mut_ref_list(types: &mut TypeTable, depth: usize) -> MirType {
    let numerus = types.primitive(Primitive::Int);
    let mut ty = types.array(numerus);
    for _ in 0..depth {
        ty = types.reference(Mutable, ty);
    }
    MirType::semantic(ty)
}

#[test]
fn list_ops_through_a_mutable_reference_local_lower_like_a_bare_list() {
    for depth in 1..=2 {
        let mut types = TypeTable::new();
        let receiver = mut_ref_list(&mut types, depth);
        let object = lower_receiver_ops(
            &mut types,
            receiver,
            &[
                MirCollectionOp::Append,
                MirCollectionOp::Length,
                MirCollectionOp::Index,
                MirCollectionOp::Sum,
            ],
        )
        .unwrap_or_else(|decline| {
            panic!("list operations through {depth} mutable reference(s) decline: {decline}")
        });
        assert!(names(&object, crate::abi::LIST_PUSH.name));
        assert!(names(&object, crate::abi::LIST_LEN.name));
    }
}

#[test]
fn element_reads_and_writes_through_a_mutable_reference_local_lower() {
    for projection in [
        MirProjection::Index(MirOperand::Constant(MirConstant::Int(4))),
        MirProjection::ProvenIndex(MirOperand::Constant(MirConstant::Int(4))),
    ] {
        let mut types = TypeTable::new();
        let numerus = ty(&types, Primitive::Int);
        let receiver = mut_ref_list(&mut types, 1);
        let element = MirPlace {
            base: MirPlaceBase::Local(MirLocalId(0)),
            projections: vec![projection.clone()],
        };
        let assign = |place, operand, id| MirStatement {
            kind: MirStatementKind::Assign {
                place,
                value: MirValue {
                    id: MirValueId(id),
                    kind: MirValueKind::Operand(operand),
                    ty: numerus,
                    span: sample_span(),
                },
            },
            span: sample_span(),
        };
        let object = lower_statements(
            &mut types,
            vec![local(0, receiver), local(1, numerus)],
            vec![
                assign(
                    MirPlace::local(MirLocalId(1)),
                    MirOperand::Place(element.clone()),
                    0,
                ),
                assign(element, MirOperand::Constant(MirConstant::Int(4)), 1),
            ],
        )
        .expect("element access through a mutable reference lowers");
        assert!(!object.is_empty());
    }
}

#[test]
fn scalar_reference_receiver_still_declines() {
    let mut types = TypeTable::new();
    let scalar = MirType::semantic(types.reference(Mutable, types.primitive(Primitive::Int)));
    let decline = lower_receiver_ops(&mut types, scalar, &[MirCollectionOp::Append])
        .expect_err("a referenced scalar is not a list");
    assert!(!decline.is_empty());
}

#[test]
fn bounded_list_append_through_a_reference_keeps_its_capacity_guard() {
    let mut types = TypeTable::new();
    let numerus = types.primitive(Primitive::Int);
    let capacity = types.intern_index(radix_types::IndexExpr::Literal(2));
    let bounded = types.bounded_array(numerus, capacity);
    for depth in 0..=1 {
        let mut receiver = bounded;
        for _ in 0..depth {
            receiver = types.reference(Mutable, receiver);
        }
        let object = lower_receiver_ops(
            &mut types,
            MirType::semantic(receiver),
            &[MirCollectionOp::Append],
        )
        .expect("append to a bounded list through a reference lowers");
        assert!(names(&object, crate::abi::TRAP.name));
        assert!(names(&object, crate::abi::LIST_LEN.name));
    }
}
