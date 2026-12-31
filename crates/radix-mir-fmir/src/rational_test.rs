use radix_hir::DefId;
use radix_lexer::Span;
use radix_mir_core::{
    MirBlock, MirBlockId, MirConstant, MirFunction, MirFunctionId, MirOperand, MirProgram,
    MirScalarLayout, MirTerminator, MirTerminatorKind, MirType, MirValidationContext,
};
use radix_mir_validate::validate_program;
use radix_types::TypeTable;

#[test]
fn rational_program_roundtrips_and_rejects_invalid_components() {
    let mut types = TypeTable::new();
    let ty = MirType::semantic(types.rational());
    let constant = MirConstant::Rational {
        numerator: "-184467440737095516160000000000000000001".into(),
        denominator: "2".into(),
    };
    let mut program = MirProgram::new();
    program.functions.push(MirFunction {
        id: MirFunctionId(0),
        source: Some(DefId(7)),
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
        return_ty: ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: Span::default(),
    });
    let bytes = postcard::to_allocvec(&program).unwrap();
    let restored: MirProgram = postcard::from_bytes(&bytes).unwrap();
    assert_eq!(restored, program);
    let snapshot_bytes = postcard::to_allocvec(&types.snapshot()).unwrap();
    let snapshot = postcard::from_bytes(&snapshot_bytes).unwrap();
    let restored_types = TypeTable::from_snapshot(snapshot).unwrap();
    validate_program(&restored, &MirValidationContext::new(&restored_types)).unwrap();
    let json = serde_json::to_string(&program).unwrap();
    let restored: MirProgram = serde_json::from_str(&json).unwrap();
    assert_eq!(restored, program);
    validate_program(&restored, &MirValidationContext::new(&types)).unwrap();
    let index = |bytes: Vec<u8>| bytes[0];
    assert_eq!(index(postcard::to_allocvec(&constant).unwrap()), 14);
    assert_eq!(
        index(postcard::to_allocvec(&MirScalarLayout::Rational).unwrap()),
        18
    );
    for (n, d) in [("2", "4"), ("1", "0"), ("1", "-2"), ("01", "2")] {
        let mut invalid = program.clone();
        invalid.functions[0].blocks[0].terminator.kind =
            MirTerminatorKind::Return(Some(MirOperand::Constant(MirConstant::Rational {
                numerator: n.into(),
                denominator: d.into(),
            })));
        let encoded = postcard::to_allocvec(&invalid).unwrap();
        let decoded: MirProgram = postcard::from_bytes(&encoded).unwrap();
        assert!(
            validate_program(&decoded, &MirValidationContext::new(&types)).is_err(),
            "{n}/{d}"
        );
    }
}
