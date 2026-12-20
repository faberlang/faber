//! A static `MirIntrinsic::TensorPermute` lowers to the permute bridge symbol on the
//! embedder device route instead of a named capability gap.

use crate::{StructMeta, emit_program_with_device};
use radix_lexer::{Interner, Span};
use radix_mir::{
    MirBlock, MirBlockId, MirFunction, MirFunctionId, MirIntrinsic, MirLocal, MirLocalId,
    MirOperand, MirParam, MirParamMode, MirPlace, MirProgram, MirRuntimeCall, MirStatement,
    MirStatementKind, MirTensorPermute, MirTerminator, MirTerminatorKind, MirType,
};
use radix_types::{IndexExpr, NumericWidth, Primitive, Type, TypeTable};

fn permute_fixture() -> (MirProgram, TypeTable, Interner) {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    fn dims(types: &mut TypeTable, extents: [u64; 3]) -> radix_types::IndexId {
        let cells: Vec<_> = extents
            .into_iter()
            .map(|extent| types.intern_index(IndexExpr::Literal(extent)))
            .collect();
        types.intern_index(IndexExpr::Tuple(cells))
    }
    let source_shape = dims(&mut types, [2, 3, 4]);
    // Output axis k reads source axis `axes[k]`: [4, 2, 3].
    let result_shape = dims(&mut types, [4, 2, 3]);
    let source_ty = MirType::semantic(types.intern(Type::Tensor(f32_ty, source_shape)));
    let result_ty = MirType::semantic(types.intern(Type::Tensor(f32_ty, result_shape)));

    let span = Span::default();
    let source = MirLocalId(0);
    let out = MirLocalId(1);
    let func = MirFunction {
        id: MirFunctionId(0),
        name: Some(interner.intern("tensor_permute_bridge")),
        source: None,
        params: vec![MirParam {
            local: source,
            name: Some(interner.intern("source")),
            ty: source_ty,
            mode: MirParamMode::Owned,
            span,
        }],
        locals: vec![
            MirLocal {
                id: source,
                name: Some(interner.intern("source")),
                ty: source_ty,
                mutable: false,
                span,
            },
            MirLocal {
                id: out,
                name: Some(interner.intern("out")),
                ty: result_ty,
                mutable: true,
                span,
            },
        ],
        temps: Vec::new(),
        return_ty: result_ty,
        error_ty: None,
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::local(out)),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::TensorPermute(
                            MirTensorPermute::from_usizes(&[2, 0, 1]).expect("a permutation"),
                        ),
                        args: vec![MirOperand::Place(MirPlace::local(source))],
                        return_ty: result_ty,
                    },
                },
                span,
            }],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(out)))),
                span,
            },
            span,
        }],
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };
    (
        MirProgram {
            functions: vec![func],
            ..MirProgram::default()
        },
        types,
        interner,
    )
}

#[test]
fn tensor_permute_clif_lowers_on_the_device_route() {
    let (program, types, interner) = permute_fixture();
    let route = crate::capability::DeviceRoute::default();
    emit_program_with_device(
        &program,
        &types,
        &interner,
        None,
        [String::new(), String::new(), String::new(), String::new()],
        &StructMeta::default(),
        Some(&route),
    )
    .expect("CLIF emit_program should succeed");
}

#[test]
fn tensor_permute_is_admitted_on_the_device_route_only() {
    let (program, types, _) = permute_fixture();
    let plain = crate::capability::classify_with_types(&program, &types);
    assert!(
        plain
            .gaps()
            .iter()
            .any(|gap| gap.shape().starts_with("runtime call") && gap.shape().contains("Permute")),
        "a staged permute stays a named runtime-call gap without a bridge route: {:?}",
        plain.gaps()
    );
    let route = crate::capability::DeviceRoute::default();
    let routed = crate::capability::classify_with_types_and_device(&program, &types, &route);
    assert!(
        routed.is_capable(),
        "the bridge executes a static permute: {:?}",
        routed.gaps()
    );
}
