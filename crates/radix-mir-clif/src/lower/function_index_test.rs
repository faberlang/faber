use super::*;
use cranelift_codegen::settings;
use cranelift_jit::{JITBuilder, JITModule};
use cranelift_module::default_libcall_names;
use radix_mir::{MirBlock, MirStatement, MirTerminator};
use radix_types::Primitive;

fn function(id: u32, calls: &[u32], ty: MirType) -> MirFunction {
    let span = Default::default();
    MirFunction {
        id: MirFunctionId(id),
        name: None,
        params: vec![],
        locals: vec![],
        temps: vec![],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            span,
            statements: calls
                .iter()
                .map(|id| MirStatement {
                    kind: MirStatementKind::Call {
                        destination: None,
                        callee: MirCallee::Function(MirFunctionId(*id)),
                        args: vec![],
                    },
                    span,
                })
                .collect(),
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span,
            },
        }],
        return_ty: ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        source: None,
        span,
    }
}

#[test]
fn indexed_reachable_functions_preserve_first_definition_and_queue_order() {
    for n in [64, 128] {
        let types = TypeTable::new();
        let ty = MirType::semantic(types.primitive(Primitive::Void));
        let mut functions: Vec<_> = (0..n)
            .map(|id| {
                let calls = if id + 1 < n {
                    vec![id + 1, id + 1]
                } else {
                    vec![]
                };
                function(id, &calls, ty.clone())
            })
            .collect();
        // The duplicate must never be lowered: it refers to a missing function.
        functions.push(function(1, &[n + 1], ty));
        let program = MirProgram { functions };
        let interner = Interner::new();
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
        let isa = cranelift_native::builder()
            .unwrap()
            .finish(settings::Flags::new(settings::builder()))
            .unwrap();
        let mut module = JITModule::new(JITBuilder::with_isa(isa, default_libcall_names()));
        let mut state = build_module_state(&mut module, &input, EntryMode::InProcess);
        let first = state.function_id(MirFunctionId(0)).unwrap();
        assert_eq!(state.function_id(MirFunctionId(0)).unwrap(), first);
        assert_eq!(state.pending, vec![MirFunctionId(0)]);
        drain_pending_lowering(&mut state).unwrap();
        assert_eq!(state.functions.len(), n as usize);
        assert!(state.pending.is_empty());
        // CLIF function IDs reflect declaration order for this direct chain.
        for id in 1..n {
            assert!(
                state.functions[&MirFunctionId(id - 1)].as_u32()
                    < state.functions[&MirFunctionId(id)].as_u32()
            );
        }
        assert_eq!(
            state.function_id(MirFunctionId(n + 1)).unwrap_err().shape,
            "unknown callee"
        );
        state.pending.push(MirFunctionId(n + 1));
        assert_eq!(
            drain_pending_lowering(&mut state).unwrap_err().shape,
            "unknown callee"
        );
    }
}
