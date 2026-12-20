use super::{
    ARENA_FUNCTION_MODIFIER_INVALID, MirValidationContext, validate_program,
    validate_program_with_device_roles_and_metadata,
};
use crate::device::MirDeviceFunctionMetadataMap;
use crate::dump::dump_program;
use crate::{
    MirBlock, MirBlockId, MirDeviceRole, MirFunction, MirFunctionId, MirKernelShaderStage,
    MirProgram, MirTerminator, MirTerminatorKind, MirType,
};
use handroll::FxHashMap;
use radix_hir::DefId;
use radix_lexer::Span;
use radix_types::{Primitive, TypeTable};

fn arena_program(
    is_arena: bool,
    is_async: bool,
    is_generator: bool,
    shader_stage: Option<MirKernelShaderStage>,
) -> (MirProgram, TypeTable) {
    let types = TypeTable::new();
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));
    let span = Span::default();
    let program = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: Some(DefId(7)),
            name: None,
            params: Vec::new(),
            locals: Vec::new(),
            temps: Vec::new(),
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: Vec::new(),
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(None),
                    span,
                },
                span,
            }],
            return_ty: vacuum,
            error_ty: None,
            is_async,
            is_generator,
            is_arena,
            shader_stage,
            span,
        }],
    };
    (program, types)
}

#[test]
fn validate_accepts_sync_host_arena_function() {
    let (program, types) = arena_program(true, false, false, None);
    let context = MirValidationContext::new(&types);
    assert!(validate_program(&program, &context).is_ok());
}

#[test]
fn validate_rejects_arena_on_async_generator_and_kernel_functions() {
    let cases = [
        ("async", true, false, None),
        ("generator", false, true, None),
        ("kernel", false, false, Some(MirKernelShaderStage::Compute)),
    ];
    for (label, is_async, is_generator, shader_stage) in cases {
        let (program, types) = arena_program(true, is_async, is_generator, shader_stage);
        let context = MirValidationContext::new(&types);
        let Err(errors) = validate_program(&program, &context) else {
            panic!("expected {label} arena function to be rejected");
        };
        assert_eq!(errors.len(), 1, "{label}: {errors:?}");
        assert_eq!(errors[0].issue, ARENA_FUNCTION_MODIFIER_INVALID, "{label}");
    }
}

#[test]
fn validate_rejects_arena_on_kernel_role_without_shader_stage() {
    let (program, types) = arena_program(true, false, false, None);
    let context = MirValidationContext::new(&types);
    let roles = FxHashMap::from_iter([(DefId(7), MirDeviceRole::Kernel)]);
    let errors = validate_program_with_device_roles_and_metadata(
        &program,
        &context,
        &roles,
        &MirDeviceFunctionMetadataMap::default(),
    )
    .expect_err("expected kernel-role arena function to be rejected");
    assert_eq!(errors.len(), 1, "{errors:?}");
    assert_eq!(errors[0].issue, ARENA_FUNCTION_MODIFIER_INVALID);

    let (staged, staged_types) =
        arena_program(true, false, false, Some(MirKernelShaderStage::Compute));
    let staged_context = MirValidationContext::new(&staged_types);
    let staged_errors = validate_program_with_device_roles_and_metadata(
        &staged,
        &staged_context,
        &roles,
        &MirDeviceFunctionMetadataMap::default(),
    )
    .expect_err("expected staged kernel-role arena function to be rejected");
    assert_eq!(staged_errors.len(), 1, "{staged_errors:?}");
    assert_eq!(staged_errors[0].issue, ARENA_FUNCTION_MODIFIER_INVALID);
}

#[test]
fn dump_program_marks_arena_functions() {
    let (arena, _) = arena_program(true, false, false, None);
    let (plain, _) = arena_program(false, false, false, None);
    let arena_dump = dump_program(&arena);
    let plain_dump = dump_program(&plain);
    assert!(
        arena_dump.starts_with("arena function f0 -> "),
        "unexpected arena dump: {arena_dump}"
    );
    assert!(
        plain_dump.starts_with("function f0 -> "),
        "unexpected plain dump: {plain_dump}"
    );
}
