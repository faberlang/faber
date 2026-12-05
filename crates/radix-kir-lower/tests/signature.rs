//! The expected order comes from MIR bindings, not the emitted parameter list.
use radix_kir::build::{KernelBuilder, ProgramBuilder};
use radix_kir::validate::{ValidationError, validate};
use radix_kir::{Access, KernelTier, Launch, Param, ScalarType, Size, Target};
use radix_kir_lower::LowerError;
use radix_kir_lower::signature::{pin, project};
use radix_mir::{
    MirFunctionId, MirKernelDispatchSize, MirKernelResource, MirKernelResourceAccess,
    MirKernelResourceKind, MirKernelResourceRole, MirKernelSignature, MirType, MirWorkgroupSize,
};
use radix_types::{NumericWidth, Primitive, TypeTable};

fn signature() -> MirKernelSignature {
    let mut table = TypeTable::new();
    let ty = MirType::semantic(table.sized_numeric(Primitive::Float, NumericWidth::F32));
    let resource = |binding, role, access| MirKernelResource {
        group: 0,
        binding,
        kind: MirKernelResourceKind::StorageBuffer,
        role,
        access,
        element_ty: ty,
        element_count: 64,
        source_local: None,
        source_name: Some(format!("b{binding}")),
        reduced_projection: None,
        class_origin: None,
    };
    MirKernelSignature {
        function: MirFunctionId(0),
        // Role order is deliberately not binding order.
        input: resource(
            3,
            MirKernelResourceRole::Input,
            MirKernelResourceAccess::Read,
        ),
        output: resource(
            1,
            MirKernelResourceRole::Output,
            MirKernelResourceAccess::Write,
        ),
        extra_inputs: vec![],
        extra_outputs: vec![],
        accumulation_buffers: vec![],
        builtin_inputs: vec![],
        called_builtins: vec![],
        workgroup: MirWorkgroupSize { x: 64, y: 1, z: 1 },
        dispatch_size: MirKernelDispatchSize { x: 64, y: 1, z: 1 },
    }
}
fn parameter(resource: &MirKernelResource) -> Result<Param, LowerError> {
    if resource.kind != MirKernelResourceKind::StorageBuffer {
        return Err(LowerError::Signature {
            reason: "fixture only maps storage buffers",
        });
    }
    let access = match resource.access {
        MirKernelResourceAccess::Read => Access::Read,
        MirKernelResourceAccess::Write => Access::Write,
        MirKernelResourceAccess::ReadWrite => Access::ReadWrite,
    };
    Ok(Param::buffer(
        resource.source_name.as_deref().expect("fixture name"),
        ScalarType::F32,
        access,
    ))
}
#[test]
fn mir_binding_order_is_pinned_independently_and_reorder_is_refused() {
    let source = signature();
    let expected = project(&source, parameter).unwrap();
    assert_eq!(
        expected,
        vec![
            Param::buffer("b1", ScalarType::F32, Access::Write),
            Param::buffer("b3", ScalarType::F32, Access::Read)
        ]
    );
    let mut k = KernelBuilder::new("abi");
    for p in &expected {
        k.param(p.clone());
    }
    let mut k = k.finish();
    pin(&mut k, &source, parameter).unwrap();
    let t = Target::metal();
    let mut b = ProgramBuilder::new("abi", &t, KernelTier::Default);
    b.stage(k, Launch::linear(Size::lit(64), Size::lit(1)));
    let mut p = b.build();
    validate(&p, &t).expect("binding order agrees");
    let Some(kernel) = p.stages[0].kernel_mut() else {
        unreachable!("kernel stage")
    };
    kernel.params.swap(0, 1);
    assert!(
        validate(&p, &t)
            .unwrap_err()
            .iter()
            .any(|e| matches!(e, ValidationError::ParameterOrder { index: 0, .. }))
    );
}
#[test]
fn ambiguous_or_unmapped_mir_resources_are_refused_by_name() {
    let mut source = signature();
    source.output.binding = source.input.binding;
    assert!(matches!(
        project(&source, parameter),
        Err(LowerError::Signature { .. })
    ));
    source = signature();
    source.output.group = 1;
    assert!(matches!(
        project(&source, parameter),
        Err(LowerError::Signature { .. })
    ));
    source = signature();
    source.output.kind = MirKernelResourceKind::RuntimeExtent;
    let mut k = KernelBuilder::new("unchanged").finish();
    let old = k.signature.clone();
    assert!(pin(&mut k, &source, parameter).is_err());
    assert_eq!(k.signature, old);
}
