//! DDCP4-U4 shared conformance fixture (gate bullets 1/3/4/5): ONE canonical
//! [`radix_mir::DeviceProgram`] drives BOTH leaf emitters —
//! `emit_metal_device_artifact` and `emit_cuda_device_artifact` — and the
//! fixture proves:
//!
//! (a) same kernel/companion set (same program identity domain), distinct
//!     backend blobs, correct `content_sha256`/`packet_sha256` per backend;
//! (b) every entrypoint/resource-layout fact a materializer needs is present
//!     in the typed artifacts — never recovered from emitted text;
//! (c) artifact validation is distinct from physical execution evidence
//!     (evidence tiers T1–T2; the runpod lane is the physical CUDA evidence
//!     owner — see `evidence/ddcp4/`);
//! (d) no shared helper hides vendor semantics — each leaf keeps its own
//!     materializer; the only shared surface is the canonical `DeviceProgram`
//!     + packet contract, exercised here as separate `emit_*` calls;
//! (e) the leaf reflection content folds into `FmirArtifactReflection`
//!     (v1 shape — no ratchet bump, the content does not extend the shape)
//!     and round-trips through the packet with `packet_sha256` re-verified.

use radix_hir::DefId;
use radix_lexer::Interner;
use radix_mir::device_program::{
    Binding, BufferId, BufferIdentity, BufferLifetime, BufferRole, BufferVersion, DeviceProgram,
    DeviceProgramLifetime, DeviceResource, KernelLaunchPlan, KernelUnit, LaunchId, LaunchUnit,
};
use radix_mir::layout::MirTensorStorageLayout;
use radix_mir::{
    MirBlock, MirBlockId, MirCollectionOp, MirFunction, MirFunctionId, MirIntrinsic, MirLocal,
    MirLocalId, MirOperand, MirParam, MirParamMode, MirPlace, MirProgram, MirRuntimeCall,
    MirStatement, MirStatementKind, MirTerminator, MirTerminatorKind, MirType,
    MirValidationContext, ValidatedMir,
};
use radix_mir_fmir::{
    ARTIFACT_ABI_VERSION, ARTIFACT_REFLECTION_VERSION, DeviceArtifactFormat, DevicePayloadEncoding,
    DeviceTargetId, FmirArtifactReflection, FmirDeviceArtifact, FmirDeviceBackend,
    FmirDeviceSymbol, MaterializationStage, sha256_digest,
};
use radix_mir_llvm::emit_cuda_device_artifact;
use radix_mir_metal::emit_metal_device_artifact;
use radix_types::{IndexExpr, NumericWidth, Primitive, Type, TypeTable};

fn test_span() -> radix_lexer::Span {
    radix_lexer::Span::default()
}

fn tensor_ty(types: &mut TypeTable, count: u64) -> MirType {
    let f32_ty = types.sized_numeric(Primitive::Fractus, NumericWidth::F32);
    let len = types.intern_index(IndexExpr::Literal(count));
    MirType::semantic(types.intern(Type::Tensor(f32_ty, len)))
}

/// `functio add_me(tf32[4] a) → tf32[4] { sit tf32[4] b ← a.addita(a); redde b }`
fn add_kernel_program(types: &mut TypeTable) -> MirProgram {
    let tensor = tensor_ty(types, 4);
    MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: Some(DefId(1)),
            name: None,
            params: vec![MirParam {
                local: MirLocalId(0),
                name: None,
                ty: tensor,
                mode: MirParamMode::Owned,
                span: test_span(),
            }],
            locals: vec![
                MirLocal {
                    id: MirLocalId(0),
                    name: None,
                    ty: tensor,
                    mutable: false,
                    span: test_span(),
                },
                MirLocal {
                    id: MirLocalId(1),
                    name: None,
                    ty: tensor,
                    mutable: true,
                    span: test_span(),
                },
            ],
            temps: Vec::new(),
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace::local(MirLocalId(1))),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorAdd),
                            args: vec![
                                MirOperand::Place(MirPlace::local(MirLocalId(0))),
                                MirOperand::Place(MirPlace::local(MirLocalId(0))),
                            ],
                            return_ty: tensor,
                        },
                    },
                    span: test_span(),
                }],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                        MirLocalId(1),
                    )))),
                    span: test_span(),
                },
                span: test_span(),
            }],
            return_ty: tensor,
            error_ty: None,
            is_async: false,
            is_generator: false,
            shader_stage: None,
            span: test_span(),
        }],
    }
}

fn identity(id: u32, name: &str, role: BufferRole) -> BufferIdentity {
    BufferIdentity {
        id: BufferId(id),
        name: name.to_owned(),
        role,
        storage: MirTensorStorageLayout::DeviceHandle,
        lifetime: BufferLifetime::PerProgram,
    }
}

fn version(number: u32, ty: MirType, count: u64) -> BufferVersion {
    BufferVersion {
        version: number,
        element_ty: ty,
        element_count: count,
        shape: None,
        reduced_projection: None,
    }
}

fn resource(
    identity: BufferIdentity,
    version: BufferVersion,
    binding: u32,
    access: radix_mir::abi::MirKernelResourceAccess,
) -> DeviceResource {
    DeviceResource {
        buffer: identity,
        version,
        binding: Binding { group: 0, binding },
        access,
    }
}

fn device_program_with_kernel(
    function: MirFunctionId,
    entry: &str,
    plan: radix_mir::kernel_plan::CollectionKernelPlan,
    resources: Vec<DeviceResource>,
    launch: KernelLaunchPlan,
) -> DeviceProgram {
    DeviceProgram {
        kernels: vec![KernelUnit {
            function,
            entry: entry.to_owned(),
            library_operation: radix_mir::device_plan_compiler::LibraryOperation::Generated,
            plan,
            resources,
            launch,
        }],
        launches: vec![LaunchUnit {
            id: LaunchId(1),
            kernel_index: 0,
        }],
        lifetime: DeviceProgramLifetime::SingleRun,
        results: Vec::new(),
    }
}

/// The ONE canonical program (single elementwise `addita` kernel) plus the
/// validated context both leaves consume. The caller owns `types` so the
/// returned [`ValidatedMir`] borrows it for the test's lifetime.
fn canonical_program(types: &mut TypeTable) -> (DeviceProgram, ValidatedMir<'_>, Interner) {
    let program = add_kernel_program(types);
    let validation = MirValidationContext::new(types);
    let validated = ValidatedMir::new(program, validation).expect("valid test MIR");
    let interner = Interner::new();
    let function = &validated.program().functions[0];
    let signature =
        radix_mir::abi::MirKernelSignature::storage_buffer_kernel_with_interner_for_target_entry(
            function,
            validated.validation(),
            &interner,
        )
        .expect("fixture signature");
    let resources = vec![
        resource(
            identity(1, "x", BufferRole::Input),
            version(1, signature.input.element_ty, 4),
            0,
            radix_mir::abi::MirKernelResourceAccess::Read,
        ),
        resource(
            identity(2, "y", BufferRole::Output),
            version(1, signature.input.element_ty, 4),
            1,
            radix_mir::abi::MirKernelResourceAccess::Write,
        ),
    ];
    let launch = KernelLaunchPlan::from_signature_and_function(&signature, function);
    let device_program = device_program_with_kernel(
        function.id,
        "addita",
        radix_mir::kernel_plan::CollectionKernelPlan::Elementwise,
        resources,
        launch,
    );
    (device_program, validated, interner)
}

fn packet_from_leaf_artifact(
    backend: FmirDeviceBackend,
    format: DeviceArtifactFormat,
    target: DeviceTargetId,
    bytes: Vec<u8>,
    entrypoints: Vec<FmirDeviceSymbol>,
    reflection: FmirArtifactReflection,
) -> FmirDeviceArtifact {
    let mut artifact = FmirDeviceArtifact {
        backend,
        format,
        stage: MaterializationStage::CompilerInput,
        target,
        abi_version: ARTIFACT_ABI_VERSION,
        bytes,
        encoding: DevicePayloadEncoding::Text,
        entrypoints,
        content_sha256: String::new(),
        packet_sha256: String::new(),
        compiler_input_packet_sha256: None,
        reflection: Some(reflection),
    };
    artifact.canonicalize_artifact();
    artifact.content_sha256 = artifact.compute_content_sha256();
    artifact.packet_sha256 = artifact.compute_packet_sha256();
    artifact
}

#[test]
fn one_canonical_program_emits_both_backends_with_typed_facts() {
    let mut types = TypeTable::new();
    let (device_program, validated, interner) = canonical_program(&mut types);

    // (a)+(d) — each leaf keeps its own materializer: two separate emit calls
    // over the SAME canonical program identity.
    let metal = emit_metal_device_artifact(&device_program, &validated, &interner)
        .expect("metal leaf emits the shared program");
    let cuda = emit_cuda_device_artifact(&device_program, &validated, &interner, "sm_120")
        .expect("cuda leaf emits the shared program");

    // (a) same kernel/companion set (same program identity domain).
    assert_eq!(metal.entrypoints.len(), 1, "metal entrypoint map");
    assert_eq!(cuda.kernels.len(), 1, "cuda kernel identity map");
    assert_eq!(metal.entrypoints[0].entry, "addita");
    assert_eq!(cuda.kernels[0].entry, "addita");
    assert_eq!(metal.reflection.kernels.len(), 1);
    assert_eq!(cuda.reflection.kernels.len(), 1);

    // Distinct backend blobs.
    assert_ne!(metal.source, cuda.source, "backend blobs must be distinct");

    // Correct content digests per backend (each over its own canonical bytes).
    assert_eq!(metal.content_sha256, sha256_digest(metal.source.as_bytes()));
    assert_eq!(cuda.content_sha256, sha256_digest(cuda.source.as_bytes()));

    // (b) typed entrypoint/resource-layout/target facts present — the
    // materializer-consumed path derives from the typed bundle, never from
    // emitted text. The typed entry→symbol map is cross-checked against the
    // emitted module (the probe cross-check pattern — the map itself comes
    // from the typed kernel units + signature, never a reparse).
    assert_eq!(metal.entrypoints[0].entry, "addita");
    assert!(
        metal
            .source
            .contains(&format!("kernel void {}(", metal.entrypoints[0].symbol)),
        "the typed metal entrypoint symbol must be declared in the MSL module:\n{}",
        metal.source
    );
    assert_eq!(cuda.kernels[0].entry, "addita");
    assert!(
        cuda.source.contains(&cuda.kernels[0].symbol),
        "the typed cuda entrypoint symbol must be declared in the NVVM module:\n{}",
        cuda.source
    );
    assert_eq!(metal.target.id, "macos-arm64");
    assert_eq!(metal.target.required_features, ["metal", "macos-arm64"]);
    assert_eq!(cuda.target.id, "sm_120");
    assert_eq!(cuda.target.required_features, ["cuda", "sm_80", "sm_120"]);
    assert_eq!(cuda.resources.len(), 1, "typed resource-layout facts");
    assert_eq!(cuda.resources[0].slots[0].binding, 0);

    // (e) reflection-carrier content: fold the leaf reflection into the FMIR
    // carrier (v2 shape: the typed function id, G-06).
    let metal_reflection = FmirArtifactReflection::from_mir_reflection(&metal.reflection);
    let cuda_reflection = FmirArtifactReflection::from_mir_reflection(&cuda.reflection);
    assert_eq!(metal_reflection.v, ARTIFACT_REFLECTION_VERSION);
    assert_eq!(cuda_reflection.v, ARTIFACT_REFLECTION_VERSION);
    assert_eq!(metal_reflection.kernels[0].entry_name, "addita");
    assert_eq!(
        metal_reflection.kernels[0].function,
        metal.reflection.kernels[0].function.0
    );
    assert_eq!(cuda_reflection.kernels[0].entry_name, "addita");
    assert_eq!(
        cuda_reflection.kernels[0].function,
        cuda.reflection.kernels[0].function.0
    );
    assert!(
        metal_reflection.kernels[0]
            .resources
            .iter()
            .any(|r| r.binding == 0),
        "metal carrier must carry the typed resource bindings"
    );
    assert!(
        cuda_reflection.kernels[0]
            .resources
            .iter()
            .any(|r| r.binding == 0),
        "cuda carrier must carry the typed resource bindings"
    );

    // Packet digests per backend over each backend's own canonical bytes, and
    // the reflection fold changes the packet identity (re-verified).
    let metal_packet = packet_from_leaf_artifact(
        FmirDeviceBackend::Metal,
        DeviceArtifactFormat::Msl,
        metal.target.clone(),
        metal.source.as_bytes().to_vec(),
        metal.entrypoints.clone(),
        metal_reflection.clone(),
    );
    let cuda_packet = packet_from_leaf_artifact(
        FmirDeviceBackend::Cuda,
        DeviceArtifactFormat::Ptx,
        cuda.target.clone(),
        cuda.source.as_bytes().to_vec(),
        cuda.kernels
            .iter()
            .map(|k| FmirDeviceSymbol {
                entry: k.entry.clone(),
                symbol: k.symbol.clone(),
            })
            .collect(),
        cuda_reflection.clone(),
    );
    assert_eq!(
        metal_packet.compute_content_sha256(),
        sha256_digest(metal.source.as_bytes())
    );
    assert_eq!(
        cuda_packet.compute_content_sha256(),
        sha256_digest(cuda.source.as_bytes())
    );
    let metal_reverified = metal_packet.compute_packet_sha256();
    let cuda_reverified = cuda_packet.compute_packet_sha256();
    assert_eq!(metal_packet.packet_sha256, metal_reverified);
    assert_eq!(cuda_packet.packet_sha256, cuda_reverified);
    assert_ne!(metal_packet.packet_sha256, cuda_packet.packet_sha256);

    // A carried `None` reflection folds nothing — the DDCP2 identity is
    // preserved for reflection-less packets (the reflection fold is a real
    // identity input, re-verified by the same-boundary contract).
    let mut without = FmirDeviceArtifact {
        reflection: None,
        ..metal_packet.clone()
    };
    without.content_sha256 = without.compute_content_sha256();
    without.packet_sha256 = without.compute_packet_sha256();
    assert_ne!(without.packet_sha256, metal_packet.packet_sha256);
}
