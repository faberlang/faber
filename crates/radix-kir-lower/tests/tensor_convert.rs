//! A tensor-expression kernel that converts a `u64` cell to a `wrapping<u64>`,
//! multiplies it in the ring and reads it back as `u64`, lowered from
//! hand-built MIR and run on the oracle: the runtime `Convert` the CPU device
//! refused, the modular product that must reduce rather than fault, and the
//! element store the body makes itself.

use radix_kir::{Determinism, KernelTier, Target};
use radix_kir_lower::kernel_plan::CollectionKernelPlan;
use radix_kir_lower::lane::{LaneKernel, lower_tensor_kernel};
use radix_kir_oracle::{Buffer, Memory, run};
use radix_lexer::Span;
use radix_mir::{
    MirBinOp, MirBlock, MirBlockId, MirConstant, MirConversion, MirConversionFlavor, MirFunction,
    MirFunctionId, MirIntrinsic, MirKernelDispatchSize, MirKernelResource, MirKernelResourceAccess,
    MirKernelResourceKind, MirKernelResourceRole, MirKernelSignature, MirLocal, MirLocalId,
    MirOperand, MirParam, MirParamMode, MirPlace, MirPlaceBase, MirProjection, MirRuntimeCall,
    MirStatement, MirStatementKind, MirTerminator, MirTerminatorKind, MirType,
    MirValidationContext, MirValue, MirValueId, MirValueKind, MirWorkgroupSize,
};
use radix_types::{IndexExpr, NumericWidth, Primitive, Type, TypeId, TypeTable};

const INPUT: u32 = 0;
const OUTPUT: u32 = 1;
const SEED: u64 = 11_400_714_819_323_198_485;
const FACTOR: u64 = 0xbf58_476d_1ce4_e5b9;

fn mir(ty: TypeId) -> MirType {
    MirType::semantic(ty)
}

fn local(id: u32) -> MirPlace {
    MirPlace::local(MirLocalId(id))
}

fn read(id: u32) -> MirOperand {
    MirOperand::Place(local(id))
}

fn statement(kind: MirStatementKind) -> MirStatement {
    MirStatement {
        kind,
        span: Span::default(),
    }
}

/// Cell `index` of tensor parameter `param`.
fn cell(param: u32, index: i64) -> MirPlace {
    MirPlace {
        base: MirPlaceBase::Local(MirLocalId(param)),
        projections: vec![MirProjection::Index(MirOperand::Constant(
            MirConstant::Int(index),
        ))],
    }
}

fn convert(
    destination: MirPlace,
    operand: MirOperand,
    source: TypeId,
    target: TypeId,
) -> MirStatement {
    statement(MirStatementKind::RuntimeCall {
        destination: Some(destination),
        call: MirRuntimeCall {
            intrinsic: MirIntrinsic::Convert(MirConversion {
                store: None,
                flavor: MirConversionFlavor::Runtime,
                source_ty: mir(source),
                target_ty: mir(target),
                params: Vec::new(),
                recovery: None,
                recovery_block: None,
                struct_defaults: Vec::new(),
            }),
            args: vec![operand],
            return_ty: mir(target),
        },
    })
}

/// The kernel and its one-element input and output tensors, lowered and run.
#[test]
fn a_u64_cell_read_as_a_wrapping_word_is_multiplied_in_the_ring_and_stored_back() {
    let mut table = TypeTable::new();
    let u64_ty = table.sized_numeric(Primitive::Int, NumericWidth::U64);
    let wrapping = table.intern(Type::ModularWord(NumericWidth::U64));
    let shape = table.intern_index(IndexExpr::Literal(1));
    let tensor_u64 = mir(table.tensor_with_shape(u64_ty, shape));
    let tensor_wrapping = mir(table.tensor_with_shape(wrapping, shape));
    let unit = mir(table.primitive(Primitive::Void));

    let mut locals = vec![
        MirLocal {
            id: MirLocalId(INPUT),
            name: None,
            ty: tensor_u64,
            mutable: false,
            span: Span::default(),
        },
        MirLocal {
            id: MirLocalId(OUTPUT),
            name: None,
            ty: tensor_wrapping,
            mutable: true,
            span: Span::default(),
        },
    ];
    let mut slot = |ty| {
        let id = u32::try_from(locals.len()).unwrap();
        locals.push(MirLocal {
            id: MirLocalId(id),
            name: None,
            ty: mir(ty),
            mutable: true,
            span: Span::default(),
        });
        id
    };
    let word = slot(wrapping);
    let product = slot(wrapping);
    let back = slot(u64_ty);

    let statements = vec![
        // `word ← state[0] ↦ wrapping<u64>`.
        convert(
            local(word),
            MirOperand::Place(cell(INPUT, 0)),
            u64_ty,
            wrapping,
        ),
        // `product ← word * FACTOR`, a modular product.
        statement(MirStatementKind::Assign {
            place: local(product),
            value: MirValue {
                id: MirValueId(1),
                kind: MirValueKind::Binary {
                    op: MirBinOp::Mul,
                    lhs: read(word),
                    rhs: MirOperand::Constant(MirConstant::UInt(FACTOR)),
                },
                ty: mir(wrapping),
                span: Span::default(),
            },
        }),
        // `back ← product ↦ u64`.
        convert(local(back), read(product), wrapping, u64_ty),
        // `out[0] ← back`: the body stores the one element it holds. The cell is a
        // wrapping word, so the store reads the 64-bit product back as unsigned.
        statement(MirStatementKind::Assign {
            place: cell(OUTPUT, 0),
            value: MirValue {
                id: MirValueId(3),
                kind: MirValueKind::Operand(read(back)),
                ty: mir(u64_ty),
                span: Span::default(),
            },
        }),
    ];

    let function = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![
            MirParam {
                local: MirLocalId(INPUT),
                name: None,
                ty: tensor_u64,
                mode: MirParamMode::Owned,
                span: Span::default(),
            },
            MirParam {
                local: MirLocalId(OUTPUT),
                name: None,
                ty: tensor_wrapping,
                mode: MirParamMode::Owned,
                span: Span::default(),
            },
        ],
        locals,
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements,
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span: Span::default(),
            },
            span: Span::default(),
        }],
        return_ty: unit,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: Span::default(),
    };
    let resource = |binding, role, access, local, element: TypeId| MirKernelResource {
        group: 0,
        binding,
        kind: MirKernelResourceKind::StorageBuffer,
        role,
        access,
        element_ty: mir(element),
        element_count: 1,
        source_local: Some(MirLocalId(local)),
        source_name: None,
        reduced_projection: None,
        class_origin: None,
    };
    let signature = MirKernelSignature {
        function: function.id,
        input: resource(
            0,
            MirKernelResourceRole::Input,
            MirKernelResourceAccess::Read,
            INPUT,
            u64_ty,
        ),
        extra_inputs: Vec::new(),
        output: resource(
            1,
            MirKernelResourceRole::Output,
            MirKernelResourceAccess::Write,
            OUTPUT,
            wrapping,
        ),
        extra_outputs: Vec::new(),
        accumulation_buffers: Vec::new(),
        builtin_inputs: Vec::new(),
        called_builtins: Vec::new(),
        workgroup: MirWorkgroupSize { x: 1, y: 1, z: 1 },
        dispatch_size: MirKernelDispatchSize { x: 1, y: 1, z: 1 },
    };
    let context = MirValidationContext::new(&table);
    let kernel = LaneKernel {
        name: "advance",
        function: &function,
        signature: &signature,
        context: &context,
        domain: Some(0),
        rank: 1,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    let program = lower_tensor_kernel(
        &kernel,
        &CollectionKernelPlan::Elementwise,
        &Target::cranelift(),
        KernelTier::Default,
        Determinism::default(),
    )
    .unwrap_or_else(|error| panic!("the kernel does not lower: {error:?}"));

    let mut memory = Memory::new()
        .with_buffer(
            "b0",
            Buffer::from_bytes(radix_kir::ScalarType::U64, SEED.to_le_bytes().to_vec()),
        )
        .with_buffer("b1", Buffer::zeroed(radix_kir::ScalarType::U64, 1));
    let execution = run(&program, &mut memory).unwrap_or_else(|error| panic!("oracle: {error}"));
    assert!(execution.fault.is_none(), "fault: {:?}", execution.fault);
    let bytes = memory
        .buffer("b1")
        .expect("the output buffer")
        .bytes()
        .to_vec();
    let mut word = [0u8; 8];
    word.copy_from_slice(&bytes[..8]);
    assert_eq!(u64::from_le_bytes(word), SEED.wrapping_mul(FACTOR));
}
