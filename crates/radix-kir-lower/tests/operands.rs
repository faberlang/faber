//! The operand readers of the quantized-product and scan recipes over
//! hand-built kernel emissions: what they take, and what they refuse by name.
#[allow(dead_code, reason = "the shared harness serves several test binaries")]
mod common;

use common::mir_kernel::{CELLS, Types, mir};
use radix_kir_lower::quantized::quantized_operands;
use radix_kir_lower::{CollectionKernelPlan, KernelEmission, LowerError, QuantizedMatMulPlan};
use radix_lexer::Span;
use radix_mir::abi::{PackedStorageLayout, RUNTIME_SHAPED_ELEMENT_COUNT};
use radix_mir::{
    MirBlock, MirBlockId, MirCollectionOp, MirConstant, MirFunction, MirFunctionId, MirIntrinsic,
    MirKernelDispatchSize, MirKernelResource, MirKernelResourceAccess, MirKernelResourceKind,
    MirKernelResourceRole, MirKernelSignature, MirLocalId, MirOperand, MirParam, MirParamMode,
    MirPlace, MirRuntimeCall, MirStatement, MirStatementKind, MirTerminator, MirTerminatorKind,
    MirWorkgroupSize,
};
use radix_types::Primitive;

const M: u64 = 4;
const K: u64 = 64;
const N: u64 = 8;

fn plan() -> CollectionKernelPlan {
    CollectionKernelPlan::QuantizedMatMul(QuantizedMatMulPlan {
        m: M,
        k: K,
        n: N,
        layout: PackedStorageLayout::Q8_0,
        tile: 16,
        workgroup_x: 16,
        workgroup_y: 16,
    })
}

fn resource(
    binding: u32,
    role: MirKernelResourceRole,
    access: MirKernelResourceAccess,
    local: u32,
    count: u64,
) -> MirKernelResource {
    let types = Types::new();
    MirKernelResource {
        group: 0,
        binding,
        kind: MirKernelResourceKind::StorageBuffer,
        role,
        access,
        element_ty: mir(types.int()),
        element_count: count,
        source_local: Some(MirLocalId(local)),
        source_name: None,
        reduced_projection: None,
        class_origin: None,
    }
}

/// What a quantized-product emission varies: the layout constant, the counts
/// of the left and output buffers, a windowed extra output, and whether the
/// right operand is the left one again.
struct Quantized {
    layout: MirConstant,
    left_count: u64,
    output_count: u64,
    extra_output: bool,
    right_is_left: bool,
}

impl Quantized {
    fn whole() -> Self {
        Self {
            layout: MirConstant::Int(i64::from(PackedStorageLayout::Q8_0.ggml_type_id())),
            left_count: M * K,
            output_count: M * N,
            extra_output: false,
            right_is_left: false,
        }
    }

    fn emission(&self) -> KernelEmission {
        let types = Types::new();
        let ty = mir(types.int());
        let param = |local| MirParam {
            local: MirLocalId(local),
            name: None,
            ty,
            mode: MirParamMode::Owned,
            span: Span::default(),
        };
        let (left, right, output) = (
            MirOperand::Place(MirPlace::local(MirLocalId(0))),
            MirOperand::Place(MirPlace::local(MirLocalId(if self.right_is_left {
                0
            } else {
                1
            }))),
            MirPlace::local(MirLocalId(2)),
        );
        let call = MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: Some(output),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorQuantizedMatMul),
                    args: vec![left, right, MirOperand::Constant(self.layout.clone())],
                    return_ty: ty,
                },
            },
            span: Span::default(),
        };
        let function = MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![param(0), param(1), param(2)],
            locals: Vec::new(),
            temps: Vec::new(),
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![call],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(None),
                    span: Span::default(),
                },
                span: Span::default(),
            }],
            return_ty: mir(Types::new().table.primitive(Primitive::Void)),
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: Span::default(),
        };
        let read = MirKernelResourceAccess::Read;
        let signature = MirKernelSignature {
            function: function.id,
            input: resource(0, MirKernelResourceRole::Input, read, 0, self.left_count),
            extra_inputs: vec![resource(1, MirKernelResourceRole::Input, read, 1, 1)],
            output: resource(
                2,
                MirKernelResourceRole::Output,
                MirKernelResourceAccess::Write,
                2,
                self.output_count,
            ),
            extra_outputs: if self.extra_output {
                vec![resource(
                    3,
                    MirKernelResourceRole::Output,
                    MirKernelResourceAccess::Write,
                    3,
                    CELLS,
                )]
            } else {
                Vec::new()
            },
            accumulation_buffers: Vec::new(),
            builtin_inputs: Vec::new(),
            called_builtins: Vec::new(),
            workgroup: MirWorkgroupSize { x: 1, y: 1, z: 1 },
            dispatch_size: MirKernelDispatchSize { x: 1, y: 1, z: 1 },
        };
        KernelEmission {
            function,
            signature,
            types: None,
        }
    }
}

fn refusal(case: &Quantized) -> LowerError {
    quantized_operands(&case.emission(), &plan()).expect_err("the emission is refused")
}

#[test]
fn a_whole_quantized_product_is_taken() {
    let operands = quantized_operands(&Quantized::whole().emission(), &plan()).unwrap();
    assert_eq!((operands.left, operands.right, operands.output), (0, 1, 2));
}

#[test]
fn an_unsigned_layout_constant_is_the_same_layout() {
    let case = Quantized {
        layout: MirConstant::UInt(u64::from(PackedStorageLayout::Q8_0.ggml_type_id())),
        ..Quantized::whole()
    };
    quantized_operands(&case.emission(), &plan()).unwrap();
}

#[test]
fn a_windowed_output_is_not_the_recipes() {
    let error = refusal(&Quantized {
        extra_output: true,
        ..Quantized::whole()
    });
    assert!(matches!(error, LowerError::NotYet { .. }), "{error:?}");
}

#[test]
fn operands_that_are_a_window_of_a_larger_buffer_are_not_the_recipes() {
    for case in [
        Quantized {
            left_count: M * K * 2,
            ..Quantized::whole()
        },
        Quantized {
            output_count: M * N + 1,
            ..Quantized::whole()
        },
    ] {
        let error = refusal(&case);
        assert!(matches!(error, LowerError::NotYet { .. }), "{error:?}");
    }
    // A run-time shaped operand has no count to compare.
    let case = Quantized {
        left_count: RUNTIME_SHAPED_ELEMENT_COUNT,
        output_count: RUNTIME_SHAPED_ELEMENT_COUNT,
        ..Quantized::whole()
    };
    quantized_operands(&case.emission(), &plan()).unwrap();
}

#[test]
fn operands_that_share_a_buffer_are_refused_by_name() {
    let error = refusal(&Quantized {
        right_is_left: true,
        ..Quantized::whole()
    });
    assert!(error.to_string().contains("share a buffer"), "{error}");
}
