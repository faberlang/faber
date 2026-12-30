use super::*;
use radix_kir::ir::{ArithOp, Constant};

fn integer(expr: &Expr) -> i128 {
    match expr {
        Expr::Const(Constant::Int { value, .. }) => *value,
        Expr::Arith(ArithOp::Mul | ArithOp::WrapMul, left, right) => integer(left) * integer(right),
        Expr::Arith(ArithOp::Add | ArithOp::WrapAdd, left, right) => integer(left) + integer(right),
        other => panic!("unexpected cell-index expression: {other:?}"),
    }
}

#[test]
fn vec3_tensor_lane_l_reads_scalar_cell_three_k_plus_l() {
    for (row_index, lane) in [(0_i64, 0_i64), (1, 2), (7, 1)] {
        let row = super::super::Val {
            expr: int_const(row_index),
            carrier: Carrier::Int,
        };
        let index = Body::cell_index(&row, 3, int_const(lane), false);
        assert_eq!(
            integer(&index),
            3 * i128::from(row_index) + i128::from(lane)
        );
        // A row inside the buffer's cell count scales by wrapping: the value
        // is the same, and no target needs a carrier wider than the index.
        let inside = Body::cell_index(&row, 3, int_const(lane), true);
        assert_eq!(integer(&inside), integer(&index));
        assert!(
            matches!(inside, Expr::Arith(ArithOp::WrapAdd, _, _)),
            "an in-domain cell index wraps: {inside:?}"
        );
    }
}

fn eval_index(expr: &Expr, lets: &std::collections::HashMap<VarId, Expr>, off_val: i128) -> i128 {
    match expr {
        Expr::Const(Constant::Int { value, .. }) => *value,
        Expr::Var(var) => lets
            .get(var)
            .map_or(off_val, |value| eval_index(value, lets, off_val)),
        Expr::ScalarOf(_) => off_val,
        Expr::Convert { value, .. } => eval_index(value, lets, off_val),
        Expr::Arith(ArithOp::Add | ArithOp::WrapAdd, a, b) => {
            eval_index(a, lets, off_val) + eval_index(b, lets, off_val)
        }
        Expr::Arith(ArithOp::Sub | ArithOp::WrapSub, a, b) => {
            eval_index(a, lets, off_val) - eval_index(b, lets, off_val)
        }
        Expr::Arith(ArithOp::Mul | ArithOp::WrapMul, a, b) => {
            eval_index(a, lets, off_val) * eval_index(b, lets, off_val)
        }
        other => panic!("unexpected index expr in slice vector access: {other:?}"),
    }
}

fn collect_slice_accesses(
    stmts: &[Stmt],
    lets: &mut std::collections::HashMap<VarId, Expr>,
    loads: &mut Vec<(String, i128, AccessWidth, AlignFact)>,
    stores: &mut Vec<(String, i128, AccessWidth, AlignFact)>,
    off_val: i128,
) {
    for stmt in stmts {
        match stmt {
            Stmt::Let { var, value } => {
                if let Expr::Load {
                    from: Place::Buffer { param, index },
                    width,
                    align,
                } = value
                {
                    loads.push((
                        param.clone(),
                        eval_index(index, lets, off_val),
                        *width,
                        *align,
                    ));
                }
                lets.insert(*var, value.clone());
            }
            Stmt::Assign { value, .. } => {
                if let Expr::Load {
                    from: Place::Buffer { param, index },
                    width,
                    align,
                } = value
                {
                    loads.push((
                        param.clone(),
                        eval_index(index, lets, off_val),
                        *width,
                        *align,
                    ));
                }
            }
            Stmt::Store {
                target: Place::Buffer { param, index },
                width,
                align,
                ..
            } => {
                stores.push((
                    param.clone(),
                    eval_index(index, lets, off_val),
                    *width,
                    *align,
                ));
            }
            _ => {}
        }
    }
}

#[derive(Clone, Copy)]
enum OffsetKind {
    Const(i64),
    DynamicParam,
}

fn lower_slice_vector_roundtrip(
    width: u8,
    offset: OffsetKind,
    aligned_base: bool,
) -> (
    Vec<(String, i128, AccessWidth, AlignFact)>,
    Vec<(String, i128, AccessWidth, AlignFact)>,
) {
    use crate::lane::types::Cell;
    use radix_kir::param::{Access, Param};
    use radix_kir::types::{ElemType, Type as KirType};
    use radix_mir::{
        MirBlock, MirBlockId, MirCollectionOp, MirConstant, MirFunction, MirFunctionId,
        MirIntrinsic, MirKernelDispatchSize, MirKernelResource, MirKernelResourceAccess,
        MirKernelResourceKind, MirKernelResourceRole, MirKernelSignature, MirLocal, MirLocalId,
        MirParam, MirParamMode, MirRuntimeCall, MirStatement, MirStatementKind, MirTemp, MirTempId,
        MirTerminator, MirTerminatorKind, MirType, MirValidationContext, MirWorkgroupSize,
    };
    use radix_types::{IndexExpr, NumericWidth, Primitive, TypeTable};

    let mut types = TypeTable::new();
    let f32_id = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let i32_id = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let void_id = types.primitive(Primitive::Void);
    let row_shape = types.intern_index(IndexExpr::Literal(16));
    let vec_width = types.intern_index(IndexExpr::Literal(u64::from(width)));
    let tensor_ty = MirType::semantic(types.tensor_with_shape(f32_id, row_shape));
    let vec_ty = MirType::semantic(types.vector_with_width(f32_id, vec_width));
    let i32_ty = MirType::semantic(i32_id);
    let void_ty = MirType::semantic(void_id);
    let span = radix_lexer::Span::default();

    let offset_arg = match offset {
        OffsetKind::Const(v) => MirOperand::Constant(MirConstant::Int(v)),
        OffsetKind::DynamicParam => MirOperand::Place(MirPlace::local(MirLocalId(2))),
    };
    let function = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![
            MirParam {
                local: MirLocalId(0),
                name: None,
                ty: tensor_ty,
                mode: MirParamMode::Owned,
                span,
            },
            MirParam {
                local: MirLocalId(1),
                name: None,
                ty: tensor_ty,
                mode: MirParamMode::MutRef,
                span,
            },
            MirParam {
                local: MirLocalId(2),
                name: None,
                ty: i32_ty,
                mode: MirParamMode::Owned,
                span,
            },
        ],
        locals: vec![
            MirLocal {
                id: MirLocalId(0),
                name: None,
                ty: tensor_ty,
                mutable: false,
                span,
            },
            MirLocal {
                id: MirLocalId(1),
                name: None,
                ty: tensor_ty,
                mutable: true,
                span,
            },
            MirLocal {
                id: MirLocalId(2),
                name: None,
                ty: i32_ty,
                mutable: false,
                span,
            },
        ],
        temps: vec![MirTemp {
            id: MirTempId(0),
            ty: vec_ty,
            span,
        }],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace::temp(MirTempId(0))),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Collection(
                                MirCollectionOp::TensorSliceVectorLoad,
                            ),
                            args: vec![
                                MirOperand::Place(MirPlace::local(MirLocalId(0))),
                                offset_arg.clone(),
                                MirOperand::Constant(MirConstant::Int(i64::from(width))),
                            ],
                            return_ty: vec_ty,
                        },
                    },
                    span,
                },
                MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: None,
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Collection(
                                MirCollectionOp::TensorSliceVectorStore,
                            ),
                            args: vec![
                                MirOperand::Place(MirPlace::local(MirLocalId(1))),
                                offset_arg,
                                MirOperand::Constant(MirConstant::Int(i64::from(width))),
                                MirOperand::Temp(MirTempId(0)),
                            ],
                            return_ty: void_ty,
                        },
                    },
                    span,
                },
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span,
            },
            span,
        }],
        return_ty: void_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };

    let resource = |binding, role, access, local| MirKernelResource {
        group: 0,
        binding,
        kind: MirKernelResourceKind::StorageBuffer,
        role,
        access,
        element_ty: MirType::semantic(f32_id),
        element_count: 16,
        source_local: Some(MirLocalId(local)),
        source_name: Some(format!("b{binding}")),
        reduced_projection: None,
        class_origin: None,
    };
    let signature = MirKernelSignature {
        function: MirFunctionId(0),
        input: resource(
            0,
            MirKernelResourceRole::Input,
            MirKernelResourceAccess::Read,
            0,
        ),
        extra_inputs: Vec::new(),
        output: resource(
            1,
            MirKernelResourceRole::Output,
            MirKernelResourceAccess::Write,
            1,
        ),
        extra_outputs: Vec::new(),
        accumulation_buffers: Vec::new(),
        builtin_inputs: Vec::new(),
        called_builtins: Vec::new(),
        workgroup: MirWorkgroupSize { x: 1, y: 1, z: 1 },
        dispatch_size: MirKernelDispatchSize { x: 1, y: 1, z: 1 },
    };
    let context = MirValidationContext::new(&types);
    let kernel = crate::lane::LaneKernel {
        name: "slice_vec_roundtrip",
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

    let mut bindings = super::super::Bindings::for_lane();
    let f32_cell = Cell {
        scalar: ScalarType::F32,
        policy: StorePolicy::Plain,
        carrier: Carrier::F32,
        range: None,
    };
    bindings.buffers.map.insert(
        (MirLocalId(0), None),
        Buffer {
            name: "row".to_owned(),
            cell: f32_cell,
            lanes: None,
            packed: None,
            record: None,
        },
    );
    bindings.buffers.map.insert(
        (MirLocalId(1), None),
        Buffer {
            name: "out".to_owned(),
            cell: f32_cell,
            lanes: None,
            packed: None,
            record: None,
        },
    );
    let align_fact = if aligned_base {
        AlignFact::Bytes(16)
    } else {
        AlignFact::Element
    };
    if aligned_base {
        bindings
            .buffers
            .aligns
            .insert("row".to_owned(), AlignFact::Bytes(16));
        bindings
            .buffers
            .aligns
            .insert("out".to_owned(), AlignFact::Bytes(16));
    }
    bindings.params.scalars.insert(
        MirLocalId(2),
        super::super::ScalarParam {
            name: "off".to_owned(),
            carrier: Carrier::Int,
            scalar: ScalarType::I32,
        },
    );
    let lowered = super::super::lower_body(&kernel, &types, None, &bindings, true, false, None)
        .unwrap_or_else(|error| panic!("width {width} failed to lower: {error}"));

    let mut kb = radix_kir::build::KernelBuilder::new("slice_vec_roundtrip");
    kb.param(Param::Buffer {
        name: "row".to_owned(),
        elem: ElemType::Value(KirType::Scalar(ScalarType::F32)),
        access: Access::Read,
        align: align_fact,
    });
    kb.param(Param::Buffer {
        name: "out".to_owned(),
        elem: ElemType::Value(KirType::Scalar(ScalarType::F32)),
        access: Access::Write,
        align: align_fact,
    });
    kb.param(Param::Scalar {
        name: "off".to_owned(),
        ty: KirType::Scalar(ScalarType::I32),
    });
    for stmt in lowered.block {
        kb.push(stmt);
    }
    let target = radix_kir::Target::cranelift();
    let mut pb = radix_kir::build::ProgramBuilder::new(
        "slice_vec_roundtrip",
        &target,
        radix_kir::KernelTier::Default,
    );
    pb.stage(
        kb.finish(),
        radix_kir::Launch::linear(radix_kir::Size::lit(1), radix_kir::Size::lit(1)),
    );
    let program = pb.build();
    radix_kir::validate::validate(&program, &target)
        .unwrap_or_else(|errors| panic!("width {width} KIR invalid: {errors:#?}"));

    let off_val = match offset {
        OffsetKind::Const(v) => i128::from(v),
        OffsetKind::DynamicParam => 1000,
    };
    let mut lets = std::collections::HashMap::new();
    let mut loads = Vec::new();
    let mut stores = Vec::new();
    collect_slice_accesses(
        &program.stages[0].kernel().expect("stage kernel").body,
        &mut lets,
        &mut loads,
        &mut stores,
        off_val,
    );
    (loads, stores)
}

#[test]
fn kernel_vector_slice_emits_widths_and_alignments() {
    // N = 4: single W4; Bytes(16) iff base aligned and offset % 4 == 0.
    for (offset, aligned_base, expected_off, expected_align) in [
        (OffsetKind::Const(0), true, 0, AlignFact::Bytes(16)),
        (OffsetKind::Const(4), true, 4, AlignFact::Bytes(16)),
        (OffsetKind::Const(1), true, 1, AlignFact::Element),
        (OffsetKind::Const(2), true, 2, AlignFact::Element),
        (OffsetKind::Const(0), false, 0, AlignFact::Element),
        (OffsetKind::DynamicParam, true, 1000, AlignFact::Element),
    ] {
        let (loads, stores) = lower_slice_vector_roundtrip(4, offset, aligned_base);
        assert_eq!(
            loads,
            vec![(
                "row".to_owned(),
                expected_off,
                AccessWidth::W4,
                expected_align
            )]
        );
        assert_eq!(
            stores,
            vec![(
                "out".to_owned(),
                expected_off,
                AccessWidth::W4,
                expected_align
            )]
        );
    }

    // N = 2: single W2; Bytes(16) iff base aligned and offset % 4 == 0.
    for (offset, aligned_base, expected_off, expected_align) in [
        (OffsetKind::Const(0), true, 0, AlignFact::Bytes(16)),
        (OffsetKind::Const(2), true, 2, AlignFact::Element),
        (OffsetKind::Const(1), true, 1, AlignFact::Element),
        (OffsetKind::Const(0), false, 0, AlignFact::Element),
        (OffsetKind::DynamicParam, true, 1000, AlignFact::Element),
    ] {
        let (loads, stores) = lower_slice_vector_roundtrip(2, offset, aligned_base);
        assert_eq!(
            loads,
            vec![(
                "row".to_owned(),
                expected_off,
                AccessWidth::W2,
                expected_align
            )]
        );
        assert_eq!(
            stores,
            vec![(
                "out".to_owned(),
                expected_off,
                AccessWidth::W2,
                expected_align
            )]
        );
    }

    // N = 3: W2 at off + W1 at off+2; never W4; never touches off+3.
    for (offset, aligned_base, expected_off, head_align, tail_align) in [
        (
            OffsetKind::Const(0),
            true,
            0,
            AlignFact::Bytes(16),
            AlignFact::Element,
        ),
        (
            OffsetKind::Const(2),
            true,
            2,
            AlignFact::Element,
            AlignFact::Bytes(16),
        ),
        (
            OffsetKind::Const(1),
            true,
            1,
            AlignFact::Element,
            AlignFact::Element,
        ),
        (
            OffsetKind::Const(0),
            false,
            0,
            AlignFact::Element,
            AlignFact::Element,
        ),
        (
            OffsetKind::DynamicParam,
            true,
            1000,
            AlignFact::Element,
            AlignFact::Element,
        ),
    ] {
        let (loads, stores) = lower_slice_vector_roundtrip(3, offset, aligned_base);
        assert_eq!(
            loads,
            vec![
                ("row".to_owned(), expected_off, AccessWidth::W2, head_align),
                (
                    "row".to_owned(),
                    expected_off + 2,
                    AccessWidth::W1,
                    tail_align
                ),
            ]
        );
        assert_eq!(
            stores,
            vec![
                ("out".to_owned(), expected_off, AccessWidth::W2, head_align),
                (
                    "out".to_owned(),
                    expected_off + 2,
                    AccessWidth::W1,
                    tail_align
                ),
            ]
        );
        assert!(
            loads
                .iter()
                .chain(&stores)
                .all(|(_, _, w, _)| *w != AccessWidth::W4)
        );
        assert!(
            loads
                .iter()
                .chain(&stores)
                .all(|(_, idx, _, _)| *idx != expected_off + 3)
        );
    }
}
