use crate::CollectionKernelPlan;
use crate::KernelEmission;
use crate::LowerError;
use crate::kernel_plan::{
    MatMulClass, MatMulDims, MatMulPlan, MatMulSharedMemory, OobPaddingPolicy, SharedMemoryLayout,
};
use crate::product::{BiasKind, BiasOrder, RightLayout};
use crate::product_recipe::{NON_SAME_SHAPE_BIAS_REFUSAL, product_operands, product_spec};
use radix_kir::{Determinism, ScalarType};
use radix_mir::{
    MirBlock, MirBlockId, MirCollectionOp, MirFunction, MirFunctionId, MirIntrinsic,
    MirKernelDispatchSize, MirKernelResource, MirKernelResourceAccess, MirKernelResourceKind,
    MirKernelResourceRole, MirKernelSignature, MirLocalId, MirOperand, MirPlace, MirRuntimeCall,
    MirScalarLayout, MirStatement, MirStatementKind, MirTempId, MirTerminator, MirTerminatorKind,
    MirType, MirValue, MirValueId, MirValueKind, MirWorkgroupSize,
};
use radix_types::{IndexExpr, NumericWidth, Primitive, Type, TypeTable};
use std::collections::BTreeMap;

fn shared(name: &str) -> SharedMemoryLayout {
    SharedMemoryLayout {
        element_byte_width: 4,
        slot_count: 16,
        buffer_name: name.to_owned(),
    }
}

fn literal_plan(m: u64, k: u64, n: u64, right_transposed: bool) -> CollectionKernelPlan {
    CollectionKernelPlan::TiledMatMul(MatMulPlan {
        dims: MatMulDims::Literal { m, k, n },
        m,
        k,
        n,
        left_layout: MirScalarLayout::F32,
        right_layout: MirScalarLayout::F32,
        tile: 16,
        workgroup_x: 16,
        workgroup_y: 16,
        shared_memory: MatMulSharedMemory {
            shared_a: shared("a"),
            shared_b: shared("b"),
        },
        barriers: Vec::new(),
        oob_padding: OobPaddingPolicy::ZeroFill,
        batch: 1,
        right_batch: 1,
        right_transposed,
        right_view: None,
    })
}

fn resource(
    binding: u32,
    local: u32,
    name: &str,
    element_ty: MirType,
    element_count: u64,
    role: MirKernelResourceRole,
    access: MirKernelResourceAccess,
) -> MirKernelResource {
    MirKernelResource {
        group: 0,
        binding,
        kind: MirKernelResourceKind::StorageBuffer,
        role,
        access,
        element_ty,
        element_count,
        source_local: Some(MirLocalId(local)),
        source_name: Some(name.to_owned()),
        reduced_projection: None,
        class_origin: None,
    }
}

fn bias_emission(
    m: u64,
    k: u64,
    n: u64,
    bias_count: u64,
    order: BiasOrder,
    op: MirCollectionOp,
    types: Option<radix_types::TypeTableSnapshot>,
    bias_ty: MirType,
    out_ty: MirType,
) -> KernelEmission {
    let span = Default::default();
    let x = resource(
        0,
        0,
        "x",
        out_ty,
        m * k,
        MirKernelResourceRole::Input,
        MirKernelResourceAccess::Read,
    );
    let w = resource(
        1,
        1,
        "w",
        out_ty,
        k * n,
        MirKernelResourceRole::Input,
        MirKernelResourceAccess::Read,
    );
    let b = resource(
        2,
        2,
        "b",
        bias_ty,
        bias_count,
        MirKernelResourceRole::Input,
        MirKernelResourceAccess::Read,
    );
    let y = resource(
        3,
        3,
        "y",
        out_ty,
        m * n,
        MirKernelResourceRole::Output,
        MirKernelResourceAccess::Write,
    );
    let (lhs, rhs) = match order {
        BiasOrder::ProductFirst => (
            MirOperand::Temp(MirTempId(0)),
            MirOperand::Place(MirPlace::local(MirLocalId(2))),
        ),
        BiasOrder::BiasFirst => (
            MirOperand::Place(MirPlace::local(MirLocalId(2))),
            MirOperand::Temp(MirTempId(0)),
        ),
    };
    let statements = vec![
        MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::temp(MirTempId(0))),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorMatMul),
                    args: vec![
                        MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        MirOperand::Place(MirPlace::local(MirLocalId(1))),
                    ],
                    return_ty: out_ty,
                },
            },
            span,
        },
        MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::temp(MirTempId(1))),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Collection(op),
                    args: vec![lhs, rhs],
                    return_ty: out_ty,
                },
            },
            span,
        },
        MirStatement {
            kind: MirStatementKind::Assign {
                place: MirPlace::local(MirLocalId(3)),
                value: MirValue {
                    id: MirValueId(0),
                    kind: MirValueKind::Operand(MirOperand::Temp(MirTempId(1))),
                    ty: out_ty,
                    span,
                },
            },
            span,
        },
    ];
    KernelEmission {
        function: MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: Vec::new(),
            locals: Vec::new(),
            temps: Vec::new(),
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements,
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(None),
                    span,
                },
                span,
            }],
            return_ty: out_ty,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span,
        },
        signature: MirKernelSignature {
            function: MirFunctionId(0),
            input: x,
            extra_inputs: vec![w, b],
            output: y,
            extra_outputs: Vec::new(),
            accumulation_buffers: Vec::new(),
            builtin_inputs: Vec::new(),
            called_builtins: Vec::new(),
            workgroup: MirWorkgroupSize { x: 16, y: 16, z: 1 },
            dispatch_size: MirKernelDispatchSize { x: 1, y: 1, z: 1 },
        },
        types,
    }
}

fn tensor_ty(table: &mut TypeTable, width: NumericWidth, dims: &[u64]) -> MirType {
    let elem = table.intern(Type::SizedNumeric(Primitive::Float, width));
    let shape = match dims {
        [d] => table.intern_index(IndexExpr::Literal(*d)),
        ds => {
            let ids = ds
                .iter()
                .map(|d| table.intern_index(IndexExpr::Literal(*d)))
                .collect();
            table.intern_index(IndexExpr::Tuple(ids))
        }
    };
    MirType::semantic(table.intern(Type::Tensor(elem, shape)))
}

#[test]
fn same_shape_bias_operands_and_spec_accept_both_orders_and_refuse_invalid_forms() {
    let (m, k, n) = (17, 13, 29);
    let plan = literal_plan(m, k, n, false);
    let mut table = TypeTable::new();
    let out_ty = tensor_ty(&mut table, NumericWidth::F32, &[m, n]);
    let row_bias_ty = tensor_ty(&mut table, NumericWidth::F32, &[n]);
    let wrong_len_bias_ty = tensor_ty(&mut table, NumericWidth::F32, &[n - 1]);
    let row_count_bias_ty = tensor_ty(&mut table, NumericWidth::F32, &[m]);
    let unit_bias_ty = tensor_ty(&mut table, NumericWidth::F32, &[1]);
    let f16_col_bias_ty = tensor_ty(&mut table, NumericWidth::F16, &[n]);
    let broadcast_bias_ty = tensor_ty(&mut table, NumericWidth::F32, &[1, n]);
    let transposed_bias_ty = tensor_ty(&mut table, NumericWidth::F32, &[n, m]);
    let f16_bias_ty = tensor_ty(&mut table, NumericWidth::F16, &[m, n]);
    let snapshot = table.snapshot();

    let elems = BTreeMap::from([
        (0, ScalarType::F32),
        (1, ScalarType::F32),
        (2, ScalarType::F32),
        (3, ScalarType::F32),
    ]);

    for order in [BiasOrder::ProductFirst, BiasOrder::BiasFirst] {
        let emission = bias_emission(
            m,
            k,
            n,
            m * n,
            order,
            MirCollectionOp::TensorAdd,
            Some(snapshot.clone()),
            out_ty,
            out_ty,
        );
        let operands = product_operands(&emission, &plan).expect("same-shape bias lowers");
        assert_eq!((operands.left, operands.right, operands.output), (0, 1, 3));
        assert_eq!(
            operands.bias.map(|b| (b.buffer, b.kind, b.order)),
            Some((2, BiasKind::SameShape, order))
        );
        let spec = product_spec(
            "linear",
            &plan,
            operands,
            None,
            &elems,
            Determinism::Bounded,
        )
        .expect("product spec carries same-shape bias");
        assert_eq!(
            spec.bias
                .as_ref()
                .map(|b| (b.buffer.clone(), b.kind, b.order)),
            Some((
                ("b2".to_owned(), ScalarType::F32),
                BiasKind::SameShape,
                order
            ))
        );
    }

    // Rank-one column bias `[N]` is admitted in both operand orders.
    for order in [BiasOrder::ProductFirst, BiasOrder::BiasFirst] {
        let emission = bias_emission(
            m,
            k,
            n,
            n,
            order,
            MirCollectionOp::TensorAdd,
            Some(snapshot.clone()),
            row_bias_ty,
            out_ty,
        );
        let operands = product_operands(&emission, &plan).expect("column bias lowers");
        assert_eq!((operands.left, operands.right, operands.output), (0, 1, 3));
        assert_eq!(
            operands.bias.map(|b| (b.buffer, b.kind, b.order)),
            Some((2, BiasKind::Column, order))
        );
        let spec = product_spec(
            "linear_channel",
            &plan,
            operands,
            None,
            &elems,
            Determinism::Bounded,
        )
        .expect("product spec carries column bias");
        assert_eq!(
            spec.bias
                .as_ref()
                .map(|b| (b.buffer.clone(), b.kind, b.order)),
            Some((("b2".to_owned(), ScalarType::F32), BiasKind::Column, order))
        );
    }

    // Direct return of TensorAdd result without intermediate Assign.
    let mut direct_return = bias_emission(
        m,
        k,
        n,
        m * n,
        BiasOrder::ProductFirst,
        MirCollectionOp::TensorAdd,
        Some(snapshot.clone()),
        out_ty,
        out_ty,
    );
    direct_return.function.blocks[0].statements.pop();
    direct_return.function.blocks[0].terminator.kind =
        MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(1))));
    let operands = product_operands(&direct_return, &plan).expect("direct return bias lowers");
    assert_eq!(
        operands.bias.map(|b| (b.buffer, b.order)),
        Some((2, BiasOrder::ProductFirst))
    );

    // Direct write of TensorAdd into output local.
    let mut direct_out = bias_emission(
        m,
        k,
        n,
        m * n,
        BiasOrder::BiasFirst,
        MirCollectionOp::TensorAdd,
        Some(snapshot.clone()),
        out_ty,
        out_ty,
    );
    direct_out.function.blocks[0].statements.pop();
    if let MirStatementKind::RuntimeCall { destination, .. } =
        &mut direct_out.function.blocks[0].statements[1].kind
    {
        *destination = Some(MirPlace::local(MirLocalId(3)));
    }
    let operands = product_operands(&direct_out, &plan).expect("direct output bias lowers");
    assert_eq!(
        operands.bias.map(|b| (b.buffer, b.order)),
        Some((2, BiasOrder::BiasFirst))
    );

    // Intermediate local holding matmul result before bias add (`let p = x ⋅ w; y = p + b`).
    let mut via_local = bias_emission(
        m,
        k,
        n,
        m * n,
        BiasOrder::ProductFirst,
        MirCollectionOp::TensorAdd,
        Some(snapshot.clone()),
        out_ty,
        out_ty,
    );
    let span = Default::default();
    via_local.function.blocks[0].statements.insert(
        1,
        MirStatement {
            kind: MirStatementKind::Assign {
                place: MirPlace::local(MirLocalId(9)),
                value: MirValue {
                    id: MirValueId(1),
                    kind: MirValueKind::Operand(MirOperand::Temp(MirTempId(0))),
                    ty: out_ty,
                    span,
                },
            },
            span,
        },
    );
    if let MirStatementKind::RuntimeCall { call, .. } =
        &mut via_local.function.blocks[0].statements[2].kind
    {
        call.args[0] = MirOperand::Place(MirPlace::local(MirLocalId(9)));
    }
    let operands = product_operands(&via_local, &plan).expect("local product alias lowers");
    assert_eq!(
        operands.bias.map(|b| (b.buffer, b.order)),
        Some((2, BiasOrder::ProductFirst))
    );

    // Transposed right operand with same-shape bias.
    let mut transposed = bias_emission(
        m,
        k,
        n,
        m * n,
        BiasOrder::ProductFirst,
        MirCollectionOp::TensorAdd,
        Some(snapshot.clone()),
        out_ty,
        out_ty,
    );
    transposed.function.blocks[0].statements.insert(
        0,
        MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::temp(MirTempId(2))),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorTranspose),
                    args: vec![MirOperand::Place(MirPlace::local(MirLocalId(1)))],
                    return_ty: out_ty,
                },
            },
            span,
        },
    );
    if let MirStatementKind::RuntimeCall { call, .. } =
        &mut transposed.function.blocks[0].statements[1].kind
    {
        call.args[1] = MirOperand::Temp(MirTempId(2));
    }
    let operands =
        product_operands(&transposed, &literal_plan(m, k, n, true)).expect("transposed + bias");
    assert_eq!(operands.layout, RightLayout::OutIn);
    assert_eq!(
        operands.bias.map(|b| (b.buffer, b.order)),
        Some((2, BiasOrder::ProductFirst))
    );

    // Negative: mismatched shapes / element types / wrong bias counts.
    for (bias_count, bias_ty) in [
        (n, broadcast_bias_ty),
        (n - 1, wrong_len_bias_ty),
        (m, row_count_bias_ty),
        (1, unit_bias_ty),
        (n, f16_col_bias_ty),
        (n - 1, row_bias_ty),
        (m * n, row_bias_ty),
        (m * n, transposed_bias_ty),
        (m * n, f16_bias_ty),
        (m * n - 1, out_ty),
    ] {
        let bad = bias_emission(
            m,
            k,
            n,
            bias_count,
            BiasOrder::ProductFirst,
            MirCollectionOp::TensorAdd,
            Some(snapshot.clone()),
            bias_ty,
            out_ty,
        );
        assert!(
            matches!(
                product_operands(&bad, &plan),
                Err(LowerError::NotYet { recipe }) if recipe == NON_SAME_SHAPE_BIAS_REFUSAL
            ),
            "expected non-same-shape refusal for count={bias_count}"
        );
    }

    // Negative: non-Add elementwise ops.
    for op in [MirCollectionOp::TensorSub, MirCollectionOp::TensorMul] {
        let bad = bias_emission(
            m,
            k,
            n,
            m * n,
            BiasOrder::ProductFirst,
            op,
            Some(snapshot.clone()),
            out_ty,
            out_ty,
        );
        assert!(matches!(
            product_operands(&bad, &plan),
            Err(LowerError::NotYet { .. })
        ));
    }

    // Negative: `prod + prod` is not a bias add.
    let mut double_prod = bias_emission(
        m,
        k,
        n,
        m * n,
        BiasOrder::ProductFirst,
        MirCollectionOp::TensorAdd,
        Some(snapshot.clone()),
        out_ty,
        out_ty,
    );
    if let MirStatementKind::RuntimeCall { call, .. } =
        &mut double_prod.function.blocks[0].statements[1].kind
    {
        call.args[1] = MirOperand::Temp(MirTempId(0));
    }
    assert!(matches!(
        product_operands(&double_prod, &plan),
        Err(LowerError::NotYet { .. })
    ));

    // Negative: dead/extra TensorAdd whose result does not reach output.
    let mut dead_add = bias_emission(
        m,
        k,
        n,
        m * n,
        BiasOrder::ProductFirst,
        MirCollectionOp::TensorAdd,
        Some(snapshot.clone()),
        out_ty,
        out_ty,
    );
    if let MirStatementKind::Assign { value, .. } =
        &mut dead_add.function.blocks[0].statements[2].kind
    {
        value.kind = MirValueKind::Operand(MirOperand::Temp(MirTempId(0)));
    }
    assert!(matches!(
        product_operands(&dead_add, &plan),
        Err(LowerError::NotYet { .. })
    ));

    // Negative: product_spec refuses mismatched bias element type.
    let valid = bias_emission(
        m,
        k,
        n,
        m * n,
        BiasOrder::ProductFirst,
        MirCollectionOp::TensorAdd,
        Some(snapshot),
        out_ty,
        out_ty,
    );
    let operands = product_operands(&valid, &plan).unwrap();
    let bad_elems = BTreeMap::from([
        (0, ScalarType::F32),
        (1, ScalarType::F32),
        (2, ScalarType::F16),
        (3, ScalarType::F32),
    ]);
    assert!(matches!(
        product_spec("linear", &plan, operands, None, &bad_elems, Determinism::Bounded),
        Err(LowerError::NotYet { recipe }) if recipe == NON_SAME_SHAPE_BIAS_REFUSAL
    ));

    // Runtime plan with `types: None` refuses mismatched TypeId.
    let runtime_plan = CollectionKernelPlan::TiledMatMul(MatMulPlan {
        dims: MatMulDims::Runtime {
            class: MatMulClass::Tiled,
        },
        m: 0,
        k: 0,
        n: 0,
        left_layout: MirScalarLayout::F32,
        right_layout: MirScalarLayout::F32,
        tile: 16,
        workgroup_x: 16,
        workgroup_y: 16,
        shared_memory: MatMulSharedMemory {
            shared_a: shared("a"),
            shared_b: shared("b"),
        },
        barriers: Vec::new(),
        oob_padding: OobPaddingPolicy::ZeroFill,
        batch: 1,
        right_batch: 1,
        right_transposed: false,
        right_view: None,
    });
    let mismatched_runtime = bias_emission(
        m,
        k,
        n,
        n,
        BiasOrder::ProductFirst,
        MirCollectionOp::TensorAdd,
        None,
        row_bias_ty,
        out_ty,
    );
    assert!(matches!(
        product_operands(&mismatched_runtime, &runtime_plan),
        Err(LowerError::NotYet { recipe }) if recipe == NON_SAME_SHAPE_BIAS_REFUSAL
    ));

    // Symbolic runtime `[B, M, N]` + `[N]` column bias is admitted when type
    // metadata proves the trailing axis matches; `[M]` and `[1, N]` are refused.
    let mut sym_table = TypeTable::new();
    let f32_id = sym_table.intern(Type::SizedNumeric(Primitive::Float, NumericWidth::F32));
    let sym_b = sym_table.intern_index(IndexExpr::Param(radix_lexer::Symbol(1)));
    let sym_m = sym_table.intern_index(IndexExpr::Param(radix_lexer::Symbol(2)));
    let sym_n = sym_table.intern_index(IndexExpr::Param(radix_lexer::Symbol(3)));
    let sym_out_shape = sym_table.intern_index(IndexExpr::Tuple(vec![sym_b, sym_m, sym_n]));
    let sym_out_ty = MirType::semantic(sym_table.intern(Type::Tensor(f32_id, sym_out_shape)));
    let sym_col_ty = MirType::semantic(sym_table.intern(Type::Tensor(f32_id, sym_n)));
    let sym_row_ty = MirType::semantic(sym_table.intern(Type::Tensor(f32_id, sym_m)));
    let one = sym_table.intern_index(IndexExpr::Literal(1));
    let sym_rank2_shape = sym_table.intern_index(IndexExpr::Tuple(vec![one, sym_n]));
    let sym_rank2_ty = MirType::semantic(sym_table.intern(Type::Tensor(f32_id, sym_rank2_shape)));
    let sym_snapshot = sym_table.snapshot();

    let sym_col_emission = bias_emission(
        m,
        k,
        n,
        n,
        BiasOrder::ProductFirst,
        MirCollectionOp::TensorAdd,
        Some(sym_snapshot.clone()),
        sym_col_ty,
        sym_out_ty,
    );
    let sym_operands =
        product_operands(&sym_col_emission, &runtime_plan).expect("symbolic column bias lowers");
    assert_eq!(
        sym_operands.bias.map(|b| (b.buffer, b.kind, b.order)),
        Some((2, BiasKind::Column, BiasOrder::ProductFirst))
    );

    for bad_ty in [sym_row_ty, sym_rank2_ty] {
        let bad = bias_emission(
            m,
            k,
            n,
            n,
            BiasOrder::ProductFirst,
            MirCollectionOp::TensorAdd,
            Some(sym_snapshot.clone()),
            bad_ty,
            sym_out_ty,
        );
        assert!(matches!(
            product_operands(&bad, &runtime_plan),
            Err(LowerError::NotYet { recipe }) if recipe == NON_SAME_SHAPE_BIAS_REFUSAL
        ));
    }

    // Canonical `Tuple([N])` rank-one shapes from parser/semantic lowering.
    let mut lc_table = TypeTable::new();
    let lc_f32 = lc_table.intern(Type::SizedNumeric(Primitive::Float, NumericWidth::F32));
    let lc_out_ty = tensor_ty(&mut lc_table, NumericWidth::F32, &[16, 128]);
    let lc_128 = lc_table.intern_index(IndexExpr::Literal(128));
    let lc_127 = lc_table.intern_index(IndexExpr::Literal(127));
    let lc_tuple_128 = lc_table.intern_index(IndexExpr::Tuple(vec![lc_128]));
    let lc_tuple_127 = lc_table.intern_index(IndexExpr::Tuple(vec![lc_127]));
    let lc_tuple_nested = lc_table.intern_index(IndexExpr::Tuple(vec![lc_tuple_128]));
    let lc_tuple_empty = lc_table.intern_index(IndexExpr::Tuple(vec![]));
    let lc_bias_ty = MirType::semantic(lc_table.intern(Type::Tensor(lc_f32, lc_tuple_128)));
    let lc_bad_len_ty = MirType::semantic(lc_table.intern(Type::Tensor(lc_f32, lc_tuple_127)));
    let lc_nested_ty = MirType::semantic(lc_table.intern(Type::Tensor(lc_f32, lc_tuple_nested)));
    let lc_empty_ty = MirType::semantic(lc_table.intern(Type::Tensor(lc_f32, lc_tuple_empty)));
    let lc_snapshot = lc_table.snapshot();
    let lc_plan = literal_plan(16, 128, 128, false);
    let lc_emission = bias_emission(
        16,
        128,
        128,
        128,
        BiasOrder::ProductFirst,
        MirCollectionOp::TensorAdd,
        Some(lc_snapshot.clone()),
        lc_bias_ty,
        lc_out_ty,
    );
    let lc_operands = product_operands(&lc_emission, &lc_plan)
        .expect("linear_channel<16,128,128> Tuple([128]) bias lowers");
    assert_eq!(
        lc_operands.bias.map(|b| (b.buffer, b.kind, b.order)),
        Some((2, BiasKind::Column, BiasOrder::ProductFirst))
    );
    for (bad_count, bad_ty) in [(127, lc_bad_len_ty), (128, lc_nested_ty), (0, lc_empty_ty)] {
        let bad = bias_emission(
            16,
            128,
            128,
            bad_count,
            BiasOrder::ProductFirst,
            MirCollectionOp::TensorAdd,
            Some(lc_snapshot.clone()),
            bad_ty,
            lc_out_ty,
        );
        assert!(matches!(
            product_operands(&bad, &lc_plan),
            Err(LowerError::NotYet { recipe }) if recipe == NON_SAME_SHAPE_BIAS_REFUSAL
        ));
    }

    // Symbolic runtime `Tuple([N])` column bias is also admitted.
    let mut sym_tuple_table = TypeTable::new();
    let st_f32 = sym_tuple_table.intern(Type::SizedNumeric(Primitive::Float, NumericWidth::F32));
    let st_m = sym_tuple_table.intern_index(IndexExpr::Param(radix_lexer::Symbol(2)));
    let st_n = sym_tuple_table.intern_index(IndexExpr::Param(radix_lexer::Symbol(3)));
    let st_out_shape = sym_tuple_table.intern_index(IndexExpr::Tuple(vec![st_m, st_n]));
    let st_bias_shape = sym_tuple_table.intern_index(IndexExpr::Tuple(vec![st_n]));
    let st_out_ty = MirType::semantic(sym_tuple_table.intern(Type::Tensor(st_f32, st_out_shape)));
    let st_bias_ty = MirType::semantic(sym_tuple_table.intern(Type::Tensor(st_f32, st_bias_shape)));
    let st_emission = bias_emission(
        m,
        k,
        n,
        n,
        BiasOrder::ProductFirst,
        MirCollectionOp::TensorAdd,
        Some(sym_tuple_table.snapshot()),
        st_bias_ty,
        st_out_ty,
    );
    let st_operands =
        product_operands(&st_emission, &runtime_plan).expect("symbolic Tuple([N]) bias lowers");
    assert_eq!(
        st_operands.bias.map(|b| (b.buffer, b.kind, b.order)),
        Some((2, BiasKind::Column, BiasOrder::ProductFirst))
    );
}
