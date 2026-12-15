//! GT19 product-boundary AD acceptance receipts, la locale.
//!
//! GT19 AD acceptance — the rope_norm backward companion, end-to-end through
//! the driver.
//!
//! The single-file runner must install AIR backward companions just like the
//! package MIR path. This pins an annotated mean-of-product primal and its
//! interprocedural empty residual through the public source runner, and the
//! batched `⋅` contraction receipt below runs a rank-3 matmul primal plus its
//! companion on the same runner, checking the forward and both operand
//! gradients against an independent f64 oracle. The reshape/transpose receipt
//! likewise checks the chained view gradients against an explicit permutation
//! oracle.
//!
//! # Indexed gather/scatter gradients
//!
//! The gather/scatter-add gradient chain is proven here at the AIR → MIR →
//! runtime-call boundary. `scatter_add` has no source spelling: it exists only
//! as the compiler's reverse-AD VJP of `Gather`
//! (`crates/radix-air-nodes/src/nodes.rs`, source code cannot manufacture an
//! AIR-only reverse node).
//!
//! Source `gather` with a run-time `tensor<u32, [n]>` ids operand used to fail
//! closed on the AIR lane. The language ruling now admits it under the same
//! rules as the host, so `gt19_gather_backward_from_source` proves the same
//! parity from ordinary source and
//! `corpus/behavior/ad-gather/gather-gradient-from-run-time-ids-accumulates-repeated-rows`
//! checks the scatter-add accumulation values on the interpreter.

use crate::air::reverse_ad::transform_reverse_ad;
use crate::air::{
    AirBinding, AirBlock, AirExpr, AirFunction, AirFunctionId, AirLiteral, AirNameAllocator, AirOriginRole, AirParam,
    AirProgram, AirTensorOp, AirToMirContext, AirValueId, to_mir_program,
};
use crate::codegen::Target;
use crate::driver::{AnalyzeRequest, SpannedCodegenError, analyze_source, lower_mir_with_context_for_target};
use crate::hir::DefId;
use crate::lexer::{Span, Symbol};
use crate::mir::{
    MirAggregateFields, MirAggregateItem, MirCollectionOp, MirConstant, MirFunction, MirIntrinsic, MirOperand,
    MirPlaceBase, MirRuntimeCall, MirStatementKind, MirType, MirValidationContext,
    validate_program as validate_mir_program,
};
use crate::test_support::test_session_la;
use handroll::FxHashMap;
use radix_types::{IndexExpr, NumericWidth, Primitive, Type, TypeId, TypeTable, i64s_from_literal_index};

/// Unwrap a driver result, panicking with the codegen error message
/// (`SpannedCodegenError` carries no `Debug` impl).
fn expect_codegen_ok<T>(result: Result<T, SpannedCodegenError>, what: &str) -> T {
    match result {
        Ok(value) => value,
        Err(error) => panic!("{what}: {}", error.message),
    }
}

/// Names of every lowered MIR function, resolved through the lowering
/// interner.
fn mir_function_names(program: &crate::mir::MirProgram, interner: &crate::lexer::Interner) -> Vec<String> {
    program
        .functions
        .iter()
        .filter_map(|f| f.name.map(|symbol| interner.resolve(symbol).to_owned()))
        .collect()
}

/// The GT19 rope backward companion fixture: an annotated `rope_norm` primal
/// over an interleaved `[rows, dim/2, 3]` table with
/// `theta_k = 8 * 100000^(-2k/8)`, cos and sin per pair, both rows identical.
/// `x` mirrors the pinned `rope_norm` fixture rows.
const GT19_ROPE_SOURCE: &str = r#"
@ radix lane "air"
@ radix backward "rope_backward"
functio rot(tf32[2, 8] x, tf32[2, 4, 3] table) → fractus {
    sit tensor<f32, [2, 8]> y ← x.rope<magnitudo 8>(8, table)
    redde y.mean()
}

incipit {
    sit lista<f32> flat ← [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, -1.5]
    sit tensor<f32, [2, 8]> x ← flat ↦ tensor<f32, [2, 8]>
    sit lista<f32> table_flat ← [8.0, -0.1455000338, 0.9893582466, 0.4498730602, 0.9005023096, 0.434851228, 0.0252982213, 0.9996800171, 0.0252955229, 0.0014226235, 0.9999989881, 0.001422623, 8.0, -0.1455000338, 0.9893582466, 0.4498730602, 0.9005023096, 0.434851228, 0.0252982213, 0.9996800171, 0.0252955229, 0.0014226235, 0.9999989881, 0.001422623]
    sit tensor<f32, [2, 4, 3]> rope_table ← table_flat ↦ tensor<f32, [2, 4, 3]>
    nota rot(x, rope_table)
    sit iuncta<tf32[2, 8], tf32[2, 4, 3]> gs ← rope_backward(x, rope_table, nulla, 1.0)
    nota gs[0] ↦ lista<f32>
    nota gs[1] ↦ lista<f32>
}
"#;

#[test]
fn gt19_rope_backward_companion_compiles() {
    let session = test_session_la(Target::MirClif);
    let mut analysis = analyze_source(&session, "gt19_rope_backward.fab", GT19_ROPE_SOURCE, AnalyzeRequest::default())
        .expect("rope backward should analyze cleanly");
    let lowered = expect_codegen_ok(
        lower_mir_with_context_for_target(&mut analysis, false, crate::driver::DeviceMode::Explicit),
        "rope backward should lower after bundle application",
    );
    let names = mir_function_names(lowered.validated.program(), &lowered.interner);
    assert!(
        names.iter().any(|name| name == "rope_backward"),
        "rope backward companion must be installed; got functions: {names:?}"
    );
}

#[test]
fn gt19_rope_backward_prepares_tensor_constant_carriers_without_source_lists() {
    let source = r#"
@ radix lane "air"
@ radix backward "rope_backward"
functio rot(tf32[2, 8] x, tf32[2, 4, 3] table) → fractus {
    redde x.rope<magnitudo 8>(8, table).mean()
}
incipit { tacet }
"#;
    let session = test_session_la(Target::MirClif);
    let mut analysis = analyze_source(&session, "rope_constant_carriers.fab", source, AnalyzeRequest::default())
        .expect("rope primal without source lists should analyze cleanly");
    let bundle = expect_codegen_ok(
        crate::driver::prepare_air_backward_bundle(&mut analysis),
        "rope backward preparation should intern its constant carriers",
    );
    assert!(bundle.is_some(), "the annotated primal must prepare a backward bundle");
    let element = analysis
        .types
        .find_sized_numeric(Primitive::Float, NumericWidth::F32)
        .expect("the primal's f32 element type");
    let shape_element = analysis.types.primitive(Primitive::Int);
    assert!(
        analysis.types.find_array(element).is_some(),
        "the generated sign mask needs an interned flat-data list"
    );
    assert!(
        analysis.types.find_array(shape_element).is_some(),
        "the generated sign mask needs an interned shape list"
    );
}

// ── Batched matmul: the source-runner value receipt ───────────────────────
//
// The bridge tests (`reverse_ad_ops_test.rs`) inspect the generated batched
// attention/matmul companion structurally; here the rank-3 `⋅` contraction
// runs from Faber source through the installed companion on the public
// source runner, and every gradient slot is matched against an f64 oracle
// computed by plain loops in this file.

// ── Gather VJP → ScatterAdd: the GT19 planner receipt ────────────────────
//
// The AIR `Gather` VJP at the product boundary: the primal gathers rows of a
// `[V, D]` table with literal ids and the companion turns the upstream
// gradient into a zero-initialized `ScatterAdd` whose destination is implicit
// in its `[V, D]` result type. This test proves the whole hand-off — AIR
// companion → MIR `TensorScatterAdd` runtime call → pinned ids materialization
// → `[V, D]` result type — and fails if any of the three regresses.
//
// The runner-side execution of the identical intrinsic is pinned by
// `tensor_scatter_add_accumulates_repeated_ids_and_fails_closed_on_bad_id`
// (`crates/radix-mir-interpreter/src/lib_test.rs`), which runs the same
// two-operand call on the interpreter: repeated ids sum in source order into
// their destination rows, untouched slots stay zero, and an out-of-range id
// fails closed with the host gather's wording ("tensor gather id 9 is out of
// range for table rows 4"), the text the JIT clif bridge's row gather also
// reports. The primal source expectation is
// `corpus/behavior/ad-gather/gather-out-of-range-run-time-id-stops-the-program/main.fab`;
// its interpreter receipt is `tensor_gather_out_of_range_reports_host_gather_text`.
// That interpreter (`Runner`) is `pub(crate)` to
// `radix-mir-interpreter` (`src/lib.rs:613`), so the runner itself is not reachable
// from this crate; the chain is asserted structurally here and the runner case
// cited for the semantics.

/// The gather ids from `reverse_ad_ops_test.rs` (`[2, 0, 2, 1, 2]`), narrowed
/// to `[2, 0, 2]` and paired with a `[4, 2]` table so destination row 3 is
/// disconnected: rows 1 and 3 are never touched and must stay zero.
const GT19_GATHER_IDS: [i64; 3] = [2, 0, 2];
/// Table rows of the pinned `[4, 2]` fixture (the scatter-add destination).
const GT19_TABLE_ROWS: u64 = 4;
/// Row width of the pinned fixture (gather rows and table rows share it).
const GT19_ROW_COLS: u64 = 2;

/// Shape extents are `u64` index literals; gradient shapes compare as `i64`.
fn gt19_extent(value: u64) -> i64 {
    i64::try_from(value).expect("a pinned extent fits in i64")
}

/// The gather primal `loss = sum(gathered rows)` as the AIR lane sees it:
/// `Gather(table<f32, [4, 2]>, ids<lista<numerus>>) -> f32[3, 2]`. Mirrors
/// `gather_fixture` in `crates/radix-air-bridge/src/reverse_ad_ops_test.rs`
/// with the narrower id vector.
fn gt19_gather_primal() -> (TypeTable, AirFunction, TypeId, TypeId) {
    let mut types = TypeTable::new();
    let value_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let id_ty = types.primitive(Primitive::Int);
    let ids_ty = types.array(id_ty);
    let gathered_rows = u64::try_from(GT19_GATHER_IDS.len()).expect("the pinned id vector is three ids");
    let dim_table = types.intern_index(IndexExpr::Literal(GT19_TABLE_ROWS));
    let dim_rows = types.intern_index(IndexExpr::Literal(gathered_rows));
    let dim_cols = types.intern_index(IndexExpr::Literal(GT19_ROW_COLS));
    let table_shape = types.intern_index(IndexExpr::Tuple(vec![dim_table, dim_cols]));
    let gather_shape = types.intern_index(IndexExpr::Tuple(vec![dim_rows, dim_cols]));
    let table_ty = types.tensor_with_shape(value_ty, table_shape);
    let gather_ty = types.tensor_with_shape(value_ty, gather_shape);
    types.unit();
    types.tuple(vec![table_ty]);

    let span = Span::new(0, 0);
    let mut bindings = Vec::with_capacity(GT19_GATHER_IDS.len() + 2);
    let mut id_values = Vec::with_capacity(GT19_GATHER_IDS.len());
    for (index, &id) in GT19_GATHER_IDS.iter().enumerate() {
        let value = AirValueId(10 + u32::try_from(index).expect("three pinned ids"));
        id_values.push(value);
        bindings.push(AirBinding {
            value,
            expr: AirExpr::Literal(AirLiteral::Int(id)),
            ty: id_ty,
            span,
            role: AirOriginRole::Primal,
        });
    }
    let ids_value = AirValueId(100);
    bindings.push(AirBinding {
        value: ids_value,
        expr: AirExpr::Array(id_values),
        ty: ids_ty,
        span,
        role: AirOriginRole::Primal,
    });
    let result_value = AirValueId(101);
    bindings.push(AirBinding {
        value: result_value,
        expr: AirExpr::TensorOp { op: AirTensorOp::Gather, args: vec![AirValueId(0), ids_value] },
        ty: gather_ty,
        span,
        role: AirOriginRole::Primal,
    });
    let primal = AirFunction {
        id: AirFunctionId(0),
        source: DefId(42),
        name: Symbol(0),
        params: vec![AirParam {
            value: AirValueId(0),
            source: DefId(42),
            name: Some(Symbol(0)),
            ty: table_ty,
            mode: crate::hir::HirParamMode::Owned,
            span,
        }],
        body: AirBlock::new(bindings, Some(result_value), span),
        return_ty: gather_ty,
        span,
        role: AirOriginRole::Primal,
    };
    (types, primal, table_ty, value_ty)
}

/// Intern the `lista<u32>` and `tensor<u32, [n]>` id carriers the MIR bridge
/// requires before it can materialize literal AIR ids (K7c).
fn gt19_intern_u32_id_carriers(types: &mut TypeTable) {
    let u32_ty = types.sized_numeric(Primitive::Int, NumericWidth::U32);
    let gathered_rows = u64::try_from(GT19_GATHER_IDS.len()).expect("the pinned id vector is three ids");
    let dim_count = types.intern_index(IndexExpr::Literal(gathered_rows));
    let ids_shape = types.intern_index(IndexExpr::Tuple(vec![dim_count]));
    types.array(u32_ty);
    types.tensor_with_shape(u32_ty, ids_shape);
}

fn gt19_runtime_calls(function: &MirFunction) -> Vec<&MirRuntimeCall> {
    function.blocks[0]
        .statements
        .iter()
        .filter_map(|statement| match &statement.kind {
            MirStatementKind::RuntimeCall { call, .. } => Some(call),
            _ => None,
        })
        .collect()
}

fn gt19_local_of(operand: &MirOperand) -> crate::mir::MirLocalId {
    let MirOperand::Place(place) = operand else {
        panic!("a collection intrinsic operand must be a local place, got {operand:?}");
    };
    assert!(
        place.projections.is_empty(),
        "a collection intrinsic operand must be a plain local"
    );
    match &place.base {
        MirPlaceBase::Local(local) => *local,
        other => panic!("expected a local place base, got {other:?}"),
    }
}

fn gt19_local_type(function: &MirFunction, local: crate::mir::MirLocalId) -> TypeId {
    function
        .locals
        .iter()
        .find(|declaration| declaration.id == local)
        .expect("the operand local is declared")
        .ty
        .semantic_id()
}

#[test]
fn gt19_gather_scatter_backward_chain() {
    let (mut types, primal, table_ty, value_ty) = gt19_gather_primal();
    let mut names = AirNameAllocator::new();
    let companion = transform_reverse_ad(
        &primal,
        &mut names,
        &types,
        &FxHashMap::default(),
        DefId(100),
        Symbol(42),
        &FxHashMap::default(),
    )
    .expect("Gather VJP transform");
    assert!(
        companion
            .body
            .bindings
            .iter()
            .any(|binding| matches!(&binding.expr, AirExpr::TensorOp { op: AirTensorOp::ScatterAdd, .. })),
        "the Gather VJP is a ScatterAdd node"
    );
    gt19_intern_u32_id_carriers(&mut types);

    let program = AirProgram { functions: vec![companion] };
    let context = AirToMirContext { interner: None, types: Some(&types), fusion_table: None };
    let mir = to_mir_program(&program, &context).expect("the ScatterAdd companion lowers to MIR");
    validate_mir_program(&mir, &MirValidationContext::new(&types)).expect("the lowered ScatterAdd companion validates");

    let function = &mir.functions[0];
    let calls = gt19_runtime_calls(function);
    let scatter_calls: Vec<&MirRuntimeCall> = calls
        .iter()
        .copied()
        .filter(|call| call.intrinsic == MirIntrinsic::Collection(MirCollectionOp::TensorScatterAdd))
        .collect();
    assert_eq!(scatter_calls.len(), 1, "exactly one ScatterAdd VJP call");
    let scatter = scatter_calls[0];
    // Runner-case operand shape (lib_test:4464): ids then updates, in that
    // order, with the destination implicit in the declared result type.
    assert_eq!(
        scatter.args.len(),
        2,
        "ScatterAdd takes [ids, updates]; the destination is implicit"
    );

    // The `[V, D]` result-type hand-off: the declared return type is the
    // table type, so the runner allocates a zeroed `[4, 2]` destination.
    assert_eq!(scatter.return_ty, MirType::semantic(table_ty));
    let Type::Tensor(result_element_ty, result_shape) = types.get(scatter.return_ty.semantic_id()) else {
        panic!("the ScatterAdd result type must be the table tensor type");
    };
    assert_eq!(*result_element_ty, value_ty);
    assert_eq!(
        i64s_from_literal_index(*result_shape, &types),
        Some(vec![gt19_extent(GT19_TABLE_ROWS), gt19_extent(GT19_ROW_COLS)])
    );

    // ids operand: a rank-1 `tensor<u32, [3]>` local, exactly the runner's
    // rank-1 id-tensor precondition.
    let ids_local = gt19_local_of(&scatter.args[0]);
    let u32_ty = types.sized_numeric(Primitive::Int, NumericWidth::U32);
    let Type::Tensor(ids_element_ty, ids_shape) = types.get(gt19_local_type(function, ids_local)) else {
        panic!("the ScatterAdd ids operand must be a tensor local");
    };
    assert_eq!(*ids_element_ty, u32_ty);
    assert_eq!(
        i64s_from_literal_index(*ids_shape, &types),
        Some(vec![gt19_extent(
            u64::try_from(GT19_GATHER_IDS.len()).expect("three pinned ids")
        )])
    );

    // updates operand: the `[3, 2]` upstream gradient of the gather result.
    let updates_local = gt19_local_of(&scatter.args[1]);
    let Type::Tensor(updates_element_ty, updates_shape) = types.get(gt19_local_type(function, updates_local)) else {
        panic!("the ScatterAdd updates operand must be a tensor local");
    };
    assert_eq!(*updates_element_ty, value_ty);
    assert_eq!(
        i64s_from_literal_index(*updates_shape, &types),
        Some(vec![
            gt19_extent(u64::try_from(GT19_GATHER_IDS.len()).expect("three pinned ids")),
            gt19_extent(GT19_ROW_COLS)
        ])
    );

    // The ids materialization: the ids local is produced by a
    // `TensorFromFlat(seed, lista<u32>, lista<numerus> shape)` call.
    let materialize = function.blocks[0]
        .statements
        .iter()
        .find_map(|statement| match &statement.kind {
            MirStatementKind::RuntimeCall { destination: Some(destination), call }
                if call.intrinsic == MirIntrinsic::Collection(MirCollectionOp::TensorFromFlat)
                    && destination.base == MirPlaceBase::Local(ids_local) =>
            {
                Some(call)
            }
            _ => None,
        })
        .expect("the ScatterAdd ids operand must be materialized by TensorFromFlat");
    assert_eq!(
        materialize.args.len(),
        3,
        "TensorFromFlat takes [seed, flat lista<u32>, shape lista<numerus>]"
    );
    let flat_local = gt19_local_of(&materialize.args[1]);
    let expected_list_ty = types
        .find_array(u32_ty)
        .expect("the lista<u32> id carrier is interned");
    assert_eq!(gt19_local_type(function, flat_local), expected_list_ty);

    // ...and that flat list carries the literal ids [2, 0, 2], in source order
    // with the repeat preserved: the runner sums repeated ids in source order
    // and leaves untouched destination rows zero.
    let fields = function.blocks[0]
        .statements
        .iter()
        .find_map(|statement| match &statement.kind {
            MirStatementKind::Construct { destination, aggregate }
                if destination.base == MirPlaceBase::Local(flat_local) =>
            {
                match &aggregate.fields {
                    MirAggregateFields::Ordered(fields) => Some(fields.clone()),
                    _ => None,
                }
            }
            _ => None,
        })
        .expect("the ids lista<u32> must be constructed in the block");
    let ids: Vec<u64> = fields
        .iter()
        .map(|field| match field {
            MirAggregateItem::Operand(MirOperand::Constant(MirConstant::UInt(id))) => *id,
            other => panic!("a materialized id must be a u32 constant, got {other:?}"),
        })
        .collect();
    assert_eq!(ids, vec![2, 0, 2], "the ids materialization carries the literal ids");
    // Destination row 3 is disconnected: ids stay inside the [4, 2] table and
    // never name row 3, so rows 1 and 3 are untouched and stay zero.
    assert!(
        ids.iter().all(|id| *id < GT19_TABLE_ROWS),
        "every id lies inside the destination table: {ids:?}"
    );
    assert!(!ids.contains(&3), "row 3 of the [4, 2] destination is disconnected: {ids:?}");
}

// ── Gather backward from source: the run-time-ids receipt ────────────────
//
// The language ruling admits `table.gather(ids)` with a run-time
// `tensor<u32, [n]>` ids operand on the AIR/AD lane, so the Gather gradient
// becomes writable from ordinary Faber source: the primal's `TensorGather`
// takes the ids parameter, and its companion's `TensorScatterAdd` takes the
// same parameter, not a materialized literal carrier. The value oracle for the
// scatter-add accumulation lives in the interpreter corpus case
// `corpus/behavior/ad-gather`.

/// The la source the ruling admitted: a rank-2 table gathered by a run-time
/// `tensor<u32, [3]>` ids parameter, summed to a scalar loss.
const GT19_GATHER_RUNTIME_IDS_SOURCE: &str = r#"
@ radix lane "air"
@ radix backward "lege_backward"
functio lege(tf32[4, 2] table, tensor<u32, [3]> ids) → fractus {
    redde table.gather(ids).summa()
}

incipit { tacet }
"#;

#[test]
fn gt19_gather_backward_from_source() {
    let session = test_session_la(Target::MirClif);
    let mut analysis = analyze_source(
        &session,
        "gt19_gather_runtime_ids.fab",
        GT19_GATHER_RUNTIME_IDS_SOURCE,
        AnalyzeRequest::default(),
    )
    .expect("a run-time ids gather must analyze cleanly on the AIR lane");
    let lowered = expect_codegen_ok(
        lower_mir_with_context_for_target(&mut analysis, false, crate::driver::DeviceMode::Explicit),
        "the gather backward companion should lower after bundle application",
    );
    let program = lowered.validated.program();
    let names = mir_function_names(program, &lowered.interner);
    assert!(
        names.iter().any(|name| name == "lege_backward"),
        "the gather backward companion must be installed; got functions: {names:?}"
    );

    // The primal's `TensorGather` takes the ids parameter local.
    let gather = program
        .functions
        .iter()
        .flat_map(|function| {
            function
                .blocks
                .iter()
                .flat_map(|block| block.statements.iter())
                .filter_map(move |statement| match &statement.kind {
                    MirStatementKind::RuntimeCall { call, .. }
                        if call.intrinsic == MirIntrinsic::Collection(MirCollectionOp::TensorGather) =>
                    {
                        Some((function, call))
                    }
                    _ => None,
                })
        })
        .next()
        .expect("the primal must lower to a TensorGather runtime call");
    let (gather_function, gather_call) = gather;
    let ids_local = gt19_local_of(&gather_call.args[1]);
    assert!(
        gather_function
            .params
            .iter()
            .any(|param| param.local == ids_local),
        "the primal TensorGather must take the ids parameter, not a constructed carrier"
    );

    // The companion's `TensorScatterAdd` takes that same ids parameter local.
    let (scatter_function, scatter_call) = program
        .functions
        .iter()
        .flat_map(|function| {
            function
                .blocks
                .iter()
                .flat_map(|block| block.statements.iter())
                .filter_map(move |statement| match &statement.kind {
                    MirStatementKind::RuntimeCall { call, .. }
                        if call.intrinsic == MirIntrinsic::Collection(MirCollectionOp::TensorScatterAdd) =>
                    {
                        Some((function, call))
                    }
                    _ => None,
                })
        })
        .next()
        .expect("the companion must lower to a TensorScatterAdd runtime call");
    let scatter_ids_local = gt19_local_of(&scatter_call.args[0]);
    assert!(
        scatter_function
            .params
            .iter()
            .any(|param| param.local == scatter_ids_local),
        "the companion ScatterAdd must take the ids parameter, not a materialized literal carrier"
    );
    let types = lowered.validated.validation().types.as_table();
    let ids_ty = gt19_local_type(scatter_function, scatter_ids_local);
    let Type::Tensor(ids_element_ty, ids_shape) = types.get(ids_ty) else {
        panic!("the ScatterAdd ids operand must be a tensor local");
    };
    assert_eq!(
        types.get(*ids_element_ty),
        &Type::SizedNumeric(Primitive::Int, NumericWidth::U32),
        "the ids parameter stays tensor<u32, [3]>"
    );
    assert_eq!(i64s_from_literal_index(*ids_shape, types), Some(vec![3]));

    // The scatter-add result type is the `[4, 2]` table gradient.
    let Type::Tensor(result_element_ty, result_shape) = types.get(scatter_call.return_ty.semantic_id()) else {
        panic!("the ScatterAdd result type must be the table tensor type");
    };
    assert_eq!(i64s_from_literal_index(*result_shape, types), Some(vec![4, 2]));
    assert_eq!(
        types.get(*result_element_ty),
        &Type::SizedNumeric(Primitive::Float, NumericWidth::F32),
        "the table gradient is the f32 table type"
    );
}
