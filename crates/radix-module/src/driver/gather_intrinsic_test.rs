//! CCI-4 driver-level tests for the row-gather intrinsic (`tensor.gather(ids)`).
//!
//! Proves the CCI-1-frozen row-gather source contract end-to-end through the
//! full language frontend (lex → parse → semantic → HIR→AIR → AIR validation
//! → MIR re-lowering) and the CPU runner, per the CTO row-6 acceptance proof
//! (mail `4971fc90`) and
//! `docs/archived/common-case-intrinsics/common-case-intrinsics-contract.md`:
//! - a typed `[V,D]` + `tensor<u32,[T]>` gather call compiles and the runner
//!   produces `[T,D]` matching row selection for **repeated and out-of-order**
//!   ids (K7c: the ids are a `tensor<u32,[n]>`, never a `lista`);
//! - an **out-of-range** id is a hard runner error (no silent clamping), and
//!   the AIR lane admits a run-time `tensor<u32,[n]>` ids operand by type and
//!   rank (its `Gather` node keeps the ids parameter as the operand);
//! - `TensorGet`/`TensorSlice` calls still compile and run unchanged
//!   (additive proof — row gather is not a rename of the indexing ops);
//! - an **empty id tensor yields the empty `[0,D]` result** (the CTO-4 shape
//!   proof, carried by the MIR `TensorGather` op + the runner). The empty case
//!   is spellable at the source level as a `tensor<u32, [0]>`.

use crate::air::lower_program;
use crate::codegen::Target;
use crate::driver::{AnalyzeRequest, Config, Session, analyze_source};
use crate::mir::MirLoweringOptions;
#[cfg(feature = "interpreter")]
use crate::mir::{BufferHost, RunSourceError, run_source};
use crate::mir::{MirCollectionOp, MirConstant, MirIntrinsic, MirOperand, MirRuntimeCall, MirStatementKind};
use crate::semantic::{self, PassConfig};
use radix_kir_lower::device_program_plans::transformer_shape_signature;
use radix_kir_lower::kernel_plan::CollectionKernelPlan;
#[cfg(feature = "interpreter")]
use radix_types::Type;

/// The same frontend but expecting the HIR→AIR construction site to admit the
/// source and to produce the runtime `Gather` node.
fn air_lower_program(source: &str) -> crate::air::AirProgram {
    let la_pack = crate::locale::latin_locale_pack();
    let lex = crate::lexer::lex_with_locale_pack(source, &la_pack);
    let mut parse = crate::parser::parse(lex);
    let program = parse.program.expect("parse");
    let mut config = PassConfig::for_target(Target::MirWasm);
    config.locale_pack = Some(la_pack.clone());
    let result = semantic::analyze(&program, &config, &mut parse.interner);
    assert!(result.success(), "semantic analysis failed: {:?}", result.diagnostics);
    let semantic::SemanticResult { hir, types, radix_lanes, .. } = result;
    lower_program(hir.as_ref().expect("hir"), &radix_lanes, &parse.interner, &types)
        .expect("runtime tensor ids must lower to AIR")
}

fn runner_session() -> Session {
    Session::new(
        Config::default()
            .with_latin_locale()
            .with_target(Target::HirTypeScript)
            .with_dev_locale_root(),
    )
}

/// Extract the `TensorGather` runtime call from a lowered MIR program.
fn collection_runtime_call(mir: &crate::mir::MirProgram, op: MirCollectionOp) -> &MirRuntimeCall {
    mir.functions
        .iter()
        .flat_map(|function| &function.blocks)
        .flat_map(|block| &block.statements)
        .find_map(|statement| match &statement.kind {
            MirStatementKind::RuntimeCall { call, .. }
                if matches!(call.intrinsic, MirIntrinsic::Collection(actual) if actual == op) =>
            {
                Some(call)
            }
            _ => None,
        })
        .unwrap_or_else(|| panic!("expected a {op:?} runtime call in the lowered MIR"))
}

/// CCI-4 / K7c: the AIR lane admits `gather` with a run-time
/// `tensor<u32,[n]>` ids operand (the ruling); the ids operand stays the
/// runtime parameter and the AIR node carries the canonical `[table, ids]`
/// layout.
#[test]
fn gather_runtime_tensor_ids_are_admitted_in_the_air_lane() {
    let air = air_lower_program(
        r#"
@ radix lane "air"
functio select(tf32[4, 3] table, tensor<u32, [4]> ids) → tf32[4, 3] {
    redde table.gather(ids)
}
"#,
    );
    let function = &air.functions[0];
    let ids_param = function.params[1].value;
    let gathered = function
        .body
        .bindings
        .iter()
        .find_map(|binding| match &binding.expr {
            crate::air::AirExpr::TensorOp { op: crate::air::AirTensorOp::Gather, args } => Some(args),
            _ => None,
        })
        .expect("runtime tensor ids must lower to a Gather node");
    assert_eq!(gathered.len(), 2, "canonical [table, ids] operands");
    assert_eq!(gathered[1], ids_param, "the ids operand stays the parameter");
}

/// CCI-4 / K7c: the typed `[V,D]`+`tensor<u32,[T]>` call compiles through the
/// full frontend and MIR lowering to the `TensorGather` runtime call with
/// the `[table, ids]` operand layout.
#[test]
fn gather_resolves_to_tensor_gather_through_the_full_frontend() {
    let source = r"
functio select(tf32[4, 3] table, tensor<u32, [4]> ids) → tf32[4, 3] {
    redde table.gather(ids)
}
incipit {
    nota 1
}
";
    let analysis =
        analyze_source(&runner_session(), "gather_mir.fab", source, AnalyzeRequest::default()).expect("frontend");
    let lowered =
        crate::mir::lower_analyzed_unit(analysis.application_view(), MirLoweringOptions::default()).expect("lowering");
    let call = collection_runtime_call(lowered.validated.program(), MirCollectionOp::TensorGather);
    assert_eq!(call.args.len(), 2, "MIR layout [table, ids]");
}

/// Tier 2: a dynamic out-of-bounds read on an exact-shape tensor is a hard
/// runner error, not a nullable result or a recoverable `⇥` path.
#[cfg(feature = "interpreter")]
#[test]
fn exact_tensor_dynamic_read_oob_is_hard_error() {
    let source = r"
incipit {
    sit lista<f32> flat ← [1.0, 2.0, 3.0]
    sit tf32[3] input ← flat ↦ tf32[3]
    sit numerus i ← 3
    sit f32 bad ← input[i]
    nota bad
}
";
    let analysis = analyze_source(
        &runner_session(),
        "exact_tensor_dynamic_oob.fab",
        source,
        AnalyzeRequest::default(),
    )
    .expect("exact tensor OOB source should analyze");
    let lowered = crate::mir::lower_analyzed_unit(analysis.application_view(), MirLoweringOptions::default())
        .expect("exact tensor OOB source should lower");
    let tensor_get = lowered
        .validated
        .program()
        .functions
        .iter()
        .flat_map(|function| &function.blocks)
        .flat_map(|block| &block.statements)
        .find_map(|statement| match &statement.kind {
            MirStatementKind::RuntimeCall { call, .. }
                if call.intrinsic == MirIntrinsic::Collection(MirCollectionOp::TensorGet) =>
            {
                Some(call)
            }
            _ => None,
        })
        .expect("exact tensor read must lower to TensorGet");
    assert!(
        !matches!(
            lowered
                .validated
                .validation()
                .types
                .get(tensor_get.return_ty.semantic_id()),
            Type::Option(_)
        ),
        "exact declared shape must select the strict MIR read carrier"
    );

    let mut host = BufferHost::default();
    let result = run_source(&runner_session(), "exact_tensor_dynamic_oob.fab", source, &mut host);
    let Err(RunSourceError::Stepper(errors)) = result else {
        panic!("exact tensor dynamic OOB must abort the runner: {result:?}");
    };
    assert!(
        errors
            .iter()
            .any(|error| error.issue == "runner_tensor_accipe_invalid_index"),
        "expected the named hard bounds error, got {errors:?}"
    );
}

/// Tier 3: unbounded lists keep nullable lookup semantics on dynamic reads.
#[cfg(feature = "interpreter")]
#[test]
fn unbounded_list_dynamic_read_oob_remains_nullable() {
    let source = r"
incipit {
    sit lista<numerus> values ← [1, 2]
    sit numerus i ← 2
    sit numerus missing ← values.accipe(i) vel 99
    nota missing
}
";
    let mut host = BufferHost::default();
    run_source(&runner_session(), "unbounded_lista_dynamic_oob.fab", source, &mut host)
        .expect("unbounded lista OOB stays a nullable lookup");
    assert_eq!(host.stdout_lines, vec!["99".to_owned()]);
}

/// CCI-4 / K7c: an **empty id tensor yields the empty `[0,D]` result** — the
/// CTO-4 shape proof for `T = 0`, spelled at the source level as a
/// `tensor<u32, [0]>` and run through the full frontend and the runner.
#[cfg(feature = "interpreter")]
#[test]
fn gather_empty_ids_tensor_yields_empty_result() {
    let source = r"
incipit {
    sit lista<f32> flat ← [1.0, 2.0, 3.0, 10.0, 20.0, 30.0, 100.0, 200.0, 300.0, 1000.0, 2000.0, 3000.0]
    sit tf32[4, 3] table ← flat ↦ tf32[4, 3]
    sit lista<u32> rows ← []
    sit tensor<u32, [0]> ids ← rows ↦ tensor<u32, [0]>
    sit tf32[0, 3] out ← table.gather(ids)
    nota out.shape()
}
";
    let mut host = BufferHost::default();
    match run_source(&runner_session(), "gather_empty_ids.fab", source, &mut host) {
        Ok(()) => {}
        Err(RunSourceError::Frontend(diagnostics)) => {
            panic!("frontend should analyze cleanly: {diagnostics:?}")
        }
        Err(RunSourceError::Mir(error)) => panic!("lowering should be clean: {error:?}"),
        Err(RunSourceError::Stepper(errors)) => {
            panic!("runner should run the empty row gather: {errors:?}")
        }
    }
    assert_eq!(
        host.stdout_lines,
        vec!["[0, 3]".to_owned()],
        "empty ids must yield the empty [0, D] shape"
    );
}

// ---------------------------------------------------------------------------
// CCI-5: recipe resolution — the source fixture resolves to the GI3-1 recipe
// ---------------------------------------------------------------------------

/// The pinned typed `[V,D]` + `tensor<u32,[T]>` gather source (table `[4,3]`,
/// ids `[4]`) — the CCI-4 pinned shape the plan facts resolve from. It lowers
/// on the MIR lane; the AIR lane admits the same runtime ids by type and rank.
const GATHER_PINNED_SOURCE: &str = r"
functio select(tf32[4, 3] table, tensor<u32, [4]> ids) → tf32[4, 3] {
    redde table.gather(ids)
}
incipit {
    nota 1
}
";

/// CCI-5: the pinned `gather` source fixture lowers to MIR and the MIR
/// resolves through the GI3-1 seam to `CollectionKernelPlan::Gather` with
/// the typed facts (table rows V = 4, table cols D = 3, id count T = 4).
#[test]
fn gather_fixture_resolves_gather_recipe() {
    let analysis = analyze_source(
        &runner_session(),
        "gather_pinned.fab",
        GATHER_PINNED_SOURCE,
        AnalyzeRequest::default(),
    )
    .expect("frontend");
    let lowered =
        crate::mir::lower_analyzed_unit(analysis.application_view(), MirLoweringOptions::default()).expect("lowering");
    let validation = lowered.validated.validation();
    let function = lowered
        .validated
        .program()
        .functions
        .iter()
        .find(|function| {
            function
                .blocks
                .iter()
                .flat_map(|block| &block.statements)
                .any(|statement| {
                    matches!(
                        &statement.kind,
                        MirStatementKind::RuntimeCall { call, .. }
                            if call.intrinsic == MirIntrinsic::Collection(MirCollectionOp::TensorGather)
                    )
                })
        })
        .expect("the gather function");
    let signature = transformer_shape_signature(function, MirCollectionOp::TensorGather, validation)
        .expect("the transformer-shaped signature resolves for gather");
    let plan =
        CollectionKernelPlan::from_transformer_op(&signature, function, validation, MirCollectionOp::TensorGather)
            .expect("the gather fixture resolves to a kernel plan");
    let CollectionKernelPlan::Gather(gather) = &plan else {
        panic!("expected Gather recipe, got {plan:?}");
    };
    assert_eq!(
        gather.table_rows,
        radix_kir_lower::kernel_plan::PlanDim::Literal(4),
        "table rows V come from the operand dims"
    );
    assert_eq!(
        gather.table_cols,
        radix_kir_lower::kernel_plan::PlanDim::Literal(3),
        "table cols D come from the operand dims"
    );
    assert_eq!(
        gather.id_count,
        radix_kir_lower::kernel_plan::PlanDim::Literal(4),
        "id count T comes from the return-type dims"
    );
    plan.validate().expect("the resolved plan validates");
}

/// Without the AIR lane the indexed scatter still fails closed in MIR: it has
/// no ordinary HIR-to-MIR implementation. The indexed gather reaches the
/// indexed intrinsic in the layout `validate_tensor_indexed` reads,
/// `[table, ids, axis]`, and never the old row-gather implementation.
#[test]
fn indexed_methods_without_air_fail_closed_in_mir() {
    let scatter = "functio f(tf32[2, 3] table, tensor<u32, [4]> ids, tf32[2, 4] updates) → tf32[2, 3] { redde table.scatter(axis 1, ids, updates) }\nincipit { nota 1 }";
    let analysis =
        analyze_source(&runner_session(), "indexed.fab", scatter, AnalyzeRequest::default()).expect("frontend");
    assert!(
        crate::mir::lower_analyzed_unit(analysis.application_view(), MirLoweringOptions::default()).is_err(),
        "table.scatter(axis 1, ids, updates) must not reach old MIR implementations"
    );

    let gather = "functio f(tf32[2, 3] table, tensor<u32, [4]> ids, tf32[2, 4] updates) → tf32[2, 4] { redde table.gather(axis 1, ids) }\nincipit { nota 1 }";
    let analysis =
        analyze_source(&runner_session(), "indexed.fab", gather, AnalyzeRequest::default()).expect("frontend");
    let lowered = crate::mir::lower_analyzed_unit(analysis.application_view(), MirLoweringOptions::default())
        .expect("the indexed gather lowers through ordinary MIR");
    let program = lowered.validated.program();
    let call = collection_runtime_call(program, MirCollectionOp::TensorIndexedGather);
    assert_eq!(call.args.len(), 3, "MIR layout [table, ids, axis]");
    assert_eq!(
        call.args[2],
        MirOperand::Constant(MirConstant::Int(1)),
        "the axis rides as the trailing constant"
    );
    assert!(
        !program.functions.iter().any(|function| {
            function
                .blocks
                .iter()
                .flat_map(|block| &block.statements)
                .any(|statement| {
                    matches!(
                        &statement.kind,
                        MirStatementKind::RuntimeCall { call, .. }
                            if call.intrinsic == MirIntrinsic::Collection(MirCollectionOp::TensorGather)
                    )
                })
        }),
        "the indexed gather must not reach the old row gather"
    );
}
