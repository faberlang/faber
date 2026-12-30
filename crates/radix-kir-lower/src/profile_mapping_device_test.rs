//! End-to-end bounded ordinal-table mapping tests:
//! source -> semantic -> HIR mapping edit -> MIR (device) -> KIR ->
//! validate + KIR text/structure inspection + `radix_kir_oracle` +
//! `radix_kir_clif` CPU execution vs `radix_types::space_mapping_point`.

use crate::device_program::{
    DeviceProgramBuildOptions, DeviceProgramLifetime, build_device_program_with_emissions,
};
use radix_hir::{
    DefId, HirCallArg, HirExpression, HirExpressionKind, HirId, HirItemKind, HirLocal,
    HirLocalSize, HirStatement, HirStatementKind, LibraryRegistry,
};
use radix_kir::ir::{ArithOp, Expr, Stmt};
use radix_kir::param::Param;
use radix_kir::{Determinism, Program, ScalarType, Target, Type as KirType};
use radix_kir_oracle::{Buffer as OracleBuffer, Memory, Value};
use radix_lexer::{Interner, Span, Symbol};
use radix_mir_lower::lower::{MirLoweringOptions, lower_analyzed_unit};
use radix_runtime_contract::display_tokens::DisplayTokens;
use radix_semantic::analyzed_application::{AnalysisStamp, AnalyzedModuleApplicationView};
use radix_semantic::capability::FunctionProvenanceTable;
use radix_semantic::locale::{LocalePack, workspace_locale_pack_path};
use radix_semantic::{
    FunctionFactTable, PassConfig, QualifiedIdentityTable, ResolvedUseIndex, SemanticResult,
};
use radix_types::space::{
    SpaceAxisDomain, SpaceAxisSpec, SpaceAxisValue, SpaceDomainSpec, SpaceMappingSpec,
    SpacePredicateExpr,
};
use radix_types::space_count::SpaceCount;
use radix_types::space_mapping_point::output_ordinal;
use radix_types::{IndexExpr, NumericWidth, Primitive, SpaceRef, Type};

#[derive(Clone, Copy)]
enum KernelOp {
    /// `let point<Map> f = Map[ord]; out[lane] = f(Dom[key]).v`
    LookupAndApply,
    /// `let point<Map> f = Map[ord]; out[lane] = Map.ordinal(f)`
    LookupAndSpaceOrdinal,
    /// `let point<Map> f = Map[ord]; out[lane] = f.ordinal()`
    LookupAndPointOrdinal,
    /// `let point<Map> f = Map[ord]; out[lane] = 0` (lookup bounds check only)
    LookupOnly,
}

#[derive(Debug, Default)]
struct KirInspection {
    exprs: usize,
    shr_ops: usize,
    shl_ops: usize,
    band_ops: usize,
    div_ops: usize,
    rem_ops: usize,
    faults: usize,
    decimal128_vars: usize,
    host_calls: usize,
    max_const_shift: Option<u64>,
}

fn visit_stmts(block: &[Stmt], f: &mut impl FnMut(&Stmt)) {
    for stmt in block {
        f(stmt);
        match stmt {
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                visit_stmts(then_block, f);
                visit_stmts(else_block, f);
            }
            Stmt::For { body, .. } | Stmt::Loop { body } => visit_stmts(body, f),
            _ => {}
        }
    }
}

fn inspect_kir_program(program: &Program) -> KirInspection {
    let mut stats = KirInspection::default();
    for stage in &program.stages {
        let Some(kernel) = stage.kernel() else {
            continue;
        };
        visit_stmts(&kernel.body, &mut |stmt| match stmt {
            Stmt::Fault(_) => stats.faults += 1,
            Stmt::Var {
                ty: KirType::Decimal128,
                ..
            } => stats.decimal128_vars += 1,
            _ => {}
        });
        radix_kir::for_each_expr_in_block(&kernel.body, &mut |expr| {
            stats.exprs += 1;
            match expr {
                Expr::Arith(ArithOp::Shr, _, rhs) => {
                    stats.shr_ops += 1;
                    if let Expr::Const(radix_kir::ir::Constant::Int { value, .. }) = rhs.as_ref()
                        && let Ok(shift) = u64::try_from(*value)
                    {
                        stats.max_const_shift =
                            Some(stats.max_const_shift.map_or(shift, |prev| prev.max(shift)));
                    }
                }
                Expr::Arith(ArithOp::Shl | ArithOp::WrapShl, _, rhs) => {
                    stats.shl_ops += 1;
                    if let Expr::Const(radix_kir::ir::Constant::Int { value, .. }) = rhs.as_ref()
                        && let Ok(shift) = u64::try_from(*value)
                    {
                        stats.max_const_shift =
                            Some(stats.max_const_shift.map_or(shift, |prev| prev.max(shift)));
                    }
                }
                Expr::Arith(ArithOp::BitAnd, _, _) => stats.band_ops += 1,
                Expr::Arith(ArithOp::Div, _, _) => stats.div_ops += 1,
                Expr::Arith(ArithOp::Rem, _, _) => stats.rem_ops += 1,
                Expr::Math { func, .. } => {
                    let name = format!("{func:?}");
                    if name.contains("Inf") || name.contains("Magnus") {
                        stats.host_calls += 1;
                    }
                }
                _ => {}
            }
        });
    }
    stats
}

fn find_space_id(analysis: &SemanticResult, interner: &Interner, name: &str) -> DefId {
    let symbol = interner
        .lookup(name)
        .unwrap_or_else(|| panic!("missing symbol {name}"));
    analysis
        .hir
        .as_ref()
        .expect("HIR")
        .items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Space(space) if space.name == symbol => Some(item.def_id),
            _ => None,
        })
        .unwrap_or_else(|| panic!("missing space {name}"))
}

fn set_single_axis_range(
    analysis: &mut SemanticResult,
    interner: &Interner,
    space_name: &str,
    axis_name: &str,
    count: u128,
) -> DefId {
    let id = find_space_id(analysis, interner, space_name);
    let axis_sym = interner.lookup(axis_name).expect("axis symbol");
    let u64_ty = analysis
        .types
        .find_sized_numeric(Primitive::Int, NumericWidth::U64)
        .unwrap_or_else(|| analysis.types.primitive(Primitive::Unsigned));
    let extent = if let Ok(v) = u64::try_from(count) {
        analysis.types.intern_index(IndexExpr::Literal(v))
    } else {
        // Represent 2^64 cleanly via exact `Scale { base: 2^63, factor: 2 }`
        // so `radix_types::space_mapping::member_count` computes `1u128 << 64`.
        let half = analysis.types.intern_index(IndexExpr::Literal(1_u64 << 63));
        analysis.types.intern_index(IndexExpr::Scale {
            base: half,
            factor: 2,
        })
    };
    let axis = SpaceAxisSpec {
        def_id: DefId(id.0 + 10_000),
        origin: None,
        name: axis_sym,
        order: 0,
        ty: u64_ty,
        domain: SpaceAxisDomain::IntRange {
            start: SpaceAxisValue::Int(0),
            end: SpaceAxisValue::Int(count as i128),
            inclusive: false,
            step: 1,
        },
        extent,
        requires_runtime_uniqueness_check: false,
    };
    analysis.types.register_space_domain(
        id,
        SpaceDomainSpec {
            space_def_id: id,
            type_param_names: vec![],
            axes: vec![axis],
            methods: vec![],
            predicate: SpacePredicateExpr::Value(SpaceAxisValue::Bool(true)),
        },
    );
    id
}

fn find_local_by_name(statements: &[HirStatement], sym: Symbol) -> DefId {
    for stmt in statements {
        if let HirStatementKind::Local(local) = &stmt.kind
            && local.name == sym
        {
            return local.def_id;
        }
    }
    panic!("missing local");
}

fn build_and_lower_mapping_kernel(
    dom_count: u128,
    cod_count: u128,
    batch_len: usize,
    op: KernelOp,
    signed_ord: bool,
) -> Result<(Program, KirInspection), String> {
    let ord_ty_name = if signed_ord { "i64" } else { "u64" };
    let source = format!(
        r"@ public
kernel eval_mapping(
    ref tensor<{ord_ty_name}, [{batch_len}]> ords,
    ref tensor<u64, [{batch_len}]> keys,
    mut tensor<u64, [{batch_len}]> out
) → void {{
    for from ords at [lane] thread lane let ord {{
        let u64 key ← keys[[lane]]
        let u64 out_val ← key
        out[[lane]] ← out_val
    }}
}}

space Dom {{ axis u64 i ∈ 0 ‥ 2 }}
space Cod {{ axis u64 v ∈ 0 ‥ 2 }}
space Map {{ axis u64 x ∈ 0 ‥ 2 }}

@ public
fn host_call() → void {{
    let tensor<{ord_ty_name}, [{batch_len}]> ords ← t{ord_ty_name}[{batch_len}] {{}}
    let tensor<u64, [{batch_len}]> keys ← tu64[{batch_len}] {{}}
    mut tensor<u64, [{batch_len}]> out ← tu64[{batch_len}] {{}}
    eval_mapping(ref ords, ref keys, mut out)
}}
"
    );
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path("en")).expect("locale");
    let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(&source, &pack));
    assert!(parsed.errors.is_empty(), "parse: {:?}", parsed.errors);
    let mut config = PassConfig::for_target(radix_target::Target::MirClif);
    config.locale_pack = Some(pack);
    let mut analysis = radix_semantic::analyze(
        parsed.program.as_ref().expect("parsed program"),
        &config,
        &mut parsed.interner,
    );
    assert!(analysis.success(), "semantic: {:?}", analysis.diagnostics);

    let dom_id = set_single_axis_range(&mut analysis, &parsed.interner, "Dom", "i", dom_count);
    let cod_id = set_single_axis_range(&mut analysis, &parsed.interner, "Cod", "v", cod_count);
    let map_id = find_space_id(&analysis, &parsed.interner, "Map");
    analysis.types.register_space_mapping(
        map_id,
        SpaceMappingSpec {
            type_param_names: vec![],
            domain: SpaceRef::Named(dom_id),
            codomain: SpaceRef::Named(cod_id),
            alias: None,
        },
    );

    let dom_space_ty = analysis.types.intern(Type::Space(dom_id));
    let map_space_ty = analysis.types.intern(Type::Space(map_id));
    let dom_point_ty = analysis.types.intern(Type::Point(SpaceRef::Named(dom_id)));
    let cod_point_ty = analysis.types.intern(Type::Point(SpaceRef::Named(cod_id)));
    let map_point_ty = analysis.types.intern(Type::Point(SpaceRef::Named(map_id)));
    let u64_ty = analysis
        .types
        .find_sized_numeric(Primitive::Int, NumericWidth::U64)
        .unwrap_or_else(|| analysis.types.primitive(Primitive::Unsigned));
    let ord_ty = if signed_ord {
        analysis
            .types
            .find_sized_numeric(Primitive::Int, NumericWidth::I64)
            .unwrap_or_else(|| analysis.types.primitive(Primitive::Int))
    } else {
        u64_ty
    };
    let ord_sym = parsed.interner.lookup("ord").expect("ord");
    let key_sym = parsed.interner.lookup("key").expect("key");
    let out_val_sym = parsed.interner.lookup("out_val").expect("out_val");
    let v_sym = parsed.interner.lookup("v").expect("v");
    let f_sym = parsed.interner.intern("f");
    let ordinalis_sym = parsed.interner.intern("ordinalis");
    let span = Span::default();
    let mut next_id = 900_000_u32;
    let mut fresh = || {
        let id = HirId(next_id);
        next_id += 1;
        id
    };

    let hir = analysis.hir.as_mut().expect("HIR");
    let kernel_item = hir
        .items
        .iter_mut()
        .find(|item| matches!(&item.kind, HirItemKind::Function(f) if parsed.interner.resolve(f.name) == "eval_mapping"))
        .expect("eval_mapping");
    let HirItemKind::Function(func) = &mut kernel_item.kind else {
        unreachable!();
    };
    let body = func.body.as_mut().expect("kernel body");
    let for_expr = match &mut body.statements[0].kind {
        HirStatementKind::Expr(expr) => expr,
        other => panic!("expected for expr, got {other:?}"),
    };
    let HirExpressionKind::For {
        binding: ord_def,
        body: loop_body,
        ..
    } = &mut for_expr.kind
    else {
        panic!("expected For, got {:?}", for_expr.kind);
    };
    let ord_def = *ord_def;
    let key_def = find_local_by_name(&loop_body.statements, key_sym);
    let f_def = DefId(999_999);
    let _ = ord_sym;

    let map_lookup_expr = HirExpression {
        id: fresh(),
        kind: HirExpressionKind::Index(
            Box::new(HirExpression {
                id: fresh(),
                kind: HirExpressionKind::Path(map_id),
                ty: Some(map_space_ty),
                span,
            }),
            Box::new(HirExpression {
                id: fresh(),
                kind: HirExpressionKind::Path(ord_def),
                ty: Some(ord_ty),
                span,
            }),
        ),
        ty: Some(map_point_ty),
        span,
    };
    let let_f = HirStatement {
        id: fresh(),
        kind: HirStatementKind::Local(HirLocal {
            def_id: f_def,
            name: f_sym,
            ty: Some(map_point_ty),
            init: Some(map_lookup_expr),
            mutable: false,
            is_await: false,
            runtime_provided: false,
            await_store: None,
            size: HirLocalSize::None,
        }),
        span,
    };
    let out_val_init = match op {
        KernelOp::LookupAndApply => {
            let dom_lookup = HirExpression {
                id: fresh(),
                kind: HirExpressionKind::Index(
                    Box::new(HirExpression {
                        id: fresh(),
                        kind: HirExpressionKind::Path(dom_id),
                        ty: Some(dom_space_ty),
                        span,
                    }),
                    Box::new(HirExpression {
                        id: fresh(),
                        kind: HirExpressionKind::Path(key_def),
                        ty: Some(u64_ty),
                        span,
                    }),
                ),
                ty: Some(dom_point_ty),
                span,
            };
            let call_expr = HirExpression {
                id: fresh(),
                kind: HirExpressionKind::Call(
                    Box::new(HirExpression {
                        id: fresh(),
                        kind: HirExpressionKind::Path(f_def),
                        ty: Some(map_point_ty),
                        span,
                    }),
                    vec![],
                    vec![HirCallArg {
                        name: None,
                        spread: false,
                        marker: None,
                        expr: dom_lookup,
                        span,
                    }],
                    None,
                ),
                ty: Some(cod_point_ty),
                span,
            };
            HirExpression {
                id: fresh(),
                kind: HirExpressionKind::Field(Box::new(call_expr), v_sym),
                ty: Some(u64_ty),
                span,
            }
        }
        KernelOp::LookupAndSpaceOrdinal => HirExpression {
            id: fresh(),
            kind: HirExpressionKind::MethodCall(
                Box::new(HirExpression {
                    id: fresh(),
                    kind: HirExpressionKind::Path(map_id),
                    ty: Some(map_space_ty),
                    span,
                }),
                ordinalis_sym,
                vec![],
                vec![HirCallArg {
                    name: None,
                    spread: false,
                    marker: None,
                    expr: HirExpression {
                        id: fresh(),
                        kind: HirExpressionKind::Path(f_def),
                        ty: Some(map_point_ty),
                        span,
                    },
                    span,
                }],
                None,
            ),
            ty: Some(u64_ty),
            span,
        },
        KernelOp::LookupAndPointOrdinal => HirExpression {
            id: fresh(),
            kind: HirExpressionKind::MethodCall(
                Box::new(HirExpression {
                    id: fresh(),
                    kind: HirExpressionKind::Path(f_def),
                    ty: Some(map_point_ty),
                    span,
                }),
                ordinalis_sym,
                vec![],
                vec![],
                None,
            ),
            ty: Some(u64_ty),
            span,
        },
        KernelOp::LookupOnly => HirExpression {
            id: fresh(),
            kind: HirExpressionKind::Literal(radix_hir::HirLiteral::Int(0)),
            ty: Some(u64_ty),
            span,
        },
    };
    let out_stmt = loop_body
        .statements
        .iter_mut()
        .find(|stmt| matches!(&stmt.kind, HirStatementKind::Local(local) if local.name == out_val_sym))
        .expect("out_val stmt");
    if let HirStatementKind::Local(local) = &mut out_stmt.kind {
        local.init = Some(out_val_init);
    }
    let out_idx = loop_body
        .statements
        .iter()
        .position(|stmt| matches!(&stmt.kind, HirStatementKind::Local(local) if local.name == out_val_sym))
        .expect("out_val idx");
    loop_body.statements.insert(out_idx, let_f);

    let libraries = LibraryRegistry::default();
    let view = AnalyzedModuleApplicationView {
        stamp: AnalysisStamp::from_persisted(1),
        hir: analysis.hir.as_ref().expect("analyzed HIR"),
        types: &analysis.types,
        shape_obligations: &analysis.shape_obligations,
        kernel_requirements: &analysis.kernel_requirements,
        kernel_eligibility: &analysis.kernel_eligibility,
        tensor_edge_policies: &analysis.tensor_edge_policies,
        resolver: &analysis.resolver,
        annotation_contracts: &analysis.annotation_contracts,
        libraries: &libraries,
        function_facts: &FunctionFactTable::default(),
        resolved_uses: &ResolvedUseIndex::default(),
        qualified_identities: &QualifiedIdentityTable::default(),
        package_import_identities: None,
        provenance: &FunctionProvenanceTable::default(),
        radix_lanes: &analysis.radix_lanes,
        gpu_builtins: &analysis.gpu_builtins,
        cli_program: None,
        display_tokens: &DisplayTokens::latin(),
        interner: &parsed.interner,
    };
    let lowered = lower_analyzed_unit(
        view,
        MirLoweringOptions {
            kernel_lowering: radix_mir_lower::lower::KernelLowering::Device,
            ..MirLoweringOptions::default()
        },
    )
    .map_err(|errors| {
        errors
            .into_iter()
            .map(|e| format!("{}: {}", e.issue, e.message))
            .collect::<Vec<_>>()
            .join("; ")
    })?;

    let (device, _, emissions) = build_device_program_with_emissions(
        &lowered.validated,
        &lowered.interner,
        &lowered.companions,
        None,
        DeviceProgramLifetime::SingleRun,
        &lowered.device_function_metadata,
        &DeviceProgramBuildOptions::default(),
        None,
    )
    .map_err(|e| format!("device program: {e:?}"))?;
    assert_eq!(device.kernels.len(), 1);

    let target = Target::cranelift();
    let programs = crate::profile::lower_kernel(
        &lowered.validated,
        &lowered.device_function_metadata,
        &device.kernels[0],
        &emissions[0],
        &target,
        Determinism::Bounded,
    )
    .map_err(|e| format!("KIR lower: {e}"))?;
    assert_eq!(programs.len(), 1);
    let program = programs.into_iter().next().unwrap();
    radix_kir::validate(&program, &target).expect("KIR validates for Cranelift");
    let stats = inspect_kir_program(&program);
    assert_eq!(
        stats.host_calls, 0,
        "emitted KIR must not call high-precision host FFI: {stats:?}"
    );
    assert_eq!(
        stats.decimal128_vars, 0,
        "emitted KIR must not carry Decimal128/inf vars: {stats:?}"
    );
    if let Some(shift) = stats.max_const_shift {
        assert!(shift < 64, "constant shift {shift} overflows u64");
    }
    Ok((program, stats))
}

fn run_on_oracle_and_clif(
    program: &Program,
    ords: &[u64],
    keys: &[u64],
    signed_ord: bool,
) -> (Option<radix_kir_oracle::FaultReport>, Vec<u64>, u32) {
    assert_eq!(ords.len(), keys.len());
    let n = ords.len();
    let buffers: Vec<String> = program.stages[0]
        .params()
        .iter()
        .filter_map(|p| match p {
            Param::Buffer { name, .. } => Some(name.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(buffers.len(), 3, "expected ords, keys, out buffers");

    let u64_bytes = |vals: &[u64]| -> OracleBuffer {
        let mut bytes = Vec::with_capacity(vals.len() * 8);
        for v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        OracleBuffer::from_bytes(ScalarType::U64, bytes)
    };
    let ord_buf = if signed_ord {
        let mut b = OracleBuffer::zeroed(ScalarType::I64, n);
        for (i, v) in ords.iter().enumerate() {
            b.write(
                i as i128,
                &Value::Int(i128::from(*v as i64)),
                radix_kir::ir::StorePolicy::Plain,
            )
            .unwrap();
        }
        b
    } else {
        u64_bytes(ords)
    };
    let mut memory = Memory::new()
        .with_buffer(&buffers[0], ord_buf)
        .with_buffer(&buffers[1], u64_bytes(keys))
        .with_buffer(&buffers[2], OracleBuffer::zeroed(ScalarType::U64, n))
        .with_extent(&buffers[0], 0, n as u64)
        .with_extent(&buffers[1], 0, n as u64)
        .with_extent(&buffers[2], 0, n as u64);
    let oracle_run = radix_kir_oracle::run(program, &mut memory).expect("oracle executes");
    let oracle_out: Vec<u64> = (0..n)
        .map(
            |i| match memory.buffer(&buffers[2]).unwrap().read(i as i128).unwrap() {
                Value::Int(v) => v as u64,
                other => panic!("unexpected oracle output {other:?}"),
            },
        )
        .collect();

    let stage = radix_kir_clif::kir::compile_lane_stage(program, &Target::cranelift(), 0)
        .expect("radix_kir_clif compiles stage");
    let mut clif_out = vec![0_u64; n];
    let rows = [
        radix_kir_clif::PackedArgRepr {
            read: ords.as_ptr().cast(),
            scratch: std::ptr::null_mut(),
            len: std::mem::size_of_val(ords),
            element: std::mem::size_of::<u64>() as u32,
        },
        radix_kir_clif::PackedArgRepr {
            read: keys.as_ptr().cast(),
            scratch: std::ptr::null_mut(),
            len: std::mem::size_of_val(keys),
            element: std::mem::size_of::<u64>() as u32,
        },
        radix_kir_clif::PackedArgRepr {
            read: clif_out.as_ptr().cast(),
            scratch: clif_out.as_mut_ptr().cast(),
            len: std::mem::size_of_val(clif_out.as_slice()),
            element: std::mem::size_of::<u64>() as u32,
        },
    ];
    let mut status = [u32::MAX; 4];
    unsafe { (stage.entry())(0, n as u64, rows.as_ptr(), rows.len(), status.as_mut_ptr()) };
    let status_kind = status[radix_kir_clif::abi::STATUS_KIND];
    if oracle_run.fault.is_none() {
        assert_eq!(
            status_kind,
            radix_kir_clif::abi::STATUS_OK,
            "CLIF faulted when oracle succeeded: status={status:?}"
        );
        assert_eq!(clif_out, oracle_out, "CLIF vs oracle output mismatch");
    } else {
        assert_ne!(
            status_kind,
            radix_kir_clif::abi::STATUS_OK,
            "CLIF succeeded when oracle faulted: {:?}",
            oracle_run.fault
        );
    }
    (oracle_run.fault, oracle_out, status_kind)
}

fn host_expected(dom: u128, cod: u128, ord: u64, key: u64) -> u64 {
    output_ordinal(
        &SpaceCount::from(dom),
        &SpaceCount::from(cod),
        &SpaceCount::from(u128::from(ord)),
        &SpaceCount::from(u128::from(key)),
    )
    .expect("host oracle")
    .to_u128()
    .expect("fits u128") as u64
}

#[test]
fn device_mapping_exhaustive_boolean_tables_match_host_oracle_on_cpu_kir() {
    let mut ords = Vec::new();
    let mut keys = Vec::new();
    let mut expected = Vec::new();
    for ord in 0_u64..4 {
        for key in 0_u64..2 {
            ords.push(ord);
            keys.push(key);
            expected.push(host_expected(2, 2, ord, key));
        }
    }
    let (program, stats) =
        build_and_lower_mapping_kernel(2, 2, ords.len(), KernelOp::LookupAndApply, false)
            .expect("Bit->Bit lowers");
    eprintln!("KIR Bit->Bit apply: {stats:?}");
    let (fault, actual, _) = run_on_oracle_and_clif(&program, &ords, &keys, false);
    assert_eq!(fault, None);
    assert_eq!(actual, expected);

    // Ordinal recovery via both `Map.ordinal(f)` and `f.ordinal()`.
    for op in [
        KernelOp::LookupAndSpaceOrdinal,
        KernelOp::LookupAndPointOrdinal,
    ] {
        let (program, inv_stats) =
            build_and_lower_mapping_kernel(2, 2, 4, op, false).expect("Bit->Bit ordinal lowers");
        eprintln!("KIR Bit->Bit ordinal: {inv_stats:?}");
        let (fault, actual, _) =
            run_on_oracle_and_clif(&program, &[0, 1, 2, 3], &[0, 0, 0, 0], false);
        assert_eq!(fault, None);
        assert_eq!(actual, vec![0, 1, 2, 3]);
    }

    // Out-of-bounds ordinal and invalid input fault cleanly on both oracle and CLIF.
    let (oob_prog, _) =
        build_and_lower_mapping_kernel(2, 2, 1, KernelOp::LookupAndApply, false).unwrap();
    let (fault, _, _) = run_on_oracle_and_clif(&oob_prog, &[4], &[0], false);
    assert!(fault.is_some(), "ordinal 4 must fault for Bit->Bit");
    let (fault, _, _) = run_on_oracle_and_clif(&oob_prog, &[0], &[2], false);
    assert!(fault.is_some(), "input 2 must fault for Bit->Bit");

    // Negative signed ordinal traps cleanly.
    let (neg_prog, _) =
        build_and_lower_mapping_kernel(2, 2, 1, KernelOp::LookupAndApply, true).unwrap();
    let (fault, _, _) = run_on_oracle_and_clif(&neg_prog, &[(-1_i64) as u64], &[0], true);
    assert!(fault.is_some(), "negative ordinal must fault");
}

#[test]
fn device_mapping_exhaustive_eight_input_binary_tables_match_host_oracle_on_cpu_kir() {
    let mut ords = Vec::with_capacity(256 * 8);
    let mut keys = Vec::with_capacity(256 * 8);
    let mut expected = Vec::with_capacity(256 * 8);
    for ord in 0_u64..256 {
        for key in 0_u64..8 {
            ords.push(ord);
            keys.push(key);
            expected.push(host_expected(8, 2, ord, key));
        }
    }
    let (program, stats) =
        build_and_lower_mapping_kernel(8, 2, ords.len(), KernelOp::LookupAndApply, false)
            .expect("Cell8->Bit lowers");
    eprintln!("KIR Cell8->Bit apply (256x8=2048): {stats:?}");
    assert!(stats.shr_ops >= 1 && stats.band_ops >= 1 && stats.div_ops == 0);
    let (fault, actual, _) = run_on_oracle_and_clif(&program, &ords, &keys, false);
    assert_eq!(fault, None);
    assert_eq!(actual, expected);

    // Invalid ordinal (256) and invalid input (8) trap cleanly.
    let (oob_prog, _) =
        build_and_lower_mapping_kernel(8, 2, 1, KernelOp::LookupAndApply, false).unwrap();
    let (fault, _, _) = run_on_oracle_and_clif(&oob_prog, &[256], &[0], false);
    assert!(fault.is_some(), "ordinal 256 must fault for Cell8->Bit");
    let (fault, _, _) = run_on_oracle_and_clif(&oob_prog, &[255], &[8], false);
    assert!(fault.is_some(), "input 8 must fault for Cell8->Bit");
}

#[test]
fn device_mapping_non_power_of_two_and_u64_boundaries_match_host_oracle() {
    // Non-power-of-two: 3^4 = 81 (u8), exhaustive 81 x 4 = 324 cases.
    let mut ords = Vec::with_capacity(81 * 4);
    let mut keys = Vec::with_capacity(81 * 4);
    let mut expected = Vec::with_capacity(81 * 4);
    for ord in 0_u64..81 {
        for key in 0_u64..4 {
            ords.push(ord);
            keys.push(key);
            expected.push(host_expected(4, 3, ord, key));
        }
    }
    let (program, stats) =
        build_and_lower_mapping_kernel(4, 3, ords.len(), KernelOp::LookupAndApply, false)
            .expect("radix-3 lowers");
    eprintln!("KIR radix-3 (81x4=324): {stats:?}");
    assert!(stats.div_ops >= 1 && stats.rem_ops >= 1);
    let (fault, actual, _) = run_on_oracle_and_clif(&program, &ords, &keys, false);
    assert_eq!(fault, None);
    assert_eq!(actual, expected);

    // 64-input binary table (cardinality = 2^64, u64 carrier, high bits, max shift = 63).
    let samples: Vec<(u64, u64)> = [0_u64, 1, 1_u64 << 63, 0xDEAD_BEEF_CAFE_BABE, u64::MAX]
        .into_iter()
        .flat_map(|ord| {
            [0_u64, 1, 31, 32, 62, 63]
                .into_iter()
                .map(move |k| (ord, k))
        })
        .collect();
    let u64_ords: Vec<u64> = samples.iter().map(|(o, _)| *o).collect();
    let u64_keys: Vec<u64> = samples.iter().map(|(_, k)| *k).collect();
    let u64_expected: Vec<u64> = samples
        .iter()
        .map(|(o, k)| host_expected(64, 2, *o, *k))
        .collect();
    let (u64_prog, u64_stats) =
        build_and_lower_mapping_kernel(64, 2, samples.len(), KernelOp::LookupAndApply, false)
            .expect("64-input binary table lowers");
    eprintln!("KIR 64-input binary (u64): {u64_stats:?}");
    let (fault, actual, _) = run_on_oracle_and_clif(&u64_prog, &u64_ords, &u64_keys, false);
    assert_eq!(fault, None);
    assert_eq!(actual, u64_expected);

    let (oob_u64, _) =
        build_and_lower_mapping_kernel(64, 2, 1, KernelOp::LookupAndApply, false).unwrap();
    let (fault, _, _) = run_on_oracle_and_clif(&oob_u64, &[u64::MAX], &[64], false);
    assert!(
        fault.is_some(),
        "input 64 must fault for 64-input binary table"
    );

    // Single-input wide u64 codomain (Direct strategy: no shift/div, checks ord < u64::MAX).
    let wide_ords = [0_u64, 1, 1_u64 << 63, u64::MAX - 1];
    let wide_keys = [0_u64; 4];
    let (wide_prog, wide_stats) =
        build_and_lower_mapping_kernel(1, u128::from(u64::MAX), 4, KernelOp::LookupAndApply, false)
            .expect("1-input u64::MAX codomain lowers");
    eprintln!("KIR 1-input u64::MAX Direct: {wide_stats:?}");
    assert_eq!(wide_stats.shr_ops, 0);
    assert_eq!(wide_stats.div_ops, 0);
    let (fault, actual, _) = run_on_oracle_and_clif(&wide_prog, &wide_ords, &wide_keys, false);
    assert_eq!(fault, None);
    assert_eq!(actual, wide_ords);
    let (oob_wide, _) =
        build_and_lower_mapping_kernel(1, u128::from(u64::MAX), 1, KernelOp::LookupAndApply, false)
            .unwrap();
    assert!(
        run_on_oracle_and_clif(&oob_wide, &[u64::MAX], &[0], false)
            .0
            .is_some(),
        "ord u64::MAX must fault when codomain count is u64::MAX"
    );
    assert!(
        run_on_oracle_and_clif(&oob_wide, &[42], &[1], false)
            .0
            .is_some(),
        "input 1 must fault for 1-input mapping"
    );

    // u16 and u32 carrier boundaries (16-input and 32-input binary tables).
    for bits in [16_u64, 32] {
        let max_ord = (1_u64 << bits) - 1;
        let test_ords = [0_u64, 1, 1_u64 << (bits - 1), max_ord];
        let test_keys = [bits - 1, bits - 1, 0, 0];
        let exp: Vec<u64> = test_ords
            .iter()
            .zip(test_keys)
            .map(|(o, k)| host_expected(u128::from(bits), 2, *o, k))
            .collect();
        let (prog, p_stats) =
            build_and_lower_mapping_kernel(u128::from(bits), 2, 4, KernelOp::LookupAndApply, false)
                .unwrap_or_else(|e| panic!("{bits}-input binary table failed: {e}"));
        eprintln!("KIR {bits}-input binary: {p_stats:?}");
        let (fault, actual, _) = run_on_oracle_and_clif(&prog, &test_ords, &test_keys, false);
        assert_eq!(fault, None);
        assert_eq!(actual, exp);
        let (oob, _) =
            build_and_lower_mapping_kernel(u128::from(bits), 2, 1, KernelOp::LookupAndApply, false)
                .unwrap();
        assert!(
            run_on_oracle_and_clif(&oob, &[max_ord + 1], &[0], false)
                .0
                .is_some()
        );
    }
}

#[test]
fn device_mapping_singleton_empty_and_oversized_behave_faithfully() {
    // Bit -> Unit (singleton codomain: ord 0 maps every valid input to 0).
    let (unit_prog, unit_stats) =
        build_and_lower_mapping_kernel(2, 1, 2, KernelOp::LookupAndApply, false)
            .expect("Bit->Unit lowers");
    eprintln!("KIR Bit->Unit singleton: {unit_stats:?}");
    let (fault, actual, _) = run_on_oracle_and_clif(&unit_prog, &[0, 0], &[0, 1], false);
    assert_eq!(fault, None);
    assert_eq!(actual, vec![0, 0]);
    let (unit_one, _) =
        build_and_lower_mapping_kernel(2, 1, 1, KernelOp::LookupAndApply, false).unwrap();
    assert!(
        run_on_oracle_and_clif(&unit_one, &[1], &[0], false)
            .0
            .is_some()
    );
    assert!(
        run_on_oracle_and_clif(&unit_one, &[0], &[2], false)
            .0
            .is_some()
    );

    // Empty -> Bit (singleton domain: ordinal 0 succeeds, ordinal 1 faults, apply refuses).
    let (empty_dom_ord, _) =
        build_and_lower_mapping_kernel(0, 2, 1, KernelOp::LookupAndPointOrdinal, false)
            .expect("Empty->Bit ordinal lowers");
    let (fault, actual, _) = run_on_oracle_and_clif(&empty_dom_ord, &[0], &[0], false);
    assert_eq!(fault, None);
    assert_eq!(actual, vec![0]);
    assert!(
        run_on_oracle_and_clif(&empty_dom_ord, &[1], &[0], false)
            .0
            .is_some()
    );
    let apply_err = build_and_lower_mapping_kernel(0, 2, 1, KernelOp::LookupAndApply, false)
        .expect_err("Empty->Bit apply must refuse");
    assert!(apply_err.contains("empty mapping domain"), "{apply_err}");

    // Bit -> Empty (empty mapping space: lookup faults, apply refuses).
    let (empty_cod_lookup, _) =
        build_and_lower_mapping_kernel(2, 0, 1, KernelOp::LookupOnly, false)
            .expect("Bit->Empty lookup lowers with trap");
    assert!(
        run_on_oracle_and_clif(&empty_cod_lookup, &[0], &[0], false)
            .0
            .is_some()
    );
    let empty_err = build_and_lower_mapping_kernel(2, 0, 1, KernelOp::LookupAndApply, false)
        .expect_err("Bit->Empty apply must refuse");
    assert!(empty_err.contains("empty mapping domain"), "{empty_err}");

    // Oversized 2^224 mapping remains explicitly refused with classification label.
    let oversized_err = build_and_lower_mapping_kernel(224, 2, 1, KernelOp::LookupAndApply, false)
        .expect_err("2^224 mapping must refuse");
    assert!(
        oversized_err.contains("function_space_device_lookup_not_yet")
            && oversized_err.contains("oversized mapping carrier"),
        "{oversized_err}"
    );
}
