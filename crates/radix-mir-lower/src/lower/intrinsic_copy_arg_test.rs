//! Regression tests verifying MIR lowering emits `MirIntrinsic::Duplicate`
//! (and never double-duplicates) for `copy`-marked intrinsic call arguments.

use super::*;
use radix_hir::{HirArgMarker, HirCallArg, HirId, HirLiteral, LibraryRegistry};
use radix_runtime_contract::display_tokens::DisplayTokens;
use radix_semantic::capability::FunctionProvenanceTable;
use radix_semantic::locale::{LocalePack, workspace_locale_pack_path};
use radix_semantic::{FunctionFactTable, PassConfig, QualifiedIdentityTable, ResolvedUseIndex};
use radix_target::Target;
use radix_types::AccessMarker;

fn lower_en(source: &str) -> MirProgram {
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path("en")).expect("load English locale pack");
    let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(source, &pack));
    assert!(parsed.errors.is_empty(), "parse failed: {:?}", parsed.errors);
    let program = parsed.program.as_ref().expect("parsed program");
    let mut config = PassConfig::for_target(Target::MirClif);
    config.locale_pack = Some(pack);
    let analysis = radix_semantic::analyze(program, &config, &mut parsed.interner);
    assert!(analysis.success(), "semantic analysis failed: {:?}", analysis.diagnostics);
    let hir = analysis.hir.as_ref().expect("analyzed HIR");
    let libraries = LibraryRegistry::default();
    let function_facts = FunctionFactTable::default();
    let resolved_uses = ResolvedUseIndex::default();
    let qualified_identities = QualifiedIdentityTable::default();
    let provenance = FunctionProvenanceTable::default();
    let display_tokens = DisplayTokens::latin();
    let view = AnalyzedModuleApplicationView {
        stamp: radix_semantic::analyzed_application::AnalysisStamp::from_persisted(1),
        hir,
        types: &analysis.types,
        shape_obligations: &analysis.shape_obligations,
        kernel_requirements: &analysis.kernel_requirements,
        kernel_eligibility: &analysis.kernel_eligibility,
        tensor_edge_policies: &analysis.tensor_edge_policies,
        resolver: &analysis.resolver,
        annotation_contracts: &analysis.annotation_contracts,
        libraries: &libraries,
        function_facts: &function_facts,
        resolved_uses: &resolved_uses,
        qualified_identities: &qualified_identities,
        package_import_identities: None,
        provenance: &provenance,
        radix_lanes: &analysis.radix_lanes,
        gpu_builtins: &analysis.gpu_builtins,
        cli_program: None,
        display_tokens: &display_tokens,
        interner: &parsed.interner,
    };
    lower_analyzed_unit(view, MirLoweringOptions::default())
        .unwrap_or_else(|errors| panic!("MIR lowering failed: {errors:?}"))
        .validated
        .program()
        .clone()
}

fn count_duplicates(function: &MirFunction) -> usize {
    function
        .blocks
        .iter()
        .flat_map(|block| &block.statements)
        .filter(|stmt| {
            matches!(
                &stmt.kind,
                MirStatementKind::RuntimeCall { call, .. }
                    if call.intrinsic == MirIntrinsic::Duplicate
            )
        })
        .count()
}

#[test]
fn collection_intrinsic_copy_args_emit_exactly_one_duplicate_each() {
    let cases = [
        (
            "list.append",
            "main {\n\
                mut list<signed> orig ← [1, 2]\n\
                mut list<list<signed>> dst ← []\n\
                dst.append(copy orig)\n\
            }\n",
        ),
        (
            "list.insert",
            "main {\n\
                mut list<signed> orig ← [1, 2]\n\
                mut list<list<signed>> dst ← []\n\
                dst.insert(0, copy orig) ⊥ pass\n\
            }\n",
        ),
        (
            "list.extend",
            "main {\n\
                mut list<list<signed>> rows ← [[1, 2]]\n\
                mut list<list<signed>> dst ← []\n\
                dst.extend(copy rows)\n\
            }\n",
        ),
        (
            "list.added",
            "main {\n\
                mut list<signed> orig ← [1, 2]\n\
                let list<list<signed>> dst ← []\n\
                let list<list<signed>> ? ← dst.added(copy orig)\n\
            }\n",
        ),
        (
            "queue.append",
            "main {\n\
                mut list<signed> orig ← [1, 2]\n\
                mut queue<list<signed>> q ← empty\n\
                q.append(copy orig)\n\
            }\n",
        ),
        (
            "stack.append",
            "main {\n\
                mut list<signed> orig ← [1, 2]\n\
                mut stack<list<signed>> s ← empty\n\
                s.append(copy orig)\n\
            }\n",
        ),
        (
            "heap.push",
            "main {\n\
                mut string orig ← \"hi\"\n\
                mut heap<string> h ← empty\n\
                h.push(copy orig)\n\
            }\n",
        ),
        (
            "map.put",
            "main {\n\
                mut list<signed> orig ← [1, 2]\n\
                mut map<string, list<signed>> m ← empty\n\
                m.put(\"k\", copy orig)\n\
            }\n",
        ),
    ];

    for (label, source) in cases {
        let program = lower_en(source);
        let entry = program
            .functions
            .iter()
            .find(|function| function.name.is_none())
            .expect("entry function");
        assert_eq!(
            count_duplicates(entry),
            1,
            "{label} should emit exactly one MirIntrinsic::Duplicate"
        );
    }
}

#[test]
fn direct_hir_call_arg_copy_marker_duplicates_across_collection_and_insert_lowering() {
    let mut types = TypeTable::new();
    let int = types.primitive(Primitive::Int);
    let inner_list = types.array(int);
    let outer_list = types.array(inner_list);
    let void = types.primitive(Primitive::Void);
    let span = Span::default();

    let mut builder = FunctionBuilder::new(&types);
    let entry = builder.fresh_block(span);
    builder.switch_to(entry);
    let dst_def = DefId(10);
    let src_def = DefId(11);
    let rows_def = DefId(12);
    builder.add_test_binding(dst_def, MirType::semantic(outer_list), true);
    builder.add_test_binding(src_def, MirType::semantic(inner_list), true);
    builder.add_test_binding(rows_def, MirType::semantic(outer_list), true);

    let copy_src = HirCallArg {
        name: None,
        spread: false,
        marker: Some(HirArgMarker::Copy),
        expr: HirExpression { id: HirId(1), kind: HirExpressionKind::Path(src_def), ty: Some(inner_list), span },
        span,
    };
    let lowered_append = builder
        .lower_collection_call_arg(MirCollectionOp::Append, 0, &copy_src)
        .expect("append copy arg lowers");
    assert!(matches!(lowered_append, MirOperand::Temp(_)));

    let dst_expr = HirExpression { id: HirId(2), kind: HirExpressionKind::Path(dst_def), ty: Some(outer_list), span };
    let index_arg = HirCallArg {
        name: None,
        spread: false,
        marker: None,
        expr: HirExpression { id: HirId(3), kind: HirExpressionKind::Literal(HirLiteral::Int(0)), ty: Some(int), span },
        span,
    };
    let call_expr = HirExpression { id: HirId(4), kind: HirExpressionKind::Empty, ty: Some(void), span };
    let _ = builder
        .lower_list_mutation(&dst_expr, &[index_arg, copy_src], &call_expr, true, None)
        .expect("insert copy arg lowers");

    let copy_rows = HirCallArg {
        name: None,
        spread: false,
        marker: Some(HirArgMarker::Copy),
        expr: HirExpression { id: HirId(5), kind: HirExpressionKind::Path(rows_def), ty: Some(outer_list), span },
        span,
    };
    let _ = builder
        .lower_extende(&dst_expr, &copy_rows, &call_expr)
        .expect("extend copy arg lowers");

    assert!(builder.errors.is_empty(), "{:?}", builder.errors);
    let duplicate_count = builder
        .blocks
        .iter()
        .flat_map(|block| &block.statements)
        .filter(|stmt| {
            matches!(
                &stmt.kind,
                MirStatementKind::RuntimeCall { call, .. }
                    if call.intrinsic == MirIntrinsic::Duplicate
            )
        })
        .count();
    assert_eq!(
        duplicate_count, 3,
        "append, insert, and extend with unnormalized HirCallArg::Copy must each emit Duplicate"
    );
}

#[test]
fn marked_copy_from_ref_peels_access_marker_on_duplicate_result() {
    let mut types = TypeTable::new();
    let int = types.primitive(Primitive::Int);
    let list_ty = types.array(int);
    let ref_list_ty = types.access_marker(AccessMarker::Ref, list_ty);
    let span = Span::default();

    let mut builder = FunctionBuilder::new(&types);
    let entry = builder.fresh_block(span);
    builder.switch_to(entry);
    let src_def = DefId(20);
    builder.add_test_binding(src_def, MirType::semantic(list_ty), false);

    let marked = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Marked {
            marker: HirArgMarker::Copy,
            expr: Box::new(HirExpression {
                id: HirId(2),
                kind: HirExpressionKind::Path(src_def),
                ty: Some(ref_list_ty),
                span,
            }),
        },
        ty: Some(ref_list_ty),
        span,
    };
    let _ = builder
        .lower_expr_value(&marked)
        .expect("marked copy lowers");
    let dup_return_ty = builder
        .blocks
        .iter()
        .flat_map(|block| &block.statements)
        .find_map(|stmt| match &stmt.kind {
            MirStatementKind::RuntimeCall { call, .. } if call.intrinsic == MirIntrinsic::Duplicate => {
                Some(call.return_ty.semantic_id())
            }
            _ => None,
        })
        .expect("Duplicate call emitted");
    assert_eq!(dup_return_ty, list_ty, "Duplicate result type must peel outer access markers");
}
