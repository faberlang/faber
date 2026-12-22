#![cfg(feature = "private-tests")]

use super::*;
use radix_hir::LibraryRegistry;
use radix_runtime_contract::display_tokens::DisplayTokens;
use radix_semantic::locale::{LocalePack, workspace_locale_pack_path};
use radix_semantic::{
    FunctionFactTable, PassConfig, QualifiedIdentityTable, ResolvedUseIndex, capability::FunctionProvenanceTable,
};
use radix_target::Target;

fn lower_result(source: &str) -> Result<MirProgram, Vec<MirError>> {
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path("en")).expect("load English locale pack");
    let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(source, &pack));
    assert!(parsed.errors.is_empty(), "source parse failed: {:?}", parsed.errors);
    let program = parsed.program.as_ref().expect("parsed source");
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
    lower_analyzed_unit(view, MirLoweringOptions::default()).map(|lowered| lowered.validated.program().clone())
}

#[test]
fn bound_generator_preserves_stepped_walk() {
    let case = failable_copy_test::lower_case(
        r#"+++ faber
fn marked(signed x) generator → signed {
    yield x
    yield x + 1
}

fn walk() {
    let _ values ← marked(3)
    for from values let n {
        if n ≡ 3 { break }
    }
}

fn unread() {
    let _ unused ← marked(3)
}

fn collect() {
    let list<signed> values ← marked(3) ↦ list<signed>
}

main { walk() unread() collect() }
"#,
    );
    let walk = failable_copy_test::function_named(&case, "walk");
    let mut walk_streams = 0;
    for statement in walk.blocks.iter().flat_map(|block| &block.statements) {
        if let MirStatementKind::RuntimeCall { call, .. } = &statement.kind {
            match &call.intrinsic {
                MirIntrinsic::CursorStream(stream) => {
                    assert!(stream.stepped);
                    walk_streams += 1;
                }
                MirIntrinsic::Channel(radix_mir::MirSermoOp::DrainCursor) => panic!("bound walk drains cursor"),
                _ => {}
            }
        }
    }
    assert_eq!(walk_streams, 1);

    let unread = failable_copy_test::function_named(&case, "unread");
    let mut unread_streams = 0;
    for statement in unread.blocks.iter().flat_map(|block| &block.statements) {
        if let MirStatementKind::RuntimeCall { call, .. } = &statement.kind
            && let MirIntrinsic::CursorStream(stream) = &call.intrinsic
        {
            assert!(stream.stepped);
            unread_streams += 1;
        }
    }
    assert_eq!(unread_streams, 1);

    let collect = failable_copy_test::function_named(&case, "collect");
    assert!(
        collect
            .blocks
            .iter()
            .flat_map(|block| &block.statements)
            .any(|statement| {
                matches!(&statement.kind, MirStatementKind::RuntimeCall { call, .. }
            if matches!(&call.intrinsic, MirIntrinsic::CursorStream(stream) if !stream.stepped))
            })
    );
}

#[test]
fn bound_generator_unused_without_list_type_stays_stepped() {
    let case = failable_copy_test::lower_case(
        r#"+++ faber
fn marked(signed x) generator → signed {
    yield x
}

fn unread() {
    let _ unused ← marked(3)
}

main { unread() }
"#,
    );
    let unread = failable_copy_test::function_named(&case, "unread");
    let mut streams = 0;
    for statement in unread.blocks.iter().flat_map(|block| &block.statements) {
        if let MirStatementKind::RuntimeCall { call, .. } = &statement.kind
            && let MirIntrinsic::CursorStream(stream) = &call.intrinsic
        {
            assert!(stream.stepped);
            streams += 1;
        }
    }
    assert_eq!(streams, 1);
}

#[test]
fn bound_generator_unsupported_use_declines() {
    let errors = lower_result(
        r#"fn marked(signed x) generator → signed {
    yield x
}

fn double_walk() {
    let _ values ← marked(3)
    for from values let n {}
    for from values let n {}
}

main { double_walk() }
"#,
    )
    .expect_err("double walk of a stored generator must decline rather than eagerly evaluate");
    assert!(
        errors.iter().any(|error| error
            .issue
            .contains("stored_generator_requires_lazy_cursor_suspension")),
        "unexpected lowering errors: {errors:?}",
    );
}

#[test]
fn bound_generator_inside_outer_loop_preserves_stepped_walk() {
    let case = failable_copy_test::lower_case(
        r#"+++ faber
fn marked(signed x) generator → signed {
    yield x
    yield x + 1
}

fn walk() {
    for from [0, 1] let i {
        let _ values ← marked(i)
        for from values let n {
            if n ≡ i { break }
        }
    }
}

main { walk() }
"#,
    );
    let walk = failable_copy_test::function_named(&case, "walk");
    let mut streams = 0;
    for statement in walk.blocks.iter().flat_map(|block| &block.statements) {
        if let MirStatementKind::RuntimeCall { call, .. } = &statement.kind {
            match &call.intrinsic {
                MirIntrinsic::CursorStream(stream) => {
                    assert!(stream.stepped);
                    streams += 1;
                }
                MirIntrinsic::Channel(radix_mir::MirSermoOp::DrainCursor) => panic!("bound walk drains cursor"),
                _ => {}
            }
        }
    }
    assert!(streams > 0);

    let errors = lower_result(
        r#"fn marked(signed x) generator → signed { yield x }
fn walk() {
    for from [0, 1] let i {
        let _ values ← marked(i)
        for from [0, 1] let j {
            for from values let n {}
        }
    }
}
main { walk() }
"#,
    )
    .expect_err("a walk nested deeper than its declaration must decline");
    assert!(
        errors.iter().any(|error| error
            .issue
            .contains("stored_generator_requires_lazy_cursor_suspension")),
        "unexpected lowering errors: {errors:?}"
    );
}

#[test]
fn carrier_annotation_direct_async_argument_lowers() {
    let case = include_str!("../../../../corpus/behavior/async-await/carrier-type-annotations/main.fab");
    let source = case.split("+++ faber\n").nth(1).unwrap();
    lower_result(source).unwrap_or_else(|errors| panic!("carrier annotations must lower: {errors:#?}"));
}

#[test]
fn runtime_carrier_annotations_lower() {
    let source = r#"fn task() async → signed { return 1 }
fn sequence() generator → signed { yield 2 }
fn events() stream → signed { yield 3 }
fn fallible_task(bool fail) async → signed ⇥ string {
    if fail { throw "task-error" }
    return 4
}
fn fallible_events() stream → signed ⇥ string { yield 6 throw "stream-error" }
fn nested() generator → async<signed> { yield task() }
main async {
    let async<signed> initial_pending ← task()
    let signed initial_value ↢ initial_pending
    let generator<signed> numbers ← sequence()
    for from numbers let n {}
    let stream<signed> initial_messages ← events()
    for from initial_messages let n {}
    do {
        let async<int ⇥ string> pending ← fallible_task(false)
        let signed value ↢ pending
    } catch err {}
    do {
        let stream<int ⇥ string> messages ← fallible_events()
        for from messages let n {}
    } catch err {}
    let generator<async<signed> > tasks ← nested()
    for from tasks let pending { let signed value ↢ pending }
}
"#;
    lower_result(source).unwrap_or_else(|errors| panic!("runtime carrier annotations must lower: {errors:#?}"));
}
