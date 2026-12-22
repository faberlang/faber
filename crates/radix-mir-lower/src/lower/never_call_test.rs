#![cfg(feature = "private-tests")]
//! Checked HIR to validated MIR: bottom has no success destination.

use super::failable_copy_test::{function_named, lower_case};
use super::*;

/// The corpus case without its `norma:console` import, which the bare analysis
/// harness does not resolve: each written value is printed instead, so every
/// call stays live.
fn corpus_without_console() -> String {
    include_str!("../../../../corpus/behavior/never/two-channel-calls/main.fab")
        .lines()
        .filter(|line| !line.contains("norma:console"))
        .map(|line| match line.trim_start().strip_prefix("console.out ⇇ \"§\\n\"( ") {
            Some(rest) => format!(
                "{}print {}",
                &line[..line.len() - line.trim_start().len()],
                rest.strip_suffix(')').unwrap_or(rest)
            ),
            None => line.to_owned(),
        })
        .collect::<Vec<_>>()
        .join("\n")
}

#[test]
fn never_call_preserves_error_edges_but_has_no_success_storage() {
    let case = lower_case(&corpus_without_console());
    let nested = function_named(&case, "nested");
    assert!(nested.blocks.iter().any(|block| {
        matches!(block.terminator.kind, MirTerminatorKind::Unreachable)
            && block
                .statements
                .iter()
                .any(|stmt| matches!(stmt.kind, MirStatementKind::Call { destination: None, .. }))
    }));
    for name in ["recover", "propagate", "ordinary", "eager"] {
        let function = function_named(&case, name);
        let calls = function
            .blocks
            .iter()
            .filter_map(|block| match &block.terminator.kind {
                MirTerminatorKind::TryCall { destination, ok_block, error_block, .. } => {
                    Some((destination, ok_block, error_block))
                }
                _ => None,
            })
            .collect::<Vec<_>>();
        let [(destination, ok_block, error_block)] = calls.as_slice() else {
            panic!("{name} must contain one failable call, got {calls:?}");
        };
        assert!(destination.is_none(), "{name}");
        assert_ne!(ok_block, error_block, "{name}");
        let success = function
            .blocks
            .iter()
            .find(|block| block.id == **ok_block)
            .unwrap();
        assert!(success.statements.is_empty());
        assert!(matches!(success.terminator.kind, MirTerminatorKind::Unreachable));
        // An eager operand (`2 * fail(2)`) never yields a value: the call is
        // the operand and nothing is computed on its impossible success edge.
        let error = function
            .blocks
            .iter()
            .find(|block| block.id == **error_block)
            .unwrap();
        if name == "recover" {
            assert!(matches!(error.terminator.kind, MirTerminatorKind::Goto(_)));
            assert!(
                function
                    .blocks
                    .iter()
                    .any(|block| matches!(block.terminator.kind, MirTerminatorKind::Return(Some(_))))
            );
        } else {
            assert!(matches!(error.terminator.kind, MirTerminatorKind::ReturnError(_)));
        }
    }
}

#[test]
fn bottom_try_call_keeps_region_cleanup_on_its_error_edge_only() {
    use radix_mir::MirEligibilityScopeOp;

    let mut types = TypeTable::new();
    let span = Span::default();
    let text_ty = MirType::semantic(types.primitive(Primitive::String));
    let never_ty = MirType::semantic(types.primitive(Primitive::Never));
    let unit_ty = MirType::semantic(types.primitive(Primitive::Void));
    let mut builder = FunctionBuilder::new(&types);
    let entry = builder.fresh_block(span);
    let handler_block = builder.fresh_block(span);
    builder.switch_to(entry);
    let handler_local = builder.next_local_id();
    builder
        .storage
        .locals
        .push(MirLocalDecl { id: handler_local, name: None, ty: text_ty, mutable: false, span });
    builder
        .scopes
        .push_handler(MirPlace::local(handler_local), text_ty, handler_block);
    // A permission region opened inside the handler: its exit belongs to the
    // failing edge, never to the call's impossible success continuation.
    builder.scopes.push_eligibility_scope();

    let operand =
        builder.lower_failable_call(MirCallee::Function(MirFunctionId(0)), Vec::new(), never_ty, text_ty, None, span);
    assert!(operand.is_none(), "a bottom call has no normal operand");
    assert!(builder.errors.is_empty(), "{:?}", builder.errors);

    let call = builder
        .blocks
        .iter()
        .find(|block| block.id == entry)
        .unwrap();
    let MirTerminatorKind::TryCall { destination, ok_block, error_place, error_block, .. } =
        &call.terminator.as_ref().unwrap().kind
    else {
        panic!("the bottom call is a TryCall: {:?}", call.terminator);
    };
    assert!(destination.is_none(), "no success storage");
    assert_eq!(*error_place, MirPlace::local(handler_local), "the error goes to the handler");
    assert_ne!(*error_block, handler_block, "the failing edge gets its own cleanup block");

    let cleanup = builder
        .blocks
        .iter()
        .find(|block| block.id == *error_block)
        .unwrap();
    assert!(
        cleanup.statements.iter().all(|statement| matches!(
            &statement.kind,
            MirStatementKind::RuntimeCall {
                destination: None,
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::EligibilityScope(MirEligibilityScopeOp::Exit),
                    args,
                    return_ty,
                    ..
                },
            } if args.is_empty() && *return_ty == unit_ty
        )),
        "only permission exits run on the failing edge: {:?}",
        cleanup.statements
    );
    assert_eq!(cleanup.statements.len(), 1, "one open region, one exit");
    assert!(
        matches!(&cleanup.terminator.as_ref().unwrap().kind, MirTerminatorKind::Goto(target) if *target == handler_block),
        "the cleaned edge still reaches the handler"
    );

    let success = builder
        .blocks
        .iter()
        .find(|block| block.id == *ok_block)
        .unwrap();
    assert!(
        success.statements.is_empty(),
        "the sealed success frontier runs nothing: {:?}",
        success.statements
    );
    assert!(
        matches!(success.terminator.as_ref().unwrap().kind, MirTerminatorKind::Unreachable),
        "only the success frontier is sealed"
    );
}

#[test]
fn eager_bottom_operand_lowers_its_call_once_without_a_binary_operation() {
    let case = lower_case(
        "+++ faber\n\
         fn fail(signed value) → never ⇥ string { throw \"refused\" }\n\
         fn eager(bool refused) → signed ⇥ string {\n\
             if refused then return 2 * fail(2)\n\
             return 7\n\
         }\n\
         fn caught() → signed { return eager(true) ⊥ 0 }\n",
    );
    let function = function_named(&case, "eager");
    let calls: Vec<_> = function
        .blocks
        .iter()
        .filter_map(|block| match &block.terminator.kind {
            MirTerminatorKind::TryCall { destination, ok_block, error_block, .. } => {
                Some((block.id, destination, *ok_block, *error_block))
            }
            _ => None,
        })
        .collect();
    let [(call_block, destination, ok_block, error_block)] = calls.as_slice() else {
        panic!("eager must lower its operand call once through the error channel, got {calls:?}");
    };
    assert!(destination.is_none());
    assert!(
        function
            .blocks
            .iter()
            .find(|block| block.id == *call_block)
            .unwrap()
            .statements
            .iter()
            .all(|stmt| !matches!(stmt.kind, MirStatementKind::Call { .. })),
        "the operand call is the terminator, not a statement with success storage"
    );
    let success = function
        .blocks
        .iter()
        .find(|block| block.id == *ok_block)
        .unwrap();
    assert!(success.statements.is_empty(), "no multiplication follows the call");
    assert!(matches!(success.terminator.kind, MirTerminatorKind::Unreachable));
    let error = function
        .blocks
        .iter()
        .find(|block| block.id == *error_block)
        .unwrap();
    assert!(matches!(error.terminator.kind, MirTerminatorKind::ReturnError(_)));
    assert!(
        function
            .blocks
            .iter()
            .all(|block| block.id != *call_block || block.statements.is_empty()),
        "the left operand constant needs no statement before the call"
    );
}

#[test]
fn generic_never_channel_is_infallible_after_specialization() {
    let case = lower_case(
        "+++ faber\n\
         fn get<E>(list<E> items) → signed ⇥ E { return 3 }\n\
         fn direct(list<never> items) → signed { return get(items) }\n\
         fn explicit(list<never> items) → signed { return get<never>(items) }\n\
         fn inhabited(list<string> items) → signed ⇥ string { return get(items) }\n\
         fn generic_default<E>(list<E> items) → signed { return get(items) ⊥ 2 }\n\
         fn empty_default(list<never> items) → signed { return generic_default(items) }\n",
    );
    for name in ["direct", "explicit", "generic_default", "empty_default"] {
        let function = function_named(&case, name);
        assert!(function.error_ty.is_none(), "{name}");
        assert!(
            function.blocks.iter().any(|block| block
                .statements
                .iter()
                .any(|stmt| matches!(stmt.kind, MirStatementKind::Call { .. }))),
            "{name}"
        );
        assert!(
            function
                .blocks
                .iter()
                .all(|block| !matches!(block.terminator.kind, MirTerminatorKind::TryCall { .. })),
            "{name}"
        );
    }
    let function = function_named(&case, "inhabited");
    assert!(function.error_ty.is_some());
    assert!(
        function
            .blocks
            .iter()
            .any(|block| matches!(block.terminator.kind, MirTerminatorKind::TryCall { .. }))
    );
}

#[test]
fn diverging_switch_and_type_test_discerne_lower_all_arms_without_refusal() {
    let case = lower_case(
        "+++ faber\n\
         union Color { Red, Blue }\n\
         fn switch_lit(signed x) → signed {\n\
             switch x {\n\
                 case 1 { return 10 }\n\
                 default { return 20 }\n\
             }\n\
         }\n\
         fn switch_union(Color c) → signed {\n\
             match c {\n\
                 case Red { return 1 }\n\
                 case Blue { return 2 }\n\
             }\n\
         }\n\
         fn switch_multi(Color a, Color b) → signed {\n\
             match a with b {\n\
                 case Red with Red { return 1 }\n\
                 case Red with Blue { return 2 }\n\
                 case Blue with Red { return 3 }\n\
                 case Blue with Blue { return 4 }\n\
             }\n\
         }\n\
         fn type_test_opt(string ∪ none v) → signed {\n\
             match v {\n\
                 case none { return 0 }\n\
                 case _ { return 1 }\n\
             }\n\
         }\n\
         fn type_test_union(signed ∪ string v) → signed {\n\
             match v {\n\
                 case signed let n { return n }\n\
                 case string let s { return 1 }\n\
             }\n\
         }\n",
    );
    fn reachable_blocks(function: &MirFunction, start: MirBlockId) -> std::collections::HashSet<MirBlockId> {
        let mut visited = std::collections::HashSet::new();
        let mut work = vec![start];
        while let Some(id) = work.pop() {
            if !visited.insert(id) {
                continue;
            }
            let block = function
                .blocks
                .iter()
                .find(|b| b.id == id)
                .expect("block exists");
            match &block.terminator.kind {
                MirTerminatorKind::Goto(target) => work.push(*target),
                MirTerminatorKind::Branch { then_block, else_block, .. } => {
                    work.push(*then_block);
                    work.push(*else_block);
                }
                MirTerminatorKind::Switch { cases, default, .. } => {
                    for case in cases {
                        work.push(case.target);
                    }
                    work.push(*default);
                }
                MirTerminatorKind::TryCall { ok_block, error_block, .. } => {
                    work.push(*ok_block);
                    work.push(*error_block);
                }
                _ => {}
            }
        }
        visited
    }

    for (name, min_returns) in [
        ("switch_lit", 2),
        ("switch_union", 2),
        ("switch_multi", 4),
        ("type_test_opt", 2),
        ("type_test_union", 2),
    ] {
        let function = function_named(&case, name);
        let reachable = reachable_blocks(function, function.blocks[0].id);
        let return_count = function
            .blocks
            .iter()
            .filter(|block| {
                reachable.contains(&block.id) && matches!(block.terminator.kind, MirTerminatorKind::Return(Some(_)))
            })
            .count();
        assert!(
            return_count >= min_returns,
            "{name} must reach every returning arm from entry (found {return_count} reachable returns, expected >= {min_returns})"
        );
    }

    for name in ["type_test_opt", "type_test_union"] {
        let function = function_named(&case, name);
        let (then_block, else_block) = function
            .blocks
            .iter()
            .find_map(|block| match block.terminator.kind {
                MirTerminatorKind::Branch { then_block, else_block, .. } => Some((then_block, else_block)),
                _ => None,
            })
            .unwrap_or_else(|| panic!("{name} must emit a type-test probe branch"));
        for (edge, target) in [("then", then_block), ("else", else_block)] {
            let edge_reachable = reachable_blocks(function, target);
            assert!(
                function.blocks.iter().any(|block| {
                    edge_reachable.contains(&block.id)
                        && matches!(block.terminator.kind, MirTerminatorKind::Return(Some(_)))
                }),
                "{name} probe {edge} edge must reach a return terminator instead of an unreachable trap"
            );
        }
    }
}

#[test]
fn value_producing_switch_discerne_remains_refused() {
    use radix_hir::LibraryRegistry;
    use radix_runtime_contract::display_tokens::DisplayTokens;
    use radix_semantic::locale::{LocalePack, workspace_locale_pack_path};
    use radix_semantic::{
        FunctionFactTable, PassConfig, Primitive, QualifiedIdentityTable, ResolvedUseIndex,
        capability::FunctionProvenanceTable,
    };
    use radix_target::Target;

    let source = "fn bad(signed x) → void {\n\
                      switch x {\n\
                          case 1 { let signed a ← 1 }\n\
                          default { let signed b ← 2 }\n\
                      }\n\
                  }\n";
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path("en")).expect("load English locale pack");
    let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(source, &pack));
    assert!(parsed.errors.is_empty(), "source parse failed: {:?}", parsed.errors);
    let program = parsed.program.as_ref().expect("parsed source");
    let mut config = PassConfig::for_target(Target::MirClif);
    config.locale_pack = Some(pack);
    let mut analysis = radix_semantic::analyze(program, &config, &mut parsed.interner);
    assert!(analysis.success(), "semantic analysis failed: {:?}", analysis.diagnostics);
    let int_ty = analysis.types.primitive(Primitive::Int);
    let hir = analysis.hir.as_mut().expect("analyzed HIR");
    for item in &mut hir.items {
        if let radix_hir::HirItemKind::Function(func) = &mut item.kind
            && let Some(body) = &mut func.body
        {
            for stmt in &mut body.statements {
                if let radix_hir::HirStatementKind::Expr(expr) = &mut stmt.kind
                    && matches!(expr.kind, radix_hir::HirExpressionKind::Match { .. })
                {
                    expr.ty = Some(int_ty);
                }
            }
        }
    }
    let libraries = LibraryRegistry::default();
    let function_facts = FunctionFactTable::default();
    let resolved_uses = ResolvedUseIndex::default();
    let qualified_identities = QualifiedIdentityTable::default();
    let provenance = FunctionProvenanceTable::default();
    let display_tokens = DisplayTokens::latin();
    let view = AnalyzedModuleApplicationView {
        stamp: radix_semantic::analyzed_application::AnalysisStamp::from_persisted(1),
        hir: analysis.hir.as_ref().expect("analyzed HIR"),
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
    let errors = lower_analyzed_unit(view, MirLoweringOptions::default())
        .err()
        .expect("value-producing switch discerne must remain refused");
    assert!(
        errors
            .iter()
            .any(|err| err.issue.contains("discerne") && err.issue.ends_with("_not_yet")),
        "expected value-producing discerne refusal, got {errors:?}"
    );
}
