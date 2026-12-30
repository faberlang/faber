use crate::clif_jit_test::run_clif_jit_function;
use crate::lower::{
    AnalyzedModuleApplicationView, LoweredMirUnit, MirLoweringOptions, lower_analyzed_unit,
    package_instantiate::{ImportedDeviceIndex, instantiate_merged_generic_calls_with_closure_environments},
};
use radix_hir::LibraryRegistry;
use radix_mir::{MirCallee, MirStatementKind, MirType, ValidatedMir, type_contains_param};
use radix_runtime_contract::display_tokens::DisplayTokens;
use radix_semantic::locale::{LocalePack, workspace_locale_pack_path};
use radix_semantic::{
    FunctionFactTable, PassConfig, QualifiedIdentityTable, ResolvedUseIndex, capability::FunctionProvenanceTable,
};
use radix_target::Target;
use std::collections::{HashMap, HashSet};

fn with_lowered_en_source<R>(source: &str, f: impl FnOnce(LoweredMirUnit<'_>) -> R) -> R {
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
    let lowered = lower_analyzed_unit(view, MirLoweringOptions::default())
        .unwrap_or_else(|errors| panic!("MIR lowering failed: {errors:?}"));
    f(lowered)
}

fn find_fn_id(lowered: &LoweredMirUnit<'_>, name: &str) -> radix_mir::MirFunctionId {
    lowered
        .validated
        .program()
        .functions
        .iter()
        .find(|f| {
            f.name
                .is_some_and(|sym| lowered.interner.resolve(sym) == name)
        })
        .unwrap_or_else(|| panic!("missing function {name}"))
        .id
}

#[test]
fn generic_function_capturing_generic_closure_validates_and_runs_multiple_instantiations() {
    let source = r#"
type RawHandler = (value) capture → value ⇥ string

fn wrap_typed<T, R>((T) capture → R handler) → RawHandler {
    return fn (value raw) capture → value ⇥ string {
        do {
            let T input ↤ raw
            let R out ← handler(input)
            return out ↦ value
        }
        catch err {
            let _ ? ← err
            throw "bad_input"
        }
    }
}

fn verify() → void {
    let signed scale ← 2
    let RawHandler h_int ← wrap_typed(fn (signed x) capture → signed {
        return x * scale
    })
    let value v1 ← h_int(21 ↦ value) ⊥ null
    let signed n1 ↤ v1 ⊥ -1
    assert n1 ≡ 42

    let string prefix ← "ok:"
    let RawHandler h_str ← wrap_typed<string, string>(fn (string s) capture → string {
        return prefix + s
    })
    let value v2 ← h_str("hi" ↦ value) ⊥ null
    let string s2 ↤ v2 ⊥ ""
    assert s2 ≡ "ok:hi"

    let value bad ← h_int("not-an-int" ↦ value) ⊥ (-7 ↦ value)
    let signed bad_code ↤ bad ⊥ 0
    assert bad_code ≡ -7
}
"#;
    with_lowered_en_source(source, |lowered| {
        let types = &lowered.validated.validation().types;
        let concrete_envs = lowered
            .closure_environments
            .iter()
            .filter(|env| {
                !type_contains_param(types, env.value_ty.semantic_id())
                    && env
                        .captures
                        .iter()
                        .all(|cap| !type_contains_param(types, cap.ty.semantic_id()))
            })
            .count();
        assert!(
            concrete_envs >= 2,
            "expected specialized concrete closure environments for both wrap_typed instantiations, got {concrete_envs}"
        );
        let _ = find_fn_id(&lowered, "verify");
    });
}

#[test]
fn generic_closure_capturing_generic_callable_runs_on_clif_jit() {
    let source = r#"
fn compose<A, B, C>((A) capture → B first, (B) capture → C second) → (A) capture → C {
    return fn (A x) capture → C {
        return second(first(x))
    }
}

fn verify() → void {
    let signed offset ← 1
    let (signed) capture → signed f ← compose(
        fn (signed x) capture → signed { return x + offset },
        fn (signed y) capture → signed { return y * 2 }
    )
    assert f(20) ≡ 42

    let string sep ← ":"
    let (string) capture → string g ← compose<string, string, string>(
        fn (string s) capture → string { return s + sep },
        fn (string s) capture → string { return s + "ok" }
    )
    assert g("hi") ≡ "hi:ok"
}
"#;
    with_lowered_en_source(source, |lowered| {
        let verify_id = find_fn_id(&lowered, "verify");
        let lines = run_clif_jit_function(&lowered.validated, &lowered.interner, verify_id);
        assert!(lines.is_empty());
    });
}

#[test]
fn generic_method_capturing_generic_closure_with_class_payload_validates_and_runs() {
    let source = r#"
type RawHandler = (value) capture → value ⇥ string

class Pair {
    let signed a = 0
    let signed b = 0
}

class Router {
    mut map<string, RawHandler> handlers = empty

    fn register_fn<T, R>(string route, (T) capture → R handler) → void {
        let RawHandler wrapped ← fn (value raw) capture → value ⇥ string {
            do {
                let T input ↤ raw
                let R out ← handler(input)
                return out ↦ value
            }
            catch err {
                let _ ? ← err
                throw "bad_input"
            }
        }
        self.handlers[route] ← wrapped
    }

    fn dispatch(string route, value payload) → value ⇥ string {
        let RawHandler ∪ none h ← self.handlers.get(route)
        if h ⊨ none then throw "no_route"
        return h(payload)
    }
}

fn verify() → void {
    let signed bonus ← 10
    mut Router r ← Router {}
    r.register_fn("@acme/math:sum_pair", fn (Pair p) capture → signed {
        return p.a + p.b + bonus
    })
    r.register_fn<signed, signed>("@acme/math:double", fn (signed x) capture → signed {
        return x * 2
    })
    let value v1 ← r.dispatch("@acme/math:sum_pair", Pair { a ← 12, b ← 20 } ↦ value) ⊥ null
    let signed n1 ↤ v1 ⊥ -1
    assert n1 ≡ 42

    let value v2 ← r.dispatch("@acme/math:double", 21 ↦ value) ⊥ null
    let signed n2 ↤ v2 ⊥ -1
    assert n2 ≡ 42
}
"#;
    with_lowered_en_source(source, |lowered| {
        let types = &lowered.validated.validation().types;
        let concrete_envs = lowered
            .closure_environments
            .iter()
            .filter(|env| {
                !type_contains_param(types, env.value_ty.semantic_id())
                    && env
                        .captures
                        .iter()
                        .all(|cap| !type_contains_param(types, cap.ty.semantic_id()))
            })
            .count();
        assert!(
            concrete_envs >= 2,
            "expected specialized concrete closure environments for Pair and signed register_fn instantiations, got {concrete_envs}"
        );
        let _ = find_fn_id(&lowered, "verify");
    });
}

fn rewrite_stub_as_generic_call(
    lowered: &LoweredMirUnit<'_>,
    template_name: &str,
    type_args: Vec<MirType>,
) -> radix_mir::MirFunction {
    let template = lowered
        .generic_templates
        .iter()
        .find(|f| {
            f.name
                .is_some_and(|sym| lowered.interner.resolve(sym) == template_name)
        })
        .expect("retained generic template");
    let template_source = template.source.expect("template source DefId");
    let mut caller = lowered
        .validated
        .program()
        .functions
        .iter()
        .find(|f| {
            f.name
                .is_some_and(|sym| lowered.interner.resolve(sym) == "consumer_stub")
        })
        .expect("consumer_stub")
        .clone();
    caller.id = radix_mir::MirFunctionId(1000);
    caller.source = None;
    let dest_temp = radix_mir::MirTempId(0);
    let args = caller
        .params
        .iter()
        .map(|p| radix_mir::MirOperand::Place(radix_mir::MirPlace::local(p.local)))
        .collect();
    caller.temps =
        vec![radix_mir::MirTemp { id: dest_temp, ty: template.return_ty, span: radix_lexer::Span::default() }];
    caller.blocks = vec![radix_mir::MirBlock {
        id: radix_mir::MirBlockId(0),
        statements: vec![radix_mir::MirStatement {
            kind: MirStatementKind::Call {
                destination: Some(radix_mir::MirPlace::temp(dest_temp)),
                callee: MirCallee::Definition { source: template_source, type_args },
                args,
            },
            span: radix_lexer::Span::default(),
        }],
        terminator: radix_mir::MirTerminator {
            kind: radix_mir::MirTerminatorKind::Return(Some(radix_mir::MirOperand::Temp(dest_temp))),
            span: radix_lexer::Span::default(),
        },
        span: radix_lexer::Span::default(),
    }];
    caller
}

#[test]
fn package_instantiate_specializes_closure_environment_for_imported_generic_template() {
    let lib_source = r#"
@ public
type RawHandler = (value) capture → value ⇥ string

@ public
fn wrap_typed<T, R>((T) capture → R handler) → RawHandler {
    return fn (value raw) capture → value ⇥ string {
        do {
            let T input ↤ raw
            let R out ← handler(input)
            return out ↦ value
        }
        catch err {
            let _ ? ← err
            throw "bad_input"
        }
    }
}

fn consumer_stub((signed) capture → signed h) → RawHandler {
    return fn (value raw) capture → value ⇥ string {
        let signed x ↤ raw ⊥ 0
        return h(x) ↦ value
    }
}
"#;
    with_lowered_en_source(lib_source, |lowered| {
        let mut types = radix_types::TypeTable::from_snapshot(lowered.validated.validation().types.snapshot())
            .expect("clone type table");
        let int_ty = MirType::semantic(types.primitive(radix_semantic::Primitive::Int));
        let caller = rewrite_stub_as_generic_call(&lowered, "wrap_typed", vec![int_ty, int_ty]);

        let (mut program, prior_context) = lowered.validated.into_parts();
        program.functions.push(caller);
        let mut closure_environments = lowered.closure_environments;
        let prior_env_count = closure_environments.len();
        let mut device_meta = lowered.device_function_metadata;
        let imported = ImportedDeviceIndex::from_routes([]);
        let (instances, _) = instantiate_merged_generic_calls_with_closure_environments(
            &mut program,
            &lowered.generic_templates,
            &lowered.generic_params,
            &mut types,
            &lowered.interner,
            None,
            &mut device_meta,
            &imported,
            &HashMap::new(),
            &HashSet::new(),
            &lowered.tensor_edge_policy_metadata,
            false,
            &[],
            &mut closure_environments,
        )
        .unwrap_or_else(|errors| panic!("package instantiation failed: {errors:?}"));

        assert_eq!(instances.len(), 1, "one concrete wrap_typed<signed, signed> instance");
        assert_eq!(
            closure_environments.len(),
            prior_env_count + 1,
            "a fresh specialized closure environment must be emitted alongside the cloned closure"
        );
        let specialized_env = closure_environments.last().expect("specialized env");
        assert!(
            !type_contains_param(&types, specialized_env.value_ty.semantic_id()),
            "specialized closure value_ty must be concrete"
        );
        for capture in &specialized_env.captures {
            assert!(
                !type_contains_param(&types, capture.ty.semantic_id()),
                "specialized closure capture type must be concrete"
            );
        }

        let leaked_types: &'static radix_types::TypeTable = Box::leak(Box::new(types));
        let mut context = prior_context.with_types(leaked_types);
        context.closure_environments = closure_environments
            .into_iter()
            .map(|env| (env.id, env))
            .collect();
        context.layouts = radix_mir::MirLayoutTable::from_types(leaked_types);
        ValidatedMir::new(program, context)
            .unwrap_or_else(|errors| panic!("validated MIR failed after package instantiation: {errors:?}"));
    });
}

#[test]
fn package_instantiate_clones_concrete_nested_closure_capturing_remapped_parent_env() {
    let lib_source = r#"
@ public
fn make_nested<T>(T tag, signed base) → () capture → () capture → signed {
    return fn () capture → () capture → signed {
        let T ? ← tag
        return fn () capture → signed ∴ base + 1
    }
}

fn consumer_stub(signed tag, signed base) → () capture → () capture → signed {
    return fn () capture → () capture → signed {
        let signed ? ← tag
        return fn () capture → signed ∴ base + 1
    }
}
"#;
    with_lowered_en_source(lib_source, |lowered| {
        let mut types = radix_types::TypeTable::from_snapshot(lowered.validated.validation().types.snapshot())
            .expect("clone type table");
        let int_ty = MirType::semantic(types.primitive(radix_semantic::Primitive::Int));
        let caller = rewrite_stub_as_generic_call(&lowered, "make_nested", vec![int_ty]);

        let (mut program, prior_context) = lowered.validated.into_parts();
        program.functions.push(caller);
        let mut closure_environments = lowered.closure_environments;
        let prior_env_ids: HashSet<radix_mir::MirClosureEnvironmentId> =
            closure_environments.iter().map(|env| env.id).collect();
        let mut device_meta = lowered.device_function_metadata;
        let imported = ImportedDeviceIndex::from_routes([]);
        let (instances, _) = instantiate_merged_generic_calls_with_closure_environments(
            &mut program,
            &lowered.generic_templates,
            &lowered.generic_params,
            &mut types,
            &lowered.interner,
            None,
            &mut device_meta,
            &imported,
            &HashMap::new(),
            &HashSet::new(),
            &lowered.tensor_edge_policy_metadata,
            false,
            &[],
            &mut closure_environments,
        )
        .unwrap_or_else(|errors| panic!("nested package instantiation failed: {errors:?}"));

        assert_eq!(instances.len(), 1, "one concrete make_nested<signed> instance");
        let new_envs: Vec<_> = closure_environments
            .iter()
            .filter(|env| !prior_env_ids.contains(&env.id))
            .collect();
        assert_eq!(
            new_envs.len(),
            2,
            "both outer generic closure and inner concrete nested closure must be cloned: {new_envs:?}"
        );
        let new_env_ids: HashSet<_> = new_envs.iter().map(|env| env.id).collect();
        for env in &new_envs {
            for capture in &env.captures {
                for projection in &capture.source_place.projections {
                    if let radix_mir::MirProjection::ClosureCapture { environment, .. } = projection {
                        assert!(
                            new_env_ids.contains(environment),
                            "cloned nested closure capture must reference cloned parent env, not stale {environment:?}"
                        );
                    }
                }
            }
        }

        let leaked_types: &'static radix_types::TypeTable = Box::leak(Box::new(types));
        let mut context = prior_context.with_types(leaked_types);
        context.closure_environments = closure_environments
            .into_iter()
            .map(|env| (env.id, env))
            .collect();
        context.layouts = radix_mir::MirLayoutTable::from_types(leaked_types);
        ValidatedMir::new(program, context)
            .unwrap_or_else(|errors| panic!("validated MIR failed after nested instantiation: {errors:?}"));
    });
}
