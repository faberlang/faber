//! Package-route class-field materialization refuses a recursive generic field graph.
use super::*;
use radix_types::AppliedArg;
use std::collections::HashMap;

/// A recursive generic genus field must refuse through the package route with the named
/// issue instead of looping the fixed-point rescan.
#[test]
fn package_field_materialization_refuses_a_recursive_generic_field_graph() {
    let mut types = TypeTable::new();
    let i32_ty = types.sized_numeric(Primitive::Int, radix_types::NumericWidth::I32);
    let mut interner = Interner::new();
    let t_param = interner.intern("T");
    let next = interner.intern("next");

    let rec_def = DefId(41);
    let rec_struct = types.intern(Type::Struct(rec_def));
    let element_param = types.intern(Type::Param(t_param));
    let pair_param = types.intern(Type::Tuple(vec![element_param, element_param]));
    let declared_next = MirType::semantic(types.intern(Type::Applied(rec_struct, vec![AppliedArg::Type(pair_param)])));
    let concrete_pair = types.intern(Type::Tuple(vec![i32_ty, i32_ty]));
    types.intern(Type::Applied(rec_struct, vec![AppliedArg::Type(concrete_pair)]));

    let mut struct_fields = HashMap::new();
    struct_fields.insert(rec_def, HashMap::from_iter([(next, declared_next)]));
    let mut struct_type_params = HashMap::new();
    struct_type_params.insert(rec_def, vec![t_param]);
    let metadata = PackageStructMetadata { struct_fields: &struct_fields, struct_type_params: &struct_type_params };

    let mut program = MirProgram { functions: Vec::new() };
    let errors = package_instantiate::instantiate_merged_generic_calls(
        &mut program,
        &[],
        &[],
        &mut types,
        &interner,
        Some(&metadata),
    )
    .expect_err("a recursive applied-class field graph must refuse, not loop");
    assert_eq!(errors.len(), 1);
    assert_eq!(
        errors[0].issue,
        "invalid_mir_applied_class_field_materialization_limit_exceeded"
    );
}

/// Exercise the reference program through package specialization after unit lowering.
#[test]
fn package_intersection_bound_reference_instantiation() {
    use radix_hir::LibraryRegistry;
    use radix_runtime_contract::display_tokens::DisplayTokens;
    use radix_semantic::locale::{LocalePack, workspace_locale_pack_path};
    use radix_semantic::{
        FunctionFactTable, PassConfig, QualifiedIdentityTable, ResolvedUseIndex, capability::FunctionProvenanceTable,
    };
    use radix_target::Target;
    let case = include_str!("../../../../corpus/reference/keyword/implet/multi-bound.fab");
    let source = case
        .split_once("+++ faber\n")
        .unwrap()
        .1
        .split_once("\n+++ text stdout")
        .unwrap()
        .0;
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
    let lowered = lower_analyzed_unit(view, MirLoweringOptions { infer_kernel_helpers: true, ..Default::default() })
        .unwrap_or_else(|errors| panic!("intersection case failed to lower: {errors:?}"));
    let (mut program, context) = lowered.validated.into_parts();
    let mut types = TypeTable::from_snapshot(context.types.snapshot()).unwrap();
    let result = package_instantiate::instantiate_merged_generic_calls(
        &mut program,
        &lowered.generic_templates,
        &lowered.generic_params,
        &mut types,
        &lowered.interner,
        None,
    );
    let instances = result.expect("package instantiation succeeds");
    assert_eq!(instances.len(), 1, "the existing specialization is indexed");
    let instance = &instances[0];
    assert_eq!(instance.key.type_args.len(), 1);
    let witness = instance.key.type_args[0];
    assert!(
        matches!(types.get(witness.semantic_id()), Type::Struct(_)),
        "expected concrete class witness"
    );
    let function = program
        .functions
        .iter()
        .find(|function| function.id == instance.function)
        .unwrap();
    assert_eq!(function.params.len(), 1);
    assert_eq!(function.params[0].ty.semantic_id(), witness.semantic_id());
    let context = context.with_types(&types);
    radix_mir::validate::validate_program(&program, &context).expect("instantiated MIR validates");
}
