//! `record_package_import_identities` binding-lookup unit tests.
//!
//! The package-identity map is keyed by the import's effective binding (the
//! alias when one is spelled, else the imported name — see `import_binding`
//! on the program surface and the `PackageImportIdentities` contract), and
//! the resolver installs the file interface under that same binding. The
//! recording pass must therefore resolve both the identity map and the
//! resolver's exports through the effective binding, never through the
//! import's original name (the R03 shape, review prior work).
//!
//! A named-aliased import is the failing half: its HIR item keeps the
//! original spelling in `name` and the binding in `alias`. A wildcard-alias
//! import is the companion half: the HIR item spells the binding in both
//! slots, so a name-based lookup happens to agree — the test pins that the
//! effective-binding lookup keeps it recording.

use super::*;
use radix_hir::{HirId, HirImport, HirImportItem, HirModule, LibraryRegistry, TensorEdgePolicyTable};
use radix_mir::validate::{MirInterner, MirValidationContext, validate_program};
use radix_mir::{MirCallee, MirFunction, MirFunctionId, MirLocal, MirProgram, MirTerminatorKind};
use radix_runtime_contract::display_tokens::DisplayTokens;
use radix_semantic::analyzed_application::PackageImportIdentities;
use radix_semantic::file_interface::{
    FileExport, FileExportKind, FileInterface, InterfaceCallable, InterfaceConstValue, InterfaceGenericParam,
    InterfaceIndexSnapshot, InterfaceMethodExport, InterfaceStructExport, InterfaceStructField, InterfaceTypeSnapshot,
};
use radix_semantic::passes::kernel_requirements::KernelRequirementsReport;
use radix_semantic::{
    AnalysisStamp, AnnotationContractMetadata, FunctionFactTable, FunctionProvenanceTable, QualifiedIdentityTable,
    RadixLaneMetadata, ResolvedUseIndex, Resolver, ShapeObligationTable,
};
use radix_syntax::{GenericParamKind, Visibility};
use std::collections::BTreeMap;

const PRODUCT: &str = "probe";
const VERB: &str = "saluta";
const TARGET_SEGMENTS: [&str; 1] = ["ops"];

fn binding_identity() -> MirExternalFunctionIdentity {
    MirExternalFunctionIdentity::new(PRODUCT, TARGET_SEGMENTS.iter().map(|s| (*s).to_owned()).collect(), VERB)
}

/// A non-generic `textus → textus` verb export, the shape
/// `record_package_import_identities` records a concrete identity for.
fn verb_callable(failable: bool) -> InterfaceCallable {
    InterfaceCallable {
        mutates_receiver: Some(false),
        type_params: Vec::new(),
        tensor_edge_policy_requirements: Vec::new(),
        params: Vec::new(),
        ret: Box::new(InterfaceTypeSnapshot::Primitive(Primitive::String)),
        err: failable.then(|| Box::new(InterfaceTypeSnapshot::Primitive(Primitive::String))),
        is_async: false,
        is_generator: false,
        eligibility: None,
        device: None,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    }
}

/// One analyzed unit whose only item is one local sibling import. The HIR
/// item and identity-map shapes mirror the real pipeline: the semantic
/// lowering keeps the original spelling in `name` (the alias, when spelled,
/// in `alias`; for wildcards the binding in both slots), and
/// `package_import_identities_for_file` keys `imports` by the effective
/// binding.
struct ImportUnit {
    interner: Interner,
    types: TypeTable,
    resolver: Resolver,
    hir: HirModule,
    identities: PackageImportIdentities,
    import_item_def_id: DefId,
}

/// `hir_name`/`hir_alias` set the HIR item spelling; `binding` is the
/// effective binding the pipeline keys the identity map and the resolver's
/// file interface under. When `decoy` is set, the identity map also carries
/// the original name → a distinct target, so a wrong original-name lookup
/// would resolve a decoy instead of the binding's row.
fn import_unit(hir_name: &str, hir_alias: Option<&str>, binding: &str, decoy: bool, failable: bool) -> ImportUnit {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let mut resolver = Resolver::new();

    // The resolver installs the file interface under the effective binding.
    let interfaces = BTreeMap::from([(
        binding.to_owned(),
        FileInterface {
            device_source_bodies: None,
            source_alias_key: None,
            identity: None,
            exports: BTreeMap::from([(
                VERB.to_owned(),
                FileExport { name: VERB.to_owned(), kind: FileExportKind::Function(verb_callable(failable)) },
            )]),
            unavailable: BTreeMap::new(),
            routes: BTreeMap::new(),
            assoc_size_requirements: Default::default(),
            assoc_size_supplies: Default::default(),
            field_walk_templates: Default::default(),
            air_callables: Default::default(),
            comparable_type_params: Default::default(),
            function_param_names: Default::default(),
            unbound_size_params: Default::default(),
            word_policy_params: Default::default(),
            shader_contract_roles: Default::default(),
            module_deprecation: None,
            deprecated: Default::default(),
            deprecated_members: Default::default(),
        },
    )]);
    resolver
        .set_file_interfaces_from_snapshots(&interfaces, &mut interner, &mut types)
        .expect("file interface installs");

    let path = interner.intern("./ops");
    let name = interner.intern(hir_name);
    let alias = hir_alias.map(|spelling| interner.intern(spelling));

    let mut imports = BTreeMap::from([(
        binding.to_owned(),
        TARGET_SEGMENTS
            .iter()
            .map(|s| (*s).to_owned())
            .collect::<Vec<_>>(),
    )]);
    if decoy {
        // What a lookup through the original name would resolve to.
        imports.insert(hir_name.to_owned(), vec!["decoy".to_owned()]);
    }
    let identities = PackageImportIdentities {
        product: PRODUCT.to_owned(),
        module_segments: vec!["main".to_owned()],
        imports,
        device_interfaces: BTreeMap::new(),
        method_targets: std::collections::HashMap::new(),
    };

    let import_item_def_id = DefId(50);
    let hir = HirModule {
        items: vec![HirItem {
            id: HirId(1),
            def_id: DefId(51),
            annotations: Vec::new(),
            kind: HirItemKind::Import(HirImport {
                path,
                visibility: Visibility::Private,
                items: vec![HirImportItem { def_id: import_item_def_id, name, alias }],
                selective: false,
                target: None,
            }),
            span: Span::default(),
        }],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };

    ImportUnit { interner, types, resolver, hir, identities, import_item_def_id }
}

#[test]
fn selective_constant_is_recorded_under_its_import_binding() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let mut resolver = Resolver::new();
    let module_path = interner.intern("./constantia");
    let member = interner.intern("BASE");
    let alias = interner.intern("origin");
    let imported_def = DefId(60);
    let interfaces = BTreeMap::from([(
        "./constantia".to_owned(),
        FileInterface {
            device_source_bodies: None,
            source_alias_key: None,
            identity: None,
            exports: BTreeMap::from([(
                "BASE".to_owned(),
                FileExport {
                    name: "BASE".to_owned(),
                    kind: FileExportKind::Const(
                        InterfaceTypeSnapshot::Primitive(Primitive::Int),
                        Some(InterfaceConstValue::Int(5)),
                    ),
                },
            )]),
            unavailable: BTreeMap::new(),
            routes: BTreeMap::new(),
            assoc_size_requirements: Default::default(),
            assoc_size_supplies: Default::default(),
            field_walk_templates: Default::default(),
            air_callables: Default::default(),
            comparable_type_params: Default::default(),
            function_param_names: Default::default(),
            unbound_size_params: Default::default(),
            word_policy_params: Default::default(),
            shader_contract_roles: Default::default(),
            module_deprecation: None,
            deprecated: Default::default(),
            deprecated_members: Default::default(),
        },
    )]);
    resolver
        .set_file_interfaces_from_snapshots(&interfaces, &mut interner, &mut types)
        .expect("constant interface installs");
    let hir = HirModule {
        items: vec![HirItem {
            id: HirId(1),
            def_id: DefId(61),
            annotations: Vec::new(),
            kind: HirItemKind::Import(HirImport {
                path: module_path,
                visibility: Visibility::Private,
                items: vec![HirImportItem { def_id: imported_def, name: member, alias: Some(alias) }],
                selective: true,
                target: None,
            }),
            span: Span::default(),
        }],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let libraries = LibraryRegistry::default();
    let shape_obligations = ShapeObligationTable::default();
    let kernel_requirements = KernelRequirementsReport::default();
    let kernel_eligibility = radix_semantic::passes::kernel_eligibility::KernelEligibilityReport::default();
    let edge_policies = TensorEdgePolicyTable::default();
    let annotation_contracts = AnnotationContractMetadata::default();
    let function_facts = FunctionFactTable::default();
    let resolved_uses = ResolvedUseIndex::default();
    let qualified_identities = QualifiedIdentityTable::default();
    let provenance = FunctionProvenanceTable::default();
    let radix_lanes = RadixLaneMetadata::default();
    let display_tokens = DisplayTokens::latin();
    let view = AnalyzedModuleApplicationView {
        stamp: AnalysisStamp::from_persisted(1),
        hir: &hir,
        types: &types,
        shape_obligations: &shape_obligations,
        kernel_requirements: &kernel_requirements,
        kernel_eligibility: &kernel_eligibility,
        tensor_edge_policies: &edge_policies,
        resolver: &resolver,
        annotation_contracts: &annotation_contracts,
        libraries: &libraries,
        function_facts: &function_facts,
        resolved_uses: &resolved_uses,
        qualified_identities: &qualified_identities,
        package_import_identities: None,
        provenance: &provenance,
        radix_lanes: &radix_lanes,
        gpu_builtins: &[],
        cli_program: None,
        display_tokens: &display_tokens,
        interner: &interner,
    };

    let maps = LoweringContextMaps::collect(view);

    assert_eq!(
        maps.frozen
            .consts
            .imported_constant_bindings
            .get(&imported_def),
        Some(&InterfaceConstValue::Int(5)),
        "selective const values attach to the local import definition, including aliases",
    );
}

/// Collected recording facts for the unit's single aliased import item.
struct Recorded {
    /// `verb → synthesized external-definition id` under the import item.
    exports: FxHashMap<Symbol, DefId>,
    /// External identities recorded for those synthesized ids.
    identities: Vec<MirExternalFunctionIdentity>,
    /// Call targets carried on the item's provider import.
    provider_targets: Option<FxHashMap<Symbol, DefId>>,
    /// Imported error channels available to direct call lowering.
    function_errors: FxHashMap<DefId, MirType>,
}

fn collected(unit: &ImportUnit) -> Recorded {
    let view = AnalyzedModuleApplicationView {
        stamp: AnalysisStamp::from_persisted(1),
        hir: &unit.hir,
        types: &unit.types,
        shape_obligations: &ShapeObligationTable::default(),
        kernel_requirements: &KernelRequirementsReport::default(),
        kernel_eligibility: &radix_semantic::passes::kernel_eligibility::KernelEligibilityReport::default(),
        tensor_edge_policies: &TensorEdgePolicyTable::default(),
        resolver: &unit.resolver,
        annotation_contracts: &AnnotationContractMetadata::default(),
        libraries: &LibraryRegistry::default(),
        function_facts: &FunctionFactTable::default(),
        resolved_uses: &ResolvedUseIndex::default(),
        qualified_identities: &QualifiedIdentityTable::default(),
        package_import_identities: Some(&unit.identities),
        provenance: &FunctionProvenanceTable::default(),
        radix_lanes: &RadixLaneMetadata::default(),
        gpu_builtins: &[],
        cli_program: None,
        display_tokens: &DisplayTokens::latin(),
        interner: &unit.interner,
    };
    let maps = LoweringContextMaps::collect(view);
    let provider_targets = maps
        .frozen
        .imports
        .provider_imports
        .get(&unit.import_item_def_id)
        .and_then(|import| import.file_interface_functions.clone());
    let exports = provider_targets.clone().unwrap_or_default();
    let identities = exports
        .values()
        .filter_map(|def| {
            maps.validation
                .external_function_identities
                .get(def)
                .cloned()
        })
        .collect();
    let function_errors = maps.frozen.callables.function_errors.clone();
    Recorded { exports, identities, provider_targets, function_errors }
}

/// Named alias: `importa ex "./ops" ops ut o` — the identity map is keyed by
/// the binding `o`, so the recording must resolve through `o`. A lookup
/// through the original name `ops` finds only the decoy row (whose module
/// installs no file interface), so today's `import_item.name` lookup records
/// nothing.
#[test]
fn aliased_named_import_records_identity_under_the_binding() {
    let mut unit = import_unit("ops", Some("o"), "o", true, false);
    let recorded = collected(&unit);

    let verb = unit.interner.intern(VERB);
    assert!(
        recorded.exports.contains_key(&verb),
        "aliased import must record its verb exports under the binding: {:?}",
        recorded.exports
    );
    assert_eq!(recorded.identities, vec![binding_identity()]);
    assert_eq!(
        recorded.provider_targets.map(|targets| targets.len()),
        Some(1),
        "provider import must carry the binding-resolved call targets"
    );
}

#[test]
fn package_imported_failable_signature_lowers_as_try_call() {
    let mut unit = import_unit("ops", Some("o"), "o", false, true);
    let recorded = collected(&unit);
    let verb = unit.interner.intern(VERB);
    let imported_def = recorded.exports[&verb];
    let error_ty = unit.types.primitive(Primitive::String);

    assert_eq!(recorded.function_errors.get(&imported_def), Some(&MirType::semantic(error_ty)));

    let mut context = FunctionBuilderContext::empty();
    context.frozen_mut().callables.function_errors = recorded.function_errors.clone();
    let mut builder = FunctionBuilder::for_function(
        &unit.types,
        Some(MirType::semantic(error_ty)),
        context,
        MirFunctionId(0),
        None,
        None,
    );
    let entry = builder.fresh_block(Span::default());
    builder.switch_to(entry);
    let call = HirExpression {
        id: HirId(2),
        kind: HirExpressionKind::Path(imported_def),
        ty: Some(error_ty),
        span: Span::default(),
    };

    assert!(
        builder
            .lower_definition_call(imported_def, Vec::new(), Vec::new(), None, 0, &call)
            .is_some()
    );
    assert!(matches!(
        builder.blocks[entry.0 as usize].terminator.as_ref().map(|terminator| &terminator.kind),
        Some(MirTerminatorKind::TryCall { callee: MirCallee::Definition { source, .. }, .. }) if *source == imported_def
    ));
}

/// Wildcard alias: `importa ex "./ops" * ut o` — the HIR item spells the
/// binding in both slots, so the recording must keep finding the identity
/// through the effective binding (a same-value path today).
#[test]
fn wildcard_alias_import_records_identity_under_the_binding() {
    let mut unit = import_unit("o", Some("o"), "o", false, false);
    let recorded = collected(&unit);

    let verb = unit.interner.intern(VERB);
    assert!(
        recorded.exports.contains_key(&verb),
        "wildcard-alias import must record its verb exports under the binding: {:?}",
        recorded.exports
    );
    assert_eq!(recorded.identities, vec![binding_identity()]);
    assert_eq!(
        recorded.provider_targets.map(|targets| targets.len()),
        Some(1),
        "provider import must carry the binding-resolved call targets"
    );
}

/// An imported class with several size parameters keeps its declaration
/// parameter list in order, and a field projection through an `Applied`
/// instance substitutes those arguments into the field shape.
///
/// The interface is installed the way a library module reaches a consumer:
/// `struct_type_params` comes from the struct export, not from a local class
/// declaration. The field shape names the last two parameters, so a missing
/// parameter, a reordered list, or a truncated `Applied` argument list makes
/// the `[C, P]` field shape differ from `[8, 4]` and the program fails
/// validation.
#[test]
fn imported_size_generic_struct_registers_ordered_params_and_validates_projection() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let mut resolver = Resolver::new();
    let param_names = ["D", "QD", "KVD", "F", "H", "C", "P"];
    let size_param = |name: &str| InterfaceGenericParam::new(name, GenericParamKind::Size);
    let tensor = |axes: Vec<&str>| {
        InterfaceTypeSnapshot::Tensor(
            Box::new(InterfaceTypeSnapshot::Primitive(Primitive::Float)),
            InterfaceIndexSnapshot::Tuple(
                axes.into_iter()
                    .map(|axis| InterfaceIndexSnapshot::Param(axis.to_owned()))
                    .collect(),
            ),
        )
    };
    let field = |name: &str, ty: InterfaceTypeSnapshot| InterfaceStructField {
        name: name.to_owned(),
        ty,
        optional: false,
        required: true,
        default: None,
        modifier: None,
        visibility: radix_syntax::MemberVisibility::Public,
    };
    let mut interface = FileInterface::new();
    interface.insert(FileExport {
        name: "Workspace".to_owned(),
        kind: FileExportKind::Struct(InterfaceStructExport {
            is_json: false,
            implements: Vec::new(),
            name: "Workspace".to_owned(),
            params: param_names.iter().map(|name| size_param(name)).collect(),
            fields: vec![field("hcdom", tensor(vec!["C", "P"])), field("k", tensor(vec!["KVD"]))],
            methods: Vec::new(),
            annotation_contract: None,
        }),
    });
    resolver
        .set_file_interfaces_from_snapshots(
            &BTreeMap::from([("decode_token".to_owned(), interface)]),
            &mut interner,
            &mut types,
        )
        .expect("the package struct interface installs");
    let namespace = interner.intern("decode_token");
    let (owner_def, _, _, imported_params) = resolver
        .imported_file_structs_for_namespace(namespace)
        .into_iter()
        .next()
        .expect("the package exports Workspace");
    assert_eq!(
        imported_params
            .iter()
            .map(|param| interner.resolve(*param))
            .collect::<Vec<_>>(),
        param_names.to_vec(),
        "the imported struct must carry its declaration params in order"
    );

    let dims = [64, 64, 32, 64, 2, 8, 4].map(|value| types.intern_index(IndexExpr::Literal(value)));
    let nominal = types.find_struct(owner_def).expect("Workspace type");
    let applied =
        MirType::semantic(types.intern(Type::Applied(nominal, dims.iter().copied().map(AppliedArg::Size).collect())));
    let expected_shape = types.intern_index(IndexExpr::Tuple(vec![dims[5], dims[6]]));
    let expected = MirType::semantic(types.tensor_with_shape(types.primitive(Primitive::Float), expected_shape));
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));
    let field = interner.intern("hcdom");

    let path = interner.intern("gradus:decode_token");
    let binding = interner.intern("dt");
    let import_def = DefId(50);
    let hir = HirModule {
        items: vec![HirItem {
            id: HirId(1),
            def_id: DefId(51),
            annotations: Vec::new(),
            kind: HirItemKind::Import(HirImport {
                path,
                visibility: Visibility::Private,
                items: vec![HirImportItem { def_id: import_def, name: binding, alias: None }],
                selective: false,
                target: None,
            }),
            span: Span::default(),
        }],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let view = AnalyzedModuleApplicationView {
        stamp: AnalysisStamp::from_persisted(1),
        hir: &hir,
        types: &types,
        shape_obligations: &ShapeObligationTable::default(),
        kernel_requirements: &KernelRequirementsReport::default(),
        kernel_eligibility: &radix_semantic::passes::kernel_eligibility::KernelEligibilityReport::default(),
        tensor_edge_policies: &TensorEdgePolicyTable::default(),
        resolver: &resolver,
        annotation_contracts: &AnnotationContractMetadata::default(),
        libraries: &LibraryRegistry::default(),
        function_facts: &FunctionFactTable::default(),
        resolved_uses: &ResolvedUseIndex::default(),
        qualified_identities: &QualifiedIdentityTable::default(),
        package_import_identities: None,
        provenance: &FunctionProvenanceTable::default(),
        radix_lanes: &RadixLaneMetadata::default(),
        gpu_builtins: &[],
        cli_program: None,
        display_tokens: &DisplayTokens::latin(),
        interner: &interner,
    };
    let maps = LoweringContextMaps::collect(view);
    let params = maps
        .validation
        .struct_type_params
        .get(&owner_def)
        .expect("the imported struct registers its declaration params");
    assert_eq!(
        params
            .iter()
            .map(|param| interner.resolve(*param))
            .collect::<Vec<_>>(),
        param_names.to_vec(),
        "lowering must register the imported size params in declaration order"
    );

    let program = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: Vec::new(),
            locals: vec![
                MirLocal {
                    id: radix_mir::MirLocalId(0),
                    ty: applied,
                    name: None,
                    mutable: false,
                    span: Span::default(),
                },
                MirLocal {
                    id: radix_mir::MirLocalId(1),
                    ty: expected,
                    name: None,
                    mutable: false,
                    span: Span::default(),
                },
            ],
            temps: Vec::new(),
            blocks: vec![radix_mir::MirBlock {
                id: radix_mir::MirBlockId(0),
                statements: vec![radix_mir::MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace {
                            base: MirPlaceBase::Local(radix_mir::MirLocalId(1)),
                            projections: Vec::new(),
                        },
                        value: MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Operand(MirOperand::Place(MirPlace {
                                base: MirPlaceBase::Local(radix_mir::MirLocalId(0)),
                                projections: vec![MirProjection::Field(field)],
                            })),
                            ty: expected,
                            span: Span::default(),
                        },
                    },
                    span: Span::default(),
                }],
                terminator: MirTerminator { kind: MirTerminatorKind::Return(None), span: Span::default() },
                span: Span::default(),
            }],
            return_ty: vacuum,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: Span::default(),
        }],
    };
    validate_program(&program, &maps.validation).unwrap_or_else(|errors| {
        panic!("an imported size-generic field projection must validate: {errors:?}");
    });
}

#[test]
fn imported_async_failable_receiver_method_awaits_and_validates() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let mut resolver = Resolver::new();
    let mut interface = FileInterface::new();
    interface.insert(FileExport {
        name: "Socket".to_owned(),
        kind: FileExportKind::Struct(InterfaceStructExport {
            is_json: false,
            implements: Vec::new(),
            name: "Socket".to_owned(),
            params: Vec::new(),
            fields: Vec::new(),
            methods: vec![InterfaceMethodExport {
                name: "read_async".to_owned(),
                callable: InterfaceCallable {
                    mutates_receiver: Some(false),
                    type_params: Vec::new(),
                    tensor_edge_policy_requirements: Vec::new(),
                    params: Vec::new(),
                    ret: Box::new(InterfaceTypeSnapshot::Option(Box::new(InterfaceTypeSnapshot::Primitive(
                        Primitive::Bytes,
                    )))),
                    err: Some(Box::new(InterfaceTypeSnapshot::Primitive(Primitive::String))),
                    is_async: true,
                    is_generator: false,
                    eligibility: None,
                    device: None,
                    is_capturing: false,
                    is_pure: false,
                    is_readonly: false,
                    is_static: false,
                },
                visibility: radix_syntax::MemberVisibility::Public,
                unavailable: Vec::new(),
            }],
            annotation_contract: None,
        }),
    });
    resolver
        .set_file_interfaces_from_snapshots(
            &BTreeMap::from([("connection".to_owned(), interface)]),
            &mut interner,
            &mut types,
        )
        .expect("the package method interface installs");
    let namespace = interner.intern("connection");
    let (owner_def, _, imported_methods, _) = resolver
        .imported_file_structs_for_namespace(namespace)
        .into_iter()
        .next()
        .expect("the package exports Socket");
    let imported_method = imported_methods
        .iter()
        .find(|method| interner.resolve(method.name) == "read_async")
        .expect("the package exports the async method");
    let payload_ty = match types.get(imported_method.sig.ret) {
        Type::PromiseFailable(payload, _) => *payload,
        other => panic!("async failable method has promise result: {other:?}"),
    };
    let error_ty = types.primitive(Primitive::String);
    let target_def = DefId(190);
    let import_def = DefId(50);
    let path = interner.intern("norma:net/connection");
    let binding = interner.intern("connection");
    let hir = HirModule {
        items: vec![HirItem {
            id: HirId(1),
            def_id: DefId(51),
            annotations: Vec::new(),
            kind: HirItemKind::Import(HirImport {
                path,
                visibility: Visibility::Private,
                items: vec![HirImportItem { def_id: import_def, name: binding, alias: None }],
                selective: false,
                target: None,
            }),
            span: Span::default(),
        }],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let identities = PackageImportIdentities {
        product: "probe".to_owned(),
        module_segments: vec!["main".to_owned()],
        imports: BTreeMap::from([(
            "connection".to_owned(),
            vec!["norma".to_owned(), "net".to_owned(), "connection".to_owned()],
        )]),
        device_interfaces: BTreeMap::new(),
        method_targets: std::collections::HashMap::from([((owner_def, "read_async".to_owned()), target_def)]),
    };
    let method_name = interner.intern("read_async");
    let view = AnalyzedModuleApplicationView {
        stamp: AnalysisStamp::from_persisted(1),
        hir: &hir,
        types: &types,
        shape_obligations: &ShapeObligationTable::default(),
        kernel_requirements: &KernelRequirementsReport::default(),
        kernel_eligibility: &radix_semantic::passes::kernel_eligibility::KernelEligibilityReport::default(),
        tensor_edge_policies: &TensorEdgePolicyTable::default(),
        resolver: &resolver,
        annotation_contracts: &AnnotationContractMetadata::default(),
        libraries: &LibraryRegistry::default(),
        function_facts: &FunctionFactTable::default(),
        resolved_uses: &ResolvedUseIndex::default(),
        qualified_identities: &QualifiedIdentityTable::default(),
        package_import_identities: Some(&identities),
        provenance: &FunctionProvenanceTable::default(),
        radix_lanes: &RadixLaneMetadata::default(),
        gpu_builtins: &[],
        cli_program: None,
        display_tokens: &DisplayTokens::latin(),
        interner: &interner,
    };
    let maps = LoweringContextMaps::collect(view);
    let signature = maps.validation.functions[&target_def].clone();
    assert_eq!(signature.return_ty, MirType::semantic(payload_ty));
    assert_eq!(signature.error_ty, Some(MirType::semantic(error_ty)));
    assert_eq!(maps.frozen.callables.function_async.get(&target_def), Some(&true));
    assert_eq!(
        maps.frozen.callables.function_errors.get(&target_def),
        Some(&MirType::semantic(error_ty))
    );

    let socket_ty = types.find_struct(owner_def).expect("imported Socket type");
    let mut context = FunctionBuilderContext::empty();
    context.interner = Some(&interner);
    context.frozen = Arc::clone(&maps.frozen);
    let mut builder =
        FunctionBuilder::for_function(&types, Some(MirType::semantic(error_ty)), context, MirFunctionId(0), None, None);
    let span = Span::default();
    let entry = builder.fresh_block(span);
    builder.switch_to(entry);
    let receiver_def = DefId(702);
    let receiver_local = builder.next_local_id();
    builder.storage.locals.push(MirLocal {
        id: receiver_local,
        name: None,
        ty: MirType::semantic(socket_ty),
        mutable: false,
        span,
    });
    builder.bindings.insert(
        receiver_def,
        LocalBinding { local: receiver_local, ty: MirType::semantic(socket_ty) },
    );
    let destination = builder.next_local_id();
    builder.storage.locals.push(MirLocal {
        id: destination,
        name: None,
        ty: MirType::semantic(payload_ty),
        mutable: false,
        span,
    });
    let receiver =
        HirExpression { id: HirId(2), kind: HirExpressionKind::Path(receiver_def), ty: Some(socket_ty), span };
    let call = HirExpression {
        id: HirId(3),
        kind: HirExpressionKind::MethodCall(Box::new(receiver.clone()), method_name, Vec::new(), Vec::new(), None),
        ty: Some(imported_method.sig.ret),
        span,
    };
    builder
        .lower_await_store(
            &call,
            MirPlace::local(destination),
            MirType::semantic(payload_ty),
            radix_hir::HirStoreSite {
                kind: radix_hir::HirStoreKind::AwaitBinding,
                slot: None,
                inferred_from: None,
                inferred_text: None,
            },
            span,
        )
        .expect("the awaited package method lowers");
    assert!(builder.errors.is_empty(), "lowering errors: {:?}", builder.errors);
    builder.terminate_current(MirTerminatorKind::Return(None), span);
    let blocks = builder.finish_blocks();
    let function = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: Vec::new(),
        locals: builder.storage.locals,
        temps: builder.temps,
        blocks,
        return_ty: MirType::semantic(types.primitive(Primitive::Void)),
        error_ty: Some(MirType::semantic(error_ty)),
        is_async: true,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };
    let program = MirProgram { functions: vec![function] };
    let mut validation = MirValidationContext::new(&types);
    validation.interner = MirInterner::Borrowed(&interner);
    validation.functions.insert(target_def, signature);
    validate_program(&program, &validation).expect("lowered awaited failable method MIR validates");
}

/// The `@ json` wire name is the annotation literal's decoded text, not its
/// interned payload: the lexer stores literal contents undecoded, so `«a\\b»`
/// interns as four characters while the wire key it names is the three
/// characters `a\b`. Both payload shapes (stored string and expression
/// literal) decode identically, and the corpus exemplar
/// `behavior/json-genus/backslash-wire-key-keeps-one-backslash` pins the
/// end-to-end decode.
#[test]
fn json_annotation_nomen_decodes_the_literal_payload() {
    let mut interner = Interner::new();
    let family = interner.intern("json");
    let field_name = interner.intern("name");
    // Raw payload of «a\\b»: the authored escape pair is still two characters.
    let raw = interner.intern("a\\\\b");
    let span = radix_lexer::Span::default();

    let stored = HirAnnotation::with_fields(
        family,
        vec![radix_hir::HirAnnotationField { name: field_name, value: HirAnnotationValue::String(raw), span }],
        span,
    );
    assert_eq!(json_annotation_nomen(&[stored], &interner), Some("a\\b".to_owned()));

    let literal = HirAnnotation::with_fields(
        family,
        vec![radix_hir::HirAnnotationField {
            name: field_name,
            value: HirAnnotationValue::Expr(Box::new(HirExpression {
                id: HirId(1),
                kind: HirExpressionKind::Literal(radix_hir::HirLiteral::String(raw)),
                ty: None,
                span,
            })),
            span,
        }],
        span,
    );
    assert_eq!(json_annotation_nomen(&[literal], &interner), Some("a\\b".to_owned()));
}
