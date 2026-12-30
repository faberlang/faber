use super::*;
use radix_diagnostics::Span;
use radix_hir::{HirItem, HirModule, HirPresentation, HirTypeAlias};
use radix_hir_fhir::artifact::{
    DisplayTokensWire, FunctionFactTableWire, FunctionProvenanceTableWire, KernelEligibilityWire,
    KernelRequirementsWire, ResolverSnapshot, SourceIdentity,
};
use radix_hir_fhir::loaded::{ProviderMetadata, UnitMetadata};
use radix_lexer::Interner;
use radix_runtime_contract::display_tokens::DisplayTokens;
use radix_types::{Primitive, TypeTable};

fn empty_resolver() -> ResolverSnapshot {
    ResolverSnapshot {
        namespace_exports: Vec::new(),
        file_interfaces: Vec::new(),
        used_namespaces: Vec::new(),
        imported_nominal_types: Vec::new(),
        ambiguous_imported_nominal_types: Vec::new(),
        conversion_rows: Vec::new(),
        module_bindings: Vec::new(),
        selective_shader_contract_roles: Vec::new(),
    }
}

fn make_provider(has_item: bool, nested: BTreeMap<String, LoadedProviderEntry>) -> LoadedProvider {
    let mut interner = Interner::new();
    let types = TypeTable::new();
    let mut items = Vec::new();
    if has_item {
        let name = interner.intern("Marker");
        let ty = types.primitive(Primitive::Int);
        items.push(HirItem {
            annotations: Vec::new(),
            id: HirId(1),
            def_id: DefId(1),
            kind: HirItemKind::TypeAlias(HirTypeAlias {
                name,
                type_params: Vec::new(),
                ty,
            }),
            span: Span::new(0, 0),
        });
    }
    LoadedProvider {
        artifact: ProviderMetadata {
            conversation_constructor: None,
            hir: HirModule {
                items,
                entry: None,
                entry_annotations: Vec::new(),
                entry_args_name: None,
                entry_is_async: false,
            },
            resolver: empty_resolver(),
        },
        types,
        interner,
        tensor_edge_policies: Default::default(),
        shape_obligations: Default::default(),
        radix_lanes: Vec::new(),
        kernel_eligibility: KernelEligibilityWire::default(),
        nested,
        local_constant_facts: Vec::new(),
    }
}

fn make_unit(path: &str, provider_units: BTreeMap<String, LoadedProviderEntry>) -> LoadedUnit {
    LoadedUnit {
        artifact: UnitMetadata {
            schema_version: 1,
            shape_hash: 0,
            source_identity: SourceIdentity {
                relative_path: path.to_owned(),
                content_hash: String::new(),
            },
            hir: HirModule {
                items: Vec::new(),
                entry: None,
                entry_annotations: Vec::new(),
                entry_args_name: None,
                entry_is_async: false,
            },
            presentation: HirPresentation::empty(),
            local_constant_facts: Vec::new(),
            cli_program: None,
            radix_lanes: Vec::new(),
            resolver: empty_resolver(),
            libraries: LibraryRegistry::default(),
            function_facts: FunctionFactTableWire {
                entries: Vec::new(),
                entry: None,
            },
            callable_discipline: Vec::new(),
            resolved_uses: Vec::new(),
            analysis_stamp: 0,
            gpu_builtins: Vec::new(),
            capability_provenance: FunctionProvenanceTableWire::default(),
            kernel_requirements: KernelRequirementsWire::default(),
            kernel_eligibility: KernelEligibilityWire::default(),
            display_tokens: DisplayTokensWire {
                true_: "verum".to_owned(),
                false_: "falsum".to_owned(),
                none: "nihil".to_owned(),
                tuple: "iuncta".to_owned(),
            },
            conversation_constructor: None,
            discard_binding_exprs: Vec::new(),
            deprecations: Default::default(),
        },
        types: TypeTable::new(),
        interner: Interner::new(),
        tensor_edge_policies: Default::default(),
        shape_obligations: Default::default(),
        provider_units,
        failable_facts: Default::default(),
        cli_program: None,
        display_tokens: DisplayTokens::latin(),
    }
}

fn provider_spec(binding: &str, provider: &str, module: &[&str]) -> EmitterProvider {
    EmitterProvider {
        binding: binding.to_owned(),
        selective: false,
        provider: provider.to_owned(),
        module: module.iter().map(|s| (*s).to_owned()).collect(),
        visibility: "private".to_owned(),
    }
}

fn make_module(source: &str, segments: &[&str], providers: Vec<EmitterProvider>) -> EmitterModule {
    EmitterModule {
        source: source.to_owned(),
        segments: segments.iter().map(|s| (*s).to_owned()).collect(),
        document: source.to_owned(),
        imports: Vec::new(),
        providers,
        module_digest: None,
        kind: "module".to_owned(),
        owner: None,
        unit_id: None,
    }
}

fn make_package(entry: Option<&str>, modules: Vec<EmitterModule>) -> EmitterPackage {
    EmitterPackage {
        version: 1,
        manifest: None,
        entry: entry.map(str::to_owned),
        modules,
        device: None,
        test_focus: None,
    }
}

fn vecs(parts: &[&str]) -> Vec<String> {
    parts.iter().map(|s| (*s).to_owned()).collect()
}

#[test]
fn carried_builtin_lookup_accepts_authored_faber_spelling() {
    let mut provider = EmitterProvider {
        binding: "proto".into(),
        selective: false,
        provider: "norma".into(),
        module: vec!["emitter".into(), "protocol".into()],
        visibility: "private".into(),
    };
    let keys = crate::package::provider_lookup_keys(&provider);
    assert_eq!(keys[0], "norma:emitter:protocol");
    assert_eq!(keys[1], "norma:emitter/protocol");
    assert!(keys.iter().any(|key| key == "faber:emitter/protocol"));

    provider.provider = "other".into();
    assert!(
        crate::package::provider_lookup_keys(&provider)
            .iter()
            .all(|key| !key.starts_with("faber:"))
    );
}

fn mount(output: &[&str], provider: &str, canonical: &[&str]) -> Mount {
    Mount {
        output: output.iter().map(|s| (*s).to_owned()).collect(),
        provider: provider.to_owned(),
        canonical: canonical.iter().map(|s| (*s).to_owned()).collect(),
    }
}

#[test]
fn external_norma_preserves_canonical_console_and_nested_paths() {
    let mounts = [
        mount(&["__faber_compat_console_0"], "norma", &["console"]),
        mount(&["http"], "norma", &["http"]),
        mount(&["http", "client"], "norma", &["http", "client"]),
        mount(&["other"], "other", &["other"]),
    ];
    let plan = validate_mounts(&mounts, &[]).expect("compatible mounts");
    assert_eq!(
        plan.get(&vec!["__faber_compat_console_0".to_owned()]),
        Some(&vec!["console".to_owned()])
    );
    assert_eq!(
        plan.get(&vec!["http".to_owned(), "client".to_owned()]),
        Some(&vec!["http".to_owned(), "client".to_owned()])
    );
    assert!(!plan.contains_key(&vec!["other".to_owned()]));
}

#[test]
fn external_norma_refuses_local_and_foreign_provider_conflicts() {
    let norma = mount(&["value"], "norma", &["value"]);
    assert!(validate_mounts(&[norma.clone()], &[vec!["value".to_owned()]]).is_err());
    let foreign = mount(&["value"], "another", &["value"]);
    assert!(validate_mounts(&[norma.clone(), foreign], &[]).is_err());
    let foreign_child = mount(&["value", "child"], "another", &["value", "child"]);
    assert!(validate_mounts(&[norma, foreign_child], &[]).is_err());
}

#[test]
fn external_norma_canonicalizes_faber_alias_provider_mounts() {
    let direct = mount(&["value"], "norma", &["value"]);
    let transitive_alias = mount(&["value"], "faber", &["value"]);
    let plan = validate_mounts(&[direct, transitive_alias.clone()], &[])
        .expect("faber:* alias shares canonical Norma identity");
    assert_eq!(
        plan.get(&vec!["value".to_owned()]),
        Some(&vec!["value".to_owned()])
    );

    // A real foreign provider still conflicts against a faber:* mount.
    let foreign = mount(&["value"], "another", &["value"]);
    assert!(validate_mounts(&[transitive_alias, foreign], &[]).is_err());
}

#[test]
fn collect_mounts_recurses_and_normalizes_nested_faber_aliases() {
    let mut http_client_nested = BTreeMap::new();
    http_client_nested.insert(
        "norma:json:solve".to_owned(),
        LoadedProviderEntry::Unit(Box::new(make_provider(true, BTreeMap::new()))),
    );
    http_client_nested.insert(
        "faber:skipped/failed".to_owned(),
        LoadedProviderEntry::Failed {
            message: "unavailable".to_owned(),
        },
    );

    let mut empty_nested = BTreeMap::new();
    empty_nested.insert(
        "faber:emitter/protocol".to_owned(),
        LoadedProviderEntry::Unit(Box::new(make_provider(true, BTreeMap::new()))),
    );

    let mut root_nested = BTreeMap::new();
    root_nested.insert(
        "faber:http/client".to_owned(),
        LoadedProviderEntry::Unit(Box::new(make_provider(true, http_client_nested))),
    );
    root_nested.insert(
        "norma:empty".to_owned(),
        LoadedProviderEntry::Unit(Box::new(make_provider(false, empty_nested))),
    );
    let root = make_provider(false, root_nested);

    let mut mounts = Vec::new();
    collect_mounts(
        &root,
        vecs(&["__faber_compat_console_0"]),
        "faber",
        vecs(&["console"]),
        &NormaModuleRelocations::new(),
        &mut mounts,
    )
    .expect("nested mounts collect cleanly");

    let collected: Vec<(&str, &[String], &[String])> = mounts
        .iter()
        .map(|m| {
            (
                m.provider.as_str(),
                m.output.as_slice(),
                m.canonical.as_slice(),
            )
        })
        .collect();
    assert_eq!(
        collected,
        vec![
            (
                "norma",
                vecs(&["http", "client"]).as_slice(),
                vecs(&["http", "client"]).as_slice()
            ),
            (
                "norma",
                vecs(&["json", "solve"]).as_slice(),
                vecs(&["json", "solve"]).as_slice()
            ),
            (
                "norma",
                vecs(&["emitter", "protocol"]).as_slice(),
                vecs(&["emitter", "protocol"]).as_slice()
            ),
        ]
    );
}

#[test]
fn collect_mounts_rejects_invalid_nested_norma_segment() {
    let mut nested = BTreeMap::new();
    nested.insert(
        "faber:http/fn".to_owned(),
        LoadedProviderEntry::Unit(Box::new(make_provider(true, BTreeMap::new()))),
    );
    let root = make_provider(false, nested);

    let mut mounts = Vec::new();
    let err = collect_mounts(
        &root,
        vecs(&["http"]),
        "norma",
        vecs(&["http"]),
        &NormaModuleRelocations::new(),
        &mut mounts,
    )
    .expect_err("keyword segment must be rejected");
    assert_eq!(
        err.message,
        "invalid provider module identity for external Norma"
    );
}

#[test]
fn plan_collects_nested_external_norma_and_faber_alias_mounts() {
    let mut http_nested = BTreeMap::new();
    http_nested.insert(
        "faber:http/client".to_owned(),
        LoadedProviderEntry::Unit(Box::new(make_provider(true, BTreeMap::new()))),
    );
    http_nested.insert(
        "norma:http/codec".to_owned(),
        LoadedProviderEntry::Unit(Box::new(make_provider(true, BTreeMap::new()))),
    );

    let mut entry_providers = BTreeMap::new();
    entry_providers.insert(
        "norma:console".to_owned(),
        LoadedProviderEntry::Unit(Box::new(make_provider(true, BTreeMap::new()))),
    );
    entry_providers.insert(
        "norma:http".to_owned(),
        LoadedProviderEntry::Unit(Box::new(make_provider(false, http_nested))),
    );

    let mut sibling_providers = BTreeMap::new();
    sibling_providers.insert(
        "faber:http/client".to_owned(),
        LoadedProviderEntry::Unit(Box::new(make_provider(true, BTreeMap::new()))),
    );

    let package = make_package(
        Some("src/main.fab"),
        vec![
            make_module(
                "src/main.fab",
                &["main"],
                vec![
                    provider_spec("console", "norma", &["console"]),
                    provider_spec("http", "norma", &["http"]),
                    provider_spec("ext", "other", &["ext"]),
                ],
            ),
            make_module(
                "src/app.fab",
                &["app"],
                vec![provider_spec("client", "faber", &["http", "client"])],
            ),
        ],
    );
    let units = vec![
        make_unit("src/main.fab", entry_providers),
        make_unit("src/app.fab", sibling_providers),
    ];

    let relocations = NormaModuleRelocations::from([(
        "console".to_owned(),
        "__faber_compat_console_0".to_owned(),
    )]);
    let resolved = plan(&package, &units, &relocations).expect("valid nested plan");
    assert_eq!(resolved.len(), 3);
    assert_eq!(
        resolved.get(&vecs(&["__faber_compat_console_0"])),
        Some(&vecs(&["console"]))
    );
    assert_eq!(
        resolved.get(&vecs(&["http", "client"])),
        Some(&vecs(&["http", "client"]))
    );
    assert_eq!(
        resolved.get(&vecs(&["http", "codec"])),
        Some(&vecs(&["http", "codec"]))
    );
    assert!(!resolved.contains_key(&vecs(&["http"])));
    assert!(!resolved.contains_key(&vecs(&["ext"])));
}

#[test]
fn plan_refuses_conflicting_nested_external_mounts() {
    let make_http_parent = || {
        let mut nested = BTreeMap::new();
        nested.insert(
            "faber:http/client".to_owned(),
            LoadedProviderEntry::Unit(Box::new(make_provider(true, BTreeMap::new()))),
        );
        let mut units = BTreeMap::new();
        units.insert(
            "norma:http".to_owned(),
            LoadedProviderEntry::Unit(Box::new(make_provider(false, nested))),
        );
        units
    };

    // Uncarried foreign provider claiming the same path as a nested faber:* mount.
    let foreign_pkg = make_package(
        Some("src/main.fab"),
        vec![
            make_module(
                "src/main.fab",
                &["main"],
                vec![provider_spec("http", "norma", &["http"])],
            ),
            make_module(
                "src/app.fab",
                &["app"],
                vec![provider_spec("client", "another", &["http", "client"])],
            ),
        ],
    );
    let foreign_units = vec![
        make_unit("src/main.fab", make_http_parent()),
        make_unit("src/app.fab", BTreeMap::new()),
    ];
    let err = plan(&foreign_pkg, &foreign_units, &NormaModuleRelocations::new())
        .expect_err("foreign mount must conflict with nested faber:* mount");
    assert_eq!(
        err.message,
        "external Norma module `http::client` conflicts with provider `another`"
    );

    // Non-entry local package module claiming the same path as a nested faber:* mount.
    let local_pkg = make_package(
        Some("src/main.fab"),
        vec![
            make_module(
                "src/main.fab",
                &["main"],
                vec![provider_spec("http", "norma", &["http"])],
            ),
            make_module("src/http/client.fab", &["http", "client"], Vec::new()),
        ],
    );
    let local_units = vec![
        make_unit("src/main.fab", make_http_parent()),
        make_unit("src/http/client.fab", BTreeMap::new()),
    ];
    let err = plan(&local_pkg, &local_units, &NormaModuleRelocations::new())
        .expect_err("local module must conflict with nested faber:* mount");
    assert_eq!(
        err.message,
        "external Norma module `http::client` conflicts with a package module"
    );

    // Two distinct carried nested providers claiming the same canonical mount.
    let mut wrap_nested = BTreeMap::new();
    wrap_nested.insert(
        "other:shared".to_owned(),
        LoadedProviderEntry::Unit(Box::new(make_provider(true, BTreeMap::new()))),
    );
    let mut root_nested = BTreeMap::new();
    root_nested.insert(
        "faber:shared".to_owned(),
        LoadedProviderEntry::Unit(Box::new(make_provider(true, BTreeMap::new()))),
    );
    let mut nested_units = BTreeMap::new();
    nested_units.insert(
        "norma:wrap".to_owned(),
        LoadedProviderEntry::Unit(Box::new(make_provider(false, wrap_nested))),
    );
    nested_units.insert(
        "norma:root".to_owned(),
        LoadedProviderEntry::Unit(Box::new(make_provider(false, root_nested))),
    );
    let nested_pkg = make_package(
        Some("src/main.fab"),
        vec![make_module(
            "src/main.fab",
            &["main"],
            vec![
                provider_spec("wrap", "norma", &["wrap"]),
                provider_spec("root", "norma", &["root"]),
            ],
        )],
    );
    let err = plan(
        &nested_pkg,
        &[make_unit("src/main.fab", nested_units)],
        &NormaModuleRelocations::new(),
    )
    .expect_err("nested foreign provider must conflict with nested faber:* mount");
    assert_eq!(
        err.message,
        "external Norma module `shared` conflicts with provider `other`"
    );
}

#[test]
fn relocates_colliding_norma_provider_root_away_from_local_module() {
    let mut entry_providers = BTreeMap::new();
    entry_providers.insert(
        "norma:hir/envelope".to_owned(),
        LoadedProviderEntry::Unit(Box::new(make_provider(true, BTreeMap::new()))),
    );
    entry_providers.insert(
        "norma:value".to_owned(),
        LoadedProviderEntry::Unit(Box::new(make_provider(true, BTreeMap::new()))),
    );

    let package = make_package(
        Some("src/main.fab"),
        vec![
            make_module(
                "src/main.fab",
                &["main"],
                vec![
                    provider_spec("envelope", "norma", &["hir", "envelope"]),
                    provider_spec("value", "norma", &["value"]),
                ],
            ),
            make_module("src/hir.fab", &["hir"], Vec::new()),
        ],
    );
    let units = vec![
        make_unit("src/main.fab", entry_providers),
        make_unit("src/hir.fab", BTreeMap::new()),
    ];

    let relocations = norma_module_relocations(&package, &units);
    assert_eq!(
        relocations.get("hir").map(String::as_str),
        Some("__faber_compat_hir_0")
    );
    assert!(!relocations.contains_key("value"));

    let resolved = plan(&package, &units, &relocations).expect("relocated mount succeeds");
    assert_eq!(
        resolved.get(&vecs(&["__faber_compat_hir_0", "envelope"])),
        Some(&vecs(&["hir", "envelope"]))
    );
    assert_eq!(resolved.get(&vecs(&["value"])), Some(&vecs(&["value"])));
    assert!(!resolved.contains_key(&vecs(&["hir", "envelope"])));

    // Emitted module tree places the local `hir` module and the relocated
    // external Norma re-export under disjoint `pub mod` roots.
    let mut tree = ModuleNode::default();
    tree.insert(
        &vecs(&["hir"]),
        "pub fn local_marker() -> i64 { 1 }\n".to_owned(),
    );
    let output_segments = vecs(&["__faber_compat_hir_0", "envelope"]);
    let canonical = resolved.get(&output_segments).unwrap();
    tree.insert(
        &output_segments,
        format!("pub use faber_gen_norma::{}::*;\n", canonical.join("::")),
    );
    let rendered = tree.render(0);
    assert!(rendered.contains("pub mod hir {"), "{rendered}");
    assert!(
        rendered.contains("pub mod __faber_compat_hir_0 {"),
        "{rendered}"
    );
    assert!(
        rendered.contains("pub use faber_gen_norma::hir::envelope::*;"),
        "{rendered}"
    );
}

#[test]
fn relocates_nested_norma_provider_root_colliding_with_local_module() {
    let mut outer_nested = BTreeMap::new();
    outer_nested.insert(
        "faber:hir/envelope".to_owned(),
        LoadedProviderEntry::Unit(Box::new(make_provider(true, BTreeMap::new()))),
    );
    let mut entry_providers = BTreeMap::new();
    entry_providers.insert(
        "norma:outer".to_owned(),
        LoadedProviderEntry::Unit(Box::new(make_provider(false, outer_nested))),
    );

    let package = make_package(
        Some("src/main.fab"),
        vec![
            make_module(
                "src/main.fab",
                &["main"],
                vec![provider_spec("outer", "norma", &["outer"])],
            ),
            make_module("src/hir.fab", &["hir"], Vec::new()),
        ],
    );
    let units = vec![
        make_unit("src/main.fab", entry_providers),
        make_unit("src/hir.fab", BTreeMap::new()),
    ];

    let relocations = norma_module_relocations(&package, &units);
    assert_eq!(
        relocations.get("hir").map(String::as_str),
        Some("__faber_compat_hir_0")
    );
    let resolved = plan(&package, &units, &relocations).expect("nested relocation succeeds");
    assert_eq!(
        resolved.get(&vecs(&["__faber_compat_hir_0", "envelope"])),
        Some(&vecs(&["hir", "envelope"]))
    );
}

#[test]
fn relocates_only_colliding_norma_root_and_preserves_foreign_conflict() {
    let mut entry_providers = BTreeMap::new();
    entry_providers.insert(
        "norma:hir/envelope".to_owned(),
        LoadedProviderEntry::Unit(Box::new(make_provider(true, BTreeMap::new()))),
    );
    let package = make_package(
        Some("src/main.fab"),
        vec![make_module(
            "src/main.fab",
            &["main"],
            vec![
                provider_spec("envelope", "norma", &["hir", "envelope"]),
                provider_spec("foreign", "other", &["hir", "envelope"]),
            ],
        )],
    );
    let units = vec![make_unit("src/main.fab", entry_providers)];

    // No local `hir` module means Norma is not relocated and the foreign
    // provider conflict is still rejected.
    let relocations = norma_module_relocations(&package, &units);
    assert!(relocations.is_empty());
    let err =
        plan(&package, &units, &relocations).expect_err("foreign conflict must remain rejected");
    assert_eq!(
        err.message,
        "external Norma module `hir::envelope` conflicts with provider `other`"
    );
}
