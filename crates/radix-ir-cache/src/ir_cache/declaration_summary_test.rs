use std::collections::BTreeMap;

use radix_module::codegen::Target;
use radix_module::driver::{AnalyzeRequest, Config, ModuleImportContract, Session, analyze_source};
use radix_module::file_interface::{
    DeviceSourceBodies, FileExport, FileExportKind, FileInterface, InterfaceAssocSizeSupply,
    InterfaceAssocSizeSupplyRow, InterfaceBodyChannel, InterfaceCallable, InterfaceCanonicalBody,
    InterfaceConstValue, InterfaceDeprecation, InterfaceDeviceContract, InterfaceDeviceRole,
    InterfaceDeviceVisibility, InterfaceEligibilityContract, InterfaceEligibilityProof,
    InterfaceGenericParam, InterfaceLibraryIdentity, InterfaceMethodExport, InterfaceNominalKind,
    InterfaceNominalType, InterfaceParam, InterfaceStructExport, InterfaceStructField,
    InterfaceTypeSnapshot, InterfaceUnavailable,
};
use radix_module::lexer::Interner;
use radix_module::semantic::{NumericWidth, Primitive, Resolver, SemanticParamMode, TypeTable};
use radix_module::syntax::{GenericParamKind, MemberVisibility};
use radix_types::DeviceMode;

use super::{
    DECLARATION_SUMMARY_SCHEMA_VERSION, DeclarationSummary, DeclarationSummaryError,
    LiveProviderRequirement, MetadataPresence, SummaryBodyChannel, SummaryBodyChannelState,
    SummaryConstValue, SummaryDeclarationKind, SummaryEligibility, SummaryEligibilityProof,
    SummaryExportKind, SummaryFieldDefault, SummaryMemberKind, SummaryVisibility,
    canonical_interface_identity_for_module, project_summaries_into_arenas,
};
use crate::file_interface::{ExportIdentityContext, extract_file_interface_with_identity};
use crate::ir_cache::{LogicalModuleId, PackageInstanceId};

fn analyze(source: &str) -> radix_module::driver::AnalyzedModule {
    let session = Session::new(
        Config::default()
            .with_latin_locale()
            .with_target(Target::HirRust),
    );
    analyze_source(
        &session,
        "provider.fab",
        source,
        AnalyzeRequest {
            cli_program: None,
            contract: ModuleImportContract::default(),
        },
    )
    .expect("provider analysis must succeed")
}

fn analyze_consumer(
    source: &str,
    file_interfaces: BTreeMap<String, FileInterface>,
) -> Result<radix_module::driver::AnalyzedModule, Vec<radix_module::diagnostics::Diagnostic>> {
    let session = Session::new(
        Config::default()
            .with_latin_locale()
            .with_target(Target::HirRust),
    );
    analyze_source(
        &session,
        "consumer.fab",
        source,
        AnalyzeRequest {
            cli_program: None,
            contract: ModuleImportContract {
                file_interfaces,
                ..ModuleImportContract::default()
            },
        },
    )
}

fn module_id(name: &str, version: &str, source_id: &str, path: &str) -> LogicalModuleId {
    let pkg = PackageInstanceId::new(name, version, source_id).expect("valid package id");
    LogicalModuleId::new(pkg, path).expect("valid logical module id")
}

fn round_trip_json(summary: &DeclarationSummary) -> DeclarationSummary {
    let json = summary
        .to_canonical_json()
        .expect("serialize summary to canonical json");
    let decoded =
        DeclarationSummary::from_canonical_json(&json).expect("decode summary from canonical json");
    assert_eq!(decoded, *summary);
    assert_eq!(
        decoded.to_canonical_json().expect("re-encode"),
        json,
        "canonical JSON must be idempotent"
    );
    decoded
}

#[test]
fn unrelated_providers_exporting_same_named_types_never_collide() {
    let source = r"@ publica
genus Item {
    varia signatus value
}

@ publica
functio make_item(signatus v) → Item {
    redde Item { value = v }
}
";
    let analysis_a = analyze(source);
    let analysis_b = analyze(source);

    // Deliberately extract WITHOUT explicit ExportIdentityContext so identity-less local nominals
    // must be anchored from each provider's distinct LogicalModuleId.
    let iface_a = extract_file_interface_with_identity(
        &analysis_a,
        &["Item".to_owned(), "make_item".to_owned()],
        "src/item.fab",
        None,
    )
    .expect("extract provider A");
    let iface_b = extract_file_interface_with_identity(
        &analysis_b,
        &["Item".to_owned(), "make_item".to_owned()],
        "src/item.fab",
        None,
    )
    .expect("extract provider B");

    let mod_a = module_id("alpha", "1.0.0", "path:alpha", "src/item.fab");
    let mod_b = module_id("beta", "1.0.0", "path:beta", "src/item.fab");

    let summary_a = round_trip_json(
        &DeclarationSummary::from_file_interface(mod_a.clone(), &iface_a).expect("summary A"),
    );
    let summary_b = round_trip_json(
        &DeclarationSummary::from_file_interface(mod_b.clone(), &iface_b).expect("summary B"),
    );

    assert_ne!(summary_a.interface_identity, summary_b.interface_identity);
    assert_ne!(
        summary_a.exports["Item"].id, summary_b.exports["Item"].id,
        "owned DeclarationIds must differ across providers"
    );
    assert_eq!(summary_a.exports["Item"].id.module, mod_a);
    assert_eq!(summary_b.exports["Item"].id.module, mod_b);
    assert_eq!(
        summary_a.exports["Item"].id.kind,
        SummaryDeclarationKind::Struct
    );
    assert_ne!(
        summary_a.digest().expect("digest A"),
        summary_b.digest().expect("digest B")
    );
    assert!(summary_a.is_self_contained());
    assert!(summary_b.is_self_contained());

    // Project both into a single fresh set of arenas.
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let mut resolver = Resolver::new();
    let skipped = project_summaries_into_arenas(
        &[("alpha", &summary_a), ("beta", &summary_b)],
        &mut interner,
        &mut types,
        &mut resolver,
    )
    .expect("project unrelated providers");
    assert!(skipped.is_empty(), "unexpected skips: {skipped:?}");

    let item_sym = interner.intern("Item");
    let alpha_ns = interner.intern("alpha");
    let beta_ns = interner.intern("beta");
    let def_a = resolver
        .namespace_file_struct_def(alpha_ns, item_sym)
        .expect("alpha.Item def");
    let def_b = resolver
        .namespace_file_struct_def(beta_ns, item_sym)
        .expect("beta.Item def");
    assert_ne!(
        def_a, def_b,
        "same-named structs from distinct providers must not unify"
    );

    // Consumer analysis accepts distinct provider values in their own slots and rejects mixing.
    let reloaded_map = BTreeMap::from([
        (
            "alpha".to_owned(),
            summary_a.to_file_interface().expect("reload A"),
        ),
        (
            "beta".to_owned(),
            summary_b.to_file_interface().expect("reload B"),
        ),
    ]);
    analyze_consumer(
        r#"importa ex "alpha:item" alpha
importa ex "beta:item" beta

functio ok() → signatus {
    sit alpha.Item a ← alpha.make_item(1)
    sit beta.Item b ← beta.make_item(2)
    redde a.value + b.value
}
"#,
        reloaded_map.clone(),
    )
    .expect("consumer using both distinct providers must compile");

    let mixed_err = analyze_consumer(
        r#"importa ex "alpha:item" alpha
importa ex "beta:item" beta

functio mix(alpha.Item a) → beta.Item {
    redde a
}
"#,
        reloaded_map,
    );
    assert!(
        mixed_err.is_err(),
        "alpha.Item must never be assignable to beta.Item"
    );
}

#[test]
fn consumer_using_two_aliases_of_same_provider_unifies_nominal_identity() {
    let source = r"@ publica
genus Token {
    varia signatus code
}

@ publica
functio issue(signatus c) → Token {
    redde Token { code = c }
}
";
    let analysis = analyze(source);
    let iface = extract_file_interface_with_identity(
        &analysis,
        &["Token".to_owned(), "issue".to_owned()],
        "src/auth.fab",
        None,
    )
    .expect("extract provider");
    let mod_id = module_id("auth", "0.2.0", "lock:auth-0.2.0", "src/auth.fab");
    let json = DeclarationSummary::from_file_interface(mod_id, &iface)
        .expect("build summary")
        .to_canonical_json()
        .expect("encode");

    // Reload two completely independent summary instances to simulate separate alias loads.
    let alias_one = DeclarationSummary::from_canonical_json(&json).expect("decode alias 1");
    let alias_two = DeclarationSummary::from_canonical_json(&json).expect("decode alias 2");

    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let mut resolver = Resolver::new();
    let skipped = project_summaries_into_arenas(
        &[("first", &alias_one), ("second", &alias_two)],
        &mut interner,
        &mut types,
        &mut resolver,
    )
    .expect("project two aliases");
    assert!(skipped.is_empty(), "unexpected skips: {skipped:?}");

    let token_sym = interner.intern("Token");
    let def_one = resolver
        .namespace_file_struct_def(interner.intern("first"), token_sym)
        .expect("first.Token");
    let def_two = resolver
        .namespace_file_struct_def(interner.intern("second"), token_sym)
        .expect("second.Token");
    assert_eq!(
        def_one, def_two,
        "aliases of one provider must unify to one DefId"
    );

    let reloaded = BTreeMap::from([
        (
            "first".to_owned(),
            alias_one.to_file_interface().expect("reload 1"),
        ),
        (
            "second".to_owned(),
            alias_two.to_file_interface().expect("reload 2"),
        ),
    ]);
    analyze_consumer(
        r#"importa ex "auth:tokens" first
importa ex "auth:tokens" second

functio pass_through(first.Token tok) → second.Token {
    redde tok
}

functio call_cross() → signatus {
    sit first.Token tok ← second.issue(7)
    redde pass_through(tok).code
}
"#,
        reloaded,
    )
    .expect("cross-alias Token interchange must typecheck cleanly");
}

#[test]
fn real_faber_modules_match_fresh_analysis_for_signatures_constraints_defaults_and_gates() {
    let source = r#"@ publica
@ faber obsoletum { ex = "1.0", ratio = "use v2" }
functio compute<T implet Reader = Config>(
    in Config cfg,
    de textus label,
    T x,
    signatus bias vel 0
) → T ⇥ textus {
    redde x
}

@ publica
@ nondum ts "pending host bridge"
functio gated(textus s) → textus {
    redde s
}

@ publica
@ json {}
genus Config implet Reader {
    varia signatus limit
    @ privata
    varia textus tag

    functio next() → signatus {
        redde ego.limit
    }

    @ nondum "pending host dispatch"
    functio flush() → vacuum

    @ faber obsoletum { pro = "read_v2" }
    functio read() → signatus {
        redde ego.limit
    }
}

@ publica
discretio Outcome {
    @ commune
    textus message

    Ok { signatus code },
    Err { textus detail }
}

@ publica
implendum Reader {
    functio next() → signatus
}

@ publica
typus Quad = lista<signatus, magnitudo 4>

@ publica
fixum signatus ANSWER = 42
"#;
    let export_names = vec![
        "compute".to_owned(),
        "gated".to_owned(),
        "Config".to_owned(),
        "Outcome".to_owned(),
        "Reader".to_owned(),
        "Quad".to_owned(),
        "ANSWER".to_owned(),
    ];
    let ctx = ExportIdentityContext {
        provider: "package".to_owned(),
        package: Some("demo".to_owned()),
        module_path: vec!["core".to_owned()],
    };
    let analysis = analyze(source);
    let fresh =
        extract_file_interface_with_identity(&analysis, &export_names, "src/core.fab", Some(&ctx))
            .expect("extract fresh interface");

    let mod_id = module_id("demo", "1.0.0", "root", "src/core.fab");
    let summary = round_trip_json(
        &DeclarationSummary::from_file_interface(mod_id, &fresh).expect("build summary"),
    );

    assert_eq!(
        summary.inventory().functions,
        2,
        "exports={:?}, fresh={:?}",
        summary.exports.keys().collect::<Vec<_>>(),
        fresh.exports.keys().collect::<Vec<_>>()
    );
    assert_eq!(summary.inventory().structs, 1);
    assert_eq!(summary.inventory().enums, 1);
    assert_eq!(summary.inventory().interfaces, 1);
    assert_eq!(summary.inventory().type_aliases, 1);
    assert_eq!(summary.inventory().consts, 1);
    assert_eq!(summary.inventory().reexports, 0);
    assert_eq!(summary.inventory().routes, 0);
    assert!(
        summary.is_self_contained(),
        "expected self-contained summary, got {:?}",
        summary.live_provider_requirements()
    );

    // Check parameter order, modes, optional/sponte, constraint, and names on `compute`.
    let SummaryExportKind::Function {
        callable: compute_sig,
        param_names,
        ..
    } = &summary.exports["compute"].kind
    else {
        panic!("expected compute function export");
    };
    assert_eq!(
        param_names,
        &MetadataPresence::Known(vec![
            "cfg".to_owned(),
            "label".to_owned(),
            "x".to_owned(),
            "bias".to_owned(),
        ])
    );
    assert_eq!(compute_sig.params.len(), 4);
    assert_eq!(compute_sig.params[0].mode, SemanticParamMode::MutRef);
    assert_eq!(compute_sig.params[1].mode, SemanticParamMode::Ref);
    assert_eq!(compute_sig.params[2].mode, SemanticParamMode::Owned);
    assert!(compute_sig.params[3].optional);
    assert_eq!(compute_sig.type_params.len(), 1);
    assert_eq!(compute_sig.type_params[0].name, "T");
    assert!(matches!(
        &compute_sig.type_params[0].constraint,
        super::SummaryTypeParamConstraint::Implements { bounds } if bounds.len() == 1
    ));
    assert!(compute_sig.type_params[0].default.is_some());
    assert!(compute_sig.err.is_some());

    // Verify member deprecation uses owned MemberId with exact member kind.
    let read_dep = summary
        .deprecated_members
        .iter()
        .find(|entry| entry.member.name == "read")
        .expect("Config.read deprecation must exist");
    assert_eq!(read_dep.member.owner.name, "Config");
    assert_eq!(read_dep.member.kind, SummaryMemberKind::Method);
    assert_eq!(read_dep.deprecation.replace.as_deref(), Some("read_v2"));

    // Verify reloaded FileInterface matches fresh FileInterface semantically.
    let reloaded = summary
        .to_file_interface()
        .expect("reload to FileInterface");
    assert_eq!(
        reloaded.normalized_for_digest(),
        fresh.normalized_for_digest()
    );

    // Verify both fresh and reloaded interfaces project identically into independent arenas.
    let mut fresh_interner = Interner::new();
    let mut fresh_types = TypeTable::new();
    let mut fresh_resolver = Resolver::new();
    let fresh_skipped = fresh_resolver
        .set_file_interfaces_from_snapshots(
            &BTreeMap::from([("core".to_owned(), fresh.clone())]),
            &mut fresh_interner,
            &mut fresh_types,
        )
        .expect("project fresh");
    assert!(fresh_skipped.is_empty(), "fresh skipped: {fresh_skipped:?}");

    let mut reload_interner = Interner::new();
    let mut reload_types = TypeTable::new();
    let mut reload_resolver = Resolver::new();
    let reload_skipped = summary
        .project_into_arenas(
            "core",
            &mut reload_interner,
            &mut reload_types,
            &mut reload_resolver,
        )
        .expect("project reloaded");
    assert!(
        reload_skipped.is_empty(),
        "reload skipped: {reload_skipped:?}"
    );

    let core_ns_f = fresh_interner.intern("core");
    let core_ns_r = reload_interner.intern("core");
    let compute_f = fresh_interner.intern("compute");
    let compute_r = reload_interner.intern("compute");
    let sig_f = fresh_resolver
        .namespace_file_function(core_ns_f, compute_f)
        .expect("fresh compute sig");
    let sig_r = reload_resolver
        .namespace_file_function(core_ns_r, compute_r)
        .expect("reload compute sig");
    assert_eq!(sig_f.params.len(), sig_r.params.len());
    assert_eq!(sig_f.type_params.len(), sig_r.type_params.len());
    for (pf, pr) in sig_f.params.iter().zip(&sig_r.params) {
        assert_eq!(pf.mode, pr.mode);
        assert_eq!(pf.optional, pr.optional);
        assert_eq!(pf.sponte, pr.sponte);
    }
    assert_eq!(sig_f.is_pure, sig_r.is_pure);
    assert_eq!(sig_f.is_readonly, sig_r.is_readonly);
    assert_eq!(sig_f.is_static, sig_r.is_static);
    assert_eq!(sig_f.is_async, sig_r.is_async);
    assert_eq!(sig_f.is_generator, sig_r.is_generator);

    assert_eq!(
        fresh_resolver
            .namespace_file_const_value_canonical(core_ns_f, fresh_interner.intern("ANSWER")),
        reload_resolver
            .namespace_file_const_value_canonical(core_ns_r, reload_interner.intern("ANSWER")),
    );
    assert_eq!(
        fresh.unavailable.get("gated"),
        reloaded.unavailable.get("gated")
    );
    assert_eq!(
        fresh.assoc_size_requirements.get("Reader"),
        reloaded.assoc_size_requirements.get("Reader")
    );
}

#[test]
fn live_provider_evidence_and_unavailable_bodies_fail_closed() {
    // 1. Live DeviceSourceBodies from real kernel producer.
    let kernel_source = r"@ publica
@ nucleum
functio scale(f32 x) → f32 {
    redde x
}

@ publica
functio helper(f32 x) purus generis → f32 {
    redde x
}
";
    let analysis = analyze(kernel_source);
    let ctx = ExportIdentityContext {
        provider: "package".to_owned(),
        package: Some("gpu".to_owned()),
        module_path: vec!["kernels".to_owned()],
    };
    let mut iface = extract_file_interface_with_identity(
        &analysis,
        &["scale".to_owned(), "helper".to_owned()],
        "src/kernels.fab",
        Some(&ctx),
    )
    .expect("extract kernel iface");
    iface.device_source_bodies = DeviceSourceBodies::from_producer(
        &iface,
        &analysis.hir,
        &analysis.types,
        &analysis.resolver,
        &analysis.interner,
        &analysis.kernel_eligibility,
    );
    assert!(iface.device_source_bodies.is_some());

    let mod_id = module_id("gpu", "0.1.0", "root", "src/kernels.fab");
    let summary = round_trip_json(
        &DeclarationSummary::from_file_interface(mod_id.clone(), &iface).expect("summary"),
    );
    assert!(!summary.is_self_contained());
    let reasons = summary.live_provider_requirements();
    assert!(reasons.contains(&LiveProviderRequirement::DeviceSourceBodies));
    assert!(reasons.contains(&LiveProviderRequirement::KernelBody {
        export_name: "scale".to_owned(),
        channel: SummaryBodyChannelState::Source,
    }));
    assert!(
        reasons.contains(&LiveProviderRequirement::EligibilityProofBody {
            export_name: "helper".to_owned(),
            proof: SummaryEligibilityProof::PureStaticV1,
        })
    );

    // Reload never fabricates device_source_bodies.
    let reloaded = summary.to_file_interface().expect("reload");
    assert!(reloaded.device_source_bodies.is_none());
    assert!(reloaded.source_alias_key.is_none());
    if let FileExportKind::Function(helper_sig) = &reloaded.exports["helper"].kind {
        assert!(helper_sig.eligibility_contract_valid());
    } else {
        panic!("expected helper function export");
    }

    // 2. Canonical kernel body omits template bytes and reloads fail-closed to Missing.
    let mut synthetic = FileInterface::new();
    let canonical =
        InterfaceCanonicalBody::new(b"opaque-template-bytes".to_vec(), DeviceMode::Explicit);
    let expected_hash = canonical.body_hash.clone();
    synthetic.insert(FileExport {
        name: "compiled_k".to_owned(),
        kind: FileExportKind::Function(InterfaceCallable {
            type_params: Vec::new(),
            tensor_edge_policy_requirements: Vec::new(),
            params: Vec::new(),
            ret: Box::new(InterfaceTypeSnapshot::Primitive(Primitive::Void)),
            err: None,
            is_async: false,
            is_generator: false,
            is_capturing: false,
            is_pure: false,
            is_readonly: false,
            is_static: false,
            mutates_receiver: None,
            eligibility: None,
            device: Some(InterfaceDeviceContract {
                role: InterfaceDeviceRole::Kernel,
                visibility: InterfaceDeviceVisibility::Public,
                body: InterfaceBodyChannel::Canonical(canonical),
            }),
        }),
    });
    // Unfolded constant and unembedded field_walk_template and unanchored external nominal.
    synthetic.insert(FileExport {
        name: "UNFOLDED".to_owned(),
        kind: FileExportKind::Const(InterfaceTypeSnapshot::Primitive(Primitive::Int), None),
    });
    synthetic.insert(FileExport {
        name: "walk_tpl".to_owned(),
        kind: FileExportKind::Function(InterfaceCallable {
            type_params: Vec::new(),
            tensor_edge_policy_requirements: Vec::new(),
            params: vec![InterfaceParam {
                ty: InterfaceTypeSnapshot::Nominal(InterfaceNominalType {
                    kind: InterfaceNominalKind::Struct,
                    name: "ExternalUnknown".to_owned(),
                    identity: None,
                    kind_guessed: false,
                }),
                mode: SemanticParamMode::Owned,
                optional: false,
                sponte: false,
                axis: false,
                has_default: false,
            }],
            ret: Box::new(InterfaceTypeSnapshot::Primitive(Primitive::Void)),
            err: None,
            is_async: false,
            is_generator: false,
            is_capturing: false,
            is_pure: false,
            is_readonly: false,
            is_static: false,
            mutates_receiver: None,
            eligibility: Some(InterfaceEligibilityContract {
                proof: InterfaceEligibilityProof::ScalarF32V1,
                body: InterfaceBodyChannel::Missing,
            }),
            device: None,
        }),
    });
    synthetic
        .field_walk_templates
        .insert("walk_tpl".to_owned(), None);

    let syn_summary = round_trip_json(
        &DeclarationSummary::from_file_interface(
            module_id("syn", "1.0.0", "root", "src/syn.fab"),
            &synthetic,
        )
        .expect("synthetic summary"),
    );
    assert!(!syn_summary.is_self_contained());
    let syn_reasons = syn_summary.live_provider_requirements();
    assert!(syn_reasons.contains(&LiveProviderRequirement::KernelBody {
        export_name: "compiled_k".to_owned(),
        channel: SummaryBodyChannelState::Canonical,
    }));
    assert!(
        syn_reasons.contains(&LiveProviderRequirement::UnfoldedConstBody {
            export_name: "UNFOLDED".to_owned(),
        })
    );
    assert!(
        syn_reasons.contains(&LiveProviderRequirement::FieldWalkTemplateBody {
            export_name: "walk_tpl".to_owned(),
            has_portable_template: false,
        })
    );
    assert!(
        syn_reasons.contains(&LiveProviderRequirement::InvalidEligibilityContract {
            export_name: "walk_tpl".to_owned(),
        })
    );
    assert!(
        syn_reasons.contains(&LiveProviderRequirement::UnresolvedNominalIdentity {
            export_name: "walk_tpl".to_owned(),
            nominal_name: "ExternalUnknown".to_owned(),
        })
    );

    // Verify canonical kernel digest metadata is preserved, but reloaded body channel is Missing.
    if let SummaryExportKind::Function { callable, .. } = &syn_summary.exports["compiled_k"].kind {
        assert_eq!(
            callable.device.as_ref().map(|d| &d.body),
            Some(&SummaryBodyChannel::Canonical {
                device_mode: DeviceMode::Explicit,
                body_hash: expected_hash,
                byte_len: b"opaque-template-bytes".len() as u64,
            })
        );
    } else {
        panic!("expected compiled_k");
    }
    let syn_reloaded = syn_summary.to_file_interface().expect("reload synthetic");
    if let FileExportKind::Function(sig) = &syn_reloaded.exports["compiled_k"].kind {
        let device = sig.device.as_ref().expect("device contract kept");
        assert_eq!(device.body, InterfaceBodyChannel::Missing);
        assert!(!device.is_composable());
    } else {
        panic!("expected compiled_k");
    }

    // 3. Struct field default HIR expression is flagged RequiresLiveProvider and omitted on reload.
    let default_src = r"@ publica
genus WithDefault {
    varia signatus x = 9
}
";
    let default_analysis = analyze(default_src);
    let default_iface = extract_file_interface_with_identity(
        &default_analysis,
        &["WithDefault".to_owned()],
        "src/def.fab",
        None,
    )
    .expect("extract default struct");
    let default_summary = round_trip_json(
        &DeclarationSummary::from_file_interface(
            module_id("defpkg", "1.0.0", "root", "src/def.fab"),
            &default_iface,
        )
        .expect("default summary"),
    );
    assert!(!default_summary.is_self_contained());
    assert!(default_summary.live_provider_requirements().contains(
        &LiveProviderRequirement::FieldDefaultBody {
            owner_name: "WithDefault".to_owned(),
            field_name: "x".to_owned(),
        }
    ));
    if let SummaryExportKind::Struct { structure, .. } =
        &default_summary.exports["WithDefault"].kind
    {
        assert_eq!(
            structure.fields[0].default_state,
            SummaryFieldDefault::RequiresLiveProvider
        );
        assert!(!structure.fields[0].required);
    } else {
        panic!("expected WithDefault struct");
    }
    let default_reloaded = default_summary.to_file_interface().expect("reload default");
    if let FileExportKind::Struct(s) = &default_reloaded.exports["WithDefault"].kind {
        assert!(s.fields[0].default.is_none());
        assert!(!s.fields[0].required);
    } else {
        panic!("expected WithDefault struct");
    }
}

#[test]
fn unknown_missing_and_invalid_schema_versions_are_refused() {
    assert_eq!(
        DeclarationSummary::from_canonical_json(r#"{"schema_version":6,"future":"ignored"}"#),
        Err(DeclarationSummaryError::UnsupportedVersion {
            found: 6,
            expected: DECLARATION_SUMMARY_SCHEMA_VERSION,
        })
    );
    assert_eq!(
        DeclarationSummary::from_canonical_json(r#"{"schema_version":0}"#),
        Err(DeclarationSummaryError::UnsupportedVersion {
            found: 0,
            expected: DECLARATION_SUMMARY_SCHEMA_VERSION,
        })
    );
    assert_eq!(
        DeclarationSummary::from_canonical_json(r#"{"exports":{}}"#),
        Err(DeclarationSummaryError::MissingVersion)
    );
    assert!(matches!(
        DeclarationSummary::from_canonical_json(r#"{"schema_version":"1"}"#),
        Err(DeclarationSummaryError::InvalidVersion { .. })
    ));
    assert!(matches!(
        DeclarationSummary::from_canonical_json(&format!(
            r#"{{"schema_version":{DECLARATION_SUMMARY_SCHEMA_VERSION},"unexpected":true}}"#
        )),
        Err(DeclarationSummaryError::InvalidEncoding { .. })
    ));

    // Tampered inventory is rejected by validate().
    let mut iface = FileInterface::new();
    iface.insert(FileExport {
        name: "PI".to_owned(),
        kind: FileExportKind::Const(
            InterfaceTypeSnapshot::SizedNumeric(Primitive::Float, NumericWidth::F64),
            Some(InterfaceConstValue::Float(-0.0)),
        ),
    });
    iface.insert(FileExport {
        name: "EXTREMES".to_owned(),
        kind: FileExportKind::Const(
            InterfaceTypeSnapshot::Array(Box::new(InterfaceTypeSnapshot::Primitive(
                Primitive::Int,
            ))),
            Some(InterfaceConstValue::List(vec![
                InterfaceConstValue::Int(i128::MIN),
                InterfaceConstValue::Int(i128::MAX),
            ])),
        ),
    });
    let mut summary = round_trip_json(
        &DeclarationSummary::from_file_interface(
            module_id("math", "1.0.0", "root", "src/math.fab"),
            &iface,
        )
        .expect("build summary"),
    );
    if let SummaryExportKind::Const { value, .. } = &summary.exports["PI"].kind {
        assert_eq!(
            value,
            &MetadataPresence::Known(SummaryConstValue::FloatBits((-0.0_f64).to_bits()))
        );
    } else {
        panic!("expected PI const");
    }
    summary.inventory.consts = 99;
    assert!(matches!(
        summary.validate(),
        Err(DeclarationSummaryError::InvalidSummary { .. })
    ));
}

#[test]
fn known_empty_vs_missing_metadata_and_reexports_round_trip_exactly() {
    let mut iface = FileInterface::new().with_identity(InterfaceLibraryIdentity {
        provider: "package".to_owned(),
        package: Some("meta".to_owned()),
        module_path: vec!["lib".to_owned()],
    });
    // Interface with known-empty associated size requirements.
    iface.insert(FileExport {
        name: "EmptySizes".to_owned(),
        kind: FileExportKind::Interface(radix_module::file_interface::InterfaceNominalExport {
            name: "EmptySizes".to_owned(),
            params: Vec::new(),
            methods: Vec::new(),
            variants: Vec::new(),
            shared_fields: Vec::new(),
            radix_contract: None,
        }),
    });
    iface
        .assoc_size_requirements
        .insert("EmptySizes".to_owned(), Vec::new());

    // Interface with MISSING associated size requirements key.
    iface.insert(FileExport {
        name: "UnknownSizes".to_owned(),
        kind: FileExportKind::Interface(radix_module::file_interface::InterfaceNominalExport {
            name: "UnknownSizes".to_owned(),
            params: Vec::new(),
            methods: Vec::new(),
            variants: Vec::new(),
            shared_fields: Vec::new(),
            radix_contract: None,
        }),
    });

    // Re-exported struct with known-empty vs populated assoc_size_supplies.
    iface.insert(FileExport {
        name: "sub.Boxed".to_owned(),
        kind: FileExportKind::Struct(InterfaceStructExport {
            is_json: false,
            implements: Vec::new(),
            name: "Boxed".to_owned(),
            params: vec![InterfaceGenericParam::new("N", GenericParamKind::Size)],
            fields: vec![InterfaceStructField {
                name: "len".to_owned(),
                ty: InterfaceTypeSnapshot::Primitive(Primitive::Int),
                optional: false,
                required: true,
                default: None,
                modifier: None,
                visibility: MemberVisibility::Public,
            }],
            methods: vec![InterfaceMethodExport {
                name: "size".to_owned(),
                callable: InterfaceCallable {
                    type_params: Vec::new(),
                    tensor_edge_policy_requirements: Vec::new(),
                    params: Vec::new(),
                    ret: Box::new(InterfaceTypeSnapshot::Primitive(Primitive::Int)),
                    err: None,
                    is_async: false,
                    is_generator: false,
                    is_capturing: false,
                    is_pure: true,
                    is_readonly: true,
                    is_static: true,
                    mutates_receiver: Some(false),
                    eligibility: None,
                    device: None,
                },
                visibility: MemberVisibility::Public,
                unavailable: vec![InterfaceUnavailable {
                    target: None,
                    reason: Some("experimental".to_owned()),
                }],
            }],
            annotation_contract: None,
        }),
    });
    iface.assoc_size_supplies.insert(
        "sub.Boxed".to_owned(),
        vec![InterfaceAssocSizeSupplyRow {
            name: "Cap".to_owned(),
            supply: InterfaceAssocSizeSupply::Literal(16),
        }],
    );
    iface.module_deprecation = Some(InterfaceDeprecation {
        since: Some("0.9".to_owned()),
        note: Some("legacy".to_owned()),
        replace: None,
        retired: None,
    });

    let mod_id = module_id("meta", "1.0.0", "root", "src/lib.fab");
    let summary =
        round_trip_json(&DeclarationSummary::from_file_interface(mod_id, &iface).expect("summary"));

    assert_eq!(summary.inventory().reexports, 1);
    assert_eq!(
        summary.exports["sub.Boxed"].visibility,
        SummaryVisibility::Reexport
    );
    assert_eq!(
        summary.exports["sub.Boxed"].reexport_prefix.as_deref(),
        Some("sub")
    );
    assert_eq!(summary.exports["sub.Boxed"].id.name, "Boxed");

    if let SummaryExportKind::Interface {
        assoc_size_requirements,
        ..
    } = &summary.exports["EmptySizes"].kind
    {
        assert_eq!(
            assoc_size_requirements,
            &MetadataPresence::Known(Vec::new())
        );
    } else {
        panic!("expected EmptySizes");
    }
    if let SummaryExportKind::Interface {
        assoc_size_requirements,
        ..
    } = &summary.exports["UnknownSizes"].kind
    {
        assert_eq!(assoc_size_requirements, &MetadataPresence::Unavailable);
    } else {
        panic!("expected UnknownSizes");
    }

    let reloaded = summary.to_file_interface().expect("reload");
    assert_eq!(
        reloaded.assoc_size_requirements.get("EmptySizes"),
        Some(&Vec::new()),
        "known-empty must remain Some(vec![])"
    );
    assert_eq!(
        reloaded.assoc_size_requirements.get("UnknownSizes"),
        None,
        "missing metadata must remain None"
    );
    assert_eq!(
        reloaded.assoc_size_supplies.get("sub.Boxed"),
        iface.assoc_size_supplies.get("sub.Boxed")
    );
    assert_eq!(reloaded.module_deprecation, iface.module_deprecation);

    // Special characters in package identity never collide.
    let m1 = module_id("a@b", "1#2", "x/y", "src/z.fab");
    let m2 = module_id("a@b", "1#2/x", "y", "src/z.fab");
    assert_ne!(
        canonical_interface_identity_for_module(&m1),
        canonical_interface_identity_for_module(&m2)
    );
    assert!(matches!(SummaryEligibility::SelfContained.reasons(), []));
}

#[test]
fn space_export_roundtrips_preserving_axis_and_method_order() {
    use radix_semantic_core::file_interface::{
        InterfaceSpaceAxis, InterfaceSpaceExport, InterfaceSpaceMethod,
    };

    let mut iface = FileInterface::new();
    iface.insert(FileExport {
        name: "Grid".to_owned(),
        kind: FileExportKind::Space(InterfaceSpaceExport {
            name: "Grid".to_owned(),
            params: vec![InterfaceGenericParam {
                name: "N".to_owned(),
                kind: GenericParamKind::Size,
                default: None,
                domain: None,
                domain_named: false,
            }],
            witness_kinds: vec![],
            value_params: vec![],
            axes: vec![
                InterfaceSpaceAxis {
                    name: "row".to_owned(),
                    ty: InterfaceTypeSnapshot::Primitive(Primitive::Int),
                },
                InterfaceSpaceAxis {
                    name: "col".to_owned(),
                    ty: InterfaceTypeSnapshot::Primitive(Primitive::Int),
                },
            ],
            methods: vec![InterfaceSpaceMethod {
                name: "area".to_owned(),
                ret: InterfaceTypeSnapshot::Primitive(Primitive::Int),
            }],
            is_derived: false,
            relation: None,
            mapping: None,
            domain: None,
            family: None,
            binder: None,
        }),
    });
    iface
        .comparable_type_params
        .insert("Grid".to_owned(), vec![false]);

    let mod_id = module_id("spaces", "1.0.0", "root", "src/grid.fab");
    let summary =
        round_trip_json(&DeclarationSummary::from_file_interface(mod_id, &iface).expect("summary"));
    assert_eq!(summary.inventory().spaces, 1);
    assert_eq!(
        summary.exports["Grid"].id.kind,
        SummaryDeclarationKind::Space
    );

    let reloaded = summary.to_file_interface().expect("reload");
    let Some(FileExportKind::Space(restored)) = reloaded.exports.get("Grid").map(|e| &e.kind)
    else {
        panic!("expected restored space export");
    };
    assert_eq!(restored.axes.len(), 2);
    assert_eq!(restored.axes[0].name, "row");
    assert_eq!(restored.axes[1].name, "col");
    assert_eq!(restored.methods.len(), 1);
    assert_eq!(restored.methods[0].name, "area");
    assert!(!restored.is_derived);
}

#[test]
fn field_consumer_summary_roundtrips_and_rejects_stale_schema_and_dangling_domain() {
    use radix_module::file_interface::{
        InterfaceIndexSnapshot, InterfaceSpaceExport, InterfaceSpaceRef,
    };
    use radix_types::FieldLayout;

    let identity = InterfaceLibraryIdentity {
        provider: "pkg".to_owned(),
        package: Some("fields".to_owned()),
        module_path: vec!["grid".to_owned()],
    };
    let named_space = |name: &str| {
        InterfaceSpaceRef::Named(InterfaceNominalType {
            kind: InterfaceNominalKind::Space,
            kind_guessed: false,
            name: name.to_owned(),
            identity: Some(identity.clone()),
        })
    };
    let size_n = InterfaceGenericParam {
        name: "N".to_owned(),
        kind: GenericParamKind::Size,
        default: None,
        domain: None,
        domain_named: false,
    };
    let mut iface = FileInterface::new().with_identity(identity.clone());
    iface.insert(FileExport {
        name: "Grid".to_owned(),
        kind: FileExportKind::Space(InterfaceSpaceExport {
            name: "Grid".to_owned(),
            params: vec![size_n.clone()],
            witness_kinds: vec![],
            value_params: vec![],
            axes: vec![],
            methods: vec![],
            is_derived: false,
            relation: None,
            mapping: None,
            domain: None,
            family: None,
            binder: None,
        }),
    });
    iface.insert(FileExport {
        name: "consume".to_owned(),
        kind: FileExportKind::Function(InterfaceCallable {
            type_params: vec![radix_module::file_interface::InterfaceCallableParam {
                name: "N".to_owned(),
                kind: GenericParamKind::Size,
                constraint: radix_module::file_interface::InterfaceTypeParamConstraint::Any,
                default: None,
                domain: None,
                domain_named: false,
            }],
            tensor_edge_policy_requirements: vec![],
            params: vec![InterfaceParam {
                ty: InterfaceTypeSnapshot::Field {
                    domain: Box::new(InterfaceSpaceRef::Specialize {
                        base: Box::new(named_space("Grid")),
                        args: vec![radix_module::file_interface::InterfaceAppliedArg::Size(
                            InterfaceIndexSnapshot::Param("N".to_owned()),
                        )],
                    }),
                    element: Box::new(InterfaceTypeSnapshot::SizedNumeric(
                        Primitive::Float,
                        NumericWidth::F32,
                    )),
                    layout: FieldLayout::Masked,
                },
                mode: SemanticParamMode::MutRef,
                optional: false,
                sponte: false,
                axis: false,
                has_default: false,
            }],
            ret: Box::new(InterfaceTypeSnapshot::Primitive(Primitive::Void)),
            err: None,
            is_async: false,
            is_generator: false,
            is_capturing: false,
            is_pure: true,
            is_readonly: false,
            is_static: false,
            mutates_receiver: Some(false),
            eligibility: None,
            device: None,
        }),
    });

    let mod_id = module_id("fields", "1.0.0", "root", "src/grid.fab");
    let summary =
        DeclarationSummary::from_file_interface(mod_id.clone(), &iface).expect("build summary");
    let json = summary.to_canonical_json().expect("encode json");
    let decoded = DeclarationSummary::from_canonical_json(&json).expect("decode json");
    assert_eq!(decoded, summary);

    // Stale schema version (5, immediately before field types landed in 6) is rejected.
    let stale_json = json.replace(
        &format!("\"schema_version\":{DECLARATION_SUMMARY_SCHEMA_VERSION}"),
        "\"schema_version\":5",
    );
    assert_ne!(stale_json, json);
    assert!(matches!(
        DeclarationSummary::from_canonical_json(&stale_json),
        Err(DeclarationSummaryError::UnsupportedVersion {
            found: 5,
            expected: DECLARATION_SUMMARY_SCHEMA_VERSION,
        })
    ));

    // Injecting an unknown live-handle field into SummaryType::Field is rejected.
    let mut handle_value: serde_json::Value = serde_json::from_str(&json).expect("parse json");
    handle_value["exports"]["consume"]["kind"]["callable"]["params"][0]["ty"]["handle"] =
        serde_json::json!(42);
    let handle_json = serde_json::to_string(&handle_value).expect("serialize handle json");
    assert!(matches!(
        DeclarationSummary::from_canonical_json(&handle_json),
        Err(DeclarationSummaryError::InvalidEncoding { .. })
    ));

    // Unknown layout variant is rejected.
    let mut bad_layout_value: serde_json::Value = serde_json::from_str(&json).expect("parse json");
    bad_layout_value["exports"]["consume"]["kind"]["callable"]["params"][0]["ty"]["layout"] =
        serde_json::json!("Strided");
    let bad_layout_json =
        serde_json::to_string(&bad_layout_value).expect("serialize bad layout json");
    assert!(matches!(
        DeclarationSummary::from_canonical_json(&bad_layout_json),
        Err(DeclarationSummaryError::InvalidEncoding { .. })
    ));

    // Projecting the valid summary rebinds the field domain and preserves mode and layout.
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let mut resolver = Resolver::new();
    let skipped = project_summaries_into_arenas(
        &[("grid", &decoded)],
        &mut interner,
        &mut types,
        &mut resolver,
    )
    .expect("project valid summary");
    assert!(
        skipped.is_empty(),
        "unexpected skipped exports: {skipped:?}"
    );
    let ns_sym = interner.intern("grid");
    let grid_sym = interner.intern("Grid");
    let grid_def = resolver
        .namespace_file_type_def(ns_sym, grid_sym)
        .expect("Grid def_id");
    let fn_sym = interner.intern("consume");
    let func = resolver
        .namespace_file_function(ns_sym, fn_sym)
        .expect("consume export");
    assert_eq!(func.params[0].mode, SemanticParamMode::MutRef);
    assert!(matches!(
        types.get(func.params[0].ty),
        radix_types::Type::Field {
            domain: radix_types::SpaceRef::Specialize { base, .. },
            layout: FieldLayout::Masked,
            ..
        } if **base == radix_types::SpaceRef::Named(grid_def)
    ));

    // Projecting a summary with a dangling space identity inside the field domain skips it.
    let mut dangling_value: serde_json::Value = serde_json::from_str(&json).expect("parse json");
    dangling_value["exports"]["consume"]["kind"]["callable"]["params"][0]["ty"]["domain"]["base"]
        ["nominal"]["name"] = serde_json::json!("MissingGrid");
    let dangling_json = serde_json::to_string(&dangling_value).expect("serialize dangling json");
    let dangling_summary =
        DeclarationSummary::from_canonical_json(&dangling_json).expect("decode dangling json");
    let mut d_interner = Interner::new();
    let mut d_types = TypeTable::new();
    let mut d_resolver = Resolver::new();
    let d_skipped = project_summaries_into_arenas(
        &[("grid", &dangling_summary)],
        &mut d_interner,
        &mut d_types,
        &mut d_resolver,
    )
    .expect("project dangling summary");
    assert_eq!(d_skipped.len(), 1);
    assert_eq!(d_skipped[0].export, "consume");
    let d_ns = d_interner.intern("grid");
    let d_fn = d_interner.intern("consume");
    assert!(
        d_resolver.namespace_file_function(d_ns, d_fn).is_none(),
        "dangling field consumer must not be installed"
    );
}

#[test]
fn family_summary_roundtrips_and_rejects_unbound_or_stale_payloads() {
    use radix_module::syntax::{GenericParamKind, SpaceBinderOp, SpaceParamKind};
    use radix_semantic_core::file_interface::{
        InterfaceAppliedArg, InterfaceGenericParam, InterfaceIndexSnapshot, InterfaceNominalKind,
        InterfaceNominalType, InterfaceSpaceExport, InterfaceSpaceFamily,
        InterfaceSpaceFamilyParam, InterfaceSpaceRef, InterfaceSpaceValueParam,
    };

    let identity = radix_semantic_core::file_interface::InterfaceLibraryIdentity {
        provider: "fam".to_owned(),
        package: Some("fam".to_owned()),
        module_path: vec!["worker".to_owned()],
    };
    let mut iface = FileInterface::new().with_identity(identity.clone());
    let root = InterfaceNominalType {
        kind: InterfaceNominalKind::Space,
        name: "Worker".to_owned(),
        identity: Some(identity),
        kind_guessed: false,
    };
    let value_params = vec![InterfaceSpaceValueParam {
        name: "team".to_owned(),
        ty: InterfaceTypeSnapshot::Point(Box::new(InterfaceSpaceRef::Param { index: 0 })),
        used: true,
    }];
    iface.insert(FileExport {
        name: "Staff".to_owned(),
        kind: FileExportKind::Space(InterfaceSpaceExport {
            name: "Staff".to_owned(),
            params: vec![
                InterfaceGenericParam::new("T", GenericParamKind::Type),
                InterfaceGenericParam::new("P", GenericParamKind::Type),
            ],
            witness_kinds: vec![Some(SpaceParamKind::Space), Some(SpaceParamKind::Point)],
            value_params: value_params.clone(),
            axes: vec![],
            methods: vec![],
            is_derived: true,
            domain: None,
            mapping: None,
            relation: Some(InterfaceSpaceRef::Binder {
                op: SpaceBinderOp::Sum,
                domain: Box::new(InterfaceSpaceRef::Param { index: 0 }),
                body: Box::new(InterfaceSpaceRef::BinderVar { depth: 0 }),
                span: (0, 20),
            }),
            family: Some(InterfaceSpaceFamily {
                root,
                partial_args: vec![InterfaceAppliedArg::Size(InterfaceIndexSnapshot::Literal(
                    8,
                ))],
                params: vec![
                    InterfaceSpaceFamilyParam {
                        name: "T".to_owned(),
                        kind: Some(SpaceParamKind::Space),
                        is_size: false,
                    },
                    InterfaceSpaceFamilyParam {
                        name: "P".to_owned(),
                        kind: Some(SpaceParamKind::Point),
                        is_size: false,
                    },
                ],
                value_params,
                constant_domain: None,
                dependent_domain: None,
            }),
            binder: None,
        }),
    });

    let summary = DeclarationSummary::from_file_interface(
        module_id("fam", "1.0.0", "root", "worker.fab"),
        &iface,
    )
    .expect("build family summary");
    let json = summary.to_canonical_json().expect("encode family summary");
    let decoded = DeclarationSummary::from_canonical_json(&json).expect("decode family summary");
    assert_eq!(decoded, summary);

    // Reject stale schema version.
    let stale_json = json.replace(
        &format!("\"schema_version\":{DECLARATION_SUMMARY_SCHEMA_VERSION}"),
        &format!(
            "\"schema_version\":{}",
            DECLARATION_SUMMARY_SCHEMA_VERSION - 1
        ),
    );
    assert!(DeclarationSummary::from_canonical_json(&stale_json).is_err());

    // Reject unbound positional Param index.
    let mut bad_param: serde_json::Value = serde_json::from_str(&json).expect("parse json");
    bad_param["exports"]["Staff"]["kind"]["space"]["value_params"][0]["ty"]["space"]["index"] =
        serde_json::json!(9);
    assert!(
        DeclarationSummary::from_canonical_json(&serde_json::to_string(&bad_param).unwrap())
            .is_err()
    );

    // Reject unbound De Bruijn BinderVar depth.
    let mut bad_binder: serde_json::Value = serde_json::from_str(&json).expect("parse json");
    bad_binder["exports"]["Staff"]["kind"]["space"]["relation"]["body"]["depth"] =
        serde_json::json!(1);
    assert!(
        DeclarationSummary::from_canonical_json(&serde_json::to_string(&bad_binder).unwrap())
            .is_err()
    );

    // Reject inverted binder span.
    let mut bad_span: serde_json::Value = serde_json::from_str(&json).expect("parse json");
    bad_span["exports"]["Staff"]["kind"]["space"]["relation"]["span"] = serde_json::json!([20, 10]);
    assert!(
        DeclarationSummary::from_canonical_json(&serde_json::to_string(&bad_span).unwrap())
            .is_err()
    );

    // Reject witness_kinds disagreeing with family.params.
    let mut bad_witness: serde_json::Value = serde_json::from_str(&json).expect("parse json");
    bad_witness["exports"]["Staff"]["kind"]["space"]["witness_kinds"][0] =
        serde_json::json!("Point");
    assert!(
        DeclarationSummary::from_canonical_json(&serde_json::to_string(&bad_witness).unwrap())
            .is_err()
    );
}
