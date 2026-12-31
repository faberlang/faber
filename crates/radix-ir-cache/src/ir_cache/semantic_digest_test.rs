use radix_module::codegen::Target;
use radix_module::driver::{
    AnalyzeRequest, AnalyzedModule, Config, ModuleImportContract, Session, SourceFile,
    analyze_source,
};
use radix_module::file_interface::{
    FileExport, FileExportKind, FileInterface, InterfaceAssocSizeSupply,
    InterfaceAssocSizeSupplyRow, InterfaceCallable, InterfaceConstValue, InterfaceDeprecation,
    InterfaceEnumVariant, InterfaceGenericParam, InterfaceGenericParamDefault,
    InterfaceMethodExport, InterfaceNominalExport, InterfaceParam, InterfaceStructExport,
    InterfaceStructField, InterfaceTypeSnapshot, InterfaceUnavailable,
};
use radix_module::lexer::Span;
use radix_module::semantic::{NumericWidth, Primitive, SemanticParamMode};
use radix_module::syntax::{GenericParamKind, MemberVisibility};

use super::{
    DigestFreshness, LineColumn, LogicalModuleId, ProvenanceTable, SEMANTIC_DIGEST_SCHEMA_VERSION,
    SemanticDigestError, SemanticFrameSink, SemanticInterfaceDigest, SourceLocation,
    SummaryDigestOutcome, UnprovableFreshnessReason, compute_semantic_digest,
    compute_semantic_digest_with_sink, digest_summary_with_provenance, frame_semantic_summary_into,
};
use crate::file_interface::extract_file_interface_with_identity;
use crate::ir_cache::{
    DeclarationId, DeclarationSummary, LiveProviderRequirement, MemberId, PackageInstanceId,
    SummaryConstValue, SummaryDeclarationKind, SummaryEligibility, SummaryExportKind,
    SummaryFieldDefault, SummaryMemberKind,
};

fn module_id(name: &str, version: &str, source_id: &str, path: &str) -> LogicalModuleId {
    let pkg = PackageInstanceId::new(name, version, source_id).expect("valid package id");
    LogicalModuleId::new(pkg, path).expect("valid logical module id")
}

fn analyze(file: &str, source: &str) -> AnalyzedModule {
    let session = Session::new(
        Config::default()
            .with_latin_locale()
            .with_target(Target::HirRust),
    );
    analyze_source(
        &session,
        file,
        source,
        AnalyzeRequest {
            cli_program: None,
            contract: ModuleImportContract::default(),
        },
    )
    .expect("analysis must succeed")
}

fn build_from_source(
    mod_id: &LogicalModuleId,
    file: &str,
    source: &str,
    exports: &[&str],
) -> (DeclarationSummary, ProvenanceTable) {
    let analysis = analyze(file, source);
    let owned_exports: Vec<String> = exports.iter().map(|s| (*s).to_owned()).collect();
    let iface = extract_file_interface_with_identity(&analysis, &owned_exports, file, None)
        .expect("extract file interface");
    let summary = DeclarationSummary::from_file_interface(mod_id.clone(), &iface)
        .expect("build declaration summary");
    let source_file = SourceFile::from_raw(file.into(), file.to_owned(), source.to_owned())
        .expect("valid source file");
    let mut provenance = ProvenanceTable::from_analyzed_module(
        mod_id.clone(),
        file,
        &analysis,
        Some(&source_file),
        &owned_exports,
    );
    provenance.record_route_spans(file, &iface, Some(&source_file));
    (summary, provenance)
}

fn expect_provable(summary: &DeclarationSummary) -> SemanticInterfaceDigest {
    match compute_semantic_digest(summary) {
        DigestFreshness::Provable(digest) => digest,
        DigestFreshness::Unprovable(reason) => {
            panic!("expected provable semantic digest, got unprovable: {reason}")
        }
    }
}

fn base_callable() -> InterfaceCallable {
    InterfaceCallable {
        type_params: Vec::new(),
        tensor_edge_policy_requirements: Vec::new(),
        params: vec![InterfaceParam {
            ty: InterfaceTypeSnapshot::Primitive(Primitive::Int),
            mode: SemanticParamMode::Owned,
            optional: false,
            sponte: false,
            axis: false,
            has_default: false,
        }],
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
    }
}

fn base_function_interface(name: &str) -> FileInterface {
    let mut iface = FileInterface::new();
    iface.insert(FileExport {
        name: name.to_owned(),
        kind: FileExportKind::Function(base_callable()),
    });
    iface
        .function_param_names
        .insert(name.to_owned(), vec!["x".to_owned()]);
    iface.unavailable.insert(name.to_owned(), Vec::new());
    iface
}

fn base_struct_interface() -> FileInterface {
    let mut iface = FileInterface::new();
    iface.insert(FileExport {
        name: "Boxed".to_owned(),
        kind: FileExportKind::Struct(InterfaceStructExport {
            is_json: false,
            implements: Vec::new(),
            name: "Boxed".to_owned(),
            params: vec![InterfaceGenericParam {
                name: "N".to_owned(),
                kind: GenericParamKind::Size,
                default: Some(InterfaceGenericParamDefault::Magnitudo(8)),
                domain: None,
                domain_named: false,
            }],
            fields: vec![
                InterfaceStructField {
                    name: "first".to_owned(),
                    ty: InterfaceTypeSnapshot::Primitive(Primitive::Int),
                    optional: false,
                    required: true,
                    default: None,
                    modifier: None,
                    visibility: MemberVisibility::Public,
                },
                InterfaceStructField {
                    name: "second".to_owned(),
                    ty: InterfaceTypeSnapshot::Primitive(Primitive::String),
                    optional: false,
                    required: true,
                    default: None,
                    modifier: None,
                    visibility: MemberVisibility::Public,
                },
            ],
            methods: vec![InterfaceMethodExport {
                name: "len".to_owned(),
                callable: base_callable(),
                visibility: MemberVisibility::Public,
                unavailable: Vec::new(),
            }],
            annotation_contract: None,
        }),
    });
    iface.assoc_size_supplies.insert(
        "Boxed".to_owned(),
        vec![InterfaceAssocSizeSupplyRow {
            name: "Cap".to_owned(),
            supply: InterfaceAssocSizeSupply::Literal(16),
        }],
    );
    iface
}

fn base_enum_interface() -> FileInterface {
    let mut iface = FileInterface::new();
    iface.insert(FileExport {
        name: "State".to_owned(),
        kind: FileExportKind::Enum(InterfaceNominalExport {
            name: "State".to_owned(),
            params: Vec::new(),
            methods: Vec::new(),
            variants: vec![
                InterfaceEnumVariant {
                    name: "Idle".to_owned(),
                    fields: Vec::new(),
                },
                InterfaceEnumVariant {
                    name: "Active".to_owned(),
                    fields: vec![InterfaceStructField {
                        name: "count".to_owned(),
                        ty: InterfaceTypeSnapshot::Primitive(Primitive::Int),
                        optional: false,
                        required: true,
                        default: None,
                        modifier: None,
                        visibility: MemberVisibility::Public,
                    }],
                },
            ],
            shared_fields: Vec::new(),
            radix_contract: None,
        }),
    });
    iface
}

#[test]
fn location_shifts_and_comments_preserve_digest_while_updating_provenance() {
    let mod_id = module_id("demo", "1.0.0", "root", "src/math.fab");
    let source_a = r"@ publica
genus Point {
    varia signatus x
    varia signatus y
}

@ publica
functio add(signatus a, signatus b) → signatus {
    redde a + b
}
";
    let source_b = r"# Header comment adding lines
# Another comment

@ publica
genus Point {
    # comment inside struct
    varia signatus x

    varia signatus y
}


# comment before function
@ publica
functio add(signatus a, signatus b) → signatus {
    # body-only refactor
    sit signatus total ← a + b
    redde total
}
";

    let (summary_a, prov_a) =
        build_from_source(&mod_id, "src/math.fab", source_a, &["Point", "add"]);
    let (summary_b, prov_b) =
        build_from_source(&mod_id, "src/math.fab", source_b, &["Point", "add"]);

    let outcome_a = digest_summary_with_provenance(&summary_a, prov_a);
    let outcome_b = digest_summary_with_provenance(&summary_b, prov_b);

    assert_eq!(
        outcome_a.freshness, outcome_b.freshness,
        "blank lines, comments, and body refactors must preserve SemanticInterfaceDigest"
    );
    assert!(outcome_a.is_provable());

    let point_id = DeclarationId {
        module: mod_id.clone(),
        kind: SummaryDeclarationKind::Struct,
        name: "Point".to_owned(),
    };
    let field_x_id = MemberId {
        owner: point_id.clone(),
        kind: SummaryMemberKind::Field,
        name: "x".to_owned(),
    };
    let add_id = DeclarationId {
        module: mod_id,
        kind: SummaryDeclarationKind::Function,
        name: "add".to_owned(),
    };

    let loc_point_a = outcome_a.declaration_location(&point_id).expect("point A");
    let loc_point_b = outcome_b.declaration_location(&point_id).expect("point B");
    assert_eq!(loc_point_a.file, "src/math.fab");
    assert_eq!(loc_point_b.file, "src/math.fab");
    assert_ne!(loc_point_a.span, loc_point_b.span);
    assert!(
        loc_point_b.start.expect("start B").line > loc_point_a.start.expect("start A").line,
        "provenance must recover shifted line numbers"
    );

    let loc_field_a = outcome_a.member_location(&field_x_id).expect("field x A");
    let loc_field_b = outcome_b.member_location(&field_x_id).expect("field x B");
    assert!(loc_field_b.start.expect("start B").line > loc_field_a.start.expect("start A").line);

    let loc_add_a = outcome_a.declaration_location(&add_id).expect("add A");
    let loc_add_b = outcome_b.declaration_location(&add_id).expect("add B");
    assert!(loc_add_b.start.expect("start B").line > loc_add_a.start.expect("start A").line);
    assert_ne!(outcome_a.provenance, outcome_b.provenance);
}

#[test]
fn legal_top_level_declaration_reordering_preserves_digest_and_tracks_provenance() {
    let mod_id = module_id("demo", "1.0.0", "root", "src/order.fab");
    let source_a = r"@ publica
fixum signatus LIMIT = 64

@ publica
genus Box {
    varia signatus value
}

@ publica
functio alpha(signatus x) → signatus {
    redde x + 1
}

@ publica
functio beta(signatus x) → signatus {
    redde x * 2
}
";
    let source_b = r"@ publica
functio beta(signatus x) → signatus {
    redde x * 2
}

@ publica
functio alpha(signatus x) → signatus {
    redde x + 1
}

@ publica
genus Box {
    varia signatus value
}

@ publica
fixum signatus LIMIT = 64
";

    let exports = ["LIMIT", "Box", "alpha", "beta"];
    let (summary_a, prov_a) = build_from_source(&mod_id, "src/order.fab", source_a, &exports);
    let (summary_b, prov_b) = build_from_source(&mod_id, "src/order.fab", source_b, &exports);

    let digest_a = expect_provable(&summary_a);
    let digest_b = expect_provable(&summary_b);
    assert_eq!(
        digest_a, digest_b,
        "reordering top-level declarations must preserve SemanticInterfaceDigest"
    );

    let limit_id = DeclarationId {
        module: mod_id.clone(),
        kind: SummaryDeclarationKind::Const,
        name: "LIMIT".to_owned(),
    };
    let beta_id = DeclarationId {
        module: mod_id,
        kind: SummaryDeclarationKind::Function,
        name: "beta".to_owned(),
    };
    let limit_line_a = prov_a
        .declaration_location(&limit_id)
        .expect("LIMIT A")
        .start
        .expect("line")
        .line;
    let limit_line_b = prov_b
        .declaration_location(&limit_id)
        .expect("LIMIT B")
        .start
        .expect("line")
        .line;
    let beta_line_a = prov_a
        .declaration_location(&beta_id)
        .expect("beta A")
        .start
        .expect("line")
        .line;
    let beta_line_b = prov_b
        .declaration_location(&beta_id)
        .expect("beta B")
        .start
        .expect("line")
        .line;
    assert!(limit_line_a < beta_line_a);
    assert!(beta_line_b < limit_line_b);
}

#[test]
fn semantically_ordered_lists_invalidate_digest_when_reordered() {
    let mod_id = module_id("demo", "1.0.0", "root", "src/ordered.fab");

    // 1. Parameter order change.
    let mut fn_a = FileInterface::new();
    let mut c_a = base_callable();
    c_a.params = vec![
        InterfaceParam {
            ty: InterfaceTypeSnapshot::Primitive(Primitive::Int),
            mode: SemanticParamMode::Owned,
            optional: false,
            sponte: false,
            axis: false,
            has_default: false,
        },
        InterfaceParam {
            ty: InterfaceTypeSnapshot::Primitive(Primitive::String),
            mode: SemanticParamMode::Owned,
            optional: false,
            sponte: false,
            axis: false,
            has_default: false,
        },
    ];
    fn_a.insert(FileExport {
        name: "pair".to_owned(),
        kind: FileExportKind::Function(c_a),
    });
    fn_a.function_param_names
        .insert("pair".to_owned(), vec!["a".to_owned(), "b".to_owned()]);

    let mut fn_b = fn_a.clone();
    if let Some(FileExportKind::Function(callable)) =
        fn_b.exports.get_mut("pair").map(|e| &mut e.kind)
    {
        callable.params.swap(0, 1);
    }

    let d_fn_a = expect_provable(
        &DeclarationSummary::from_file_interface(mod_id.clone(), &fn_a).expect("a"),
    );
    let d_fn_b = expect_provable(
        &DeclarationSummary::from_file_interface(mod_id.clone(), &fn_b).expect("b"),
    );
    assert_ne!(
        d_fn_a, d_fn_b,
        "parameter reordering must invalidate digest"
    );

    // 2. Struct field order change.
    let st_a = base_struct_interface();
    let mut st_b = st_a.clone();
    if let Some(FileExportKind::Struct(s)) = st_b.exports.get_mut("Boxed").map(|e| &mut e.kind) {
        s.fields.swap(0, 1);
    }
    let d_st_a = expect_provable(
        &DeclarationSummary::from_file_interface(mod_id.clone(), &st_a).expect("a"),
    );
    let d_st_b = expect_provable(
        &DeclarationSummary::from_file_interface(mod_id.clone(), &st_b).expect("b"),
    );
    assert_ne!(
        d_st_a, d_st_b,
        "struct field reordering must invalidate digest"
    );

    // 3. Enum variant order change.
    let en_a = base_enum_interface();
    let mut en_b = en_a.clone();
    if let Some(FileExportKind::Enum(e)) = en_b.exports.get_mut("State").map(|e| &mut e.kind) {
        e.variants.swap(0, 1);
    }
    let d_en_a = expect_provable(
        &DeclarationSummary::from_file_interface(mod_id.clone(), &en_a).expect("a"),
    );
    let d_en_b = expect_provable(
        &DeclarationSummary::from_file_interface(mod_id.clone(), &en_b).expect("b"),
    );
    assert_ne!(
        d_en_a, d_en_b,
        "enum variant reordering must invalidate digest"
    );

    // 4. Tuple element order change.
    let mut tup_a = base_function_interface("make");
    let mut tup_b = base_function_interface("make");
    if let Some(FileExportKind::Function(c)) = tup_a.exports.get_mut("make").map(|e| &mut e.kind) {
        c.ret = Box::new(InterfaceTypeSnapshot::Tuple(vec![
            InterfaceTypeSnapshot::Primitive(Primitive::Int),
            InterfaceTypeSnapshot::Primitive(Primitive::Bool),
        ]));
    }
    if let Some(FileExportKind::Function(c)) = tup_b.exports.get_mut("make").map(|e| &mut e.kind) {
        c.ret = Box::new(InterfaceTypeSnapshot::Tuple(vec![
            InterfaceTypeSnapshot::Primitive(Primitive::Bool),
            InterfaceTypeSnapshot::Primitive(Primitive::Int),
        ]));
    }
    assert_ne!(
        expect_provable(
            &DeclarationSummary::from_file_interface(mod_id.clone(), &tup_a).expect("a")
        ),
        expect_provable(&DeclarationSummary::from_file_interface(mod_id, &tup_b).expect("b")),
        "tuple element reordering must invalidate digest"
    );
}

#[test]
fn semantic_mutations_invalidate_digest() {
    let mod_id = module_id("demo", "1.0.0", "root", "src/api.fab");

    // 1. Generic parameter default & field default state change.
    let st_base = base_struct_interface();
    let mut st_default_changed = st_base.clone();
    if let Some(FileExportKind::Struct(s)) = st_default_changed
        .exports
        .get_mut("Boxed")
        .map(|e| &mut e.kind)
    {
        s.params[0].default = Some(InterfaceGenericParamDefault::Magnitudo(32));
    }
    let st_base_summary =
        DeclarationSummary::from_file_interface(mod_id.clone(), &st_base).expect("base struct");
    let st_default_summary =
        DeclarationSummary::from_file_interface(mod_id.clone(), &st_default_changed)
            .expect("changed generic default");
    assert_ne!(
        expect_provable(&st_base_summary),
        expect_provable(&st_default_summary),
        "generic default change must invalidate digest"
    );

    // Direct field default_state mutation (Absent vs RequiresLiveProvider) must change framing.
    let mut st_field_default_summary = st_base_summary.clone();
    if let Some(SummaryExportKind::Struct { structure, .. }) = st_field_default_summary
        .exports
        .get_mut("Boxed")
        .map(|e| &mut e.kind)
    {
        structure.fields[0].default_state = SummaryFieldDefault::RequiresLiveProvider;
    }
    let frame_digest = |summary: &DeclarationSummary| {
        let mut buf = Vec::new();
        struct VecSink<'a>(&'a mut Vec<u8>);
        impl SemanticFrameSink for VecSink<'_> {
            fn write_bytes(&mut self, bytes: &[u8]) -> Result<(), SemanticDigestError> {
                self.0.extend_from_slice(bytes);
                Ok(())
            }
            fn finish(&mut self) -> Result<String, SemanticDigestError> {
                Ok(handroll::sha256_hex(self.0.as_slice()))
            }
        }
        let mut sink = VecSink(&mut buf);
        frame_semantic_summary_into(summary, &mut sink).expect("frame");
        sink.finish().expect("finish")
    };
    assert_ne!(
        frame_digest(&st_base_summary),
        frame_digest(&st_field_default_summary),
        "field default_state change must change framed digest"
    );

    // 2. Folded constant value change (including i128 and IEEE-754 -0.0 vs +0.0).
    let const_digest = |ty: InterfaceTypeSnapshot, value: InterfaceConstValue| {
        let mut iface = FileInterface::new();
        iface.insert(FileExport {
            name: "K".to_owned(),
            kind: FileExportKind::Const(ty, Some(value)),
        });
        expect_provable(
            &DeclarationSummary::from_file_interface(mod_id.clone(), &iface).expect("const"),
        )
    };
    let d_int_1 = const_digest(
        InterfaceTypeSnapshot::Primitive(Primitive::Int),
        InterfaceConstValue::Int(4096),
    );
    let d_int_2 = const_digest(
        InterfaceTypeSnapshot::Primitive(Primitive::Int),
        InterfaceConstValue::Int(8192),
    );
    let d_pos_zero = const_digest(
        InterfaceTypeSnapshot::Primitive(Primitive::Float),
        InterfaceConstValue::Float(0.0),
    );
    let d_neg_zero = const_digest(
        InterfaceTypeSnapshot::Primitive(Primitive::Float),
        InterfaceConstValue::Float(-0.0),
    );
    assert_ne!(
        d_int_1, d_int_2,
        "folded signed change must invalidate digest"
    );
    assert_ne!(
        d_pos_zero, d_neg_zero,
        "IEEE-754 +0.0 vs -0.0 bits must invalidate digest"
    );

    // 3. Associated-size supply change.
    let mut st_supply_lit = base_struct_interface();
    st_supply_lit.assoc_size_supplies.insert(
        "Boxed".to_owned(),
        vec![InterfaceAssocSizeSupplyRow {
            name: "Cap".to_owned(),
            supply: InterfaceAssocSizeSupply::Literal(32),
        }],
    );
    let mut st_supply_param = base_struct_interface();
    st_supply_param.assoc_size_supplies.insert(
        "Boxed".to_owned(),
        vec![InterfaceAssocSizeSupplyRow {
            name: "Cap".to_owned(),
            supply: InterfaceAssocSizeSupply::ParamRef("N".to_owned()),
        }],
    );
    let d_sup_base = expect_provable(&st_base_summary);
    let d_sup_lit = expect_provable(
        &DeclarationSummary::from_file_interface(mod_id.clone(), &st_supply_lit).expect("lit"),
    );
    let d_sup_param = expect_provable(
        &DeclarationSummary::from_file_interface(mod_id.clone(), &st_supply_param).expect("param"),
    );
    assert_ne!(
        d_sup_base, d_sup_lit,
        "assoc-size supply literal change must invalidate digest"
    );
    assert_ne!(
        d_sup_base, d_sup_param,
        "assoc-size supply kind change must invalidate digest"
    );

    // 4. Associated-size requirement change.
    let make_iface_with_reqs = |reqs: Vec<String>| {
        let mut iface = FileInterface::new();
        iface.insert(FileExport {
            name: "Sized".to_owned(),
            kind: FileExportKind::Interface(InterfaceNominalExport {
                name: "Sized".to_owned(),
                params: Vec::new(),
                methods: Vec::new(),
                variants: Vec::new(),
                shared_fields: Vec::new(),
                radix_contract: None,
            }),
        });
        iface
            .assoc_size_requirements
            .insert("Sized".to_owned(), reqs);
        expect_provable(
            &DeclarationSummary::from_file_interface(mod_id.clone(), &iface).expect("iface"),
        )
    };
    assert_ne!(
        make_iface_with_reqs(Vec::new()),
        make_iface_with_reqs(vec!["N".to_owned()]),
        "assoc-size requirement change must invalidate digest"
    );

    // 5. Enum variant change.
    let en_base = base_enum_interface();
    let mut en_changed = en_base.clone();
    if let Some(FileExportKind::Enum(e)) = en_changed.exports.get_mut("State").map(|e| &mut e.kind)
    {
        e.variants[1].fields[0].ty =
            InterfaceTypeSnapshot::SizedNumeric(Primitive::Int, NumericWidth::I32);
    }
    assert_ne!(
        expect_provable(
            &DeclarationSummary::from_file_interface(mod_id.clone(), &en_base).expect("en")
        ),
        expect_provable(
            &DeclarationSummary::from_file_interface(mod_id.clone(), &en_changed).expect("en2")
        ),
        "enum variant payload change must invalidate digest"
    );

    // 6. Availability gate change.
    let fn_base = base_function_interface("run");
    let mut fn_gated = fn_base.clone();
    fn_gated.unavailable.insert(
        "run".to_owned(),
        vec![InterfaceUnavailable {
            target: Some("wasm".to_owned()),
            reason: Some("pending".to_owned()),
        }],
    );
    assert_ne!(
        expect_provable(
            &DeclarationSummary::from_file_interface(mod_id.clone(), &fn_base).expect("fn")
        ),
        expect_provable(
            &DeclarationSummary::from_file_interface(mod_id.clone(), &fn_gated).expect("fn2")
        ),
        "availability gate change must invalidate digest"
    );

    // 7. Deprecation change.
    let mut fn_deprecated = fn_base.clone();
    fn_deprecated.deprecated.insert(
        "run".to_owned(),
        InterfaceDeprecation {
            since: Some("1.0".to_owned()),
            note: Some("use run_v2".to_owned()),
            replace: Some("run_v2".to_owned()),
            retired: None,
        },
    );
    assert_ne!(
        expect_provable(
            &DeclarationSummary::from_file_interface(mod_id.clone(), &fn_base).expect("fn")
        ),
        expect_provable(
            &DeclarationSummary::from_file_interface(mod_id.clone(), &fn_deprecated).expect("fn3")
        ),
        "deprecation change must invalidate digest"
    );

    // 8. Member signature change.
    let mut st_member_sig = base_struct_interface();
    if let Some(FileExportKind::Struct(s)) =
        st_member_sig.exports.get_mut("Boxed").map(|e| &mut e.kind)
    {
        s.methods[0].callable.ret = Box::new(InterfaceTypeSnapshot::Primitive(Primitive::Bool));
    }
    assert_ne!(
        expect_provable(&st_base_summary),
        expect_provable(
            &DeclarationSummary::from_file_interface(mod_id.clone(), &st_member_sig).expect("m")
        ),
        "member signature change must invalidate digest"
    );

    // 9. Distinct LogicalModuleId invalidates digest.
    let other_mod = module_id("other", "1.0.0", "root", "src/api.fab");
    assert_ne!(
        expect_provable(&DeclarationSummary::from_file_interface(mod_id, &fn_base).expect("m1")),
        expect_provable(&DeclarationSummary::from_file_interface(other_mod, &fn_base).expect("m2")),
        "distinct module identities must not share a semantic digest"
    );
}

#[test]
fn unavailable_facts_and_live_provider_fail_closed() {
    let mod_id = module_id("demo", "1.0.0", "root", "src/live.fab");

    // 1. Unfolded constant produces RequiresLiveProvider -> Unprovable.
    let mut unfolded_iface = FileInterface::new();
    unfolded_iface.insert(FileExport {
        name: "UNFOLDED".to_owned(),
        kind: FileExportKind::Const(InterfaceTypeSnapshot::Primitive(Primitive::Int), None),
    });
    let unfolded_summary =
        DeclarationSummary::from_file_interface(mod_id.clone(), &unfolded_iface).expect("summary");
    match compute_semantic_digest(&unfolded_summary) {
        DigestFreshness::Unprovable(UnprovableFreshnessReason::RequiresLiveProvider {
            reasons,
        }) => {
            assert!(
                reasons.contains(&LiveProviderRequirement::UnfoldedConstBody {
                    export_name: "UNFOLDED".to_owned(),
                })
            );
        }
        other => panic!("expected Unprovable(RequiresLiveProvider), got {other:?}"),
    }

    // 2. Forged SelfContained with Const::value == Unavailable still fails closed.
    let mut forged_const = unfolded_summary;
    forged_const.eligibility = SummaryEligibility::SelfContained;
    match compute_semantic_digest(&forged_const) {
        DigestFreshness::Unprovable(UnprovableFreshnessReason::UnavailableMetadata {
            export_name,
            field,
        }) => {
            assert_eq!(export_name, "UNFOLDED");
            assert_eq!(field, "value");
        }
        other => panic!("expected Unprovable(UnavailableMetadata), got {other:?}"),
    }

    // 3. Interface with assoc_size_requirements == Unavailable fails closed.
    let mut iface_missing_reqs = FileInterface::new();
    iface_missing_reqs.insert(FileExport {
        name: "Proto".to_owned(),
        kind: FileExportKind::Interface(InterfaceNominalExport {
            name: "Proto".to_owned(),
            params: Vec::new(),
            methods: Vec::new(),
            variants: Vec::new(),
            shared_fields: Vec::new(),
            radix_contract: None,
        }),
    });
    let summary_missing_reqs =
        DeclarationSummary::from_file_interface(mod_id.clone(), &iface_missing_reqs)
            .expect("summary");
    assert_eq!(
        compute_semantic_digest(&summary_missing_reqs),
        DigestFreshness::Unprovable(UnprovableFreshnessReason::UnavailableMetadata {
            export_name: "Proto".to_owned(),
            field: "assoc_size_requirements".to_owned(),
        })
    );

    // 4. Function with non-empty params but Unavailable param_names fails closed.
    let mut fn_missing_names = base_function_interface("compute");
    fn_missing_names.function_param_names.remove("compute");
    let summary_missing_names =
        DeclarationSummary::from_file_interface(mod_id.clone(), &fn_missing_names)
            .expect("summary");
    assert_eq!(
        compute_semantic_digest(&summary_missing_names),
        DigestFreshness::Unprovable(UnprovableFreshnessReason::UnavailableMetadata {
            export_name: "compute".to_owned(),
            field: "param_names".to_owned(),
        })
    );

    // 5. Invalid schema version fails closed without hashing error text.
    let mut bad_version =
        DeclarationSummary::from_file_interface(mod_id, &base_function_interface("ok"))
            .expect("summary");
    bad_version.schema_version = 999;
    let verdict = compute_semantic_digest(&bad_version);
    assert!(!verdict.is_provable());
    assert!(matches!(
        verdict,
        DigestFreshness::Unprovable(UnprovableFreshnessReason::InvalidSummary { .. })
    ));
}

#[test]
fn injected_serialization_failures_fail_closed_and_never_hash_error_text() {
    let mod_id = module_id("demo", "1.0.0", "root", "src/fail.fab");
    let summary = DeclarationSummary::from_file_interface(mod_id, &base_function_interface("run"))
        .expect("summary");

    struct FailingWriteSink;
    impl SemanticFrameSink for FailingWriteSink {
        fn write_bytes(&mut self, _bytes: &[u8]) -> Result<(), SemanticDigestError> {
            Err(SemanticDigestError::SerializationFailed {
                detail: "injected write failure".to_owned(),
            })
        }
        fn finish(&mut self) -> Result<String, SemanticDigestError> {
            Ok(handroll::sha256_hex(b"injected write failure"))
        }
    }

    let mut write_sink = FailingWriteSink;
    let write_verdict = compute_semantic_digest_with_sink(&summary, &mut write_sink);
    assert_eq!(
        write_verdict,
        DigestFreshness::Unprovable(UnprovableFreshnessReason::SerializationFailed {
            detail: "injected write failure".to_owned(),
        })
    );
    assert!(write_verdict.digest().is_none());

    struct FailingFinishSink;
    impl SemanticFrameSink for FailingFinishSink {
        fn write_bytes(&mut self, _bytes: &[u8]) -> Result<(), SemanticDigestError> {
            Ok(())
        }
        fn finish(&mut self) -> Result<String, SemanticDigestError> {
            Err(SemanticDigestError::SerializationFailed {
                detail: "injected finish failure".to_owned(),
            })
        }
    }

    let mut finish_sink = FailingFinishSink;
    assert_eq!(
        compute_semantic_digest_with_sink(&summary, &mut finish_sink),
        DigestFreshness::Unprovable(UnprovableFreshnessReason::SerializationFailed {
            detail: "injected finish failure".to_owned(),
        })
    );

    struct CorruptHexSink;
    impl SemanticFrameSink for CorruptHexSink {
        fn write_bytes(&mut self, _bytes: &[u8]) -> Result<(), SemanticDigestError> {
            Ok(())
        }
        fn finish(&mut self) -> Result<String, SemanticDigestError> {
            Ok("not-a-sha256-digest".to_owned())
        }
    }

    let mut corrupt_sink = CorruptHexSink;
    assert!(matches!(
        compute_semantic_digest_with_sink(&summary, &mut corrupt_sink),
        DigestFreshness::Unprovable(UnprovableFreshnessReason::SerializationFailed { .. })
    ));

    // Also verify schema version constant matches the current framing contract.
    assert_eq!(SEMANTIC_DIGEST_SCHEMA_VERSION, 6);
    assert_eq!(
        SummaryConstValue::FloatBits(0.0_f64.to_bits()),
        SummaryConstValue::FloatBits(0)
    );
}

#[test]
fn outcome_and_provenance_table_round_trip_canonical_json() {
    let mod_id = module_id("demo", "1.0.0", "root", "src/prov.fab");
    let summary = DeclarationSummary::from_file_interface(mod_id.clone(), &base_struct_interface())
        .expect("summary");
    let decl_id = DeclarationId {
        module: mod_id.clone(),
        kind: SummaryDeclarationKind::Struct,
        name: "Boxed".to_owned(),
    };
    let member_id = MemberId {
        owner: decl_id.clone(),
        kind: SummaryMemberKind::Field,
        name: "first".to_owned(),
    };
    let mut provenance = ProvenanceTable::for_module(mod_id);
    provenance.insert_declaration(
        decl_id.clone(),
        SourceLocation {
            file: "src/prov.fab".to_owned(),
            span: Span::new(10, 42),
            start: Some(LineColumn { line: 2, column: 1 }),
            end: Some(LineColumn { line: 5, column: 2 }),
        },
    );
    provenance.insert_member(
        member_id.clone(),
        SourceLocation {
            file: "src/prov.fab".to_owned(),
            span: Span::new(20, 35),
            start: Some(LineColumn { line: 3, column: 5 }),
            end: Some(LineColumn {
                line: 3,
                column: 20,
            }),
        },
    );

    let outcome = SummaryDigestOutcome::compute(&summary, provenance);
    assert!(outcome.is_provable());
    let json = serde_json::to_string(&outcome).expect("serialize outcome");
    let decoded: SummaryDigestOutcome = serde_json::from_str(&json).expect("deserialize outcome");
    assert_eq!(decoded, outcome);
    assert_eq!(
        decoded
            .declaration_location(&decl_id)
            .expect("decl loc")
            .start,
        Some(LineColumn { line: 2, column: 1 })
    );
    assert_eq!(
        decoded
            .member_location(&member_id)
            .expect("member loc")
            .start,
        Some(LineColumn { line: 3, column: 5 })
    );
}

#[test]
fn param_has_default_changes_semantic_digest() {
    let mod_id = module_id("demo", "1.0.0", "root", "src/defaults.fab");
    let mut iface_plain = FileInterface::new();
    let mut callable = base_callable();
    callable.params = vec![InterfaceParam {
        ty: InterfaceTypeSnapshot::Primitive(Primitive::Int),
        mode: SemanticParamMode::Owned,
        optional: true,
        sponte: true,
        axis: false,
        has_default: false,
    }];
    iface_plain.insert(FileExport {
        name: "call".to_owned(),
        kind: FileExportKind::Function(callable),
    });
    iface_plain
        .function_param_names
        .insert("call".to_owned(), vec!["x".to_owned()]);

    let mut iface_defaulted = iface_plain.clone();
    if let Some(FileExportKind::Function(c)) =
        iface_defaulted.exports.get_mut("call").map(|e| &mut e.kind)
    {
        c.params[0].has_default = true;
    }

    let plain_summary = DeclarationSummary::from_file_interface(mod_id.clone(), &iface_plain)
        .expect("build plain summary");
    let defaulted_summary = DeclarationSummary::from_file_interface(mod_id, &iface_defaulted)
        .expect("build defaulted summary");
    let plain_digest = expect_provable(&plain_summary);
    let defaulted_digest = expect_provable(&defaulted_summary);
    assert_ne!(
        plain_digest, defaulted_digest,
        "param.has_default change must invalidate semantic digest"
    );
}

#[test]
fn space_semantic_digest_invalidates_on_axis_method_order_and_derived_changes() {
    use radix_semantic_core::file_interface::{
        InterfaceSpaceAxis, InterfaceSpaceExport, InterfaceSpaceMethod,
    };

    let mod_id = module_id("spaces", "1.0.0", "root", "src/grid.fab");
    let make_space_iface =
        |axes: Vec<InterfaceSpaceAxis>, methods: Vec<InterfaceSpaceMethod>, is_derived: bool| {
            let mut iface = FileInterface::new();
            iface.insert(FileExport {
                name: "Grid".to_owned(),
                kind: FileExportKind::Space(InterfaceSpaceExport {
                    name: "Grid".to_owned(),
                    params: Vec::new(),
                    witness_kinds: Vec::new(),
                    value_params: Vec::new(),
                    axes,
                    methods,
                    is_derived,
                    relation: None,
                    mapping: None,
                    domain: None,
                    family: None,
                    binder: None,
                }),
            });
            iface
        };

    let base_axes = vec![
        InterfaceSpaceAxis {
            name: "row".to_owned(),
            ty: InterfaceTypeSnapshot::Primitive(Primitive::Int),
        },
        InterfaceSpaceAxis {
            name: "col".to_owned(),
            ty: InterfaceTypeSnapshot::Primitive(Primitive::Int),
        },
    ];
    let base_methods = vec![InterfaceSpaceMethod {
        name: "area".to_owned(),
        ret: InterfaceTypeSnapshot::Primitive(Primitive::Int),
    }];

    let base_sum = DeclarationSummary::from_file_interface(
        mod_id.clone(),
        &make_space_iface(base_axes.clone(), base_methods.clone(), false),
    )
    .expect("base summary");
    let base_digest = expect_provable(&base_sum);

    // 1. Axis reordering must invalidate digest.
    let reordered_axes = vec![base_axes[1].clone(), base_axes[0].clone()];
    let reordered_sum = DeclarationSummary::from_file_interface(
        mod_id.clone(),
        &make_space_iface(reordered_axes, base_methods.clone(), false),
    )
    .expect("reordered summary");
    assert_ne!(base_digest, expect_provable(&reordered_sum));

    // 2. Method return type edit must invalidate digest.
    let changed_methods = vec![InterfaceSpaceMethod {
        name: "area".to_owned(),
        ret: InterfaceTypeSnapshot::Primitive(Primitive::Float),
    }];
    let method_sum = DeclarationSummary::from_file_interface(
        mod_id.clone(),
        &make_space_iface(base_axes.clone(), changed_methods, false),
    )
    .expect("method summary");
    assert_ne!(base_digest, expect_provable(&method_sum));

    // 3. Derived flag change must invalidate digest.
    let derived_sum = DeclarationSummary::from_file_interface(
        mod_id,
        &make_space_iface(base_axes, base_methods, true),
    )
    .expect("derived summary");
    assert_ne!(base_digest, expect_provable(&derived_sum));
}

#[test]
fn space_method_size_bindings_roundtrip_and_change_digest() {
    use radix_semantic_core::file_interface::{
        InterfaceIndexSnapshot, InterfaceSpaceAxisValue, InterfaceSpaceDomain,
        InterfaceSpaceDomainMethod, InterfaceSpaceExport, InterfaceSpacePredicateExpr,
    };
    let make_summary = |value, defining_space: &str| {
        let mut iface = FileInterface::new();
        iface.insert(FileExport {
            name: "Product".into(),
            kind: FileExportKind::Space(InterfaceSpaceExport {
                name: "Product".into(),
                params: vec![],
                witness_kinds: vec![],
                value_params: vec![],
                axes: vec![],
                methods: vec![],
                is_derived: true,
                relation: None,
                mapping: None,
                domain: Some(InterfaceSpaceDomain {
                    type_param_names: vec![],
                    axes: vec![],
                    methods: vec![InterfaceSpaceDomainMethod {
                        name: "limit".into(),
                        origin: Some(radix_types::space::SpaceMemberOrigin {
                            provider: "spaces".into(),
                            package: None,
                            module_path: vec!["grid".into()],
                            space: defining_space.into(),
                            member: "limit".into(),
                        }),
                        return_ty: InterfaceTypeSnapshot::Primitive(Primitive::Unsigned),
                        axis_deps: vec![],
                        size_bindings: vec![(
                            "Side".into(),
                            InterfaceIndexSnapshot::Literal(value),
                        )],
                    }],
                    predicate: InterfaceSpacePredicateExpr::Value(InterfaceSpaceAxisValue::Bool(
                        true,
                    )),
                }),
                family: None,
                binder: None,
            }),
        });
        DeclarationSummary::from_file_interface(
            module_id("spaces", "1", "root", "grid.fab"),
            &iface,
        )
        .unwrap()
    };
    let original = make_summary(16, "Grid");
    let encoded = original.to_canonical_json().unwrap();
    let decoded = DeclarationSummary::from_canonical_json(&encoded).unwrap();
    assert_eq!(original, decoded);
    let reloaded = decoded.to_file_interface().unwrap();
    let Some(FileExportKind::Space(space)) =
        reloaded.exports.get("Product").map(|export| &export.kind)
    else {
        panic!("expected product space");
    };
    assert_eq!(
        space.domain.as_ref().unwrap().methods[0].size_bindings,
        vec![("Side".into(), InterfaceIndexSnapshot::Literal(16))]
    );
    assert_eq!(
        space.domain.as_ref().unwrap().methods[0]
            .origin
            .as_ref()
            .unwrap()
            .space,
        "Grid"
    );
    assert_ne!(
        expect_provable(&original),
        expect_provable(&make_summary(3, "Grid"))
    );
    assert_ne!(
        expect_provable(&original),
        expect_provable(&make_summary(16, "Other"))
    );
}

#[test]
fn mapping_operands_survive_summary_and_change_digest() {
    use radix_semantic_core::file_interface::{
        InterfaceNominalKind, InterfaceNominalType, InterfaceSpaceExport, InterfaceSpaceMapping,
        InterfaceSpaceRef,
    };
    let reference = |name: &str| {
        InterfaceSpaceRef::Named(InterfaceNominalType {
            kind: InterfaceNominalKind::Space,
            name: name.into(),
            identity: Some(
                radix_semantic_core::file_interface::InterfaceLibraryIdentity {
                    provider: "spaces".into(),
                    package: None,
                    module_path: vec!["grid".into()],
                },
            ),
            kind_guessed: false,
        })
    };
    let make_summary = |codomain: &str| {
        let mut iface = FileInterface::new();
        iface.insert(FileExport {
            name: "Maps".into(),
            kind: FileExportKind::Space(InterfaceSpaceExport {
                name: "Maps".into(),
                params: vec![],
                witness_kinds: vec![],
                value_params: vec![],
                axes: vec![],
                methods: vec![],
                is_derived: true,
                domain: None,
                relation: None,
                mapping: Some(InterfaceSpaceMapping {
                    type_param_names: vec![],
                    domain: reference("Input"),
                    codomain: InterfaceSpaceRef::Mapping {
                        domain: Box::new(reference("Input")),
                        codomain: Box::new(reference(codomain)),
                    },
                    alias: None,
                }),
                family: None,
                binder: None,
            }),
        });
        DeclarationSummary::from_file_interface(
            module_id("spaces", "1", "root", "grid.fab"),
            &iface,
        )
        .unwrap()
    };
    let original = make_summary("Output");
    let encoded = original.to_canonical_json().unwrap();
    let decoded = DeclarationSummary::from_canonical_json(&encoded).unwrap();
    assert_eq!(decoded, original);
    let restored = decoded.to_file_interface().unwrap();
    let Some(FileExportKind::Space(space)) =
        restored.exports.get("Maps").map(|export| &export.kind)
    else {
        panic!("space")
    };
    assert!(matches!(
        space.mapping.as_ref().unwrap().codomain,
        InterfaceSpaceRef::Mapping { .. }
    ));
    assert_ne!(
        expect_provable(&original),
        expect_provable(&make_summary("Other"))
    );
}

#[test]
fn field_consumer_digest_tracks_domain_element_layout_and_access() {
    let source = |domain: &str, elem: &str, layout: &str, mode: &str| {
        format!(
            "spatium GridA {{ axis magnitudo x ∈ ante 4 }}\nspatium GridB {{ axis magnitudo x ∈ ante 4 }}\nfunctio consume({mode}ager<{domain}, {elem}{layout}> f) → vacuum {{}}\n"
        )
    };
    let digest_for = |domain: &str, elem: &str, layout: &str, mode: &str| {
        let (summary, _) = build_from_source(
            &module_id("fields", "1", "root", "grid.fab"),
            "grid.fab",
            &source(domain, elem, layout, mode),
            &["GridA", "GridB", "consume"],
        );
        expect_provable(&summary)
    };

    let base = digest_for("GridA", "f32", "", "");
    let explicit_compact = digest_for("GridA", "f32", ", via compact", "");
    let diff_domain = digest_for("GridB", "f32", "", "");
    let diff_layout = digest_for("GridA", "f32", ", via masked", "");
    let diff_element = digest_for("GridA", "f64", "", "");
    let diff_access_mut = digest_for("GridA", "f32", "", "in ");
    let diff_access_ref = digest_for("GridA", "f32", "", "de ");

    assert_eq!(base, explicit_compact);
    assert_ne!(
        base, diff_domain,
        "domain change must alter digest despite equal element count"
    );
    assert_ne!(
        base, diff_layout,
        "layout change must alter digest despite equal element count"
    );
    assert_ne!(base, diff_element, "element change must alter digest");
    assert_ne!(base, diff_access_mut, "mut access change must alter digest");
    assert_ne!(base, diff_access_ref, "ref access change must alter digest");
    assert_ne!(diff_access_mut, diff_access_ref);
}

#[test]
fn relation_operands_survive_summary_and_change_digest() {
    use radix_module::syntax::SpaceBinOp;
    use radix_semantic_core::file_interface::{
        InterfaceNominalKind, InterfaceNominalType, InterfaceSpaceAxisValue, InterfaceSpaceExport,
        InterfaceSpaceMapping, InterfaceSpacePredicateExpr, InterfaceSpaceRef,
    };
    use radix_types::SpacePredicateBinOp;

    let reference = |name: &str| {
        InterfaceSpaceRef::Named(InterfaceNominalType {
            kind: InterfaceNominalKind::Space,
            name: name.into(),
            identity: Some(
                radix_semantic_core::file_interface::InterfaceLibraryIdentity {
                    provider: "spaces".into(),
                    package: None,
                    module_path: vec!["rel".into()],
                },
            ),
            kind_guessed: false,
        })
    };
    let refined = |base: &str, excluded: i128| InterfaceSpaceRef::Refine {
        base: Box::new(reference(base)),
        span: (10, 25),
        predicate: Some(Box::new(InterfaceSpacePredicateExpr::Binary {
            op: SpacePredicateBinOp::NotEq,
            lhs: Box::new(InterfaceSpacePredicateExpr::Axis(0)),
            rhs: Box::new(InterfaceSpacePredicateExpr::Value(
                InterfaceSpaceAxisValue::Int(excluded),
            )),
        })),
    };
    let make_rel = |left: InterfaceSpaceRef, right: InterfaceSpaceRef| {
        let mut iface = FileInterface::new();
        iface.insert(FileExport {
            name: "Rel".into(),
            kind: FileExportKind::Space(InterfaceSpaceExport {
                name: "Rel".into(),
                params: vec![],
                witness_kinds: vec![],
                value_params: vec![],
                axes: vec![],
                methods: vec![],
                is_derived: true,
                domain: None,
                mapping: None,
                relation: Some(InterfaceSpaceRef::Relation {
                    left: Box::new(left),
                    right: Box::new(right),
                }),
                family: None,
                binder: None,
            }),
        });
        DeclarationSummary::from_file_interface(module_id("spaces", "1", "root", "rel.fab"), &iface)
            .unwrap()
    };
    let make_rep_map = |curried: bool| {
        let mut iface = FileInterface::new();
        let mapping = if curried {
            InterfaceSpaceMapping {
                type_param_names: vec![],
                domain: reference("A"),
                codomain: InterfaceSpaceRef::Mapping {
                    domain: Box::new(reference("B")),
                    codomain: Box::new(reference("Bit")),
                },
                alias: None,
            }
        } else {
            InterfaceSpaceMapping {
                type_param_names: vec![],
                domain: InterfaceSpaceRef::Binary {
                    left: Box::new(reference("A")),
                    op: SpaceBinOp::Product,
                    right: Box::new(reference("B")),
                },
                codomain: reference("Bit"),
                alias: None,
            }
        };
        iface.insert(FileExport {
            name: "Rel".into(),
            kind: FileExportKind::Space(InterfaceSpaceExport {
                name: "Rel".into(),
                params: vec![],
                witness_kinds: vec![],
                value_params: vec![],
                axes: vec![],
                methods: vec![],
                is_derived: true,
                domain: None,
                relation: None,
                mapping: Some(mapping),
                family: None,
                binder: None,
            }),
        });
        DeclarationSummary::from_file_interface(module_id("spaces", "1", "root", "rel.fab"), &iface)
            .unwrap()
    };

    let ab = make_rel(reference("A"), reference("B"));
    let ba = make_rel(reference("B"), reference("A"));
    let aa = make_rel(reference("A"), reference("A"));
    let refined_1 = make_rel(refined("A", 1), reference("B"));
    let refined_0 = make_rel(refined("A", 0), reference("B"));
    let rep_prod = make_rep_map(false);
    let rep_curry = make_rep_map(true);

    for (summary, expect_refined) in [(&ab, false), (&ba, false), (&aa, false), (&refined_1, true)]
    {
        let encoded = summary.to_canonical_json().unwrap();
        let decoded = DeclarationSummary::from_canonical_json(&encoded).unwrap();
        assert_eq!(decoded, *summary);
        let restored = decoded.to_file_interface().unwrap();
        let Some(FileExportKind::Space(space)) =
            restored.exports.get("Rel").map(|export| &export.kind)
        else {
            panic!("space")
        };
        assert!(space.mapping.is_none());
        let Some(InterfaceSpaceRef::Relation { left, .. }) = space.relation.as_ref() else {
            panic!("expected Relation, got {:?}", space.relation);
        };
        if expect_refined {
            assert!(matches!(
                left.as_ref(),
                InterfaceSpaceRef::Refine {
                    predicate: Some(_),
                    ..
                }
            ));
        }
    }

    let d_ab = expect_provable(&ab);
    let d_ba = expect_provable(&ba);
    let d_aa = expect_provable(&aa);
    let d_r1 = expect_provable(&refined_1);
    let d_r0 = expect_provable(&refined_0);
    let d_prod = expect_provable(&rep_prod);
    let d_curry = expect_provable(&rep_curry);

    assert_ne!(d_ab, d_ba, "swapping relation endpoints must change digest");
    assert_ne!(d_ab, d_aa, "repeated vs distinct endpoints must differ");
    assert_ne!(
        d_r1, d_r0,
        "editing endpoint refinement predicate must change digest"
    );
    assert_ne!(d_r1, d_ab, "refined vs unrefined endpoint must differ");
    assert_ne!(
        d_ab, d_prod,
        "relation must not share digest with (A x B) -> Bit"
    );
    assert_ne!(
        d_ab, d_curry,
        "relation must not share digest with A -> (B -> Bit)"
    );
}

#[test]
fn family_semantic_digest_alpha_invariant_and_bound_sensitive() {
    use radix_module::syntax::{GenericParamKind, SpaceParamKind};
    use radix_semantic_core::file_interface::{
        InterfaceAppliedArg, InterfaceGenericParam, InterfaceIndexSnapshot,
        InterfaceLibraryIdentity, InterfaceNominalKind, InterfaceNominalType, InterfaceSpaceExport,
        InterfaceSpaceFamily, InterfaceSpaceFamilyParam, InterfaceSpaceRef,
        InterfaceSpaceValueParam,
    };

    let build = |space_param: &str,
                 point_param: &str,
                 val_param: &str,
                 first_kind: SpaceParamKind,
                 bound: u64| {
        let identity = InterfaceLibraryIdentity {
            provider: "fam".into(),
            package: Some("fam".into()),
            module_path: vec!["worker".into()],
        };
        let mut iface = FileInterface::new().with_identity(identity.clone());
        let value_params = vec![InterfaceSpaceValueParam {
            name: val_param.into(),
            ty: InterfaceTypeSnapshot::Point(Box::new(InterfaceSpaceRef::Param { index: 0 })),
            used: true,
        }];
        iface.insert(FileExport {
            name: "Staff".into(),
            kind: FileExportKind::Space(InterfaceSpaceExport {
                name: "Staff".into(),
                params: vec![
                    InterfaceGenericParam::new(space_param, GenericParamKind::Type),
                    InterfaceGenericParam::new(point_param, GenericParamKind::Type),
                ],
                witness_kinds: vec![Some(first_kind), Some(SpaceParamKind::Point)],
                value_params: value_params.clone(),
                axes: vec![],
                methods: vec![],
                is_derived: true,
                domain: None,
                mapping: None,
                relation: None,
                family: Some(InterfaceSpaceFamily {
                    root: InterfaceNominalType {
                        kind: InterfaceNominalKind::Space,
                        name: "Worker".into(),
                        identity: Some(identity),
                        kind_guessed: false,
                    },
                    partial_args: vec![InterfaceAppliedArg::Size(InterfaceIndexSnapshot::Literal(
                        bound,
                    ))],
                    params: vec![
                        InterfaceSpaceFamilyParam {
                            name: space_param.into(),
                            kind: Some(first_kind),
                            is_size: false,
                        },
                        InterfaceSpaceFamilyParam {
                            name: point_param.into(),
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
            module_id("fam", "1", "root", "worker.fab"),
            &iface,
        )
        .unwrap();
        let DigestFreshness::Provable(digest) =
            crate::ir_cache::semantic_digest::compute_semantic_digest(&summary)
        else {
            panic!("expected provable family digest");
        };
        digest
    };

    let base = build("T", "P", "team", SpaceParamKind::Space, 8);
    let alpha_renamed_value = build("T", "P", "cohort", SpaceParamKind::Space, 8);
    let swapped_kind = build("T", "P", "team", SpaceParamKind::Point, 8);
    let edited_bound = build("T", "P", "team", SpaceParamKind::Space, 16);

    assert_eq!(
        base, alpha_renamed_value,
        "alpha-renaming value parameter must preserve semantic digest"
    );
    assert_ne!(
        base, swapped_kind,
        "swapping space vs point witness kind must change semantic digest"
    );
    assert_ne!(
        base, edited_bound,
        "editing partial specialization bound must change semantic digest"
    );
}
