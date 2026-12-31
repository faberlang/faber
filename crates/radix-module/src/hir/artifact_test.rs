//! FHIR artifact validation and round-trip preservation at the analyzed-module boundary.

use super::*;
use crate::driver::{AnalyzeRequest, AnalyzedModule};
use radix_hir_fhir::HirArtifact;
use std::collections::BTreeMap;
use std::error::Error;
use std::path::{Path, PathBuf};

fn load_text(text: &str) -> Result<AnalyzedModule, HirArtifactError> {
    super::load_package_unit_sexp(text)
}

// Delete a used name from the serialized interner, leaving its HIR use intact.
fn load_with_missing_symbol(artifact: &HirArtifact, missing: &str) -> Result<AnalyzedModule, HirArtifactError> {
    use radix_sexp::sexp::Sexp;
    fn remove(value: &mut Sexp, missing: &str) -> usize {
        let Sexp::List(items) = value else { return 0 };
        let mut removed = 0;
        if matches!(items.first(), Some(Sexp::Symbol(tag)) if tag == "interner") {
            let before = items.len();
            items.retain(|item| !matches!(item, Sexp::Str(text) if text == missing));
            removed += before - items.len();
        }
        removed
            + items
                .iter_mut()
                .map(|item| remove(item, missing))
                .sum::<usize>()
    }
    let mut document = radix_hir_fhir::sexp::parse_text(&serialize_text(artifact)).unwrap();
    assert_eq!(remove(&mut document, missing), 1);
    load_text(&document.to_string_pretty())
}

fn text_minimal_test_artifact() -> HirArtifact {
    let mut artifact = minimal_test_artifact();
    artifact.hir.items[0].def_id = radix_types::DefId(radix_types::USER_DEF_ID_BASE + 1);
    artifact.kernel_eligibility.functions[0].0 = artifact.hir.items[0].def_id;
    artifact
}

fn serialize_text(artifact: &HirArtifact) -> String {
    radix_hir_fhir::encode_sexp(artifact).expect("serialize text artifact")
}

struct LibraryHomeOverride(Option<PathBuf>);

impl LibraryHomeOverride {
    fn set(home: &Path) -> Self {
        let previous =
            crate::import_resolve::library_home_test_support::set_thread_library_home(Some(home.to_path_buf()));
        Self(previous)
    }
}

impl Drop for LibraryHomeOverride {
    fn drop(&mut self) {
        crate::import_resolve::library_home_test_support::set_thread_library_home(self.0.take());
    }
}

#[test]
fn error_display_messages() {
    let malformed = HirArtifactError::Malformed(postcard::Error::DeserializeUnexpectedEnd);
    assert!(format!("{malformed}").contains("malformed HIR artifact"));

    let truncated = HirArtifactError::TruncatedArtifact;
    assert!(format!("{truncated}").contains("truncated HIR artifact"));

    let version = HirArtifactError::UnsupportedSchemaVersion { found: 1, expected: 2 };
    let msg = format!("{version}");
    assert!(msg.contains("unsupported HIR artifact schema version 1"));
    assert!(msg.contains("expected 2"));

    let dangling = HirArtifactError::DanglingIndex { kind: "interner", index: 99, arena_size: 10 };
    let msg = format!("{dangling}");
    assert!(msg.contains("dangling interner index 99"));
    assert!(msg.contains("arena size 10"));

    let snapshot = HirArtifactError::MalformedSnapshot { kind: "types", detail: "missing primitive type Nihil".into() };
    let msg = format!("{snapshot}");
    assert!(msg.contains("malformed types snapshot"));
    assert!(msg.contains("missing primitive type Nihil"));

    let presentation = HirArtifactError::InvalidPresentation { issue: "duplicate_owner_anchor", anchor: 7 };
    let msg = format!("{presentation}");
    assert!(msg.contains("invalid presentation: duplicate_owner_anchor"));
    assert!(msg.contains("anchor 7"));
}

#[test]
fn malformed_has_source() {
    let err = postcard::Error::DeserializeUnexpectedEnd;
    let malformed = HirArtifactError::Malformed(err);
    let source = Error::source(&malformed);
    assert!(source.is_some());
}

#[test]
fn non_malformed_has_no_source() {
    let err = HirArtifactError::TruncatedArtifact;
    assert!(Error::source(&err).is_none());

    let err = HirArtifactError::UnsupportedSchemaVersion { found: 1, expected: 2 };
    assert!(Error::source(&err).is_none());

    let err = HirArtifactError::DanglingIndex { kind: "x", index: 0, arena_size: 0 };
    assert!(Error::source(&err).is_none());

    let err = HirArtifactError::MalformedSnapshot { kind: "types", detail: "bad".into() };
    assert!(Error::source(&err).is_none());
}

#[test]
fn malformed_rejects_garbage_bytes() {
    // Invalid text must never panic or reach reconstruction.
    let result = load_text("(invalid");
    assert!(matches!(result, Err(HirArtifactError::MalformedSnapshot { kind: "sexp", .. })));
}

/// Construct a minimal valid HirArtifact for loader tests.
fn minimal_test_artifact() -> HirArtifact {
    use radix_hir::{HirFunction, HirId, HirItem, HirItemKind, HirModule, LibraryRegistry};
    use radix_hir_fhir::{DisplayTokensWire, FunctionFactTableWire, ResolverSnapshot, SCHEMA_VERSION, SourceIdentity};

    let types = TypeTable::new();
    let item = HirItem {
        annotations: Vec::new(),
        id: HirId(0),
        def_id: radix_types::DefId(0),
        kind: HirItemKind::Function(Box::new(HirFunction {
            name: radix_lexer::Symbol(0),
            type_params: Vec::new(),
            params: Vec::new(),
            cli_args: None,
            ret_ty: None,
            err_ty: None,
            body: None,
            posture: radix_syntax::CallablePosture::SyncFinite,
            is_async: false,
            is_generator: false,
            is_kernel: false,
            test: None,
            field_walk_template: false,
            field_walk_instance: false,
            is_capturing: false,
            is_pure: false,
            is_readonly: false,
            is_static: false,
            is_arena: false,
        })),
        span: radix_lexer::Span::default(),
    };
    let hir = HirModule {
        items: vec![item],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };

    HirArtifact {
        schema_version: SCHEMA_VERSION,
        portable_policy: String::new(),
        shape_hash: radix_hir_fhir::wire_shape_hash(),
        source_identity: SourceIdentity { content_hash: "abc123".to_string(), relative_path: "test.faber".to_string() },
        hir,
        presentation: empty_presentation(),
        cli_program: None,
        types: types.snapshot(),
        authored_wide_int: None,
        resolved_generic_calls: Vec::new(),
        conversion_policy_verdicts: Vec::new(),
        radix_lanes: Vec::new(),
        interner: vec!["main".to_string(), "test".to_string()],
        resolver: ResolverSnapshot {
            namespace_exports: Vec::new(),
            file_interfaces: Vec::new(),
            used_namespaces: Vec::new(),
            imported_nominal_types: Vec::new(),
            ambiguous_imported_nominal_types: Vec::new(),
            conversion_rows: Vec::new(),
            module_bindings: Vec::new(),
            selective_shader_contract_roles: Vec::new(),
        },
        libraries: LibraryRegistry::default(),
        function_facts: FunctionFactTableWire { entries: Vec::new(), entry: None },
        resolved_uses: Vec::new(),
        analysis_stamp: 1,
        gpu_builtins: Vec::new(),
        capability_provenance: radix_hir_fhir::FunctionProvenanceTableWire::default(),
        provider_units: BTreeMap::new(),
        local_constant_facts: Vec::new(),
        shape_obligations: radix_hir_fhir::ShapeObligationTableWire::default(),
        contract_roles: radix_hir_fhir::ContractRolesWire::default(),
        kernel_requirements: radix_hir_fhir::KernelRequirementsWire::default(),
        kernel_eligibility: radix_hir_fhir::KernelEligibilityWire {
            functions: vec![(
                radix_types::DefId(0),
                radix_hir_fhir::FunctionEligibilityWire {
                    status: radix_hir_fhir::EligibilityStatusWire::Unproven,
                    reasons: vec![radix_hir_fhir::EligibilityReasonWire::MissingBody],
                    dependencies: Vec::new(),
                },
            )],
        },
        tensor_edge_policies: radix_hir_fhir::TensorEdgePolicyTableWire::default(),
        display_tokens: DisplayTokensWire {
            true_: "true".to_string(),
            false_: "false".to_string(),
            none: "none".to_string(),
            tuple: "tuple".to_string(),
        },
        conversation_constructor: None,
        discard_binding_exprs: Vec::new(),
        callable_discipline: Vec::new(),
        deprecations: Default::default(),
    }
}

/// A schema-v2 presentation sidecar with no trivia, no ends, and no entry.
fn empty_presentation() -> radix_hir::HirPresentation {
    radix_hir::HirPresentation::empty()
}

/// Serialize an artifact to text for round-trip testing.
fn serialize_artifact(artifact: &HirArtifact) -> String {
    serialize_text(artifact)
}

#[test]
fn loader_type_table_caches_rebuilt() {
    let artifact = text_minimal_test_artifact();
    let bytes = serialize_text(&artifact);
    let unit = load_text(&bytes).expect("load test artifact");

    // intern_map: hash-cons map is populated (at minimum, all primitives).
    // Verify a primitive lookup works.
    let nihil_id = unit.types.primitive(radix_types::Primitive::None);
    let found = unit.types.get(nihil_id);
    assert_eq!(found, &radix_types::Type::Primitive(radix_types::Primitive::None));

    // equals_memo: verify equals works (memo is populated lazily).
    assert!(unit.types.equals(nihil_id, nihil_id));

    // primitives map: verify all required primitives are present.
    for prim in [
        radix_types::Primitive::String,
        radix_types::Primitive::Int,
        radix_types::Primitive::Float,
        radix_types::Primitive::Bool,
        radix_types::Primitive::None,
        radix_types::Primitive::Void,
        radix_types::Primitive::Never,
        radix_types::Primitive::Unknown,
        radix_types::Primitive::Bytes,
        radix_types::Primitive::Regex,
        radix_types::Primitive::Match,
        radix_types::Primitive::Json,
        radix_types::Primitive::Value,
        radix_types::Primitive::Ascii,
        radix_types::Primitive::Instant,
    ] {
        let id = unit.types.primitive(prim);
        let ty = unit.types.get(id);
        assert_eq!(ty, &radix_types::Type::Primitive(prim), "primitive {prim:?} mismatch");
    }
}

#[test]
fn loader_resolver_builtins() {
    let artifact = text_minimal_test_artifact();
    let bytes = serialize_text(&artifact);
    let unit = load_text(&bytes).expect("load test artifact");

    // Builtin DefId fields are re-derived from compiler constants (None
    // when no builtins have been registered — the snapshot carries no
    // builtin data per F5). Verify they are present as Option.
    assert!(unit.resolver.builtin_forma_def_id().is_none());
    assert!(unit.resolver.builtin_scrinium_def_id().is_none());
    assert!(unit.resolver.builtin_status_def_id().is_none());
    assert!(unit.resolver.builtin_sermo_def_id().is_none());
    assert!(unit.resolver.builtin_meus_def_id().is_none());
    assert!(unit.resolver.builtin_tuus_def_id().is_none());
}

// ── EOT-2W selective-import loader round-trip ────────────────────────────

#[test]
fn selective_import_survives_module_hir_load() {
    // EOT-2M's `HirImport.selective` is an additive `#[serde(default)]` field,
    // so the module HIR serialize/load path carries it without a schema
    // ratchet: the ordered member/alias list and the marker must both survive
    // `load_text` (text decode + referential-integrity gate + cache
    // rebuild) unchanged.
    use radix_hir::{HirImport, HirImportItem};

    let mut artifact = text_minimal_test_artifact();
    artifact.interner = vec![
        "main".to_string(),
        "test".to_string(),
        "norma:consolum".to_string(),
        "dic".to_string(),
        "output".to_string(),
        "funde".to_string(),
    ];
    artifact.hir.items.push(radix_hir::HirItem {
        annotations: Vec::new(),
        id: radix_hir::HirId(1),
        def_id: radix_types::DefId(radix_types::USER_DEF_ID_BASE + 42),
        kind: radix_hir::HirItemKind::Import(HirImport {
            path: radix_lexer::Symbol(2),
            visibility: radix_syntax::Visibility::Private,
            items: vec![
                HirImportItem {
                    def_id: radix_types::DefId(radix_types::USER_DEF_ID_BASE + 40),
                    name: radix_lexer::Symbol(3),
                    alias: Some(radix_lexer::Symbol(4)),
                },
                HirImportItem {
                    def_id: radix_types::DefId(radix_types::USER_DEF_ID_BASE + 41),
                    name: radix_lexer::Symbol(5),
                    alias: None,
                },
            ],
            selective: true,
            target: None,
        }),
        span: radix_lexer::Span::default(),
    });

    let bytes = serialize_text(&artifact);
    let unit = load_text(&bytes).expect("selective artifact must load");

    let radix_hir::HirItemKind::Import(import) = &unit.hir.items[1].kind else {
        panic!("expected import item");
    };
    assert!(import.selective, "selective marker must survive text loading");
    assert_eq!(import.items.len(), 2, "ordered member list must survive");
    assert_eq!(import.items[0].alias, Some(radix_lexer::Symbol(4)));
}

#[test]
fn loader_interner_reconstruction() {
    let mut artifact = text_minimal_test_artifact();
    artifact.interner = vec!["alpha".to_string(), "beta".to_string(), "gamma".to_string()];
    let bytes = serialize_text(&artifact);
    let unit = load_text(&bytes).expect("load test artifact");

    // Symbol(u32) indices are stable: same string → same index.
    let sym0 = radix_lexer::Symbol(0);
    let sym1 = radix_lexer::Symbol(1);
    let sym2 = radix_lexer::Symbol(2);

    assert_eq!(unit.interner.resolve(sym0), "alpha");
    assert_eq!(unit.interner.resolve(sym1), "beta");
    assert_eq!(unit.interner.resolve(sym2), "gamma");
}

#[test]
fn loader_resolved_use_index_rebuilt() {
    use radix_hir_fhir::{ResolvedUseKeyWire, ResolvedUseKindWire, ResolvedUseWire};

    let mut artifact = text_minimal_test_artifact();
    let def_id = radix_types::DefId(radix_types::USER_DEF_ID_BASE + 1); // matches the single item's def_id
    artifact.resolved_uses = vec![
        ResolvedUseWire {
            key: ResolvedUseKeyWire::Local(def_id),
            kind: ResolvedUseKindWire::Call,
            enclosing: None,
            local: None,
        },
        ResolvedUseWire {
            key: ResolvedUseKeyWire::Portable("pkg::func".to_string()),
            kind: ResolvedUseKindWire::ImportBinding,
            enclosing: None,
            local: None,
        },
    ];
    let bytes = serialize_text(&artifact);
    let unit = load_text(&bytes).expect("load test artifact");

    // Verify uses vector is populated.
    assert_eq!(unit.resolved_uses.len(), 2);

    // Verify by_local lookup.
    let local_uses: Vec<_> = unit.resolved_uses.uses_of_local(def_id).collect();
    assert_eq!(local_uses.len(), 1);
    assert_eq!(local_uses[0].kind, ResolvedUseKind::Call);

    // Verify by_portable lookup.
    let portable_uses: Vec<_> = unit.resolved_uses.uses_of_portable("pkg::func").collect();
    assert_eq!(portable_uses.len(), 1);
    assert_eq!(portable_uses[0].kind, ResolvedUseKind::ImportBinding);
}

const SELECTIVE_IMPORT_LATIN_FIXTURE: &str = r#"+++ toml
locale = "la"

+++ faber
importa ex "norma:console" sit { write_partial ut output, write_bytes ut output_bytes }

functio scribe((textus) → vacuum sink, textus nomen) → vacuum {
    sink(nomen)
}

incipit {
    sit textus nomen ← "salve"
    nota nomen
}
"#;

#[test]
fn resolved_use_locals_survive_the_fhir_round_trip() {
    // The loaded resolved-use index must index the same local defs as direct
    // analysis: import-binding records stay declaration facts (never counted
    // as local uses), and a portable-keyed use keeps its unit-local binding.
    use crate::codegen::Target;
    use crate::driver::{Config, Session, analyze_source};
    use crate::hir::serialize::from_analyzed;

    let source = SELECTIVE_IMPORT_LATIN_FIXTURE;
    let session = Session::new(
        Config::default()
            .with_latin_locale()
            .with_dev_locale_root()
            .with_target(Target::HirRust),
    );
    let original = analyze_source(&session, "selective-import.fab", source, AnalyzeRequest::default())
        .expect("selective import fixture analyzes");

    let artifact = from_analyzed(&original, "selective-import", "selective-import.fab");
    let bytes = serialize_text(&artifact);
    let loaded = load_text(&bytes).expect("selective-import artifact must load");

    // A callable presentation is accepted only when its children witness the signature.
    let mut corrupt = artifact.clone();
    let form = corrupt
        .presentation
        .authored_types
        .iter_mut()
        .find(|entry| {
            entry.form.args.len() == 2
                && matches!(
                    artifact.types.types().get(entry.form.ty.0 as usize),
                    Some(radix_types::Type::Func(_))
                )
        })
        .expect("fixture has callable type form");
    let radix_hir::HirTypeFormArg::Type(child) = &mut form.form.args[0] else {
        panic!("type argument")
    };
    child.ty = radix_types::TypeId(5);
    assert!(
        matches!(
            load_text(&serialize_text(&corrupt)),
            Err(HirArtifactError::InvalidPresentation { issue: "nested_witness_mismatch", .. })
        ),
        "bad callable child must be refused"
    );
    let mut corrupt = artifact.clone();
    let form = corrupt
        .presentation
        .authored_types
        .iter_mut()
        .find(|entry| {
            entry.form.args.len() == 2
                && matches!(
                    artifact.types.types().get(entry.form.ty.0 as usize),
                    Some(radix_types::Type::Func(_))
                )
        })
        .unwrap();
    form.form.args.pop();
    assert!(matches!(
        load_text(&serialize_text(&corrupt)),
        Err(HirArtifactError::InvalidPresentation { issue: "canonical_shape", .. })
    ));

    assert_eq!(
        loaded.resolved_uses.locals_used(),
        original.resolved_uses.locals_used(),
        "loaded resolved-use index must index exactly the local defs direct analysis indexes"
    );
}

#[test]
fn display_tokens_survive_the_fhir_round_trip() {
    // The unit's print words follow the code locale; a loaded artifact must
    // keep the author's locale tokens instead of the Latin loader default.
    use crate::codegen::Target;
    use crate::driver::{Config, Session, analyze_source};
    use crate::hir::serialize::from_analyzed;

    let en_source = "+++\nlocale = \"en\"\n+++\n\nfn salve() { }";
    let la_source = "+++\nlocale = \"la\"\n+++\n\nfunctio salve() { }";
    let session = Session::new(
        Config::default()
            .with_latin_locale()
            .with_dev_locale_root()
            .with_target(Target::HirRust),
    );

    for (name, source) in [("display-en.faber", en_source), ("display-la.faber", la_source)] {
        let original =
            analyze_source(&session, name, source, AnalyzeRequest::default()).expect("display-token fixture analyzes");
        let artifact = from_analyzed(&original, name, name);
        let bytes = radix_hir_fhir::encode_sexp(&artifact).expect("serialize display-token artifact");
        let loaded = load_package_unit_sexp(&bytes).expect("display-token artifact must load");

        assert_eq!(
            loaded.display_tokens, original.display_tokens,
            "loaded display tokens must match the analyzed unit for {name}"
        );
        if name == "display-en.faber" {
            assert_eq!(loaded.display_tokens.true_, "true");
        } else {
            assert_eq!(loaded.display_tokens.true_, "verum");
        }
    }
}

/// Analyze `source`, serialize it to FHIR, and return the loaded unit.
fn load_unit_for(source: &str) -> Result<AnalyzedModule, HirArtifactError> {
    use crate::codegen::Target;
    use crate::driver::{Config, Session, analyze_source};
    use crate::hir::serialize::from_analyzed;

    let session = Session::new(
        Config::default()
            .with_latin_locale()
            .with_dev_locale_root()
            .with_target(Target::HirRust),
    );
    let original = analyze_source(&session, "comptime-fold.fab", source, AnalyzeRequest::default())
        .expect("comptime-fold fixture analyzes");
    let artifact = from_analyzed(&original, "comptime-fold", "comptime-fold.fab");
    let text = serialize_text(&artifact);
    load_text(&text)
}

#[test]
fn authored_policy_range_survives_the_fhir_round_trip() {
    let loaded = load_unit_for(concat!(
        "+++\nlocale = \"en\"\n+++\n",
        "fn bounded() → signed {\n",
        "    let trapping<i32, -∞‥8> value ← 1\n",
        "    return 0\n",
        "}\n",
    ))
    .expect("ranged-policy artifact must load");
    let authored = loaded
        .presentation
        .authored_types
        .iter()
        .find(|authored| matches!(authored.form.args.as_slice(), [radix_hir::HirTypeFormArg::Range(_)]))
        .expect("range spelling remains in the authored HIR form");
    let [radix_hir::HirTypeFormArg::Range(range)] = authored.form.args.as_slice() else {
        unreachable!("the filter selected a single range argument");
    };
    assert_eq!(range.lo, radix_hir::HirRangeBound::Unbounded { negative: true });
    assert_eq!(range.hi, radix_hir::HirRangeBound::Literal("8".to_owned()));
    assert!(!range.inclusive);
}

#[test]
fn comptime_module_constant_survives_the_fhir_round_trip() {
    let source = concat!(
        "+++\nlocale = \"en\"\n+++\n\n",
        "const signed N = comptime {\n",
        "    const signed t = 3\n",
        "    return t\n",
        "}\n",
    );
    let loaded = load_unit_for(source).expect("module comptime constant artifact loads");
    let constant = loaded
        .hir
        .items
        .iter()
        .find_map(|item| match &item.kind {
            radix_hir::HirItemKind::Constant(konst) if loaded.interner.resolve(konst.name) == "N" => Some(konst),
            _ => None,
        })
        .expect("module constant is present after loading");
    assert!(matches!(
        &constant.value.kind,
        radix_hir::HirExpressionKind::Literal(radix_hir::HirLiteral::Int(3))
    ));
}

#[test]
fn comptime_block_constant_survives_the_fhir_round_trip() {
    let source = concat!(
        "+++\nlocale = \"en\"\n+++\n\n",
        "main {\n",
        "    const signed x = comptime {\n",
        "        const signed t = 3\n",
        "        return t\n",
        "    }\n",
        "    print x\n",
        "}\n",
    );
    load_unit_for(source).expect("block comptime constant artifact loads");
}

#[test]
fn comptime_class_constant_survives_the_fhir_round_trip() {
    let source = concat!(
        "+++\nlocale = \"en\"\n+++\n\n",
        "class Tab {\n",
        "    const signed X = comptime {\n",
        "        const signed t = 3\n",
        "        return t\n",
        "    }\n",
        "}\n\n",
        "main {\n",
        "    print Tab.X\n",
        "}\n",
    );
    let loaded = load_unit_for(source).expect("class comptime constant artifact loads");
    let strukt = loaded
        .hir
        .items
        .iter()
        .find_map(|item| match &item.kind {
            radix_hir::HirItemKind::Struct(strukt) if loaded.interner.resolve(strukt.name) == "Tab" => Some(strukt),
            _ => None,
        })
        .expect("class is present after loading");
    let field = strukt
        .fields
        .iter()
        .find(|field| loaded.interner.resolve(field.name) == "X")
        .expect("class constant is present after loading");
    assert!(matches!(
        field.init.as_ref().map(|init| &init.kind),
        Some(radix_hir::HirExpressionKind::Literal(radix_hir::HirLiteral::Int(3)))
    ));
}

#[test]
fn embed_local_static_loads() {
    // `insere-local.fab` carries a module-level `const string Sum = comptime
    // { return embed "nuntius.txt" }`. The authored body survives folding in
    // `HirStatic::authored` and holds HirIds (the `embed` site) that the loader
    // must keep resolvable; this pins the dangling `HirId` case.
    use crate::codegen::Target;
    use crate::driver::{Config, Session, analyze_source};
    use crate::hir::serialize::from_analyzed;

    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/reference/operator-group/insere/insere-local.fab");
    let name = path.display().to_string();
    let source = std::fs::read_to_string(&path).expect("insere-local fixture reads");
    let session = Session::new(
        Config::default()
            .with_latin_locale()
            .with_dev_locale_root()
            .with_target(Target::HirRust),
    );
    let original =
        analyze_source(&session, &name, &source, AnalyzeRequest::default()).expect("insere-local fixture analyzes");
    let artifact = from_analyzed(&original, &name, &name);
    let bytes = radix_hir_fhir::encode_sexp(&artifact).expect("serialize insere-local artifact");
    load_package_unit_sexp(&bytes).expect("insere-local artifact must load");
}

#[test]
fn finite_nan_scalar_round_trips() {
    // `scalar/finite-nan.fab` declares discard locals whose initializers are
    // `↦` / `∷` chains (`x ↦ b32 ↦ u32`, `bits ⇒ 23 ∧ 255 ∷ u32`). Lowering
    // records an `AscriptionTarget` owner for each `∷` ascription; every
    // authored type site and typed trivia owner must still name a node present
    // in the finalized HIR before the artifact round-trips, otherwise the
    // loader fails with a dangling HirId.
    use crate::codegen::Target;
    use crate::driver::{Config, Session, analyze_source};
    use crate::hir::serialize::from_analyzed;
    use radix_hir::{HirExpression, HirOwnerRef, HirStatement};
    use std::collections::HashSet;

    let path =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/reference/conversio/finite/finite-nan.fab");
    let name = path.display().to_string();
    let source = std::fs::read_to_string(&path).expect("finite-nan fixture reads");
    let session = Session::new(
        Config::default()
            .with_latin_locale()
            .with_dev_locale_root()
            .with_target(Target::HirRust),
    );
    let original =
        analyze_source(&session, &name, &source, AnalyzeRequest::default()).expect("finite-nan fixture analyzes");

    struct HirIds(HashSet<radix_hir::HirId>);
    impl radix_hir::visit::HirVisitor for HirIds {
        fn visit_item(&mut self, item: &radix_hir::HirItem) {
            self.0.insert(item.id);
            radix_hir::visit::walk_item(self, item);
        }

        fn visit_stmt(&mut self, stmt: &HirStatement) {
            self.0.insert(stmt.id);
            radix_hir::visit::walk_stmt(self, stmt);
        }

        fn visit_expr(&mut self, expr: &HirExpression) {
            self.0.insert(expr.id);
            radix_hir::visit::walk_expr(self, expr);
        }
    }
    let mut ids = HirIds(HashSet::new());
    radix_hir::visit::walk_program(&mut ids, &original.hir);

    for (index, authored) in original.presentation.authored_types.iter().enumerate() {
        if let HirOwnerRef::Hir(id) = authored.site.owner {
            assert!(
                ids.0.contains(&id),
                "authored_types[{index}] site owner HirId({}) ({:?}) is not in the finalized HIR",
                id.0,
                authored.site.slot
            );
        }
    }
    for (index, owner) in original.presentation.trivia.owners.iter().enumerate() {
        if let Some(HirOwnerRef::Hir(id)) = owner.semantic {
            assert!(
                ids.0.contains(&id),
                "owners[{index}] semantic HirId({}) ({:?}) is not in the finalized HIR",
                id.0,
                owner.kind
            );
        }
    }

    let artifact = from_analyzed(&original, &name, &name);
    let bytes = radix_hir_fhir::encode_sexp(&artifact).expect("serialize finite-nan artifact");
    load_package_unit_sexp(&bytes).expect("finite-nan artifact must load");
}

#[test]
fn serve_typed_round_trips() {
    // `ad/serve-typed.fab` authors `channel<O, R>` (`sermo<O, R>`) bindings.
    // The conversation type is a builtin named constructor whose finalized
    // witness is the bare carrier, so both authored heads and witnesses must
    // survive the artifact round trip.
    use crate::codegen::Target;
    use crate::driver::{Config, Session, analyze_source};
    use crate::hir::serialize::from_analyzed;

    let path =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/reference/annotation/ad/serve-typed.fab");
    let name = path.display().to_string();
    let source = std::fs::read_to_string(&path).expect("serve-typed fixture reads");
    let session = Session::new(
        Config::default()
            .with_latin_locale()
            .with_dev_locale_root()
            .with_target(Target::HirRust),
    );
    let original =
        analyze_source(&session, &name, &source, AnalyzeRequest::default()).expect("serve-typed fixture analyzes");
    let artifact = from_analyzed(&original, &name, &name);
    // The conversation constructor is compiler-owned, and the artifact records
    // it explicitly so the validator can pair the authored `sermo<O, R>`
    // children with the bare carrier witness analysis finalizes them to.
    let conversation = original.resolver.builtin_sermo_def_id();
    assert!(conversation.is_some(), "serve-typed registers the conversation builtin");
    assert_eq!(artifact.conversation_constructor, conversation);
    let bytes = radix_hir_fhir::encode_sexp(&artifact).expect("serialize serve-typed artifact");
    let decoded = radix_hir_fhir::decode_sexp(&bytes).expect("serve-typed artifact must load");
    assert_eq!(
        decoded.conversation_constructor, conversation,
        "the recorded conversation constructor must survive the wire"
    );
    load_package_unit_sexp(&bytes).expect("serve-typed artifact must load");
}

#[test]
fn bytes_zero_argument_type_form_survives_the_fhir_round_trip() {
    // `lista<b8>` is authored as a list type form, but its
    // finalized semantic witness is the byte-list array type. The FHIR
    // validator must accept the authored/semantic pairing.
    use crate::codegen::Target;
    use crate::driver::{Config, Session, analyze_source};
    use crate::hir::serialize::from_analyzed;

    let source = "fixum lista<b8> b = |de ad|\n\nincipit {\n    nota b\n}\n";
    let session = Session::new(
        Config::default()
            .with_latin_locale()
            .with_dev_locale_root()
            .with_target(Target::HirRust),
    );
    let original =
        analyze_source(&session, "octeti.fab", source, AnalyzeRequest::default()).expect("octeti fixture analyzes");
    let artifact = from_analyzed(&original, "octeti", "octeti.fab");
    let bytes = radix_hir_fhir::encode_sexp(&artifact).expect("serialize octeti artifact");
    load_package_unit_sexp(&bytes).expect("octeti artifact must load");
}

#[test]
fn tensor_shape_witness_normalization_round_trips_record_alias() {
    use crate::codegen::Target;
    use crate::driver::{Config, Session, analyze_source};
    use crate::hir::serialize::from_analyzed;

    let source = concat!(
        "type Weights = record<w: tensor<f32, [4, 2]>>\n",
        "type Model = record<encoder: Weights, head: record<w: tensor<f64, [2, 4]>>>\n",
    );
    let session = Session::new(
        Config::default()
            .with_dev_locale_root()
            .with_target(Target::HirRust),
    );
    let original = analyze_source(&session, "tensor-alias.fab", source, AnalyzeRequest::default())
        .expect("tensor record alias analyzes");
    let artifact = from_analyzed(&original, "tensor-alias", "tensor-alias.fab");
    let bytes = radix_hir_fhir::encode_sexp(&artifact).expect("serialize tensor alias artifact");
    load_package_unit_sexp(&bytes).expect("normalized tensor alias artifact must load");
}

#[path = "presentation_callback_test.rs"]
mod presentation_callback_test;

#[test]
fn closure_parameter_hole_survives_the_fhir_round_trip() {
    // `_ m` is a closure parameter whose type the compiler infers from the
    // call; the authored hole is recorded at a `ClosureParameter` site with
    // the inferred witness. That is a legal hole slot, not an information-free
    // hole the artifact must drop.
    use crate::codegen::Target;
    use crate::driver::{Config, Session, analyze_source};
    use crate::hir::serialize::from_analyzed;

    let source = concat!(
        "+++\nlocale = \"en\"\n+++\n\n",
        "main {\n",
        "    let regex word \u{2190} \"[a-z]+\" \u{21a6} regex\n",
        "    print word.replace(\"ab cd e\", _ m \u{2234} m.text())\n",
        "}\n",
    );
    let session = Session::new(
        Config::default()
            .with_latin_locale()
            .with_dev_locale_root()
            .with_target(Target::HirRust),
    );
    let original = analyze_source(&session, "replace-closure.fab", source, AnalyzeRequest::default())
        .expect("replace-closure fixture analyzes");
    let artifact = from_analyzed(&original, "replace-closure", "replace-closure.fab");
    let bytes = radix_hir_fhir::encode_sexp(&artifact).expect("serialize replace-closure artifact");
    load_package_unit_sexp(&bytes).expect("replace-closure artifact must load");
}

#[test]
fn transparent_alias_annotation_survives_the_fhir_round_trip() {
    // A transparent type alias used as an annotation (`type Signum = int`)
    // lowers to its resolved body at the HIR site while the authored form
    // keeps the alias's Named head. The artifact boundary must pair that
    // authored head with a witness the validator accepts.
    use crate::codegen::Target;
    use crate::driver::{Config, Session, analyze_source};
    use crate::hir::serialize::from_analyzed;

    let source = concat!(
        "+++\nlocale = \"en\"\n+++\n\n",
        "type Signum = int\n",
        "type Cognomen = string\n",
        "type Viget = bool\n",
        "type Nomina = list<string>\n",
        "type Puncta = list<signed>\n",
        "type Index = map<string, int>\n",
        "type NomenOptivum = string \u{222a} none\n\n",
        "main {\n",
        "    let Signum signum \u{2190} 42\n",
        "    let Cognomen cognomen \u{2190} \"Marcus\"\n",
        "    let Viget viget \u{2190} true\n",
        "    let Nomina sodales \u{2190} [\"Gaius\", \"Lucius\", \"Titus\"]\n",
        "    let Puncta puncta \u{2190} [100, 95, 87]\n",
        "    let Index index \u{2190} { \"a\": 1 }\n",
        "    let NomenOptivum nomen \u{2190} null\n",
        "    print signum\n",
        "    print cognomen\n",
        "    print viget\n",
        "    print sodales\n",
        "    print puncta\n",
        "    print index\n",
        "    print nomen\n",
        "}\n",
    );
    let session = Session::new(
        Config::default()
            .with_latin_locale()
            .with_dev_locale_root()
            .with_target(Target::HirRust),
    );
    let original = analyze_source(&session, "transparent-alias.fab", source, AnalyzeRequest::default())
        .expect("transparent alias fixture analyzes");
    let artifact = from_analyzed(&original, "transparent-alias", "transparent-alias.fab");
    let bytes = radix_hir_fhir::encode_sexp(&artifact).expect("serialize transparent alias artifact");
    load_package_unit_sexp(&bytes).expect("transparent alias artifact must load");
}

#[test]
fn union_alias_annotation_survives_the_fhir_round_trip() {
    // `type Valor = int ∪ string` is a transparent alias whose annotation
    // finalizes to a union body at the HIR site. The authored `Named` head
    // must still load once the alias-to-body fact is the witness.
    use crate::codegen::Target;
    use crate::driver::{Config, Session, analyze_source};
    use crate::hir::serialize::from_analyzed;

    let source = include_str!("../../../../corpus/reference/operator-group/cup/unio.fab");
    let session = Session::new(
        Config::default()
            .with_latin_locale()
            .with_dev_locale_root()
            .with_target(Target::HirRust),
    );
    let original = analyze_source(&session, "union-alias.fab", source, AnalyzeRequest::default())
        .expect("union alias fixture analyzes");
    let artifact = from_analyzed(&original, "union-alias", "union-alias.fab");
    let bytes = radix_hir_fhir::encode_sexp(&artifact).expect("serialize union alias artifact");
    load_package_unit_sexp(&bytes).expect("union alias artifact must load");
}

#[test]
fn transparent_generic_alias_annotation_survives_the_fhir_round_trip() {
    // `type Pairs<T> = list<T>` applied as `Pairs<int>` is a transparent
    // generic alias. The authored `Named` head keeps its type arguments while
    // the alias-to-body fact is the witness, so the artifact must load.
    use crate::codegen::Target;
    use crate::driver::{Config, Session, analyze_source};
    use crate::hir::serialize::from_analyzed;

    let source = include_str!("../../../../corpus/reference/keyword/typus/generic-alias.fab");
    let session = Session::new(
        Config::default()
            .with_latin_locale()
            .with_dev_locale_root()
            .with_target(Target::HirRust),
    );
    let original = analyze_source(&session, "generic-alias.fab", source, AnalyzeRequest::default())
        .expect("generic alias fixture analyzes");
    let artifact = from_analyzed(&original, "generic-alias", "generic-alias.fab");
    let bytes = radix_hir_fhir::encode_sexp(&artifact).expect("serialize generic alias artifact");
    load_package_unit_sexp(&bytes).expect("generic alias artifact must load");
}

#[test]
fn alias_chain_round_trips() {
    // `type A = int`, `type B = A`, `type C = list<B>` and `type F = (int) →
    // int` form a chain of transparent aliases. A recorded child witness can be
    // the other member of the same alias pair (the alias versus its body), so
    // the boundary pairs the child with the named witness instead of wrapping
    // it in a `Semantic` head the validator rejects as a named constructor.
    use crate::codegen::Target;
    use crate::driver::{Config, Session, analyze_source};
    use crate::hir::serialize::from_analyzed;

    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/reference/keyword/typus/alias-chain.fab");
    let name = path.display().to_string();
    let source = std::fs::read_to_string(&path).expect("alias-chain fixture reads");
    let session = Session::new(
        Config::default()
            .with_latin_locale()
            .with_dev_locale_root()
            .with_target(Target::HirRust),
    );
    let original =
        analyze_source(&session, &name, &source, AnalyzeRequest::default()).expect("alias-chain fixture analyzes");
    let artifact = from_analyzed(&original, &name, &name);
    let bytes = radix_hir_fhir::encode_sexp(&artifact).expect("serialize alias-chain artifact");
    load_package_unit_sexp(&bytes).expect("alias-chain artifact must load");
}

#[test]
fn optional_function_alias_round_trips() {
    // The optional-call exemplar spells callable aliases beneath an optional
    // union (`Op ∪ none`). Finalized HIR canonicalizes the callable signature,
    // so the FHIR presentation must preserve and validate the alias witness
    // rather than wrapping it in a synthetic semantic function form.
    use crate::codegen::Target;
    use crate::driver::{Config, Session, analyze_source};
    use crate::hir::serialize::from_analyzed;

    let source = include_str!("../../../../corpus/reference/operator-group/question-paren/optional-call-flatten.fab");
    let session = Session::new(
        Config::default()
            .with_latin_locale()
            .with_dev_locale_root()
            .with_target(Target::HirRust),
    );
    let original = analyze_source(&session, "optional-call-flatten.fab", source, AnalyzeRequest::default())
        .expect("optional function alias fixture analyzes");
    let artifact = from_analyzed(&original, "optional-call-flatten", "optional-call-flatten.fab");
    let bytes = serialize_text(&artifact);
    load_text(&bytes).expect("optional function alias artifact must load");
}

#[test]
fn class_union_alias_survives_the_fhir_round_trip() {
    // `type Figura = Circulus ∪ Quadratum` is a transparent alias whose
    // annotation finalizes to a union of genus types at the HIR site. The
    // authored `Named` head must load with the recorded alias-to-body fact.
    use crate::codegen::Target;
    use crate::driver::{Config, Session, analyze_source};
    use crate::hir::serialize::from_analyzed;

    let source = include_str!("../../../../corpus/reference/operator-group/cup/overlap.fab");
    let session = Session::new(
        Config::default()
            .with_latin_locale()
            .with_dev_locale_root()
            .with_target(Target::HirRust),
    );
    let original =
        analyze_source(&session, "overlap.fab", source, AnalyzeRequest::default()).expect("overlap fixture analyzes");
    let artifact = from_analyzed(&original, "overlap", "overlap.fab");
    let bytes = radix_hir_fhir::encode_sexp(&artifact).expect("serialize overlap artifact");
    load_package_unit_sexp(&bytes).expect("overlap artifact must load");
}

#[test]
fn inferred_constructor_map_survives_the_fhir_round_trip() {
    // `_ { … }` is an inferred constructor: the authored hole is resolved to
    // the site's expected type, and HIR materializes no node for the hole
    // itself. The artifact boundary must drop the information-free hole
    // record rather than fail the validator with `unknown_type_slot`.
    use crate::codegen::Target;
    use crate::driver::{Config, Session, analyze_source};
    use crate::hir::serialize::from_analyzed;

    let source = "+++\nlocale = \"en\"\n+++\n\nfn pondus() \u{2192} map<string, int> {\n    return _ { \"x\": 7, \"y\": 9 }\n}\n";
    let session = Session::new(
        Config::default()
            .with_latin_locale()
            .with_dev_locale_root()
            .with_target(Target::HirRust),
    );
    let original = analyze_source(&session, "inferred-constructor-map.fab", source, AnalyzeRequest::default())
        .expect("inferred constructor map fixture analyzes");
    let artifact = from_analyzed(&original, "inferred-constructor-map", "inferred-constructor-map.fab");
    let bytes = radix_hir_fhir::encode_sexp(&artifact).expect("serialize inferred constructor artifact");
    load_package_unit_sexp(&bytes).expect("inferred constructor artifact must load");
}

#[test]
fn class_ascribed_literal_survives_the_fhir_round_trip() {
    // `{ flag = true } ∷ Calc` is a typed constructor whose `∷` ascription
    // target is recorded at an expression slot, not a binding slot. The
    // authored hole and the resolved witness must load.
    use crate::codegen::Target;
    use crate::driver::{Config, Session, analyze_source};
    use crate::hir::serialize::from_analyzed;

    let source = include_str!("../../../../corpus/reference/keyword/genus/ascribed-literal.fab");
    let session = Session::new(
        Config::default()
            .with_latin_locale()
            .with_dev_locale_root()
            .with_target(Target::HirRust),
    );
    let original = analyze_source(&session, "ascribed-literal.fab", source, AnalyzeRequest::default())
        .expect("genus ascribed-literal fixture analyzes");
    let artifact = from_analyzed(&original, "ascribed-literal", "ascribed-literal.fab");
    let bytes = radix_hir_fhir::encode_sexp(&artifact).expect("serialize ascribed-literal artifact");
    load_package_unit_sexp(&bytes).expect("ascribed-literal artifact must load");
}

#[test]
fn class_inferred_constructor_survives_the_fhir_round_trip() {
    // `_ { x = 7, y = 9 }` is an inferred constructor whose authored `_` hole
    // is recorded at the site of the constructor expression, not a binding
    // slot. The artifact boundary must carry the resolved witness and load.
    use crate::codegen::Target;
    use crate::driver::{Config, Session, analyze_source};
    use crate::hir::serialize::from_analyzed;

    let source = include_str!("../../../../corpus/reference/keyword/genus/inferred-constructor.fab");
    let session = Session::new(
        Config::default()
            .with_latin_locale()
            .with_dev_locale_root()
            .with_target(Target::HirRust),
    );
    let original = analyze_source(&session, "inferred-constructor.fab", source, AnalyzeRequest::default())
        .expect("genus inferred-constructor fixture analyzes");
    let artifact = from_analyzed(&original, "inferred-constructor", "inferred-constructor.fab");
    let bytes = radix_hir_fhir::encode_sexp(&artifact).expect("serialize inferred-constructor artifact");
    load_package_unit_sexp(&bytes).expect("inferred-constructor artifact must load");
}

#[test]
fn class_inferred_constructor_optional_survives_the_fhir_round_trip() {
    // Against an optional cell, `_ { … }` builds the non-optional format and
    // is legal in binding, argument and return positions.
    use crate::codegen::Target;
    use crate::driver::{Config, Session, analyze_source};
    use crate::hir::serialize::from_analyzed;

    let source = include_str!("../../../../corpus/reference/keyword/genus/inferred-constructor-optional.fab");
    let session = Session::new(
        Config::default()
            .with_latin_locale()
            .with_dev_locale_root()
            .with_target(Target::HirRust),
    );
    let original = analyze_source(&session, "inferred-constructor-optional.fab", source, AnalyzeRequest::default())
        .expect("genus inferred-constructor-optional fixture analyzes");
    let artifact = from_analyzed(&original, "inferred-constructor-optional", "inferred-constructor-optional.fab");
    let bytes = radix_hir_fhir::encode_sexp(&artifact).expect("serialize inferred-constructor-optional artifact");
    load_package_unit_sexp(&bytes).expect("inferred-constructor-optional artifact must load");
}

#[test]
fn fhir_artifact_keeps_inferred_set_literal_hole() {
    // `_ [1, 2]` at a set cell is an inferred constructor: typecheck rewrites
    // it to the `array ↦ set` conversion while keeping the literal's node id,
    // and lowering's authored `_` record stays at that node's
    // `AscriptionTarget` slot. The artifact boundary must keep the hole record
    // rather than fail the validator with `unknown_type_slot` or drop it.
    use crate::codegen::Target;
    use crate::driver::{Config, Session, analyze_source};
    use crate::hir::serialize::from_analyzed;
    use radix_hir::{HirOwnerRef, HirTypeFormHead, HirTypeSlot};

    let source = "+++\nlocale = \"en\"\n+++\n\nmain {\n    let set<signed> s ← _ [1, 2]\n    print s.length()\n}\n";
    let session = Session::new(
        Config::default()
            .with_latin_locale()
            .with_dev_locale_root()
            .with_target(Target::HirRust),
    );
    let original = analyze_source(&session, "inferred-set-literal.fab", source, AnalyzeRequest::default())
        .expect("inferred set-literal fixture analyzes");
    let artifact = from_analyzed(&original, "inferred-set-literal", "inferred-set-literal.fab");
    let bytes = radix_hir_fhir::encode_sexp(&artifact).expect("serialize inferred set-literal artifact");
    // The validator must recognize the inferred-constructor ascription site.
    // The separate hole-slot legality check may still reject an `_` record at
    // a non-`Declared` slot (tracked separately), but the failure must never
    // be an unknown type slot.
    match load_package_unit_sexp(&bytes) {
        Ok(_) => {}
        Err(HirArtifactError::InvalidPresentation { issue, .. }) => {
            assert_ne!(
                issue, "unknown_type_slot",
                "an inferred set-literal AscriptionTarget site must be registered"
            );
        }
        Err(error) => panic!("inferred set-literal artifact must not fail structurally, got {error:?}"),
    }

    // Read the wire form back to pin that the authored hole record itself is
    // serialized, not dropped: the loader's decode already proved the wire is
    // structurally sound above.
    let wire: HirArtifact =
        radix_hir_fhir::decode_sexp(&bytes).expect("serialized inferred set-literal artifact must round-trip");
    let presentation = &wire.presentation;
    let holes: Vec<_> = presentation
        .authored_types
        .iter()
        .filter(|authored| {
            matches!(authored.form.head, HirTypeFormHead::Infer)
                && matches!(authored.site.slot, HirTypeSlot::AscriptionTarget)
                && matches!(
                    authored.site.owner,
                    HirOwnerRef::Hir(id)
                        if presentation
                            .exprs
                            .has_mark(id, radix_hir::HirExprMarkKind::InferredConstructor)
                )
        })
        .collect();
    assert_eq!(
        holes.len(),
        1,
        "round-tripped presentation must keep the inferred set-literal hole at its AscriptionTarget site"
    );
}

// ── U2.3: fail-closed error path tests ────────────────────────────────

#[test]
fn loader_fail_closed() {
    for text in ["(invalid", "", "(artifact (header"] {
        assert!(
            matches!(load_text(text), Err(HirArtifactError::MalformedSnapshot { kind: "sexp", .. })),
            "invalid text must be rejected"
        );
    }

    // Version mismatch: same artifact but with future schema version.
    let future_version = radix_hir_fhir::SCHEMA_VERSION + 1;
    let mut version_mismatch = text_minimal_test_artifact();
    version_mismatch.schema_version = future_version;
    let bytes = serialize_text(&version_mismatch);
    let result = load_text(&bytes);
    match result {
        Err(HirArtifactError::UnsupportedSchemaVersion { found, .. }) => {
            assert_eq!(found, future_version);
        }
        Err(other) => {
            panic!("expected UnsupportedSchemaVersion(found={future_version}), got {other:?}")
        }
        Ok(_) => panic!("expected UnsupportedSchemaVersion(found={future_version}), got Ok"),
    }
}

#[test]
fn loader_referential_integrity() {
    // ── Dangling DefId (non-builtin, not in registry) ──
    let mut artifact = text_minimal_test_artifact();
    let bad_def_id = radix_types::DefId(50000);
    artifact.gpu_builtins = vec![(bad_def_id, radix_hir_fhir::GpuBuiltinWire::GlobalInvocationX)];
    let bytes = serialize_artifact(&artifact);
    let result = load_text(&bytes);
    match result {
        Err(HirArtifactError::DanglingIndex { kind, index, .. }) => {
            assert_eq!(kind, "DefId");
            assert_eq!(index, 50000);
        }
        Err(other) => panic!("expected DanglingIndex(DefId, 50000), got {other:?}"),
        Ok(_) => panic!("expected DanglingIndex(DefId, 50000), got Ok"),
    }

    // ── Dangling HirId ──
    // HirId validation is membership-based: an in-tree node's own id is by
    // definition registered, so mutating item.id cannot dangle. A genuinely
    // dangling HirId arises only from a cross-reference — here the
    // presentation owner's semantic back-ref naming an id outside the tree.
    let mut artifact = text_minimal_test_artifact();
    artifact
        .presentation
        .trivia
        .owners
        .push(radix_hir::HirTriviaOwner {
            id: radix_hir::HirSourceAnchorId(1),
            kind: radix_hir::HirTriviaOwnerKind::Item,
            semantic: Some(radix_hir::HirOwnerRef::Hir(radix_hir::HirId(99))),
        });
    let bytes = serialize_text(&artifact);
    let result = load_text(&bytes);
    match result {
        Err(HirArtifactError::DanglingIndex { kind, index, .. }) => {
            assert_eq!(kind, "HirId");
            assert_eq!(index, 99);
        }
        Err(other) => panic!("expected DanglingIndex(HirId, 99), got {other:?}"),
        Ok(_) => panic!("expected DanglingIndex(HirId, 99), got Ok"),
    }

    // ── Dangling TypeId ──
    use radix_hir::{HirFunction, HirItemKind};
    let mut artifact = text_minimal_test_artifact();
    // Add a function with an out-of-bounds TypeId in a parameter.
    let bad_func = HirFunction {
        name: radix_lexer::Symbol(0),
        type_params: Vec::new(),
        params: vec![radix_hir::HirParam {
            def_id: radix_types::DefId(radix_types::USER_DEF_ID_BASE + 2),
            name: radix_lexer::Symbol(0),
            ty: radix_types::TypeId(9999),
            mode: radix_hir::HirParamMode::Owned,
            optional: false,
            sponte: false,
            default: None,
            span: radix_lexer::Span::default(),
        }],
        cli_args: None,
        ret_ty: None,
        err_ty: None,
        body: None,
        posture: radix_syntax::CallablePosture::SyncFinite,
        is_async: false,
        is_generator: false,
        is_kernel: false,
        test: None,
        field_walk_template: false,
        field_walk_instance: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
        is_arena: false,
    };
    // Replace the existing item with the corrupt function.
    artifact.hir.items[0].kind = HirItemKind::Function(Box::new(bad_func));
    let bytes = serialize_artifact(&artifact);
    let result = load_text(&bytes);
    match result {
        Err(HirArtifactError::MalformedSnapshot { kind: "sexp", detail }) => {
            assert_eq!(detail, "parameter type outside table");
        }
        Err(other) => panic!("expected out-of-table parameter type, got {other:?}"),
        Ok(_) => panic!("expected out-of-table parameter type, got Ok"),
    }

    // ── Dangling Symbol ──
    let mut artifact = text_minimal_test_artifact();
    // The serialized interner has two entries; the missing name becomes index 2.
    artifact.interner.push("__missing_function_symbol__".into());
    if let HirItemKind::Function(ref mut f) = artifact.hir.items[0].kind {
        f.name = radix_lexer::Symbol(2);
    }
    let result = load_with_missing_symbol(&artifact, "__missing_function_symbol__");
    match result {
        Err(HirArtifactError::DanglingIndex { kind, index, .. }) => {
            assert_eq!(kind, "Symbol");
            assert_eq!(index, 2);
        }
        Err(other) => panic!("expected DanglingIndex(Symbol, 2), got {other:?}"),
        Ok(_) => panic!("expected DanglingIndex(Symbol, 2), got Ok"),
    }
}

#[test]
fn user_range_def_id_loads_ok() {
    // DefId is opaque; user definitions start at USER_DEF_ID_BASE.
    // This test proves the registry-based DefId check allows valid
    // user-range DefIds through (regression for audit §4.1 blocker).
    let mut artifact = text_minimal_test_artifact();

    // Two items with user-range DefIds.
    let item0 = radix_hir::HirItem {
        annotations: Vec::new(),
        id: radix_hir::HirId(0),
        def_id: radix_types::DefId(radix_types::USER_DEF_ID_BASE),
        kind: radix_hir::HirItemKind::Function(Box::new(radix_hir::HirFunction {
            name: radix_lexer::Symbol(0),
            type_params: Vec::new(),
            params: vec![radix_hir::HirParam {
                def_id: radix_types::DefId(radix_types::USER_DEF_ID_BASE + 10),
                name: radix_lexer::Symbol(1),
                ty: radix_types::TypeId(0), // Nihil (valid primitive)
                mode: radix_hir::HirParamMode::Owned,
                optional: false,
                sponte: false,
                default: None,
                span: radix_lexer::Span::default(),
            }],
            cli_args: None,
            ret_ty: None,
            err_ty: None,
            body: Some(radix_hir::HirBlock {
                discipline: Default::default(),
                span: radix_lexer::Span::default(),
                breakable: None,
                end: None,
                statements: vec![radix_hir::HirStatement {
                    id: radix_hir::HirId(0),
                    span: radix_lexer::Span::default(),
                    // Local with its own DefId.
                    kind: radix_hir::HirStatementKind::Local(radix_hir::HirLocal {
                        def_id: radix_types::DefId(radix_types::USER_DEF_ID_BASE + 11),
                        name: radix_lexer::Symbol(1),
                        ty: None,
                        mutable: false,
                        is_await: false,
                        runtime_provided: false,
                        await_store: None,
                        size: radix_hir::HirLocalSize::None,
                        init: Some(radix_hir::HirExpression {
                            id: radix_hir::HirId(1),
                            kind: radix_hir::HirExpressionKind::Path(radix_types::DefId(
                                radix_types::USER_DEF_ID_BASE + 10,
                            )),
                            ty: None,
                            span: radix_lexer::Span::default(),
                        }),
                    }),
                }],
                expr: None,
            }),
            posture: radix_syntax::CallablePosture::SyncFinite,
            is_async: false,
            is_generator: false,
            is_kernel: false,
            test: None,
            field_walk_template: false,
            field_walk_instance: false,
            is_capturing: false,
            is_pure: false,
            is_readonly: false,
            is_static: false,
            is_arena: false,
        })),
        span: radix_lexer::Span::default(),
    };
    let item1 = radix_hir::HirItem {
        annotations: Vec::new(),
        id: radix_hir::HirId(1),
        def_id: radix_types::DefId(radix_types::USER_DEF_ID_BASE + 1),
        kind: radix_hir::HirItemKind::Function(Box::new(radix_hir::HirFunction {
            name: radix_lexer::Symbol(2),
            type_params: Vec::new(),
            params: Vec::new(),
            cli_args: None,
            ret_ty: None,
            err_ty: None,
            body: None,
            posture: radix_syntax::CallablePosture::SyncFinite,
            is_async: false,
            is_generator: false,
            is_kernel: false,
            test: None,
            field_walk_template: false,
            field_walk_instance: false,
            is_capturing: false,
            is_pure: false,
            is_readonly: false,
            is_static: false,
            is_arena: false,
        })),
        span: radix_lexer::Span::default(),
    };

    artifact.hir.items = vec![item0, item1];
    artifact.kernel_eligibility.functions = artifact
        .hir
        .items
        .iter()
        .map(|item| {
            (
                item.def_id,
                radix_hir_fhir::FunctionEligibilityWire {
                    status: radix_hir_fhir::EligibilityStatusWire::Unproven,
                    reasons: vec![radix_hir_fhir::EligibilityReasonWire::MissingAnalysis],
                    dependencies: Vec::new(),
                },
            )
        })
        .collect();
    // Ensure interner has enough entries for all symbols used.
    artifact.interner = vec!["func0".to_string(), "x".to_string(), "func1".to_string()];

    let bytes = serialize_text(&artifact);
    let result = load_text(&bytes);
    assert!(result.is_ok(), "user-range DefIds must load Ok");
}

#[test]
fn corrupt_type_arena_rejected() {
    // A type in the type table references a DefId that is not a
    // definition site → DanglingIndex (gap 4.2).
    let mut artifact = text_minimal_test_artifact();

    // Build a type table containing a corrupt Type::Struct(DefId(9999)).
    let mut types = radix_types::TypeTable::new();
    let _bad_type_id = types.intern(radix_types::Type::Struct(radix_types::DefId(9999)));
    artifact.types = types.snapshot();

    let bytes = serialize_text(&artifact);
    let result = load_text(&bytes);
    match result {
        Err(HirArtifactError::DanglingIndex { kind, index, .. }) => {
            assert_eq!(kind, "DefId");
            assert_eq!(index, 9999);
        }
        Err(other) => panic!("expected DanglingIndex(DefId, 9999) from corrupt type arena, got {other:?}"),
        Ok(_) => panic!("expected DanglingIndex(DefId, 9999) from corrupt type arena, got Ok"),
    }
}

#[test]
fn serialize_load_roundtrip_ok() {
    // Non-trivial artifact with a function that has params and locals.
    // This would have caught the DefId bound defect in audit §4.1.
    let mut artifact = text_minimal_test_artifact();

    let func_item = radix_hir::HirItem {
        annotations: Vec::new(),
        id: radix_hir::HirId(0),
        def_id: radix_types::DefId(radix_types::USER_DEF_ID_BASE),
        kind: radix_hir::HirItemKind::Function(Box::new(radix_hir::HirFunction {
            name: radix_lexer::Symbol(0),
            type_params: vec![radix_hir::HirTypeParam {
                domain: None,
                def_id: radix_types::DefId(radix_types::USER_DEF_ID_BASE + 1),
                name: radix_lexer::Symbol(1),
                kind: radix_syntax::GenericParamKind::Type,
                constraint: radix_hir::HirTypeParamConstraint::Any,
                span: radix_lexer::Span::default(),
                default: None,
            }],
            params: vec![radix_hir::HirParam {
                def_id: radix_types::DefId(radix_types::USER_DEF_ID_BASE + 2),
                name: radix_lexer::Symbol(2),
                ty: radix_types::TypeId(0), // Nihil
                mode: radix_hir::HirParamMode::Owned,
                optional: false,
                sponte: false,
                default: None,
                span: radix_lexer::Span::default(),
            }],
            cli_args: None,
            ret_ty: None,
            err_ty: None,
            body: Some(radix_hir::HirBlock {
                discipline: Default::default(),
                span: radix_lexer::Span::default(),
                breakable: None,
                end: None,
                statements: vec![radix_hir::HirStatement {
                    id: radix_hir::HirId(1),
                    span: radix_lexer::Span::default(),
                    kind: radix_hir::HirStatementKind::Local(radix_hir::HirLocal {
                        def_id: radix_types::DefId(radix_types::USER_DEF_ID_BASE + 3),
                        name: radix_lexer::Symbol(3),
                        ty: None,
                        mutable: false,
                        is_await: false,
                        runtime_provided: false,
                        await_store: None,
                        size: radix_hir::HirLocalSize::None,
                        init: None,
                    }),
                }],
                expr: None,
            }),
            posture: radix_syntax::CallablePosture::SyncFinite,
            is_async: false,
            is_generator: false,
            is_kernel: false,
            test: None,
            field_walk_template: false,
            field_walk_instance: false,
            is_capturing: false,
            is_pure: false,
            is_readonly: false,
            is_static: false,
            is_arena: false,
        })),
        span: radix_lexer::Span::default(),
    };

    artifact.hir.items = vec![func_item];
    artifact.interner = vec![
        "my_func".to_string(),
        "T".to_string(),
        "x".to_string(),
        "local".to_string(),
    ];

    artifact.kernel_eligibility.functions[0].0 = artifact.hir.items[0].def_id;
    let bytes = serialize_text(&artifact);
    let result = load_text(&bytes);
    match result {
        Ok(unit) => {
            assert_eq!(unit.hir.items.len(), 1);
            assert_eq!(unit.hir.items[0].def_id, radix_types::DefId(radix_types::USER_DEF_ID_BASE));
        }
        Err(e) => panic!("serialize→load roundtrip must succeed, got {e}"),
    }
}

// ── U2.4: Adversarial fixture tests ─────────────────────────────────

/// Truncated text must be rejected before reconstruction.
#[test]
fn adversarial_truncated_text() {
    let artifact = text_minimal_test_artifact();
    let text = serialize_text(&artifact);
    let truncated = &text[..text.len() - 1];
    assert!(matches!(
        load_text(truncated),
        Err(HirArtifactError::MalformedSnapshot { kind: "sexp", .. })
    ));
}

/// Valid artifact with a future schema_version → UnsupportedSchemaVersion.
#[test]
fn adversarial_version_mismatch() {
    let future_version = radix_hir_fhir::SCHEMA_VERSION + 1;
    let mut artifact = text_minimal_test_artifact();
    artifact.schema_version = future_version;
    let bytes = serialize_text(&artifact);
    let result = load_text(&bytes);
    match result {
        Err(HirArtifactError::UnsupportedSchemaVersion { found, expected }) => {
            assert_eq!(found, future_version);
            assert_eq!(expected, radix_hir_fhir::SCHEMA_VERSION);
        }
        Err(other) => panic!("expected UnsupportedSchemaVersion, got {other:?}"),
        Ok(_) => panic!("expected UnsupportedSchemaVersion, got Ok"),
    }
}

/// Unregistered DefId in a field → DanglingIndex(DefId).
#[test]
fn adversarial_dangling_def_id() {
    let mut artifact = text_minimal_test_artifact();
    artifact.gpu_builtins = vec![(radix_types::DefId(999999), radix_hir_fhir::GpuBuiltinWire::GlobalInvocationX)];
    let bytes = serialize_artifact(&artifact);
    let result = load_text(&bytes);
    match result {
        Err(HirArtifactError::DanglingIndex { kind, index, arena_size }) => {
            assert_eq!(kind, "DefId");
            assert_eq!(index, 999999);
            assert!(arena_size > 0, "def_registry should not be empty");
        }
        Err(other) => panic!("expected DanglingIndex(DefId), got {other:?}"),
        Ok(_) => panic!("expected DanglingIndex(DefId), got Ok"),
    }
}

/// HirId(u32::MAX) on an item → DanglingIndex(HirId).
/// Presentation owner back-referencing a HirId outside the tree → DanglingIndex.
///
/// HirId validation is membership-based, so only a cross-reference (the
/// sidecar's semantic back-ref) can dangle; an in-tree node's own id is
/// always registered.
#[test]
fn adversarial_dangling_hir_id() {
    let mut artifact = text_minimal_test_artifact();
    artifact
        .presentation
        .trivia
        .owners
        .push(radix_hir::HirTriviaOwner {
            id: radix_hir::HirSourceAnchorId(1),
            kind: radix_hir::HirTriviaOwnerKind::Statement,
            semantic: Some(radix_hir::HirOwnerRef::Hir(radix_hir::HirId(u32::MAX))),
        });
    let bytes = serialize_text(&artifact);
    let result = load_text(&bytes);
    match result {
        Err(HirArtifactError::DanglingIndex { kind, index, arena_size }) => {
            assert_eq!(kind, "HirId");
            assert_eq!(index, u32::MAX);
            assert!(arena_size > 0, "HirId registry should not be empty");
        }
        Err(other) => panic!("expected DanglingIndex(HirId), got {other:?}"),
        Ok(_) => panic!("expected DanglingIndex(HirId), got Ok"),
    }
}

/// FunctionFactTable entry with DefId not in HIR def registry → DanglingIndex.
#[test]
fn adversarial_cross_arena_dangle() {
    let mut artifact = text_minimal_test_artifact();
    // Add a function fact for DefId(99999) that does not exist in the HIR.
    artifact.function_facts = radix_hir_fhir::FunctionFactTableWire {
        entries: vec![(
            radix_types::DefId(99999),
            radix_hir_fhir::FunctionFactWire {
                has_direct_failure: false,
                may_fail: false,
                is_async: false,
                is_generator: false,
                requires_await: false,
                call_edges: Vec::new(),
                captures: Vec::new(),
                param_modes: Vec::new(),
                err_ty: None,
            },
        )],
        entry: None,
    };
    let bytes = serialize_text(&artifact);
    let result = load_text(&bytes);
    match result {
        Err(HirArtifactError::DanglingIndex { kind, index, arena_size }) => {
            assert_eq!(kind, "DefId");
            assert_eq!(index, 99999);
            assert!(arena_size > 0, "def_registry should not be empty");
        }
        Err(other) => panic!("expected DanglingIndex(DefId) cross-arena, got {other:?}"),
        Ok(_) => panic!("expected DanglingIndex(DefId) cross-arena, got Ok"),
    }
}

// ── Schema-v2 presentation sidecar validation (U-4) ─────────────────────
//
// The loader rejects dangling/duplicate presentation anchors, duplicate
// attachment owners, and dangling comment Symbols before reconstruction
// (CSO E8 fail-closed). Each test builds one deliberate violation.

use radix_hir::{HirOwnerRef, HirSourceAnchorId, HirTrivia, HirTriviaAttachment, HirTriviaOwner, HirTriviaOwnerKind};

/// Attachment whose anchor names no registered owner → DanglingIndex.
#[test]
fn presentation_dangling_attachment_anchor() {
    let mut artifact = text_minimal_test_artifact();
    artifact.presentation = empty_presentation();
    artifact.presentation.trivia.owners =
        vec![HirTriviaOwner { id: HirSourceAnchorId(1), kind: HirTriviaOwnerKind::Statement, semantic: None }];
    artifact.presentation.trivia.attachments = vec![HirTriviaAttachment {
        anchor: HirSourceAnchorId(9), // no owner with id 9
        leading: Vec::new(),
    }];
    let bytes = serialize_text(&artifact);
    let result = load_text(&bytes);
    match result {
        Err(HirArtifactError::DanglingIndex { kind, index, arena_size }) => {
            assert_eq!(kind, "HirSourceAnchorId");
            assert_eq!(index, 9);
            assert_eq!(arena_size, 1);
        }
        Err(other) => panic!("expected DanglingIndex(HirSourceAnchorId), got {other:?}"),
        Ok(_) => panic!("expected DanglingIndex(HirSourceAnchorId), got Ok"),
    }
}

/// Entry-start anchor naming no registered owner → DanglingIndex.
#[test]
fn presentation_dangling_entry_anchor() {
    let mut artifact = text_minimal_test_artifact();
    artifact.presentation = empty_presentation();
    artifact.presentation.trivia.entry =
        radix_hir::HirEntryPresentation::Explicit { start_anchor: Some(HirSourceAnchorId(4)) };
    let bytes = serialize_text(&artifact);
    let result = load_text(&bytes);
    match result {
        Err(HirArtifactError::DanglingIndex { kind, index, .. }) => {
            assert_eq!(kind, "HirSourceAnchorId");
            assert_eq!(index, 4);
        }
        Err(other) => panic!("expected DanglingIndex(HirSourceAnchorId), got {other:?}"),
        Ok(_) => panic!("expected DanglingIndex(HirSourceAnchorId), got Ok"),
    }
}

/// Two owners sharing one anchor id → InvalidPresentation.
#[test]
fn presentation_duplicate_owner_anchor() {
    let mut artifact = text_minimal_test_artifact();
    artifact.presentation = empty_presentation();
    artifact.presentation.trivia.owners = vec![
        HirTriviaOwner { id: HirSourceAnchorId(1), kind: HirTriviaOwnerKind::Statement, semantic: None },
        HirTriviaOwner { id: HirSourceAnchorId(1), kind: HirTriviaOwnerKind::Item, semantic: None },
    ];
    let bytes = serialize_text(&artifact);
    let result = load_text(&bytes);
    match result {
        Err(HirArtifactError::InvalidPresentation { issue, anchor }) => {
            assert_eq!(issue, "duplicate_owner_anchor");
            assert_eq!(anchor, 1);
        }
        Err(other) => panic!("expected InvalidPresentation(duplicate_owner_anchor), got {other:?}"),
        Ok(_) => panic!("expected InvalidPresentation(duplicate_owner_anchor), got Ok"),
    }
}

/// Two attachments naming the same owner → InvalidPresentation.
#[test]
fn presentation_duplicate_attachment_owner() {
    let mut artifact = text_minimal_test_artifact();
    artifact.presentation = empty_presentation();
    artifact.presentation.trivia.owners =
        vec![HirTriviaOwner { id: HirSourceAnchorId(1), kind: HirTriviaOwnerKind::Statement, semantic: None }];
    artifact.presentation.trivia.attachments = vec![
        HirTriviaAttachment { anchor: HirSourceAnchorId(1), leading: Vec::new() },
        HirTriviaAttachment { anchor: HirSourceAnchorId(1), leading: Vec::new() },
    ];
    let bytes = serialize_text(&artifact);
    let result = load_text(&bytes);
    match result {
        Err(HirArtifactError::InvalidPresentation { issue, anchor }) => {
            assert_eq!(issue, "duplicate_attachment_owner");
            assert_eq!(anchor, 1);
        }
        Err(other) => panic!("expected InvalidPresentation(duplicate_attachment_owner), got {other:?}"),
        Ok(_) => panic!("expected InvalidPresentation(duplicate_attachment_owner), got Ok"),
    }
}

/// A CommentLine whose text Symbol is not in the interner table → DanglingIndex.
#[test]
fn presentation_dangling_comment_symbol() {
    let mut artifact = text_minimal_test_artifact();
    artifact.interner.push("__missing_comment_symbol__".into());
    artifact.presentation = empty_presentation();
    artifact.presentation.trivia.owners =
        vec![HirTriviaOwner { id: HirSourceAnchorId(1), kind: HirTriviaOwnerKind::Statement, semantic: None }];
    artifact.presentation.trivia.attachments = vec![HirTriviaAttachment {
        anchor: HirSourceAnchorId(1),
        leading: vec![HirTrivia::CommentLine {
            text: radix_lexer::Symbol(2), // interner has 2 entries (0..2)
            span: radix_lexer::Span::default(),
        }],
    }];
    let result = load_with_missing_symbol(&artifact, "__missing_comment_symbol__");
    match result {
        Err(HirArtifactError::DanglingIndex { kind, index, arena_size }) => {
            assert_eq!(kind, "Symbol");
            assert_eq!(index, 2);
            assert_eq!(arena_size, 2);
        }
        Err(other) => panic!("expected DanglingIndex(Symbol), got {other:?}"),
        Ok(_) => panic!("expected DanglingIndex(Symbol), got Ok"),
    }
}

/// An owner whose `HirOwnerRef::Def` names a DefId outside the def registry
/// → DanglingIndex (the semantic back-ref is part of the sidecar contract).
#[test]
fn presentation_dangling_def_backref() {
    let mut artifact = text_minimal_test_artifact();
    artifact.presentation = empty_presentation();
    artifact.presentation.trivia.owners = vec![HirTriviaOwner {
        id: HirSourceAnchorId(1),
        kind: HirTriviaOwnerKind::Member,
        semantic: Some(HirOwnerRef::Def(radix_types::DefId(50_000))),
    }];
    let bytes = serialize_text(&artifact);
    let result = load_text(&bytes);
    match result {
        Err(HirArtifactError::DanglingIndex { kind, index, arena_size }) => {
            assert_eq!(kind, "DefId");
            assert_eq!(index, 50_000);
            assert!(arena_size > 0, "def registry should not be empty");
        }
        Err(other) => panic!("expected DanglingIndex(DefId), got {other:?}"),
        Ok(_) => panic!("expected DanglingIndex(DefId), got Ok"),
    }
}

/// A schema-v2 no-trivia artifact loads and round-trips deterministically.
#[test]
fn schema_v2_no_trivia_round_trip() {
    let artifact = text_minimal_test_artifact();
    let bytes1 = serialize_text(&artifact);
    let bytes2 = serialize_text(&artifact);
    assert_eq!(bytes1, bytes2, "no-trivia artifact serialization must be deterministic");
    let loaded = load_text(&bytes1).expect("schema-v2 no-trivia artifact must load");
    assert_eq!(loaded.presentation, artifact.presentation);
}

// ── U2.4: Wire-conversion helpers for round-trip acceptance ───────

fn capture_fact_to_wire(fact: &crate::semantic::CaptureFact) -> radix_hir_fhir::CaptureFactWire {
    radix_hir_fhir::CaptureFactWire {
        def_id: fact.def_id,
        mode: match fact.mode {
            crate::semantic::CaptureMode::Read => radix_hir_fhir::CaptureModeWire::Read,
            crate::semantic::CaptureMode::Mutate => radix_hir_fhir::CaptureModeWire::Mutate,
            crate::semantic::CaptureMode::Consume => radix_hir_fhir::CaptureModeWire::Consume,
        },
    }
}

fn function_fact_to_wire(fact: &crate::semantic::FunctionFact) -> radix_hir_fhir::FunctionFactWire {
    radix_hir_fhir::FunctionFactWire {
        has_direct_failure: fact.direct_failure,
        may_fail: fact.may_fail,
        is_async: fact.is_async,
        is_generator: fact.is_generator,
        requires_await: fact.requires_await,
        call_edges: fact.call_edges.iter().copied().collect(),
        captures: fact.captures.iter().map(capture_fact_to_wire).collect(),
        param_modes: fact.param_modes.iter().map(|(k, v)| (*k, *v)).collect(),
        err_ty: fact.err_ty,
    }
}

fn function_fact_table_to_wire(ft: &crate::semantic::FunctionFactTable) -> radix_hir_fhir::FunctionFactTableWire {
    radix_hir_fhir::FunctionFactTableWire {
        entries: ft
            .iter()
            .map(|(def_id, fact)| (def_id, function_fact_to_wire(fact)))
            .collect(),
        entry: ft.entry.as_ref().map(function_fact_to_wire),
    }
}

fn resolved_use_to_wire(u: &crate::semantic::ResolvedUse) -> radix_hir_fhir::ResolvedUseWire {
    radix_hir_fhir::ResolvedUseWire {
        key: match &u.key {
            crate::semantic::ResolvedUseKey::Local(def_id) => radix_hir_fhir::ResolvedUseKeyWire::Local(*def_id),
            crate::semantic::ResolvedUseKey::Portable(s) => radix_hir_fhir::ResolvedUseKeyWire::Portable(s.clone()),
        },
        kind: match u.kind {
            crate::semantic::ResolvedUseKind::Path => radix_hir_fhir::ResolvedUseKindWire::Path,
            crate::semantic::ResolvedUseKind::Call => radix_hir_fhir::ResolvedUseKindWire::Call,
            crate::semantic::ResolvedUseKind::MethodCall => radix_hir_fhir::ResolvedUseKindWire::MethodCall,
            crate::semantic::ResolvedUseKind::TypeRef => radix_hir_fhir::ResolvedUseKindWire::TypeRef,
            crate::semantic::ResolvedUseKind::ImportBinding => radix_hir_fhir::ResolvedUseKindWire::ImportBinding,
        },
        enclosing: u.enclosing,
        local: u.local,
    }
}

fn gpu_builtin_to_wire(b: radix_types::MirKernelBuiltin) -> radix_hir_fhir::GpuBuiltinWire {
    match b {
        radix_types::MirKernelBuiltin::GlobalInvocationX => radix_hir_fhir::GpuBuiltinWire::GlobalInvocationX,
        radix_types::MirKernelBuiltin::GlobalInvocationY => radix_hir_fhir::GpuBuiltinWire::GlobalInvocationY,
        radix_types::MirKernelBuiltin::GlobalInvocationZ => radix_hir_fhir::GpuBuiltinWire::GlobalInvocationZ,
        radix_types::MirKernelBuiltin::GlobalInvocationId => radix_hir_fhir::GpuBuiltinWire::GlobalInvocationId,
        radix_types::MirKernelBuiltin::WorkgroupIdX => radix_hir_fhir::GpuBuiltinWire::WorkgroupIdX,
        radix_types::MirKernelBuiltin::WorkgroupIdY => radix_hir_fhir::GpuBuiltinWire::WorkgroupIdY,
        radix_types::MirKernelBuiltin::WorkgroupIdZ => radix_hir_fhir::GpuBuiltinWire::WorkgroupIdZ,
        radix_types::MirKernelBuiltin::WorkgroupId => radix_hir_fhir::GpuBuiltinWire::WorkgroupId,
        radix_types::MirKernelBuiltin::LocalInvocationIdX => radix_hir_fhir::GpuBuiltinWire::LocalInvocationIdX,
        radix_types::MirKernelBuiltin::LocalInvocationIdY => radix_hir_fhir::GpuBuiltinWire::LocalInvocationIdY,
        radix_types::MirKernelBuiltin::LocalInvocationIdZ => radix_hir_fhir::GpuBuiltinWire::LocalInvocationIdZ,
        radix_types::MirKernelBuiltin::LocalInvocationId => radix_hir_fhir::GpuBuiltinWire::LocalInvocationId,
        radix_types::MirKernelBuiltin::WorkgroupSizeX => radix_hir_fhir::GpuBuiltinWire::WorkgroupSizeX,
        radix_types::MirKernelBuiltin::WorkgroupSizeY => radix_hir_fhir::GpuBuiltinWire::WorkgroupSizeY,
        radix_types::MirKernelBuiltin::WorkgroupSizeZ => radix_hir_fhir::GpuBuiltinWire::WorkgroupSizeZ,
    }
}

/// Build a HirArtifact from an AnalyzedModule for round-trip testing.
fn build_artifact_from_unit(unit: &AnalyzedModule) -> HirArtifact {
    use radix_hir_fhir::{SCHEMA_VERSION, SourceIdentity};
    HirArtifact {
        schema_version: SCHEMA_VERSION,
        portable_policy: String::new(),
        shape_hash: radix_hir_fhir::wire_shape_hash(),
        source_identity: SourceIdentity {
            content_hash: "test_hash".to_string(),
            relative_path: "test.faber".to_string(),
        },
        hir: unit.hir.clone(),
        presentation: unit.presentation.clone(),
        cli_program: None,
        types: unit.types.snapshot(),
        authored_wide_int: None,
        resolved_generic_calls: unit.types.resolved_generic_calls.clone(),
        conversion_policy_verdicts: radix_hir_fhir::conversion_policy_verdicts(&unit.hir, &unit.types),
        radix_lanes: unit
            .radix_lanes
            .snapshot()
            .into_iter()
            .map(|(def_id, lane, backward)| radix_hir_fhir::RadixLaneEntryWire {
                def_id,
                lane: match lane {
                    crate::semantic::RadixLane::Air => radix_hir_fhir::RadixLaneWire::Air,
                    crate::semantic::RadixLane::Mir => radix_hir_fhir::RadixLaneWire::Mir,
                    crate::semantic::RadixLane::HirDirect => radix_hir_fhir::RadixLaneWire::HirDirect,
                },
                backward: backward.map(|backward| radix_hir_fhir::RadixBackwardWire {
                    companion_name: backward.companion_name,
                    companion_def_id: backward.companion_def_id,
                    selected_params: backward.selected_params,
                    forward_saved: backward
                        .forward_saved
                        .map(|saved| radix_hir_fhir::RadixForwardSavedWire {
                            companion_name: saved.companion_name,
                            companion_def_id: saved.companion_def_id,
                            saves_def_id: saved.saves_def_id,
                            saves_type: saved.saves_type,
                        }),
                }),
            })
            .collect(),
        interner: unit.interner.to_string_table(),
        resolver: crate::hir::resolver_snapshot::resolver_to_snapshot(&unit.resolver),
        libraries: unit.libraries.clone(),
        function_facts: function_fact_table_to_wire(&unit.function_facts),
        resolved_uses: unit
            .resolved_uses
            .to_snapshot()
            .into_iter()
            .map(|u| resolved_use_to_wire(&u))
            .collect(),
        analysis_stamp: unit.analysis_stamp.get(),
        gpu_builtins: unit
            .gpu_builtins
            .iter()
            .map(|(def_id, builtin)| (*def_id, gpu_builtin_to_wire(*builtin)))
            .collect(),
        capability_provenance: crate::hir::serialize::from_analyzed(unit, "x", "x").capability_provenance,
        provider_units: crate::hir::serialize::from_analyzed(unit, "x", "x").provider_units,
        local_constant_facts: crate::hir::serialize::from_analyzed(unit, "x", "x").local_constant_facts,
        shape_obligations: crate::hir::serialize::from_analyzed(unit, "x", "x").shape_obligations,
        contract_roles: crate::hir::serialize::from_analyzed(unit, "x", "x").contract_roles,
        kernel_requirements: crate::hir::serialize::from_analyzed(unit, "x", "x").kernel_requirements,
        kernel_eligibility: crate::hir::serialize::from_analyzed(unit, "x", "x").kernel_eligibility,
        tensor_edge_policies: crate::hir::serialize::from_analyzed(unit, "x", "x").tensor_edge_policies,
        display_tokens: crate::hir::serialize::from_analyzed(unit, "x", "x").display_tokens,
        conversation_constructor: crate::hir::serialize::from_analyzed(unit, "x", "x").conversation_constructor,
        discard_binding_exprs: unit.discard_binding_exprs.clone(),
        callable_discipline: Vec::new(),
        deprecations: Default::default(),
    }
}

// ── U2.4: Full round-trip acceptance (5 HIR-backed targets) ────────

#[test]
fn struct_field_type_sites_remap_to_struct_owner_once() {
    use crate::hir::presentation_witness::normalize_presentation_witnesses;
    use crate::hir::serialize::from_analyzed;
    use radix_hir::{HirItemKind, HirOwnerRef, HirTypeSite, HirTypeSlot};

    let source = "class Point {\n    mut signed x\n    mut signed y\n}\n\
                  class Label {\n    mut string text\n    mut bool visible\n}\n\
                  fn identity(signed value) → signed { return value }\n";
    let pack = crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
        .expect("load English locale pack");
    let session = crate::driver::Session::new(
        crate::driver::Config::default()
            .with_latin_locale()
            .with_locale_pack(pack),
    );
    let unit = crate::driver::analyze_source(&session, "field-sites.fab", source, AnalyzeRequest::default())
        .expect("analyze struct field type sites");
    let artifact = from_analyzed(&unit, "field-sites", "field-sites.fab");
    let mut expected = artifact.clone();
    expected.presentation = unit.presentation.clone();

    // Keep the former first-match scan as an independent serialization oracle.
    let mut remapped = 0;
    for item in &unit.hir.items {
        let HirItemKind::Struct(strukt) = &item.kind else {
            continue;
        };
        for (ordinal, field) in strukt.fields.iter().enumerate() {
            let old_site =
                HirTypeSite { owner: HirOwnerRef::Def(field.def_id), slot: HirTypeSlot::Field(ordinal as u32) };
            let authored = expected
                .presentation
                .authored_types
                .iter_mut()
                .find(|entry| entry.site == old_site)
                .expect("lowering records a field-owned type site");
            authored.site.owner = HirOwnerRef::Def(item.def_id);
            remapped += 1;
            assert_eq!(
                artifact
                    .presentation
                    .authored_types
                    .iter()
                    .filter(|entry| entry.site == authored.site)
                    .count(),
                1,
                "each field has exactly one struct-owned type site"
            );
            assert!(
                !artifact
                    .presentation
                    .authored_types
                    .iter()
                    .any(|entry| entry.site == old_site)
            );
        }
    }
    assert_eq!(remapped, 4);
    assert!(
        expected.presentation.authored_types.len() > remapped,
        "fixture also covers non-field sites"
    );
    let bytes = serialize_text(&artifact);
    assert_eq!(
        bytes,
        serialize_text(&expected),
        "indexed remapping preserves artifact text and site order"
    );
    load_text(&bytes).expect("remapped field owners validate");

    let mut repeated = artifact;
    normalize_presentation_witnesses(&repeated.hir, &mut repeated.presentation, &unit.types);
    assert_eq!(
        bytes,
        serialize_text(&repeated),
        "already remapped sites are unchanged on a second pass"
    );
}

// Each leg selects itself by its own feature below, so a build with any one
// of them keeps the probe and its available legs: the Faber leg does not
// need the private backends. With none of them the probe has nothing
// to prove and compiles out.
#[cfg(feature = "hir-faber")]
#[test]
fn hir_artifact_round_trip_acceptance() {
    // Source matching the hello-world fixture.
    let source = "incipit {\n    nota \"Salve, Munde!\"\n}\n";

    let session = crate::driver::Session::new(crate::driver::Config::default().with_latin_locale());
    let unit = crate::driver::analyze_source(&session, "test.faber", source, AnalyzeRequest::default())
        .expect("analyze hello-world fixture");

    let latin = crate::locale::latin_locale_pack();
    let surface = crate::locale::KeywordSurface::new(&latin);

    use crate::codegen::{Target, generate_from_analyzed};

    let targets: Vec<(Target, &str)> = [
        #[cfg(feature = "hir-faber")]
        (Target::HirFaber, "Faber"),
    ]
    .into_iter()
    .collect();
    assert!(!targets.is_empty(), "at least one HIR target feature must be enabled");

    // Phase 1: run codegen on the original unit, capture outputs.
    let original_outputs: Vec<_> = targets
        .iter()
        .map(|(target, name)| {
            generate_from_analyzed(*target, &unit, &surface)
                .unwrap_or_else(|e| panic!("original codegen failed for {name}: {e}"))
        })
        .collect();

    // Phase 2: serialize unit → HirArtifact → text → text loader.
    let artifact = build_artifact_from_unit(&unit);
    let bytes = radix_hir_fhir::encode_sexp(&artifact).expect("serialize artifact for round-trip");
    let loaded = load_text(&bytes).expect("text loader round-trip");

    // Phase 3: run codegen on the loaded unit, compare byte-for-byte.
    for (i, (target, name)) in targets.iter().enumerate() {
        let loaded_output = generate_from_analyzed(*target, &loaded, &surface)
            .unwrap_or_else(|e| panic!("loaded codegen failed for {name}: {e}"));

        let original_code = output_code(&original_outputs[i]);
        let loaded_code = output_code(&loaded_output);

        assert_eq!(original_code, loaded_code, "round-trip mismatch for target {name}");
    }
}

#[test]
fn cli_binding_symbols_survive_fhir_round_trip() {
    use crate::driver::{Config, Session, analyze_source};

    // Keep this an analyzed single-file fixture: the reference example imports
    // Norma, which analyze_source does not resolve as a package.
    let path = "cli-symbols.fab";
    let source = r#"+++ toml
locale = "en"
+++ faber
@ command { name = "greet" }
@ alias "g"
@ operand { type = string, binding = nomen }
fn greet() args args {}
@ cli { name = "exemplum" }
@ option { binding = verbose, short = "v", long = "verbose", type = bool, global = true }
main args args {}
"#;
    let session = Session::new(Config::default().with_dev_locale_root());
    let direct = analyze_source(&session, path, source, AnalyzeRequest::default()).expect("fixture analyzes");
    let program = direct
        .cli_program
        .as_ref()
        .expect("direct unit carries a CLI program");
    let bound = |program: &crate::cli::CliProgram| {
        let mut symbols = Vec::new();
        for (options, operands) in std::iter::once((&program.options, &program.operands))
            .chain(std::iter::once((&program.global_options, &program.global_operands)))
            .chain(
                program
                    .commands
                    .iter()
                    .map(|command| (&command.options, &command.operands)),
            )
        {
            symbols.extend(
                options
                    .iter()
                    .map(|option| (option.binding.clone(), option.binding_symbol)),
            );
            symbols.extend(
                operands
                    .iter()
                    .map(|operand| (operand.binding.clone(), operand.binding_symbol)),
            );
        }
        symbols
    };
    let expected = bound(program);
    assert!(!expected.is_empty(), "fixture declares CLI options or operands");

    let artifact = crate::hir::serialize::from_analyzed(&direct, "cli-symbols", "cli.fab");
    // An in-range symbol from this interner is still wrong if it names another
    // binding or function. Reject it before consumers construct CLI records.
    for command_symbol in [false, true] {
        let mut corrupt = artifact.clone();
        let cli = corrupt.cli_program.as_mut().unwrap();
        if command_symbol {
            cli.commands[0].function_symbol = cli.global_options[0].binding_symbol;
        } else {
            cli.global_options[0].binding_symbol = cli.commands[0].function_symbol;
        }
        let text = radix_hir_fhir::encode_sexp(&corrupt).expect("encode corrupt CLI");
        assert!(radix_hir_fhir::decode_sexp(&text).is_err(), "mismatched CLI symbol accepted");
    }
    let bytes = radix_hir_fhir::encode_sexp(&artifact).expect("serialize CLI program");
    let lean = radix_hir_fhir::loaded::load_sexp(&bytes).expect("lean CLI load");
    assert_eq!(lean.failable_facts.failable, direct.function_facts.failable_defs());
    assert_eq!(lean.failable_facts.async_defs, direct.function_facts.async_defs());
    let loaded = load_hir_sexp(&bytes).expect("CLI binding symbols survive validated FHIR load");
    assert_eq!(
        format!("{:?}", lean.cli_program.as_ref().expect("lean CLI")),
        format!(
            "{:?}",
            crate::codegen::cli_ir::to_cli_ir(loaded.cli_program.as_ref().expect("loaded CLI"))
        ),
    );
    assert_eq!(bound(loaded.cli_program.as_ref().expect("loaded CLI program")), expected);
    for (binding, symbol) in expected {
        assert_eq!(loaded.interner.resolve(symbol), binding);
    }
}

#[test]
fn contract_roles_survive_fhir_round_trip() {
    let session = crate::driver::Session::new(crate::driver::Config::default().with_latin_locale());
    let mut unit = crate::driver::analyze_source(
        &session,
        "contract-roles.fab",
        "functio echo(signatus value) → signatus { redde value }\nincipit { }\n",
        AnalyzeRequest::default(),
    )
    .expect("analyze contract-role fixture");
    let function_def = unit
        .hir
        .items
        .iter()
        .find(|item| matches!(item.kind, radix_hir::HirItemKind::Function(_)))
        .expect("function item")
        .def_id;
    unit.types.ordering_contract = Some(function_def);
    unit.types.ordering_contract_bindings.insert(function_def);
    unit.types.closing_contract = Some(function_def);
    unit.types.sinking_contract = Some(function_def);
    unit.types.sinking_contract_bindings.insert(function_def);

    let artifact = crate::hir::serialize::from_analyzed(&unit, "contract-roles", "contract-roles.fab");
    let bytes = radix_hir_fhir::encode_sexp(&artifact).expect("serialize contract roles");
    let loaded = load_text(&bytes).expect("contract roles survive validated FHIR load");

    assert_eq!(loaded.types.ordering_contract, Some(function_def));
    assert!(
        loaded
            .types
            .ordering_contract_bindings
            .contains(&function_def)
    );
    assert_eq!(loaded.types.closing_contract, Some(function_def));
    assert_eq!(loaded.types.sinking_contract, Some(function_def));
    assert!(
        loaded
            .types
            .sinking_contract_bindings
            .contains(&function_def)
    );
}

#[test]
fn declaration_store_shape_pins_survive_fhir_round_trip() {
    use crate::driver::{Config, Session, analyze_source};

    let fixtures = [
        ("equality-whole", "reference/operator-group/tensor/equality-whole.fab"),
        ("shape-bounded", "reference/type/tensor-shape-bounded/shape-bounded.fab"),
        (
            "runtime-extent-use",
            "reference/type/tensor-runtime-extent-loop/runtime-extent-use.fab",
        ),
        (
            "runtime-shape-boundary",
            "reference/type/tensor-runtime-shape/runtime-shape-boundary.fab",
        ),
    ];
    let mut pinned = 0;
    for (name, relative_path) in fixtures {
        let path = format!("{}/../../corpus/{relative_path}", env!("CARGO_MANIFEST_DIR"));
        let source = std::fs::read_to_string(&path).expect("tensor fixture");
        let session = Session::new(Config::default().with_dev_locale_root());
        let direct = analyze_source(&session, &path, &source, AnalyzeRequest::default()).expect("fixture analyzes");
        pinned += direct.shape_obligations.stores.len();

        let artifact = crate::hir::serialize::from_analyzed(&direct, "shape-store", name);
        let bytes = serialize_text(&artifact);
        let loaded = load_text(&bytes).expect("shape obligations survive validated FHIR load");
        let mut expected_shapes = direct.shape_obligations.clone();
        expected_shapes.exact_host_exprs.clear();
        expected_shapes.exact_host_locals.clear();
        assert_eq!(loaded.shape_obligations, expected_shapes, "{name}");
        assert!(
            loaded.shape_obligations.exact_host_exprs.is_empty()
                && loaded.shape_obligations.exact_host_locals.is_empty(),
            "{name}: in-memory exact host intervals are not serialized in the FHIR wire schema"
        );
    }
    assert!(pinned > 0, "no fixture exercised a declaration-store pin");
}

#[test]
fn proven_index_accesses_survive_fhir_round_trip() {
    use crate::driver::{Config, Session, analyze_source};

    let path = format!("{}/../../corpus/reference/keyword/mori/mori.fab", env!("CARGO_MANIFEST_DIR"));
    let source = std::fs::read_to_string(&path).expect("mori fixture");
    let session = Session::new(Config::default().with_dev_locale_root());
    let direct = analyze_source(&session, &path, &source, AnalyzeRequest::default()).expect("fixture analyzes");
    assert!(
        !direct.shape_obligations.proven_indexes.is_empty(),
        "the guarded index read is a checker-proven access"
    );

    let artifact = crate::hir::serialize::from_analyzed(&direct, "proven-index", "mori");
    let bytes = radix_hir_fhir::encode_sexp(&artifact).expect("serialize proven indexes");
    let loaded = load_text(&bytes).expect("proven indexes survive validated FHIR load");
    assert_eq!(loaded.shape_obligations.proven_indexes, direct.shape_obligations.proven_indexes);
}

#[test]
fn tensor_edge_policy_facts_survive_fhir_round_trip() {
    use radix_hir::{
        ResolvedTensorEdgePolicy, TensorEdgePolicyProviderImpl, TensorEdgePolicyRequirement, TensorShiftContext,
        WordDivisionPolicy, WordRouteFact,
    };
    use radix_types::{BuiltinTensorEdgePolicy, IndexExpr, Primitive, RuntimeExtentId, Type};

    let session = crate::driver::Session::new(crate::driver::Config::default().with_latin_locale());
    let mut unit = crate::driver::analyze_source(
        &session,
        "edge-policy-round-trip.fab",
        "functio echo(signatus value) → signatus { redde value }\nincipit { }\n",
        AnalyzeRequest::default(),
    )
    .expect("analyze edge-policy artifact fixture");
    let function = unit
        .hir
        .items
        .iter()
        .find(|item| matches!(item.kind, radix_hir::HirItemKind::Function(_)))
        .expect("function item");
    let function_def = function.def_id;
    let function_hir = function.id;
    let binding = match &function.kind {
        radix_hir::HirItemKind::Function(function) => function.params[0].def_id,
        _ => unreachable!(),
    };
    let runtime_dimension = unit
        .types
        .intern_index(IndexExpr::Runtime(RuntimeExtentId::ScalarParameter { parameter: 0 }));
    let fixed_dimension = unit.types.intern_index(IndexExpr::Literal(4));
    unit.shape_obligations.functions.insert(
        function_def,
        vec![crate::semantic::ShapeRelation {
            left: runtime_dimension,
            right: fixed_dimension,
            span: crate::lexer::Span::default(),
            boundary: crate::semantic::ShapeRelationBoundary::FunctionEntry,
        }],
    );
    let policy_type = unit.types.intern(Type::Struct(function_def));
    let element_type = unit.types.primitive(Primitive::Float);
    let builtin_policy_type = unit.types.tensor_edge_policy(BuiltinTensorEdgePolicy::Wrap);
    let source_shape = unit.types.intern_index(IndexExpr::Literal(4));
    let context = TensorShiftContext { source_shape, shift_expression: function_hir };
    unit.tensor_edge_policies.calls.insert(
        function_hir,
        ResolvedTensorEdgePolicy::Custom {
            policy_def: function_def,
            remap: function_def,
            transform: Some(function_def),
        },
    );
    unit.tensor_edge_policies
        .shifted_expressions
        .insert(function_hir);
    unit.tensor_edge_policies
        .shifted_view_expressions
        .insert(function_hir, context);
    unit.tensor_edge_policies.shifted_bindings.insert(binding);
    unit.tensor_edge_policies
        .shifted_view_bindings
        .insert(binding, context);
    unit.tensor_edge_policies
        .limes_contexts
        .insert(function_hir, context);
    unit.tensor_edge_policies.word_routes.insert(
        function_hir,
        WordRouteFact { policy: WordDivisionPolicy::Modular, width: radix_types::NumericWidth::U32 },
    );
    unit.tensor_edge_policies.function_requirements.insert(
        function_def,
        vec![
            TensorEdgePolicyRequirement { policy_type, element_type, rank: 2 },
            TensorEdgePolicyRequirement { policy_type, element_type, rank: 3 },
        ],
    );
    unit.tensor_edge_policies.provider_impls = vec![
        TensorEdgePolicyProviderImpl {
            policy_type,
            element_type,
            rank: 2,
            policy: ResolvedTensorEdgePolicy::Custom {
                policy_def: function_def,
                remap: function_def,
                transform: Some(function_def),
            },
        },
        TensorEdgePolicyProviderImpl {
            policy_type: builtin_policy_type,
            element_type,
            rank: 3,
            policy: ResolvedTensorEdgePolicy::Builtin(BuiltinTensorEdgePolicy::Wrap),
        },
    ];

    let mut provider_types = TypeTable::from_snapshot(unit.types.snapshot()).expect("provider type snapshot");
    provider_types.resolved_generic_calls = unit.types.resolved_generic_calls.clone();
    unit.provider_units.insert(
        "./policy-provider",
        crate::driver::CarriedProviderUnit::Unit(std::sync::Arc::new(std::sync::Mutex::new(
            crate::driver::ProviderUnit {
                hir: unit.hir.clone(),
                types: provider_types,
                interner: unit.interner.clone(),
                resolver: unit.resolver.clone(),
                tensor_edge_policies: unit.tensor_edge_policies.clone(),
                shape_obligations: unit.shape_obligations.clone(),
                radix_lanes: unit.radix_lanes.clone(),
                kernel_eligibility: unit.kernel_eligibility.clone(),
                diagnostics: Vec::new(),
                nested: crate::driver::ProviderUnitView::default(),
                local_constant_facts: Vec::new(),
            },
        ))),
    );

    let artifact = crate::hir::serialize::from_analyzed(&unit, "edge-policy", "edge-policy-round-trip.fab");
    let bytes = radix_hir_fhir::encode_sexp(&artifact).expect("serialize edge-policy sidecar");
    let loaded = load_text(&bytes).expect("load edge-policy sidecar with checked references");

    assert_eq!(loaded.tensor_edge_policies, unit.tensor_edge_policies);
    assert_eq!(loaded.types.get(policy_type), &Type::Struct(function_def));
    assert_eq!(loaded.shape_obligations, unit.shape_obligations);
    let provider = loaded
        .provider_units
        .get("./policy-provider")
        .and_then(crate::driver::CarriedProviderUnit::lock_unit)
        .expect("provider unit survives artifact load");
    assert_eq!(provider.tensor_edge_policies, unit.tensor_edge_policies);
    assert!(
        provider
            .shape_obligations
            .functions
            .contains_key(&function_def)
    );
    assert_eq!(provider.shape_obligations, unit.shape_obligations);
}

/// Extract the code string from a codegen Output.
fn output_code(output: &crate::Output) -> &str {
    match output {
        crate::Output::Rust(o) => &o.code,
        crate::Output::TypeScript(o) => &o.code,
        crate::Output::Go(o) => &o.code,
        crate::Output::Swift(o) => &o.code,
        crate::Output::Python(o) => &o.code,
        crate::Output::Faber(o) => &o.code,
        _ => unreachable!("unexpected output variant in round-trip test"),
    }
}

/// An `ordo` comparison orders by declared discriminant, and a loaded unit
/// must carry the order rows that say so. Without them it lowered the
/// comparison as a plain operator and gave wrong results on every target.
#[test]
fn enum_order_rows_survive_the_fhir_round_trip() {
    use crate::driver::{Config, Session, analyze_source};
    use crate::hir::serialize::from_analyzed;

    // `done` is declared after `pending` but orders before it.
    let source = concat!(
        "+++\nlocale = \"en\"\n+++\n\n",
        "enum Status {\n    pending = 10,\n    active,\n    done = -3\n}\n\n",
        "main {\n    print Status.done ≺ Status.pending\n}\n",
    );
    let session = Session::new(Config::default().with_latin_locale());
    let direct = analyze_source(&session, "ordo-order.fab", source, AnalyzeRequest::default())
        .expect("ordo comparison fixture analyzes");
    let direct_rows = &direct.tensor_edge_policies.ordo_order;
    assert_eq!(
        direct_rows.comparisons.len(),
        1,
        "analysis records the order rows of the one comparison"
    );

    let artifact = from_analyzed(&direct, "ordo-order", "ordo-order.fab");
    let bytes = radix_hir_fhir::encode_sexp(&artifact).expect("serialize ordo artifact");
    let loaded = load_text(&bytes).expect("ordo artifact must load");

    assert_eq!(
        &loaded.tensor_edge_policies.ordo_order, direct_rows,
        "the loaded unit must carry the direct unit's order rows"
    );
}

#[test]
fn conversion_assign_fhir_artifact_round_trip_preserves_operator() {
    // CDA-U7 — FHIR validation walks `↤` (target/source/recovery): the
    // artifact round-trip (serialize → text loader, which runs referential-
    // integrity validation) must carry the conversion-directed assignment
    // through unchanged, and every claimed HIR backend must re-emit it.
    let source = "incipit {\n  varia signatus count ← 0\n  count ↤ \"42\" ⊥ 0\n  nota count\n}\n";

    let session = crate::driver::Session::new(crate::driver::Config::default().with_latin_locale());
    let unit = crate::driver::analyze_source(&session, "conversio-assign.faber", source, AnalyzeRequest::default())
        .expect("analyze ↤ fixture");

    let latin = crate::locale::latin_locale_pack();
    let surface = crate::locale::KeywordSurface::new(&latin);

    let artifact = build_artifact_from_unit(&unit);
    let bytes = radix_hir_fhir::encode_sexp(&artifact).expect("serialize ↤ artifact");
    let loaded = load_text(&bytes).expect("text loader validates and loads the ↤ artifact");

    use crate::codegen::{Target, generate_from_analyzed};
    let faber =
        generate_from_analyzed(Target::HirFaber, &loaded, &surface).expect("faber re-emit from the loaded ↤ artifact");
    let crate::Output::Faber(faber) = faber else {
        panic!("expected faber output");
    };
    assert!(
        faber.code.contains("count ↤ \"42\" ⊥ 0"),
        "↤ must survive the FHIR round-trip verbatim:\n{}",
        faber.code
    );
}

#[test]
fn field_construction_arrows_survive_fhir_roundtrip_and_canonicalize_legacy_eq() {
    let source = "\
@ annotation { target = fn }
class Tag {
    let signed level
}

@ annotation { target = field }
class FieldTag {
    let signed level
}

class Box {
    let signed a
    let signed b
    let u16 c
}

union Res {
    Ok { signed v }
}

@ Tag { level = 1 }
fn build(signed x, list<b8> raw) → Box {
    let Box legacy ← Box { a = x, b ↤ \"42\" ⊥ 0, c ↤ raw via be }
    let Res ok ← variant Ok { v ↤ \"7\" ⊥ 0 }
    print ok
    return legacy
}
";
    let en = crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
        .expect("load English locale pack");
    let session = crate::driver::Session::new(crate::driver::Config::default().with_locale_pack(en.clone()));
    let unit = crate::driver::analyze_source(&session, "field-arrows.fab", source, AnalyzeRequest::default())
        .expect("analyze field construction arrows fixture");

    let surface = crate::locale::KeywordSurface::new(&en);

    let mut artifact = build_artifact_from_unit(&unit);
    crate::hir::presentation_witness::normalize_presentation_witnesses(
        &artifact.hir,
        &mut artifact.presentation,
        &unit.types,
    );
    let bytes = serialize_text(&artifact);
    let loaded = load_text(&bytes).expect("text loader validates field arrows artifact");

    use crate::codegen::{Target, generate_from_analyzed};
    let crate::Output::Faber(faber) =
        generate_from_analyzed(Target::HirFaber, &loaded, &surface).expect("faber re-emit")
    else {
        panic!("expected faber output");
    };
    assert!(
        faber.code.contains("@ annotation { target = fn }"),
        "compile-time annotation metadata keeps `=`:\n{}",
        faber.code
    );
    assert!(
        faber.code.contains("@ annotation { target = field }"),
        "field attachment target keeps its English surface:\n{}",
        faber.code
    );
    assert!(
        faber.code.contains("@ Tag { level = 1 }"),
        "compile-time annotation application keeps `=`:\n{}",
        faber.code
    );
    assert!(
        faber
            .code
            .contains("Box { a ← x, b ↤ \"42\" ⊥ 0, c ↤ raw via be }"),
        "runtime struct construction emits canonical `←` and `↤` (with `via` and `⊥`):\n{}",
        faber.code
    );
    assert!(
        faber.code.contains("variant Ok { v ↤ \"7\" ⊥ 0 }"),
        "runtime variant construction emits canonical `↤`:\n{}",
        faber.code
    );
}

// EOT-1 baseline: the current artifact loader remains a clean round-trip
// boundary while selective imports and transfer are still absent from the
// source/HIR contract. The positive source fixture is owned by the later EOT
// family; the loader baseline must not change legacy artifact behavior.
#[test]
fn eot_artifact_legacy_empty_surface_roundtrips_unchanged() {
    let mut artifact = minimal_test_artifact();
    artifact.hir.items[0].def_id = radix_types::DefId(radix_types::USER_DEF_ID_BASE + 1);
    artifact.kernel_eligibility.functions[0].0 = artifact.hir.items[0].def_id;
    let bytes = serialize_text(&artifact);
    let loaded = load_text(&bytes).expect("legacy artifact baseline must load");
    assert_eq!(loaded.hir.items.len(), artifact.hir.items.len());
    assert!(loaded.hir.entry.is_none());
}

// ── SCR-04 capability provenance survives the FHIR boundary ──────────────

#[test]
fn capability_provenance_survives_serialize_and_load() {
    use crate::driver::{AnalyzeRequest, Session, analyze_source};
    use crate::hir::serialize::from_analyzed;

    let session = Session::new(crate::driver::Config::default().with_latin_locale());
    let unit = analyze_source(
        &session,
        "prov.fab",
        r"
functio utitur() → signatus {
    varia lista<signatus> xs ← [1, 2, 3]
    varia in lista<signatus> view ← xs
    redde view.longitudo()
}
incipit { }
",
        AnalyzeRequest::default(),
    )
    .expect("analyze");

    let function_def = unit
        .hir
        .items
        .iter()
        .find(|item| matches!(item.kind, radix_hir::HirItemKind::Function(_)))
        .expect("function item")
        .def_id;
    let original_row = unit.provenance.get(function_def).expect("row").clone();
    assert!(!original_row.last_uses.is_empty(), "body borrow carries a last-use fact");

    // The wire carries only the reduced summary; the region CFG is absent.
    let artifact = from_analyzed(&unit, "deadbeef", "prov.fab");
    assert_eq!(artifact.capability_provenance.functions.len(), 1);
    let bytes = serialize_text(&artifact);
    let loaded = load_text(&bytes).expect("load");

    let loaded_row = loaded.provenance.get(function_def).expect("loaded row");
    assert_eq!(loaded_row, &original_row);
    assert_eq!(loaded.analysis_stamp, unit.analysis_stamp);
}

// ── GPD-5: generic descriptors and resolved binding vectors on the wire ──

#[test]
fn generic_defaults_and_resolved_calls_survive_fhir_round_trip() {
    let source = r#"functio pick<T = textus, magnitudo D = 64>(T x) → T {
    redde x
}

functio fallback<T = textus>() → textus {
    redde "salve"
}

incipit {
    sit _ a ← pick(1)
    nota fallback()
}
"#;

    let session = crate::driver::Session::new(crate::driver::Config::default().with_latin_locale());
    let mut unit = crate::driver::analyze_source(&session, "gpd.fab", source, AnalyzeRequest::default())
        .expect("analyze generic-default source");

    let textus = unit.types.primitive(radix_types::Primitive::String);
    let pick_name = unit.interner.intern("pick");
    let fallback_name = unit.interner.intern("fallback");

    // Descriptor facts on the analyzed unit before the wire.
    let pick_item = unit
        .hir
        .items
        .iter()
        .find(|item| matches!(&item.kind, radix_hir::HirItemKind::Function(f) if f.name == pick_name))
        .expect("pick item");
    let radix_hir::HirItemKind::Function(pick) = &pick_item.kind else {
        unreachable!()
    };
    assert_eq!(pick.type_params.len(), 2);
    assert!(
        matches!(
            &pick.type_params[0].default,
            Some(radix_types::SemanticGenericParamDefault::Type(ty)) if *ty == textus
        ),
        "pick T must carry the textus default"
    );
    assert!(
        matches!(
            &pick.type_params[1].default,
            Some(radix_types::SemanticGenericParamDefault::Size(64))
        ),
        "pick D must carry the 64 default"
    );

    // The wire carries the descriptors and the binder's resolved vectors.
    let artifact = crate::hir::serialize::from_analyzed(&unit, "deadbeef", "gpd.fab");
    assert!(
        !artifact.resolved_generic_calls.is_empty(),
        "artifact must carry resolved generic call rows"
    );
    let bytes = serialize_text(&artifact);
    let loaded = load_text(&bytes).expect("load");

    // Decoded descriptors keep the exact declared defaults.
    let loaded_pick = loaded
        .hir
        .items
        .iter()
        .find(|item| matches!(&item.kind, radix_hir::HirItemKind::Function(f) if f.name == pick_name))
        .expect("loaded pick item");
    let radix_hir::HirItemKind::Function(loaded_pick_fn) = &loaded_pick.kind else {
        unreachable!()
    };
    assert_eq!(loaded_pick_fn.type_params, pick.type_params);

    // Decoded TypeTable restores the complete resolved vectors, provenance
    // included: pick's T is inferred, D is defaulted; fallback's T is defaulted.
    assert_eq!(
        loaded.types.resolved_generic_calls, unit.types.resolved_generic_calls,
        "decoded unit must restore the original resolved vectors"
    );
    let resolve_name = |unit: &AnalyzedModule, sym| unit.interner.resolve(sym).to_string();
    let pick_row = unit
        .types
        .resolved_generic_calls
        .iter()
        .find(|row| row.bindings.len() == 2)
        .expect("pick row with two bindings");
    let t = pick_row
        .bindings
        .iter()
        .find(|b| resolve_name(&unit, b.name) == "T")
        .expect("T binding");
    assert_eq!(t.source, radix_types::GenericBindingSource::Inferred);
    assert!(
        matches!(t.witness, radix_types::GenericWitness::Type(ty) if ty != textus),
        "inferred T must witness the argument type, not the default"
    );
    let d = pick_row
        .bindings
        .iter()
        .find(|b| resolve_name(&unit, b.name) == "D")
        .expect("D binding");
    assert_eq!(d.source, radix_types::GenericBindingSource::Defaulted);
    assert!(matches!(
        d.witness,
        radix_types::GenericWitness::Size(id)
            if matches!(unit.types.get_index(id), radix_types::IndexExpr::Literal(64))
    ));

    let fallback_row = unit
        .types
        .resolved_generic_calls
        .iter()
        .find(|row| row.bindings.len() == 1)
        .expect("fallback row with one binding");
    assert_eq!(fallback_row.bindings[0].source, radix_types::GenericBindingSource::Defaulted);
    assert!(
        matches!(
            fallback_row.bindings[0].witness,
            radix_types::GenericWitness::Type(ty) if ty == textus
        ),
        "fallback T must witness textus"
    );
    assert!(
        loaded
            .types
            .resolved_generic_calls
            .iter()
            .any(|row| row.call_span == fallback_row.call_span),
        "decoded rows keep the call-span key"
    );
    let _ = fallback_name;
}

#[test]
fn air_lane_metadata_survives_fhir_round_trip() {
    let source = r#"@ radix lane "air"
functio lane_probe() → signatus {
    redde 1
}

incipit {
    nota lane_probe()
}
"#;
    let session = crate::driver::Session::new(
        crate::driver::Config::default()
            .with_latin_locale()
            .with_target(crate::codegen::Target::MirWasm),
    );
    let unit = crate::driver::analyze_source(&session, "lane.fab", source, AnalyzeRequest::default())
        .expect("analyze lane source");
    let lane_def = unit
        .radix_lanes
        .iter()
        .find_map(|(def_id, lane)| (lane == crate::semantic::RadixLane::Air).then_some(def_id))
        .expect("AIR lane metadata");

    let artifact = crate::hir::serialize::from_analyzed(&unit, "deadbeef", "lane.fab");
    let loaded = load_text(&serialize_text(&artifact)).expect("load lane artifact");
    assert_eq!(loaded.radix_lanes.lane_for(lane_def), Some(crate::semantic::RadixLane::Air));
}

#[test]
fn kernel_requirements_and_symbolic_extents_survive_fhir_round_trip() {
    let source = r"
@ nucleum
@ publica
functio copy_coordinate<magnitudo N>(
    tensor<f32, [N]> input,
    varia tensor<u32, [N]> output
) → vacuum {
    itera ex input apud [i] sit value {
        output[i] ← i
    }
}

@ nucleum
@ publica
functio copy_four(tensor<f32, [4]> input, varia tensor<u32, [4]> output) → vacuum {
    copy_coordinate(input, varia output)
}
";
    let session = crate::driver::Session::new(crate::driver::Config::default().with_latin_locale());
    let unit = crate::driver::analyze_source(&session, "kernel-requirements.fab", source, AnalyzeRequest::default())
        .expect("analyze kernel requirement fixture");
    let original = unit.kernel_requirements.clone();
    let row = original
        .kernels
        .iter()
        .find(|kernel| kernel.name == "copy_coordinate")
        .expect("kernel report");
    assert!(
        row.target_reports
            .iter()
            .any(|target| !target.extent_conditions.is_empty()),
        "symbolic index arithmetic must retain its launch condition"
    );

    let artifact = crate::hir::serialize::from_analyzed(&unit, "kernel-requirements", "kernel-requirements.fab");
    let text = serialize_text(&artifact);
    let section_start = text
        .find("kernel-requirements")
        .and_then(|pos| text[..pos].rfind('('))
        .expect("kernel-requirements section present");
    let section_end = text[section_start..]
        .find("(discard-exprs")
        .expect("discard-exprs follows kernel-requirements");
    let kernel_section = &text[section_start..section_start + section_end];
    assert!(
        !kernel_section.contains("mir-amd") && !kernel_section.contains("mir-metal"),
        "canonical HIR kernel-requirements must omit hardcoded targets: {kernel_section}"
    );
    let loaded = load_text(&text).expect("validate and load kernel requirements");
    assert_eq!(loaded.kernel_requirements, original);
}

#[test]
fn extent_condition_parameter_term_round_trips() {
    use crate::semantic::passes::kernel_requirements::KernelRangeExpr;
    use radix_types::DefId;

    // The same launch-condition fixture as the neighboring symbolic-extent
    // round trip; the condition's bounds are replaced with a parameter term
    // so the wire carries a `DefId` where only constants and shapes rode
    // before.
    let source = r"
@ nucleum
@ publica
functio copy_coordinate<magnitudo N>(
    tensor<f32, [N]> input,
    varia tensor<u32, [N]> output
) → vacuum {
    itera ex input apud [i] sit value {
        output[i] ← i
    }
}

@ nucleum
@ publica
functio copy_four(tensor<f32, [4]> input, varia tensor<u32, [4]> output) → vacuum {
    copy_coordinate(input, varia output)
}
";
    let session = crate::driver::Session::new(crate::driver::Config::default().with_latin_locale());
    let mut unit = crate::driver::analyze_source(&session, "kernel-parameter.fab", source, AnalyzeRequest::default())
        .expect("analyze kernel parameter fixture");
    let position = unit.kernel_requirements.kernels[0]
        .target_reports
        .iter()
        .position(|target| !target.extent_conditions.is_empty())
        .expect("kernel reports a launch condition");
    let mut condition = unit.kernel_requirements.kernels[0].target_reports[position].extent_conditions[0].clone();
    condition.range.minimum = KernelRangeExpr::Parameter(DefId(7));
    condition.range.maximum = KernelRangeExpr::Parameter(DefId(7));
    // Extent conditions are target-neutral facts shared across every device row.
    for report in &mut unit.kernel_requirements.kernels[0].target_reports {
        report.extent_conditions = vec![condition.clone()];
    }
    let original = unit.kernel_requirements.clone();

    let artifact = crate::hir::serialize::from_analyzed(&unit, "kernel-parameter", "kernel-parameter.fab");
    let text = serialize_text(&artifact);
    let loaded = load_text(&text).expect("validate and load kernel parameter artifact");
    assert_eq!(loaded.kernel_requirements, original);
}

#[test]
fn kernel_requirements_wire_omits_rows_without_a_device_or_numeric_encoding() {
    let source = r"
@ nucleum
@ publica
functio copy_four(tensor<f32, [4]> input, varia tensor<u32, [4]> output) → vacuum {
    itera ex input apud [i] sit value {
        output[i] ← i
    }
}
";
    let session = crate::driver::Session::new(crate::driver::Config::default().with_latin_locale());
    let mut unit = crate::driver::analyze_source(&session, "kernel-wire.fab", source, AnalyzeRequest::default())
        .expect("analyze kernel wire fixture");
    let baseline = crate::hir::serialize::from_analyzed(&unit, "kernel-wire", "kernel-wire.fab").kernel_requirements;

    let kernel = &mut unit.kernel_requirements.kernels[0];
    let device_report = kernel.target_reports[0].clone();
    let width = device_report
        .widths
        .first()
        .cloned()
        .expect("kernel reports a width");
    let mut host_report = device_report.clone();
    host_report.target = crate::codegen::Target::HirRust;
    kernel.target_reports.push(host_report);
    let mut text_width = width;
    text_width.primitive = crate::semantic::Primitive::String;
    kernel.target_reports[0].widths.push(text_width);

    let wire = crate::hir::serialize::from_analyzed(&unit, "kernel-wire", "kernel-wire.fab").kernel_requirements;
    assert_eq!(wire, baseline);
}

#[test]
fn zz_debug_presentation() {
    use crate::driver::{Config, Session, analyze_source};
    use crate::hir::serialize::from_analyzed;
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus");
    let source = std::fs::read_to_string(root.join("reference/annotation/ad/serve-typed.fab")).unwrap();
    let session = Session::new(
        Config::default()
            .with_latin_locale()
            .with_dev_locale_root()
            .with_target(crate::codegen::Target::HirRust),
    );
    let unit = analyze_source(&session, "serve-typed.fab", &source, AnalyzeRequest::default()).expect("analyze");
    let mut artifact = from_analyzed(&unit, "serve-typed.fab", "serve-typed.fab");
    let path = vec![radix_lexer::Symbol(44)];
    // Variant 1: Named head, keep args.
    let mut v1 = artifact.clone();
    for a in &mut v1.presentation.authored_types {
        if matches!(a.site.owner, radix_hir::HirOwnerRef::Def(d) if d.0 == 1000004 || d.0 == 1000005) {
            a.form.head = radix_hir::HirTypeFormHead::Named { def_id: radix_types::DefId(29), path: path.clone() };
        }
    }
    println!(
        "v1 keep-args named: {:?}",
        load_text(&radix_hir_fhir::encode_sexp(&v1).unwrap())
            .map(|_| ())
            .map_err(|e| e.to_string())
    );
    // Variant 2: Named head, drop args.
    let mut v2 = artifact.clone();
    for a in &mut v2.presentation.authored_types {
        if matches!(a.site.owner, radix_hir::HirOwnerRef::Def(d) if d.0 == 1000004 || d.0 == 1000005) {
            a.form.head = radix_hir::HirTypeFormHead::Named { def_id: radix_types::DefId(29), path: path.clone() };
            a.form.args.clear();
        }
    }
    println!(
        "v2 drop-args named: {:?}",
        load_text(&radix_hir_fhir::encode_sexp(&v2).unwrap())
            .map(|_| ())
            .map_err(|e| e.to_string())
    );
    // Variant 3: Semantic head, drop args.
    let mut v3 = artifact.clone();
    for a in &mut v3.presentation.authored_types {
        if matches!(a.site.owner, radix_hir::HirOwnerRef::Def(d) if d.0 == 1000004 || d.0 == 1000005) {
            a.form.args.clear();
        }
    }
    println!(
        "v3 drop-args semantic: {:?}",
        load_text(&radix_hir_fhir::encode_sexp(&v3).unwrap())
            .map(|_| ())
            .map_err(|e| e.to_string())
    );
    let _ = &mut artifact;
}

#[test]
fn size_generic_class_applied_to_size_survives_round_trip() {
    // A size-generic genus applied to a concrete size (`Box<3>`) used to trip
    // the FHIR unit gate twice. Lowering recorded no authored child form for
    // the magnitude argument, so the witness carried one `AppliedArg::Size`
    // while the authored form carried none and `validate_named_form` failed
    // with `named_argument_arity`; once the producer records the size child,
    // the validator's unconditional `AppliedArg::Size` rejection reported
    // `named_size_argument`. Both slugs must round-trip green.
    use crate::codegen::Target;
    use crate::driver::{Config, Session, analyze_source};
    use crate::hir::serialize::from_analyzed;

    let source = concat!(
        "+++\nlocale = \"en\"\n+++\n\n",
        "@ public\n",
        "class Box<size N> {\n",
        "    mut vector<f32, size N> minima\n",
        "    mut vector<f32, size N> maxima\n",
        "}\n",
        "@ public\n",
        "fn box_inflated(Box<3> box, f32 amount) \u{2192} Box<3> {\n",
        "    let vector<f32, size 3> lo \u{2190} box.minima\n",
        "    let vector<f32, size 3> hi \u{2190} box.maxima\n",
        "    let Box<3> expanded \u{2190} Box {minima = lo, maxima = hi}\n",
        "    return expanded\n",
        "}\n",
    );
    let session = Session::new(
        Config::default()
            .with_latin_locale()
            .with_dev_locale_root()
            .with_target(Target::HirRust),
    );
    let original = analyze_source(&session, "size-generic.fab", source, AnalyzeRequest::default())
        .expect("size-generic fixture analyzes");
    let artifact = from_analyzed(&original, "size-generic", "size-generic.fab");
    let bytes = radix_hir_fhir::encode_sexp(&artifact).expect("serialize size-generic artifact");
    load_package_unit_sexp(&bytes).expect("size-generic artifact must load");
}

/// Analyze an English-locale `source` for `target`, serialize it to FHIR, and
/// return the load result.
fn load_en_unit_for(source: &str, target: crate::codegen::Target) -> Result<AnalyzedModule, HirArtifactError> {
    use crate::driver::{Config, Session, analyze_source};
    use crate::hir::serialize::from_analyzed;

    let session = Session::new(Config::default().with_dev_locale_root().with_target(target));
    let original =
        analyze_source(&session, "air.fab", source, AnalyzeRequest::default()).expect("AIR fixture analyzes");
    let artifact = from_analyzed(&original, "air", "air.fab");
    let text = serialize_text(&artifact);
    load_text(&text)
}

#[test]
fn air_unrolled_hir_ids_round_trip_fhir() {
    // An AIR-lane `for from` over a rank-1 tensor unrolls into straight-line
    // lanes on every non-Faber target; the unrolled unit must serialize with
    // every HirId it carries naming a node of the finalized HIR.
    use crate::codegen::Target;

    let source = r#"@ radix lane "air"
fn tensor_sum(tf32[4] x) → f32 {
    mut f32 total ← 0.0
    for from x let value {
        total ← total + value
    }
    return total
}
"#;
    for target in [Target::HirPython, Target::MirWasm, Target::MirClif, Target::MirMetal] {
        load_en_unit_for(source, target)
            .unwrap_or_else(|err| panic!("{target:?}: AIR-unrolled unit must load: {err:?}"));
    }
}

#[test]
fn kernel_eligibility_facts_survive_fhir_round_trip() {
    use crate::codegen::Target;
    use crate::driver::{Config, Session, analyze_source};
    let session = Session::new(
        Config::default()
            .with_latin_locale()
            .with_dev_locale_root()
            .with_target(Target::HirRust),
    );
    let source = "functio leaf(f32 x) → f32 { redde x * x }
functio generic<T>(f32 x) → f32 { redde x }
functio noisy(f32 x) → f32 { scribe x redde x }";
    let direct =
        analyze_source(&session, "eligibility.fab", source, AnalyzeRequest::default()).expect("fixture analyzes");
    let artifact = crate::hir::serialize::from_analyzed(&direct, "eligibility", "eligibility.fab");
    assert!(artifact.kernel_eligibility.functions.iter().any(|(_, row)| row.reasons.iter().any(|reason| matches!(reason, radix_hir_fhir::EligibilityReasonWire::Legality(error) if error.issue.is_some()))));
    let bytes = serialize_text(&artifact);
    let loaded = load_text(&bytes).expect("load facts");
    assert_eq!(direct.kernel_eligibility, loaded.kernel_eligibility);
    assert_eq!(
        direct.application_view().kernel_eligibility,
        loaded.application_view().kernel_eligibility
    );
}

#[test]
fn fhir_missing_eligibility_fact_fails_closed() {
    let mut artifact = minimal_test_artifact();
    artifact.hir.items[0].def_id = radix_types::DefId(radix_types::USER_DEF_ID_BASE + 1);
    artifact.kernel_eligibility.functions[0].0 = artifact.hir.items[0].def_id;
    artifact.kernel_eligibility.functions.clear();
    let bytes = radix_hir_fhir::encode_sexp(&artifact).expect("encode malformed facts");
    assert!(matches!(
        load_text(&bytes),
        Err(HirArtifactError::MalformedSnapshot { kind: "kernel eligibility", .. })
    ));
}

#[test]
fn fhir_proven_eligibility_with_missing_callee_fails_closed() {
    let mut artifact = minimal_test_artifact();
    artifact.hir.items[0].def_id = radix_types::DefId(radix_types::USER_DEF_ID_BASE + 1);
    artifact.kernel_eligibility.functions[0].0 = artifact.hir.items[0].def_id;
    let row = &mut artifact.kernel_eligibility.functions[0].1;
    row.status = radix_hir_fhir::EligibilityStatusWire::Proven;
    row.reasons.clear();
    row.dependencies.push(radix_types::DefId(999_999));
    let bytes = radix_hir_fhir::encode_sexp(&artifact).expect("encode malformed facts");
    assert!(matches!(
        load_text(&bytes),
        Err(HirArtifactError::MalformedSnapshot { kind: "kernel eligibility", .. })
    ));
}

#[test]
fn reduction_binder_conversion_witness_rides_the_artifact() {
    let source = "incipit {\n    sit _ x ← reducta via summa ante 16 sit j ↦ f32 ∴ j\n}\n";
    let session = crate::driver::Session::new(crate::driver::Config::default().with_latin_locale());
    let unit = crate::driver::analyze_source(&session, "reduce-witness.fab", source, AnalyzeRequest::default())
        .expect("analyze the reduction binder conversion fixture");

    struct Preludes(Vec<(radix_hir::HirId, Vec<radix_hir::HirId>)>);
    impl radix_hir::visit::HirVisitor for Preludes {
        fn visit_expr(&mut self, expr: &radix_hir::HirExpression) {
            if let radix_hir::HirExpressionKind::Reduction { prelude, .. } = &expr.kind
                && !prelude.is_empty()
            {
                self.0
                    .push((expr.id, prelude.iter().map(|stmt| stmt.id).collect()));
            }
            radix_hir::visit::walk_expr(self, expr);
        }
    }
    let mut preludes = Preludes(Vec::new());
    radix_hir::visit::walk_program(&mut preludes, &unit.hir);
    assert_eq!(preludes.0.len(), 1, "fixture lowers one witnessed reduction");

    let artifact = crate::hir::serialize::from_analyzed(&unit, "reduce-witness", "reduce-witness.fab");
    assert_eq!(artifact.schema_version, radix_hir_fhir::SCHEMA_VERSION);
    assert_eq!(artifact.presentation.reduction_preludes.len(), 1);
    let witness = &artifact.presentation.reduction_preludes[0];
    assert_eq!(witness.reduction, preludes.0[0].0, "witness names the reduction node");
    assert_eq!(witness.locals, preludes.0[0].1, "witness follows the prelude's stored order");

    let bytes = serialize_text(&artifact);
    let loaded = load_text(&bytes).expect("witnessed reduction artifact validates");
    assert_eq!(
        loaded.presentation.reduction_preludes, artifact.presentation.reduction_preludes,
        "the witness rides the wire"
    );
}

#[test]
fn lockstep_reduction_binder_conversion_witnesses_ride_the_artifact() {
    let cases = [
        (
            "both",
            "functio mix(tensor<i8, [4]> a, tensor<i8, [4]> b) → signatus {\n    redde reducta via summa ex a cum b sit j ↦ signatus cum k ↦ u8 ⊥ 7 si k ≻ 2 ∴ j + k\n}\n",
            2usize,
        ),
        (
            "extra_only",
            "functio mix(tensor<i8, [4]> a, tensor<i8, [4]> b) → signatus {\n    redde reducta via summa ex a cum b sit j cum k ↦ signatus ⊥ 7 si k ≻ 2 ∴ (j ↦ signatus) + k\n}\n",
            1usize,
        ),
    ];
    let session = crate::driver::Session::new(
        crate::driver::Config::default()
            .with_target(crate::codegen::Target::HirFhir)
            .with_latin_locale(),
    );
    for (label, source, expected_locals) in cases {
        let unit =
            crate::driver::analyze_source(&session, "reduce-lockstep-witness.fab", source, AnalyzeRequest::default())
                .unwrap_or_else(|errors| panic!("{label}: analyze failed: {errors:?}"));
        let artifact =
            crate::hir::serialize::from_analyzed(&unit, "reduce-lockstep-witness", "reduce-lockstep-witness.fab");
        assert_eq!(artifact.schema_version, radix_hir_fhir::SCHEMA_VERSION);
        assert_eq!(artifact.presentation.reduction_preludes.len(), 1, "{label}");
        assert_eq!(
            artifact.presentation.reduction_preludes[0].locals.len(),
            expected_locals,
            "{label}"
        );
        let bytes = serialize_text(&artifact);
        let loaded =
            load_text(&bytes).unwrap_or_else(|error| panic!("{label}: lockstep artifact failed validation: {error:?}"));
        assert_eq!(
            loaded.presentation.reduction_preludes, artifact.presentation.reduction_preludes,
            "{label}: lockstep prelude witness rides the wire"
        );
    }
}

#[test]
fn radix_lanes_round_trip_preserves_forward_saved_request() {
    let source = r#"
@ radix { lane = "air", backward = "loss_backward", forward_saved = "loss_forward_saved", saves_type = "LossSaves" }
functio loss(tensor<f32, [4]> x) → f32 {
    redde x.summa()
}
"#;
    let session = crate::driver::Session::new(
        crate::driver::Config::default()
            .with_target(crate::codegen::Target::HirFhir)
            .with_latin_locale(),
    );
    let unit = crate::driver::analyze_source(&session, "saved-lane-wire.fab", source, AnalyzeRequest::default())
        .expect("saved lane should analyze");
    let artifact = crate::hir::serialize::from_analyzed(&unit, "saved-lane-wire", "saved-lane-wire.fab");
    let bytes = serialize_text(&artifact);
    let loaded = load_text(&bytes).expect("saved lane artifact should round-trip");
    let saved = loaded
        .radix_lanes
        .iter_backward()
        .find_map(|(_, b)| b.forward_saved.as_ref())
        .expect("forward_saved must survive artifact round-trip");
    assert_eq!(loaded.interner.resolve(saved.companion_name), "loss_forward_saved");
    assert_eq!(saved.saves_type.map(|s| loaded.interner.resolve(s)), Some("LossSaves"));
}

#[test]
fn ad_saved_intermediates_canonical_replay_and_invalid_sibling() {
    use crate::codegen::{Target, generate_from_analyzed};
    use crate::driver::{Config, Session};
    use crate::hir::serialize::from_analyzed;

    let repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let fixture_path = repo_root.join("corpus/behavior/ad-saved-intermediates/main.fab");
    let source = std::fs::read_to_string(&fixture_path).expect("read ad-saved-intermediates fixture");
    let en = crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
        .expect("load English locale pack");
    let session = Session::new(
        Config::default()
            .with_dev_locale_root()
            .with_resolved_locale_pack(en.clone())
            .with_target(Target::HirFhir),
    );
    let live = crate::program::analyze_prepared_program_path(&session, &fixture_path, &source)
        .expect("ad-saved-intermediates fixture analyzes");

    let mut artifact = from_analyzed(
        &live,
        "ad-saved-intermediates",
        "corpus/behavior/ad-saved-intermediates/main.fab",
    );
    artifact.analysis_stamp = 0;

    radix_hir_fhir::validate_hir_artifact(&artifact).expect("ad-saved-intermediates artifact validates");

    // Invalid sibling record: a Named type head pointing to a function companion
    // (rather than the named saves_type bundle) must still fail closed.
    let (visit_saves_def, visit_forward_def) = artifact
        .radix_lanes
        .iter()
        .filter_map(|entry| entry.backward.as_ref()?.forward_saved.as_ref())
        .find(|saved| {
            saved
                .saves_type
                .and_then(|sym| artifact.interner.get(sym.0 as usize))
                .map(String::as_str)
                == Some("VisitSaves")
        })
        .map(|saved| (saved.saves_def_id, saved.companion_def_id))
        .expect("VisitSaves lane entry present");

    let mut bad_target = artifact.clone();
    let mut patched = false;
    for authored in &mut bad_target.presentation.authored_types {
        for arg in &mut authored.form.args {
            if let radix_hir::HirTypeFormArg::Type(child) = arg
                && let radix_hir::HirTypeFormHead::Named { def_id, .. } = &mut child.head
                && *def_id == visit_saves_def
            {
                *def_id = visit_forward_def;
                patched = true;
            }
        }
    }
    assert!(patched, "fixture must contain a Named VisitSaves type form");
    assert!(
        matches!(
            radix_hir_fhir::validate_hir_artifact(&bad_target),
            Err(HirArtifactError::InvalidPresentation { issue: "named_def_not_type", .. })
        ),
        "function companion def must not be admitted as a named type"
    );

    // Invalid sibling record: clearing saves_type hides the bundle name, so a
    // Named reference to that saves_def_id must still fail closed.
    let mut unnamed = artifact.clone();
    for entry in &mut unnamed.radix_lanes {
        if let Some(backward) = &mut entry.backward
            && let Some(saved) = &mut backward.forward_saved
            && saved.saves_def_id == visit_saves_def
        {
            saved.saves_type = None;
        }
    }
    assert!(
        matches!(
            radix_hir_fhir::validate_hir_artifact(&unnamed),
            Err(HirArtifactError::InvalidPresentation { issue: "named_def_not_type", .. })
        ),
        "unnamed saves bundle must not be admitted as a named type"
    );

    let compact = radix_hir_fhir::encode_canonical_sexp_compact(&artifact).expect("encode canonical compact sexp");
    let bfab = radix_hir_fhir::encode_canonical_bfab(&artifact).expect("encode canonical bfab");

    let doc_compact = radix_hir_fhir::decode_canonical_sexp(&compact).expect("decode canonical compact sexp");
    let doc_bfab = radix_hir_fhir::decode_canonical_bfab(&bfab).expect("decode canonical bfab");

    let from_compact = load_canonical_snapshot(doc_compact).expect("reload compact snapshot");
    let from_bfab = load_canonical_snapshot(doc_bfab).expect("reload bfab snapshot");

    let surface = crate::locale::KeywordSurface::new(&en);

    for target in [Target::HirFaber, Target::HirRust, Target::HirC] {
        let live_verdict = generate_from_analyzed(target, &live, &surface)
            .map(|_| ())
            .map_err(|e| format!("{e:?}"));
        let compact_verdict = generate_from_analyzed(target, &from_compact, &surface)
            .map(|_| ())
            .map_err(|e| format!("{e:?}"));
        let bfab_verdict = generate_from_analyzed(target, &from_bfab, &surface)
            .map(|_| ())
            .map_err(|e| format!("{e:?}"));
        assert_eq!(compact_verdict, live_verdict, "compact verdict mismatch for {target:?}");
        assert_eq!(bfab_verdict, live_verdict, "bfab verdict mismatch for {target:?}");
    }

    let live_mir = crate::mir::lower_analyzed_unit(live.application_view(), crate::mir::MirLoweringOptions::default())
        .map(|_| ())
        .map_err(|e| format!("{e:?}"));
    let compact_mir =
        crate::mir::lower_analyzed_unit(from_compact.application_view(), crate::mir::MirLoweringOptions::default())
            .map(|_| ())
            .map_err(|e| format!("{e:?}"));
    let bfab_mir =
        crate::mir::lower_analyzed_unit(from_bfab.application_view(), crate::mir::MirLoweringOptions::default())
            .map(|_| ())
            .map_err(|e| format!("{e:?}"));
    assert_eq!(compact_mir, live_mir, "compact MIR lowering verdict mismatch");
    assert_eq!(bfab_mir, live_mir, "bfab MIR lowering verdict mismatch");
}

#[test]
fn recursive_sgd_canonical_replay_and_invalid_sibling() {
    use crate::codegen::{Target, generate_from_analyzed};
    use crate::driver::{Config, Session, qualify_for_target};
    use crate::hir::serialize::from_analyzed;
    use radix_hir::visit::{HirVisitorMut, walk_expr_mut};
    use radix_hir::{HirExpression, HirExpressionKind, HirPattern};

    let repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let fixture_path = repo_root.join("corpus/behavior/map-fields/recursive-sgd/main.fab");
    let source = std::fs::read_to_string(&fixture_path).expect("read recursive-sgd fixture");
    let en = crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
        .expect("load English locale pack");
    let session = Session::new(
        Config::default()
            .with_dev_locale_root()
            .with_resolved_locale_pack(en.clone())
            .with_target(Target::HirFhir),
    );
    let live = crate::program::analyze_prepared_program_path(&session, &fixture_path, &source)
        .expect("recursive-sgd fixture analyzes");

    let mut artifact = from_analyzed(&live, "recursive-sgd", "corpus/behavior/map-fields/recursive-sgd/main.fab");
    artifact.analysis_stamp = 0;

    radix_hir_fhir::validate_hir_artifact(&artifact).expect("recursive-sgd artifact validates");

    // Invalid sibling record: dropping resolved member evidence inside a checked
    // MapFields step must still fail closed.
    struct ClearStepFamilyResolved(bool);
    impl HirVisitorMut for ClearStepFamilyResolved {
        fn visit_pattern_mut(&mut self, pattern: &mut HirPattern) {
            if !self.0
                && let HirPattern::Family { resolved, .. } = pattern
                && resolved.is_some()
            {
                *resolved = None;
                self.0 = true;
            }
            radix_hir::visit::walk_pattern_mut(self, pattern);
        }

        fn visit_expr_mut(&mut self, expr: &mut HirExpression) {
            if let HirExpressionKind::MapFields { steps, .. } = &mut expr.kind {
                for step in steps {
                    self.visit_block_mut(&mut step.body);
                }
                return;
            }
            walk_expr_mut(self, expr);
        }
    }

    let mut bad_step = artifact.clone();
    let mut cleared = ClearStepFamilyResolved(false);
    cleared.visit_program_mut(&mut bad_step.hir);
    assert!(
        cleared.0,
        "fixture must contain a resolved family pattern inside a checked MapFields step"
    );
    assert!(
        matches!(
            radix_hir_fhir::validate_hir_artifact(&bad_step),
            Err(HirArtifactError::MalformedSnapshot { kind: "family pattern", .. })
        ),
        "unresolved family pattern inside a checked MapFields step must fail closed"
    );

    let compact = radix_hir_fhir::encode_canonical_sexp_compact(&artifact).expect("encode canonical compact sexp");
    let bfab = radix_hir_fhir::encode_canonical_bfab(&artifact).expect("encode canonical bfab");

    let doc_compact = radix_hir_fhir::decode_canonical_sexp(&compact).expect("decode canonical compact sexp");
    let doc_bfab = radix_hir_fhir::decode_canonical_bfab(&bfab).expect("decode canonical bfab");

    let from_compact = load_canonical_snapshot(doc_compact).expect("reload compact snapshot");
    let from_bfab = load_canonical_snapshot(doc_bfab).expect("reload bfab snapshot");

    let qualify_verdict = |unit: &crate::driver::AnalyzedModule, target: Target| {
        let mut cloned = unit.clone();
        let cfg = Config::default()
            .with_dev_locale_root()
            .with_resolved_locale_pack(en.clone())
            .with_target(target);
        qualify_for_target(&mut cloned, &cfg, "main.fab", &source).map_err(|diags| {
            diags
                .into_iter()
                .map(|d| d.code.clone())
                .collect::<Vec<_>>()
        })
    };

    for target in [
        Target::HirFaber,
        Target::HirRust,
        Target::HirC,
        Target::HirGo,
        Target::HirTypeScript,
        Target::HirPython,
        Target::HirSwift,
    ] {
        let live_verdict = qualify_verdict(&live, target);
        let compact_verdict = qualify_verdict(&from_compact, target);
        let bfab_verdict = qualify_verdict(&from_bfab, target);
        assert_eq!(compact_verdict, live_verdict, "compact qualify verdict mismatch for {target:?}");
        assert_eq!(bfab_verdict, live_verdict, "bfab qualify verdict mismatch for {target:?}");
    }

    let surface = crate::locale::KeywordSurface::new(&en);
    for target in [Target::HirFaber, Target::HirRust, Target::HirC, Target::HirGo] {
        let live_verdict = generate_from_analyzed(target, &live, &surface)
            .map(|_| ())
            .map_err(|e| format!("{e:?}"));
        let compact_verdict = generate_from_analyzed(target, &from_compact, &surface)
            .map(|_| ())
            .map_err(|e| format!("{e:?}"));
        let bfab_verdict = generate_from_analyzed(target, &from_bfab, &surface)
            .map(|_| ())
            .map_err(|e| format!("{e:?}"));
        assert_eq!(compact_verdict, live_verdict, "compact codegen verdict mismatch for {target:?}");
        assert_eq!(bfab_verdict, live_verdict, "bfab codegen verdict mismatch for {target:?}");
    }

    let live_mir = crate::mir::lower_analyzed_unit(live.application_view(), crate::mir::MirLoweringOptions::default())
        .map(|_| ())
        .map_err(|e| format!("{e:?}"));
    let compact_mir =
        crate::mir::lower_analyzed_unit(from_compact.application_view(), crate::mir::MirLoweringOptions::default())
            .map(|_| ())
            .map_err(|e| format!("{e:?}"));
    let bfab_mir =
        crate::mir::lower_analyzed_unit(from_bfab.application_view(), crate::mir::MirLoweringOptions::default())
            .map(|_| ())
            .map_err(|e| format!("{e:?}"));
    assert_eq!(compact_mir, live_mir, "compact MIR lowering verdict mismatch");
    assert_eq!(bfab_mir, live_mir, "bfab MIR lowering verdict mismatch");
}
