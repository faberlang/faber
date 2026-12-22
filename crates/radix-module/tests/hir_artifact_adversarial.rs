#![cfg(feature = "hir-fhir")]

//! Adversarial fixture tests for HIR artifact loading (UNIT-U4.3).
//!
//! Integration-test counterparts to the U2.4 unit-level adversarial tests
//! in `crates/radix/src/hir/artifact.rs`. Only fixture classes NOT already
//! covered by U2.4 are included — see U4.3-ADVERSARIAL-PREP.md test matrix.
//!
//! Every test asserts the exact `HirArtifactError` variant with field
//! values (never `is_err()`). All tests run in CI, none are `#[ignore]`
//! (CSO E5).
//!
//! FREEZES CITED
//! =============
//! - **F7**: Fail-closed structured errors; never panic.
//! - **CSO E5**: Adversarial fixtures required as gate; must run in CI.

use radix_hir::{HirFunction, HirId, HirItem, HirItemKind, HirModule, LibraryRegistry};
use radix_hir_fhir::HirArtifactError;
use radix_hir_fhir::{
    FunctionFactTableWire, FunctionProvenanceTableWire, ResolverSnapshot, SCHEMA_VERSION, SourceIdentity,
};
use radix_lexer::Symbol;
use radix_types::{DefId, TypeId, TypeTable};

// Remove a used symbol from the declared interner in the actual text payload.
fn load_with_missing_symbol(
    artifact: &radix_hir_fhir::HirArtifact,
    missing: &str,
) -> Result<radix_module::driver::AnalyzedModule, HirArtifactError> {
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

// ── Shared helpers (duplicated from crates/radix/src/hir/artifact.rs tests) ──

/// Construct a minimal valid HirArtifact for adversarial test setup.
///
/// This is a direct copy of `minimal_test_artifact()` from the unit test
/// module. Keeping it inline avoids importing private helpers across the
/// unit-test / integration-test boundary.
fn minimal_test_artifact() -> radix_hir_fhir::HirArtifact {
    let types = TypeTable::new();
    let item = HirItem {
        annotations: Vec::new(),
        id: HirId(0),
        def_id: DefId(radix_types::USER_DEF_ID_BASE),
        kind: HirItemKind::Function(Box::new(HirFunction {
            name: Symbol(0),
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

    radix_hir_fhir::HirArtifact {
        schema_version: SCHEMA_VERSION,
        portable_policy: String::new(),
        shape_hash: radix_hir_fhir::wire_shape_hash(),
        source_identity: SourceIdentity { content_hash: "abc123".to_string(), relative_path: "test.faber".to_string() },
        hir,
        presentation: radix_hir::HirPresentation::empty(),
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
        capability_provenance: FunctionProvenanceTableWire::default(),
        provider_units: std::collections::BTreeMap::new(),
        local_constant_facts: Vec::new(),
        shape_obligations: radix_hir_fhir::ShapeObligationTableWire::default(),
        contract_roles: radix_hir_fhir::ContractRolesWire::default(),
        kernel_requirements: Default::default(),
        kernel_eligibility: radix_hir_fhir::KernelEligibilityWire {
            functions: vec![(
                DefId(radix_types::USER_DEF_ID_BASE),
                radix_hir_fhir::FunctionEligibilityWire {
                    status: radix_hir_fhir::EligibilityStatusWire::Unproven,
                    reasons: vec![radix_hir_fhir::EligibilityReasonWire::MissingBody],
                    dependencies: Vec::new(),
                },
            )],
        },
        tensor_edge_policies: Default::default(),
        display_tokens: radix_hir_fhir::DisplayTokensWire {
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

fn serialize_text(artifact: &radix_hir_fhir::HirArtifact) -> String {
    radix_hir_fhir::encode_sexp(artifact).expect("serialize text artifact")
}

fn load_text(text: &str) -> Result<radix_module::driver::AnalyzedModule, HirArtifactError> {
    radix_module::hir::artifact::load_package_unit_sexp(text)
}

// ── Adversarial tests (missing classes vs U2.4) ────────────────────────────

/// Malformed text is refused at the loader boundary.
#[test]
fn hir_artifact_adversarial_malformed() {
    assert!(matches!(
        load_text("(artifact"),
        Err(HirArtifactError::MalformedSnapshot { .. })
    ));
}

/// An old schema version is rejected before interpreting the artifact payload.
#[test]
fn hir_artifact_adversarial_schema_v1_rejected() {
    let text = format!("(artifact (header 1 {}))", radix_hir_fhir::wire_shape_hash());
    assert!(matches!(
        load_text(&text),
        Err(HirArtifactError::UnsupportedSchemaVersion { found: 1, expected: SCHEMA_VERSION })
    ));
}

/// Dangling TypeId: a `TypeId` reference exceeds the type arena size.
///
/// Sets the function's `err_ty` to `Some(TypeId(100))`, well past the
/// primitive-only type table (~15 entries). The text reader rejects it
/// before arena reconstruction.
#[test]
fn hir_artifact_adversarial_dangling_type_id() {
    let mut artifact = minimal_test_artifact();
    if let HirItemKind::Function(ref mut f) = artifact.hir.items[0].kind {
        f.err_ty = Some(TypeId(100));
    }
    let bytes = serialize_text(&artifact);
    let result = load_text(&bytes);
    match result {
        Err(HirArtifactError::MalformedSnapshot { kind: "sexp", detail }) => {
            assert_eq!(detail, "parameter type outside table");
        }
        Err(other) => panic!("expected out-of-table type, got {other:?}"),
        Ok(_) => panic!("expected out-of-table type, got Ok"),
    }
}

/// Dangling Symbol: a `Symbol` index exceeds the interner length.
///
/// The minimal artifact has an interner of length 2. Setting the
/// function name to `Symbol(2)` exceeds the interner and triggers
/// `DanglingIndex { kind: "Symbol" }`.
#[test]
fn hir_artifact_adversarial_dangling_symbol() {
    let mut artifact = minimal_test_artifact();
    artifact.interner.push("__missing_function_symbol__".into());
    if let HirItemKind::Function(ref mut f) = artifact.hir.items[0].kind {
        f.name = Symbol(2);
    }
    let result = load_with_missing_symbol(&artifact, "__missing_function_symbol__");
    match result {
        Err(HirArtifactError::DanglingIndex { kind, index, arena_size }) => {
            assert_eq!(kind, "Symbol");
            assert_eq!(index, 2);
            assert_eq!(arena_size, 2);
        }
        Err(other) => panic!("expected DanglingIndex(Symbol, 2), got {other:?}"),
        Ok(_) => panic!("expected DanglingIndex(Symbol, 2), got Ok"),
    }
}

/// Version mismatch at the bottom boundary: schema_version = 0.
///
/// U2.4 covers `found: 99`; this test adds the boundary case where
/// schema_version is 0 (plausible sentinel / unset value).
#[test]
fn hir_artifact_adversarial_version_mismatch_zero() {
    let mut artifact = minimal_test_artifact();
    artifact.schema_version = 0;
    let bytes = serialize_text(&artifact);
    let result = load_text(&bytes);
    match result {
        Err(HirArtifactError::UnsupportedSchemaVersion { found, expected }) => {
            assert_eq!(found, 0);
            assert_eq!(expected, SCHEMA_VERSION);
        }
        Err(other) => panic!("expected UnsupportedSchemaVersion(found=0), got {other:?}"),
        Ok(_) => panic!("expected UnsupportedSchemaVersion(found=0), got Ok"),
    }
}

/// Schema-v1 rejection at the adjacent boundary: schema_version = 1.
///
/// The schema-v2 clean break (F3) rejects the immediately-previous version
/// with a dedicated `UnsupportedSchemaVersion` error; there is no v1
/// compatibility decoder.
#[test]
fn hir_artifact_adversarial_version_mismatch_one() {
    let mut artifact = minimal_test_artifact();
    artifact.schema_version = 1;
    let bytes = serialize_text(&artifact);
    let result = load_text(&bytes);
    match result {
        Err(HirArtifactError::UnsupportedSchemaVersion { found, expected }) => {
            assert_eq!(found, 1);
            assert_eq!(expected, SCHEMA_VERSION);
        }
        Err(other) => panic!("expected UnsupportedSchemaVersion(found=1), got {other:?}"),
        Ok(_) => panic!("expected UnsupportedSchemaVersion(found=1), got Ok"),
    }
}

// ── Schema-v2 presentation sidecar adversarial classes (U-4) ─────────────

/// Attachment whose anchor names no registered owner → DanglingIndex.
#[test]
fn hir_artifact_adversarial_dangling_attachment_anchor() {
    let mut artifact = minimal_test_artifact();
    artifact.presentation.trivia.owners = vec![radix_hir::HirTriviaOwner {
        id: radix_hir::HirSourceAnchorId(1),
        kind: radix_hir::HirTriviaOwnerKind::Statement,
        semantic: None,
    }];
    artifact.presentation.trivia.attachments =
        vec![radix_hir::HirTriviaAttachment { anchor: radix_hir::HirSourceAnchorId(9), leading: Vec::new() }];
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

/// Duplicate owner anchors → InvalidPresentation(duplicate_owner_anchor).
#[test]
fn hir_artifact_adversarial_duplicate_owner_anchor() {
    let mut artifact = minimal_test_artifact();
    artifact.presentation.trivia.owners = vec![
        radix_hir::HirTriviaOwner {
            id: radix_hir::HirSourceAnchorId(1),
            kind: radix_hir::HirTriviaOwnerKind::Statement,
            semantic: None,
        },
        radix_hir::HirTriviaOwner {
            id: radix_hir::HirSourceAnchorId(1),
            kind: radix_hir::HirTriviaOwnerKind::Item,
            semantic: None,
        },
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
fn hir_artifact_adversarial_duplicate_attachment_owner() {
    let mut artifact = minimal_test_artifact();
    artifact.presentation.trivia.owners = vec![radix_hir::HirTriviaOwner {
        id: radix_hir::HirSourceAnchorId(1),
        kind: radix_hir::HirTriviaOwnerKind::Statement,
        semantic: None,
    }];
    artifact.presentation.trivia.attachments = vec![
        radix_hir::HirTriviaAttachment { anchor: radix_hir::HirSourceAnchorId(1), leading: Vec::new() },
        radix_hir::HirTriviaAttachment { anchor: radix_hir::HirSourceAnchorId(1), leading: Vec::new() },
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

/// CommentLine text Symbol beyond the interner table → DanglingIndex.
#[test]
fn hir_artifact_adversarial_dangling_comment_symbol() {
    let mut artifact = minimal_test_artifact();
    artifact.interner.push("__missing_comment_symbol__".into());
    artifact.presentation.trivia.owners = vec![radix_hir::HirTriviaOwner {
        id: radix_hir::HirSourceAnchorId(1),
        kind: radix_hir::HirTriviaOwnerKind::Statement,
        semantic: None,
    }];
    artifact.presentation.trivia.attachments = vec![radix_hir::HirTriviaAttachment {
        anchor: radix_hir::HirSourceAnchorId(1),
        leading: vec![radix_hir::HirTrivia::CommentLine { text: Symbol(2), span: radix_lexer::Span::default() }],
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

/// Schema-v2 no-trivia artifact path stays deterministic byte-for-byte.
#[test]
fn hir_artifact_adversarial_no_trivia_determinism() {
    let mut artifact = minimal_test_artifact();
    let id = DefId(radix_types::USER_DEF_ID_BASE);
    artifact.hir.items[0].def_id = id;
    artifact.kernel_eligibility.functions[0].0 = id;
    let bytes1 = serialize_text(&artifact);
    let bytes2 = serialize_text(&artifact);
    assert_eq!(bytes1, bytes2, "no-trivia serialization must be deterministic");
    let loaded = load_text(&bytes1).expect("no-trivia schema-v2 artifact must load");
    assert_eq!(loaded.presentation, artifact.presentation);
}

// ── Structural-end anchor consistency classes (U-7 closeout hardening) ────

/// Two block ends sharing one anchor id → InvalidPresentation.
///
/// U-4 advisory: `validate_presentation` did not cross-check `block_ends` /
/// `program_end` ids against the owners registry. Lowering allocates every
/// source anchor from one arena, so a duplicated end anchor is corruption.
#[test]
fn hir_artifact_adversarial_duplicate_block_end_anchor() {
    let mut artifact = minimal_test_artifact();
    artifact.presentation.trivia.block_ends = vec![
        radix_hir::HirBlockEnd { id: radix_hir::HirSourceAnchorId(1), span: radix_lexer::Span::default() },
        radix_hir::HirBlockEnd { id: radix_hir::HirSourceAnchorId(1), span: radix_lexer::Span::default() },
    ];
    let bytes = serialize_text(&artifact);
    let result = load_text(&bytes);
    match result {
        Err(HirArtifactError::InvalidPresentation { issue, anchor }) => {
            assert_eq!(issue, "duplicate_block_end_anchor");
            assert_eq!(anchor, 1);
        }
        Err(other) => panic!("expected InvalidPresentation(duplicate_block_end_anchor), got {other:?}"),
        Ok(_) => panic!("expected InvalidPresentation(duplicate_block_end_anchor), got Ok"),
    }
}

/// Program-end anchor colliding with a block-end anchor → InvalidPresentation.
#[test]
fn hir_artifact_adversarial_program_end_collides_with_block_end() {
    let mut artifact = minimal_test_artifact();
    artifact.presentation.trivia.block_ends =
        vec![radix_hir::HirBlockEnd { id: radix_hir::HirSourceAnchorId(1), span: radix_lexer::Span::default() }];
    artifact.presentation.trivia.program_end =
        radix_hir::HirModuleEnd { id: radix_hir::HirSourceAnchorId(1), span: radix_lexer::Span::default() };
    let bytes = serialize_text(&artifact);
    let result = load_text(&bytes);
    match result {
        Err(HirArtifactError::InvalidPresentation { issue, anchor }) => {
            assert_eq!(issue, "program_end_collides_with_block_end");
            assert_eq!(anchor, 1);
        }
        Err(other) => panic!("expected InvalidPresentation(program_end_collides_with_block_end), got {other:?}"),
        Ok(_) => panic!("expected InvalidPresentation(program_end_collides_with_block_end), got Ok"),
    }
}

/// A non-end owner reusing an end anchor id → InvalidPresentation.
#[test]
fn hir_artifact_adversarial_end_anchor_reused_as_owner() {
    let mut artifact = minimal_test_artifact();
    artifact.presentation.trivia.owners = vec![radix_hir::HirTriviaOwner {
        id: radix_hir::HirSourceAnchorId(1),
        kind: radix_hir::HirTriviaOwnerKind::Statement,
        semantic: None,
    }];
    artifact.presentation.trivia.block_ends =
        vec![radix_hir::HirBlockEnd { id: radix_hir::HirSourceAnchorId(1), span: radix_lexer::Span::default() }];
    let bytes = serialize_text(&artifact);
    let result = load_text(&bytes);
    match result {
        Err(HirArtifactError::InvalidPresentation { issue, anchor }) => {
            assert_eq!(issue, "end_anchor_reused_as_owner");
            assert_eq!(anchor, 1);
        }
        Err(other) => panic!("expected InvalidPresentation(end_anchor_reused_as_owner), got {other:?}"),
        Ok(_) => panic!("expected InvalidPresentation(end_anchor_reused_as_owner), got Ok"),
    }
}

/// A BlockEnd-kind owner with no backing block-end record → InvalidPresentation.
#[test]
fn hir_artifact_adversarial_block_end_owner_without_end() {
    let mut artifact = minimal_test_artifact();
    artifact.presentation.trivia.owners = vec![radix_hir::HirTriviaOwner {
        id: radix_hir::HirSourceAnchorId(1),
        kind: radix_hir::HirTriviaOwnerKind::BlockEnd,
        semantic: None,
    }];
    let bytes = serialize_text(&artifact);
    let result = load_text(&bytes);
    match result {
        Err(HirArtifactError::InvalidPresentation { issue, anchor }) => {
            assert_eq!(issue, "block_end_owner_without_end");
            assert_eq!(anchor, 1);
        }
        Err(other) => panic!("expected InvalidPresentation(block_end_owner_without_end), got {other:?}"),
        Ok(_) => panic!("expected InvalidPresentation(block_end_owner_without_end), got Ok"),
    }
}

/// A ProgramEnd-kind owner pointing at a different anchor → InvalidPresentation.
#[test]
fn hir_artifact_adversarial_program_end_owner_mismatch() {
    let mut artifact = minimal_test_artifact();
    artifact.presentation.trivia.owners = vec![radix_hir::HirTriviaOwner {
        id: radix_hir::HirSourceAnchorId(9),
        kind: radix_hir::HirTriviaOwnerKind::ProgramEnd,
        semantic: None,
    }];
    let bytes = serialize_text(&artifact);
    let result = load_text(&bytes);
    match result {
        Err(HirArtifactError::InvalidPresentation { issue, anchor }) => {
            assert_eq!(issue, "program_end_owner_mismatch");
            assert_eq!(anchor, 9);
        }
        Err(other) => panic!("expected InvalidPresentation(program_end_owner_mismatch), got {other:?}"),
        Ok(_) => panic!("expected InvalidPresentation(program_end_owner_mismatch), got Ok"),
    }
}
