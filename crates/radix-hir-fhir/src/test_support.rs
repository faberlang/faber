//! Hand-built artifact fixtures shared by this crate's codec and integrity tests.
//!
//! Constructors allocate fresh owned HIR, type snapshots, symbol strings, and side tables with the
//! current unit version/shape header; obtaining the shape hash may initialize its process-wide
//! cache. They do not lex, parse, analyze, read files, or launch tools.
//! Identity numbers are fixture-local and must remain coherent when a test mutates a table. The
//! fixtures are structurally valid inputs to the format checks, not evidence of typechecked or
//! executable programs; content hashes, paths, spans, and analysis stamps are synthetic.
//!
//! Positive round trips and deliberately corrupted copies in the companion artifact, decode,
//! `MessagePack`, package, and validation tests exercise the actual codec/validator boundaries.
//! Constructors do not run those checks themselves; the copy-into fixture deliberately panics if
//! the base fixture stops placing a function first. Use `crate::encode` followed by `crate::decode`
//! to exercise header and integrity gates: a direct serde round trip alone proves only field
//! serialization, not reference validity or reconstructed compiler behavior.

#![cfg(test)]

use crate::artifact::{
    DisplayTokensWire, FunctionFactTableWire, FunctionProvenanceTableWire, HirArtifact,
    ResolverSnapshot, SCHEMA_VERSION, SourceIdentity,
};
use radix_hir::{
    HirFunction, HirId, HirItem, HirItemKind, HirModule, HirModuleEnd, HirPresentation,
    HirSourceAnchorId, LibraryRegistry,
};
use radix_lexer::{Span, Symbol};
use radix_types::{DefId, TypeTable};
use std::collections::BTreeMap;

/// Build a current-schema artifact containing one bodiless synchronous function and no entry.
///
/// The item has `HirId(0)` and `DefId(0)` and its name is `Symbol(0)` in the returned interner.
/// `None` return/error types, body, and entry describe absent fixture syntax, not completed
/// semantic typing. Presentation retains only a synthetic module-end anchor. Most analysis tables
/// start empty or at their defaults, but the function has a required eligibility row recording
/// `Unproven` with reason `MissingBody` and no dependencies. This satisfies the table's coverage
/// requirement without claiming a kernel proof. `TypeTable::new()` supplies the normal initial
/// types before snapshotting.
///
/// The `"abc123"` content hash, `"test.faber"` path, default spans, and stamp 42 are fixed
/// placeholders, not a digest or analysis run. The header uses `SCHEMA_VERSION` and
/// `wire_shape_hash()` rather than pinning an obsolete format version. Returns a fresh value for
/// callers to mutate independently. The second interner string, `"test"`, is spare fixture data;
/// there is no executable module entry, CLI program, conversation constructor, or entry fact row.
pub(crate) fn stub_artifact() -> HirArtifact {
    let item = HirItem {
        annotations: Vec::new(),
        id: HirId(0),
        def_id: DefId(0),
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
            nucleum_fragment: false,
            test: None,
            field_walk_template: false,
            field_walk_instance: false,
            is_free: false,
            is_pure: false,
        })),
        span: Span::default(),
    };
    let hir = HirModule {
        items: vec![item],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    // Semantic-only fixtures still carry the required presentation sidecar. No authored-form
    // witnesses are needed for a declaration with no body, but the module-end anchor remains.
    let presentation = HirPresentation {
        owners: Vec::new(),
        attachments: Vec::new(),
        block_ends: Vec::new(),
        program_end: HirModuleEnd {
            id: HirSourceAnchorId(0),
            span: Span::default(),
        },
        entry_start_anchor: None,
        entry_explicit: false,
        guard_si_ids: Vec::new(),
        implied_range_starts: Vec::new(),
        elige_expr_ids: Vec::new(),
        glyph_ids: Vec::new(),
        coalesce_each_ids: Vec::new(),
        radical_quarta_ids: Vec::new(),
        numeric_twin_ids: Vec::new(),
        empty_dense_ids: Vec::new(),
        inferred_constructor_ids: Vec::new(),
        axis_sugar: Vec::new(),
        discard_binding_stmts: Vec::new(),
        destructure_bindings: Vec::new(),
        await_assignment_bindings: Vec::new(),
        compile_time_locals: Vec::new(),
        ordo_enums: Vec::new(),
        variant_paths: Vec::new(),
        authored_types: Vec::new(),
        tuple_label_accesses: Vec::new(),
        template_holes: Vec::new(),
        insere_exprs: Vec::new(),
        scan_binder_conversions: Vec::new(),
        kernel_head_defs: Vec::new(),
        function_modifier_bindings: Vec::new(),
        test_hooks: Vec::new(),
        region: None,
    };
    let types = TypeTable::new();
    HirArtifact {
        schema_version: SCHEMA_VERSION,
        shape_hash: crate::wire_shape_hash(),
        source_identity: SourceIdentity {
            content_hash: "abc123".to_string(),
            relative_path: "test.faber".to_string(),
        },
        hir,
        presentation,
        cli_program: None,
        types: types.snapshot(),
        resolved_generic_calls: Vec::new(),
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
        },
        libraries: LibraryRegistry::default(),
        function_facts: FunctionFactTableWire {
            entries: Vec::new(),
            entry: None,
        },
        resolved_uses: Vec::new(),
        analysis_stamp: 42,
        gpu_builtins: Vec::new(),
        capability_provenance: FunctionProvenanceTableWire::default(),
        provider_units: BTreeMap::new(),
        shape_obligations: crate::artifact::ShapeObligationTableWire::default(),
        contract_roles: crate::artifact::ContractRolesWire::default(),
        kernel_requirements: crate::artifact::KernelRequirementsWire::default(),
        kernel_eligibility: crate::KernelEligibilityWire {
            // Eligibility coverage is checked even for bodiless functions. Absence of a row is
            // malformed carriage, whereas an explicit unproven row records the missing evidence.
            functions: vec![(
                DefId(0),
                crate::FunctionEligibilityWire {
                    status: crate::EligibilityStatusWire::Unproven,
                    reasons: vec![crate::EligibilityReasonWire::MissingBody],
                    dependencies: Vec::new(),
                },
            )],
        },
        tensor_edge_policies: crate::artifact::TensorEdgePolicyTableWire::default(),
        display_tokens: DisplayTokensWire {
            true_: "true".to_string(),
            false_: "false".to_string(),
            none: "none".to_string(),
            tuple: "tuple".to_string(),
        },
        conversation_constructor: None,
    }
}

/// Extend the base fixture with a private selective library import containing two ordered members.
///
/// The first imported member has an alias and the second has none, so round trips can distinguish
/// member names, binding names, ordering, and the `selective` marker. `target == None` marks an
/// ordinary compiler-resolved import rather than a target-native one. Symbols use this interner;
/// the import item and member definitions use distinct user-range IDs. Replacing the interner
/// retains the base function's name at `Symbol(0)`; callers adding further symbols must extend this
/// same table. No library is resolved or acquired. This constructs the current schema only and
/// makes no older-schema compatibility guarantee.
pub(crate) fn selective_import_artifact() -> HirArtifact {
    use radix_hir::HirImportItem;
    use radix_types::USER_DEF_ID_BASE;

    let mut artifact = stub_artifact();
    artifact.interner = vec![
        "main".to_string(),
        "test".to_string(),
        "norma:consolum".to_string(),
        "dic".to_string(),
        "output".to_string(),
        "funde".to_string(),
    ];
    // Keep user definitions distinct from the base function and register them through the import's
    // own definition sites; the integrity checker must not require an external resolver snapshot.
    let import = radix_hir::HirImport {
        path: Symbol(2),
        visibility: radix_syntax::Visibility::Privata,
        items: vec![
            HirImportItem {
                def_id: DefId(USER_DEF_ID_BASE + 40),
                name: Symbol(3),
                alias: Some(Symbol(4)),
            },
            HirImportItem {
                def_id: DefId(USER_DEF_ID_BASE + 41),
                name: Symbol(5),
                alias: None,
            },
        ],
        selective: true,
        target: None,
    };
    artifact.hir.items.push(radix_hir::HirItem {
        annotations: Vec::new(),
        id: HirId(1),
        def_id: DefId(USER_DEF_ID_BASE + 42),
        kind: radix_hir::HirItemKind::Import(import),
        span: Span::default(),
    });
    artifact
}

/// Give the base function a body with one expression statement containing `CopyInto`.
///
/// The target is a path to the fixture's `DefId(0)` and the value is a string at `Symbol(2)`.
/// Statement/expression IDs are distinct; expression types deliberately remain `None`. This pins
/// serialization and recursive identity validation for both operands, not the semantic legality or
/// runtime behavior of copying a string into a function path. The block has no tail expression.
/// The base fixture's eligibility row remains `Unproven`/`MissingBody` even after adding this body;
/// no eligibility analysis or typechecking recomputes semantic facts here. Tests needing analyzed
/// behavior must obtain a real analyzed module rather than treating this fixture as one.
///
/// # Panics
///
/// Panics if `stub_artifact` no longer places a function at item zero (or no longer has that item).
/// This is a fixture-maintenance invariant, not a malformed-source failure path.
pub(crate) fn transfer_artifact() -> HirArtifact {
    use radix_hir::{HirBlock, HirStatement, HirStatementKind};

    let mut artifact = stub_artifact();
    artifact.interner = vec!["main".to_string(), "test".to_string(), "funde".to_string()];
    // A structurally sufficient target avoids introducing unrelated locals and type-analysis facts.
    // Both child expressions must still survive the codec and the integrity walk.
    let transfer = radix_hir::HirExpression {
        id: HirId(7),
        ty: None,
        kind: radix_hir::HirExpressionKind::CopyInto {
            target: Box::new(radix_hir::HirExpression {
                id: HirId(8),
                ty: None,
                kind: radix_hir::HirExpressionKind::Path(DefId(0)),
                span: Span::default(),
            }),
            value: Box::new(radix_hir::HirExpression {
                id: HirId(9),
                ty: None,
                kind: radix_hir::HirExpressionKind::Literal(radix_hir::HirLiteral::String(Symbol(
                    2,
                ))),
                span: Span::default(),
            }),
        },
        span: Span::default(),
    };
    let radix_hir::HirItemKind::Function(function) = &mut artifact.hir.items[0].kind else {
        panic!("stub artifact must carry a function item");
    };
    function.body = Some(HirBlock {
        statements: vec![HirStatement {
            id: HirId(11),
            kind: HirStatementKind::Expr(transfer),
            span: Span::default(),
        }],
        expr: None,
        span: Span::default(),
        ..Default::default()
    });
    artifact
}
