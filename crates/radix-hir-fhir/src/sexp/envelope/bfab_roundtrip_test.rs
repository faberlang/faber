//! Round-trip parity and validation tests between canonical HIR S-expression text and BFAB v1.

use super::{decode_sexp, encode_sexp, encode_sexp_compact, parse_text, read_artifact};
use crate::artifact::{
    ConstValueWire, FileInterfaceSnapshot, HirArtifact, KernelEligibilityWire,
    ProviderCarriageEntryWire, ProviderUnitWire, ResolverSnapshot, SCHEMA_VERSION,
    ShapeObligationTableWire, TensorEdgePolicyTableWire,
};
use crate::test_support::{
    selective_import_artifact, stub_artifact, text_stub_artifact, transfer_artifact,
};
use crate::validate::validate_hir_artifact;
use crate::{HirArtifactError, wire_shape_hash};
use radix_hir::{
    HirBlock, HirExpression, HirExpressionKind, HirId, HirItemKind, HirLiteral, HirStatement,
    HirStatementKind,
};
use radix_lexer::{Span, Symbol};
use radix_sexp::bfab::{
    BfabErrorKind, BfabLimits, SECTION_FLAG_ITEM_INDEX, SexpSectionSpec, decode_sexp_container,
    decode_sexp_item_at, decode_sexp_section_by_name, encode_sexp_container, guard_text_signing_v1,
};
use radix_sexp::sexp::Sexp;
use radix_types::{DefId, IndexExpr, TypeTable, USER_DEF_ID_BASE};
use std::collections::BTreeMap;

fn banded(mut artifact: HirArtifact) -> HirArtifact {
    let remap = |def: DefId| {
        if def.0 == 0 {
            DefId(USER_DEF_ID_BASE + 1)
        } else {
            def
        }
    };
    for item in &mut artifact.hir.items {
        item.def_id = remap(item.def_id);
        if let HirItemKind::Function(function) = &mut item.kind
            && let Some(body) = &mut function.body
        {
            for stmt in &mut body.statements {
                if let HirStatementKind::Expr(expr) = &mut stmt.kind
                    && let HirExpressionKind::CopyInto { target, .. } = &mut expr.kind
                    && let HirExpressionKind::Path(def) = &mut target.kind
                {
                    *def = remap(*def);
                }
            }
        }
    }
    artifact.kernel_eligibility.functions = artifact
        .kernel_eligibility
        .functions
        .into_iter()
        .map(|(def, row)| (remap(def), row))
        .collect();
    artifact
}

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

fn empty_file_interface() -> FileInterfaceSnapshot {
    FileInterfaceSnapshot {
        eligibility_contracts: Vec::new(),
        device_contracts: Vec::new(),
        exports: Vec::new(),
        unavailable: Vec::new(),
        const_values: Vec::new(),
        const_members: Vec::new(),
        canonical_exports: Vec::new(),
        shader_contract_roles: Vec::new(),
        module_deprecation: None,
        deprecated: Vec::new(),
        deprecated_members: Vec::new(),
        tensor_edge_policy_requirements: Vec::new(),
        field_walk_templates: Vec::new(),
        air_callables: Vec::new(),
        identity: None,
    }
}

fn rich_hir_artifact() -> HirArtifact {
    let mut artifact = banded(stub_artifact());
    artifact.interner = vec![
        "main".to_owned(),
        "0".to_owned(),
        "1".to_owned(),
        "+3".to_owned(),
        "-42".to_owned(),
        "3.14".to_owned(),
        "+++".to_owned(),
        "+++header".to_owned(),
        "with space".to_owned(),
        "escaped \"quote\" \\slash\n\r\t\u{00}\n+++\nhéllo 🚀".to_owned(),
    ];
    let mut types = TypeTable::new();
    let lit_zero = types.intern_index(IndexExpr::Literal(0));
    let lit_max = types.intern_index(IndexExpr::Literal(u64::MAX));
    let _ = types.intern_index(IndexExpr::Affine {
        base: lit_zero,
        offset: -1,
    });
    let _ = types.intern_index(IndexExpr::Affine {
        base: lit_max,
        offset: i128::from(u64::MAX),
    });
    let _ = types.intern_index(IndexExpr::Affine {
        base: lit_max,
        offset: i128::from(i64::MIN),
    });
    artifact.types = types.snapshot();

    if let HirItemKind::Function(function) = &mut artifact.hir.items[0].kind {
        let mut stmts = Vec::new();
        for (idx, sym_idx) in [1_u32, 2, 3, 4, 5, 6, 7, 8, 9].into_iter().enumerate() {
            let base_id = u32::try_from(idx * 2 + 1).expect("small test index");
            stmts.push(HirStatement {
                id: HirId(base_id),
                kind: HirStatementKind::Expr(HirExpression {
                    id: HirId(base_id + 1),
                    kind: HirExpressionKind::Literal(HirLiteral::String(Symbol(sym_idx))),
                    ty: None,
                    span: Span::default(),
                }),
                span: Span::default(),
            });
        }
        function.body = Some(HirBlock::simple(stmts, None, Span::default()));
    }

    let mut iface = empty_file_interface();
    iface.const_values = vec![
        (Symbol(1), ConstValueWire::Int { high: 0, low: 0 }),
        (
            Symbol(2),
            ConstValueWire::Int {
                high: 0,
                low: u64::MAX,
            },
        ),
        (
            Symbol(3),
            ConstValueWire::Int {
                high: i64::MAX,
                low: u64::MAX,
            },
        ),
        (
            Symbol(4),
            ConstValueWire::Int {
                high: i64::MIN,
                low: 0,
            },
        ),
        (
            Symbol(9),
            ConstValueWire::Text(artifact.interner[9].clone()),
        ),
    ];
    artifact.resolver.file_interfaces.push((Symbol(0), iface));

    let mut nested = BTreeMap::new();
    nested.insert(
        "./broken".to_owned(),
        ProviderCarriageEntryWire::Failed {
            message: "provider error\n+++not-a-marker".to_owned(),
        },
    );
    let mut provider_base = banded(stub_artifact());
    provider_base.interner = vec!["helper".to_owned(), "+++".to_owned()];
    let provider = ProviderUnitWire {
        hir: provider_base.hir,
        types: provider_base.types,
        authored_wide_int: None,
        resolved_generic_calls: Vec::new(),
        conversion_policy_verdicts: Vec::new(),
        interner: provider_base.interner,
        resolver: empty_resolver(),
        conversation_constructor: None,
        tensor_edge_policies: TensorEdgePolicyTableWire::default(),
        radix_lanes: Vec::new(),
        kernel_eligibility: KernelEligibilityWire {
            functions: provider_base.kernel_eligibility.functions,
        },
        shape_obligations: ShapeObligationTableWire::default(),
        nested,
        local_constant_facts: Vec::new(),
    };
    artifact.provider_units.insert(
        "./helper".to_owned(),
        ProviderCarriageEntryWire::Unit(Box::new(provider)),
    );
    artifact
}

fn assert_bfab_roundtrip(label: &str, artifact: &HirArtifact) {
    let pretty = encode_sexp(artifact).expect("encode pretty");
    let compact = encode_sexp_compact(artifact).expect("encode compact");
    let tree_pretty = parse_text(&pretty).expect("parse pretty");
    let tree_compact = parse_text(&compact).expect("parse compact");
    assert_eq!(tree_pretty, tree_compact, "{label}: text trees differ");

    // Text v1 signing guard accepts text bytes.
    assert!(guard_text_signing_v1(pretty.as_bytes()).is_ok());

    let bfab_bytes = encode_sexp_container(&[SexpSectionSpec {
        name: "hir",
        tier_schema_version: SCHEMA_VERSION,
        include_item_index: true,
        root: &tree_pretty,
    }])
    .expect("encode bfab container");

    // Text v1 signing guard rejects BFAB binary bytes.
    assert_eq!(
        guard_text_signing_v1(&bfab_bytes)
            .expect_err("signing guard rejects bfab")
            .kind,
        BfabErrorKind::SignedBinaryForbidden
    );

    assert!(
        bfab_bytes.len() < pretty.len(),
        "{label}: bfab ({} bytes) expected smaller than pretty ({} bytes)",
        bfab_bytes.len(),
        pretty.len()
    );
    eprintln!(
        "[bfab_roundtrip] {label}: pretty={} B, compact={} B, bfab={} B ({:.1}% of compact)",
        pretty.len(),
        compact.len(),
        bfab_bytes.len(),
        (bfab_bytes.len() as f64 / compact.len() as f64) * 100.0
    );

    let limits = BfabLimits::default();
    let decoded_container = decode_sexp_container(&bfab_bytes, &limits).expect("decode bfab");
    assert_eq!(decoded_container.sections.len(), 1);
    let hir_sec = &decoded_container.sections[0];
    assert_eq!(hir_sec.entry.name, "hir");
    assert_eq!(hir_sec.entry.tier_schema_version, SCHEMA_VERSION);
    assert_eq!(hir_sec.entry.encoding_flags, SECTION_FLAG_ITEM_INDEX);
    assert_eq!(hir_sec.root, tree_pretty, "{label}: decoded Sexp mismatch");

    // Pass decoded Sexp through existing typed HIR shape + integrity checks.
    // `external_defs: None` mirrors `decode_sexp` for standalone artifacts with no external map.
    let from_bfab = read_artifact(&hir_sec.root, None).expect("read_artifact from bfab");
    validate_hir_artifact(&from_bfab).expect("validate_hir_artifact from bfab");
    let from_text = decode_sexp(&pretty).expect("decode_sexp from text");
    validate_hir_artifact(&from_text).expect("validate_hir_artifact from text");

    assert_eq!(from_bfab, from_text, "{label}: typed snapshots differ");
    assert_eq!(&from_bfab, artifact, "{label}: snapshot differs from input");
    assert_eq!(
        encode_sexp(&from_bfab).expect("reprint pretty"),
        pretty,
        "{label}: canonical pretty reprint differs"
    );
    assert_eq!(
        encode_sexp_compact(&from_bfab).expect("reprint compact"),
        compact,
        "{label}: canonical compact reprint differs"
    );

    // Verify single-section lookup and direct ITEM_INDEX seek.
    let sought = decode_sexp_section_by_name(&bfab_bytes, "hir", &limits)
        .expect("seek hir")
        .expect("hir present");
    assert_eq!(sought.root, tree_pretty);
    let tag_atom = decode_sexp_item_at(&bfab_bytes, "hir", 0, &limits)
        .expect("seek item 0")
        .expect("hir present");
    assert_eq!(tag_atom, Sexp::Symbol("artifact".to_owned()));
    let header_node = decode_sexp_item_at(&bfab_bytes, "hir", 1, &limits)
        .expect("seek item 1")
        .expect("hir present");
    assert_eq!(
        header_node,
        Sexp::List(vec![
            Sexp::Symbol("header".to_owned()),
            Sexp::Uint(u64::from(SCHEMA_VERSION)),
            Sexp::Uint(wire_shape_hash()),
        ])
    );
}

#[test]
fn bfab_roundtrips_hir_artifacts_through_existing_validation() {
    assert_bfab_roundtrip("text_stub", &text_stub_artifact());
    assert_bfab_roundtrip("transfer", &banded(transfer_artifact()));
    assert_bfab_roundtrip("selective_import", &banded(selective_import_artifact()));
    assert_bfab_roundtrip("rich_with_provider", &rich_hir_artifact());
}

#[test]
fn bfab_generic_codec_stays_separate_from_typed_hir_admission() {
    // Generic BFAB codec accepts stale HIR schema version and foreign wire-shape hash;
    // typed admission (`read_artifact`) MUST still reject them identically to text decode.
    let mut bad_version = text_stub_artifact();
    bad_version.schema_version -= 1;
    let ver_tree =
        parse_text(&encode_sexp_compact(&bad_version).expect("encode stale")).expect("parse");
    let ver_bfab = encode_sexp_container(&[SexpSectionSpec {
        name: "hir",
        tier_schema_version: bad_version.schema_version,
        include_item_index: false,
        root: &ver_tree,
    }])
    .expect("bfab encode stale version");
    let ver_sec = decode_sexp_section_by_name(&ver_bfab, "hir", &BfabLimits::default())
        .expect("generic bfab accepts stale tier schema")
        .expect("hir present");
    assert!(matches!(
        read_artifact(&ver_sec.root, None),
        Err(HirArtifactError::UnsupportedSchemaVersion { .. })
    ));

    let mut bad_shape = text_stub_artifact();
    bad_shape.shape_hash = wire_shape_hash() ^ 1;
    let shape_tree =
        parse_text(&encode_sexp_compact(&bad_shape).expect("encode foreign shape")).expect("parse");
    let shape_bfab = encode_sexp_container(&[SexpSectionSpec {
        name: "hir",
        tier_schema_version: SCHEMA_VERSION,
        include_item_index: false,
        root: &shape_tree,
    }])
    .expect("bfab encode foreign shape");
    let shape_sec = decode_sexp_section_by_name(&shape_bfab, "hir", &BfabLimits::default())
        .expect("generic bfab accepts foreign shape")
        .expect("hir present");
    assert!(matches!(
        read_artifact(&shape_sec.root, None),
        Err(HirArtifactError::UnsupportedWireShape { .. })
    ));
}
