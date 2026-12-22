//! Compact whole-artifact S-expression encoding parity, edge-case, and error tests.

use super::{decode_sexp, encode_sexp, encode_sexp_compact, parse_text};
use crate::artifact::{
    ConstValueWire, FileInterfaceSnapshot, HirArtifact, KernelEligibilityWire,
    ProviderCarriageEntryWire, ProviderUnitWire, ResolverSnapshot, ShapeObligationTableWire,
    TensorEdgePolicyTableWire,
};
use crate::test_support::stub_artifact;
use crate::{HirArtifactError, wire_shape_hash};
use radix_hir::{
    HirBlock, HirExpression, HirExpressionKind, HirId, HirItemKind, HirLiteral, HirStatement,
    HirStatementKind,
};
use radix_lexer::{Span, Symbol};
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

fn rich_provider_unit(
    name: &str,
    nested: BTreeMap<String, ProviderCarriageEntryWire>,
) -> ProviderUnitWire {
    let mut base = banded(stub_artifact());
    base.interner = vec![
        name.to_owned(),
        "0".to_owned(),
        "+3".to_owned(),
        "-42".to_owned(),
        "+++marker".to_owned(),
        "a\"b\\c\nd\re\tf\u{00}\u{7f}\u{85}\n+++\nhéllo 😀".to_owned(),
    ];
    if let HirItemKind::Function(function) = &mut base.hir.items[0].kind {
        function.body = Some(HirBlock::simple(
            vec![HirStatement {
                id: HirId(1),
                kind: HirStatementKind::Expr(HirExpression {
                    id: HirId(2),
                    kind: HirExpressionKind::Literal(HirLiteral::String(Symbol(5))),
                    ty: None,
                    span: Span::default(),
                }),
                span: Span::default(),
            }],
            None,
            Span::default(),
        ));
    }
    let mut resolver = empty_resolver();
    let mut iface = empty_file_interface();
    iface.const_values = vec![
        (
            Symbol(1),
            ConstValueWire::Int {
                high: 0,
                low: u64::MAX,
            },
        ),
        (Symbol(2), ConstValueWire::Int { high: -1, low: 0 }),
        (
            Symbol(3),
            ConstValueWire::Text("line1\n+++line2\t\"q\"\\s\u{00}".to_owned()),
        ),
    ];
    resolver.file_interfaces.push((Symbol(0), iface));
    ProviderUnitWire {
        hir: base.hir,
        types: base.types,
        authored_wide_int: None,
        resolved_generic_calls: Vec::new(),
        conversion_policy_verdicts: Vec::new(),
        interner: base.interner,
        resolver,
        conversation_constructor: None,
        tensor_edge_policies: TensorEdgePolicyTableWire::default(),
        radix_lanes: Vec::new(),
        kernel_eligibility: KernelEligibilityWire {
            functions: base.kernel_eligibility.functions,
        },
        shape_obligations: ShapeObligationTableWire::default(),
        nested,
        local_constant_facts: Vec::new(),
    }
}

fn rich_artifact() -> HirArtifact {
    let mut artifact = banded(stub_artifact());
    artifact.interner = vec![
        "main".to_owned(),
        "0".to_owned(),
        "1".to_owned(),
        "+3".to_owned(),
        "-42".to_owned(),
        "3.14".to_owned(),
        "1e9".to_owned(),
        "+nan.0x7ff8000000001234".to_owned(),
        "+++".to_owned(),
        "+++header".to_owned(),
        "with space".to_owned(),
        "pipe|slash\\quote\"".to_owned(),
        "multi\nline\tsym".to_owned(),
        "escaped \"quote\" \\slash\n\r\t\u{00}\u{7f}\u{85}\n+++\nhéllo 😀".to_owned(),
    ];
    let mut types = TypeTable::new();
    let lit_zero = types.intern_index(IndexExpr::Literal(0));
    let lit_max = types.intern_index(IndexExpr::Literal(u64::MAX));
    let _ = types.intern_index(IndexExpr::Affine {
        base: lit_zero,
        offset: 0,
    });
    let _ = types.intern_index(IndexExpr::Affine {
        base: lit_zero,
        offset: 1,
    });
    let _ = types.intern_index(IndexExpr::Affine {
        base: lit_max,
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
        for (idx, sym_idx) in [1_u32, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]
            .into_iter()
            .enumerate()
        {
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
            Symbol(13),
            ConstValueWire::Text(artifact.interner[13].clone()),
        ),
    ];
    artifact.resolver.file_interfaces.push((Symbol(0), iface));

    let inner = rich_provider_unit("inner_fn", BTreeMap::new());
    let mut outer_nested = BTreeMap::new();
    outer_nested.insert(
        "./inner".to_owned(),
        ProviderCarriageEntryWire::Unit(Box::new(inner)),
    );
    outer_nested.insert(
        "./broken".to_owned(),
        ProviderCarriageEntryWire::Failed {
            message: "failed \"with\"\nescapes\n+++".to_owned(),
        },
    );
    let outer = rich_provider_unit("outer_fn", outer_nested);
    artifact.provider_units.insert(
        "./outer".to_owned(),
        ProviderCarriageEntryWire::Unit(Box::new(outer)),
    );
    artifact
}

#[test]
fn compact_and_pretty_share_tree_and_decode_equivalently() {
    let artifact = rich_artifact();
    let pretty = encode_sexp(&artifact).expect("pretty encodes");
    let compact = encode_sexp_compact(&artifact).expect("compact encodes");

    assert!(
        !compact.contains('\n'),
        "compact output must be single-line"
    );
    assert!(
        !compact.ends_with('\n'),
        "compact output omits trailing newline"
    );
    assert!(
        compact.len() < pretty.len(),
        "compact ({} bytes) must be smaller than pretty ({} bytes)",
        compact.len(),
        pretty.len()
    );
    eprintln!(
        "[radix_hir_fhir::compact] rich_artifact: pretty={} bytes, compact={} bytes, ratio={:.1}%",
        pretty.len(),
        compact.len(),
        (compact.len() as f64 / pretty.len() as f64) * 100.0
    );
    for text in [&pretty, &compact] {
        for line in text.lines() {
            assert!(
                !line.starts_with("+++"),
                "encoded line must never start with +++: {line:?}"
            );
        }
    }

    let pretty_tree = parse_text(&pretty).expect("pretty parses");
    let compact_tree = parse_text(&compact).expect("compact parses");
    assert_eq!(
        pretty_tree, compact_tree,
        "both forms encode the exact same Sexp tree"
    );

    let decoded_pretty = decode_sexp(&pretty).expect("pretty decodes");
    let decoded_compact = decode_sexp(&compact).expect("compact decodes");
    assert_eq!(decoded_compact, decoded_pretty);
    assert_eq!(decoded_compact, artifact);

    // Canonical reprints of decoded compact and pretty artifacts are byte-identical.
    assert_eq!(
        encode_sexp(&decoded_compact).expect("reprint pretty from compact"),
        encode_sexp(&decoded_pretty).expect("reprint pretty from pretty")
    );
    assert_eq!(
        encode_sexp_compact(&decoded_compact).expect("reprint compact from compact"),
        encode_sexp_compact(&decoded_pretty).expect("reprint compact from pretty")
    );
}

#[test]
fn compact_and_pretty_preserve_quoted_symbols_numeric_atoms_and_escapes() {
    let quoted_symbols = [
        "0",
        "1",
        "+3",
        "-42",
        "3.14",
        "1e9",
        "+nan.0x7ff8000000001234",
        "+++",
        "+++header",
        "with space",
        "pipe|slash\\quote\"",
        "multi\nline\tsym",
    ];
    let mut items = Vec::new();
    for name in quoted_symbols {
        items.push(Sexp::Symbol(name.to_owned()));
    }
    items.extend([
        Sexp::Int(0),
        Sexp::Int(1),
        Sexp::Int(-1),
        Sexp::Int(i128::from(u64::MAX)),
        Sexp::Int(i128::from(u64::MAX) + 1),
        Sexp::Int(i128::MIN),
        Sexp::Uint(0),
        Sexp::Uint(1),
        Sexp::Uint(u64::MAX),
        Sexp::Str("a\"b\\c\nd\re\tf\u{00}\u{7f}\u{85}\n+++\nhéllo 😀".to_owned()),
    ]);
    let tree = Sexp::List(items);
    let pretty = tree.to_string_pretty();
    let compact = tree.to_string_compact();
    assert!(!compact.contains('\n'));
    let parsed_pretty = parse_text(&pretty).expect("pretty parses");
    let parsed_compact = parse_text(&compact).expect("compact parses");
    assert_eq!(parsed_compact, tree);
    assert_eq!(parsed_compact, parsed_pretty);
    assert_eq!(
        parsed_compact.to_string_pretty(),
        parsed_pretty.to_string_pretty()
    );
    assert_eq!(
        parsed_compact.to_string_compact(),
        parsed_pretty.to_string_compact()
    );
}

#[test]
fn compact_and_pretty_reject_invalid_identities_identically() {
    for bad_def in [DefId(0), DefId(u32::MAX)] {
        let mut root_bad = banded(stub_artifact());
        root_bad.hir.items[0].def_id = bad_def;
        let pretty_err = encode_sexp(&root_bad).expect_err("pretty rejects invalid root def");
        let compact_err =
            encode_sexp_compact(&root_bad).expect_err("compact rejects invalid root def");
        assert_eq!(compact_err.to_string(), pretty_err.to_string());

        let mut nested_bad = rich_artifact();
        if let Some(ProviderCarriageEntryWire::Unit(outer)) =
            nested_bad.provider_units.get_mut("./outer")
            && let Some(ProviderCarriageEntryWire::Unit(inner)) = outer.nested.get_mut("./inner")
        {
            inner.hir.items[0].def_id = bad_def;
        }
        let pretty_err = encode_sexp(&nested_bad).expect_err("pretty rejects invalid nested def");
        let compact_err =
            encode_sexp_compact(&nested_bad).expect_err("compact rejects invalid nested def");
        assert_eq!(compact_err.to_string(), pretty_err.to_string());
    }
}

#[test]
fn compact_rejects_bad_header_shape_and_trailing_tokens() {
    let mut bad_version = banded(stub_artifact());
    bad_version.schema_version -= 1;
    let compact_ver = encode_sexp_compact(&bad_version).expect("encodes stale version");
    assert!(matches!(
        decode_sexp(&compact_ver),
        Err(HirArtifactError::UnsupportedSchemaVersion { .. })
    ));

    let mut bad_shape = banded(stub_artifact());
    bad_shape.shape_hash = wire_shape_hash() ^ 1;
    let compact_shape = encode_sexp_compact(&bad_shape).expect("encodes foreign shape");
    assert!(matches!(
        decode_sexp(&compact_shape),
        Err(HirArtifactError::UnsupportedWireShape { .. })
    ));

    let valid = encode_sexp_compact(&banded(stub_artifact())).expect("encodes valid compact");
    assert!(decode_sexp(&format!("{valid} (extra)")).is_err());
}
