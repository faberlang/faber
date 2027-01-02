//! Tests for the dormant Format 2 keyed-record encoder core.

use std::collections::BTreeMap;

use radix_hir::{
    HirArgMarker, HirBlock, HirCallArg, HirDeprecationTable, HirEntryPresentation, HirExprMark,
    HirExpression, HirExpressionKind, HirFunction, HirId, HirImport, HirItem, HirItemKind,
    HirLiteral, HirLocal, HirModule, HirModuleEnd, HirOwnerRef, HirParam, HirParamMode,
    HirPresentation, HirSourceAnchorId, HirStatement, HirStatementKind, HirStoreKind, HirStoreSite,
    HirTrivia, HirTriviaAttachment, HirTriviaOwner, HirTriviaOwnerKind, LibraryRegistry,
};
use radix_lexer::{Interner, Span, Symbol};
use radix_sexp::sexp::Sexp;
use radix_syntax::{CallablePosture, GenericParamKind};
use radix_types::{
    DefId, GenericBindingSource, GenericWitness, NumericWidth, Primitive, ResolvedGenericBinding,
    ResolvedGenericCall, SemanticParamMode, Type, TypeId, TypeTable, USER_DEF_ID_BASE,
};

use crate::artifact::{
    AuthoredWideIntWire, CaptureFactWire, CaptureModeWire, ContractRolesWire, DisplayTokensWire,
    EligibilityDiagnosticWire, EligibilityReasonWire, EligibilityStatusWire,
    FunctionEligibilityWire, FunctionFactTableWire, FunctionFactWire, FunctionProvenanceTableWire,
    FunctionProvenanceWire, GpuBuiltinWire, KernelEligibilityWire, KernelRequirementsWire,
    LastUseWire, RegionRelationshipWire, ResolvedUseKeyWire, ResolvedUseKindWire, ResolvedUseWire,
    ResolverSnapshot, ReturnedBorrowWire, SCHEMA_VERSION, ShapeObligationTableWire, SourceIdentity,
    TensorEdgePolicyTableWire,
};
use crate::{
    CallableDisciplineKeyWire, CallableDisciplineWire, HirArtifact, HirArtifactError,
    encode_format2_sexp, sexp::parse_text,
};

use super::record::{self, RecordBuilder};

const INTERNER: [&str; 7] = ["main", "x", "y", "arg", "0x2A", "0.1", "z"];

fn base_artifact() -> HirArtifact {
    let types = TypeTable::new();
    HirArtifact {
        schema_version: SCHEMA_VERSION,
        shape_hash: crate::wire_shape_hash(),
        source_identity: SourceIdentity {
            content_hash: "abc123".to_owned(),
            relative_path: "test.faber".to_owned(),
        },
        portable_policy: String::new(),
        hir: HirModule {
            items: Vec::new(),
            entry: None,
            entry_annotations: Vec::new(),
            entry_args_name: None,
            entry_is_async: false,
        },
        presentation: HirPresentation::empty(),
        cli_program: None,
        types: types.snapshot(),
        authored_wide_int: None,
        resolved_generic_calls: Vec::new(),
        conversion_policy_verdicts: Vec::new(),
        radix_lanes: Vec::new(),
        interner: INTERNER.iter().map(|text| (*text).to_owned()).collect(),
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
        function_facts: FunctionFactTableWire {
            entries: Vec::new(),
            entry: None,
        },
        callable_discipline: Vec::new(),
        resolved_uses: Vec::new(),
        analysis_stamp: 0,
        gpu_builtins: Vec::new(),
        capability_provenance: FunctionProvenanceTableWire::default(),
        provider_units: BTreeMap::new(),
        local_constant_facts: Vec::new(),
        shape_obligations: ShapeObligationTableWire::default(),
        contract_roles: ContractRolesWire::default(),
        kernel_requirements: KernelRequirementsWire::default(),
        kernel_eligibility: KernelEligibilityWire::default(),
        tensor_edge_policies: TensorEdgePolicyTableWire::default(),
        display_tokens: DisplayTokensWire {
            true_: "true".to_owned(),
            false_: "false".to_owned(),
            none: "none".to_owned(),
            tuple: "tuple".to_owned(),
        },
        conversation_constructor: None,
        discard_binding_exprs: Vec::new(),
        deprecations: HirDeprecationTable::default(),
    }
}

fn expression(id: u32, kind: HirExpressionKind, ty: Option<TypeId>, span: Span) -> HirExpression {
    HirExpression {
        id: HirId(id),
        kind,
        ty,
        span,
    }
}

fn path_expr(id: u32, def: DefId, ty: Option<TypeId>, span: Span) -> HirExpression {
    expression(id, HirExpressionKind::Path(def), ty, span)
}

fn local_statement(id: u32, local: HirLocal, span: Span) -> HirStatement {
    HirStatement {
        id: HirId(id),
        kind: HirStatementKind::Local(local),
        span,
    }
}

fn int_table() -> (TypeTable, TypeId, TypeId) {
    let table = TypeTable::new();
    let int_ty = table.primitive(Primitive::Int);
    let bool_ty = table.primitive(Primitive::Bool);
    (table, int_ty, bool_ty)
}

fn sample_program_artifact() -> HirArtifact {
    let mut artifact = base_artifact();
    let (table, int_ty, bool_ty) = int_table();
    artifact.types = table.snapshot();

    let function_def = DefId(USER_DEF_ID_BASE + 1);
    let param_def = DefId(USER_DEF_ID_BASE + 2);
    let local_y = DefId(USER_DEF_ID_BASE + 3);
    let local_z = DefId(USER_DEF_ID_BASE + 4);

    let int_literal = |id: u32, value: u64, span: Span| {
        expression(
            id,
            HirExpressionKind::Literal(HirLiteral::Int(value)),
            Some(int_ty),
            span,
        )
    };

    let left = int_literal(11, 1, Span::new(2, 3));
    let right = expression(
        12,
        HirExpressionKind::Literal(HirLiteral::IntText {
            value: 42,
            text: Symbol(4),
        }),
        Some(int_ty),
        Span::new(3, 6),
    );
    let add = expression(
        10,
        HirExpressionKind::Binary(radix_hir::HirBinOp::Add, Box::new(left), Box::new(right)),
        Some(int_ty),
        Span::new(2, 6),
    );
    let y_local = HirLocal {
        def_id: local_y,
        name: Symbol(2),
        ty: Some(int_ty),
        init: Some(add),
        mutable: false,
        is_await: false,
        runtime_provided: false,
        await_store: None,
        size: radix_hir::HirLocalSize::None,
    };

    let condition = expression(
        21,
        HirExpressionKind::Binary(
            radix_hir::HirBinOp::Eq,
            Box::new(path_expr(22, local_y, Some(int_ty), Span::new(7, 8))),
            Box::new(expression(
                23,
                HirExpressionKind::Literal(HirLiteral::Int(42)),
                Some(int_ty),
                Span::new(8, 10),
            )),
        ),
        Some(bool_ty),
        Span::new(7, 10),
    );
    let assert = expression(
        20,
        HirExpressionKind::Assert(
            Box::new(condition),
            Some(Box::new(expression(
                24,
                HirExpressionKind::Literal(HirLiteral::String(Symbol(3))),
                None,
                Span::new(10, 13),
            ))),
        ),
        None,
        Span::new(7, 13),
    );
    let assert_statement = HirStatement {
        id: HirId(2),
        kind: HirStatementKind::Expr(assert),
        span: Span::new(7, 13),
    };

    let call_arg = HirCallArg {
        name: Some(Symbol(3)),
        spread: true,
        marker: Some(HirArgMarker::Ref),
        expr: path_expr(42, local_y, Some(int_ty), Span::new(15, 16)),
        span: Span::new(15, 16),
    };
    let call = expression(
        40,
        HirExpressionKind::Call(
            Box::new(path_expr(41, function_def, None, Span::new(13, 14))),
            vec![int_ty],
            vec![call_arg],
            None,
        ),
        Some(int_ty),
        Span::new(13, 17),
    );
    let widen = expression(
        50,
        HirExpressionKind::Widen {
            operand: Box::new(call),
            from: int_ty,
            to: int_ty,
        },
        Some(int_ty),
        Span::new(13, 17),
    );
    let conversion = expression(
        60,
        HirExpressionKind::Conversion {
            source: Box::new(widen),
            target: radix_hir::HirConversionTarget::Type(int_ty),
            params: vec![Symbol(3)],
            recovery: Some(Box::new(expression(
                61,
                HirExpressionKind::Literal(HirLiteral::FloatText {
                    value: 0.1,
                    text: Symbol(5),
                    atom: None,
                }),
                Some(int_ty),
                Span::new(17, 22),
            ))),
            route: None,
            implicit: Some(HirStoreSite {
                kind: HirStoreKind::Declaration,
                slot: Some(Symbol(2)),
                inferred_from: Some(Span::new(11, 12)),
                inferred_text: Some("call".into()),
            }),
        },
        Some(int_ty),
        Span::new(13, 22),
    );
    let z_local = HirLocal {
        def_id: local_z,
        name: Symbol(6),
        ty: Some(int_ty),
        init: Some(conversion),
        mutable: false,
        is_await: false,
        runtime_provided: false,
        await_store: None,
        size: radix_hir::HirLocalSize::None,
    };
    let return_statement = HirStatement {
        id: HirId(4),
        kind: HirStatementKind::Return(Some(path_expr(
            70,
            local_z,
            Some(int_ty),
            Span::new(24, 25),
        ))),
        span: Span::new(23, 26),
    };

    let block = HirBlock::simple(
        vec![
            local_statement(1, y_local, Span::new(2, 6)),
            assert_statement,
            local_statement(3, z_local, Span::new(13, 22)),
            return_statement,
        ],
        None,
        Span::new(0, 26),
    );
    let function = HirFunction {
        name: Symbol(0),
        type_params: Vec::new(),
        params: vec![HirParam {
            def_id: param_def,
            name: Symbol(1),
            ty: int_ty,
            mode: HirParamMode::Owned,
            optional: false,
            sponte: false,
            default: None,
            span: Span::new(1, 2),
        }],
        cli_args: None,
        ret_ty: Some(int_ty),
        err_ty: None,
        body: Some(block),
        posture: CallablePosture::SyncFinite,
        is_async: false,
        is_generator: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
        is_arena: false,
        is_kernel: false,
        test: None,
        field_walk_template: false,
        field_walk_instance: false,
    };
    artifact.hir.items.push(HirItem {
        id: HirId(0),
        def_id: function_def,
        annotations: Vec::new(),
        kind: HirItemKind::Function(Box::new(function)),
        span: Span::new(0, 27),
    });
    artifact.types = table.snapshot();
    artifact
}

fn rational_artifact() -> HirArtifact {
    let mut artifact = base_artifact();
    let mut table = TypeTable::new();
    let rational = table.intern(Type::Rational);
    artifact.types = table.snapshot();

    let function_def = DefId(USER_DEF_ID_BASE + 10);
    let local_a = DefId(USER_DEF_ID_BASE + 11);
    let local_b = DefId(USER_DEF_ID_BASE + 12);
    let float_lit = expression(
        1,
        HirExpressionKind::Literal(HirLiteral::FloatText {
            value: 0.1,
            text: Symbol(5),
            atom: None,
        }),
        Some(rational),
        Span::new(15, 18),
    );
    let big_lit = expression(
        2,
        HirExpressionKind::Literal(HirLiteral::BigInt("18446744073709551616".into())),
        Some(rational),
        Span::new(19, 42),
    );
    let block = HirBlock::simple(
        vec![
            local_statement(
                1,
                HirLocal {
                    def_id: local_a,
                    name: Symbol(1),
                    ty: Some(rational),
                    init: Some(float_lit),
                    mutable: false,
                    is_await: false,
                    runtime_provided: false,
                    await_store: None,
                    size: radix_hir::HirLocalSize::None,
                },
                Span::new(15, 18),
            ),
            local_statement(
                2,
                HirLocal {
                    def_id: local_b,
                    name: Symbol(2),
                    ty: Some(rational),
                    init: Some(big_lit),
                    mutable: false,
                    is_await: false,
                    runtime_provided: false,
                    await_store: None,
                    size: radix_hir::HirLocalSize::None,
                },
                Span::new(19, 42),
            ),
            HirStatement {
                id: HirId(3),
                kind: HirStatementKind::Return(Some(path_expr(
                    3,
                    local_b,
                    Some(rational),
                    Span::new(43, 44),
                ))),
                span: Span::new(42, 45),
            },
        ],
        None,
        Span::new(10, 45),
    );
    let function = HirFunction {
        name: Symbol(0),
        type_params: Vec::new(),
        params: Vec::new(),
        cli_args: None,
        ret_ty: Some(rational),
        err_ty: None,
        body: Some(block),
        posture: CallablePosture::SyncFinite,
        is_async: false,
        is_generator: false,
        is_capturing: false,
        is_pure: true,
        is_readonly: false,
        is_static: false,
        is_arena: false,
        is_kernel: false,
        test: None,
        field_walk_template: false,
        field_walk_instance: false,
    };
    artifact.hir.items.push(HirItem {
        id: HirId(0),
        def_id: function_def,
        annotations: Vec::new(),
        kind: HirItemKind::Function(Box::new(function)),
        span: Span::new(10, 46),
    });
    artifact
}

fn parse_root(text: &str) -> Vec<Sexp> {
    match parse_text(text).expect("format 2 output parses") {
        Sexp::List(items) => items,
        other => panic!("expected root list, got {other:?}"),
    }
}

fn root_section<'a>(root: &'a [Sexp], tag: &str) -> &'a Sexp {
    root.iter()
        .skip(3)
        .find(|section| matches!(section, Sexp::List(items) if matches!(items.first(), Some(Sexp::Symbol(head)) if head == tag)))
        .unwrap_or_else(|| panic!("missing root section {tag}"))
}

fn field<'a>(record: &'a Sexp, key: &str) -> Option<&'a Sexp> {
    let Sexp::List(items) = record else {
        panic!("expected record list");
    };
    items.iter().skip(1).find_map(|entry| {
        let Sexp::List(pair) = entry else {
            panic!("expected key/value entry");
        };
        match pair.as_slice() {
            [Sexp::Symbol(actual), value] if actual == key => Some(value),
            _ => None,
        }
    })
}

fn field_keys(record: &Sexp) -> Vec<&str> {
    let Sexp::List(items) = record else {
        panic!("expected record list");
    };
    items
        .iter()
        .skip(1)
        .map(|entry| {
            let Sexp::List(pair) = entry else {
                panic!("expected key/value entry");
            };
            match pair.first() {
                Some(Sexp::Symbol(key)) => key.as_str(),
                other => panic!("expected symbol key, got {other:?}"),
            }
        })
        .collect()
}

fn list_items_for<'a>(record: &'a Sexp, key: &str) -> &'a [Sexp] {
    let Some(Sexp::List(items)) = field(record, key) else {
        panic!("missing list field {key}");
    };
    items
}

fn node_args(node: &Sexp) -> &[Sexp] {
    match node {
        Sexp::List(items) => &items[1..],
        other => panic!("expected node list, got {other:?}"),
    }
}

fn find_node<'a>(value: &'a Sexp, tag: &str) -> Option<&'a Sexp> {
    match value {
        Sexp::List(items) => {
            if matches!(items.first(), Some(Sexp::Symbol(head)) if head == tag) {
                return Some(value);
            }
            items.iter().find_map(|item| find_node(item, tag))
        }
        _ => None,
    }
}

fn sorted_unique(keys: &[&str]) -> bool {
    keys.windows(2)
        .all(|pair| pair[0].as_bytes() < pair[1].as_bytes())
}

#[test]
fn plain_header_has_empty_requires_and_sorted_root_sections() {
    let artifact = base_artifact();
    let text = encode_format2_sexp(&artifact).expect("plain artifact encodes");
    assert!(text.contains("(format 2 0)"));
    assert!(text.contains("(requires ())"));
    assert!(!text.contains("(meta"));
    let root = parse_root(&text);
    assert!(matches!(root.first(), Some(Sexp::Symbol(head)) if head == "hir"));
    assert!(matches!(
        root.get(1),
        Some(Sexp::List(format)) if format.as_slice() == [
            Sexp::Symbol("format".into()),
            Sexp::Uint(2),
            Sexp::Uint(0),
        ]
    ));
    assert!(matches!(
        root.get(2),
        Some(Sexp::List(requires)) if requires.as_slice() == [
            Sexp::Symbol("requires".into()),
            Sexp::List(Vec::new()),
        ]
    ));
    let tags: Vec<&str> = root[3..]
        .iter()
        .map(|section| match section {
            Sexp::List(items) => match items.first() {
                Some(Sexp::Symbol(tag)) => tag.as_str(),
                other => panic!("missing section tag, got {other:?}"),
            },
            other => panic!("expected section record, got {other:?}"),
        })
        .collect();
    assert_eq!(tags, vec!["interner", "module", "source", "type-table"]);
    assert!(sorted_unique(&tags));
    record::validate_keyed_tree(&parse_text(&text).expect("parses"), "hir")
        .expect("format 2 tree satisfies keyed schema");
}

#[test]
fn rational_header_lists_rational_v1_and_compact_rational_type() {
    let artifact = rational_artifact();
    let text = encode_format2_sexp(&artifact).expect("rational artifact encodes");
    assert!(text.contains("(requires (rational-v1))"));
    let parsed = parse_text(&text).expect("parses");
    let root = parse_root(&text);
    assert!(matches!(
        root.get(2),
        Some(Sexp::List(requires)) if requires.len() == 2
            && matches!(requires.first(), Some(Sexp::Symbol(head)) if head == "requires")
            && matches!(requires.get(1), Some(Sexp::List(tags))
                if matches!(tags.as_slice(), [Sexp::Symbol(tag)] if tag == "rational-v1"))
    ));
    let table = root_section(&root, "type-table");
    let types = list_items_for(table, "types");
    assert!(
        types
            .iter()
            .any(|node| matches!(node, Sexp::List(items) if matches!(items.as_slice(), [Sexp::Symbol(tag)] if tag == "rational"))),
        "rational type constructor must travel compactly"
    );
    assert!(find_node(&parsed, "float-text").is_some());
    assert!(find_node(&parsed, "big-int").is_some());
    record::validate_keyed_tree(&parsed, "hir").expect("valid keyed tree");
}

#[test]
fn representative_records_are_keyed_sorted_and_omit_defaults() {
    let artifact = sample_program_artifact();
    let text = encode_format2_sexp(&artifact).expect("sample artifact encodes");
    let parsed = parse_text(&text).expect("parses");
    record::validate_keyed_tree(&parsed, "hir").expect("valid keyed tree");
    let root = parse_root(&text);

    let source = root_section(&root, "source");
    assert_eq!(field_keys(source), vec!["content-hash", "path"]);
    let interners = root_section(&root, "interner");
    assert_eq!(field_keys(interners), vec!["symbols"]);

    let module = root_section(&root, "module");
    assert_eq!(field_keys(module), vec!["items"]);
    let item = &list_items_for(module, "items")[0];
    assert_eq!(field_keys(item), vec!["def", "id", "kind", "span"]);
    let function = field(item, "kind").expect("item kind");
    assert_eq!(
        field_keys(function),
        vec!["body", "name", "parameters", "ret-ty"]
    );
    let parameter = &list_items_for(function, "parameters")[0];
    assert_eq!(field_keys(parameter), vec!["def", "name", "span", "ty"]);
    let block = field(function, "body").expect("function body");
    assert_eq!(field_keys(block), vec!["span", "statements"]);
    let statements = list_items_for(block, "statements");
    assert_eq!(field_keys(&statements[0]), vec!["id", "kind", "span"]);

    let y_local = field(&statements[0], "kind").expect("local kind");
    assert_eq!(field_keys(y_local), vec!["def", "init", "name", "ty"]);
    let add = field(y_local, "init").expect("local init");
    assert_eq!(field_keys(add), vec!["id", "kind", "span", "ty"]);
    let binary = field(add, "kind").expect("add kind");
    assert!(matches!(
        binary,
        Sexp::List(items) if matches!(items.first(), Some(Sexp::Symbol(tag)) if tag == "binary")
            && matches!(items.get(1), Some(Sexp::Symbol(op)) if op == "add")
    ));

    let assert_statement_kind = field(&statements[1], "kind").expect("assert kind");
    assert!(matches!(
        assert_statement_kind,
        Sexp::List(items) if matches!(items.first(), Some(Sexp::Symbol(tag)) if tag == "expr")
    ));
    let assert_expr = &node_args(assert_statement_kind)[0];
    let assert_kind = field(assert_expr, "kind").expect("assert kind");
    assert_eq!(field_keys(assert_kind), vec!["condition", "message"]);
    let condition = field(assert_kind, "condition").expect("assert condition");
    let condition_kind = field(condition, "kind").expect("condition kind");
    assert!(matches!(
        condition_kind,
        Sexp::List(items) if matches!(items.first(), Some(Sexp::Symbol(tag)) if tag == "binary")
    ));
    assert!(find_node(&parsed, "string").is_some());

    let z_local = field(&statements[2], "kind").expect("z local kind");
    assert_eq!(field_keys(z_local), vec!["def", "init", "name", "ty"]);
    let conversion = field(z_local, "init").expect("conversion init");
    let conversion_kind = field(conversion, "kind").expect("conversion kind");
    assert_eq!(
        field_keys(conversion_kind),
        vec!["implicit", "params", "recovery", "source", "target"]
    );
    let store = field(conversion_kind, "implicit").expect("store record");
    assert_eq!(
        field_keys(store),
        vec!["inferred-from", "inferred-text", "kind", "slot"]
    );
    let recovery = field(conversion_kind, "recovery").expect("recovery expression");
    let recovery_kind = field(recovery, "kind").expect("recovery kind");
    assert!(matches!(
        recovery_kind,
        Sexp::List(items) if matches!(items.first(), Some(Sexp::Symbol(tag)) if tag == "literal")
    ));
    let widen = field(conversion_kind, "source").expect("widen source");
    let widen_kind = field(widen, "kind").expect("widen kind");
    assert_eq!(field_keys(widen_kind), vec!["from", "operand", "to"]);
    let call = field(widen_kind, "operand").expect("call operand");
    let call_kind = field(call, "kind").expect("call kind");
    assert_eq!(
        field_keys(call_kind),
        vec!["arguments", "callee", "type-args"]
    );
    let argument = &list_items_for(call_kind, "arguments")[0];
    assert_eq!(
        field_keys(argument),
        vec!["expr", "marker", "name", "span", "spread"]
    );
    assert!(find_node(&parsed, "int-text").is_some());
    assert!(find_node(&parsed, "float-text").is_some());

    let return_kind = field(&statements[3], "kind").expect("return kind");
    assert_eq!(field_keys(return_kind), vec!["value"]);
    assert!(find_node(&parsed, "path").is_some());
}

#[test]
fn defaults_and_false_flags_are_omitted_and_true_flags_are_named() {
    let mut artifact = base_artifact();
    artifact.source_identity = SourceIdentity {
        content_hash: String::new(),
        relative_path: String::new(),
    };
    let function_def = DefId(USER_DEF_ID_BASE + 20);
    let block = HirBlock::simple(
        vec![HirStatement {
            id: HirId(1),
            kind: HirStatementKind::Return(None),
            span: Span::new(0, 2),
        }],
        None,
        Span::new(0, 3),
    );
    artifact.hir.items.push(HirItem {
        id: HirId(0),
        def_id: function_def,
        annotations: Vec::new(),
        kind: HirItemKind::Function(Box::new(HirFunction {
            name: Symbol(0),
            type_params: Vec::new(),
            params: Vec::new(),
            cli_args: None,
            ret_ty: None,
            err_ty: None,
            body: Some(block),
            posture: CallablePosture::SyncFinite,
            is_async: false,
            is_generator: false,
            is_capturing: false,
            is_pure: false,
            is_readonly: false,
            is_static: false,
            is_arena: false,
            is_kernel: false,
            test: None,
            field_walk_template: false,
            field_walk_instance: false,
        })),
        span: Span::new(0, 4),
    });
    let text = encode_format2_sexp(&artifact).expect("minimal function encodes");
    let root = parse_root(&text);
    let source = root_section(&root, "source");
    assert_eq!(field_keys(source), [] as [&str; 0]);
    let module = root_section(&root, "module");
    assert_eq!(field_keys(module), vec!["items"]);
    let item = &list_items_for(module, "items")[0];
    let function = field(item, "kind").expect("function kind");
    assert_eq!(field_keys(function), vec!["body", "name"]);
    let body = field(function, "body").expect("body");
    assert_eq!(field_keys(body), vec!["span", "statements"]);
    let statement = &list_items_for(body, "statements")[0];
    let return_kind = field(statement, "kind").expect("return kind");
    assert_eq!(field_keys(return_kind), [] as [&str; 0]);
    assert!(text.contains("(return)"));

    artifact.hir.items[0].kind = HirItemKind::Function(Box::new(HirFunction {
        name: Symbol(0),
        type_params: Vec::new(),
        params: Vec::new(),
        cli_args: None,
        ret_ty: None,
        err_ty: None,
        body: Some(HirBlock::simple(Vec::new(), None, Span::new(0, 0))),
        posture: CallablePosture::AsyncFinite,
        is_async: true,
        is_generator: true,
        is_capturing: true,
        is_pure: true,
        is_readonly: true,
        is_static: true,
        is_arena: true,
        is_kernel: true,
        test: None,
        field_walk_template: true,
        field_walk_instance: true,
    }));
    let text = encode_format2_sexp(&artifact).expect("flagged function encodes");
    let root = parse_root(&text);
    let module = root_section(&root, "module");
    let item = &list_items_for(module, "items")[0];
    let function = field(item, "kind").expect("function kind");
    let keys = field_keys(function);
    assert!(sorted_unique(&keys));
    for key in [
        "field-walk-instance",
        "field-walk-template",
        "is-arena",
        "is-async",
        "is-capturing",
        "is-generator",
        "is-kernel",
        "is-pure",
        "is-readonly",
        "is-static",
        "posture",
    ] {
        assert!(keys.contains(&key), "missing expanded field {key}");
    }
    assert!(matches!(
        field(function, "posture"),
        Some(Sexp::Symbol(posture)) if posture == "async-finite"
    ));
}

#[test]
fn type_table_tri_state_provenance_is_encoded_without_silent_drops() {
    let artifact = base_artifact();
    let text = encode_format2_sexp(&artifact).expect("base artifact encodes");
    let root = parse_root(&text);
    let table = root_section(&root, "type-table");
    assert!(matches!(
        field(table, "authored-over-128-int"),
        Some(Sexp::Nil)
    ));
    assert!(field(table, "authored-wide-int").is_none());

    let mut known_none = base_artifact();
    known_none.authored_wide_int = Some(AuthoredWideIntWire { first: None });
    let text = encode_format2_sexp(&known_none).expect("known-none wide int encodes");
    let root = parse_root(&text);
    let table = root_section(&root, "type-table");
    assert!(matches!(field(table, "authored-wide-int"), Some(Sexp::Nil)));
    assert!(matches!(
        field(table, "authored-over-128-int"),
        Some(Sexp::Nil)
    ));

    let mut widths = base_artifact();
    widths.types = widths
        .types
        .clone()
        .with_authored_over_128_int(Some(NumericWidth::SignedBits(256)));
    widths.authored_wide_int = Some(AuthoredWideIntWire {
        first: Some(NumericWidth::UnsignedBits(256)),
    });
    let text = encode_format2_sexp(&widths).expect("width provenance encodes");
    let root = parse_root(&text);
    let table = root_section(&root, "type-table");
    assert!(matches!(
        field(table, "authored-over-128-int"),
        Some(Sexp::List(items)) if matches!(
            items.as_slice(),
            [Sexp::Symbol(tag), Sexp::Uint(256)] if tag == "signed-bits"
        )
    ));
    assert!(matches!(
        field(table, "authored-wide-int"),
        Some(Sexp::List(items)) if matches!(
            items.as_slice(),
            [Sexp::Symbol(tag), Sexp::Uint(256)] if tag == "unsigned-bits"
        )
    ));
}

#[test]
fn repeated_serialization_is_byte_identical() {
    let plain = sample_program_artifact();
    let first = encode_format2_sexp(&plain).expect("encodes");
    assert_eq!(first, encode_format2_sexp(&plain).expect("encodes again"));
    assert_eq!(
        first,
        encode_format2_sexp(&plain).expect("encodes third time")
    );

    let rational = rational_artifact();
    let rational_text = encode_format2_sexp(&rational).expect("encodes");
    assert_eq!(
        rational_text,
        encode_format2_sexp(&rational).expect("encodes again")
    );
}

#[test]
fn no_meta_nodes_are_emitted_or_accepted() {
    let artifact = sample_program_artifact();
    let text = encode_format2_sexp(&artifact).expect("encodes");
    assert!(!text.contains("(meta"));

    let with_meta =
        parse_text("(hir (format 2 0) (requires ()) (meta (x #true)))").expect("parses");
    let error = record::validate_keyed_tree(&with_meta, "hir").expect_err("meta rejected");
    assert!(matches!(
        error,
        HirArtifactError::MalformedSnapshot {
            kind: "format2",
            ..
        }
    ));
    let message = error.to_string();
    assert!(
        message.contains("meta"),
        "error should name meta: {message}"
    );
    assert!(
        message.contains("hir"),
        "error should carry path: {message}"
    );

    let nested_meta = parse_text(
        "(hir (format 2 0) (requires ()) (module (items ((item (def (def user 1)) (id 0) (kind (function (name \"f\") (meta (x #true)))) (span (span 0 1)))))) )",
    )
    .expect("parses");
    let error = record::validate_keyed_tree(&nested_meta, "hir").expect_err("nested meta rejected");
    assert!(error.to_string().contains("meta"));

    let builder = RecordBuilder::new("meta", "hir/nested");
    assert!(builder.is_err());
}

#[test]
fn unsupported_shapes_return_path_qualified_errors() {
    let mut artifact = sample_program_artifact();
    let HirItemKind::Function(function) = &mut artifact.hir.items[0].kind else {
        panic!("sample fixture carries a function");
    };
    let block = function.body.as_mut().expect("body");
    block.statements[0].kind = HirStatementKind::Break(None);
    let error = encode_format2_sexp(&artifact).expect_err("break rejected");
    assert!(matches!(
        error,
        HirArtifactError::MalformedSnapshot {
            kind: "format2",
            ..
        }
    ));
    let message = error.to_string();
    assert!(message.contains("hir/module/items[0]"), "{message}");
    assert!(message.contains("statements[0]/kind"), "{message}");
    assert!(message.contains("break"), "{message}");

    let mut artifact = sample_program_artifact();
    let HirItemKind::Function(function) = &mut artifact.hir.items[0].kind else {
        panic!("sample fixture carries a function");
    };
    let block = function.body.as_mut().expect("body");
    let inner = path_expr(90, DefId(USER_DEF_ID_BASE + 1), None, Span::new(2, 3));
    block.statements[0].kind = HirStatementKind::Expr(expression(
        91,
        HirExpressionKind::Unary(radix_hir::HirUnOp::Neg, Box::new(inner)),
        None,
        Span::new(2, 3),
    ));
    let message = encode_format2_sexp(&artifact)
        .expect_err("unary rejected")
        .to_string();
    assert!(message.contains("hir/module/items[0]"), "{message}");
    assert!(
        message.contains("statements[0]/kind/expr/kind"),
        "{message}"
    );
    assert!(message.contains("unary"), "{message}");
    assert!(message.contains("unsupported expression kind"), "{message}");

    let mut artifact = base_artifact();
    artifact.hir.items.push(HirItem {
        id: HirId(0),
        def_id: DefId(USER_DEF_ID_BASE + 30),
        annotations: Vec::new(),
        kind: HirItemKind::Import(HirImport {
            path: Symbol(0),
            visibility: radix_syntax::Visibility::Private,
            items: Vec::new(),
            selective: false,
            target: None,
        }),
        span: Span::new(0, 1),
    });
    let message = encode_format2_sexp(&artifact)
        .expect_err("import rejected")
        .to_string();
    assert!(message.contains("hir/module/items[0]/kind"), "{message}");
    assert!(
        message.contains("unsupported item kind `import`"),
        "{message}"
    );

    let mut artifact = base_artifact();
    artifact.portable_policy = "test".to_owned();
    let message = encode_format2_sexp(&artifact)
        .expect_err("portable policy rejected")
        .to_string();
    assert!(
        message.contains("hir/artifact/portable_policy"),
        "{message}"
    );

    let mut artifact = rational_artifact();
    let HirItemKind::Function(function) = &mut artifact.hir.items[0].kind else {
        panic!("rational fixture carries a function");
    };
    function.type_params.push(radix_hir::HirTypeParam {
        def_id: DefId(USER_DEF_ID_BASE + 40),
        kind: GenericParamKind::Type,
        name: Symbol(1),
        span: Span::new(0, 1),
        constraint: radix_hir::HirTypeParamConstraint::Any,
        default: None,
        domain: None,
    });
    let message = encode_format2_sexp(&artifact)
        .expect_err("generic parameters rejected")
        .to_string();
    assert!(
        message.contains("hir/module/items[0]/kind/function/type-params"),
        "{message}"
    );

    let positional = parse_text("(source \"abc\" \"test.faber\")").expect("parses");
    let error = record::validate_record_node("source", &positional, "hir/source")
        .expect_err("positional record rejected");
    let message = error.to_string();
    assert!(message.contains("hir/source"), "{message}");
    assert!(message.contains("(key value)"), "{message}");
    assert!(message.contains("positional"), "{message}");
}

#[test]
fn side_table_records_encode_with_sorted_keys_and_omitted_defaults() {
    let mut artifact = base_artifact();
    let user = DefId(USER_DEF_ID_BASE + 1);
    let other = DefId(USER_DEF_ID_BASE + 2);
    artifact
        .resolver
        .conversion_rows
        .push(crate::artifact::ConversionRowSnapshot {
            source: TypeId(0),
            destination: TypeId(1),
            fn_def_id: Some(user),
            span: Span::new(2, 3),
            builtin: false,
        });
    artifact.resolved_generic_calls.push(ResolvedGenericCall {
        call_span: Span::new(4, 5),
        call_id: Some(HirId(6)),
        callee: Some(user),
        bindings: vec![ResolvedGenericBinding {
            name: Symbol(1),
            source: GenericBindingSource::Explicit,
            witness: GenericWitness::Type(TypeId(0)),
        }],
    });
    artifact.function_facts = FunctionFactTableWire {
        entries: vec![(
            user,
            FunctionFactWire {
                has_direct_failure: true,
                may_fail: false,
                is_async: false,
                is_generator: false,
                requires_await: false,
                call_edges: vec![other],
                captures: vec![CaptureFactWire {
                    def_id: other,
                    mode: CaptureModeWire::Mutate,
                }],
                param_modes: vec![(other, SemanticParamMode::MutRef)],
                err_ty: Some(TypeId(0)),
            },
        )],
        entry: Some(FunctionFactWire {
            has_direct_failure: false,
            may_fail: false,
            is_async: false,
            is_generator: false,
            requires_await: false,
            call_edges: Vec::new(),
            captures: Vec::new(),
            param_modes: Vec::new(),
            err_ty: None,
        }),
    };
    artifact.capability_provenance = FunctionProvenanceTableWire {
        functions: vec![FunctionProvenanceWire {
            function: user,
            returned_borrow: ReturnedBorrowWire::Parameter(other),
            required_regions: vec![RegionRelationshipWire {
                from: user,
                to: other,
            }],
            last_uses: vec![LastUseWire {
                borrower: other,
                site: HirId(7),
            }],
        }],
    };
    artifact.resolved_uses = vec![
        ResolvedUseWire {
            key: ResolvedUseKeyWire::Local(user),
            kind: ResolvedUseKindWire::Path,
            enclosing: Some(other),
            local: Some(user),
        },
        ResolvedUseWire {
            key: ResolvedUseKeyWire::Portable("portable".to_owned()),
            kind: ResolvedUseKindWire::Call,
            enclosing: None,
            local: None,
        },
    ];
    artifact.gpu_builtins = vec![(user, GpuBuiltinWire::GlobalInvocationX)];
    artifact.kernel_eligibility = KernelEligibilityWire {
        functions: vec![(
            user,
            FunctionEligibilityWire {
                status: EligibilityStatusWire::Rejected,
                reasons: vec![
                    EligibilityReasonWire::Legality(EligibilityDiagnosticWire {
                        code: "E1916".to_owned(),
                        issue: Some("width".to_owned()),
                        span: Span::new(1, 2),
                        args: vec![("family".to_owned(), "signed".to_owned())],
                    }),
                    EligibilityReasonWire::OutsideSupportedSubset(Span::new(3, 4)),
                ],
                dependencies: vec![other],
            },
        )],
    };
    artifact.callable_discipline = vec![CallableDisciplineWire {
        key: CallableDisciplineKeyWire::Function(user),
        authored_pure: true,
        authored_static: false,
        settled_pure: true,
        settled_static: false,
    }];
    artifact.display_tokens.true_ = "verum".to_owned();
    artifact.analysis_stamp = 7;

    let text = encode_format2_sexp(&artifact).expect("side tables encode");
    let parsed = parse_text(&text).expect("parses");
    record::validate_keyed_tree(&parsed, "hir").expect("valid keyed tree");
    let root = parse_root(&text);

    let resolver = root_section(&root, "resolver");
    let conv = &list_items_for(resolver, "conversions")[0];
    assert_eq!(
        field_keys(conv),
        vec!["destination", "fn", "source", "span"]
    );

    let generic = root_section(&root, "resolved-generic-calls");
    let call = &list_items_for(generic, "calls")[0];
    assert_eq!(
        field_keys(call),
        vec!["bindings", "call-id", "callee", "span"]
    );
    let binding = &list_items_for(call, "bindings")[0];
    assert_eq!(field_keys(binding), vec!["name", "source", "witness"]);
    assert!(matches!(
        field(binding, "witness"),
        Some(Sexp::List(items)) if matches!(items.as_slice(), [Sexp::Symbol(tag), Sexp::Uint(0)] if tag == "type")
    ));

    let facts = root_section(&root, "function-facts");
    assert_eq!(field_keys(facts), vec!["entries", "entry"]);
    let entry = &list_items_for(facts, "entries")[0];
    assert_eq!(field_keys(entry), vec!["def", "fact"]);
    let fact = field(entry, "fact").expect("fact");
    assert_eq!(
        field_keys(fact),
        vec![
            "calls",
            "captures",
            "direct-failure",
            "err-ty",
            "parameters"
        ]
    );
    let capture = &list_items_for(fact, "captures")[0];
    assert_eq!(field_keys(capture), vec!["def", "mode"]);
    let parameter = &list_items_for(fact, "parameters")[0];
    assert_eq!(field_keys(parameter), vec!["def", "mode"]);

    let provenance = root_section(&root, "provenance");
    let row = &list_items_for(provenance, "functions")[0];
    assert_eq!(
        field_keys(row),
        vec!["function", "last-uses", "regions", "returned-borrow"]
    );
    let region = &list_items_for(row, "regions")[0];
    assert_eq!(field_keys(region), vec!["from", "to"]);
    let last_use = &list_items_for(row, "last-uses")[0];
    assert_eq!(field_keys(last_use), vec!["borrower", "site"]);
    assert!(matches!(
        field(row, "returned-borrow"),
        Some(Sexp::List(items)) if matches!(items.first(), Some(Sexp::Symbol(tag)) if tag == "borrow-parameter")
    ));

    let resolved_uses_section = root_section(&root, "resolved-uses");
    let local_use = &list_items_for(resolved_uses_section, "uses")[0];
    assert_eq!(
        field_keys(local_use),
        vec!["enclosing", "key", "kind", "local"]
    );
    let portable_use = &list_items_for(resolved_uses_section, "uses")[1];
    assert_eq!(field_keys(portable_use), vec!["key", "kind"]);

    let eligibility = root_section(&root, "kernel-eligibility");
    let elig = &list_items_for(eligibility, "functions")[0];
    assert_eq!(
        field_keys(elig),
        vec!["def", "dependencies", "reasons", "status"]
    );
    let reasons = list_items_for(elig, "reasons");
    assert!(matches!(
        reasons[0],
        Sexp::List(ref items)
            if matches!(items.first(), Some(Sexp::Symbol(tag)) if tag == "legality")
    ));
    let diag = &node_args(&reasons[0])[0];
    assert_eq!(field_keys(diag), vec!["args", "code", "issue", "span"]);
    assert!(matches!(
        list_items_for(diag, "args")[0],
        Sexp::List(ref items)
            if matches!(items.as_slice(), [Sexp::Symbol(tag), Sexp::Str(_), Sexp::Str(_)] if tag == "arg")
    ));

    let discipline = root_section(&root, "callable-discipline");
    let row = &list_items_for(discipline, "rows")[0];
    assert_eq!(
        field_keys(row),
        vec!["authored-pure", "key", "settled-pure"]
    );

    let display = root_section(&root, "display-tokens");
    assert_eq!(field_keys(display), vec!["true"]);

    let stamp = root_section(&root, "analysis-stamp");
    assert_eq!(field_keys(stamp), vec!["value"]);
    assert!(matches!(field(stamp, "value"), Some(Sexp::Uint(7))));

    let gpu = root_section(&root, "gpu-builtins");
    let builtin = &list_items_for(gpu, "builtins")[0];
    assert_eq!(field_keys(builtin), vec!["def", "name"]);
}

#[test]
fn presentation_trivia_and_explicit_entry_encode_and_reject_unsupported_tables() {
    let mut artifact = base_artifact();
    artifact.presentation = HirPresentation::empty();
    artifact.presentation.trivia.entry = HirEntryPresentation::Explicit {
        start_anchor: Some(HirSourceAnchorId(9)),
    };
    artifact.presentation.trivia.program_end = HirModuleEnd {
        id: HirSourceAnchorId(2),
        span: Span::new(0, 10),
    };
    artifact.presentation.trivia.owners.push(HirTriviaOwner {
        id: HirSourceAnchorId(1),
        kind: HirTriviaOwnerKind::UnionSharedField { ordinal: 3 },
        semantic: Some(HirOwnerRef::Def(DefId(USER_DEF_ID_BASE + 2))),
    });
    artifact
        .presentation
        .trivia
        .attachments
        .push(HirTriviaAttachment {
            anchor: HirSourceAnchorId(1),
            leading: vec![
                HirTrivia::CommentLine {
                    text: Symbol(1),
                    span: Span::new(0, 3),
                },
                HirTrivia::Newline {
                    span: Span::new(3, 4),
                },
            ],
        });

    let text = encode_format2_sexp(&artifact).expect("presentation encodes");
    let parsed = parse_text(&text).expect("parses");
    record::validate_keyed_tree(&parsed, "hir").expect("valid keyed tree");
    let root = parse_root(&text);
    let presentation = root_section(&root, "presentation");
    let trivia = field(presentation, "trivia").expect("trivia record");
    assert!(matches!(
        field(trivia, "entry"),
        Some(Sexp::List(items)) if matches!(items.as_slice(), [Sexp::Symbol(tag), Sexp::Uint(9)] if tag == "explicit")
    ));
    let owner = &list_items_for(trivia, "owners")[0];
    assert!(matches!(
        field(owner, "kind"),
        Some(Sexp::List(items)) if matches!(items.as_slice(), [Sexp::Symbol(tag), Sexp::Uint(3)] if tag == "union-shared-field")
    ));
    let attachment = &list_items_for(trivia, "attachments")[0];
    let leading = list_items_for(attachment, "leading");
    assert!(matches!(
        leading[0],
        Sexp::List(ref items) if matches!(items.first(), Some(Sexp::Symbol(tag)) if tag == "comment")
    ));
    assert!(matches!(
        leading[1],
        Sexp::List(ref items) if matches!(items.first(), Some(Sexp::Symbol(tag)) if tag == "newline")
    ));

    let mut unsupported = base_artifact();
    unsupported
        .presentation
        .exprs
        .marks
        .push(HirExprMark::GuardIf(HirId(1)));
    let message = encode_format2_sexp(&unsupported)
        .expect_err("expr marks rejected")
        .to_string();
    assert!(
        message.contains("hir/presentation/exprs/marks"),
        "{message}"
    );

    let mut unsupported = base_artifact();
    unsupported.resolver.used_namespaces.push(Symbol(1));
    let message = encode_format2_sexp(&unsupported)
        .expect_err("used namespaces rejected")
        .to_string();
    assert!(
        message.contains("hir/resolver/used-namespaces"),
        "{message}"
    );
}

#[test]
fn space_map_is_refused_by_format_two_until_supported() {
    let mut symbols = Interner::new();
    let point = symbols.intern("p");
    let source = expression(
        2,
        HirExpressionKind::Path(DefId(USER_DEF_ID_BASE + 1)),
        None,
        Span::default(),
    );
    let map = expression(
        1,
        HirExpressionKind::MapFields {
            source: Box::new(source),
            binder: DefId(USER_DEF_ID_BASE + 2),
            binder_name: point,
            additional: vec![],
            name_binding: None,
            coordinates: vec![],
            space_map: true,
            conversion: None,
            authored_body: Box::new(HirBlock::simple(vec![], None, Span::default())),
            steps: vec![],
        },
        None,
        Span::default(),
    );
    let error = super::expr::encode_expression(&map, &symbols, "test")
        .expect_err("format 2 must refuse unsupported space maps");
    assert!(format!("{error:?}").contains("space-map"), "{error:?}");
}

#[test]
fn format2_encodes_reverse_membership_ops_preserving_order() {
    let symbols = Interner::new();
    for (op, expected) in [
        (radix_hir::HirBinOp::Contains, "contains"),
        (radix_hir::HirBinOp::NotContains, "not-contains"),
    ] {
        let lhs = expression(
            2,
            HirExpressionKind::Path(DefId(USER_DEF_ID_BASE + 1)),
            None,
            Span::new(0, 2),
        );
        let rhs = expression(
            3,
            HirExpressionKind::Path(DefId(USER_DEF_ID_BASE + 2)),
            None,
            Span::new(5, 6),
        );
        let bin = expression(
            1,
            HirExpressionKind::Binary(op, Box::new(lhs), Box::new(rhs)),
            None,
            Span::new(0, 6),
        );
        let encoded = super::expr::encode_expression(&bin, &symbols, "test")
            .expect("format 2 must encode reverse membership");
        let text = encoded.to_string_compact();
        assert!(text.contains(expected), "{expected} missing in {text}");
    }
}
