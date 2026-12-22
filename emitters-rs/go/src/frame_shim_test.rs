use crate::GoCodegen;
use radix_codegen_shared::Codegen;
use radix_hir::{
    DefId, HirBlock, HirEnum, HirExpression, HirExpressionKind, HirField, HirId, HirItem,
    HirItemKind, HirLiteral, HirModule, HirStatement, HirStatementKind, HirStruct, HirTypeParam,
    HirTypeParamConstraint, HirVariant,
};
use radix_lexer::{Interner, Span};
use radix_syntax::GenericParamKind;
use radix_types::{Primitive, Type, TypeTable};

fn span() -> Span {
    Span::new(0, 1)
}

/// Build the compiler-injected frame items (`status`, `scrinium`, `sermo`,
/// `meus`, `tuus`) the way `radix::builtins::frame_types` injects them,
/// plus an entry that opens a `runtime:echo` conversation and materializes
/// it as text.
#[allow(clippy::too_many_lines)]
fn frame_program(interner: &mut Interner, types: &mut TypeTable) -> (HirModule, DefId, DefId) {
    let status_def = DefId(1);
    let scrinium_def = DefId(2);
    let sermo_def = DefId(3);
    let meus_def = DefId(4);
    let tuus_def = DefId(5);

    let status_ty = types.intern(Type::Enum(status_def));
    let sermo_ty = types.intern(Type::Struct(sermo_def));

    let payload_param = interner.intern("T");
    let text = types.primitive(Primitive::String);
    let number = types.primitive(Primitive::Int);
    let nihil = types.primitive(Primitive::None);
    let value = types.primitive(Primitive::Value);
    let textus_or_nihil = types.intern(Type::Union(vec![text, nihil]));
    let valor_or_nihil = types.intern(Type::Union(vec![value, nihil]));

    let status_item = HirItem {
        annotations: Vec::new(),
        id: HirId(0),
        def_id: status_def,
        kind: HirItemKind::Enum(HirEnum {
            name: interner.intern("status"),
            type_params: Vec::new(),
            commune_fields: Vec::new(),
            variants: ["request", "item", "byte", "bulk", "done", "error", "cancel"]
                .into_iter()
                .zip(100..)
                .map(|(name, def_id)| HirVariant {
                    def_id: DefId(def_id),
                    name: interner.intern(name),
                    fields: Vec::new(),
                    span: span(),
                })
                .collect(),
        }),
        span: span(),
    };

    let scrinium_fields = [
        ("id", text, true),
        ("parent_id", textus_or_nihil, true),
        ("call", text, true),
        ("status", status_ty, false),
        ("data", types.intern(Type::Param(payload_param)), false),
        ("created_ms", number, true),
        ("from", textus_or_nihil, true),
        ("trace", valor_or_nihil, true),
    ];
    let scrinium_item = HirItem {
        annotations: Vec::new(),
        id: HirId(0),
        def_id: scrinium_def,
        kind: HirItemKind::Struct(HirStruct {
            name: interner.intern("scrinium"),
            type_params: vec![HirTypeParam {
                domain: None,
                def_id: DefId(200),
                kind: GenericParamKind::Type,
                name: payload_param,
                span: span(),
                constraint: HirTypeParamConstraint::Any,
                default: None,
            }],
            fields: scrinium_fields
                .into_iter()
                .map(|(name, ty, sponte)| HirField {
                    def_id: DefId(300),
                    name: interner.intern(name),
                    ty,
                    sponte,
                    modifier: None,
                    annotations: Vec::new(),
                    init: None,
                    span: span(),
                })
                .collect(),
            methods: Vec::new(),
            implements: Vec::new(),
        }),
        span: span(),
    };

    let mut bare_view = |name: &str, def_id: DefId| HirItem {
        annotations: Vec::new(),
        id: HirId(0),
        def_id,
        kind: HirItemKind::Struct(HirStruct {
            name: interner.intern(name),
            type_params: vec![HirTypeParam {
                domain: None,
                def_id: DefId(200),
                kind: GenericParamKind::Type,
                name: payload_param,
                span: span(),
                constraint: HirTypeParamConstraint::Any,
                default: None,
            }],
            fields: Vec::new(),
            methods: Vec::new(),
            implements: Vec::new(),
        }),
        span: span(),
    };

    let items = vec![
        status_item,
        scrinium_item,
        bare_view("sermo", sermo_def),
        bare_view("meus", meus_def),
        bare_view("tuus", tuus_def),
    ];

    let opener = HirExpression {
        id: HirId(10),
        kind: HirExpressionKind::Literal(HirLiteral::String(interner.intern("salve, munde"))),
        ty: Some(text),
        span: span(),
    };
    let ad_expr = HirExpression {
        id: HirId(11),
        kind: HirExpressionKind::Route {
            route: interner.intern("runtime:echo"),
            opener: Some(Box::new(opener)),
        },
        ty: Some(sermo_ty),
        span: span(),
    };
    let conversion = HirExpression {
        id: HirId(12),
        kind: HirExpressionKind::Conversion {
            route: None,
            source: Box::new(ad_expr),
            target: radix_hir::HirConversionTarget::Type(text),
            params: Vec::new(),
            recovery: None,
            implicit: None,
        },
        ty: Some(text),
        span: span(),
    };
    let stmt = HirStatement {
        id: HirId(13),
        kind: HirStatementKind::Expr(conversion),
        span: span(),
    };
    let hir = HirModule {
        items,
        entry: Some(HirBlock::simple(vec![stmt], None, span())),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    (hir, status_def, scrinium_def)
}

/// U3: the injected `status`/`scrinium`/`sermo`/`meus`/`tuus` items must
/// not be emitted as ordinary Go structs/enums - the Go runtime package
/// declares those types (`rt.SermoStatus`, `rt.SermoScrinium`, ...), and a
/// duplicate declaration breaks `go build`.
#[test]
fn injected_frame_items_do_not_duplicate_runtime_types() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let (hir, _, _) = frame_program(&mut interner, &mut types);

    let output = GoCodegen::new(&hir, &types, &interner)
        .generate(&hir, &types, &interner)
        .expect("Go frame emission");
    let code = &output.code;

    assert!(!code.contains("type status"), "{code}");
    assert!(!code.contains("type scrinium"), "{code}");
    assert!(!code.contains("isstatus"), "{code}");
    assert!(code.contains("\"faber/rt\""), "{code}");
    assert!(code.contains("rt.SermoOpen(\"runtime:echo\")"), "{code}");
    assert!(code.contains("rt.SermoReadText"), "{code}");
    assert!(code.contains("func main()"), "{code}");
}

/// T1-G9: a program that opens conversations but serves no `@ ad` handler
/// carries no conversation runtime, no route table and no `init`: the router
/// (static tier, builtins, host hook, fail closed) lives in the runtime, which
/// treats a missing table as an empty static tier.
#[test]
fn program_without_handlers_emits_no_route_table_or_runtime_body() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let (hir, _, _) = frame_program(&mut interner, &mut types);

    let code = GoCodegen::new(&hir, &types, &interner)
        .generate(&hir, &types, &interner)
        .expect("Go frame emission")
        .code;

    assert!(!code.contains("radix"), "{code}");
    assert!(!code.contains("func init()"), "{code}");
    for std_import in ["\"sync\"", "\"reflect\"", "\"runtime\"", "\"strconv\""] {
        assert!(
            !code.contains(std_import),
            "{std_import} is runtime-owned:\n{code}"
        );
    }
}
