use crate::SwiftCodegen;
use radix_codegen_shared::Codegen;
use radix_hir::{
    DefId, HirBlock, HirCatch, HirConversionTarget, HirEnum, HirExpression, HirExpressionKind,
    HirId, HirItem, HirItemKind, HirLiteral, HirModule, HirStatement, HirStatementKind, HirVariant,
    HirVariantField,
};
use radix_lexer::{Interner, Span};
use radix_types::{Primitive, Type, TypeTable};

#[test]
fn text_integer_faults_reach_used_direct_and_union_handlers() {
    let mut types = TypeTable::new();
    let text = types.primitive(Primitive::String);
    let integer = types.primitive(Primitive::Int);
    let fault = types.intern(Type::Enum(DefId(10)));
    let other = types.intern(Type::Enum(DefId(20)));
    let union = types.intern(Type::Union(vec![fault, other]));
    let mut names = Interner::new();
    let fault_name = names.intern("ConversioFault");
    let failed = names.intern("Failed");
    let range = names.intern("OutOfRange");
    let from = names.intern("from");
    let to = names.intern("to");
    let other_name = names.intern("OtherFault");
    let other_variant = names.intern("Other");
    let err = names.intern("err");
    let bad = names.intern("not a number");
    let large = names.intern("99999999999999999999");
    let span = Span::default();
    let variant = |id, name| HirVariant {
        def_id: DefId(id),
        name,
        fields: vec![
            HirVariantField {
                name: from,
                ty: text,
                span,
            },
            HirVariantField {
                name: to,
                ty: text,
                span,
            },
        ],
        span,
    };
    let item = |id, name, variants| HirItem {
        id: HirId(id),
        def_id: DefId(id),
        annotations: vec![],
        kind: HirItemKind::Enum(HirEnum {
            name,
            type_params: vec![],
            commune_fields: vec![],
            variants,
        }),
        span,
    };
    let mut statements = vec![];
    for (i, channel) in [fault, union].into_iter().enumerate() {
        for (j, input) in [bad, large].into_iter().enumerate() {
            let id = 100 + (i * 2 + j) as u32 * 10;
            let source = HirExpression {
                id: HirId(id),
                kind: HirExpressionKind::Literal(HirLiteral::String(input)),
                ty: Some(text),
                span,
            };
            let conversion = HirExpression {
                id: HirId(id + 1),
                kind: HirExpressionKind::Conversion {
                    source: Box::new(source),
                    target: HirConversionTarget::Type(integer),
                    params: vec![],
                    recovery: None,
                    route: None,
                    implicit: None,
                },
                ty: Some(integer),
                span,
            };
            let body = HirBlock::simple(
                vec![HirStatement {
                    id: HirId(id + 2),
                    kind: HirStatementKind::Expr(conversion),
                    span,
                }],
                None,
                span,
            );
            let catch = HirCatch {
                binding_def_id: DefId(id + 3),
                binding_name: err,
                binding_ty: Some(channel),
                body: HirBlock::simple(
                    vec![HirStatement {
                        id: HirId(id + 4),
                        kind: HirStatementKind::Expr(HirExpression {
                            id: HirId(id + 5),
                            kind: HirExpressionKind::Path(DefId(id + 3)),
                            ty: Some(channel),
                            span,
                        }),
                        span,
                    }],
                    None,
                    span,
                ),
                span,
            };
            statements.push(HirStatement {
                id: HirId(id + 6),
                kind: HirStatementKind::Expr(HirExpression {
                    id: HirId(id + 7),
                    kind: HirExpressionKind::Handled {
                        body,
                        catch: Box::new(catch),
                    },
                    ty: None,
                    span,
                }),
                span,
            });
        }
    }
    let hir = HirModule {
        items: vec![
            item(
                10,
                fault_name,
                vec![variant(11, failed), variant(12, range)],
            ),
            item(
                20,
                other_name,
                vec![HirVariant {
                    def_id: DefId(21),
                    name: other_variant,
                    fields: vec![],
                    span,
                }],
            ),
        ],
        entry: Some(HirBlock::simple(statements, None, span)),
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    let codegen = SwiftCodegen::new(&hir, &types, &names);
    let output = codegen.generate(&hir, &types, &names).unwrap().code;
    assert!(output.contains("enum ConversioFault: Error"), "{output}");
    assert_eq!(
        output
            .matches("throw ConversioFault.Failed(from: \"text\", to: \"integer\")")
            .count(),
        4,
        "{output}"
    );
    assert_eq!(
        output
            .matches("throw ConversioFault.OutOfRange(from: \"text\", to: \"integer\")")
            .count(),
        4,
        "{output}"
    );
    assert!(
        output.contains("let l_err = error as! ConversioFault"),
        "{output}"
    );
    assert!(output.contains("as? ConversioFault"), "{output}");
    assert!(
        !output.contains("throw FaberRuntimeError.error(\"text to integer"),
        "{output}"
    );
}
