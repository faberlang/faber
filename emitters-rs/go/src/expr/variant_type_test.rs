//! Enum variant tests use concrete Go types, preserving definition identity
//! and evaluating the tested expression once for either polarity.

use super::*;
use radix_hir::{
    DefId, HirEnum, HirId, HirItem, HirItemKind, HirModule, HirVariant, HirVariantField,
};
use radix_lexer::{Interner, Span};
use radix_types::TypeId;

const FORMA: DefId = DefId(1);
const NUMERUS: DefId = DefId(2);
const TEXTUS: DefId = DefId(3);
const ALIA: DefId = DefId(4);
const ALIA_NUMERUS: DefId = DefId(5);
const SUBJECT: DefId = DefId(10);
const NEXT: DefId = DefId(11);
const OTHER_SUBJECT: DefId = DefId(12);

fn span() -> Span {
    Span::new(0, 1)
}

fn expr(kind: HirExpressionKind, ty: Option<TypeId>) -> HirExpression {
    HirExpression {
        id: HirId(1),
        kind,
        ty,
        span: span(),
    }
}

struct Fixture {
    interner: Interner,
    types: TypeTable,
    hir: HirModule,
    forma: TypeId,
}

impl Fixture {
    fn new() -> Self {
        let mut interner = Interner::new();
        let mut types = TypeTable::new();
        let forma = types.intern(Type::Enum(FORMA));
        let v = interner.intern("v");
        let number_name = interner.intern("Numerus");
        let variant = |def_id, name, ty| HirVariant {
            def_id,
            name,
            fields: vec![HirVariantField {
                name: v,
                ty,
                span: span(),
            }],
            span: span(),
        };
        let enum_item = |def_id: DefId, name, variants| HirItem {
            id: HirId(def_id.0),
            def_id,
            annotations: Vec::new(),
            kind: HirItemKind::Enum(HirEnum {
                name,
                type_params: Vec::new(),
                commune_fields: Vec::new(),
                variants,
            }),
            span: span(),
        };
        let items = vec![
            enum_item(
                FORMA,
                interner.intern("Forma"),
                vec![
                    variant(NUMERUS, number_name, types.primitive(Primitive::Int)),
                    variant(
                        TEXTUS,
                        interner.intern("Textus"),
                        types.primitive(Primitive::String),
                    ),
                ],
            ),
            enum_item(
                ALIA,
                interner.intern("Alia"),
                vec![variant(
                    ALIA_NUMERUS,
                    number_name,
                    types.primitive(Primitive::Int),
                )],
            ),
        ];
        interner.intern("subject");
        interner.intern("next");
        interner.intern("other_subject");
        Self {
            interner,
            types,
            hir: HirModule {
                items,
                entry: None,
                entry_annotations: Vec::new(),
                entry_args_name: None,
                entry_is_async: false,
            },
            forma,
        }
    }

    fn codegen(&self) -> GoCodegen<'_> {
        let mut codegen = GoCodegen::new(&self.hir, &self.types, &self.interner);
        codegen.register_external_def(SUBJECT, self.interner.lookup("subject").unwrap());
        codegen.register_external_def(NEXT, self.interner.lookup("next").unwrap());
        codegen.register_external_def(
            OTHER_SUBJECT,
            self.interner.lookup("other_subject").unwrap(),
        );
        codegen
    }

    fn subject(&self) -> HirExpression {
        expr(HirExpressionKind::Path(SUBJECT), Some(self.forma))
    }
}

fn emit_check(
    codegen: &GoCodegen<'_>,
    subject: HirExpression,
    target: TypeId,
    positive: bool,
) -> Result<String, CodegenError> {
    let check = expr(
        HirExpressionKind::TypeCheck {
            positive,
            expr: Box::new(subject),
            ty: target,
        },
        Some(codegen.types.primitive(Primitive::Bool)),
    );
    let mut writer = CodeWriter::new();
    generate_expr(codegen, &check, &mut writer)?;
    Ok(writer.finish())
}

#[test]
fn variant_type_check_does_not_enable_arbitrary_struct_targets() {
    let mut fixture = Fixture::new();
    let target = fixture.types.intern(Type::Struct(DefId(99)));
    let error = emit_check(&fixture.codegen(), fixture.subject(), target, true).unwrap_err();
    assert!(
        error.args.iter().any(|arg| {
            arg.name == "issue" && arg.value == "go_type_check_carrier_unsupported_not_yet"
        }),
        "{error:?}"
    );
}
