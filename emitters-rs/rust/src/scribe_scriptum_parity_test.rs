//! Scribe and scriptum must choose identical format slots and argument
//! expressions for the same typed value in every supported display locale.

use super::format::{
    generate_scribe_expr_with_emitter, generate_scriptum_expr_with_emitter, rust_scribe_format,
};
use super::{ExprEmitPolicy, ExprEmitter};
use crate::module::RustCodegen;
use radix_codegen_shared::CodeWriter;
use radix_codegen_shared::names::DisplayTokens;
use radix_hir::{DefId, HirExpression, HirExpressionKind, HirId, HirLiteral, HirModule};
use radix_lexer::{Interner, Span};
use radix_types::{BitsWidth, Primitive, Type, TypeTable};

fn span() -> Span {
    Span::new(0, 0)
}

fn empty_module() -> HirModule {
    HirModule {
        items: Vec::new(),
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    }
}

fn field_value(
    id: u32,
    ty: radix_types::TypeId,
    record: radix_types::TypeId,
    field: radix_lexer::Symbol,
) -> HirExpression {
    HirExpression {
        id: HirId(id),
        kind: HirExpressionKind::Field(
            Box::new(HirExpression {
                id: HirId(id + 1000),
                kind: HirExpressionKind::Path(DefId(9001)),
                ty: Some(record),
                span: span(),
            }),
            field,
        ),
        ty: Some(ty),
        span: span(),
    }
}

fn nil_value(id: u32, ty: radix_types::TypeId) -> HirExpression {
    HirExpression {
        id: HirId(id),
        kind: HirExpressionKind::Literal(HirLiteral::Nil),
        ty: Some(ty),
        span: span(),
    }
}

fn non_finite_float(id: u32, ty: radix_types::TypeId) -> HirExpression {
    HirExpression {
        id: HirId(id),
        kind: HirExpressionKind::Literal(HirLiteral::Float(f64::INFINITY)),
        ty: Some(ty),
        span: span(),
    }
}

fn scribe(
    args: &[HirExpression],
    types: &TypeTable,
    interner: &Interner,
    tokens: &DisplayTokens,
) -> String {
    let module = empty_module();
    let mut codegen = RustCodegen::new_with_types(&module, interner, types);
    codegen.set_display_tokens(tokens.clone());
    let mut writer = CodeWriter::new();
    let policy = ExprEmitPolicy::new(false, false, false);
    let mut emitter = ExprEmitter::new(&codegen, types, &mut writer, policy);
    generate_scribe_expr_with_emitter(&mut emitter, args).expect("scribe emission");
    writer.finish()
}

fn scriptum(
    args: &[HirExpression],
    types: &TypeTable,
    interner: &mut Interner,
    tokens: &DisplayTokens,
) -> String {
    let template = interner.intern_raw("§ §");
    let module = empty_module();
    let mut codegen = RustCodegen::new_with_types(&module, interner, types);
    codegen.set_display_tokens(tokens.clone());
    let mut writer = CodeWriter::new();
    let policy = ExprEmitPolicy::new(false, false, false);
    let mut emitter = ExprEmitter::new(&codegen, types, &mut writer, policy);
    generate_scriptum_expr_with_emitter(&mut emitter, template, args).expect("scriptum emission");
    writer.finish()
}

/// Return the format-string body and the exact argument expression suffix from
/// either `println!(...)` or `format!(...)` output.
fn emitted_parts(source: &str) -> (&str, &str) {
    let start = source
        .find('"')
        .unwrap_or_else(|| panic!("emission has no format string: {source}"))
        + 1;
    let bytes = source.as_bytes();
    let mut end = start;
    while end < bytes.len() {
        if bytes[end] == b'"' && bytes[end - 1] != b'\\' {
            break;
        }
        end += 1;
    }
    assert!(end < bytes.len(), "unterminated format string: {source}");
    let args_end = if source.starts_with("faber::stdout::") {
        source.len() - 2
    } else {
        source.len() - 1
    };
    (&source[start..end], &source[end + 1..args_end])
}

fn english_tokens() -> DisplayTokens {
    DisplayTokens {
        true_: "true".to_owned(),
        false_: "false".to_owned(),
        none: "none".to_owned(),
        tuple: "tuple".to_owned(),
    }
}

#[test]
fn scribe_scriptum_parity_for_typed_values() {
    let mut types = TypeTable::new();
    let int = types.primitive(Primitive::Int);
    let float = types.primitive(Primitive::Float);
    let boolean = types.primitive(Primitive::Bool);
    let text = types.primitive(Primitive::String);
    let record = types.intern(Type::Struct(DefId(9001)));
    let optional_bool = types.intern(Type::Option(boolean));
    let optional_int = types.intern(Type::Option(int));
    let bool_list = types.intern(Type::Array(boolean));
    let map = types.intern(Type::Map(text, boolean));
    let tuple = types.intern(Type::Tuple(vec![int, boolean]));
    let nested = types.intern(Type::Array(tuple));
    let bits8 = types.intern(Type::Bits(BitsWidth::B8));
    let bits32 = types.intern(Type::Bits(BitsWidth::B32));
    let mut interner = Interner::new();
    let field_symbol = interner.intern("value");

    let cases = [
        ("int", field_value(1, int, record, field_symbol)),
        ("float", field_value(2, float, record, field_symbol)),
        ("non-finite float", non_finite_float(3, float)),
        ("bool", field_value(4, boolean, record, field_symbol)),
        ("string", field_value(5, text, record, field_symbol)),
        ("none", nil_value(6, optional_int)),
        (
            "option",
            field_value(7, optional_bool, record, field_symbol),
        ),
        ("list", field_value(8, bool_list, record, field_symbol)),
        ("map", field_value(9, map, record, field_symbol)),
        ("tuple", field_value(10, tuple, record, field_symbol)),
        (
            "record/genus struct",
            field_value(11, record, record, field_symbol),
        ),
        (
            "record/genus struct field",
            field_value(12, text, record, field_symbol),
        ),
        (
            "nested composite",
            field_value(13, nested, record, field_symbol),
        ),
        ("b8", field_value(14, bits8, record, field_symbol)),
        ("b32", field_value(15, bits32, record, field_symbol)),
    ];
    let locales = [DisplayTokens::latin(), english_tokens()];

    for (locale_index, tokens) in locales.iter().enumerate() {
        for (name, value) in &cases {
            let args = [value.clone(), field_value(100, int, record, field_symbol)];
            let scribe_output = scribe(&args, &types, &interner, tokens);
            let scriptum_output = scriptum(&args, &types, &mut interner, tokens);
            assert!(
                scribe_output.contains('"') && scriptum_output.contains('"'),
                "missing format call for {name}: Scribe={scribe_output}; scriptum={scriptum_output}"
            );
            let (scribe_slot, scribe_args) = emitted_parts(&scribe_output);
            let (scriptum_slot, scriptum_args) = emitted_parts(&scriptum_output);
            let expected_slot = rust_scribe_format(value, &types);
            let expected_body = format!("{expected_slot} {{}}");

            assert_eq!(
                scribe_slot, expected_body,
                "Scribe slot for {name} in locale {locale_index}: {scribe_output}"
            );
            assert_eq!(
                scriptum_slot, expected_body,
                "scriptum slot for {name} in locale {locale_index}: {scriptum_output}"
            );
            assert_eq!(
                scribe_args, scriptum_args,
                "argument expression differs for {name} in locale {locale_index}\nScribe: {scribe_output}\nscriptum: {scriptum_output}"
            );
        }
    }
}
