//! Variant constructions localize their keyword without changing value paths.

use crate::{FaberCodegen, KeywordSurface, TypeBindingKind};
use handroll::FxHashMap;
use radix_codegen_shared::CodeWriter;
use radix_hir::{HirCallArg, HirExpression, HirExpressionKind, HirId, HirLiteral};
use radix_lexer::{Interner, Span, TokenKind};
use radix_types::{DefId, TypeTable, USER_DEF_ID_BASE};

struct VariantSurface(&'static str);

impl KeywordSurface for VariantSurface {
    fn keyword(&self, kind: TokenKind) -> &str {
        assert_eq!(kind, TokenKind::Finge);
        self.0
    }

    // Keep the default contextual lookup: `finge` is a token keyword, so a
    // contextual lookup would incorrectly return the Latin key unchanged.
    fn type_surface(&self, _kind: TypeBindingKind) -> &'static str {
        "type"
    }
}

fn expr(kind: HirExpressionKind) -> HirExpression {
    HirExpression {
        id: HirId(1),
        kind,
        ty: None,
        span: Span::default(),
    }
}

#[test]
fn variant_constructions_use_the_token_keyword_with_and_without_fields() {
    let types = TypeTable::new();
    let mut interner = Interner::new();
    let variant_name = interner.intern("Done");
    let field_name = interner.intern("value");
    let variant_def = DefId(USER_DEF_ID_BASE);
    let names = FxHashMap::from_iter([(variant_def, variant_name)]);

    for keyword in ["variant", "构造"] {
        for spelling in [None, Some("Outcome.Done"), Some("remote.Outcome.Done")] {
            for with_fields in [false, true] {
                let mut codegen = FaberCodegen::new(&types, &interner);
                codegen
                    .module_defs
                    .mark(variant_def, crate::state::ModuleDefFlags::VARIANT_DEF);
                if let Some(spelling) = spelling {
                    codegen
                        .presentation
                        .decls
                        .authored_variant_spellings
                        .insert(variant_def, spelling.to_owned());
                }
                let fields = if with_fields {
                    vec![HirCallArg {
                        name: Some(field_name),
                        spread: false,
                        marker: None,
                        expr: expr(HirExpressionKind::Literal(HirLiteral::Int(1))),
                        span: Span::default(),
                    }]
                } else {
                    Vec::new()
                };
                let construction = expr(HirExpressionKind::Call(
                    Box::new(expr(HirExpressionKind::Path(variant_def))),
                    Vec::new(),
                    fields,
                    None,
                ));
                let mut writer = CodeWriter::new();
                codegen.write_expr(&construction, &names, &VariantSurface(keyword), &mut writer);
                let path = spelling.unwrap_or("Done");
                let suffix = if with_fields { " { value ← 1 }" } else { "" };
                assert_eq!(writer.as_str(), format!("{keyword} {path}{suffix}"));
            }
        }
    }
}

#[test]
fn positional_variant_arguments_keep_the_call_form() {
    let types = TypeTable::new();
    let mut interner = Interner::new();
    let variant_name = interner.intern("Plena");
    let variant_def = DefId(USER_DEF_ID_BASE);
    let names = FxHashMap::from_iter([(variant_def, variant_name)]);

    let mut codegen = FaberCodegen::new(&types, &interner);
    codegen
        .module_defs
        .mark(variant_def, crate::state::ModuleDefFlags::VARIANT_DEF);
    let fields = vec![HirCallArg {
        name: None,
        spread: false,
        marker: None,
        expr: expr(HirExpressionKind::Literal(HirLiteral::Int(1))),
        span: Span::default(),
    }];
    let construction = expr(HirExpressionKind::Call(
        Box::new(expr(HirExpressionKind::Path(variant_def))),
        Vec::new(),
        fields,
        None,
    ));
    let mut writer = CodeWriter::new();
    codegen.write_expr(&construction, &names, &VariantSurface("finge"), &mut writer);
    assert_eq!(writer.as_str(), "Plena(1)");
}

#[test]
fn variant_value_paths_with_authored_spellings_stay_bare() {
    let types = TypeTable::new();
    let interner = Interner::new();
    let variant_def = DefId(USER_DEF_ID_BASE);
    let value = expr(HirExpressionKind::Path(variant_def));

    for keyword in ["variant", "构造"] {
        for spelling in ["Outcome.Done", "remote.Outcome.Done"] {
            let mut codegen = FaberCodegen::new(&types, &interner);
            codegen
                .module_defs
                .mark(variant_def, crate::state::ModuleDefFlags::VARIANT_DEF);
            codegen
                .presentation
                .decls
                .authored_variant_spellings
                .insert(variant_def, spelling.to_owned());
            let mut writer = CodeWriter::new();
            codegen.write_expr(
                &value,
                &FxHashMap::default(),
                &VariantSurface(keyword),
                &mut writer,
            );
            assert_eq!(writer.as_str(), spelling);
        }
    }
}

#[test]
fn bare_safe_imported_variant_emits_bare_unless_authored_qualified() {
    let types = TypeTable::new();
    let interner = Interner::new();
    let variant_def = DefId(USER_DEF_ID_BASE);
    let construction = expr(HirExpressionKind::Call(
        Box::new(expr(HirExpressionKind::Path(variant_def))),
        Vec::new(),
        Vec::new(),
        None,
    ));

    let imported_defs = FxHashMap::from_iter([(variant_def, "wire.Invalid".to_owned())]);
    let imported_patterns =
        FxHashMap::from_iter([(variant_def, "wire.WireError.Invalid".to_owned())]);

    // Safe bare imported variant without an authored qualified path emits bare.
    let mut codegen = FaberCodegen::new(&types, &interner).with_imported_spellings(
        &FxHashMap::default(),
        &imported_defs,
        &imported_patterns,
    );
    codegen
        .module_defs
        .mark(variant_def, crate::state::ModuleDefFlags::VARIANT_DEF);
    codegen.module_defs.mark(
        variant_def,
        crate::state::ModuleDefFlags::BARE_IMPORTED_VARIANT_SAFE,
    );
    let mut writer = CodeWriter::new();
    codegen.write_expr(
        &construction,
        &FxHashMap::default(),
        &VariantSurface("variant"),
        &mut writer,
    );
    assert_eq!(writer.as_str(), "variant Invalid");

    // Authored qualified spelling still takes precedence over bare fallback.
    codegen
        .presentation
        .decls
        .authored_variant_spellings
        .insert(variant_def, "wire.Invalid".to_owned());
    let mut writer = CodeWriter::new();
    codegen.write_expr(
        &construction,
        &FxHashMap::default(),
        &VariantSurface("variant"),
        &mut writer,
    );
    assert_eq!(writer.as_str(), "variant wire.Invalid");

    // Without BARE_IMPORTED_VARIANT_SAFE (e.g. ambiguous or shadowed), falls back to qualified.
    let mut unsafe_codegen = FaberCodegen::new(&types, &interner).with_imported_spellings(
        &FxHashMap::default(),
        &imported_defs,
        &imported_patterns,
    );
    unsafe_codegen
        .module_defs
        .mark(variant_def, crate::state::ModuleDefFlags::VARIANT_DEF);
    let mut writer = CodeWriter::new();
    unsafe_codegen.write_expr(
        &construction,
        &FxHashMap::default(),
        &VariantSurface("variant"),
        &mut writer,
    );
    assert_eq!(writer.as_str(), "variant wire.Invalid");
}
