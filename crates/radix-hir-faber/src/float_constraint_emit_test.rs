//! Re-emission of a `fractus` type-parameter constraint.
//!
//! A `Float` constraint is written as the output reader's float type spelling
//! followed by the parameter name, before any `=` default. The two fixtures pin
//! the `la` and `en` spellings without loading a locale pack.

use crate::surface::{KeywordSurface, TypeBindingKind};
use crate::{FaberCodegen, empty_presentation};
use radix_hir::{
    DefId, HirBlock, HirFunction, HirItem, HirItemKind, HirParam, HirTypeParam,
    HirTypeParamConstraint,
};
use radix_lexer::{Interner, Span, TokenKind};
use radix_syntax::{CallablePosture, GenericParamKind};
use radix_types::{Primitive, TypeTable, USER_DEF_ID_BASE};

struct LatinSurface;

impl KeywordSurface for LatinSurface {
    fn keyword(&self, _kind: TokenKind) -> &str {
        "kw"
    }

    fn type_surface(&self, kind: TypeBindingKind) -> &str {
        match kind {
            TypeBindingKind::Primitive(Primitive::Float) => "fractus",
            _ => "type",
        }
    }
}

struct EnglishSurface;

impl KeywordSurface for EnglishSurface {
    fn keyword(&self, _kind: TokenKind) -> &str {
        "kw"
    }

    fn type_surface(&self, kind: TypeBindingKind) -> &str {
        match kind {
            TypeBindingKind::Primitive(Primitive::Float) => "float",
            _ => "type",
        }
    }
}

fn emit_float_param_program(surface: &impl KeywordSurface) -> String {
    let mut interner = Interner::new();
    let types = TypeTable::new();
    let name = interner.intern("F");
    let function = HirFunction {
        name: interner.intern("f"),
        type_params: vec![HirTypeParam {
            domain: None,
            def_id: DefId(USER_DEF_ID_BASE + 1),
            kind: GenericParamKind::Type,
            name,
            span: Span::default(),
            constraint: HirTypeParamConstraint::Float,
            default: None,
        }],
        params: Vec::<HirParam>::new(),
        cli_args: None,
        ret_ty: None,
        err_ty: None,
        body: Some(HirBlock::simple(Vec::new(), None, Span::default())),
        posture: CallablePosture::SyncFinite,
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
    };
    let hir = radix_hir::HirModule {
        items: vec![HirItem {
            annotations: Vec::new(),
            id: radix_hir::HirId(1),
            def_id: DefId(USER_DEF_ID_BASE),
            kind: HirItemKind::Function(Box::new(function)),
            span: Span::default(),
        }],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let mut codegen = FaberCodegen::new(&types, &interner);
    codegen
        .generate(&hir, &empty_presentation(), surface)
        .expect("float-constrained generic declaration emits")
        .code
}

#[test]
fn float_constraint_emits_latin_float_spelling_before_the_name() {
    let output = emit_float_param_program(&LatinSurface);
    assert!(
        output.contains("<fractus F>"),
        "expected `<fractus F>` in:\n{output}"
    );
}

#[test]
fn float_constraint_emits_english_float_spelling_before_the_name() {
    let output = emit_float_param_program(&EnglishSurface);
    assert!(
        output.contains("<float F>"),
        "expected `<float F>` in:\n{output}"
    );
}
