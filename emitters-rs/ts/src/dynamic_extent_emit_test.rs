//! A runtime-origin tensor extent reaches the TypeScript shape witness.
//!
//! `list ↦ tensor<f32, [size (n - 1)]>` must emit the extent expression, not
//! an empty shape that `Tensor.fromArray` rejects at run time.

use super::*;
use crate::module::TsCodegen;
use radix_codegen_shared::CodeWriter;
use radix_hir::{
    DefId, HirBlock, HirConversionTarget, HirFunction, HirId, HirItem, HirItemKind, HirModule,
    HirParam, HirParamMode,
};
use radix_lexer::{Interner, Span};
use radix_syntax::CallablePosture;
use radix_types::{IndexExpr, TypeTable};

fn span() -> Span {
    Span::new(0, 1)
}

fn expr(id: u32, kind: HirExpressionKind, ty: Option<TypeId>) -> HirExpression {
    HirExpression {
        id: HirId(id),
        kind,
        ty,
        span: span(),
    }
}

/// One function `f(n)`, so the name catalog knows `DefId(5)` as `n`.
fn module_binding_n(interner: &mut Interner, number: TypeId) -> HirModule {
    let n = interner.intern("n");
    let f = interner.intern("f");
    HirModule {
        items: vec![HirItem {
            annotations: Vec::new(),
            id: HirId(2),
            def_id: DefId(3),
            kind: HirItemKind::Function(Box::new(HirFunction {
                cli_args: None,
                name: f,
                type_params: Vec::new(),
                params: vec![HirParam {
                    def_id: DefId(5),
                    name: n,
                    ty: number,
                    mode: HirParamMode::Owned,
                    optional: false,
                    sponte: false,
                    default: None,
                    span: span(),
                }],
                ret_ty: None,
                err_ty: None,
                body: Some(HirBlock::simple(Vec::new(), None, span())),
                posture: CallablePosture::SyncFinite,
                is_async: false,
                is_generator: false,
                is_kernel: false,
                is_arena: false,
                test: None,
                field_walk_template: false,
                field_walk_instance: false,
                is_capturing: false,
                is_pure: false,
                is_readonly: false,
                is_static: false,
            })),
            span: span(),
        }],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    }
}

/// A conversion whose target shape names a `size` parameter no value witnesses.
fn render_unwitnessed_size_extent() -> Result<String, CodegenError> {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let list = types.intern(Type::Array(number));
    let size = interner.intern("N");
    let dim = types.intern_index(IndexExpr::Param(size));
    let shape = types.intern_index(IndexExpr::Tuple(vec![dim]));
    let tensor = types.tensor_with_shape(number, shape);
    let hir = module_binding_n(&mut interner, number);
    let codegen = TsCodegen::new(&hir, &types, &interner);
    let conversion = expr(
        1,
        HirExpressionKind::Conversion {
            route: None,
            source: Box::new(expr(2, HirExpressionKind::Array(Vec::new()), Some(list))),
            target: HirConversionTarget::Type(tensor),
            params: Vec::new(),
            recovery: None,
            implicit: None,
        },
        Some(tensor),
    );
    let mut writer = CodeWriter::new();
    generate_expr(&codegen, &conversion, &mut writer).map(|()| writer.finish())
}

#[test]
fn an_unwitnessed_size_extent_declines_by_name_instead_of_a_scalar_shape() {
    let err = render_unwitnessed_size_extent().expect_err("size N has no value witness");
    assert!(
        err.args
            .iter()
            .any(|arg| arg.name == "issue" && arg.value == "ts_tensor_shape_unresolved"),
        "decline must name the unrenderable extent: {:?}",
        err.args
    );
}
