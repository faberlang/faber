use crate::PythonCodegen;
use radix_codegen_shared::{Codegen, CodegenError};
use radix_hir::{
    DefId, HirBlock, HirExpression, HirExpressionKind, HirFunction, HirId, HirItem, HirItemKind,
    HirMethod, HirModule, HirReceiver, HirStatement, HirStatementKind, HirStruct,
};
use radix_lexer::{Interner, Span};
use radix_syntax::CallablePosture;
use radix_types::{Primitive, TypeTable};

fn span() -> Span {
    Span::new(0, 1)
}

fn expression(id: u32, kind: HirExpressionKind, ty: Option<radix_types::TypeId>) -> HirExpression {
    HirExpression {
        id: HirId(id),
        kind,
        ty,
        span: span(),
    }
}

fn emit(hir: &HirModule, types: &TypeTable, interner: &Interner) -> Result<String, CodegenError> {
    PythonCodegen::new(hir, types, interner)
        .generate(hir, types, interner)
        .map(|output| output.code)
}

#[test]
fn synchronous_generator_method_has_lazy_and_collecting_forms() {
    let mut interner = Interner::new();
    let class_name = interner.intern("StreamBox");
    let method_name = interner.intern("items");
    let types = TypeTable::new();
    let numerus = types.primitive(Primitive::Int);
    let yielded = expression(
        1,
        HirExpressionKind::Literal(radix_hir::HirLiteral::Int(7)),
        Some(numerus),
    );
    let method = HirFunction {
        name: method_name,
        type_params: Vec::new(),
        params: Vec::new(),
        cli_args: None,
        ret_ty: Some(numerus),
        err_ty: None,
        body: Some(HirBlock::simple(
            vec![HirStatement {
                id: HirId(2),
                kind: HirStatementKind::Expr(expression(
                    3,
                    HirExpressionKind::Yield(Box::new(yielded)),
                    None,
                )),
                span: span(),
            }],
            None,
            span(),
        )),
        posture: CallablePosture::SyncFinite,
        is_async: false,
        is_generator: true,
        is_kernel: false,
        is_arena: false,
        test: None,
        field_walk_template: false,
        field_walk_instance: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    };
    let strukt = HirStruct {
        name: class_name,
        type_params: Vec::new(),
        fields: Vec::new(),
        methods: vec![HirMethod {
            def_id: DefId(11),
            func: method,
            annotations: Vec::new(),
            receiver: HirReceiver::Ref,
            span: span(),
        }],
        implements: Vec::new(),
    };
    let hir = HirModule {
        items: vec![HirItem {
            annotations: Vec::new(),
            id: HirId(10),
            def_id: DefId(10),
            kind: HirItemKind::Struct(strukt),
            span: span(),
        }],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };

    let code = emit(&hir, &types, &interner).expect("generator method emits");
    assert!(code.contains("def items__faber_lazy(self) ->"), "{code}");
    assert!(
        code.contains("def items(self, *args, **kwargs) -> list[int]:"),
        "{code}"
    );
    assert!(
        code.contains("return list(self.items__faber_lazy(*args, **kwargs))"),
        "{code}"
    );
}
