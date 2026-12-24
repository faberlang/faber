// Regression coverage for size parameter indexing.
use crate::module::RustCodegen;
use radix_hir::{
    DefId, HirBlock, HirExpression, HirFunction, HirId, HirItem, HirItemKind, HirModule, HirParam,
    HirStatement,
};
use radix_lexer::{Interner, Span};
use radix_syntax::{CallablePosture, DoDiscipline};
use radix_types::{Primitive, TypeId, TypeTable};
use std::cell::Cell;

struct Ids {
    next: Cell<u32>,
}

impl Ids {
    fn new() -> Self {
        Self { next: Cell::new(1) }
    }

    fn hir(&self) -> HirId {
        let id = self.next.get();
        self.next.set(id + 1);
        HirId(id)
    }

    fn def(&self) -> DefId {
        let id = self.next.get();
        self.next.set(id + 1);
        DefId(id)
    }
}

fn span() -> Span {
    Span::new(0, 0)
}

fn block(statements: Vec<HirStatement>, tail: Option<HirExpression>) -> HirBlock {
    HirBlock {
        statements,
        expr: tail.map(Box::new),
        span: span(),
        discipline: DoDiscipline::default(),
        breakable: None,
        end: None,
    }
}

fn func(
    name: radix_lexer::Symbol,
    params: Vec<HirParam>,
    ret_ty: TypeId,
    body: HirBlock,
) -> HirFunction {
    HirFunction {
        name,
        type_params: Vec::new(),
        params,
        cli_args: None,
        ret_ty: Some(ret_ty),
        err_ty: None,
        body: Some(body),
        posture: CallablePosture::default(),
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
    }
}

fn module(items: Vec<HirItem>) -> HirModule {
    HirModule {
        items,
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    }
}

#[test]
fn membership_includes_methods_and_only_size_parameters() {
    use radix_hir::{HirMethod, HirReceiver, HirStruct, HirTypeParam, HirTypeParamConstraint};
    use radix_syntax::GenericParamKind;
    let ids = Ids::new();
    let mut interner = Interner::new();
    let name = interner.intern("N");
    let types = TypeTable::new();
    let mut free = func(
        name,
        vec![],
        types.primitive(Primitive::Void),
        block(vec![], None),
    );
    let make_param = |def_id, kind| HirTypeParam {
        def_id,
        kind,
        name,
        span: span(),
        constraint: HirTypeParamConstraint::Any,
        default: None,
        domain: None,
    };
    let size = ids.def();
    let type_id = ids.def();
    let method_size = ids.def();
    let ordinary = ids.def();
    free.type_params = vec![
        make_param(size, GenericParamKind::Size),
        make_param(type_id, GenericParamKind::Type),
    ];
    let mut method = free.clone();
    method.type_params = vec![make_param(method_size, GenericParamKind::Size)];
    let hir = module(vec![
        HirItem {
            annotations: vec![],
            id: ids.hir(),
            def_id: ordinary,
            kind: HirItemKind::Function(Box::new(free)),
            span: span(),
        },
        HirItem {
            annotations: vec![],
            id: ids.hir(),
            def_id: ids.def(),
            kind: HirItemKind::Struct(HirStruct {
                name,
                type_params: vec![],
                fields: vec![],
                methods: vec![HirMethod {
                    def_id: ids.def(),
                    func: method,
                    annotations: vec![],
                    receiver: HirReceiver::Ref,
                    span: span(),
                }],
                implements: vec![],
            }),
            span: span(),
        },
    ]);
    let codegen = RustCodegen::new(&hir, &interner);
    assert!(codegen.def_is_size_param(size));
    assert!(codegen.def_is_size_param(method_size));
    assert!(!codegen.def_is_size_param(type_id));
    assert!(!codegen.def_is_size_param(ordinary));
}
