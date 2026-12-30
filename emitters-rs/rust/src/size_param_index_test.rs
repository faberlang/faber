// Regression coverage for size parameter indexing.
use crate::module::RustCodegen;
use radix_codegen_shared::Codegen;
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

#[test]
fn emitted_size_store_matches_linear_lookup() {
    use radix_hir::{
        HirExpressionKind, HirLocal, HirLocalSize, HirParamMode, HirStatementKind, HirTypeParam,
        HirTypeParamConstraint,
    };
    use radix_syntax::GenericParamKind;
    use radix_types::{IndexExpr, NumericWidth};

    for count in [32, 64] {
        let ids = Ids::new();
        let mut interner = Interner::new();
        let mut types = TypeTable::new();
        let void = types.primitive(Primitive::Void);
        let u64_ty = types.sized_numeric(Primitive::Int, NumericWidth::U64);
        let size_name = interner.intern("N");
        let size_def = ids.def();
        let extent = types.intern_index(IndexExpr::Param(size_name));
        let shape = types.intern_index(IndexExpr::Tuple(vec![extent]));
        let tensor = types.tensor_with_shape(u64_ty, shape);
        let mut items = Vec::new();
        for i in 0..count {
            let name = interner.intern(&format!("function_{i}"));
            let mut function = func(name, vec![], void, block(vec![], None));
            if i == count - 1 {
                function.type_params.push(HirTypeParam {
                    def_id: size_def,
                    kind: GenericParamKind::Size,
                    name: size_name,
                    span: span(),
                    constraint: HirTypeParamConstraint::Any,
                    default: None,
                    domain: None,
                });
                function.params.push(HirParam {
                    def_id: ids.def(),
                    name: interner.intern("tensor"),
                    ty: tensor,
                    mode: HirParamMode::Owned,
                    optional: false,
                    sponte: false,
                    default: None,
                    span: span(),
                });
                function.body = Some(block(
                    vec![HirStatement {
                        id: ids.hir(),
                        kind: HirStatementKind::Local(HirLocal {
                            def_id: ids.def(),
                            name: interner.intern("value"),
                            ty: Some(u64_ty),
                            init: Some(HirExpression {
                                id: ids.hir(),
                                kind: HirExpressionKind::Path(size_def),
                                ty: Some(u64_ty),
                                span: span(),
                            }),
                            mutable: false,
                            is_await: false,
                            runtime_provided: false,
                            await_store: None,
                            size: HirLocalSize::None,
                        }),
                        span: span(),
                    }],
                    None,
                ));
            }
            items.push(HirItem {
                annotations: vec![],
                id: ids.hir(),
                def_id: ids.def(),
                kind: HirItemKind::Function(Box::new(function)),
                span: span(),
            });
        }
        let hir = module(items);
        let indexed = RustCodegen::new_with_types(&hir, &interner, &types);
        let linear = RustCodegen::new_with_types(&hir, &interner, &types);
        linear.linear_size_param_lookup.set(true);
        let a = indexed
            .generate(&hir, &types, &interner)
            .expect("indexed emission")
            .code;
        let b = linear
            .generate(&hir, &types, &interner)
            .expect("linear emission")
            .code;
        assert_eq!(a, b);
        assert!(a.contains("faber::exact::store::<u64>("), "{a}");
        let store = a
            .split("faber::exact::store::<u64>((")
            .nth(1)
            .expect("narrowing store");
        assert!(
            store.starts_with("N) as i128, \"size parameter\")"),
            "{store}"
        );
        assert!(a.contains(".magnitudines()[0]"), "{a}");
        assert_eq!(indexed.size_param_item_visits.get(), 0);
        assert!(linear.size_param_item_visits.get() > 0);
    }
}
