//! Regression tests for `mut` collection parameter mutation, aliasing,
//! forwarding, and rebinding on the Swift 6 target (issue #1306).

use super::*;
use radix_codegen_shared::Codegen;
use radix_hir::{
    DefId, HirAnnotation, HirArgMarker, HirBlock, HirCallArg, HirExpression, HirExpressionKind,
    HirField, HirFunction, HirId, HirItem, HirItemKind, HirLiteral, HirLocal, HirModule, HirParam,
    HirParamMode, HirStatement, HirStatementKind, HirStruct,
};
use radix_lexer::{Interner, Span};
use radix_types::{Primitive, SemanticMutability, Type, TypeId, TypeTable};

struct Builder {
    next_id: std::cell::Cell<u32>,
    span: Span,
}

impl Builder {
    fn new() -> Self {
        Self {
            next_id: std::cell::Cell::new(1),
            span: Span::new(0, 1),
        }
    }

    fn id(&self) -> HirId {
        let id = self.next_id.get();
        self.next_id.set(id + 1);
        HirId(id)
    }

    fn expr(&self, kind: HirExpressionKind, ty: TypeId) -> HirExpression {
        HirExpression {
            id: self.id(),
            kind,
            ty: Some(ty),
            span: self.span,
        }
    }

    fn int_lit(&self, value: u64, int_ty: TypeId) -> HirExpression {
        self.expr(HirExpressionKind::Literal(HirLiteral::Int(value)), int_ty)
    }

    fn int_list(&self, values: &[u64], list_ty: TypeId, int_ty: TypeId) -> HirExpression {
        let elems = values
            .iter()
            .map(|v| radix_hir::HirArrayElement::Expr(self.int_lit(*v, int_ty)))
            .collect();
        self.expr(HirExpressionKind::Array(elems), list_ty)
    }

    fn path(&self, def_id: DefId, ty: TypeId) -> HirExpression {
        self.expr(HirExpressionKind::Path(def_id), ty)
    }

    fn stmt_expr(&self, expr: HirExpression) -> HirStatement {
        HirStatement {
            id: self.id(),
            kind: HirStatementKind::Expr(expr),
            span: self.span,
        }
    }

    fn local(
        &self,
        def_id: DefId,
        name: radix_lexer::Symbol,
        ty: TypeId,
        init: HirExpression,
        mutable: bool,
    ) -> HirStatement {
        HirStatement {
            id: self.id(),
            kind: HirStatementKind::Local(HirLocal {
                def_id,
                name,
                ty: Some(ty),
                init: Some(init),
                mutable,
                is_await: false,
                runtime_provided: false,
                await_store: None,
                size: radix_hir::HirLocalSize::None,
            }),
            span: self.span,
        }
    }

    fn append_stmt(
        &self,
        receiver: HirExpression,
        value: u64,
        append_sym: radix_lexer::Symbol,
        int_ty: TypeId,
        void_ty: TypeId,
    ) -> HirStatement {
        let arg = HirCallArg {
            name: None,
            expr: self.int_lit(value, int_ty),
            marker: None,
            spread: false,
            span: self.span,
        };
        let call = self.expr(
            HirExpressionKind::MethodCall(Box::new(receiver), append_sym, vec![], vec![arg], None),
            void_ty,
        );
        self.stmt_expr(call)
    }

    fn assign_stmt(&self, lhs: HirExpression, rhs: HirExpression) -> HirStatement {
        let ty = lhs.ty.expect("lhs type");
        let assign = self.expr(HirExpressionKind::Assign(Box::new(lhs), Box::new(rhs)), ty);
        self.stmt_expr(assign)
    }

    fn return_stmt(&self, expr: HirExpression) -> HirStatement {
        HirStatement {
            id: self.id(),
            kind: HirStatementKind::Return(Some(expr)),
            span: self.span,
        }
    }

    fn call_expr(
        &self,
        callee_def: DefId,
        callee_ty: TypeId,
        args: Vec<(Option<HirArgMarker>, HirExpression)>,
        ret_ty: TypeId,
    ) -> HirExpression {
        let callee = self.path(callee_def, callee_ty);
        let mut call_args = vec![];
        for (marker, expr) in args {
            call_args.push(HirCallArg {
                name: None,
                expr,
                marker,
                spread: false,
                span: self.span,
            });
        }
        self.expr(
            HirExpressionKind::Call(Box::new(callee), vec![], call_args, None),
            ret_ty,
        )
    }

    fn mut_param(&self, def_id: DefId, name: radix_lexer::Symbol, mut_list_ty: TypeId) -> HirParam {
        HirParam {
            def_id,
            name,
            ty: mut_list_ty,
            mode: HirParamMode::Mut,
            sponte: false,
            default: None,
            optional: false,
            span: self.span,
        }
    }

    fn func_item(
        &self,
        def_id: DefId,
        name: radix_lexer::Symbol,
        params: Vec<HirParam>,
        ret_ty: TypeId,
        statements: Vec<HirStatement>,
        annotations: Vec<HirAnnotation>,
    ) -> HirItem {
        HirItem {
            id: self.id(),
            def_id,
            kind: HirItemKind::Function(Box::new(HirFunction {
                name,
                type_params: vec![],
                params,
                ret_ty: Some(ret_ty),
                err_ty: None,
                body: Some(HirBlock::simple(statements, None, self.span)),
                is_async: false,
                is_generator: false,
                is_kernel: false,
                posture: radix_syntax::CallablePosture::SyncFinite,
                is_pure: false,
                is_readonly: false,
                is_static: false,
                is_arena: false,
                is_capturing: false,
                test: None,
                field_walk_template: false,
                field_walk_instance: false,
                cli_args: None,
            })),
            annotations,
            span: self.span,
        }
    }
}

#[test]
fn mut_list_param_rebind_emits_and_runs_swift6() {
    let b = Builder::new();
    let mut types = TypeTable::new();
    let int_ty = types.primitive(Primitive::Int);
    let void_ty = types.primitive(Primitive::Void);
    let list_ty = types.intern(Type::Array(int_ty));
    let mut_list_ty = types.intern(Type::Ref(SemanticMutability::Mutable, list_ty));
    let grid_ty = types.intern(Type::Array(list_ty));
    let holder_ty = types.intern(Type::Struct(DefId(1)));
    let mut_holder_ty = types.intern(Type::Ref(SemanticMutability::Mutable, holder_ty));

    let fn_mut_void = types.intern(Type::Func(radix_types::FuncSig {
        type_params: vec![],
        params: vec![radix_types::ParamType {
            ty: mut_list_ty,
            mode: radix_types::SemanticParamMode::MutRef,
            optional: false,
            sponte: false,
        }],
        ret: void_ty,
        err: None,
        is_async: false,
        is_generator: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    }));
    let fn_mut_ret_list = types.intern(Type::Func(radix_types::FuncSig {
        type_params: vec![],
        params: vec![radix_types::ParamType {
            ty: mut_list_ty,
            mode: radix_types::SemanticParamMode::MutRef,
            optional: false,
            sponte: false,
        }],
        ret: list_ty,
        err: None,
        is_async: false,
        is_generator: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    }));
    let fn_mut_holder_void = types.intern(Type::Func(radix_types::FuncSig {
        type_params: vec![],
        params: vec![
            radix_types::ParamType {
                ty: mut_list_ty,
                mode: radix_types::SemanticParamMode::MutRef,
                optional: false,
                sponte: false,
            },
            radix_types::ParamType {
                ty: mut_holder_ty,
                mode: radix_types::SemanticParamMode::MutRef,
                optional: false,
                sponte: false,
            },
        ],
        ret: void_ty,
        err: None,
        is_async: false,
        is_generator: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    }));

    let mut interner = Interner::new();
    let sym_append = interner.intern("append");
    let sym_holder = interner.intern("Holder");
    let sym_items = interner.intern("items");
    let sym_public = interner.intern("public");
    let sym_xs = interner.intern("xs");
    let sym_y = interner.intern("y");
    let sym_h = interner.intern("h");

    let sym_throwing_rebind = interner.intern("throwing_rebind");
    let sym_throwing_rebind_method = interner.intern("throwing_rebind_method");
    let sym_plain_rebind_method = interner.intern("plain_rebind_method");
    let sym_make_holder = interner.intern("make_holder");
    let sym_make_holder_rebind = interner.intern("make_holder_rebind");
    let sym_grid_recv = interner.intern("grid_recv");
    let sym_rm_plain = interner.intern("rm_plain");
    let sym_rm_throw = interner.intern("rm_throw");
    let sym_rm_nested = interner.intern("rm_nested");
    let sym_tm_res = interner.intern("tm_res");
    let sym_tf_res = interner.intern("tf_res");
    let fn_unit_to_holder = types.intern(Type::Func(radix_types::FuncSig {
        type_params: vec![],
        params: vec![],
        ret: holder_ty,
        err: None,
        is_async: false,
        is_generator: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    }));
    let fn_mut_ret_holder = types.intern(Type::Func(radix_types::FuncSig {
        type_params: vec![],
        params: vec![radix_types::ParamType {
            ty: mut_list_ty,
            mode: radix_types::SemanticParamMode::MutRef,
            optional: false,
            sponte: false,
        }],
        ret: holder_ty,
        err: None,
        is_async: false,
        is_generator: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    }));
    let fn_mut_throws_int = types.intern(Type::Func(radix_types::FuncSig {
        type_params: vec![],
        params: vec![radix_types::ParamType {
            ty: mut_list_ty,
            mode: radix_types::SemanticParamMode::MutRef,
            optional: false,
            sponte: false,
        }],
        ret: int_ty,
        err: Some(int_ty),
        is_async: false,
        is_generator: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    }));
    let throwing_method = radix_hir::HirMethod {
        def_id: DefId(97),
        func: HirFunction {
            name: sym_throwing_rebind_method,
            type_params: vec![],
            params: vec![b.mut_param(DefId(98), sym_xs, mut_list_ty)],
            ret_ty: Some(int_ty),
            err_ty: Some(int_ty),
            body: Some(HirBlock::simple(
                vec![
                    b.local(DefId(99), sym_y, list_ty, b.path(DefId(98), list_ty), true),
                    b.append_stmt(b.path(DefId(99), list_ty), 5, sym_append, int_ty, void_ty),
                    b.assign_stmt(
                        b.path(DefId(98), list_ty),
                        b.int_list(&[70, 80], list_ty, int_ty),
                    ),
                    b.return_stmt(b.int_lit(77, int_ty)),
                ],
                None,
                b.span,
            )),
            is_async: false,
            is_generator: false,
            is_kernel: false,
            posture: radix_syntax::CallablePosture::SyncFinite,
            is_pure: false,
            is_readonly: false,
            is_static: false,
            is_arena: false,
            is_capturing: false,
            test: None,
            field_walk_template: false,
            field_walk_instance: false,
            cli_args: None,
        },
        annotations: vec![],
        receiver: radix_hir::HirReceiver::Ref,
        span: b.span,
    };
    let throwing_rebind = HirItem {
        id: b.id(),
        def_id: DefId(96),
        kind: HirItemKind::Function(Box::new(HirFunction {
            name: sym_throwing_rebind,
            type_params: vec![],
            params: vec![b.mut_param(DefId(201), sym_xs, mut_list_ty)],
            ret_ty: Some(int_ty),
            err_ty: Some(int_ty),
            body: Some(HirBlock::simple(
                vec![
                    b.local(
                        DefId(202),
                        sym_y,
                        list_ty,
                        b.path(DefId(201), list_ty),
                        true,
                    ),
                    b.append_stmt(b.path(DefId(202), list_ty), 6, sym_append, int_ty, void_ty),
                    b.assign_stmt(
                        b.path(DefId(201), list_ty),
                        b.int_list(&[90, 91], list_ty, int_ty),
                    ),
                    b.return_stmt(b.int_lit(88, int_ty)),
                ],
                None,
                b.span,
            )),
            is_async: false,
            is_generator: false,
            is_kernel: false,
            posture: radix_syntax::CallablePosture::SyncFinite,
            is_pure: false,
            is_readonly: false,
            is_static: false,
            is_arena: false,
            is_capturing: false,
            test: None,
            field_walk_template: false,
            field_walk_instance: false,
            cli_args: None,
        })),
        annotations: vec![],
        span: b.span,
    };
    let plain_method = radix_hir::HirMethod {
        def_id: DefId(300),
        func: HirFunction {
            name: sym_plain_rebind_method,
            type_params: vec![],
            params: vec![b.mut_param(DefId(301), sym_xs, mut_list_ty)],
            ret_ty: Some(int_ty),
            err_ty: None,
            body: Some(HirBlock::simple(
                vec![
                    b.local(
                        DefId(302),
                        sym_y,
                        list_ty,
                        b.path(DefId(301), list_ty),
                        true,
                    ),
                    b.append_stmt(b.path(DefId(302), list_ty), 9, sym_append, int_ty, void_ty),
                    b.assign_stmt(
                        b.path(DefId(301), list_ty),
                        b.int_list(&[11, 22], list_ty, int_ty),
                    ),
                    b.return_stmt(b.int_lit(55, int_ty)),
                ],
                None,
                b.span,
            )),
            is_async: false,
            is_generator: false,
            is_kernel: false,
            posture: radix_syntax::CallablePosture::SyncFinite,
            is_pure: false,
            is_readonly: false,
            is_static: false,
            is_arena: false,
            is_capturing: false,
            test: None,
            field_walk_template: false,
            field_walk_instance: false,
            cli_args: None,
        },
        annotations: vec![],
        receiver: radix_hir::HirReceiver::Ref,
        span: b.span,
    };
    let make_holder = b.func_item(
        DefId(303),
        sym_make_holder,
        vec![],
        holder_ty,
        vec![b.return_stmt(b.expr(
            HirExpressionKind::Struct(
                DefId(1),
                vec![(sym_items, b.int_list(&[], list_ty, int_ty))],
            ),
            holder_ty,
        ))],
        vec![],
    );
    let make_holder_rebind = b.func_item(
        DefId(304),
        sym_make_holder_rebind,
        vec![b.mut_param(DefId(305), sym_xs, mut_list_ty)],
        holder_ty,
        vec![
            b.local(
                DefId(306),
                sym_y,
                list_ty,
                b.path(DefId(305), list_ty),
                true,
            ),
            b.append_stmt(b.path(DefId(306), list_ty), 4, sym_append, int_ty, void_ty),
            b.assign_stmt(
                b.path(DefId(305), list_ty),
                b.int_list(&[31, 32], list_ty, int_ty),
            ),
            b.return_stmt(b.expr(
                HirExpressionKind::Struct(
                    DefId(1),
                    vec![(sym_items, b.int_list(&[], list_ty, int_ty))],
                ),
                holder_ty,
            )),
        ],
        vec![],
    );
    let holder_item = HirItem {
        id: b.id(),
        def_id: DefId(1),
        kind: HirItemKind::Struct(HirStruct {
            name: sym_holder,
            type_params: vec![],
            fields: vec![HirField {
                def_id: DefId(2),
                name: sym_items,
                ty: list_ty,
                modifier: Some(radix_syntax::FieldModifier::Mut),
                sponte: false,
                annotations: vec![],
                init: None,
                span: b.span,
            }],
            methods: vec![throwing_method, plain_method],
            implements: vec![],
        }),
        annotations: vec![],
        span: b.span,
    };

    // fn rebind_only(mut list<int> xs) { xs <- [10, 20] }
    let sym_rebind_only = interner.intern("rebind_only");
    let rebind_only = b.func_item(
        DefId(10),
        sym_rebind_only,
        vec![b.mut_param(DefId(11), sym_xs, mut_list_ty)],
        void_ty,
        vec![b.assign_stmt(
            b.path(DefId(11), list_ty),
            b.int_list(&[10, 20], list_ty, int_ty),
        )],
        vec![],
    );

    // fn mutate_then_rebind(mut list<int> xs) { xs.append(99); xs <- [10, 20] }
    let sym_mutate_then_rebind = interner.intern("mutate_then_rebind");
    let mutate_then_rebind = b.func_item(
        DefId(20),
        sym_mutate_then_rebind,
        vec![b.mut_param(DefId(21), sym_xs, mut_list_ty)],
        void_ty,
        vec![
            b.append_stmt(b.path(DefId(21), list_ty), 99, sym_append, int_ty, void_ty),
            b.assign_stmt(
                b.path(DefId(21), list_ty),
                b.int_list(&[10, 20], list_ty, int_ty),
            ),
        ],
        vec![],
    );

    // fn alias_local_then_rebind(mut list<int> xs) -> list<int> {
    //     mut list<int> y <- xs; y.append(99); xs <- [10, 20]; y.append(100); return y
    // }
    let sym_alias_local_then_rebind = interner.intern("alias_local_then_rebind");
    let alias_local_then_rebind = b.func_item(
        DefId(30),
        sym_alias_local_then_rebind,
        vec![b.mut_param(DefId(31), sym_xs, mut_list_ty)],
        list_ty,
        vec![
            b.local(DefId(32), sym_y, list_ty, b.path(DefId(31), list_ty), true),
            b.append_stmt(b.path(DefId(32), list_ty), 99, sym_append, int_ty, void_ty),
            b.assign_stmt(
                b.path(DefId(31), list_ty),
                b.int_list(&[10, 20], list_ty, int_ty),
            ),
            b.append_stmt(b.path(DefId(32), list_ty), 100, sym_append, int_ty, void_ty),
            b.return_stmt(b.path(DefId(32), list_ty)),
        ],
        vec![],
    );

    // fn inner_rebind(mut list<int> xs) { xs.append(7); xs <- [50, 60] }
    let sym_inner_rebind = interner.intern("inner_rebind");
    let inner_rebind = b.func_item(
        DefId(40),
        sym_inner_rebind,
        vec![b.mut_param(DefId(41), sym_xs, mut_list_ty)],
        void_ty,
        vec![
            b.append_stmt(b.path(DefId(41), list_ty), 7, sym_append, int_ty, void_ty),
            b.assign_stmt(
                b.path(DefId(41), list_ty),
                b.int_list(&[50, 60], list_ty, int_ty),
            ),
        ],
        vec![],
    );

    // fn outer_alias_and_forward(mut list<int> xs) -> list<int> {
    //     mut list<int> y <- xs; inner_rebind(mut xs); y.append(88); return y
    // }
    let sym_outer_alias_and_forward = interner.intern("outer_alias_and_forward");
    let outer_alias_and_forward = b.func_item(
        DefId(50),
        sym_outer_alias_and_forward,
        vec![b.mut_param(DefId(51), sym_xs, mut_list_ty)],
        list_ty,
        vec![
            b.local(DefId(52), sym_y, list_ty, b.path(DefId(51), list_ty), true),
            b.stmt_expr(b.call_expr(
                DefId(40),
                fn_mut_void,
                vec![(Some(HirArgMarker::Mut), b.path(DefId(51), list_ty))],
                void_ty,
            )),
            b.append_stmt(b.path(DefId(52), list_ty), 88, sym_append, int_ty, void_ty),
            b.return_stmt(b.path(DefId(52), list_ty)),
        ],
        vec![],
    );

    // fn rebind_via_field(mut list<int> xs, mut Holder h) {
    //     h.items <- xs; xs.append(7); xs <- [100]; h.items.append(8)
    // }
    let sym_rebind_via_field = interner.intern("rebind_via_field");
    let field_lhs = b.expr(
        HirExpressionKind::Field(Box::new(b.path(DefId(62), holder_ty)), sym_items),
        list_ty,
    );
    let field_recv = b.expr(
        HirExpressionKind::Field(Box::new(b.path(DefId(62), holder_ty)), sym_items),
        list_ty,
    );
    let rebind_via_field = b.func_item(
        DefId(60),
        sym_rebind_via_field,
        vec![
            b.mut_param(DefId(61), sym_xs, mut_list_ty),
            HirParam {
                def_id: DefId(62),
                name: sym_h,
                ty: mut_holder_ty,
                mode: HirParamMode::Mut,
                sponte: false,
                default: None,
                optional: false,
                span: b.span,
            },
        ],
        void_ty,
        vec![
            b.assign_stmt(field_lhs, b.path(DefId(61), list_ty)),
            b.append_stmt(b.path(DefId(61), list_ty), 7, sym_append, int_ty, void_ty),
            b.assign_stmt(
                b.path(DefId(61), list_ty),
                b.int_list(&[100], list_ty, int_ty),
            ),
            b.append_stmt(field_recv, 8, sym_append, int_ty, void_ty),
        ],
        vec![],
    );

    // @ public
    // fn public_mutate_then_rebind(mut list<int> xs) { xs.append(99); xs <- [10, 20] }
    let sym_public_mutate_then_rebind = interner.intern("public_mutate_then_rebind");
    let public_mutate_then_rebind = b.func_item(
        DefId(70),
        sym_public_mutate_then_rebind,
        vec![b.mut_param(DefId(71), sym_xs, mut_list_ty)],
        void_ty,
        vec![
            b.append_stmt(b.path(DefId(71), list_ty), 99, sym_append, int_ty, void_ty),
            b.assign_stmt(
                b.path(DefId(71), list_ty),
                b.int_list(&[10, 20], list_ty, int_ty),
            ),
        ],
        vec![HirAnnotation::with_fields(sym_public, vec![], b.span)],
    );

    // @ public
    // fn public_alias_only(mut list<int> xs) -> list<int> {
    //     mut list<int> y <- xs; y.append(99); xs <- [10, 20]; return y
    // }
    let sym_public_alias_only = interner.intern("public_alias_only");
    let public_alias_only = b.func_item(
        DefId(80),
        sym_public_alias_only,
        vec![b.mut_param(DefId(81), sym_xs, mut_list_ty)],
        list_ty,
        vec![
            b.local(DefId(82), sym_y, list_ty, b.path(DefId(81), list_ty), true),
            b.append_stmt(b.path(DefId(82), list_ty), 99, sym_append, int_ty, void_ty),
            b.assign_stmt(
                b.path(DefId(81), list_ty),
                b.int_list(&[10, 20], list_ty, int_ty),
            ),
            b.return_stmt(b.path(DefId(82), list_ty)),
        ],
        vec![HirAnnotation::with_fields(sym_public, vec![], b.span)],
    );

    let sym_a = interner.intern("a");
    let sym_b = interner.intern("b");
    let sym_b_alias = interner.intern("b_alias");
    let sym_c = interner.intern("c");
    let sym_c_alias = interner.intern("c_alias");
    let sym_c_y = interner.intern("c_y");
    let sym_e = interner.intern("e");
    let sym_e_alias = interner.intern("e_alias");
    let sym_e_y = interner.intern("e_y");
    let sym_f = interner.intern("f");
    let sym_hf = interner.intern("hf");
    let sym_p = interner.intern("p");
    let sym_p_alias = interner.intern("p_alias");
    let sym_q = interner.intern("q");
    let sym_q_y = interner.intern("q_y");
    let sym_grid = interner.intern("grid");
    let sym_rebind_and_check = interner.intern("rebind_and_check");
    let sym_v = interner.intern("v");
    let sym_id_int = interner.intern("id_int");
    let sym_next_idx = interner.intern("next_idx");
    let sym_mats = interner.intern("mats");
    let sym_calls = interner.intern("calls");
    let fn_int_to_int = types.intern(Type::Func(radix_types::FuncSig {
        type_params: vec![],
        params: vec![radix_types::ParamType {
            ty: int_ty,
            mode: radix_types::SemanticParamMode::Owned,
            optional: false,
            sponte: false,
        }],
        ret: int_ty,
        err: None,
        is_async: false,
        is_generator: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    }));
    let fn_unit_to_int = types.intern(Type::Func(radix_types::FuncSig {
        type_params: vec![],
        params: vec![],
        ret: int_ty,
        err: None,
        is_async: false,
        is_generator: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    }));
    let fn_mut_int_ret_int = types.intern(Type::Func(radix_types::FuncSig {
        type_params: vec![],
        params: vec![
            radix_types::ParamType {
                ty: mut_list_ty,
                mode: radix_types::SemanticParamMode::MutRef,
                optional: false,
                sponte: false,
            },
            radix_types::ParamType {
                ty: int_ty,
                mode: radix_types::SemanticParamMode::Owned,
                optional: false,
                sponte: false,
            },
        ],
        ret: int_ty,
        err: None,
        is_async: false,
        is_generator: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    }));
    let cube_ty = types.intern(Type::Array(grid_ty));
    let id_int = b.func_item(
        DefId(90),
        sym_id_int,
        vec![HirParam {
            def_id: DefId(91),
            name: sym_v,
            ty: int_ty,
            mode: HirParamMode::Owned,
            sponte: false,
            default: None,
            optional: false,
            span: b.span,
        }],
        int_ty,
        vec![b.return_stmt(b.path(DefId(91), int_ty))],
        vec![],
    );
    let rebind_and_check = b.func_item(
        DefId(92),
        sym_rebind_and_check,
        vec![
            b.mut_param(DefId(93), sym_xs, mut_list_ty),
            HirParam {
                def_id: DefId(94),
                name: sym_v,
                ty: int_ty,
                mode: HirParamMode::Owned,
                sponte: false,
                default: None,
                optional: false,
                span: b.span,
            },
        ],
        int_ty,
        vec![
            b.append_stmt(b.path(DefId(93), list_ty), 1, sym_append, int_ty, void_ty),
            b.assign_stmt(
                b.path(DefId(93), list_ty),
                b.int_list(&[30, 40], list_ty, int_ty),
            ),
            b.return_stmt(b.path(DefId(94), int_ty)),
        ],
        vec![],
    );
    let next_idx = b.func_item(
        DefId(95),
        sym_next_idx,
        vec![],
        int_ty,
        vec![b.return_stmt(b.int_lit(0, int_ty))],
        vec![],
    );
    let sym_nested_res = interner.intern("nested_res");
    let nested_grid_elem = b.expr(
        HirExpressionKind::Index(
            Box::new(b.path(DefId(116), grid_ty)),
            Box::new(b.int_lit(1, int_ty)),
        ),
        list_ty,
    );
    let mats_row0 = b.expr(
        HirExpressionKind::Array(vec![radix_hir::HirArrayElement::Expr(b.int_list(
            &[1, 2],
            list_ty,
            int_ty,
        ))]),
        grid_ty,
    );
    let mats_row1 = b.expr(
        HirExpressionKind::Array(vec![radix_hir::HirArrayElement::Expr(b.int_list(
            &[9, 9],
            list_ty,
            int_ty,
        ))]),
        grid_ty,
    );
    let mats_init = b.expr(
        HirExpressionKind::Array(vec![
            radix_hir::HirArrayElement::Expr(mats_row0),
            radix_hir::HirArrayElement::Expr(mats_row1),
        ]),
        cube_ty,
    );
    let mats_effectful_elem = b.expr(
        HirExpressionKind::Index(
            Box::new(b.expr(
                HirExpressionKind::Index(
                    Box::new(b.path(DefId(119), cube_ty)),
                    Box::new(b.call_expr(DefId(95), fn_unit_to_int, vec![], int_ty)),
                ),
                grid_ty,
            )),
            Box::new(b.int_lit(0, int_ty)),
        ),
        list_ty,
    );

    let sym_marker = interner.intern("marker");

    let empty_list = b.int_list(&[], list_ty, int_ty);
    let holder_init = b.expr(
        HirExpressionKind::Struct(DefId(1), vec![(sym_items, empty_list)]),
        holder_ty,
    );
    let grid_row0 = b.int_list(&[1, 2], list_ty, int_ty);
    let grid_row1 = b.int_list(&[3, 4], list_ty, int_ty);
    let grid_init = b.expr(
        HirExpressionKind::Array(vec![
            radix_hir::HirArrayElement::Expr(grid_row0),
            radix_hir::HirArrayElement::Expr(grid_row1),
        ]),
        grid_ty,
    );
    let grid_elem = b.expr(
        HirExpressionKind::Index(
            Box::new(b.path(DefId(116), grid_ty)),
            Box::new(b.int_lit(0, int_ty)),
        ),
        list_ty,
    );

    let entry_block = HirBlock::simple(
        vec![
            b.local(
                DefId(100),
                sym_a,
                list_ty,
                b.int_list(&[1, 2], list_ty, int_ty),
                true,
            ),
            b.stmt_expr(b.call_expr(
                DefId(10),
                fn_mut_void,
                vec![(Some(HirArgMarker::Mut), b.path(DefId(100), list_ty))],
                void_ty,
            )),
            b.local(
                DefId(101),
                sym_b,
                list_ty,
                b.int_list(&[1, 2], list_ty, int_ty),
                true,
            ),
            b.local(
                DefId(102),
                sym_b_alias,
                list_ty,
                b.path(DefId(101), list_ty),
                true,
            ),
            b.stmt_expr(b.call_expr(
                DefId(20),
                fn_mut_void,
                vec![(Some(HirArgMarker::Mut), b.path(DefId(101), list_ty))],
                void_ty,
            )),
            b.local(
                DefId(103),
                sym_c,
                list_ty,
                b.int_list(&[1, 2], list_ty, int_ty),
                true,
            ),
            b.local(
                DefId(104),
                sym_c_alias,
                list_ty,
                b.path(DefId(103), list_ty),
                true,
            ),
            b.local(
                DefId(105),
                sym_c_y,
                list_ty,
                b.call_expr(
                    DefId(30),
                    fn_mut_ret_list,
                    vec![(Some(HirArgMarker::Mut), b.path(DefId(103), list_ty))],
                    list_ty,
                ),
                false,
            ),
            b.local(
                DefId(106),
                sym_e,
                list_ty,
                b.int_list(&[1, 2], list_ty, int_ty),
                true,
            ),
            b.local(
                DefId(107),
                sym_e_alias,
                list_ty,
                b.path(DefId(106), list_ty),
                true,
            ),
            b.local(
                DefId(108),
                sym_e_y,
                list_ty,
                b.call_expr(
                    DefId(50),
                    fn_mut_ret_list,
                    vec![(Some(HirArgMarker::Mut), b.path(DefId(106), list_ty))],
                    list_ty,
                ),
                false,
            ),
            b.local(
                DefId(109),
                sym_f,
                list_ty,
                b.int_list(&[1, 2], list_ty, int_ty),
                true,
            ),
            b.local(DefId(110), sym_hf, holder_ty, holder_init, true),
            b.stmt_expr(b.call_expr(
                DefId(60),
                fn_mut_holder_void,
                vec![
                    (Some(HirArgMarker::Mut), b.path(DefId(109), list_ty)),
                    (Some(HirArgMarker::Mut), b.path(DefId(110), holder_ty)),
                ],
                void_ty,
            )),
            b.local(
                DefId(111),
                sym_p,
                list_ty,
                b.int_list(&[1, 2], list_ty, int_ty),
                true,
            ),
            b.local(
                DefId(112),
                sym_p_alias,
                list_ty,
                b.path(DefId(111), list_ty),
                true,
            ),
            b.stmt_expr(b.call_expr(
                DefId(70),
                fn_mut_void,
                vec![(Some(HirArgMarker::Mut), b.path(DefId(111), list_ty))],
                void_ty,
            )),
            b.local(
                DefId(113),
                sym_q,
                list_ty,
                b.int_list(&[1, 2], list_ty, int_ty),
                true,
            ),
            b.local(
                DefId(114),
                sym_q_y,
                list_ty,
                b.call_expr(
                    DefId(80),
                    fn_mut_ret_list,
                    vec![(Some(HirArgMarker::Mut), b.path(DefId(113), list_ty))],
                    list_ty,
                ),
                false,
            ),
            b.local(DefId(116), sym_grid, grid_ty, grid_init, true),
            b.stmt_expr(b.call_expr(
                DefId(40),
                fn_mut_void,
                vec![(Some(HirArgMarker::Mut), grid_elem)],
                void_ty,
            )),
            b.local(
                DefId(118),
                sym_nested_res,
                int_ty,
                b.call_expr(
                    DefId(92),
                    fn_mut_int_ret_int,
                    vec![
                        (Some(HirArgMarker::Mut), nested_grid_elem),
                        (
                            None,
                            b.call_expr(
                                DefId(90),
                                fn_int_to_int,
                                vec![(None, b.int_lit(41, int_ty))],
                                int_ty,
                            ),
                        ),
                    ],
                    int_ty,
                ),
                false,
            ),
            b.local(DefId(119), sym_mats, cube_ty, mats_init, true),
            b.local(DefId(120), sym_calls, int_ty, b.int_lit(0, int_ty), true),
            b.stmt_expr(b.call_expr(
                DefId(40),
                fn_mut_void,
                vec![(Some(HirArgMarker::Mut), mats_effectful_elem)],
                void_ty,
            )),
            b.local(
                DefId(121),
                sym_tm_res,
                int_ty,
                b.expr(
                    HirExpressionKind::MethodCall(
                        Box::new(b.path(DefId(110), holder_ty)),
                        sym_throwing_rebind_method,
                        vec![],
                        vec![HirCallArg {
                            name: None,
                            expr: b.expr(
                                HirExpressionKind::Index(
                                    Box::new(b.path(DefId(116), grid_ty)),
                                    Box::new(b.int_lit(0, int_ty)),
                                ),
                                list_ty,
                            ),
                            marker: Some(HirArgMarker::Mut),
                            spread: false,
                            span: b.span,
                        }],
                        None,
                    ),
                    int_ty,
                ),
                false,
            ),
            b.local(
                DefId(122),
                sym_tf_res,
                int_ty,
                b.call_expr(
                    DefId(96),
                    fn_mut_throws_int,
                    vec![(
                        Some(HirArgMarker::Mut),
                        b.expr(
                            HirExpressionKind::Index(
                                Box::new(b.path(DefId(116), grid_ty)),
                                Box::new(b.int_lit(1, int_ty)),
                            ),
                            list_ty,
                        ),
                    )],
                    int_ty,
                ),
                false,
            ),
            b.local(
                DefId(310),
                sym_grid_recv,
                grid_ty,
                b.expr(
                    HirExpressionKind::Array(vec![
                        radix_hir::HirArrayElement::Expr(b.int_list(&[1, 2], list_ty, int_ty)),
                        radix_hir::HirArrayElement::Expr(b.int_list(&[3, 4], list_ty, int_ty)),
                        radix_hir::HirArrayElement::Expr(b.int_list(&[5, 6], list_ty, int_ty)),
                        radix_hir::HirArrayElement::Expr(b.int_list(&[7, 8], list_ty, int_ty)),
                    ]),
                    grid_ty,
                ),
                true,
            ),
            b.local(
                DefId(311),
                sym_rm_plain,
                int_ty,
                b.expr(
                    HirExpressionKind::MethodCall(
                        Box::new(b.call_expr(DefId(303), fn_unit_to_holder, vec![], holder_ty)),
                        sym_plain_rebind_method,
                        vec![],
                        vec![HirCallArg {
                            name: None,
                            expr: b.expr(
                                HirExpressionKind::Index(
                                    Box::new(b.path(DefId(310), grid_ty)),
                                    Box::new(b.int_lit(0, int_ty)),
                                ),
                                list_ty,
                            ),
                            marker: Some(HirArgMarker::Mut),
                            spread: false,
                            span: b.span,
                        }],
                        None,
                    ),
                    int_ty,
                ),
                false,
            ),
            b.local(
                DefId(312),
                sym_rm_throw,
                int_ty,
                b.expr(
                    HirExpressionKind::MethodCall(
                        Box::new(b.call_expr(DefId(303), fn_unit_to_holder, vec![], holder_ty)),
                        sym_throwing_rebind_method,
                        vec![],
                        vec![HirCallArg {
                            name: None,
                            expr: b.expr(
                                HirExpressionKind::Index(
                                    Box::new(b.path(DefId(310), grid_ty)),
                                    Box::new(b.int_lit(1, int_ty)),
                                ),
                                list_ty,
                            ),
                            marker: Some(HirArgMarker::Mut),
                            spread: false,
                            span: b.span,
                        }],
                        None,
                    ),
                    int_ty,
                ),
                false,
            ),
            b.local(
                DefId(313),
                sym_rm_nested,
                int_ty,
                b.expr(
                    HirExpressionKind::MethodCall(
                        Box::new(b.call_expr(
                            DefId(304),
                            fn_mut_ret_holder,
                            vec![(
                                Some(HirArgMarker::Mut),
                                b.expr(
                                    HirExpressionKind::Index(
                                        Box::new(b.path(DefId(310), grid_ty)),
                                        Box::new(b.int_lit(2, int_ty)),
                                    ),
                                    list_ty,
                                ),
                            )],
                            holder_ty,
                        )),
                        sym_plain_rebind_method,
                        vec![],
                        vec![HirCallArg {
                            name: None,
                            expr: b.expr(
                                HirExpressionKind::Index(
                                    Box::new(b.path(DefId(310), grid_ty)),
                                    Box::new(b.int_lit(3, int_ty)),
                                ),
                                list_ty,
                            ),
                            marker: Some(HirArgMarker::Mut),
                            spread: false,
                            span: b.span,
                        }],
                        None,
                    ),
                    int_ty,
                ),
                false,
            ),
            b.local(DefId(117), sym_marker, int_ty, b.int_lit(0, int_ty), false),
        ],
        None,
        b.span,
    );

    let hir = HirModule {
        items: vec![
            holder_item,
            rebind_only,
            mutate_then_rebind,
            alias_local_then_rebind,
            inner_rebind,
            outer_alias_and_forward,
            rebind_via_field,
            public_mutate_then_rebind,
            public_alias_only,
            id_int,
            rebind_and_check,
            next_idx,
            throwing_rebind,
            make_holder,
            make_holder_rebind,
        ],
        entry: Some(entry_block),
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };

    // Verify library mode emission succeeds cleanly and keeps public ABI.
    let mut lib_codegen = SwiftCodegen::new(&hir, &types, &interner);
    lib_codegen.set_output_mode(OutputMode::Library, Some("Demo"));
    let lib_output = lib_codegen
        .generate(&hir, &types, &interner)
        .expect("library mode swift emit");
    let lib_code = &lib_output.code;
    assert!(
        lib_code.contains(
            "func _fabboxfn_public_mutate_then_rebind(xs _fabbox_p_xs: inout FaberRef<[Int]>)"
        ),
        "expected internal boxed shim for public function called with aliased local:\n{lib_code}"
    );
    assert!(
        lib_code.contains("public func public_mutate_then_rebind(xs _fabparam_p_xs: inout [Int])"),
        "expected public inout [Int] ABI wrapper:\n{lib_code}"
    );
    assert!(
        lib_code.contains("defer { _fabparam_p_xs = _fabbox_p_xs.value }"),
        "expected defer writeback from current box rather than _faborig_:\n{lib_code}"
    );
    assert!(
        !lib_code.contains("_faborig_"),
        "must not emit stale _faborig_ writeback:\n{lib_code}"
    );

    // Emit executable form, inject runtime checks, compile and execute with Swift 6.
    let codegen = SwiftCodegen::new(&hir, &types, &interner);
    let output = codegen
        .generate(&hir, &types, &interner)
        .expect("executable swift emit");
    let code = output.code;
    // Verify effectful nested index `mats[next_idx()][0]` evaluates `next_idx()` once
    // (one `func next_idx()` declaration plus one call site in the temp preamble).
    assert_eq!(
        code.matches("next_idx()").count(),
        2,
        "effectful nested index must evaluate next_idx() exactly once:\n{code}"
    );
    // Verify nested call argument `id_int(41)` does not inherit outer temp arg.
    assert!(
        code.contains("id_int(v: 41)"),
        "nested call must not inherit outer boxed-inout temp:\n{code}"
    );
    // Verify failable method and free helper emit a single outer try (no `try try`
    // and no nested `faberTryBang`).
    assert!(
        !code.contains("try try"),
        "failable call must not duplicate try prefix:\n{code}"
    );
    assert!(
        !code.contains("faberTryBang { faberTryBang"),
        "failable method call must not nest faberTryBang:\n{code}"
    );
    // Verify call-expression receivers do not steal the outer call's temp map.
    assert!(
        code.contains("make_holder().plain_rebind_method(xs: &_fabarg_"),
        "plain method on call receiver must pass boxed temp:\n{code}"
    );
    assert!(
        code.contains("make_holder().throwing_rebind_method(xs: &_fabarg_"),
        "failable method on call receiver must pass boxed temp:\n{code}"
    );
    assert!(
        code.contains("})().plain_rebind_method(xs: &_fabarg_"),
        "plain method on rebinding call receiver must keep outer boxed temp:\n{code}"
    );
    // Verify `async` callee receiving an unboxed non-local place refuses cleanly.
    let mut async_hir = hir.clone();
    if let HirItemKind::Function(func) = &mut async_hir.items[4].kind {
        func.is_async = true;
    }
    let async_codegen = SwiftCodegen::new(&async_hir, &types, &interner);
    let async_err = async_codegen
        .generate(&async_hir, &types, &interner)
        .expect_err("async rebind with unboxed grid[0] must refuse cleanly");
    assert!(
        async_err
            .args
            .iter()
            .any(|arg| arg.value == "swift_async_unboxed_mut_rebind_arg_unsupported_not_yet"),
        "unexpected async refusal: {async_err:?}"
    );
    let needle = "let l_marker: Int = 0";
    assert!(code.contains(needle), "missing marker local:\n{code}");
    let checks = concat!(
        "let l_marker: Int = 0\n",
        "precondition(l_a == [10, 20], \"rebind_only: \\(l_a)\")\n",
        "precondition(l_b == [10, 20], \"mutate_then_rebind b: \\(l_b)\")\n",
        "precondition(l_b_alias == [1, 2, 99], \"mutate_then_rebind b_alias: \\(l_b_alias)\")\n",
        "precondition(l_c == [10, 20], \"alias_local_then_rebind c: \\(l_c)\")\n",
        "precondition(l_c_alias == [1, 2, 99, 100], \"alias_local_then_rebind c_alias: \\(l_c_alias)\")\n",
        "precondition(l_c_y == [1, 2, 99, 100], \"alias_local_then_rebind c_y: \\(l_c_y)\")\n",
        "precondition(l_e == [50, 60], \"outer_alias_and_forward e: \\(l_e)\")\n",
        "precondition(l_e_alias == [1, 2, 7, 88], \"outer_alias_and_forward e_alias: \\(l_e_alias)\")\n",
        "precondition(l_e_y == [1, 2, 7, 88], \"outer_alias_and_forward e_y: \\(l_e_y)\")\n",
        "precondition(l_f == [100], \"rebind_via_field f: \\(l_f)\")\n",
        "precondition(l_hf.items == [1, 2, 7, 8], \"rebind_via_field hf.items: \\(l_hf.items)\")\n",
        "precondition(l_p == [10, 20], \"public_mutate_then_rebind p: \\(l_p)\")\n",
        "precondition(l_p_alias == [1, 2, 99], \"public_mutate_then_rebind p_alias: \\(l_p_alias)\")\n",
        "precondition(l_q == [10, 20], \"public_alias_only q: \\(l_q)\")\n",
        "precondition(l_q_y == [1, 2, 99], \"public_alias_only q_y: \\(l_q_y)\")\n",
        "var l_pub_plain: [Int] = [1, 2]\n",
        "public_mutate_then_rebind(xs: &l_pub_plain)\n",
        "precondition(l_pub_plain == [10, 20], \"public wrapper plain: \\(l_pub_plain)\")\n",
        "precondition(l_grid == [[70, 80], [90, 91]], \"grid element rebind: \\(l_grid)\")\n",
        "precondition(l_tm_res == 77, \"throwing method result: \\(l_tm_res)\")\n",
        "precondition(l_tf_res == 88, \"throwing free helper result: \\(l_tf_res)\")\n",
        "precondition(l_nested_res == 41, \"nested call arg leaked temp: \\(l_nested_res)\")\n",
        "precondition(l_mats == [[[50, 60]], [[9, 9]]], \"effectful nested index: \\(l_mats)\")\n",
        "precondition(l_grid_recv == [[11, 22], [70, 80], [31, 32], [11, 22]], \"call receiver method rebind: \\(l_grid_recv)\")\n",
        "precondition(l_rm_plain == 55, \"plain method on call receiver result: \\(l_rm_plain)\")\n",
        "precondition(l_rm_throw == 77, \"failable method on call receiver result: \\(l_rm_throw)\")\n",
        "precondition(l_rm_nested == 55, \"nested rebind receiver result: \\(l_rm_nested)\")\n",
    );
    let instrumented = code.replacen(needle, checks, 1);
    match crate::build::build(instrumented.clone()) {
        Ok(artifact) => {
            let dir = tempfile::tempdir().expect("tempdir");
            let bin_path = dir.path().join("mut_param_rebind");
            std::fs::write(&bin_path, artifact.bytes).expect("write swift binary");
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                std::fs::set_permissions(&bin_path, std::fs::Permissions::from_mode(0o755))
                    .expect("chmod swift binary");
            }
            let run = std::process::Command::new(&bin_path)
                .output()
                .expect("run compiled swift binary");
            assert!(
                run.status.success(),
                "compiled swift binary failed:\n{}\n--- swift ---\n{instrumented}",
                String::from_utf8_lossy(&run.stderr)
            );
        }
        Err(crate::build::BuildError::ToolchainUnavailable(_)) => {}
        Err(other) => panic!("swift build failed: {other:?}\n--- swift ---\n{instrumented}"),
    }
}
