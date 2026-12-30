//! Regression coverage for owned-parameter rebound alias classes.

use crate::module::RustCodegen;
use radix_codegen_shared::{Codegen, CodegenError};
use radix_hir::{
    DefId, HirBinOp, HirBlock, HirExpression, HirExpressionKind, HirField, HirFunction, HirId,
    HirItem, HirItemKind, HirLiteral, HirLocal, HirLocalSize, HirModule, HirParam, HirParamMode,
    HirStatement, HirStatementKind, HirStruct,
};
use radix_lexer::{Interner, Span};
use radix_syntax::{CallablePosture, DoDiscipline, FieldModifier};
use radix_types::{AccessMarker, Primitive, Type, TypeId, TypeTable};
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

fn expr(ids: &Ids, kind: HirExpressionKind, ty: TypeId) -> HirExpression {
    HirExpression {
        id: ids.hir(),
        kind,
        ty: Some(ty),
        span: span(),
    }
}

struct Fixture {
    hir: HirModule,
    types: TypeTable,
    interner: Interner,
    param_v: DefId,
    param_ty: TypeId,
}

fn build_fixture(
    param_mode: HirParamMode,
    param_marker: Option<AccessMarker>,
    optional: bool,
    sponte: bool,
    with_default: bool,
    write_through: bool,
) -> Fixture {
    let ids = Ids::new();
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let int = types.primitive(Primitive::Int);
    let void = types.primitive(Primitive::Void);
    let reg_def = ids.def();
    let reg_name = interner.intern("Reg");
    let field_name = interner.intern("value");
    let reg_ty = types.intern(Type::Struct(reg_def));
    let param_ty = match param_marker {
        Some(marker) => types.access_marker(marker, reg_ty),
        None => reg_ty,
    };

    let param_v = ids.def();
    let param_next = ids.def();
    let local_cur = ids.def();
    let v_name = interner.intern("v");
    let next_name = interner.intern("next");
    let cur_name = interner.intern("cur");
    let fn_name = interner.intern("step");

    let mut stmts = vec![HirStatement {
        id: ids.hir(),
        kind: HirStatementKind::Local(HirLocal {
            def_id: local_cur,
            name: cur_name,
            ty: Some(reg_ty),
            init: Some(expr(&ids, HirExpressionKind::Path(param_v), param_ty)),
            mutable: true,
            is_await: false,
            runtime_provided: false,
            await_store: None,
            size: HirLocalSize::None,
        }),
        span: span(),
    }];

    if write_through {
        let cur_field = expr(
            &ids,
            HirExpressionKind::Field(
                Box::new(expr(&ids, HirExpressionKind::Path(local_cur), reg_ty)),
                field_name,
            ),
            int,
        );
        let one = expr(&ids, HirExpressionKind::Literal(HirLiteral::Int(1)), int);
        stmts.push(HirStatement {
            id: ids.hir(),
            kind: HirStatementKind::Expr(expr(
                &ids,
                HirExpressionKind::Assign(Box::new(cur_field), Box::new(one)),
                void,
            )),
            span: span(),
        });
    }

    // Rebind `cur = next;`
    stmts.push(HirStatement {
        id: ids.hir(),
        kind: HirStatementKind::Expr(expr(
            &ids,
            HirExpressionKind::Assign(
                Box::new(expr(&ids, HirExpressionKind::Path(local_cur), reg_ty)),
                Box::new(expr(&ids, HirExpressionKind::Path(param_next), reg_ty)),
            ),
            void,
        )),
        span: span(),
    });

    // `return v.value + cur.value;`
    let read_v = expr(
        &ids,
        HirExpressionKind::Field(
            Box::new(expr(&ids, HirExpressionKind::Path(param_v), param_ty)),
            field_name,
        ),
        int,
    );
    let read_cur = expr(
        &ids,
        HirExpressionKind::Field(
            Box::new(expr(&ids, HirExpressionKind::Path(local_cur), reg_ty)),
            field_name,
        ),
        int,
    );
    let sum = expr(
        &ids,
        HirExpressionKind::Binary(HirBinOp::Add, Box::new(read_v), Box::new(read_cur)),
        int,
    );
    stmts.push(HirStatement {
        id: ids.hir(),
        kind: HirStatementKind::Return(Some(sum)),
        span: span(),
    });

    let default = with_default.then(|| expr(&ids, HirExpressionKind::Path(param_next), reg_ty));

    let struct_item = HirItem {
        annotations: Vec::new(),
        id: ids.hir(),
        def_id: reg_def,
        kind: HirItemKind::Struct(HirStruct {
            name: reg_name,
            type_params: Vec::new(),
            fields: vec![HirField {
                def_id: ids.def(),
                name: field_name,
                ty: int,
                modifier: Some(FieldModifier::Mut),
                sponte: false,
                annotations: Vec::new(),
                init: None,
                span: span(),
            }],
            methods: Vec::new(),
            implements: Vec::new(),
        }),
        span: span(),
    };

    let func_item = HirItem {
        annotations: Vec::new(),
        id: ids.hir(),
        def_id: ids.def(),
        kind: HirItemKind::Function(Box::new(HirFunction {
            name: fn_name,
            type_params: Vec::new(),
            params: vec![
                HirParam {
                    def_id: param_v,
                    name: v_name,
                    ty: param_ty,
                    optional,
                    sponte,
                    mode: param_mode,
                    default,
                    span: span(),
                },
                HirParam {
                    def_id: param_next,
                    name: next_name,
                    ty: reg_ty,
                    optional: false,
                    sponte: false,
                    mode: HirParamMode::Owned,
                    default: None,
                    span: span(),
                },
            ],
            cli_args: None,
            ret_ty: Some(int),
            err_ty: None,
            body: Some(HirBlock {
                statements: stmts,
                expr: None,
                span: span(),
                discipline: DoDiscipline::default(),
                breakable: None,
                end: None,
            }),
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
        })),
        span: span(),
    };

    let hir = HirModule {
        items: vec![struct_item, func_item],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };

    Fixture {
        hir,
        types,
        interner,
        param_v,
        param_ty,
    }
}

fn emit(fixture: &Fixture) -> Result<String, CodegenError> {
    let codegen = RustCodegen::new_with_types(&fixture.hir, &fixture.interner, &fixture.types);
    codegen
        .generate(&fixture.hir, &fixture.types, &fixture.interner)
        .map(|out| out.code)
}

fn issue_of(err: &CodegenError) -> Option<&str> {
    err.args
        .iter()
        .find(|arg| arg.name == "issue")
        .map(|arg| arg.value.as_str())
}

#[test]
fn owned_struct_param_rebound_alias_emits_rc_refcell_prologue() {
    let fixture = build_fixture(HirParamMode::Owned, None, false, false, false, true);
    let code = emit(&fixture).expect("owned struct param rebound alias should emit");
    assert!(
        code.contains("fn step(p_v: Reg, p_next: Reg) -> i64"),
        "expected owned parameter signature, got:\n{code}"
    );
    assert!(
        code.contains("let mut p_v = std::rc::Rc::new(std::cell::RefCell::new(p_v));"),
        "expected Rc<RefCell<_>> prologue shadow for p_v, got:\n{code}"
    );
    assert!(
        code.contains("let mut l_cur = std::rc::Rc::clone(&p_v);"),
        "expected alias to clone p_v carrier, got:\n{code}"
    );
    assert!(
        code.contains("l_cur = std::rc::Rc::new(std::cell::RefCell::new("),
        "expected rebind to re-wrap l_cur carrier, got:\n{code}"
    );
}

#[test]
fn owned_struct_param_rebound_alias_excluded_from_inferred_borrow() {
    let fixture = build_fixture(HirParamMode::Owned, None, false, false, false, false);
    let codegen = RustCodegen::new_with_types(&fixture.hir, &fixture.interner, &fixture.types);
    assert!(codegen.is_rebound_alias_cell(fixture.param_v));
    for bootstrap in [false, true] {
        let inferred = crate::param_borrow::infer_package_borrowed_params(
            &codegen,
            &fixture.hir,
            &fixture.types,
            bootstrap,
        );
        assert!(
            !inferred
                .borrowed
                .contains(&(fixture.param_v, fixture.param_ty)),
            "rebound-alias-cell param must not be inferred as borrowed (bootstrap={bootstrap})"
        );
    }
    let code = emit(&fixture).expect("owned struct param rebound alias should emit");
    assert!(
        code.contains("fn step(p_v: Reg, p_next: Reg) -> i64"),
        "expected owned parameter signature, got:\n{code}"
    );
}

#[test]
fn ref_struct_param_rebound_alias_remains_refused() {
    let fixture = build_fixture(
        HirParamMode::Ref,
        Some(AccessMarker::Ref),
        false,
        false,
        false,
        true,
    );
    let err = emit(&fixture).expect_err("ref param rebound alias must remain refused");
    assert_eq!(
        issue_of(&err),
        Some("rust_rebound_alias_param_source_unsupported_not_yet")
    );
}

#[test]
fn mut_struct_param_rebound_alias_remains_refused() {
    let fixture = build_fixture(
        HirParamMode::Mut,
        Some(AccessMarker::Mut),
        false,
        false,
        false,
        true,
    );
    let err = emit(&fixture).expect_err("mut param rebound alias must remain refused");
    assert_eq!(
        issue_of(&err),
        Some("rust_rebound_alias_param_source_unsupported_not_yet")
    );
}

#[test]
fn optional_struct_param_rebound_alias_remains_refused() {
    let fixture = build_fixture(HirParamMode::Owned, None, true, false, false, true);
    let err = emit(&fixture).expect_err("optional param rebound alias must remain refused");
    assert_eq!(
        issue_of(&err),
        Some("rust_rebound_alias_param_source_unsupported_not_yet")
    );
}

#[test]
fn defaulted_struct_param_rebound_alias_remains_refused() {
    let fixture = build_fixture(HirParamMode::Owned, None, false, false, true, true);
    let err = emit(&fixture).expect_err("defaulted param rebound alias must remain refused");
    assert_eq!(
        issue_of(&err),
        Some("rust_rebound_alias_param_source_unsupported_not_yet")
    );
}

#[test]
fn closure_param_rebound_alias_remains_refused() {
    let ids = Ids::new();
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let int = types.primitive(Primitive::Int);
    let void = types.primitive(Primitive::Void);
    let reg_def = ids.def();
    let reg_name = interner.intern("Reg");
    let field_name = interner.intern("value");
    let reg_ty = types.intern(Type::Struct(reg_def));
    let param_v = ids.def();
    let param_next = ids.def();
    let local_cur = ids.def();
    let closure_body = expr(
        &ids,
        HirExpressionKind::Block(HirBlock {
            statements: vec![
                HirStatement {
                    id: ids.hir(),
                    kind: HirStatementKind::Local(HirLocal {
                        def_id: local_cur,
                        name: interner.intern("cur"),
                        ty: Some(reg_ty),
                        init: Some(expr(&ids, HirExpressionKind::Path(param_v), reg_ty)),
                        mutable: true,
                        is_await: false,
                        runtime_provided: false,
                        await_store: None,
                        size: HirLocalSize::None,
                    }),
                    span: span(),
                },
                HirStatement {
                    id: ids.hir(),
                    kind: HirStatementKind::Expr(expr(
                        &ids,
                        HirExpressionKind::Assign(
                            Box::new(expr(&ids, HirExpressionKind::Path(local_cur), reg_ty)),
                            Box::new(expr(&ids, HirExpressionKind::Path(param_next), reg_ty)),
                        ),
                        void,
                    )),
                    span: span(),
                },
            ],
            expr: Some(Box::new(expr(
                &ids,
                HirExpressionKind::Field(
                    Box::new(expr(&ids, HirExpressionKind::Path(param_v), reg_ty)),
                    field_name,
                ),
                int,
            ))),
            span: span(),
            discipline: DoDiscipline::default(),
            breakable: None,
            end: None,
        }),
        int,
    );
    let closure_ty = types.function(radix_types::FuncSig {
        type_params: Vec::new(),
        params: vec![radix_types::ParamType {
            ty: reg_ty,
            mode: radix_types::SemanticParamMode::Owned,
            optional: false,
            sponte: false,
        }],
        ret: int,
        err: None,
        is_async: false,
        is_generator: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    });
    let closure = expr(
        &ids,
        HirExpressionKind::Closure(
            vec![HirParam {
                def_id: param_v,
                name: interner.intern("v"),
                ty: reg_ty,
                optional: false,
                sponte: false,
                mode: HirParamMode::Owned,
                default: None,
                span: span(),
            }],
            Some(int),
            None,
            Box::new(closure_body),
        ),
        closure_ty,
    );
    let hir = HirModule {
        items: vec![
            HirItem {
                annotations: Vec::new(),
                id: ids.hir(),
                def_id: reg_def,
                kind: HirItemKind::Struct(HirStruct {
                    name: reg_name,
                    type_params: Vec::new(),
                    fields: vec![HirField {
                        def_id: ids.def(),
                        name: field_name,
                        ty: int,
                        modifier: Some(FieldModifier::Mut),
                        sponte: false,
                        annotations: Vec::new(),
                        init: None,
                        span: span(),
                    }],
                    methods: Vec::new(),
                    implements: Vec::new(),
                }),
                span: span(),
            },
            HirItem {
                annotations: Vec::new(),
                id: ids.hir(),
                def_id: ids.def(),
                kind: HirItemKind::Function(Box::new(HirFunction {
                    name: interner.intern("outer"),
                    type_params: Vec::new(),
                    params: vec![HirParam {
                        def_id: param_next,
                        name: interner.intern("next"),
                        ty: reg_ty,
                        optional: false,
                        sponte: false,
                        mode: HirParamMode::Owned,
                        default: None,
                        span: span(),
                    }],
                    cli_args: None,
                    ret_ty: Some(closure_ty),
                    err_ty: None,
                    body: Some(HirBlock {
                        statements: vec![HirStatement {
                            id: ids.hir(),
                            kind: HirStatementKind::Return(Some(closure)),
                            span: span(),
                        }],
                        expr: None,
                        span: span(),
                        discipline: DoDiscipline::default(),
                        breakable: None,
                        end: None,
                    }),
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
                })),
                span: span(),
            },
        ],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let codegen = RustCodegen::new_with_types(&hir, &interner, &types);
    let err = codegen
        .generate(&hir, &types, &interner)
        .expect_err("closure param rebound alias must remain refused");
    assert_eq!(
        issue_of(&err),
        Some("rust_rebound_alias_param_source_unsupported_not_yet")
    );
}
