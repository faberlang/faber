use crate::SwiftCodegen;
use crate::expr::generate_slot_expr;
use radix_codegen_shared::CodeWriter;
use radix_hir::{
    DefId, HirBlock, HirExpression, HirExpressionKind, HirForMode, HirId, HirLiteral, HirLocal,
    HirLocalSize, HirLoopGuard, HirLoopGuardPolarity, HirModule, HirRangeKind, HirRangeStepFact,
    HirStatement, HirStatementKind,
};
use radix_lexer::{Interner, Span, Symbol};
use radix_types::{Primitive, Type, TypeId, TypeTable};

struct Builder {
    types: TypeTable,
    interner: Interner,
    next_hir: u32,
    next_def: u32,
    locals: Vec<HirStatement>,
    int_ty: TypeId,
    bool_ty: TypeId,
    list_int_ty: TypeId,
    range_int_ty: TypeId,
}

impl Builder {
    fn new() -> Self {
        let mut types = TypeTable::new();
        let int_ty = types.primitive(Primitive::Int);
        let bool_ty = types.primitive(Primitive::Bool);
        let list_int_ty = types.intern(Type::Array(int_ty));
        let range_int_ty = types.intervallum(int_ty);
        Self {
            types,
            interner: Interner::new(),
            next_hir: 1,
            next_def: 1,
            locals: Vec::new(),
            int_ty,
            bool_ty,
            list_int_ty,
            range_int_ty,
        }
    }

    fn hir_id(&mut self) -> HirId {
        let id = HirId(self.next_hir);
        self.next_hir += 1;
        id
    }

    fn local(&mut self, name: &str, ty: TypeId) -> (DefId, Symbol) {
        let def = DefId(self.next_def);
        self.next_def += 1;
        let sym = self.interner.intern(name);
        let id = self.hir_id();
        self.locals.push(HirStatement {
            id,
            kind: HirStatementKind::Local(HirLocal {
                def_id: def,
                name: sym,
                ty: Some(ty),
                init: None,
                mutable: false,
                is_await: false,
                runtime_provided: false,
                await_store: None,
                size: HirLocalSize::None,
            }),
            span: Span::new(0, 0),
        });
        (def, sym)
    }

    fn int_lit(&mut self, value: u64, span: Span) -> HirExpression {
        HirExpression {
            id: self.hir_id(),
            kind: HirExpressionKind::Literal(HirLiteral::Int(value)),
            ty: Some(self.int_ty),
            span,
        }
    }

    fn bool_lit(&mut self, value: bool, span: Span) -> HirExpression {
        HirExpression {
            id: self.hir_id(),
            kind: HirExpressionKind::Literal(HirLiteral::Bool(value)),
            ty: Some(self.bool_ty),
            span,
        }
    }

    fn path(&mut self, def: DefId, ty: TypeId, span: Span) -> HirExpression {
        HirExpression {
            id: self.hir_id(),
            kind: HirExpressionKind::Path(def),
            ty: Some(ty),
            span,
        }
    }

    fn call(&mut self, fn_name: &str, ret_ty: TypeId, span: Span) -> HirExpression {
        let (def, _) = self.local(fn_name, ret_ty);
        let callee = self.path(def, ret_ty, span);
        HirExpression {
            id: self.hir_id(),
            kind: HirExpressionKind::Call(Box::new(callee), vec![], vec![], None),
            ty: Some(ret_ty),
            span,
        }
    }

    fn range(
        &mut self,
        start: HirExpression,
        end: HirExpression,
        step: Option<HirExpression>,
        kind: HirRangeKind,
        implied_start: bool,
        span: Span,
    ) -> HirExpression {
        HirExpression {
            id: self.hir_id(),
            kind: HirExpressionKind::Range {
                start: Box::new(start),
                end: Box::new(end),
                step: step.map(Box::new),
                step_fact: HirRangeStepFact::Unknown,
                kind,
                descending: false,
                implied_start,
            },
            ty: Some(self.range_int_ty),
            span,
        }
    }

    fn expr_stmt(&mut self, expr: HirExpression) -> HirStatement {
        let span = expr.span;
        HirStatement {
            id: self.hir_id(),
            kind: HirStatementKind::Expr(expr),
            span,
        }
    }

    fn for_expr(
        &mut self,
        mode: HirForMode,
        coordinates: Vec<(DefId, Symbol)>,
        binding: (DefId, Symbol),
        iter: HirExpression,
        body: HirBlock,
        span: Span,
    ) -> HirExpression {
        HirExpression {
            id: self.hir_id(),
            kind: HirExpressionKind::For {
                mode,
                coordinates,
                filum: None,
                binding: binding.0,
                binding_name: binding.1,
                binding_ty: None,
                iter: Box::new(iter),
                guard_prelude_len: 0,
                guard: None,
                filter: None,
                body,
                mutable: false,
            },
            ty: None,
            span,
        }
    }

    fn lockstep_expr(
        &mut self,
        sources: Vec<HirExpression>,
        coordinates: Vec<(DefId, Symbol)>,
        bindings: Vec<(DefId, Symbol)>,
        body: HirBlock,
        span: Span,
    ) -> HirExpression {
        HirExpression {
            id: self.hir_id(),
            kind: HirExpressionKind::ForLockstep {
                sources,
                coordinates,
                bindings,
                guard_prelude_len: 0,
                guard: None,
                filter: None,
                body,
                mutable: false,
                thread: None,
            },
            ty: None,
            span,
        }
    }

    fn emit(&self, expr: &HirExpression) -> (String, bool) {
        let mut stmts = self.locals.clone();
        stmts.push(HirStatement {
            id: HirId(u32::MAX - 10),
            kind: HirStatementKind::Expr(expr.clone()),
            span: expr.span,
        });
        let module = HirModule {
            items: vec![],
            entry: Some(HirBlock::simple(stmts, None, Span::new(0, 0))),
            entry_annotations: vec![],
            entry_args_name: None,
            entry_is_async: false,
        };
        let codegen = SwiftCodegen::new(&module, &self.types, &self.interner);
        let mut writer = CodeWriter::new();
        generate_slot_expr(&codegen, expr, &mut writer).unwrap();
        assert!(codegen.product_frames.borrow().is_empty());
        (writer.finish(), codegen.uses_trap_helpers.get())
    }

    fn emit_pair(&self, first: &HirExpression, second: &HirExpression) -> String {
        let module = HirModule {
            items: vec![],
            entry: Some(HirBlock::simple(self.locals.clone(), None, Span::new(0, 0))),
            entry_annotations: vec![],
            entry_args_name: None,
            entry_is_async: false,
        };
        let codegen = SwiftCodegen::new(&module, &self.types, &self.interner);
        let mut writer = CodeWriter::new();
        generate_slot_expr(&codegen, first, &mut writer).unwrap();
        assert!(codegen.product_frames.borrow().is_empty());
        generate_slot_expr(&codegen, second, &mut writer).unwrap();
        assert!(codegen.product_frames.borrow().is_empty());
        writer.finish()
    }
}

#[test]
fn product_capture_collection_product_step_trap() {
    // for from xs with xs, inclusive bound() step stride() let x with i, j { ... }
    let mut b = Builder::new();
    let span = Span::new(10, 40);
    let xs = b.local("xs", b.list_int_ty);
    let x = b.local("x", b.int_ty);
    let i = b.local("i", b.int_ty);
    let j = b.local("j", b.int_ty);
    let zero = b.int_lit(0, span);
    let bound = b.call("bound", b.int_ty, span);
    let stride = b.call("stride", b.int_ty, span);
    let inner_range = b.range(
        zero,
        bound,
        Some(stride),
        HirRangeKind::Inclusive,
        true,
        span,
    );
    let inner = b.for_expr(
        HirForMode::Range,
        vec![],
        j,
        inner_range,
        HirBlock::simple(vec![], None, span),
        span,
    );
    let inner_stmt = b.expr_stmt(inner);
    let xs0 = b.path(xs.0, b.list_int_ty, span);
    let xs1 = b.path(xs.0, b.list_int_ty, span);
    let outer = b.lockstep_expr(
        vec![xs0, xs1],
        vec![],
        vec![x, i],
        HirBlock::simple(vec![inner_stmt], None, span),
        span,
    );
    let (swift, uses_trap) = b.emit(&outer);
    assert!(uses_trap);
    assert_eq!(swift.matches("bound()").count(), 1, "{swift}");
    assert_eq!(swift.matches("stride()").count(), 1, "{swift}");
    assert_eq!(
        swift
            .matches("faberFail(\"range step must be positive\", 70)")
            .count(),
        1,
        "{swift}"
    );
    let bound_pos = swift.find("bound()").unwrap();
    let stride_pos = swift.find("stride()").unwrap();
    let trap_pos = swift
        .find("faberFail(\"range step must be positive\", 70)")
        .unwrap();
    let equal_len_pos = swift.find(".count != ").unwrap();
    let outer_loop_pos = swift.find("for _fablockstep").unwrap();
    assert!(bound_pos < stride_pos && stride_pos < trap_pos, "{swift}");
    assert!(
        trap_pos < equal_len_pos && equal_len_pos < outer_loop_pos,
        "{swift}"
    );
}

#[test]
fn product_capture_mixed_inner_product_step_trap() {
    // for exclusive 0, from values() with inclusive bound() step stride() let i, x with j { ... }
    let mut b = Builder::new();
    let span = Span::new(20, 60);
    let i = b.local("i", b.int_ty);
    let x = b.local("x", b.int_ty);
    let j = b.local("j", b.int_ty);
    let z0 = b.int_lit(0, span);
    let z1 = b.int_lit(0, span);
    let outer_range = b.range(z0, z1, None, HirRangeKind::Exclusive, true, span);
    let values = b.call("values", b.list_int_ty, span);
    let z2 = b.int_lit(0, span);
    let bound = b.call("bound", b.int_ty, span);
    let stride = b.call("stride", b.int_ty, span);
    let inner_range = b.range(z2, bound, Some(stride), HirRangeKind::Inclusive, true, span);
    let inner = b.lockstep_expr(
        vec![values, inner_range],
        vec![],
        vec![x, j],
        HirBlock::simple(vec![], None, span),
        span,
    );
    let inner_stmt = b.expr_stmt(inner);
    let outer = b.for_expr(
        HirForMode::Range,
        vec![],
        i,
        outer_range,
        HirBlock::simple(vec![inner_stmt], None, span),
        span,
    );
    let (swift, uses_trap) = b.emit(&outer);
    assert!(uses_trap);
    assert_eq!(swift.matches("values()").count(), 1, "{swift}");
    assert_eq!(swift.matches("bound()").count(), 1, "{swift}");
    assert_eq!(swift.matches("stride()").count(), 1, "{swift}");
    assert_eq!(
        swift
            .matches("faberFail(\"range step must be positive\", 70)")
            .count(),
        1,
        "{swift}"
    );
    let values_pos = swift.find("values()").unwrap();
    let bound_pos = swift.find("bound()").unwrap();
    let stride_pos = swift.find("stride()").unwrap();
    let trap_pos = swift
        .find("faberFail(\"range step must be positive\", 70)")
        .unwrap();
    let outer_loop_pos = swift.find("for l_i in ").unwrap();
    assert!(
        values_pos < bound_pos && bound_pos < stride_pos && stride_pos < trap_pos,
        "{swift}"
    );
    assert!(trap_pos < outer_loop_pos, "{swift}");
    // Inner lockstep reuses the captured temps instead of re-capturing.
    let inner_body = &swift[outer_loop_pos..];
    assert!(inner_body.contains("_fabprod"), "{inner_body}");
}

#[test]
fn product_capture_mixed_product_step_trap() {
    // for from xs with 0‥0, inclusive bound() step stride() let x with i, j { ... }
    let mut b = Builder::new();
    let span = Span::new(30, 70);
    let xs = b.local("xs", b.list_int_ty);
    let x = b.local("x", b.int_ty);
    let i = b.local("i", b.int_ty);
    let j = b.local("j", b.int_ty);
    let z0 = b.int_lit(0, span);
    let z1 = b.int_lit(0, span);
    let r0 = b.range(z0, z1, None, HirRangeKind::Exclusive, false, span);
    let xs_expr = b.path(xs.0, b.list_int_ty, span);
    let z2 = b.int_lit(0, span);
    let bound = b.call("bound", b.int_ty, span);
    let stride = b.call("stride", b.int_ty, span);
    let inner_range = b.range(z2, bound, Some(stride), HirRangeKind::Inclusive, true, span);
    let inner = b.for_expr(
        HirForMode::Range,
        vec![],
        j,
        inner_range,
        HirBlock::simple(vec![], None, span),
        span,
    );
    let inner_stmt = b.expr_stmt(inner);
    let outer = b.lockstep_expr(
        vec![xs_expr, r0],
        vec![],
        vec![x, i],
        HirBlock::simple(vec![inner_stmt], None, span),
        span,
    );
    let (swift, uses_trap) = b.emit(&outer);
    assert!(uses_trap);
    assert_eq!(swift.matches("bound()").count(), 1, "{swift}");
    assert_eq!(swift.matches("stride()").count(), 1, "{swift}");
    assert_eq!(
        swift
            .matches("faberFail(\"range step must be positive\", 70)")
            .count(),
        1,
        "{swift}"
    );
    let bound_pos = swift.find("bound()").unwrap();
    let stride_pos = swift.find("stride()").unwrap();
    let trap_pos = swift
        .find("faberFail(\"range step must be positive\", 70)")
        .unwrap();
    let equal_len_pos = swift
        .find("iteration sources must have equal length")
        .unwrap();
    let outer_loop_pos = swift.find("for _fablockstep").unwrap();
    assert!(bound_pos < stride_pos && stride_pos < trap_pos, "{swift}");
    assert!(
        trap_pos < equal_len_pos && equal_len_pos < outer_loop_pos,
        "{swift}"
    );
}

#[test]
fn product_capture_mixed_product_entry_once() {
    // for from values() with 0‥2, inclusive bound() step stride() let x with i, j { ... }
    let mut b = Builder::new();
    let span = Span::new(40, 80);
    let x = b.local("x", b.int_ty);
    let i = b.local("i", b.int_ty);
    let j = b.local("j", b.int_ty);
    let values = b.call("values", b.list_int_ty, span);
    let z0 = b.int_lit(0, span);
    let two = b.int_lit(2, span);
    let r0 = b.range(z0, two, None, HirRangeKind::Exclusive, false, span);
    let z1 = b.int_lit(0, span);
    let bound = b.call("bound", b.int_ty, span);
    let stride = b.call("stride", b.int_ty, span);
    let inner_range = b.range(z1, bound, Some(stride), HirRangeKind::Inclusive, true, span);
    let inner = b.for_expr(
        HirForMode::Range,
        vec![],
        j,
        inner_range,
        HirBlock::simple(vec![], None, span),
        span,
    );
    let inner_stmt = b.expr_stmt(inner);
    let outer = b.lockstep_expr(
        vec![values, r0],
        vec![],
        vec![x, i],
        HirBlock::simple(vec![inner_stmt], None, span),
        span,
    );
    let (swift, uses_trap) = b.emit(&outer);
    assert!(uses_trap);
    assert_eq!(swift.matches("values()").count(), 1, "{swift}");
    assert_eq!(swift.matches("bound()").count(), 1, "{swift}");
    assert_eq!(swift.matches("stride()").count(), 1, "{swift}");
    assert_eq!(
        swift
            .matches("faberFail(\"range step must be positive\", 70)")
            .count(),
        1,
        "{swift}"
    );
    let values_pos = swift.find("values()").unwrap();
    let bound_pos = swift.find("bound()").unwrap();
    let stride_pos = swift.find("stride()").unwrap();
    let outer_loop_pos = swift.find("for _fablockstep").unwrap();
    assert!(values_pos < bound_pos && bound_pos < stride_pos, "{swift}");
    assert!(stride_pos < outer_loop_pos, "{swift}");
}

#[test]
fn product_capture_plain_nested_range_stays_per_iteration() {
    // Preserves nested-range-entry-per-iteration and empty-outer-skips-inner-step:
    // for exclusive 2, inclusive bound() step stride() let i, j { ... }
    let mut b = Builder::new();
    let span = Span::new(50, 90);
    let i = b.local("i", b.int_ty);
    let j = b.local("j", b.int_ty);
    let z0 = b.int_lit(0, span);
    let two = b.int_lit(2, span);
    let outer_range = b.range(z0, two, None, HirRangeKind::Exclusive, true, span);
    let z1 = b.int_lit(0, span);
    let bound = b.call("bound", b.int_ty, span);
    let stride = b.call("stride", b.int_ty, span);
    let inner_range = b.range(z1, bound, Some(stride), HirRangeKind::Inclusive, true, span);
    let inner = b.for_expr(
        HirForMode::Range,
        vec![],
        j,
        inner_range,
        HirBlock::simple(vec![], None, span),
        span,
    );
    let inner_stmt = b.expr_stmt(inner);
    let outer = b.for_expr(
        HirForMode::Range,
        vec![],
        i,
        outer_range,
        HirBlock::simple(vec![inner_stmt], None, span),
        span,
    );
    let (swift, _) = b.emit(&outer);
    assert!(!swift.contains("_fabprod"), "{swift}");
    let outer_loop_pos = swift.find("for l_i in ").unwrap();
    let bound_pos = swift.find("bound()").unwrap();
    let stride_pos = swift.find("stride()").unwrap();
    let trap_pos = swift
        .find("faberFail(\"range step must be positive\", 70)")
        .unwrap();
    assert!(
        outer_loop_pos < trap_pos && outer_loop_pos < bound_pos && bound_pos < stride_pos,
        "{swift}"
    );
}

#[test]
fn product_capture_uncommitted_suffix_and_guard_boundary() {
    // Uncommitted collection suffix stays inside the outer loop body:
    // for from xs, from ys let x, y { ... }
    let mut b = Builder::new();
    let span = Span::new(60, 100);
    let x = b.local("x", b.int_ty);
    let y = b.local("y", b.int_ty);
    let xs = b.call("xs", b.list_int_ty, span);
    let ys = b.call("ys", b.list_int_ty, span);
    let inner = b.for_expr(
        HirForMode::From,
        vec![],
        y,
        ys,
        HirBlock::simple(vec![], None, span),
        span,
    );
    let inner_stmt = b.expr_stmt(inner);
    let outer = b.for_expr(
        HirForMode::From,
        vec![],
        x,
        xs,
        HirBlock::simple(vec![inner_stmt], None, span),
        span,
    );
    let (swift, _) = b.emit(&outer);
    assert!(!swift.contains("_fabprod"), "{swift}");
    assert!(
        swift.find("for l_x in ").unwrap() < swift.find("ys()").unwrap(),
        "{swift}"
    );

    // Guard/filter boundary: inner range after a filtered clause is not hoisted.
    let mut b2 = Builder::new();
    let span2 = Span::new(70, 110);
    let x2 = b2.local("x", b2.int_ty);
    let i2 = b2.local("i", b2.int_ty);
    let j2 = b2.local("j", b2.int_ty);
    let xs2 = b2.call("xs", b2.list_int_ty, span2);
    let z0 = b2.int_lit(0, span2);
    let b_one = b2.call("first_bound", b2.int_ty, span2);
    let s_one = b2.call("first_step", b2.int_ty, span2);
    let r_one = b2.range(z0, b_one, Some(s_one), HirRangeKind::Inclusive, true, span2);
    let z1 = b2.int_lit(0, span2);
    let b_two = b2.call("second_bound", b2.int_ty, span2);
    let s_two = b2.call("second_step", b2.int_ty, span2);
    let r_two = b2.range(z1, b_two, Some(s_two), HirRangeKind::Inclusive, true, span2);
    let inner_two = b2.for_expr(
        HirForMode::Range,
        vec![],
        j2,
        r_two,
        HirBlock::simple(vec![], None, span2),
        span2,
    );
    let inner_two_stmt = b2.expr_stmt(inner_two);
    let mut inner_one = b2.for_expr(
        HirForMode::Range,
        vec![],
        i2,
        r_one,
        HirBlock::simple(vec![inner_two_stmt], None, span2),
        span2,
    );
    if let HirExpressionKind::For { filter, guard, .. } = &mut inner_one.kind {
        *filter = Some(Box::new(b2.bool_lit(true, span2)));
        *guard = Some(HirLoopGuard {
            polarity: HirLoopGuardPolarity::While,
            cond: Box::new(b2.bool_lit(true, span2)),
        });
    }
    let inner_one_stmt = b2.expr_stmt(inner_one);
    let outer2 = b2.for_expr(
        HirForMode::From,
        vec![],
        x2,
        xs2,
        HirBlock::simple(vec![inner_one_stmt], None, span2),
        span2,
    );
    let (swift2, _) = b2.emit(&outer2);
    let outer_loop_pos = swift2.find("for l_x in ").unwrap();
    assert!(
        swift2.find("first_bound()").unwrap() < outer_loop_pos,
        "{swift2}"
    );
    assert!(
        swift2.find("first_step()").unwrap() < outer_loop_pos,
        "{swift2}"
    );
    assert!(
        swift2.find("second_bound()").unwrap() > outer_loop_pos,
        "{swift2}"
    );
    assert!(
        swift2.find("second_step()").unwrap() > outer_loop_pos,
        "{swift2}"
    );
}

#[test]
fn product_capture_dependent_suffix_and_sibling_isolation() {
    // Dependent partial prefix in lockstep:
    // for from xs, from ys with inclusive bound() step stride() with dep(x) let x, y with i with z { ... }
    let mut b = Builder::new();
    let span = Span::new(80, 120);
    let x = b.local("x", b.int_ty);
    let y = b.local("y", b.int_ty);
    let i = b.local("i", b.int_ty);
    let z = b.local("z", b.int_ty);
    let xs = b.call("xs", b.list_int_ty, span);
    let ys = b.call("ys", b.list_int_ty, span);
    let z0 = b.int_lit(0, span);
    let bound = b.call("bound", b.int_ty, span);
    let stride = b.call("stride", b.int_ty, span);
    let range = b.range(z0, bound, Some(stride), HirRangeKind::Inclusive, true, span);
    let dep_fn = b.local("dep", b.list_int_ty);
    let dep_callee = b.path(dep_fn.0, b.list_int_ty, span);
    let dep_arg = b.path(x.0, b.int_ty, span);
    let dep_call = HirExpression {
        id: b.hir_id(),
        kind: HirExpressionKind::Call(
            Box::new(dep_callee),
            vec![],
            vec![radix_hir::HirCallArg {
                name: None,
                spread: false,
                expr: dep_arg,
                marker: None,
                span,
            }],
            None,
        ),
        ty: Some(b.list_int_ty),
        span,
    };
    let inner = b.lockstep_expr(
        vec![ys, range, dep_call],
        vec![],
        vec![y, i, z],
        HirBlock::simple(vec![], None, span),
        span,
    );
    let inner_stmt = b.expr_stmt(inner);
    let first = b.for_expr(
        HirForMode::From,
        vec![],
        x,
        xs,
        HirBlock::simple(vec![inner_stmt], None, span),
        span,
    );

    // Sibling loop must not see any captured temps from the first product.
    let s_xs = b.call("sib_xs", b.list_int_ty, Span::new(130, 160));
    let s_x = b.local("sx", b.int_ty);
    let second = b.for_expr(
        HirForMode::From,
        vec![],
        s_x,
        s_xs,
        HirBlock::simple(vec![], None, Span::new(130, 160)),
        Span::new(130, 160),
    );
    let swift = b.emit_pair(&first, &second);
    let first_loop_pos = swift.find("for l_x in ").unwrap();
    let sib_loop_pos = swift.find("for l_sx in ").unwrap();
    assert_eq!(swift.matches("ys()").count(), 1, "{swift}");
    assert_eq!(swift.matches("bound()").count(), 1, "{swift}");
    assert_eq!(swift.matches("stride()").count(), 1, "{swift}");
    assert!(swift.find("ys()").unwrap() < first_loop_pos, "{swift}");
    assert!(swift.find("bound()").unwrap() < first_loop_pos, "{swift}");
    assert!(swift.find("stride()").unwrap() < first_loop_pos, "{swift}");
    assert!(swift.find("dep(").unwrap() > first_loop_pos, "{swift}");
    assert!(!swift[sib_loop_pos..].contains("_fabprod"), "{swift}");
}

#[test]
fn product_capture_unsupported_alias_and_coord_root() {
    // 1. Unsupported map suffix stops capture before the map and later range.
    let mut b = Builder::new();
    let span = Span::new(170, 210);
    let map_ty = b.types.intern(Type::Map(b.int_ty, b.int_ty));
    let x = b.local("x", b.int_ty);
    let m = b.local("m", b.int_ty);
    let j = b.local("j", b.int_ty);
    let xs = b.call("xs", b.list_int_ty, span);
    let map_expr = b.call("entries", map_ty, span);
    let z0 = b.int_lit(0, span);
    let bound = b.call("bound", b.int_ty, span);
    let stride = b.call("stride", b.int_ty, span);
    let range = b.range(z0, bound, Some(stride), HirRangeKind::Inclusive, true, span);
    let inner_range = b.for_expr(
        HirForMode::Range,
        vec![],
        j,
        range,
        HirBlock::simple(vec![], None, span),
        span,
    );
    let inner_range_stmt = b.expr_stmt(inner_range);
    let inner_map = b.for_expr(
        HirForMode::From,
        vec![],
        m,
        map_expr,
        HirBlock::simple(vec![inner_range_stmt], None, span),
        span,
    );
    let inner_map_stmt = b.expr_stmt(inner_map);
    let outer = b.for_expr(
        HirForMode::From,
        vec![],
        x,
        xs,
        HirBlock::simple(vec![inner_map_stmt], None, span),
        span,
    );
    let (swift, _) = b.emit(&outer);
    let outer_pos = swift.find("for l_x in ").unwrap();
    assert!(!swift[..outer_pos].contains("_fabprod"), "{swift}");
    assert!(swift.find("entries()").unwrap() > outer_pos, "{swift}");
    assert!(swift.find("bound()").unwrap() > outer_pos, "{swift}");

    // 2. Immutable alias prelude stays in outer body and marks the alias as prior state.
    let mut b2 = Builder::new();
    let span2 = Span::new(220, 260);
    let x2 = b2.local("x", b2.int_ty);
    let alias_def = DefId(b2.next_def);
    b2.next_def += 1;
    let alias_sym = b2.interner.intern("alias_x");
    let alias_init = b2.path(x2.0, b2.int_ty, span2);
    let alias_stmt = HirStatement {
        id: b2.hir_id(),
        kind: HirStatementKind::Local(HirLocal {
            def_id: alias_def,
            name: alias_sym,
            ty: Some(b2.int_ty),
            init: Some(alias_init),
            mutable: false,
            is_await: false,
            runtime_provided: false,
            await_store: None,
            size: HirLocalSize::None,
        }),
        span: span2,
    };
    let j2 = b2.local("j", b2.int_ty);
    let z1 = b2.int_lit(0, span2);
    let alias_ref = b2.path(alias_def, b2.int_ty, span2);
    let stride2 = b2.call("stride", b2.int_ty, span2);
    let dep_range = b2.range(
        z1,
        alias_ref,
        Some(stride2),
        HirRangeKind::Inclusive,
        true,
        span2,
    );
    let inner2 = b2.for_expr(
        HirForMode::Range,
        vec![],
        j2,
        dep_range,
        HirBlock::simple(vec![], None, span2),
        span2,
    );
    let inner2_stmt = b2.expr_stmt(inner2);
    let xs2 = b2.call("xs", b2.list_int_ty, span2);
    let outer2 = b2.for_expr(
        HirForMode::From,
        vec![],
        x2,
        xs2,
        HirBlock::simple(vec![alias_stmt, inner2_stmt], None, span2),
        span2,
    );
    let (swift2, _) = b2.emit(&outer2);
    assert!(!swift2.contains("_fabprod"), "{swift2}");
    let outer2_pos = swift2.find("for l_x in ").unwrap();
    assert!(
        swift2
            .find("let l_alias_x")
            .unwrap_or_else(|| panic!("{swift2}"))
            > outer2_pos,
        "{swift2}"
    );
    assert!(swift2.find("stride()").unwrap() > outer2_pos, "{swift2}");

    // 3. Coordinate-bearing range root hoists a same-span range continuation.
    let mut b3 = Builder::new();
    let span3 = Span::new(270, 310);
    let coord = b3.local("k", b3.int_ty);
    let i3 = b3.local("i", b3.int_ty);
    let j3 = b3.local("j", b3.int_ty);
    let z2 = b3.int_lit(0, span3);
    let z3 = b3.int_lit(0, span3);
    let outer_range = b3.range(z2, z3, None, HirRangeKind::Exclusive, true, span3);
    let z4 = b3.int_lit(0, span3);
    let bound3 = b3.call("bound", b3.int_ty, span3);
    let stride3 = b3.call("stride", b3.int_ty, span3);
    let inner_range3 = b3.range(
        z4,
        bound3,
        Some(stride3),
        HirRangeKind::Inclusive,
        true,
        span3,
    );
    let inner3 = b3.for_expr(
        HirForMode::Range,
        vec![],
        j3,
        inner_range3,
        HirBlock::simple(vec![], None, span3),
        span3,
    );
    let inner3_stmt = b3.expr_stmt(inner3);
    let outer3 = b3.for_expr(
        HirForMode::Range,
        vec![coord],
        i3,
        outer_range,
        HirBlock::simple(vec![inner3_stmt], None, span3),
        span3,
    );
    let (swift3, uses_trap3) = b3.emit(&outer3);
    assert!(uses_trap3);
    let trap3 = swift3
        .find("faberFail(\"range step must be positive\", 70)")
        .unwrap();
    let loop3 = swift3.find("for l_i in ").unwrap();
    assert!(trap3 < loop3, "{swift3}");
    assert_eq!(swift3.matches("bound()").count(), 1, "{swift3}");
    assert_eq!(swift3.matches("stride()").count(), 1, "{swift3}");

    // 4. Collection-only lockstep inner consumes held collections committed by a later range.
    let mut b4 = Builder::new();
    let span4 = Span::new(320, 360);
    let x4 = b4.local("x", b4.int_ty);
    let a4 = b4.local("a", b4.int_ty);
    let b_var = b4.local("b", b4.int_ty);
    let j4 = b4.local("j", b4.int_ty);
    let xs4 = b4.call("xs", b4.list_int_ty, span4);
    let ys4 = b4.call("ys", b4.list_int_ty, span4);
    let zs4 = b4.call("zs", b4.list_int_ty, span4);
    let z5 = b4.int_lit(0, span4);
    let bound4 = b4.call("bound", b4.int_ty, span4);
    let stride4 = b4.call("stride", b4.int_ty, span4);
    let r4 = b4.range(
        z5,
        bound4,
        Some(stride4),
        HirRangeKind::Inclusive,
        true,
        span4,
    );
    let inner_r4 = b4.for_expr(
        HirForMode::Range,
        vec![],
        j4,
        r4,
        HirBlock::simple(vec![], None, span4),
        span4,
    );
    let inner_r4_stmt = b4.expr_stmt(inner_r4);
    let inner_ls4 = b4.lockstep_expr(
        vec![ys4, zs4],
        vec![],
        vec![a4, b_var],
        HirBlock::simple(vec![inner_r4_stmt], None, span4),
        span4,
    );
    let inner_ls4_stmt = b4.expr_stmt(inner_ls4);
    let outer4 = b4.for_expr(
        HirForMode::From,
        vec![],
        x4,
        xs4,
        HirBlock::simple(vec![inner_ls4_stmt], None, span4),
        span4,
    );
    let (swift4, uses_trap4) = b4.emit(&outer4);
    assert!(uses_trap4);
    let loop4 = swift4.find("for l_x in ").unwrap();
    assert_eq!(swift4.matches("ys()").count(), 1, "{swift4}");
    assert_eq!(swift4.matches("zs()").count(), 1, "{swift4}");
    assert_eq!(swift4.matches("bound()").count(), 1, "{swift4}");
    assert_eq!(swift4.matches("stride()").count(), 1, "{swift4}");
    assert!(swift4.find("ys()").unwrap() < loop4, "{swift4}");
    assert!(swift4.find("zs()").unwrap() < loop4, "{swift4}");
    assert!(swift4.find("bound()").unwrap() < loop4, "{swift4}");
    assert!(swift4.find("stride()").unwrap() < loop4, "{swift4}");
}
