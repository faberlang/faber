//! Rust emission and runtime pins for `return thread` (`redde filum`) in sequential lane loops.

use crate::expr::{ExprEmitPolicy, generate_expr_with_policy};
use crate::module::RustCodegen;
use radix_codegen_shared::{CodeWriter, CodegenError};
use radix_hir::{
    DefId, HirBinOp, HirBlock, HirCallArg, HirCatch, HirExpression, HirExpressionKind as E,
    HirFilum, HirFilumMode, HirForMode, HirId, HirLiteral, HirLocal, HirModule, HirRangeKind,
    HirStatement, HirStatementKind,
};
use radix_lexer::{Interner, Span, Symbol};
use radix_types::{Primitive, Type, TypeId, TypeTable};

struct Builder {
    interner: Interner,
    types: TypeTable,
    int_ty: TypeId,
    bool_ty: TypeId,
    void_ty: TypeId,
    str_ty: TypeId,
    list_ty: TypeId,
    next_id: u32,
    span: Span,
}

impl Builder {
    fn new() -> Self {
        let mut types = TypeTable::new();
        let int_ty = types.primitive(Primitive::Int);
        let bool_ty = types.primitive(Primitive::Bool);
        let void_ty = types.primitive(Primitive::Void);
        let str_ty = types.primitive(Primitive::String);
        let list_ty = types.intern(Type::Array(int_ty));
        Self {
            interner: Interner::new(),
            types,
            int_ty,
            bool_ty,
            void_ty,
            str_ty,
            list_ty,
            next_id: 1,
            span: Span::new(0, 1),
        }
    }

    fn id(&mut self) -> HirId {
        let id = HirId(self.next_id);
        self.next_id += 1;
        id
    }

    fn sym(&mut self, name: &str) -> Symbol {
        self.interner.intern(name)
    }

    fn expr(&mut self, kind: E, ty: Option<TypeId>) -> HirExpression {
        HirExpression {
            id: self.id(),
            kind,
            ty,
            span: self.span,
        }
    }

    fn stmt(&mut self, kind: HirStatementKind) -> HirStatement {
        HirStatement {
            id: self.id(),
            kind,
            span: self.span,
        }
    }

    fn int(&mut self, value: u64) -> HirExpression {
        self.expr(E::Literal(HirLiteral::Int(value)), Some(self.int_ty))
    }

    fn path(&mut self, def: DefId, ty: TypeId) -> HirExpression {
        self.expr(E::Path(def), Some(ty))
    }

    fn eq(&mut self, lhs: HirExpression, rhs: HirExpression) -> HirExpression {
        self.expr(
            E::Binary(HirBinOp::Eq, Box::new(lhs), Box::new(rhs)),
            Some(self.bool_ty),
        )
    }

    fn bin(&mut self, op: HirBinOp, lhs: HirExpression, rhs: HirExpression) -> HirExpression {
        self.expr(
            E::Binary(op, Box::new(lhs), Box::new(rhs)),
            Some(self.int_ty),
        )
    }

    fn range(&mut self, start: u64, end: u64) -> HirExpression {
        let s = self.int(start);
        let e = self.int(end);
        self.expr(
            E::Range {
                start: Box::new(s),
                end: Box::new(e),
                step: None,
                implied_start: false,
                descending: false,
                kind: HirRangeKind::Exclusive,
                step_fact: radix_hir::HirRangeStepFact::Absent,
            },
            None,
        )
    }

    fn if_then(&mut self, cond: HirExpression, then_stmts: Vec<HirStatement>) -> HirStatement {
        let then_block = HirBlock::simple(then_stmts, None, self.span);
        let expr = self.expr(
            E::If {
                cond: Box::new(cond),
                then_block,
                then_catch: None,
                else_block: None,
            },
            Some(self.void_ty),
        );
        self.stmt(HirStatementKind::Expr(expr))
    }

    fn record_call(&mut self, record: DefId, value: HirExpression) -> HirStatement {
        let callee = self.path(record, self.void_ty);
        let call = self.expr(
            E::Call(
                Box::new(callee),
                Vec::new(),
                vec![HirCallArg {
                    name: None,
                    spread: false,
                    marker: None,
                    expr: value,
                    span: self.span,
                }],
                None,
            ),
            Some(self.void_ty),
        );
        self.stmt(HirStatementKind::Expr(call))
    }

    fn for_range(
        &mut self,
        binding: DefId,
        binding_name: Symbol,
        start: u64,
        end: u64,
        filum: bool,
        statements: Vec<HirStatement>,
    ) -> HirExpression {
        let iter = self.range(start, end);
        let body = HirBlock::simple(statements, None, self.span);
        self.expr(
            E::For {
                mode: HirForMode::Range,
                coordinates: Vec::new(),
                binding,
                binding_name,
                binding_ty: Some(self.int_ty),
                mutable: false,
                filum: filum.then_some(HirFilum {
                    mode: HirFilumMode::Lane,
                    domain: 1,
                }),
                iter: Box::new(iter),
                guard_prelude_len: 0,
                guard: None,
                filter: None,
                body,
            },
            Some(self.void_ty),
        )
    }

    fn emit_with_out(
        &self,
        out: DefId,
        out_sym: Symbol,
        expr: &HirExpression,
    ) -> Result<String, CodegenError> {
        let out_local = HirStatement {
            id: HirId(9_000),
            kind: HirStatementKind::Local(HirLocal {
                def_id: out,
                name: out_sym,
                ty: Some(self.list_ty),
                init: None,
                mutable: true,
                is_await: false,
                runtime_provided: false,
                await_store: None,
                size: radix_hir::HirLocalSize::default(),
            }),
            span: self.span,
        };
        let hir = HirModule {
            items: Vec::new(),
            entry: Some(HirBlock::simple(
                vec![out_local],
                Some(Box::new(expr.clone())),
                self.span,
            )),
            entry_annotations: Vec::new(),
            entry_args_name: None,
            entry_is_async: false,
        };
        let codegen = RustCodegen::new_with_types(&hir, &self.interner, &self.types);
        let mut writer = CodeWriter::new();
        generate_expr_with_policy(
            &codegen,
            expr,
            &self.types,
            &mut writer,
            ExprEmitPolicy::new(false, false, false),
        )?;
        Ok(writer.finish())
    }
}

fn rustc_compile_and_run(source: &str) {
    static NEXT_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let dir = std::env::temp_dir().join(format!(
        "faber-return-thread-{}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos(),
        NEXT_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let input = dir.join("main.rs");
    let binary = dir.join("probe");
    std::fs::write(&input, source).unwrap();
    let compile = std::process::Command::new("rustc")
        .args(["--edition=2024", "-D", "warnings"])
        .arg(&input)
        .arg("-o")
        .arg(&binary)
        .output()
        .unwrap();
    assert!(
        compile.status.success(),
        "rustc failed:\n{}\n--- source ---\n{source}",
        String::from_utf8_lossy(&compile.stderr)
    );
    let run = std::process::Command::new(&binary).output().unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    assert!(
        run.status.success(),
        "probe failed:\n{}",
        String::from_utf8_lossy(&run.stderr)
    );
}

#[test]
fn return_thread_lowers_to_scoped_lane_exit_label() {
    let mut b = Builder::new();
    let out = DefId(1);
    let i = DefId(2);
    let j = DefId(3);
    let k = DefId(4);
    let err_def = DefId(5);
    let out_sym = b.sym("out");
    let i_sym = b.sym("i");
    let j_sym = b.sym("j");
    let k_sym = b.sym("k");
    let err_sym = b.sym("e");

    // 1. Direct `return thread` exits only the current lane.
    let i_eq_2 = {
        let lhs = b.path(i, b.int_ty);
        let rhs = b.int(2);
        b.eq(lhs, rhs)
    };
    let ret_thread = b.stmt(HirStatementKind::ReturnThread(None));
    let skip_lane = b.if_then(i_eq_2, vec![ret_thread]);
    let i_val = b.path(i, b.int_ty);
    let push_i = b.record_call(out, i_val);
    let direct = b.for_range(i, i_sym, 0, 4, true, vec![skip_lane, push_i]);
    let direct_rs = b
        .emit_with_out(out, out_sym, &direct)
        .expect("direct return thread emits");
    assert!(
        direct_rs.contains("'__lane_exit_0: {"),
        "expected labeled lane block:\n{direct_rs}"
    );
    assert!(
        direct_rs.contains("break '__lane_exit_0;"),
        "expected labeled break:\n{direct_rs}"
    );
    assert!(
        !direct_rs.contains("return;"),
        "must not emit function return:\n{direct_rs}"
    );
    assert!(
        !direct_rs.contains("break;"),
        "must not emit unlabeled break:\n{direct_rs}"
    );

    // 2. Nested ordinary loop inside a thread lane:
    //    - j == 2 continues inner loop only
    //    - j == 3 breaks inner loop only
    //    - i == 2 && j == 1 returns from the outer lane (skips remaining j and post-loop push)
    let j_eq_2 = {
        let lhs = b.path(j, b.int_ty);
        let rhs = b.int(2);
        b.eq(lhs, rhs)
    };
    let inner_cont = b.stmt(HirStatementKind::Continue(None));
    let if_cont = b.if_then(j_eq_2, vec![inner_cont]);
    let j_eq_3 = {
        let lhs = b.path(j, b.int_ty);
        let rhs = b.int(3);
        b.eq(lhs, rhs)
    };
    let inner_brk = b.stmt(HirStatementKind::Break(None));
    let if_brk = b.if_then(j_eq_3, vec![inner_brk]);
    let lane_cond = {
        let i_path = b.path(i, b.int_ty);
        let two = b.int(2);
        let ci = b.eq(i_path, two);
        let j_path = b.path(j, b.int_ty);
        let one = b.int(1);
        let cj = b.eq(j_path, one);
        b.expr(
            E::Binary(HirBinOp::And, Box::new(ci), Box::new(cj)),
            Some(b.bool_ty),
        )
    };
    let inner_ret = b.stmt(HirStatementKind::ReturnThread(None));
    let if_ret = b.if_then(lane_cond, vec![inner_ret]);
    let encoded_ij = {
        let i_path = b.path(i, b.int_ty);
        let ten = b.int(10);
        let scaled = b.bin(HirBinOp::Mul, i_path, ten);
        let j_path = b.path(j, b.int_ty);
        b.bin(HirBinOp::Add, scaled, j_path)
    };
    let push_ij = b.record_call(out, encoded_ij);
    let inner_loop = b.for_range(
        j,
        j_sym,
        0,
        5,
        false,
        vec![if_cont, if_brk, if_ret, push_ij],
    );
    let inner_loop_stmt = b.stmt(HirStatementKind::Expr(inner_loop));
    let post_marker = {
        let i_path = b.path(i, b.int_ty);
        let hundred = b.int(100);
        b.bin(HirBinOp::Add, i_path, hundred)
    };
    let push_post = b.record_call(out, post_marker);
    let nested = b.for_range(i, i_sym, 0, 4, true, vec![inner_loop_stmt, push_post]);
    let nested_rs = b
        .emit_with_out(out, out_sym, &nested)
        .expect("nested return thread emits");
    assert!(
        nested_rs.contains("'__lane_exit_0: {"),
        "expected outer lane label:\n{nested_rs}"
    );
    assert!(
        nested_rs.contains("break '__lane_exit_0;"),
        "expected break targeting outer lane:\n{nested_rs}"
    );
    assert!(
        nested_rs.contains("continue;"),
        "inner continue must stay unlabeled:\n{nested_rs}"
    );
    assert!(
        nested_rs.contains("break;"),
        "inner break must stay unlabeled:\n{nested_rs}"
    );

    // 3. Top-level lane `continue` lowers to `break '__lane_exit_0;` alongside `return thread`
    //    so it never crosses the labeled lane block (E0695).
    let i_eq_1 = {
        let lhs = b.path(i, b.int_ty);
        let rhs = b.int(1);
        b.eq(lhs, rhs)
    };
    let lane_ret = b.stmt(HirStatementKind::ReturnThread(None));
    let if_lane_ret = b.if_then(i_eq_1, vec![lane_ret]);
    let i_eq_2_cont = {
        let lhs = b.path(i, b.int_ty);
        let rhs = b.int(2);
        b.eq(lhs, rhs)
    };
    let lane_cont = b.stmt(HirStatementKind::Continue(None));
    let if_lane_cont = b.if_then(i_eq_2_cont, vec![lane_cont]);
    let push_i_ctrl = {
        let i_path = b.path(i, b.int_ty);
        b.record_call(out, i_path)
    };
    let mixed = b.for_range(
        i,
        i_sym,
        0,
        5,
        true,
        vec![if_lane_ret, if_lane_cont, push_i_ctrl],
    );
    let mixed_rs = b
        .emit_with_out(out, out_sym, &mixed)
        .expect("mixed lane control emits");
    assert_eq!(
        mixed_rs.matches("break '__lane_exit_0;").count(),
        2,
        "both return thread and top-level continue must exit the lane label:\n{mixed_rs}"
    );
    assert!(
        !mixed_rs.contains("continue;"),
        "top-level continue must not cross labeled block (E0695):\n{mixed_rs}"
    );

    // 4. Nested thread lane restores the outer lane label independently.
    let k_eq_1 = {
        let lhs = b.path(k, b.int_ty);
        let rhs = b.int(1);
        b.eq(lhs, rhs)
    };
    let inner_lane_ret = b.stmt(HirStatementKind::ReturnThread(None));
    let if_inner_lane_ret = b.if_then(k_eq_1, vec![inner_lane_ret]);
    let encoded_ik = {
        let i_path = b.path(i, b.int_ty);
        let ten = b.int(10);
        let scaled = b.bin(HirBinOp::Mul, i_path, ten);
        let k_path = b.path(k, b.int_ty);
        b.bin(HirBinOp::Add, scaled, k_path)
    };
    let push_ik = b.record_call(out, encoded_ik);
    let inner_lane = b.for_range(k, k_sym, 0, 3, true, vec![if_inner_lane_ret, push_ik]);
    let inner_lane_stmt = b.stmt(HirStatementKind::Expr(inner_lane));
    let i_eq_1_outer = {
        let lhs = b.path(i, b.int_ty);
        let rhs = b.int(1);
        b.eq(lhs, rhs)
    };
    let outer_lane_ret = b.stmt(HirStatementKind::ReturnThread(None));
    let if_outer_lane_ret = b.if_then(i_eq_1_outer, vec![outer_lane_ret]);
    let push_outer_post = {
        let i_path = b.path(i, b.int_ty);
        let hundred = b.int(100);
        let val = b.bin(HirBinOp::Add, i_path, hundred);
        b.record_call(out, val)
    };
    let nested_lanes = b.for_range(
        i,
        i_sym,
        0,
        3,
        true,
        vec![inner_lane_stmt, if_outer_lane_ret, push_outer_post],
    );
    let nested_lanes_rs = b
        .emit_with_out(out, out_sym, &nested_lanes)
        .expect("nested lanes emit");
    assert!(
        nested_lanes_rs.contains("'__lane_exit_0: {")
            && nested_lanes_rs.contains("'__lane_exit_1: {")
            && nested_lanes_rs.contains("break '__lane_exit_0;")
            && nested_lanes_rs.contains("break '__lane_exit_1;"),
        "expected distinct outer/inner lane labels:\n{nested_lanes_rs}"
    );

    // 5. Thread lane without `return thread` emits no lane-exit label.
    let plain_push = {
        let i_path = b.path(i, b.int_ty);
        b.record_call(out, i_path)
    };
    let plain_lane = b.for_range(i, i_sym, 0, 3, true, vec![plain_push]);
    let plain_lane_rs = b
        .emit_with_out(out, out_sym, &plain_lane)
        .expect("plain lane emits");
    assert!(
        !plain_lane_rs.contains("__lane_exit_"),
        "lane without return thread must not emit exit label:\n{plain_lane_rs}"
    );

    // 6. Handled (`cape`) thread lane wraps the handled match in the lane-exit label.
    let cape_ret = b.stmt(HirStatementKind::ReturnThread(None));
    let cape_body = HirBlock::simple(vec![cape_ret], None, b.span);
    let cape_handler_ret = b.stmt(HirStatementKind::ReturnThread(None));
    let catch = HirCatch {
        binding_def_id: err_def,
        binding_name: err_sym,
        binding_ty: Some(b.str_ty),
        body: HirBlock::simple(vec![cape_handler_ret], None, b.span),
        span: b.span,
    };
    let cape_iter = b.range(0, 3);
    let inner_cape_for = b.expr(
        E::For {
            mode: HirForMode::Range,
            coordinates: Vec::new(),
            binding: i,
            binding_name: i_sym,
            binding_ty: Some(b.int_ty),
            mutable: false,
            filum: Some(HirFilum {
                mode: HirFilumMode::Lane,
                domain: 1,
            }),
            iter: Box::new(cape_iter),
            guard_prelude_len: 0,
            guard: None,
            filter: None,
            body: cape_body,
        },
        Some(b.void_ty),
    );
    let inner_cape_stmt = b.stmt(HirStatementKind::Expr(inner_cape_for));
    let handled_lane = b.expr(
        E::Handled {
            body: HirBlock::simple(vec![inner_cape_stmt], None, b.span),
            catch: Box::new(catch),
        },
        Some(b.void_ty),
    );
    let handled_rs = b
        .emit_with_out(out, out_sym, &handled_lane)
        .expect("handled lane emits");
    let label_pos = handled_rs
        .find("'__lane_exit_0: {")
        .unwrap_or_else(|| panic!("expected lane label in handled loop:\n{handled_rs}"));
    let match_pos = handled_rs
        .find("match ")
        .unwrap_or_else(|| panic!("expected handled match in handled loop:\n{handled_rs}"));
    assert!(
        label_pos < match_pos,
        "lane exit label must wrap handled match:\n{handled_rs}"
    );

    // 7. Defensive refusals: outside a lane, with a value, and inside a nested closure.
    let outside_ret = b.stmt(HirStatementKind::ReturnThread(None));
    let outside_block = b.expr(
        E::Block(HirBlock::simple(vec![outside_ret], None, b.span)),
        Some(b.void_ty),
    );
    let outside_err = b
        .emit_with_out(out, out_sym, &outside_block)
        .expect_err("outside lane must fail");
    assert!(
        outside_err
            .args
            .iter()
            .any(|arg| arg.value.starts_with("return_thread_lowering_pending")),
        "{outside_err:?}"
    );

    let val_expr = b.int(7);
    let with_value = b.stmt(HirStatementKind::ReturnThread(Some(val_expr)));
    let value_lane = b.for_range(i, i_sym, 0, 2, true, vec![with_value]);
    assert!(
        b.emit_with_out(out, out_sym, &value_lane).is_err(),
        "return thread with value must fail defensively"
    );

    let closure_ret = b.stmt(HirStatementKind::ReturnThread(None));
    let closure_body = b.expr(
        E::Block(HirBlock::simple(vec![closure_ret], None, b.span)),
        Some(b.void_ty),
    );
    let closure = b.expr(
        E::Closure(Vec::new(), Some(b.void_ty), None, Box::new(closure_body)),
        None,
    );
    let closure_stmt = b.stmt(HirStatementKind::Expr(closure));
    let closure_in_lane = b.for_range(i, i_sym, 0, 2, true, vec![closure_stmt]);
    assert!(
        b.emit_with_out(out, out_sym, &closure_in_lane).is_err(),
        "closure body must not inherit outer lane return label"
    );

    // 8. Live rustc --edition=2024 -D warnings compilation and execution.
    let harness = format!(
        r#"
extern crate self as faber;
mod exact {{
    pub fn add(a: i128, b: i128) -> i128 {{ a + b }}
    pub fn mul(a: i128, b: i128) -> i128 {{ a * b }}
    pub fn fit<T: TryFrom<i128>>(v: i128) -> T {{
        T::try_from(v).ok().expect("fit")
    }}
}}

fn main() {{
    let mut direct_out: Vec<i64> = Vec::new();
    {{
        let mut l_out = |v: i64| direct_out.push(v);
        {direct_rs};
    }}
    assert_eq!(direct_out, vec![0, 1, 3]);

    let mut nested_out: Vec<i64> = Vec::new();
    {{
        let mut l_out = |v: i64| nested_out.push(v);
        {nested_rs};
    }}
    assert_eq!(
        nested_out,
        vec![0, 1, 100, 10, 11, 101, 20, 30, 31, 103]
    );

    let mut mixed_out: Vec<i64> = Vec::new();
    {{
        let mut l_out = |v: i64| mixed_out.push(v);
        {mixed_rs};
    }}
    assert_eq!(mixed_out, vec![0, 3, 4]);

    let mut nested_lanes_out: Vec<i64> = Vec::new();
    {{
        let mut l_out = |v: i64| nested_lanes_out.push(v);
        {nested_lanes_rs};
    }}
    assert_eq!(nested_lanes_out, vec![0, 2, 100, 10, 12, 20, 22, 102]);
}}
"#
    );
    rustc_compile_and_run(&harness);
}
