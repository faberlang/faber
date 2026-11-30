//! Host float widening (operator ruling 2026-11-21): a narrow-float expression computes in `f64`
//! and rounds once at the store; `f64` rounds per operation; device callables keep their width.
//!
//! Each case renders the rewritten tree as text: `f32(...)` is a conversion into `f32` (the
//! store), `f64(x)` an exact lift of a leaf, and `op:f64` an `f64`-typed arithmetic node.

use handroll::FxHashSet;
use radix_hir::{
    HirBinOp, HirConversioTarget, HirExpression, HirExpressionKind, HirItemKind, HirLiteral,
    HirStatementKind, HirUnOp,
};
use radix_types::{NumericWidth, Primitive, Type};

use super::widen;
use crate::test_support::{AnalyzedFixture, analyze_ok_la};

fn widened_with(source: &str, device_callables: &FxHashSet<radix_hir::DefId>) -> AnalyzedFixture {
    let mut fixture = analyze_ok_la(source);
    let hir = fixture.result.hir.as_mut().expect("typed HIR");
    widen(
        hir,
        &mut fixture.result.types,
        &fixture.interner,
        device_callables,
    );
    fixture
}

fn widened(source: &str) -> AnalyzedFixture {
    widened_with(source, &FxHashSet::default())
}

fn type_name(fixture: &AnalyzedFixture, expr: &HirExpression) -> &'static str {
    let Some(ty) = expr.ty else { return "?" };
    match fixture.types.get(ty) {
        Type::SizedNumeric(Primitive::Fractus, NumericWidth::F16) => "f16",
        Type::SizedNumeric(Primitive::Fractus, NumericWidth::BF16) => "bf16",
        Type::SizedNumeric(Primitive::Fractus, NumericWidth::F32) => "f32",
        Type::SizedNumeric(Primitive::Fractus, NumericWidth::F64) => "f64",
        Type::Primitive(Primitive::Fractus) => "fractus",
        Type::Primitive(Primitive::Bivalens) => "bool",
        _ => "other",
    }
}

fn render(fixture: &AnalyzedFixture, expr: &HirExpression) -> String {
    let ty = type_name(fixture, expr);
    match &expr.kind {
        HirExpressionKind::Conversio {
            source,
            target: HirConversioTarget::Type(_),
            ..
        } => format!("{ty}({})", render(fixture, source)),
        HirExpressionKind::Binary(op, lhs, rhs) => {
            let op = match op {
                HirBinOp::Add => "add",
                HirBinOp::Sub => "sub",
                HirBinOp::Mul => "mul",
                HirBinOp::Div => "div",
                HirBinOp::Gt => "gt",
                HirBinOp::Lt => "lt",
                HirBinOp::Eq => "eq",
                _ => "binary",
            };
            format!(
                "{op}:{ty}({}, {})",
                render(fixture, lhs),
                render(fixture, rhs)
            )
        }
        HirExpressionKind::Unary(HirUnOp::Neg, operand) => {
            format!("neg:{ty}({})", render(fixture, operand))
        }
        HirExpressionKind::MethodCall(receiver, name, _, args, _) => {
            let mut text = format!(
                "{}:{ty}({}",
                fixture.interner.resolve(*name),
                render(fixture, receiver)
            );
            for arg in args {
                text.push_str(", ");
                text.push_str(&render(fixture, &arg.expr));
            }
            text.push(')');
            text
        }
        HirExpressionKind::Literal(HirLiteral::Float(_) | HirLiteral::FloatText { .. }) => {
            format!("lit:{ty}")
        }
        HirExpressionKind::Path(_) => format!("path:{ty}"),
        _ => format!("other:{ty}"),
    }
}

/// The returned expression of the named function, rendered after widening.
fn returned(fixture: &AnalyzedFixture, function_name: &str) -> String {
    let hir = fixture.hir.as_ref().expect("hir");
    for item in &hir.items {
        let HirItemKind::Function(function) = &item.kind else {
            continue;
        };
        if fixture.interner.resolve(function.name) != function_name {
            continue;
        }
        let body = function.body.as_ref().expect("body");
        for statement in &body.statements {
            if let HirStatementKind::Redde(Some(expr)) = &statement.kind {
                return render(fixture, expr);
            }
        }
    }
    panic!("no return in {function_name}");
}

#[test]
fn a_chain_of_f32_operations_computes_in_f64_and_rounds_once() {
    let fixture = widened(
        r"
functio chain(f32 a, f32 b) → f32 { redde (a + b) - a }
",
    );
    assert_eq!(
        returned(&fixture, "chain"),
        "f32(sub:f64(add:f64(f64(path:f32), f64(path:f32)), f64(path:f32)))"
    );
}

#[test]
fn a_single_f32_operation_is_already_one_rounding_and_stays_untouched() {
    let fixture = widened(
        r"
functio one(f32 a, f32 b) → f32 { redde a + b }
functio root(f32 a) → f32 { redde a.sqrt() }
functio negated(f32 a, f32 b) → f32 { redde -(a * b) }
",
    );
    assert_eq!(returned(&fixture, "one"), "add:f32(path:f32, path:f32)");
    assert_eq!(returned(&fixture, "root"), "sqrt:f32(path:f32)");
    assert_eq!(
        returned(&fixture, "negated"),
        "neg:f32(mul:f32(path:f32, path:f32))"
    );
}

#[test]
fn f64_arithmetic_rounds_per_operation_and_is_not_rewritten() {
    let fixture = widened(
        r"
functio chain(fractus a, fractus b) → fractus { redde (a + b) - a }
functio sized(f64 a, f64 b) → f64 { redde (a * b) - a }
",
    );
    assert_eq!(
        returned(&fixture, "chain"),
        "sub:fractus(add:fractus(path:fractus, path:fractus), path:fractus)"
    );
    assert_eq!(
        returned(&fixture, "sized"),
        "sub:f64(mul:f64(path:f64, path:f64), path:f64)"
    );
}

#[test]
fn a_math_method_counts_as_one_rounding_operation() {
    let fixture = widened(
        r"
functio wave(f32 a) → f32 { redde a.sin() }
functio hypot(f32 a, f32 b) → f32 { redde (a * a + b * b).sqrt() }
",
    );
    // Alone, a method is one rounding: every backend already computes it in `f64`.
    assert_eq!(returned(&fixture, "wave"), "sin:f32(path:f32)");
    assert_eq!(
        returned(&fixture, "hypot"),
        "f32(sqrt:f64(add:f64(mul:f64(f64(path:f32), f64(path:f32)), \
         mul:f64(f64(path:f32), f64(path:f32)))))"
    );
}

#[test]
fn a_comparison_compares_the_unrounded_f64_value() {
    let fixture = widened(
        r"
functio bigger(f32 a, f32 b, f32 c) → bivalens { redde a * b ≻ c }
functio plain(f32 a, f32 b) → bivalens { redde a ≻ b }
",
    );
    assert_eq!(
        returned(&fixture, "bigger"),
        "gt:bool(mul:f64(f64(path:f32), f64(path:f32)), f64(path:f32))"
    );
    assert_eq!(returned(&fixture, "plain"), "gt:bool(path:f32, path:f32)");
}

#[test]
fn a_hypot_counts_as_one_rounding_and_compares_unrounded() {
    let fixture = widened(
        r"
functio same(f32 a, f32 b, f32 c) → bivalens { redde a.hypot(b) ≡ c }
functio stored(f32 a, f32 b) → f32 { redde a.hypot(b) }
",
    );
    // A lone `hypot` is one rounding and stays in the receiver width at a store.
    assert_eq!(
        returned(&fixture, "stored"),
        "hypot:f32(path:f32, path:f32)"
    );
    // In a comparison it is the unrounded binary64 result that is compared.
    assert_eq!(
        returned(&fixture, "same"),
        "eq:bool(hypot:f64(f64(path:f32), f64(path:f32)), f64(path:f32))"
    );
}

#[test]
fn an_operand_of_a_call_is_a_store_and_rounds_at_its_own_root() {
    let fixture = widened(
        r"
functio take(f32 x) → f32 { redde x }
functio caller(f32 a, f32 b) → f32 { redde take((a + b) - a) }
",
    );
    let hir = fixture.hir.as_ref().expect("hir");
    let body = hir
        .items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Function(function)
                if fixture.interner.resolve(function.name) == "caller" =>
            {
                function.body.as_ref()
            }
            _ => None,
        })
        .expect("caller");
    let Some(HirStatementKind::Redde(Some(call))) = body.statements.first().map(|s| &s.kind) else {
        panic!("caller returns a call");
    };
    let HirExpressionKind::Call(_, _, args, _) = &call.kind else {
        panic!("call");
    };
    assert_eq!(
        render(&fixture, &args[0].expr),
        "f32(sub:f64(add:f64(f64(path:f32), f64(path:f32)), f64(path:f32)))"
    );
}

#[test]
fn kernel_and_device_helper_bodies_keep_per_operation_rounding() {
    let source = r"
@ nucleum
@ publica
functio kernel(f32 a, f32 b) → f32 { redde (a + b) - a }
functio helper(f32 a, f32 b) → f32 { redde (a + b) - a }
functio host(f32 a, f32 b) → f32 { redde (a + b) - a }
";
    let probe = analyze_ok_la(source);
    let helper = probe
        .hir
        .as_ref()
        .expect("hir")
        .items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Function(function)
                if probe.interner.resolve(function.name) == "helper" =>
            {
                Some(item.def_id)
            }
            _ => None,
        })
        .expect("helper");
    let device: FxHashSet<_> = [helper].into_iter().collect();
    let fixture = widened_with(source, &device);
    let per_operation = "sub:f32(add:f32(path:f32, path:f32), path:f32)";
    assert_eq!(returned(&fixture, "kernel"), per_operation);
    assert_eq!(returned(&fixture, "helper"), per_operation);
    assert_eq!(
        returned(&fixture, "host"),
        "f32(sub:f64(add:f64(f64(path:f32), f64(path:f32)), f64(path:f32)))"
    );
}

#[test]
fn widening_twice_changes_nothing_more() {
    let mut fixture = widened(
        r"
functio chain(f32 a, f32 b) → f32 { redde (a + b) - a }
",
    );
    let once = fixture.hir.clone();
    let hir = fixture.result.hir.as_mut().expect("hir");
    widen(
        hir,
        &mut fixture.result.types,
        &fixture.interner,
        &FxHashSet::default(),
    );
    assert_eq!(fixture.hir, once);
}

#[test]
fn half_precision_chains_round_once_at_their_own_width() {
    let fixture = widened(
        r"
functio half(f16 a, f16 b) → f16 { redde (a + b) - a }
functio brain(bf16 a, bf16 b) → bf16 { redde (a + b) - a }
",
    );
    assert_eq!(
        returned(&fixture, "half"),
        "f16(sub:f64(add:f64(f64(path:f16), f64(path:f16)), f64(path:f16)))"
    );
    assert_eq!(
        returned(&fixture, "brain"),
        "bf16(sub:f64(add:f64(f64(path:bf16), f64(path:bf16)), f64(path:bf16)))"
    );
}
