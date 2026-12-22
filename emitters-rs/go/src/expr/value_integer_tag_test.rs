//! Emit tests for the `value` integer tag law on Go (go-isinf).
//!
//! The carrier law (runner is the oracle): `v is inf` holds for every integer
//! the value holds, whatever its size; `v is int` and `v is int<w>` hold only
//! for an integer inside `i64`; a float, text or boolean is neither. The
//! runner row is an opt-in ignored manual proof: a manual run without `go`
//! fails loudly instead of skipping.

use super::*;
use radix_hir::{DefId, HirBlock, HirId, HirLocal, HirModule, HirStatement, HirStatementKind};
use radix_lexer::{Interner, Span};
use radix_types::NumericWidth;
use std::process::Command;

fn span() -> Span {
    Span::new(0, 1)
}

/// The test over a `value` local named `v`, rendered for `ty`.
fn type_check(types: &TypeTable, ty: radix_types::TypeId, positive: bool) -> String {
    let value = types.primitive(Primitive::Value);
    let mut interner = Interner::new();
    let name = interner.intern("v");
    let local = HirStatement {
        id: HirId(2),
        kind: HirStatementKind::Local(HirLocal {
            def_id: DefId(2),
            name,
            ty: Some(value),
            init: None,
            mutable: false,
            is_await: false,
            runtime_provided: false,
            await_store: None,
            size: radix_hir::HirLocalSize::None,
        }),
        span: span(),
    };
    let hir = Box::leak(Box::new(HirModule {
        items: Vec::new(),
        entry: Some(HirBlock::simple(vec![local], None, span())),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    }));
    let codegen = GoCodegen::new(hir, types, &interner);
    let scrutinee = HirExpression {
        id: HirId(3),
        kind: HirExpressionKind::Path(DefId(2)),
        ty: Some(value),
        span: span(),
    };
    let check = HirExpression {
        id: HirId(4),
        kind: HirExpressionKind::TypeCheck {
            positive,
            expr: Box::new(scrutinee),
            ty,
        },
        ty: Some(types.primitive(Primitive::Bool)),
        span: span(),
    };
    let mut writer = CodeWriter::new();
    generate_expr(&codegen, &check, &mut writer).expect("emits");
    writer.finish()
}

fn sized(types: &mut TypeTable, width: NumericWidth) -> radix_types::TypeId {
    types.intern(Type::SizedNumeric(Primitive::Int, width))
}

#[test]
fn is_inf_holds_for_every_integer_kind_and_any_big_int() {
    let mut types = TypeTable::new();
    let inf = sized(&mut types, NumericWidth::Inf);
    let text = type_check(&types, inf, true);
    assert!(
        text.contains("case uint, uint64: return true; case *big.Int: return n != nil;"),
        "{text}"
    );
    assert!(!text.contains("9223372036854775807"), "no bound: {text}");
}

#[test]
fn is_int_and_widths_hold_only_inside_i64() {
    let mut types = TypeTable::new();
    let bare = types.primitive(Primitive::Int);
    let u64_ty = sized(&mut types, NumericWidth::U64);
    let u8_ty = sized(&mut types, NumericWidth::U8);
    let reference = type_check(&types, bare, true);
    assert!(
        reference.contains("case uint64: return n <= 9223372036854775807;"),
        "{reference}"
    );
    assert!(
        reference.contains("case *big.Int: return n != nil && n.IsInt64();"),
        "{reference}"
    );
    // Widths are erased in a value: every width reads like `int`.
    assert_eq!(type_check(&types, u64_ty, true), reference);
    assert_eq!(type_check(&types, u8_ty, true), reference);
}

#[test]
fn negative_tests_wrap_the_positive_probe() {
    let mut types = TypeTable::new();
    let inf = sized(&mut types, NumericWidth::Inf);
    let positive = type_check(&types, inf, true);
    assert_eq!(type_check(&types, inf, false), format!("!({positive})"));
}

#[test]
#[ignore = "requires go on PATH; manual proof that the tag table matches the runner"]
fn tag_table_matches_the_runner_under_go() {
    let mut types = TypeTable::new();
    let inf = sized(&mut types, NumericWidth::Inf);
    let bare = types.primitive(Primitive::Int);
    let u64_ty = sized(&mut types, NumericWidth::U64);
    let (is_inf, is_int, is_u64) = (
        type_check(&types, inf, true),
        type_check(&types, bare, true),
        type_check(&types, u64_ty, true),
    );
    let rows: [(&str, &str); 16] = [
        ("small", "big.NewInt(7)"),
        ("int_max", "big.NewInt(9223372036854775807)"),
        ("past_int", "new(big.Int).SetUint64(9223372036854775808)"),
        ("u64_max", "uint64(18446744073709551615)"),
        ("u64_small", "uint64(5)"),
        ("past_u64", "new(big.Int).Lsh(big.NewInt(1), 64)"),
        (
            "int_min",
            "new(big.Int).Neg(new(big.Int).SetUint64(9223372036854775808))",
        ),
        (
            "below_int",
            "new(big.Int).Sub(new(big.Int).Neg(new(big.Int).SetUint64(9223372036854775808)), big.NewInt(1))",
        ),
        ("int", "int(5)"),
        ("u8", "uint8(5)"),
        ("uint_big", "uint(18446744073709551615)"),
        ("float", "1.5"),
        ("text", "\"7\""),
        ("bool", "true"),
        ("nil", "nil"),
        ("nil_big", "(*big.Int)(nil)"),
    ];
    let mut body = String::new();
    for (name, value) in rows {
        for (test, text) in [("int", &is_int), ("inf", &is_inf), ("u64", &is_u64)] {
            body.push_str(&format!(
                "\t{{ var l_v any = {value}; fmt.Println(\"{name} {test}=\", {text}) }}\n"
            ));
        }
    }
    let program = format!(
        "package main\n\nimport (\n\t\"fmt\"\n\t\"math/big\"\n)\n\nfunc main() {{\n{body}}}\n"
    );
    let dir = std::env::temp_dir().join(format!("faber-go-valor-tag-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    std::fs::write(dir.join("go.mod"), "module tagtest\n\ngo 1.21\n").expect("go.mod");
    std::fs::write(dir.join("main.go"), program).expect("main.go");
    let output = Command::new("go")
        .arg("run")
        .arg(".")
        .current_dir(&dir)
        .env("GOFLAGS", "-mod=mod")
        .output()
        .expect("run go");
    let _ = std::fs::remove_dir_all(&dir);
    assert!(
        output.status.success(),
        "go failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let got = String::from_utf8(output.stdout).expect("utf8");
    let mut expected = String::new();
    for (name, int, inf, u64v) in [
        ("small", true, true, true),
        ("int_max", true, true, true),
        ("past_int", false, true, false),
        ("u64_max", false, true, false),
        ("u64_small", true, true, true),
        ("past_u64", false, true, false),
        ("int_min", true, true, true),
        ("below_int", false, true, false),
        ("int", true, true, true),
        ("u8", true, true, true),
        ("uint_big", false, true, false),
        ("float", false, false, false),
        ("text", false, false, false),
        ("bool", false, false, false),
        ("nil", false, false, false),
        ("nil_big", false, false, false),
    ] {
        expected.push_str(&format!(
            "{name} int= {int}\n{name} inf= {inf}\n{name} u64= {u64v}\n"
        ));
    }
    assert_eq!(got, expected);
}
