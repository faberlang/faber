//! Numeric `↦ list<T>` on TypeScript narrows each element through a checked
//! trapping store: an out-of-range element fails the whole conversion (`⊥`
//! replaces the list, else the conversion's own failure text throws), and an
//! `f32` target rounds once. The emitted rows run under `node`; skipped,
//! loudly, when no node able to strip types exists.

use crate::expr::generate_expr;
use crate::module::TsCodegen;
use radix_codegen_shared::CodeWriter;
use radix_hir::{
    HirArrayElement, HirConversionTarget, HirExpression, HirExpressionKind, HirId, HirLiteral,
    HirModule,
};
use radix_lexer::{Interner, Span};
use radix_types::{IndexExpr, NumericWidth, Primitive, Type, TypeId, TypeTable};
use std::process::Command;

fn node_major() -> Option<u32> {
    let output = Command::new("node").arg("--version").output().ok()?;
    let text = String::from_utf8(output.stdout).ok()?;
    text.trim()
        .trim_start_matches('v')
        .split('.')
        .next()?
        .parse()
        .ok()
}

fn expr(id: u32, kind: HirExpressionKind, ty: Option<TypeId>) -> HirExpression {
    HirExpression {
        id: HirId(id),
        kind,
        ty,
        span: Span::new(0, 1),
    }
}

enum Cell {
    Int(i64),
    Float(f64),
}

fn list_literal(base: u32, values: &[Cell], ty: TypeId, element_ty: TypeId) -> HirExpression {
    let elements = values
        .iter()
        .enumerate()
        .map(|(idx, value)| {
            let literal = match value {
                Cell::Int(value) => HirLiteral::Int(value.cast_unsigned()),
                Cell::Float(value) => HirLiteral::Float(*value),
            };
            HirArrayElement::Expr(expr(
                base + u32::try_from(idx).expect("small list index") + 1,
                HirExpressionKind::Literal(literal),
                Some(element_ty),
            ))
        })
        .collect();
    expr(base, HirExpressionKind::Array(elements), Some(ty))
}

struct Row {
    source: &'static [Cell],
    target: TypeId,
    recovery: Option<&'static [Cell]>,
    expected: &'static str,
}

fn i8_ty(types: &mut TypeTable) -> TypeId {
    types.sized_numeric(Primitive::Int, NumericWidth::I8)
}

fn f32_ty(types: &mut TypeTable) -> TypeId {
    types.sized_numeric(Primitive::Float, NumericWidth::F32)
}

fn f64_ty(types: &mut TypeTable) -> TypeId {
    types.sized_numeric(Primitive::Float, NumericWidth::F64)
}

fn emit(
    types: &TypeTable,
    source: &[Cell],
    source_ty: TypeId,
    element_ty: TypeId,
    target: TypeId,
    recovery: Option<&[Cell]>,
) -> String {
    let interner = Interner::new();
    let recovery_elem = match types.get(target) {
        Type::Array(element) | Type::BoundedArray { element, .. } => *element,
        _ => element_ty,
    };
    let program = HirModule {
        items: Vec::new(),
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let codegen = TsCodegen::new(&program, types, &interner);
    let source = list_literal(100, source, source_ty, element_ty);
    let recovery =
        recovery.map(|values| Box::new(list_literal(200, values, target, recovery_elem)));
    let conversio = expr(
        1,
        HirExpressionKind::Conversion {
            route: None,
            source: Box::new(source),
            target: HirConversionTarget::Type(target),
            params: Vec::new(),
            recovery,
            implicit: None,
        },
        Some(target),
    );
    let mut writer = CodeWriter::new();
    generate_expr(&codegen, &conversio, &mut writer).expect("numeric list conversio codegen");
    writer.finish()
}

/// The narrowing row routes each element through the checked store and the
/// recovery wraps the whole conversion, not one element.
#[test]
fn numeric_list_narrowing_uses_the_checked_element_store() {
    let mut types = TypeTable::new();
    let int_ty = types.primitive(Primitive::Int);
    let source_ty = types.array(int_ty);
    let target_elem = i8_ty(&mut types);
    let target_ty = types.array(target_elem);
    let emitted = emit(
        &types,
        &[Cell::Int(1), Cell::Int(127), Cell::Int(128)],
        source_ty,
        int_ty,
        target_ty,
        Some(&[Cell::Int(0)]),
    );
    assert!(emitted.contains("exact.store("), "{emitted}");
    assert!(emitted.contains("-128, 127"), "{emitted}");
    assert!(
        emitted.contains("value to list conversion failed"),
        "{emitted}"
    );
    assert!(emitted.contains("catch"), "{emitted}");
}

/// Signed elements require a bounds check even when the target is u64.
#[test]
fn numeric_list_signed_to_u64_checks_bounds() {
    let mut types = TypeTable::new();
    let signed = types.sized_numeric(Primitive::Int, NumericWidth::I64);
    let source = types.array(signed);
    let unsigned = types.sized_numeric(Primitive::Int, NumericWidth::U64);
    let target = types.array(unsigned);
    let emitted = emit(
        &types,
        &[Cell::Int(1), Cell::Int(-1)],
        source,
        signed,
        target,
        Some(&[Cell::Int(9)]),
    );
    assert!(emitted.contains("exact.store("), "{emitted}");
    assert!(emitted.contains("0n, 18446744073709551615n"), "{emitted}");
    assert!(emitted.contains("catch"), "{emitted}");
}

/// A float source truncates before the trap, and an `f32` target rounds.
#[test]
fn numeric_list_float_rows_truncate_and_round() {
    let mut types = TypeTable::new();
    let f64_ty = f64_ty(&mut types);
    let source_ty = types.array(f64_ty);
    let target_elem = i8_ty(&mut types);
    let target_ty = types.array(target_elem);
    let emitted = emit(
        &types,
        &[Cell::Float(1.9), Cell::Float(-2.9)],
        source_ty,
        f64_ty,
        target_ty,
        None,
    );
    assert!(emitted.contains("Math.trunc("), "{emitted}");
    assert!(emitted.contains("exact.store("), "{emitted}");

    let f32_elem = f32_ty(&mut types);
    let f32_list = types.array(f32_elem);
    let emitted = emit(
        &types,
        &[Cell::Float(1.5), Cell::Float(2.0)],
        source_ty,
        f64_ty,
        f32_list,
        None,
    );
    assert!(emitted.contains("Math.fround("), "{emitted}");
}

/// Wide float elements become bigint before the checked 64-bit store.
#[test]
fn numeric_list_wide_float_uses_bigint_store() {
    let mut types = TypeTable::new();
    let float = f64_ty(&mut types);
    let source = types.array(float);
    for width in [NumericWidth::I64, NumericWidth::U64] {
        let integer = types.sized_numeric(Primitive::Int, width);
        let target = types.array(integer);
        let emitted = emit(
            &types,
            &[Cell::Float(9007199254740992.0)],
            source,
            float,
            target,
            None,
        );
        assert!(emitted.contains("BigInt(Math.trunc(__v))"), "{emitted}");
        assert!(emitted.contains("exact.store("), "{emitted}");
    }
}

/// An `inf` target is a `bigint` slot, so every numeric source element is
/// widened there; a `bigint` source is already the carrier.
#[test]
fn numeric_list_inf_target_keeps_the_bigint_carrier() {
    let mut types = TypeTable::new();
    let int_ty = types.primitive(Primitive::Int);
    let int_list = types.array(int_ty);
    let inf_elem = types.sized_numeric(Primitive::Int, NumericWidth::Inf);
    let inf_list = types.array(inf_elem);
    let emitted = emit(
        &types,
        &[Cell::Int(1), Cell::Int(-7)],
        int_list,
        int_ty,
        inf_list,
        None,
    );
    assert!(emitted.contains("BigInt(value)"), "{emitted}");
    assert!(!emitted.contains("Number(value)"), "{emitted}");

    let f64_elem = f64_ty(&mut types);
    let f64_list = types.array(f64_elem);
    let emitted = emit(
        &types,
        &[Cell::Float(-2.9), Cell::Float(3.8)],
        f64_list,
        f64_elem,
        inf_list,
        None,
    );
    assert!(emitted.contains("BigInt(Math.trunc(__v))"), "{emitted}");
    assert!(
        emitted.contains("value to list conversion failed"),
        "{emitted}"
    );

    let emitted = emit(&types, &[Cell::Int(1)], inf_list, inf_elem, inf_list, None);
    assert!(!emitted.contains("Number(value)"), "{emitted}");
    assert!(!emitted.contains("BigInt(value)"), "{emitted}");
}

/// A widening element change keeps the ordinary carrier coercion.
#[test]
fn numeric_list_widening_keeps_the_plain_carrier() {
    let mut types = TypeTable::new();
    let i8_elem = i8_ty(&mut types);
    let source_ty = types.array(i8_elem);
    let int_ty = types.primitive(Primitive::Int);
    let target_ty = types.array(int_ty);
    let emitted = emit(
        &types,
        &[Cell::Int(1), Cell::Int(-2)],
        source_ty,
        i8_elem,
        target_ty,
        None,
    );
    assert!(!emitted.contains("list element conversion"), "{emitted}");
}

#[allow(clippy::format_push_string)]
#[test]
#[ignore = "toolchain test: spawns node; run with scripta/toolchain-tests"]
fn numeric_list_conversions_narrow_under_node() {
    let Some(major) = node_major() else {
        eprintln!("skipped: no node on PATH");
        return;
    };
    if major < 24 {
        eprintln!("skipped: node {major} cannot strip types");
        return;
    }
    let mut types = TypeTable::new();
    let int_ty = types.primitive(Primitive::Int);
    let int_list = types.array(int_ty);
    let f64_elem = f64_ty(&mut types);
    let f64_list = types.array(f64_elem);
    let i8_elem = i8_ty(&mut types);
    let i8_list = types.array(i8_elem);
    let capacity = types.intern_index(IndexExpr::Literal(2));
    let bounded_i8 = types.bounded_array(i8_elem, capacity);
    let f32_elem = f32_ty(&mut types);
    let f32_list = types.array(f32_elem);

    let rows = [
        Row {
            source: &[Cell::Int(1), Cell::Int(127), Cell::Int(128)],
            target: i8_list,
            recovery: Some(&[Cell::Int(0)]),
            expected: "[0]",
        },
        Row {
            source: &[Cell::Int(1), Cell::Int(127)],
            target: i8_list,
            recovery: None,
            expected: "[1,127]",
        },
        Row {
            source: &[Cell::Float(1.9), Cell::Float(-2.9)],
            target: i8_list,
            recovery: None,
            expected: "[1,-2]",
        },
        Row {
            source: &[Cell::Float(1.5), Cell::Float(2.0)],
            target: f32_list,
            recovery: None,
            expected: "[1.5,2]",
        },
        Row {
            source: &[Cell::Int(1), Cell::Int(127), Cell::Int(128)],
            target: i8_list,
            recovery: None,
            expected: "throw:value to list conversion failed",
        },
        Row {
            source: &[Cell::Int(1), Cell::Int(2), Cell::Int(3)],
            target: bounded_i8,
            recovery: Some(&[Cell::Int(0), Cell::Int(0)]),
            expected: "[0,0]",
        },
        Row {
            source: &[Cell::Int(1), Cell::Int(127), Cell::Int(128)],
            target: bounded_i8,
            recovery: Some(&[Cell::Int(0), Cell::Int(0)]),
            expected: "[0,0]",
        },
    ];

    let runtime = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("runtime/exact.ts")
        .canonicalize()
        .expect("the in-tree exact runtime is present");
    let mut script = format!(
        "import * as exact from {runtime:?};\n{}",
        crate::trap::trap_helpers()
    );
    for row in &rows {
        let (source_ty, element_ty) = match row.source.first() {
            Some(Cell::Float(_)) => (f64_list, f64_elem),
            _ => (int_list, int_ty),
        };
        script.push_str(&format!(
            "try {{ console.log(JSON.stringify({})); }} catch (e) {{ console.log(\"throw:\" + (e as Error).message); }}\n",
            emit(&types, row.source, source_ty, element_ty, row.target, row.recovery)
        ));
    }
    let dir = std::env::temp_dir().join(format!("faber-ts-numeric-list-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let file = dir.join("rows.ts");
    std::fs::write(&file, script).expect("write script");
    let output = Command::new("node").arg(&file).output().expect("run node");
    let _ = std::fs::remove_dir_all(&dir);
    assert!(
        output.status.success(),
        "node failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).expect("utf8");
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(lines.len(), rows.len(), "one line per row: {stdout}");
    for (index, (row, line)) in rows.iter().zip(lines).enumerate() {
        assert_eq!(line, row.expected, "row {index}");
    }
}
