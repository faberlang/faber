//! `↦ list<T, size N>` on TypeScript checks the source length like the other
//! failable conversions. The emitted conversion runs under `node` over a table
//! of sources: an over-long source takes the `⊥` recovery, or throws when
//! there is none; a source that fits converts unchanged; an alias of a
//! bounded list checks the same way. Skipped, loudly, when no node able to
//! strip types exists.

use crate::expr::generate_expr;
use crate::module::TsCodegen;
use radix_codegen_shared::CodeWriter;
use radix_hir::{
    DefId, HirArrayElement, HirConversionTarget, HirExpression, HirExpressionKind, HirId,
    HirLiteral, HirModule,
};
use radix_lexer::{Interner, Span};
use radix_types::{IndexExpr, Primitive, Type, TypeId, TypeTable};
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

fn list_literal(base: u32, values: &[i64], ty: TypeId, element_ty: TypeId) -> HirExpression {
    let elements = values
        .iter()
        .enumerate()
        .map(|(idx, value)| {
            HirArrayElement::Expr(expr(
                base + u32::try_from(idx).expect("small list index") + 1,
                HirExpressionKind::Literal(HirLiteral::Int(value.cast_unsigned())),
                Some(element_ty),
            ))
        })
        .collect();
    expr(base, HirExpressionKind::Array(elements), Some(ty))
}

/// Whether the capacity-2 target is named directly or through an alias.
#[derive(Clone, Copy)]
enum Target {
    Direct,
    Alias,
}

struct Row {
    target: Target,
    source: &'static [i64],
    recovery: Option<&'static [i64]>,
    expected: &'static str,
}

const THROWS: &str = "throw:list to bounded list conversion failed";

fn rows() -> Vec<Row> {
    vec![
        Row {
            target: Target::Direct,
            source: &[9, 9, 9],
            recovery: Some(&[7, 8]),
            expected: "[7,8]",
        },
        Row {
            target: Target::Direct,
            source: &[9, 9, 9],
            recovery: None,
            expected: THROWS,
        },
        Row {
            target: Target::Direct,
            source: &[4, 5],
            recovery: Some(&[7, 8]),
            expected: "[4,5]",
        },
        Row {
            target: Target::Direct,
            source: &[4, 5],
            recovery: None,
            expected: "[4,5]",
        },
        Row {
            target: Target::Direct,
            source: &[4],
            recovery: None,
            expected: "[4]",
        },
        Row {
            target: Target::Direct,
            source: &[],
            recovery: None,
            expected: "[]",
        },
        Row {
            target: Target::Alias,
            source: &[9, 9, 9],
            recovery: Some(&[7, 8]),
            expected: "[7,8]",
        },
        Row {
            target: Target::Alias,
            source: &[9, 9, 9],
            recovery: None,
            expected: THROWS,
        },
        Row {
            target: Target::Alias,
            source: &[4, 5],
            recovery: None,
            expected: "[4,5]",
        },
    ]
}

/// Emit `source ↦ target` for one row; the target is a capacity-2 bounded list.
fn emit(row: &Row) -> String {
    let interner = Interner::new();
    let mut types = TypeTable::new();
    let numerus = types.primitive(Primitive::Int);
    let source_ty = types.array(numerus);
    let capacity = types.intern_index(IndexExpr::Literal(2));
    let bounded = types.bounded_array(numerus, capacity);
    let target_ty = match row.target {
        Target::Direct => bounded,
        Target::Alias => types.intern(Type::Alias(DefId(1), bounded)),
    };
    let program = HirModule {
        items: Vec::new(),
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let codegen = TsCodegen::new(&program, &types, &interner);
    let source = list_literal(100, row.source, source_ty, numerus);
    let recovery = row
        .recovery
        .map(|values| Box::new(list_literal(200, values, target_ty, numerus)));
    let conversio = expr(
        1,
        HirExpressionKind::Conversion {
            route: None,
            source: Box::new(source),
            target: HirConversionTarget::Type(target_ty),
            params: Vec::new(),
            recovery,
            implicit: None,
        },
        Some(target_ty),
    );
    let mut writer = CodeWriter::new();
    generate_expr(&codegen, &conversio, &mut writer).expect("bounded list conversio codegen");
    writer.finish()
}

#[allow(clippy::format_push_string)]
#[test]
#[ignore = "toolchain test: spawns node; run with scripta/toolchain-tests"]
fn bounded_list_conversions_check_the_length_under_node() {
    let Some(major) = node_major() else {
        eprintln!("skipped: no node on PATH");
        return;
    };
    if major < 24 {
        eprintln!("skipped: node {major} cannot strip types");
        return;
    }
    let rows = rows();
    let runtime = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../runtime/typescript/exact.ts")
        .canonicalize()
        .expect("the in-tree exact runtime is present");
    // The emitted conversion raises through `__faberRaise`, a module-header
    // helper; a snippet harness must carry it alongside the runtime import.
    let mut script = format!(
        "import * as exact from {runtime:?};\n{}",
        crate::trap::trap_helpers()
    );
    for row in &rows {
        script.push_str(&format!(
            "try {{ console.log(JSON.stringify({})); }} catch (e) {{ console.log(\"throw:\" + (e as Error).message); }}\n",
            emit(row)
        ));
    }
    let dir = std::env::temp_dir().join(format!("faber-ts-bounded-list-{}", std::process::id()));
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
        assert_eq!(
            line, row.expected,
            "row {index}: source {:?} recovery {:?}",
            row.source, row.recovery
        );
    }
}
