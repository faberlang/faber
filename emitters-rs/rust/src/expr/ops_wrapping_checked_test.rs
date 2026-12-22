use super::*;
use crate::expr::ExprEmitPolicy;
use radix_codegen_shared::CodeWriter;
use radix_hir::{HirId, HirModule};
use radix_lexer::{Interner, Span};
use radix_types::NumericWidth;

fn rustc_compile_and_run(harness: &str) {
    static NEXT_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let dir = std::env::temp_dir().join(format!(
        "non-native-wrapping-scalar-{}-{}-{}",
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
    std::fs::write(&input, harness).unwrap();
    let compile = std::process::Command::new("rustc")
        .args(["--edition=2024", "-Awarnings"])
        .arg(&input)
        .arg("-o")
        .arg(&binary)
        .output()
        .unwrap();
    assert!(
        compile.status.success(),
        "{}",
        String::from_utf8_lossy(&compile.stderr)
    );
    let run = std::process::Command::new(&binary).output().unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
}

fn emit(op: HirBinOp, width: NumericWidth, divisor: u64, in_const: bool) -> String {
    let mut types = TypeTable::new();
    let ty = types.intern(Type::ModularWord(width));
    let lit = |id, value| HirExpression {
        id: HirId(id),
        kind: HirExpressionKind::Literal(HirLiteral::Int(value)),
        ty: Some(ty),
        span: Span::new(0, 0),
    };
    let hir = HirModule {
        items: Vec::new(),
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let interner = Interner::new();
    let codegen = RustCodegen::new_with_types(&hir, &interner, &types);
    let mut writer = CodeWriter::new();
    let policy = ExprEmitPolicy::new(false, false, false).with_const_item(in_const);
    let mut emitter = ExprEmitter::new(&codegen, &types, &mut writer, policy);
    generate_wrapping_modular_word_binary_with_emitter(
        &mut emitter,
        op,
        &lit(1, 50),
        &lit(2, divisor),
        Some(ty),
        false,
    )
    .unwrap();
    writer.finish()
}

#[test]
fn non_native_wrapping_checked_fallback_compiles_and_runs() {
    let div = emit(HirBinOp::Div, NumericWidth::UnsignedBits(6), 7, false);
    let rem = emit(HirBinOp::Mod, NumericWidth::UnsignedBits(6), 7, false);
    let zero_div = emit(HirBinOp::Div, NumericWidth::UnsignedBits(6), 0, false);
    let zero_rem = emit(HirBinOp::Mod, NumericWidth::UnsignedBits(6), 0, false);
    let native = emit(HirBinOp::Div, NumericWidth::U8, 7, false);
    let const_div = emit(HirBinOp::Div, NumericWidth::UnsignedBits(6), 7, true);
    let const_rem = emit(HirBinOp::Mod, NumericWidth::UnsignedBits(6), 7, true);
    assert!(div.contains("u8::checked_div"));
    assert!(rem.contains("u8::checked_rem"));
    let harness = format!(
        r#"
        extern crate self as faber;
        #[derive(Debug)] enum Trap {{ Other(&'static str) }}
        mod trap {{ pub fn some<T>(v: Option<T>, t: super::Trap) -> T {{
            v.unwrap_or_else(|| std::panic::panic_any(t))
        }} }}
        const DIV: u8 = {const_div};
        const REM: u8 = {const_rem};
        fn main() {{
            assert_eq!({div}, 7);
            assert_eq!({rem}, 1);
            assert_eq!({native}, 7);
            assert_eq!(DIV, 7);
            assert_eq!(REM, 1);
            for boom in [std::panic::catch_unwind(|| {zero_div}), std::panic::catch_unwind(|| {zero_rem})] {{
                let trap = boom.unwrap_err();
                assert!(matches!(trap.downcast_ref::<Trap>(), Some(Trap::Other("modular division failed"))));
            }}
        }}
    "#
    );
    rustc_compile_and_run(&harness);
}

fn emit_signed_const(op: HirBinOp, left: i64, right: i64) -> String {
    let mut types = TypeTable::new();
    let ty = types.intern(Type::ModularWord(NumericWidth::SignedBits(4)));
    let lit = |id, value: i64| {
        let magnitude = HirExpression {
            id: HirId(id),
            kind: HirExpressionKind::Literal(HirLiteral::Int(value.unsigned_abs())),
            ty: Some(ty),
            span: Span::new(0, 0),
        };
        if value < 0 {
            HirExpression {
                id: HirId(id + 1),
                kind: HirExpressionKind::Unary(radix_hir::HirUnOp::Neg, Box::new(magnitude)),
                ty: Some(ty),
                span: Span::new(0, 0),
            }
        } else {
            magnitude
        }
    };
    let hir = HirModule {
        items: Vec::new(),
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let interner = Interner::new();
    let codegen = RustCodegen::new_with_types(&hir, &interner, &types);
    let mut writer = CodeWriter::new();
    let policy = ExprEmitPolicy::new(false, false, false).with_const_item(true);
    let mut emitter = ExprEmitter::new(&codegen, &types, &mut writer, policy);
    generate_wrapping_modular_word_binary_with_emitter(
        &mut emitter,
        op,
        &lit(1, left),
        &lit(3, right),
        Some(ty),
        false,
    )
    .unwrap();
    writer.finish()
}

fn emit_shift(op: HirBinOp, width: NumericWidth, value: i64, count: i64) -> String {
    let mut types = TypeTable::new();
    let ty = types.intern(Type::ModularWord(width));
    let signed_ty = types.intern(Type::ModularWord(NumericWidth::SignedBits(8)));
    let lit = |id, value: i64, ty| {
        let magnitude = HirExpression {
            id: HirId(id),
            kind: HirExpressionKind::Literal(HirLiteral::Int(value.unsigned_abs())),
            ty: Some(ty),
            span: Span::new(0, 0),
        };
        if value < 0 {
            HirExpression {
                id: HirId(id + 1),
                kind: HirExpressionKind::Unary(radix_hir::HirUnOp::Neg, Box::new(magnitude)),
                ty: Some(ty),
                span: Span::new(0, 0),
            }
        } else {
            magnitude
        }
    };
    let hir = HirModule {
        items: Vec::new(),
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let interner = Interner::new();
    let codegen = RustCodegen::new_with_types(&hir, &interner, &types);
    let mut writer = CodeWriter::new();
    let policy = ExprEmitPolicy::new(false, false, false).with_const_item(true);
    let mut emitter = ExprEmitter::new(&codegen, &types, &mut writer, policy);
    generate_wrapping_modular_word_shift_with_emitter(
        &mut emitter,
        op,
        &lit(1, value, ty),
        &lit(3, count, signed_ty),
        Some(ty),
        true,
    )
    .unwrap();
    writer.finish()
}

#[test]
fn non_native_wrapping_shifts_compile_in_const_items() {
    // The source const checker refuses binary initializers; exercise this
    // fallback emitter directly with const-item policy and real Rust items.
    let ul = emit_shift(HirBinOp::Shl, NumericWidth::UnsignedBits(6), 63, 3);
    let ur = emit_shift(HirBinOp::Shr, NumericWidth::UnsignedBits(6), 63, 5);
    let uedge = emit_shift(HirBinOp::Shl, NumericWidth::UnsignedBits(6), 63, 6);
    let il = emit_shift(HirBinOp::Shl, NumericWidth::SignedBits(4), -8, 1);
    let ir = emit_shift(HirBinOp::Shr, NumericWidth::SignedBits(4), -8, 3);
    let iedge = emit_shift(HirBinOp::Shr, NumericWidth::SignedBits(4), -8, 4);
    let iover = emit_shift(HirBinOp::Shr, NumericWidth::SignedBits(4), -8, 5);
    let negative = emit_shift(HirBinOp::Shr, NumericWidth::SignedBits(4), -8, -1);
    let huge = emit_shift(HirBinOp::Shr, NumericWidth::SignedBits(4), -8, i64::MAX);
    let operands = "let __v = 63; let __count = (3)";
    assert!(ul.contains(operands), "{ul}");
    let side_effects = ul.replace(operands, "let __v = left(); let __count = (right())");
    let unsigned_huge = ul.replace("let __count = (3)", "let __count = (u64::MAX)");
    let harness = format!(
        r#"
        const UL: u8 = {ul};
        const UR: u8 = {ur};
        const UEDGE: u8 = {uedge};
        const IL: i8 = {il};
        const IR: i8 = {ir};
        const IEDGE: i8 = {iedge};
        const IOVER: i8 = {iover};
        const NEGATIVE: i8 = {negative};
        const HUGE: i8 = {huge};
        const UNSIGNED_HUGE: u8 = {unsigned_huge};
        static ORDER: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        fn left() -> u8 {{ assert_eq!(ORDER.fetch_add(1, std::sync::atomic::Ordering::SeqCst), 0); 63 }}
        fn right() -> i64 {{ assert_eq!(ORDER.fetch_add(1, std::sync::atomic::Ordering::SeqCst), 1); 3 }}
        fn main() {{
            assert_eq!((UL, UR, UEDGE, UNSIGNED_HUGE), (56, 1, 0, 0));
            assert_eq!((IL, IR, IEDGE, IOVER, NEGATIVE, HUGE), (0, -1, -1, -1, -1, -1));
            assert_eq!({side_effects}, 56);
            assert_eq!(ORDER.load(std::sync::atomic::Ordering::SeqCst), 2);
        }}
    "#
    );
    rustc_compile_and_run(&harness);
}

#[test]
fn non_native_wrapping_checked_const_arithmetic() {
    let add = emit(HirBinOp::Add, NumericWidth::UnsignedBits(6), 20, true);
    let sub = emit(HirBinOp::Sub, NumericWidth::UnsignedBits(6), 60, true);
    let mul = emit(HirBinOp::Mul, NumericWidth::UnsignedBits(6), 9, true);
    let div = emit(HirBinOp::Div, NumericWidth::UnsignedBits(6), 7, true);
    let harness = format!(
        r#"
        const ADD: u8 = {add};
        const SUB: u8 = {sub};
        const MUL: u8 = {mul};
        const DIV: u8 = {div};
        fn main() {{ assert_eq!((ADD, SUB, MUL, DIV), (6, 54, 2, 7)); }}
    "#
    );
    rustc_compile_and_run(&harness);
}

#[test]
fn non_native_wrapping_checked_signed_const_arithmetic() {
    let add = emit_signed_const(HirBinOp::Add, 7, 1);
    let sub = emit_signed_const(HirBinOp::Sub, -8, 1);
    let mul = emit_signed_const(HirBinOp::Mul, 5, 5);
    let div = emit_signed_const(HirBinOp::Div, -8, -1);
    let negative = emit_signed_const(HirBinOp::Add, -9, 0);
    let rem = emit_signed_const(HirBinOp::Mod, -7, 3);
    let harness = format!(
        r#"
        const ADD: i8 = {add};
        const SUB: i8 = {sub};
        const MUL: i8 = {mul};
        const DIV: i8 = {div};
        const NEGATIVE: i8 = {negative};
        const REM: i8 = {rem};
        fn main() {{ assert_eq!((ADD, SUB, MUL, DIV, NEGATIVE, REM), (-8, 7, -7, -8, 7, 2)); }}
    "#
    );
    rustc_compile_and_run(&harness);
}
