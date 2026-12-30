//! Constructed-HIR regression for `text.find` scalar-offset emission and runtime boundaries.

use crate::module::RustCodegen;
use radix_codegen_shared::Codegen;
use radix_hir::{
    DefId, HirBlock, HirCallArg, HirExpression, HirExpressionKind, HirFunction, HirId, HirItem,
    HirItemKind, HirModule, HirParam, HirParamMode, HirStatement, HirStatementKind,
};
use radix_lexer::{Interner, Span};
use radix_syntax::CallablePosture;
use radix_types::{Primitive, TypeId, TypeTable};
use std::process::Command;

fn expr(id: u32, kind: HirExpressionKind, ty: TypeId) -> HirExpression {
    HirExpression {
        id: HirId(id),
        kind,
        ty: Some(ty),
        span: Span::default(),
    }
}

fn call_arg(expr: HirExpression) -> HirCallArg {
    HirCallArg {
        name: None,
        spread: false,
        marker: None,
        expr,
        span: Span::default(),
    }
}

fn param(def_id: u32, name: radix_lexer::Symbol, ty: TypeId) -> HirParam {
    HirParam {
        def_id: DefId(def_id),
        name,
        ty,
        mode: HirParamMode::Owned,
        optional: false,
        sponte: false,
        default: None,
        span: Span::default(),
    }
}

fn make_find_fn(
    fn_def: u32,
    name: radix_lexer::Symbol,
    find_sym: radix_lexer::Symbol,
    text_sym: radix_lexer::Symbol,
    needle_sym: radix_lexer::Symbol,
    offset_sym: Option<radix_lexer::Symbol>,
    string_ty: TypeId,
    int_ty: TypeId,
    opt_int_ty: TypeId,
) -> HirItem {
    let base = fn_def * 10;
    let text_def = base + 1;
    let needle_def = base + 2;
    let offset_def = base + 3;
    let mut params = vec![
        param(text_def, text_sym, string_ty),
        param(needle_def, needle_sym, string_ty),
    ];
    let mut args = vec![call_arg(expr(
        base + 4,
        HirExpressionKind::Path(DefId(needle_def)),
        string_ty,
    ))];
    if let Some(sym) = offset_sym {
        params.push(param(offset_def, sym, int_ty));
        args.push(call_arg(expr(
            base + 5,
            HirExpressionKind::Path(DefId(offset_def)),
            int_ty,
        )));
    }
    let find_call = expr(
        base + 6,
        HirExpressionKind::MethodCall(
            Box::new(expr(
                base + 7,
                HirExpressionKind::Path(DefId(text_def)),
                string_ty,
            )),
            find_sym,
            Vec::new(),
            args,
            None,
        ),
        opt_int_ty,
    );
    let body = HirBlock::simple(
        vec![HirStatement {
            id: HirId(base + 8),
            kind: HirStatementKind::Return(Some(find_call)),
            span: Span::default(),
        }],
        None,
        Span::default(),
    );
    HirItem {
        annotations: Vec::new(),
        id: HirId(base),
        def_id: DefId(fn_def),
        kind: HirItemKind::Function(Box::new(HirFunction {
            name,
            type_params: Vec::new(),
            params,
            cli_args: None,
            ret_ty: Some(opt_int_ty),
            err_ty: None,
            body: Some(body),
            posture: CallablePosture::SyncFinite,
            is_async: false,
            is_generator: false,
            is_kernel: false,
            is_arena: false,
            test: None,
            field_walk_template: false,
            field_walk_instance: false,
            is_capturing: false,
            is_pure: false,
            is_readonly: false,
            is_static: false,
        })),
        span: Span::default(),
    }
}

#[test]
fn text_find_scalar_offset_avoids_upfront_count_and_preserves_multibyte_boundaries() {
    let mut interner = Interner::new();
    let probe_name = interner.intern("probe");
    let probe_default_name = interner.intern("probe_default");
    let find_sym = interner.intern("reperi");
    let text_sym = interner.intern("text");
    let needle_sym = interner.intern("needle");
    let offset_sym = interner.intern("offset");

    let mut types = TypeTable::new();
    let string_ty = types.primitive(Primitive::String);
    let int_ty = types.primitive(Primitive::Int);
    let opt_int_ty = types.option(int_ty);

    let hir = HirModule {
        items: vec![
            make_find_fn(
                1,
                probe_name,
                find_sym,
                text_sym,
                needle_sym,
                Some(offset_sym),
                string_ty,
                int_ty,
                opt_int_ty,
            ),
            make_find_fn(
                2,
                probe_default_name,
                find_sym,
                text_sym,
                needle_sym,
                None,
                string_ty,
                int_ty,
                opt_int_ty,
            ),
        ],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };

    let codegen = RustCodegen::new_with_types(&hir, &interner, &types);
    let emitted = codegen
        .generate(&hir, &types, &interner)
        .expect("emit text.find functions")
        .code;

    assert!(
        emitted.contains(
            "if offset == 0 { 0 } else { let mut chars = text.chars(); chars.nth(offset - 1)?; text.len() - chars.as_str().len() }"
        ),
        "expected single-pass scalar offset calculation:\n{emitted}"
    );
    assert!(
        !emitted.contains("if offset == text.chars().count()"),
        "must not scan the full string with chars().count() before seeking:\n{emitted}"
    );

    let harness = format!(
        r#"{emitted}

fn main() {{
    // Multibyte offsets across 1-, 4-, and 2-byte UTF-8 scalars: "a🔥éz" (4 scalars, 8 bytes).
    assert_eq!(probe("a🔥éz".to_string(), "🔥".to_string(), 0), Some(1));
    assert_eq!(probe("a🔥éz".to_string(), "🔥".to_string(), 1), Some(1));
    assert_eq!(probe("a🔥éz".to_string(), "é".to_string(), 2), Some(2));
    assert_eq!(probe("a🔥éz".to_string(), "z".to_string(), 2), Some(3));
    assert_eq!(probe("a🔥éz".to_string(), "é".to_string(), 3), None);

    // offset == scalar length
    assert_eq!(probe("a🔥éz".to_string(), "".to_string(), 4), Some(4));
    assert_eq!(probe("a🔥éz".to_string(), "z".to_string(), 4), None);

    // offset > scalar length and negative offset
    assert_eq!(probe("a🔥éz".to_string(), "".to_string(), 5), None);
    assert_eq!(probe("a🔥éz".to_string(), "a".to_string(), -1), None);

    // Empty haystack boundaries
    assert_eq!(probe("".to_string(), "".to_string(), 0), Some(0));
    assert_eq!(probe("".to_string(), "".to_string(), 1), None);

    // Default 0 offset
    assert_eq!(probe_default("a🔥éz".to_string(), "z".to_string()), Some(3));
}}
"#
    );

    let dir = tempfile::tempdir().expect("tempdir for rustc");
    let src = dir.path().join("main.rs");
    let exe = dir.path().join("text_find_probe");
    std::fs::write(&src, &harness).expect("write generated harness");

    let compile = Command::new("rustc")
        .args(["--edition", "2024", "-o"])
        .arg(&exe)
        .arg(&src)
        .output()
        .expect("compile generated text.find harness with rustc");
    assert!(
        compile.status.success(),
        "rustc failed:\n{}\n--- source ---\n{harness}",
        String::from_utf8_lossy(&compile.stderr)
    );

    let run = Command::new(&exe)
        .output()
        .expect("execute compiled text.find harness");
    assert!(
        run.status.success(),
        "text.find harness failed ({}):\n{}",
        run.status,
        String::from_utf8_lossy(&run.stderr)
    );
}
