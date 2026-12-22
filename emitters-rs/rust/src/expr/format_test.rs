//! EOT-5B byte-identity lemma.
//!
//! Scribe (`println!`, macro newline, space-joined slots) and the
//! `format!` template with embedded `\n` share one
//! choice table: `rust_scribe_format`, `rust_format_template`, and
//! `generate_format_arg_expr`. Native stdout is compared as bytes, never as
//! trimmed or normalized text. This is not a corpus-wide migration claim.

use super::super::{ExprEmitPolicy, ExprEmitter};
use super::{
    generate_scribe_expr_with_emitter, generate_scriptum_expr_with_emitter, rust_format_template,
    rust_scribe_format, rust_scribe_format_string,
};
use crate::module::RustCodegen;
use radix_codegen_shared::CodeWriter;
use radix_hir::{DefId, HirExpression, HirExpressionKind, HirId, HirLiteral, HirModule};
use radix_lexer::{Interner, Span};
use radix_types::{Primitive, Type, TypeTable};

fn span() -> Span {
    Span::new(0, 0)
}

fn empty_module() -> HirModule {
    HirModule {
        items: Vec::new(),
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    }
}

fn int_lit(id: u32, value: u64, types: &TypeTable) -> HirExpression {
    HirExpression {
        id: HirId(id),
        kind: HirExpressionKind::Literal(HirLiteral::Int(value)),
        ty: Some(types.primitive(Primitive::Int)),
        span: span(),
    }
}

fn text_lit(id: u32, payload: radix_lexer::Symbol, types: &TypeTable) -> HirExpression {
    HirExpression {
        id: HirId(id),
        kind: HirExpressionKind::Literal(HirLiteral::String(payload)),
        ty: Some(types.primitive(Primitive::String)),
        span: span(),
    }
}

fn composite_path(id: u32, types: &mut TypeTable) -> HirExpression {
    let number = types.primitive(Primitive::Int);
    let ty = types.intern(Type::Map(number, number));
    HirExpression {
        id: HirId(id),
        kind: HirExpressionKind::Path(DefId(9001)),
        ty: Some(ty),
        span: span(),
    }
}

struct Render {
    display: &'static str,
    debug: &'static str,
}

fn choice_of(arg: &HirExpression, types: &TypeTable) -> &'static str {
    rust_scribe_format(arg, types)
}

fn assert_bytes_eq(left: &[u8], right: &[u8]) {
    assert_eq!(
        left, right,
        "EOT-5B compares native output as bytes, not normalized text\nleft={left:?}\nright={right:?}"
    );
}

fn decode_format_source(source: &str) -> String {
    let mut out = String::new();
    let mut chars = source.chars();
    while let Some(ch) = chars.next() {
        if ch != '\\' {
            out.push(ch);
            continue;
        }
        match chars.next() {
            Some('\\') => out.push('\\'),
            Some('"') => out.push('"'),
            Some('n') => out.push('\n'),
            Some('t') => out.push('\t'),
            Some('r') => out.push('\r'),
            Some(other) => {
                out.push('\\');
                out.push(other);
            }
            None => out.push('\\'),
        }
    }
    out
}

fn apply_runtime_format(runtime: &str, values: &[Render]) -> Vec<u8> {
    let mut out = String::new();
    let mut chars = runtime.chars().peekable();
    let mut next_arg = 0usize;
    while let Some(ch) = chars.next() {
        if ch != '{' {
            if ch == '}' {
                assert_eq!(
                    chars.next(),
                    Some('}'),
                    "unescaped '}}' in runtime format {runtime:?}"
                );
                out.push('}');
                continue;
            }
            out.push(ch);
            continue;
        }
        if chars.peek() == Some(&'{') {
            chars.next();
            out.push('{');
            continue;
        }
        let mut spec = String::new();
        loop {
            let next = chars.next().expect("format slot must close");
            if next == '}' {
                break;
            }
            spec.push(next);
        }
        let (index, debug) = if let Some(digits) = spec.strip_suffix(":?") {
            let index = if digits.is_empty() {
                let current = next_arg;
                next_arg += 1;
                current
            } else {
                digits.parse::<usize>().expect("indexed debug slot")
            };
            (index, true)
        } else if spec.is_empty() {
            let current = next_arg;
            next_arg += 1;
            (current, false)
        } else {
            (spec.parse::<usize>().expect("indexed display slot"), false)
        };
        let value = values.get(index).expect("format arg");
        out.push_str(if debug { value.debug } else { value.display });
    }
    out.into_bytes()
}

fn native_from_source_format(source: &str, values: &[Render]) -> Vec<u8> {
    apply_runtime_format(&decode_format_source(source), values)
}

fn scribe_native_bytes(args: &[HirExpression], types: &TypeTable, values: &[Render]) -> Vec<u8> {
    let source = rust_scribe_format_string(args, types);
    let mut bytes = native_from_source_format(&source, values);
    bytes.push(b'\n');
    bytes
}

fn template_native_bytes(
    template: &str,
    args: &[HirExpression],
    types: &TypeTable,
    values: &[Render],
) -> Vec<u8> {
    native_from_source_format(&rust_format_template(template, args, types), values)
}

fn emit_scribe(args: &[HirExpression], types: &TypeTable, interner: &Interner) -> String {
    let module = empty_module();
    let codegen = RustCodegen::new_with_types(&module, interner, types);
    let mut writer = CodeWriter::new();
    let policy = ExprEmitPolicy::new(false, false, false);
    let mut emitter = ExprEmitter::new(&codegen, types, &mut writer, policy);
    generate_scribe_expr_with_emitter(&mut emitter, args).expect("scribe emit");
    writer.finish()
}

fn emit_scriptum(
    payload: &str,
    args: &[HirExpression],
    types: &TypeTable,
    interner: &mut Interner,
) -> String {
    let template = interner.intern_raw(payload);
    let module = empty_module();
    let codegen = RustCodegen::new_with_types(&module, interner, types);
    let mut writer = CodeWriter::new();
    let policy = ExprEmitPolicy::new(false, false, false);
    let mut emitter = ExprEmitter::new(&codegen, types, &mut writer, policy);
    generate_scriptum_expr_with_emitter(&mut emitter, template, args).expect("scriptum emit");
    writer.finish()
}

fn quoted_format_body(emitted: &str) -> &str {
    let start = emitted
        .find('"')
        .expect("emitted format string starts with a quote");
    let bytes = emitted.as_bytes();
    let mut end = start + 1;
    while end < bytes.len() {
        if bytes[end] == b'"' && bytes[end - 1] != b'\\' {
            break;
        }
        end += 1;
    }
    &emitted[start + 1..end]
}

#[test]
fn eot5b_byte_identity_lemma_scribe_vs_template() {
    // Shared table: rust_scribe_format / rust_format_template /
    // generate_format_arg_expr. Representative pre (scribe) vs post
    // (`"§ …\n"` constructor) native output is byte-identical. Not a
    // corpus-wide migration claim.
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let escaped = interner.intern_raw(r#"say \"hi\""#);
    let primitive = int_lit(1, 7, &types);
    let text = text_lit(2, escaped, &types);
    let composite = composite_path(3, &mut types);
    let args = [primitive, text, composite];

    let choices: Vec<&'static str> = args.iter().map(|arg| choice_of(arg, &types)).collect();
    assert_eq!(
        choices,
        ["{}", "{}", "{:?}"],
        "primitive Display vs composite Debug must diverge; a collapsed table fails the lemma"
    );
    assert_eq!(rust_scribe_format_string(&args, &types), "{} {} {:?}");

    let sequential = rust_format_template("§ § §\n", &args, &types);
    let indexed = rust_format_template("§0 §1 §2\n", &args, &types);
    assert_eq!(sequential.as_bytes(), b"{} {} {:?}\\n");
    assert_eq!(indexed.as_bytes(), b"{0} {1} {2:?}\\n");
    for (index, choice) in choices.iter().enumerate() {
        assert!(
            sequential.contains(choice),
            "sequential template must reuse rust_scribe_format choice {choice} at {index}: {sequential}"
        );
        let indexed_slot = if *choice == "{:?}" {
            format!("{{{index}:?}}")
        } else {
            format!("{{{index}}}")
        };
        assert!(
            indexed.contains(&indexed_slot),
            "indexed template must reuse rust_scribe_format choice {choice} at {index}: {indexed}"
        );
    }

    let values = [
        Render {
            display: "7",
            debug: "debug-7",
        },
        Render {
            display: r#"say "hi""#,
            debug: r#""say \"hi\"""#,
        },
        Render {
            display: "pair",
            debug: "(1, 2)",
        },
    ];
    // Composite Display vs Debug differ so a wrong {}/{:?} choice fails
    // the byte comparison, not only the slot-string assertion.
    assert_ne!(values[2].display.as_bytes(), values[2].debug.as_bytes());

    let scribe_bytes = scribe_native_bytes(&args, &types, &values);
    let sequential_bytes = template_native_bytes("§ § §\n", &args, &types, &values);
    let indexed_bytes = template_native_bytes("§0 §1 §2\n", &args, &types, &values);
    assert_bytes_eq(&scribe_bytes, &sequential_bytes);
    assert_bytes_eq(&scribe_bytes, &indexed_bytes);
    assert!(
        scribe_bytes.ends_with(b"\n"),
        "trailing newline is part of the native byte contract: {scribe_bytes:?}"
    );
    assert_eq!(scribe_bytes, b"7 say \"hi\" (1, 2)\n");

    let escaped_template = rust_format_template("say \"§\" {ok}\n", &args[..1], &types);
    assert_eq!(escaped_template.as_bytes(), b"say \\\"{}\\\" {{ok}}\\n");
    let escaped_bytes = template_native_bytes("say \"§\" {ok}\n", &args[..1], &types, &values[..1]);
    assert_eq!(escaped_bytes, b"say \"7\" {ok}\n");

    let scribe_emit = emit_scribe(&args[..2], &types, &interner);
    let scriptum_emit = emit_scriptum("§ §\\n", &args[..2], &types, &mut interner);
    assert!(
        scribe_emit.starts_with("faber::stdout::println(format_args!(\""),
        "scribe path must lower through the buffered stdout writer: {scribe_emit}"
    );
    assert!(
        scriptum_emit.starts_with("format!(\""),
        "template path must lower through format!: {scriptum_emit}"
    );
    let scribe_body = quoted_format_body(&scribe_emit);
    let scriptum_body = quoted_format_body(&scriptum_emit);
    let mut scribe_with_newline = decode_format_source(scribe_body);
    scribe_with_newline.push('\n');
    assert_bytes_eq(
        scribe_with_newline.as_bytes(),
        decode_format_source(scriptum_body).as_bytes(),
    );
}

// ── SCR-09P-01: format/print argument emission ─────────────────────────────
