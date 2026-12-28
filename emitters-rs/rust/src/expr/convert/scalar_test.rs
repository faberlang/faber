use super::*;
use crate::expr::ExprEmitPolicy;
use crate::module::RustCodegen;
use radix_codegen_shared::CodeWriter;
use radix_hir::{HirExpressionKind, HirId, HirLiteral, HirModule};
use radix_lexer::{Interner, Span};
use radix_types::{Type, TypeTable};

#[test]
fn typed_handled_regex_refuses_but_recovery_and_text_channel_work() {
    let mut types = TypeTable::new();
    let typed = types.intern(Type::Error);
    let text = types.primitive(Primitive::String);
    let mut interner = Interner::new();
    let pattern = interner.intern("abc");
    let module = HirModule {
        items: vec![],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    let codegen = RustCodegen::new_with_types(&module, &interner, &types);
    let source = HirExpression {
        id: HirId(0),
        kind: HirExpressionKind::Literal(HirLiteral::String(pattern)),
        ty: Some(text),
        span: Span::new(0, 0),
    };
    let policy =
        ExprEmitPolicy::new(false, false, false).with_handled_result_label("handler", Some(typed));
    let mut writer = CodeWriter::new();
    let mut emitter = ExprEmitter::new(&codegen, &types, &mut writer, policy);
    let err = generate_regex_conversion_expr(&mut emitter, &source, None).unwrap_err();
    assert!(
        err.args
            .iter()
            .any(|arg| arg.name == "issue" && arg.value == "rust_typed_handled_conversion_not_yet")
    );
    assert!(generate_regex_conversion_expr(&mut emitter, &source, Some(&source)).is_ok());
    let mut writer = CodeWriter::new();
    let policy =
        ExprEmitPolicy::new(false, false, false).with_handled_result_label("handler", Some(text));
    let mut emitter = ExprEmitter::new(&codegen, &types, &mut writer, policy);
    assert!(generate_regex_conversion_expr(&mut emitter, &source, None).is_ok());
}

#[test]
fn handled_text_bool_routes_failure() {
    use radix_hir::{
        HirBinOp, HirBlock, HirCatch, HirConversionTarget, HirItem, HirItemKind, HirStruct,
    };
    use radix_types::DefId;
    let types = TypeTable::new();
    let text = types.primitive(Primitive::String);
    let boolean = types.primitive(Primitive::Bool);
    let mut interner = Interner::new();
    let err = interner.intern("err");
    let message = interner.intern("text to bool conversion failed");
    let module = HirModule {
        items: vec![HirItem {
            id: HirId(100),
            def_id: DefId(100),
            annotations: vec![],
            kind: HirItemKind::Struct(HirStruct {
                name: err,
                type_params: vec![],
                fields: vec![],
                methods: vec![],
                implements: vec![],
            }),
            span: Span::new(0, 0),
        }],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    let span = Span::new(0, 0);
    let mut emitted = Vec::new();
    for word in ["true", "false", "malformed"] {
        let symbol = interner.intern(word);
        let expression = |id, kind, ty| HirExpression {
            id: HirId(id),
            kind,
            ty: Some(ty),
            span,
        };
        let conversion = expression(
            1,
            HirExpressionKind::Conversion {
                source: Box::new(expression(
                    2,
                    HirExpressionKind::Literal(HirLiteral::String(symbol)),
                    text,
                )),
                target: HirConversionTarget::Type(boolean),
                params: vec![],
                recovery: None,
                route: None,
                implicit: None,
            },
            boolean,
        );
        let handled = expression(
            3,
            HirExpressionKind::Handled {
                body: HirBlock::simple(vec![], Some(Box::new(conversion.clone())), span),
                catch: Box::new(HirCatch {
                    binding_def_id: DefId(100),
                    binding_name: err,
                    binding_ty: Some(text),
                    body: HirBlock::simple(
                        vec![],
                        Some(Box::new(expression(
                            4,
                            HirExpressionKind::Binary(
                                HirBinOp::Eq,
                                Box::new(expression(5, HirExpressionKind::Path(DefId(100)), text)),
                                Box::new(expression(
                                    6,
                                    HirExpressionKind::Literal(HirLiteral::String(message)),
                                    text,
                                )),
                            ),
                            boolean,
                        ))),
                        span,
                    ),
                    span,
                }),
            },
            boolean,
        );
        let mut codegen = RustCodegen::new_with_types(&module, &interner, &types);
        let mut tokens = codegen.display_tokens().clone();
        tokens.true_ = "true".into();
        tokens.false_ = "false".into();
        codegen.set_display_tokens(tokens);
        let mut writer = CodeWriter::new();
        crate::expr::generate_expr(&codegen, &handled, &types, &mut writer, false, false, false)
            .unwrap();
        let result = writer.finish();
        assert!(
            result.contains("break 'fac_result Err(fac_err)"),
            "{result}"
        );
        assert!(!result.contains("trap::"), "{result}");
        emitted.push(result);
        let mut writer = CodeWriter::new();
        crate::expr::generate_expr(
            &codegen,
            &conversion,
            &types,
            &mut writer,
            false,
            false,
            false,
        )
        .unwrap();
        assert!(writer.finish().contains("trap::"));
    }
    let dir = std::env::temp_dir().join(format!("faber-bool-{}", std::process::id()));
    std::fs::create_dir_all(dir.join("src")).unwrap();
    let runtime = crate::embedded_runtime::runtime_crate_dir(&dir).unwrap();
    std::fs::write(dir.join("Cargo.toml"), format!("[package]\nname = \"bool-probe\"\nversion = \"0.1.0\"\nedition = \"2024\"\n[dependencies]\nfaber = {{ path = {:?} }}\n", runtime)).unwrap();
    std::fs::write(dir.join("src/main.rs"), format!("fn main() {{ assert_eq!((|| -> bool {{ {} }})(), true); assert_eq!((|| -> bool {{ {} }})(), false); assert_eq!((|| -> bool {{ {} }})(), true); }}", emitted[0], emitted[1], emitted[2])).unwrap();
    let output = std::process::Command::new("cargo")
        .args(["run", "--offline", "--quiet"])
        .current_dir(&dir)
        .env("CARGO_TARGET_DIR", dir.join("target"))
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn float_to_signed_rounding_and_recovery() {
    use radix_hir::HirConversionTarget;
    let types = TypeTable::new();
    let float = types.primitive(Primitive::Float);
    let signed = types.primitive(Primitive::Signed);
    let mut interner = Interner::new();
    let modes: Vec<_> = ["floor", "ceil", "half_even", "trunc"]
        .iter()
        .map(|s| interner.intern(s))
        .collect();
    let module = HirModule {
        items: vec![],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    let codegen = RustCodegen::new_with_types(&module, &interner, &types);
    let span = Span::new(0, 0);
    let mut functions = String::new();
    for (index, mode) in modes.iter().enumerate() {
        let expr = HirExpression {
            id: HirId(1),
            ty: Some(signed),
            span,
            kind: HirExpressionKind::Conversion {
                source: Box::new(HirExpression {
                    id: HirId(2),
                    ty: Some(float),
                    span,
                    kind: HirExpressionKind::Literal(HirLiteral::Float(-1.5)),
                }),
                target: HirConversionTarget::Type(signed),
                params: vec![*mode],
                recovery: Some(Box::new(HirExpression {
                    id: HirId(3),
                    ty: Some(signed),
                    span,
                    kind: HirExpressionKind::Literal(HirLiteral::Int(0)),
                })),
                route: None,
                implicit: None,
            },
        };
        let mut writer = CodeWriter::new();
        crate::expr::generate_expr(&codegen, &expr, &types, &mut writer, false, false, false)
            .unwrap();
        let emitted = writer.finish();
        assert!(
            emitted.contains([".floor()", ".ceil()", ".round_ties_even()", ".trunc()"][index]),
            "{emitted}"
        );
        assert!(emitted.contains("is_finite()"), "{emitted}");
        assert!(emitted.contains("try_from"), "{emitted}");
        // Replace only the emitted source literal so the same real dispatch can be
        // exercised with boundary and non-finite runtime values.
        let body = emitted.replace("-1.5", "x");
        assert_ne!(body, emitted);
        functions.push_str(&format!("fn f{index}(x: f64) -> i64 {{ {body} }}\n"));
    }
    let dir = std::env::temp_dir().join(format!("faber-signed-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let source = dir.join("probe.rs");
    std::fs::write(&source, format!("{functions}\nfn main() {{ assert_eq!(f0(-1.5), -2); assert_eq!(f1(-1.5), -1); assert_eq!(f2(2.5), 2); assert_eq!(f2(3.5), 4); assert_eq!(f3(-1.5), -1); for f in [f0, f1, f2, f3] {{ for x in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 9223372036854775808.0, -9223372036854777856.0] {{ assert_eq!(f(x), 0); }} assert_eq!(f(-9223372036854775808.0), i64::MIN); }} }}")).unwrap();
    let output = std::process::Command::new("rustc")
        .args(["--edition=2024", "-o"])
        .arg(dir.join("probe"))
        .arg(&source)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let output = std::process::Command::new(dir.join("probe"))
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    std::fs::remove_dir_all(dir).unwrap();
}
