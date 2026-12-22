//! The ruled direct encode `buf ⇇ (val ↦ list<b8, [K]> via le|be)` in emitted Rust.
//!
//! The receiver takes the source's `to_le_bytes` / `to_be_bytes` through one
//! `extend_from_slice`: no `OctetiN` carrier (the standalone conversion's list)
//! is built, the receiver expression is written before the source, and each
//! appears exactly once. An ordinary byte item keeps the single `push`.

use crate::module::RustCodegen;
use radix_codegen_shared::Codegen;
use radix_hir::{
    DefId, HirBlock, HirConversionTarget, HirExpression, HirExpressionKind, HirFunction, HirId,
    HirItem, HirItemKind, HirModule, HirParam, HirParamMode, HirStatement, HirStatementKind,
};
use radix_lexer::{Interner, Span};
use radix_syntax::CallablePosture;
use radix_types::{IndexExpr, NumericWidth, Primitive, Type, TypeTable};

fn span() -> Span {
    Span::new(0, 0)
}

fn path(def_id: u32, ty: radix_types::TypeId) -> HirExpression {
    HirExpression {
        id: HirId(def_id),
        ty: Some(ty),
        kind: HirExpressionKind::Path(DefId(def_id)),
        span: span(),
    }
}

/// `fn encode(mut list<b8> buf, u32 n, b8 byte) → void { buf ⇇ (n ↦ list<b8, [4]> via <hint>) }`,
/// or the ordinary single item `buf ⇇ byte` when `hint` is `None`.
fn sink_hir(interner: &mut Interner, types: &mut TypeTable, hint: Option<&str>) -> HirModule {
    let b8 = types.bits(radix_types::BitsWidth::B8);
    let list = types.array(b8);
    let scalar = types.sized_numeric(Primitive::Int, NumericWidth::U32);
    let four = types.intern_index(IndexExpr::Literal(4));
    let encoded = types.intern(Type::BoundedBytes { capacity: four });

    let encode = interner.intern("encode");
    let buf = interner.intern("buf");
    let n = interner.intern("n");

    let item = match hint {
        Some(hint) => HirExpression {
            id: HirId(21),
            ty: Some(encoded),
            kind: HirExpressionKind::Conversion {
                source: Box::new(path(12, scalar)),
                target: HirConversionTarget::Type(encoded),
                params: vec![interner.intern(hint)],
                recovery: None,
                route: None,
                implicit: None,
            },
            span: span(),
        },
        None => path(13, b8),
    };
    let sink = HirExpression {
        id: HirId(10),
        ty: None,
        kind: HirExpressionKind::SinkInto {
            sink: Box::new(path(11, list)),
            item: Box::new(item),
        },
        span: span(),
    };

    HirModule {
        items: vec![HirItem {
            annotations: Vec::new(),
            id: HirId(2),
            def_id: DefId(3),
            kind: HirItemKind::Function(Box::new(HirFunction {
                cli_args: None,
                name: encode,
                type_params: Vec::new(),
                params: vec![
                    HirParam {
                        def_id: DefId(11),
                        name: buf,
                        ty: list,
                        mode: HirParamMode::Mut,
                        optional: false,
                        sponte: false,
                        default: None,
                        span: span(),
                    },
                    HirParam {
                        def_id: DefId(12),
                        name: n,
                        ty: scalar,
                        mode: HirParamMode::Owned,
                        optional: false,
                        sponte: false,
                        default: None,
                        span: span(),
                    },
                    HirParam {
                        def_id: DefId(13),
                        name: interner.intern("byte"),
                        ty: b8,
                        mode: HirParamMode::Owned,
                        optional: false,
                        sponte: false,
                        default: None,
                        span: span(),
                    },
                ],
                ret_ty: None,
                err_ty: None,
                body: Some(HirBlock::simple(
                    vec![HirStatement {
                        id: HirId(13),
                        kind: HirStatementKind::Expr(sink),
                        span: span(),
                    }],
                    None,
                    span(),
                )),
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
            span: span(),
        }],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    }
}

fn body_line(code: &str, needle: &str) -> String {
    let line = code
        .lines()
        .find(|line| line.contains(needle))
        .unwrap_or_else(|| panic!("no `{needle}` in:\n{code}"));
    line.trim().to_owned()
}

#[test]
fn direct_byte_sink_extends_the_receiver_with_the_encoded_bytes() {
    for (hint, to) in [("le", "to_le_bytes"), ("be", "to_be_bytes")] {
        let mut interner = Interner::new();
        let mut types = TypeTable::new();
        let hir = sink_hir(&mut interner, &mut types, Some(hint));
        let code = RustCodegen::new(&hir, &interner)
            .generate(&hir, &types, &interner)
            .expect("the direct encode emits Rust")
            .code;
        let line = body_line(&code, "extend_from_slice");
        assert!(
            line.contains(&format!(
                "(*p_buf).extend_from_slice(&{{ let octeti_scalar: u32 = p_n; octeti_scalar.{to}() }});"
            )),
            "the receiver takes the encoded bytes directly, receiver first:\n{line}"
        );
        assert_eq!(
            line.matches("p_buf").count(),
            1,
            "the receiver is written once:\n{line}"
        );
        assert_eq!(
            line.matches("p_n").count(),
            1,
            "the source is read once:\n{line}"
        );
        assert!(
            !code.contains("OctetiN") && !code.contains(".push("),
            "no intermediate byte list is built or pushed:\n{code}"
        );
    }
}

#[test]
fn an_ordinary_byte_item_keeps_the_single_push() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let hir = sink_hir(&mut interner, &mut types, None);
    let code = RustCodegen::new(&hir, &interner)
        .generate(&hir, &types, &interner)
        .expect("the ordinary byte item emits Rust")
        .code;
    assert!(
        body_line(&code, "push(").contains("p_buf"),
        "the byte item is pushed:\n{code}"
    );
    assert!(!code.contains("extend_from_slice"), "{code}");
}
