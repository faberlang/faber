use std::process::Command;

use radix_codegen_shared::CodeWriter;
use radix_hir::{
    DefId, HirEnum, HirExpression, HirExpressionKind, HirId, HirItem, HirItemKind, HirModule,
    HirVariant, HirVariantField,
};
use radix_lexer::{Interner, Span};
use radix_types::{Primitive, Type, TypeTable};

use crate::decl::generate_enum;
use crate::expr::generate_expr;
use crate::heritage::generate_heritage_items;
use crate::module::RustCodegen;

#[test]
fn builtin_fault_enums_and_unions_emit_coded_display_matching_clif() {
    let mut types = TypeTable::new();
    let text_ty = types.primitive(Primitive::String);
    let mut interner = Interner::new();
    let from_sym = interner.intern("from");
    let to_sym = interner.intern("to");
    let slot_tpl = interner.intern("§");
    let span = Span::new(0, 0);
    let mut next_def = 10u32;
    let mut alloc_def = || {
        let def = DefId(next_def);
        next_def += 1;
        def
    };

    let make_conv_variant =
        |name_str: &str, interner: &mut Interner, alloc_def: &mut dyn FnMut() -> DefId| {
            HirVariant {
                def_id: alloc_def(),
                name: interner.intern(name_str),
                fields: vec![
                    HirVariantField {
                        name: from_sym,
                        ty: text_ty,
                        span,
                    },
                    HirVariantField {
                        name: to_sym,
                        ty: text_ty,
                        span,
                    },
                ],
                span,
            }
        };
    let make_unit_variant =
        |name_str: &str, interner: &mut Interner, alloc_def: &mut dyn FnMut() -> DefId| {
            HirVariant {
                def_id: alloc_def(),
                name: interner.intern(name_str),
                fields: vec![],
                span,
            }
        };

    let cf_def = alloc_def();
    let cf_enum = HirEnum {
        name: interner.intern("ConversioFault"),
        type_params: vec![],
        commune_fields: vec![],
        variants: vec![
            make_conv_variant("Failed", &mut interner, &mut alloc_def),
            make_conv_variant("OutOfRange", &mut interner, &mut alloc_def),
        ],
    };
    let cf_ty = types.intern(Type::Enum(cf_def));

    let make_unit_enum = |enum_name: &str,
                          variant_names: &[&str],
                          interner: &mut Interner,
                          alloc_def: &mut dyn FnMut() -> DefId| {
        let def_id = alloc_def();
        let variants = variant_names
            .iter()
            .map(|name| make_unit_variant(name, interner, alloc_def))
            .collect();
        (
            def_id,
            HirEnum {
                name: interner.intern(enum_name),
                type_params: vec![],
                commune_fields: vec![],
                variants,
            },
        )
    };

    let (index_def, index_enum) = make_unit_enum(
        "IndexFault",
        &[
            "NegativeIndex",
            "ListIndexOutOfBounds",
            "ListWindowOutOfBounds",
            "TextIndexOutOfBounds",
            "TextWindowOutOfBounds",
            "BytesIndexOutOfBounds",
            "TensorStoreOutOfBounds",
        ],
        &mut interner,
        &mut alloc_def,
    );
    let (map_def, map_enum) = make_unit_enum(
        "MapFault",
        &["MissingKey", "ChangedDuringIteration", "PushAtCapacity"],
        &mut interner,
        &mut alloc_def,
    );
    let (range_def, range_enum) = make_unit_enum(
        "RangeFault",
        &[
            "RangeStep",
            "IntervalStep",
            "IntervalBoundsMonotonic",
            "IntervalClampEmpty",
        ],
        &mut interner,
        &mut alloc_def,
    );
    let (arith_def, arith_enum) = make_unit_enum(
        "ArithmeticaFault",
        &[
            "DivideByZero",
            "Overflow",
            "ModulusDivideByZero",
            "NegativeShiftCount",
            "ShiftCountTooLarge",
            "NegativeExponent",
        ],
        &mut interner,
        &mut alloc_def,
    );
    let (user_def, user_enum) =
        make_unit_enum("PlainOrdo", &["One"], &mut interner, &mut alloc_def);

    let index_ty = types.intern(Type::Enum(index_def));
    let _map_ty = types.intern(Type::Enum(map_def));
    let _range_ty = types.intern(Type::Enum(range_def));
    let _arith_ty = types.intern(Type::Enum(arith_def));
    let user_ty = types.intern(Type::Enum(user_def));
    let cf_or_text = types.intern(Type::Union(vec![cf_ty, text_ty]));
    let text_or_cf = types.intern(Type::Union(vec![text_ty, cf_ty]));

    let enums = vec![
        (cf_def, cf_enum),
        (index_def, index_enum),
        (map_def, map_enum),
        (range_def, range_enum),
        (arith_def, arith_enum),
        (user_def, user_enum),
    ];
    let module = HirModule {
        items: enums
            .iter()
            .cloned()
            .map(|(def_id, e)| HirItem {
                id: HirId(def_id.0),
                def_id,
                annotations: vec![],
                kind: HirItemKind::Enum(e),
                span,
            })
            .collect(),
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };

    let codegen = RustCodegen::new_with_types(&module, &interner, &types);
    let mut writer = CodeWriter::new();
    for (_, e) in &enums {
        generate_enum(&codegen, e, &types, &mut writer).expect("enum emits");
    }
    let _ = codegen.union_wrapper_name_for(&[cf_ty, text_ty], &types);
    let _ = codegen.union_wrapper_name_for(&[text_ty, cf_ty], &types);
    generate_heritage_items(&codegen, &module, &types, &mut writer).expect("union wrappers emit");
    let emitted = writer.finish();

    for family in [
        "ConversioFault",
        "IndexFault",
        "MapFault",
        "RangeFault",
        "ArithmeticaFault",
    ] {
        assert!(
            emitted.contains(&format!("impl ::core::fmt::Display for {family}")),
            "missing Display impl for {family}:\n{emitted}"
        );
    }
    assert!(
        emitted.contains("impl ::core::fmt::Display for __U_ConversioFault_textus"),
        "{emitted}"
    );
    assert!(
        emitted.contains("impl ::core::fmt::Display for __U_textus_ConversioFault"),
        "{emitted}"
    );
    assert!(
        !emitted.contains("impl ::core::fmt::Display for PlainOrdo"),
        "{emitted}"
    );

    let emit_format = |ty| {
        let format_expr = HirExpression {
            id: HirId(2),
            kind: HirExpressionKind::FormatCall(
                slot_tpl,
                vec![HirExpression {
                    id: HirId(1),
                    kind: HirExpressionKind::Path(DefId(999)),
                    ty: Some(ty),
                    span,
                }],
            ),
            ty: Some(text_ty),
            span,
        };
        let mut w = CodeWriter::new();
        generate_expr(&codegen, &format_expr, &types, &mut w, false, false, false)
            .expect("format expr emits");
        w.finish()
    };
    for ty in [cf_ty, index_ty, cf_or_text, text_or_cf] {
        let formatted = emit_format(ty);
        assert!(
            formatted.starts_with("format!(\"{") && !formatted.contains(":?"),
            "expected Display slot for {ty:?}, got: {formatted}"
        );
    }
    let user_formatted = emit_format(user_ty);
    assert!(
        user_formatted.starts_with("format!(\"{") && user_formatted.contains(":?"),
        "expected Debug slot for PlainOrdo, got: {user_formatted}"
    );

    // Compile and execute the emitted Display impls against the real runtime fault table.
    let runtime_contract_trap = include_str!("../runtime/rust-base/src/contract/trap.rs");
    let runtime_contract_tensor = include_str!("../runtime/rust-base/src/contract/tensor.rs");
    let runtime_trap = include_str!("../runtime/rust-base/src/trap.rs");
    let authority_rows = radix_runtime_contract::fault_codes::FAULT_CODES
        .iter()
        .map(|entry| {
            format!(
                "({:?}, {:?}, {:?}),",
                entry.code, entry.family, entry.variant
            )
        })
        .collect::<Vec<_>>()
        .join("\n        ");
    let faber_src = format!(
        r#"
pub trait FaberZero {{ fn faber_zero() -> Self; }}
impl FaberZero for String {{ fn faber_zero() -> Self {{ String::new() }} }}
pub mod stdout {{
    pub fn flush() -> std::io::Result<()> {{ Ok(()) }}
    pub fn eprintln(args: core::fmt::Arguments<'_>) {{ eprintln!("{{args}}"); }}
}}
pub mod contract {{
    pub mod tensor {{
        {runtime_contract_tensor}
    }}
    pub mod trap {{
        {runtime_contract_trap}
    }}
}}
pub mod trap {{
    {runtime_trap}
}}
"#
    );
    let probe = format!(
        r#"
{emitted}
fn main() {{
    let failed = ConversioFault::Failed {{ from: "textus".into(), to: "numerus".into() }};
    let oor = ConversioFault::OutOfRange {{ from: "fractus".into(), to: "numerus".into() }};
    let u1 = __U_ConversioFault_textus::ConversioFault(failed.clone());
    let u2 = __U_ConversioFault_textus::textus("plain".into());
    let r1 = __U_textus_ConversioFault::textus("plain".into());
    let r2 = __U_textus_ConversioFault::ConversioFault(failed.clone());
    println!("{{}}", failed);
    println!("{{}}", oor);
    println!("{{}}", IndexFault::NegativeIndex);
    println!("{{}}", MapFault::MissingKey);
    println!("{{}}", RangeFault::RangeStep);
    println!("{{}}", ArithmeticaFault::DivideByZero);
    println!("{{:?}}", PlainOrdo::One);
    println!("{{}}", u1);
    println!("value: {{}}", u1);
    println!("{{}}", u2);
    println!("value: {{}}", u2);
    println!("{{}}", r1);
    println!("{{}}", r2);
    let authority: &[(&str, &str, &str)] = &[
        {authority_rows}
    ];
    assert_eq!(faber::contract::trap::FAULT_CODES, authority);
}}
"#
    );
    let dir = tempfile::tempdir().expect("tempdir");
    let faber_rs = dir.path().join("faber.rs");
    let faber_rlib = dir.path().join("libfaber.rlib");
    let src = dir.path().join("probe.rs");
    let bin = dir.path().join("probe");
    std::fs::write(&faber_rs, &faber_src).expect("write faber shim");
    std::fs::write(&src, &probe).expect("write probe");
    let compile_faber = Command::new("rustc")
        .args([
            "--edition",
            "2024",
            "--crate-type",
            "lib",
            "--crate-name",
            "faber",
            "-Awarnings",
        ])
        .arg(&faber_rs)
        .arg("-o")
        .arg(&faber_rlib)
        .output()
        .expect("run rustc for faber");
    assert!(
        compile_faber.status.success(),
        "rustc faber failed:\n{}",
        String::from_utf8_lossy(&compile_faber.stderr)
    );
    let compile = Command::new("rustc")
        .args(["--edition", "2024", "-Awarnings", "--extern"])
        .arg(format!("faber={}", faber_rlib.display()))
        .arg(&src)
        .arg("-o")
        .arg(&bin)
        .output()
        .expect("run rustc");
    assert!(
        compile.status.success(),
        "rustc failed:\n{}",
        String::from_utf8_lossy(&compile.stderr)
    );
    let run = Command::new(&bin).output().expect("run probe");
    assert!(
        run.status.success(),
        "probe failed:\n{}",
        String::from_utf8_lossy(&run.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&run.stdout),
        concat!(
            "[ERR016] text to integer conversion failed\n",
            "[ERR017] float to integer conversion out of range\n",
            "[ERR018] expected non-negative integer index\n",
            "[ERR025] map missing key\n",
            "[ERR028] range step must be positive\n",
            "[ERR032] integer division failed\n",
            "PlainOrdo.One\n",
            "[ERR016] text to integer conversion failed\n",
            "value: [ERR016] text to integer conversion failed\n",
            "plain\n",
            "value: plain\n",
            "plain\n",
            "[ERR016] text to integer conversion failed\n",
        )
    );
}
