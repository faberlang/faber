//! Go display tests for `list<b8, [N]>` / `bytes` indexed elements vs ordinary integers.

use crate::GoCodegen;
use radix_codegen_shared::CodeWriter;
use radix_hir::{
    DefId, HirArgMarker, HirBlock, HirExpression, HirExpressionKind as E, HirId, HirLiteral,
    HirLocal, HirLocalSize, HirModule, HirStatement, HirStatementKind,
};
use radix_lexer::Interner;
use radix_types::{BitsWidth, IndexExpr, NumericWidth, Primitive, Type, TypeId, TypeTable};
use std::process::Command;

fn span() -> radix_lexer::Span {
    radix_lexer::Span::new(0, 1)
}

fn expr(id: u32, kind: E, ty: Option<TypeId>) -> HirExpression {
    HirExpression {
        id: HirId(id),
        kind,
        ty,
        span: span(),
    }
}

fn emit_scriptum(
    codegen: &GoCodegen<'_>,
    template: radix_lexer::Symbol,
    args: &[HirExpression],
) -> String {
    let mut writer = CodeWriter::new();
    super::literal::generate_scriptum_expr(codegen, template, args, &mut writer)
        .expect("emit scriptum");
    writer.finish()
}

fn program_with_locals(locals: Vec<(DefId, radix_lexer::Symbol, TypeId)>) -> HirModule {
    let stmts = locals
        .into_iter()
        .enumerate()
        .map(|(i, (def_id, name, ty))| HirStatement {
            id: HirId(i as u32 + 1),
            kind: HirStatementKind::Local(HirLocal {
                def_id,
                name,
                ty: Some(ty),
                init: None,
                mutable: false,
                is_await: false,
                runtime_provided: false,
                await_store: None,
                size: HirLocalSize::None,
            }),
            span: span(),
        })
        .collect();
    HirModule {
        items: Vec::new(),
        entry: Some(HirBlock::simple(stmts, None, span())),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    }
}

#[test]
fn float_bit_pattern_bytes_display_hex_and_ints_stay_decimal() {
    let mut names = Interner::new();
    let mut types = TypeTable::new();
    let int_ty = types.primitive(Primitive::Int);
    let u8_ty = types.sized_numeric(Primitive::Int, NumericWidth::U8);
    let b8_ty = types.intern(Type::Bits(BitsWidth::B8));
    let b16_ty = types.intern(Type::Bits(BitsWidth::B16));
    let b32_ty = types.intern(Type::Bits(BitsWidth::B32));
    let b64_ty = types.intern(Type::Bits(BitsWidth::B64));
    let list_b8_ty = types.array(b8_ty);
    let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let four = types.intern_index(IndexExpr::Literal(4));
    let bbytes4_ty = types.intern(Type::BoundedBytes { capacity: four });
    let alias_bbytes4_ty = types.intern(Type::Alias(DefId(90), bbytes4_ty));
    let bounded_u8_ty = types.intern(Type::BoundedArray {
        element: u8_ty,
        capacity: four,
    });
    let ref_bbytes4_ty = types.intern(Type::Ref(
        radix_types::SemanticMutability::Immutable,
        alias_bbytes4_ty,
    ));

    let back_def = DefId(10);
    let ref_back_def = DefId(11);
    let bu8_def = DefId(12);
    let u8_def = DefId(13);
    let int_def = DefId(14);
    let copy_def = DefId(15);
    let b8_def = DefId(16);
    let lb8_def = DefId(17);
    let b16_def = DefId(18);
    let b32_def = DefId(19);
    let b64_def = DefId(20);
    let one_def = DefId(21);

    let program = program_with_locals(vec![
        (back_def, names.intern("back"), alias_bbytes4_ty),
        (ref_back_def, names.intern("ref_back"), ref_bbytes4_ty),
        (bu8_def, names.intern("bu8"), bounded_u8_ty),
        (u8_def, names.intern("u8v"), u8_ty),
        (int_def, names.intern("intv"), int_ty),
        (copy_def, names.intern("copyv"), u8_ty),
        (b8_def, names.intern("b8v"), b8_ty),
        (lb8_def, names.intern("lb8"), list_b8_ty),
        (b16_def, names.intern("b16v"), b16_ty),
        (b32_def, names.intern("b32v"), b32_ty),
        (b64_def, names.intern("b64v"), b64_ty),
        (one_def, names.intern("one"), f32_ty),
    ]);
    let tmpl_four = names.intern("§ § § §");
    let tmpl_ints = names.intern("u8=§ int=§ bu8=§ u8copy=§");
    let tmpl_bits = names.intern("b8=§ lb8=§ b16=§ b32=§ b64=§");
    let le_sym = names.intern("le");
    let be_sym = names.intern("be");

    let codegen = GoCodegen::new(&program, &types, &names);

    let idx = |id: u32, base: DefId, base_ty: TypeId, i: u64, elem_ty: TypeId| {
        expr(
            id,
            E::Index(
                Box::new(expr(id + 100, E::Path(base), Some(base_ty))),
                Box::new(expr(id + 200, E::Literal(HirLiteral::Int(i)), Some(int_ty))),
            ),
            Some(elem_ty),
        )
    };

    let four_expr = emit_scriptum(
        &codegen,
        tmpl_four,
        &[
            expr(
                1,
                E::Marked {
                    marker: HirArgMarker::Copy,
                    expr: Box::new(idx(10, back_def, alias_bbytes4_ty, 0, u8_ty)),
                },
                Some(u8_ty),
            ),
            idx(11, ref_back_def, ref_bbytes4_ty, 1, u8_ty),
            idx(12, back_def, bbytes4_ty, 2, u8_ty),
            idx(13, back_def, bbytes4_ty, 3, u8_ty),
        ],
    );
    assert_eq!(
        four_expr,
        r#"fmt.Sprintf("%v %v %v %v", fmt.Sprintf("0x%02x", l_back[0]), fmt.Sprintf("0x%02x", l_ref_back[1]), fmt.Sprintf("0x%02x", l_back[2]), fmt.Sprintf("0x%02x", l_back[3]))"#
    );

    let ints_expr = emit_scriptum(
        &codegen,
        tmpl_ints,
        &[
            expr(20, E::Path(u8_def), Some(u8_ty)),
            expr(21, E::Path(int_def), Some(int_ty)),
            idx(22, bu8_def, bounded_u8_ty, 0, u8_ty),
            expr(23, E::Path(copy_def), Some(u8_ty)),
        ],
    );
    assert_eq!(
        ints_expr,
        r#"fmt.Sprintf("u8=%v int=%v bu8=%v u8copy=%v", l_u8v, l_intv, func() uint8 { __xs := l_bu8; __i := int(0); if __i < 0 || __i >= len(__xs) { panic(rt.TrapFail("array index out of bounds")) }; return __xs[__i] }(), l_copyv)"#
    );

    let bits_expr = emit_scriptum(
        &codegen,
        tmpl_bits,
        &[
            expr(30, E::Path(b8_def), Some(b8_ty)),
            idx(31, lb8_def, list_b8_ty, 0, b8_ty),
            expr(32, E::Path(b16_def), Some(b16_ty)),
            expr(33, E::Path(b32_def), Some(b32_ty)),
            expr(34, E::Path(b64_def), Some(b64_ty)),
        ],
    );
    assert_eq!(
        bits_expr,
        r#"fmt.Sprintf("b8=%v lb8=%v b16=%v b32=%v b64=%v", fmt.Sprintf("0x%02x", l_b8v), fmt.Sprintf("0x%02x", l_lb8[0]), fmt.Sprintf("0x%04x", l_b16v), fmt.Sprintf("0x%08x", l_b32v), fmt.Sprintf("0x%016x", l_b64v))"#
    );

    let mut enc_le = CodeWriter::new();
    super::convert::bytes_endian::generate_scalar_octeti_write(
        &codegen,
        &expr(40, E::Path(one_def), Some(f32_ty)),
        &[le_sym],
        &mut enc_le,
    )
    .expect("emit le scalar write");
    let mut enc_be = CodeWriter::new();
    super::convert::bytes_endian::generate_scalar_octeti_write(
        &codegen,
        &expr(41, E::Path(one_def), Some(f32_ty)),
        &[be_sym],
        &mut enc_be,
    )
    .expect("emit be scalar write");

    let go_src = format!(
        r#"package main

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"math"
	"os"
)

func checkBytes(label string, got []byte, want []byte) {{
	if !bytes.Equal(got, want) {{
		fmt.Fprintf(os.Stderr, "%s mismatch: got %v want %v\n", label, got, want)
		os.Exit(2)
	}}
}}

type testRT struct{{}}

func (testRT) TrapFail(msg string) string {{ return msg }}

var rt testRT

func roundtrip(raw []byte, wantLe []byte, wantBe []byte) (float32, string, string) {{
	l_one := math.Float32frombits(binary.LittleEndian.Uint32(raw))
	l_back := {enc_le}
	l_ref_back := l_back
	checkBytes("le", l_back, wantLe)
	leLine := {four_expr}
	l_back = {enc_be}
	l_ref_back = l_back
	checkBytes("be", l_back, wantBe)
	beLine := {four_expr}
	return l_one, leLine, beLine
}}

func main() {{
	_, leLine, beLine := roundtrip([]byte{{0xde, 0xad, 0xbe, 0xef}}, []byte{{0xde, 0xad, 0xbe, 0xef}}, []byte{{0xef, 0xbe, 0xad, 0xde}})
	fmt.Println(leLine)
	fmt.Println(beLine)

	qnan, qnanLe, _ := roundtrip([]byte{{0x01, 0x00, 0xc0, 0x7f}}, []byte{{0x01, 0x00, 0xc0, 0x7f}}, []byte{{0x7f, 0xc0, 0x00, 0x01}})
	fmt.Println(qnanLe)
	fmt.Println(qnan == qnan)

	zero, zeroLe, _ := roundtrip([]byte{{0x00, 0x00, 0x00, 0x80}}, []byte{{0x00, 0x00, 0x00, 0x80}}, []byte{{0x80, 0x00, 0x00, 0x00}})
	fmt.Println(zeroLe)
	fmt.Println(zero == zero)

	_, snanLe, _ := roundtrip([]byte{{0x01, 0x00, 0x80, 0x7f}}, []byte{{0x01, 0x00, 0x80, 0x7f}}, []byte{{0x7f, 0x80, 0x00, 0x01}})
	fmt.Println(snanLe)

	l_back := []byte{{0xde, 0xad, 0xbe, 0xef}}
	l_bu8 := []uint8{{222, 173, 190, 239}}
	l_u8v := uint8(222)
	l_intv := int64(222)
	l_copyv := l_back[0]
	fmt.Println({ints_expr})

	l_b8v := uint8(0xde)
	l_lb8 := []uint8{{0xde}}
	l_b16v := uint16(0x00ff)
	l_b32v := uint32(0x000000ff)
	l_b64v := uint64(0xffffffffffffffff)
	fmt.Println({bits_expr})
}}
"#,
        enc_le = enc_le.finish(),
        enc_be = enc_be.finish(),
    );

    let dir = std::env::temp_dir().join(format!("faber-go-bits-display-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("create temp dir");
    std::fs::write(dir.join("go.mod"), "module bitsdisplaytest\n\ngo 1.22\n")
        .expect("write go.mod");
    std::fs::write(dir.join("main.go"), &go_src).expect("write main.go");
    let output = Command::new("go")
        .args(["run", "."])
        .current_dir(&dir)
        .output()
        .expect("run go test program");
    let _ = std::fs::remove_dir_all(&dir);
    assert!(
        output.status.success(),
        "go run failed:\n{}\n--- emitted Go ---\n{go_src}",
        String::from_utf8_lossy(&output.stderr)
    );
    let expected = "\
0xde 0xad 0xbe 0xef
0xef 0xbe 0xad 0xde
0x01 0x00 0xc0 0x7f
false
0x00 0x00 0x00 0x80
true
0x01 0x00 0x80 0x7f
u8=222 int=222 bu8=222 u8copy=222
b8=0xde lb8=0xde b16=0x00ff b32=0x000000ff b64=0xffffffffffffffff
";
    assert_eq!(
        String::from_utf8(output.stdout).expect("utf-8 stdout"),
        expected
    );
}
