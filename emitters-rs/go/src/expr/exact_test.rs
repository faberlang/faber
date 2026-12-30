//! Emit tests for the exact integer semantics (d11-6 rulings 14, 15, 17, 19,
//! 22, 23; unit U6g).

use super::*;
use radix_hir::{
    DefId, HirBinOp, HirBlock, HirId, HirLocal, HirModule, HirStatement, HirStatementKind,
};
use radix_lexer::{Interner, Span};
use radix_types::TypeId;

fn span() -> Span {
    Span::new(0, 1)
}

/// A codegen whose entry block declares one local per `(def, name, type)`.
fn codegen<'a>(
    types: &'a TypeTable,
    interner: &'a mut Interner,
    bindings: &[(u32, &str, TypeId)],
) -> GoCodegen<'a> {
    let locals = bindings
        .iter()
        .map(|(def, name, ty)| HirStatement {
            id: HirId(*def),
            kind: HirStatementKind::Local(HirLocal {
                def_id: DefId(*def),
                name: interner.intern(name),
                ty: Some(*ty),
                init: None,
                mutable: false,
                is_await: false,
                runtime_provided: false,
                await_store: None,
                size: radix_hir::HirLocalSize::None,
            }),
            span: span(),
        })
        .collect();
    let hir = Box::leak(Box::new(HirModule {
        items: Vec::new(),
        entry: Some(HirBlock::simple(locals, None, span())),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    }));
    GoCodegen::new(hir, types, interner)
}

fn path(def: u32, ty: TypeId) -> HirExpression {
    HirExpression {
        id: HirId(def),
        kind: HirExpressionKind::Path(DefId(def)),
        ty: Some(ty),
        span: span(),
    }
}

fn binary(op: HirBinOp, lhs: HirExpression, rhs: HirExpression, ty: TypeId) -> HirExpression {
    HirExpression {
        id: HirId(91),
        kind: HirExpressionKind::Binary(op, Box::new(lhs), Box::new(rhs)),
        ty: Some(ty),
        span: span(),
    }
}

#[test]
fn narrowing_store_result_keeps_its_sized_carrier_before_exact_lift() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let i8_ty = types.sized_numeric(Primitive::Int, radix_types::NumericWidth::I8);
    let cg = codegen(&types, &mut interner, &[(2, "a", i8_ty), (3, "b", i8_ty)]);
    let source = binary(HirBinOp::Add, path(2, i8_ty), path(3, i8_ty), i8_ty);
    let narrowed = HirExpression {
        id: HirId(92),
        kind: HirExpressionKind::Conversion {
            source: Box::new(source),
            target: HirConversionTarget::Type(i8_ty),
            params: Vec::new(),
            recovery: None,
            route: None,
            implicit: Some(exact::carrier_exit_site()),
        },
        ty: Some(i8_ty),
        span: span(),
    };
    let mut writer = CodeWriter::new();
    exact::generate_exact_operand(&cg, &narrowed, &mut writer)
        .expect("an implicit integer store can be lifted into the exact carrier");
    let emitted = writer.finish();
    assert!(
        emitted.contains("rt.ExactI(int64(rt.ExactStore[int8]("),
        "the store returns its instantiated int8 directly before the exact lift: {emitted}"
    );
    assert!(
        !emitted.contains("int64(int8(rt.ExactStore[int8]("),
        "do not re-cast the store result through int8: {emitted}"
    );
}

#[test]
fn unsigned_narrowing_store_result_keeps_its_carrier_before_exact_lift() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let u8_ty = types.sized_numeric(Primitive::Int, radix_types::NumericWidth::U8);
    let cg = codegen(&types, &mut interner, &[(2, "a", u8_ty), (3, "b", u8_ty)]);
    let source = binary(HirBinOp::Add, path(2, u8_ty), path(3, u8_ty), u8_ty);
    let narrowed = HirExpression {
        id: HirId(92),
        kind: HirExpressionKind::Conversion {
            source: Box::new(source),
            target: HirConversionTarget::Type(u8_ty),
            params: Vec::new(),
            recovery: None,
            route: None,
            implicit: Some(exact::carrier_exit_site()),
        },
        ty: Some(u8_ty),
        span: span(),
    };
    let mut writer = CodeWriter::new();
    exact::generate_exact_operand(&cg, &narrowed, &mut writer).expect("unsigned store lifts");
    let emitted = writer.finish();
    assert!(
        emitted.contains("rt.ExactU(uint64(rt.ExactStore[uint8]("),
        "the unsigned store result is lifted directly: {emitted}"
    );
}

/// The `is_exact_root` and `is_exact_node` tests are one predicate, shared by
/// the conversion and comparison sites.
#[test]
fn exact_root_and_node_predicates_agree() {
    let mut interner = Interner::new();
    let types = TypeTable::new();
    let i64_ty = types.primitive(Primitive::Int);
    let cg = codegen(&types, &mut interner, &[(2, "a", i64_ty)]);
    let sum = binary(HirBinOp::Add, path(2, i64_ty), path(2, i64_ty), i64_ty);
    let plain = path(2, i64_ty);
    assert!(exact::is_exact_root(&cg, &sum) && exact::is_exact_node(&cg, &sum));
    assert!(!exact::is_exact_root(&cg, &plain) && !exact::is_exact_node(&cg, &plain));
}

fn emit_go_source(source: &str) -> String {
    let fixture = radix_semantic::test_support::analyze_source_for_target_la(
        source,
        radix_target::Target::HirGo,
    );
    assert!(fixture.success(), "{:?}", fixture.diagnostics);
    let hir = fixture.hir.as_ref().expect("HIR module");
    let codegen = GoCodegen::new(hir, &fixture.types, &fixture.interner);
    let mut writer = CodeWriter::new();
    for item in &hir.items {
        codegen
            .generate_item(item, &mut writer)
            .expect("generate Go item");
    }
    writer.finish()
}

fn fn_body<'a>(go: &'a str, name: &str) -> &'a str {
    let needle = format!("func {name}(");
    let start = go
        .find(&needle)
        .unwrap_or_else(|| panic!("missing function {name} in:\n{go}"));
    let rest = &go[start..];
    let end = rest.find("\n}\n").map_or(rest.len(), |idx| idx + 3);
    &rest[..end]
}

#[test]
fn direct_i64_add_avoids_inf_helpers_while_wide_controls_stay_exact() {
    let source = r"
functio side(i64 x) → i64 { redde x }
functio add(i64 a, i64 b) → i64 { redde a + b }
functio add_signed(signatus a, signatus b) → signatus { redde a + b }
functio add_local(i64 a, i64 b) → i64 {
    varia i64 s ← a + b
    redde s
}
functio add_assign(i64 a, i64 b) → i64 {
    varia i64 s ← 0
    s ← a + b
    redde s
}
functio add_mixed(i64 a, i32 b) → i64 { redde a + b }
functio add_lit(i64 a) → i64 { redde a + 1 }
functio add_neg_lit(i64 a) → i64 { redde a + (-1) }
functio add_min_lit(i64 a) → i64 { redde a + (-9223372036854775808) }
functio add_side(i64 a, i64 b) → i64 { redde side(a) + side(b) }
functio add_nested(i64 a, i64 b, i64 c) → i64 { redde (a + b) + c }
functio add_mul_add(i64 a, i64 b, i64 c) → i64 { redde (a * b) + c }
functio add_i64_u64(i64 a, u64 b) → i64 { redde a + b }
functio add_to_i32(i64 a, i64 b) → i32 { redde a + b }
functio add_to_sat(i64 a, i64 b) → saturatus<i64> { redde a + b }
functio add_big_lit(i64 a) → i64 { redde a + 9223372036854775808 }
";
    let go = emit_go_source(source);
    for eligible in [
        "add",
        "add_signed",
        "add_local",
        "add_assign",
        "add_mixed",
        "add_lit",
        "add_neg_lit",
        "add_min_lit",
        "add_side",
    ] {
        let body = fn_body(&go, eligible);
        assert!(
            !body.contains("Inf"),
            "{eligible} must avoid Inf helpers:\n{body}"
        );
        assert!(
            !body.contains("ExactAdd") && !body.contains("ExactStore"),
            "{eligible} must avoid ExactX add/store helpers:\n{body}"
        );
        assert!(
            body.contains("rt.ExactTrapAddI64("),
            "{eligible} must call rt.ExactTrapAddI64 on overflow:\n{body}"
        );
    }
    assert!(
        fn_body(&go, "add").contains(r#"rt.ExactTrapAddI64(__l, __r, "return")"#),
        "{go}"
    );
    assert!(
        fn_body(&go, "add_local").contains(r#"rt.ExactTrapAddI64(__l, __r, "declaration of `s`")"#),
        "{go}"
    );
    assert!(
        fn_body(&go, "add_assign").contains(r#"rt.ExactTrapAddI64(__l, __r, "assignment to `s`")"#),
        "{go}"
    );
    for wide_control in [
        "add_nested",
        "add_mul_add",
        "add_i64_u64",
        "add_to_i32",
        "add_to_sat",
    ] {
        let body = fn_body(&go, wide_control);
        assert!(
            body.contains("rt.InfAdd("),
            "{wide_control} must stay on exact Inf arithmetic:\n{body}"
        );
    }
    let big_lit_body = fn_body(&go, "add_big_lit");
    assert!(
        big_lit_body.contains("rt.ExactAdd(") || big_lit_body.contains("rt.InfAdd("),
        "add_big_lit must stay on exact arithmetic:\n{big_lit_body}"
    );
}

#[test]
fn genuine_inf_add_to_i64_stays_on_inf_path() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let inf_ty = types.sized_numeric(Primitive::Int, radix_types::NumericWidth::Inf);
    let i64_ty = types.sized_numeric(Primitive::Int, radix_types::NumericWidth::I64);
    let cg = codegen(&types, &mut interner, &[(2, "a", inf_ty), (3, "b", inf_ty)]);
    let sum = binary(HirBinOp::Add, path(2, inf_ty), path(3, inf_ty), inf_ty);
    let mut writer = CodeWriter::new();
    exact::generate_implicit_store(&cg, &sum, i64_ty, &exact::carrier_exit_site(), &mut writer)
        .expect("inf store into i64");
    let emitted = writer.finish();
    assert!(emitted.contains("rt.InfStoreI("), "{emitted}");
    assert!(emitted.contains("rt.InfAdd("), "{emitted}");
    assert!(!emitted.contains("ExactTrapAddI64"), "{emitted}");
}

#[test]
fn direct_i64_add_matches_inf_reference_at_runtime() {
    if std::process::Command::new("go")
        .arg("version")
        .output()
        .is_err()
    {
        return;
    }
    let source = r"
functio add(i64 a, i64 b) → i64 { redde a + b }
functio add_local(i64 a, i64 b) → i64 {
    varia i64 s ← a + b
    redde s
}
functio add_assign(i64 a, i64 b) → i64 {
    varia i64 s ← 0
    s ← a + b
    redde s
}
functio add_nested(i64 a, i64 b, i64 c) → i64 { redde (a + b) + c }
";
    let emitted = emit_go_source(source);
    let harness = format!(
        r#"package main

import (
    "fmt"
    "math"
    rt "faber/rt"
)

{emitted}

var trace []string

func side(x int64) int64 {{
    trace = append(trace, fmt.Sprintf("%d", x))
    return x
}}

func add_side(p_a int64, p_b int64) int64 {{
    return {side_body}
}}

func capture(fn func() int64) (val int64, trap string) {{
    defer func() {{
        if r := recover(); r != nil {{
            trap = fmt.Sprint(r)
        }}
    }}()
    return fn(), ""
}}

func refAdd(a, b int64, pos string) int64 {{
    return int64(rt.InfStoreI(rt.InfCheckWidth(rt.InfAdd(rt.InfI(a), rt.InfI(b)), 128, true), math.MinInt64, math.MaxInt64, "i64", pos, ""))
}}

func main() {{
    pairs := [][2]int64{{
        {{0, 0}},
        {{0, 5}},
        {{-5, 0}},
        {{0, math.MaxInt64}},
        {{0, math.MinInt64}},
        {{5, -3}},
        {{-5, 3}},
        {{math.MaxInt64, math.MinInt64}},
        {{math.MinInt64, math.MaxInt64}},
        {{math.MaxInt64, -1}},
        {{math.MinInt64, 1}},
        {{math.MaxInt64, 0}},
        {{math.MinInt64, 0}},
        {{4611686018427387904, 4611686018427387903}},
        {{-4611686018427387904, -4611686018427387904}},
        {{math.MaxInt64, 1}},
        {{math.MaxInt64, math.MaxInt64}},
        {{math.MinInt64, -1}},
        {{math.MinInt64, math.MinInt64}},
    }}
    for _, p := range pairs {{
        a, b := p[0], p[1]
        for _, tc := range []struct {{
            name string
            pos  string
            got  func() int64
        }}{{
            {{"add", "return", func() int64 {{ return add(a, b) }}}},
            {{"add_local", "declaration of `s`", func() int64 {{ return add_local(a, b) }}}},
            {{"add_assign", "assignment to `s`", func() int64 {{ return add_assign(a, b) }}}},
        }} {{
            gv, gt := capture(tc.got)
            rv, rtMsg := capture(func() int64 {{ return refAdd(a, b, tc.pos) }})
            if gv != rv || gt != rtMsg {{
                panic(fmt.Sprintf("%s(%d,%d): got (%d,%q) want (%d,%q)", tc.name, a, b, gv, gt, rv, rtMsg))
            }}
        }}
        trace = nil
        sv, st := capture(func() int64 {{ return add_side(a, b) }})
        rv, rtMsg := capture(func() int64 {{ return refAdd(a, b, "return") }})
        if sv != rv || st != rtMsg {{
            panic(fmt.Sprintf("add_side(%d,%d): got (%d,%q) want (%d,%q)", a, b, sv, st, rv, rtMsg))
        }}
        wantTrace := fmt.Sprintf("[%d %d]", a, b)
        if fmt.Sprint(trace) != wantTrace {{
            panic(fmt.Sprintf("add_side(%d,%d) trace = %v, want %s", a, b, trace, wantTrace))
        }}
    }}
    if got := add_nested(math.MaxInt64, 1, -1); got != math.MaxInt64 {{
        panic(fmt.Sprintf("add_nested(MAX,1,-1) = %d, want MAX", got))
    }}
    fmt.Println("ok")
}}
"#,
        side_body = {
            let side_go = emit_go_source(
                "functio side(i64 x) → i64 { redde x }\nfunctio add_side(i64 a, i64 b) → i64 { redde side(a) + side(b) }",
            );
            let body = fn_body(&side_go, "add_side");
            body.split_once("return ")
                .expect("return in add_side")
                .1
                .trim_end()
                .trim_end_matches('}')
                .trim()
                .to_owned()
        }
    );
    let dir = tempfile::tempdir().expect("tempdir");
    let runtime = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("runtime");
    std::fs::write(
        dir.path().join("go.mod"),
        format!(
            "module test\n\ngo 1.22\nrequire faber/rt v0.0.0\nreplace faber/rt => {}\n",
            runtime.display()
        ),
    )
    .expect("write go.mod");
    std::fs::write(dir.path().join("main.go"), harness).expect("write main.go");
    let run = std::process::Command::new("go")
        .args(["run", "."])
        .current_dir(dir.path())
        .output()
        .expect("go run");
    assert!(
        run.status.success(),
        "stderr:\n{}\nstdout:\n{}",
        String::from_utf8_lossy(&run.stderr),
        String::from_utf8_lossy(&run.stdout)
    );
    assert_eq!(String::from_utf8_lossy(&run.stdout).trim(), "ok");
}

fn bounded_acc_fixture_source() -> &'static str {
    r"
functio loop_acc() purus → signatus {
    sit lista<signatus> edges ← [-300, -129, -128, -1, 0, 1, 127, 128]
    varia signatus acc ← 0
    itera ex edges sit x {
        sit modulus<i8> c ← x ↦ modulus<i8>
        sit signatus v ← (c ↦ i8) ↦ signatus
        acc ← (acc * 31 + v) % 1000000007
    }
    redde acc
}

functio loop_acc_neg_inputs() purus → signatus {
    sit lista<signatus> edges ← [-128, -127, -1]
    varia signatus acc ← 0
    itera ex edges sit x {
        sit modulus<i8> c ← x ↦ modulus<i8>
        sit signatus v ← (c ↦ i8) ↦ signatus
        acc ← (acc * 31 + v) % 1000000007
    }
    redde acc
}

functio loop_acc_neg_mul() purus → signatus {
    sit lista<signatus> edges ← [-128, -1, 0, 1, 127]
    varia signatus acc ← 0
    itera ex edges sit x {
        sit modulus<i8> c ← x ↦ modulus<i8>
        sit signatus v ← (c ↦ i8) ↦ signatus
        acc ← (acc * (-31) + v) % 1000000007
    }
    redde acc
}

functio loop_acc_neg_div() purus → signatus {
    sit lista<signatus> edges ← [-128, -1, 0, 1, 127]
    varia signatus acc ← 0
    itera ex edges sit x {
        sit modulus<i8> c ← x ↦ modulus<i8>
        sit signatus v ← (c ↦ i8) ↦ signatus
        acc ← (acc * 31 + v) % (-1000000007)
    }
    redde acc
}

functio loop_acc_sub_commuted() purus → signatus {
    sit lista<signatus> edges ← [-128, -1, 0, 1, 127]
    varia signatus acc ← 0
    itera ex edges sit x {
        sit modulus<i8> c ← x ↦ modulus<i8>
        sit signatus v ← (c ↦ i8) ↦ signatus
        acc ← (acc * 31 - v) % 1000000007
    }
    redde acc
}

functio loop_acc_boundary_mod_minus_one() purus → signatus {
    sit lista<signatus> edges ← [-128, -1, 0, 1, 127]
    varia signatus acc ← 1000000006
    itera ex edges sit x {
        sit modulus<i8> c ← x ↦ modulus<i8>
        sit signatus v ← (c ↦ i8) ↦ signatus
        acc ← (acc * 31 + v) % 1000000007
    }
    redde acc
}

functio loop_acc_boundary_neg_init() purus → signatus {
    sit lista<signatus> edges ← [-128, -1, 0, 1, 127]
    varia signatus acc ← -1
    itera ex edges sit x {
        sit modulus<i8> c ← x ↦ modulus<i8>
        sit signatus v ← (c ↦ i8) ↦ signatus
        acc ← (acc * 31 + v) % 1000000007
    }
    redde acc
}

functio loop_acc_boundary_i64_fit() purus → signatus {
    sit lista<signatus> edges ← [-128, -1, 0, 1, 127]
    varia signatus acc ← 297528130221121796
    itera ex edges sit x {
        sit modulus<i8> c ← x ↦ modulus<i8>
        sit signatus v ← (c ↦ i8) ↦ signatus
        acc ← (acc * 31 + v) % 1000000007
    }
    redde acc
}

functio loop_acc_i64_commuted() purus → i64 {
    sit lista<signatus> edges ← [-128, -1, 0, 1, 127]
    varia i64 acc ← 0
    itera ex edges sit x {
        sit modulus<i8> c ← x ↦ modulus<i8>
        sit signatus v ← (c ↦ i8) ↦ signatus
        acc ← (v + 31 * acc) % 1000000007
    }
    redde acc
}

functio loop_acc_wide_init() purus → signatus {
    sit lista<signatus> edges ← [-128, -1, 0, 1, 127]
    varia signatus acc ← 297528130221121797
    itera ex edges sit x {
        sit modulus<i8> c ← x ↦ modulus<i8>
        sit signatus v ← (c ↦ i8) ↦ signatus
        acc ← (acc * 31 + v) % 1000000007
    }
    redde acc
}

functio loop_acc_wide_max_init() purus → signatus {
    sit lista<signatus> edges ← [-128, -1, 0, 1, 127]
    varia signatus acc ← 9223372036854775807
    itera ex edges sit x {
        sit modulus<i8> c ← x ↦ modulus<i8>
        sit signatus v ← (c ↦ i8) ↦ signatus
        acc ← (acc * 31 + v) % 1000000007
    }
    redde acc
}

functio loop_acc_wide_mul() purus → signatus {
    sit lista<signatus> edges ← [-128, -1, 0, 1, 127]
    varia signatus acc ← 0
    itera ex edges sit x {
        sit modulus<i8> c ← x ↦ modulus<i8>
        sit signatus v ← (c ↦ i8) ↦ signatus
        acc ← (acc * 10000000000 + v) % 1000000007
    }
    redde acc
}

functio loop_acc_wide_addend() purus → signatus {
    sit lista<signatus> edges ← [-128, -1, 0, 1, 127]
    varia signatus acc ← 0
    itera ex edges sit x {
        varia signatus v ← x
        acc ← (acc * 31 + v) % 1000000007
    }
    redde acc
}

functio loop_acc_extra_assign() purus → signatus {
    sit lista<signatus> edges ← [-128, -1, 0, 1, 127]
    varia signatus acc ← 0
    acc ← 5
    itera ex edges sit x {
        sit modulus<i8> c ← x ↦ modulus<i8>
        sit signatus v ← (c ↦ i8) ↦ signatus
        acc ← (acc * 31 + v) % 1000000007
    }
    redde acc
}
"
}

#[test]
fn bounded_mul_add_mod_accumulator_specializes_only_when_proven() {
    let go = emit_go_source(bounded_acc_fixture_source());
    let orig = fn_body(&go, "loop_acc");
    assert!(
        orig.contains("var l_acc int64 = 0"),
        "signed literal local must keep int64 carrier:\n{orig}"
    );
    for specialized in [
        "loop_acc",
        "loop_acc_neg_inputs",
        "loop_acc_neg_mul",
        "loop_acc_neg_div",
        "loop_acc_sub_commuted",
        "loop_acc_boundary_mod_minus_one",
        "loop_acc_boundary_neg_init",
        "loop_acc_boundary_i64_fit",
        "loop_acc_i64_commuted",
    ] {
        let body = fn_body(&go, specialized);
        assert!(
            !body.contains("Inf"),
            "{specialized} must avoid Inf helpers:\n{body}"
        );
        assert!(
            !body.contains("ExactMul")
                && !body.contains("ExactAdd")
                && !body.contains("ExactMod")
                && !body.contains("ExactStore"),
            "{specialized} must avoid ExactX arithmetic/store helpers:\n{body}"
        );
        assert!(
            body.contains("if __r < 0 { __r +=") || body.contains("if __r > 0 { __r +="),
            "{specialized} must adjust for floor remainder:\n{body}"
        );
    }
    assert!(
        fn_body(&go, "loop_acc_neg_div").contains("if __r > 0 { __r += (-1000000007) }"),
        "negative divisor must adjust positive remainders downward:\n{}",
        fn_body(&go, "loop_acc_neg_div")
    );
    assert!(
        orig.contains(
            "__r := (__a*31 + __v) % 1000000007; if __r < 0 { __r += 1000000007 }; return __r"
        ),
        "unexpected emitted loop_acc body:\n{orig}"
    );
    assert!(
        fn_body(&go, "loop_acc_i64_commuted").contains(
            "__r := (__v + 31*__a) % 1000000007; if __r < 0 { __r += 1000000007 }; return __r"
        ),
        "unexpected emitted commuted body:\n{}",
        fn_body(&go, "loop_acc_i64_commuted")
    );
    for unproved in [
        "loop_acc_wide_init",
        "loop_acc_wide_max_init",
        "loop_acc_wide_mul",
        "loop_acc_wide_addend",
        "loop_acc_extra_assign",
    ] {
        let body = fn_body(&go, unproved);
        assert!(
            body.contains("rt.InfMul(")
                && body.contains("rt.InfAdd(")
                && body.contains("rt.InfMod("),
            "{unproved} must stay on exact Inf arithmetic:\n{body}"
        );
    }
}

#[test]
fn bounded_mul_add_mod_accumulator_matches_big_int_reference() {
    if std::process::Command::new("go")
        .arg("version")
        .output()
        .is_err()
    {
        return;
    }
    let emitted = emit_go_source(bounded_acc_fixture_source());
    let harness = format!(
        r#"package main

import (
    "fmt"
    "math/big"
    "strconv"
    rt "faber/rt"
)

var _ = rt.ExactI

{emitted}

func refLoop(edges []int64, init int64, mul int64, div int64, sub bool, wrap bool) int64 {{
    acc := big.NewInt(init)
    k := big.NewInt(mul)
    d := big.NewInt(div)
    for _, x := range edges {{
        var v int64
        if wrap {{
            v = int64(int8(x))
        }} else {{
            v = x
        }}
        prod := new(big.Int).Mul(acc, k)
        vb := big.NewInt(v)
        var sum *big.Int
        if sub {{
            sum = new(big.Int).Sub(prod, vb)
        }} else {{
            sum = new(big.Int).Add(prod, vb)
        }}
        rem := new(big.Int).Rem(sum, d)
        if rem.Sign() != 0 && (rem.Sign() < 0) != (d.Sign() < 0) {{
            rem.Add(rem, d)
        }}
        acc = rem
    }}
    return acc.Int64()
}}

func main() {{
    edgesOrig := []int64{{-300, -129, -128, -1, 0, 1, 127, 128}}
    edgesNeg := []int64{{-128, -127, -1}}
    edgesSmall := []int64{{-128, -1, 0, 1, 127}}
    cases := []struct {{
        name string
        got  int64
        want int64
    }}{{
        {{"loop_acc", loop_acc(), refLoop(edgesOrig, 0, 31, 1000000007, false, true)}},
        {{"loop_acc_neg_inputs", loop_acc_neg_inputs(), refLoop(edgesNeg, 0, 31, 1000000007, false, true)}},
        {{"loop_acc_neg_mul", loop_acc_neg_mul(), refLoop(edgesSmall, 0, -31, 1000000007, false, true)}},
        {{"loop_acc_neg_div", loop_acc_neg_div(), refLoop(edgesSmall, 0, 31, -1000000007, false, true)}},
        {{"loop_acc_sub_commuted", loop_acc_sub_commuted(), refLoop(edgesSmall, 0, 31, 1000000007, true, true)}},
        {{"loop_acc_boundary_mod_minus_one", loop_acc_boundary_mod_minus_one(), refLoop(edgesSmall, 1000000006, 31, 1000000007, false, true)}},
        {{"loop_acc_boundary_neg_init", loop_acc_boundary_neg_init(), refLoop(edgesSmall, -1, 31, 1000000007, false, true)}},
        {{"loop_acc_boundary_i64_fit", loop_acc_boundary_i64_fit(), refLoop(edgesSmall, 297528130221121796, 31, 1000000007, false, true)}},
        {{"loop_acc_i64_commuted", loop_acc_i64_commuted(), refLoop(edgesSmall, 0, 31, 1000000007, false, true)}},
        {{"loop_acc_wide_init", loop_acc_wide_init(), refLoop(edgesSmall, 297528130221121797, 31, 1000000007, false, true)}},
        {{"loop_acc_wide_max_init", loop_acc_wide_max_init(), refLoop(edgesSmall, 9223372036854775807, 31, 1000000007, false, true)}},
        {{"loop_acc_wide_mul", loop_acc_wide_mul(), refLoop(edgesSmall, 0, 10000000000, 1000000007, false, true)}},
        {{"loop_acc_wide_addend", loop_acc_wide_addend(), refLoop(edgesSmall, 0, 31, 1000000007, false, false)}},
        {{"loop_acc_extra_assign", loop_acc_extra_assign(), refLoop(edgesSmall, 5, 31, 1000000007, false, true)}},
    }}
    for _, tc := range cases {{
        if tc.got != tc.want {{
            panic(fmt.Sprintf("%s: got %d, want %d", tc.name, tc.got, tc.want))
        }}
    }}
    fmt.Printf("ok loop_acc=%d\n", loop_acc())
}}
"#
    );
    let dir = tempfile::tempdir().expect("tempdir");
    let runtime = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("runtime");
    std::fs::write(
        dir.path().join("go.mod"),
        format!(
            "module test\n\ngo 1.22\nrequire faber/rt v0.0.0\nreplace faber/rt => {}\n",
            runtime.display()
        ),
    )
    .expect("write go.mod");
    std::fs::write(dir.path().join("main.go"), harness).expect("write main.go");
    let run = std::process::Command::new("go")
        .args(["run", "."])
        .current_dir(dir.path())
        .output()
        .expect("go run");
    assert!(
        run.status.success(),
        "stderr:\n{}\nstdout:\n{}",
        String::from_utf8_lossy(&run.stderr),
        String::from_utf8_lossy(&run.stdout)
    );
    let out = String::from_utf8_lossy(&run.stdout);
    assert!(
        out.contains("ok loop_acc=492504238"),
        "unexpected output: {out}"
    );
}
