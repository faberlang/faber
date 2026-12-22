#!/usr/bin/env python3
"""Fail-closed eligibility test suite for immutable two-integer pairs (#244).

Compiles real Faber snippets via `faber emit --target hir`, feeds them to
`faber-emit-wasm analyze-pairs -`, and verifies:
  1. Positive cases (including #242 RECORD_LOOP_SOURCE and reversed initializer
     order) are admitted with exact canonical StructMeta slot mappings and
     source-order initializer expressions.
  2. Negative cases (mutability, alias, reassignment, field mutation, spread,
     capture, call arg, method receiver, external route, aggregate return,
     display/sink, match uncertainty, recovery uncertainty, non-int fields,
     wrong arity, generic struct, union variant, container/conditional escape,
     and unknown HIR nodes) are rejected and fall back to StructMeta.
  3. Zero `.wasm` output change on #242 `record_loop` (still emits `struct_*`
     and `field_i32_to_*` calls unchanged).
"""

import json
import os
import pathlib
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
WASM_DIR = HERE.parent
FABER = os.environ.get("FABER", "faber")
PLUGIN = os.environ.get(
    "FABER_EMIT_WASM_BIN",
    os.environ.get("WASM_PLUGIN", "faber-emit-wasm"),
)


def emit_hir(source: str) -> bytes:
    with tempfile.TemporaryDirectory() as tmp:
        fab_path = pathlib.Path(tmp) / "test.fab"
        fab_path.write_text(source, encoding="utf-8")
        r = subprocess.run([FABER, "emit", "--target", "hir", str(fab_path)], capture_output=True)
    if r.returncode != 0:
        raise RuntimeError(f"faber emit --target hir failed (rc={r.returncode}):\n{r.stderr.decode('utf-8', 'replace')}\nSOURCE:\n{source}")
    return r.stdout


def analyze_hir(hir_bytes: bytes) -> dict:
    r = subprocess.run([PLUGIN, "analyze-pairs", "-"], input=hir_bytes, capture_output=True)
    if r.returncode != 0:
        raise RuntimeError(f"faber-emit-wasm analyze-pairs failed (rc={r.returncode}):\n{r.stderr.decode('utf-8', 'replace')}")
    return json.loads(r.stdout.decode("utf-8"))


def analyze_source(source: str) -> dict:
    return analyze_hir(emit_hir(source))


def fn_entry(report: dict, name: str) -> dict:
    for f in report["functions"]:
        if f["name"] == name:
            return f
    raise AssertionError(f"function {name!r} not found in report: {[f['name'] for f in report['functions']]}")


def assert_admitted(report: dict, fn_name: str, binding_name: str) -> dict:
    fn = fn_entry(report, fn_name)
    for ep in fn["admitted"]:
        if ep["binding_name"] == binding_name:
            return ep
    raise AssertionError(
        f"expected {binding_name!r} admitted in {fn_name!r}, got admitted={fn['admitted']}, rejected={fn['rejected']}"
    )


def assert_rejected(report: dict, fn_name: str, binding_name: str, expected_reason: str | None = None) -> dict:
    fn = fn_entry(report, fn_name)
    for ep in fn["admitted"]:
        if ep["binding_name"] == binding_name:
            raise AssertionError(f"expected {binding_name!r} rejected in {fn_name!r}, but it was admitted: {ep}")
    matches = [r for r in fn["rejected"] if r["binding_name"] == binding_name]
    if not matches:
        raise AssertionError(
            f"expected {binding_name!r} in rejected list for {fn_name!r}, got rejected={fn['rejected']}"
        )
    if expected_reason is not None:
        reasons = [m["reason"] for m in matches]
        if expected_reason not in reasons:
            raise AssertionError(
                f"expected reason {expected_reason!r} for {binding_name!r} in {fn_name!r}, got {reasons}"
            )
    return matches[0]


def assert_not_admitted(report: dict, fn_name: str, binding_name: str) -> None:
    fn = fn_entry(report, fn_name)
    for ep in fn["admitted"]:
        if ep["binding_name"] == binding_name:
            raise AssertionError(f"expected {binding_name!r} NOT admitted in {fn_name!r}, got {ep}")


def wrap(body: str, extra_decls: str = "", toml_extra: str = "") -> str:
    return f"""+++ toml
locale = "en"
{toml_extra}
+++ faber
import from "norma:console"

class Pair {{
    let signed x
    let signed y
}}
{extra_decls}
{body}
"""


def test_record_loop_242():
    # Exact workload from #242 (host_counters_host.mjs RECORD_LOOP_SOURCE).
    src = wrap(
        """@ public
fn sum_pairs(signed n) → signed {
    mut signed acc ← 0
    for exclusive n let i {
        let Pair p ← Pair { x ← i, y ← i + 1 }
        acc ← acc + p.x + p.y
    }
    return acc
}

main {
    console.write_line(«sum=§»(sum_pairs(50)))
}"""
    )
    report = analyze_source(src)
    ep = assert_admitted(report, "sum_pairs", "p")
    assert ep["struct_name"] == "Pair", ep
    assert ep["struct_idx"] >= 0, ep
    assert ep["field_name_0"] == "x", ep
    assert ep["field_name_1"] == "y", ep
    assert ep["init_slot_0"] == 0, ep
    assert ep["init_slot_1"] == 1, ep
    assert ep["slot_for_0"] == 0, ep
    assert ep["slot_for_1"] == 1, ep
    assert ep["init_expr_0_desc"].startswith("path:"), ep
    assert ep["init_expr_1_desc"] == "conversion", ep
    assert ep["read_count"] == 2, ep
    print("[PASS] #242 RECORD_LOOP_SOURCE sum_pairs admitted (x->0, y->1, 2 direct reads)")


def test_positive_cases():
    # 1. Reversed source initializer order: Pair { y ← b, x ← a }
    src_rev = wrap(
        """fn rev(signed a, signed b) → signed {
    let Pair p ← Pair { y ← b, x ← a }
    return p.x + p.y
}

main {
    console.write_line(«§»(rev(3, 7)))
}"""
    )
    rep = analyze_source(src_rev)
    ep = assert_admitted(rep, "rev", "p")
    assert ep["field_name_0"] == "x" and ep["field_name_1"] == "y", ep
    assert ep["init_slot_0"] == 1, f"expected first source init (y) to map to slot 1: {ep}"
    assert ep["init_slot_1"] == 0, f"expected second source init (x) to map to slot 0: {ep}"
    assert ep["slot_for_0"] == 0 and ep["slot_for_1"] == 1, ep
    assert ep["init_expr_0_desc"].startswith("path:") and ep["init_expr_1_desc"].startswith("path:"), ep
    assert ep["init_expr_0_desc"] != ep["init_expr_1_desc"], ep
    assert ep["read_count"] == 2, ep
    print("[PASS] reversed source initializer order (init0=b->slot 1, init1=a->slot 0)")

    # 2. Reversed order with computed expressions & repeated read
    src_rev_expr = wrap(
        """fn rev_expr(signed a, signed b) → signed {
    let Pair p ← Pair { y ← b + 10, x ← a * 2 }
    return p.x + p.x + p.y
}

main {
    console.write_line(«§»(rev_expr(3, 7)))
}"""
    )
    ep = assert_admitted(analyze_source(src_rev_expr), "rev_expr", "p")
    assert ep["init_slot_0"] == 1 and ep["init_slot_1"] == 0, ep
    assert ep["read_count"] == 3, ep
    print("[PASS] reversed order with computed expressions & 3 direct reads")

    # 3. Multiple local pairs in one function / loop
    src_multi = wrap(
        """fn multi(signed n) → signed {
    mut signed acc ← 0
    for exclusive n let i {
        let Pair p1 ← Pair { x ← i, y ← i + 1 }
        let Pair p2 ← Pair { y ← i * 2, x ← i + 3 }
        acc ← acc + p1.x + p1.y + p2.x + p2.y
    }
    return acc
}

main {
    console.write_line(«§»(multi(5)))
}"""
    )
    rep = analyze_source(src_multi)
    ep1 = assert_admitted(rep, "multi", "p1")
    ep2 = assert_admitted(rep, "multi", "p2")
    assert ep1["init_slot_0"] == 0 and ep1["init_slot_1"] == 1, ep1
    assert ep2["init_slot_0"] == 1 and ep2["init_slot_1"] == 0, ep2
    assert ep1["read_count"] == 2 and ep2["read_count"] == 2, (ep1, ep2)
    print("[PASS] multiple local pairs in one loop (mixed init orders)")

    # 4. Direct field read passed to format/display (int, NOT the pair object!)
    src_disp_field = wrap(
        """fn show_field(signed a, signed b) → string {
    let Pair p ← Pair { x ← a, y ← b }
    return «x=§»(p.x)
}

main {
    console.write_line(show_field(1, 2))
}"""
    )
    ep = assert_admitted(analyze_source(src_disp_field), "show_field", "p")
    assert ep["read_count"] == 1, ep
    print("[PASS] display of direct int field p.x admitted")

    # 5. Local pair inside `main` entry block (plus reversed init order in helper)
    src_main = wrap(
        """fn rev_helper(signed a, signed b) → signed {
    let Pair p ← Pair { y ← b, x ← a }
    return p.x + p.y
}

main {
    let Pair mp ← Pair { x ← 4, y ← 9 }
    console.write_line(«§»(rev_helper(1, 2) + mp.x + mp.y))
}"""
    )
    rep = analyze_source(src_main)
    ep_fn = assert_admitted(rep, "rev_helper", "p")
    ep_main = assert_admitted(rep, "main", "mp")
    assert ep_fn["init_slot_0"] == 1 and ep_fn["init_slot_1"] == 0, ep_fn
    assert ep_main["init_slot_0"] == 0 and ep_main["init_slot_1"] == 1, ep_main
    print("[PASS] main-block local pair & helper pair admitted")


def test_negative_cases():
    # 1. Mutable binding + reassignment
    src_mut_bind = wrap(
        """fn mut_bind(signed a, signed b) → signed {
    mut Pair p ← Pair { x ← a, y ← b }
    p ← Pair { x ← b, y ← a }
    return p.x
}

main {
    console.write_line(«§»(mut_bind(1, 2)))
}"""
    )
    assert_rejected(analyze_source(src_mut_bind), "mut_bind", "p", "mutable_binding")

    # 2. Mutable field class + field mutation / inc-dec
    src_mut_field = wrap(
        """fn mut_field(signed a, signed b) → signed {
    let MutPair mp ← MutPair { x ← a, y ← b }
    return mp.x
}

fn mut_field_write(signed a, signed b) → signed {
    mut MutPair mp ← MutPair { x ← a, y ← b }
    mp.x ← 5
    mp.x ↑
    return mp.x
}

main {
    console.write_line(«§»(mut_field(1, 2) + mut_field_write(1, 2)))
}""",
        extra_decls="""class MutPair {
    mut signed x
    let signed y
}
""",
    )
    rep = analyze_source(src_mut_field)
    assert_rejected(rep, "mut_field", "mp", "mutable_field")
    assert_rejected(rep, "mut_field_write", "mp", "mutable_binding")

    # 3. Aliases (let, mut, assignment)
    src_aliases = wrap(
        """fn alias_let(signed a, signed b) → signed {
    let Pair p ← Pair { x ← a, y ← b }
    let Pair q ← p
    return q.x
}

fn alias_mut(signed a, signed b) → signed {
    let Pair p ← Pair { x ← a, y ← b }
    mut Pair q ← copy p
    q ← Pair { x ← b, y ← a }
    return q.x
}

fn alias_assign(signed a, signed b) → signed {
    let Pair p ← Pair { x ← a, y ← b }
    mut Pair q ← Pair { x ← 0, y ← 0 }
    q ← copy p
    return q.x
}

main {
    console.write_line(«§»(alias_let(1, 2) + alias_mut(1, 2) + alias_assign(1, 2)))
}"""
    )
    rep = analyze_source(src_aliases)
    assert_rejected(rep, "alias_let", "p", "alias")
    assert_rejected(rep, "alias_let", "q", "non_ctor_init")
    assert_rejected(rep, "alias_mut", "p", "alias")
    assert_rejected(rep, "alias_mut", "q", "non_plain_struct_binding")
    assert_rejected(rep, "alias_assign", "p", "alias")
    assert_rejected(rep, "alias_assign", "q", "mutable_binding")

    # 4. Record update / spread (`from p`)
    src_spread = wrap(
        """fn spread_use(signed a, signed b) → signed {
    let Pair p ← Pair { x ← a, y ← b }
    let Pair upd ← Pair { x ← a } from p
    return upd.x
}

main {
    console.write_line(«§»(spread_use(1, 2)))
}"""
    )
    rep = analyze_source(src_spread)
    assert_rejected(rep, "spread_use", "p", "container")
    assert_rejected(rep, "spread_use", "upd", "spread_or_non_ident_field")

    # 5. Capture by closure
    src_capture = wrap(
        """fn cap(signed a, signed b) → signed {
    let Pair p ← Pair { x ← a, y ← b }
    let list<signed> xs ← [1, 2]
    return xs.map(fn (signed z) capture → signed ∴ z + p.x).length()
}

main {
    console.write_line(«§»(cap(1, 2)))
}"""
    )
    assert_rejected(analyze_source(src_capture), "cap", "p", "capture")

    # 6. Call passing object & method call on object
    src_calls = wrap(
        """fn take_pair(Pair p) → signed {
    return p.x
}

fn call_arg(signed a, signed b) → signed {
    let Pair p ← Pair { x ← a, y ← b }
    return take_pair(p)
}

fn method_recv(signed a, signed b) → signed {
    let MethodPair p ← MethodPair { x ← a, y ← b }
    return p.sum()
}

main {
    console.write_line(«§»(call_arg(1, 2) + method_recv(1, 2)))
}""",
        extra_decls="""class MethodPair {
    let signed x
    let signed y
    fn sum() → signed {
        return self.x + self.y
    }
}
""",
    )
    rep = analyze_source(src_calls)
    assert_rejected(rep, "call_arg", "p", "call_arg")
    assert_rejected(rep, "method_recv", "p", "method_receiver")

    # 7. External route passing [p]
    src_route = wrap(
        """fn ext_route(signed a, signed b) → void {
    let Pair p ← Pair { x ← a, y ← b }
    call 'rt:sink' ([p]) ↦ void
}

main {
    ext_route(1, 2)
}""",
        toml_extra="""[routes]
rt = "@demo/rt"
""",
    )
    assert_rejected(analyze_source(src_route), "ext_route", "p", "container")

    # 8. Aggregate return
    src_ret = wrap(
        """fn ret_pair(signed a, signed b) → Pair {
    let Pair p ← Pair { x ← a, y ← b }
    return p
}

main {
    let Pair r ← ret_pair(1, 2)
    console.write_line(«§»(r.x))
}"""
    )
    rep = analyze_source(src_ret)
    assert_rejected(rep, "ret_pair", "p", "return")
    assert_rejected(rep, "main", "r", "non_ctor_init")

    # 9. Display / format / sink-into
    src_disp = wrap(
        """fn disp_fmt(signed a, signed b) → string {
    let Pair p ← Pair { x ← a, y ← b }
    return «§»(p)
}

main {
    let Pair sp ← Pair { x ← 1, y ← 2 }
    console.out ⇇ "§\\n"(sp)
    console.write_line(disp_fmt(1, 2))
}"""
    )
    rep = analyze_source(src_disp)
    assert_rejected(rep, "disp_fmt", "p", "display")
    assert_rejected(rep, "main", "sp", "display")

    # 10. Match uncertainty (declared inside match & read inside match)
    src_match = wrap(
        """fn match_unc(Color c, signed a, signed b) → signed {
    let Pair outer ← Pair { x ← a, y ← b }
    mut signed acc ← 0
    match c {
        case Color.Red {
            let Pair inner ← Pair { x ← a, y ← b }
            acc ← outer.x + inner.y
        }
        case Color.Blue {
            acc ← b
        }
    }
    return acc
}

main {
    console.write_line(«§»(match_unc(Color.Red, 1, 2)))
}""",
        extra_decls="""enum Color {
    Red,
    Blue
}
""",
    )
    rep = analyze_source(src_match)
    assert_rejected(rep, "match_unc", "outer", "match_uncertainty")
    assert_rejected(rep, "match_unc", "inner", "match_uncertainty")

    # 11. Recovery uncertainty (do/catch before, inside, after, and ⊥ fallback)
    src_rec = wrap(
        """fn fail_add(signed x) → signed ⇥ string {
    if x ≺ 0 {
        throw "neg"
    }
    return x + 1
}

fn rec_decl_in(signed a, signed b) → signed {
    mut signed out ← 0
    do {
        let Pair p ← Pair { x ← a, y ← b }
        out ← fail_add(p.x)
    } catch err {
        let _ ? ← err
        out ← -1
    }
    return out
}

fn rec_read_in(signed a, signed b) → signed {
    let Pair p ← Pair { x ← a, y ← b }
    mut signed out ← 0
    do {
        out ← fail_add(p.x)
    } catch err {
        let _ ? ← err
        out ← -1
    }
    return out
}

fn rec_crosses(signed a, signed b) → signed {
    let Pair p ← Pair { x ← a, y ← b }
    mut signed out ← 0
    do {
        out ← fail_add(a)
    } catch err {
        let _ ? ← err
        out ← -1
    }
    return out + p.y
}

fn rec_fallback(signed a, signed b) → signed {
    let Pair p ← Pair { x ← a, y ← b }
    return fail_add(p.x) ⊥ 0
}

main {
    console.write_line(«§»(rec_decl_in(1, 2) + rec_read_in(1, 2) + rec_crosses(1, 2) + rec_fallback(1, 2)))
}"""
    )
    rep = analyze_source(src_rec)
    assert_rejected(rep, "rec_decl_in", "p", "recovery_uncertainty")
    assert_rejected(rep, "rec_read_in", "p", "recovery_uncertainty")
    assert_rejected(rep, "rec_crosses", "p", "recovery_uncertainty")
    assert_rejected(rep, "rec_fallback", "p", "recovery_uncertainty")

    # 12. Container & conditional escapes
    src_escape = wrap(
        """fn cont_escape(signed a, signed b) → signed {
    let Pair p ← Pair { x ← a, y ← b }
    let list<Pair> ps ← [p]
    return ps.length()
}

fn cond_escape(signed a, signed b) → signed {
    let Pair p ← Pair { x ← a, y ← b }
    let Pair q ← Pair { x ← b, y ← a }
    let Pair r ← when a ≻ 0 then p else q
    return r.x
}

main {
    console.write_line(«§»(cont_escape(1, 2) + cond_escape(1, 2)))
}"""
    )
    rep = analyze_source(src_escape)
    assert_rejected(rep, "cont_escape", "p", "container")
    assert_rejected(rep, "cond_escape", "p", "conditional_escape")
    assert_rejected(rep, "cond_escape", "q", "conditional_escape")
    assert_rejected(rep, "cond_escape", "r", "non_ctor_init")

    # 13. Non-integer fields, wrong arity, const field, generic struct, union variant
    src_types = wrap(
        """fn bad_types() → signed {
    let StrPair sp ← StrPair { x ← "a", y ← 1 }
    let FloatPair fp ← FloatPair { x ← 1.0, y ← 1 }
    let BoolPair bp ← BoolPair { x ← true, y ← 1 }
    let I32Pair ip ← I32Pair { x ← 1, y ← 1 }
    let U8Pair up ← U8Pair { x ← 1, y ← 1 }
    let B8Pair b8p ← B8Pair { x ← 1, y ← 1 }
    let I64Pair i64p ← I64Pair { x ← 1, y ← 1 }
    let WidePair wp ← WidePair { x ← 1, y ← 1 }
    let OptPair op ← OptPair { x ← 1, y ← 1 }
    let OneField one ← OneField { x ← 1 }
    let ThreeField three ← ThreeField { x ← 1, y ← 2, z ← 3 }
    let ConstPair cp ← ConstPair { x ← 1, y ← 2 }
    let Shape sh ← variant Two { a ← 1, b ← 2 }
    let _ ? ← sp
    let _ ? ← fp
    let _ ? ← bp
    let _ ? ← ip
    let _ ? ← up
    let _ ? ← b8p
    let _ ? ← i64p
    let _ ? ← wp
    let _ ? ← op
    let _ ? ← one
    let _ ? ← three
    let _ ? ← cp
    let _ ? ← sh
    return 0
}

main {
    console.write_line(«§»(bad_types()))
}""",
        extra_decls="""class StrPair {
    let string x
    let signed y
}
class FloatPair {
    let f64 x
    let signed y
}
class BoolPair {
    let bool x
    let signed y
}
class I32Pair {
    let i32 x
    let signed y
}
class U8Pair {
    let u8 x
    let signed y
}
class B8Pair {
    let b8 x
    let signed y
}
class I64Pair {
    let i64 x
    let signed y
}
class WidePair {
    let i128 x
    let signed y
}
class OptPair {
    let signed ∪ none x
    let signed y
}
class OneField {
    let signed x
}
class ThreeField {
    let signed x
    let signed y
    let signed z
}
class ConstPair {
    let signed x
    let signed y
    const signed Z = 1
}
union Shape {
    Two { signed a signed b }
}
""",
    )
    rep = analyze_source(src_types)
    assert_rejected(rep, "bad_types", "sp", "non_int_field")
    assert_rejected(rep, "bad_types", "fp", "non_int_field")
    assert_rejected(rep, "bad_types", "bp", "non_int_field")
    assert_rejected(rep, "bad_types", "ip", "non_int_field")
    assert_rejected(rep, "bad_types", "up", "non_int_field")
    assert_rejected(rep, "bad_types", "b8p", "non_int_field")
    assert_rejected(rep, "bad_types", "i64p", "non_int_field")
    assert_rejected(rep, "bad_types", "wp", "non_int_field")
    assert_rejected(rep, "bad_types", "op", "non_int_field")
    assert_rejected(rep, "bad_types", "one", "not_two_fields")
    assert_rejected(rep, "bad_types", "three", "not_two_fields")
    assert_rejected(rep, "bad_types", "cp", "not_two_fields")
    assert_not_admitted(rep, "bad_types", "sh")
    # For-loop filter expressions (ks[10]) must be scanned for escaping calls, captures, and reads (#576)
    src_for_filter = wrap(
        """fn use_pair(Pair p) → signed {
    return p.x + p.y
}

fn filter_call_escape() → signed {
    let Pair p ← Pair { x ← 1, y ← 2 }
    mut signed acc ← 0
    for range 0 ‥ 3 let i if use_pair(p) ≻ 0 {
        acc ← acc + i
    }
    return acc
}

fn filter_capture_escape() → signed {
    let Pair p ← Pair { x ← 1, y ← 2 }
    mut signed acc ← 0
    for range 0 ‥ 3 let i if (fn (signed n) capture → bool ∴ p.x + n ≻ 0)(i) {
        acc ← acc + i
    }
    return acc
}

fn filter_field_read() → signed {
    let Pair p ← Pair { x ← 1, y ← 2 }
    mut signed acc ← 0
    for range 0 ‥ 3 let i if p.x ≺ p.y {
        acc ← acc + i
    }
    return acc
}

main {
    console.write_line(«§,§,§»(filter_call_escape(), filter_capture_escape(), filter_field_read()))
}"""
    )
    ff_rep = analyze_source(src_for_filter)
    assert_rejected(ff_rep, "filter_call_escape", "p", "call_arg")
    assert_rejected(ff_rep, "filter_capture_escape", "p", "capture")
    ff_ep = assert_admitted(ff_rep, "filter_field_read", "p")
    assert ff_ep["read_count"] == 2, f"expected read_count=2 for p.x < p.y in for-filter, got {ff_ep}"
    # Generic struct: rejected cleanly at emit collection time (never admitted)
    src_gen = wrap(
        """fn gen_pair() → signed {
    let GenPair<signed> gp ← GenPair<signed> { x ← 1, y ← 2 }
    return gp.x
}

main {
    console.write_line(«§»(gen_pair()))
}""",
        extra_decls="""class GenPair<T> {
    let T x
    let T y
}
""",
    )
    gen_r = subprocess.run([PLUGIN, "analyze-pairs", "-"], input=emit_hir(src_gen), capture_output=True)
    assert gen_r.returncode == 2, f"expected generic struct refused, got rc={gen_r.returncode}"
    print("[PASS] all negative Faber cases rejected fail-closed (mut, alias, spread, capture, call, method, route, return, display/sink, match, recovery, container, conditional, non-int, arity, const, generic, union variant)")


def _inject_before_return(hir_text: str, stmt_payload: str) -> str:
    import re

    m = re.search(r"\(\s+return\b", hir_text)
    assert m is not None, "could not find (return ...) statement in HIR"
    return (
        hir_text[: m.start()]
        + f"{stmt_payload}\n              )\n              (\n                statement\n                9999\n                (span 0 0)\n                "
        + hir_text[m.start() :]
    )


def test_synthetic_hir_fail_closed():
    base_src = wrap(
        """fn f(signed a, signed b) → signed {
    let Pair p ← Pair { x ← a, y ← b }
    return p.x + p.y
}

main {
    console.write_line(«§»(f(1, 2)))
}"""
    )
    base_hir = emit_hir(base_src).decode("utf-8")
    base_rep = analyze_hir(base_hir.encode("utf-8"))
    ep = assert_admitted(base_rep, "f", "p")
    p_def = ep["binding_def_id"]
    p_def_sexp = f"(def hir-synthetic {p_def - 1000000})"

    # 1. Unknown statement node tag inside the function body -> fail closed
    mut_unknown = _inject_before_return(base_hir, "(unknown-future-stmt 1)")
    assert_rejected(analyze_hir(mut_unknown.encode("utf-8")), "f", "p", "unknown_hir_node:unknown-future-stmt")

    # 2. Direct route opener referencing p: (route "@demo/rt:x" (expression 999 (span 0 0) 31 (path p)))
    mut_route = _inject_before_return(
        base_hir,
        f'(expr (expression 9991 (span 0 0) 5 (route "@demo/rt:x" (expression 9992 (span 0 0) 31 (path {p_def_sexp})))))',
    )
    assert_rejected(analyze_hir(mut_route.encode("utf-8")), "f", "p", "route_arg")

    # 3. Direct field mutation on immutable local: (assign (field (path p) "x") (literal (int 9)))
    mut_field_assign = _inject_before_return(
        base_hir,
        f'(expr (expression 9991 (span 0 0) 1 (assign (expression 9992 (span 0 0) 1 (field (expression 9993 (span 0 0) 31 (path {p_def_sexp})) "x")) (expression 9994 (span 0 0) 1 (literal (int 9))))))',
    )
    assert_rejected(analyze_hir(mut_field_assign.encode("utf-8")), "f", "p", "field_mutation")

    # 4. Direct reassignment on immutable local: (assign (path p) (literal (int 0)))
    mut_reassign = _inject_before_return(
        base_hir,
        f"(expr (expression 9991 (span 0 0) 31 (assign (expression 9992 (span 0 0) 31 (path {p_def_sexp})) (expression 9993 (span 0 0) 1 (literal (int 0))))))",
    )
    assert_rejected(analyze_hir(mut_reassign.encode("utf-8")), "f", "p", "reassign")

    # 5. Direct match scrutinee referencing p
    mut_match_subj = _inject_before_return(
        base_hir,
        f"(expr (expression 9991 (span 0 0) 5 (match (subjects (expression 9992 (span 0 0) 31 (path {p_def_sexp}))) (arms) #false)))",
    )
    assert_rejected(analyze_hir(mut_match_subj.encode("utf-8")), "f", "p", "match_subject")

    # 6. Optional chain referencing p
    mut_opt_chain = _inject_before_return(
        base_hir,
        f'(expr (expression 9991 (span 0 0) 1 (optional-chain (expression 9992 (span 0 0) 31 (path {p_def_sexp})) (member "x"))))',
    )
    assert_rejected(analyze_hir(mut_opt_chain.encode("utf-8")), "f", "p", "optional_chain")

    # 7. Duplicate DefId (local declared again with same def_id)
    mut_dup = _inject_before_return(
        base_hir,
        f'(local-statement (local {p_def_sexp} "dup" 1 (expression 9991 (span 0 0) 1 (literal (int 0))) #false #false #false #nil none))',
    )
    assert_rejected(analyze_hir(mut_dup.encode("utf-8")), "f", "p", "duplicate_def_id")

    print("[PASS] synthetic HIR fail-closed cases (unknown tag, route arg, field mutation, reassign, match subject, optional-chain, duplicate DefId)")


def main():
    test_record_loop_242()
    test_positive_cases()
    test_negative_cases()
    test_synthetic_hir_fail_closed()
    print("[PASS] pair elision eligibility suite (#244): all positive, negative, and synthetic fail-closed checks passed")


if __name__ == "__main__":
    main()
