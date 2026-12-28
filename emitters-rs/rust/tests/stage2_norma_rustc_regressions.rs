//! Regression tests covering every Stage-2 `faber-gen-norma` rustc error
//! class resolved for #2779 and #2064.

use faber_emit_rust::emit_rust_document;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Mutex, OnceLock};

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .to_path_buf()
}

fn shared_runner_target_dir() -> PathBuf {
    std::env::temp_dir().join("faber-emit-rust-stage2-norma-target")
}

fn faber_bin() -> Option<PathBuf> {
    std::env::var_os("FABER")
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var_os("HOME").map(|home| PathBuf::from(home).join(".faber/bin/faber"))
        })
        .filter(|path| path.is_file())
}

fn emit_hir(source: &str) -> Option<String> {
    let faber = faber_bin()?;
    let dir = tempfile::tempdir().expect("tempdir");
    let input = dir.path().join("case.fab");
    std::fs::write(&input, source).expect("write source");
    let output = Command::new(faber)
        .args(["emit", "--target", "hir"])
        .arg(&input)
        .output()
        .expect("run faber emit");
    assert!(
        output.status.success(),
        "faber emit failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    Some(String::from_utf8(output.stdout).expect("utf8 hir"))
}

fn compile_and_run(source: &str) {
    let Some(hir) = emit_hir(source) else {
        return;
    };
    let code = emit_rust_document(&hir).expect("emit rust").code;
    static RUNNER_LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    let _guard = RUNNER_LOCK
        .get_or_init(|| Mutex::new(()))
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let dir = tempfile::tempdir().expect("tempdir");
    let src_dir = dir.path().join("src");
    std::fs::create_dir_all(&src_dir).expect("create src");
    std::fs::write(src_dir.join("main.rs"), &code).expect("write main.rs");
    let runtime_path = repo_root().join("emitters-rs/rust/runtime/rust");
    let manifest = format!(
        "[package]\nname = \"stage2_case\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\n[dependencies]\nfaber = {{ package = \"faber-rt-rust\", path = {:?}, default-features = false, features = [\"leaf\", \"regex\"] }}\n",
        runtime_path
    );
    std::fs::write(dir.path().join("Cargo.toml"), manifest).expect("write Cargo.toml");
    let lock_src = repo_root().join("Cargo.lock");
    if lock_src.is_file() {
        let _ = std::fs::copy(&lock_src, dir.path().join("Cargo.lock"));
    }
    let output = Command::new("cargo")
        .args(["run", "--offline", "--quiet", "--manifest-path"])
        .arg(dir.path().join("Cargo.toml"))
        .arg("--target-dir")
        .arg(shared_runner_target_dir())
        .env_remove("CARGO_TARGET_DIR")
        .env_remove("RUSTFLAGS")
        .env_remove("CARGO_ENCODED_RUSTFLAGS")
        .output()
        .expect("run cargo on generated Rust");
    assert!(
        output.status.success(),
        "cargo run failed:\nstderr: {}\nstdout: {}\n--- code ---\n{code}",
        String::from_utf8_lossy(&output.stderr),
        String::from_utf8_lossy(&output.stdout),
    );
}

#[test]
fn string_membership_and_mixed_literal_lists_compile_and_run() {
    compile_and_run(
        r#"+++ toml
locale = "en"
+++ faber
const list<string> MODES = ["hir", "air", "mir"]

fn check_membership(string tier, string flag) → bool {
    let list<string> inline ← ["alpha", "beta"]
    mut set<string> seen ← empty
    seen.add("alpha")
    seen.add("gamma")
    return MODES.contains(tier) and inline.contains(tier) or ["", "-"].contains(flag) or seen.has(flag)
}

main {
    assert check_membership("alpha", "-")
    assert ¬ check_membership("hir", "x")
    assert ["", "-"].contains("")
    assert ["hir", "air", "mir"].contains("air")
}
"#,
    );
}

#[test]
fn mut_optional_param_assignment_and_failable_try_compile_and_run() {
    compile_and_run(
        r#"+++ toml
locale = "en"
+++ faber
class BoxVal {
    let string label
}

fn parse_label(string s) → string ⇥ string {
    if s ≡ "bad" { throw "bad" }
    return s
}

fn fill_opt(mut string ∪ none name, mut BoxVal ∪ none box_val, string raw) → void ⇥ string {
    if name ≢ null { throw "dup" }
    name ← parse_label(raw)
    box_val ← BoxVal { label ← raw }
}

main {
    mut string ∪ none name ← null
    mut BoxVal ∪ none bv ← null
    do {
        fill_opt(mut name, mut bv, "ok")
    } catch e {
        assert false
    }
    let string ∪ none expected ← "ok"
    assert name ≡ expected
    assert bv ≢ null
}
"#,
    );
}

#[test]
fn flow_narrowed_option_projections_ranges_maps_copies_and_arrays() {
    compile_and_run(
        r#"+++ toml
locale = "en"
+++ faber
class Reg {
    let signed id
}

class Active {
    let Reg reg
}

class Constraint {
    let Reg reg
    let Reg ∪ none pair_hi
}

class MemErr {
    let signed kind
    let string msg
}

fn same_reg(Reg a, Reg b) → bool {
    return a.id ≡ b.id
}

fn ref_alias_and_inherited(Active ∪ none best, MemErr ∪ none nerr) → MemErr {
    if best ≢ null and nerr ≢ null {
        let Reg taken ← best.reg
        assert taken.id ≡ 3
        return MemErr { kind ← taken.id } from nerr
    }
    return MemErr { kind ← 0, msg ← "none" }
}

fn narrowed_field_arg_and_array(Reg cand, Constraint ∪ none fc, signed ∪ none hi, map<signed, signed> m, signed ∪ none sid, list<signed> ∪ none prev) → list<signed> {
    if fc ≢ null and fc.pair_hi ≢ null and same_reg(cand, fc.pair_hi) {
        let Reg ∪ none fhi ← fc.pair_hi
        if hi ≢ null and sid ≢ null and fhi ≢ null {
            if hi ∉ 0 … 10 { return [] }
            let signed v ← m[sid]
            let list<Reg> regs ← [cand, fhi]
            assert regs.length() ≡ 2
            mut list<signed> out ← []
            if prev ≢ null {
                out ← copy prev
            }
            out.append(v + hi)
            return out
        }
    }
    return []
}

main {
    let Reg r3 ← Reg { id ← 3 }
    let Active a ← Active { reg ← r3 }
    let MemErr me ← MemErr { kind ← 9, msg ← "err" }
    let MemErr out_me ← ref_alias_and_inherited(a, me)
    assert out_me.kind ≡ 3
    assert out_me.msg ≡ "err"

    let Constraint c ← Constraint { reg ← Reg { id ← 1 }, pair_hi ← r3 }
    mut map<signed, signed> m ← empty
    m[7] ← 40
    let list<signed> res ← narrowed_field_arg_and_array(r3, c, 2, m, 7, [10])
    assert res.length() ≡ 2
    assert res[0] ≡ 10
    assert res[1] ≡ 42
}
"#,
    );
}

#[test]
fn conversions_closures_match_parens_sort_and_slice_compile_and_run() {
    compile_and_run(
        r#"+++ toml
locale = "en"
+++ faber
class Span {
    let signed offset_bytes
    let signed id
}

class Other {
    let signed ∪ none offset_bytes
}

class Info {
    let signed ty
    let signed val
}

class Item {
    let signed k
}

fn other_user(Other s) → signed {
    if s.offset_bytes ≢ null { return s.offset_bytes }
    return 0
}

fn sort_spans(list<Span> spans) → list<Span> {
    return sort via asc from spans let s {
        return [s.offset_bytes, s.id]
    }
}

fn check_closure_return(list<Item> items) → string ∪ none {
    if items.any(fn (Item it) → bool {
        switch it.k {
            case 1 { return true }
            default { return false }
        }
    }) {
        return "hit"
    }
    return null
}

fn check_narrowed_and_paren(map<signed, Info> consts, signed opnd, signed common_ty) → bool {
    let Info ∪ none ci ← consts.get(opnd)
    return ci ⊭ none and ci.ty ≡ common_ty and ci.val ≻ 0
}

fn check_code_and_hex(signed byte_val, string[1] hex_txt) → string {
    do {
        let string[1] ch ↤ byte_val via code
        let signed n ↤ hex_txt via hex
        let u32 back ← ch ↦ u32 via code ⊥ 0
        assert back ≅ byte_val
        assert n ≡ 10
        return ch ↦ string
    } catch err {
        return ""
    }
}

fn check_for_and_slice(string doc) → bool {
    mut list<string> collected ← []
    for from ["a", "b", "c"] let name {
        collected.append(name)
    }
    assert collected.length() ≡ 3
    return (doc.slice(1, 2) ⊥ "") ≡ "\n"
}

main {
    let list<Span> sorted ← sort_spans([Span { offset_bytes ← 20, id ← 1 }, Span { offset_bytes ← 10, id ← 2 }])
    assert sorted[0].offset_bytes ≡ 10
    assert other_user(Other { offset_bytes ← 5 }) ≡ 5
    let string ∪ none expected_hit ← "hit"
    assert check_closure_return([Item { k ← 0 }, Item { k ← 1 }]) ≡ expected_hit
    mut map<signed, Info> cm ← empty
    cm[1] ← Info { ty ← 2, val ← 5 }
    assert check_narrowed_and_paren(cm, 1, 2)
    assert ¬ check_narrowed_and_paren(cm, 9, 2)
    assert check_code_and_hex(65, "a") ≡ "A"
    assert check_for_and_slice("x\ny")
}
"#,
    );
}

#[test]
fn borrow_and_move_patterns_compile_and_run() {
    compile_and_run(
        r#"+++ toml
locale = "en"
+++ faber
union Op {
    Int { signed code },
    Other {}
}

class Inst {
    let signed id
}

class Entry {
    let string name
}

class Phys {
    let string label
}

fn op_label(Op w) → string {
    match w {
        case Op.Int let code {
            if code ≻ 0 { return "pos" }
        }
        case _ {}
    }
    match w {
        case Op.Int let ? { return "int" }
        case Op.Other { return "other" }
    }
}

fn read_and_update(map<signed, signed> snap, mut map<signed, signed> target) → signed {
    target[2] ← (snap.get(1) ⁇ 0) + 1
    return target[2]
}

fn move_inst_loop(list<Inst> xs, signed from_idx, signed target_idx) → list<Inst> {
    let Inst moved ← copy xs[from_idx]
    mut list<Inst> out ← []
    for from xs at [k] let inst {
        if k ≡ from_idx then continue
        if k ≡ target_idx {
            out.append(moved)
        }
        out.append(inst)
    }
    if target_idx ≡ xs.length() {
        out.append(moved)
    }
    return out
}

fn opt_branch_non_copy(Phys reg, bool flag) → bool {
    let Phys ∪ none hi_check ← when flag then reg else null
    return hi_check ≢ null and reg.label ≡ "r0"
}

fn set_insert_field(list<Entry> entries) → signed {
    mut set<string> seen ← empty
    mut signed dups ← 0
    for from entries let ep {
        if seen.has(ep.name) {
            dups ← dups + 1
        } else {
            seen.add(ep.name)
        }
        if ep.name ≡ "dup" {
            dups ← dups + 10
        }
    }
    return dups
}

fn magnus_range_reuse(inf subgroup, inf workgroup) → bool {
    if subgroup ∉ 1 … workgroup { return false }
    return workgroup ≻ 0
}

main {
    assert op_label(variant Op.Int { code ← 0 }) ≡ "int"
    mut map<signed, signed> m ← empty
    m[1] ← 41
    assert read_and_update(m, mut m) ≡ 42

    let list<Inst> moved ← move_inst_loop([Inst { id ← 1 }, Inst { id ← 2 }], 0, 2)
    assert moved[0].id ≡ 2
    assert moved[1].id ≡ 1

    assert opt_branch_non_copy(Phys { label ← "r0" }, true)
    assert set_insert_field([Entry { name ← "a" }, Entry { name ← "dup" }, Entry { name ← "dup" }]) ≡ 21
    assert magnus_range_reuse(1, 64)
}
"#,
    );
}

#[test]
fn string_between_membership_and_iter_char_code_compile_and_run() {
    compile_and_run(
        r##"+++ toml
locale = "en"
+++ faber
const list<string> MODES = ["hir", "air", "mir"]

class Tag {
    let string name
}

class Counter {
    mut signed calls
}

fn next_tag(mut Counter c) → string {
    c.calls ← c.calls + 1
    return "beta"
}

fn check_ref_membership(ref string detail) → bool {
    if detail ∉ ["from", "ref", "range"] { return false }
    return detail ∈ ["ref", "range"]
}

fn check_between_shapes(string text, string ∪ none maybe, Tag tag) → bool {
    let list<string> inline ← ["alpha", "beta"]
    let list<string> none_list ← []
    if text ∈ ["#true", "#t"] { return true }
    if text ∈ MODES { return true }
    if text ∈ inline { return true }
    if text ∈ none_list { return false }
    if tag.name ∈ ["dup", "ok"] and maybe ≢ null and maybe ∈ ["yes", "ok"] {
        return true
    }
    return false
}

fn sum_scalar_codes(string wire) → signed ⇥ string {
    mut signed total ← 0
    for from wire let scalar {
        let u32 cp ↤ scalar ↦ u32 via code
        let signed code ↤ scalar ↦ u32 via code
        assert cp ≅ code
        total ← total + code
    }
    return total
}

fn sum_digits(string digits) → signed {
    mut signed total ← 0
    for from digits let ch {
        let signed d ← ch ↦ signed ⊥ -1
        total ← total + d
    }
    return total
}

main {
    assert check_ref_membership(ref "ref")
    assert ¬ check_ref_membership(ref "from")
    assert ¬ check_ref_membership(ref "other")

    let Tag ok_tag ← Tag { name ← "ok" }
    let Tag bad_tag ← Tag { name ← "no" }
    assert check_between_shapes("#t", null, bad_tag)
    assert check_between_shapes("mir", null, bad_tag)
    assert check_between_shapes("beta", null, bad_tag)
    assert check_between_shapes("miss", "yes", ok_tag)
    assert ¬ check_between_shapes("miss", "no", ok_tag)
    assert ¬ check_between_shapes("miss", null, ok_tag)

    mut Counter ctr ← Counter { calls ← 0 }
    assert next_tag(mut ctr) ∈ ["alpha", "beta", "gamma"]
    assert ctr.calls ≡ 1
    assert next_tag(mut ctr) ∉ ["xx", "yy", "zz"]
    assert ctr.calls ≡ 2

    do {
        assert sum_scalar_codes("AΩ") ≡ 65 + 937
    } catch err {
        assert false
    }
    assert sum_digits("123") ≡ 6
}
"##,
    );
}

#[test]
fn text_loop_scalar_passed_to_bounded_parameter() {
    compile_and_run(
        r#"+++ toml
locale = "en"
+++ faber
fn append_char(mut string result, string[1] ch) → void {
    let string wide ← ch
    result ← result + wide
}

main {
    let string data ← "aé🔥"
    mut string result ← ""
    for from data let ch {
        append_char(mut result, ch)
    }
    assert result ≡ data
}
"#,
    );
}
