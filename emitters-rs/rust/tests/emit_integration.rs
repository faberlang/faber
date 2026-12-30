//! End-to-end integration tests exercising the real `+++ sexp hir` boundary:
//! `faber emit --target hir -` → `faber_emit_rust::emit_rust_document`.
//!
//! Zero dependency on `radix-module` or any compiler frontend crate; tests skip
//! cleanly if neither `FABER` nor `~/.faber/bin/faber` is present.

use faber_emit_rust::{EmitError, emit_rust_document, emit_rust_package_dir};
use std::path::PathBuf;
use std::process::Command;

fn find_faber_bin() -> Option<PathBuf> {
    if let Ok(path) = std::env::var("FABER") {
        let p = PathBuf::from(path);
        if p.is_file() {
            return Some(p);
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        let p = PathBuf::from(home).join(".faber/bin/faber");
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

fn prepare_hir(source: &str) -> Option<String> {
    let faber = find_faber_bin()?;
    let dir = tempfile::tempdir().expect("tempdir for hir input");
    let input = dir.path().join("case.fab");
    std::fs::write(&input, source).expect("write faber source");
    let output = Command::new(faber)
        .args(["emit", "--target", "hir"])
        .arg(&input)
        .output()
        .expect("run faber emit --target hir");
    assert!(
        output.status.success(),
        "faber emit --target hir failed ({}): {}",
        output.status,
        String::from_utf8_lossy(&output.stderr)
    );
    Some(String::from_utf8(output.stdout).expect("valid utf-8 HIR document"))
}

fn emit_from_faber(source: &str) -> Option<String> {
    let hir = prepare_hir(source)?;
    let out = emit_rust_document(&hir).expect("emit Rust from +++ sexp hir");
    Some(out.code)
}

#[test]
fn package_implicit_route_results_follow_provider_signatures() {
    let Some(faber) = find_faber_bin() else {
        return;
    };
    let dir = tempfile::tempdir().expect("package directory");
    let src = dir.path().join("src");
    std::fs::create_dir(&src).expect("source directory");
    std::fs::write(
        dir.path().join("faber.toml"),
        r#"[package]
name = "result-probe"
version = "0.1.0"
edition = "balbus"
[library]
provider = "result_probe"
[paths]
source = "src"
[build]
kind = "lib"
targets = ["rust"]
[locale]
locale = "en"
"#,
    )
    .expect("manifest");
    std::fs::write(
        src.join("provider.fab"),
        r#"+++ toml
locale = "en"
+++ faber
@ public
class Client { let signed handle = 0 }
@ public
fn argv() → list<string> { return call 'processus:argumenta' ↦ list<string> }
@ public
fn read_line() → string ∪ none { return call 'consolum:lege' ↦ string }
@ public
fn session() → Client {
    let list<value> args ← []
    let signed handle ↤ call 'http:agent' (args)
    return Client { handle ← handle }
}
@ public
fn plain() → signed { return 7 }
"#,
    )
    .expect("provider");
    std::fs::write(
        src.join("facade.fab"),
        r#"+++ toml
locale = "en"
+++ faber
import from "./provider"
@ public
fn argv() → list<string> { return provider.argv() }
@ public
fn read_line() → string ∪ none { return provider.read_line() }
@ public
fn session() → provider.Client { return provider.session() }
@ public
fn plain() → signed { return provider.plain() }
"#,
    )
    .expect("facade");
    std::fs::write(
        src.join("select.fab"),
        r#"+++ toml
locale = "en"
+++ faber
import from "./provider" let { argv as arguments, plain }
@ public
fn args() → list<string> { return arguments() }
@ public
fn number() → signed { return plain() }
"#,
    )
    .expect("selective importer");
    let transport = dir.path().join("transport");
    std::fs::create_dir(&transport).expect("transport directory");
    for name in ["provider", "facade", "select"] {
        let output = Command::new(&faber)
            .args(["emit", "--target", "hir"])
            .arg(src.join(format!("{name}.fab")))
            .output()
            .expect("emit HIR");
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let hir = String::from_utf8(output.stdout).expect("UTF-8 HIR");
        let body = faber_emit_rust::select_hir_section(&hir).expect("HIR section");
        std::fs::write(
            transport.join(format!("{name}.fab")),
            format!("+++ sexp hir\n{body}"),
        )
        .expect("transport document");
    }
    let manifest = serde_json::json!({
        "version": 1,
        "manifest": "[package]\nname = \"result-probe\"\nversion = \"0.1.0\"\n[build]\nkind = \"lib\"\n",
        "entry": null,
        "modules": [
            {"source": "src/provider.fab", "segments": ["provider"], "document": "provider.fab", "imports": [], "providers": []},
            {"source": "src/facade.fab", "segments": ["facade"], "document": "facade.fab", "imports": [{"binding": "./provider", "source": "src/provider.fab"}], "providers": []},
            {"source": "src/select.fab", "segments": ["select"], "document": "select.fab", "imports": [{"binding": "./provider", "source": "src/provider.fab"}], "providers": []}
        ],
        "device": null
    });
    std::fs::write(
        transport.join("package.json"),
        serde_json::to_vec(&manifest).expect("package JSON"),
    )
    .expect("transport package");
    let built = faber_emit_rust::build::build_rust_package_dir(&transport)
        .expect("emit and compile package with this emitter");
    let code = built.code;
    for call in [
        "crate::provider::argv()",
        "crate::provider::read_line()",
        "crate::provider::session()",
        "arguments()",
    ] {
        assert!(
            code.contains(&format!("faber::trap::fail_result({call})")),
            "{code}"
        );
    }
    assert!(code.contains("crate::provider::plain()"), "{code}");
    assert!(
        !code.contains("fail_result(crate::provider::plain())"),
        "{code}"
    );
    assert!(!code.contains("fail_result(plain())"), "{code}");
    assert!(!built.bytes.is_empty());
}

#[test]
fn set_insert_preserves_owned_values_for_later_reads() {
    let source = r#"+++ toml
locale = "en"

+++ faber
import from "norma:console"

main {
    mut set<string> names ← empty
    let string name ← "field"
    names.add(name)
    console.out ⇇ "§\n"(name)
    names ⇇ name
    console.out ⇇ "§\n"(name)
    console.out ⇇ "§\n"(names.length())
    mut set<signed> numbers ← empty
    let signed n ← 7
    numbers.add(n)
    numbers ⇇ n
    console.out ⇇ "§\n"(n)
    mut set<string ∪ none> optional_names ← empty
    let string value ← "optional"
    optional_names.add(value)
    optional_names ⇇ value
    mut map<signed, string ∪ none> values ← empty
    values.put(1, value)
    console.out ⇇ "§\n"(value)
    let string ∪ none maybe ← "present"
    optional_names.add(maybe)
    optional_names ⇇ maybe
    if maybe ≢ null then console.out ⇇ "present\n"
}
"#;
    let Some(hir) = prepare_hir(source) else {
        return;
    };
    let built = faber_emit_rust::build::build_rust_document(&hir)
        .expect("compile set insertion with later reads");
    let dir = tempfile::tempdir().expect("tempdir");
    let bin_path = dir.path().join("set-insert");
    std::fs::write(&bin_path, &built.bytes).expect("write binary");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&bin_path, std::fs::Permissions::from_mode(0o755))
            .expect("chmod binary");
    }
    let run = Command::new(&bin_path).output().expect("run binary");
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&run.stdout),
        "field\nfield\n1\n7\noptional\npresent\n"
    );
}

#[test]
fn emits_finite_policy_dispatch_and_forwarding() {
    let Some(code) = emit_from_faber(
        r#"+++ toml
locale = "en"

+++ faber
enum Direction {
    up,
    down
}

fn adjust<via Dir ∈ Direction>(signed x) → signed {
    match Dir {
        case up then return x + 1
        case down then return x - 1
    }
}

fn forward<via Dir ∈ Direction>(signed x) → signed {
    return adjust<via Dir>(x)
}

main {
    let signed a ← forward<via up>(1)
    let signed b ← forward<via down>(2)
}
"#,
    ) else {
        return;
    };
    assert!(code.contains("fn adjust__faber_policy_7570("), "{code}");
    assert!(code.contains("fn adjust__faber_policy_646f776e("), "{code}");
    for member in ["7570", "646f776e"] {
        let call = format!("adjust__faber_policy_{member}(p_x)");
        assert!(code.lines().any(|line| line.trim() == call), "{code}");
        let call = format!("forward__faber_policy_{member}(");
        assert!(
            code.lines()
                .any(|line| !line.contains("fn ") && line.contains(&call)),
            "{code}"
        );
    }
}

#[test]
fn emits_generic_nominal_and_function_direction_specializations() {
    let Some(code) = emit_from_faber(
        r#"+++ toml
locale = "en"

+++ faber
class Ordered<T, via Dir ∈ [asc, desc] = asc> {
    mut list<T> items = []

    fn add(T x) → void {
        self.items.append(x)
        self.items.sort<via Dir>()
    }
}

fn make<T, via Dir ∈ [asc, desc]>(list<T> xs) → Ordered<T, via Dir> {
    return Ordered { items ← xs }
}
"#,
    ) else {
        return;
    };
    assert!(
        code.contains("struct Ordered__faber_policy_617363<T>"),
        "{code}"
    );
    assert!(
        code.contains("struct Ordered__faber_policy_64657363<T>"),
        "{code}"
    );
    assert!(code.contains("fn make__faber_policy_617363"), "{code}");
    assert!(code.contains("fn make__faber_policy_64657363"), "{code}");
    assert!(code.contains(".sort()"), "{code}");
    assert!(code.contains(".sort_by(|a, b| b.cmp(a))"), "{code}");
}

#[test]
fn emits_policy_specialized_ascriptions_and_contract_impls() {
    let Some(code) = emit_from_faber(
        r#"+++ toml
locale = "en"

+++ faber
interface Measured {
    fn count() → signed
}

interface Named {
    fn label() → signed
}

class Ordered<T, via Dir ∈ [asc, desc] = asc> implements Measured, Named {
    let list<T> items

    fn count() → signed {
        return self.items.length()
    }

    fn label() → signed {
        return 1
    }
}

fn make<T, via Dir ∈ [asc, desc]>(list<T> xs) → Ordered<T, via Dir> {
    return Ordered { items ← xs }
}

fn count_both(Measured ∩ Named item) → signed {
    return 0
}
"#,
    ) else {
        return;
    };
    for member in ["617363", "64657363"] {
        let name = format!("Ordered__faber_policy_{member}");
        assert!(
            code.contains(&format!("impl<T> Measured for {name}<T>")),
            "{code}"
        );
        assert!(
            code.contains(&format!("impl<T> Named for {name}<T>")),
            "{code}"
        );
        assert!(
            code.lines()
                .any(|line| line.contains("impl<T> __I_")
                    && line.contains(&format!(" for {name}<T>"))),
            "{code}"
        );
        assert!(code.contains(&format!("{name}::<T> {{")), "{code}");
    }
}

#[test]
fn policy_specialized_generator_wrapper_forwards_to_matching_lazy_item() {
    let Some(code) = emit_from_faber(
        r#"+++ toml
locale = "en"

+++ faber
enum Direction {
    up,
    down
}

fn values<via Dir ∈ Direction>(signed x) generator → signed {
    yield x
}

main {
    for from values<via up>(1) let value {
        let signed ? ← value
    }
}
"#,
    ) else {
        return;
    };
    for member in ["7570", "646f776e"] {
        let name = format!("values__faber_policy_{member}");
        assert!(code.contains(&format!("fn {name}__faber_lazy(")), "{code}");
        assert!(code.contains(&format!("fn {name}(")), "{code}");
        assert!(code.contains(&format!("{name}__faber_lazy(p_x)")), "{code}");
    }
}

#[test]
fn nested_byte_conversion_keeps_exact_subtraction() {
    let source = r#"+++ toml
locale = "en"

+++ faber
import from "norma:console"

fn digits(string text) → signed {
    mut signed total ← 0
    for from text ↦ list<b8> let byte {
        let signed digit ← ((byte ↦ u8) ↦ signed) - 48
        total ← total + digit
    }
    return total
}

fn narrow(signed value) → signed ⇥ string {
    let signed result ← ((value ↦ u8) ↦ signed) - 48
    return result
}

main {
    console.out ⇇ "§\n"(digits("09A"))
    console.out ⇇ "§\n"(narrow(50) ⊥ -999)
    console.out ⇇ "§\n"(narrow(300) ⊥ -999)
}
"#;
    let Some(hir) = prepare_hir(source) else {
        return;
    };
    let built = faber_emit_rust::build::build_rust_document(&hir)
        .expect("emit and compile nested byte conversion");
    let dir = tempfile::tempdir().expect("tempdir for byte conversion");
    let bin_path = dir.path().join("byte-conversion");
    std::fs::write(&bin_path, &built.bytes).expect("write binary");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&bin_path, std::fs::Permissions::from_mode(0o755))
            .expect("chmod binary");
    }
    let run = Command::new(&bin_path).output().expect("run binary");
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&run.stdout), "26\n2\n-999\n");
}

#[test]
fn emits_functions_and_entry_over_sexp_hir() {
    let Some(code) = emit_from_faber(
        "+++ toml\nlocale = \"en\"\n\n+++ faber\n\
         import from \"norma:console\"\n\
         fn sum_to(signed n) → signed {\n\
             mut signed acc ← 0\n\
             for exclusive n let i {\n\
                 acc ← acc + i\n\
             }\n\
             return acc\n\
         }\n\
         main {\n\
             let signed total ← sum_to(10)\n\
             console.out ⇇ \"§\\n\"(total)\n\
         }\n",
    ) else {
        return;
    };
    assert!(code.contains("fn sum_to("), "{code}");
    assert!(code.contains("fn main()"), "{code}");
    assert!(!code.contains("compile_error!"), "{code}");
}

#[test]
fn console_sink_methods_preserve_norma_faults() {
    let Some(code) = emit_from_faber(
        r#"+++ toml
locale = "en"
+++ faber
import from "norma:console"
import from "norma:fault"
fn send() → void ⇥ fault.IoFault {
    console.out.sink("out")
    console.err.flush()
}
main {
    console.out.sink("out")
    console.out.flush()
    console.err.sink("err")
    console.err.flush()
    do {
        send()
    }
    catch err {
        assert false panic "unexpected console fault"
    }
}
"#,
    ) else {
        return;
    };
    assert!(code.contains("ConsoleOut {}).sink("), "{code}");
    assert!(code.contains("ConsoleErr {}).sink("), "{code}");
    assert!(code.contains("ConsoleOut {}).flush("), "{code}");
    assert!(code.contains("ConsoleErr {}).flush("), "{code}");
    assert!(!code.contains("crate::console::out."), "{code}");
    assert!(!code.contains("crate::console::err."), "{code}");
}

#[test]
fn imported_collector_uses_its_module_path() {
    let Some(code) = emit_from_faber(
        r#"+++ toml
locale = "en"
+++ faber
import from "norma:sink" let snk
main {
    mut snk.Collector collector ← snk.Collector { received = [] }
    collector.sink("item")
}
"#,
    ) else {
        return;
    };
    assert!(code.contains("crate::sink::Collector {"), "{code}");
    assert!(!code.contains("= Collector {"), "{code}");
}

#[test]
fn emits_classes_fields_and_methods_over_sexp_hir() {
    let Some(code) = emit_from_faber(
        "+++ toml\nlocale = \"en\"\n\n+++ faber\n\
         import from \"norma:console\"\n\
         class Counter {\n\
             let signed start\n\
             mut signed value\n\
             fn bump(signed delta) → signed {\n\
                 self.value ← self.value + delta\n\
                 return self.value\n\
             }\n\
         }\n\
         main {\n\
             mut Counter c ← Counter { start ← 1, value ← 1 }\n\
             let signed next ← c.bump(4)\n\
             console.out ⇇ \"§\\n\"(next)\n\
         }\n",
    ) else {
        return;
    };
    assert!(code.contains("struct Counter"), "{code}");
    assert!(code.contains("fn bump("), "{code}");
    assert!(!code.contains("compile_error!"), "{code}");
}

#[test]
fn never_callable_type_spells_failable_success_as_infallible() {
    let Some(code) = emit_from_faber(
        "+++ toml\nlocale = \"en\"\n\n+++ faber\n\
         import from \"norma:console\"\n\
         fn fail(signed value) → never ⇥ string {\n\
             throw \"refused\"\n\
         }\n\
         fn apply((signed) → never ⇥ string f, signed value) → signed {\n\
             return f(value) ⊥ 0\n\
         }\n\
         fn through() → signed ⇥ string {\n\
             let (signed) → never ⇥ string stop ← fail\n\
             return stop(1) ⊥ 0\n\
         }\n\
         main {\n\
             let signed a ← apply(fail, 2)\n\
             let signed b ← through() ⊥ 0\n\
             console.out ⇇ \"§\\n\"(a + b)\n\
         }\n",
    ) else {
        return;
    };
    assert!(
        code.contains("Result<std::convert::Infallible, String>"),
        "{code}"
    );
    assert!(!code.contains("Result<!"), "{code}");
    assert!(!code.contains("compile_error!"), "{code}");
}

#[test]
fn emits_unbounded_integer_as_magnus_over_sexp_hir() {
    let Some(code) = emit_from_faber(
        "+++ toml\nlocale = \"en\"\n\n+++ faber\n\
         import from \"norma:console\"\n\
         main {\n\
             let inf big ← 42\n\
             console.out ⇇ \"§\\n\"(big)\n\
         }\n",
    ) else {
        return;
    };
    assert!(code.contains("faber::Magnus"), "{code}");
    assert!(!code.contains("compile_error!"), "{code}");
}

#[test]
fn emits_collections_and_closures_over_sexp_hir() {
    let Some(code) = emit_from_faber(
        "+++ toml\nlocale = \"en\"\n\n+++ faber\n\
         import from \"norma:console\"\n\
         fn map_sum(list<signed> xs, (signed) → signed f) → signed {\n\
             mut signed acc ← 0\n\
             for from xs let x {\n\
                 acc ← acc + f(x)\n\
             }\n\
             return acc\n\
         }\n\
         main {\n\
             let list<signed> nums ← [1, 2, 3, 4]\n\
             let signed total ← map_sum(nums, fn(signed v) → signed { return v * 2 })\n\
             console.out ⇇ \"§\\n\"(total)\n\
         }\n",
    ) else {
        return;
    };
    assert!(code.contains("fn map_sum("), "{code}");
    assert!(code.contains("fn main()"), "{code}");
    assert!(!code.contains("compile_error!"), "{code}");
}

#[test]
fn refuses_half_float_policy_cell_over_sexp_hir() {
    let Some(hir) = prepare_hir(
        "+++ toml\nlocale = \"en\"\n\n+++ faber\n\
         import from \"norma:console\"\n\
         main {\n\
             let trapping<f16> x ← 1.0\n\
             console.out ⇇ \"§\\n\"(x)\n\
         }\n",
    ) else {
        return;
    };
    let err = emit_rust_document(&hir).expect_err("trapping<f16> must be refused on Rust target");
    assert!(
        matches!(err, EmitError::Codegen(_)),
        "expected Codegen refusal, got {err:?}"
    );
}

#[test]
fn emits_entryless_library_package_over_emitter_package_transport() {
    let Some(hir) = prepare_hir(
        "+++ toml\nlocale = \"en\"\n\n+++ faber\n\
         @ public\n\
         class Metric {\n\
             let signed sampleCount\n\
             fn doubled() → signed {\n\
                 return self.sampleCount * 2\n\
             }\n\
         }\n\
         @ public\n\
         fn double_count(signed n) → signed {\n\
             return n * 2\n\
         }\n\
         fn internal_helper(signed n) → signed {\n\
             return n + 1\n\
         }\n",
    ) else {
        return;
    };

    let dir = tempfile::tempdir().expect("transport tempdir");
    let hir_body = faber_emit_rust::select_hir_section(&hir).expect("extract hir body");
    std::fs::write(
        dir.path().join("module-0.fab"),
        format!("+++ sexp hir\n{hir_body}"),
    )
    .expect("write module-0.fab");
    let manifest = serde_json::json!({
        "version": 1,
        "manifest": "[package]\nname = \"metrics\"\nversion = \"0.1.0\"\n\n[build]\nkind = \"lib\"\nrust_field_names = \"snake_case\"\n",
        "entry": null,
        "modules": [
            {
                "source": "src/metrics.fab",
                "segments": ["metrics"],
                "document": "module-0.fab",
                "imports": [],
                "providers": []
            }
        ],
        "device": null
    });
    std::fs::write(
        dir.path().join("package.json"),
        serde_json::to_string_pretty(&manifest).expect("serialize package.json"),
    )
    .expect("write package.json");

    let out = emit_rust_package_dir(dir.path()).expect("emit entryless library package");
    assert!(
        out.code.contains("Generated library package crate root"),
        "{}",
        out.code
    );
    assert!(out.code.contains("#![allow("), "{}", out.code);
    assert!(out.code.contains("pub mod metrics {"), "{}", out.code);
    assert!(out.code.contains("pub sample_count: i64"), "{}", out.code);
    assert!(
        out.code.contains("pub fn double_count("),
        "expected @ public fn to emit pub fn:\n{}",
        out.code
    );
    assert!(
        out.code.contains("pub(crate) fn internal_helper("),
        "expected private fn to stay pub(crate) fn:\n{}",
        out.code
    );
    assert!(!out.code.contains("compile_error!"), "{}", out.code);
}

#[test]
fn discarded_none_and_empty_list_preserve_rust_type_annotations() {
    let Some(code) = emit_from_faber(
        "+++ toml\nlocale = \"en\"\n\n+++ faber\n\
         main {\n\
             mut signed ∪ none a ← null\n\
             a ← null\n\
             mut signed ∪ none b ← null\n\
             b ← 1\n\
             mut list<signed> xs ← []\n\
             xs ← []\n\
             mut string ∪ none s ← null\n\
             s ← null\n\
             let signed ∪ none ? ← null\n\
             let _ ? ← null\n\
             null\n\
             let list<signed> ? ← []\n\
         }\n",
    ) else {
        return;
    };
    assert!(!code.contains("let _ = None;"), "{code}");
    assert!(!code.contains("let _ = vec![];"), "{code}");
    assert!(
        !code.lines().any(|line| line.trim() == "None;"),
        "bare untyped None; emitted:\n{code}"
    );
    assert!(
        !code.lines().any(|line| line.trim() == "vec![];"),
        "bare untyped vec![]; emitted:\n{code}"
    );
    assert!(code.contains("let _: Option<i64> = None;"), "{code}");
    assert!(code.contains("let _: Option<String> = None;"), "{code}");
    assert!(code.contains("let _: Option<()> = None;"), "{code}");
    assert!(code.contains("let _: Vec<i64> = vec![];"), "{code}");
    assert!(code.contains("let _ = 1;"), "{code}");
    assert!(!code.contains("let _: Option<i64> = 1;"), "{code}");
}

#[test]
fn builds_and_runs_uninitialized_mut_locals_of_generated_types() {
    let Some(hir) = prepare_hir(
        "+++ toml\nlocale = \"en\"\n\n+++ faber\n\
         import from \"norma:console\"\n\
         class V {\n\
             let signed x\n\
             let signed y\n\
         }\n\
         class Outer {\n\
             let V left\n\
             let V right\n\
         }\n\
         union Color {\n\
             Red,\n\
             Rgb {\n\
                 signed r\n\
                 signed g\n\
                 signed b\n\
             }\n\
         }\n\
         enum Dir {\n\
             North,\n\
             South\n\
         }\n\
         fn sum_color(Color c) → signed {\n\
             match c {\n\
                 case Red { return 0 }\n\
                 case Rgb let r, g, b { return r + g + b }\n\
             }\n\
         }\n\
         fn dir_code(Dir d) → signed {\n\
             match d {\n\
                 case North { return 1 }\n\
                 case South { return 2 }\n\
             }\n\
         }\n\
         main {\n\
             mut V branch_v\n\
             mut Outer nested\n\
             mut Color color\n\
             mut Dir dir\n\
             mut tuple<V, V> pair\n\
             mut tuple<V, signed> mixed\n\
             mut record<x: signed, y: signed> rec\n\
             mut inf big\n\
             mut V ∪ none maybe_v\n\
             mut signed n\n\
             let bool flag ← true\n\
             if flag {\n\
                 branch_v ← V { x ← 1, y ← 2 }\n\
                 nested ← Outer { left ← V { x ← 3, y ← 4 }, right ← V { x ← 5, y ← 6 } }\n\
                 color ← variant Rgb { r ← 7, g ← 8, b ← 9 }\n\
                 dir ← Dir.South\n\
                 pair ← [V { x ← 10, y ← 11 }, V { x ← 12, y ← 13 }]\n\
                 mixed ← [V { x ← 14, y ← 15 }, 16]\n\
                 rec ← { x ← 17, y ← 18 }\n\
                 big ← 19\n\
                 maybe_v ← V { x ← 20, y ← 21 }\n\
                 n ← 22\n\
             } else {\n\
                 branch_v ← V { x ← 0, y ← 0 }\n\
                 nested ← Outer { left ← V { x ← 0, y ← 0 }, right ← V { x ← 0, y ← 0 } }\n\
                 color ← variant Red\n\
                 dir ← Dir.North\n\
                 pair ← [V { x ← 0, y ← 0 }, V { x ← 0, y ← 0 }]\n\
                 mixed ← [V { x ← 0, y ← 0 }, 0]\n\
                 rec ← { x ← 0, y ← 0 }\n\
                 big ← 0\n\
                 maybe_v ← null\n\
                 n ← 0\n\
             }\n\
             mut V loop_v\n\
             for exclusive 4 let i {\n\
                 loop_v ← V { x ← i, y ← i * 2 }\n\
             }\n\
             mut V shared_v\n\
             let _ read_shared ← fn() capture → signed { return shared_v.x }\n\
             shared_v ← V { x ← 23, y ← 24 }\n\
             let [p0, ?] ← pair\n\
             let [m0, m1] ← mixed\n\
             console.out ⇇ \"§ § § § § § § § § § §\\n\"(\n\
                 branch_v.x + branch_v.y,\n\
                 nested.left.x + nested.right.y,\n\
                 sum_color(color),\n\
                 dir_code(dir),\n\
                 p0.x + p0.y,\n\
                 m0.x + m1,\n\
                 rec.x + rec.y,\n\
                 big,\n\
                 n,\n\
                 loop_v.x + loop_v.y,\n\
                 read_shared()\n\
             )\n\
             match maybe_v {\n\
                 case none { console.out ⇇ \"none\\n\" }\n\
                 case V let v { console.out ⇇ \"§\\n\"(v.x + v.y) }\n\
             }\n\
         }\n",
    ) else {
        return;
    };

    let emitted = emit_rust_document(&hir).expect("emit Rust from +++ sexp hir");
    assert!(
        emitted.code.contains("faber::FaberZero::faber_zero()"),
        "{}",
        emitted.code
    );
    assert!(
        emitted
            .code
            .contains("let mut l_maybe_v: Option<V> = Default::default();"),
        "{}",
        emitted.code
    );
    assert!(
        emitted
            .code
            .contains("let mut l_n: i64 = Default::default();"),
        "{}",
        emitted.code
    );
    assert!(
        emitted.code.contains(
            "let mut l_mixed: (V, i64) = (faber::FaberZero::faber_zero(), Default::default());"
        ),
        "{}",
        emitted.code
    );

    let dir = tempfile::tempdir().expect("tempdir for issue-18 build");
    let bin_path = dir.path().join("issue18-bin");
    let built = faber_emit_rust::build::build_rust_document(&hir).expect("build issue-18 binary");
    std::fs::write(&bin_path, &built.bytes).expect("write built binary");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&bin_path, std::fs::Permissions::from_mode(0o755))
            .expect("chmod built binary");
    }

    let run = Command::new(&bin_path)
        .output()
        .expect("run built issue-18 binary");
    assert!(
        run.status.success(),
        "built binary failed ({}): {}",
        run.status,
        String::from_utf8_lossy(&run.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&run.stdout),
        "3 9 24 2 21 30 35 19 22 9 23\n41\n"
    );
}

#[test]
fn keeps_runtime_free_uninitialized_locals_on_default() {
    let Some(hir) = prepare_hir(
        "+++ toml\nlocale = \"en\"\n\n+++ faber\n\
         @ public\n\
         fn pick(bool flag) → signed {\n\
             mut signed n\n\
             mut tuple<signed, signed> pair\n\
             if flag {\n\
                 n ← 10\n\
                 pair ← [20, 30]\n\
             } else {\n\
                 n ← 1\n\
                 pair ← [2, 3]\n\
             }\n\
             let [a, ?] ← pair\n\
             if flag {\n\
                 return a\n\
             }\n\
             return n\n\
         }\n",
    ) else {
        return;
    };

    let emitted = emit_rust_document(&hir).expect("emit runtime-free Rust");
    assert!(
        emitted.code.contains("Default::default()"),
        "{}",
        emitted.code
    );
    assert!(!emitted.code.contains("faber::"), "{}", emitted.code);

    let built =
        faber_emit_rust::build::build_rust_document(&hir).expect("runtime-free build succeeds");
    assert!(!built.bytes.is_empty());
}

#[test]
fn lowers_and_runs_typed_handled_character_conversion() {
    let source = "+++ toml\nlocale = \"en\"\n\n+++ faber\n\
        import from \"norma:console\"\n\
        enum AppError {\n\
            BadInput\n\
        }\n\
        fn maybe_app_err(bool fail) → signed ⇥ AppError {\n\
            if fail {\n\
                throw AppError.BadInput\n\
            }\n\
            return 7\n\
        }\n\
        fn ci_char_to_string(u32 cp) → string {\n\
            do {\n\
                let string<size 1> ch ← cp ↦ string<size 1> via code\n\
                return ch ↦ string\n\
            }\n\
            catch err {\n\
                let _ ? ← err\n\
                return \"?\"\n\
            }\n\
        }\n\
        fn ci_char_match_fault(u32 cp) → string {\n\
            do {\n\
                let string<size 1> ch ← cp ↦ string<size 1> via code\n\
                return ch ↦ string\n\
            }\n\
            catch err {\n\
                match err {\n\
                    case ConversionFault.Failed let from, to {\n\
                        return \"failed:§->§\"(from, to)\n\
                    }\n\
                    case ConversionFault.OutOfRange let from, to {\n\
                        return \"range:§->§\"(from, to)\n\
                    }\n\
                }\n\
            }\n\
        }\n\
        fn ci_char_propagate(u32 cp) → string ⇥ ConversionFault {\n\
            let string<size 1> ch ← cp ↦ string<size 1> via code\n\
            return ch ↦ string\n\
        }\n\
        fn ci_char_union(u32 cp, bool app_fail) → string {\n\
            do {\n\
                let signed ? ← maybe_app_err(app_fail)\n\
                let string<size 1> ch ← cp ↦ string<size 1> via code\n\
                return ch ↦ string\n\
            }\n\
            catch err {\n\
                match err {\n\
                    case ConversionFault let fault {\n\
                        let _ ? ← fault\n\
                        return \"conv\"\n\
                    }\n\
                    case AppError let app_err {\n\
                        let _ ? ← app_err\n\
                        return \"app\"\n\
                    }\n\
                }\n\
            }\n\
        }\n\
        main {\n\
            console.out ⇇ \"§\\n\"(ci_char_to_string(65))\n\
            console.out ⇇ \"§\\n\"(ci_char_to_string(0xD800))\n\
            console.out ⇇ \"§\\n\"(ci_char_to_string(0x110000))\n\
            console.out ⇇ \"§\\n\"(ci_char_match_fault(0xD800))\n\
            console.out ⇇ \"§\\n\"(ci_char_propagate(66) ⊥ \"err\")\n\
            console.out ⇇ \"§\\n\"(ci_char_propagate(0x110000) ⊥ \"err\")\n\
            console.out ⇇ \"§\\n\"(ci_char_union(67, false))\n\
            console.out ⇇ \"§\\n\"(ci_char_union(67, true))\n\
            console.out ⇇ \"§\\n\"(ci_char_union(0xD800, false))\n\
        }\n";
    let Some(hir) = prepare_hir(source) else {
        return;
    };
    let out = emit_rust_document(&hir).expect("emit typed handled conversion");
    assert!(
        !out.code.contains("rust_typed_handled_conversion_not_yet"),
        "{}",
        out.code
    );
    assert!(out.code.contains("ConversioFault::Failed"), "{}", out.code);

    let dir = tempfile::tempdir().expect("tempdir for build");
    let bin_path = dir.path().join("case-bin");
    let built = faber_emit_rust::build::build_rust_document(&hir).expect("build case binary");
    std::fs::write(&bin_path, &built.bytes).expect("write built binary");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&bin_path, std::fs::Permissions::from_mode(0o755))
            .expect("chmod built binary");
    }
    let run = Command::new(&bin_path)
        .output()
        .expect("run compiled binary");
    assert!(
        run.status.success(),
        "binary failed ({}): {}",
        run.status,
        String::from_utf8_lossy(&run.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&run.stdout),
        "A\n?\n?\nfailed:integer->character\nB\nerr\nC\napp\nconv\n"
    );
}

// ── Issue #19: multi-read user class and union values (no E0382) ────────────

mod multi_read_issue_19 {
    use faber_emit_rust::{
        EmitOptions, emit_emitter_package, emit_loaded_unit, resolve_faber_runtime_path,
    };
    use radix_hir::{
        DefId, HirAnnotation, HirBlock, HirCallArg, HirEnum, HirExpression, HirExpressionKind,
        HirField, HirFunction, HirId, HirImport, HirImportItem, HirItem, HirItemKind, HirLiteral,
        HirLocal, HirLocalSize, HirMatchArm, HirModule, HirParam, HirParamMode, HirPattern,
        HirPresentation, HirStatement, HirStatementKind, HirStruct, HirVariant, HirVariantField,
    };
    use radix_hir_fhir::artifact::{
        DisplayTokensWire, EnumVariantSnapshot, FileExportSnapshot, FileInterfaceSnapshot,
        FunctionFactTableWire, FunctionProvenanceTableWire, KernelEligibilityWire,
        KernelRequirementsWire, ResolverSnapshot, SourceIdentity,
    };
    use radix_hir_fhir::emitter_package::{EmitterImport, EmitterModule, EmitterPackage};
    use radix_hir_fhir::loaded::{LoadedUnit, UnitMetadata};
    use radix_lexer::{Interner, Span, Symbol};
    use radix_syntax::{CallablePosture, FieldModifier, Visibility};
    use radix_types::{
        FuncSig, NumericWidth, ParamType, Primitive, SemanticParamMode, Type, TypeId, TypeTable,
    };
    use std::collections::BTreeMap;
    use std::process::Command;

    fn span() -> Span {
        Span::new(0, 0)
    }

    struct Ids {
        next_hir: std::cell::Cell<u32>,
        next_def: std::cell::Cell<u32>,
    }

    impl Ids {
        fn new(base: u32) -> Self {
            Self {
                next_hir: std::cell::Cell::new(base),
                next_def: std::cell::Cell::new(base),
            }
        }
        fn hir(&self) -> HirId {
            let id = self.next_hir.get();
            self.next_hir.set(id + 1);
            HirId(id)
        }
        fn def(&self) -> DefId {
            let id = self.next_def.get();
            self.next_def.set(id + 1);
            DefId(id)
        }
    }

    fn make_unit(
        relative_path: &str,
        hir: HirModule,
        types: TypeTable,
        interner: Interner,
        resolver: ResolverSnapshot,
    ) -> LoadedUnit {
        LoadedUnit {
            artifact: UnitMetadata {
                schema_version: radix_hir_fhir::SCHEMA_VERSION,
                shape_hash: 0,
                source_identity: SourceIdentity {
                    content_hash: "0".repeat(64),
                    relative_path: relative_path.to_owned(),
                },
                hir,
                presentation: HirPresentation::empty(),
                local_constant_facts: Vec::new(),
                cli_program: None,
                radix_lanes: Vec::new(),
                resolver,
                libraries: radix_hir::LibraryRegistry::default(),
                function_facts: FunctionFactTableWire {
                    entries: Vec::new(),
                    entry: None,
                },
                callable_discipline: Vec::new(),
                resolved_uses: Vec::new(),
                analysis_stamp: 0,
                gpu_builtins: Vec::new(),
                capability_provenance: FunctionProvenanceTableWire::default(),
                kernel_requirements: KernelRequirementsWire::default(),
                kernel_eligibility: KernelEligibilityWire::default(),
                display_tokens: DisplayTokensWire {
                    true_: "true".to_owned(),
                    false_: "false".to_owned(),
                    none: "none".to_owned(),
                    tuple: "tuple".to_owned(),
                },
                conversation_constructor: None,
                discard_binding_exprs: Vec::new(),
                deprecations: radix_hir::HirDeprecationTable::default(),
            },
            types,
            interner,
            tensor_edge_policies: radix_hir::TensorEdgePolicyTable::default(),
            shape_obligations: radix_hir::shape_obligations::ShapeObligationTable::default(),
            provider_units: BTreeMap::new(),
            failable_facts: radix_hir::FailableFacts::default(),
            cli_program: None,
            display_tokens: radix_runtime_contract::display_tokens::DisplayTokens {
                true_: "true".to_owned(),
                false_: "false".to_owned(),
                none: "none".to_owned(),
                tuple: "tuple".to_owned(),
            },
        }
    }

    fn empty_resolver() -> ResolverSnapshot {
        ResolverSnapshot {
            namespace_exports: Vec::new(),
            file_interfaces: Vec::new(),
            used_namespaces: Vec::new(),
            imported_nominal_types: Vec::new(),
            ambiguous_imported_nominal_types: Vec::new(),
            conversion_rows: Vec::new(),
            module_bindings: Vec::new(),
            selective_shader_contract_roles: Vec::new(),
        }
    }

    fn public_ann(interner: &mut Interner) -> Vec<HirAnnotation> {
        vec![HirAnnotation {
            family: interner.intern("public"),
            fields: Vec::new(),
            raw_args: Vec::new(),
            has_unpromoted_args: false,
            brace_authored: false,
            contract_id: None,
            span: span(),
        }]
    }

    fn hir_field(ids: &Ids, name: Symbol, ty: TypeId, modifier: Option<FieldModifier>) -> HirField {
        HirField {
            def_id: ids.def(),
            name,
            ty,
            modifier,
            sponte: false,
            annotations: Vec::new(),
            init: None,
            span: span(),
        }
    }

    fn expr(ids: &Ids, ty: Option<TypeId>, kind: HirExpressionKind) -> HirExpression {
        HirExpression {
            id: ids.hir(),
            ty,
            kind,
            span: span(),
        }
    }

    fn path_expr(ids: &Ids, def_id: DefId, ty: TypeId) -> HirExpression {
        expr(ids, Some(ty), HirExpressionKind::Path(def_id))
    }

    fn u32_lit(ids: &Ids, ty: TypeId, value: u64) -> HirExpression {
        expr(
            ids,
            Some(ty),
            HirExpressionKind::Literal(HirLiteral::Int(value)),
        )
    }

    fn field_expr(ids: &Ids, obj: HirExpression, field: Symbol, ty: TypeId) -> HirExpression {
        expr(
            ids,
            Some(ty),
            HirExpressionKind::Field(Box::new(obj), field),
        )
    }

    fn call_expr(
        ids: &Ids,
        callee: HirExpression,
        args: Vec<HirExpression>,
        ret_ty: TypeId,
    ) -> HirExpression {
        let call_args = args
            .into_iter()
            .map(|e| HirCallArg {
                name: None,
                spread: false,
                marker: None,
                expr: e,
                span: span(),
            })
            .collect();
        expr(
            ids,
            Some(ret_ty),
            HirExpressionKind::Call(Box::new(callee), Vec::new(), call_args, None),
        )
    }

    fn add_expr(ids: &Ids, lhs: HirExpression, rhs: HirExpression, ty: TypeId) -> HirExpression {
        expr(
            ids,
            Some(ty),
            HirExpressionKind::Binary(radix_hir::HirBinOp::Add, Box::new(lhs), Box::new(rhs)),
        )
    }

    fn local_stmt(
        ids: &Ids,
        def_id: DefId,
        name: Symbol,
        ty: TypeId,
        init: Option<HirExpression>,
        mutable: bool,
    ) -> HirStatement {
        HirStatement {
            id: ids.hir(),
            kind: HirStatementKind::Local(HirLocal {
                def_id,
                name,
                ty: Some(ty),
                init,
                mutable,
                is_await: false,
                runtime_provided: false,
                await_store: None,
                size: HirLocalSize::None,
            }),
            span: span(),
        }
    }

    fn assign_stmt(ids: &Ids, target: HirExpression, value: HirExpression) -> HirStatement {
        let ty = target.ty;
        let assign = expr(
            ids,
            ty,
            HirExpressionKind::Assign(Box::new(target), Box::new(value)),
        );
        HirStatement {
            id: ids.hir(),
            kind: HirStatementKind::Expr(assign),
            span: span(),
        }
    }

    fn ret_stmt(ids: &Ids, value: HirExpression) -> HirStatement {
        HirStatement {
            id: ids.hir(),
            kind: HirStatementKind::Return(Some(value)),
            span: span(),
        }
    }

    fn param(def_id: DefId, name: Symbol, ty: TypeId) -> HirParam {
        HirParam {
            def_id,
            name,
            ty,
            mode: HirParamMode::Owned,
            default: None,
            optional: false,
            sponte: false,
            span: span(),
        }
    }

    fn fn_sig_ty(types: &mut TypeTable, params: Vec<TypeId>, ret: TypeId) -> TypeId {
        types.function(FuncSig {
            type_params: Vec::new(),
            params: params
                .into_iter()
                .map(|ty| ParamType {
                    ty,
                    mode: SemanticParamMode::Owned,
                    optional: false,
                    sponte: false,
                })
                .collect(),
            ret,
            err: None,
            is_async: false,
            is_generator: false,
            is_pure: false,
            is_capturing: false,
            is_readonly: false,
            is_static: false,
        })
    }

    fn func_item(
        ids: &Ids,
        interner: &mut Interner,
        def_id: DefId,
        name: Symbol,
        params: Vec<HirParam>,
        ret_ty: Option<TypeId>,
        stmts: Vec<HirStatement>,
        tail: Option<HirExpression>,
        public: bool,
    ) -> HirItem {
        HirItem {
            annotations: if public {
                public_ann(interner)
            } else {
                Vec::new()
            },
            id: ids.hir(),
            def_id,
            kind: HirItemKind::Function(Box::new(HirFunction {
                cli_args: None,
                name,
                type_params: Vec::new(),
                params,
                ret_ty,
                err_ty: None,
                body: Some(HirBlock::simple(stmts, tail.map(Box::new), span())),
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
        }
    }

    #[test]
    fn package_forwards_policy_specialized_namespace_call() {
        use radix_hir::{HirTypeParam, HirTypeParamConstraint, HirTypeParamDomain};
        use radix_types::{
            GenericBindingSource, GenericPolicyArg, GenericWitness, ResolvedGenericBinding,
            ResolvedGenericCall,
        };
        let ids = Ids::new(radix_types::USER_DEF_ID_BASE + 100);
        let mut pi = Interner::new();
        let name = pi.intern("saluta");
        let p = pi.intern("P");
        let fast = pi.intern("fast");
        let def = ids.def();
        let mut provider_fn = func_item(&ids, &mut pi, def, name, vec![], None, vec![], None, true);
        if let HirItemKind::Function(f) = &mut provider_fn.kind {
            f.type_params.push(HirTypeParam {
                def_id: ids.def(),
                kind: radix_syntax::GenericParamKind::Policy,
                name: p,
                span: span(),
                constraint: HirTypeParamConstraint::Any,
                default: None,
                domain: Some(HirTypeParamDomain::Members(vec![fast])),
            });
        }
        let provider = make_unit(
            "src/provider.fab",
            HirModule {
                items: vec![provider_fn],
                entry: None,
                entry_annotations: vec![],
                entry_args_name: None,
                entry_is_async: false,
            },
            TypeTable::new(),
            pi,
            empty_resolver(),
        );
        let ids = Ids::new(radix_types::USER_DEF_ID_BASE + 500);
        let mut ci = Interner::new();
        let ns = ids.def();
        let ns_name = ci.intern("p");
        let path = ci.intern("pkg:provider");
        let method = ci.intern("saluta");
        let cp = ci.intern("P");
        let cf = ci.intern("fast");
        let import = HirItem {
            annotations: vec![],
            id: ids.hir(),
            def_id: ids.def(),
            kind: HirItemKind::Import(HirImport {
                path,
                visibility: Visibility::Private,
                items: vec![HirImportItem {
                    def_id: ns,
                    name: ns_name,
                    alias: None,
                }],
                selective: false,
                target: None,
            }),
            span: span(),
        };
        let receiver = expr(&ids, None, HirExpressionKind::Path(ns));
        let call = expr(
            &ids,
            None,
            HirExpressionKind::MethodCall(Box::new(receiver), method, vec![], vec![], None),
        );
        let mut types = TypeTable::new();
        types.resolved_generic_calls.push(ResolvedGenericCall {
            call_span: span(),
            call_id: Some(call.id),
            callee: None,
            bindings: vec![ResolvedGenericBinding {
                name: cp,
                source: GenericBindingSource::Explicit,
                witness: GenericWitness::Policy(GenericPolicyArg::Policy(cf)),
            }],
        });
        let consumer_name = ci.intern("consumer");
        let consumer_def = ids.def();
        let consumer_fn = func_item(
            &ids,
            &mut ci,
            consumer_def,
            consumer_name,
            vec![],
            None,
            vec![],
            Some(call),
            true,
        );
        let mut resolver = empty_resolver();
        resolver.module_bindings.push((ns, ns_name));
        resolver.used_namespaces.push(ns_name);
        resolver.namespace_exports.push((ns_name, vec![method]));
        let consumer = make_unit(
            "src/consumer.fab",
            HirModule {
                items: vec![import, consumer_fn],
                entry: None,
                entry_annotations: vec![],
                entry_args_name: None,
                entry_is_async: false,
            },
            types,
            ci,
            resolver,
        );
        let dir = tempfile::tempdir().unwrap();
        let pkg = serde_json::json!({"version": 1, "manifest": "[package]\nname = \"pkg\"\nversion = \"0.1.0\"\n\n[build]\nkind = \"lib\"\n", "entry": null, "modules": [
            {"source":"src/provider.fab", "segments":["provider"], "document":"provider.fab", "imports":[], "providers":[]},
            {"source":"src/consumer.fab", "segments":["consumer"], "document":"consumer.fab", "imports":[{"binding":"p", "source":"src/provider.fab"}], "providers":[]}
        ], "device": null});
        std::fs::write(
            dir.path().join("package.json"),
            serde_json::to_string(&pkg).unwrap(),
        )
        .unwrap();
        for (unit, document) in [(provider, "provider.fab"), (consumer, "consumer.fab")] {
            let metadata = unit.artifact;
            let functions = metadata
                .hir
                .items
                .iter()
                .filter_map(|item| match &item.kind {
                    HirItemKind::Function(_) => Some((
                        item.def_id,
                        radix_hir_fhir::FunctionEligibilityWire {
                            status: radix_hir_fhir::EligibilityStatusWire::Unproven,
                            reasons: vec![radix_hir_fhir::EligibilityReasonWire::MissingAnalysis],
                            dependencies: vec![],
                        },
                    )),
                    _ => None,
                })
                .collect();
            let artifact = radix_hir_fhir::HirArtifact {
                schema_version: radix_hir_fhir::SCHEMA_VERSION,
                shape_hash: radix_hir_fhir::wire_shape_hash(),
                source_identity: metadata.source_identity,
                portable_policy: String::new(),
                hir: metadata.hir,
                presentation: metadata.presentation,
                cli_program: None,
                types: unit.types.snapshot(),
                authored_wide_int: None,
                resolved_generic_calls: unit.types.resolved_generic_calls.clone(),
                conversion_policy_verdicts: vec![],
                radix_lanes: vec![],
                interner: unit.interner.to_string_table(),
                resolver: metadata.resolver,
                libraries: metadata.libraries,
                function_facts: metadata.function_facts,
                callable_discipline: vec![],
                resolved_uses: vec![],
                analysis_stamp: 0,
                gpu_builtins: vec![],
                capability_provenance: Default::default(),
                provider_units: BTreeMap::new(),
                local_constant_facts: vec![],
                shape_obligations: Default::default(),
                contract_roles: Default::default(),
                kernel_requirements: Default::default(),
                kernel_eligibility: KernelEligibilityWire { functions },
                tensor_edge_policies: Default::default(),
                display_tokens: metadata.display_tokens,
                conversation_constructor: None,
                discard_binding_exprs: vec![],
                deprecations: Default::default(),
            };
            let text = radix_hir_fhir::encode_sexp(&artifact).expect("encode current-schema unit");
            std::fs::write(dir.path().join(document), format!("+++ sexp hir\n{text}")).unwrap();
        }
        let out = faber_emit_rust::emit_rust_package_dir(dir.path())
            .expect("load and emit package transport");
        assert!(
            out.code
                .contains("crate::provider::saluta__faber_policy_66617374()"),
            "{}",
            out.code
        );
        assert!(!out.code.contains("compile_error!"), "{}", out.code);
    }

    fn compile_and_run_rust(code: &str, name: &str) -> String {
        let runtime_path = resolve_faber_runtime_path().expect("resolve embedded faber runtime");
        let dir = tempfile::tempdir().expect("tempdir for compiled test crate");
        std::fs::create_dir_all(dir.path().join("src")).expect("create src dir");
        std::fs::write(
            dir.path().join("Cargo.toml"),
            format!(
                "[package]\nname = \"{name}\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\n[dependencies]\nfaber = {{ path = \"{}\" }}\n",
                runtime_path.display()
            ),
        )
        .expect("write Cargo.toml");
        std::fs::write(dir.path().join("src/main.rs"), code).expect("write src/main.rs");

        let build = Command::new("cargo")
            .args(["run", "--quiet", "--offline"])
            .current_dir(dir.path())
            .output()
            .expect("compile and run generated crate");
        assert!(
            build.status.success(),
            "generated Rust failed to compile/run:\nstderr:\n{}\n\ngenerated source:\n{code}",
            String::from_utf8_lossy(&build.stderr)
        );
        String::from_utf8(build.stdout).expect("valid utf-8 stdout")
    }

    #[test]
    fn multi_read_single_file_classes_and_unions_compile_and_preserve_aliasing() {
        let mut interner = Interner::new();
        let mut types = TypeTable::new();
        let ids = Ids::new(100);

        let u32_ty = types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::U32));
        let str_ty = types.primitive(Primitive::String);
        let list_u32_ty = types.array(u32_ty);

        let v_def = ids.def();
        let v_name = interner.intern("V");
        let f0 = interner.intern("f0");
        let v_ty = types.intern(Type::Struct(v_def));
        let opt_v_ty = types.option(v_ty);

        let pair_def = ids.def();
        let pair_name = interner.intern("Pair");
        let fa = interner.intern("a");
        let fb = interner.intern("b");
        let pair_ty = types.intern(Type::Struct(pair_def));

        let op_def = ids.def();
        let op_name = interner.intern("Op");
        let op_lit_def = ids.def();
        let op_lit_name = interner.intern("Lit");
        let op_pair_def = ids.def();
        let op_pair_name = interner.intern("Pair");
        let op_empty_def = ids.def();
        let op_empty_name = interner.intern("Empty");
        let fn_field = interner.intern("n");
        let op_ty = types.intern(Type::Enum(op_def));

        let bag_def = ids.def();
        let bag_name = interner.intern("Bag");
        let label = interner.intern("label");
        let items = interner.intern("items");
        let bag_ty = types.intern(Type::Struct(bag_def));

        let shared_def = ids.def();
        let shared_name = interner.intern("SharedBox");
        let val = interner.intern("val");
        let shared_ty = types.intern(Type::Struct(shared_def));
        let opt_shared_ty = types.option(shared_ty);

        let v_or_pair_ty = types.intern(Type::Union(vec![v_ty, pair_ty]));

        let struct_v = HirItem {
            annotations: public_ann(&mut interner),
            id: ids.hir(),
            def_id: v_def,
            kind: HirItemKind::Struct(HirStruct {
                name: v_name,
                type_params: Vec::new(),
                fields: vec![hir_field(&ids, f0, u32_ty, None)],
                methods: Vec::new(),
                implements: Vec::new(),
            }),
            span: span(),
        };

        let struct_pair = HirItem {
            annotations: public_ann(&mut interner),
            id: ids.hir(),
            def_id: pair_def,
            kind: HirItemKind::Struct(HirStruct {
                name: pair_name,
                type_params: Vec::new(),
                fields: vec![
                    hir_field(&ids, fa, u32_ty, None),
                    hir_field(&ids, fb, u32_ty, None),
                ],
                methods: Vec::new(),
                implements: Vec::new(),
            }),
            span: span(),
        };

        let enum_op = HirItem {
            annotations: public_ann(&mut interner),
            id: ids.hir(),
            def_id: op_def,
            kind: HirItemKind::Enum(HirEnum {
                name: op_name,
                type_params: Vec::new(),
                commune_fields: Vec::new(),
                variants: vec![
                    HirVariant {
                        def_id: op_lit_def,
                        name: op_lit_name,
                        fields: vec![HirVariantField {
                            name: fn_field,
                            ty: u32_ty,
                            span: span(),
                        }],
                        span: span(),
                    },
                    HirVariant {
                        def_id: op_pair_def,
                        name: op_pair_name,
                        fields: vec![
                            HirVariantField {
                                name: fa,
                                ty: v_ty,
                                span: span(),
                            },
                            HirVariantField {
                                name: fb,
                                ty: v_ty,
                                span: span(),
                            },
                        ],
                        span: span(),
                    },
                    HirVariant {
                        def_id: op_empty_def,
                        name: op_empty_name,
                        fields: Vec::new(),
                        span: span(),
                    },
                ],
            }),
            span: span(),
        };

        let struct_bag = HirItem {
            annotations: public_ann(&mut interner),
            id: ids.hir(),
            def_id: bag_def,
            kind: HirItemKind::Struct(HirStruct {
                name: bag_name,
                type_params: Vec::new(),
                fields: vec![
                    hir_field(&ids, label, str_ty, None),
                    hir_field(&ids, items, list_u32_ty, Some(FieldModifier::Mut)),
                ],
                methods: Vec::new(),
                implements: Vec::new(),
            }),
            span: span(),
        };

        let struct_shared = HirItem {
            annotations: public_ann(&mut interner),
            id: ids.hir(),
            def_id: shared_def,
            kind: HirItemKind::Struct(HirStruct {
                name: shared_name,
                type_params: Vec::new(),
                fields: vec![hir_field(&ids, val, u32_ty, Some(FieldModifier::Mut))],
                methods: Vec::new(),
                implements: Vec::new(),
            }),
            span: span(),
        };

        // fn id_v(V x) -> u32 { return x.f0 }
        let id_v_def = ids.def();
        let id_v_name = interner.intern("id_v");
        let p_x = ids.def();
        let x_sym = interner.intern("x");
        let fn_id_v = func_item(
            &ids,
            &mut interner,
            id_v_def,
            id_v_name,
            vec![param(p_x, x_sym, v_ty)],
            Some(u32_ty),
            vec![ret_stmt(
                &ids,
                field_expr(&ids, path_expr(&ids, p_x, v_ty), f0, u32_ty),
            )],
            None,
            true,
        );

        // fn use_v_multi(V x) -> u32 {
        //     mut V t1 = V { f0: 0 }; mut V t2 = V { f0: 0 };
        //     t1 = x; t2 = x;
        //     let V a = x; let V b = x;
        //     mut V? slot = None; slot = x; slot = x;
        //     mut V | Pair u = x; u = x;
        //     return id_v(t1) + id_v(t2) + id_v(a) + id_v(b) + id_v(x) + id_v(x);
        // }
        let use_v_def = ids.def();
        let use_v_name = interner.intern("use_v_multi");
        let p_xv = ids.def();
        let t1 = ids.def();
        let t2 = ids.def();
        let la = ids.def();
        let lb = ids.def();
        let slot = ids.def();
        let lu = ids.def();
        let t1_sym = interner.intern("t1");
        let t2_sym = interner.intern("t2");
        let a_sym = interner.intern("a");
        let b_sym = interner.intern("b");
        let slot_sym = interner.intern("slot");
        let u_sym = interner.intern("u");
        let fn_ty_v_u32 = fn_sig_ty(&mut types, vec![v_ty], u32_ty);
        let zero_v = |ids: &Ids| {
            expr(
                ids,
                Some(v_ty),
                HirExpressionKind::Struct(v_def, vec![(f0, u32_lit(ids, u32_ty, 0))]),
            )
        };
        let mut sum_v = call_expr(
            &ids,
            path_expr(&ids, id_v_def, fn_ty_v_u32),
            vec![path_expr(&ids, t1, v_ty)],
            u32_ty,
        );
        for d in [t2, la, lb, p_xv, p_xv] {
            let rhs = call_expr(
                &ids,
                path_expr(&ids, id_v_def, fn_ty_v_u32),
                vec![path_expr(&ids, d, v_ty)],
                u32_ty,
            );
            sum_v = add_expr(&ids, sum_v, rhs, u32_ty);
        }
        let fn_use_v = func_item(
            &ids,
            &mut interner,
            use_v_def,
            use_v_name,
            vec![param(p_xv, x_sym, v_ty)],
            Some(u32_ty),
            vec![
                local_stmt(&ids, t1, t1_sym, v_ty, Some(zero_v(&ids)), true),
                local_stmt(&ids, t2, t2_sym, v_ty, Some(zero_v(&ids)), true),
                assign_stmt(&ids, path_expr(&ids, t1, v_ty), path_expr(&ids, p_xv, v_ty)),
                assign_stmt(&ids, path_expr(&ids, t2, v_ty), path_expr(&ids, p_xv, v_ty)),
                local_stmt(
                    &ids,
                    la,
                    a_sym,
                    v_ty,
                    Some(path_expr(&ids, p_xv, v_ty)),
                    false,
                ),
                local_stmt(
                    &ids,
                    lb,
                    b_sym,
                    v_ty,
                    Some(path_expr(&ids, p_xv, v_ty)),
                    false,
                ),
                local_stmt(
                    &ids,
                    slot,
                    slot_sym,
                    opt_v_ty,
                    Some(expr(
                        &ids,
                        Some(opt_v_ty),
                        HirExpressionKind::Literal(HirLiteral::Nil),
                    )),
                    true,
                ),
                assign_stmt(
                    &ids,
                    path_expr(&ids, slot, opt_v_ty),
                    path_expr(&ids, p_xv, v_ty),
                ),
                assign_stmt(
                    &ids,
                    path_expr(&ids, slot, opt_v_ty),
                    path_expr(&ids, p_xv, v_ty),
                ),
                local_stmt(
                    &ids,
                    lu,
                    u_sym,
                    v_or_pair_ty,
                    Some(path_expr(&ids, p_xv, v_ty)),
                    true,
                ),
                assign_stmt(
                    &ids,
                    path_expr(&ids, lu, v_or_pair_ty),
                    path_expr(&ids, p_xv, v_ty),
                ),
                ret_stmt(&ids, sum_v),
            ],
            None,
            true,
        );

        // fn use_op(Op o) -> u32
        let use_op_def = ids.def();
        let use_op_name = interner.intern("use_op");
        let p_o = ids.def();
        let o_sym = interner.intern("o");
        let pat_n = ids.def();
        let pat_a = ids.def();
        let pat_b = ids.def();
        let fn_use_op = func_item(
            &ids,
            &mut interner,
            use_op_def,
            use_op_name,
            vec![param(p_o, o_sym, op_ty)],
            Some(u32_ty),
            vec![ret_stmt(
                &ids,
                expr(
                    &ids,
                    Some(u32_ty),
                    HirExpressionKind::Match {
                        scrutinees: vec![path_expr(&ids, p_o, op_ty)],
                        arms: vec![
                            HirMatchArm {
                                patterns: vec![HirPattern::Variant(
                                    op_lit_def,
                                    vec![HirPattern::Binding(pat_n, fn_field)],
                                )],
                                body: path_expr(&ids, pat_n, u32_ty),
                                span: span(),
                            },
                            HirMatchArm {
                                patterns: vec![HirPattern::Variant(
                                    op_pair_def,
                                    vec![
                                        HirPattern::Binding(pat_a, fa),
                                        HirPattern::Binding(pat_b, fb),
                                    ],
                                )],
                                body: add_expr(
                                    &ids,
                                    field_expr(&ids, path_expr(&ids, pat_a, v_ty), f0, u32_ty),
                                    field_expr(&ids, path_expr(&ids, pat_b, v_ty), f0, u32_ty),
                                    u32_ty,
                                ),
                                span: span(),
                            },
                            HirMatchArm {
                                patterns: vec![HirPattern::Variant(op_empty_def, Vec::new())],
                                body: u32_lit(&ids, u32_ty, 0),
                                span: span(),
                            },
                        ],
                        exhaustive: true,
                    },
                ),
            )],
            None,
            true,
        );

        // fn use_op_twice(Op o) -> u32
        let use_op2_def = ids.def();
        let use_op2_name = interner.intern("use_op_twice");
        let p_o2 = ids.def();
        let ot1 = ids.def();
        let ot2 = ids.def();
        let ol1 = ids.def();
        let fn_ty_op_u32 = fn_sig_ty(&mut types, vec![op_ty], u32_ty);
        let empty_op = |ids: &Ids| path_expr(ids, op_empty_def, op_ty);
        let op_call1 = call_expr(
            &ids,
            path_expr(&ids, use_op_def, fn_ty_op_u32),
            vec![path_expr(&ids, ot1, op_ty)],
            u32_ty,
        );
        let op_call2 = call_expr(
            &ids,
            path_expr(&ids, use_op_def, fn_ty_op_u32),
            vec![path_expr(&ids, ot2, op_ty)],
            u32_ty,
        );
        let op_call3 = call_expr(
            &ids,
            path_expr(&ids, use_op_def, fn_ty_op_u32),
            vec![path_expr(&ids, ol1, op_ty)],
            u32_ty,
        );
        let op_sum = add_expr(&ids, op_call1, op_call2, u32_ty);
        let op_sum = add_expr(&ids, op_sum, op_call3, u32_ty);
        let fn_use_op2 = func_item(
            &ids,
            &mut interner,
            use_op2_def,
            use_op2_name,
            vec![param(p_o2, o_sym, op_ty)],
            Some(u32_ty),
            vec![
                local_stmt(&ids, ot1, t1_sym, op_ty, Some(empty_op(&ids)), true),
                local_stmt(&ids, ot2, t2_sym, op_ty, Some(empty_op(&ids)), true),
                assign_stmt(
                    &ids,
                    path_expr(&ids, ot1, op_ty),
                    path_expr(&ids, p_o2, op_ty),
                ),
                assign_stmt(
                    &ids,
                    path_expr(&ids, ot2, op_ty),
                    path_expr(&ids, p_o2, op_ty),
                ),
                local_stmt(
                    &ids,
                    ol1,
                    a_sym,
                    op_ty,
                    Some(path_expr(&ids, p_o2, op_ty)),
                    false,
                ),
                ret_stmt(&ids, op_sum),
            ],
            None,
            true,
        );

        // fn use_bag_twice(Bag b) -> u32
        let use_bag_def = ids.def();
        let use_bag_name = interner.intern("use_bag_twice");
        let p_b = ids.def();
        let bt1 = ids.def();
        let bt2 = ids.def();
        let b_sym = interner.intern("b");
        let empty_str_lit = interner.intern("");
        let empty_bag = |ids: &Ids| {
            expr(
                ids,
                Some(bag_ty),
                HirExpressionKind::Struct(
                    bag_def,
                    vec![
                        (
                            label,
                            expr(
                                ids,
                                Some(str_ty),
                                HirExpressionKind::Literal(HirLiteral::String(empty_str_lit)),
                            ),
                        ),
                        (
                            items,
                            expr(ids, Some(list_u32_ty), HirExpressionKind::Array(Vec::new())),
                        ),
                    ],
                ),
            )
        };
        let fn_use_bag = func_item(
            &ids,
            &mut interner,
            use_bag_def,
            use_bag_name,
            vec![param(p_b, b_sym, bag_ty)],
            Some(u32_ty),
            vec![
                local_stmt(&ids, bt1, t1_sym, bag_ty, Some(empty_bag(&ids)), true),
                local_stmt(&ids, bt2, t2_sym, bag_ty, Some(empty_bag(&ids)), true),
                assign_stmt(
                    &ids,
                    path_expr(&ids, bt1, bag_ty),
                    path_expr(&ids, p_b, bag_ty),
                ),
                assign_stmt(
                    &ids,
                    path_expr(&ids, bt2, bag_ty),
                    path_expr(&ids, p_b, bag_ty),
                ),
                ret_stmt(&ids, u32_lit(&ids, u32_ty, 1)),
            ],
            None,
            true,
        );

        // fn check_shared_aliasing() -> u32
        // Uses Option<SharedBox> so class_state wraps SharedBox.val in Rc<RefCell<u32>>.
        // Aliases `orig` into `a` and `b`, mutates `a.val = 42`, checks `b.val == 42`.
        // Then `let c = copy b`, mutates `c.val = 99`, returns `b.val + c.val` (42 + 99 = 141).
        let shared_fn_def = ids.def();
        let shared_fn_name = interner.intern("check_shared_aliasing");
        let s_orig = ids.def();
        let s_a = ids.def();
        let s_b = ids.def();
        let s_c = ids.def();
        let s_opt = ids.def();
        let orig_sym = interner.intern("orig");
        let c_sym = interner.intern("c");
        let fn_shared = func_item(
            &ids,
            &mut interner,
            shared_fn_def,
            shared_fn_name,
            Vec::new(),
            Some(u32_ty),
            vec![
                local_stmt(
                    &ids,
                    s_opt,
                    slot_sym,
                    opt_shared_ty,
                    Some(expr(
                        &ids,
                        Some(opt_shared_ty),
                        HirExpressionKind::Literal(HirLiteral::Nil),
                    )),
                    true,
                ),
                local_stmt(
                    &ids,
                    s_orig,
                    orig_sym,
                    shared_ty,
                    Some(expr(
                        &ids,
                        Some(shared_ty),
                        HirExpressionKind::Struct(
                            shared_def,
                            vec![(val, u32_lit(&ids, u32_ty, 1))],
                        ),
                    )),
                    true,
                ),
                local_stmt(
                    &ids,
                    s_a,
                    a_sym,
                    shared_ty,
                    Some(path_expr(&ids, s_orig, shared_ty)),
                    true,
                ),
                local_stmt(
                    &ids,
                    s_b,
                    b_sym,
                    shared_ty,
                    Some(path_expr(&ids, s_orig, shared_ty)),
                    true,
                ),
                assign_stmt(
                    &ids,
                    path_expr(&ids, s_opt, opt_shared_ty),
                    path_expr(&ids, s_orig, shared_ty),
                ),
                assign_stmt(
                    &ids,
                    field_expr(&ids, path_expr(&ids, s_a, shared_ty), val, u32_ty),
                    u32_lit(&ids, u32_ty, 42),
                ),
                local_stmt(
                    &ids,
                    s_c,
                    c_sym,
                    shared_ty,
                    Some(expr(
                        &ids,
                        Some(shared_ty),
                        HirExpressionKind::Marked {
                            marker: radix_hir::HirArgMarker::Copy,
                            expr: Box::new(path_expr(&ids, s_b, shared_ty)),
                        },
                    )),
                    true,
                ),
                assign_stmt(
                    &ids,
                    field_expr(&ids, path_expr(&ids, s_c, shared_ty), val, u32_ty),
                    u32_lit(&ids, u32_ty, 99),
                ),
                ret_stmt(
                    &ids,
                    add_expr(
                        &ids,
                        field_expr(&ids, path_expr(&ids, s_b, shared_ty), val, u32_ty),
                        field_expr(&ids, path_expr(&ids, s_c, shared_ty), val, u32_ty),
                        u32_ty,
                    ),
                ),
            ],
            None,
            true,
        );

        let hir = HirModule {
            items: vec![
                struct_v,
                struct_pair,
                enum_op,
                struct_bag,
                struct_shared,
                fn_id_v,
                fn_use_v,
                fn_use_op,
                fn_use_op2,
                fn_use_bag,
                fn_shared,
            ],
            entry: None,
            entry_annotations: Vec::new(),
            entry_args_name: None,
            entry_is_async: false,
        };

        let unit = make_unit("src/lib.fab", hir, types, interner, empty_resolver());
        let out = emit_loaded_unit(&unit, &EmitOptions::default()).expect("emit single-file unit");
        assert!(!out.code.contains("compile_error!"), "{}", out.code);

        let harness = format!(
            "{}\nfn main() {{\n    let v = V {{ f0: 7 }};\n    let op = Op::Pair {{ a: v.clone(), b: v.clone() }};\n    let bag = Bag {{ label: \"hi\".to_string(), items: vec![1, 2, 3] }};\n    let r_v = use_v_multi(v);\n    let r_op = use_op_twice(op);\n    let r_bag = use_bag_twice(bag);\n    let r_shared = check_shared_aliasing();\n    println!(\"{{r_v}} {{r_op}} {{r_bag}} {{r_shared}}\");\n}}\n",
            out.code
        );
        let stdout = compile_and_run_rust(&harness, "fer19_single");
        assert_eq!(stdout.trim(), "42 42 1 141");
    }

    #[test]
    fn loaded_provider_infers_private_borrows_but_keeps_public_owned() {
        use radix_hir_fhir::loaded::{LoadedProvider, LoadedProviderEntry, ProviderMetadata};

        let ids = Ids::new(radix_types::USER_DEF_ID_BASE + 1000);
        let mut interner = Interner::new();
        let mut types = TypeTable::new();
        let byte = types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::U8));
        let bytes = types.intern(Type::Array(byte));
        let private_def = ids.def();
        let private_name = interner.intern("inspect_bytes");
        let public_name = interner.intern("public_bytes");
        let caller_name = interner.intern("call_inspect");
        let arg_name = interner.intern("data");
        let private_arg = ids.def();
        let public_arg = ids.def();
        let caller_arg = ids.def();
        let private = func_item(
            &ids,
            &mut interner,
            private_def,
            private_name,
            vec![param(private_arg, arg_name, bytes)],
            None,
            vec![],
            None,
            false,
        );
        let public = func_item(
            &ids,
            &mut interner,
            ids.def(),
            public_name,
            vec![param(public_arg, arg_name, bytes)],
            None,
            vec![],
            None,
            true,
        );
        let int_ty = types.primitive(Primitive::Int);
        let sig = fn_sig_ty(&mut types, vec![bytes], int_ty);
        let call = call_expr(
            &ids,
            path_expr(&ids, private_def, sig),
            vec![path_expr(&ids, caller_arg, bytes)],
            types.primitive(Primitive::Int),
        );
        let statement = HirStatement {
            id: ids.hir(),
            kind: HirStatementKind::Expr(call),
            span: span(),
        };
        let caller = func_item(
            &ids,
            &mut interner,
            ids.def(),
            caller_name,
            vec![param(caller_arg, arg_name, bytes)],
            None,
            vec![statement],
            None,
            true,
        );
        let module = |items| HirModule {
            items,
            entry: None,
            entry_annotations: vec![],
            entry_args_name: None,
            entry_is_async: false,
        };
        let provider = LoadedProvider {
            artifact: ProviderMetadata {
                conversation_constructor: None,
                hir: module(vec![private, public, caller]),
                resolver: empty_resolver(),
            },
            types,
            interner,
            tensor_edge_policies: Default::default(),
            shape_obligations: Default::default(),
            radix_lanes: vec![],
            kernel_eligibility: Default::default(),
            nested: BTreeMap::new(),
            local_constant_facts: vec![],
        };
        let mut interner = Interner::new();
        let path = interner.intern("pkg:provider");
        let name = interner.intern("provider");
        let ns = ids.def();
        let import = HirItem {
            annotations: vec![],
            id: ids.hir(),
            def_id: ids.def(),
            span: span(),
            kind: HirItemKind::Import(HirImport {
                path,
                visibility: Visibility::Private,
                items: vec![HirImportItem {
                    def_id: ns,
                    name,
                    alias: None,
                }],
                selective: false,
                target: None,
            }),
        };
        let mut resolver = empty_resolver();
        resolver.module_bindings.push((ns, name));
        resolver.used_namespaces.push(name);
        resolver.namespace_exports.push((name, vec![]));
        resolver.file_interfaces.push((
            name,
            FileInterfaceSnapshot {
                eligibility_contracts: vec![],
                device_contracts: vec![],
                exports: vec![],
                unavailable: vec![],
                const_values: vec![],
                const_members: vec![],
                canonical_exports: vec![],
                tensor_edge_policy_requirements: vec![],
                field_walk_templates: vec![],
                air_callables: vec![],
                identity: None,
                shader_contract_roles: vec![],
                module_deprecation: None,
                deprecated: vec![],
                deprecated_members: vec![],
            },
        ));
        let mut unit = make_unit(
            "src/main.fab",
            module(vec![import]),
            TypeTable::new(),
            interner,
            resolver,
        );
        unit.provider_units.insert(
            "pkg:provider".into(),
            LoadedProviderEntry::Unit(Box::new(provider)),
        );
        let code = emit_loaded_unit(&unit, &EmitOptions::default())
            .expect("emit loaded provider")
            .code;
        assert!(
            code.contains("fn inspect_bytes(p_data: &[u8])")
                || code.contains("fn inspect_bytes(p_data: &Vec<u8>)"),
            "{code}"
        );
        assert!(code.contains("fn public_bytes(p_data: Vec<u8>)"), "{code}");
        assert!(code.contains("inspect_bytes(&p_data)"), "{code}");
        assert!(!code.contains("p_data.clone()"), "{code}");
    }

    #[test]
    fn package_emits_nested_carried_providers_once_and_rewrites_imports() {
        use radix_hir_fhir::emitter_package::EmitterProvider;
        use radix_hir_fhir::loaded::{LoadedProvider, LoadedProviderEntry, ProviderMetadata};

        fn module(items: Vec<HirItem>) -> HirModule {
            HirModule {
                items,
                entry: None,
                entry_annotations: Vec::new(),
                entry_args_name: None,
                entry_is_async: false,
            }
        }
        fn provider(
            hir: HirModule,
            interner: Interner,
            types: TypeTable,
            resolver: ResolverSnapshot,
        ) -> LoadedProvider {
            LoadedProvider {
                artifact: ProviderMetadata {
                    conversation_constructor: None,
                    hir,
                    resolver,
                },
                types,
                interner,
                tensor_edge_policies: Default::default(),
                shape_obligations: Default::default(),
                radix_lanes: Vec::new(),
                kernel_eligibility: Default::default(),
                nested: BTreeMap::new(),
                local_constant_facts: Vec::new(),
            }
        }
        fn leaf(name: &str) -> LoadedProvider {
            let ids = Ids::new(100);
            let mut interner = Interner::new();
            let symbol = interner.intern(name);
            let item = func_item(
                &ids,
                &mut interner,
                ids.def(),
                symbol,
                vec![],
                None,
                vec![],
                None,
                true,
            );
            provider(
                module(vec![item]),
                interner,
                TypeTable::new(),
                empty_resolver(),
            )
        }

        let ids = Ids::new(1);
        let mut interner = Interner::new();
        let path = interner.intern("norma:json/solve");
        let alias = interner.intern("parser");
        let target = interner.intern("nested_marker");
        let ns_def = ids.def();
        let import = HirItem {
            annotations: vec![],
            id: ids.hir(),
            def_id: ids.def(),
            span: span(),
            kind: HirItemKind::Import(HirImport {
                path,
                visibility: Visibility::Private,
                items: vec![HirImportItem {
                    def_id: ns_def,
                    name: alias,
                    alias: None,
                }],
                selective: false,
                target: None,
            }),
        };
        let types = TypeTable::new();
        let unit_ty = types.primitive(Primitive::Int);
        let call = call_expr(
            &ids,
            field_expr(&ids, path_expr(&ids, ns_def, unit_ty), target, unit_ty),
            vec![],
            unit_ty,
        );
        let name = interner.intern("invoke_nested");
        let item = func_item(
            &ids,
            &mut interner,
            ids.def(),
            name,
            vec![],
            None,
            vec![],
            Some(call),
            true,
        );
        let mut resolver = empty_resolver();
        resolver.module_bindings.push((ns_def, alias));
        resolver.used_namespaces.push(alias);
        resolver.namespace_exports.push((alias, vec![target]));
        let mut root = provider(module(vec![import, item]), interner, types, resolver);
        root.nested.insert(
            "norma:json/solve".into(),
            LoadedProviderEntry::Unit(Box::new(leaf("nested_marker"))),
        );
        root.nested.insert(
            "other:json/solve".into(),
            LoadedProviderEntry::Unit(Box::new(leaf("duplicate_marker"))),
        );
        root.nested.insert(
            "norma:json/pretty-print".into(),
            LoadedProviderEntry::Unit(Box::new(leaf("hyphen_marker"))),
        );
        let mut unit = make_unit(
            "src/lib.fab",
            module(vec![]),
            TypeTable::new(),
            Interner::new(),
            empty_resolver(),
        );
        unit.provider_units.insert(
            "norma:root".into(),
            LoadedProviderEntry::Unit(Box::new(root)),
        );
        let pkg = EmitterPackage {
            version: 1,
            manifest: Some(
                "[package]\nname = \"pkg\"\nversion = \"0.1.0\"\n\n[build]\nkind = \"lib\"\n"
                    .into(),
            ),
            entry: None,
            modules: vec![EmitterModule {
                source: "src/lib.fab".into(),
                segments: vec!["app".into()],
                document: "lib.fab".into(),
                imports: vec![],
                providers: vec![EmitterProvider {
                    binding: "root".into(),
                    selective: false,
                    provider: "norma".into(),
                    module: vec!["root".into()],
                    visibility: "private".into(),
                }],
                module_digest: None,
                kind: "module".into(),
                owner: None,
                unit_id: None,
            }],
            device: None,
            test_focus: None,
        };
        let out =
            emit_emitter_package(&pkg, vec![unit], &EmitOptions::default()).expect("emit package");
        assert_eq!(
            out.code.matches("pub mod json {").count(),
            1,
            "{}",
            out.code
        );
        assert_eq!(
            out.code.matches("pub mod solve {").count(),
            1,
            "{}",
            out.code
        );
        assert!(out.code.contains("pub mod pretty_print {"), "{}", out.code);
        assert!(out.code.contains("fn nested_marker"), "{}", out.code);
        assert!(out.code.contains("fn hyphen_marker"), "{}", out.code);
        assert!(!out.code.contains("duplicate_marker"), "{}", out.code);
        assert!(
            out.code.contains("crate::json::solve::nested_marker"),
            "{}",
            out.code
        );
        assert!(!out.code.contains("crate::parser::"), "{}", out.code);
    }

    #[test]
    fn multi_read_cross_module_package_compiles_and_runs() {
        let mut t_int = Interner::new();
        let mut t_types = TypeTable::new();
        let t_ids = Ids::new(100);
        let t_u32 = t_types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::U32));
        let t_v_def = t_ids.def();
        let t_v_name = t_int.intern("V");
        let t_f0 = t_int.intern("f0");
        let t_op_def = t_ids.def();
        let t_op_name = t_int.intern("Op");
        let t_op_lit_def = t_ids.def();
        let t_op_lit = t_int.intern("Lit");
        let t_op_empty_def = t_ids.def();
        let t_op_empty = t_int.intern("Empty");
        let t_n = t_int.intern("n");
        let t_hir = HirModule {
            items: vec![
                HirItem {
                    annotations: public_ann(&mut t_int),
                    id: t_ids.hir(),
                    def_id: t_v_def,
                    kind: HirItemKind::Struct(HirStruct {
                        name: t_v_name,
                        type_params: Vec::new(),
                        fields: vec![hir_field(&t_ids, t_f0, t_u32, None)],
                        methods: Vec::new(),
                        implements: Vec::new(),
                    }),
                    span: span(),
                },
                HirItem {
                    annotations: public_ann(&mut t_int),
                    id: t_ids.hir(),
                    def_id: t_op_def,
                    kind: HirItemKind::Enum(HirEnum {
                        name: t_op_name,
                        type_params: Vec::new(),
                        commune_fields: Vec::new(),
                        variants: vec![
                            HirVariant {
                                def_id: t_op_lit_def,
                                name: t_op_lit,
                                fields: vec![HirVariantField {
                                    name: t_n,
                                    ty: t_u32,
                                    span: span(),
                                }],
                                span: span(),
                            },
                            HirVariant {
                                def_id: t_op_empty_def,
                                name: t_op_empty,
                                fields: Vec::new(),
                                span: span(),
                            },
                        ],
                    }),
                    span: span(),
                },
            ],
            entry: None,
            entry_annotations: Vec::new(),
            entry_args_name: None,
            entry_is_async: false,
        };
        let types_unit = make_unit("src/types.fab", t_hir, t_types, t_int, empty_resolver());

        let mut c_int = Interner::new();
        let mut c_types = TypeTable::new();
        let c_ids = Ids::new(500);
        let c_u32 = c_types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::U32));
        let c_ns_def = c_ids.def();
        let c_ns_sym = c_int.intern("t");
        let c_imp_path = c_int.intern("pkg:types");
        let c_v_def = c_ids.def();
        let c_v_name = c_int.intern("V");
        let c_f0 = c_int.intern("f0");
        let c_v_ty = c_types.intern(Type::Struct(c_v_def));
        let c_opt_v_ty = c_types.option(c_v_ty);
        let c_op_def = c_ids.def();
        let c_op_name = c_int.intern("Op");
        let c_op_empty_def = c_ids.def();
        let c_op_empty = c_int.intern("Empty");
        let c_op_ty = c_types.intern(Type::Enum(c_op_def));
        let c_imp = HirItem {
            annotations: Vec::new(),
            id: c_ids.hir(),
            def_id: c_ids.def(),
            kind: HirItemKind::Import(HirImport {
                path: c_imp_path,
                visibility: Visibility::Private,
                items: vec![HirImportItem {
                    def_id: c_ns_def,
                    name: c_ns_sym,
                    alias: None,
                }],
                selective: false,
                target: None,
            }),
            span: span(),
        };
        let c_use_fn_def = c_ids.def();
        let c_use_fn_name = c_int.intern("use_cross_module");
        let c_px = c_ids.def();
        let c_po = c_ids.def();
        let c_t1 = c_ids.def();
        let c_t2 = c_ids.def();
        let c_slot = c_ids.def();
        let c_ot1 = c_ids.def();
        let c_ot2 = c_ids.def();
        let c_x_sym = c_int.intern("x");
        let c_o_sym = c_int.intern("o");
        let c_t1_sym = c_int.intern("t1");
        let c_t2_sym = c_int.intern("t2");
        let c_slot_sym = c_int.intern("slot");
        let c_ot1_sym = c_int.intern("ot1");
        let c_ot2_sym = c_int.intern("ot2");
        let c_zero_v = |ids: &Ids| {
            expr(
                ids,
                Some(c_v_ty),
                HirExpressionKind::Struct(c_v_def, vec![(c_f0, u32_lit(ids, c_u32, 0))]),
            )
        };
        let c_use_fn = func_item(
            &c_ids,
            &mut c_int,
            c_use_fn_def,
            c_use_fn_name,
            vec![param(c_px, c_x_sym, c_v_ty), param(c_po, c_o_sym, c_op_ty)],
            Some(c_u32),
            vec![
                local_stmt(&c_ids, c_t1, c_t1_sym, c_v_ty, Some(c_zero_v(&c_ids)), true),
                local_stmt(&c_ids, c_t2, c_t2_sym, c_v_ty, Some(c_zero_v(&c_ids)), true),
                assign_stmt(
                    &c_ids,
                    path_expr(&c_ids, c_t1, c_v_ty),
                    path_expr(&c_ids, c_px, c_v_ty),
                ),
                assign_stmt(
                    &c_ids,
                    path_expr(&c_ids, c_t2, c_v_ty),
                    path_expr(&c_ids, c_px, c_v_ty),
                ),
                local_stmt(
                    &c_ids,
                    c_slot,
                    c_slot_sym,
                    c_opt_v_ty,
                    Some(expr(
                        &c_ids,
                        Some(c_opt_v_ty),
                        HirExpressionKind::Literal(HirLiteral::Nil),
                    )),
                    true,
                ),
                assign_stmt(
                    &c_ids,
                    path_expr(&c_ids, c_slot, c_opt_v_ty),
                    path_expr(&c_ids, c_px, c_v_ty),
                ),
                assign_stmt(
                    &c_ids,
                    path_expr(&c_ids, c_slot, c_opt_v_ty),
                    path_expr(&c_ids, c_px, c_v_ty),
                ),
                local_stmt(
                    &c_ids,
                    c_ot1,
                    c_ot1_sym,
                    c_op_ty,
                    Some(path_expr(&c_ids, c_op_empty_def, c_op_ty)),
                    true,
                ),
                local_stmt(
                    &c_ids,
                    c_ot2,
                    c_ot2_sym,
                    c_op_ty,
                    Some(path_expr(&c_ids, c_op_empty_def, c_op_ty)),
                    true,
                ),
                assign_stmt(
                    &c_ids,
                    path_expr(&c_ids, c_ot1, c_op_ty),
                    path_expr(&c_ids, c_po, c_op_ty),
                ),
                assign_stmt(
                    &c_ids,
                    path_expr(&c_ids, c_ot2, c_op_ty),
                    path_expr(&c_ids, c_po, c_op_ty),
                ),
                ret_stmt(
                    &c_ids,
                    add_expr(
                        &c_ids,
                        field_expr(&c_ids, path_expr(&c_ids, c_t1, c_v_ty), c_f0, c_u32),
                        field_expr(&c_ids, path_expr(&c_ids, c_t2, c_v_ty), c_f0, c_u32),
                        c_u32,
                    ),
                ),
            ],
            None,
            true,
        );
        let c_hir = HirModule {
            items: vec![c_imp, c_use_fn],
            entry: None,
            entry_annotations: Vec::new(),
            entry_args_name: None,
            entry_is_async: false,
        };
        let mut c_resolver = empty_resolver();
        c_resolver.module_bindings.push((c_ns_def, c_ns_sym));
        c_resolver.used_namespaces.push(c_ns_sym);
        c_resolver
            .namespace_exports
            .push((c_ns_sym, vec![c_v_name, c_op_name, c_op_empty]));
        c_resolver.file_interfaces.push((
            c_ns_sym,
            FileInterfaceSnapshot {
                eligibility_contracts: Vec::new(),
                device_contracts: Vec::new(),
                exports: vec![
                    (
                        c_v_name,
                        FileExportSnapshot::Type {
                            ty: c_v_ty,
                            def_id: Some(c_v_def),
                        },
                    ),
                    (
                        c_op_name,
                        FileExportSnapshot::Enum {
                            def_id: c_op_def,
                            ty: c_op_ty,
                            variants: vec![EnumVariantSnapshot {
                                def_id: c_op_empty_def,
                                name: c_op_empty,
                                fields: Vec::new(),
                                payload_unresolved: false,
                            }],
                            shared_fields: Vec::new(),
                        },
                    ),
                ],
                unavailable: Vec::new(),
                const_values: Vec::new(),
                const_members: Vec::new(),
                canonical_exports: Vec::new(),
                tensor_edge_policy_requirements: Vec::new(),
                field_walk_templates: Vec::new(),
                air_callables: Vec::new(),
                identity: None,
                shader_contract_roles: Vec::new(),
                module_deprecation: None,
                deprecated: Vec::new(),
                deprecated_members: Vec::new(),
            },
        ));
        let consumer_unit = make_unit("src/consumer.fab", c_hir, c_types, c_int, c_resolver);

        let pkg = EmitterPackage {
            version: 1,
            manifest: Some(
                "[package]\nname = \"pkg\"\nversion = \"0.1.0\"\n\n[build]\nkind = \"lib\"\n"
                    .to_owned(),
            ),
            entry: None,
            modules: vec![
                EmitterModule {
                    source: "src/types.fab".to_owned(),
                    segments: vec!["types".to_owned()],
                    document: "types.fab".to_owned(),
                    imports: Vec::new(),
                    providers: Vec::new(),
                    module_digest: None,
                    kind: "module".to_owned(),
                    owner: None,
                    unit_id: None,
                },
                EmitterModule {
                    source: "src/consumer.fab".to_owned(),
                    segments: vec!["consumer".to_owned()],
                    document: "consumer.fab".to_owned(),
                    imports: vec![EmitterImport {
                        binding: "t".to_owned(),
                        source: "src/types.fab".to_owned(),
                    }],
                    providers: Vec::new(),
                    module_digest: None,
                    kind: "module".to_owned(),
                    owner: None,
                    unit_id: None,
                },
            ],
            device: None,
            test_focus: None,
        };

        let out = emit_emitter_package(
            &pkg,
            vec![types_unit, consumer_unit],
            &EmitOptions::default(),
        )
        .expect("emit multi-module package");
        assert!(!out.code.contains("compile_error!"), "{}", out.code);

        let harness = format!(
            "{}\nfn main() {{\n    let v = types::V {{ f0: 21 }};\n    let op = types::Op::Lit {{ n: 5 }};\n    let r = consumer::use_cross_module(v, op);\n    println!(\"{{r}}\");\n}}\n",
            out.code
        );
        let stdout = compile_and_run_rust(&harness, "fer19_multi");
        assert_eq!(stdout.trim(), "42");
    }
}

#[test]
fn u64_exact_int_mul_add_sub_store_without_e0308_and_trap_on_overflow() {
    let source = r#"+++ toml
locale = "en"

+++ faber
import from "norma:console"

fn mul_24_u64(u64 x) → u64 {
    mut u64 r ← 0
    r ← 24 * x
    return r
}

fn mul_24_via_wrapping_u64(u64 x) → u64 {
    let u64 t ← (x ↦ wrapping<u64>) + 1
    mut u64 r ← 0
    r ← 24 * t
    return r
}

fn mul_24_u32(u64 x) → u32 {
    mut u32 r ← 0
    r ← 24 * x
    return r
}

fn mul_pair_u64(u64 a, u64 b) → u64 {
    mut u64 r ← 0
    r ← a * b
    return r
}

fn add_pair_u64(u64 a, u64 b) → u64 {
    mut u64 r ← 0
    r ← a + b
    return r
}

fn sub_pair_u64(u64 a, u64 b) → u64 {
    mut u64 r ← 0
    r ← a - b
    return r
}

fn add_pair_u32(u64 a, u64 b) → u32 {
    mut u32 r ← 0
    r ← a + b
    return r
}

fn sub_pair_u32(u64 a, u64 b) → u32 {
    mut u32 r ← 0
    r ← a - b
    return r
}

fn mul_24_sat_u64(u64 x) → saturating<u64> {
    mut saturating<u64> r ← 0
    r ← 24 * x
    return r
}

fn mul_pair_sat_u64(u64 a, u64 b) → saturating<u64> {
    return (a * b) ↦ saturating<u64>
}

fn mul_pair_sat_u128(u64 a, u64 b) → saturating<u128> {
    return (a * b) ↦ saturating<u128>
}

fn mul_pair_to_u128_conv(u64 a, u64 b) → u128 {
    return (a * b) ↦ u128 ⊥ 0
}

main args argv {
    let string mode ← when argv.length() ≻ 0 then argv[0] else "ok"
    let u64 max_u64 ← 18446744073709551615
    if mode ≡ "ok" {
        console.out ⇇ "§\n"(mul_24_u64(5))
        console.out ⇇ "§\n"(mul_24_via_wrapping_u64(4))
        console.out ⇇ "§\n"(mul_24_u32(10))
        console.out ⇇ "§\n"(mul_pair_u64(6, 7))
        console.out ⇇ "§\n"(add_pair_u64(100, 23))
        console.out ⇇ "§\n"(sub_pair_u64(100, 23))
        console.out ⇇ "§\n"(add_pair_u32(20, 22))
        console.out ⇇ "§\n"(sub_pair_u32(50, 8))
        console.out ⇇ "§\n"(mul_24_sat_u64(max_u64))
        console.out ⇇ "§\n"(mul_pair_sat_u64(max_u64, max_u64))
        console.out ⇇ "§\n"(mul_pair_sat_u128(max_u64, max_u64))
        console.out ⇇ "§\n"(mul_pair_to_u128_conv(max_u64, max_u64))
    } elif mode ≡ "overflow_mul24_u64" {
        console.out ⇇ "§\n"(mul_24_u64(max_u64))
    } elif mode ≡ "overflow_mul_pair_gt_i128" {
        console.out ⇇ "§\n"(mul_pair_u64(max_u64, max_u64))
    } elif mode ≡ "overflow_mul24_u32" {
        console.out ⇇ "§\n"(mul_24_u32(200000000))
    } elif mode ≡ "overflow_add_u64" {
        console.out ⇇ "§\n"(add_pair_u64(max_u64, 1))
    } elif mode ≡ "underflow_sub_u64" {
        console.out ⇇ "§\n"(sub_pair_u64(1, 2))
    } elif mode ≡ "overflow_add_u32" {
        console.out ⇇ "§\n"(add_pair_u32(4294967295, 1))
    } elif mode ≡ "underflow_sub_u32" {
        console.out ⇇ "§\n"(sub_pair_u32(0, 1))
    }
}
"#;
    let Some(hir) = prepare_hir(source) else {
        return;
    };
    let emitted = emit_rust_document(&hir).expect("emit Rust for issue-25 exact_int u64 cases");
    assert!(
        emitted
            .code
            .contains("faber::exact::store::<u64>(faber::exact::mul_wide(24_i128, ("),
        "expected mul_wide into exact::store::<u64>:\n{}",
        emitted.code
    );
    assert!(
        !emitted.code.contains("as u128) * ("),
        "must not emit raw u128 product into exact::store::<u64>:\n{}",
        emitted.code
    );

    let dir = tempfile::tempdir().expect("tempdir for issue-25 build");
    let bin_path = dir.path().join("issue25-bin");
    let built = faber_emit_rust::build::build_rust_document(&hir).expect("build issue-25 binary");
    std::fs::write(&bin_path, &built.bytes).expect("write built binary");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&bin_path, std::fs::Permissions::from_mode(0o755))
            .expect("chmod built binary");
    }

    let ok_run = Command::new(&bin_path)
        .arg("ok")
        .output()
        .expect("run issue-25 binary (ok)");
    assert!(
        ok_run.status.success(),
        "ok run failed ({}): {}",
        ok_run.status,
        String::from_utf8_lossy(&ok_run.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&ok_run.stdout),
        concat!(
            "120\n",
            "120\n",
            "240\n",
            "42\n",
            "123\n",
            "77\n",
            "42\n",
            "42\n",
            "18446744073709551615\n",
            "18446744073709551615\n",
            "340282366920938463426481119284349108225\n",
            "340282366920938463426481119284349108225\n",
        )
    );

    let trap_cases = [
        (
            "overflow_mul24_u64",
            "442721857769029238760 does not fit in `u64`",
        ),
        (
            "overflow_mul_pair_gt_i128",
            "340282366920938463426481119284349108225 does not fit in `u64`",
        ),
        ("overflow_mul24_u32", "4800000000 does not fit in `u32`"),
        (
            "overflow_add_u64",
            "18446744073709551616 does not fit in `u64`",
        ),
        ("underflow_sub_u64", "-1 does not fit in `u64`"),
        ("overflow_add_u32", "4294967296 does not fit in `u32`"),
        ("underflow_sub_u32", "-1 does not fit in `u32`"),
    ];
    for (mode, expected) in trap_cases {
        let run = Command::new(&bin_path)
            .arg(mode)
            .output()
            .expect("run issue-25 trap case");
        assert!(
            !run.status.success(),
            "mode {mode} unexpectedly succeeded with stdout={}",
            String::from_utf8_lossy(&run.stdout)
        );
        let stderr = String::from_utf8_lossy(&run.stderr);
        assert!(
            stderr.contains(expected),
            "mode {mode} stderr missing {expected:?}: {stderr}"
        );
    }
}

#[test]
fn string_to_bytes_preserves_reused_strings_and_temporary_ownership() {
    let Some(hir) = prepare_hir(
        r#"+++ toml
locale = "en"

+++ faber
fn keep(string input) → string {
    let list<b8> raw ← input ↦ list<b8>
    assert (raw ↦ string ⊥ "") ≡ "hé"
    return input
}
main {
    let string text ← "hé"
    let list<b8> raw ← text ↦ list<b8>
    let list<b8> temp ← "hi"() ↦ list<b8>
    assert (raw ↦ string ⊥ "") ≡ "hé"
    assert (temp ↦ string ⊥ "") ≡ "hi"
    assert text ≡ "hé"
    assert keep(text) ≡ "hé"
}
"#,
    ) else {
        return;
    };
    let emitted = emit_rust_document(&hir).expect("emit Rust");
    assert!(
        emitted.code.contains("p_input.as_bytes().to_vec()"),
        "{}",
        emitted.code
    );
    assert!(
        emitted.code.contains("l_text.as_bytes().to_vec()"),
        "{}",
        emitted.code
    );
    assert!(
        emitted.code.contains("\"hi\".to_owned().into_bytes()"),
        "{}",
        emitted.code
    );

    let built = faber_emit_rust::build::build_rust_document(&hir).expect("build emitted Rust");
    let dir = tempfile::tempdir().expect("tempdir for binary");
    let bin_path = dir.path().join("string-to-bytes");
    std::fs::write(&bin_path, &built.bytes).expect("write binary");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&bin_path, std::fs::Permissions::from_mode(0o755))
            .expect("chmod binary");
    }
    let output = Command::new(&bin_path).output().expect("run binary");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn entryless_library_borrows_private_inputs_and_preserves_exports() {
    let Some(hir) = prepare_hir(
        r#"+++ toml
locale = "en"
+++ faber
fn at(list<b8> bytes, signed i) → b8 { return bytes[i] }
fn contains_id(map<signed, bool> ids, signed i) → bool { return ids.has(i) }
@ public
fn read(list<b8> bytes, map<signed, bool> ids) → b8 {
    if contains_id(ids, 0) then return at(bytes, 0)
    return at(bytes, 1)
}
"#,
    ) else {
        return;
    };
    let dir = tempfile::tempdir().unwrap();
    let body = faber_emit_rust::select_hir_section(&hir).unwrap();
    std::fs::write(
        dir.path().join("probe.fab"),
        format!("+++ sexp hir\n{body}"),
    )
    .unwrap();
    let package = serde_json::json!({
        "version": 1,
        "manifest": "[package]\nname = \"probe\"\nversion = \"0.1.0\"\n[build]\nkind = \"lib\"\n",
        "entry": null,
        "modules": [
            {"source": "src/probe.fab", "segments": ["probe"], "document": "probe.fab", "imports": [], "providers": []}
        ],
        "device": null
    });
    std::fs::write(dir.path().join("package.json"), package.to_string()).unwrap();
    let code = emit_rust_package_dir(dir.path()).unwrap().code;
    for expected in [
        "fn at(p_bytes: &[u8]",
        "fn contains_id(p_ids: &std::collections::HashMap",
        "pub fn read(p_bytes: Vec<u8>, p_ids: std::collections::HashMap",
        "at(&p_bytes,",
        "contains_id(&p_ids,",
    ] {
        assert!(code.contains(expected), "missing {expected} in {code}");
    }
}

#[test]
fn inferred_borrow_snapshots_a_field_before_owner_mutation() {
    let Some(code) = emit_from_faber(
        r#"+++ toml
locale = "en"
+++ faber
fn inspect(list<signed> xs, signed delta) → signed {
    return xs[0] + delta
}
class Counter {
    mut list<signed> values
    fn change() → signed {
        self.values[0] ← 20
        return 1
    }
    fn read() → signed {
        return inspect(self.values, self.change())
    }
    fn stable() → signed {
        return inspect(self.values, 1)
    }
}
main {
    mut _ c ← Counter { values ← [5] }
    let signed ? ← c.read()
    let signed ? ← c.stable()
}
"#,
    ) else {
        return;
    };
    assert!(
        code.contains("inspect(&self.values.clone(), self.change())"),
        "{code}"
    );
    assert!(code.contains("inspect(&self.values, "), "{code}");
}

#[test]
fn indexed_record_borrow_checks_the_index_and_snapshots_before_list_mutation() {
    let Some(code) = emit_from_faber(
        r#"+++ toml
locale = "en"
+++ faber
class Row {
    let signed value
}
fn read(ref Row row) → signed { return row.value }
fn fetch(list<Row> rows, signed idx) → signed {
    return read(rows[idx])
}
fn append_row(Row row, mut list<Row> rows) {
    rows.append(Row { value ← row.value })
}
fn duplicate(mut list<Row> rows) {
    append_row(rows[0], mut rows)
}
main {}
"#,
    ) else {
        return;
    };
    let read = code
        .lines()
        .find(|line| line.trim_start().starts_with("read("))
        .unwrap();
    assert!(
        read.contains(".get(p_idx as usize)") && read.contains("ListaIndex"),
        "{read}"
    );
    assert!(!read.contains("clone"), "{read}");
    let write = code
        .lines()
        .find(|line| line.trim_start().starts_with("append_row("))
        .unwrap();
    assert!(
        write.contains(".cloned()") && write.contains("&mut (*p_rows)"),
        "{write}"
    );
}

#[test]
fn integer_extrema_compare_exact_arithmetic_before_store() {
    let source = r#"+++ toml
locale = "en"
+++ faber
import from "norma:console"
fn maximum(signed a, signed b) → signed { return a ⊔ (b + 1) }
fn minimum(signed a, signed b) → signed { return a ⊓ (b + 1) }
fn sat_max(saturating<i64> a, signed b) → saturating<i64> { return a ⊔ (b + 1) }
main {
    console.out ⇇ "§\n"(sat_max(0, 9223372036854775807))
    console.out ⇇ "§ §\n"(maximum(-5, -3), minimum(-5, -3))
    console.out ⇇ "§\n"(minimum(0, 9223372036854775807))
    console.out ⇇ "§\n"(maximum(0, 9223372036854775807))
}
"#;
    let hir = prepare_hir(source).expect("faber is required for this regression");
    let built = faber_emit_rust::build::build_rust_document(&hir).expect("compile emitted Rust");
    let dir = tempfile::tempdir().unwrap();
    let bin = dir.path().join("case");
    std::fs::write(&bin, built.bytes).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).unwrap();
    }
    let output = Command::new(bin).output().unwrap();
    assert!(!output.status.success(), "overflow must trap");
    assert_eq!(
        String::from_utf8_lossy(&output.stdout),
        "9223372036854775807\n-2 -5\n0\n"
    );
}

#[test]
fn membership_borrows_converted_values() {
    let source = r#"+++ toml
locale = "en"
+++ faber
fn probe(list<signed> raw, list<signed> values, u8 b) → bool {
    let bool a ← raw.length() ∈ 0 … 10
    let bool c ← raw.length() ∉ 0 … 10
    let bool d ← ((b ↦ u8) ↦ signed) ∈ values
    let bool e ← ((b ↦ u8) ↦ signed) ∉ values
    return a and c and d and e
}
"#;
    let Some(code) = emit_from_faber(source) else {
        return;
    };
    assert_eq!(
        code.matches(".continet(&((*p_raw).len() as i64))").count(),
        2,
        "{code}"
    );
    assert_eq!(
        code.matches(".contains(&(p_b as u8 as i64))").count(),
        2,
        "{code}"
    );
    assert_eq!(code.matches("as u8").count(), 2, "{code}");
}
