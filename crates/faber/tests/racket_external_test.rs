//! End-to-end Racket behavior through external discovery and validated HIR/MIR.
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

fn full_faber() -> std::path::PathBuf {
    std::env::var_os("FABER_FULL_BIN").map_or_else(
        || {
            std::path::PathBuf::from(env!("CARGO_BIN_EXE_faber-bare"))
                .with_file_name(format!("faber-full{}", std::env::consts::EXE_SUFFIX))
        },
        std::path::PathBuf::from,
    )
}

static TEST_ID: AtomicUsize = AtomicUsize::new(0);

fn test_temp_dir(_: &str) -> tempfile::TempDir {
    tempfile::tempdir().expect("Racket fixture directory")
}

fn emit(source: &str) -> Result<String, String> {
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("main.fab");
    std::fs::write(&input, source).unwrap();
    let result = Command::new(full_faber())
        .args(["emit", "--target", "sexp"])
        .arg(input)
        .output()
        .unwrap();
    if !result.status.success() {
        assert!(result.stdout.is_empty());
        return Err(String::from_utf8_lossy(&result.stderr).into_owned());
    }
    String::from_utf8(result.stdout).map_err(|e| e.to_string())
}

/// English-locale source: the receiver methods and `coalesce` are English spellings.
fn en(body: &str) -> String {
    format!("+++\nlocale = \"en\"\n+++\n{body}")
}
/// The corpus body and its expected stdout section.
fn corpus(case: &str) -> (String, Vec<String>) {
    let body = case
        .split_once("+++ faber\n")
        .expect("corpus case has a Faber section")
        .1
        .split("+++ text stdout\n")
        .next()
        .expect("corpus case has a stdout section");
    let expected = case
        .split_once("+++ text stdout\n")
        .expect("corpus case has a stdout section")
        .1
        .lines()
        .map(str::to_owned)
        .collect();
    (en(body), expected)
}

/// Racket stdout lines and stderr.
fn racket(code: &str) -> Option<(Vec<String>, String)> {
    let id = TEST_ID.fetch_add(1, Ordering::Relaxed);
    let dir = test_temp_dir(&format!("external-racket-decimal-{id}"));
    let path = dir.path().join(format!("decimal-{id}.rkt"));
    std::fs::write(&path, code).expect("write generated racket");
    let run = Command::new("racket").arg(&path).output().expect("racket");
    let stdout = String::from_utf8_lossy(&run.stdout)
        .lines()
        .map(str::to_owned)
        .collect();
    Some((stdout, String::from_utf8_lossy(&run.stderr).into_owned()))
}

#[test]
#[ignore = "toolchain test: spawns racket; run with scripta/toolchain-tests"]
fn d64_store_rounding_corpus_runs_like_the_reference() {
    let (source, expected) = corpus(include_str!(
        "../../../corpus/reference/operator-group/d64-store-rounding/store-rounding.fab"
    ));
    let code = emit(&source).expect("the store-rounding corpus emits Racket");
    let Some((stdout, stderr)) = racket(&code) else {
        return;
    };
    assert!(stderr.is_empty(), "racket failed: {stderr}\n{code}");
    assert_eq!(stdout, expected, "racket output differs:\n{code}");
}
/// A decimal expression can overflow only when stored; its decimal recovery
/// must be emitted as a rational, not the scaled carrier.
#[test]
#[ignore = "toolchain test: spawns racket; run with scripta/toolchain-tests"]
fn decimal_store_overflow_uses_decimal_recovery() {
    let code = emit(&en("
main {
    let d64 maximum ← 92233720368.54775807
    let d64 two ← 2.0
    let d64 result ← (maximum * two) ↦ d64 ⊥ 1.5
    let d64 safe ← (two * two) ↦ d64 ⊥ 1.5
    print result
    print safe
}
"))
    .expect("decimal store recovery emits Racket");
    let (stdout, stderr) = racket(&code).expect("racket is required for this toolchain test");
    assert!(stderr.is_empty(), "racket failed: {stderr}\n{code}");
    assert_eq!(stdout, ["1.5", "4"], "{code}");
}
/// Trapping float stores use the entry trap handler, including its exit class.
#[test]
#[ignore = "toolchain test: spawns racket; run with scripta/toolchain-tests"]
fn policy_float_store_entry_traps_and_finite_success() {
    let assignment = include_str!(
        "../../../corpus/behavior/policy-float/trapping-neg-infinity-reassign-traps/main.fab"
    );
    let declaration = include_str!(
        "../../../corpus/behavior/policy-float/trapping-infinity-literal-traps/main.fab"
    );
    for (case, expected) in [
        (
            assignment,
            "error: -inf does not fit in `f64` (assignment to `x`)\n",
        ),
        (
            declaration,
            "error: inf does not fit in `f32` (declaration of `x`)\n",
        ),
    ] {
        let body = case.split_once("+++ faber\n").unwrap().1;
        let body = body
            .lines()
            .filter(|line| !line.contains("console"))
            .collect::<Vec<_>>()
            .join("\n");
        let code = emit(&en(&body)).expect("float store emits");
        let dir = test_temp_dir("sexp-float-store");
        let path = dir.path().join("store.rkt");
        std::fs::write(&path, code).expect("write generated racket");
        let output = Command::new("racket")
            .arg(&path)
            .output()
            .expect("racket required");
        assert_eq!(output.status.code(), Some(70));
        assert_eq!(String::from_utf8_lossy(&output.stderr), expected);
        assert!(output.stdout.is_empty());
    }
    let code = emit(&en(
        "main {\n mut trapping<f64> x ← 1.0\n x ← 2.5\n if ¬ (x ≡ 2.5) { x ← ∞ }\n}",
    ))
    .expect("finite float store emits");
    let dir = test_temp_dir("sexp-float-finite");
    let path = dir.path().join("finite.rkt");
    std::fs::write(&path, code).expect("write generated racket");
    let output = Command::new("racket")
        .arg(&path)
        .output()
        .expect("racket required");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(output.stdout.is_empty());
    assert!(output.stderr.is_empty());
}
#[test]
#[ignore = "toolchain test: spawns racket; run with scripta/toolchain-tests"]
fn a_map_reaching_a_genus_extraction_decodes_with_value_defaults() {
    // The runner builds the genus field by field from a map, filling a missing
    // primitive field with its natural zero under the value policy.
    let source = en("
class Punctum {
    mut signed x
    mut signed y
}

main {
    let Punctum fallback ← Punctum { x = 3, y = 4 }
    let map<string, int> scores ← { \"x\": 10 }
    let value m ← scores ↦ value
    let Punctum viaMap ← m ↦ Punctum ⊥ fallback
    print viaMap
}
");
    let code = emit(&source).expect("the program emits Racket");
    let Some((stdout, stderr)) = racket(&code) else {
        return;
    };
    assert_eq!(stdout, vec!["Punctum { x = 10, y = 0 }"], "{stderr}");
}

#[test]
#[ignore = "requires faber-emit-sexp and racket"]
fn tagged_genus_value_uses_recovery_and_same_genus_round_trips() {
    let source = en("
class Punctum {
    mut signed x
}
class Other {
    mut signed id
}
main {
    let Punctum original ← Punctum { x = 3 }
    let value boxed ← original ↦ value
    let Punctum same ← boxed ↦ Punctum ⊥ Punctum { x = 9 }
    let Other different ← boxed ↦ Other ⊥ Other { id = 99 }
    print same.x
    print different.id
}
");
    let code = emit(&source).expect("the program emits Racket");
    let Some((stdout, stderr)) = racket(&code) else {
        return;
    };
    assert_eq!(stdout, vec!["3", "99"], "{stderr}");
}

#[test]
#[ignore = "toolchain test: spawns racket; run with scripta/toolchain-tests"]
fn json_genus_decoding_matches_the_runner_field_policy() {
    let strict = en(r#"
@ json
class Payload {
    @ json { name = "wire" }
    mut string id
    mut signed count
    mut bool ok
}

main {
    let json doc ← { "wire": "p1" }
    let Payload decoded ← doc ↦ Payload
    print decoded.id
}
"#);
    let code = emit(&strict).expect("json to class emits Racket");
    let Some((_, stderr)) = racket(&code) else {
        return;
    };
    assert!(
        stderr.contains("value to record conversion failed"),
        "{stderr}"
    );

    let defaults = en(r#"
@ json
class Payload {
    @ json { name = "wire" }
    mut string id
    mut signed count
    mut bool ok
}

main {
    let value wide ← { "wire": "p1" } ↦ value
    let Payload decoded ← wide ↦ Payload
    print decoded.count
    print decoded.ok
}
"#);
    let code = emit(&defaults).expect("value to class emits Racket");
    let Some((stdout, stderr)) = racket(&code) else {
        return;
    };
    assert_eq!(stdout, vec!["0", "false"], "{stderr}");
}

#[test]
#[ignore = "toolchain test: spawns racket; run with scripta/toolchain-tests"]
fn elementwise_dynamic_container_conversion_takes_the_recovery() {
    let list = en("
main {
    let list<value> raw ← [\"5\"]
    let list<signed> parsed ← raw ↦ list<signed> ⊥ [0]
    print parsed
}
");
    let code = emit(&list).expect("a list of value to a list of signed emits Racket");
    let Some((stdout, stderr)) = racket(&code) else {
        return;
    };
    assert_eq!(stdout, vec!["[0]"], "{stderr}");

    let map = en("
main {
    let map<string, value> raw ← { \"count\": \"5\" }
    let map<string, int> fallback ← { \"count\": 0 }
    let map<string, int> parsed ← raw ↦ map<string, int> ⊥ fallback
    let list<signed> values ← parsed ↦ list<signed>
    print values
}
");
    let code = emit(&map).expect("a map of value to a map of signed emits Racket");
    let Some((stdout, stderr)) = racket(&code) else {
        return;
    };
    assert_eq!(stdout, vec!["[0]"], "{stderr}");
}

#[test]
#[ignore = "toolchain test: spawns racket; run with scripta/toolchain-tests"]
fn corpus_json_genus_and_elementwise_rows_match_the_runner() {
    // The behavior rows the emitter must satisfy: the two JSON genus rows with
    // the runner's strict required-field, wire-key and default policy, and the
    // two container rows with per-element dynamic strictness and one recovery.
    let cases = [
        "json-genus/json-to-genus-rejects-missing-required-primitive-fields",
        "json-genus/valor-to-genus-fills-missing-primitives-with-natural-defaults",
        "json-genus/backslash-wire-key-keeps-one-backslash",
        "json-genus/wire-keys-with-quote-brace-and-breakout-text-decode",
        "json-genus/json-genus-wire-key-ignores-non-json-annotation-nomen",
        "valor-conversio/valor-lista-to-lista-numerus-preserves-dynamic-strictness-per-element",
        "valor-conversio/valor-tabula-to-tabula-numerus-preserves-dynamic-strictness-per-value",
    ];
    for case in cases {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../corpus/behavior")
            .join(case)
            .join("main.fab");
        let source = std::fs::read_to_string(&path).expect("read corpus case");
        let expected = source
            .split("+++ text stdout\n")
            .nth(1)
            .map(|tail| {
                tail.lines()
                    .take_while(|line| !line.starts_with("+++"))
                    .map(str::to_owned)
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();
        let stderr_contains = source
            .lines()
            .find_map(|line| line.strip_prefix("stderr_contains = "))
            .map(|value| value.trim().trim_matches('"').to_owned());
        let code = emit(&source).unwrap_or_else(|shape| panic!("{case}: emit refused: {shape}"));
        let Some((stdout, stderr)) = racket(&code) else {
            return;
        };
        assert_eq!(stdout, expected, "{case}: {stderr}");
        if let Some(expected) = stderr_contains {
            assert!(stderr.contains(&expected), "{case}: {stderr}");
        }
    }
}

#[test]
#[ignore = "toolchain test: spawns racket; run with scripta/toolchain-tests"]
fn json_genus_missing_nullable_field_defaults_instead_of_failing() {
    // A nullable field may be absent from the JSON: the runner defaults it to
    // nil, where a required non-nullable field would fail the conversion.
    let source = en(r#"
@ json
class Payload {
    mut string id
    mut signed ∪ none count
}

main {
    let json doc ← { "id": "p1" }
    let Payload decoded ← doc ↦ Payload
    print decoded.count
}
"#);
    let code = emit(&source).expect("json to class emits Racket");
    let Some((stdout, stderr)) = racket(&code) else {
        return;
    };
    assert_eq!(stdout, vec!["none"], "{stderr}");
}

#[test]
#[ignore = "requires faber-emit-sexp and racket"]
fn external_racket_build_links_siblings_and_rejects_missing_modules() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("example");
    let src = root.join("src");
    std::fs::create_dir_all(&src).unwrap();
    std::fs::write(
        root.join("faber.toml"),
        "[package]\nname=\"example\"\n[paths]\nsource=\"src\"\nentry=\"main.fab\"\n",
    )
    .unwrap();
    std::fs::write(src.join("main.fab"), "import from \"./util\" util as u\n@ cli { name = \"linked\" }\nmain args args exit u.twice(21) {}\n").unwrap();
    let build = |alias: &str| {
        Command::new(full_faber())
            .args(["build", "--target", alias, "--out-dir"])
            .arg(dir.path())
            .arg(&root)
            .output()
            .unwrap()
    };
    let product = dir.path().join("example.rkt");
    assert!(!build("sexp").status.success());
    assert!(!product.exists());
    std::fs::write(
        src.join("util.fab"),
        "@ public\nfn twice(signed n) → signed { return n * 2 }\n",
    )
    .unwrap();
    for alias in ["sexp", "rkt", "racket", "lisp"] {
        let result = build(alias);
        assert!(
            result.status.success(),
            "{alias}: {}",
            String::from_utf8_lossy(&result.stderr)
        );
        assert_eq!(
            Command::new("racket")
                .arg(&product)
                .output()
                .unwrap()
                .status
                .code(),
            Some(42)
        );
    }
}

#[test]
#[ignore = "requires faber-emit-sexp and racket"]
fn modular_word_widths_reach_the_external_emitter() {
    for (width, max) in [
        ("u8", "255"),
        ("u16", "65535"),
        ("u32", "4294967295"),
        ("u64", "18446744073709551615"),
    ] {
        let source = format!(
            "+++ toml\nlocale = \"la\"\n\n+++ faber\nincipit {{\n    sit modulus<{width}> max ← {max}\n    nota max + 1\n}}\n"
        );
        let code = emit(&source).expect("all modular widths should emit");
        assert!(code.starts_with("#lang racket"));
    }
}
