//! Subprocess checks for `faber format --stdout` (requires built `faber` binary).

use radix::module::driver::faber_format::test_gate::assert_canonical_reparses_with;
use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

#[path = "support/temp.rs"]
mod temp;
use temp::TempDir;

fn example_path(path: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus")
        .join(path)
}

/// English reader pack — the product-default surface the CLI uses for
/// untagged sources and `locale = "en"` frontmatter files.
fn english_pack() -> radix::module::locale::LocalePack {
    let path = radix::module::locale::workspace_locale_pack_path("en");
    radix::module::locale::LocalePack::from_toml_path(path).expect("load English locale pack")
}

fn latin_pack() -> radix::module::locale::LocalePack {
    let path = radix::module::locale::workspace_locale_pack_path("la");
    radix::module::locale::LocalePack::from_toml_path(path).expect("load Latin locale pack")
}

fn normalize_trailing_newline(text: &str) -> String {
    let trimmed = text.trim_end_matches('\n');
    if trimmed.is_empty() {
        String::new()
    } else {
        format!("{trimmed}\n")
    }
}

fn body_for_parse(source: &str) -> &str {
    radix::module::driver::split_frontmatter(source)
        .expect("split formatted source")
        .body
}

fn run_faber_format_stdout(path: &Path) -> String {
    let mut child = Command::new(env!("CARGO_BIN_EXE_faber-bare"))
        .args(["format", "--stdout", path.to_str().expect("utf8 path")])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn faber format");
    let mut stdout = String::new();
    child
        .stdout
        .take()
        .expect("stdout")
        .read_to_string(&mut stdout)
        .expect("read stdout");
    let mut stderr = String::new();
    if let Some(mut err) = child.stderr.take() {
        let _ = err.read_to_string(&mut stderr);
    }
    let status = child.wait().expect("wait");
    assert!(status.success(), "faber format --stdout failed: {stderr}");
    normalize_trailing_newline(&stdout)
}

fn run_faber_format_write(path: &Path) {
    let output = Command::new(env!("CARGO_BIN_EXE_faber-bare"))
        .args(["format", "--write"])
        .arg(path)
        .output()
        .expect("run faber format --write");
    assert!(
        output.status.success(),
        "faber format --write failed:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn format_convert_and_doc_keep_declaration_member_comments() {
    let temp_root = TempDir::new("faber-format", "declaration-member-comments");
    let fixture = temp_root.join("members.fab");
    fs::write(
        &fixture,
        concat!(
            "+++\nlocale = \"en\"\n+++\n",
            "@ public\n",
            "union Chess {\n",
            "    # Every piece has a rank.\n",
            "    @ shared\n",
            "    signed rank\n",
            "    # Every piece has a side.\n",
            "    string side\n\n",
            "    # A pawn and its steps.\n",
            "    Pawn { signed steps },\n",
            "    # A rook.\n",
            "    Rook\n",
            "}\n\n",
            "@ public\n",
            "enum Color {\n",
            "    # The light square color.\n",
            "    Light,\n",
            "    # The dark square color.\n",
            "    Dark\n",
            "}\n\n",
            "@ public\n",
            "interface Piece {\n",
            "    # Returns the piece name.\n",
            "    fn name() → string\n",
            "}\n",
        ),
    )
    .expect("write member comments fixture");
    let path = fixture.to_str().expect("utf8 fixture path");
    let expected_docs = [
        "Every piece has a rank.",
        "Every piece has a side.",
        "A pawn and its steps.",
        "A rook.",
        "The light square color.",
        "The dark square color.",
        "Returns the piece name.",
    ];

    run_faber_format_write(&fixture);
    let formatted = fs::read_to_string(&fixture).expect("read formatted member fixture");
    for doc in expected_docs {
        assert!(
            formatted.contains(&format!("# {doc}")),
            "format must preserve declaration member comment `{doc}`:\n{formatted}"
        );
    }
    run_faber_format_write(&fixture);
    let second = fs::read_to_string(&fixture).expect("read second format pass");
    assert_eq!(
        formatted, second,
        "format must be idempotent for member comments"
    );

    let latin = run_faber_command(&["convert", "--to", "la", "--stdout", path]);
    for doc in expected_docs {
        assert!(
            latin.contains(&format!("# {doc}")),
            "convert must preserve declaration member comment `{doc}`:\n{latin}"
        );
    }
    let latin_path = temp_root.join("members-la.fab");
    fs::write(&latin_path, latin).expect("write converted source");
    let back = run_faber_command(&[
        "convert",
        "--to",
        "en",
        "--stdout",
        latin_path.to_str().expect("utf8 converted path"),
    ]);
    for doc in expected_docs {
        assert!(
            back.contains(&format!("# {doc}")),
            "convert round trip must preserve declaration member comment `{doc}`:\n{back}"
        );
    }

    let documented = run_faber_command(&["doc", "--json", path]);
    for doc in expected_docs {
        assert!(
            documented.contains(doc),
            "faber doc must expose formatted member comment `{doc}`:\n{documented}"
        );
    }
}

fn run_faber_command(args: &[&str]) -> String {
    let output = Command::new(env!("CARGO_BIN_EXE_faber-bare"))
        .args(args)
        .output()
        .expect("run faber command");
    assert!(
        output.status.success(),
        "faber {:?} failed:\n{}",
        args,
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout).expect("faber stdout is utf8")
}

/// Run one `faber` invocation with optional stdin, capturing exit status and both streams.
fn run_faber_capture(args: &[&str], stdin: Option<&str>) -> std::process::Output {
    let mut child = Command::new(env!("CARGO_BIN_EXE_faber-bare"))
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn faber");
    {
        let mut pipe = child.stdin.take().expect("stdin");
        if let Some(text) = stdin {
            pipe.write_all(text.as_bytes()).expect("write stdin");
        }
    }
    child.wait_with_output().expect("wait for faber")
}

/// (stdout, stderr, success) for one `faber` invocation fed a stdin document.
fn run_faber_capture_stdout(args: &[&str], stdin: &str) -> (String, String, bool) {
    let output = run_faber_capture(args, Some(stdin));
    (
        String::from_utf8_lossy(&output.stdout).into_owned(),
        String::from_utf8_lossy(&output.stderr).into_owned(),
        output.status.success(),
    )
}

#[test]
fn format_cmd_stdout_reparses_hello_world() {
    let path = example_path("reference/keyword/incipit/salve-munde.fab");
    let formatted = run_faber_format_stdout(&path);
    assert!(
        formatted.starts_with("+++"),
        "stdout must include frontmatter"
    );
    assert_canonical_reparses_with(
        body_for_parse(&formatted),
        "salve-munde CLI --stdout",
        Some(&english_pack()),
    )
    .expect("reparse");
}

#[test]
fn format_cmd_stdout_is_idempotent_for_hello_world() {
    let path = example_path("reference/keyword/incipit/salve-munde.fab");
    let first = run_faber_format_stdout(&path);
    let temp_root = TempDir::new("faber-format", "idempotent-salve");
    let tmp = temp_root.join("salve.fab");
    fs::write(&tmp, &first).expect("write temp fab");
    let second = run_faber_format_stdout(&tmp);
    let _ = fs::remove_file(&tmp);
    assert_eq!(
        first, second,
        "format(format(x)) must equal format(x) via CLI"
    );
}

/// A loop head keeps one space before its binder (or before the body brace when the
/// binder is implicit); a second space is not canonical output.
#[test]
fn format_cmd_loop_head_keeps_one_space_before_its_binder() {
    let temp_root = TempDir::new("faber-format", "loop-head-space");
    let fixture = temp_root.join("pack.fab");
    fs::write(
        &fixture,
        "+++\nlocale = \"en\"\n+++\nfn main() \u{2192} void {\n    for range 0 \u{2025} 2 let i {\n        print i\n    }\n    for from [1, 2] let x {\n        print x\n    }\n    for range 0 \u{2025} 2 {\n        print 1\n    }\n}\n",
    )
    .expect("write temp fab");
    let formatted = run_faber_format_stdout(&fixture);
    let _ = fs::remove_file(&fixture);
    for expected in [
        "    for range 0 \u{2025} 2 let i {\n",
        "    for from [1, 2] let x {\n",
        "    for range 0 \u{2025} 2 {\n",
    ] {
        assert!(
            formatted.contains(expected),
            "loop head must keep one space: {expected:?} in\n{formatted}"
        );
    }
    assert!(
        !formatted.contains("  let") && !formatted.contains("  {"),
        "loop head must not pad the binder with a second space:\n{formatted}"
    );
}

/// prior work: CLI `format --stdout` keeps English types on an en source.
#[test]
fn format_cmd_en_source_keeps_english_types() {
    let temp_root = TempDir::new("faber-format", "en-types");
    let fixture = temp_root.join("pack.fab");
    fs::write(
        &fixture,
        "+++\nlocale = \"en\"\n+++\nfn pack(signed n, float x, string name, list<b8> buf) → string {\n    return name\n}\n",
    )
    .expect("write en types fixture");

    let formatted = run_faber_format_stdout(&fixture);
    let body = body_for_parse(&formatted);
    assert!(
        body.contains("int")
            && body.contains("float")
            && body.contains("string")
            && body.contains("list<b8>"),
        "en format must keep English type spellings:\n{formatted}"
    );
    assert!(
        !(body.contains("numerus")
            || body.contains("fractus")
            || body.contains("textus")
            || body.contains("octeti")),
        "en format must not relatinize types (prior work):\n{formatted}"
    );
    assert_canonical_reparses_with(body, "en types CLI --stdout", Some(&english_pack()))
        .expect("reparse");
}

/// Surface-faithful: la source stays la through the CLI.
#[test]
fn format_cmd_la_source_stays_latin() {
    let temp_root = TempDir::new("faber-format", "la-types");
    let fixture = temp_root.join("pack.fab");
    fs::write(
        &fixture,
        "+++\nlocale = \"la\"\n+++\nfunctio pack(signatus n, textus nomen) → textus {\n    redde nomen\n}\n",
    )
    .expect("write la fixture");

    let formatted = run_faber_format_stdout(&fixture);
    let body = body_for_parse(&formatted);
    assert!(
        body.contains("functio") && body.contains("numerus") && body.contains("textus"),
        "la format must keep Latin spellings:\n{formatted}"
    );
    assert_canonical_reparses_with(body, "la types CLI --stdout", Some(&latin_pack()))
        .expect("reparse");
}

/// SC-3/verification step 5: CLI `format --stdout` on comment fixture re-parses.
#[test]
fn format_cmd_comment_fixture_cli_reparses() {
    let temp_root = TempDir::new("faber-format", "comment-fixture");
    let fixture = temp_root.join("fixture.fab");
    fs::write(
        &fixture,
        "+++\nlocale = \"en\"\n+++\n# lead comment\n\nmain {\n  print \"ok\"\n}\n",
    )
    .expect("write comment fixture");

    let formatted = run_faber_format_stdout(&fixture);
    let _ = fs::remove_file(&fixture);

    assert!(
        formatted.contains("# lead comment"),
        "CLI must preserve leading comment:\n{formatted}"
    );
    assert_canonical_reparses_with(
        body_for_parse(&formatted),
        "comment CLI --stdout",
        Some(&english_pack()),
    )
    .expect("reparse");
}

/// Numeric twin methods re-emit with their authored spelling in every form:
/// binary (`x.added(y)`), unary (`x.negated()`), in-place (`acc.add(y)`),
/// and effect-hoisted in-place (`xs[f()].add(y)`) — never respelled to an
/// operator, an assignment, or a block with temporaries.
#[test]
fn format_cmd_keeps_numeric_twin_spellings() {
    let temp_root = TempDir::new("faber-format", "numeric-twins");
    let fixture = temp_root.join("twins.fab");
    fs::write(
        &fixture,
        concat!(
            "+++\nlocale = \"en\"\n+++\n",
            "fn bump(signed i) → signed {\n    return i + 1\n}\n\n",
            "main {\n",
            "    let float x ← 2.0\n",
            "    let float chained ← x.added(1.0).multiplied(3.0)\n",
            "    let float neg ← x.negated()\n",
            "    mut float acc ← 10.0\n",
            "    acc.add(5.0)\n",
            "    mut list<float> xs ← [1.0, 2.0]\n",
            "    xs[bump(0)].add(5.0)\n",
            "    print chained\n    print neg\n    print acc\n    print xs[0]\n",
            "}\n",
        ),
    )
    .expect("write numeric twin fixture");

    let formatted = run_faber_format_stdout(&fixture);
    let body = body_for_parse(&formatted);
    for authored in [
        "x.added(1.0).multiplied(3.0)",
        "x.negated()",
        "acc.add(5.0)",
        "xs[bump(0)].add(5.0)",
    ] {
        assert!(
            body.contains(authored),
            "format must keep the authored twin spelling `{authored}`:\n{formatted}"
        );
    }
    assert!(
        !body.contains("__place"),
        "format must not emit the checker's place temporaries:\n{formatted}"
    );
    assert_canonical_reparses_with(body, "numeric twins CLI --stdout", Some(&english_pack()))
        .expect("reparse");

    // The authored spellings must also stabilize: formatting the formatted
    // source changes nothing.
    let tmp = temp_root.join("pass1.fab");
    fs::write(&tmp, &formatted).expect("write formatted pass");
    let second = run_faber_format_stdout(&tmp);
    let _ = fs::remove_file(&tmp);
    assert_eq!(
        formatted, second,
        "authored twin spellings must survive a second format pass"
    );
}

#[test]
fn format_cmd_keeps_call_site_access_markers() {
    let temp_root = TempDir::new("faber-format", "call-markers");
    let fixture = temp_root.join("markers.fab");
    fs::write(
        &fixture,
        concat!(
            "+++\nlocale = \"en\"\n+++\n",
            "fn bump(mut list<signed> a) → void {\n    a.append(1)\n}\n",
            "fn dup(copy list<signed> a) → void {\n    print a.length()\n}\n",
            "fn look(list<signed> a) → void {\n    print a.length()\n}\n\n",
            "main {\n    mut list<signed> xs ← [1]\n",
            "    bump(mut xs)\n    dup(copy xs)\n    look(ref xs)\n    look(xs)\n}\n",
        ),
    )
    .expect("write marker fixture");

    let formatted = run_faber_format_stdout(&fixture);
    let body = body_for_parse(&formatted);
    for authored in ["bump(mut xs)", "dup(copy xs)", "look(ref xs)", "look(xs)"] {
        assert!(
            body.contains(authored),
            "format must keep the call-site marker in `{authored}`:\n{formatted}"
        );
    }
    assert_canonical_reparses_with(body, "call markers CLI --stdout", Some(&english_pack()))
        .expect("reparse");
}

#[test]
fn convert_round_trips_via_hint_exemplar_en_la_vi_en() {
    let temp_root = TempDir::new("faber-convert", "via-hint-roundtrip");
    let exemplar = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/reference/conversio/via/via-hint.fab");
    let exemplar_str = exemplar.to_str().expect("utf8 exemplar path");

    let en_baseline = run_faber_command(&["convert", "--to", "en", "--stdout", exemplar_str]);
    let la_out = run_faber_command(&["convert", "--to", "la", "--stdout", exemplar_str]);
    let la_path = temp_root.join("via-hint-la.fab");
    fs::write(&la_path, &la_out).expect("write la output");

    let vi_out = run_faber_command(&[
        "convert",
        "--to",
        "vi",
        "--stdout",
        la_path.to_str().expect("utf8 la path"),
    ]);
    assert!(
        vi_out.contains("thông_qua thập_lục_phân") && vi_out.contains("thông_qua mã"),
        "vi convert must localize conversion policy words:\n{vi_out}"
    );
    let vi_path = temp_root.join("via-hint-vi.fab");
    fs::write(&vi_path, &vi_out).expect("write vi output");

    let en_back = run_faber_command(&[
        "convert",
        "--to",
        "en",
        "--stdout",
        vi_path.to_str().expect("utf8 vi path"),
    ]);
    assert_eq!(
        en_back, en_baseline,
        "en → la → vi → en convert round-trip of via-hint.fab must match canonical en output"
    );
}

const WIDTH_SOURCE: &str = "functio f(textus alpha, textus beta, textus gamma, textus delta) → textus {\n    redde alpha\n}\n";

/// IR-only documents: `format --write` keeps the bytes identical and refuses
/// with the header-only `DATA_ERROR`, `convert` refuses cleanly, and invalid
/// IR sections are refused rather than layout-rewritten.
#[test]
fn ir_only_cli_format_and_convert() {
    const DATA_ERROR: i32 = 65;
    let source = "#!/usr/bin/env fsh\r\n+++ sexp kir\r\n(kir)\r\n";
    let temp_root = TempDir::new("faber-format", "ir-only-cli");
    let path = temp_root.join("ir.fab");
    fs::write(&path, source).expect("write IR-only fixture");
    let output = run_faber_capture(
        &["format", "--write", path.to_str().expect("utf8 path")],
        None,
    );
    assert_eq!(output.status.code(), Some(DATA_ERROR));
    assert_eq!(fs::read(&path).expect("read fixture"), source.as_bytes());

    let (stdout, stderr, success) =
        run_faber_capture_stdout(&["convert", "--from", "en", "--to", "la", "-"], source);
    assert!(!success, "IR-only convert unexpectedly succeeded");
    assert!(stdout.is_empty(), "{stdout}");
    assert!(
        stderr.contains("cannot convert an IR-only document"),
        "{stderr}"
    );

    for marker in [
        "+++ sexp unknown\n(x)",
        "+++ sexp hir\n",
        "+++ sexp hir\n(x)\n\n+++ sexp hir\n(y)",
    ] {
        let invalid = format!("+++ faber\nmain {{}}\n\n{marker}\n");
        fs::write(&path, &invalid).expect("write invalid IR fixture");
        let output = run_faber_capture(
            &["format", "--write", path.to_str().expect("utf8 path")],
            None,
        );
        assert!(!output.status.success(), "invalid IR accepted: {marker}");
        assert_eq!(fs::read(&path).expect("read fixture"), invalid.as_bytes());
    }
}

/// A rewritten `+++ faber` body drops every `+++ sexp` tier and reports exactly
/// one `W0004` formatter-section warning under `format`, `convert`, and
/// wrapping; `--deny-warnings` refuses before anything is written.
#[test]
fn ir_sections_report_one_stale_warning() {
    let source = "+++ toml\nlocale = \"en\"\n\n+++ sexp hir\n(hir)\n\n+++ faber\nmain {\n  print 1\n}\n\n+++ sexp kir\n(kir)\n";
    for args in [
        &["format", "-"][..],
        &["convert", "--from", "en", "--to", "la", "-"][..],
    ] {
        let (stdout, stderr, success) = run_faber_capture_stdout(args, source);
        assert!(success, "{stderr}");
        assert!(!stdout.contains("+++ sexp"), "{stdout}");
        assert_eq!(stderr.matches("W0004").count(), 1, "{stderr}");
    }
    let wide = format!(
        "+++ toml\nlocale = \"la\"\n\n+++ sexp hir\n(hir)\n\n+++ faber\n{WIDTH_SOURCE}\n+++ sexp mir\n(mir)\n"
    );
    let (stdout, stderr, success) =
        run_faber_capture_stdout(&["format", "--width", "40", "-"], &wide);
    assert!(success, "{stderr}");
    assert!(!stdout.contains("+++ sexp"), "{stdout}");
    assert_eq!(stderr.matches("W0004").count(), 1, "{stderr}");

    let temp_root = TempDir::new("faber-format", "stale-ir-deny");
    let path = temp_root.join("stale.fab");
    fs::write(&path, source).expect("write stale IR fixture");
    let output = run_faber_capture(
        &[
            "format",
            "--deny-warnings",
            "--write",
            path.to_str().expect("utf8 path"),
        ],
        None,
    );
    assert!(
        !output.status.success(),
        "deny-warnings must refuse the write"
    );
    assert_eq!(fs::read(&path).expect("read fixture"), source.as_bytes());
    let stderr = String::from_utf8_lossy(&output.stderr);
    // The explain footer repeats the code, so count the promoted error label itself.
    assert_eq!(stderr.matches("error[W0004]").count(), 1, "{stderr}");
}

#[test]
fn format_check_multifile_package_signed_and_unsigned() {
    let temp_root = TempDir::new("faber-format", "multifile-signed-unsigned");
    let src_dir = temp_root.join("src");
    fs::create_dir_all(&src_dir).expect("create src dir");
    fs::write(
        temp_root.join("faber.toml"),
        "[package]\nname = \"signed-iface\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n",
    )
    .expect("write faber.toml");

    let lib_path = src_dir.join("lib.fab");
    fs::write(
        &lib_path,
        concat!(
            "+++ toml\nlocale = \"en\"\n\n+++ faber\n",
            "@ public\n",
            "fn clamp_signed(signed x, signed lo) → signed {\n",
            "    if x ≺ lo {\n",
            "        return lo\n",
            "    }\n",
            "    return x\n",
            "}\n\n",
            "@ public\n",
            "fn clamp_unsigned(unsigned x, unsigned hi) → unsigned {\n",
            "    if x ≻ hi {\n",
            "        return hi\n",
            "    }\n",
            "    return x\n",
            "}\n",
        ),
    )
    .expect("write lib.fab");

    let main_path = src_dir.join("main.fab");
    fs::write(
        &main_path,
        concat!(
            "+++ toml\nlocale = \"en\"\n\n+++ faber\n",
            "import from \"norma:console\"\n",
            "import from \"./lib\"\n\n",
            "main {\n",
            "    let signed a ← lib.clamp_signed(-5, 0)\n",
            "    let unsigned b ← lib.clamp_unsigned(10, 7)\n",
            "    console.out ⇇ \"§ §\\n\"(a, b)\n",
            "}\n",
        ),
    )
    .expect("write main.fab");

    let output = run_faber_capture(
        &[
            "format",
            "--check",
            lib_path.to_str().expect("utf8 lib path"),
            main_path.to_str().expect("utf8 main path"),
        ],
        None,
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "faber format --check must succeed cleanly on multi-file signed/unsigned package.\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert!(
        !stderr.contains("W0027")
            && !stderr.contains("E0877")
            && !stderr.contains("NominalTypeUnsupported"),
        "format --check must emit zero W0027/E0877 diagnostics:\n{stderr}"
    );
}

/// Issue #3642: `format --common` must agree with `check` for a consumer of a
/// library-provider package whose exported signatures mention a sibling
/// module's applied struct (`b.Bundle<size N>`) and `bf16` tensors. The
/// syntax-built file interface used to drop those exports (qualified applied
/// nominals unsupported; bare `bf16` guessed as a nominal), surfacing as a
/// W0027 flood plus E1127 on qualified generic calls.
#[test]
fn format_check_library_provider_qualified_applied_and_bf16() {
    let temp_root = TempDir::new("faber-format", "library-provider-qualified-bf16");
    let providers_dir = temp_root.join("providers");
    let lib_src = providers_dir.join("mylib").join("src");
    let app_src = temp_root.join("app").join("src");
    fs::create_dir_all(&lib_src).expect("create provider src dir");
    fs::create_dir_all(&app_src).expect("create app src dir");

    fs::write(
        providers_dir.join("mylib").join("faber.toml"),
        "[package]\nname = \"mylib\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n[library]\nprovider = \"mylib\"\n\n[paths]\nsource = \"src\"\nlibrary_home = \"..\"\n\n[build]\nkind = \"lib\"\ntarget = \"clif\"\ntargets = [\"clif\"]\n\n[locale]\nlocale = \"en\"\n",
    )
    .expect("write provider faber.toml");
    fs::write(
        lib_src.join("b.fab"),
        concat!(
            "+++ toml\nlocale = \"en\"\n\n+++ faber\n",
            "@ public\nclass Bundle<size N> {\n    let signed total\n}\n",
        ),
    )
    .expect("write b.fab");
    fs::write(
        lib_src.join("w.fab"),
        concat!(
            "+++ toml\nlocale = \"en\"\n\n+++ faber\n",
            "import from \"mylib:b\" let b\n\n",
            "@ public\nclass Fault {\n    let string message\n}\n\n",
            "@ public\nfn risky(signed n) → signed ⇥ Fault {\n",
            "    if n ≺ 0 {\n        throw Fault { message ← \"negative\" }\n    }\n    return n\n}\n\n",
            "@ public\nfn make_bundle(signed n) → b.Bundle<size 4> {\n    return b.Bundle<size 4> { total ← n }\n}\n\n",
            "@ public\nfn bundle_total<size N>(b.Bundle<size N> bundle) → signed {\n    return bundle.total\n}\n\n",
            "@ public\nkernel scale_bf16<size N>(tensor<bf16, [N]> xs, mut tensor<bf16, [N]> ys) → void {\n",
            "    for from ys at [i] thread lane {\n        ys[[i]] ← xs[[i]]\n    }\n}\n",
        ),
    )
    .expect("write w.fab");

    let app_root = temp_root.join("app");
    fs::write(
        app_root.join("faber.toml"),
        "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\nlibrary_home = \"../providers\"\n\n[locale]\nlocale = \"en\"\n",
    )
    .expect("write app faber.toml");
    let main_path = app_src.join("main.fab");
    fs::write(
        &main_path,
        concat!(
            "+++ toml\nlocale = \"en\"\n\n+++ faber\n",
            "import from \"mylib:w\" let lw\n\n",
            "fn run() → signed ⇥ string {\n",
            "    do {\n",
            "        let _ bundle ← lw.make_bundle(10)\n",
            "        let signed total ← lw.bundle_total<size 4>(bundle)\n",
            "        let tensor<bf16, [4]> buf ← tbf16[4] {}\n",
            "        mut tensor<bf16, [4]> out ← tbf16[4] {}\n",
            "        lw.scale_bf16<size 4>(buf, mut out)\n",
            "        return total + lw.risky(total)\n",
            "    } catch err {\n        throw err.message\n    }\n}\n\n",
            "main {\n    let signed ? ← run() ⊥ 0\n}\n",
        ),
    )
    .expect("write main.fab");

    let main_str = main_path.to_str().expect("utf8 main path");
    let write_output = run_faber_capture(&["format", "--common", "--write", main_str], None);
    let write_stderr = String::from_utf8_lossy(&write_output.stderr);
    assert!(
        write_output.status.success(),
        "format --common --write must accept the library-provider consumer.\nstderr:\n{write_stderr}"
    );
    assert!(
        !write_stderr.contains("W0027")
            && !write_stderr.contains("E1127")
            && !write_stderr.contains("NominalTypeUnsupported"),
        "format must emit zero W0027/E1127/NominalTypeUnsupported diagnostics:\n{write_stderr}"
    );

    let check_output = run_faber_capture(&["format", "--common", "--check", main_str], None);
    let check_stderr = String::from_utf8_lossy(&check_output.stderr);
    assert!(
        check_output.status.success(),
        "format --common --check must succeed after --write.\nstderr:\n{check_stderr}"
    );

    let semantic_output =
        run_faber_capture(&["check", app_root.to_str().expect("utf8 app path")], None);
    let semantic_stderr = String::from_utf8_lossy(&semantic_output.stderr);
    assert!(
        semantic_output.status.success(),
        "check must agree with format on the same consumer.\nstderr:\n{semantic_stderr}"
    );
}
