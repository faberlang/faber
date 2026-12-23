//! `faber format` canonical pipeline: HIR re-emit at the source's own locale.

use super::format::{
    RewriteTally, RewriteVerb, converted_source_for_write, format_session,
    formatted_source_for_write, normalize_trailing_newline,
};
use faber_cli::exit_status;
use radix::module::diagnostics::DiagnosticId;
use radix::module::driver::faber_format::test_gate::{
    assert_canonical_idempotent_with_session, assert_canonical_reparses_with,
    canonical_format_once_with_session,
};
use radix::module::driver::reemit_faber;
use radix::module::driver::split_frontmatter;
use radix::module::locale::LocalePack;
use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

pub(crate) fn example_path(path: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus")
        .join(path)
}

fn english_pack() -> LocalePack {
    let path = radix::module::locale::workspace_locale_pack_path("en");
    LocalePack::from_toml_path(path).expect("load English locale pack")
}

fn latin_pack() -> LocalePack {
    let path = radix::module::locale::workspace_locale_pack_path("la");
    LocalePack::from_toml_path(path).expect("load Latin locale pack")
}

/// Format a real file through the exact CLI canonical pipeline.
fn canonical_cli_pipeline(path: &Path) -> String {
    let source = fs::read_to_string(path).expect("read source");
    let session = format_session(path, None, &source).expect("format session");
    let name = path.display().to_string();
    let result = reemit_faber(
        &session,
        session
            .config
            .locale_pack
            .as_ref()
            .expect("format emission locale pack"),
        &name,
        &source,
    );
    assert!(
        result.success(),
        "canonical format failed for {name}: {:?}",
        result.diagnostics
    );
    formatted_source_for_write(path, &source, &result.output.expect("output").code)
        .expect("format write pipeline")
}

/// Strip `#` comment lines so keyword-surface assertions only see emitted
/// code. Canonical reader-locale render preserves structural trivia
/// (comments), which may legitimately mention Latin spellings.
pub(crate) fn code_only(code: &str) -> String {
    code.lines()
        .filter(|line| !line.trim_start().starts_with('#'))
        .collect::<Vec<_>>()
        .join("\n")
}

#[test]
fn extrema_glyph_format() {
    let dir = tempfile::tempdir().expect("fixture directory");
    let path = dir.path().join("extrema.fab");
    let source = "+++\nlocale = \"en\"\n+++\nfn clamp(f32 x, f32 lo, f32 hi) → f32 { return x ⊔ lo ⊓ hi }\nfn grouped(f32 a, f32 b, f32 c) → f32 { return a ⊓ (b ⊔ c) * 2.0 }\n";
    fs::write(&path, source).expect("write source");
    let formatted = canonical_cli_pipeline(&path);
    assert!(formatted.contains("x ⊔ lo ⊓ hi"), "{formatted}");
    assert!(formatted.contains("a ⊓ (b ⊔ c) * 2.0"), "{formatted}");
    let body = split_frontmatter(&formatted).expect("split").body;
    assert_canonical_reparses_with(body, "extrema format", Some(&english_pack())).expect("reparse");
    fs::write(&path, &formatted).expect("write formatted source");
    assert_eq!(formatted, canonical_cli_pipeline(&path));
}

#[test]
fn canonical_format_preserves_batch_and_legacy_all_spelling() {
    let root = tempfile::tempdir().expect("create format fixture root");
    let path = root.path().join("fac-modifiers.fab");
    fs::write(
        &path,
        r#"+++
locale = "en"
+++
main {
    do batch { pass } catch err { pass }
    do all { pass } catch err { pass }
}
"#,
    )
    .expect("write source");

    let formatted = canonical_cli_pipeline(&path);
    let code = code_only(&formatted);
    assert!(
        code.contains("do batch {"),
        "batch spelling changed:\n{code}"
    );
    assert!(
        code.contains("do all {"),
        "legacy spelling changed:\n{code}"
    );
}

#[test]
fn format_canonical_output_reparses_without_errors() {
    let path = example_path("reference/keyword/incipit/salve-munde.fab");
    let formatted = canonical_cli_pipeline(&path);
    let body = radix::module::driver::split_frontmatter(&formatted)
        .expect("split")
        .body;
    assert_canonical_reparses_with(body, "salve-munde pipeline", Some(&english_pack()))
        .expect("reparse");
}

#[test]
fn format_canonical_path_preserves_hello_world_comments() {
    let path = example_path("reference/keyword/incipit/salve-munde.fab");
    let formatted = canonical_cli_pipeline(&path);
    assert!(
        formatted.contains("# incipit — canonical hello-world entry point"),
        "canonical format should preserve leading comments"
    );
    assert!(formatted.contains("print \"Salve, Munde!\""));
}

/// Comparison is the glyph set `≺ ≻ ≼ ≽`; the glyphs round-trip through the
/// canonical format unchanged.
#[test]
fn canonical_format_keeps_comparison_glyphs() {
    let dir = std::env::temp_dir().join("faber-format-canonical-cmp");
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create scratch");
    let path = dir.join("proba.fab");
    let source = r#"+++
locale = "en"
+++
class Proba {
    mut float x
    mut float y
    fn compara(float other) → bool {
        return self.x ≺ other and self.x ≻ other and self.x ≼ other and self.x ≽ other
    }
}
"#;
    fs::write(&path, source).expect("write");
    let formatted = canonical_cli_pipeline(&path);
    let _ = fs::remove_dir_all(&dir);
    assert!(formatted.contains("self.x ≺ other"), "{formatted}");
    assert!(formatted.contains("self.x ≻ other"), "{formatted}");
    assert!(formatted.contains("self.x ≼ other"), "{formatted}");
    assert!(formatted.contains("self.x ≽ other"), "{formatted}");
}

/// ASCII `<`/`>` as comparison is a retired spelling (PARSE030): the canonical
/// format refuses it with the named diagnostic and names the glyph; it does
/// not migrate the source.
#[test]
fn canonical_format_refuses_ascii_comparison() {
    let dir = std::env::temp_dir().join("faber-format-canonical-ascii-cmp");
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create scratch");
    let path = dir.join("proba.fab");
    let source = r#"+++
locale = "en"
+++
class Proba {
    mut float x
    mut float y
    fn compara(float other) → bool {
        return self.x < other and self.x > other
    }
}
"#;
    fs::write(&path, source).expect("write");
    let session = format_session(&path, None, source).expect("format session");
    let result = reemit_faber(
        &session,
        session
            .config
            .locale_pack
            .as_ref()
            .expect("format emission locale pack"),
        &path.display().to_string(),
        source,
    );
    let _ = fs::remove_dir_all(&dir);
    assert!(!result.success(), "ASCII comparison must be refused");
    let glyphs: Vec<String> = result
        .diagnostics
        .iter()
        .filter(|d| d.diagnostic_id == Some(DiagnosticId::ComparisonAsciiRetired))
        .filter_map(|d| {
            d.args
                .iter()
                .find(|arg| arg.name == "glyph")
                .map(|arg| arg.value.clone())
        })
        .collect();
    assert_eq!(glyphs, vec!["≺".to_string(), "≻".to_string()]);
}

/// `≢` is the one negation of `≡` (ruling 6b5c1c615): it round-trips through
/// the canonical format unchanged.
#[test]
fn canonical_format_prints_the_negation_glyph() {
    let dir = std::env::temp_dir().join("faber-format-canonical-neq");
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create scratch");
    let path = dir.join("proba.fab");
    let source = r#"+++
locale = "en"
+++
class Proba {
    mut float x
    fn differs(float other) → bool {
        return self.x ≢ other
    }
}
"#;
    fs::write(&path, source).expect("write");
    let formatted = canonical_cli_pipeline(&path);
    let _ = fs::remove_dir_all(&dir);
    assert!(formatted.contains("self.x ≢ other"), "{formatted}");
    assert!(!formatted.contains('≠'), "{formatted}");
}

#[test]
fn canonical_format_prefers_glyph_heads_and_therefore_while_keeping_bare_methods() {
    let dir = std::env::temp_dir().join("faber-format-reducta-glyphs");
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create scratch");
    let path = dir.join("proba.fab");
    let source = r#"+++ toml
locale = "en"

+++ faber
fn demo(tf32[4] a) → f32 {
    let f32 bare ← a.sum()
    let f32 summed ← reduce via sum from a at [i] let x {
        return 2.0 * x
    }
    let f32 prod ← (∏ from a at [i] let x ∴ x + 1.0) + 1.0
    let bool ok ← reduce via all from a at [i] let x {
        return x ≻ 0.0
    }
    let bool any_big ← reduce via any from a at [i] let x {
        return x ≻ 2.0
    }
    if ok and any_big {
        return bare + summed + prod
    }
    return 0.0
}
"#;
    fs::write(&path, source).expect("write");
    let formatted = canonical_cli_pipeline(&path);
    let _ = fs::remove_dir_all(&dir);
    assert!(formatted.contains("a.sum()"), "{formatted}");
    assert!(
        formatted.contains("∑ from a at [i] let x ∴ 2.0 * x"),
        "{formatted}"
    );
    assert!(
        formatted.contains("(∏ from a at [i] let x ∴ x + 1.0) + 1.0"),
        "{formatted}"
    );
    assert!(
        formatted.contains("∀ from a at [i] let x ∴ x ≻ 0.0"),
        "{formatted}"
    );
    assert!(
        formatted.contains("∃ from a at [i] let x ∴ x ≻ 2.0"),
        "{formatted}"
    );
}

/// The retired `≠` (U+2260) is refused with the named diagnostic and the
/// canonical format does not migrate the source.
#[test]
fn canonical_format_refuses_retired_inequality_glyph() {
    let dir = std::env::temp_dir().join("faber-format-canonical-neq-retired");
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create scratch");
    let path = dir.join("proba.fab");
    let source = r#"+++
locale = "en"
+++
class Proba {
    mut float x
    fn differs(float other) → bool {
        return self.x ≠ other
    }
}
"#;
    fs::write(&path, source).expect("write");
    let session = format_session(&path, None, source).expect("format session");
    let result = reemit_faber(
        &session,
        session
            .config
            .locale_pack
            .as_ref()
            .expect("format emission locale pack"),
        &path.display().to_string(),
        source,
    );
    let _ = fs::remove_dir_all(&dir);
    assert!(
        !result.success(),
        "retired inequality glyph must be refused"
    );
    let replacements: Vec<String> = result
        .diagnostics
        .iter()
        .filter(|d| d.diagnostic_id == Some(DiagnosticId::NeqGlyphRetired))
        .filter_map(|d| {
            d.args
                .iter()
                .find(|arg| arg.name == "replacement")
                .map(|arg| arg.value.clone())
        })
        .collect();
    assert_eq!(replacements, vec!["≢".to_string()]);
}

/// `<`/`>` remain ASCII generic application delimiters; en types stay English.
#[test]
fn canonical_format_keeps_ascii_angle_brackets_for_generics() {
    let dir = std::env::temp_dir().join("faber-format-canonical-generics");
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create scratch");
    let path = dir.join("proba.fab");
    let source = r#"+++
locale = "en"
+++
fn normaliza(list<float> values) → list<float> {
    return values
}
"#;
    fs::write(&path, source).expect("write");
    let formatted = canonical_cli_pipeline(&path);
    let _ = fs::remove_dir_all(&dir);
    assert!(
        formatted.contains("list<float>"),
        "en generic types stay English and ASCII-delimited: {formatted}"
    );
    assert!(
        !formatted.contains("lista<fractus>"),
        "en format must not relatinize generic types: {formatted}"
    );
}

#[test]
fn format_canonical_pipeline_preserves_and_reparses_comment_fixture() {
    let dir = std::env::temp_dir().join("faber-format-canonical-comment");
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create scratch");
    let path = dir.join("comment.fab");
    let source =
        "+++ toml\nlocale = \"en\"\n\n+++ faber\n# lead comment\n\nmain {\n  print \"ok\"\n}\n";
    fs::write(&path, source).expect("write");
    let formatted = canonical_cli_pipeline(&path);
    let session = format_session(&path, None, source).expect("session");
    let _ = fs::remove_dir_all(&dir);
    assert!(formatted.contains("# lead comment"));
    let body = radix::module::driver::split_frontmatter(&formatted)
        .expect("split")
        .body;
    assert_canonical_reparses_with(body, "comment pipeline", Some(&english_pack()))
        .expect("reparse");
    assert_canonical_idempotent_with_session(&session, "comment.fab", source).expect("idempotent");
}

#[test]
fn format_test_gate_matches_reemit_pipeline_for_greeting() {
    let path = example_path("reference/keyword/incipit/salve-munde.fab");
    let source = fs::read_to_string(&path).expect("read");
    let name = path.display().to_string();
    let session = format_session(&path, None, &source).expect("session");
    let via_gate = canonical_format_once_with_session(&session, &name, &source).expect("gate");
    let via_pipeline = canonical_cli_pipeline(&path);
    let body = radix::module::driver::split_frontmatter(&via_pipeline)
        .expect("split")
        .body;
    assert_eq!(
        normalize_trailing_newline(&via_gate),
        normalize_trailing_newline(body),
        "test_gate and CLI pipeline must agree"
    );
}

/// The freshly built `faber` binary that CLI-spawning tests run.
///
/// Integration-test targets get `CARGO_BIN_EXE_faber` from cargo, which builds
/// the binary before they run. Unit tests (lib and bin targets) do not, and a
/// plain `cargo test` never rebuilds `target/<profile>/faber` for them, so a
/// stale artifact would green or red these tests without testing the code
/// under change. Build it once per test process instead; a failed build fails
/// the test loudly, it never falls back to whatever binary is on disk.
pub(crate) fn faber_binary() -> PathBuf {
    if let Ok(path) = std::env::var("CARGO_BIN_EXE_faber") {
        return PathBuf::from(path);
    }
    static BUILT: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();
    BUILT.get_or_init(build_faber_binary).clone()
}

fn build_faber_binary() -> PathBuf {
    let cargo = std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into());
    let mut build = Command::new(cargo);
    build
        .args(["build", "--quiet", "-p", "faber", "--bin", "faber"])
        .current_dir(env!("CARGO_MANIFEST_DIR"));
    if !cfg!(debug_assertions) {
        build.arg("--release");
    }
    let status = build
        .status()
        .expect("spawn `cargo build -p faber --bin faber`");
    assert!(
        status.success(),
        "`cargo build -p faber --bin faber` failed; CLI-spawning tests need a fresh binary"
    );

    // The binary sits beside `deps/` of the running test executable (this
    // honors CARGO_TARGET_DIR and shared-target layouts).
    let exe = std::env::current_exe().expect("current test executable");
    let profile_dir = exe
        .parent()
        .and_then(|deps| deps.parent())
        .expect("test executable lives under <target>/<profile>/deps");
    let binary = profile_dir.join(if cfg!(windows) { "faber.exe" } else { "faber" });
    assert!(
        binary.is_file(),
        "built faber binary not found at {}",
        binary.display()
    );
    binary
}

pub(crate) fn run_faber_format_stdout(path: &Path) -> String {
    run_faber_format_stdout_with_args(&["format", "--stdout", path.to_str().expect("utf8 path")])
}

pub(crate) fn run_faber_format_stdout_with_args(args: &[&str]) -> String {
    let mut child = Command::new(faber_binary())
        .args(args)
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
    assert!(
        child.wait().expect("wait").success(),
        "faber format --stdout failed: {stderr}"
    );
    normalize_trailing_newline(&stdout)
}

/// Semantically valid block source (canonical reader-locale re-emit runs
/// semantic analysis, so locale regression fixtures must name real
/// identifiers). Latin-identity surface, read under the la reader (the
/// product-default en pack is pack-authoritative).
pub(crate) const VALID_BLOCK_SOURCE: &str = "+++ toml\nlocale = \"la\"\n\n+++ faber\nfunctio gradus(signatus x) → signatus {\n    si x ≻ 0 {\n        redde x\n    } sin x ≡ 0 {\n        redde 0\n    } secus {\n        redde 0 - x\n    }\n}\n";

pub(crate) const EN_TYPES_SOURCE: &str = "+++ toml\nlocale = \"en\"\n\n+++ faber\nfn pack(signed n, float x, string name, list<b8> buf) → string {\n    let signed count ← n\n    let float scale ← x\n    let string label ← name\n    let list<b8> payload ← buf\n    print count\n    print scale\n    print label\n    print payload.length()\n    return label\n}\n";

/// prior work: `faber format --stdout` on an en-frontmatter source must
/// keep English type spellings (the author engine relatinized them).
#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn format_cli_en_source_keeps_english_types() {
    let fixture = std::env::temp_dir().join("faber-format-en-types-cli.fab");
    fs::write(&fixture, EN_TYPES_SOURCE).expect("write en types fixture");

    let formatted = run_faber_format_stdout(&fixture);
    let _ = fs::remove_file(&fixture);

    let body = radix::module::driver::split_frontmatter(&formatted)
        .expect("split")
        .body;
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

/// Surface-faithful the other way: la source stays la through the CLI.
#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn format_cli_la_source_stays_latin() {
    let fixture = std::env::temp_dir().join("faber-format-la-types-cli.fab");
    fs::write(&fixture, VALID_BLOCK_SOURCE).expect("write la fixture");

    let formatted = run_faber_format_stdout(&fixture);
    let _ = fs::remove_file(&fixture);

    let body = radix::module::driver::split_frontmatter(&formatted)
        .expect("split")
        .body;
    assert!(
        body.contains("functio") && body.contains("numerus") && body.contains("redde"),
        "la format must keep Latin keyword and type spellings:\n{formatted}"
    );
    assert!(
        !code_only(body).contains("fn ") && !code_only(body).contains("int "),
        "la format must not anglicize the surface:\n{formatted}"
    );
    assert_canonical_reparses_with(body, "la types CLI --stdout", Some(&latin_pack()))
        .expect("reparse");
}

/// CLI format is idempotent: format(format(x)) is byte-identical to format(x).
#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn format_cli_en_source_is_idempotent() {
    let fixture = std::env::temp_dir().join("faber-format-en-idempotent.fab");
    fs::write(&fixture, EN_TYPES_SOURCE).expect("write en fixture");
    let first = run_faber_format_stdout(&fixture);
    fs::write(&fixture, &first).expect("rewrite first pass");
    let second = run_faber_format_stdout(&fixture);
    let _ = fs::remove_file(&fixture);
    assert_eq!(
        first, second,
        "format(format(x)) must equal format(x) via CLI"
    );
}

/// Verification plan step 5: CLI `format --stdout` on comment fixture re-parses.
#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn format_cli_comment_fixture_reparses() {
    let fixture = std::env::temp_dir().join("faber-format-comment-unit.fab");
    fs::write(
        &fixture,
        "+++ toml\nlocale = \"en\"\n\n+++ faber\n# lead comment\n\nmain {\n  print \"ok\"\n}\n",
    )
    .expect("write comment fixture");

    let formatted = run_faber_format_stdout(&fixture);
    let _ = fs::remove_file(&fixture);

    assert!(
        formatted.contains("# lead comment"),
        "CLI must preserve leading comment:\n{formatted}"
    );
    let body = radix::module::driver::split_frontmatter(&formatted)
        .expect("split")
        .body;
    assert_canonical_reparses_with(body, "comment CLI --stdout", Some(&english_pack()))
        .expect("reparse");
}

/// `--stdin` reads exactly one source document from stdin and prints the
/// formatted result to stdout — byte-identical to `--stdout` on the same
/// source (the same canonical pipeline, different input mode).
#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn format_stdin_roundtrip_matches_canonical_pipeline() {
    let source = "+++ toml\nlocale = \"la\"\n\n+++ faber\nincipit {\n  nota \"ok\"\n}\n";
    let fixture = std::env::temp_dir().join("faber-format-stdin-roundtrip.fab");
    fs::write(&fixture, source).expect("write roundtrip fixture");
    let expected = run_faber_format_stdout(&fixture);
    let _ = fs::remove_file(&fixture);

    let (stdout, stderr, success) = run_faber_format_stdin(source);
    assert!(success, "faber format --stdin must succeed: {stderr}");
    assert_eq!(
        normalize_trailing_newline(&stdout),
        expected,
        "--stdin output must match the --stdout canonical pipeline byte-exactly"
    );
    assert!(
        stdout.contains("incipit {"),
        "--stdin output must be the formatted source:\n{stdout}"
    );
}

/// The stdin path must honor an English frontmatter locale just like the file
/// path; otherwise the canonical emitter falls back to Latin and cannot parse
/// the English source at all.
#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn format_stdin_en_source_keeps_english_surface() {
    let (stdout, stderr, success) = run_faber_format_stdin(EN_TYPES_SOURCE);
    assert!(
        success,
        "faber format --stdin must accept en source: {stderr}"
    );
    let body = radix::module::driver::split_frontmatter(&stdout)
        .expect("split")
        .body;
    assert!(
        body.contains("fn pack(signed n, float x, string name, list<b8> buf)"),
        "en stdin format must keep the English surface:\n{stdout}"
    );
    assert!(
        !body.contains("functio pack(signatus n"),
        "en stdin format must not relatinize the source:\n{stdout}"
    );
    assert_canonical_reparses_with(body, "en types stdin", Some(&english_pack())).expect("reparse");
}

/// prior work: the named-tuple loss probe, verbatim. Labels are an
/// identity-erased alias layer, so canonical re-emission used to rewrite
/// `tuple<gx: int, gw: int>` to `tuple<int, int>` and `pair.gw` to `pair[1]`.
const NAMED_TUPLE_LABEL_PROBE: &str = "+++ toml\nlocale = \"en\"\n\n+++ faber\nmain {\n    let tuple<gx: signed, gw: int> pair ← tuple<gx: signed, gw: int> [1, 2]\n    print pair.gw\n}\n";

/// The live Gradus shape the loss was first found in
/// (`gradus/src/gradient.fab`): generic shape parameters, tensor element
/// types, a labeled tuple binding, and a by-label read. The genus field and
/// the generic return type also cover the named aggregate positions.
const GRADUS_SHAPED_TUPLE_LABEL_PROBE: &str = "+++ toml\nlocale = \"en\"\n\n+++ faber\nclass GradPack<size R, size C> {\n    mut tuple<grad_x: tensor<f32, [R, C]>, grad_w: tensor<f32, [R, C]>> grads\n}\n\nfn backward<size R, size C>(tensor<f32, [R, C]> x, tensor<f32, [R, C]> w) → tuple<grad_x: tensor<f32, [R, C]>, grad_w: tensor<f32, [R, C]>> {\n    let tuple<grad_x: tensor<f32, [R, C]>, grad_w: tensor<f32, [R, C]>> grads ← tuple<grad_x: tensor<f32, [R, C]>, grad_w: tensor<f32, [R, C]>> [x, w]\n    return grads\n}\n\nfn pick_w<size R, size C>(tensor<f32, [R, C]> x, tensor<f32, [R, C]> w) → tensor<f32, [R, C]> {\n    let tuple<grad_x: tensor<f32, [R, C]>, grad_w: tensor<f32, [R, C]>> grads ← tuple<grad_x: tensor<f32, [R, C]>, grad_w: tensor<f32, [R, C]>> [x, w]\n    return grads.grad_w\n}\n";

/// A source that already is canonical output must format to itself — for the
/// named-tuple probes that is exactly the labels-and-label-access assertion.
fn assert_format_fixed_point(source: &str, what: &str) -> String {
    let (stdout, stderr, success) = run_faber_format_stdin(source);
    assert!(success, "faber format --stdin must accept {what}: {stderr}");
    assert_eq!(
        stdout, source,
        "{what} must be a formatting fixed point:\n{stdout}"
    );
    stdout
}

#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn format_stdin_preserves_named_tuple_labels_and_label_access() {
    let formatted = assert_format_fixed_point(NAMED_TUPLE_LABEL_PROBE, "the named-tuple probe");
    for needle in ["tuple<gx: signed, gw: int>", "pair.gw"] {
        assert!(
            formatted.contains(needle),
            "named-tuple format must retain {needle:?}:\n{formatted}"
        );
    }
    assert!(
        !formatted.contains("pair[1]"),
        "named-tuple format must not rewrite the label read to an index:\n{formatted}"
    );
}

#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn format_stdin_preserves_gradus_shaped_generic_tuple_labels() {
    let formatted =
        assert_format_fixed_point(GRADUS_SHAPED_TUPLE_LABEL_PROBE, "the Gradus-shaped probe");
    for needle in [
        // Genus field annotation and local binding annotation.
        "tuple<grad_x: tensor<f32, [R, C]>, grad_w: tensor<f32, [R, C]>> grads",
        // By-label read.
        "grads.grad_w",
    ] {
        assert!(
            formatted.contains(needle),
            "Gradus-shaped format must retain {needle:?}:\n{formatted}"
        );
    }
    assert!(
        !formatted.contains("grads[1]"),
        "Gradus-shaped format must not rewrite the label read to an index:\n{formatted}"
    );
}

/// Comments inside expression-owned blocks (closure, comptime, trap bodies)
/// survive `faber format`. Closure and trap blocks are legal as an
/// initializer, a call argument and an expression statement. A comptime block
/// is legal only as a constant initializer (SEM064 elsewhere), so its three
/// legal initializer sites are a module constant, a block-level constant and a
/// class field default. Each source is canonical, so it must format to itself.
#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn format_stdin_preserves_comments_in_expression_owned_blocks() {
    const FRONT: &str = "+++ toml\nlocale = \"la\"\n\n+++ faber\n";
    const BODIES: [(&str, &str, &str); 3] = [
        // (kind, block-opening head, body statement)
        ("closure", "functio () → vacuum {", "tacet"),
        ("trap", "capta {", "1"),
        ("comptime", "praefixum {", "redde 1"),
    ];
    let mut cases: Vec<(String, String)> = Vec::new();
    for (kind, head, stmt) in BODIES {
        let block = |indent: &str| {
            format!(
                "{head}\n{indent}    # lead\n{indent}    {stmt}\n{indent}    # tail\n{indent}}}"
            )
        };
        if kind == "comptime" {
            cases.push((
                format!("{kind} module constant"),
                format!("{FRONT}fixum signatus x = {}\n", block("")),
            ));
            cases.push((
                format!("{kind} block-level constant"),
                format!(
                    "{FRONT}functio f() → signatus {{\n    fixum signatus x = {}\n    redde x\n}}\n",
                    block("    ")
                ),
            ));
            cases.push((
                format!("{kind} class field default"),
                format!(
                    "{FRONT}genus G {{\n    sit signatus x = {}\n}}\n",
                    block("    ")
                ),
            ));
            continue;
        }
        cases.push((
            format!("{kind} initializer"),
            format!(
                "{FRONT}functio f() → vacuum {{\n    sit ∪ g ← {}\n}}\n",
                block("    ")
            ),
        ));
        cases.push((
            format!("{kind} call argument"),
            format!(
                "{FRONT}functio h(∪ g) → vacuum {{\n    tacet\n}}\n\nfunctio f() → vacuum {{\n    h({})\n}}\n",
                block("    ")
            ),
        ));
        cases.push((
            format!("{kind} expression statement"),
            format!(
                "{FRONT}functio f() → vacuum {{\n    {}\n}}\n",
                block("    ")
            ),
        ));
    }
    assert_eq!(cases.len(), 9);
    for (what, source) in &cases {
        let formatted = assert_format_fixed_point(source, what);
        for comment in ["# lead", "# tail"] {
            assert!(
                formatted.contains(comment),
                "{what} must keep {comment:?}:\n{formatted}"
            );
        }
    }
}

fn run_faber_format_stdin(source: &str) -> (String, String, bool) {
    let mut child = Command::new(faber_binary())
        .args(["format", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn faber format --stdin");
    child
        .stdin
        .take()
        .expect("stdin")
        .write_all(source.as_bytes())
        .expect("write stdin source");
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
    let success = child.wait().expect("wait").success();
    (stdout, stderr, success)
}

/// `--stdout` is tightened to EXACTLY ONE input file — multiple files now
/// fail clearly instead of printing `=== path ===` separators.
#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn format_stdout_rejects_multiple_files() {
    let first = std::env::temp_dir().join("faber-format-multi-a.fab");
    let second = std::env::temp_dir().join("faber-format-multi-b.fab");
    fs::write(
        &first,
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nmain {\n  print \"a\"\n}\n",
    )
    .expect("write first fixture");
    fs::write(
        &second,
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nmain {\n  print \"b\"\n}\n",
    )
    .expect("write second fixture");

    let output = Command::new(faber_binary())
        .args(["format", "--stdout"])
        .arg(&first)
        .arg(&second)
        .output()
        .expect("run faber format --stdout with two files");
    let _ = fs::remove_file(&first);
    let _ = fs::remove_file(&second);

    assert!(
        !output.status.success(),
        "--stdout with multiple files must fail closed"
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("exactly one input file"),
        "the rejection must name the single-file contract: {stderr}"
    );
    assert!(
        stderr.contains("use --check or --write for multiple files")
            && !stderr.contains("in-place"),
        "the rejection must point at --check/--write, not an in-place default: {stderr}"
    );
    assert!(
        !stderr.contains("==="),
        "no separator output may survive the tightening: {stderr}"
    );
}

/// `--write` writes the formatted source back to the file, byte-identical to
/// what `--stdout` would print for the same file.
#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn format_write_flag_writes_in_place() {
    let fixture = std::env::temp_dir().join("faber-format-write-flag.fab");
    let unformatted = "+++ toml\nlocale = \"en\"\n\n+++ faber\nmain {\n  print \"ok\"\n}\n";
    fs::write(&fixture, unformatted).expect("write fixture");

    let expected = run_faber_format_stdout(&fixture);
    let output = Command::new(faber_binary())
        .args(["format", "--write"])
        .arg(&fixture)
        .output()
        .expect("run faber format --write");
    let rewritten = fs::read_to_string(&fixture).expect("read rewritten fixture");
    let _ = fs::remove_file(&fixture);

    assert!(
        output.status.success(),
        "faber format --write must succeed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(
        normalize_trailing_newline(&rewritten),
        expected,
        "--write must write the formatted source back in place"
    );
}

/// A leftover `[format]` table is an unknown manifest table (zero adopters;
/// D-A). Fail closed; do not silently ignore.
#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn format_legacy_format_table_fails_as_unknown_table() {
    let root = std::env::temp_dir().join("faber-format-legacy-format-table");
    let _ = fs::remove_dir_all(&root);
    fs::create_dir_all(root.join("src")).expect("create package src");
    fs::write(
        root.join("faber.toml"),
        "[package]\nname = \"format-pkg\"\nversion = \"0.1.0\"\nedition = \"0.1\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n\n[format]\npolicy = \"normalise-v1\"\n",
    )
    .expect("write faber.toml");
    let fixture = root.join("src").join("main.fab");
    fs::write(&fixture, EN_TYPES_SOURCE).expect("write source");

    let output = Command::new(faber_binary())
        .args(["format", "--stdout"])
        .arg(&fixture)
        .output()
        .expect("run faber format on leftover [format] package");
    let _ = fs::remove_dir_all(&root);

    assert!(
        !output.status.success(),
        "a leftover [format] table must fail as an unknown table"
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("format") || stderr.contains("unknown"),
        "the error must name the unknown table: {stderr}"
    );
}

#[test]
fn format_write_reprepends_exact_frontmatter_slice() {
    let path = example_path("reference/keyword/incipit/salve-munde.fab");
    let raw = fs::read_to_string(&path).expect("read");
    let formatted = canonical_cli_pipeline(&path);
    let original_split = radix::module::driver::split_frontmatter(&raw).expect("split source");
    let formatted_split =
        radix::module::driver::split_frontmatter(&formatted).expect("formatted split");
    assert_eq!(
        formatted_split.frontmatter_text,
        original_split.frontmatter_text
    );
    assert!(formatted.starts_with("+++ toml\nterm = \"incipit\""));
    assert!(
        formatted.find("+++ faber").expect("program marker")
            < formatted.find("+++ text stdout").expect("fixture marker")
    );
    assert!(formatted.contains("term = \"incipit\""));
    assert_canonical_reparses_with(
        formatted_split.body,
        "formatted salve-munde body",
        Some(&english_pack()),
    )
    .expect("reparse");
}

// ── normalize_trailing_newline ────────────────────────────────────────────

#[test]
fn normalize_trailing_newline_preserves_text_with_newline() {
    assert_eq!(normalize_trailing_newline("hello\n"), "hello\n");
}

#[test]
fn normalize_trailing_newline_removes_trailing_whitespace() {
    assert_eq!(normalize_trailing_newline("hello\n\n\n"), "hello\n");
}

#[test]
fn normalize_trailing_newline_adds_newline_to_text_without() {
    assert_eq!(normalize_trailing_newline("hello"), "hello\n");
}

#[test]
fn normalize_trailing_newline_handles_empty_string() {
    assert_eq!(normalize_trailing_newline(""), "");
}

#[test]
fn normalize_trailing_newline_handles_only_newlines() {
    assert_eq!(normalize_trailing_newline("\n\n\n"), "");
}

#[test]
fn normalize_trailing_newline_preserves_internal_newlines() {
    assert_eq!(
        normalize_trailing_newline("line1\nline2\n"),
        "line1\nline2\n"
    );
}

#[test]
fn normalize_trailing_newline_preserves_trailing_whitespace_lines() {
    assert_eq!(normalize_trailing_newline("text\n  \n"), "text\n  \n");
}

// ── formatted_source_for_write ─────────────────────────────────────────────

#[test]
fn formatted_source_for_write_without_frontmatter_returns_body_only() {
    let path = Path::new("test.fab");
    let raw = "incipit {\n  nota \"ok\"\n}\n";
    let formatted_body = "incipit {\n    nota \"ok\"\n}\n";
    let result = formatted_source_for_write(path, raw, formatted_body).expect("format source");
    assert_eq!(result, formatted_body);
}

#[test]
fn formatted_source_for_write_preserves_frontmatter_prefix() {
    let path = Path::new("test.fab");
    let raw = "+++\nterm = \"test\"\n+++\nincipit {\n  nota \"ok\"\n}\n";
    let formatted_body = "incipit {\n    nota \"ok\"\n}\n";
    let result = formatted_source_for_write(path, raw, formatted_body).expect("format source");
    assert!(result.starts_with("+++ toml\nterm = \"test\"\n\n+++ faber\n"));
    assert!(result.contains("incipit {"));
    assert_eq!(
        result,
        "+++ toml\nterm = \"test\"\n\n+++ faber\nincipit {\n    nota \"ok\"\n}\n"
    );
}

/// Every in-tree corpus reject exemplum whose header carries a `diagnostics = [...]`
/// oracle (folded there from its `.expected` sidecar, 2026-11-04) keeps that key
/// byte-identical through the write splice; their programs are designed to be
/// refused by analysis, so the splice — not a full format run — is the proof.
#[test]
#[ignore = "corpus-wide sweep; run with scripta/corpus-sweeps reject-oracle-headers"]
fn formatted_source_for_write_keeps_reject_oracle_headers_byte_identical() {
    let mut files = Vec::new();
    collect_fab_files(&example_path("."), &mut files);
    files.sort();
    let mut checked = 0;
    for path in files {
        let raw = fs::read_to_string(&path).expect("read exemplum");
        let Ok(split) = split_frontmatter(&raw) else {
            // The corpus also carries standalone test harnesses with non-module wrappers.
            // They are outside this source-preservation property.
            continue;
        };
        let Some(header) = split.frontmatter_text else {
            continue;
        };
        if !header.contains("\ndiagnostics = [") && !header.starts_with("diagnostics = [") {
            continue;
        }
        let spliced =
            formatted_source_for_write(&path, &raw, split.body).expect("splice keeps the document");
        assert_eq!(spliced, raw, "header would change: {}", path.display());
        checked += 1;
    }
    assert!(
        checked >= 48,
        "expected the folded reject exempla, found {checked}"
    );
}

fn collect_fab_files(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in fs::read_dir(dir).expect("read corpus directory") {
        let entry = entry.expect("dir entry");
        let path = entry.path();
        if path.is_dir() {
            collect_fab_files(&path, out);
        } else if path.extension().and_then(|ext| ext.to_str()) == Some("fab") {
            out.push(path);
        }
    }
}

#[test]
fn formatted_source_for_write_keeps_sections_on_both_sides_of_the_program() {
    let path = Path::new("test.fab");
    let raw = "+++ toml\r\nlocale = \"en\"\r\n\r\n+++ text stdin\r\n  in  \r\n+++ faber\nmain {\n  print 1\n}\n\n\n+++ text stdout\r\n1  \r\n";
    let result = formatted_source_for_write(path, raw, "main {\n    print 1\n}\n").expect("format");
    assert_eq!(
        result,
        "+++ toml\r\nlocale = \"en\"\r\n\n+++ faber\nmain {\n    print 1\n}\n\n+++ text stdin\r\n  in  \r\n\n+++ text stdout\r\n1  \r\n"
    );
    // A second pass is a fixed point.
    assert_eq!(
        formatted_source_for_write(path, &result, "main {\n    print 1\n}\n").expect("reformat"),
        result
    );
}

#[test]
fn formatted_source_for_write_keeps_sections_after_code_first_and_legacy_programs() {
    let path = Path::new("test.fab");
    let code_first = "main {\n  print 4\n}\n+++ text stdout\n4\n";
    assert_eq!(
        formatted_source_for_write(path, code_first, "main {\n    print 4\n}\n").expect("format"),
        "main {\n    print 4\n}\n\n+++ text stdout\n4\n"
    );
    let legacy = "+++\nlocale = \"en\"\n+++\nmain {}\n+++ text stdout\n\n";
    // The bare pair is re-labelled, TOML bytes unchanged except the one blank
    // line before the `+++ faber` marker (blank-line ruling, 2026-11-04).
    assert_eq!(
        formatted_source_for_write(path, legacy, "main {}\n").expect("format"),
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nmain {}\n\n+++ text stdout\n\n"
    );
    // A header-only document is re-labelled too (operator direction 2026-11-05).
    let legacy_only = "+++\nlocale = \"en\"\n+++\nmain {}\n";
    assert_eq!(
        formatted_source_for_write(path, legacy_only, "main {}\n").expect("format"),
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nmain {}\n"
    );
}

#[test]
fn formatted_source_for_write_round_trips_an_empty_section_before_the_program() {
    // An empty text section is an oracle (exactly-empty output, operator decision
    // 2026-11-04), so formatting must keep it an empty section: the marker stays
    // and the body stays empty — neither dropped nor filled.
    let path = Path::new("test.fab");
    let raw = "+++ toml\nlocale = \"la\"\n\n+++ text stdout\n\n+++ text stderr\n\n+++ faber\nincipit {\n}\n";
    let result = formatted_source_for_write(path, raw, "incipit {\n}\n").expect("format");
    let expected = "+++ toml\nlocale = \"la\"\n\n+++ faber\nincipit {\n}\n\n+++ text stdout\n\n+++ text stderr\n";
    assert_eq!(result, expected);
    // A second pass is a fixed point.
    assert_eq!(
        formatted_source_for_write(path, &result, "incipit {\n}\n").expect("reformat"),
        result
    );
}

#[test]
fn converted_source_for_write_adds_a_labelled_header_to_a_sections_first_file() {
    let path = Path::new("test.fab");
    let raw = "+++ text stdout\nverum\n+++ faber\nincipit {}\n";
    assert_eq!(
        converted_source_for_write(path, raw, "incipit {}\n", "la").expect("convert"),
        "+++ toml\nlocale = \"la\"\n\n+++ faber\nincipit {}\n\n+++ text stdout\nverum\n"
    );
    let code_first = "main {}\n+++ text stdout\nx\n";
    assert_eq!(
        converted_source_for_write(path, code_first, "main {}\n", "en").expect("convert"),
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nmain {}\n\n+++ text stdout\nx\n"
    );
}

#[test]
fn formatted_source_for_write_rejects_bad_frontmatter() {
    let path = Path::new("test.fab");
    // Missing closing +++
    let raw = "+++\nterm = \"test\"\nincipit {\n  nota \"ok\"\n}\n";
    let formatted_body = "incipit {\n    nota \"ok\"\n}\n";
    let result = formatted_source_for_write(path, raw, formatted_body);
    assert!(result.is_err());
}

// ── normalize_trailing_newline edge cases ─────────────────────────────────

#[test]
fn normalize_trailing_newline_handles_mixed_whitespace() {
    assert_eq!(normalize_trailing_newline("text\n \t \n"), "text\n \t \n");
}

// ── formatted_source_for_write edge cases ─────────────────────────────────

#[test]
fn formatted_source_for_write_rejects_a_header_without_a_program() {
    // The legacy pair is `+++ toml` … `+++ faber`, and an empty program section is an error.
    let path = Path::new("test.fab");
    let raw = "+++\nterm = \"test\"\n+++\n";
    assert!(formatted_source_for_write(path, raw, "").is_err());
}

#[test]
fn formatted_source_for_write_handles_no_frontmatter_with_empty_raw() {
    let path = Path::new("test.fab");
    let result = formatted_source_for_write(path, "", "").expect("format source");
    assert_eq!(result, "");
}

// ── FD-1: formatting preserves test-suite constructs ─────────────────────

/// A suite hook and a test case, both retained through Faber re-emission.
pub(crate) const HOOK_SOURCE: &str = "+++ toml\nlocale = \"en\"\n\n+++ faber\ndescribe \"hooks\" {\n    setup {\n        print \"before each\"\n    }\n    test \"sample\" {\n        assert true\n    }\n}\n\nmain {}\n";

pub(crate) fn assert_invalid_frontmatter_diagnostic(path: &Path, source: &str) {
    let diagnostic = match format_session(path, None, source) {
        Err(diagnostic) => diagnostic,
        Ok(_) => panic!("invalid frontmatter must be rejected"),
    };
    assert_eq!(
        diagnostic.diagnostic_id,
        Some(DiagnosticId::InvalidFrontmatter)
    );
}

/// A top-level statement beside an explicit `main`: analysis rejects it
/// (`SEM008:top_level_statement_beside_entry`) before format can drop it.
const BESIDE_SOURCE: &str = "+++ toml\nlocale = \"en\"\n\n+++ faber\nconst signed aetas = 25\n\nif aetas ∈ 0‥100 {\n    print \"in range\"\n}\n\nmain {\n    print \"main\"\n}\n";

/// The hook fixture without the hook: nothing is lost, so format succeeds.
const CONTROL_SOURCE: &str = "+++ toml\nlocale = \"en\"\n\n+++ faber\nconst signed aetas = 25\n\ndescribe \"plain\" {\n    test \"sample\" {\n        assert true\n    }\n}\n\nmain {\n    print \"main\"\n}\n";

/// A hook in a suite with no test case cannot be represented in emitted HIR;
/// re-emission must refuse instead of silently deleting the only suite member.
const HOOK_ONLY_SOURCE: &str = "+++ toml\nlocale = \"en\"\n\n+++ faber\ndescribe \"hooks\" {\n    setup {\n        print \"before each\"\n    }\n}\n\nmain {}\n";

pub(crate) fn run_faber_capture(args: &[&str], stdin: Option<&str>) -> std::process::Output {
    let mut child = Command::new(faber_binary())
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn faber");
    let mut pipe = child.stdin.take().expect("stdin");
    if let Some(text) = stdin {
        pipe.write_all(text.as_bytes()).expect("write stdin");
    }
    drop(pipe);
    child.wait_with_output().expect("wait for faber")
}

fn assert_suite_hooks_present(source: &str) {
    for construct in [
        "describe \"hooks\"",
        "setup {",
        "test \"sample\"",
        "assert true",
    ] {
        assert!(source.contains(construct), "missing {construct}:\n{source}");
    }
}

#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn format_preserves_suite_hooks_in_every_mode() {
    let dir = tempfile::tempdir().expect("create scratch");
    let path = dir.path().join("hooks.fab");
    let path_arg = path.to_str().expect("utf8 path");

    fs::write(&path, HOOK_SOURCE).expect("write fixture");
    let report = run_faber_capture(&["format", path_arg], None);
    assert_eq!(report.status.code(), Some(1), "report mode measures drift");
    assert!(String::from_utf8_lossy(&report.stdout).contains("would reformat"));
    assert!(report.stderr.is_empty());
    assert_eq!(
        fs::read_to_string(&path).expect("unchanged input"),
        HOOK_SOURCE
    );

    let check = run_faber_capture(&["format", "--check", path_arg], None);
    assert_eq!(check.status.code(), Some(1), "check mode measures drift");
    assert!(String::from_utf8_lossy(&check.stdout).contains("would be reformatted"));
    assert!(check.stderr.is_empty());
    assert_eq!(
        fs::read_to_string(&path).expect("unchanged input"),
        HOOK_SOURCE
    );

    let stdout = run_faber_capture(&["format", "--stdout", path_arg], None);
    assert!(
        stdout.status.success(),
        "{}",
        String::from_utf8_lossy(&stdout.stderr)
    );
    assert_suite_hooks_present(&String::from_utf8_lossy(&stdout.stdout));
    assert_eq!(
        fs::read_to_string(&path).expect("unchanged input"),
        HOOK_SOURCE
    );

    let stdin = run_faber_capture(&["format", "-"], Some(HOOK_SOURCE));
    assert!(
        stdin.status.success(),
        "{}",
        String::from_utf8_lossy(&stdin.stderr)
    );
    assert_suite_hooks_present(&String::from_utf8_lossy(&stdin.stdout));

    let write = run_faber_capture(&["format", "--write", path_arg], None);
    assert!(
        write.status.success(),
        "{}",
        String::from_utf8_lossy(&write.stderr)
    );
    let written = fs::read_to_string(&path).expect("read formatted file");
    assert_suite_hooks_present(&written);
    assert_ne!(
        written, HOOK_SOURCE,
        "write mode applies the canonical layout"
    );
}

#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn format_refuses_hook_loss() {
    let dir = tempfile::tempdir().expect("create scratch");
    let path = dir.path().join("hook-only.fab");
    let path_arg = path.to_str().expect("utf8 path");
    fs::write(&path, HOOK_ONLY_SOURCE).expect("write fixture");

    let mut session = format_session(&path, None, HOOK_ONLY_SOURCE).expect("format session");
    session.config.preserve_imported_param_access_markers = true;
    let emit_pack = session
        .config
        .locale_pack
        .as_ref()
        .expect("format emission locale pack");
    let result = reemit_faber(&session, emit_pack, path_arg, HOOK_ONLY_SOURCE);
    let refusal = result
        .diagnostics
        .iter()
        .find(|diagnostic| diagnostic.diagnostic_id == Some(DiagnosticId::AstConstructDropped))
        .expect("hook loss must have a structure-loss diagnostic");
    let lost = refusal
        .args
        .iter()
        .find(|fact| fact.name == "lost")
        .expect("structure-loss diagnostic must include lost constructs");
    assert!(
        lost.value
            .split(", ")
            .any(|construct| construct.starts_with("/hooks hook:")),
        "structured loss facts must identify the suite whose hook was dropped: {lost:?}"
    );

    let output = run_faber_capture(&["format", "--stdout", path_arg], None);
    assert!(!output.status.success(), "format must refuse hook loss");
    assert!(output.stdout.is_empty(), "refused output must not escape");

    assert_eq!(
        fs::read_to_string(&path).expect("read back"),
        HOOK_ONLY_SOURCE
    );
}

#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn format_refuses_top_level_statement_loss() {
    let dir = tempfile::tempdir().expect("create scratch");
    let path = dir.path().join("beside.fab");
    let path_arg = path.to_str().expect("utf8 path");
    fs::write(&path, BESIDE_SOURCE).expect("write fixture");

    for (mode, args, prints_summary) in [
        ("default", vec!["format", path_arg], true),
        ("--write", vec!["format", "--write", path_arg], true),
        ("--stdout", vec!["format", "--stdout", path_arg], false),
        ("--check", vec!["format", "--check", path_arg], true),
        ("check", vec!["check", path_arg], false),
    ] {
        let output = run_faber_capture(&args, None);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            !output.status.success(),
            "beside: {mode} must exit non-zero:\n{stderr}"
        );
        // ALLOW_DIAGNOSTIC_RENDER_TEXT: subprocess CLI stderr renderer contract.
        assert!(
            stderr.contains(&format!(
                "error[{}]",
                DiagnosticId::TopLevelStatementBesideEntry.code()
            )),
            "beside: {mode} must name the {} error:\n{stderr}",
            DiagnosticId::TopLevelStatementBesideEntry.code()
        );
        let stdout = String::from_utf8_lossy(&output.stdout);
        if prints_summary {
            // The program is analysis-rejected, so `format` reports a header-only
            // outcome (operator ruling 2026-11-04): the header is untouched here
            // (legacy bare pair, no sections), the program refusal is counted.
            assert!(
                stdout.lines().count() == 1
                    && stdout.contains("1 header-formatted (program refused)"),
                "beside: {mode} must print only the header-only count:\n{stdout}"
            );
        } else {
            assert!(
                output.stdout.is_empty(),
                "beside: {mode} must print nothing to stdout"
            );
        }
    }
    assert_eq!(
        fs::read_to_string(&path).expect("read back"),
        BESIDE_SOURCE,
        "beside: the file must stay byte-identical"
    );
}

#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn format_control_file_unchanged() {
    let dir = tempfile::tempdir().expect("create scratch");
    let path = dir.path().join("control.fab");
    let path_arg = path.to_str().expect("utf8 path");
    fs::write(&path, CONTROL_SOURCE).expect("write fixture");

    let stdout_mode = run_faber_capture(&["format", "--stdout", path_arg], None);
    assert!(
        stdout_mode.status.success(),
        "control must format: {}",
        String::from_utf8_lossy(&stdout_mode.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&stdout_mode.stdout), CONTROL_SOURCE);

    let in_place = run_faber_capture(&["format", "--write", path_arg], None);
    assert!(in_place.status.success(), "control must format in place");
    assert_eq!(
        fs::read_to_string(&path).expect("read back"),
        CONTROL_SOURCE
    );
}

/// prior work: `faber format` keeps the authored `⊺` glyph, including on
/// a compound receiver (which re-emits parenthesized), spaces an adjacent
/// `b⊺` to the canonical single space, never rewrites the glyph to the
/// `.transpose()` method form, and is idempotent.
#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn format_cli_keeps_the_transpose_glyph() {
    let source = "+++ toml\nlocale = \"en\"\n\n+++ faber\nfn product_transposed(tensor<f32, [2, 2]> a, tensor<f32, [2, 2]> b) → tensor<f32, [2, 2]> {\n    return (a ⋅ b) ⊺.materialize()\n}\n\nfn flipped(tensor<f32, [2, 2]> a) → tensor<f32, [2, 2]> {\n    return a ⊺.materialize()\n}\n\nfn adjacent(tensor<f32, [2, 2]> b) → tensor<f32, [2, 2]> {\n    return b⊺.materialize()\n}\n";
    let fixture = std::env::temp_dir().join("faber-format-glyph-transpose-cli.fab");
    fs::write(&fixture, source).expect("write glyph transpose fixture");

    let formatted = run_faber_format_stdout(&fixture);

    let body = radix::module::driver::split_frontmatter(&formatted)
        .expect("split")
        .body;
    assert!(
        body.lines()
            .any(|line| line.trim() == "return (a ⋅ b) ⊺.materialize()"),
        "format must keep the complete compound-receiver glyph expression:\n{formatted}"
    );
    assert!(
        body.lines()
            .any(|line| line.trim() == "return a ⊺.materialize()"),
        "format must keep the complete atomic-receiver glyph expression:\n{formatted}"
    );
    assert!(
        body.lines()
            .any(|line| line.trim() == "return b ⊺.materialize()"),
        "format must respace an adjacent authored `b⊺` to the canonical `b ⊺`:\n{formatted}"
    );
    assert!(
        !body.contains("transpose("),
        "format must not rewrite the glyph to a method call:\n{formatted}"
    );
    assert_canonical_reparses_with(body, "glyph transpose CLI --stdout", Some(&english_pack()))
        .expect("reparse");

    // Idempotence: formatting the formatted output changes nothing.
    let again_fixture = std::env::temp_dir().join("faber-format-glyph-transpose-cli-again.fab");
    fs::write(&again_fixture, &formatted).expect("write formatted glyph fixture");
    let again = run_faber_format_stdout(&again_fixture);
    let _ = fs::remove_file(&again_fixture);
    let _ = fs::remove_file(&fixture);
    assert_eq!(
        again, formatted,
        "format must be idempotent on the glyph source"
    );
}

/// An authored explicit `.transpose()` method call is not rewritten either:
/// `faber format` keeps it byte-identically (the glyph is sugar for it, not
/// the other way around).
#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn format_cli_keeps_the_explicit_transpose_method() {
    let source = "+++ toml\nlocale = \"en\"\n\n+++ faber\nfn explicit(tensor<f32, [2, 2]> a) → tensor<f32, [2, 2]> {\n    return a.transpose().materialize()\n}\n";
    let fixture = std::env::temp_dir().join("faber-format-transpose-method-cli.fab");
    fs::write(&fixture, source).expect("write transpose method fixture");

    let formatted = run_faber_format_stdout(&fixture);
    let _ = fs::remove_file(&fixture);
    assert_eq!(
        formatted, source,
        "format must keep an explicit .transpose() method call byte-identical"
    );
}

/// `faber convert` carries the `⊺` glyph across locales with the canonical
/// spacing, respaces an adjacent authored form, and keeps an explicit
/// `.transpose()` method call.
#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn convert_keeps_the_transpose_glyph_across_locales() {
    let source = "+++ toml\nlocale = \"en\"\n\n+++ faber\nfn flipped(tensor<f32, [2, 2]> a) → tensor<f32, [2, 2]> {\n    return a ⊺.materialize()\n}\n\nfn adjacent(tensor<f32, [2, 2]> b) → tensor<f32, [2, 2]> {\n    return b⊺.materialize()\n}\n\nfn explicit(tensor<f32, [2, 2]> c) → tensor<f32, [2, 2]> {\n    return c.transpose().materialize()\n}\n";
    let (stdout, stderr, success) =
        run_faber_capture_stdout(&["convert", "--from", "en", "--to", "la", "-"], source);
    assert!(success, "{stderr}");
    assert!(stdout.contains("redde a ⊺.materialize()"), "{stdout}");
    assert!(stdout.contains("redde b ⊺.materialize()"), "{stdout}");
    assert!(
        stdout.contains("redde c.transpose().materialize()"),
        "{stdout}"
    );
}

/// prior work: the glyph id set covers the rounding delimiters and the
/// transpose suffix alike, so `faber format` keeps `⌊x⌋`, `⌈x⌉`, `⌊x⌉` and `⊺`
/// exactly as authored in both code locales: the output equals the input and
/// re-parses.
#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn format_cli_round_trips_rounding_and_transpose_glyphs() {
    let english = "+++ toml\nlocale = \"en\"\n\n+++ faber\nfn flipped(tensor<f32, [2, 2]> a) → tensor<f32, [2, 2]> {\n    return a ⊺.materialize()\n}\n\nmain {\n    let float half ← 2.5\n    print ⌊half⌋\n    print ⌈half⌉\n    print ⌊half⌉\n}\n";
    let latin = "+++ toml\nlocale = \"la\"\n\n+++ faber\nfunctio versa(tensor<f32, [2, 2]> a) → tensor<f32, [2, 2]> {\n    redde a ⊺.materialize()\n}\n\nincipit {\n    sit fractus dimidium ← 2.5\n    nota ⌊dimidium⌋\n    nota ⌈dimidium⌉\n    nota ⌊dimidium⌉\n}\n";

    for (locale, source, pack) in [("en", english, english_pack()), ("la", latin, latin_pack())] {
        let fixture =
            std::env::temp_dir().join(format!("faber-format-glyph-roundtrip-{locale}.fab"));
        fs::write(&fixture, source).expect("write glyph round-trip fixture");

        let formatted = run_faber_format_stdout(&fixture);
        let _ = fs::remove_file(&fixture);

        assert_eq!(
            formatted, source,
            "format must be byte-identical for the {locale} glyph source"
        );
        let body = radix::module::driver::split_frontmatter(&formatted)
            .expect("split")
            .body;
        assert_canonical_reparses_with(body, "glyph round-trip CLI --stdout", Some(&pack))
            .expect("reparse");
    }
}

/// prior work: `faber format` keeps an authored in-place numeric twin
/// (`a.add(2)`) instead of respelling it as the desugared `a ← a + 2`.
#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn format_cli_keeps_the_in_place_numeric_twin() {
    let source = "+++ toml\nlocale = \"en\"\n\n+++ faber\nmain {\n    mut signed a ← 1\n    a.add(2)\n    a.negate()\n    print a\n}\n";
    let fixture = std::env::temp_dir().join("faber-format-numeric-twin-cli.fab");
    fs::write(&fixture, source).expect("write numeric twin fixture");

    let formatted = run_faber_format_stdout(&fixture);
    let _ = fs::remove_file(&fixture);

    let body = radix::module::driver::split_frontmatter(&formatted)
        .expect("split")
        .body;
    assert!(
        body.contains("a.add(2)") && body.contains("a.negate()"),
        "format must keep the in-place twin method spelling:\n{formatted}"
    );
    assert!(
        !body.contains("a ← a"),
        "format must not respell the twin as an assignment:\n{formatted}"
    );
    assert_canonical_reparses_with(body, "numeric twin CLI --stdout", Some(&english_pack()))
        .expect("reparse");
}

// ── FMT-1: report by default, `--write` applies ───────────────────────────

/// Drifted source: formats to a different (canonical) layout.
const DRIFT_SOURCE: &str = "+++ toml\nlocale = \"en\"\n\n+++ faber\nmain {\n  print \"ok\"\n}\n";

fn run_faber_in(dir: &Path, args: &[&str]) -> std::process::Output {
    Command::new(faber_binary())
        .args(args)
        .current_dir(dir)
        .stdin(Stdio::null())
        .output()
        .expect("run faber")
}

fn stdout_lines(output: &std::process::Output) -> Vec<String> {
    String::from_utf8_lossy(&output.stdout)
        .lines()
        .map(str::to_owned)
        .collect()
}

/// Back-date a file so a later write is observable through its mtime.
fn backdate(path: &Path) -> std::time::SystemTime {
    let past = std::time::SystemTime::now() - std::time::Duration::from_secs(3600);
    fs::OpenOptions::new()
        .write(true)
        .open(path)
        .expect("open for mtime")
        .set_modified(past)
        .expect("set mtime");
    fs::metadata(path)
        .expect("metadata")
        .modified()
        .expect("mtime")
}

#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn format_default_reports_drift_and_writes_nothing() {
    let dir = tempfile::tempdir().expect("create scratch");
    let path = dir.path().join("drift.fab");
    fs::write(&path, DRIFT_SOURCE).expect("write fixture");
    let before = backdate(&path);
    let path_arg = path.to_str().expect("utf8 path");

    let output = run_faber_capture(&["format", path_arg], None);
    assert_eq!(output.status.code(), Some(1), "drift exits 1");
    assert_eq!(
        stdout_lines(&output),
        vec![
            format!("would reformat {path_arg}"),
            "1 of 1 files would be reformatted; rerun with --write to apply".to_owned(),
        ]
    );
    assert_eq!(fs::read_to_string(&path).expect("read"), DRIFT_SOURCE);
    assert_eq!(
        fs::metadata(&path)
            .expect("metadata")
            .modified()
            .expect("mtime"),
        before,
        "report mode must not touch the file"
    );

    // `--check` is the explicit spelling of the default.
    let checked = run_faber_capture(&["format", "--check", path_arg], None);
    assert_eq!(checked.status.code(), Some(1));
    assert_eq!(stdout_lines(&checked), stdout_lines(&output));
}

#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn format_default_on_formatted_file_exits_zero() {
    let dir = tempfile::tempdir().expect("create scratch");
    let path = dir.path().join("clean.fab");
    fs::write(&path, CONTROL_SOURCE).expect("write fixture");

    let output = run_faber_capture(&["format", path.to_str().expect("utf8 path")], None);
    assert_eq!(output.status.code(), Some(0));
    assert_eq!(stdout_lines(&output), vec!["1 files already formatted"]);
}

#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn format_write_writes_only_changed_files() {
    let dir = tempfile::tempdir().expect("create scratch");
    let drift = dir.path().join("a-drift.fab");
    let clean = dir.path().join("b-clean.fab");
    fs::write(&drift, DRIFT_SOURCE).expect("write drift");
    fs::write(&clean, CONTROL_SOURCE).expect("write clean");
    let clean_mtime = backdate(&clean);
    let drift_arg = drift.to_str().expect("utf8 path");
    let clean_arg = clean.to_str().expect("utf8 path");

    let output = run_faber_capture(&["format", "--write", drift_arg, clean_arg], None);
    assert_eq!(output.status.code(), Some(0));
    assert_eq!(
        stdout_lines(&output),
        vec![
            format!("formatted {drift_arg}"),
            "formatted 1 of 2 files".to_owned(),
        ]
    );
    assert_ne!(fs::read_to_string(&drift).expect("read"), DRIFT_SOURCE);
    assert_eq!(fs::read_to_string(&clean).expect("read"), CONTROL_SOURCE);
    assert_eq!(
        fs::metadata(&clean)
            .expect("metadata")
            .modified()
            .expect("mtime"),
        clean_mtime,
        "an unchanged file must not be touched"
    );

    // A second run has nothing left to do.
    let again = run_faber_capture(&["format", "--write", drift_arg, clean_arg], None);
    assert_eq!(again.status.code(), Some(0));
    assert_eq!(stdout_lines(&again), vec!["formatted 0 of 2 files"]);
}

#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn format_without_paths_reports_the_current_directory() {
    let dir = tempfile::tempdir().expect("create scratch");
    let path = dir.path().join("drift.fab");
    fs::write(&path, DRIFT_SOURCE).expect("write fixture");

    let output = run_faber_in(dir.path(), &["format"]);
    assert_eq!(output.status.code(), Some(1));
    let lines = stdout_lines(&output);
    assert_eq!(lines.len(), 2, "{lines:?}");
    assert!(lines[0].starts_with("would reformat ") && lines[0].ends_with("drift.fab"));
    assert_eq!(fs::read_to_string(&path).expect("read"), DRIFT_SOURCE);

    let written = run_faber_in(dir.path(), &["format", "--write"]);
    assert_eq!(written.status.code(), Some(0));
    assert_ne!(fs::read_to_string(&path).expect("read"), DRIFT_SOURCE);
}

#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn format_text_modes_print_no_summary() {
    let dir = tempfile::tempdir().expect("create scratch");
    let path = dir.path().join("drift.fab");
    fs::write(&path, DRIFT_SOURCE).expect("write fixture");

    let stdout_mode = run_faber_capture(
        &["format", "--stdout", path.to_str().expect("utf8 path")],
        None,
    );
    assert_eq!(stdout_mode.status.code(), Some(0));
    let text = String::from_utf8_lossy(&stdout_mode.stdout);
    assert!(
        text.starts_with("+++") && !text.contains("reformat"),
        "{text}"
    );
    assert_eq!(fs::read_to_string(&path).expect("read"), DRIFT_SOURCE);

    let stdin_mode = run_faber_capture(&["format", "-"], Some(DRIFT_SOURCE));
    assert_eq!(stdin_mode.status.code(), Some(0));
    assert_eq!(stdin_mode.stdout, stdout_mode.stdout);
}

#[test]
#[ignore = "toolchain test: spawns cc, rustc, xcrun; run with scripta/toolchain-tests"]
fn format_usage_errors_exit_sixty_four() {
    let output = run_faber_capture(&["format", "--write", "--check", "x.fab"], None);
    assert_eq!(output.status.code(), Some(64));
}

// ── membership-glyph 3a: `∈` / `∉` survive the format round trip ──────────

const MEMBERSHIP_EN_SOURCE: &str = "+++ toml\nlocale = \"en\"\n\n+++ faber\nmain {\n    let list<signed> xs ← [1, 2]\n    if 1 ∈ xs {\n        print \"in\"\n    }\n    if 3 ∉ xs {\n        print \"out\"\n    }\n    if 5 ∉ 0 ‥ 10 {\n        print \"outside\"\n    }\n}\n";

#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn format_stdin_keeps_membership_glyphs_at_the_source_locale() {
    let (stdout, stderr, success) = run_faber_format_stdin(MEMBERSHIP_EN_SOURCE);
    assert!(success, "faber format --stdin must accept ∈/∉: {stderr}");
    let body = radix::module::driver::split_frontmatter(&stdout)
        .expect("split")
        .body;
    assert!(body.contains("if 1 ∈ xs {"), "∈ must be kept:\n{stdout}");
    assert!(body.contains("if 3 ∉ xs {"), "∉ must be kept:\n{stdout}");
    assert!(
        body.contains("if 5 ∉ 0 ‥ 10 {"),
        "range ∉ must be kept:\n{stdout}"
    );
    assert!(
        !body.contains("inter") && !body.contains("between"),
        "no keyword spelling may appear:\n{stdout}"
    );
    assert_eq!(
        assert_format_fixed_point(MEMBERSHIP_EN_SOURCE, "membership glyphs"),
        stdout
    );
}

#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn format_stdin_keeps_a_negated_glyph_membership_as_a_negation() {
    // `not (x ∈ xs)` is a unary not over `∈`: the glyph is printed and the
    // negation stays a negation (no `∉` is invented).
    let source = "+++ toml\nlocale = \"en\"\n\n+++ faber\nmain {\n    let list<signed> xs ← [1, 2]\n    if ¬ (3 ∈ xs) {\n        print \"out\"\n    }\n}\n";
    let (stdout, stderr, success) = run_faber_format_stdin(source);
    assert!(success, "{stderr}");
    assert!(stdout.contains("if ¬ (3 ∈ xs) {"), "{stdout}");
}

#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn convert_keeps_membership_glyphs_across_locales() {
    let (stdout, stderr, success) = run_faber_capture_stdout(
        &["convert", "--from", "en", "--to", "la", "-"],
        MEMBERSHIP_EN_SOURCE,
    );
    assert!(success, "{stderr}");
    assert!(stdout.contains("si 1 ∈ xs {"), "{stdout}");
    assert!(stdout.contains("si 3 ∉ xs {"), "{stdout}");
    assert!(stdout.contains("si 5 ∉ 0 ‥ 10 {"), "{stdout}");
}

fn run_faber_capture_stdout(args: &[&str], stdin: &str) -> (String, String, bool) {
    let output = run_faber_capture(args, Some(stdin));
    (
        String::from_utf8_lossy(&output.stdout).into_owned(),
        String::from_utf8_lossy(&output.stderr).into_owned(),
        output.status.success(),
    )
}

// `faber format --width N` precedence and command wiring.

const WIDTH_SOURCE: &str = "functio f(textus alpha, textus beta, textus gamma, textus delta) → textus {\n    redde alpha\n}\n";

fn width_package(width_line: &str) -> tempfile::TempDir {
    let dir = tempfile::tempdir().expect("create scratch");
    fs::write(
        dir.path().join("faber.toml"),
        format!(
            "[package]\nname = \"w\"\nversion = \"0.1.0\"\nedition = \"1\"\n\n[paths]\nentry = \"main.fab\"\n\n[build]\nkind = \"bin\"\n\n[locale]\nlocale = \"la\"\n{width_line}"
        ),
    )
    .expect("write manifest");
    fs::write(dir.path().join("main.fab"), WIDTH_SOURCE).expect("write source");
    dir
}

fn stdout_of(output: &std::process::Output) -> String {
    String::from_utf8_lossy(&output.stdout).into_owned()
}

fn max_line(text: &str) -> usize {
    text.lines()
        .map(|line| line.chars().count())
        .max()
        .unwrap_or(0)
}

#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn format_width_precedence_flag_then_manifest_then_none() {
    let with_key = width_package("\n[format]\nwidth = 50\n");
    let path = with_key.path().join("main.fab");
    let path_arg = path.to_str().expect("utf8 path");

    // The manifest width applies without a flag.
    let manifest = run_faber_capture(&["format", "--stdout", path_arg], None);
    assert!(manifest.status.success(), "{manifest:?}");
    let manifest_out = stdout_of(&manifest);
    assert!(max_line(&manifest_out) <= 50, "{manifest_out}");
    assert!(manifest_out.lines().count() > WIDTH_SOURCE.lines().count());

    // The flag wins over the manifest, wider or narrower.
    let wide = run_faber_capture(&["format", "--stdout", "--width", "500", path_arg], None);
    assert_eq!(
        stdout_of(&wide).lines().count(),
        WIDTH_SOURCE.lines().count()
    );
    let narrow = run_faber_capture(&["format", "--stdout", "--width", "30", path_arg], None);
    assert!(
        stdout_of(&narrow).lines().count() > manifest_out.lines().count(),
        "{narrow:?}"
    );

    // With neither, nothing wraps.
    let without = width_package("");
    let path = without.path().join("main.fab");
    let plain = run_faber_capture(&["format", "--stdout", path.to_str().expect("utf8")], None);
    assert!(plain.status.success(), "{plain:?}");
    assert!(
        stdout_of(&plain).contains(
            "functio f(textus alpha, textus beta, textus gamma, textus delta) → textus {"
        )
    );
}

#[test]
#[ignore = "toolchain test: spawns cc, rustc, xcrun; run with scripta/toolchain-tests"]
fn format_width_invalid_manifest_value_is_refused() {
    let dir = width_package("\n[format]\nwidth = 0\n");
    let path = dir.path().join("main.fab");
    let output = run_faber_capture(&["format", "--stdout", path.to_str().expect("utf8")], None);
    assert!(!output.status.success(), "{output:?}");
    assert!(
        String::from_utf8_lossy(&output.stderr).contains("package_format_width_invalid"),
        "{output:?}"
    );
}

#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn format_width_stdin_uses_only_the_flag() {
    // Stdin has no package, so the source names its own locale.
    let source = format!("+++ toml\nlocale = \"la\"\n\n+++ faber\n{WIDTH_SOURCE}");
    let plain = run_faber_capture(&["format", "-"], Some(&source));
    assert!(plain.status.success(), "{plain:?}");
    assert!(
        stdout_of(&plain).contains(
            "functio f(textus alpha, textus beta, textus gamma, textus delta) → textus {"
        )
    );
    let wrapped = run_faber_capture(&["format", "--width", "40", "-"], Some(&source));
    assert!(wrapped.status.success(), "{wrapped:?}");
    assert!(
        max_line(&stdout_of(&wrapped)) <= 40,
        "{}",
        stdout_of(&wrapped)
    );
}

/// `faber format` on an import-bearing file resolves the import target's own
/// frontmatter locale through the format session's embedded reader packs: on
/// an installed binary, with no workspace `locale/` tree beside it, formatting
/// must not fail on the imported Latin module. The discovered root is cleared
/// on the exact session the command mints, so only the embedded loader can
/// serve the import's declared locale.
#[test]
fn format_resolves_import_locale_through_loader_without_root() {
    let dir = tempfile::tempdir().expect("create scratch");
    let provider = dir.path().join("valida.fab");
    fs::write(
        &provider,
        "+++ toml\nlocale = \"la\"\n\n+++ faber\n\n@ publica\nfunctio nomen(textus s) → textus {\n    redde s\n}\n",
    )
    .expect("write provider");
    let path = dir.path().join("main.fab");
    let source = "+++ toml\nlocale = \"en\"\n\n+++ faber\nimport from \"./valida\" valida\n\nmain {\n    print valida.nomen(\"a\")\n}\n";
    fs::write(&path, source).expect("write main");

    let mut session = format_session(&path, None, source).expect("format session");
    session.config.locale_root = None; // the installed-binary condition

    let name = path.display().to_string();
    let result = reemit_faber(
        &session,
        session.config.locale_pack.as_ref().expect("emission pack"),
        &name,
        source,
    );
    assert!(
        result.success(),
        "the import's declared Latin locale must resolve through the embedded loader: {:?}",
        result.diagnostics
    );
    let code = result.output.expect("formatted output").code;
    assert!(
        code.contains("valida.nomen"),
        "the formatted source must keep the resolved import call:\n{code}"
    );
    let _ = fs::remove_dir_all(&dir);
}

/// The release smoke's deliberately non-canonical `norma:time` single file must
/// reach the formatter as a full document. A refused program would take the
/// header-only route (`format --check` exits 65), not the drift status 1 that
/// the smoke leg asserts, so this pins the canonical body and its fixed point.
#[test]
fn release_smoke_norma_single_file_fixture_formats_as_a_full_document() {
    let path = example_path("format/norma-single-file.fab");
    let source = fs::read_to_string(&path).expect("read smoke fixture");
    let expected = fs::read_to_string(example_path("format/norma-single-file.format.expected"))
        .expect("read smoke fixture expectation");
    assert_ne!(
        source, expected,
        "the smoke fixture must stay non-canonical so --check reports drift"
    );
    let formatted = match super::format::format_single_doc(
        &path,
        &source,
        None,
        radix::services::DiagnosticMode::Normal,
        false,
    ) {
        Ok(super::format::FormatDoc::Full(document)) => document,
        other => panic!("smoke fixture was not formatted as a full document: {other:?}"),
    };
    assert_eq!(formatted, expected);
    let again = match super::format::format_single_doc(
        &path,
        &formatted,
        None,
        radix::services::DiagnosticMode::Normal,
        false,
    ) {
        Ok(super::format::FormatDoc::Full(document)) => document,
        other => panic!("canonical smoke fixture was refused: {other:?}"),
    };
    assert_eq!(again, expected, "formatting must be a fixed point");
}

/// `norma:*` is resolved from the product's embedded library home for both a
/// package-root walk and a direct source-file input. Every in-place mode must
/// accept the issue's import and keep it in the source after formatting.
#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn format_resolves_norma_text_import_for_packages_and_single_files() {
    const SOURCE: &str = r#"import from "norma:text" text

main {
    let string reversed ← text.reverse("roma")
    print reversed
}
"#;

    let root = tempfile::tempdir().expect("create scratch");
    let single = root.path().join("single.fab");
    fs::write(&single, SOURCE).expect("write single-file input");

    let package = root.path().join("package");
    let source_dir = package.join("src");
    fs::create_dir_all(&source_dir).expect("create package source directory");
    fs::write(
        package.join("faber.toml"),
        r#"[package]
name = "norma-format-regression"
version = "0.1.0"
edition = "balbus"

[paths]
source = "src"
entry = "main.fab"

[build]
kind = "bin"

[locale]
locale = "en"
"#,
    )
    .expect("write package manifest");
    fs::write(source_dir.join("main.fab"), SOURCE).expect("write package entry");

    let cache = root.path().join("isolated-cache");
    fs::create_dir_all(&cache).expect("create isolated cache");
    let run_isolated = |cwd: Option<&Path>, args: &[&str]| {
        let mut command = Command::new(faber_binary());
        command.args(args).env("XDG_CACHE_HOME", &cache);
        if let Some(cwd) = cwd {
            command.current_dir(cwd);
        }
        command.output().expect("run isolated faber")
    };

    // First obtain canonical text from the embedded runtime home.
    let single_output = run_isolated(
        None,
        &["format", "--stdout", single.to_str().expect("utf8")],
    );
    assert!(
        single_output.status.success(),
        "single-file norma:text formatting failed:\n{}",
        String::from_utf8_lossy(&single_output.stderr)
    );
    let single_formatted = String::from_utf8_lossy(&single_output.stdout).into_owned();
    assert!(
        single_formatted.contains("import from \"norma:text\" text"),
        "single-file output must keep the import:\n{single_formatted}"
    );
    fs::write(&single, &single_formatted).expect("save canonical single-file source");
    for args in [
        vec!["format", single.to_str().expect("utf8 single path")],
        vec![
            "format",
            "--write",
            single.to_str().expect("utf8 single path"),
        ],
        vec![
            "format",
            "--check",
            single.to_str().expect("utf8 single path"),
        ],
    ] {
        let output = run_isolated(None, &args);
        assert!(
            output.status.success(),
            "{} failed for norma:text single-file input:\n{}",
            args.join(" "),
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(
            fs::read_to_string(&single)
                .expect("read single-file source")
                .contains("import from \"norma:text\" text"),
            "{} must leave the norma:text import in place",
            args.join(" ")
        );
    }

    let package_output = run_isolated(Some(&package), &["format", "--stdout", "src/main.fab"]);
    assert!(
        package_output.status.success(),
        "package norma:text formatting failed:\n{}",
        String::from_utf8_lossy(&package_output.stderr)
    );
    let package_formatted = String::from_utf8_lossy(&package_output.stdout).into_owned();
    assert!(
        package_formatted.contains("import from \"norma:text\" text"),
        "package output must keep the import:\n{package_formatted}"
    );
    fs::write(source_dir.join("main.fab"), &package_formatted)
        .expect("save canonical package source");

    // The previous successful invocation materialized this process's embedded home. Removing
    // only norma:text must make every formatting mode fail, proving checkout fallback is absent.
    let runtime_parent = cache.join("faber");
    let runtime = fs::read_dir(&runtime_parent)
        .expect("embedded runtime cache")
        .flatten()
        .map(|entry| entry.path())
        .find(|path| path.join("native/norma/src/text.fab").is_file())
        .expect("materialized embedded norma home");
    let module = runtime.join("native/norma/src/text.fab");
    let module_source = fs::read_to_string(&module).expect("read embedded text module");
    fs::remove_file(&module).expect("remove embedded text module");
    let in_tree_module =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../native/norma/src/text.fab");
    let in_tree_source = fs::read_to_string(&in_tree_module).expect("read in-tree text module");
    fs::remove_file(&in_tree_module).expect("temporarily hide in-tree text module");
    let single_before = fs::read(&single).expect("snapshot single source");
    let package_entry = source_dir.join("main.fab");
    let package_before = fs::read(&package_entry).expect("snapshot package source");
    for (cwd, args, input, before) in [
        (
            None,
            vec!["format", "--stdout", single.to_str().unwrap()],
            &single,
            &single_before,
        ),
        (
            None,
            vec!["format", single.to_str().unwrap()],
            &single,
            &single_before,
        ),
        (
            None,
            vec!["format", "--write", single.to_str().unwrap()],
            &single,
            &single_before,
        ),
        (
            None,
            vec!["format", "--check", single.to_str().unwrap()],
            &single,
            &single_before,
        ),
        (
            Some(package.as_path()),
            vec!["format", "--stdout", "src/main.fab"],
            &package_entry,
            &package_before,
        ),
        (
            Some(package.as_path()),
            vec!["format"],
            &package_entry,
            &package_before,
        ),
        (
            Some(package.as_path()),
            vec!["format", "--write"],
            &package_entry,
            &package_before,
        ),
        (
            Some(package.as_path()),
            vec!["format", "--check"],
            &package_entry,
            &package_before,
        ),
    ] {
        let failed = run_isolated(cwd, &args);
        let stderr = String::from_utf8_lossy(&failed.stderr);
        let diagnostic_id = stderr
            .lines()
            .find_map(|line| line.strip_prefix("error[")?.split(']').next());
        let expected_code = DiagnosticId::UnknownLibraryModule.code();
        assert!(
            !failed.status.success() && diagnostic_id == Some(expected_code),
            "{} should reject missing norma:text with {expected_code}, got: {stderr}",
            args.join(" ")
        );
        assert_eq!(
            fs::read(input).expect("read untouched input"),
            *before,
            "{} modified input despite failed import",
            args.join(" ")
        );
    }
    fs::write(&module, module_source).expect("restore embedded text module");
    fs::write(&in_tree_module, in_tree_source).expect("restore in-tree text module");

    for args in [
        vec!["format"],
        vec!["format", "--write"],
        vec!["format", "--check"],
    ] {
        let output = run_isolated(Some(&package), &args);
        assert!(
            output.status.success(),
            "{} failed for norma:text package input:\n{}",
            args.join(" "),
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(
            fs::read_to_string(source_dir.join("main.fab"))
                .expect("read package entry")
                .contains("import from \"norma:text\" text"),
            "{} must leave the norma:text import in place",
            args.join(" ")
        );
    }
}

/// The two-file imported-`mut` fixture, as a manifest-backed package whose
/// consumer is spelled the ordinary relative way (`src/main.fab`).
///
/// `main` calls the imported `bump` with the required `mut` marker (valid) or
/// `peek`, whose parameter is read-only, with the same marker (invalid).
fn write_imported_call_package(root: &Path, call: &str, annotation: &str) -> PathBuf {
    let package = root.join("imported-call-package");
    let source_dir = package.join("src");
    fs::create_dir_all(&source_dir).expect("create package source directory");
    fs::write(
        package.join("faber.toml"),
        r#"[package]
name = "imported-call-package"
version = "0.1.0"
edition = "balbus"

[paths]
source = "src"
entry = "main.fab"

[build]
kind = "bin"

[locale]
locale = "en"
"#,
    )
    .expect("write package manifest");
    fs::write(
        source_dir.join("calls.fab"),
        format!(
            "@ public\nfn bump(mut list<signed> values) → void {{\n    values.append(7)\n}}\n\n@ public\nfn peek(list<signed> values) → signed {{\n    return values[0]\n}}\n"
        ),
    )
    .expect("write call module");
    fs::write(
        source_dir.join("main.fab"),
        format!(
            "import from \"./calls\" calls\n\nmain {{\n    {annotation}\n    calls.{call}\n    print values\n}}\n"
        ),
    )
    .expect("write entry module");
    package
}

/// Run `faber format` inside `cwd` so the input stays a plain relative path.
fn run_format_in(cwd: &Path, args: &[&str]) -> std::process::Output {
    Command::new(faber_binary())
        .args(args)
        .current_dir(cwd)
        .output()
        .expect("run faber format")
}

/// prior work: an imported `mut` parameter must cross the formatter's
/// file-interface snapshot with its marker intact. The snapshot used to read
/// only the parameter record's own mode (`mut` lives on the type expression),
/// so the imported `bump` degraded to read-only and every mode refused the
/// valid call with `SEM057.call_marker_on_read_only`. The whole matrix must
/// format: check/default report, `--stdout` text, and a `--write` whose
/// second pass is byte-idempotent.
#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn format_cli_formats_valid_imported_mut_call() {
    let root = tempfile::tempdir().expect("create scratch");
    let package = write_imported_call_package(
        root.path(),
        "bump(mut values)",
        "mut list<signed> values ← [1]",
    );
    let entry = "src/main.fab";

    // Check/default: the valid call is accepted (a drift report, never a
    // diagnostic refusal).
    for mode in [vec!["format", "--check", entry], vec!["format", entry]] {
        let output = run_format_in(&package, &mode);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            output.status.success(),
            "format {} must accept the valid imported-mut call:\n{stderr}",
            mode.join(" ")
        );
        assert!(
            // ALLOW_DIAGNOSTIC_RENDER_TEXT: tool output rendered diagnostic contract
            // (`faber format` has no structured diagnostics; this pins the flat code).
            !stderr.contains(DiagnosticId::CallMarkerOnReadOnly.code()),
            "format {} must not report a call-marker refusal:\n{stderr}",
            mode.join(" ")
        );
    }

    // `--stdout`: the canonical text keeps the imported marker on both sides.
    let output = run_format_in(&package, &["format", "--stdout", entry]);
    assert!(output.status.success(), "--stdout must succeed");
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        stdout.contains("calls.bump(mut values)"),
        "--stdout must keep the imported mut argument:\n{stdout}"
    );
    assert!(
        stdout.contains("mut list<signed> values"),
        "--stdout must keep the mut binding:\n{stdout}"
    );

    // `--write`, then a second pass that must change no byte.
    let output = run_format_in(&package, &["format", "--write", entry]);
    assert!(
        output.status.success(),
        "--write must succeed:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let written = fs::read_to_string(package.join(entry)).expect("read written entry");
    assert_eq!(
        normalize_trailing_newline(&stdout),
        written,
        "--stdout text and --write bytes must agree"
    );
    let second = run_format_in(&package, &["format", "--write", entry]);
    assert!(second.status.success(), "second --write must succeed");
    let stdout = String::from_utf8_lossy(&second.stdout);
    assert!(
        stdout.contains("formatted 0 of 1 files"),
        "the second pass must be a byte-idempotent no-op:\n{stdout}"
    );
    assert_eq!(
        fs::read_to_string(package.join(entry)).expect("read entry again"),
        written,
        "the second pass must leave the file byte-identical"
    );
    let check = run_format_in(&package, &["format", "--check", entry]);
    let stdout = String::from_utf8_lossy(&check.stdout);
    assert!(
        check.status.success() && stdout.contains("already formatted"),
        "the written file must read as formatted:\n{stdout}"
    );
}

/// The mirror refusal: a genuinely read-only imported parameter still rejects
/// the `mut` argument in every mode, and no mode writes the refused file.
#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn format_cli_still_refuses_read_only_imported_argument() {
    let root = tempfile::tempdir().expect("create scratch");
    let package = write_imported_call_package(
        root.path(),
        "peek(mut values)",
        "let list<signed> values ← [1]",
    );
    let entry = "src/main.fab";
    let original = fs::read_to_string(package.join(entry)).expect("read entry");

    for mode in [
        vec!["format", "--check", entry],
        vec!["format", entry],
        vec!["format", "--write", entry],
    ] {
        let output = run_format_in(&package, &mode);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            !output.status.success(),
            "format {} must refuse the read-only imported argument:\n{stderr}",
            mode.join(" ")
        );
        assert!(
            // ALLOW_DIAGNOSTIC_RENDER_TEXT: tool output rendered diagnostic contract
            // (`faber format` has no structured diagnostics; this pins the flat code).
            stderr.contains(&format!(
                "error[{}]",
                DiagnosticId::CallMarkerOnReadOnly.code()
            )),
            "format {} must name the call-marker refusal:\n{stderr}",
            mode.join(" ")
        );
    }
    // Text mode prints nothing and refuses too.
    let output = run_format_in(&package, &["format", "--stdout", entry]);
    assert!(!output.status.success(), "--stdout must refuse");
    assert!(
        output.stdout.is_empty(),
        "a refused --stdout must print no text"
    );
    assert_eq!(
        fs::read_to_string(package.join(entry)).expect("read entry"),
        original,
        "a refused format must leave the file byte-identical"
    );
}

#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn format_reindents_a_program_section_and_keeps_every_other_section() {
    // Shape of a program extracted from an embedded Rust test: indented code after `+++ faber`.
    let header = "+++ toml\norigin = \"extracted\"\nlocale = \"la\"\n\n+++ text stdout\n1  \n\n+++ text stderr\nwarn\n\n";
    let source = format!(
        "{header}+++ faber\n\n    functio f(signatus x) → signatus {{\n        redde x\n    }}\n\n    incipit {{\n        nota f(1)\n    }}\n"
    );
    let (stdout, stderr, success) = run_faber_capture_stdout(&["format", "-"], &source);
    assert!(success, "{stderr}");
    let canonical_header = "+++ toml\norigin = \"extracted\"\nlocale = \"la\"\n\n+++ faber\nfunctio f(signatus x) → signatus {\n    redde x\n}\n\nincipit {\n    nota f(1)\n}\n\n+++ text stdout\n1  \n\n+++ text stderr\nwarn\n";
    assert_eq!(stdout, canonical_header);
    let (again, stderr, success) = run_faber_capture_stdout(&["format", "-"], &stdout);
    assert!(success, "{stderr}");
    assert_eq!(
        again, stdout,
        "formatting a sectioned file is a fixed point"
    );
}

#[test]
fn rewrite_tally_without_refusals_reports_failure() {
    let tally = RewriteTally::new(RewriteVerb::FORMAT);
    assert_eq!(tally.refusal_status(), exit_status::FAILURE);
}

#[test]
fn rewrite_tally_latches_failure_as_the_first_refusal() {
    let mut tally = RewriteTally::new(RewriteVerb::FORMAT);
    tally.refuse(exit_status::FAILURE);
    tally.refuse(exit_status::DATA_ERROR);
    assert_eq!(tally.refusal_status(), exit_status::FAILURE);
}

#[test]
fn rewrite_tally_refusal_precedes_header_only_status() {
    let mut tally = RewriteTally::new(RewriteVerb::FORMAT);
    tally.refuse(exit_status::NO_INPUT);
    tally.note_header_only();
    assert_eq!(tally.refusal_status(), exit_status::NO_INPUT);
}

#[test]
fn rewrite_tally_header_only_alone_reports_data_error() {
    let mut tally = RewriteTally::new(RewriteVerb::FORMAT);
    tally.note_header_only();
    assert_eq!(tally.refusal_status(), exit_status::DATA_ERROR);
}

#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn format_cli_preserves_inline_comments_idempotently() {
    let dir = tempfile::tempdir().expect("create inline-comment fixture root");
    let path = dir.path().join("inline-comment.fab");
    let source = "+++ toml\nlocale = \"en\"\n\n+++ faber\nclass Box { # class opener\n    let signed count # class field\n}\nfn retained() → signed { # body opener\n    let signed answer ← 1 # let comment\n    return answer # return comment\n} # function end\n";
    fs::write(&path, source).expect("write inline-comment fixture");

    let first = run_faber_format_stdout(&path);
    assert!(
        first.contains("let signed answer ← 1 # let comment"),
        "format must keep the comment on its statement line:\n{first}"
    );
    assert!(first.contains("class Box { # class opener"));
    assert!(first.contains("count # class field"));
    assert!(first.contains("{ # body opener"));
    assert!(first.contains("return answer # return comment"));
    assert!(first.contains("} # function end"));
    fs::write(&path, &first).expect("write first formatted document");
    let second = run_faber_format_stdout(&path);
    assert_eq!(first, second, "formatting twice must be idempotent");
    assert!(second.contains("let signed answer ← 1 # let comment"));
}

#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn inline_comment_corpus_case_passes_format_check() {
    let path = example_path("reference/feature/functio/inline-comment-statement.fab");
    let output = run_faber_capture(
        &["format", "--check", path.to_str().expect("utf8 path")],
        None,
    );
    assert!(
        output.status.success(),
        "canonical end-of-line-comment corpus case failed format --check:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn format_write_counts_refused_files() {
    let dir = tempfile::tempdir().expect("create scratch");
    let refused = dir.path().join("a-lossy.fab");
    let hook_loss = dir.path().join("b-hook-loss.fab");
    let drift = dir.path().join("c-drift.fab");
    fs::write(&refused, BESIDE_SOURCE).expect("write refused program");
    fs::write(&hook_loss, HOOK_ONLY_SOURCE).expect("write hook-loss program");
    fs::write(&drift, DRIFT_SOURCE).expect("write drift");
    let refused_arg = refused.to_str().expect("utf8 path");
    let hook_loss_arg = hook_loss.to_str().expect("utf8 path");
    let drift_arg = drift.to_str().expect("utf8 path");

    let report = run_faber_capture(&["format", refused_arg, hook_loss_arg, drift_arg], None);
    assert_eq!(
        report.status.code(),
        Some(65),
        "program refusal is a data error"
    );
    assert_eq!(
        stdout_lines(&report).last().map(String::as_str),
        Some(
            "1 of 3 files would be reformatted; rerun with --write to apply, 2 header-formatted (program refused)"
        )
    );

    let written = run_faber_capture(
        &["format", "--write", refused_arg, hook_loss_arg, drift_arg],
        None,
    );
    assert_eq!(
        written.status.code(),
        Some(65),
        "a refused program fails the run as a data error"
    );
    assert_eq!(
        stdout_lines(&written),
        vec![
            format!("formatted {drift_arg}"),
            "formatted 1 of 3 files, 2 header-formatted (program refused)".to_owned(),
        ]
    );
    assert_eq!(fs::read_to_string(&refused).expect("read"), BESIDE_SOURCE);
    assert_eq!(
        fs::read_to_string(&hook_loss).expect("read"),
        HOOK_ONLY_SOURCE
    );
    assert_ne!(
        fs::read_to_string(&drift).expect("read"),
        DRIFT_SOURCE,
        "the formattable file is still written"
    );
}

#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn format_check_resolves_a_package_files_import_templates() {
    // A file inside a package formats with the manifest [paths] import
    // templates: the isolated per-file analysis must not reject `§name/…`
    // imports that the package check route resolves. Regression: format
    // refused every template-form import with SEM006 because its session
    // carried no template map.
    let dir = tempfile::tempdir().expect("create scratch");
    let package = dir.path().join("templated");
    fs::create_dir_all(package.join("modules")).expect("create modules dir");
    fs::create_dir_all(package.join("src")).expect("create src dir");
    fs::write(
        package.join("faber.toml"),
        concat!(
            "[package]\n",
            "name = \"templated\"\n",
            "version = \"0.1.0\"\n",
            "edition = \"balbus\"\n",
            "\n",
            "[paths]\n",
            "source = \"src\"\n",
            "entry = \"main.fab\"\n",
            "\n",
            "[paths.templates]\n",
            "tmpl = \"modules\"\n",
            "\n",
            "[build]\n",
            "kind = \"bin\"\n",
            "\n",
            "[locale]\n",
            "locale = \"en\"\n",
        ),
    )
    .expect("write manifest");
    fs::write(
        package.join("modules").join("dep.fab"),
        "@ public\nfn value() → signed {\n    return 7\n}\n",
    )
    .expect("write provider");
    let main = package.join("src").join("main.fab");
    fs::write(
        &main,
        "import from \"§tmpl/dep\" dep\n\nmain {\n    print dep.value()\n}\n",
    )
    .expect("write consumer");

    let output = run_faber_capture(
        &["format", "--check", main.to_str().expect("utf8 path")],
        None,
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(
        output.status.code(),
        Some(0),
        "format --check must accept a package file's template imports: {stderr}"
    );
    // No error header at all (stricter than ruling out the old SEM006), read
    // structurally: non-renderer tests do not search rendered diagnostic text.
    assert!(
        stderr.lines().all(|line| !line.starts_with("error[")),
        "template-form imports must resolve from the manifest [paths]: {stderr}"
    );
}

/// Warning-only analysis never refuses formatting.
///
/// Both exemplars draw `WARN013` (`unnecessary_varia`) for a `varia` binding that is
/// never reassigned. `faber format --stdout` must exit 0 on them: the canonical
/// pipeline returns the whole document, with the warning left on stderr. The
/// output is asserted against the pinned `corpus/format` goldens; the purus
/// exemplar's golden keeps the `explains` ownership line its format fixture does
/// not duplicate, so a stable but unintended transformation or a loss of content
/// fails instead of passing a self-comparison.
#[test]
fn warning_only_exemplars_format_with_full_output() {
    for (example, golden) in [
        (
            "reference/modifier/purus/purus.fab",
            "format/reference-purus.format.expected",
        ),
        (
            "reference/modifier/capture-pure/capture-pure.fab",
            "format/modifier-capture-pure.format.expected",
        ),
    ] {
        let path = example_path(example);
        let source = fs::read_to_string(&path).expect("read exemplar");
        // Prove the case is warning-only through the driver entry point the
        // formatter uses, so a future error diagnostic fails here first.
        let session = format_session(&path, None, &source).expect("format session");
        let result = reemit_faber(
            &session,
            session
                .config
                .locale_pack
                .as_ref()
                .expect("format emission locale pack"),
            &path.display().to_string(),
            &source,
        );
        assert!(result.output.is_some(), "{example}: no canonical output");
        assert!(
            !result
                .diagnostics
                .iter()
                .any(radix::module::diagnostics::Diagnostic::is_error),
            "{example}: expected warning-only analysis, got {:?}",
            result
                .diagnostics
                .iter()
                .map(|d| (d.severity, d.code, d.issue()))
                .collect::<Vec<_>>()
        );
        assert!(
            result
                .diagnostics
                .iter()
                .any(|d| d.diagnostic_id == Some(DiagnosticId::WarnUnnecessaryMut013)),
            "{example}: expected WarnUnnecessaryMut013, got {:?}",
            result
                .diagnostics
                .iter()
                .map(|d| (d.severity, d.diagnostic_id))
                .collect::<Vec<_>>()
        );

        let formatted = match super::format::format_single_doc_with_pack(
            &path,
            &source,
            None,
            radix::services::DiagnosticMode::Normal,
            None,
            &radix::module::driver::DiagnosticPolicy::default(),
            false,
        ) {
            Ok(super::format::FormatDoc::Full(formatted)) => formatted,
            Ok(other) => panic!("{example}: expected full output, got {other:?}"),
            Err(status) => panic!("{example}: warning-only source refused with status {status}"),
        };
        // Anchor the output to the pinned canonical golden rather than to a
        // second formatting pass: a stable drift or a loss of content must
        // fail, not survive a self-comparison.
        let expected = fs::read_to_string(example_path(golden)).expect("read format golden");
        assert_eq!(
            formatted, expected,
            "{example}: warning-only format must return the pinned canonical document"
        );

        // A warning must also leave an already canonical document unchanged.
        let dir = tempfile::tempdir().expect("fixture directory");
        let canonical_path = dir.path().join("canonical.fab");
        fs::write(&canonical_path, &expected).expect("write canonical document");
        let canonical_session =
            format_session(&canonical_path, None, &expected).expect("format session");
        let canonical_result = reemit_faber(
            &canonical_session,
            canonical_session
                .config
                .locale_pack
                .as_ref()
                .expect("locale pack"),
            &canonical_path.display().to_string(),
            &expected,
        );
        assert!(
            canonical_result
                .diagnostics
                .iter()
                .any(|d| d.diagnostic_id == Some(DiagnosticId::WarnUnnecessaryMut013))
        );
        match super::format::format_single_doc_with_pack(
            &canonical_path,
            &expected,
            None,
            radix::services::DiagnosticMode::Normal,
            None,
            &radix::module::driver::DiagnosticPolicy::default(),
            false,
        ) {
            Ok(super::format::FormatDoc::Full(output)) => assert_eq!(output, expected),
            other => panic!("{example}: canonical warning-only source refused: {other:?}"),
        }
    }
}

/// Target-bound imports format without a target.
///
/// The five concept exemplars author target-native imports (`go`, `ts`,
/// `python`) whose frontmatter binds the program to that build target. The
/// formatter runs targetless: the `HirFaber` analysis path must skip the
/// target-bound import refusal (`SEM017` `import_target_bound`) the way
/// compiling targets apply it, and the re-emitted document must keep each
/// exemplar's own target word after `import`, before the path.
#[test]
fn target_bound_import_exemplars_format_without_a_target() {
    for (example, target) in [
        (
            "reference/concept/go-import-forced/go-import-forced.fab",
            "go",
        ),
        (
            "reference/concept/go-target-bound/go-target-bound.fab",
            "go",
        ),
        (
            "reference/concept/ts-import-forced/ts-import-forced.fab",
            "ts",
        ),
        (
            "reference/concept/ts-target-bound/ts-target-bound.fab",
            "ts",
        ),
        (
            "reference/concept/python-import-condition/python-import-condition.fab",
            "python",
        ),
    ] {
        let path = example_path(example);
        let source = fs::read_to_string(&path).expect("read exemplar");
        let session = format_session(&path, None, &source).expect("format session");
        let result = reemit_faber(
            &session,
            session
                .config
                .locale_pack
                .as_ref()
                .expect("format emission locale pack"),
            &path.display().to_string(),
            &source,
        );
        let output = result
            .output
            .as_ref()
            .unwrap_or_else(|| {
                panic!("{example}: target-bound import must re-emit a canonical document")
            })
            .code
            .as_str();
        assert!(
            !result
                .diagnostics
                .iter()
                .any(radix::module::diagnostics::Diagnostic::is_error),
            "{example}: target-bound source must not error: {:?}",
            result
                .diagnostics
                .iter()
                .map(|d| (d.severity, d.code, d.issue()))
                .collect::<Vec<_>>()
        );
        // Each exemplar keeps its own target word after `import` (the emitter
        // writes it between the keyword and the path), not a generic import form.
        let import_head = format!("import {target} \"");
        assert!(
            output.contains(&import_head),
            "{example}: re-emitted import must retain its `{target}` target word:\n{output}"
        );

        let formatted = match super::format::format_single_doc_with_pack(
            &path,
            &source,
            None,
            radix::services::DiagnosticMode::Normal,
            None,
            &radix::module::driver::DiagnosticPolicy::default(),
            false,
        ) {
            Ok(super::format::FormatDoc::Full(formatted)) => formatted,
            Ok(other) => panic!("{example}: expected full output, got {other:?}"),
            Err(status) => panic!("{example}: target-bound source refused with status {status}"),
        };
        assert!(
            formatted.contains(&import_head),
            "{example}: formatted document must retain its `{target}` target word:\n{formatted}"
        );
    }
}

/// The cited `objectum` (`ex`) and `liber` exemplars format whole.
///
/// The `corpus/format` fixtures pin the canonical bytes, but the `liber`
/// fixture is a widened document rather than the cited exemplar, so drive the
/// reference files themselves through the formatter entry point and compare
/// each result with its independently pinned golden
/// (`reference-captura.format.expected` pins the cited exemplar, not the widened
/// fixture; the objectum golden is the one the re-emission fidelity test
/// already checks). A full document with no error diagnostic is what the
/// issue's `faber format` item requires; a stable truncation or any other
/// drift must fail the golden byte-compare, and formatting that output again
/// must leave it unchanged.
#[test]
fn cited_objectum_and_captura_exemplars_format_with_full_output() {
    for (example, golden) in [
        (
            "reference/keyword/ex/objectum.fab",
            "format/keyword-ex-objectum.format.expected",
        ),
        (
            "reference/modifier/captura/captura.fab",
            "format/reference-captura.format.expected",
        ),
    ] {
        let path = example_path(example);
        let source = fs::read_to_string(&path).expect("read exemplar");
        let session = format_session(&path, None, &source).expect("format session");
        let result = reemit_faber(
            &session,
            session
                .config
                .locale_pack
                .as_ref()
                .expect("format emission locale pack"),
            &path.display().to_string(),
            &source,
        );
        assert!(result.output.is_some(), "{example}: no canonical output");
        assert!(
            !result
                .diagnostics
                .iter()
                .any(radix::module::diagnostics::Diagnostic::is_error),
            "{example}: cited exemplar must not error: {:?}",
            result
                .diagnostics
                .iter()
                .map(|d| (d.severity, d.code, d.issue()))
                .collect::<Vec<_>>()
        );

        let formatted = match super::format::format_single_doc_with_pack(
            &path,
            &source,
            None,
            radix::services::DiagnosticMode::Normal,
            None,
            &radix::module::driver::DiagnosticPolicy::default(),
            false,
        ) {
            Ok(super::format::FormatDoc::Full(formatted)) => formatted,
            Ok(other) => panic!("{example}: expected full output, got {other:?}"),
            Err(status) => panic!("{example}: cited exemplar refused with status {status}"),
        };
        // Anchor the first output to the pinned canonical bytes rather than
        // only to a second formatting pass: a stable truncation or any other
        // drift must fail here, not survive a self-comparison.
        let expected = fs::read_to_string(example_path(golden)).expect("read format golden");
        assert_eq!(
            formatted, expected,
            "{example}: format must return the pinned canonical document"
        );

        let canonical_path = path.with_file_name("canonical.fab");
        let again = match super::format::format_single_doc_with_pack(
            &canonical_path,
            &formatted,
            None,
            radix::services::DiagnosticMode::Normal,
            None,
            &radix::module::driver::DiagnosticPolicy::default(),
            false,
        ) {
            Ok(super::format::FormatDoc::Full(again)) => again,
            Ok(other) => panic!("{example}: canonical form is not full output: {other:?}"),
            Err(status) => panic!("{example}: canonical form refused with status {status}"),
        };
        assert_eq!(again, formatted, "{example}: formatting is not idempotent");
    }
}

/// The warning-only exemplars through the real `faber format --stdout`
/// command: exit status 0, the whole canonical document on stdout (byte-equal
/// to the pinned golden), and the `WARN013` warning on stderr — warnings never
/// refuse, and no error line ever appears.
#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn warning_only_exemplars_format_stdout_command_exit_status_and_streams() {
    for (example, golden) in [
        (
            "reference/modifier/purus/purus.fab",
            "format/reference-purus.format.expected",
        ),
        (
            "reference/modifier/capture-pure/capture-pure.fab",
            "format/modifier-capture-pure.format.expected",
        ),
    ] {
        let path = example_path(example);
        let expected = fs::read_to_string(example_path(golden)).expect("read format golden");
        let output = run_faber_capture(
            &["format", "--stdout", path.to_str().expect("utf8 path")],
            None,
        );
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            output.status.success(),
            "{example}: warning-only --stdout must exit 0:\n{stderr}"
        );
        assert_eq!(
            String::from_utf8_lossy(&output.stdout),
            expected,
            "{example}: --stdout must print the full canonical document"
        );
        // The warning must land on stderr with its coded identity: this is a
        // subprocess CLI contract, not an in-process diagnostic assertion.
        let warn_header = format!("warning[{}]", DiagnosticId::WarnUnnecessaryMut013.code());
        assert!(
            // ALLOW_DIAGNOSTIC_RENDER_TEXT: subprocess CLI stderr renderer contract
            // (`faber format` has no structured diagnostics; this pins the code).
            stderr.contains(&warn_header),
            "{example}: the warning must land on stderr:\n{stderr}"
        );
        assert!(
            stderr.lines().all(|line| !line.starts_with("error[")),
            "{example}: warnings must not escalate to errors:\n{stderr}"
        );

        let dir = tempfile::tempdir().expect("fixture directory");
        let canonical_path = dir.path().join("canonical.fab");
        fs::write(&canonical_path, &expected).expect("write canonical document");
        let canonical = run_faber_capture(
            &[
                "format",
                "--stdout",
                canonical_path.to_str().expect("utf8 path"),
            ],
            None,
        );
        let canonical_stderr = String::from_utf8_lossy(&canonical.stderr);
        assert!(canonical.status.success(), "{example}: {canonical_stderr}");
        assert_eq!(
            canonical.stdout,
            expected.as_bytes(),
            "{example}: unchanged canonical output"
        );
        assert!(
            // ALLOW_DIAGNOSTIC_RENDER_TEXT: subprocess stderr contract pins the code.
            canonical_stderr.contains(&warn_header),
            "{example}: canonical source must retain its warning: {canonical_stderr}"
        );
    }
}

/// The target-bound exemplars through the real `faber format --stdout`
/// command: with no target given, each still exits 0 with a whole document
/// that keeps its own target word after `import` — the target-bound import
/// refusal (`SEM017` `import_target_bound`) never applies to formatting.
#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn target_bound_import_exemplars_format_stdout_command_exit_status() {
    for (example, target) in [
        (
            "reference/concept/go-import-forced/go-import-forced.fab",
            "go",
        ),
        (
            "reference/concept/go-target-bound/go-target-bound.fab",
            "go",
        ),
        (
            "reference/concept/ts-import-forced/ts-import-forced.fab",
            "ts",
        ),
        (
            "reference/concept/ts-target-bound/ts-target-bound.fab",
            "ts",
        ),
        (
            "reference/concept/python-import-condition/python-import-condition.fab",
            "python",
        ),
    ] {
        let path = example_path(example);
        let output = run_faber_capture(
            &["format", "--stdout", path.to_str().expect("utf8 path")],
            None,
        );
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            output.status.success(),
            "{example}: target-bound --stdout must exit 0 without a target:\n{stderr}"
        );
        assert!(
            stderr.lines().all(|line| !line.starts_with("error[")),
            "{example}: target-bound format must not error:\n{stderr}"
        );
        // Each exemplar keeps its own target word after `import` (the emitter
        // writes it between the keyword and the path), not a generic import form.
        let stdout = String::from_utf8_lossy(&output.stdout);
        let import_head = format!("import {target} \"");
        assert!(
            stdout.contains(&import_head),
            "{example}: --stdout must retain its `{target}` target word:\n{stdout}"
        );
    }
}

#[test]
fn ir_sections_format_and_convert_pipeline() {
    use super::format::{FormatDoc, convert_single_doc, format_single_doc};
    let path = Path::new("<stdin>");
    let mode = radix::services::DiagnosticMode::Normal;
    let format = |source: &str| format_single_doc(path, source, None, mode, false);
    let only = "#!/usr/bin/env fsh\r\n+++ sexp kir\r\n(kir)\r\n";
    match format(only).expect("IR-only format") {
        FormatDoc::HeaderOnly { document, .. } => assert_eq!(document, only),
        other => panic!("expected IR-only refusal: {other:?}"),
    }
    assert!(convert_single_doc(path, "la", Some("en"), only, mode, false).is_err());

    for marker in [
        "+++ sexp unknown\n(x)",
        "+++ sexp hir\n",
        "+++ sexp hir\n(x)\n\n+++ sexp hir\n(y)",
    ] {
        let source = format!("+++ faber\nmain {{}}\n\n{marker}\n");
        assert!(format(&source).is_err(), "invalid IR accepted: {marker}");
    }

    let body = "main {\n    print 1\n}\n";
    let source = format!(
        "+++ toml\nlocale = \"en\"\n\n+++ sexp kir\n(kir)\n\n+++ faber\n{body}\n+++ text stderr\nerr\n\n+++ sexp mir\n(mir)\n\n+++ sexp hir\n(hir)\n"
    );
    let formatted = match format(&source).expect("format dual") {
        FormatDoc::Full(document) => document,
        other => panic!("expected full format: {other:?}"),
    };
    let expected = format!(
        "+++ toml\nlocale = \"en\"\n\n+++ faber\n{body}\n+++ text stderr\nerr\n\n+++ sexp hir\n(hir)\n\n+++ sexp mir\n(mir)\n\n+++ sexp kir\n(kir)\n"
    );
    assert_eq!(formatted, expected);

    let changed = source.replace("    print 1", "  print 1");
    let formatted = match format(&changed).expect("format changed dual") {
        FormatDoc::Full(document) => document,
        other => panic!("expected full format: {other:?}"),
    };
    assert!(!formatted.contains("+++ sexp"), "{formatted}");
    assert!(formatted.contains("+++ text stderr\nerr"));
    let converted =
        convert_single_doc(path, "la", Some("en"), &source, mode, false).expect("convert dual");
    assert!(!converted.contains("+++ sexp"), "{converted}");
    assert!(converted.contains("+++ text stderr\nerr"));
}

#[test]
fn format_session_loads_manifest_routes_and_check_budgets() {
    let dir = std::env::temp_dir().join(format!(
        "faber-format-manifest-routes-{}",
        std::process::id()
    ));
    let src_dir = dir.join("src");
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&src_dir).expect("create temp package");
    fs::write(
        dir.join("faber.toml"),
        r#"[package]
name = "example"
version = "0.1.0"
edition = "balbus"

[paths]
entry = "src/main.fab"

[routes]
apple = "@faberlang/apple"

[check]
complexity-budget = 60
"#,
    )
    .expect("write faber.toml");

    let file_path = src_dir.join("main.fab");
    let source = r#"answer 'apple:os/env' (string name) external → list<string>

@ public
fn env(string name) → string ∪ none {
    let list<string> box ← call 'apple:os/env' (name) ⊥ []
    if name ≡ "a" { return box.get(0) }
    elif name ≡ "b" { return box.get(0) }
    elif name ≡ "c" { return box.get(0) }
    elif name ≡ "d" { return box.get(0) }
    elif name ≡ "e" { return box.get(0) }
    elif name ≡ "f" { return box.get(0) }
    elif name ≡ "g" { return box.get(0) }
    elif name ≡ "h" { return box.get(0) }
    elif name ≡ "i" { return box.get(0) }
    elif name ≡ "j" { return box.get(0) }
    elif name ≡ "k" { return box.get(0) }
    elif name ≡ "l" { return box.get(0) }
    elif name ≡ "m" { return box.get(0) }
    else { return null }
}
"#;
    fs::write(&file_path, source).expect("write main.fab");

    let mut session = format_session(&file_path, None, source).expect("format session");
    session.config.format_style = radix::module::driver::FormatStyle::Common;
    let pack = session
        .config
        .locale_pack
        .as_ref()
        .expect("resolved pack")
        .clone();
    let result = reemit_faber(&session, &pack, &file_path.display().to_string(), source);

    let _ = fs::remove_dir_all(&dir);

    assert!(
        result.output.is_some(),
        "expected formatted output, got diagnostics: {:?}",
        result.diagnostics
    );
    assert!(
        !result
            .diagnostics
            .iter()
            .any(radix::module::diagnostics::Diagnostic::is_error),
        "manifest [routes] must prevent route errors: {:?}",
        result.diagnostics
    );
    assert!(
        !result.diagnostics.iter().any(|d| {
            d.diagnostic_id
                == Some(radix::module::diagnostics::DiagnosticId::ComplexityBudgetExceeded)
        }),
        "manifest [check] complexity-budget = 60 must suppress W0046: {:?}",
        result.diagnostics
    );
}

#[test]
fn direct_return_route_call_with_fallback_formats_across_all_styles() {
    let source = r#"+++ toml
locale = "en"

[routes]
apple = "@faberlang/apple"

+++ faber
answer 'apple:os/env' (string name) external → list<string>

class EnvBox {
    let list<string> items
}

@ public
fn env(string name) → string ∪ none {
    let list<string> box ← call 'apple:os/env' (name) ⊥ []
    mut list<string> second ← []
    second ← call 'apple:os/env' (name) ⊥ []
    let EnvBox wrapped ← EnvBox { items ← call 'apple:os/env' (name) ⊥ [] }
    let _ ? ← second
    let _ ? ← wrapped
    return box.get(0)
}
"#;
    for style in [
        radix::module::driver::FormatStyle::Preserve,
        radix::module::driver::FormatStyle::Common,
        radix::module::driver::FormatStyle::Canonical,
        radix::module::driver::FormatStyle::Compact,
    ] {
        let mut session =
            format_session(Path::new("<stdin>"), None, source).expect("format session");
        session.config.format_style = style;
        let pack = session
            .config
            .locale_pack
            .as_ref()
            .expect("resolved pack")
            .clone();
        let once = reemit_faber(&session, &pack, "<stdin>", source);
        assert!(
            once.success(),
            "{} failed: {:?}",
            style.as_str(),
            once.diagnostics
        );
        let code = once.output.expect("formatted output").code;
        assert!(
            code.contains("let list<string> box ← call 'apple:os/env' (name) ⊥ []"),
            "{} must not collapse direct-return route call into ↤:\n{code}",
            style.as_str()
        );
        assert!(
            code.contains("second ← call 'apple:os/env' (name) ⊥ []"),
            "{} must not collapse direct-return route assignment into ↤:\n{code}",
            style.as_str()
        );
        assert!(
            code.contains("items ← call 'apple:os/env' (name) ⊥ []"),
            "{} must not collapse direct-return route field init into ↤:\n{code}",
            style.as_str()
        );
        let full_once = format!(
            "+++ toml\nlocale = \"en\"\n\n[routes]\napple = \"@faberlang/apple\"\n\n+++ faber\n{code}"
        );
        let twice = reemit_faber(&session, &pack, "<stdin>", &full_once);
        assert!(
            twice.success(),
            "{} second pass failed: {:?}",
            style.as_str(),
            twice.diagnostics
        );
        assert_eq!(
            code,
            twice.output.expect("second output").code,
            "{} must be idempotent",
            style.as_str()
        );
    }
}

#[test]
fn string_concat_chain_template_rewrite_by_style() {
    let source = r#"@ public
fn demo(string name, string role, string extra) → list<string> {
    let string a ← "Hello, " + name + " (" + role + ")"
    let string b ← "v" + name + "0"
    let string c ← "k" + name + "{v}"
    let string d ← "say \"" + name + "\""
    let string e ← "a" + (name + "b")
    let signed n ← ("[" + name + "]").length()
    let string short ← "prefix_" + name
    let string vars ← name + role + extra
    let string lits ← "a" + "b" + "c"
    let _ ? ← n
    return [a, b, c, d, e, short, vars, lits]
}
"#;
    let format_once = |src: &str, style: radix::module::driver::FormatStyle| -> String {
        let mut session = format_session(Path::new("<stdin>"), None, src).expect("format session");
        session.config.format_style = style;
        let pack = session
            .config
            .locale_pack
            .as_ref()
            .expect("resolved pack")
            .clone();
        let res = reemit_faber(&session, &pack, "<stdin>", src);
        assert!(
            res.success(),
            "{} failed: {:?}",
            style.as_str(),
            res.diagnostics
        );
        res.output.expect("formatted output").code
    };

    // Preserve must NOT rewrite string `+` chains into templates.
    {
        let style = radix::module::driver::FormatStyle::Preserve;
        let once = format_once(source, style);
        assert!(
            once.contains("\"Hello, \" + name + \" (\" + role + \")\""),
            "{} must keep authored string concat chains:\n{once}",
            style.as_str()
        );
        assert_eq!(
            once,
            format_once(&once, style),
            "{} must be idempotent",
            style.as_str()
        );
    }

    // Canonical, Compact, and Common MUST rewrite eligible 3+ string `+` chains into templates,
    // keep short/no-literal/all-literal chains as `+`, guard `{` and digit suffixes after `§`,
    // and be strictly idempotent.
    for style in [
        radix::module::driver::FormatStyle::Canonical,
        radix::module::driver::FormatStyle::Compact,
        radix::module::driver::FormatStyle::Common,
    ] {
        let once = format_once(source, style);
        assert!(
            once.contains("\"Hello, § (§)\"(name, role)"),
            "{} must rewrite concat chain to template:\n{once}",
            style.as_str()
        );
        assert!(
            once.contains("\"v§§\"(name, \"0\")"),
            "{} must not create numbered hole §0:\n{once}",
            style.as_str()
        );
        assert!(
            once.contains("\"k§§\"(name, \"{v}\")"),
            "{} must not create named hole §{{v}}:\n{once}",
            style.as_str()
        );
        assert!(
            once.contains("«say \"§\"»(name)"),
            "{} must emit guillemet template when quotes are present:\n{once}",
            style.as_str()
        );
        assert!(
            once.contains("\"a§b\"(name)"),
            "{} must flatten right-associated concat chains:\n{once}",
            style.as_str()
        );
        assert!(
            once.contains("\"[§]\"(name).length()"),
            "{} must drop redundant parens around template receiver:\n{once}",
            style.as_str()
        );
        assert!(
            once.contains("\"prefix_\" + name"),
            "{} must keep 2-operand concat unchanged:\n{once}",
            style.as_str()
        );
        assert!(
            once.contains("name + role + extra"),
            "{} must keep literal-free concat unchanged:\n{once}",
            style.as_str()
        );
        assert!(
            once.contains("\"a\" + \"b\" + \"c\""),
            "{} must keep all-literal concat unchanged:\n{once}",
            style.as_str()
        );
        let twice = format_once(&once, style);
        assert_eq!(once, twice, "{} must be idempotent", style.as_str());
    }
}
