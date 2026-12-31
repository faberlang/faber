//! Regression tests for `[[library_members]]` target-locale projection and
//! fail-closed verification in `reemit_faber` (`faber convert`).

use crate::check_diagnostics_for_source_with_locale_pack;
use radix_format::compile::revalidate_emitted_output;
use radix_format::reemit_faber;
use radix_module::Target;
use radix_module::diagnostics::DiagnosticId;
use radix_module::driver::{Config, Session};
use radix_module::locale::{LocalePack, merge_library_locale_packs, workspace_locale_pack_path};
use radix_module::program::analyze_prepared_program_path;
use std::fs;
use std::path::{Path, PathBuf};

fn installed_pack(locale: &str) -> LocalePack {
    LocalePack::from_toml_path(workspace_locale_pack_path(locale))
        .unwrap_or_else(|err| panic!("installed {locale} pack must load: {err:?}"))
}

fn norma_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../native/norma")
}

/// Convert `source` (written to `file` so Norma import discovery runs) from `from_locale`
/// to `to_locale`, then write the converted source to disk and assert full `faber check`
/// (`check_diagnostics_for_source_with_locale_pack`, with library locale packs merged)
/// accepts it with zero error diagnostics.
fn convert_and_check(
    dir: &Path,
    stem: &str,
    from_locale: &str,
    to_locale: &str,
    body: &str,
) -> String {
    let from_pack = installed_pack(from_locale);
    let to_pack = installed_pack(to_locale);
    let src_file = dir.join(format!("{stem}.{from_locale}.fab"));
    fs::write(&src_file, body).expect("write source fixture");

    let session = Session::new(
        Config::default()
            .with_target(Target::HirFaber)
            .with_dev_locale_root()
            .with_resolved_locale_pack(from_pack),
    );
    let result = reemit_faber(
        &session,
        &to_pack,
        src_file.to_str().expect("utf-8 path"),
        body,
    );
    assert!(
        result.success(),
        "{stem} ({from_locale} → {to_locale}) conversion must succeed: {:?}",
        result
            .diagnostics
            .iter()
            .map(|d| (d.diagnostic_id, d.code, &d.args))
            .collect::<Vec<_>>()
    );
    let converted = result
        .output
        .expect("successful convert carries output")
        .code;

    let out_file = dir.join(format!("{stem}.{from_locale}_to_{to_locale}.fab"));
    fs::write(&out_file, &converted).expect("write converted fixture");
    let check = check_diagnostics_for_source_with_locale_pack(
        out_file.to_str().expect("utf-8 path"),
        &converted,
        false,
        Some(&to_pack),
        None,
    );
    let errors: Vec<_> = check
        .diagnostics
        .iter()
        .filter(|d| d.is_error())
        .map(|d| (d.diagnostic_id, d.code, &d.args))
        .collect();
    assert!(
        check.success && errors.is_empty(),
        "{stem} ({from_locale} → {to_locale}) converted output must pass full check:\nerrors: {errors:?}\n{converted}"
    );
    converted
}

#[test]
fn convert_norma_fs_digest_file_en_de_la_roundtrip() {
    let dir = crate::test_support::test_temp_dir("lib-member-fs");
    let en_source = r#"import from "norma:fs"
import from "norma:fault"

fn probe(string p) → string ⇥ fault.IoFault {
    let string hash ← fs.digest_file(p)
    let string content ← fs.read_file<string>(p)
    let fs.FileStatus status ← fs.stat(p)
    let bool ok ← status.byte_length ≽ 0
    if ok {
        return hash
    }
    return content
}
"#;

    // en → de: `digest_file` must project to `dateiprüfsumme` and check cleanly under `de`.
    let de_code = convert_and_check(dir.path(), "fs", "en", "de", en_source);
    assert!(
        de_code.contains("fs.dateiprüfsumme(p)"),
        "de output must project digest_file → dateiprüfsumme:\n{de_code}"
    );
    assert!(
        !de_code.contains("fs.digest_file"),
        "de output must not leak canonical digest_file:\n{de_code}"
    );
    assert!(
        de_code.contains("fs.FileStatus"),
        "de output must retain fs.FileStatus:\n{de_code}"
    );

    // de → en: returns to canonical `digest_file` and checks cleanly under `en`.
    let back_en = convert_and_check(dir.path(), "fs-back", "de", "en", &de_code);
    assert!(back_en.contains("fs.digest_file(p)"), "{back_en}");
    assert!(!back_en.contains("dateiprüfsumme"), "{back_en}");

    // en → la: projects `digest_file` → `digerere_archivum`, `read_file` → `lege`, `status` → `status`.
    let la_code = convert_and_check(dir.path(), "fs", "en", "la", en_source);
    assert!(
        la_code.contains("fs.digerere_archivum(p)"),
        "la output must project digest_file → digerere_archivum:\n{la_code}"
    );
    assert!(
        la_code.contains("fs.lege<textus>(p)"),
        "la output must project read_file → lege:\n{la_code}"
    );
    assert!(!la_code.contains("fs.digest_file"), "{la_code}");
    assert!(!la_code.contains("fs.read_file"), "{la_code}");

    // la → de: cross-locale between two non-English packs.
    let la_to_de = convert_and_check(dir.path(), "fs-la", "la", "de", &la_code);
    assert!(la_to_de.contains("fs.dateiprüfsumme(p)"), "{la_to_de}");
    assert!(!la_to_de.contains("digerere_archivum"), "{la_to_de}");

    // la → en: returns to English spellings cleanly.
    let la_to_en = convert_and_check(dir.path(), "fs-la-en", "la", "en", &la_code);
    assert!(la_to_en.contains("fs.digest_file(p)"), "{la_to_en}");
    assert!(la_to_en.contains("fs.read_file<string>(p)"), "{la_to_en}");
}

#[test]
fn convert_norma_text_en_la_de_roundtrip() {
    let dir = crate::test_support::test_temp_dir("lib-member-text");
    let en_source = r#"import from "norma:text"

fn probe(string s, string needle) → signed {
    let string rev ← text.reverse(s)
    let bool pal ← text.is_palindrome(rev)
    if pal {
        return text.count(rev, needle)
    }
    return 0
}
"#;

    // en → la: projects `reverse`, `is_palindrome`, `count` to Latin surfaces.
    let la_code = convert_and_check(dir.path(), "text", "en", "la", en_source);
    assert!(la_code.contains("text.retorta(s)"), "{la_code}");
    assert!(la_code.contains("text.reciprocus(rev)"), "{la_code}");
    assert!(la_code.contains("text.reputat(rev, needle)"), "{la_code}");
    assert!(!la_code.contains("text.reverse"), "{la_code}");

    // la → en: restores English surfaces.
    let en_back = convert_and_check(dir.path(), "text-back", "la", "en", &la_code);
    assert!(en_back.contains("text.reverse(s)"), "{en_back}");
    assert!(en_back.contains("text.is_palindrome(rev)"), "{en_back}");
    assert!(en_back.contains("text.count(rev, needle)"), "{en_back}");

    // la → de: `de` defines no `norma:text` rows so it lands on canonical English names and checks cleanly.
    let de_code = convert_and_check(dir.path(), "text-de", "la", "de", &la_code);
    assert!(de_code.contains("text.reverse(s)"), "{de_code}");
    assert!(de_code.contains("text.count(rev, needle)"), "{de_code}");
}

#[test]
fn convert_norma_fs_selective_imports_en_de_la() {
    let dir = crate::test_support::test_temp_dir("lib-member-selective");
    let en_source = r#"import from "norma:fs" let { digest_file, read_file as rf }
import from "norma:fault"

fn probe(string p) → string ⇥ fault.IoFault {
    let string h ← digest_file(p)
    let string body ← rf<string>(p)
    if body.length() ≻ 0 {
        return h
    }
    return body
}
"#;

    // en → de: unaliased `digest_file` projects to `dateiprüfsumme` at import and call site;
    // aliased `read_file as rf` keeps local binding `rf`.
    let de_code = convert_and_check(dir.path(), "sel", "en", "de", en_source);
    assert!(de_code.contains("dateiprüfsumme"), "{de_code}");
    assert!(de_code.contains("dateiprüfsumme(p)"), "{de_code}");
    assert!(!de_code.contains("digest_file"), "{de_code}");
    assert!(de_code.contains("rf<"), "{de_code}");

    // de → en: returns cleanly to `digest_file` and `read_file as rf`.
    let en_back = convert_and_check(dir.path(), "sel-back", "de", "en", &de_code);
    assert!(
        en_back.contains("let { digest_file, read_file as rf }"),
        "{en_back}"
    );
    assert!(en_back.contains("digest_file(p)"), "{en_back}");

    // en → la: `digest_file` → `digerere_archivum`, `read_file as rf` → `lege ut rf`.
    let la_code = convert_and_check(dir.path(), "sel", "en", "la", en_source);
    assert!(
        la_code.contains("sit { digerere_archivum, lege ut rf }"),
        "{la_code}"
    );
    assert!(la_code.contains("digerere_archivum(p)"), "{la_code}");
    assert!(la_code.contains("rf<textus>(p)"), "{la_code}");

    // Collision guard: a local named `dateiprüfsumme` keeps unaliased `digest_file` local name via alias.
    let colliding_en = r#"import from "norma:fs" let { digest_file }
import from "norma:fault"

fn probe(string p) → string ⇥ fault.IoFault {
    let signed dateiprüfsumme ← 1
    if dateiprüfsumme ≻ 0 {
        return digest_file(p)
    }
    return ""
}
"#;
    let collided_de = convert_and_check(dir.path(), "sel-collide", "en", "de", colliding_en);
    assert!(collided_de.contains("dateiprüfsumme"), "{collided_de}");
    assert!(collided_de.contains("digest_file(p)"), "{collided_de}");
}

#[test]
fn convert_norma_sink_collector_and_interface_methods_en_de_la() {
    let dir = crate::test_support::test_temp_dir("lib-member-sink");
    let en_source = r#"import from "norma:sink"
import from "norma:fault"

fn feed(mut sink.Sink<string> out, string line) → void ⇥ fault.IoFault {
    out.sink(line)
    out.flush()
}

fn collect_one(string line) → list<string> ⇥ fault.IoFault {
    mut sink.Collector c ← sink.Collector {}
    c.sink(line)
    c.flush()
    return c.to_list()
}
"#;

    // en → de: both `Sink` and `Collector` project `sink` → `einspeisen`, `flush` → `spülen`.
    let de_code = convert_and_check(dir.path(), "sink", "en", "de", en_source);
    assert!(de_code.contains("out.einspeisen(line)"), "{de_code}");
    assert!(de_code.contains("out.spülen()"), "{de_code}");
    assert!(de_code.contains("c.einspeisen(line)"), "{de_code}");
    assert!(de_code.contains("c.spülen()"), "{de_code}");
    assert!(de_code.contains("c.to_list()"), "{de_code}");
    assert!(!de_code.contains(".sink("), "{de_code}");
    assert!(!de_code.contains(".flush("), "{de_code}");

    // de → en: restores canonical `sink` and `flush`.
    let en_back = convert_and_check(dir.path(), "sink-back", "de", "en", &de_code);
    assert!(en_back.contains("out.sink(line)"), "{en_back}");
    assert!(en_back.contains("out.flush()"), "{en_back}");
    assert!(en_back.contains("c.sink(line)"), "{en_back}");
    assert!(en_back.contains("c.flush()"), "{en_back}");

    // en → la: `Sink` projects `sink` → `immerge`, `flush` → `elue`.
    let la_sink_only = r#"import from "norma:sink"
import from "norma:fault"

fn feed(mut sink.Sink<string> out, string line) → void ⇥ fault.IoFault {
    out.sink(line)
    out.flush()
}
"#;
    let la_code = convert_and_check(dir.path(), "sink-iface", "en", "la", la_sink_only);
    assert!(la_code.contains("out.immerge(line)"), "{la_code}");
    assert!(la_code.contains("out.elue()"), "{la_code}");
    assert!(!la_code.contains(".sink("), "{la_code}");
    assert!(!la_code.contains(".flush("), "{la_code}");
}

#[test]
fn convert_norma_websocket_and_db_types_and_methods_en_la() {
    let dir = crate::test_support::test_temp_dir("lib-member-types");
    let en_source = r#"import from "norma:websocket"
import from "norma:db"
import from "norma:fault"

fn relay(websocket.Socket sock, string msg) → void ⇥ fault.IoFault {
    sock.send(msg)
    sock.close()
}

fn shutdown(db.Connection conn) → bool ⇥ string {
    return conn.close()
}

fn rethrow_db(db.DbFault err) → void ⇥ db.DbFault {
    throw err
}
"#;

    let la_code = convert_and_check(dir.path(), "ws-db", "en", "la", en_source);
    assert!(la_code.contains("websocket.Nexus sock"), "{la_code}");
    assert!(la_code.contains("sock.mitte(msg)"), "{la_code}");
    assert!(la_code.contains("sock.claude()"), "{la_code}");
    assert!(la_code.contains("db.Connexio conn"), "{la_code}");
    assert!(la_code.contains("db.CulpaArcae err"), "{la_code}");
    assert!(la_code.contains("⇥ db.CulpaArcae"), "{la_code}");
    assert!(la_code.contains("conn.claude()"), "{la_code}");
    assert!(!la_code.contains("websocket.Socket"), "{la_code}");
    assert!(!la_code.contains("db.Connection"), "{la_code}");
    assert!(!la_code.contains("db.DbFault"), "{la_code}");

    let en_back = convert_and_check(dir.path(), "ws-db-back", "la", "en", &la_code);
    assert!(en_back.contains("websocket.Socket sock"), "{en_back}");
    assert!(en_back.contains("sock.send(msg)"), "{en_back}");
    assert!(en_back.contains("sock.close()"), "{en_back}");
    assert!(en_back.contains("db.Connection conn"), "{en_back}");
    assert!(en_back.contains("db.DbFault err"), "{en_back}");
    assert!(en_back.contains("⇥ db.DbFault"), "{en_back}");
    assert!(en_back.contains("conn.close()"), "{en_back}");

    // Also verify selective type import (`import from "norma:websocket" let { Socket }`).
    let selective_type_en = r#"import from "norma:websocket" let { Socket }
import from "norma:fault"

fn send_once(Socket sock, string msg) → void ⇥ fault.IoFault {
    sock.send(msg)
    sock.close()
}
"#;
    let selective_type_la =
        convert_and_check(dir.path(), "ws-sel-type", "en", "la", selective_type_en);
    assert!(
        selective_type_la.contains("sit { Nexus }"),
        "{selective_type_la}"
    );
    assert!(
        selective_type_la.contains("Nexus sock"),
        "{selective_type_la}"
    );
    assert!(
        selective_type_la.contains("sock.mitte(msg)"),
        "{selective_type_la}"
    );
    assert!(
        selective_type_la.contains("sock.claude()"),
        "{selective_type_la}"
    );
    let selective_type_en_back = convert_and_check(
        dir.path(),
        "ws-sel-type-back",
        "la",
        "en",
        &selective_type_la,
    );
    assert!(
        selective_type_en_back.contains("let { Socket }"),
        "{selective_type_en_back}"
    );
    assert!(
        selective_type_en_back.contains("Socket sock"),
        "{selective_type_en_back}"
    );
    assert!(
        selective_type_en_back.contains("sock.send(msg)"),
        "{selective_type_en_back}"
    );
}

#[test]
fn revalidation_fails_closed_on_unprojected_canonical_library_member_in_strict_pack() {
    let dir = crate::test_support::test_temp_dir("lib-member-fail-closed");
    let en_source = r#"import from "norma:fs"
import from "norma:fault"

fn hash_of(string p) → string ⇥ fault.IoFault {
    return fs.digest_file(p)
}
"#;
    let file = dir.path().join("digest.fab");
    fs::write(&file, en_source).expect("write fixture");

    let en_pack = installed_pack("en");
    let mut de_pack = installed_pack("de");
    merge_library_locale_packs(&mut de_pack, [norma_root()]).expect("merge de norma pack");

    let session = Session::new(
        Config::default()
            .with_target(Target::HirFaber)
            .with_dev_locale_root()
            .with_resolved_locale_pack(en_pack),
    );
    let input =
        analyze_prepared_program_path(&session, &file, en_source).expect("analyze en input");

    // First convert normally to obtain valid German surface syntax, then deliberately
    // corrupt `dateiprüfsumme` back to the unprojected canonical `digest_file` — the
    // exact broken output `faber convert` used to accept with exit 0.
    let valid_de = convert_and_check(dir.path(), "digest", "en", "de", en_source);
    assert!(valid_de.contains("fs.dateiprüfsumme(p)"), "{valid_de}");
    let broken_de = valid_de.replace("fs.dateiprüfsumme(p)", "fs.digest_file(p)");

    let err = revalidate_emitted_output(&session, file.to_str().expect("utf-8 path"), &broken_de, &input, &de_pack)
        .expect_err(
            "revalidation must fail closed when emitted output leaves canonical digest_file under strict de pack",
        );
    assert_eq!(
        err.diagnostic_id,
        Some(DiagnosticId::VariantPathSpellingReanalysisFailed),
        "expected reanalysis refusal diagnostic, got: {err:?}"
    );
}
