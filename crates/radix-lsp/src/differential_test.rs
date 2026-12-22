use crate::diagnostics::{file_path_for_uri, uri_for_file_path};
use crate::position::{LineIndex, range_for_text_span};
use crate::protocol::{
    DiagnosticSeverity, FullDocumentDiagnosticReport, LspDiagnostic, OutgoingMessage,
    PublishDiagnosticsParams, Range,
};
use crate::{Server, ServerConfig};
use radix_ide::source::{BodyCoordinates, LineIndex as IdeLineIndex, diagnostic_raw_span};
use radix_module::diagnostics::{Diagnostic, Severity};
use radix_module::driver::Config;
use radix_module::locale::{LocalePack, workspace_locale_pack_path};
use radix_program::analyze::{AnalysisSeams, analyze_package};
use radix_program::discovery::PackageSpec;
use radix_program::library::LibraryResolver;
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// Normalized diagnostic identity used for exact set equality across incremental LSP,
/// fresh clean LSP, and fresh `analyze_package` runs without asserting English prose.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct DiagKey {
    uri: String,
    severity_rank: Option<u8>,
    code: Option<String>,
    start_line: u32,
    start_char: u32,
    end_line: u32,
    end_char: u32,
}

impl DiagKey {
    fn from_parts(
        uri: String,
        severity: Option<DiagnosticSeverity>,
        code: Option<String>,
        range: Range,
    ) -> Self {
        let severity_rank = severity.map(|s| match s {
            DiagnosticSeverity::Error => 1,
            DiagnosticSeverity::Warning => 2,
            DiagnosticSeverity::Information => 3,
            DiagnosticSeverity::Hint => 4,
        });
        Self {
            uri,
            severity_rank,
            code,
            start_line: range.start.line,
            start_char: range.start.character,
            end_line: range.end.line,
            end_char: range.end.character,
        }
    }

    fn from_lsp(uri: &str, diag: &LspDiagnostic) -> Self {
        Self::from_parts(uri.to_owned(), diag.severity, diag.code.clone(), diag.range)
    }
}

struct DiffWorkspace {
    dir: PathBuf,
    canonical_dir: PathBuf,
    files: BTreeMap<String, String>,
}

impl DiffWorkspace {
    fn new(label: &str) -> Self {
        let unique = format!(
            "radix-lsp-diff-{label}-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .expect("system clock")
                .as_nanos()
        );
        let dir = std::env::temp_dir().join(unique);
        fs::create_dir_all(&dir).expect("create diff workspace dir");
        let canonical_dir = fs::canonicalize(&dir).expect("canonicalize diff workspace dir");
        Self {
            dir,
            canonical_dir,
            files: BTreeMap::new(),
        }
    }

    fn root_uri(&self) -> String {
        uri_for_file_path(&self.canonical_dir)
    }

    fn path(&self, rel: &str) -> PathBuf {
        self.canonical_dir.join(rel)
    }

    fn uri(&self, rel: &str) -> String {
        uri_for_file_path(&self.path(rel))
    }

    fn write(&mut self, rel: &str, text: &str) -> String {
        let path = self.dir.join(rel);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).expect("create parent dir");
        }
        fs::write(&path, text).expect("write workspace file");
        let canonical = fs::canonicalize(&path).expect("canonicalize written file");
        self.files.insert(rel.to_owned(), text.to_owned());
        uri_for_file_path(&canonical)
    }

    fn remove(&mut self, rel: &str) -> String {
        let uri = self.uri(rel);
        let path = self.dir.join(rel);
        fs::remove_file(&path).expect("remove workspace file");
        self.files.remove(rel);
        uri
    }

    fn text(&self, rel: &str) -> &str {
        self.files.get(rel).expect("tracked file text").as_str()
    }
}

impl Drop for DiffWorkspace {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

fn default_locale_pack(
    _input: &Path,
    _locale: Option<&str>,
) -> Result<Option<LocalePack>, Box<Diagnostic>> {
    let path = workspace_locale_pack_path("en");
    let pack = LocalePack::from_toml_path(path).map_err(|err| {
        Box::new(
            Diagnostic::error(format!("failed to load English locale pack: {err}"))
                .with_phase(radix_module::diagnostics::DiagnosticPhase::Lex),
        )
    })?;
    Ok(Some(pack))
}

fn accept_manifest(_spec: &PackageSpec) -> Result<(), Box<Diagnostic>> {
    Ok(())
}

fn empty_resolver(
    _config: &Config,
    _package_root: &Path,
) -> Result<LibraryResolver, Vec<Diagnostic>> {
    Ok(LibraryResolver::with_optional_home(None))
}

fn test_seams() -> AnalysisSeams {
    AnalysisSeams {
        locale_loader: default_locale_pack,
        manifest_validator: accept_manifest,
        resolver_for_package: empty_resolver,
    }
}

fn init_server(root_uri: &str) -> Server {
    let mut server = Server::new(ServerConfig::default());
    let init = json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "rootUri": root_uri,
            "capabilities": {}
        }
    });
    assert_eq!(server.handle_raw_message(&init.to_string()).len(), 1);
    let initialized = json!({
        "jsonrpc": "2.0",
        "method": "initialized",
        "params": {}
    });
    assert!(
        server
            .handle_raw_message(&initialized.to_string())
            .is_empty()
    );
    server
}

fn send_open(
    server: &mut Server,
    uri: &str,
    version: i32,
    text: &str,
) -> Vec<PublishDiagnosticsParams> {
    let msg = json!({
        "jsonrpc": "2.0",
        "method": "textDocument/didOpen",
        "params": {
            "textDocument": {
                "uri": uri,
                "languageId": "faber",
                "version": version,
                "text": text
            }
        }
    });
    extract_publish_all(&server.handle_raw_message(&msg.to_string()))
}

fn send_change(
    server: &mut Server,
    uri: &str,
    version: i32,
    text: &str,
) -> Vec<PublishDiagnosticsParams> {
    let msg = json!({
        "jsonrpc": "2.0",
        "method": "textDocument/didChange",
        "params": {
            "textDocument": { "uri": uri, "version": version },
            "contentChanges": [{ "text": text }]
        }
    });
    extract_publish_all(&server.handle_raw_message(&msg.to_string()))
}

fn send_range_change(
    server: &mut Server,
    uri: &str,
    version: i32,
    range: Range,
    text: &str,
) -> Vec<PublishDiagnosticsParams> {
    let msg = json!({
        "jsonrpc": "2.0",
        "method": "textDocument/didChange",
        "params": {
            "textDocument": { "uri": uri, "version": version },
            "contentChanges": [{
                "range": range,
                "text": text
            }]
        }
    });
    extract_publish_all(&server.handle_raw_message(&msg.to_string()))
}

fn send_close(server: &mut Server, uri: &str) -> Vec<PublishDiagnosticsParams> {
    let msg = json!({
        "jsonrpc": "2.0",
        "method": "textDocument/didClose",
        "params": { "textDocument": { "uri": uri } }
    });
    extract_publish_all(&server.handle_raw_message(&msg.to_string()))
}

fn pull_diagnostics(server: &mut Server, uri: &str) -> Vec<LspDiagnostic> {
    let msg = json!({
        "jsonrpc": "2.0",
        "id": 99,
        "method": "textDocument/diagnostic",
        "params": { "textDocument": { "uri": uri } }
    });
    let replies = server.handle_raw_message(&msg.to_string());
    assert_eq!(replies.len(), 1, "expected one pull diagnostic response");
    let OutgoingMessage::Response(resp) = &replies[0] else {
        panic!("expected response for pull diagnostics");
    };
    let value: Value = resp.result.clone().expect("pull diagnostic result");
    let report: FullDocumentDiagnosticReport =
        serde_json::from_value(value).expect("decode pull diagnostic report");
    assert_eq!(report.kind, "full");
    report.items
}

fn extract_publish_all(messages: &[OutgoingMessage]) -> Vec<PublishDiagnosticsParams> {
    messages
        .iter()
        .filter_map(|msg| match msg {
            OutgoingMessage::Notification(notif)
                if notif.method == "textDocument/publishDiagnostics" =>
            {
                Some(
                    serde_json::from_value(notif.params.clone())
                        .expect("decode publishDiagnostics params"),
                )
            }
            _ => None,
        })
        .collect()
}

fn lsp_diag_set(server: &mut Server, open_uris: &[String]) -> BTreeSet<DiagKey> {
    let mut set = BTreeSet::new();
    for uri in open_uris {
        let snap_diags = server
            .document(uri)
            .unwrap_or_else(|| panic!("expected open snapshot for {uri}"))
            .diagnostics
            .clone();
        let pulled = pull_diagnostics(server, uri);
        assert_eq!(
            snap_diags, pulled,
            "pull diagnostics diverged from snapshot diagnostics for {uri}"
        );
        for diag in &snap_diags {
            set.insert(DiagKey::from_lsp(uri, diag));
        }
    }
    set
}

fn fresh_lsp_diag_set(ws: &DiffWorkspace, open_rels: &[&str]) -> BTreeSet<DiagKey> {
    let mut fresh = init_server(&ws.root_uri());
    let mut open_uris = Vec::with_capacity(open_rels.len());
    for rel in open_rels {
        let uri = ws.uri(rel);
        send_open(&mut fresh, &uri, 1, ws.text(rel));
        open_uris.push(uri);
    }
    lsp_diag_set(&mut fresh, &open_uris)
}

fn analyze_package_diag_set(ws: &DiffWorkspace, entry_rel: &str) -> BTreeSet<DiagKey> {
    let entry_path = ws.path(entry_rel);
    let raw_diags = match analyze_package(&Config::default(), &entry_path, &test_seams()) {
        Ok(program) => program.diagnostics,
        Err(diags) => diags,
    };
    let mut set = BTreeSet::new();
    for diag in raw_diags {
        let diag_path = PathBuf::from(&diag.file);
        let canonical = fs::canonicalize(&diag_path).unwrap_or(diag_path);
        let uri = uri_for_file_path(&canonical);
        let source = fs::read_to_string(&canonical).unwrap_or_default();
        let ide_line_index = IdeLineIndex::new(&source);
        let body_coords = BodyCoordinates::from_raw_source(&diag.file, &source);
        let span = diagnostic_raw_span(&ide_line_index, body_coords, &diag);
        let line_index = LineIndex::new(&source);
        let range = range_for_text_span(&line_index, span);
        let severity = Some(match diag.severity {
            Severity::Error => DiagnosticSeverity::Error,
            Severity::Warning => DiagnosticSeverity::Warning,
            Severity::Info => DiagnosticSeverity::Information,
        });
        set.insert(DiagKey::from_parts(
            uri,
            severity,
            diag.display_label(),
            range,
        ));
    }
    set
}

fn assert_lsp_parity(step: &str, server: &mut Server, ws: &DiffWorkspace, open_rels: &[&str]) {
    let open_uris: Vec<String> = open_rels.iter().map(|rel| ws.uri(rel)).collect();
    let inc = lsp_diag_set(server, &open_uris);
    let fresh = fresh_lsp_diag_set(ws, open_rels);
    assert_eq!(
        inc, fresh,
        "[{step}] incremental LSP diagnostics diverged from fresh clean LSP\n  incremental: {inc:#?}\n  fresh:       {fresh:#?}"
    );
}

fn assert_package_parity(
    step: &str,
    server: &mut Server,
    ws: &DiffWorkspace,
    entry_rel: &str,
    package_rels: &[&str],
) {
    let pkg_uris: Vec<String> = package_rels.iter().map(|rel| ws.uri(rel)).collect();
    let inc = lsp_diag_set(server, &pkg_uris);
    let pkg = analyze_package_diag_set(ws, entry_rel);
    assert_eq!(
        inc, pkg,
        "[{step}] incremental LSP diagnostics diverged from fresh analyze_package\n  incremental: {inc:#?}\n  package:     {pkg:#?}"
    );
}

fn build_15_module_fixture() -> (DiffWorkspace, Vec<&'static str>) {
    let mut ws = DiffWorkspace::new("15mod");
    let modules: &[(&str, &str)] = &[
        // Layer 0: 5 leaf modules
        (
            "leaf_a.fab",
            "@ public\nfn compute_a(signed x) → signed {\n    return x + 1\n}\n\n@ public\nfn scale_a(signed x) → signed {\n    return x * 2\n}\n",
        ),
        (
            "leaf_b.fab",
            "@ public\nfn compute_b(signed x) → signed {\n    return x + 2\n}\n\n@ public\nfn mix_b(signed x, signed y) → signed {\n    return x + y\n}\n",
        ),
        (
            "leaf_c.fab",
            "@ public\nfn compute_c(signed x) → signed {\n    return x + 3\n}\n\n@ public\nfn bias_c(signed x) → signed {\n    return x - 1\n}\n",
        ),
        (
            "leaf_d.fab",
            "@ public\nfn compute_d(signed x) → signed {\n    return x + 4\n}\n\n@ public\nfn double_d(signed x) → signed {\n    return x * 2\n}\n",
        ),
        (
            "leaf_e.fab",
            "@ public\nfn compute_e(signed x) → signed {\n    return x + 5\n}\n\n@ public\nfn shift_e(signed x) → signed {\n    return x + 10\n}\n",
        ),
        // Layer 1: 4 mid modules (leaf_b, leaf_c, leaf_d are shared diamonds)
        (
            "mid_1.fab",
            "import from \"./leaf_a\" let la\nimport from \"./leaf_b\" let lb\n\n@ public\nfn combine_1(signed x) → signed {\n    return la.compute_a(x) + lb.compute_b(x)\n}\n",
        ),
        (
            "mid_2.fab",
            "import from \"./leaf_b\" let lb\nimport from \"./leaf_c\" let lc\n\n@ public\nfn combine_2(signed x) → signed {\n    return lb.mix_b(x, lc.compute_c(x))\n}\n",
        ),
        (
            "mid_3.fab",
            "import from \"./leaf_c\" let lc\nimport from \"./leaf_d\" let ld\n\n@ public\nfn combine_3(signed x) → signed {\n    return lc.bias_c(x) + ld.compute_d(x)\n}\n",
        ),
        (
            "mid_4.fab",
            "import from \"./leaf_d\" let ld\nimport from \"./leaf_e\" let le\n\n@ public\nfn combine_4(signed x) → signed {\n    return ld.double_d(x) + le.compute_e(x)\n}\n",
        ),
        // Layer 2: 2 service modules
        (
            "svc_left.fab",
            "import from \"./mid_1\" let m1\nimport from \"./mid_2\" let m2\n\n@ public\nfn run_left(signed x) → signed {\n    return m1.combine_1(x) + m2.combine_2(x)\n}\n",
        ),
        (
            "svc_right.fab",
            "import from \"./mid_3\" let m3\nimport from \"./mid_4\" let m4\n\n@ public\nfn run_right(signed x) → signed {\n    return m3.combine_3(x) + m4.combine_4(x)\n}\n",
        ),
        // Layer 3: entry module
        (
            "main.fab",
            "import from \"./svc_left\" let sl\nimport from \"./svc_right\" let sr\n\nmain {\n    let signed ? ← sl.run_left(3) + sr.run_right(4)\n}\n",
        ),
        // Independent 3-module utility island
        (
            "util_1.fab",
            "@ public\nfn base_util(signed x) → signed {\n    return x + 100\n}\n",
        ),
        (
            "util_2.fab",
            "import from \"./util_1\" let u1\n\n@ public\nfn wrap_util(signed x) → signed {\n    return u1.base_util(x) + 1\n}\n",
        ),
        (
            "util_3.fab",
            "import from \"./util_2\" let u2\n\n@ public\nfn top_util(signed x) → signed {\n    return u2.wrap_util(x) * 2\n}\n",
        ),
    ];

    let mut rels = Vec::with_capacity(modules.len());
    for &(rel, src) in modules {
        ws.write(rel, src);
        rels.push(rel);
    }
    (ws, rels)
}

const MAIN_GRAPH_RELS: &[&str] = &[
    "leaf_a.fab",
    "leaf_b.fab",
    "leaf_c.fab",
    "leaf_d.fab",
    "leaf_e.fab",
    "mid_1.fab",
    "mid_2.fab",
    "mid_3.fab",
    "mid_4.fab",
    "svc_left.fab",
    "svc_right.fab",
    "main.fab",
];

#[test]
fn differential_15_module_edit_revert_warning_syntax_and_repair_sequence() {
    let (mut ws, all_rels) = build_15_module_fixture();
    let mut server = init_server(&ws.root_uri());
    let mut versions: BTreeMap<String, i32> = BTreeMap::new();

    for rel in &all_rels {
        let uri = ws.uri(rel);
        versions.insert(uri.clone(), 1);
        let pub_msgs = send_open(&mut server, &uri, 1, ws.text(rel));
        for p in pub_msgs {
            assert!(
                p.diagnostics.is_empty(),
                "expected clean baseline for {}, got {:?}",
                p.uri,
                p.diagnostics
            );
        }
    }

    let mut bump_change = |server: &mut Server, ws: &mut DiffWorkspace, rel: &str, src: &str| {
        let uri = ws.write(rel, src);
        let ver = versions.entry(uri.clone()).or_insert(0);
        *ver += 1;
        send_change(server, &uri, *ver, src)
    };

    // Step 0: baseline parity against both fresh LSP and analyze_package.
    assert_lsp_parity("baseline", &mut server, &ws, &all_rels);
    assert_package_parity("baseline", &mut server, &ws, "main.fab", MAIN_GRAPH_RELS);

    // Step 1: leaf body edit on leaf_a.fab -> 14 other modules skipped.
    let leaf_a_v1 = ws.text("leaf_a.fab").to_owned();
    let leaf_a_body_edit = "\
# Body-only rewrite with extra whitespace and comments.

@ public
fn compute_a(signed x) → signed {
    let signed tmp ← x
    return tmp + 1
}

@ public
fn scale_a(signed x) → signed {
    return x + x
}
";
    let hits_before = server.cache_metrics().digest_hits;
    let pub_step1 = bump_change(&mut server, &mut ws, "leaf_a.fab", leaf_a_body_edit);
    assert_eq!(pub_step1.len(), 1);
    assert_eq!(pub_step1[0].uri, ws.uri("leaf_a.fab"));
    assert_eq!(server.cache_metrics().digest_hits, hits_before + 1);
    assert_eq!(
        server.cache_metrics().last_reanalyzed_uris,
        vec![ws.uri("leaf_a.fab")]
    );
    assert_eq!(server.cache_metrics().last_skipped_uris.len(), 14);
    assert_lsp_parity("leaf_a body edit", &mut server, &ws, &all_rels);
    assert_package_parity(
        "leaf_a body edit",
        &mut server,
        &ws,
        "main.fab",
        MAIN_GRAPH_RELS,
    );

    // Step 2: diamond leaf body edit on leaf_b.fab -> 14 other modules skipped.
    let leaf_b_body_edit = "\
# Diamond leaf body-only edit.
@ public
fn compute_b(signed x) → signed {
    return x + 1 + 1
}

@ public
fn mix_b(signed x, signed y) → signed {
    return y + x
}
";
    let hits_before = server.cache_metrics().digest_hits;
    let pub_step2 = bump_change(&mut server, &mut ws, "leaf_b.fab", leaf_b_body_edit);
    assert_eq!(pub_step2.len(), 1);
    assert_eq!(server.cache_metrics().digest_hits, hits_before + 1);
    assert_eq!(server.cache_metrics().last_skipped_uris.len(), 14);
    assert_lsp_parity("leaf_b diamond body edit", &mut server, &ws, &all_rels);
    assert_package_parity(
        "leaf_b diamond body edit",
        &mut server,
        &ws,
        "main.fab",
        MAIN_GRAPH_RELS,
    );

    // Step 3: provider interface signature change on leaf_a.fab.
    let leaf_a_sig_change = "\
@ public
fn compute_a(signed x, signed delta) → signed {
    return x + delta
}

@ public
fn scale_a(signed x) → signed {
    return x * 2
}
";
    let _pub_step3 = bump_change(&mut server, &mut ws, "leaf_a.fab", leaf_a_sig_change);
    let reanalyzed = &server.cache_metrics().last_reanalyzed_uris;
    let skipped = &server.cache_metrics().last_skipped_uris;
    assert!(reanalyzed.contains(&ws.uri("leaf_a.fab")));
    assert!(reanalyzed.contains(&ws.uri("mid_1.fab")));
    for unaffected in [
        "leaf_c.fab",
        "leaf_d.fab",
        "leaf_e.fab",
        "mid_3.fab",
        "mid_4.fab",
        "svc_right.fab",
        "util_1.fab",
        "util_2.fab",
        "util_3.fab",
    ] {
        assert!(
            skipped.contains(&ws.uri(unaffected)),
            "expected {unaffected} to be skipped on leaf_a signature edit, reanalyzed={reanalyzed:?}, skipped={skipped:?}"
        );
    }
    assert!(
        server
            .document(&ws.uri("mid_1.fab"))
            .expect("mid_1 doc")
            .diagnostics
            .iter()
            .any(|d| d.severity == Some(DiagnosticSeverity::Error)),
        "expected error diagnostic in mid_1.fab after leaf_a signature change"
    );
    assert_lsp_parity("leaf_a signature change", &mut server, &ws, &all_rels);

    // Step 4: revert leaf_a.fab back to original signature -> clean recovery.
    let _pub_step4 = bump_change(&mut server, &mut ws, "leaf_a.fab", &leaf_a_v1);
    assert_lsp_parity("leaf_a signature revert", &mut server, &ws, &all_rels);
    assert_package_parity(
        "leaf_a signature revert",
        &mut server,
        &ws,
        "main.fab",
        MAIN_GRAPH_RELS,
    );

    // Step 5: warning shift — add an unused local warning in leaf_e.fab.
    let leaf_e_v1 = ws.text("leaf_e.fab").to_owned();
    let leaf_e_warn = "\
@ public
fn compute_e(signed x) → signed {
    let signed unused_w ← 0
    return x + 5
}

@ public
fn shift_e(signed x) → signed {
    return x + 10
}
";
    let _pub_step5 = bump_change(&mut server, &mut ws, "leaf_e.fab", leaf_e_warn);
    let leaf_e_path = file_path_for_uri(&ws.uri("leaf_e.fab")).expect("leaf_e path");
    assert!(
        !server
            .semantic_cache()
            .entry(&leaf_e_path)
            .expect("leaf_e cache")
            .is_provable(),
        "warning-bearing module must fail closed"
    );
    assert!(
        server
            .document(&ws.uri("leaf_e.fab"))
            .expect("leaf_e doc")
            .diagnostics
            .iter()
            .any(|d| d.severity == Some(DiagnosticSeverity::Warning)),
        "expected warning in leaf_e.fab"
    );
    assert_lsp_parity("leaf_e warning added", &mut server, &ws, &all_rels);
    assert_package_parity(
        "leaf_e warning added",
        &mut server,
        &ws,
        "main.fab",
        MAIN_GRAPH_RELS,
    );

    // Step 6: warning shift across module boundary — add @ faber deprecated in util_1.fab.
    let util_1_v1 = ws.text("util_1.fab").to_owned();
    let util_1_deprecated = "\
@ faber deprecated { note = \"use base_util_v2\" }
@ public
fn base_util(signed x) → signed {
    return x + 100
}
";
    let _pub_step6 = bump_change(&mut server, &mut ws, "util_1.fab", util_1_deprecated);
    assert_lsp_parity("util_1 deprecation added", &mut server, &ws, &all_rels);

    // Step 7: clear both warnings (leaf_e.fab and util_1.fab).
    let _pub_step7a = bump_change(&mut server, &mut ws, "leaf_e.fab", &leaf_e_v1);
    let _pub_step7b = bump_change(&mut server, &mut ws, "util_1.fab", &util_1_v1);
    assert_lsp_parity("warnings cleared", &mut server, &ws, &all_rels);
    assert_package_parity(
        "warnings cleared",
        &mut server,
        &ws,
        "main.fab",
        MAIN_GRAPH_RELS,
    );

    // Step 8: syntax error in diamond leaf_c.fab -> fail closed, exact parity with fresh LSP.
    let leaf_c_v1 = ws.text("leaf_c.fab").to_owned();
    let leaf_c_syntax_err = "\
@ public
fn compute_c(signed x → signed {
    return x + 3
}
";
    let fallbacks_before = server.cache_metrics().full_fallbacks;
    let _pub_step8 = bump_change(&mut server, &mut ws, "leaf_c.fab", leaf_c_syntax_err);
    assert!(server.cache_metrics().full_fallbacks > fallbacks_before);
    assert_lsp_parity("leaf_c syntax error", &mut server, &ws, &all_rels);

    // Step 9: repair leaf_c.fab -> all 15 modules clean and match analyze_package.
    let _pub_step9 = bump_change(&mut server, &mut ws, "leaf_c.fab", &leaf_c_v1);
    assert_lsp_parity("leaf_c repaired", &mut server, &ws, &all_rels);
    assert_package_parity(
        "leaf_c repaired",
        &mut server,
        &ws,
        "main.fab",
        MAIN_GRAPH_RELS,
    );

    // Step 10: mid-tier return type change on mid_4.fab -> svc_right invalidates, util_* skipped.
    let mid_4_v1 = ws.text("mid_4.fab").to_owned();
    let mid_4_ret_change = "\
import from \"./leaf_d\" let ld
import from \"./leaf_e\" let le

@ public
fn combine_4(signed x) → string {
    return \"changed\"
}
";
    let _pub_step10 = bump_change(&mut server, &mut ws, "mid_4.fab", mid_4_ret_change);
    assert!(
        server
            .cache_metrics()
            .last_reanalyzed_uris
            .contains(&ws.uri("svc_right.fab"))
    );
    assert!(
        server
            .cache_metrics()
            .last_skipped_uris
            .contains(&ws.uri("util_1.fab"))
    );
    assert_lsp_parity("mid_4 return type change", &mut server, &ws, &all_rels);

    // Step 11: revert mid_4.fab -> clean again.
    let _pub_step11 = bump_change(&mut server, &mut ws, "mid_4.fab", &mid_4_v1);
    assert_lsp_parity("mid_4 revert", &mut server, &ws, &all_rels);
    assert_package_parity(
        "mid_4 revert",
        &mut server,
        &ws,
        "main.fab",
        MAIN_GRAPH_RELS,
    );

    // Step 12: incremental range edit (change `+ 100` to `+ 200` in util_1.fab).
    let needle = "+ 100";
    let offset = util_1_v1.find(needle).expect("find needle in util_1.fab");
    let line_idx = LineIndex::new(&util_1_v1);
    let range = Range {
        start: line_idx.position_at_byte(offset),
        end: line_idx.position_at_byte(offset + needle.len()),
    };
    let util_1_v2 = util_1_v1.replacen(needle, "+ 200", 1);
    let util_1_uri = ws.write("util_1.fab", &util_1_v2);
    let ver = versions.entry(util_1_uri.clone()).or_insert(0);
    *ver += 1;
    let range_pub = send_range_change(&mut server, &util_1_uri, *ver, range, "+ 200");
    assert_eq!(range_pub.len(), 1);
    assert_eq!(range_pub[0].uri, util_1_uri);
    assert_lsp_parity("util_1 range body edit", &mut server, &ws, &all_rels);
}

#[test]
fn differential_file_deletion_close_and_reopen_sequence() {
    let mut ws = DiffWorkspace::new("del-close-reopen");
    let leaf_v1 = "@ public\nfn value() → signed {\n    return 42\n}\n";
    let mid_src = "import from \"./leaf\" let leaf\n\n@ public\nfn doubled() → signed {\n    return leaf.value() * 2\n}\n";
    let main_src = "import from \"./mid\" let mid\n\nmain {\n    let signed ? ← mid.doubled()\n}\n";
    let util_src = "@ public\nfn idle() → signed {\n    return 1\n}\n";

    let leaf_uri = ws.write("leaf.fab", leaf_v1);
    let mid_uri = ws.write("mid.fab", mid_src);
    let main_uri = ws.write("main.fab", main_src);
    let util_uri = ws.write("util.fab", util_src);

    let mut server = init_server(&ws.root_uri());
    send_open(&mut server, &leaf_uri, 1, leaf_v1);
    send_open(&mut server, &mid_uri, 1, mid_src);
    send_open(&mut server, &main_uri, 1, main_src);
    send_open(&mut server, &util_uri, 1, util_src);

    assert_lsp_parity(
        "baseline",
        &mut server,
        &ws,
        &["leaf.fab", "mid.fab", "main.fab", "util.fab"],
    );
    assert_package_parity(
        "baseline",
        &mut server,
        &ws,
        "main.fab",
        &["leaf.fab", "mid.fab", "main.fab"],
    );

    // Step 1: delete leaf.fab from disk and send didClose.
    ws.remove("leaf.fab");
    let close_pub = send_close(&mut server, &leaf_uri);
    assert!(
        close_pub
            .iter()
            .any(|p| p.uri == leaf_uri && p.diagnostics.is_empty()),
        "closing deleted file must publish empty diagnostics for it"
    );
    assert!(
        server
            .document(&mid_uri)
            .expect("mid doc")
            .diagnostics
            .iter()
            .any(|d| d.severity == Some(DiagnosticSeverity::Error)),
        "mid.fab must report error when imported leaf.fab is deleted and closed"
    );
    assert_lsp_parity(
        "after leaf delete + close",
        &mut server,
        &ws,
        &["mid.fab", "main.fab", "util.fab"],
    );

    // Step 2: restore leaf.fab with incompatible signature and re-open it.
    let leaf_v2 = "@ public\nfn value(signed extra) → signed {\n    return 42 + extra\n}\n";
    ws.write("leaf.fab", leaf_v2);
    send_open(&mut server, &leaf_uri, 2, leaf_v2);
    assert_lsp_parity(
        "after leaf restore (incompatible) + reopen",
        &mut server,
        &ws,
        &["leaf.fab", "mid.fab", "main.fab", "util.fab"],
    );

    // Step 3: restore original leaf.fab via didChange -> all clean again.
    ws.write("leaf.fab", leaf_v1);
    send_change(&mut server, &leaf_uri, 3, leaf_v1);
    assert_lsp_parity(
        "after leaf repair",
        &mut server,
        &ws,
        &["leaf.fab", "mid.fab", "main.fab", "util.fab"],
    );
    assert_package_parity(
        "after leaf repair",
        &mut server,
        &ws,
        "main.fab",
        &["leaf.fab", "mid.fab", "main.fab"],
    );

    // Step 4: unsaved breaking edit in buffer, then didClose reverts to clean disk file.
    send_change(&mut server, &leaf_uri, 4, leaf_v2);
    assert!(
        server
            .document(&mid_uri)
            .expect("mid doc")
            .diagnostics
            .iter()
            .any(|d| d.severity == Some(DiagnosticSeverity::Error))
    );
    send_close(&mut server, &leaf_uri);
    assert_lsp_parity(
        "after unsaved breaking edit + close revert",
        &mut server,
        &ws,
        &["mid.fab", "main.fab", "util.fab"],
    );

    // Step 5: on-disk leaf.fab becomes incompatible, re-open with clean overlay, then close
    // (closing reverts to incompatible on-disk file; transitive dependent main.fab must stay in parity).
    let leaf_ret_break = "@ public\nfn value() → string {\n    return \"oops\"\n}\n";
    let mut disk_ws = DiffWorkspace::new("close-to-broken-disk");
    let d_leaf = disk_ws.write("leaf.fab", leaf_ret_break);
    let d_mid = disk_ws.write("mid.fab", mid_src);
    let d_main = disk_ws.write("main.fab", main_src);
    let mut d_server = init_server(&disk_ws.root_uri());
    send_open(&mut d_server, &d_leaf, 1, leaf_v1);
    send_open(&mut d_server, &d_mid, 1, mid_src);
    send_open(&mut d_server, &d_main, 1, main_src);
    assert!(
        d_server
            .document(&d_mid)
            .expect("mid doc")
            .diagnostics
            .is_empty()
    );
    send_close(&mut d_server, &d_leaf);
    assert_lsp_parity(
        "after closing clean overlay over incompatible disk leaf",
        &mut d_server,
        &disk_ws,
        &["mid.fab", "main.fab"],
    );

    // Step 6: 2-hop transitive didClose where mid.fab exposes a class type from leaf.fab.
    // Closing leaf.fab reverts to a disk version where `Item.count` is replaced with `Item.name`,
    // so main.fab (2 hops away from leaf.fab) MUST report a missing-field error on `.count`.
    let item_leaf_clean = "@ public\nclass Item {\n    let signed count\n}\n\n@ public\nfn make() → Item {\n    return Item { count ← 7 }\n}\n";
    let item_leaf_disk_broken = "@ public\nclass Item {\n    let string name\n}\n\n@ public\nfn make() → Item {\n    return Item { name ← \"seven\" }\n}\n";
    let item_mid = "import from \"./leaf\" let leaf\n\n@ public\nfn get_item() → leaf.Item {\n    return leaf.make()\n}\n";
    let item_main =
        "import from \"./mid\" let mid\n\nmain {\n    let signed ? ← mid.get_item().count\n}\n";
    let mut r_ws = DiffWorkspace::new("close-transitive-class");
    let r_leaf = r_ws.write("leaf.fab", item_leaf_disk_broken);
    let r_mid = r_ws.write("mid.fab", item_mid);
    let r_main = r_ws.write("main.fab", item_main);
    let mut r_server = init_server(&r_ws.root_uri());
    send_open(&mut r_server, &r_leaf, 1, item_leaf_clean);
    send_open(&mut r_server, &r_mid, 1, item_mid);
    send_open(&mut r_server, &r_main, 1, item_main);
    let baseline_main_diags = r_server
        .document(&r_main)
        .expect("item main doc")
        .diagnostics
        .clone();
    assert!(
        baseline_main_diags.is_empty(),
        "expected clean baseline with overlay leaf, got {baseline_main_diags:?}"
    );
    send_close(&mut r_server, &r_leaf);
    assert_lsp_parity(
        "after closing leaf behind mid returning leaf.Item",
        &mut r_server,
        &r_ws,
        &["mid.fab", "main.fab"],
    );
}

#[test]
fn differential_cross_module_purity_and_deprecation_shifts() {
    let mut ws = DiffWorkspace::new("pure-dep-shifts");
    let leaf_pure = "@ public\nfn helper(signed x) pure → signed {\n    return x + 1\n}\n";
    let leaf_impure =
        "@ public\nfn helper(signed x) → signed {\n    print x\n    return x + 1\n}\n";
    let leaf_deprecated = "@ faber deprecated { note = \"use helper_v2\" }\n@ public\nfn helper(signed x) pure → signed {\n    return x + 1\n}\n";
    let mid_src = "import from \"./leaf\" let leaf\n\n@ public\nfn call_pure(signed x) pure → signed {\n    return leaf.helper(x)\n}\n";
    let main_src =
        "import from \"./mid\" let mid\n\nmain {\n    let signed ? ← mid.call_pure(5)\n}\n";

    let leaf_uri = ws.write("leaf.fab", leaf_pure);
    let mid_uri = ws.write("mid.fab", mid_src);
    let main_uri = ws.write("main.fab", main_src);

    let mut server = init_server(&ws.root_uri());
    send_open(&mut server, &leaf_uri, 1, leaf_pure);
    send_open(&mut server, &mid_uri, 1, mid_src);
    send_open(&mut server, &main_uri, 1, main_src);
    assert_lsp_parity(
        "baseline",
        &mut server,
        &ws,
        &["leaf.fab", "mid.fab", "main.fab"],
    );
    assert_package_parity(
        "baseline",
        &mut server,
        &ws,
        "main.fab",
        &["leaf.fab", "mid.fab", "main.fab"],
    );

    // Dropping `pure` from leaf.fab must invalidate mid.fab and report purity error.
    ws.write("leaf.fab", leaf_impure);
    send_change(&mut server, &leaf_uri, 2, leaf_impure);
    assert!(
        server
            .document(&mid_uri)
            .expect("mid doc")
            .diagnostics
            .iter()
            .any(|d| d.severity == Some(DiagnosticSeverity::Error)),
        "expected purity error in mid.fab when leaf.fab drops `pure`"
    );
    assert_lsp_parity(
        "leaf drops pure",
        &mut server,
        &ws,
        &["leaf.fab", "mid.fab", "main.fab"],
    );

    // Restoring `pure` and adding `@ faber deprecated` must match fresh LSP and analyze_package.
    ws.write("leaf.fab", leaf_deprecated);
    send_change(&mut server, &leaf_uri, 3, leaf_deprecated);
    assert_lsp_parity(
        "leaf adds deprecated",
        &mut server,
        &ws,
        &["leaf.fab", "mid.fab", "main.fab"],
    );
    assert_package_parity(
        "leaf adds deprecated",
        &mut server,
        &ws,
        "main.fab",
        &["leaf.fab", "mid.fab", "main.fab"],
    );

    // Reverting to clean pure leaf clears everything.
    ws.write("leaf.fab", leaf_pure);
    send_change(&mut server, &leaf_uri, 4, leaf_pure);
    assert_lsp_parity(
        "leaf restored pure",
        &mut server,
        &ws,
        &["leaf.fab", "mid.fab", "main.fab"],
    );
    assert_package_parity(
        "leaf restored pure",
        &mut server,
        &ws,
        "main.fab",
        &["leaf.fab", "mid.fab", "main.fab"],
    );
}

#[test]
fn differential_transitive_nominal_type_change_via_did_change() {
    let item_leaf_v1 = "@ public\nclass Item {\n    let signed count\n}\n\n@ public\nfn make() → Item {\n    return Item { count ← 7 }\n}\n";
    let item_leaf_v2 = "@ public\nclass Item {\n    let string name\n}\n\n@ public\nfn make() → Item {\n    return Item { name ← \"seven\" }\n}\n";
    let item_mid = "import from \"./leaf\" let leaf\n\n@ public\nfn get_item() → leaf.Item {\n    return leaf.make()\n}\n";
    let item_main =
        "import from \"./mid\" let mid\n\nmain {\n    let signed ? ← mid.get_item().count\n}\n";
    let util_src = "@ public\nfn idle() → signed {\n    return 1\n}\n";

    let mut ws = DiffWorkspace::new("transitive-nominal-change");
    let leaf_uri = ws.write("leaf.fab", item_leaf_v1);
    let mid_uri = ws.write("mid.fab", item_mid);
    let main_uri = ws.write("main.fab", item_main);
    let util_uri = ws.write("util.fab", util_src);

    let mut server = init_server(&ws.root_uri());
    send_open(&mut server, &leaf_uri, 1, item_leaf_v1);
    send_open(&mut server, &mid_uri, 1, item_mid);
    send_open(&mut server, &main_uri, 1, item_main);
    send_open(&mut server, &util_uri, 1, util_src);
    assert_lsp_parity(
        "baseline",
        &mut server,
        &ws,
        &["leaf.fab", "mid.fab", "main.fab", "util.fab"],
    );

    // Changing a field on leaf.Item must invalidate main.fab (2 hops away through mid.get_item())
    // while keeping unrelated util.fab skipped.
    ws.write("leaf.fab", item_leaf_v2);
    send_change(&mut server, &leaf_uri, 2, item_leaf_v2);
    assert!(
        server
            .cache_metrics()
            .last_reanalyzed_uris
            .contains(&main_uri),
        "main.fab must be re-analyzed when leaf.Item changes transitively through mid.fab"
    );
    assert!(
        server.cache_metrics().last_skipped_uris.contains(&util_uri),
        "unrelated util.fab must stay skipped"
    );
    assert!(
        server
            .document(&main_uri)
            .expect("main doc")
            .diagnostics
            .iter()
            .any(|d| d.severity == Some(DiagnosticSeverity::Error)),
        "expected missing-field error in main.fab after leaf.Item field rename"
    );
    assert_lsp_parity(
        "after leaf.Item field rename via didChange",
        &mut server,
        &ws,
        &["leaf.fab", "mid.fab", "main.fab", "util.fab"],
    );

    // Reverting leaf.fab must clear main.fab's error again.
    ws.write("leaf.fab", item_leaf_v1);
    send_change(&mut server, &leaf_uri, 3, item_leaf_v1);
    assert_lsp_parity(
        "after leaf.Item revert via didChange",
        &mut server,
        &ws,
        &["leaf.fab", "mid.fab", "main.fab", "util.fab"],
    );
}

#[test]
fn differential_unopened_intermediate_module_fails_closed() {
    let mut ws = DiffWorkspace::new("unopened-mid");
    let leaf_v1 = "@ public\nfn val(signed x) → signed {\n    return x + 1\n}\n";
    let mid_src = "import from \"./leaf\" let leaf\n\n@ public\nfn wrap(signed x) → signed {\n    return leaf.val(x) * 2\n}\n";
    let main_src = "import from \"./mid\" let mid\n\nmain {\n    let signed ? ← mid.wrap(5)\n}\n";

    let leaf_uri = ws.write("leaf.fab", leaf_v1);
    ws.write("mid.fab", mid_src);
    let main_uri = ws.write("main.fab", main_src);

    let mut server = init_server(&ws.root_uri());
    // Intentionally leave mid.fab unopened.
    send_open(&mut server, &leaf_uri, 1, leaf_v1);
    send_open(&mut server, &main_uri, 1, main_src);
    assert_lsp_parity("baseline", &mut server, &ws, &["leaf.fab", "main.fab"]);

    let leaf_v2 = "@ public\nfn val(signed x, signed y) → signed {\n    return x + y\n}\n";
    ws.write("leaf.fab", leaf_v2);
    send_change(&mut server, &leaf_uri, 2, leaf_v2);
    assert!(
        server
            .cache_metrics()
            .last_reanalyzed_uris
            .contains(&main_uri),
        "main.fab must NOT be skipped when its intermediate dependency mid.fab is unopened"
    );
    assert_lsp_parity(
        "leaf signature change with unopened mid.fab",
        &mut server,
        &ws,
        &["leaf.fab", "main.fab"],
    );
}

#[test]
fn incremental_body_edit_latency_probe() {
    let (mut ws, all_rels) = build_15_module_fixture();
    let mut server = init_server(&ws.root_uri());
    for rel in &all_rels {
        let uri = ws.uri(rel);
        send_open(&mut server, &uri, 1, ws.text(rel));
    }

    let iterations: u32 = 10;
    let leaf_a_uri = ws.uri("leaf_a.fab");
    let leaf_a_variants: Vec<String> = (0..iterations)
        .map(|i| {
            format!(
                "# Iteration {i}\n@ public\nfn compute_a(signed x) → signed {{\n    let signed offset ← 1\n    return x + offset\n}}\n\n@ public\nfn scale_a(signed x) → signed {{\n    return x * 2\n}}\n"
            )
        })
        .collect();

    // Warm-up edit (excluded from measurement).
    let warmup_src = leaf_a_variants[0].clone();
    ws.write("leaf_a.fab", &warmup_src);
    send_change(&mut server, &leaf_a_uri, 2, &warmup_src);

    let mut inc_total = Duration::ZERO;
    let mut skipped_total: u64 = 0;
    let mut reanalyzed_total: u64 = 0;
    for (idx, src) in leaf_a_variants.iter().enumerate() {
        let version = 3 + i32::try_from(idx).expect("iteration fits i32");
        let t0 = Instant::now();
        let pub_msgs = send_change(&mut server, &leaf_a_uri, version, src);
        inc_total += t0.elapsed();
        assert_eq!(pub_msgs.len(), 1);
        assert!(pub_msgs[0].diagnostics.is_empty());
        skipped_total += server.cache_metrics().last_skipped_uris.len() as u64;
        reanalyzed_total += server.cache_metrics().last_reanalyzed_uris.len() as u64;
    }

    // Compare against fresh full LSP re-analysis of all 15 modules.
    let final_src = leaf_a_variants
        .last()
        .expect("at least one variant")
        .clone();
    ws.write("leaf_a.fab", &final_src);
    let mut fresh_lsp_total = Duration::ZERO;
    for _ in 0..iterations {
        let t0 = Instant::now();
        let mut fresh = init_server(&ws.root_uri());
        for rel in &all_rels {
            let uri = ws.uri(rel);
            send_open(&mut fresh, &uri, 1, ws.text(rel));
        }
        fresh_lsp_total += t0.elapsed();
    }

    // Compare against fresh `analyze_package` over the 12-module main graph.
    let entry_path = ws.path("main.fab");
    let mut fresh_pkg_total = Duration::ZERO;
    for _ in 0..iterations {
        let t0 = Instant::now();
        let result = analyze_package(&Config::default(), &entry_path, &test_seams());
        fresh_pkg_total += t0.elapsed();
        assert!(result.is_ok(), "clean package fixture must succeed");
    }

    let inc_avg_ms = inc_total.as_secs_f64() * 1000.0 / f64::from(iterations);
    let fresh_lsp_avg_ms = fresh_lsp_total.as_secs_f64() * 1000.0 / f64::from(iterations);
    let fresh_pkg_avg_ms = fresh_pkg_total.as_secs_f64() * 1000.0 / f64::from(iterations);
    let speedup_vs_lsp = fresh_lsp_avg_ms / inc_avg_ms.max(f64::EPSILON);
    let speedup_vs_pkg = fresh_pkg_avg_ms / inc_avg_ms.max(f64::EPSILON);

    println!(
        "latency_probe_15mod: iterations={iterations} inc_avg_ms={inc_avg_ms:.2} fresh_lsp_avg_ms={fresh_lsp_avg_ms:.2} fresh_pkg_12mod_avg_ms={fresh_pkg_avg_ms:.2} speedup_vs_fresh_lsp={speedup_vs_lsp:.2}x speedup_vs_fresh_pkg={speedup_vs_pkg:.2}x avg_reanalyzed={:.1} avg_skipped={:.1}",
        reanalyzed_total as f64 / f64::from(iterations),
        skipped_total as f64 / f64::from(iterations),
    );

    assert_eq!(reanalyzed_total, u64::from(iterations));
    assert_eq!(skipped_total, u64::from(iterations) * 14);
    assert_lsp_parity("latency probe final parity", &mut server, &ws, &all_rels);
    assert_package_parity(
        "latency probe final parity",
        &mut server,
        &ws,
        "main.fab",
        MAIN_GRAPH_RELS,
    );
}
