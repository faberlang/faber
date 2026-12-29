use crate::protocol::{CallToolResult, InitializeResult, ListToolsResult, OutgoingResponse};
use crate::roots::WorkspaceRoots;
use crate::server::{HostServices, Server, ServerConfig};
use radix_ide::{IrViewOutput, IrViewRequest, split_ir_document};
use serde_json::{Value, json};
use std::fs;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

struct StubHost;

impl HostServices for StubHost {
    fn explain(&self, query: &str, locale: Option<&str>) -> Result<String, String> {
        Ok(format!(
            "explain({query}, locale={})",
            locale.unwrap_or("default")
        ))
    }

    fn doc(&self, target: &str, confined_path: Option<&Path>) -> Result<String, String> {
        Ok(format!(
            "doc({target}, confined={})",
            confined_path.is_some()
        ))
    }

    fn corpus_search(&self, query: &str, locale: Option<&str>) -> Result<Value, String> {
        if query == "error" {
            return Err("index unavailable".to_owned());
        }
        Ok(json!([{ "query": query, "locale": locale }]))
    }

    fn format_source(&self, _name: &str, source: &str) -> Result<String, String> {
        Ok(format!("{}\n", source.trim()))
    }

    fn emit_ir(&self, request: &IrViewRequest<'_>) -> Result<IrViewOutput, String> {
        let doc = format!(
            "+++ toml\n\n{}\n({} (doc \"{}\") (profile \"{}\"))\n",
            request.stage.section_header(),
            request.stage.as_str(),
            request.name,
            request.profile.unwrap_or("default")
        );
        Ok(split_ir_document(request.stage, doc))
    }
}

fn fresh_temp_dir(tag: &str) -> PathBuf {
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock after epoch")
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "radix-mcp-server-{tag}-{}-{stamp}",
        std::process::id()
    ));
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn call_tool(server: &mut Server, id: i64, name: &str, arguments: &Value) -> CallToolResult {
    let req = json!({
        "jsonrpc": "2.0",
        "id": id,
        "method": "tools/call",
        "params": {
            "name": name,
            "arguments": arguments,
        }
    });
    let resp = server
        .handle_raw_message(&req.to_string())
        .expect("tools/call response");
    assert!(resp.error.is_none(), "unexpected RPC error: {resp:?}");
    serde_json::from_value(resp.result.expect("result payload")).expect("parse CallToolResult")
}

fn initialize_server(server: &mut Server) {
    let init = json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2025-06-18",
            "capabilities": {},
            "clientInfo": { "name": "test-client", "version": "0.1" }
        }
    });
    let resp = server
        .handle_raw_message(&init.to_string())
        .expect("initialize response");
    let parsed: InitializeResult =
        serde_json::from_value(resp.result.expect("init result")).expect("parse init");
    assert_eq!(parsed.protocol_version, "2025-06-18");
    assert_eq!(parsed.server_info.name, "faber-mcp");

    let notif = json!({
        "jsonrpc": "2.0",
        "method": "notifications/initialized"
    });
    assert!(server.handle_raw_message(&notif.to_string()).is_none());
}

#[test]
fn initialize_lists_all_read_only_tools_and_rejects_pre_init_calls() {
    let mut server = Server::new(ServerConfig::default());

    let pre_init = json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/list"
    });
    let err_resp = server
        .handle_raw_message(&pre_init.to_string())
        .expect("error response");
    assert!(err_resp.error.is_some());

    initialize_server(&mut server);

    let list_req = json!({
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tools/list"
    });
    let list_resp = server
        .handle_raw_message(&list_req.to_string())
        .expect("tools/list response");
    let tools: ListToolsResult =
        serde_json::from_value(list_resp.result.expect("tools result")).expect("parse list");
    assert_eq!(tools.tools.len(), 12);
    assert!(
        tools
            .tools
            .iter()
            .any(|tool| tool.name == "faber_corpus_search")
    );
    assert!(tools.tools.iter().any(|tool| tool.name == "faber_emit_ir"));
    for tool in &tools.tools {
        assert_eq!(
            tool.annotations.read_only_hint,
            Some(true),
            "tool {} must be read-only",
            tool.name
        );
        assert_eq!(
            tool.annotations.destructive_hint,
            Some(false),
            "tool {} must not be destructive",
            tool.name
        );
        assert_eq!(
            tool.annotations.open_world_hint,
            Some(false),
            "tool {} must not be open-world",
            tool.name
        );
    }
}

#[test]
fn check_navigation_and_host_tools_work_end_to_end() {
    let workspace = fresh_temp_dir("e2e");
    let sample_path = workspace.join("geometry.fab");
    let source = "\
+++ toml
locale = \"en\"
+++ faber

# Two-dimensional point.
class Point {
    let signed x
    let signed y

    # Sum both coordinates.
    fn sum() → signed {
        return self.x + self.y
    }
}

main {
    let _ p ← Point { x ← 1, y ← 2 }
    let signed ? ← p.sum()
}
";
    fs::write(&sample_path, source).expect("write geometry.fab");

    let roots = WorkspaceRoots::new([&workspace]).expect("workspace roots");
    let mut server = Server::new(ServerConfig {
        roots,
        host: Box::new(StubHost),
        ..ServerConfig::default()
    });
    initialize_server(&mut server);

    // 1. faber_check_file on clean file succeeds with zero errors.
    let check_ok = call_tool(
        &mut server,
        10,
        "faber_check_file",
        &json!({ "path": "geometry.fab" }),
    );
    assert!(!check_ok.is_error);
    let payload = check_ok.structured_content.expect("structured payload");
    assert_eq!(payload["ok"], Value::Bool(true));
    assert_eq!(payload["error_count"], json!(0));

    // 2. faber_check_source reports structured error code without touching disk.
    let bad_source = "main {\n    let string x ← 42\n    let string ? ← x\n}\n";
    let check_err = call_tool(
        &mut server,
        11,
        "faber_check_source",
        &json!({ "source": bad_source }),
    );
    assert!(!check_err.is_error);
    let err_payload = check_err.structured_content.expect("structured payload");
    assert_eq!(err_payload["ok"], Value::Bool(false));
    assert!(err_payload["error_count"].as_u64().unwrap_or(0) >= 1);
    let diags = err_payload["diagnostics"]
        .as_array()
        .expect("diagnostics array");
    assert!(diags[0]["code"].is_string());
    assert_eq!(diags[0]["severity"], json!("error"));
    assert_eq!(diags[0]["start"]["line"], json!(2));

    // 3. faber_document_symbols returns hierarchical outline.
    let outline = call_tool(
        &mut server,
        12,
        "faber_document_symbols",
        &json!({ "path": "geometry.fab" }),
    );
    assert!(!outline.is_error);
    let outline_json = outline.structured_content.expect("outline json");
    let symbols = outline_json["symbols"].as_array().expect("symbols array");
    assert_eq!(symbols[0]["name"], json!("Point"));
    assert_eq!(
        symbols[0]["children"].as_array().expect("children").len(),
        3
    );

    // 4. faber_hover by symbol name (`Point.sum`) works without cursor coordinates!
    let hover = call_tool(
        &mut server,
        13,
        "faber_hover",
        &json!({ "path": "geometry.fab", "symbol": "Point.sum" }),
    );
    assert!(!hover.is_error);
    let hover_json = hover.structured_content.expect("hover json");
    let matches = hover_json["matches"].as_array().expect("matches");
    assert_eq!(matches.len(), 1);
    assert!(
        matches[0]["hover_markdown"]
            .as_str()
            .expect("markdown")
            .contains("Sum both coordinates.")
    );

    // 5. faber_references by symbol name (`Point.sum`) finds declaration and call site.
    let refs = call_tool(
        &mut server,
        14,
        "faber_references",
        &json!({ "path": "geometry.fab", "symbol": "Point.sum", "include_declaration": true }),
    );
    assert!(!refs.is_error);
    let refs_json = refs.structured_content.expect("refs json");
    assert_eq!(refs_json["count"], json!(2));

    // 6. faber_definition by symbol name (`Point`) resolves declaration line.
    let def = call_tool(
        &mut server,
        15,
        "faber_definition",
        &json!({ "path": "geometry.fab", "symbol": "Point" }),
    );
    assert!(!def.is_error);
    let def_json = def.structured_content.expect("def json");
    assert_eq!(def_json["definitions"].as_array().expect("defs").len(), 1);

    // 7. Workspace confinement blocks traversal in faber_check_file and faber_doc.
    let escaped = call_tool(
        &mut server,
        16,
        "faber_check_file",
        &json!({ "path": "../outside.fab" }),
    );
    assert!(escaped.is_error);
    let escaped_doc = call_tool(
        &mut server,
        17,
        "faber_doc",
        &json!({ "target": "../outside.fab" }),
    );
    assert!(escaped_doc.is_error);

    // 8. Embedded host services (explain, doc norma:*, format_source) dispatch cleanly.
    let explain = call_tool(
        &mut server,
        18,
        "faber_explain",
        &json!({ "query": "E0308" }),
    );
    assert!(!explain.is_error);
    assert_eq!(explain.content[0].text, "explain(E0308, locale=default)");

    let norma_doc = call_tool(
        &mut server,
        19,
        "faber_doc",
        &json!({ "target": "norma:fs" }),
    );
    assert!(!norma_doc.is_error);
    assert_eq!(norma_doc.content[0].text, "doc(norma:fs, confined=false)");

    let formatted = call_tool(
        &mut server,
        20,
        "faber_format_source",
        &json!({ "source": "  main {}  " }),
    );
    assert!(!formatted.is_error);
    let fmt_json = formatted.structured_content.expect("fmt json");
    assert_eq!(fmt_json["changed"], Value::Bool(true));
    assert_eq!(fmt_json["formatted"], json!("main {}\n"));

    let _ = fs::remove_dir_all(&workspace);
}

#[test]
fn multi_file_workspace_symbols_and_cross_file_navigation_work_over_mcp() {
    let workspace = fresh_temp_dir("multifile");
    let math_path = workspace.join("math.fab");
    let main_path = workspace.join("main.fab");
    fs::write(
        &math_path,
        "# Double an int.\n@ public\nfn twice(signed x) → signed {\n    return x * 2\n}\n",
    )
    .expect("write math.fab");
    fs::write(
        &main_path,
        "import from \"./math\" let math\nmain {\n    let signed ? ← math.twice(5)\n}\n",
    )
    .expect("write main.fab");

    let roots = WorkspaceRoots::new([&workspace]).expect("workspace roots");
    let mut server = Server::new(ServerConfig {
        roots,
        ..ServerConfig::default()
    });
    initialize_server(&mut server);

    // 1. Multi-file check resolves `./math` cleanly.
    let check = call_tool(
        &mut server,
        10,
        "faber_check_file",
        &json!({ "path": "main.fab" }),
    );
    assert!(!check.is_error);
    let check_json = check.structured_content.expect("check json");
    assert_eq!(check_json["ok"], Value::Bool(true));

    // 2. Cross-file definition on `twice` in `math.twice(5)` (line 3, col 25) jumps to math.fab.
    let def = call_tool(
        &mut server,
        11,
        "faber_definition",
        &json!({ "path": "main.fab", "line": 3, "column": 25 }),
    );
    assert!(!def.is_error);
    let def_json = def.structured_content.expect("def json");
    assert_eq!(def_json["definition"]["path"], json!("math.fab"));
    assert_eq!(def_json["definition"]["start"]["line"], json!(3));

    // 3. Cross-file references by symbol name from math.fab finds both math.fab and main.fab.
    let refs = call_tool(
        &mut server,
        12,
        "faber_references",
        &json!({ "path": "math.fab", "symbol": "twice", "include_declaration": true }),
    );
    assert!(!refs.is_error);
    let refs_json = refs.structured_content.expect("refs json");
    assert_eq!(refs_json["count"], json!(2));

    // 4. faber_workspace_symbols finds `twice` across the workspace.
    let ws = call_tool(
        &mut server,
        13,
        "faber_workspace_symbols",
        &json!({ "query": "twi" }),
    );
    assert!(!ws.is_error);
    let ws_json = ws.structured_content.expect("ws json");
    let symbols = ws_json["symbols"].as_array().expect("symbols");
    assert!(
        symbols
            .iter()
            .any(|s| s["name"] == json!("twice") && s["path"] == json!("math.fab")),
        "expected twice in math.fab, got {symbols:?}"
    );

    let _ = fs::remove_dir_all(&workspace);
}

#[test]
fn run_stdio_processes_initialize_ping_and_eof() {
    let mut server = Server::new(ServerConfig::default());
    let wire = format!(
        "{}\n{}\n",
        json!({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}}),
        json!({"jsonrpc": "2.0", "id": 2, "method": "ping"})
    );
    let mut out = Vec::new();
    server
        .run_stdio(Cursor::new(wire.as_bytes()), &mut out)
        .expect("stdio loop");

    let text = String::from_utf8(out).expect("utf8");
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines.len(), 2);
    let first: OutgoingResponse = serde_json::from_str(lines[0]).expect("parse init");
    let second: OutgoingResponse = serde_json::from_str(lines[1]).expect("parse ping");
    assert!(first.error.is_none());
    assert_eq!(second.result, Some(json!({})));
}

#[test]
fn corpus_search_dispatches_and_validates_arguments() {
    let mut server = Server::new(ServerConfig {
        host: Box::new(StubHost),
        ..ServerConfig::default()
    });
    initialize_server(&mut server);
    let result = call_tool(
        &mut server,
        2,
        "faber_corpus_search",
        &json!({"query": " print ", "locale": "en"}),
    );
    assert!(!result.is_error);
    assert_eq!(
        result.structured_content.unwrap()["results"],
        json!([{ "query": "print", "locale": "en" }])
    );
    for args in [
        json!({}),
        json!({"query": " "}),
        json!({"query": 1}),
        json!({"query": "x", "extra": true}),
    ] {
        assert!(call_tool(&mut server, 3, "faber_corpus_search", &args).is_error);
    }
    let failure = call_tool(
        &mut server,
        4,
        "faber_corpus_search",
        &json!({"query": "error"}),
    );
    assert!(failure.is_error);
    assert_eq!(failure.content[0].text, "index unavailable");
    let mut no_host = Server::new(ServerConfig::default());
    initialize_server(&mut no_host);
    assert!(
        call_tool(
            &mut no_host,
            5,
            "faber_corpus_search",
            &json!({"query": "print"})
        )
        .is_error
    );
}

#[test]
fn emit_ir_supports_inline_source_confined_file_and_rejects_escape_or_bad_stage() {
    let workspace = fresh_temp_dir("emit_ir");
    let sample_path = workspace.join("sample.fab");
    fs::write(&sample_path, "+++ faber\nfn ok() → signed { return 1 }\n")
        .expect("write sample.fab");
    let outside = fresh_temp_dir("emit_ir_outside");
    let outside_path = outside.join("secret.fab");
    fs::write(&outside_path, "fn nope() → signed { return 0 }\n").expect("write secret.fab");

    let mut server = Server::new(ServerConfig {
        roots: WorkspaceRoots::new([workspace.clone()]).expect("roots"),
        host: Box::new(StubHost),
        ..ServerConfig::default()
    });
    initialize_server(&mut server);

    // 1. Inline source for HIR.
    let hir = call_tool(
        &mut server,
        2,
        "faber_emit_ir",
        &json!({ "virtual_filename":"input.fab","source": "fn a() → signed { return 1 }\n", "stage": "hir" }),
    );
    assert!(!hir.is_error);
    let hir_json = hir.structured_content.expect("hir json");
    assert_eq!(hir_json["document"], "input.fab");
    assert_eq!(hir_json["stage"], json!("hir"));
    assert_eq!(hir_json["section_header"], json!("+++ sexp hir"));
    assert!(
        hir_json["sexp"]
            .as_str()
            .is_some_and(|s| s.contains("(hir "))
    );

    // 2. Confined workspace file with explicit KIR profile.
    let kir = call_tool(
        &mut server,
        3,
        "faber_emit_ir",
        &json!({ "path": "sample.fab", "stage": "kir", "kir_profile": "metal" }),
    );
    assert!(!kir.is_error);
    let kir_json = kir.structured_content.expect("kir json");
    assert_eq!(kir_json["document"], json!("sample.fab"));
    assert_eq!(kir_json["stage"], json!("kir"));
    assert!(
        kir_json["sexp"]
            .as_str()
            .is_some_and(|s| s.contains("(profile \"metal\")"))
    );

    // 3. Unknown stage rejected.
    let bad_stage = call_tool(
        &mut server,
        4,
        "faber_emit_ir",
        &json!({ "source": "fn a() → signed { return 1 }\n", "stage": "bogus" }),
    );
    assert!(bad_stage.is_error);

    // 4. Outside-root file rejected.
    let escape = call_tool(
        &mut server,
        5,
        "faber_emit_ir",
        &json!({ "path": outside_path.display().to_string(), "stage": "mir" }),
    );
    assert!(escape.is_error);

    let _ = fs::remove_dir_all(&workspace);
    let _ = fs::remove_dir_all(&outside);
}
