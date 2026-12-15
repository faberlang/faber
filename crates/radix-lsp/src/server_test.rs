use crate::protocol::{
    DiagnosticSeverity, DocumentSymbol, ERR_SERVER_NOT_INITIALIZED, FullDocumentDiagnosticReport,
    Hover, Location, OutgoingMessage, Position, PublishDiagnosticsParams, Range, RequestId,
    read_message, write_message,
};
use crate::{AnalysisResult, Server, ServerConfig};
use serde_json::{Value, json};
use std::io::Cursor;

fn frame(value: &Value) -> Vec<u8> {
    let mut out = Vec::new();
    let payload = serde_json::to_string(value).expect("serialize JSON-RPC message");
    write_message(&mut out, &payload).expect("write frame");
    out
}

fn read_all_frames(bytes: &[u8]) -> Vec<Value> {
    let mut cursor = Cursor::new(bytes);
    let mut messages = Vec::new();
    while let Some(payload) = read_message(&mut cursor).expect("decode outgoing frame") {
        let value: Value = serde_json::from_str(&payload).expect("parse outgoing JSON");
        messages.push(value);
    }
    messages
}

fn initialize_server(server: &mut Server) {
    let init = json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {}
    });
    let replies = server.handle_raw_message(&init.to_string());
    assert_eq!(replies.len(), 1);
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
}

fn extract_publish_diagnostics(messages: &[OutgoingMessage]) -> PublishDiagnosticsParams {
    assert_eq!(
        messages.len(),
        1,
        "expected one publishDiagnostics notification"
    );
    let OutgoingMessage::Notification(notif) = &messages[0] else {
        panic!("expected notification, got {:?}", messages[0]);
    };
    assert_eq!(notif.method, "textDocument/publishDiagnostics");
    serde_json::from_value(notif.params.clone()).expect("decode publishDiagnostics params")
}

#[test]
fn request_before_initialize_returns_server_not_initialized() {
    let mut server = Server::new(ServerConfig::default());
    let req = json!({
        "jsonrpc": "2.0",
        "id": 7,
        "method": "shutdown"
    });
    let replies = server.handle_raw_message(&req.to_string());
    assert_eq!(replies.len(), 1);
    let OutgoingMessage::Response(resp) = &replies[0] else {
        panic!("expected error response");
    };
    assert_eq!(resp.id, Some(RequestId::Integer(7)));
    assert_eq!(
        resp.error.as_ref().map(|err| err.code),
        Some(ERR_SERVER_NOT_INITIALIZED)
    );
}

#[test]
fn exit_without_shutdown_sets_exit_code_one() {
    let mut server = Server::new(ServerConfig::default());
    initialize_server(&mut server);
    let exit = json!({"jsonrpc": "2.0", "method": "exit"});
    let replies = server.handle_raw_message(&exit.to_string());
    assert!(replies.is_empty());
    assert_eq!(server.exit_code(), Some(1));
}

#[test]
fn open_change_pull_close_and_shutdown_over_stdio() {
    let uri = "file:///virtual/example.fab";
    let mut input = Vec::new();
    input.extend(frame(&json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {}
    })));
    input.extend(frame(&json!({
        "jsonrpc": "2.0",
        "method": "initialized",
        "params": {}
    })));
    // Open with a missing binding type slot (E0288) after CRLF frontmatter + non-BMP line.
    input.extend(frame(&json!({
        "jsonrpc": "2.0",
        "method": "textDocument/didOpen",
        "params": {
            "textDocument": {
                "uri": uri,
                "languageId": "faber",
                "version": 1,
                "text": "+++ toml\r\nlocale = \"en\"\r\n+++ faber\r\nmain {\r\n    let string tag ← \"🎉\"\r\n    let x ← 1\r\n}\r\n"
            }
        }
    })));
    // Pull diagnostics for the open document.
    input.extend(frame(&json!({
        "jsonrpc": "2.0",
        "id": 2,
        "method": "textDocument/diagnostic",
        "params": {
            "textDocument": { "uri": uri }
        }
    })));
    // Fix the binding type slot on version 2 (use `?` name holes so no unused-binding warnings fire).
    input.extend(frame(&json!({
        "jsonrpc": "2.0",
        "method": "textDocument/didChange",
        "params": {
            "textDocument": { "uri": uri, "version": 2 },
            "contentChanges": [{
                "text": "+++ toml\r\nlocale = \"en\"\r\n+++ faber\r\nmain {\r\n    let string ? ← \"🎉\"\r\n    let int ? ← 1\r\n}\r\n"
            }]
        }
    })));
    // Close document -> must emit empty diagnostics.
    input.extend(frame(&json!({
        "jsonrpc": "2.0",
        "method": "textDocument/didClose",
        "params": {
            "textDocument": { "uri": uri }
        }
    })));
    input.extend(frame(&json!({
        "jsonrpc": "2.0",
        "id": 3,
        "method": "shutdown"
    })));
    input.extend(frame(&json!({
        "jsonrpc": "2.0",
        "method": "exit"
    })));

    let mut server = Server::new(ServerConfig::default());
    let mut output = Vec::new();
    let exit_code = server
        .run_stdio(Cursor::new(input), &mut output)
        .expect("stdio loop should succeed");
    assert_eq!(exit_code, 0);

    let frames = read_all_frames(&output);
    // Expected frames:
    // 0: initialize response
    // 1: publishDiagnostics for didOpen (v1, has E0288 on line 5)
    // 2: textDocument/diagnostic response (matches v1)
    // 3: publishDiagnostics for didChange (v2, clean)
    // 4: publishDiagnostics for didClose (empty, version None)
    // 5: shutdown response
    assert_eq!(frames.len(), 6, "unexpected outgoing frames: {frames:?}");
    assert_eq!(frames[0]["id"], json!(1));
    assert_eq!(
        frames[0]["result"]["serverInfo"]["name"],
        json!("faber-lsp")
    );

    let open_pub: PublishDiagnosticsParams =
        serde_json::from_value(frames[1]["params"].clone()).expect("decode v1 publish");
    assert_eq!(open_pub.uri, uri);
    assert_eq!(open_pub.version, Some(1));
    assert!(
        open_pub.diagnostics.iter().any(|diag| {
            diag.code.as_deref() == Some("E0288")
                && diag.severity == Some(DiagnosticSeverity::Error)
                && diag.source.as_deref() == Some("faber")
                && diag.range.start.line == 5
        }),
        "expected E0288 on line 5, got {:?}",
        open_pub.diagnostics
    );

    let pull_report: FullDocumentDiagnosticReport =
        serde_json::from_value(frames[2]["result"].clone()).expect("decode pull report");
    assert_eq!(pull_report.kind, "full");
    assert_eq!(pull_report.items, open_pub.diagnostics);

    let change_pub: PublishDiagnosticsParams =
        serde_json::from_value(frames[3]["params"].clone()).expect("decode v2 publish");
    assert_eq!(change_pub.version, Some(2));
    assert!(
        change_pub.diagnostics.is_empty(),
        "fixed source should have zero diagnostics, got {:?}",
        change_pub.diagnostics
    );

    let close_pub: PublishDiagnosticsParams =
        serde_json::from_value(frames[4]["params"].clone()).expect("decode close publish");
    assert_eq!(close_pub.uri, uri);
    assert_eq!(close_pub.version, None);
    assert!(close_pub.diagnostics.is_empty());

    assert_eq!(frames[5]["id"], json!(3));
    assert_eq!(frames[5]["result"], Value::Null);
}

#[test]
fn change_without_open_or_after_close_is_ignored() {
    let mut server = Server::new(ServerConfig::default());
    initialize_server(&mut server);
    let uri = "file:///virtual/unopened.fab";
    let change = json!({
        "jsonrpc": "2.0",
        "method": "textDocument/didChange",
        "params": {
            "textDocument": { "uri": uri, "version": 2 },
            "contentChanges": [{ "text": "main {}" }]
        }
    });
    assert!(server.handle_raw_message(&change.to_string()).is_empty());
    assert!(server.document(uri).is_none());

    let open = json!({
        "jsonrpc": "2.0",
        "method": "textDocument/didOpen",
        "params": {
            "textDocument": { "uri": uri, "languageId": "faber", "version": 1, "text": "main {}" }
        }
    });
    assert_eq!(server.handle_raw_message(&open.to_string()).len(), 1);
    assert!(server.document(uri).is_some());
    let close = json!({
        "jsonrpc": "2.0",
        "method": "textDocument/didClose",
        "params": { "textDocument": { "uri": uri } }
    });
    assert_eq!(server.handle_raw_message(&close.to_string()).len(), 1);
    assert!(server.document(uri).is_none());
    assert!(server.handle_raw_message(&change.to_string()).is_empty());
    assert!(server.document(uri).is_none());
}

#[test]
fn stale_analysis_results_are_suppressed_and_closed_documents_clear_state() {
    let mut server = Server::new(ServerConfig::default());
    initialize_server(&mut server);
    let uri = "file:///virtual/stale.fab";

    let open = json!({
        "jsonrpc": "2.0",
        "method": "textDocument/didOpen",
        "params": {
            "textDocument": {
                "uri": uri,
                "languageId": "faber",
                "version": 1,
                "text": "main {\n    let int x ← 1\n}\n"
            }
        }
    });
    let _open_out = server.handle_raw_message(&open.to_string());
    let first_gen = server.document(uri).expect("doc open").generation;

    let change = json!({
        "jsonrpc": "2.0",
        "method": "textDocument/didChange",
        "params": {
            "textDocument": { "uri": uri, "version": 2 },
            "contentChanges": [{ "text": "main {\n    let int x ← 2\n}\n" }]
        }
    });
    let _change_out = server.handle_raw_message(&change.to_string());
    let second_gen = server.document(uri).expect("doc updated").generation;
    assert!(second_gen > first_gen);

    // A late result for version 1 / generation 1 must be discarded.
    let stale_commit = server.commit_analysis(AnalysisResult {
        uri: uri.to_owned(),
        version: 1,
        generation: first_gen,
        diagnostics: Vec::new(),
        index: None,
    });
    assert!(stale_commit.is_none());

    // A result with matching version but outdated generation must also be discarded.
    let stale_gen_commit = server.commit_analysis(AnalysisResult {
        uri: uri.to_owned(),
        version: 2,
        generation: first_gen,
        diagnostics: Vec::new(),
        index: None,
    });
    assert!(stale_gen_commit.is_none());

    // Closing the document clears diagnostics and drops snapshot state.
    let close = json!({
        "jsonrpc": "2.0",
        "method": "textDocument/didClose",
        "params": { "textDocument": { "uri": uri } }
    });
    let close_out = server.handle_raw_message(&close.to_string());
    let cleared = extract_publish_diagnostics(&close_out);
    assert_eq!(cleared.uri, uri);
    assert!(cleared.diagnostics.is_empty());
    assert!(server.document(uri).is_none());

    // Late results after close must also be discarded.
    let post_close_commit = server.commit_analysis(AnalysisResult {
        uri: uri.to_owned(),
        version: 2,
        generation: second_gen,
        diagnostics: Vec::new(),
        index: None,
    });
    assert!(post_close_commit.is_none());
}

#[test]
fn frontmatter_failure_maps_to_spanless_raw_line() {
    let mut server = Server::new(ServerConfig::default());
    initialize_server(&mut server);
    let uri = "file:///virtual/bad_frontmatter.fab";

    let open = json!({
        "jsonrpc": "2.0",
        "method": "textDocument/didOpen",
        "params": {
            "textDocument": {
                "uri": uri,
                "languageId": "faber",
                "version": 1,
                "text": "+++ toml\nlocale = \"en\"\n+++\nmain {}\n"
            }
        }
    });
    let out = server.handle_raw_message(&open.to_string());
    let published = extract_publish_diagnostics(&out);
    assert!(!published.diagnostics.is_empty());
    let first = &published.diagnostics[0];
    assert_eq!(first.severity, Some(DiagnosticSeverity::Error));
    // Line 3 (1-based) is the bare closing `+++`, which translates to 0-based line 2, col 0..0.
    assert_eq!(
        first.range,
        Range {
            start: Position {
                line: 2,
                character: 0
            },
            end: Position {
                line: 2,
                character: 0
            },
        }
    );
}

#[test]
fn server_does_not_discover_sibling_imports_from_filesystem() {
    let unique = std::process::id();
    let dir = std::env::temp_dir().join(format!("radix-lsp-nodiscovery-{unique}"));
    std::fs::create_dir_all(&dir).expect("create temp dir");
    let sibling = dir.join("helper.fab");
    let main_file = dir.join("main.fab");
    std::fs::write(
        &sibling,
        "@ public\nfn answer() → int {\n    return 42\n}\n",
    )
    .expect("write sibling");
    let source = "import from \"./helper\" let { answer }\nmain {\n    let int x ← answer()\n}\n";
    std::fs::write(&main_file, source).expect("write main");

    let uri = format!("file://{}", main_file.display());
    let mut server = Server::new(ServerConfig {
        discover_workspace_imports: false,
        ..ServerConfig::default()
    });
    initialize_server(&mut server);

    let open = json!({
        "jsonrpc": "2.0",
        "method": "textDocument/didOpen",
        "params": {
            "textDocument": {
                "uri": uri,
                "languageId": "faber",
                "version": 1,
                "text": source
            }
        }
    });
    let out = server.handle_raw_message(&open.to_string());
    let published = extract_publish_diagnostics(&out);
    // Clean up temp files before asserting so assertions never leak temp dirs.
    let _cleanup_sibling = std::fs::remove_file(&sibling);
    let _cleanup_main = std::fs::remove_file(&main_file);
    let _cleanup_dir = std::fs::remove_dir(&dir);

    assert!(
        published
            .diagnostics
            .iter()
            .any(|diag| diag.severity == Some(DiagnosticSeverity::Error)),
        "no-discovery mode must not resolve sibling './helper' from disk, got {:?}",
        published.diagnostics
    );
}

#[test]
fn server_honors_declared_frontmatter_locale_and_renders_pack_messages() {
    let pack = radix_module::driver::default_code_pack(&radix_module::driver::Config::default())
        .expect("load default en locale pack");
    let config = ServerConfig {
        diagnostics_pack: Some(pack),
        ..ServerConfig::default()
    };
    let mut server = Server::new(config);
    initialize_server(&mut server);

    // Valid Latin file checks cleanly via frontmatter locale selection.
    let clean_uri = "file:///virtual/latin_ok.fab";
    let open_clean = json!({
        "jsonrpc": "2.0",
        "method": "textDocument/didOpen",
        "params": {
            "textDocument": {
                "uri": clean_uri,
                "languageId": "faber",
                "version": 1,
                "text": "+++\nlocale = \"la\"\n+++\nincipit {\n    sit numerus ? ← 1\n}\n"
            }
        }
    });
    let clean_pub =
        extract_publish_diagnostics(&server.handle_raw_message(&open_clean.to_string()));
    assert!(
        clean_pub.diagnostics.is_empty(),
        "valid Latin source should have zero diagnostics, got {:?}",
        clean_pub.diagnostics
    );

    // Invalid English file reports E0288 with the configured diagnostics pack installed.
    let bad_uri = "file:///virtual/bad_en.fab";
    let open_bad = json!({
        "jsonrpc": "2.0",
        "method": "textDocument/didOpen",
        "params": {
            "textDocument": {
                "uri": bad_uri,
                "languageId": "faber",
                "version": 1,
                "text": "main {\n    let x ← 1\n}\n"
            }
        }
    });
    let bad_pub = extract_publish_diagnostics(&server.handle_raw_message(&open_bad.to_string()));
    let e0288 = bad_pub
        .diagnostics
        .iter()
        .find(|diag| diag.code.as_deref() == Some("E0288"))
        .expect("expected E0288 diagnostic");
    assert_eq!(e0288.severity, Some(DiagnosticSeverity::Error));
    assert_eq!(e0288.source.as_deref(), Some("faber"));
    assert_eq!(e0288.range.start.line, 1);
    let serialized = serde_json::to_value(e0288).expect("serialize LSP diagnostic");
    assert!(serialized["message"].is_string());
}

#[test]
fn stdio_round_trip_for_document_symbols_hover_definition_and_references() {
    let uri = "file:///virtual/nav.fab";
    let source = "\
# Double an integer.
fn double(int n) → int {
    return n + n
}

main {
    let _ result ← double(21)
    let int ? ← result
}
";

    let mut input = Vec::new();
    input.extend(frame(&json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {}
    })));
    input.extend(frame(&json!({
        "jsonrpc": "2.0",
        "method": "initialized",
        "params": {}
    })));
    input.extend(frame(&json!({
        "jsonrpc": "2.0",
        "method": "textDocument/didOpen",
        "params": {
            "textDocument": {
                "uri": uri,
                "languageId": "faber",
                "version": 1,
                "text": source
            }
        }
    })));
    input.extend(frame(&json!({
        "jsonrpc": "2.0",
        "id": 2,
        "method": "textDocument/documentSymbol",
        "params": { "textDocument": { "uri": uri } }
    })));
    // Hover over `double` call on line 6 (`    let _ result ← double(21)`).
    input.extend(frame(&json!({
        "jsonrpc": "2.0",
        "id": 3,
        "method": "textDocument/hover",
        "params": {
            "textDocument": { "uri": uri },
            "position": { "line": 6, "character": 20 }
        }
    })));
    // Go-to-definition from `double` call to `fn double` on line 1.
    input.extend(frame(&json!({
        "jsonrpc": "2.0",
        "id": 4,
        "method": "textDocument/definition",
        "params": {
            "textDocument": { "uri": uri },
            "position": { "line": 6, "character": 20 }
        }
    })));
    // Find references to `n` from line 2 (`    return n + n`).
    input.extend(frame(&json!({
        "jsonrpc": "2.0",
        "id": 5,
        "method": "textDocument/references",
        "params": {
            "textDocument": { "uri": uri },
            "position": { "line": 2, "character": 11 },
            "context": { "includeDeclaration": true }
        }
    })));
    input.extend(frame(&json!({
        "jsonrpc": "2.0",
        "id": 6,
        "method": "shutdown"
    })));
    input.extend(frame(&json!({
        "jsonrpc": "2.0",
        "method": "exit"
    })));

    let mut server = Server::new(ServerConfig::default());
    let mut output = Vec::new();
    let code = server
        .run_stdio(Cursor::new(input), &mut output)
        .expect("stdio loop");
    assert_eq!(code, 0);

    let frames = read_all_frames(&output);
    assert_eq!(
        frames.len(),
        7,
        "expected 7 outgoing frames, got {frames:?}"
    );
    assert_eq!(
        frames[0]["result"]["capabilities"]["hoverProvider"],
        json!(true)
    );
    assert_eq!(
        frames[0]["result"]["capabilities"]["definitionProvider"],
        json!(true)
    );
    assert_eq!(
        frames[0]["result"]["capabilities"]["referencesProvider"],
        json!(true)
    );
    assert_eq!(
        frames[0]["result"]["capabilities"]["documentSymbolProvider"],
        json!(true)
    );

    let symbols: Vec<DocumentSymbol> =
        serde_json::from_value(frames[2]["result"].clone()).expect("decode documentSymbol");
    assert_eq!(symbols.len(), 2);
    assert_eq!(symbols[0].name, "double");
    assert_eq!(symbols[1].name, "main");

    let hover: Hover = serde_json::from_value(frames[3]["result"].clone()).expect("decode hover");
    assert!(hover.contents.value.contains("fn double(int n) → int"));
    assert!(hover.contents.value.contains("Double an integer."));

    let def: Location =
        serde_json::from_value(frames[4]["result"].clone()).expect("decode definition");
    assert_eq!(def.uri, uri);
    assert_eq!(def.range.start.line, 1);

    let refs: Vec<Location> =
        serde_json::from_value(frames[5]["result"].clone()).expect("decode references");
    // Declaration `int n` on line 1 + two uses on line 2.
    assert_eq!(refs.len(), 3, "expected 3 references for n, got {refs:?}");
}

#[test]
fn server_supports_cross_file_hover_definition_references_and_workspace_symbols() {
    let unique = format!(
        "radix-lsp-multifile-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("clock")
            .as_nanos()
    );
    let dir = std::env::temp_dir().join(unique);
    std::fs::create_dir_all(&dir).expect("create workspace dir");

    let math_file = dir.join("math.fab");
    let main_file = dir.join("main.fab");
    let math_source =
        "# Triple a number.\n@ public\nfn triple(int n) → int {\n    return n * 3\n}\n";
    let main_source =
        "import from \"./math\" let math\nmain {\n    let int ? ← math.triple(7)\n}\n";
    std::fs::write(&math_file, math_source).expect("write math.fab");
    std::fs::write(&main_file, main_source).expect("write main.fab");

    let canonical_dir = std::fs::canonicalize(&dir).expect("canonicalize dir");
    let canonical_math = std::fs::canonicalize(&math_file).expect("canonicalize math");
    let canonical_main = std::fs::canonicalize(&main_file).expect("canonicalize main");
    let root_uri = crate::diagnostics::uri_for_file_path(&canonical_dir);
    let math_uri = crate::diagnostics::uri_for_file_path(&canonical_math);
    let main_uri = crate::diagnostics::uri_for_file_path(&canonical_main);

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
    let init_reply = server.handle_raw_message(&init.to_string());
    let OutgoingMessage::Response(init_resp) = &init_reply[0] else {
        panic!("expected initialize response");
    };
    let init_val = init_resp.result.as_ref().expect("init result");
    assert_eq!(
        init_val["capabilities"]["workspaceSymbolProvider"],
        json!(true)
    );
    assert_eq!(
        init_val["capabilities"]["diagnosticProvider"]["interFileDependencies"],
        json!(true)
    );

    let open = json!({
        "jsonrpc": "2.0",
        "method": "textDocument/didOpen",
        "params": {
            "textDocument": {
                "uri": main_uri,
                "languageId": "faber",
                "version": 1,
                "text": main_source
            }
        }
    });
    let pub_msgs = server.handle_raw_message(&open.to_string());
    let published = extract_publish_diagnostics(&pub_msgs);
    assert!(
        published.diagnostics.is_empty(),
        "expected clean multi-file check, got {:?}",
        published.diagnostics
    );

    // Cross-file definition on `triple` in `math.triple(7)` (line 2, char 21).
    let def_req = json!({
        "jsonrpc": "2.0",
        "id": 2,
        "method": "textDocument/definition",
        "params": {
            "textDocument": { "uri": main_uri },
            "position": { "line": 2, "character": 22 }
        }
    });
    let def_msgs = server.handle_raw_message(&def_req.to_string());
    let OutgoingMessage::Response(def_resp) = &def_msgs[0] else {
        panic!("expected definition response");
    };
    let def_loc: Location =
        serde_json::from_value(def_resp.result.clone().expect("def result")).expect("decode loc");
    assert_eq!(def_loc.uri, math_uri);
    assert_eq!(def_loc.range.start.line, 2);

    // Cross-file hover on `triple` shows doc comment from math.fab.
    let hover_req = json!({
        "jsonrpc": "2.0",
        "id": 3,
        "method": "textDocument/hover",
        "params": {
            "textDocument": { "uri": main_uri },
            "position": { "line": 2, "character": 22 }
        }
    });
    let hover_msgs = server.handle_raw_message(&hover_req.to_string());
    let OutgoingMessage::Response(hover_resp) = &hover_msgs[0] else {
        panic!("expected hover response");
    };
    let hover: Hover = serde_json::from_value(hover_resp.result.clone().expect("hover result"))
        .expect("decode hover");
    assert!(hover.contents.value.contains("Triple a number."));

    // Cross-file references on `math.triple(7)` finds both math.fab and main.fab.
    let refs_req = json!({
        "jsonrpc": "2.0",
        "id": 4,
        "method": "textDocument/references",
        "params": {
            "textDocument": { "uri": main_uri },
            "position": { "line": 2, "character": 22 },
            "context": { "includeDeclaration": true }
        }
    });
    let refs_msgs = server.handle_raw_message(&refs_req.to_string());
    let OutgoingMessage::Response(refs_resp) = &refs_msgs[0] else {
        panic!("expected refs response");
    };
    let refs: Vec<Location> =
        serde_json::from_value(refs_resp.result.clone().expect("refs result")).expect("decode");
    assert_eq!(
        refs.len(),
        2,
        "expected decl + cross-file use, got {refs:?}"
    );
    assert!(refs.iter().any(|loc| loc.uri == math_uri));
    assert!(refs.iter().any(|loc| loc.uri == main_uri));

    // workspace/symbol finds `triple` inside math.fab.
    let ws_req = json!({
        "jsonrpc": "2.0",
        "id": 5,
        "method": "workspace/symbol",
        "params": { "query": "trip" }
    });
    let ws_msgs = server.handle_raw_message(&ws_req.to_string());
    let OutgoingMessage::Response(ws_resp) = &ws_msgs[0] else {
        panic!("expected workspace/symbol response");
    };
    let ws_syms: Vec<crate::protocol::SymbolInformation> =
        serde_json::from_value(ws_resp.result.clone().expect("ws result")).expect("decode");
    assert!(
        ws_syms
            .iter()
            .any(|sym| sym.name == "triple" && sym.location.uri == math_uri),
        "expected triple in math.fab, got {ws_syms:?}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn server_handles_custom_view_ir_request_over_dirty_buffers() {
    use crate::protocol::{ERR_INVALID_PARAMS, ViewIrResult};
    use radix_ide::{IrViewOutput, IrViewProvider, IrViewRequest, split_ir_document};
    use std::sync::Arc;

    struct StubIrProvider;
    impl IrViewProvider for StubIrProvider {
        fn emit_ir(&self, request: &IrViewRequest<'_>) -> Result<IrViewOutput, String> {
            let doc = format!(
                "+++ toml\n\n{} sha256:test\n({} (len {}) (profile \"{}\"))\n",
                request.stage.section_header(),
                request.stage.as_str(),
                request.source.len(),
                request.profile.unwrap_or("default"),
            );
            Ok(split_ir_document(request.stage, doc))
        }
    }

    let mut server = Server::new(ServerConfig {
        ir_provider: Arc::new(StubIrProvider),
        ..ServerConfig::default()
    });

    // Initialize advertises experimental.faber.viewIr capability.
    let init_msgs = server.handle_raw_message(
        &json!({ "jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {} }).to_string(),
    );
    let OutgoingMessage::Response(init_resp) = &init_msgs[0] else {
        panic!("expected initialize response");
    };
    let init_val = init_resp.result.clone().expect("init result");
    assert_eq!(
        init_val["capabilities"]["experimental"]["faber"]["viewIr"]["stages"],
        json!(["hir", "mir", "kir", "lir"])
    );

    // Open an unsaved in-memory buffer and request HIR view.
    let uri = "file:///virtual/view_ir_demo.fab";
    let text = "fn f() → int { return 7 }\n";
    server.handle_raw_message(
        &json!({
            "jsonrpc": "2.0",
            "method": "textDocument/didOpen",
            "params": {
                "textDocument": {
                    "uri": uri,
                    "languageId": "faber",
                    "version": 1,
                    "text": text
                }
            }
        })
        .to_string(),
    );

    let view_msgs = server.handle_raw_message(
        &json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "faber/viewIr",
            "params": {
                "textDocument": { "uri": uri },
                "stage": "hir"
            }
        })
        .to_string(),
    );
    let OutgoingMessage::Response(view_resp) = &view_msgs[0] else {
        panic!("expected faber/viewIr response");
    };
    let view: ViewIrResult =
        serde_json::from_value(view_resp.result.clone().expect("viewIr result")).expect("decode");
    assert_eq!(view.uri, uri);
    assert_eq!(view.stage, "hir");
    assert_eq!(view.section_header, "+++ sexp hir sha256:test");
    assert!(view.sexp.contains(&format!("(len {})", text.len())));

    // Invalid stage returns ERR_INVALID_PARAMS.
    let bad_msgs = server.handle_raw_message(
        &json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "faber/viewIr",
            "params": {
                "textDocument": { "uri": uri },
                "stage": "nope"
            }
        })
        .to_string(),
    );
    let OutgoingMessage::Response(bad_resp) = &bad_msgs[0] else {
        panic!("expected error response");
    };
    assert_eq!(
        bad_resp.error.as_ref().map(|e| e.code),
        Some(ERR_INVALID_PARAMS)
    );
}

#[test]
fn server_advertises_and_serves_semantic_tokens_for_en_and_la_documents() {
    use crate::protocol::SemanticTokensResult;

    let mut server = Server::new(ServerConfig::default());
    let init_msgs = server.handle_raw_message(
        &json!({ "jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {} }).to_string(),
    );
    let OutgoingMessage::Response(init_resp) = &init_msgs[0] else {
        panic!("expected initialize response");
    };
    let init_val = init_resp.result.clone().expect("init result");
    let stp = &init_val["capabilities"]["semanticTokensProvider"];
    assert_eq!(stp["full"], json!(true));
    assert!(
        stp["legend"]["tokenTypes"]
            .as_array()
            .is_some_and(|arr| arr.contains(&json!("keyword")) && arr.contains(&json!("function")))
    );

    let uri = "file:///virtual/highlight.fab";
    let source = "+++ toml\nlocale = \"en\"\n\n+++ faber\n# doc\n@ public\nfn add(int a, int b) → int {\n    return a + b\n}\n";
    server.handle_raw_message(
        &json!({
            "jsonrpc": "2.0",
            "method": "textDocument/didOpen",
            "params": {
                "textDocument": {
                    "uri": uri,
                    "languageId": "faber",
                    "version": 1,
                    "text": source
                }
            }
        })
        .to_string(),
    );

    let tok_msgs = server.handle_raw_message(
        &json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "textDocument/semanticTokens/full",
            "params": { "textDocument": { "uri": uri } }
        })
        .to_string(),
    );
    let OutgoingMessage::Response(tok_resp) = &tok_msgs[0] else {
        panic!("expected semanticTokens response");
    };
    let res: SemanticTokensResult =
        serde_json::from_value(tok_resp.result.clone().expect("result")).expect("decode");
    assert!(!res.data.is_empty());
    assert_eq!(res.data.len() % 5, 0);
    // First token is `+++ toml` on line 0, col 0, len 8.
    assert_eq!(&res.data[0..3], &[0, 0, 8]);
}
