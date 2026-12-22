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
                "text": "+++ toml\r\nlocale = \"en\"\r\n+++ faber\r\nmain {\r\n    let string ? ← \"🎉\"\r\n    let signed ? ← 1\r\n}\r\n"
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
                "text": "main {\n    let signed x ← 1\n}\n"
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
            "contentChanges": [{ "text": "main {\n    let signed x ← 2\n}\n" }]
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
        "@ public\nfn answer() → signed {\n    return 42\n}\n",
    )
    .expect("write sibling");
    let source =
        "import from \"./helper\" let { answer }\nmain {\n    let signed x ← answer()\n}\n";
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
                "text": "+++\nlocale = \"la\"\n+++\nincipit {\n    sit signatus ? ← 1\n}\n"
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
fn double(signed n) → signed {
    return n + n
}

main {
    let _ result ← double(21)
    let signed ? ← result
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
    assert!(
        hover
            .contents
            .value
            .contains("fn double(signed n) → signed")
    );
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
        "# Triple a number.\n@ public\nfn triple(signed n) → signed {\n    return n * 3\n}\n";
    let main_source =
        "import from \"./math\" let math\nmain {\n    let signed ? ← math.triple(7)\n}\n";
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
    let text = "fn f() → signed { return 7 }\n";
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
    let source = "+++ toml\nlocale = \"en\"\n\n+++ faber\n# doc\n@ public\nfn add(signed a, signed b) → signed {\n    return a + b\n}\n";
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

struct TempWorkspace {
    dir: std::path::PathBuf,
    canonical_dir: std::path::PathBuf,
}

impl TempWorkspace {
    fn new(label: &str) -> Self {
        let unique = format!(
            "radix-lsp-{label}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("clock")
                .as_nanos()
        );
        let dir = std::env::temp_dir().join(unique);
        std::fs::create_dir_all(&dir).expect("create temp workspace dir");
        let canonical_dir = std::fs::canonicalize(&dir).expect("canonicalize workspace dir");
        Self { dir, canonical_dir }
    }

    fn write(&self, rel: &str, text: &str) -> String {
        let path = self.dir.join(rel);
        std::fs::write(&path, text).expect("write workspace file");
        let canonical = std::fs::canonicalize(&path).expect("canonicalize file");
        crate::diagnostics::uri_for_file_path(&canonical)
    }

    fn root_uri(&self) -> String {
        crate::diagnostics::uri_for_file_path(&self.canonical_dir)
    }
}

impl Drop for TempWorkspace {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn initialize_workspace_server(root_uri: &str) -> Server {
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
    server
}

fn did_open(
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
    extract_all_publish_diagnostics(&server.handle_raw_message(&msg.to_string()))
}

fn did_change(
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
    extract_all_publish_diagnostics(&server.handle_raw_message(&msg.to_string()))
}

fn extract_all_publish_diagnostics(messages: &[OutgoingMessage]) -> Vec<PublishDiagnosticsParams> {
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

fn has_error(diags: &[crate::protocol::LspDiagnostic]) -> bool {
    diags
        .iter()
        .any(|diag| diag.severity == Some(DiagnosticSeverity::Error))
}

#[test]
fn workspace_body_only_edit_skips_dependents_and_unrelated_modules() {
    let ws = TempWorkspace::new("body-skip");
    let math_v1 = "@ public\nfn triple(signed n) → signed {\n    return n * 3\n}\n";
    let main_src =
        "import from \"./math\" let math\nmain {\n    let signed ? ← math.triple(7)\n}\n";
    let util_src = "@ public\nfn one() → signed {\n    return 1\n}\n";

    let math_uri = ws.write("math.fab", math_v1);
    let main_uri = ws.write("main.fab", main_src);
    let util_uri = ws.write("util.fab", util_src);

    let mut server = initialize_workspace_server(&ws.root_uri());
    let open_math = did_open(&mut server, &math_uri, 1, math_v1);
    let open_main = did_open(&mut server, &main_uri, 1, main_src);
    let open_util = did_open(&mut server, &util_uri, 1, util_src);
    assert!(open_math.iter().all(|p| p.diagnostics.is_empty()));
    assert!(open_main.iter().all(|p| p.diagnostics.is_empty()));
    assert!(open_util.iter().all(|p| p.diagnostics.is_empty()));

    let hits_before = server.cache_metrics().digest_hits;
    let skipped_before = server.cache_metrics().skipped_modules;

    let math_v2 = "# Body-only change with extra blank line.\n\n@ public\nfn triple(signed n) → signed {\n    return n + n + n\n}\n";
    let published = did_change(&mut server, &math_uri, 2, math_v2);

    assert_eq!(published.len(), 1, "only edited document should publish");
    assert_eq!(published[0].uri, math_uri);
    assert!(published[0].diagnostics.is_empty());

    let metrics = server.cache_metrics();
    assert_eq!(metrics.digest_hits, hits_before + 1);
    assert_eq!(metrics.last_reanalyzed_uris, vec![math_uri.clone()]);
    assert!(
        metrics.last_skipped_uris.contains(&main_uri),
        "dependent main.fab should be skipped on body-only edit, got {:?}",
        metrics.last_skipped_uris
    );
    assert!(
        metrics.last_skipped_uris.contains(&util_uri),
        "unrelated util.fab should be skipped on body-only edit, got {:?}",
        metrics.last_skipped_uris
    );
    assert_eq!(metrics.skipped_modules, skipped_before + 2);

    let plan = metrics.last_plan.as_ref().expect("invalidation plan");
    assert_eq!(plan.summary.frontend_hits, 2);
    assert_eq!(plan.summary.frontend_misses, 1);

    // Diagnostic equivalence against a fresh server analyzing the edited workspace state.
    let mut fresh = initialize_workspace_server(&ws.root_uri());
    let fresh_math = did_open(&mut fresh, &math_uri, 1, math_v2);
    let fresh_main = did_open(&mut fresh, &main_uri, 1, main_src);
    let fresh_util = did_open(&mut fresh, &util_uri, 1, util_src);
    assert_eq!(
        server.document(&math_uri).expect("math doc").diagnostics,
        fresh_math[0].diagnostics
    );
    assert_eq!(
        server.document(&main_uri).expect("main doc").diagnostics,
        fresh_main[0].diagnostics
    );
    assert_eq!(
        server.document(&util_uri).expect("util doc").diagnostics,
        fresh_util[0].diagnostics
    );
}

#[test]
fn workspace_signature_edit_invalidates_dependents_and_revert_clears_diagnostics() {
    let ws = TempWorkspace::new("sig-edit");
    let math_v1 = "@ public\nfn triple(signed n) → signed {\n    return n * 3\n}\n";
    let main_src =
        "import from \"./math\" let math\nmain {\n    let signed ? ← math.triple(7)\n}\n";
    let util_src = "@ public\nfn one() → signed {\n    return 1\n}\n";

    let math_uri = ws.write("math.fab", math_v1);
    let main_uri = ws.write("main.fab", main_src);
    let util_uri = ws.write("util.fab", util_src);

    let mut server = initialize_workspace_server(&ws.root_uri());
    did_open(&mut server, &math_uri, 1, math_v1);
    did_open(&mut server, &main_uri, 1, main_src);
    did_open(&mut server, &util_uri, 1, util_src);

    // Signature change breaks main.fab's call site while leaving util.fab unaffected.
    let math_v2 =
        "@ public\nfn triple(signed n, signed factor) → signed {\n    return n * factor\n}\n";
    let changed = did_change(&mut server, &math_uri, 2, math_v2);
    let main_pub = changed
        .iter()
        .find(|p| p.uri == main_uri)
        .expect("main.fab must republish diagnostics");
    assert!(
        has_error(&main_pub.diagnostics),
        "expected error diagnostic in main.fab after signature change, got {:?}",
        main_pub.diagnostics
    );
    assert!(has_error(
        &server.document(&main_uri).expect("main doc").diagnostics
    ));
    let metrics = server.cache_metrics();
    assert!(metrics.last_reanalyzed_uris.contains(&math_uri));
    assert!(metrics.last_reanalyzed_uris.contains(&main_uri));
    assert!(metrics.last_skipped_uris.contains(&util_uri));
    assert!(!changed.iter().any(|p| p.uri == util_uri));

    // Revert math.fab to original signature -> no stale diagnostics remain in main.fab.
    let reverted = did_change(&mut server, &math_uri, 3, math_v1);
    let main_reverted = reverted
        .iter()
        .find(|p| p.uri == main_uri)
        .expect("main.fab must republish on revert");
    assert!(
        main_reverted.diagnostics.is_empty(),
        "expected clean diagnostics after revert, got {:?}",
        main_reverted.diagnostics
    );
    assert!(
        server
            .document(&main_uri)
            .expect("main doc")
            .diagnostics
            .is_empty()
    );
    assert!(server.cache_metrics().last_skipped_uris.contains(&util_uri));
}

#[test]
fn workspace_added_and_removed_export_invalidates_dependents() {
    let ws = TempWorkspace::new("export-change");
    let math_v1 = "@ public\nfn triple(signed n) → signed {\n    return n * 3\n}\n";
    let main_src =
        "import from \"./math\" let { triple }\nmain {\n    let signed ? ← triple(7)\n}\n";
    let util_src = "@ public\nfn one() → signed {\n    return 1\n}\n";

    let math_uri = ws.write("math.fab", math_v1);
    let main_uri = ws.write("main.fab", main_src);
    let util_uri = ws.write("util.fab", util_src);

    let mut server = initialize_workspace_server(&ws.root_uri());
    did_open(&mut server, &math_uri, 1, math_v1);
    did_open(&mut server, &main_uri, 1, main_src);
    did_open(&mut server, &util_uri, 1, util_src);

    // Removing the exported visibility invalidates main.fab.
    let math_removed = "fn triple(signed n) → signed {\n    return n * 3\n}\n";
    let removed_pub = did_change(&mut server, &math_uri, 2, math_removed);
    let main_err = removed_pub
        .iter()
        .find(|p| p.uri == main_uri)
        .expect("main.fab must update on removed export");
    assert!(has_error(&main_err.diagnostics));
    assert!(server.cache_metrics().last_skipped_uris.contains(&util_uri));

    // Restoring triple and adding a new export quad invalidates main.fab and restores clean state.
    let math_added = "@ public\nfn triple(signed n) → signed {\n    return n * 3\n}\n\n@ public\nfn quad(signed n) → signed {\n    return n * 4\n}\n";
    let added_pub = did_change(&mut server, &math_uri, 3, math_added);
    let main_clean = added_pub
        .iter()
        .find(|p| p.uri == main_uri)
        .expect("main.fab must update on added export");
    assert!(
        main_clean.diagnostics.is_empty(),
        "expected clean diagnostics after restoring export, got {:?}",
        main_clean.diagnostics
    );
    assert!(server.cache_metrics().last_skipped_uris.contains(&util_uri));
}

#[test]
fn workspace_syntax_error_fails_closed_and_recovers_on_revert() {
    let ws = TempWorkspace::new("syntax-error");
    let math_v1 = "@ public\nfn triple(signed n) → signed {\n    return n * 3\n}\n";
    let main_src =
        "import from \"./math\" let math\nmain {\n    let signed ? ← math.triple(7)\n}\n";
    let util_src = "@ public\nfn one() → signed {\n    return 1\n}\n";

    let math_uri = ws.write("math.fab", math_v1);
    let main_uri = ws.write("main.fab", main_src);
    let util_uri = ws.write("util.fab", util_src);

    let mut server = initialize_workspace_server(&ws.root_uri());
    did_open(&mut server, &math_uri, 1, math_v1);
    did_open(&mut server, &main_uri, 1, main_src);
    did_open(&mut server, &util_uri, 1, util_src);

    let fallbacks_before = server.cache_metrics().full_fallbacks;

    let broken = "@ public\nfn triple(signed n → signed {\n    return n * 3\n}\n";
    let broken_pub = did_change(&mut server, &math_uri, 2, broken);
    assert!(
        broken_pub
            .iter()
            .any(|p| p.uri == math_uri && has_error(&p.diagnostics))
    );
    assert!(
        server.cache_metrics().full_fallbacks > fallbacks_before,
        "syntax error must trigger fail-closed fallback"
    );
    assert!(
        server
            .cache_metrics()
            .last_reanalyzed_uris
            .contains(&main_uri),
        "dependent main.fab must re-analyze when provider has syntax error"
    );
    assert!(
        server
            .document(&util_uri)
            .expect("util doc")
            .diagnostics
            .is_empty()
    );

    let math_path = crate::diagnostics::file_path_for_uri(&math_uri).expect("math path");
    assert!(
        !server
            .semantic_cache()
            .entry(&math_path)
            .expect("math cached")
            .is_provable()
    );

    // Revert fixes both math.fab and main.fab with zero stale diagnostics.
    let recovered = did_change(&mut server, &math_uri, 3, math_v1);
    assert!(
        recovered
            .iter()
            .any(|p| p.uri == main_uri && p.diagnostics.is_empty())
    );
    assert!(
        server
            .document(&math_uri)
            .expect("math doc")
            .diagnostics
            .is_empty()
    );
    assert!(
        server
            .document(&main_uri)
            .expect("main doc")
            .diagnostics
            .is_empty()
    );
    assert!(
        server
            .semantic_cache()
            .entry(&math_path)
            .expect("math cached")
            .is_provable()
    );
}

#[test]
fn workspace_cross_file_rename_sequence_has_no_stale_diagnostics() {
    let ws = TempWorkspace::new("cross-rename");
    let math_v1 = "@ public\nfn triple(signed n) → signed {\n    return n * 3\n}\n";
    let main_v1 = "import from \"./math\" let math\nmain {\n    let signed ? ← math.triple(7)\n}\n";
    let util_src = "@ public\nfn one() → signed {\n    return 1\n}\n";

    let math_uri = ws.write("math.fab", math_v1);
    let main_uri = ws.write("main.fab", main_v1);
    let util_uri = ws.write("util.fab", util_src);

    let mut server = initialize_workspace_server(&ws.root_uri());
    did_open(&mut server, &math_uri, 1, math_v1);
    did_open(&mut server, &main_uri, 1, main_v1);
    did_open(&mut server, &util_uri, 1, util_src);

    // Step 1: rename provider export.
    let math_v2 = "@ public\nfn tripled(signed n) → signed {\n    return n * 3\n}\n";
    let step1 = did_change(&mut server, &math_uri, 2, math_v2);
    assert!(
        step1
            .iter()
            .any(|p| p.uri == main_uri && has_error(&p.diagnostics))
    );
    assert!(server.cache_metrics().last_skipped_uris.contains(&util_uri));

    // Step 2: rename caller site.
    let main_v2 =
        "import from \"./math\" let math\nmain {\n    let signed ? ← math.tripled(7)\n}\n";
    let step2 = did_change(&mut server, &main_uri, 2, main_v2);
    assert!(
        step2
            .iter()
            .any(|p| p.uri == main_uri && p.diagnostics.is_empty())
    );
    assert!(server.cache_metrics().last_skipped_uris.contains(&math_uri));
    assert!(server.cache_metrics().last_skipped_uris.contains(&util_uri));

    for uri in [&math_uri, &main_uri, &util_uri] {
        assert!(
            server
                .document(uri)
                .expect("doc present")
                .diagnostics
                .is_empty(),
            "stale diagnostics remained on {uri}"
        );
    }
}

#[test]
fn workspace_unsupported_generic_export_and_cycle_fail_closed() {
    let ws = TempWorkspace::new("fail-closed");
    let gen_v1 = "@ public\nfn id<T>(T value) → T {\n    return value\n}\n";
    let gen_v2 = "@ public\nfn id<T>(T value) → T {\n    let T copy ← value\n    return copy\n}\n";
    let caller_src = "import from \"./gen\" let gen\nmain {\n    let signed ? ← gen.id(7)\n}\n";

    let gen_uri = ws.write("gen.fab", gen_v1);
    let caller_uri = ws.write("caller.fab", caller_src);

    let mut server = initialize_workspace_server(&ws.root_uri());
    did_open(&mut server, &gen_uri, 1, gen_v1);
    did_open(&mut server, &caller_uri, 1, caller_src);

    let gen_path = crate::diagnostics::file_path_for_uri(&gen_uri).expect("gen path");
    assert!(
        !server
            .semantic_cache()
            .entry(&gen_path)
            .expect("gen cached")
            .is_provable(),
        "generic export must fail closed and never produce a provable skip digest"
    );

    did_change(&mut server, &gen_uri, 2, gen_v2);
    assert!(
        server
            .cache_metrics()
            .last_reanalyzed_uris
            .contains(&caller_uri),
        "caller of unprovable generic provider must be conservatively re-analyzed"
    );

    // Cycle check: a.fab <-> b.fab.
    let ws_cycle = TempWorkspace::new("cycle");
    let a_v1 = "import from \"./b\" let b\n@ public\nfn fa(signed n) → signed {\n    if n ≤ 0 { return 0 }\n    return b.fb(n - 1)\n}\n";
    let a_v2 = "import from \"./b\" let b\n@ public\nfn fa(signed n) → signed {\n    if n ≤ 0 { return 0 }\n    let signed prev ← n - 1\n    return b.fb(prev)\n}\n";
    let b_src = "import from \"./a\" let a\n@ public\nfn fb(signed n) → signed {\n    if n ≤ 0 { return 0 }\n    return a.fa(n - 1)\n}\n";

    let a_uri = ws_cycle.write("a.fab", a_v1);
    let b_uri = ws_cycle.write("b.fab", b_src);

    let mut cycle_server = initialize_workspace_server(&ws_cycle.root_uri());
    did_open(&mut cycle_server, &a_uri, 1, a_v1);
    did_open(&mut cycle_server, &b_uri, 1, b_src);

    let fallbacks_before = cycle_server.cache_metrics().full_fallbacks;
    did_change(&mut cycle_server, &a_uri, 2, a_v2);
    assert!(
        cycle_server
            .cache_metrics()
            .last_reanalyzed_uris
            .contains(&b_uri),
        "cycle member b.fab must never be skipped when a.fab changes"
    );
    assert!(
        cycle_server.cache_metrics().full_fallbacks > fallbacks_before,
        "import cycle must record fail-closed fallback"
    );
}
