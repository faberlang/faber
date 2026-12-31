use super::mcp::{McpServeArgs, build_server_config};
use radix_mcp::Server;
use radix_mcp::protocol::CallToolResult;
use serde_json::{Value, json};
use std::path::PathBuf;

fn call_tool(server: &mut Server, id: i64, name: &str, arguments: Value) -> CallToolResult {
    let req = json!({
        "jsonrpc": "2.0",
        "id": id,
        "method": "tools/call",
        "params": { "name": name, "arguments": arguments }
    });
    let resp = server
        .handle_raw_message(&req.to_string())
        .expect("tool response");
    assert!(resp.error.is_none(), "unexpected RPC error: {resp:?}");
    serde_json::from_value(resp.result.expect("tool result")).expect("parse CallToolResult")
}

#[test]
fn faber_host_services_power_explain_doc_and_format_over_mcp() {
    let config = build_server_config(&McpServeArgs {
        root: vec![PathBuf::from(env!("CARGO_MANIFEST_DIR"))],
        diagnostics_locale: None,
    })
    .expect("build mcp server config");
    let mut server = Server::new(config);

    let init = json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": { "protocolVersion": "2025-06-18" }
    });
    assert!(
        server
            .handle_raw_message(&init.to_string())
            .expect("init")
            .error
            .is_none()
    );

    // 1. Embedded explain works for language terms.
    let explain_fn = call_tool(&mut server, 2, "faber_explain", json!({ "query": "fn" }));
    assert!(!explain_fn.is_error, "explain fn failed: {explain_fn:?}");
    assert!(!explain_fn.content[0].text.is_empty());

    // 2. Embedded doc lists norma modules and documents norma:json.
    let norma_list = call_tool(&mut server, 3, "faber_doc", json!({ "target": "norma" }));
    assert!(!norma_list.is_error, "doc norma failed: {norma_list:?}");
    assert!(norma_list.content[0].text.contains("norma:"));

    let norma_json = call_tool(
        &mut server,
        4,
        "faber_doc",
        json!({ "target": "norma:json" }),
    );
    assert!(
        !norma_json.is_error,
        "doc norma:json failed: {norma_json:?}"
    );
    assert!(!norma_json.content[0].text.is_empty());

    // 3. In-memory formatting works cleanly when hir-faber is compiled in.
    #[cfg(feature = "hir-faber")]
    {
        let fmt = call_tool(
            &mut server,
            5,
            "faber_format_source",
            json!({ "source": "fn add(signed a,signed b) → signed{return a+b}\n" }),
        );
        assert!(!fmt.is_error, "format failed: {fmt:?}");
        let formatted = fmt.structured_content.expect("structured")["formatted"]
            .as_str()
            .expect("formatted string")
            .to_owned();
        assert!(formatted.contains("fn add(signed a, signed b) → signed"));
    }
}

#[test]
fn corpus_search_uses_embedded_index_over_mcp() {
    let config = build_server_config(&McpServeArgs {
        root: vec![PathBuf::from(env!("CARGO_MANIFEST_DIR"))],
        diagnostics_locale: None,
    })
    .expect("build mcp server config");
    let mut server = Server::new(config);
    let init = json!({"jsonrpc":"2.0", "id":1, "method":"initialize", "params":{"protocolVersion":"2025-06-18"}});
    assert!(
        server
            .handle_raw_message(&init.to_string())
            .unwrap()
            .error
            .is_none()
    );
    let result = call_tool(
        &mut server,
        2,
        "faber_corpus_search",
        json!({"query":"string split", "locale":"en"}),
    );
    assert!(!result.is_error, "{result:?}");
    let content = result.structured_content.unwrap();
    let entries = content["results"].as_array().unwrap();
    assert!(!entries.is_empty());
    assert!(
        entries
            .iter()
            .all(|entry| entry["is_reject"] == false && entry["canonical"] == true)
    );
    let empty = call_tool(
        &mut server,
        3,
        "faber_corpus_search",
        json!({"query":"zzzzzzunlikelycorpusmatch"}),
    );
    assert_eq!(empty.structured_content.unwrap()["results"], json!([]));
}

#[test]
fn faber_ir_view_provider_powers_mcp_emit_ir_and_lsp_view_ir() {
    use super::lsp::{LspArgs, build_server_config as build_lsp_config};
    use radix_lsp::protocol::{OutgoingMessage, ViewIrResult};

    let sample = "+++ toml\nlocale = \"en\"\n\n+++ faber\n@ public\nfn double(signed x) → signed {\n    return x * 2\n}\n\nmain {\n    let signed ? ← double(21)\n}\n";

    // 1. MCP `faber_emit_ir` returns real HIR and MIR S-expressions in memory.
    let mcp_config = build_server_config(&McpServeArgs {
        root: vec![PathBuf::from(env!("CARGO_MANIFEST_DIR"))],
        diagnostics_locale: None,
    })
    .expect("build mcp server config");
    let mut mcp_server = Server::new(mcp_config);
    let init = json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": { "protocolVersion": "2025-06-18" }
    });
    assert!(
        mcp_server
            .handle_raw_message(&init.to_string())
            .expect("mcp init")
            .error
            .is_none()
    );

    #[cfg(feature = "hir-fhir")]
    {
        let hir = call_tool(
            &mut mcp_server,
            2,
            "faber_emit_ir",
            json!({ "source": sample, "stage": "hir" }),
        );
        assert!(!hir.is_error, "faber_emit_ir hir failed: {hir:?}");
        let sc = hir.structured_content.expect("hir structured");
        assert_eq!(sc["stage"], json!("hir"));
        assert!(
            sc["section_header"]
                .as_str()
                .is_some_and(|h| h.starts_with("+++ sexp hir"))
        );
        assert!(
            sc["sexp"]
                .as_str()
                .is_some_and(|s| s.starts_with('(') && s.contains("double")),
            "unexpected hir sexp: {:?}",
            sc["sexp"]
        );
    }

    #[cfg(feature = "run")]
    {
        let mir = call_tool(
            &mut mcp_server,
            3,
            "faber_emit_ir",
            json!({ "source": sample, "stage": "mir" }),
        );
        assert!(!mir.is_error, "faber_emit_ir mir failed: {mir:?}");
        let sc = mir.structured_content.expect("mir structured");
        assert_eq!(sc["stage"], json!("mir"));
        assert!(
            sc["section_header"]
                .as_str()
                .is_some_and(|h| h.starts_with("+++ sexp mir"))
        );
        assert!(
            sc["sexp"]
                .as_str()
                .is_some_and(|s| s.starts_with('(') && s.contains("mir")),
            "unexpected mir sexp: {:?}",
            sc["sexp"]
        );
    }

    #[cfg(all(feature = "run", feature = "kir"))]
    {
        // Inline KIR without a file path reports a clear read-only error.
        let kir_inline = call_tool(
            &mut mcp_server,
            4,
            "faber_emit_ir",
            json!({ "source": sample, "stage": "kir" }),
        );
        assert!(kir_inline.is_error);
        assert!(
            kir_inline.content[0]
                .text
                .contains("requires a workspace .fab file path")
        );
    }

    // 2. LSP `faber/viewIr` returns live HIR S-expressions from an open unsaved buffer.
    #[cfg(feature = "hir-fhir")]
    {
        let lsp_config = build_lsp_config(&LspArgs::default()).expect("build lsp config");
        let mut lsp_server = radix_lsp::Server::new(lsp_config);
        lsp_server.handle_raw_message(
            &json!({ "jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {} }).to_string(),
        );
        let uri = "file:///virtual/ir_view_live.fab";
        lsp_server.handle_raw_message(
            &json!({
                "jsonrpc": "2.0",
                "method": "textDocument/didOpen",
                "params": {
                    "textDocument": {
                        "uri": uri,
                        "languageId": "faber",
                        "version": 1,
                        "text": sample
                    }
                }
            })
            .to_string(),
        );
        let msgs = lsp_server.handle_raw_message(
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
        let OutgoingMessage::Response(resp) = &msgs[0] else {
            panic!("expected faber/viewIr response");
        };
        assert!(
            resp.error.is_none(),
            "unexpected faber/viewIr error: {:?}",
            resp.error
        );
        let view: ViewIrResult =
            serde_json::from_value(resp.result.clone().expect("result")).expect("decode view");
        assert_eq!(view.uri, uri);
        assert_eq!(view.stage, "hir");
        assert!(view.section_header.starts_with("+++ sexp hir"));
        assert!(view.sexp.starts_with('(') && view.sexp.contains("double"));
    }
}
