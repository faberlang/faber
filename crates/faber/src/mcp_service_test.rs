use super::{ServiceOptions, build_server_config};
use crate::commands::mcp::{McpServeArgs, build_server_config as stock_config};
use radix_mcp::Server;
use serde_json::{Value, json};

#[test]
fn direct_tools_match_stock_host_and_confine_paths() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path().join("package");
    std::fs::create_dir(&root).unwrap();
    std::fs::write(root.join("faber.toml"), "[package]\nname = \"sample\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n[paths]\nsource = \".\"\n[locale]\nlocale = \"en\"\n").unwrap();
    let sample = "+++ toml\nlocale = \"en\"\n+++ faber\n@ public\nfn twice(signed x) → signed {\n    return x * 2\n}\nmain {\n    let signed ? ← twice(5)\n}\n";
    std::fs::write(root.join("main.fab"), sample).unwrap();
    std::fs::write(temp.path().join("outside.fab"), sample).unwrap();

    let mut direct = Server::new(
        build_server_config(ServiceOptions {
            roots: vec![root.clone()],
            ..ServiceOptions::default()
        })
        .unwrap(),
    );
    let mut stock = Server::new(
        stock_config(&McpServeArgs {
            root: vec![root],
            diagnostics_locale: None,
        })
        .unwrap(),
    );
    let init = json!({"jsonrpc":"2.0", "id":1, "method":"initialize", "params":{"protocolVersion":"2025-06-18"}});
    assert!(
        stock
            .handle_raw_message(&init.to_string())
            .unwrap()
            .error
            .is_none()
    );
    let list = json!({"jsonrpc":"2.0", "id":2, "method":"tools/list"});
    let listed = stock
        .handle_raw_message(&list.to_string())
        .unwrap()
        .result
        .unwrap();
    assert_eq!(
        listed["tools"],
        serde_json::to_value(Server::tool_definitions()).unwrap()
    );

    let cases = [
        ("faber_check_file", json!({"path":"main.fab"})),
        (
            "faber_definition",
            json!({"path":"main.fab", "symbol":"twice"}),
        ),
        ("faber_emit_ir", json!({"path":"main.fab", "stage":"hir"})),
        ("faber_check_file", json!({"path":"../outside.fab"})),
    ];
    for (index, (name, args)) in cases.into_iter().enumerate() {
        let direct_result = direct.call_tool(name, &args);
        let request = json!({"jsonrpc":"2.0", "id":3, "method":"tools/call", "params":{"name":name,"arguments":args}});
        let stock_result = stock
            .handle_raw_message(&request.to_string())
            .unwrap()
            .result
            .unwrap();
        let normalized = serde_json::to_value(&direct_result).unwrap();
        assert_eq!(normalized, stock_result, "{name}");
        assert_eq!(direct_result.is_error, index == 3, "{name}: {normalized}");
        if index == 0 {
            assert_eq!(normalized["structuredContent"]["ok"], Value::Bool(true));
        }
        if index == 1 {
            assert!(
                !normalized["structuredContent"]["definitions"]
                    .as_array()
                    .unwrap()
                    .is_empty()
            );
        }
        if index == 2 {
            assert!(
                normalized["structuredContent"]["sexp"]
                    .as_str()
                    .unwrap()
                    .contains("twice")
            );
        }
        if index == 3 {
            assert!(
                normalized
                    .to_string()
                    .contains("outside allowed workspace roots")
            );
        }
    }
}

#[test]
fn setup_errors_and_explicit_home_fallback() {
    let temp = tempfile::tempdir().unwrap();
    assert!(
        build_server_config(ServiceOptions {
            roots: vec![temp.path().join("missing")],
            ..ServiceOptions::default()
        })
        .is_err()
    );
    assert!(
        build_server_config(ServiceOptions {
            roots: vec![temp.path().to_path_buf()],
            diagnostics_locale: Some("not-a-locale".into()),
            ..ServiceOptions::default()
        })
        .is_err()
    );
    let home = temp.path().join("libraries");
    std::fs::create_dir(&home).unwrap();
    let config = build_server_config(ServiceOptions {
        roots: vec![temp.path().to_path_buf()],
        library_home: Some(home.clone()),
        ..ServiceOptions::default()
    })
    .unwrap();
    assert_eq!(
        config.compiler_config.library_home.as_deref(),
        Some(home.as_path())
    );
    assert!(config.compiler_config.norma_fallback_home.is_some());
    let mut server = Server::new(config);
    let result = server.call_tool("faber_doc", &json!({"target":"norma:json"}));
    assert!(!result.is_error, "{result:?}");
    std::fs::write(
        temp.path().join("uses_norma.fab"),
        "+++ toml\nlocale = \"en\"\n+++ faber\nimport from \"norma:console\"\nmain {\n    console.out ⇇ \"hello\"\n}\n",
    ).unwrap();
    let check = server.call_tool("faber_check_file", &json!({"path":"uses_norma.fab"}));
    assert!(!check.is_error, "{check:?}");
    assert_eq!(check.structured_content.unwrap()["ok"], true);
}
