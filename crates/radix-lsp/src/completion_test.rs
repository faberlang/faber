use crate::protocol::{CompletionItemKind, CompletionList, OutgoingMessage};
use crate::{Server, ServerConfig};
use radix_module::lexer::OPERATOR_GLYPHS;
use serde_json::{Value, json};
use std::collections::BTreeSet;

fn initialize(server: &mut Server) -> Value {
    let replies = server.handle_raw_message(
        &json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {}
        })
        .to_string(),
    );
    assert_eq!(replies.len(), 1);
    let OutgoingMessage::Response(resp) = &replies[0] else {
        panic!("expected initialize response, got {:?}", replies[0]);
    };
    let init_val = resp.result.clone().expect("initialize result");
    let initialized = server.handle_raw_message(
        &json!({
            "jsonrpc": "2.0",
            "method": "initialized",
            "params": {}
        })
        .to_string(),
    );
    assert!(initialized.is_empty());
    init_val
}

fn open_doc(server: &mut Server, uri: &str, text: &str) {
    let _ = server.handle_raw_message(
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
}

fn request_completion(
    server: &mut Server,
    id: i64,
    uri: &str,
    line: u32,
    character: u32,
) -> CompletionList {
    let replies = server.handle_raw_message(
        &json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": "textDocument/completion",
            "params": {
                "textDocument": { "uri": uri },
                "position": { "line": line, "character": character }
            }
        })
        .to_string(),
    );
    assert_eq!(
        replies.len(),
        1,
        "completion must reply with exactly one response and no diagnostics"
    );
    let OutgoingMessage::Response(resp) = &replies[0] else {
        panic!("expected completion response, got {:?}", replies[0]);
    };
    assert!(
        resp.error.is_none(),
        "unexpected completion protocol error: {:?}",
        resp.error
    );
    serde_json::from_value(resp.result.clone().expect("completion result"))
        .expect("decode CompletionList")
}

#[test]
fn completion_provider_catalog_and_section_boundaries() {
    let mut server = Server::new(ServerConfig {
        discover_workspace_imports: false,
        ..ServerConfig::default()
    });
    let init = initialize(&mut server);
    assert_eq!(
        init["capabilities"]["completionProvider"],
        json!({ "resolveProvider": false })
    );

    // Multi-section English document with shebang, frontmatter, program, test, and sexp.
    let en_uri = "file:///virtual/complete_en.fab";
    let en_source = concat!(
        "#!/usr/bin/env fsh\n",
        "+++ toml\n",
        "locale = \"en\"\n",
        "\n",
        "+++ faber\n",
        "fn add(signed a, signed b) → signed {\n",
        "    return a + b\n",
        "}\n",
        "\n",
        "+++ faber test\n",
        "test \"adds\" {\n",
        "    assert add(1, 2) ≡ 3\n",
        "}\n",
        "\n",
        "+++ sexp hir\n",
        "(artifact)\n",
    );
    open_doc(&mut server, en_uri, en_source);

    let en_list = request_completion(&mut server, 2, en_uri, 6, 4);
    assert!(!en_list.is_incomplete);
    let mut en_seen = BTreeSet::new();
    let mut en_ops = BTreeSet::new();
    let mut en_kws = BTreeSet::new();
    for item in &en_list.items {
        assert!(
            en_seen.insert(item.label.as_str()),
            "duplicate completion item: {}",
            item.label
        );
        match item.kind {
            Some(CompletionItemKind::Operator) => {
                en_ops.insert(item.label.as_str());
            }
            Some(CompletionItemKind::Keyword) => {
                en_kws.insert(item.label.as_str());
            }
            other => panic!("unexpected completion kind: {other:?}"),
        }
    }
    for &glyph in OPERATOR_GLYPHS {
        let s = glyph.to_string();
        assert!(
            en_ops.contains(s.as_str()),
            "missing operator glyph {glyph:?} in completion catalog"
        );
    }
    for required in ["√", "≼", "←", "→", "≡", "⋅", "π", "⊺", "ⅈ"] {
        assert!(en_ops.contains(required), "missing glyph {required}");
    }
    for expected in ["fn", "let", "const", "return", "NaN"] {
        assert!(en_kws.contains(expected), "missing en keyword {expected:?}");
    }
    for forbidden in [
        "functio",
        "sit",
        "fixum",
        "redde",
        "static",
        "generis",
        "test",
        "proba",
        "nonnumerus",
    ] {
        assert!(
            !en_kws.contains(forbidden),
            "unexpected keyword {forbidden:?} in en +++ faber completion"
        );
    }

    // Non-program sections, marker lines, shebang, and out-of-range positions stay empty.
    for (line, character, label) in [
        (0, 0, "shebang"),
        (1, 0, "+++ toml marker"),
        (2, 2, "inside +++ toml"),
        (4, 0, "+++ faber marker"),
        (9, 0, "+++ faber test marker"),
        (10, 2, "inside +++ faber test"),
        (14, 0, "+++ sexp hir marker"),
        (15, 2, "inside +++ sexp hir"),
        (99, 0, "line past EOF"),
        (6, 999, "column past EOL"),
    ] {
        let empty = request_completion(&mut server, 10, en_uri, line, character);
        assert!(
            !empty.is_incomplete && empty.items.is_empty(),
            "expected empty completion list for {label}, got {:?}",
            empty.items
        );
    }

    // Unknown URI returns empty list with no error.
    let missing = request_completion(&mut server, 11, "file:///virtual/nope.fab", 0, 0);
    assert!(!missing.is_incomplete && missing.items.is_empty());

    // Latin document using legacy bare `+++` frontmatter yields Latin keywords only.
    let la_uri = "file:///virtual/complete_la.fab";
    let la_source = "+++\nlocale = \"la\"\n+++\nincipit {\n    sit signatus x ← 1\n}\n";
    open_doc(&mut server, la_uri, la_source);
    let la_toml = request_completion(&mut server, 12, la_uri, 1, 2);
    assert!(
        la_toml.items.is_empty(),
        "bare +++ frontmatter must return empty completions"
    );
    let la_list = request_completion(&mut server, 13, la_uri, 4, 4);
    let la_kws: BTreeSet<&str> = la_list
        .items
        .iter()
        .filter(|item| item.kind == Some(CompletionItemKind::Keyword))
        .map(|item| item.label.as_str())
        .collect();
    for expected in [
        "functio",
        "sit",
        "fixum",
        "redde",
        "NaN",
        "varia",
        "penes",
        "exemplum",
        "total",
        "inclusive",
        "exclusive",
        "order",
    ] {
        assert!(la_kws.contains(expected), "missing la keyword {expected:?}");
    }
    for forbidden in [
        "fn",
        "let",
        "const",
        "return",
        "generis",
        "proba",
        "nonnumerus",
        "in",
        "own",
        "copy",
        "scan_total",
        "scan_inclusive",
        "scan_exclusive",
        "scan_order",
    ] {
        assert!(
            !la_kws.contains(forbidden),
            "unexpected keyword {forbidden:?} in la completion"
        );
    }

    // Empty `+++ faber` section (mid-edit fallback path) still offers completions.
    let empty_faber_uri = "file:///virtual/empty_faber.fab";
    let empty_faber_source = "+++ toml\nlocale = \"en\"\n\n+++ faber\n\n";
    open_doc(&mut server, empty_faber_uri, empty_faber_source);
    let fallback_list = request_completion(&mut server, 14, empty_faber_uri, 4, 0);
    assert!(
        fallback_list.items.iter().any(|i| i.label == "fn")
            && fallback_list.items.iter().any(|i| i.label == "√"),
        "expected completions in empty +++ faber section"
    );
}
