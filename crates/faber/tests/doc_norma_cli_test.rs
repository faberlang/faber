use std::process::{Command, Output};

fn doc(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_faber-bare"))
        .args(args)
        .output()
        .expect("run faber")
}

#[test]
fn norma_doc_index_and_api_are_discoverable() {
    for input in ["norma", "norma:"] {
        let output = doc(&["doc", input]);
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let text = String::from_utf8(output.stdout).unwrap();
        assert!(text.contains("norma:fs — fs.fab - File System"), "{text}");
        assert!(
            !text
                .lines()
                .any(|line| line.split_whitespace().next() == Some("norma:math")),
            "{text}"
        );
        let names: Vec<_> = text
            .lines()
            .map(|line| line.split_whitespace().next().unwrap())
            .collect();
        assert!(names.windows(2).all(|pair| pair[0] < pair[1]));
        let output = doc(&["doc", input, "--json"]);
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let json: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
        assert!(
            !json["modules"]
                .as_array()
                .unwrap()
                .iter()
                .any(|entry| entry["name"] == "norma:math"),
            "{json}"
        );
        assert!(
            json["modules"]
                .as_array()
                .unwrap()
                .iter()
                .any(|entry| entry["name"] == "norma:fs"
                    && entry["summary"].as_str().unwrap().contains("File System"))
        );
    }
    let output = doc(&["doc", "norma:fs"]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(String::from_utf8_lossy(&output.stdout).contains("norma:fs"));
}

#[test]
fn norma_doc_errors_and_help_point_to_modules() {
    for options in [
        vec!["doc", "norma:does_not_exist"],
        vec!["doc", "norma:does_not_exist", "--no-diagnostics"],
    ] {
        let output = doc(&options);
        assert!(!output.status.success());
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stderr.contains("norma:fs") && stderr.contains("norma:console"),
            "{stderr}"
        );
        assert!(!stderr.contains("norma:math"), "{stderr}");
    }
    let output = doc(&["library", "check", "norma:fs"]);
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("faber doc norma:fs"));
    let output = doc(&["doc", "--help"]);
    assert!(output.status.success());
    let help = String::from_utf8_lossy(&output.stdout);
    assert!(
        help.contains("faber doc norma")
            && help.contains("faber doc norma:<module>")
            && help.contains("faber explain string"),
        "{help}"
    );
}

#[test]
fn string_explanation_lists_builtin_methods() {
    let output = doc(&["explain", "string"]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let text = String::from_utf8(output.stdout).unwrap();
    for method in ["lowercase", "split"] {
        assert!(text.contains(method), "missing {method}: {text}");
    }
}

#[test]
fn retired_math_has_notice_in_text_and_json() {
    for json in [false, true] {
        let args = if json {
            vec!["doc", "norma:math", "--json"]
        } else {
            vec!["doc", "norma:math"]
        };
        let output = doc(&args);
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let text = String::from_utf8(output.stdout).unwrap();
        let notice = if json {
            serde_json::from_str::<serde_json::Value>(&text).unwrap()["retirement"]
                .as_str()
                .unwrap()
                .to_owned()
        } else {
            text
        };
        for expected in ["norma:math", "retired", "E1873", "float methods", "π"] {
            assert!(notice.contains(expected), "{notice}");
        }
    }
}
