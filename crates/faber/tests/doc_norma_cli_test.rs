use std::process::{Command, Output};

fn doc(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_faber"))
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
    }
    let output = doc(&["library", "check", "norma:fs"]);
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("faber doc norma:fs"));
    let output = doc(&["doc", "--help"]);
    assert!(output.status.success());
    let help = String::from_utf8_lossy(&output.stdout);
    assert!(
        help.contains("faber doc norma") && help.contains("faber doc norma:<module>"),
        "{help}"
    );
}
