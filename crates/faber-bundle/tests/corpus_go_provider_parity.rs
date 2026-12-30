#![cfg(feature = "all-emitters")]

use std::fs;
use std::path::Path;
use std::process::Command;

fn write(path: &Path, contents: &str) {
    fs::create_dir_all(path.parent().expect("parent")).expect("create directory");
    fs::write(path, contents).expect("write fixture");
}

#[test]
fn go_corpus_paths_refuse_the_same_carried_provider() {
    let temp = tempfile::tempdir().expect("temporary fixture");
    let libhome = temp.path().join("libhome");
    let ext = libhome.join("ext");
    let app = temp.path().join("app");
    write(
        &ext.join("faber.toml"),
        r#"[package]
name = "ext"
version = "1.0.0"
edition = "balbus"
[library]
provider = "ext"
[paths]
source = "src"
[build]
kind = "lib"
targets = ["c", "go", "clif"]
[locale]
locale = "en"
"#,
    );
    write(
        &ext.join("src/lib.fab"),
        "+++ toml\nlocale = \"en\"\n\n+++ faber\n@ public\nfn scale(signed x) → signed {\n    return x * 3\n}\n",
    );
    write(
        &app.join("faber.toml"),
        r#"[package]
name = "app"
version = "1.0.0"
edition = "balbus"
[paths]
source = "src"
entry = "main.fab"
[dependencies]
ext = "1.0.0"
[build]
kind = "bin"
[locale]
locale = "en"
"#,
    );
    let ext_path = ext.to_str().expect("UTF-8 path");
    let quoted = |value: &str| serde_json::to_string(value).expect("quote path");
    write(
        &app.join("faber.lock"),
        &format!(
            "[[package]]\nname = \"ext\"\nversion = \"1.0.0\"\nsource = {}\npackage_root = {}\nkind = \"source\"\ntarget_language = \"\"\ntarget_triple = \"\"\ntarget_manifest = \"\"\ninterface_root = {}\nartifact = \"\"\ncrate = \"\"\nrustc = \"\"\n",
            quoted(&format!("path:{ext_path}")),
            quoted(ext_path),
            quoted(&format!("{ext_path}/src")),
        ),
    );
    write(
        &app.join("src/helper.fab"),
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nimport from \"ext:lib\" let ext\n\n@ public\nfn compute(signed x) → signed {\n    return ext.scale(x) + 1\n}\n",
    );
    let entry = app.join("src/main.fab");
    write(
        &entry,
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nimport from \"./helper\" let helper\nimport from \"ext:lib\" let ext\n\n@ public\nfn run_total() → signed {\n    return helper.compute(5) + ext.scale(2)\n}\n\nmain {\n    assert run_total() ≡ 22\n}\n",
    );

    let run = |unified: bool| {
        let mut command = Command::new(env!("CARGO_BIN_EXE_faber-full"));
        command
            .arg("corpus")
            .arg(&app)
            .arg("--library-home")
            .arg(&libhome);
        if unified {
            command.args(["--unified", "--targets", "go"]);
        } else {
            command.args(["--target", "go"]);
        }
        let output = command.output().expect("run corpus");
        let stdout = String::from_utf8_lossy(&output.stdout);
        let rows: Vec<serde_json::Value> = stdout
            .lines()
            .map(|line| {
                serde_json::from_str(line)
                    .unwrap_or_else(|error| panic!("invalid row: {error}: {stdout}"))
            })
            .collect();
        let row = rows
            .iter()
            .find(|row| row.get("case").is_some() && row["target"] == "go")
            .unwrap_or_else(|| {
                panic!(
                    "missing Go case: {stdout}; stderr: {}",
                    String::from_utf8_lossy(&output.stderr)
                )
            });
        if unified {
            assert_eq!(row["mode"], "unified", "{row}");
        } else {
            assert_eq!(row["phase"], "build", "{row}");
            assert_eq!(row["command"]["argv"][1], "build", "{row}");
        }
        assert!(
            row.to_string().contains("go_standalone_import_unsupported"),
            "unexpected refusal: {row}"
        );
        (row["status"].clone(), row["refusal"].clone())
    };
    let independent = run(false);
    let unified = run(true);
    assert_eq!(independent, ("refused".into(), "not-yet".into()));
    assert_eq!(unified, independent);
}
