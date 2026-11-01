//! Typed JSON conversions retain imported record identity and field metadata.

use super::*;
use radix_mir_runner::BufferHost;

#[test]
fn package_mir_round_trips_imported_json_record() {
    let dir = crate::test_support::test_temp_dir("imported-json-record");
    let src = dir.join("src");
    fs::create_dir_all(&src).expect("create sources");
    fs::write(
        dir.join("faber.toml"),
        r#"[package]
name = "imported-json-record"
version = "1.0.0"
[paths]
source = "src"
entry = "main.fab"
[reader]
locale = "en"
"#,
    )
    .expect("write manifest");
    fs::write(
        src.join("model.fab"),
        "@ public\n@ json {}\nclass Data { mut int count\nmut list<int> cells }\n",
    )
    .expect("write model");
    fs::write(
        src.join("main.fab"),
        r#"import from "./model" model
main {
    let model.Data original ← model.Data { count = 3, cells = [7, 11] }
    let json encoded ← original ↦ json
    let model.Data decoded ← encoded ↦ model.Data
    print decoded.count
    print decoded.cells[1]
}
"#,
    )
    .expect("write entry");
    let mut host = BufferHost::default();
    run_package_mir(
        &Config::default(),
        &src.join("main.fab"),
        &crate::test_support::test_mir_seams(),
        &mut host,
    )
    .expect("imported record must round trip through JSON");
    assert_eq!(host.stdout_lines, ["3", "11"]);
}

#[test]
fn package_mir_applies_local_and_imported_json_field_defaults_at_depth() {
    let dir = crate::test_support::test_temp_dir("json-field-defaults");
    let src = dir.join("src");
    fs::create_dir_all(&src).expect("create sources");
    fs::write(
        dir.join("faber.toml"),
        r#"[package]
name = "json-field-defaults"
version = "1.0.0"
[paths]
source = "src"
entry = "main.fab"
[reader]
locale = "en"
"#,
    )
    .expect("write manifest");
    fs::write(
        src.join("model.fab"),
        "@ public\n@ json {}\nclass Data { mut int count\nmut f64 cfl = 0.5 }\n",
    )
    .expect("write imported model");
    fs::write(
        src.join("main.fab"),
        r#"import from "norma:json" json
import from "./model" model

@ json {}
class LocalData { mut f64 cfl = 1.25 }

@ json {}
class Envelope {
    mut list<model.Data> imported
    mut list<LocalData> local
}

main {
    let json imported_wire ← json.parse(«{"count":3}»)
    do {
        let model.Data imported ← imported_wire ↦ model.Data
        print imported.cfl + 0.25
    }
    catch err {
        print "unexpected imported conversion failure"
    }

    let json local_wire ← json.parse(«{}»)
    let LocalData local ← local_wire ↦ LocalData
    print local.cfl + 0.25

    let json nested_wire ← json.parse(«{"imported":[{"count":4}],"local":[{}]}»)
    let Envelope nested ← nested_wire ↦ Envelope
    print nested.imported[0].cfl + nested.local[0].cfl

    let json invalid_wire ← json.parse(«{}»)
    do {
        let model.Data invalid ← invalid_wire ↦ model.Data
        print invalid.cfl
        print "invalid conversion published"
    }
    catch err {
        print "required field"
    }
}
"#,
    )
    .expect("write entry");

    let mut host = BufferHost::default();
    run_package_mir(
        &Config::default(),
        &src.join("main.fab"),
        &crate::test_support::test_mir_seams(),
        &mut host,
    )
    .expect("JSON field defaults must lower for local, imported, and nested genera");
    assert_eq!(host.stdout_lines, ["0.75", "1.5", "1.75", "required field"]);
}
