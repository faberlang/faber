//! Executable wire-identity round-trip test for embedded and in-tree HIR readers.
//!
//! Verifies that the just-built CLI's `targets --json`, emitted HIR headers
//! (`emit -t hir -`), embedded `faber:hir/envelope` (without `--library-home`),
//! and in-tree `--library-home native` reader all agree on the exact
//! `(schema_version, wire_shape_hash)` tuple, while distinguishing stale/future
//! schemas (`UnsupportedSchema`), equal-schema 64-bit shape divergence
//! (`UnsupportedShape`, including LSB flips that `f64` would conflate), and
//! post-header body corruption (`Malformed`).

use std::collections::BTreeMap;
use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

const DRIVER_SOURCE: &str = r#"+++ toml
locale = "en"

+++ faber
import from "faber:console"
import from "faber:fs"
import from "faber:hir/envelope"
import from "faber:hir/module"
import from "faber:hir/types"
import from "faber:sexp"

fn json_escape(string text) → string {
    return text.replace("\\", "\\\\").replace(«"», «\"»).replace("\n", "\\n").replace("\r", "\\r").replace("\t", "\\t")
}

fn extract_header_tuple(string source) → list<string> {
    for from source.split("\n") let raw_line {
        let string line ← raw_line.trim()

        if line.starts_with("(header ") and line.ends_with(")") {
            let string inner ← line.replace("(header ", "").replace(")", "")
            let list<string> parts ← inner.split(" ")

            if parts.length() ≡ 2 {
                return parts
            }
        }
    }

    return ["?", "?"]
}

fn describe_type(types.TypeNode node) → string {
    match node {
        case Primitive let name {
            return "primitive:§"(name)
        }
        case Scalar let kind, detail, ?, ? {
            return "scalar:§:§"(kind, detail)
        }
        case _ {
            return "other"
        }
    }
}

fn describe_functions(module.Unit root) → string {
    mut string out ← "["
    mut signed idx ← 0

    for from root.functions let func {
        if idx ≻ 0 {
            out ← out + ","
        }

        mut string fn_name ← "?"
        mut string ret_type ← "none"

        do {
            fn_name ← types.symbol(root.tables, func.name)

            if func.return_index ≽ 0 {
                ret_type ← describe_type(types.type_of(root.tables, func.return_type))
            }
        }
        catch err {
            fn_name ← "err"
        }

        let string has_ret ← when func.return_index ≽ 0 then "true" else "false"
        out ← out + «{"name":"§","params":§,"has_return":§,"return_type":"§"}»(json_escape(fn_name), func.parameters.length(), has_ret, json_escape(ret_type))
        idx ↑
    }

    return out + "]"
}

fn tuple_error_json(string label, string status, string reason, string prod_schema, string prod_shape, signed reader_schema, string reader_shape) → string {
    let string diag ← "producer=(§, §) reader=(§, §) reason=§"(prod_schema, prod_shape, reader_schema, reader_shape, reason)
    return «{"case":"§","status":"§","reason":"§","producer_schema":"§","producer_shape":"§","reader_schema":§,"reader_shape":"§","diagnostic":"§"}»(json_escape(label), status, json_escape(reason), json_escape(prod_schema), json_escape(prod_shape), reader_schema, json_escape(reader_shape), json_escape(diag))
}

fn run_case(string label, string path) → string {
    let signed reader_schema ← envelope.schema_version()
    let string reader_shape ← envelope.shape_hash()
    mut string text ← ""

    do {
        text ← fs.read_file<string>(path)
    }
    catch io_err {
        return «{"case":"§","status":"IoError"}»(json_escape(label))
    }

    let list<string> header ← extract_header_tuple(text)
    let string prod_schema ← header[0]
    let string prod_shape ← header[1]
    let sexp.Limits budget ← sexp.Limits { bytes ← 262144, nodes ← 65536, children ← 65536, atom_bytes ← 16384, depth ← 256 }
    let envelope.Limits limits ← envelope.Limits { wire ← budget, sections ← 16 }
    let envelope.OwnerId owner ← envelope.OwnerId { value ← 1 }

    do {
        let envelope.Envelope env ← envelope.decode(text ↦ list<b8>, owner, limits)
        let module.Module decoded ← module.decode(env, 64, 64)
        let module.Unit root ← decoded.units[0]
        let string entry_flag ← when root.entry_present then "true" else "false"
        let string fns_json ← describe_functions(root)
        return «{"case":"§","status":"ok","wire_family":"§","format_version":§,"reader_schema":§,"reader_shape":"§","producer_schema":"§","producer_shape":"§","units":§,"entry_present":§,"function_count":§,"functions":§}»(json_escape(label), json_escape(envelope.wire_family(env)), envelope.format_version(env), reader_schema, json_escape(reader_shape), json_escape(prod_schema), json_escape(prod_shape), decoded.units.length(), entry_flag, root.functions.length(), fns_json)
    }
    catch hir_err {
        match hir_err {
            case UnsupportedSchema let reason {
                return tuple_error_json(label, "UnsupportedSchema", reason, prod_schema, prod_shape, reader_schema, reader_shape)
            }
            case UnsupportedShape let reason {
                return tuple_error_json(label, "UnsupportedShape", reason, prod_schema, prod_shape, reader_schema, reader_shape)
            }
            case Malformed let reason, node {
                return «{"case":"§","status":"Malformed","reason":"§","node":§,"producer_schema":"§","producer_shape":"§","reader_schema":§,"reader_shape":"§"}»(json_escape(label), json_escape(reason), node, json_escape(prod_schema), json_escape(prod_shape), reader_schema, json_escape(reader_shape))
            }
            case LimitExceeded let reason {
                return tuple_error_json(label, "LimitExceeded", reason, prod_schema, prod_shape, reader_schema, reader_shape)
            }
            case InvalidReference let reason {
                return tuple_error_json(label, "InvalidReference", reason, prod_schema, prod_shape, reader_schema, reader_shape)
            }
            case AliasCycle let reason {
                return tuple_error_json(label, "AliasCycle", reason, prod_schema, prod_shape, reader_schema, reader_shape)
            }
            case WrongOwner let reason {
                return tuple_error_json(label, "WrongOwner", reason, prod_schema, prod_shape, reader_schema, reader_shape)
            }
            case UnsupportedConstruct let reason {
                return tuple_error_json(label, "UnsupportedConstruct", reason, prod_schema, prod_shape, reader_schema, reader_shape)
            }
            case UnsupportedFeature let reason {
                return tuple_error_json(label, "UnsupportedFeature", reason, prod_schema, prod_shape, reader_schema, reader_shape)
            }
        }
    }
}

main args args {
    console.out ⇇ «{"kind":"reader","reader_schema":§,"reader_shape":"§"}»(envelope.schema_version(), envelope.shape_hash()) + "\n"

    for from args let arg {
        let list<string> kv ← arg.split("=")

        if kv.length() ≽ 2 {
            console.out ⇇ "§\n"(run_case(kv[0], kv[1]))
        }
    }
}
"#;

fn faber_binary() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_faber-bare"))
}

fn native_library_home() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("crates/faber has workspace root")
        .join("native")
}

fn isolated_command(
    faber_bin: &Path,
    work_dir: &Path,
    home_dir: &Path,
    cache_dir: &Path,
) -> Command {
    fs::create_dir_all(work_dir).expect("create work dir");
    fs::create_dir_all(home_dir).expect("create home dir");
    fs::create_dir_all(cache_dir).expect("create cache dir");
    let mut cmd = Command::new(faber_bin);
    cmd.current_dir(work_dir)
        .env("HOME", home_dir)
        .env("XDG_CACHE_HOME", cache_dir)
        .env_remove("LIBRARY_HOME")
        .stdin(Stdio::null());
    cmd
}

fn probe_targets_json(faber_bin: &Path, root: &Path, expected_schema: u32) {
    let work = root.join("targets");
    let output = isolated_command(faber_bin, &work, &work, &work.join("cache"))
        .args(["targets", "--json"])
        .output()
        .expect("run faber targets --json");
    assert!(
        output.status.success(),
        "faber targets --json failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let report: serde_json::Value =
        serde_json::from_slice(&output.stdout).expect("parse targets --json");
    let hir_schema = report["schema_versions"]["hir"]
        .as_u64()
        .expect("schema_versions.hir must be an integer");
    assert_eq!(
        hir_schema,
        u64::from(expected_schema),
        "targets --json HIR schema disagrees with radix_hir_fhir::SCHEMA_VERSION"
    );
}

fn emit_hir_stdin(faber_bin: &Path, root: &Path, name: &str, source: &str) -> String {
    let work = root.join(format!("emit-{name}"));
    let mut child = isolated_command(faber_bin, &work, &work, &work.join("cache"))
        .args(["emit", "-t", "hir", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn faber emit -t hir -");
    {
        let stdin = child.stdin.as_mut().expect("stdin handle");
        stdin
            .write_all(source.as_bytes())
            .expect("write fixture to stdin");
    }
    let output = child.wait_with_output().expect("wait for faber emit");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "emit -t hir - ({name}) failed:\n{stderr}"
    );
    assert!(
        !stderr.contains("error") && !stderr.contains("warning"),
        "emit -t hir - ({name}) emitted unexpected diagnostics:\n{stderr}"
    );
    String::from_utf8(output.stdout).expect("UTF-8 emitted HIR")
}

fn parse_emitted_header(hir_doc: &str) -> (u32, u64, String) {
    assert!(
        hir_doc.starts_with("+++ toml\n") && hir_doc.contains("\n+++ sexp hir "),
        "expected framed portable HIR document, got:\n{}",
        &hir_doc[..hir_doc.len().min(256)]
    );
    for raw_line in hir_doc.lines() {
        let line = raw_line.trim();
        if let Some(rest) = line.strip_prefix("(header ")
            && let Some(inner) = rest.strip_suffix(')')
        {
            let mut parts = inner.split_whitespace();
            let schema_raw = parts.next().expect("header schema");
            let shape_raw = parts.next().expect("header shape");
            assert!(parts.next().is_none(), "unexpected extra header tokens");
            let schema = schema_raw
                .parse::<u32>()
                .expect("header schema must parse as u32");
            let shape = shape_raw
                .parse::<u64>()
                .expect("header shape must parse as u64");
            return (schema, shape, shape_raw.to_owned());
        }
    }
    panic!("missing (header ...) line in emitted HIR");
}

struct CaseExpectations<'a> {
    expected_schema: u32,
    expected_shape: u64,
    expected_shape_str: &'a str,
    lsb_shape_str: &'a str,
    prior_shape_str: &'a str,
}

fn run_batched_driver(
    faber_bin: &Path,
    leg_name: &str,
    work_root: &Path,
    driver_path: &Path,
    case_args: &[String],
    library_home: Option<&Path>,
) -> (String, PathBuf) {
    let leg_dir = work_root.join(leg_name);
    let cache_dir = leg_dir.join("cache");
    let mut cmd = isolated_command(faber_bin, &leg_dir, &leg_dir, &cache_dir);
    cmd.arg("run");
    if let Some(home) = library_home {
        cmd.arg("--library-home").arg(home);
    }
    cmd.arg(driver_path).arg("--").args(case_args);
    let output = cmd.output().expect("run batched HIR wire driver");
    assert!(
        output.status.success(),
        "{leg_name} driver failed:\nstderr:\n{}\nstdout:\n{}",
        String::from_utf8_lossy(&output.stderr),
        String::from_utf8_lossy(&output.stdout)
    );
    (
        String::from_utf8(output.stdout).expect("UTF-8 driver stdout"),
        cache_dir,
    )
}

fn assert_leg_results(leg_name: &str, stdout: &str, expect: &CaseExpectations<'_>) {
    let mut lines = stdout.lines();
    let reader_line = lines.next().expect("reader summary line");
    let reader: serde_json::Value =
        serde_json::from_str(reader_line).expect("parse reader summary JSON");
    assert_eq!(reader["kind"].as_str(), Some("reader"), "{leg_name}");
    assert_eq!(
        reader["reader_schema"].as_u64(),
        Some(u64::from(expect.expected_schema)),
        "{leg_name} reader schema"
    );
    let reader_shape = reader["reader_shape"]
        .as_str()
        .expect("reader_shape must be decimal string");
    assert_eq!(reader_shape, expect.expected_shape_str, "{leg_name}");
    assert_eq!(
        reader_shape.parse::<u64>(),
        Ok(expect.expected_shape),
        "{leg_name} exact u64 shape"
    );

    let mut cases = BTreeMap::new();
    for line in lines {
        let value: serde_json::Value = serde_json::from_str(line)
            .unwrap_or_else(|err| panic!("{leg_name} invalid JSON line ({err}): {line}"));
        let label = value["case"]
            .as_str()
            .expect("case label string")
            .to_owned();
        cases.insert(label, value);
    }

    assert_ok_case(
        leg_name,
        cases.get("real_minimal").expect("real_minimal case"),
        expect,
        0,
        None,
    );
    assert_ok_case(
        leg_name,
        cases.get("real_typed").expect("real_typed case"),
        expect,
        1,
        Some(("add_pair", 2, "primitive:signed")),
    );

    assert_schema_mismatch(
        leg_name,
        cases.get("stale_schema").expect("stale_schema case"),
        expect.expected_schema - 1,
        expect,
    );
    assert_schema_mismatch(
        leg_name,
        cases.get("future_schema").expect("future_schema case"),
        expect.expected_schema + 1,
        expect,
    );

    assert_shape_mismatch(
        leg_name,
        cases.get("wrong_shape_lsb").expect("wrong_shape_lsb case"),
        expect.lsb_shape_str,
        expect,
    );
    assert_shape_mismatch(
        leg_name,
        cases
            .get("wrong_shape_prior")
            .expect("wrong_shape_prior case"),
        expect.prior_shape_str,
        expect,
    );

    let malformed = cases.get("malformed_body").expect("malformed_body case");
    assert_eq!(
        malformed["status"].as_str(),
        Some("Malformed"),
        "{leg_name} malformed_body must fail as Malformed: {malformed}"
    );
    assert_eq!(
        malformed["reason"].as_str(),
        Some("invalid gpu builtin"),
        "{leg_name} malformed_body reason"
    );
    assert_eq!(
        malformed["producer_schema"].as_str(),
        Some(expect.expected_schema.to_string().as_str()),
        "{leg_name} malformed_body producer_schema"
    );
    assert_eq!(
        malformed["producer_shape"].as_str(),
        Some(expect.expected_shape_str),
        "{leg_name} malformed_body producer_shape"
    );
}

fn assert_ok_case(
    leg_name: &str,
    row: &serde_json::Value,
    expect: &CaseExpectations<'_>,
    expected_fn_count: u64,
    expected_fn: Option<(&str, u64, &str)>,
) {
    assert_eq!(row["status"].as_str(), Some("ok"), "{leg_name}: {row}");
    assert_eq!(row["wire_family"].as_str(), Some("legacy"), "{leg_name}");
    assert_eq!(
        row["format_version"].as_u64(),
        Some(u64::from(expect.expected_schema)),
        "{leg_name}"
    );
    assert_eq!(
        row["reader_schema"].as_u64(),
        Some(u64::from(expect.expected_schema)),
        "{leg_name}"
    );
    assert_eq!(
        row["reader_shape"].as_str(),
        Some(expect.expected_shape_str),
        "{leg_name}"
    );
    assert_eq!(
        row["producer_schema"].as_str(),
        Some(expect.expected_schema.to_string().as_str()),
        "{leg_name}"
    );
    assert_eq!(
        row["producer_shape"].as_str(),
        Some(expect.expected_shape_str),
        "{leg_name}"
    );
    assert_eq!(row["units"].as_u64(), Some(1), "{leg_name}");
    assert_eq!(row["entry_present"].as_bool(), Some(true), "{leg_name}");
    assert_eq!(
        row["function_count"].as_u64(),
        Some(expected_fn_count),
        "{leg_name}"
    );
    let fns = row["functions"].as_array().expect("functions array");
    assert_eq!(fns.len() as u64, expected_fn_count, "{leg_name}");
    if let Some((name, params, ret_type)) = expected_fn {
        assert_eq!(fns[0]["name"].as_str(), Some(name), "{leg_name}");
        assert_eq!(fns[0]["params"].as_u64(), Some(params), "{leg_name}");
        assert_eq!(fns[0]["has_return"].as_bool(), Some(true), "{leg_name}");
        assert_eq!(fns[0]["return_type"].as_str(), Some(ret_type), "{leg_name}");
    }
}

fn assert_schema_mismatch(
    leg_name: &str,
    row: &serde_json::Value,
    producer_schema: u32,
    expect: &CaseExpectations<'_>,
) {
    assert_eq!(
        row["status"].as_str(),
        Some("UnsupportedSchema"),
        "{leg_name}: {row}"
    );
    assert_eq!(
        row["reason"].as_str(),
        Some("unsupported HIR schema"),
        "{leg_name}"
    );
    let prod_schema_str = producer_schema.to_string();
    assert_eq!(
        row["producer_schema"].as_str(),
        Some(prod_schema_str.as_str()),
        "{leg_name}"
    );
    assert_eq!(
        row["producer_shape"].as_str(),
        Some(expect.expected_shape_str),
        "{leg_name}"
    );
    assert_eq!(
        row["reader_schema"].as_u64(),
        Some(u64::from(expect.expected_schema)),
        "{leg_name}"
    );
    assert_eq!(
        row["reader_shape"].as_str(),
        Some(expect.expected_shape_str),
        "{leg_name}"
    );
    let diag = row["diagnostic"].as_str().expect("diagnostic string");
    let expected_producer_tuple = format!(
        "producer=({prod_schema_str}, {})",
        expect.expected_shape_str
    );
    let expected_reader_tuple = format!(
        "reader=({}, {})",
        expect.expected_schema, expect.expected_shape_str
    );
    assert!(
        diag.contains(&expected_producer_tuple) && diag.contains(&expected_reader_tuple),
        "{leg_name} missing tuple diagnostic: {diag}"
    );
}

fn assert_shape_mismatch(
    leg_name: &str,
    row: &serde_json::Value,
    producer_shape: &str,
    expect: &CaseExpectations<'_>,
) {
    assert_eq!(
        row["status"].as_str(),
        Some("UnsupportedShape"),
        "{leg_name}: {row}"
    );
    assert_eq!(
        row["reason"].as_str(),
        Some("unsupported HIR shape"),
        "{leg_name}"
    );
    let schema_str = expect.expected_schema.to_string();
    assert_eq!(
        row["producer_schema"].as_str(),
        Some(schema_str.as_str()),
        "{leg_name}"
    );
    assert_eq!(
        row["producer_shape"].as_str(),
        Some(producer_shape),
        "{leg_name}"
    );
    assert_eq!(
        row["reader_schema"].as_u64(),
        Some(u64::from(expect.expected_schema)),
        "{leg_name}"
    );
    assert_eq!(
        row["reader_shape"].as_str(),
        Some(expect.expected_shape_str),
        "{leg_name}"
    );
    let diag = row["diagnostic"].as_str().expect("diagnostic string");
    let expected_producer_tuple = format!("producer=({schema_str}, {producer_shape})");
    let expected_reader_tuple = format!("reader=({schema_str}, {})", expect.expected_shape_str);
    assert!(
        diag.contains(&expected_producer_tuple) && diag.contains(&expected_reader_tuple),
        "{leg_name} missing tuple diagnostic: {diag}"
    );
}

#[test]
fn wire_identity_round_trip_and_mismatch_matrix() {
    let root = tempfile::tempdir().expect("isolated temporary workspace");
    let faber_bin = faber_binary();
    let native_home = native_library_home();
    assert!(
        native_home.join("norma/src/hir/envelope.fab").is_file(),
        "expected in-tree envelope at {}",
        native_home.display()
    );

    let expected_schema = radix_hir_fhir::SCHEMA_VERSION;
    let expected_shape = radix_hir_fhir::wire_shape_hash();
    let expected_shape_str = expected_shape.to_string();

    probe_targets_json(&faber_bin, root.path(), expected_schema);

    let minimal_hir = emit_hir_stdin(&faber_bin, root.path(), "minimal", "main {\n}\n");
    let (min_schema, min_shape, min_shape_raw) = parse_emitted_header(&minimal_hir);
    assert_eq!(min_schema, expected_schema);
    assert_eq!(min_shape, expected_shape);
    assert_eq!(min_shape_raw, expected_shape_str);

    let typed_source = concat!(
        "fn add_pair(signed lhs, signed rhs) → signed {\n",
        "    return lhs + rhs\n",
        "}\n\n",
        "main {\n",
        "    assert add_pair(20, 22) ≡ 42\n",
        "}\n",
    );
    let typed_hir = emit_hir_stdin(&faber_bin, root.path(), "typed", typed_source);
    let (typed_schema, typed_shape, typed_shape_raw) = parse_emitted_header(&typed_hir);
    assert_eq!(typed_schema, expected_schema);
    assert_eq!(typed_shape, expected_shape);
    assert_eq!(typed_shape_raw, expected_shape_str);

    let live_header = format!("(header {expected_schema} {expected_shape_str})");
    assert!(minimal_hir.contains(&live_header));
    assert!(typed_hir.contains(&live_header));

    let lsb_shape = expected_shape ^ 1;
    let lsb_shape_str = lsb_shape.to_string();
    let prior_shape = if expected_shape == 1_102_591_725_344_453_730 {
        expected_shape ^ 2
    } else {
        1_102_591_725_344_453_730
    };
    let prior_shape_str = prior_shape.to_string();

    let malformed_body_hir = minimal_hir.replacen("global-invocation-x", "invalid-gpu-builtin", 1);
    assert_ne!(
        malformed_body_hir, minimal_hir,
        "minimal HIR must contain global-invocation-x marker for malformed body mutation"
    );

    let cases_dir = root.path().join("cases");
    fs::create_dir_all(&cases_dir).expect("create cases dir");
    let case_docs = [
        ("real_minimal", minimal_hir.clone()),
        ("real_typed", typed_hir),
        (
            "stale_schema",
            minimal_hir.replacen(
                &live_header,
                &format!("(header {} {expected_shape_str})", expected_schema - 1),
                1,
            ),
        ),
        (
            "future_schema",
            minimal_hir.replacen(
                &live_header,
                &format!("(header {} {expected_shape_str})", expected_schema + 1),
                1,
            ),
        ),
        (
            "wrong_shape_lsb",
            minimal_hir.replacen(
                &live_header,
                &format!("(header {expected_schema} {lsb_shape_str})"),
                1,
            ),
        ),
        (
            "wrong_shape_prior",
            minimal_hir.replacen(
                &live_header,
                &format!("(header {expected_schema} {prior_shape_str})"),
                1,
            ),
        ),
        ("malformed_body", malformed_body_hir),
    ];

    let mut case_args = Vec::with_capacity(case_docs.len());
    for (label, contents) in &case_docs {
        let path = cases_dir.join(format!("{label}.hir.fab"));
        fs::write(&path, contents).expect("write case HIR");
        case_args.push(format!("{label}={}", path.display()));
    }

    let driver_path = root.path().join("driver.fab");
    fs::write(&driver_path, DRIVER_SOURCE).expect("write batched driver");

    let (embedded_stdout, embedded_cache) = run_batched_driver(
        &faber_bin,
        "embedded",
        root.path(),
        &driver_path,
        &case_args,
        None,
    );
    if let Ok(entries) = fs::read_dir(embedded_cache.join("faber")) {
        for entry in entries {
            let path = entry.expect("cache entry").path();
            assert!(
                !path.join("native/norma").exists(),
                "embedded leg must not extract Norma sources"
            );
        }
    }

    let (intree_stdout, _) = run_batched_driver(
        &faber_bin,
        "in-tree",
        root.path(),
        &driver_path,
        &case_args,
        Some(&native_home),
    );

    let expect = CaseExpectations {
        expected_schema,
        expected_shape,
        expected_shape_str: &expected_shape_str,
        lsb_shape_str: &lsb_shape_str,
        prior_shape_str: &prior_shape_str,
    };
    assert_leg_results("embedded", &embedded_stdout, &expect);
    assert_leg_results("in-tree", &intree_stdout, &expect);
    assert_eq!(
        embedded_stdout, intree_stdout,
        "embedded and in-tree HIR readers must produce identical results"
    );
}
