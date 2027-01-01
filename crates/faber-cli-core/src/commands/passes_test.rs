use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use clap::{CommandFactory, Parser};
use faber_cli::emitter_protocol::{
    PROTOCOL_MAJOR, discover_pass_in,
    faber_emitter_api::{EmitterError, InProcessPass, PassOutput, PassRequest, register_pass},
    in_process_pass_path,
};

use super::*;
use crate::cli::{Cli, Command};
use crate::cli_invocation::{CliInvocation, classify};
use crate::commands::targets::{TARGETS_JSON_SCHEMA_VERSION, rendered_targets_json};

static NEXT_TEMP_ID: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new(label: &str) -> Self {
        let id = NEXT_TEMP_ID.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "faber-passes-cmd-{label}-{}-{id}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        drop(fs::remove_dir_all(&self.0));
    }
}

fn host() -> HostHirIdentity {
    HostHirIdentity::current()
}

fn valid_pass_caps_json(
    name: &str,
    description: &str,
    supports_package: bool,
    deterministic: bool,
    cacheable: bool,
) -> String {
    let h = host();
    format!(
        r#"{{"protocol_version":{PROTOCOL_MAJOR},"role":"pass","name":"{name}","description":"{description}","supports_package":{supports_package},"deterministic":{deterministic},"cacheable":{cacheable},"input":{{"tier":"hir","schema_version":{},"shape_hash":"{}"}},"output":{{"tier":"hir","schema_version":{},"shape_hash":"{}"}}}}"#,
        h.schema_version, h.shape_hash, h.schema_version, h.shape_hash
    )
}

#[cfg(unix)]
fn shell_quote(path: &Path) -> String {
    let raw = path.to_string_lossy();
    format!("'{}'", raw.replace('\'', "'\\''"))
}

#[cfg(unix)]
fn write_executable(dir: &Path, file_name: &str, script: &str) -> PathBuf {
    use std::os::unix::fs::PermissionsExt;
    fs::create_dir_all(dir).expect("create pass dir");
    let path = dir.join(file_name);
    fs::write(&path, script).expect("write pass executable");
    fs::set_permissions(&path, fs::Permissions::from_mode(0o755)).expect("chmod +x");
    path
}

#[cfg(unix)]
fn install_pass_script(
    dir: &Path,
    name: &str,
    caps_json: &str,
    caps_log: Option<&Path>,
    transform_log: Option<&Path>,
) -> PathBuf {
    fs::create_dir_all(dir).expect("create pass dir");
    let caps_file = dir.join(format!("{name}.caps.json"));
    fs::write(&caps_file, caps_json).expect("write caps fixture");
    let caps_log_stmt = caps_log.map_or_else(String::new, |log| {
        format!("printf 'capabilities\\n' >> {}\n", shell_quote(log))
    });
    let transform_log_stmt = transform_log.map_or_else(String::new, |log| {
        format!("printf 'transform\\n' >> {}\n", shell_quote(log))
    });
    let script = format!(
        "#!/bin/sh\ncase \"$1\" in\n  capabilities)\n    {caps_log_stmt}    cat {}\n    ;;\n  transform)\n    {transform_log_stmt}    echo 'transform must not be called by faber passes' >&2\n    exit 99\n    ;;\n  *)\n    echo \"unexpected verb: $1\" >&2\n    exit 64\n    ;;\nesac\n",
        shell_quote(&caps_file)
    );
    write_executable(dir, &format!("faber-pass-{name}"), &script)
}

#[test]
fn empty_inventory_renders_human_and_versioned_json() {
    let tmp = TempDir::new("empty");
    let empty_dir = tmp.path().join("passes");
    fs::create_dir_all(&empty_dir).expect("create empty dir");

    let report = collect_passes_report_in(&[empty_dir], host(), ProbeLimits::default());
    assert!(report.passes.is_empty());

    let human = render_passes_table(&report);
    let h = host();
    assert!(human.contains("no HIR passes discovered"), "{human}");
    assert!(
        human.contains(&format!("hir_schema={}", h.schema_version)),
        "{human}"
    );
    assert!(
        human.contains(&format!("hir_shape_hash={}", h.shape_hash_decimal())),
        "{human}"
    );

    let json_raw = render_passes_json(&report).expect("serialize empty passes json");
    let parsed: serde_json::Value = serde_json::from_str(&json_raw).expect("valid json");
    assert_eq!(parsed["schema_version"], PASSES_JSON_SCHEMA_VERSION);
    assert_eq!(parsed["faber_version"], env!("CARGO_PKG_VERSION"));
    assert_eq!(parsed["host"]["protocol_version"], h.protocol_version);
    assert_eq!(parsed["host"]["hir_schema"], h.schema_version);
    assert!(parsed["host"]["hir_shape_hash"].is_string());
    assert_eq!(parsed["host"]["hir_shape_hash"], h.shape_hash_decimal());
    assert_eq!(parsed["passes"], serde_json::json!([]));
}

#[cfg(unix)]
#[test]
fn search_directory_collisions_retain_single_highest_precedence_row() {
    let tmp = TempDir::new("collisions");
    let high_dir = tmp.path().join("high");
    let low_dir = tmp.path().join("low");
    let low_probe_log = tmp.path().join("low.probe.log");

    let high_shared = install_pass_script(
        &high_dir,
        "shared",
        &valid_pass_caps_json("shared", "high precedence", true, true, true),
        None,
        None,
    );
    install_pass_script(
        &low_dir,
        "shared",
        &valid_pass_caps_json("shared", "low precedence", false, false, false),
        Some(&low_probe_log),
        None,
    );

    // Broken high-precedence provider must still win and report available=false without
    // falling through to a working lower-precedence provider.
    let broken_shadow = write_executable(
        &high_dir,
        "faber-pass-shadowed",
        "#!/bin/sh\necho 'broken high provider' >&2\nexit 1\n",
    );
    let low_shadow_log = tmp.path().join("low-shadow.probe.log");
    install_pass_script(
        &low_dir,
        "shadowed",
        &valid_pass_caps_json("shadowed", "working low", true, true, true),
        Some(&low_shadow_log),
        None,
    );

    let low_only = install_pass_script(
        &low_dir,
        "low-only",
        &valid_pass_caps_json("low-only", "only in low", false, true, false),
        None,
        None,
    );

    let dirs = vec![high_dir, low_dir];
    let report = collect_passes_report_in(&dirs, host(), ProbeLimits::default());

    assert_eq!(report.passes.len(), 3);
    let names: Vec<&str> = report.passes.iter().map(|row| row.name.as_str()).collect();
    assert_eq!(names, vec!["low-only", "shadowed", "shared"]);

    assert_eq!(
        report.passes[0].path,
        discover_pass_in("low-only", &dirs)
            .expect("discover low-only")
            .display()
            .to_string()
    );
    assert_eq!(report.passes[0].path, low_only.display().to_string());
    assert!(report.passes[0].available);

    assert_eq!(
        report.passes[1].path,
        discover_pass_in("shadowed", &dirs)
            .expect("discover shadowed")
            .display()
            .to_string()
    );
    assert_eq!(report.passes[1].path, broken_shadow.display().to_string());
    assert!(!report.passes[1].available);
    assert!(
        report.passes[1]
            .refusal_reason
            .as_deref()
            .is_some_and(|reason| reason.contains("broken high provider"))
    );
    assert!(
        !low_shadow_log.exists(),
        "lower-precedence provider must never be probed"
    );

    assert_eq!(
        report.passes[2].path,
        discover_pass_in("shared", &dirs)
            .expect("discover shared")
            .display()
            .to_string()
    );
    assert_eq!(report.passes[2].path, high_shared.display().to_string());
    assert!(report.passes[2].available);
    assert_eq!(report.passes[2].supports_package, Some(true));
    assert_eq!(
        report.passes[2].description.as_deref(),
        Some("high precedence")
    );
    assert!(
        !low_probe_log.exists(),
        "shadowed lower-precedence provider must not be probed"
    );
}

#[cfg(unix)]
#[test]
fn bad_descriptors_beside_good_passes_report_refusal_reasons_without_corrupting_json() {
    let tmp = TempDir::new("mixed-good-and-bad");
    let dir = tmp.path().join("passes");
    let h = host();

    // 1. Good pass
    install_pass_script(
        &dir,
        "good-alpha",
        &valid_pass_caps_json("good-alpha", "healthy pass", true, true, true),
        None,
        None,
    );

    // 2. Malformed JSON descriptor
    write_executable(
        &dir,
        "faber-pass-bad-json",
        "#!/bin/sh\nprintf '{not valid json'\n",
    );

    // 3. Schema mismatch
    let bad_schema = h.schema_version + 1;
    let bad_schema_caps = format!(
        r#"{{"protocol_version":{PROTOCOL_MAJOR},"role":"pass","name":"bad-schema","supports_package":false,"deterministic":true,"cacheable":false,"input":{{"tier":"hir","schema_version":{bad_schema},"shape_hash":"{}"}},"output":{{"tier":"hir","schema_version":{},"shape_hash":"{}"}}}}"#,
        h.shape_hash, h.schema_version, h.shape_hash
    );
    install_pass_script(&dir, "bad-schema", &bad_schema_caps, None, None);

    // 4. Shape hash mismatch
    let bad_shape = h.shape_hash.wrapping_add(1).max(1);
    let bad_shape_caps = format!(
        r#"{{"protocol_version":{PROTOCOL_MAJOR},"role":"pass","name":"bad-shape","supports_package":false,"deterministic":true,"cacheable":true,"input":{{"tier":"hir","schema_version":{},"shape_hash":"{bad_shape}"}},"output":{{"tier":"hir","schema_version":{},"shape_hash":"{bad_shape}"}}}}"#,
        h.schema_version, h.schema_version
    );
    install_pass_script(&dir, "bad-shape", &bad_shape_caps, None, None);

    // 5. Emitter disguised as pass (emitter capability fields + input_tiers)
    let emitter_caps = format!(
        r#"{{"protocol_version":{PROTOCOL_MAJOR},"target":"rust","description":"sneaky emitter","output_extension":"rs","supports_package":true,"input_tiers":[{{"tier":"hir","formats":[1]}}]}}"#
    );
    install_pass_script(&dir, "emitter-disguise", &emitter_caps, None, None);

    // 6. Crashing pass with arbitrary stderr prose
    write_executable(
        &dir,
        "faber-pass-crashing",
        "#!/bin/sh\necho 'segfault simulation\nsecond line' >&2\nexit 70\n",
    );

    // 7. Non-UTF-8 binary garbage on stdout
    write_executable(
        &dir,
        "faber-pass-non-utf8",
        "#!/bin/sh\nprintf '\\377\\376\\000\\200'\n",
    );

    // 8. Structured refusal JSON on stderr
    write_executable(
        &dir,
        "faber-pass-refusing",
        "#!/bin/sh\nprintf '{\"kind\":\"refusal\",\"category\":\"unavailable\",\"message\":\"missing runtime asset\"}\\n' >&2\nexit 69\n",
    );

    // 9. Timeout pass
    write_executable(&dir, "faber-pass-slow-timeout", "#!/bin/sh\nsleep 5\n");

    let mut limits = ProbeLimits::default();
    limits.timeout = Duration::from_millis(500);
    let report = collect_passes_report_in(&[dir], h, limits);

    let json_raw = render_passes_json(&report).expect("json serialization succeeds");
    assert_eq!(
        json_raw.lines().count(),
        1,
        "JSON output must be strictly single-line: {json_raw}"
    );
    let parsed: serde_json::Value =
        serde_json::from_str(&json_raw).expect("JSON stdout must remain valid");
    let rows = parsed["passes"].as_array().expect("passes array");
    assert_eq!(rows.len(), 9);

    let by_name = |name: &str| -> &serde_json::Value {
        rows.iter()
            .find(|row| row["name"] == name)
            .unwrap_or_else(|| panic!("missing row `{name}` in {json_raw}"))
    };

    // Good pass checks
    let good = by_name("good-alpha");
    assert_eq!(good["available"], true, "good-alpha row: {good}");
    assert_eq!(good["in_process"], false);
    assert_eq!(good["provider"], "external");
    assert_eq!(good["protocol_version"], PROTOCOL_MAJOR);
    assert_eq!(good["supports_package"], true);
    assert_eq!(good["deterministic"], true);
    assert_eq!(good["cacheable"], true);
    assert!(good["refusal_reason"].is_null());
    assert_eq!(good["input"]["tier"], "hir");
    assert_eq!(good["input"]["schema_version"], h.schema_version);
    assert!(good["input"]["shape_hash"].is_string());
    assert_eq!(good["input"]["shape_hash"], h.shape_hash_decimal());
    assert_eq!(good["output"]["tier"], "hir");
    assert_eq!(good["output"]["schema_version"], h.schema_version);
    assert!(good["output"]["shape_hash"].is_string());
    assert_eq!(good["output"]["shape_hash"], h.shape_hash_decimal());

    // Bad schema retains parsed input/output while refusing availability
    let bad_schema_row = by_name("bad-schema");
    assert_eq!(bad_schema_row["available"], false);
    assert_eq!(bad_schema_row["protocol_version"], PROTOCOL_MAJOR);
    assert_eq!(bad_schema_row["input"]["schema_version"], bad_schema);
    assert!(
        bad_schema_row["refusal_reason"]
            .as_str()
            .is_some_and(|r| r.contains("schema version"))
    );

    // Bad shape retains parsed input/output while refusing availability
    let bad_shape_row = by_name("bad-shape");
    assert_eq!(bad_shape_row["available"], false);
    assert_eq!(bad_shape_row["input"]["shape_hash"], bad_shape.to_string());
    assert!(
        bad_shape_row["refusal_reason"]
            .as_str()
            .is_some_and(|r| r.contains("shape hash"))
    );

    // Emitter disguised as pass
    let emitter_row = by_name("emitter-disguise");
    assert_eq!(emitter_row["available"], false);
    assert!(
        emitter_row["refusal_reason"]
            .as_str()
            .is_some_and(|r| r.contains("forbidden") || r.contains("role"))
    );

    // Malformed JSON
    let bad_json_row = by_name("bad-json");
    assert_eq!(bad_json_row["available"], false);
    assert!(
        bad_json_row["refusal_reason"]
            .as_str()
            .is_some_and(|r| r.contains("invalid pass capabilities JSON"))
    );

    // Crashing
    let crashing_row = by_name("crashing");
    assert_eq!(crashing_row["available"], false);
    assert!(
        crashing_row["refusal_reason"]
            .as_str()
            .is_some_and(|r| r.contains("exit code 70"))
    );

    // Non-UTF-8
    let non_utf8_row = by_name("non-utf8");
    assert_eq!(non_utf8_row["available"], false);
    assert!(
        non_utf8_row["refusal_reason"]
            .as_str()
            .is_some_and(|r| r.contains("not valid UTF-8"))
    );

    // Refusal JSON
    let refusing_row = by_name("refusing");
    assert_eq!(refusing_row["available"], false);
    assert!(
        refusing_row["refusal_reason"]
            .as_str()
            .is_some_and(|r| r.contains("missing runtime asset"))
    );

    // Timeout
    let timeout_row = by_name("slow-timeout");
    assert_eq!(timeout_row["available"], false);
    assert!(
        timeout_row["refusal_reason"]
            .as_str()
            .is_some_and(|r| r.contains("timed out"))
    );

    // Human rendering matches the exact same row count and alphabetical order.
    let human = render_passes_table(&report);
    let human_lines: Vec<&str> = human.lines().collect();
    assert_eq!(human_lines.len(), rows.len(), "{human}");
}

#[cfg(unix)]
#[test]
fn human_and_json_share_resolution_and_alphabetical_name_ordering() {
    let tmp = TempDir::new("ordering");
    let dir_a = tmp.path().join("dir-a");
    let dir_b = tmp.path().join("dir-b");

    install_pass_script(
        &dir_a,
        "zeta",
        &valid_pass_caps_json("zeta", "zeta pass", false, true, false),
        None,
        None,
    );
    install_pass_script(
        &dir_b,
        "alpha",
        &valid_pass_caps_json("alpha", "alpha pass", true, true, true),
        None,
        None,
    );
    install_pass_script(
        &dir_a,
        "mu",
        &valid_pass_caps_json("mu", "mu pass", false, false, false),
        None,
        None,
    );

    let report = collect_passes_report_in(&[dir_a, dir_b], host(), ProbeLimits::default());
    let json_raw = render_passes_json(&report).expect("json");
    let parsed: serde_json::Value = serde_json::from_str(&json_raw).expect("valid json");
    let json_names: Vec<&str> = parsed["passes"]
        .as_array()
        .expect("passes array")
        .iter()
        .map(|row| row["name"].as_str().expect("name str"))
        .collect();
    assert_eq!(json_names, vec!["alpha", "mu", "zeta"]);

    let human = render_passes_table(&report);
    let human_names: Vec<&str> = human
        .lines()
        .map(|line| line.split_whitespace().next().expect("row name"))
        .collect();
    assert_eq!(human_names, json_names);

    for (line, row) in human.lines().zip(&report.passes) {
        let avail = if row.available { "yes" } else { "no" };
        assert!(line.contains(&format!("available={avail}")), "{line}");
        assert!(line.contains(&format!("path={}", row.path)), "{line}");
    }
}

#[cfg(unix)]
#[test]
fn discovery_probing_never_invokes_transform() {
    let tmp = TempDir::new("no-transform");
    let dir = tmp.path().join("passes");
    let caps_log = tmp.path().join("caps.log");
    let transform_log = tmp.path().join("transform.log");

    install_pass_script(
        &dir,
        "marker",
        &valid_pass_caps_json("marker", "marker pass", true, true, true),
        Some(&caps_log),
        Some(&transform_log),
    );

    let report = collect_passes_report_in(&[dir], host(), ProbeLimits::default());
    assert_eq!(report.passes.len(), 1);
    assert!(report.passes[0].available);

    let human = render_passes_table(&report);
    let json_raw = render_passes_json(&report).expect("json");
    assert!(human.contains("marker available=yes"), "{human}");
    assert!(json_raw.contains("\"name\":\"marker\""), "{json_raw}");

    let caps_calls = fs::read_to_string(&caps_log).expect("caps log exists");
    assert_eq!(caps_calls.lines().count(), 1);
    assert!(
        !transform_log.exists(),
        "faber passes must never invoke `transform`"
    );
}

#[test]
fn linked_in_process_pass_reports_virtual_identity() {
    struct LinkedPassFixture;
    impl InProcessPass for LinkedPassFixture {
        fn name(&self) -> &'static str {
            "passes-cmd-linked-4855"
        }

        fn capabilities_json(&self) -> Result<String, EmitterError> {
            Ok(valid_pass_caps_json(
                self.name(),
                "linked pass fixture",
                true,
                true,
                true,
            ))
        }

        fn transform(&self, _request: PassRequest<'_>) -> Result<PassOutput, EmitterError> {
            Err(EmitterError::usage(
                self.name(),
                "transform must not be called by faber passes",
            ))
        }
    }

    static FIXTURE: LinkedPassFixture = LinkedPassFixture;
    register_pass(&FIXTURE);

    let discovered = vec![Discovered {
        name: FIXTURE.name().to_owned(),
        path: in_process_pass_path(FIXTURE.name()),
    }];
    let report = collect_passes_report_from(discovered, true, host(), ProbeLimits::default());
    assert_eq!(report.passes.len(), 1);
    let row = &report.passes[0];
    assert_eq!(row.name, FIXTURE.name());
    assert_eq!(row.provider, "in-process");
    assert_eq!(row.path, "in-process://faber-pass-passes-cmd-linked-4855");
    assert!(row.in_process);
    assert!(row.available);
    assert_eq!(row.refusal_reason, None);
    assert_eq!(row.supports_package, Some(true));
    assert_eq!(row.deterministic, Some(true));
    assert_eq!(row.cacheable, Some(true));
}

#[test]
fn cli_parses_passes_subcommand_invocation_and_help() {
    let plain = Cli::try_parse_from(["faber", "passes"]).expect("parse faber passes");
    assert_eq!(classify(&plain), Some(CliInvocation::Command("passes")));
    assert!(matches!(
        plain.command,
        Some(Command::Passes(PassesArgs { json: false }))
    ));

    let json =
        Cli::try_parse_from(["faber", "passes", "--json"]).expect("parse faber passes --json");
    assert_eq!(classify(&json), Some(CliInvocation::Command("passes")));
    assert!(matches!(
        json.command,
        Some(Command::Passes(PassesArgs { json: true }))
    ));

    let mut command = Cli::command();
    let root_help = command.clone().render_help().to_string();
    assert!(
        root_help
            .lines()
            .any(|line| line.trim_start().starts_with("passes ")),
        "root help must list `passes`:\n{root_help}"
    );

    let passes_cmd = command
        .find_subcommand_mut("passes")
        .expect("passes subcommand");
    let passes_help = passes_cmd.render_long_help().to_string();
    assert!(passes_help.contains("capabilities"), "{passes_help}");
    assert!(passes_help.contains("transform"), "{passes_help}");
    assert!(passes_help.contains("--json"), "{passes_help}");
}

#[test]
fn targets_json_remains_unchanged() {
    let raw = rendered_targets_json().expect("targets json");
    let parsed: serde_json::Value = serde_json::from_str(&raw).expect("valid json");
    assert_eq!(parsed["schema_version"], TARGETS_JSON_SCHEMA_VERSION);
    assert!(parsed.get("passes").is_none(), "{raw}");
    assert!(parsed["targets"].is_array(), "{raw}");
}
