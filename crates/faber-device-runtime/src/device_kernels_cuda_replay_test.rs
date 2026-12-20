//! Tests for CUDA emitter module entry validation.

#[test]
fn module_entries_disambiguate_stage_names_and_ignore_comments_and_strings() {
    let stages = ["a-b", "a_b"];
    let module = r#".file 1 ".entry fake"
        // .entry fake()
        /* .entry fake() */
        .visible .entry kir_a_b() {}
        .visible .entry /* a different stage */ kir_a_b_2() {}"#;
    super::validate_module_entries(stages.into_iter(), module).unwrap();
    for invalid in [
        ".entry kir_a_b() {}",
        ".entry kir_a_b() {} .entry kir_a_b() {}",
        ".entry kir_a_b() {} /* .entry kir_a_b_2() {} */",
        ".entry kir_a_b() {} .entry kir_a_b_2() {} .entry extra() {}",
    ] {
        assert!(super::validate_module_entries(stages.into_iter(), invalid).is_err());
    }
}

#[cfg(unix)]
fn write_mock_plugin(dir: &std::path::Path, name: &str, script: &str) -> std::path::PathBuf {
    use std::os::unix::fs::PermissionsExt;
    let path = dir.join(name);
    std::fs::write(&path, script).expect("write mock CUDA plugin");
    let mut perms = std::fs::metadata(&path).expect("metadata").permissions();
    perms.set_mode(0o755);
    std::fs::set_permissions(&path, perms).expect("chmod");
    path
}

#[cfg(unix)]
#[test]
fn protocol_tracks_cuda_capability_emit_and_batch_counts() {
    let dir = tempfile::tempdir().expect("tempdir");
    let caps = r#"{"protocol_version":1,"target":"cuda","output_extension":"ptx","input_tiers":["kir"],"schema_versions":{"kir":1},"kir_target":"nvptx-sm80"}"#;
    let echo = write_mock_plugin(
        dir.path(),
        "echo",
        &format!(
            "#!/bin/sh\nif [ \"$1\" = \"capabilities\" ]; then printf '%s\\n' '{caps}'; exit 0; fi\n\
             printf '%s' \"$*\"\n"
        ),
    );

    let mut single = crate::receipt::KirEmitterMetrics::default();
    let args = super::protocol::invoke_at(
        &echo,
        "nvptx-sm80",
        "+++ sexp kir\n(kir)\n".to_owned(),
        true,
        1,
        &mut single,
    )
    .expect("single CUDA invocation succeeds");
    assert_eq!(args, "emit --json");
    assert_eq!(single.capability_processes, 1);
    assert_eq!(single.emit_processes, 1);
    assert_eq!(single.emit_batch_sizes.get(&1), Some(&1));

    let mut module_metrics = crate::receipt::KirEmitterMetrics::default();
    let args = super::protocol::invoke_at(
        &echo,
        "nvptx-sm80",
        "+++ sexp kir\n(kir)\n".to_owned(),
        false,
        2,
        &mut module_metrics,
    )
    .expect("module CUDA invocation succeeds");
    assert_eq!(args, "emit");
    assert_eq!(module_metrics.capability_processes, 1);
    assert_eq!(module_metrics.emit_processes, 1);
    assert_eq!(module_metrics.emit_batch_sizes.get(&2), Some(&1));

    let incompatible = write_mock_plugin(
        dir.path(),
        "incompatible",
        "#!/bin/sh\nif [ \"$1\" = \"capabilities\" ]; then printf '%s\\n' '{\"protocol_version\":1,\"target\":\"cuda\",\"output_extension\":\"ptx\",\"input_tiers\":[\"hir\"],\"schema_versions\":{\"hir\":1}}'; exit 0; fi\nexit 99\n",
    );
    let mut cap_refusal = crate::receipt::KirEmitterMetrics::default();
    let err = super::protocol::invoke_at(
        &incompatible,
        "nvptx-sm80",
        "+++ sexp kir\n(kir)\n".to_owned(),
        true,
        1,
        &mut cap_refusal,
    );
    assert!(err.is_err());
    assert_eq!(cap_refusal.capability_processes, 1);
    assert_eq!(cap_refusal.emit_processes, 0);
    assert!(cap_refusal.emit_batch_sizes.is_empty());

    let refusal = write_mock_plugin(
        dir.path(),
        "refusal",
        &format!(
            "#!/bin/sh\nif [ \"$1\" = \"capabilities\" ]; then printf '%s\\n' '{caps}'; exit 0; fi\n\
             printf '%s\\n' '{{\"kind\":\"target_refusal\",\"category\":\"not_yet\",\"issue\":\"cuda_not_yet\",\"shape\":\"mock_op\",\"message\":\"refused\"}}' >&2\n\
             exit 1\n"
        ),
    );
    let mut refusal_metrics = crate::receipt::KirEmitterMetrics::default();
    let err = super::protocol::invoke_at(
        &refusal,
        "nvptx-sm80",
        "+++ sexp kir\n(kir)\n".to_owned(),
        true,
        1,
        &mut refusal_metrics,
    );
    assert!(err.is_err());
    assert_eq!(refusal_metrics.capability_processes, 1);
    assert_eq!(refusal_metrics.emit_processes, 1);
    assert_eq!(refusal_metrics.emit_batch_sizes.get(&1), Some(&1));
}

#[cfg(unix)]
fn count_logged_lines(log: &std::path::Path, prefix: &str) -> usize {
    std::fs::read_to_string(log)
        .unwrap_or_default()
        .lines()
        .filter(|line| *line == prefix)
        .count()
}

#[cfg(unix)]
#[test]
fn session_reuses_cuda_capabilities_and_invalidates_on_change() {
    let dir = tempfile::tempdir().expect("tempdir");
    let log = dir.path().join("invocations.log");
    let caps = r#"{"protocol_version":1,"target":"cuda","output_extension":"ptx","input_tiers":["kir"],"schema_versions":{"kir":1},"kir_target":"nvptx-sm80"}"#;
    let script_body = |extra: &str| {
        format!(
            "#!/bin/sh\nprintf '%s\\n' \"$1\" >> '{}'\n\
             if [ \"$1\" = \"capabilities\" ]; then printf '%s\\n' '{caps}'; exit 0; fi\n\
             {extra}\n\
             printf '%s' \"$*\"\n",
            log.display()
        )
    };
    let plugin = dir.path().join("faber-emit-cuda");
    let _ = write_mock_plugin(dir.path(), "faber-emit-cuda", &script_body(""));

    let mut session = crate::emitter_session::EmitterSession::default();
    let mut metrics = crate::receipt::KirEmitterMetrics::default();

    // Two compatible calls in one session run capabilities exactly once.
    for _ in 0..2 {
        let out = super::protocol::invoke_at_with_session(
            &plugin,
            "nvptx-sm80",
            "+++ sexp kir\n(kir)\n".to_owned(),
            true,
            1,
            &mut metrics,
            &mut session,
        )
        .expect("cuda session invoke");
        assert_eq!(out, "emit --json");
    }
    assert_eq!(metrics.capability_processes, 1);
    assert_eq!(metrics.emit_processes, 2);
    assert_eq!(metrics.emit_batch_sizes.get(&1), Some(&2));
    assert_eq!(count_logged_lines(&log, "capabilities"), 1);
    assert_eq!(count_logged_lines(&log, "emit"), 2);

    // Standalone call without a session still validates fresh.
    let mut standalone = crate::receipt::KirEmitterMetrics::default();
    let out = super::protocol::invoke_at(
        &plugin,
        "nvptx-sm80",
        "+++ sexp kir\n(kir)\n".to_owned(),
        true,
        1,
        &mut standalone,
    )
    .expect("standalone invoke");
    assert_eq!(out, "emit --json");
    assert_eq!(standalone.capability_processes, 1);
    assert_eq!(standalone.emit_processes, 1);
    assert_eq!(count_logged_lines(&log, "capabilities"), 2);

    // A new session validates again (no process-global cache leak).
    let mut fresh_session = crate::emitter_session::EmitterSession::default();
    let mut fresh_metrics = crate::receipt::KirEmitterMetrics::default();
    let _ = super::protocol::invoke_at_with_session(
        &plugin,
        "nvptx-sm80",
        "+++ sexp kir\n(kir)\n".to_owned(),
        true,
        1,
        &mut fresh_metrics,
        &mut fresh_session,
    )
    .expect("fresh session invoke");
    assert_eq!(fresh_metrics.capability_processes, 1);
    assert_eq!(fresh_metrics.emit_processes, 1);
    assert_eq!(count_logged_lines(&log, "capabilities"), 3);

    // Incompatible profile bypasses cached binding and preserves exact error.
    let mut mismatch = crate::receipt::KirEmitterMetrics::default();
    let err = super::protocol::invoke_at_with_session(
        &plugin,
        "nvptx-sm90",
        "+++ sexp kir\n(kir)\n".to_owned(),
        true,
        1,
        &mut mismatch,
        &mut session,
    )
    .err()
    .expect("incompatible profile must fail");
    assert_eq!(
        err,
        "CUDA emitter requires an incompatible KIR tier or profile for nvptx-sm90"
    );
    assert_eq!(mismatch.capability_processes, 1);
    assert_eq!(mismatch.emit_processes, 0);

    // Re-establish binding then verify atomic rename replacement invalidates it.
    let mut replace_metrics = crate::receipt::KirEmitterMetrics::default();
    let _ = super::protocol::invoke_at_with_session(
        &plugin,
        "nvptx-sm80",
        "+++ sexp kir\n(kir)\n".to_owned(),
        true,
        1,
        &mut replace_metrics,
        &mut session,
    )
    .expect("re-verify after mismatch");
    assert_eq!(replace_metrics.capability_processes, 1);

    let replacement = write_mock_plugin(dir.path(), "replacement", &script_body("# replaced"));
    std::fs::rename(&replacement, &plugin).expect("atomic rename");
    let _ = super::protocol::invoke_at_with_session(
        &plugin,
        "nvptx-sm80",
        "+++ sexp kir\n(kir)\n".to_owned(),
        true,
        1,
        &mut replace_metrics,
        &mut session,
    )
    .expect("after replacement");
    assert_eq!(replace_metrics.capability_processes, 2);
    assert_eq!(replace_metrics.emit_processes, 2);

    // Emit refusal after cache hit preserves refusal error without invalidating capabilities.
    let refusing = write_mock_plugin(
        dir.path(),
        "refusing",
        &format!(
            "#!/bin/sh\nprintf '%s\\n' \"$1\" >> '{}'\n\
             if [ \"$1\" = \"capabilities\" ]; then printf '%s\\n' '{caps}'; exit 0; fi\n\
             printf '%s\\n' '{{\"kind\":\"target_refusal\",\"category\":\"not_yet\",\"issue\":\"cuda_not_yet\",\"shape\":\"mock_op\",\"message\":\"refused\"}}' >&2\n\
             exit 1\n",
            log.display()
        ),
    );
    let mut refuse_session = crate::emitter_session::EmitterSession::default();
    let mut refuse_metrics = crate::receipt::KirEmitterMetrics::default();
    for _ in 0..2 {
        let err = super::protocol::invoke_at_with_session(
            &refusing,
            "nvptx-sm80",
            "+++ sexp kir\n(kir)\n".to_owned(),
            true,
            1,
            &mut refuse_metrics,
            &mut refuse_session,
        )
        .err()
        .expect("emit refusal");
        assert!(err.starts_with("CUDA emitter refused KIR"), "{err}");
    }
    assert_eq!(refuse_metrics.capability_processes, 1);
    assert_eq!(refuse_metrics.emit_processes, 2);

    // Malformed capabilities overwrite invalidates binding and fails closed before emit.
    let _ = write_mock_plugin(
        dir.path(),
        "faber-emit-cuda",
        "#!/bin/sh\nprintf '{not json'\nexit 0\n",
    );
    let mut malformed = crate::receipt::KirEmitterMetrics::default();
    let err = super::protocol::invoke_at_with_session(
        &plugin,
        "nvptx-sm80",
        "+++ sexp kir\n(kir)\n".to_owned(),
        true,
        1,
        &mut malformed,
        &mut session,
    )
    .err()
    .expect("malformed capabilities must fail");
    assert!(err.contains("invalid capabilities JSON"), "{err}");
    assert_eq!(malformed.capability_processes, 1);
    assert_eq!(malformed.emit_processes, 0);

    // Unavailable executable invalidates binding and fails closed before emit.
    std::fs::remove_file(&plugin).expect("remove plugin");
    let mut missing = crate::receipt::KirEmitterMetrics::default();
    let err = super::protocol::invoke_at_with_session(
        &plugin,
        "nvptx-sm80",
        "+++ sexp kir\n(kir)\n".to_owned(),
        true,
        1,
        &mut missing,
        &mut session,
    )
    .err()
    .expect("missing executable must fail");
    assert!(err.contains("cannot run"), "{err}");
    assert_eq!(missing.capability_processes, 1);
    assert_eq!(missing.emit_processes, 0);
}

#[test]
fn sexp_counts_tracks_nodes_and_children() {
    assert_eq!(super::sexp_counts("(a (b c))"), (5, 4));
    assert_eq!(
        super::sexp_counts(r#"(kir (object ("k" (string "a (b) \"c\""))))"#),
        (9, 8)
    );
    assert_eq!(
        super::sexp_counts("(kir-programs\n(kir (number 1))\n(kir (number 2))\n)"),
        (12, 11)
    );
}

#[test]
fn attributed_program_index_requires_single_unique_match() {
    let target = radix_kir::Target::nvptx_sm80();
    let spec = |name: &str| radix_kir_lower::row_stats::RowStatSpec {
        name: name.into(),
        kind: radix_kir_lower::row_stats::RowKind::RmsNorm,
        params: vec![
            radix_kir_lower::row_stats::RowParam::Input("b0".into(), radix_kir::ScalarType::F32),
            radix_kir_lower::row_stats::RowParam::Gamma("b1".into(), radix_kir::ScalarType::F32),
            radix_kir_lower::row_stats::RowParam::Output("b2".into(), radix_kir::ScalarType::F32),
        ],
        rows: radix_kir::Size::lit(8),
        width: radix_kir::Size::lit(4096),
        epsilon: Some(radix_kir_lower::row_stats::Epsilon::Literal(1e-5)),
        scale: None,
        determinism: radix_kir::Determinism::Bounded,
    };
    let p0 = radix_kir_lower::row_stats::build_classes(
        &spec("alpha"),
        &target,
        radix_kir::KernelTier::Default,
    )
    .expect("alpha classes")
    .remove(0);
    let p1 = radix_kir_lower::row_stats::build_classes(
        &spec("beta"),
        &target,
        radix_kir::KernelTier::Default,
    )
    .expect("beta classes")
    .remove(0);
    let mut p_dup = p0.clone();
    p_dup.name = p0.name.clone();

    let batch = [(p0.clone(), target.clone()), (p1.clone(), target.clone())];
    let refusal = |msg: &str| {
        serde_json::json!({
            "kind": "target_refusal",
            "category": "not_yet",
            "issue": "ptx_not_implemented",
            "shape": "mock",
            "message": msg,
        })
        .to_string()
    };

    assert_eq!(
        super::attributed_program_index(
            &format!("{}\n", refusal(&format!("program `{}`: nope", p1.name))),
            &batch
        ),
        Some(1)
    );
    assert_eq!(
        super::attributed_program_index(
            &format!("{}\n", refusal("program `missing`: nope")),
            &batch
        ),
        None
    );
    assert_eq!(
        super::attributed_program_index(&format!("{}\n", refusal("unattributed failure")), &batch),
        None
    );
    assert_eq!(
        super::attributed_program_index(
            &format!(
                "{}\n{}\n",
                refusal(&format!("program `{}`: a", p0.name)),
                refusal(&format!("program `{}`: b", p1.name))
            ),
            &batch
        ),
        None
    );
    let dup_batch = [(p0.clone(), target.clone()), (p_dup, target)];
    assert_eq!(
        super::attributed_program_index(
            &format!("{}\n", refusal(&format!("program `{}`: dup", p0.name))),
            &dup_batch
        ),
        None
    );
}

#[cfg(unix)]
fn doc_key_hex(doc: &str) -> String {
    let digest = handroll::sha256::sha256(doc.as_bytes());
    let mut hex = String::with_capacity(16);
    for byte in &digest[..8] {
        use std::fmt::Write;
        let _ = write!(&mut hex, "{byte:02x}");
    }
    hex
}

#[cfg(unix)]
fn write_mock_json_emitter(
    dir: &std::path::Path,
    replies: &serde_json::Map<String, serde_json::Value>,
) -> std::path::PathBuf {
    let table_path = dir.join("replies.json");
    std::fs::write(&table_path, serde_json::to_string(replies).expect("json")).expect("write");
    let script = r#"#!/usr/bin/env python3
import hashlib, json, pathlib, sys
if sys.argv[1:] == ["capabilities"]:
    print(json.dumps({
        "protocol_version": 1,
        "target": "cuda",
        "output_extension": "ptx",
        "input_tiers": ["kir"],
        "schema_versions": {"kir": 1},
        "kir_target": "nvptx-sm80",
    }))
    sys.exit(0)
doc = sys.stdin.buffer.read()
key = hashlib.sha256(doc).hexdigest()[:16]
table = json.loads((pathlib.Path(__file__).parent / "replies.json").read_text())
entry = table.get(key)
if entry is None:
    sys.stderr.write(f"missing mock CUDA reply for {key}\n")
    sys.exit(2)
if entry.get("stderr"):
    sys.stderr.write(entry["stderr"])
if entry.get("stdout"):
    sys.stdout.write(entry["stdout"])
sys.exit(entry.get("code", 0))
"#;
    write_mock_plugin(dir, "faber-emit-cuda", script)
}

#[cfg(unix)]
#[test]
fn print_batch_validates_real_recorded_replies_and_fails_closed() {
    use radix_kir::{Determinism, KernelTier, ScalarType, Size, Target};
    use radix_kir_lower::row_stats::{Epsilon, RowKind, RowParam, RowStatSpec, build_classes};
    let target = Target::nvptx_sm80();
    let spec = RowStatSpec {
        name: "rms".into(),
        kind: RowKind::RmsNorm,
        params: vec![
            RowParam::Input("b0".into(), ScalarType::F32),
            RowParam::Gamma("b1".into(), ScalarType::F32),
            RowParam::Output("b2".into(), ScalarType::F32),
        ],
        rows: Size::lit(8),
        width: Size::lit(4096),
        epsilon: Some(Epsilon::Literal(1e-5)),
        scale: None,
        determinism: Determinism::Bounded,
    };
    let programs = build_classes(&spec, &target, KernelTier::Default).expect("build CUDA classes");
    assert!(programs.len() >= 2, "expected multiple RMSNorm classes");

    // Capture genuine PTX and DispatchRecord payloads from the checked-in replay fixtures.
    let mut items = Vec::new();
    let mut recorded_json = Vec::new();
    let mut expected_outputs = Vec::new();
    {
        let _replay = super::replay::enter();
        for program in &programs {
            let printed = super::print(program, &target).expect("recorded CUDA print");
            let record =
                radix_kir::DispatchRecord::new(program, &printed).expect("dispatch record");
            let ptx = printed.artifact.text().expect("PTX text").to_owned();
            let entries: Vec<String> = record.stages.iter().map(|s| s.entry.clone()).collect();
            recorded_json.push(serde_json::json!({
                "name": program.name,
                "target_id": target.id.0,
                "ptx": ptx,
                "dispatch": record,
                "entries": entries,
            }));
            expected_outputs.push((ptx, record));
            items.push((program.clone(), target.clone()));
        }
    }

    let batch_doc = format!(
        "+++ sexp kir\n{}\n",
        radix_kir::program_codec::encode_programs(&items).expect("encode_programs")
    );
    let batch_key = doc_key_hex(&batch_doc);
    let single_doc = format!(
        "+++ sexp kir\n{}\n",
        radix_kir::program_codec::encode_program(&items[0].0, &items[0].1).expect("encode_program")
    );
    let single_key = doc_key_hex(&single_doc);

    // Happy path: single-program and multi-program batch match standalone outputs byte for byte.
    let dir = tempfile::tempdir().expect("tempdir");
    let mut table = serde_json::Map::new();
    table.insert(
        single_key,
        serde_json::json!({
            "code": 0,
            "stdout": serde_json::to_string(&vec![recorded_json[0].clone()]).expect("json"),
        }),
    );
    table.insert(
        batch_key.clone(),
        serde_json::json!({
            "code": 0,
            "stdout": serde_json::to_string(&recorded_json).expect("json"),
        }),
    );
    let mock = write_mock_json_emitter(dir.path(), &table);
    let _guard = super::replay::enter_path(mock);

    let mut session = crate::emitter_session::EmitterSession::default();
    let mut metrics = crate::receipt::KirEmitterMetrics::default();

    let single = super::print_batch_with_session(
        &items[..1],
        super::BatchLimits::default(),
        &mut metrics,
        &mut session,
    )
    .expect("single batch succeeds");
    assert_eq!(single.len(), 1);
    assert_eq!(single[0].0, expected_outputs[0].1);
    assert_eq!(
        single[0].1.artifact.text(),
        Some(expected_outputs[0].0.as_str())
    );

    let batch = super::print_batch_with_session(
        &items,
        super::BatchLimits::default(),
        &mut metrics,
        &mut session,
    )
    .expect("multi-program batch succeeds");
    assert_eq!(batch.len(), expected_outputs.len());
    for ((record, printed), (expected_ptx, expected_record)) in batch.iter().zip(&expected_outputs)
    {
        assert_eq!(record, expected_record);
        assert_eq!(printed.artifact.text(), Some(expected_ptx.as_str()));
    }
    assert_eq!(metrics.capability_processes, 1);
    assert_eq!(metrics.emit_processes, 2);
    assert_eq!(metrics.emit_batch_sizes.get(&1), Some(&1));
    assert_eq!(
        metrics.emit_batch_sizes.get(&(items.len() as u64)),
        Some(&1)
    );

    // Wire limits must reject oversized batches before spawning the emitter.
    let (nodes, children) = super::sexp_counts(
        batch_doc
            .strip_prefix("+++ sexp kir\n")
            .expect("prefix")
            .trim_end(),
    );
    for limit in [
        super::BatchLimits {
            max_bytes: batch_doc.len() - 1,
            max_nodes: usize::MAX,
            max_children: usize::MAX,
        },
        super::BatchLimits {
            max_bytes: usize::MAX,
            max_nodes: nodes - 1,
            max_children: usize::MAX,
        },
        super::BatchLimits {
            max_bytes: usize::MAX,
            max_nodes: usize::MAX,
            max_children: children - 1,
        },
    ] {
        let mut lim_metrics = crate::receipt::KirEmitterMetrics::default();
        let err = super::print_batch_with_session(&items, limit, &mut lim_metrics, &mut session)
            .expect_err("over-limit batch must return LimitExceeded");
        assert!(
            matches!(err, super::BatchError::LimitExceeded(_)),
            "{err:?}"
        );
        assert_eq!(lim_metrics.emit_processes, 0);
    }

    // Build malformed success response cases; every single one must fail closed as InvalidResponse.
    let mut reordered = recorded_json.clone();
    reordered.swap(0, 1);
    let missing = recorded_json[..recorded_json.len() - 1].to_vec();
    let mut extra = recorded_json.clone();
    extra.push(recorded_json[0].clone());

    let mut wrong_name = recorded_json.clone();
    wrong_name[1]["name"] = serde_json::json!("wrong_program");

    let mut wrong_target = recorded_json.clone();
    wrong_target[1]["target_id"] = serde_json::json!("nvptx-sm90");

    let mut wrong_entries = recorded_json.clone();
    wrong_entries[0]["entries"] = serde_json::json!(["kir_wrong"]);

    let mut wrong_width = recorded_json.clone();
    let ptx0 = wrong_width[0]["ptx"].as_str().expect("ptx str").to_owned();
    assert!(
        ptx0.contains(".param .u64"),
        "expected .param .u64 in fixture PTX"
    );
    wrong_width[0]["ptx"] = serde_json::json!(ptx0.replacen(".param .u64", ".param .u32", 1));

    let mut mismatched_entry = recorded_json.clone();
    let first_entry = mismatched_entry[0]["entries"][0]
        .as_str()
        .expect("entry")
        .to_owned();
    mismatched_entry[0]["ptx"] = serde_json::json!(ptx0.replacen(
        &format!(".entry {first_entry}"),
        ".entry kir_other_entry",
        1
    ));

    let mut dup_ptx_entry = recorded_json.clone();
    let dup_decl = format!("\n.visible .entry {first_entry}() {{ ret; }}\n");
    dup_ptx_entry[0]["ptx"] = serde_json::json!(format!("{ptx0}{dup_decl}"));

    let mut dup_dispatch_entry = recorded_json.clone();
    let stage0 = dup_dispatch_entry[0]["dispatch"]["stages"][0].clone();
    let dup_stages = dup_dispatch_entry[0]["dispatch"]["stages"]
        .as_array_mut()
        .expect("stages array");
    dup_stages.push(stage0);
    let dup_entries = dup_dispatch_entry[0]["entries"]
        .as_array_mut()
        .expect("entries array");
    dup_entries.push(serde_json::json!(first_entry));

    let bad_cases = [
        (
            "reordered",
            serde_json::to_string(&reordered).expect("json"),
        ),
        ("missing", serde_json::to_string(&missing).expect("json")),
        ("extra", serde_json::to_string(&extra).expect("json")),
        (
            "wrong_name",
            serde_json::to_string(&wrong_name).expect("json"),
        ),
        (
            "wrong_target",
            serde_json::to_string(&wrong_target).expect("json"),
        ),
        (
            "wrong_entries",
            serde_json::to_string(&wrong_entries).expect("json"),
        ),
        (
            "wrong_width",
            serde_json::to_string(&wrong_width).expect("json"),
        ),
        (
            "mismatched_entry",
            serde_json::to_string(&mismatched_entry).expect("json"),
        ),
        (
            "dup_ptx_entry",
            serde_json::to_string(&dup_ptx_entry).expect("json"),
        ),
        (
            "dup_dispatch_entry",
            serde_json::to_string(&dup_dispatch_entry).expect("json"),
        ),
        ("malformed_json", "{not valid json".to_owned()),
        ("non_array_json", "{}".to_owned()),
    ];

    for (label, stdout) in bad_cases {
        let mut bad_table = serde_json::Map::new();
        bad_table.insert(
            batch_key.clone(),
            serde_json::json!({ "code": 0, "stdout": stdout }),
        );
        let bad_dir = tempfile::tempdir().expect("tempdir");
        let bad_mock = write_mock_json_emitter(bad_dir.path(), &bad_table);
        let _bad_guard = super::replay::enter_path(bad_mock);
        let mut bad_session = crate::emitter_session::EmitterSession::default();
        let mut bad_metrics = crate::receipt::KirEmitterMetrics::default();
        let err = super::print_batch_with_session(
            &items,
            super::BatchLimits::default(),
            &mut bad_metrics,
            &mut bad_session,
        )
        .expect_err(&format!("{label} must fail closed"));
        assert!(
            matches!(err, super::BatchError::InvalidResponse(_)),
            "{label}: expected InvalidResponse, got {err:?}"
        );
    }
}
