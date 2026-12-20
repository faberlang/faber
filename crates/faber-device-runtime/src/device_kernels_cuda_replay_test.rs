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
