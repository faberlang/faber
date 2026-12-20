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
