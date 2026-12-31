//! Unit tests for opt-in phase-counter collection and serialization.

use super::*;

#[test]
fn disabled_collector_records_nothing_and_leaves_status_untouched() {
    assert!(!is_active());
    record_hir_snapshot_encoded(3, 2);
    record_hir_document_decode();
    record_hir_artifact_validation();
    record_document_write(128);
    record_peak_pending_document_bytes(128);
    record_manifest_write(64);
    record_persisted_write();
    record_plugin_capability_probe();
    record_plugin_launch();
    set_ir_cache_enabled(true);
    record_ir_cache_hit();
    record_ir_cache_miss("cold");
    record_ir_cache_transport_reused();
    record_ir_cache_frontend_skip_fallback("source changed");
    record_ir_cache_published();
    record_ir_cache_blobs(2, 1, 0);
    assert_eq!(finish_if_active(0), 0);
    assert_eq!(finish_if_active(65), 65);
}

#[test]
fn capture_serializes_explicit_zeros_and_measured_values() {
    let (result, report) = capture("emit", "mockpkg", || {
        set_package_mode(true);
        let preflight_val = measure_preflight(|| 11);
        let prepare_val = measure_prepare(|| 22);
        record_hir_snapshot_encoded(6, 0);
        record_hir_document_decode();
        record_hir_artifact_validation();
        record_rational_type_table_decode();
        record_document_write(100);
        record_peak_pending_document_bytes(100);
        record_peak_pending_document_bytes(40);
        record_manifest_write(50);
        record_persisted_write();
        record_plugin_capability_probe();
        record_plugin_launch();
        set_ir_cache_enabled(true);
        record_ir_cache_miss("no cached generation");
        record_ir_cache_transport_reused();
        record_ir_cache_frontend_skip_fallback("fallback test");
        record_ir_cache_published();
        record_ir_cache_blobs(3, 1, 1);
        preflight_val + prepare_val
    });
    assert_eq!(result, 33);
    assert_eq!(report.schema_version, SCHEMA_VERSION);
    assert_eq!(report.command, "emit");
    assert_eq!(report.target, "mockpkg");
    assert_eq!(report.package_mode, Some(true));
    assert_eq!(report.preflight.analyses, 1);
    assert_eq!(report.prepare.analyses, 1);
    assert_eq!(report.cache_target.analyses, 0);
    assert_eq!(report.prepare.hir_snapshots_encoded, 1);
    assert_eq!(report.prepare.hir_provider_snapshots_encoded, 6);
    assert_eq!(report.prepare.hir_omitted_local_edges, 0);
    assert_eq!(report.decodes.hir_document_decodes, 1);
    assert_eq!(report.decodes.hir_artifact_validations, 1);
    assert_eq!(report.decodes.mir_document_decodes, 0);
    assert_eq!(report.decodes.rational_type_table_decodes, 1);
    assert_eq!(report.transport.bundle_builds, 0);
    assert_eq!(report.transport.document_writes, 1);
    assert_eq!(report.transport.manifest_writes, 1);
    assert_eq!(report.transport.transport_bytes_written, 150);
    assert_eq!(report.transport.peak_pending_document_bytes, 100);
    assert_eq!(report.transport.persisted_writes, 1);
    assert_eq!(report.plugin.capability_probes, 1);
    assert_eq!(report.plugin.launches, 1);
    assert!(report.ir_cache.enabled);
    assert_eq!(report.ir_cache.exact_hits, 0);
    assert_eq!(report.ir_cache.exact_misses, 1);
    assert_eq!(report.ir_cache.transport_modules_reused, 1);
    assert_eq!(report.ir_cache.frontend_skip_fallbacks, 1);
    assert_eq!(
        report.ir_cache.last_frontend_skip_reason.as_deref(),
        Some("fallback test")
    );
    assert_eq!(report.ir_cache.generations_published, 1);
    assert_eq!(report.ir_cache.blobs_written, 3);
    assert_eq!(report.ir_cache.blobs_deduped, 1);
    assert_eq!(report.ir_cache.blobs_replaced_corrupt, 1);
    assert_eq!(
        report.ir_cache.last_miss_reason.as_deref(),
        Some("no cached generation")
    );

    let json: serde_json::Value = serde_json::to_value(&report).unwrap();
    // Measured zeros must be serialized explicitly, never omitted or null.
    assert_eq!(json["cache_target"]["analyses"], 0);
    assert_eq!(json["decodes"]["mir_document_decodes"], 0);
    assert_eq!(json["decodes"]["hir_artifact_validations"], 1);
    assert_eq!(json["transport"]["bundle_builds"], 0);
    assert_eq!(json["transport"]["peak_pending_document_bytes"], 100);
    assert_eq!(json["prepare"]["hir_omitted_local_edges"], 0);
    assert_eq!(json["ir_cache"]["enabled"], true);
    assert_eq!(json["ir_cache"]["exact_hits"], 0);
    assert_eq!(json["ir_cache"]["exact_misses"], 1);
    assert_eq!(json["ir_cache"]["transport_modules_reused"], 1);
    assert_eq!(json["ir_cache"]["frontend_skip_fallbacks"], 1);
    assert_eq!(
        json["ir_cache"]["last_frontend_skip_reason"],
        "fallback test"
    );
    assert_eq!(json["ir_cache"]["generations_published"], 1);
    assert_eq!(json["preflight"]["modules_skipped_frontend"], 0);
    assert_eq!(json["preflight"]["modules_reloaded_lazy"], 0);
    assert_eq!(json["preflight"]["lazy_reload_fallbacks"], 0);
    assert_eq!(json["prepare"]["modules_skipped_frontend"], 0);
    assert_eq!(json["prepare"]["modules_reloaded_lazy"], 0);
    assert_eq!(json["prepare"]["lazy_reload_fallbacks"], 0);
    assert_eq!(json["ir_cache"]["blobs_written"], 3);
    assert_eq!(json["ir_cache"]["blobs_deduped"], 1);
    assert_eq!(json["ir_cache"]["blobs_replaced_corrupt"], 1);
    assert_eq!(json["ir_cache"]["last_miss_reason"], "no cached generation");
    assert!(!is_active());
}

#[test]
fn write_report_creates_parent_directories_and_round_trips() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("nested").join("counts.json");
    let (_, report) = capture("build", "mock", || {
        set_package_mode(false);
        record_bundle_build();
        record_prepare_subprocess();
    });
    write_report(&path, &report).unwrap();
    let decoded: PhaseCountsReport =
        serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    assert_eq!(decoded, report);
}
