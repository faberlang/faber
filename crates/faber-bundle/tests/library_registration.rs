#![cfg(feature = "all-emitters")]

#[test]
fn consumer_matches_full_binary_and_repeated_registration() -> Result<(), Box<dyn std::error::Error>>
{
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_faber-full"))
        .args(["targets", "--json"])
        .output()?;
    assert!(output.status.success());
    let report: serde_json::Value = serde_json::from_slice(&output.stdout)?;
    let mut stock: Vec<String> = serde_json::from_value(report["in_process_emitters"].clone())?;
    stock.sort();

    std::thread::scope(|scope| {
        for _ in 0..8 {
            scope.spawn(faber_bundle::register);
        }
    });
    let consumer = faber_emitter_api::registered_targets();
    assert_eq!(consumer, stock);
    assert_eq!(consumer.len(), 17);
    let cache = faber_cli::runtime_cache::provider().expect("bundle cache providers");
    let expected = faber_cli::runtime_cache::RuntimeCache {
        c: faber_emit_c::build::corpus_cached_runtime,
        invalidate_c: faber_emit_c::build::corpus_invalidate_pch,
        go: || None,
        rust_norma: faber_emit_rust::embedded_norma_crate_dir,
    };
    assert!(std::ptr::fn_addr_eq(cache.c, expected.c));
    assert!(std::ptr::fn_addr_eq(
        cache.invalidate_c,
        expected.invalidate_c
    ));
    assert!(std::ptr::fn_addr_eq(cache.rust_norma, expected.rust_norma));
    faber_bundle::register();
    assert_eq!(faber_emitter_api::registered_targets(), consumer);
    assert!(std::ptr::eq(
        cache,
        faber_cli::runtime_cache::provider().unwrap()
    ));
    Ok(())
}

#[test]
fn metal_schedule_opt_in() -> Result<(), Box<dyn std::error::Error>> {
    if let Ok(expected) = std::env::var("FABER_BUNDLE_TEST_METAL") {
        let enabled = expected == "1";
        faber_bundle::register();
        assert_eq!(faber_cli::device_cli::metal_schedule::enabled(), enabled);
        assert_eq!(
            faber_cli::device_cli::metal_schedule::fused_enabled(),
            enabled
        );
        faber_bundle::register();
        assert_eq!(faber_cli::device_cli::metal_schedule::enabled(), enabled);
        return Ok(());
    }
    for enabled in [false, true] {
        let mut child = std::process::Command::new(std::env::current_exe()?);
        child.args(["--exact", "metal_schedule_opt_in"]);
        child.env("FABER_BUNDLE_TEST_METAL", if enabled { "1" } else { "0" });
        if enabled {
            child.env("FABER_METAL_SCHEDULE", "1");
        } else {
            child.env_remove("FABER_METAL_SCHEDULE");
        }
        assert!(child.status()?.success());
    }
    Ok(())
}
