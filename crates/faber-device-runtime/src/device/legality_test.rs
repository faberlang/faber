use super::*;
use radix::module::mir::LoweredMirUnit;

/// Lower a source package and hand the lowered unit to `run` (the
/// `with_inline_package` pattern of the device test surface). Materialization
/// goes through `device_program_for_lowered_with_metadata` — the product entry
/// — because KCM-05 admission admits named kernels only from the unit's
/// device-function metadata carrier.
fn with_legality_package<R>(
    name: &str,
    source: &str,
    run: impl for<'a> FnOnce(&LoweredMirUnit<'a>) -> R,
) -> Result<R, Vec<Diagnostic>> {
    let root = std::env::temp_dir().join(format!("faber-legality-{}-{}", name, std::process::id()));
    std::fs::create_dir_all(root.join("src")).expect("temp fixture dir");
    let entry = root.join("src").join("probe.fab");
    std::fs::write(&entry, source).expect("write temp fixture");
    let config = radix::module::driver::Config::default()
        .with_target(radix::module::codegen::Target::MirClif);
    crate::test_support::with_lowered_package_mir(&config, &entry, run)
}

/// DDCP1 fixture 7 / ddpp1-U6 — negative device side: a device function
/// containing `ad` through Sermo rejects before materialization. The kernel
/// host-effect gate now enforces this boundary during analysis; the CPU
/// preservation arm below must still lower and materialize unchanged.
#[test]
fn device_function_with_ad_rejects_before_materialization() {
    let error = with_legality_package(
        "device-ad-reject",
        r#"@ kernel
@ public { }
fn ad_in_device(tf32[2] x) → tf32[2] {
    let _ conv ← call 'runtime:echo' ("salve") ↦ void
    return x ⊙ x
}"#,
        |_| (),
    )
    .expect_err("a device function with ad must reject before materialization");
    assert!(
        error.iter().any(|diagnostic| {
            diagnostic.diagnostic_id
                == Some(radix::module::diagnostics::DiagnosticId::KernelHostEffect)
                && diagnostic
                    .args
                    .iter()
                    .any(|arg| arg.name == "operation" && arg.value == "ad")
                && diagnostic
                    .args
                    .iter()
                    .any(|arg| arg.name == "reason" && arg.value == "conversation")
        }),
        "expected the structured kernel host-effect diagnostic naming the `ad` rule, got {error:?}"
    );
}

/// DDCP1 fixture 7 / ddpp1-U6 — positive CPU side (the preservation arm of
/// the DDCP1 hard gate, ddcp0-reconciliation §3.2): the equivalent CPU
/// function with ordinary host `ad` through Sermo is OUTSIDE the device
/// launch universe. It records no device effect fact, the device program
/// materializes unchanged, and the CPU function's MIR body retains the host
/// `ad` (`SermoOpen`) — preservation and rejection are proven together in
/// this same file set, never traded against each other.
#[test]
fn cpu_host_ad_through_sermo_runs_unchanged() {
    let (program, semantics, cpu_keeps_ad) = with_legality_package(
        "cpu-ad-preserve",
        r#"@ kernel
@ public { }
fn soma(tf32[2] x) → tf32[2] {
    return x ⊙ x
}

fn host_capability(signed n) → signed {
    let _ conv ← call 'runtime:echo' ("salve") ↦ void
    return n
}"#,
        |lowered| {
            let materialized = device_program_for_lowered_with_metadata(
                &lowered.validated,
                &lowered.interner,
                &lowered.companions,
                &lowered.device_function_metadata,
            )
            .expect("the device program materializes alongside the CPU host ad")
            .expect("a device kernel is present");
            // The CPU function is not a device launch: the materializer never
            // inspects or erases it — its MIR body keeps the host `ad`
            // (`SermoOpen`) unchanged.
            let cpu_keeps_ad = lowered
                .validated
                .program()
                .functions
                .iter()
                .find(|function| {
                    function
                        .name
                        .is_some_and(|symbol| lowered.interner.resolve(symbol) == "host_capability")
                })
                .is_some_and(|function| {
                    function.blocks.iter().any(|block| {
                        block.statements.iter().any(|statement| {
                            matches!(
                                &statement.kind,
                                MirStatementKind::RuntimeCall { call, .. }
                                    if matches!(call.intrinsic, MirIntrinsic::ChannelOpen)
                            )
                        })
                    })
                });
            (materialized.0, materialized.1, cpu_keeps_ad)
        },
    )
    .expect("fixture lowers");
    assert!(
        cpu_keeps_ad,
        "the CPU host `ad` through Sermo must remain in the lowered MIR — runs unchanged"
    );
    program
        .validate_with_semantics(&semantics)
        .expect("the materialized device program stays valid alongside the CPU host ad");
}
