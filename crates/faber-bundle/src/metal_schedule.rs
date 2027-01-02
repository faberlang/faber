//! Explicit opt-in for the verified Metal schedule providers.

pub fn register() {
    if std::env::var_os("FABER_METAL_SCHEDULE").as_deref() != Some(std::ffi::OsStr::new("1")) {
        return;
    }
    // SAFETY: The producer verifies the kernel ABI and effects; runtime
    // preflight enforces the declared bounds and disjoint bindings.
    unsafe {
        if faber_cli::device_cli::metal_schedule::register(|program, shapes| {
            let plan = faber_emit_metal::kir::schedule::producer(program, shapes)?;
            Some(faber_cli::device_cli::metal_schedule::ProducerPlan {
                source: plan.source,
                rows: plan.rows,
                start_step: plan.start_step,
                max_start: plan.max_start,
                max_terms: plan.max_terms,
                prefix_max: plan.prefix_max,
            })
        })
        .is_err()
        {
            // Already registered.
        }
        // SAFETY: The fused provider verifies both kernels and their ABI;
        // runtime preflight checks values, bounds, and disjoint bindings.
        if faber_cli::device_cli::metal_schedule::register_fused(
            |producer, producer_shapes, combine, combine_shapes| {
                let plan = faber_emit_metal::kir::schedule::fused(
                    producer,
                    producer_shapes,
                    combine,
                    combine_shapes,
                )?;
                Some(faber_cli::device_cli::metal_schedule::ProducerPlan {
                    source: plan.source,
                    rows: plan.rows,
                    start_step: plan.start_step,
                    max_start: plan.max_start,
                    max_terms: plan.max_terms,
                    prefix_max: plan.prefix_max,
                })
            },
        )
        .is_err()
        {
            // Already registered.
        }
    }
}
