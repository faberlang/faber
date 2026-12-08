//! In-process device-session routing for `faber run`.
//!
//! Probes whether a package should take the device route, attempts CPU and GPU sessions over an
//! injected or lazily built registry, and reports completed or partially failed runs. Everything
//! here exists only with `device-runtime`; `run.rs` declares this module under that single gate.

use super::{
    elapsed_wall_ms,
    run_stats::{self, RunStatsArtifact},
};
use faber_cli::exit_status;
use faber_cli::package;
use radix::module::diagnostics::Diagnostic;
use radix::module::mir::StdioHost;
use radix::program::mir::DeviceSelection;
use radix_device_core::registry::DeviceRegistry;
use std::io;
use std::path::Path;
use std::time::Instant;

/// Probe device-session eligibility without executing: GPUs select a session only when host-form
/// package preparation finds kernels; `interpreter` never does; `auto`/`cpu` likewise require kernels.
///
/// Preparation errors leave automatic/CPU ownership to their existing fallback. For explicit
/// GPUs, an error retains the device route so it can report its diagnostics; a confirmed absence
/// of kernels lets the caller use ordinary host execution without opening hardware. Automatic
/// device admission never selects the CPU device. Normal `auto`/`cpu` execution uses its prepared
/// unit to decide and execute together; this separate probe is for engine gating or error fallback,
/// not a reusable proof that admission will succeed.
pub(super) fn device_session_selected(
    config: &radix::module::driver::Config,
    input: &Path,
    selection: DeviceSelection,
) -> bool {
    match selection {
        DeviceSelection::Metal | DeviceSelection::Cuda | DeviceSelection::Amd => {
            package::mir::package_declares_kernels(config, input).unwrap_or(true)
        }
        DeviceSelection::Interpreter => false,
        DeviceSelection::Auto | DeviceSelection::Cpu => {
            package::mir::package_declares_kernels(config, input).unwrap_or(false)
        }
    }
}

/// Attempt an in-process device session, preserving the distinction between no route and failure.
///
/// `None` permits host interpretation because nothing ran. `Some(Ok(()))` means execution and
/// requested reporting finished; `Some(Err(diagnostics))` is final and must not be retried.
/// `interpreter` declines immediately; a GPU session is opened only if a kernel probe claims the
/// program. Normal `auto`/`cpu` preparation uses the same lowered unit for kernel detection and
/// execution; preparation-error fallback is owned by the package service. The `cpu` shape supplies
/// CPU workers and CPU/GPU partitions; GPU helpers clear the worker count, while automatic GPU
/// execution uses its default shape.
///
/// Program output goes through `host`; statistics may write stdout/files and artifact-write failure
/// exits. Other preparation, admission, image-build, and execution failures are returned.
#[allow(clippy::too_many_arguments)]
pub(super) fn try_device_session(
    config: &radix::module::driver::Config,
    input: &Path,
    selection: DeviceSelection,
    cpu: package::mir::CpuDeviceShape,
    host: &mut StdioHost,
    stats: bool,
    stats_file: Option<&std::path::PathBuf>,
) -> Option<Result<(), Vec<Diagnostic>>> {
    match selection {
        DeviceSelection::Interpreter => None,
        DeviceSelection::Cpu => run_cpu_on_device_session_with(
            config,
            input,
            cpu,
            host,
            stats,
            stats_file,
            &mut io::stdout(),
        ),
        DeviceSelection::Metal | DeviceSelection::Cuda | DeviceSelection::Amd => {
            run_gpu_on_device_session(config, input, selection, cpu, host, stats, stats_file)
        }
        DeviceSelection::Auto => {
            // Built only once the package is known to declare kernels: a kernel-free program
            // must not open the GPUs.
            let mut registry =
                package::mir::LazySystemRegistry::new(package::mir::MetalSpan::Unspanned, 1);
            run_auto_on_device_session_with(
                config,
                input,
                &mut registry,
                host,
                stats,
                stats_file,
                &mut io::stdout(),
            )
        }
    }
}

/// Attempt automatic GPU admission using an injected registry, host, and reporting sink.
///
/// A kernel-free package yields `None` before execution; preparation/admission/execution failures
/// that belong to the device route yield `Some(Err(_))`. A metadata error is claimed only when the
/// independent kernel probe selects a session, otherwise reference execution reports its own error.
/// Admission can mutate the registry. `out` receives human device notes; artifact destinations
/// still come from `stats` and `stats_file`, so it is not a capture of all command output.
#[allow(clippy::too_many_arguments)]
pub(super) fn run_auto_on_device_session_with<H: radix_mir_values::Host + ?Sized>(
    config: &radix::module::driver::Config,
    input: &Path,
    registry: &mut impl package::mir::RegistrySource,
    host: &mut H,
    stats: bool,
    stats_file: Option<&std::path::PathBuf>,
    out: &mut dyn io::Write,
) -> Option<Result<(), Vec<Diagnostic>>> {
    run_gpu_on_device_session_if_kernels_with(
        config,
        input,
        DeviceSelection::Auto,
        registry,
        host,
        stats,
        stats_file,
        out,
        package::mir::CpuDeviceShape::default(),
    )
}

/// Attempt an explicit GPU session (`metal`, `cuda` or `amd`) over the system registry.
///
/// Prepares the package once and decides on that unit: a package that declares no kernels yields
/// `None` without opening a device, so the caller runs it on the host engine. Multiple Metal
/// partitions request shared spanning; CUDA partitions request that many physical devices. GPU
/// sessions clear CPU worker settings but retain the partition count. Requested artifact-write
/// failures terminate the process.
fn run_gpu_on_device_session(
    config: &radix::module::driver::Config,
    input: &Path,
    selection: DeviceSelection,
    shape: package::mir::CpuDeviceShape,
    host: &mut StdioHost,
    stats: bool,
    stats_file: Option<&std::path::PathBuf>,
) -> Option<Result<(), Vec<Diagnostic>>> {
    let metal_span = if shape.partitions.get() > 1 {
        package::mir::MetalSpan::Shared
    } else {
        package::mir::MetalSpan::Unspanned
    };
    // `--partitions N` on CUDA puts each partition on its own physical device.
    let cuda_partitions = if selection == DeviceSelection::Cuda {
        shape.partitions.get()
    } else {
        1
    };
    let mut registry = package::mir::LazySystemRegistry::new(metal_span, cuda_partitions);
    run_gpu_on_device_session_if_kernels_with(
        config,
        input,
        selection,
        &mut registry,
        host,
        stats,
        stats_file,
        &mut io::stdout(),
        package::mir::CpuDeviceShape {
            workers: None,
            ..shape
        },
    )
}

/// Attempt a GPU session for `selection` with an injected registry source, host and note sink.
///
/// Returns `None` when the package declares no kernels (nothing ran, no device was opened);
/// preparation, admission, image and execution failures of a claimed run are final. Statistics
/// metadata is read before the run; a metadata failure is claimed only when the kernel probe
/// selects a session for `selection`. Artifact destinations come from `stats` and `stats_file`.
#[allow(clippy::too_many_arguments)]
fn run_gpu_on_device_session_if_kernels_with<H: radix_mir_values::Host + ?Sized>(
    config: &radix::module::driver::Config,
    input: &Path,
    selection: DeviceSelection,
    registry: &mut impl package::mir::RegistrySource,
    host: &mut H,
    stats: bool,
    stats_file: Option<&std::path::PathBuf>,
    out: &mut dyn io::Write,
    shape: package::mir::CpuDeviceShape,
) -> Option<Result<(), Vec<Diagnostic>>> {
    let stats_requested = stats || stats_file.is_some();
    let metadata = if stats_requested {
        match run_stats::package_metadata(input) {
            Ok(metadata) => Some(metadata),
            // Metadata failure precedes any run: keep the route the package
            // would have taken (device reports it, the host route reports its own).
            Err(diagnostic) => {
                return device_session_selected(config, input, selection)
                    .then(|| Err(vec![*diagnostic]));
            }
        }
    } else {
        None
    };
    let started = Instant::now();
    match package::mir::run_package_on_gpu_session_if_kernels(
        config,
        input,
        selection,
        registry,
        host,
        stats_requested,
        shape,
    ) {
        Ok(None) if stats_requested && selection != DeviceSelection::Auto => {
            // An explicit GPU request with stats must not silently become an ordinary host run
            // just because preparation found no kernels. Ask the device route to report its
            // normal admission/no-admitted-kernel refusal; no program body has run and no stats
            // artifact is emitted on this setup failure.
            Some(
                match package::mir::run_package_on_device_session_shaped(
                    config,
                    input,
                    selection,
                    registry.registry(),
                    host,
                    true,
                    shape,
                ) {
                    Ok(run) => finish_device_run(run, metadata, started, stats, stats_file, out, 0),
                    Err(failure) => Err(failure.diagnostics),
                },
            )
        }
        Ok(None) => None,
        Ok(Some(run)) => Some(finish_device_run(
            run, metadata, started, stats, stats_file, out, 0,
        )),
        Err(failure) => Some(Err(finish_failed_device_run(
            failure, metadata, started, stats, stats_file, out,
        ))),
    }
}

/// Attempt a CPU device session with the requested workers/partitions and injected host/note sink.
///
/// Returns `None` only when the device route does not claim the input; a claimed failure is final.
/// Package services select the default worker count when absent and run kernels through the device
/// session, not the sequential reference path. Metadata ownership and artifact effects match the
/// automatic GPU helper; `out` captures human notes, not JSON artifact or program output.
fn run_cpu_on_device_session_with<H: radix_mir_values::Host + ?Sized>(
    config: &radix::module::driver::Config,
    input: &Path,
    cpu: package::mir::CpuDeviceShape,
    host: &mut H,
    stats: bool,
    stats_file: Option<&std::path::PathBuf>,
    out: &mut dyn io::Write,
) -> Option<Result<(), Vec<Diagnostic>>> {
    let stats_requested = stats || stats_file.is_some();
    let metadata = if stats_requested {
        match run_stats::package_metadata(input) {
            Ok(metadata) => Some(metadata),
            Err(diagnostic) => {
                return device_session_selected(config, input, DeviceSelection::Cpu)
                    .then(|| Err(vec![*diagnostic]));
            }
        }
    } else {
        None
    };
    let started = Instant::now();
    match package::mir::run_package_on_cpu_device_session(config, input, cpu, host, stats_requested)
    {
        Ok(None) => None,
        Ok(Some(run)) => Some(finish_device_run(
            run, metadata, started, stats, stats_file, out, 0,
        )),
        Err(failure) => Some(Err(finish_failed_device_run(
            failure, metadata, started, stats, stats_file, out,
        ))),
    }
}

/// Human marker identifying a device-session statistics report, not a guarantee of GPU timings.
/// Emitted only when both package metadata and collected runner statistics are present.
pub(super) const DEVICE_STATS_MARKER: &str = "device: dispatched (measured)";

/// Run an explicit device session with an injected registry/host/note sink and default shape.
///
/// Uses the same explicit-session route as `run_on_device_session`, but with one partition and no
/// worker override. Requested statistics have its output and fatal write-failure policy; `out`
/// captures only human reporting notes, not host output or the JSON artifact. Used by route tests.
///
/// # Errors
///
/// Returns preparation/admission/execution diagnostics without retrying, including metadata errors
/// before launch and failures carrying partial measurements after launch.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn run_on_device_session_with<H: radix_mir_values::Host + ?Sized>(
    config: &radix::module::driver::Config,
    input: &Path,
    selection: DeviceSelection,
    registry: &mut DeviceRegistry,
    host: &mut H,
    stats: bool,
    stats_file: Option<&std::path::PathBuf>,
    out: &mut dyn io::Write,
) -> Result<(), Vec<Diagnostic>> {
    run_on_device_session_shaped_with(
        config,
        input,
        selection,
        registry,
        host,
        stats,
        stats_file,
        out,
        package::mir::CpuDeviceShape::default(),
    )
}

/// Run an explicit session with an injected registry and an already-resolved partition shape.
///
/// Statistics metadata, when requested, is obtained before timing/launch; metadata failure returns
/// immediately. Package services own MIR preparation, validation, and admission. Post-launch
/// failures retain partial measurements for reporting, while pre-launch failures carry none.
/// Registry admission and host execution may mutate their inputs; program effects are not rolled
/// back. Artifact-write failures terminate the process.
///
/// # Errors
///
/// Returns metadata or package-service diagnostics. A post-launch failure can emit a statistics
/// artifact first; it is not a signal to retry on another engine.
#[allow(clippy::too_many_arguments)]
fn run_on_device_session_shaped_with<H: radix_mir_values::Host + ?Sized>(
    config: &radix::module::driver::Config,
    input: &Path,
    selection: DeviceSelection,
    registry: &mut DeviceRegistry,
    host: &mut H,
    stats: bool,
    stats_file: Option<&std::path::PathBuf>,
    out: &mut dyn io::Write,
    shape: package::mir::CpuDeviceShape,
) -> Result<(), Vec<Diagnostic>> {
    let stats_requested = stats || stats_file.is_some();
    let metadata = if stats_requested {
        Some(run_stats::package_metadata(input).map_err(|diagnostic| vec![*diagnostic])?)
    } else {
        None
    };
    let started = Instant::now();
    match package::mir::run_package_on_device_session_shaped(
        config,
        input,
        selection,
        registry,
        host,
        stats_requested,
        shape,
    ) {
        Ok(run) => finish_device_run(run, metadata, started, stats, stats_file, out, 0),
        Err(failure) => Err(finish_failed_device_run(
            failure, metadata, started, stats, stats_file, out,
        )),
    }
}

/// A device run that failed after it started executing still emits its stats
/// artifact with the run's sysexits class, the host meter and device receipt
/// up to the failure; the caller then reports the returned diagnostics. A
/// failure before launch has nothing to report. `metadata == None` or absent runner statistics
/// suppresses artifact emission; no missing measurements are synthesized. Never re-executes the
/// program. Artifact-emission errors that return are appended, while fatal write failures exit.
pub(super) fn finish_failed_device_run(
    failure: package::mir::DeviceSessionFailure,
    metadata: Option<run_stats::PackageMetadata>,
    started: Instant,
    stats: bool,
    stats_file: Option<&std::path::PathBuf>,
    out: &mut dyn io::Write,
) -> Vec<Diagnostic> {
    let package::mir::DeviceSessionFailure { diagnostics, run } = failure;
    if let Some(run) = run {
        // The run's own failure is the one reported: `finish_device_run`
        // exits the process itself when the artifact cannot be written, so
        // anything it does return is added to that failure.
        if let Err(artifact) = finish_device_run(
            run,
            metadata,
            started,
            stats,
            stats_file,
            out,
            exit_status::status_for_run_diagnostics(&diagnostics),
        ) {
            return diagnostics.into_iter().chain(artifact).collect();
        }
    }
    diagnostics
}

/// Report a completed or partially failed session without running more program code.
///
/// Both package `metadata` and collected runner stats must be present to emit anything. `exit` is
/// recorded in the artifact, including a failed run's classified status. Host wall milliseconds and
/// cold-start/device counters are attached without summing overlapping phase timers.
///
/// Human marker/peak-note writes to `out` are best effort. With stdout JSON enabled the peak note
/// goes to stderr; otherwise it goes to `out`. The actual artifact uses `run_stats::emit` and exits
/// on write failure. The current implementation otherwise always returns `Ok(())`, including when
/// either prerequisite for emission is absent.
pub(super) fn finish_device_run(
    run: package::mir::DeviceSessionRun,
    metadata: Option<run_stats::PackageMetadata>,
    started: Instant,
    stats: bool,
    stats_file: Option<&std::path::PathBuf>,
    out: &mut dyn io::Write,
    exit: i32,
) -> Result<(), Vec<Diagnostic>> {
    let package::mir::DeviceSessionRun {
        receipt,
        stats: run_stats_value,
        phases,
        device,
    } = run;
    let kernel_engine = (device.runtime.launch_count > 0
        || device.runtime.cpu_partitions.is_some()
        || device.runtime.cluster.is_some()
        || device.runtime.span.is_some())
    .then(|| {
        let cpu = device.runtime.cpu_partitions.as_ref();
        let cluster = device.runtime.cluster.as_ref();
        let partitions = cpu
            .map(|coverage| coverage.partitions)
            .or_else(|| cluster.map(|coverage| coverage.global_partitions))
            .or_else(|| device.runtime.span.as_ref().map(|span| span.partitions))
            .unwrap_or(1);
        let workers = cpu
            .map(|coverage| coverage.workers)
            .or_else(|| cluster.map(|coverage| coverage.configured_workers))
            .unwrap_or(0);
        let engine = if receipt.starts_with("device: logical cuda cluster") {
            "cuda-cluster"
        } else if receipt.starts_with("device: logical metal cluster") {
            "metal-cluster"
        } else if cluster.is_some() {
            "cpu-cluster"
        } else if cpu.is_some() {
            "cpu"
        } else {
            "gpu"
        };
        let metadata = run_stats::KernelEngineMetadata {
            engine: engine.to_owned(),
            workers: u32::try_from(workers).unwrap_or(u32::MAX),
            partitions: u32::try_from(partitions).unwrap_or(u32::MAX),
        };
        eprintln!(
            "kernels: {}, {} workers, {} partitions",
            metadata.engine, metadata.workers, metadata.partitions
        );
        metadata
    });
    if let (Some(metadata), Some(runner_stats)) = (metadata, run_stats_value) {
        writeln!(out, "{DEVICE_STATS_MARKER}").ok();
        // `--stats` frames JSON on stdout alongside the device marker and any program output.
        // Keep the extra human peak note on stderr in that mode, rather than between those records.
        // In file-only mode the peak note remains on `out`; it is also retained in the artifact.
        let peak_note = format!(
            "device: peak allocated {} bytes",
            device.runtime.peak_allocated_bytes
        );
        if stats {
            eprintln!("{peak_note}");
        } else {
            writeln!(out, "{peak_note}").ok();
        }
        if !phases.step_counts.is_empty() {
            let rows = phases
                .step_counts
                .iter()
                .map(|(id, name, count)| format!("{name}#{id}={count}"))
                .collect::<Vec<_>>()
                .join(" ");
            let note = format!("device: steps {rows}");
            if stats {
                eprintln!("{note}");
            } else {
                writeln!(out, "{note}").ok();
            }
        }
        let launch_note = format!(
            "device: launches cpu={} gpu={} total={}",
            device.runtime.cpu_launch_count,
            device.runtime.gpu_launch_count,
            device.runtime.launch_count
        );
        if stats {
            eprintln!("{launch_note}");
        } else {
            writeln!(out, "{launch_note}").ok();
        }
        if device.stream.launches > 0 {
            let idle = device
                .stream
                .inter_chunk_idle_ns
                .map_or_else(|| "untimed".to_owned(), |ns| format!("{ns}ns"));
            let note = format!(
                "device: stream launches={} chunks={} chunk_bytes={} idle={idle}",
                device.stream.launches, device.stream.chunks, device.stream.chunk_bytes
            );
            if stats {
                eprintln!("{note}");
            } else {
                writeln!(out, "{note}").ok();
            }
        }
        let mut artifact =
            RunStatsArtifact::new(metadata, runner_stats, elapsed_wall_ms(started), exit)
                .with_engine("interpreter", None, kernel_engine)
                .with_cold_start(run_stats::ColdStartMetadata {
                    host_compile_ns: 0,
                    package_analysis_ns: phases.package_analysis_ns,
                    mir_lowering_ns: phases.mir_lowering_ns,
                    image_kernel_construction_ns: phases.image_kernel_construction_ns.clone(),
                    image_build_ns: phases.image_build_ns,
                    image_kernel_count: phases.image_kernel_count,
                    image_build_ns_per_kernel: phases.image_build_ns_per_kernel,
                    emission_ns: phases.image_emission_ns,
                    ptx_compile_ns: phases.image_ptx_compile_ns,
                    metal_library_compile_ns: phases.metal_library_compile_ns,
                    metal_pipeline_compile_ns: phases.metal_pipeline_compile_ns,
                    module_compile_ns: phases.module_compile_ns,
                    cuda_driver_module_load_ns: device.cuda_driver_module_load_ns,
                    model_upload_ns: device.model_upload_ns,
                    model_bytes_uploaded: device.model_bytes_uploaded,
                    session_reuse: false,
                    execution_ns: phases.execution_ns,
                });
        artifact.device = Some(run_stats::DeviceMetadata::from_receipt(&device));
        artifact.device_step_counts = phases
            .step_counts
            .iter()
            .map(|(id, name, count)| run_stats::DeviceStepCount {
                function_id: *id,
                name: name.clone(),
                count: *count,
            })
            .collect();
        if let Err(error) = run_stats::emit(&artifact, stats, stats_file) {
            run_stats::exit_for_emit_error("run statistics", &error);
        }
    }
    Ok(())
}
