//! Isolated process retaining a Metal context while each case owns its session.

#[cfg(not(all(target_os = "macos", feature = "run", feature = "device-runtime")))]
pub(crate) fn run() -> Result<(), String> {
    Err("resident Metal workers require macOS and the run feature".into())
}

#[cfg(all(target_os = "macos", feature = "run", feature = "device-runtime"))]
mod platform {
    use super::super::metal_scheduler::{
        CaseExecutionOutput, CaseVerdict, DevicePlacement, LaunchReceipt, MetalWorkerRequest,
        MetalWorkerResponse, WorkerResourceState, classify_metal_verdict,
    };
    use crate::package;
    use faber_cli_core::device_cli::{clif_device as bridge, mir_session as session};
    use faber_device_runtime::{
        radix_device_metal::{MetalRuntime, SharedMetalContext, SystemMetalDriver},
        session::DeviceRegistry,
    };
    use radix::module::driver::{
        SectionFormat, SectionStream, normalize_section_text, split_frontmatter,
    };
    use radix::program::mir::DeviceSelection;
    use radix_mir_values::kernel_dispatch::KernelDispatcher;
    use std::{
        fs,
        io::{BufRead, Read, Seek, SeekFrom, Write},
        os::fd::{AsRawFd, FromRawFd},
        path::Path,
        sync::{
            Arc,
            atomic::{AtomicU64, Ordering},
        },
        time::Instant,
    };

    fn state(context: &SharedMetalContext, retained: u64) -> WorkerResourceState {
        let (pipeline_cache_id, cached_pipelines, pipeline_cache_hits) = context.cache_snapshot();
        // One context and one cache exist for the lifetime of each worker process.
        let worker_id = u64::from(std::process::id());
        WorkerResourceState {
            context_id: worker_id,
            pipeline_cache_id: pipeline_cache_id ^ worker_id.rotate_left(32),
            cached_pipelines,
            pipeline_cache_hits,
            retained_case_buffers: retained,
        }
    }

    fn execute(
        path: &Path,
        reps: usize,
        context: &SharedMetalContext,
        capture: &mut fs::File,
    ) -> Result<CaseExecutionOutput, String> {
        if reps == 0 {
            return Err("reps must be positive".into());
        }
        let started = Instant::now();
        let src = fs::read_to_string(path).map_err(|e| e.to_string())?;
        let split = split_frontmatter(&src).map_err(|e| e.to_string())?;
        let want = split
            .stream_sections()
            .into_iter()
            .find(|s| s.stream == SectionStream::Stdout && s.format == SectionFormat::Text)
            .map(|s| s.content.to_owned())
            .ok_or_else(|| "missing +++ text stdout section".to_owned())?;
        let path = fs::canonicalize(path).map_err(|e| e.to_string())?;
        let cfg =
            package::product_locale_base().with_target(radix::module::codegen::Target::MirClif);
        let cfg = package::KernelPolicy::default().apply(cfg, Some(&path));
        let mut host = radix_mir_values::BufferHost::default();
        let seams = session::device_mir_seams();
        use radix::program::mir::with_interpreted_bound_package_mir_with_timing as bound;
        let result = bound(&cfg, &path, &mut host, &seams, |lowered, v, _, _, _| {
            let interner = v.validation().interner.as_interner().ok_or_else(|| {
                vec![faber_package::package_diagnostic_error(
                    "missing MIR validation interner",
                )]
            })?;
            let peak = Arc::new(AtomicU64::new(0));
            let mut registry = DeviceRegistry::new();
            registry.register(Box::new(
                MetalRuntime::new(SystemMetalDriver::open_shared(context, 0))
                    .with_buffer_peak(peak.clone()),
            ));
            let mut admitted = session::open_device_session(
                &path,
                DeviceSelection::Metal,
                &mut registry,
                session::CpuDeviceShape::default(),
            )?;
            admitted.arm_gpu_timing(true);
            admitted.deterministic_kernels = cfg.deterministic_kernels;
            admitted.providers_none = cfg.providers_none;
            let s = session::session_dispatcher(&path, admitted, lowered, v)?;
            let d = &s.dispatcher;
            d.borrow_mut().set_retain_session(true);
            let mut symbols = faber_package::faber_rt_clif::runtime_symbols();
            symbols.extend(bridge::bridge_symbols());
            let route = radix_mir_clif::capability::DeviceRoute {
                dispatch_targets: d.borrow().dispatch_targets().into_iter().collect(),
                declined: d.borrow().declined().into_iter().collect(),
                prelaunch_checks: d.borrow().prelaunch_checks_map().into_iter().collect(),
                counted_functions: Default::default(),
            };
            let program = match radix_mir_clif::emit_jit_with_device(v, interner, &symbols, &route)
            {
                Ok(program) => program,
                Err(e) => {
                    d.borrow_mut().set_retain_session(false);
                    let teardown = d.borrow_mut().finish();
                    let retained = d.borrow().runtime_stats().live_buffers;
                    let released = d.borrow().session_is_closed();
                    return Ok(Ok(CaseExecutionOutput {
                        verdict: CaseVerdict::Fail,
                        actual_device: DevicePlacement::None,
                        launch: LaunchReceipt::default(),
                        peak_case_buffers: peak.load(Ordering::Relaxed),
                        retained_buffers_after: retained,
                        session_released: released,
                        detail: Some(format!("JIT {e:?}; teardown: {teardown:?}")),
                    }));
                }
            };
            let mut launch = LaunchReceipt {
                prepare_us: started.elapsed().as_micros().try_into().unwrap_or(u64::MAX),
                session_open_during_run: true,
                ..LaunchReceipt::default()
            };
            let mut detail = None;
            let mut previous_gpu = 0;
            let mut previous_submits = 0;
            for i in 0..reps {
                if let Err(e) = std::io::stdout()
                    .flush()
                    .and_then(|_| capture.set_len(0))
                    .and_then(|_| capture.seek(SeekFrom::Start(0)).map(|_| ()))
                {
                    detail = Some(format!("capture: {e}"));
                    break;
                }
                let now = Instant::now();
                let specs = package::host_bridge::build_dispatch_value_specs(
                    v,
                    interner,
                    &route.dispatch_targets,
                );
                bridge::device_test_hooks::install_resident_probe(&s, &path, specs);
                // SAFETY: the JIT image and matching bridge remain live until the call returns.
                let code = objc::rc::autoreleasepool(|| unsafe {
                    faber_package::faber_rt_clif::run_program_with_capability_provider(
                        vec![],
                        None,
                        s.capability_provider.clone(),
                        program.incipit(),
                    )
                });
                bridge::teardown_device_bridge();
                let elapsed = u64::try_from(now.elapsed().as_micros()).unwrap_or(u64::MAX);
                if i == 0 {
                    launch.first_run_us = elapsed;
                } else {
                    launch.warm_runs_us = launch.warm_runs_us.saturating_add(elapsed);
                }
                if let Err(e) = std::io::stdout().flush() {
                    detail = Some(format!("capture flush: {e}"));
                    break;
                }
                let limit = super::super::metal_process::CAPTURE_LIMIT;
                match capture.metadata() {
                    Ok(metadata) if metadata.len() >= limit => {
                        detail = Some(format!("capture reached {limit}-byte limit"));
                        break;
                    }
                    Err(e) => {
                        detail = Some(format!("capture metadata: {e}"));
                        break;
                    }
                    _ => {}
                }
                let mut output = String::new();
                if let Err(e) = capture
                    .seek(SeekFrom::Start(0))
                    .and_then(|_| (&mut *capture).take(limit).read_to_string(&mut output))
                {
                    detail = Some(format!("capture: {e}"));
                    break;
                }
                let stats = d.borrow().runtime_stats();
                launch.session_open_during_run &= !d.borrow().session_is_closed();
                if code != 0 || normalize_section_text(&want) != normalize_section_text(&output) {
                    detail = Some(format!("attempt={i} status={code}; stdout did not match"));
                    break;
                }
                if stats.cpu_launch_count != 0 {
                    detail = Some(format!("attempt={i} used CPU fallback"));
                    break;
                }
                if i > 0
                    && (stats.gpu_launch_count <= previous_gpu
                        || stats.command_submit_count <= previous_submits)
                {
                    detail = Some(format!("attempt={i} did not submit GPU work"));
                    break;
                }
                previous_gpu = stats.gpu_launch_count;
                previous_submits = stats.command_submit_count;
            }
            let stats = d.borrow().runtime_stats();
            launch.gpu_launch_count = stats.gpu_launch_count;
            launch.cpu_launch_count = stats.cpu_launch_count;
            launch.command_submit_count = stats.command_submit_count;
            launch.timed_launch_count = stats.timed_launch_count;
            launch.gpu_busy_ns = stats.gpu_busy_ns;
            d.borrow_mut().set_retain_session(false);
            if let Err(e) = d.borrow_mut().finish() {
                detail = Some(format!("session teardown: {e:?}"));
            }
            let retained = d.borrow().runtime_stats().live_buffers;
            let session_released = d.borrow().session_is_closed();
            let actual_device = if launch.cpu_launch_count > 0 {
                DevicePlacement::Cpu
            } else {
                DevicePlacement::Metal
            };
            let verdict = classify_metal_verdict(
                detail.is_none() && retained == 0 && session_released,
                &DevicePlacement::Metal,
                &actual_device,
                &launch,
            );
            Ok(Ok(CaseExecutionOutput {
                verdict,
                actual_device,
                launch,
                peak_case_buffers: peak.load(Ordering::Relaxed),
                retained_buffers_after: retained,
                session_released,
                detail,
            }))
        });
        result.map_err(|ds| radix::module::diagnostics::render_expanded_diagnostics(&ds))?
    }

    pub(crate) fn run() -> Result<(), String> {
        package::register_clif_runtime();
        let info = faber_device_runtime::radix_device_metal::system_devices()
            .into_iter()
            .next()
            .ok_or("no Metal device available")?;
        let context = SharedMetalContext::open_for_partitions(info.registry_id, 1)
            .map_err(|e| e.to_string())?;
        let mut capture = tempfile::tempfile().map_err(|e| e.to_string())?;
        std::io::stdout().flush().map_err(|e| e.to_string())?;
        // SAFETY: dup returns a new descriptor and dup2 replaces only this process's stdout.
        let mut control = unsafe {
            let fd = libc::dup(1);
            if fd < 0 {
                return Err(std::io::Error::last_os_error().to_string());
            }
            fs::File::from_raw_fd(fd)
        };
        if unsafe { libc::dup2(capture.as_raw_fd(), 1) } < 0 {
            return Err(std::io::Error::last_os_error().to_string());
        }
        serde_json::to_writer(&mut control, &state(&context, 0)).map_err(|e| e.to_string())?;
        control
            .write_all(b"\n")
            .and_then(|_| control.flush())
            .map_err(|e| e.to_string())?;
        for line in std::io::stdin().lock().lines() {
            let request: MetalWorkerRequest =
                serde_json::from_str(&line.map_err(|e| e.to_string())?)
                    .map_err(|e| e.to_string())?;
            let path = fs::canonicalize(&request.path).map_err(|e| e.to_string())?;
            let previous_dir = std::env::current_dir().map_err(|e| e.to_string())?;
            let case_dir = tempfile::tempdir().map_err(|e| e.to_string())?;
            std::env::set_current_dir(case_dir.path()).map_err(|e| e.to_string())?;
            let output =
                objc::rc::autoreleasepool(|| execute(&path, request.reps, &context, &mut capture));
            std::env::set_current_dir(previous_dir).map_err(|e| e.to_string())?;
            let output = output?;
            let response = MetalWorkerResponse {
                state: state(&context, output.retained_buffers_after),
                output,
            };
            serde_json::to_writer(&mut control, &response).map_err(|e| e.to_string())?;
            control
                .write_all(b"\n")
                .and_then(|_| control.flush())
                .map_err(|e| e.to_string())?;
        }
        Ok(())
    }
}

#[cfg(all(target_os = "macos", feature = "run", feature = "device-runtime"))]
pub(crate) use platform::run;
