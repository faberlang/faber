// Trusted short, zero-argument corpus programs. No fork after Metal initialization.
use faber_cli::{
    device_cli::{clif_device as bridge, mir_session as session},
    package,
};
use faber_device_runtime::session::DeviceRegistry;
use radix::module::driver::{
    normalize_section_text, split_frontmatter, SectionFormat, SectionStream,
};
use radix::program::mir::DeviceSelection;
use radix_device_metal::{MetalRuntime, SharedMetalContext, SystemMetalDriver};
use std::{
    fs,
    io::{BufRead, ErrorKind, Read, Write},
    os::{
        fd::{AsRawFd, FromRawFd},
        unix::net::UnixStream,
    },
    path::Path,
    time::Instant,
};

// Write each diagnostic in one operation when workers share a redirected log.
macro_rules! receipt {
    ($($arg:tt)*) => {{
        let mut line = format!($($arg)*);
        line.push(char::from(10));
        std::io::stderr().write_all(line.as_bytes()).unwrap();
    }};
}

fn drain_stream(capture: &mut UnixStream) -> String {
    let mut bytes = Vec::new();
    let mut chunk = [0_u8; 8192];
    loop {
        match capture.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => bytes.extend_from_slice(&chunk[..n]),
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) if e.kind() == ErrorKind::WouldBlock => break,
            Err(_) => break,
        }
    }
    String::from_utf8_lossy(&bytes).into_owned()
}

fn run(
    p: &Path,
    context: &SharedMetalContext,
    slot: usize,
    reps: usize,
    capture: &mut UnixStream,
) -> Result<(), String> {
    let started = Instant::now();
    let src = fs::read_to_string(p).map_err(|e| e.to_string())?;
    let split = split_frontmatter(&src).map_err(|e| e.to_string())?;
    let want = split
        .stream_sections()
        .into_iter()
        .find(|s| s.stream == SectionStream::Stdout && s.format == SectionFormat::Text)
        .map(|s| s.content.to_owned())
        .ok_or_else(|| "missing +++ text stdout section".to_owned())?;
    let path = fs::canonicalize(p).map_err(|e| e.to_string())?;
    let cfg = package::product_locale_base().with_target(radix::module::codegen::Target::MirClif);
    let cfg = package::KernelPolicy::default().apply(cfg, Some(&path));
    let mut host = radix_mir_values::BufferHost::default();
    use radix::program::mir::with_interpreted_bound_package_mir_with_timing as bound;
    let seams = session::device_mir_seams();
    let result = bound(&cfg, &path, &mut host, &seams, |lowered, v, _, _, _| {
        let interner = v.validation().interner.as_interner().unwrap();
        let mut registry = DeviceRegistry::new();
        registry.register(Box::new(MetalRuntime::new(SystemMetalDriver::open_shared(
            context, slot,
        ))));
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
        let mut symbols = faber_rt_clif::runtime_symbols();
        symbols.extend(bridge::bridge_symbols());
        let route = radix_mir_clif::capability::DeviceRoute {
            dispatch_targets: d.borrow().dispatch_targets().into_iter().collect(),
            declined: d.borrow().declined().into_iter().collect(),
            prelaunch_checks: d.borrow().prelaunch_checks_map().into_iter().collect(),
            counted_functions: Default::default(),
        };
        let program = match radix_mir_clif::emit_jit_with_device(v, interner, &symbols, &route) {
            Ok(prog) => prog,
            Err(e) => return Ok(Err(format!("JIT {e:?}"))),
        };
        let prepared = started.elapsed();
        let mut cold = 0;
        let mut warm = 0;
        let mut before = d.borrow().runtime_stats();
        let mut initial_buffers = 0;
        for i in 0..reps {
            let _ = std::io::stdout().flush();
            let _ = drain_stream(capture);
            let t = Instant::now();
            let specs = package::host_bridge::build_dispatch_value_specs(
                v,
                interner,
                &route.dispatch_targets,
            );
            bridge::device_test_hooks::install_resident_probe(&s, &path, specs);
            // SAFETY: the JIT image and matching host bridge stay live until the call returns.
            let code = objc::rc::autoreleasepool(|| unsafe {
                faber_rt_clif::run_program(vec![], program.incipit())
            });
            bridge::teardown_device_bridge();
            let _ = std::io::stdout().flush();
            let us = t.elapsed().as_micros();
            if i == 0 {
                cold = us;
            } else {
                warm += us;
            }
            let out = drain_stream(capture);
            let stats = d.borrow().runtime_stats();
            if code != 0 || normalize_section_text(&want) != normalize_section_text(&out) {
                return Ok(Err(format!(
                    "attempt={i} status={code} got={out:?} expected={want:?}"
                )));
            }
            if stats.cpu_launch_count != 0
                || stats.gpu_launch_count <= before.gpu_launch_count
                || stats.command_submit_count <= before.command_submit_count
                || d.borrow().session_is_closed()
            {
                return Ok(Err(format!(
                    "attempt={i} missing live GPU submission (gpu={}, cpu={}, submits={})",
                    stats.gpu_launch_count, stats.cpu_launch_count, stats.command_submit_count
                )));
            }
            if i == 0 {
                initial_buffers = stats.live_buffers;
            }
            before = stats;
        }
        receipt!(
            "PASS {} prepare_us={} first_us={cold} warm_us={warm} gpu={} cpu={} submits={} timed={} busy_ns={} buffers={initial_buffers}->{}",
            p.display(),
            prepared.as_micros(),
            before.gpu_launch_count,
            before.cpu_launch_count,
            before.command_submit_count,
            before.timed_launch_count,
            before.gpu_busy_ns,
            before.live_buffers
        );
        Ok(Ok(()))
    });
    result.map_err(|ds| radix::module::diagnostics::render_expanded_diagnostics(&ds))?
}

fn main() {
    let args: Vec<_> = std::env::args().collect();
    let reps: usize = args[1].parse().unwrap();
    assert!(reps > 0);
    let list = fs::read_to_string(&args[2]).unwrap();
    let files: Vec<_> = list.lines().filter(|l| !l.is_empty()).collect();
    assert!(!files.is_empty());
    assert_eq!(
        files.iter().collect::<std::collections::HashSet<_>>().len(),
        files.len()
    );
    let start = Instant::now();
    faber_emitter_api::register(&faber_emit_metal::PLUGIN);
    package::register_clif_runtime();
    let info = radix_device_metal::system_devices()
        .into_iter()
        .next()
        .unwrap();
    let worker = args.get(3).is_some_and(|v| v == "--worker");
    let partitions = if worker { 1 } else { files.len() as u32 };
    let ctx = SharedMetalContext::open_for_partitions(info.registry_id, partitions).unwrap();
    receipt!(
        "METAL {} pid={} cases={} reps={reps}",
        info.name,
        std::process::id(),
        files.len()
    );
    let (mut cap, send) = UnixStream::pair().unwrap();
    cap.set_nonblocking(true).unwrap();
    std::io::stdout().flush().unwrap();
    // Keep the control pipe separate from captured program output.
    let mut replies = worker.then(|| {
        // SAFETY: dup returns a fresh descriptor owned by the file.
        let fd = unsafe { libc::dup(1) };
        assert!(fd >= 0);
        unsafe { fs::File::from_raw_fd(fd) }
    });
    unsafe {
        assert_eq!(libc::dup2(send.as_raw_fd(), 1), 1);
    }
    let mut execute = |index: usize| {
        let p = files[index];
        let slot = if worker { 0 } else { index };
        receipt!("BEGIN {p}");
        if let Err(e) = objc::rc::autoreleasepool(|| run(Path::new(p), &ctx, slot, reps, &mut cap))
        {
            receipt!("FAIL {p}: {e}");
            return true;
        }
        false
    };
    if let Some(pipe) = &mut replies {
        for line in std::io::stdin().lock().lines() {
            let failed = execute(line.unwrap().parse().unwrap());
            pipe.write_all(&[u8::from(failed)]).unwrap();
        }
        let mut usage = std::mem::MaybeUninit::uninit();
        // SAFETY: a successful getrusage initializes the entire result.
        if unsafe { libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr()) } == 0 {
            receipt!(
                "PEAK {} {}",
                std::process::id(),
                unsafe { usage.assume_init() }.ru_maxrss
            );
        }
        return;
    }
    let failures = (0..files.len()).filter(|&i| execute(i)).count();
    receipt!(
        "END cases={} failures={failures} elapsed={:?}",
        files.len(),
        start.elapsed()
    );
    if failures > 0 {
        std::process::exit(1)
    }
}
