//! Trusted single-file console programs only. Single-threaded resident compiler
//! processes fork isolated backend jobs while the borrowed IR is still live.
#[path = "../image.rs"]
mod image;
#[path = "../snapshot.rs"]
mod snapshot;
use faber_cli::package;
use faber_emitter_api::{EmitterRequest, InProcessEmitter};
use radix::module::semantic::view_qualification::ViewRequirements;
use radix::module::{
    codegen::{input::CodegenAnalysis, Target},
    driver::{normalize_section_text, split_frontmatter, SectionFormat, SectionStream},
};
use radix::program::{analyze, qualify};
use std::{
    fs,
    io::{Read, Write},
    os::fd::AsRawFd,
    os::unix::net::UnixStream,
    path::{Path, PathBuf},
    process::Command,
    time::{Duration, Instant},
};

type Result<T> = std::result::Result<T, String>;
type Prepared = Box<dyn FnOnce() -> Result<i32>>;
struct Job {
    pid: i32,
    name: &'static str,
    start: Instant,
    gate: UnixStream,
    peak: u64,
}
struct Case {
    dir: PathBuf,
    worker: PathBuf,
    jobs: Vec<Job>,
    deadline: Duration,
}
fn diag(ds: Vec<radix::module::Diagnostic>) -> String {
    if std::env::var_os("FOUR_TRACE").is_some() {
        for d in &ds {
            eprintln!("{:?}", d);
        }
    }
    radix::module::diagnostics::render_expanded_diagnostics(&ds)
}
fn stage(base: &Path, phase: &str) {
    fs::write(base.with_extension("phase"), phase).unwrap()
}
// Sampling bounds resident memory growth without a limit on mapped JIT libraries.
fn task(pid: i32) -> Option<libc::proc_taskinfo> {
    let mut info = std::mem::MaybeUninit::<libc::proc_taskinfo>::uninit();
    let bytes = std::mem::size_of::<libc::proc_taskinfo>() as i32;
    // SAFETY: the OS initializes the buffer only on a full-size return.
    let got = unsafe {
        libc::proc_pidinfo(
            pid,
            libc::PROC_PIDTASKINFO,
            0,
            info.as_mut_ptr().cast(),
            bytes,
        )
    };
    (got == bytes).then(|| unsafe { info.assume_init() })
}
impl Case {
    fn launch(&mut self, name: &'static str, run: impl FnOnce(&Path, &Path) -> Result<Prepared>) {
        let base = self.dir.join(name);
        let out = fs::File::create(base.with_extension("out")).unwrap();
        let err = fs::File::create(base.with_extension("err")).unwrap();
        let start = Instant::now();
        let (gate, mut ready) = UnixStream::pair().unwrap();
        assert_eq!(task(std::process::id() as i32).unwrap().pti_threadnum, 1);
        // SAFETY: only the single-threaded coordinator forks. Children have
        // independent copies of compiler state and exit without unwinding the parent.
        let pid = unsafe { libc::fork() };
        assert!(pid >= 0);
        if pid == 0 {
            drop(gate);
            unsafe {
                if libc::setpgid(0, 0) != 0
                    || libc::dup2(out.as_raw_fd(), 1) < 0
                    || libc::dup2(err.as_raw_fd(), 2) < 0
                {
                    libc::_exit(125)
                }
            }
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let tmp = base.with_extension("tmp");
                fs::create_dir(&tmp).unwrap();
                std::env::set_var("TMPDIR", fs::canonicalize(tmp).unwrap());
                let (result, counts) =
                    analyze::phase_counts::measure(|| run(&base, &self.worker.join(name)));
                if counts.modules_analyzed != 0 {
                    stage(&base, "reanalysis");
                    return Err(format!("{counts:?}"));
                }
                fs::write(
                    base.with_extension("frontends"),
                    counts.modules_analyzed.to_string(),
                )
                .unwrap();
                let execute = result?;
                // Runtime code only starts when the parent is ready to monitor it.
                let mut go = [0];
                ready.read_exact(&mut go).map_err(|e| e.to_string())?;
                let limit = libc::rlimit {
                    rlim_cur: 4 << 20,
                    rlim_max: 4 << 20,
                };
                assert_eq!(unsafe { libc::setrlimit(libc::RLIMIT_FSIZE, &limit) }, 0);
                stage(&base, "run");
                execute()
            }));
            let status = match r {
                Ok(Ok(code)) => code,
                Ok(Err(msg)) => {
                    eprintln!("{msg}");
                    1
                }
                Err(_) => {
                    stage(&base, "panic");
                    2
                }
            };
            let _ = std::io::stdout().flush();
            let _ = std::io::stderr().flush();
            unsafe { libc::_exit(status) }
        }
        self.jobs.push(Job {
            pid,
            name,
            start,
            gate,
            peak: 0,
        });
    }
    fn finish(&mut self, want: &str) -> [String; 4] {
        let mut result = std::array::from_fn(|_| "unavailable".to_owned());
        for job in &mut self.jobs {
            let _ = job.gate.write_all(&[1]);
        }
        while !self.jobs.is_empty() {
            for i in (0..self.jobs.len()).rev() {
                let j = &mut self.jobs[i];
                let base = self.dir.join(j.name);
                let mut status = 0;
                let done = unsafe { libc::waitpid(j.pid, &mut status, libc::WNOHANG) };
                if done < 0
                    && std::io::Error::last_os_error().kind() == std::io::ErrorKind::Interrupted
                {
                    continue;
                }
                if done == 0 {
                    if let Some(info) = task(j.pid) {
                        j.peak = j.peak.max(info.pti_resident_size);
                    }
                }
                let over = done == 0 && j.peak > 512 * 1024 * 1024;
                let timed = done == 0 && j.start.elapsed() > self.deadline;
                if done == 0 && !timed && !over {
                    continue;
                }
                if timed || over {
                    unsafe {
                        libc::kill(-j.pid, libc::SIGKILL);
                        libc::kill(j.pid, libc::SIGKILL);
                        assert_eq!(libc::waitpid(j.pid, &mut status, 0), j.pid);
                    }
                } else {
                    assert_eq!(done, j.pid)
                }
                let phase = fs::read_to_string(base.with_extension("phase"))
                    .unwrap_or_else(|_| "setup".into());
                fs::write(base.with_extension("peak"), j.peak.to_string()).unwrap();
                let verdict = if over {
                    format!("{phase}-rss")
                } else if timed {
                    format!("{phase}-timeout")
                } else if !libc::WIFEXITED(status) {
                    format!("{phase}-signal{}", libc::WTERMSIG(status))
                } else if phase != "run" {
                    phase
                } else if libc::WEXITSTATUS(status) != 0 {
                    format!("exit{}", libc::WEXITSTATUS(status))
                } else if fs::read_to_string(base.with_extension("out"))
                    .is_ok_and(|s| normalize_section_text(&s) == want)
                {
                    "pass".into()
                } else {
                    "wrong".into()
                };
                let k = ["isa", "clif", "c", "go"]
                    .iter()
                    .position(|n| *n == j.name)
                    .unwrap();
                result[k] = verdict;
                self.jobs.swap_remove(i);
            }
            if !self.jobs.is_empty() {
                std::thread::sleep(Duration::from_millis(1))
            }
        }
        result
    }
}
fn build(cmd: &mut Command) -> Result<()> {
    let o = cmd.output().map_err(|e| e.to_string())?;
    if o.status.success() {
        return Ok(());
    }
    Err(format!(
        "{} {} {}",
        o.status,
        String::from_utf8_lossy(&o.stdout),
        String::from_utf8_lossy(&o.stderr)
    ))
}
fn external(base: &Path, exe: &Path, lang: &str, bytes: &[u8]) -> Result<Prepared> {
    let src = base.with_extension(format!("src.{lang}"));
    fs::write(&src, bytes).unwrap();
    stage(base, "build");
    if lang == "c" {
        build(
            Command::new("clang")
                .args(["-O0", "-pthread", "-I"])
                .arg(fs::canonicalize("emitters-rs/c/runtime/c").unwrap())
                .args(["-include-pch", "target/four/faber.pch"])
                .arg(src)
                .args(["-lm", "-o"])
                .arg(exe),
        )?;
    } else {
        let dir = fs::read_to_string("target/four/gotools").unwrap();
        let obj = exe.with_extension("a");
        build(
            Command::new(Path::new(dir.trim()).join("compile"))
                .args([
                    "-lang=go1.22",
                    "-p",
                    "main",
                    "-importcfg",
                    "target/four/imports",
                    "-o",
                ])
                .arg(&obj)
                .arg(src),
        )?;
        stage(base, "link");
        build(
            Command::new(Path::new(dir.trim()).join("link"))
                .args(["-s", "-w", "-importcfg", "target/four/imports", "-o"])
                .arg(exe)
                .arg(obj),
        )?;
    }
    use std::os::unix::process::CommandExt;
    let exe = exe.to_owned();
    Ok(Box::new(move || Err(Command::new(exe).exec().to_string())))
}
fn qualify_views(views: &ViewRequirements, target: Target) -> Result<()> {
    let errors = views.refusals(target);
    if errors.is_empty() {
        return Ok(());
    }
    Err(errors
        .iter()
        .map(|(id, span)| format!("{} {} {span:?}", target.as_str(), id.code()))
        .collect::<Vec<_>>()
        .join("\n"))
}
fn one(case: &mut Case, path: &str, mode: &str, saved: &Path, source: &str) -> Result<()> {
    let replay = matches!(mode, "compact" | "bfab");
    let p = if replay {
        fs::canonicalize(&case.dir).unwrap().join("main.fab")
    } else {
        fs::canonicalize(path).unwrap()
    };
    let target = if std::env::var("FOUR_NATIVE").as_deref() == Ok("1") {
        Target::MirClif
    } else {
        Target::HirFhir
    };
    let cfg = package::product_locale_base().with_target(target);
    let mut cfg = package::KernelPolicy::default().apply(cfg, Some(&p));
    let (mut graph, cache, views) = if replay {
        let (graph, views) =
            snapshot::load(saved, path, p.clone(), mode, &case.dir.join("read.tsv"))?;
        (graph, None, views)
    } else {
        let views = ViewRequirements::default();
        if target == Target::HirFhir {
            cfg.entry_views = Some((p.clone(), views.clone()));
        }
        let (graph, cache) = analyze::analyze_package_retaining_library_cache(
            &cfg,
            &p,
            &package::faber_analysis_seams(),
        )
        .map_err(diag)?;
        if graph.nodes.len() != 1 || graph.spec.manifest_backed {
            return Err("requires one standalone source".into());
        }
        cfg.entry_views = None;
        if mode == "save" {
            snapshot::save(saved, path, source, &graph, &views)?;
            return Ok(());
        }
        if matches!(mode, "carried" | "artifact") {
            let mut node = graph.nodes.into_values().next().unwrap();
            if mode == "carried" && std::env::var_os("FOUR_DROP_RANGES").is_some() {
                node.analysis.shape_obligations.exact_host_exprs.clear();
            }
            if mode == "artifact" {
                let mut artifact = radix::module::hir::serialize::from_analyzed(
                    &node.analysis,
                    &handroll::sha256_hex(source.as_bytes()),
                    path,
                );
                artifact.analysis_stamp = 0;
                let mut rebuilt =
                    radix::module::hir::artifact::load_package_unit_artifact(artifact)
                        .map_err(|e| format!("{e:?}"))?;
                rebuilt.types.scaled_contractions = node.analysis.types.scaled_contractions;
                rebuilt.types.tensor_permutations = node.analysis.types.tensor_permutations;
                if std::env::var_os("FOUR_RESTORE_RANGES").is_some() {
                    rebuilt.shape_obligations.exact_host_exprs =
                        node.analysis.shape_obligations.exact_host_exprs;
                }
                node.analysis = rebuilt;
            }
            let reader = node
                .locale_pack
                .or(graph.locale_pack)
                .ok_or("missing reader")?;
            let mut linked =
                snapshot::standalone(p.clone(), node.module_segments, reader, node.analysis);
            analyze::link_snapshot_entry(&mut linked).map_err(diag)?;
            (linked, None, views)
        } else {
            (graph, Some(cache), views)
        }
    };
    qualify::evaluate_emitter_initializers(&mut graph, &cfg).map_err(diag)?;
    let entry = graph.entry.as_ref().ok_or("missing entry")?;
    let unit = &graph.nodes[entry].analysis;
    if std::env::var_os("FOUR_TRACE").is_some() {
        eprintln!(
            "expression ranges={} local ranges={}",
            unit.shape_obligations.exact_host_exprs.len(),
            unit.shape_obligations.exact_host_locals.len()
        );
        fs::write(case.dir.join("entry.hir"), format!("{:#?}", unit.hir)).unwrap();
        fs::write(
            case.dir.join("entry.types"),
            format!("{:#?}", unit.types.snapshot()),
        )
        .unwrap();
    }
    for (name, target, plugin, widen) in [
        (
            "c",
            Target::HirC,
            &faber_emit_c::PLUGIN as &dyn InProcessEmitter,
            true,
        ),
        (
            "go",
            Target::HirGo,
            &faber_emit_go::PLUGIN as &dyn InProcessEmitter,
            false,
        ),
    ] {
        case.launch(name, |base, exe| {
            stage(base, "qualify");
            qualify_views(&views, target)?;
            stage(base, "hir");
            analyze::preflight_external_emitter(&graph, name, &format!("faber-emit-{name}"))
                .map_err(|d| diag(vec![d]))?;
            unit.reject_rational_route(name, false)
                .map_err(|e| format!("{e:?}"))?;
            let hir =
                radix::services::prepare_portable_hir_package_artifact(path, unit, &cfg, widen)
                    .map_err(diag)?;
            stage(base, "emit");
            let result = plugin
                .execute(EmitterRequest::emit_sealed_ir(&hir))
                .map_err(|e| String::from_utf8_lossy(&e.to_stderr_bytes()).into_owned())?;
            external(base, exe, name, &result.bytes)
        });
    }
    qualify_views(&views, Target::MirClif)?;
    let mut native = cfg.with_target(Target::MirClif);
    if let Some(reader) = graph.nodes[entry]
        .locale_pack
        .clone()
        .or_else(|| graph.locale_pack.clone())
    {
        native = native.with_resolved_locale_pack(reader);
    }
    qualify::qualify_program(&mut graph, &native).map_err(diag)?;
    if std::env::var_os("FOUR_TRACE").is_some() {
        let unit = &graph.nodes[graph.entry.as_ref().unwrap()].analysis;
        fs::write(case.dir.join("qualified.hir"), format!("{:#?}", unit.hir)).unwrap();
    }
    let mut seams = package::mir::faber_mir_seams();
    if replay {
        // The writer rejects manifest-backed programs. No source tree is present here.
        seams.device_config_for_input = |_| Ok(Default::default());
    }
    radix::program::mir::with_check_lowered_package_mir_qualified(
        &native,
        graph,
        cache,
        &seams,
        |lowered| {
            let v = &lowered.validated;
            case.launch("isa", |base, _| {
                stage(base, "lir");
                let prog =
                    radix::services::lower_validated_mir_to_lir_program_with_options(v, None, true)
                        .map_err(|e| e.join(" "))?;
                let mut req = EmitterRequest::emit_sealed_ir(&prog);
                req.options.opt = Some(faber_emitter_api::OptMode::None);
                stage(base, "emit");
                let obj = faber_gen_isa::PLUGIN
                    .execute(req)
                    .map_err(|e| String::from_utf8_lossy(&e.to_stderr_bytes()).into_owned())?;
                stage(base, "load");
                let entry = image::load(
                    &obj.bytes,
                    &faber_rt_clif::runtime_symbols().into_iter().collect(),
                )?;
                // SAFETY: the loader keeps this trusted image mapped for the process lifetime.
                Ok(Box::new(move || {
                    Ok(unsafe { faber_rt_clif::run_program(vec![], entry) })
                }))
            });
            case.launch("clif", |base, _| {
                stage(base, "jit");
                use package::host_bridge as bridge;
                let interner = v.validation().interner.as_interner().unwrap();
                let mut symbols = faber_rt_clif::runtime_symbols();
                if std::env::var_os("FOUR_TRACE").is_some() {
                    fs::write(base.with_extension("mir"), format!("{:#?}", v.program())).unwrap();
                    fs::write(
                        base.with_extension("types"),
                        format!("{:#?}", v.validation().types.as_table().snapshot()),
                    )
                    .unwrap();
                    for func in &v.program().functions {
                        eprintln!(
                            "{} {:?} {:?} {:?}",
                            func.id.0,
                            func.name.map(|n| interner.resolve(n)),
                            func.source,
                            func.shader_stage
                        );
                    }
                    eprintln!(
                        "kernel={} tensor={} functions={}",
                        bridge::has_reachable_kernels(v, lowered),
                        bridge::has_host_tensors(v),
                        v.program().functions.len()
                    );
                }
                let program = if bridge::has_reachable_kernels(v, lowered) {
                    use faber_cli::device_cli::{clif_device as device, mir_session as session};
                    let cpu = device::open_case_cpu_session(
                        &p,
                        std::num::NonZeroU32::new(1),
                        std::num::NonZeroU32::MIN,
                        false,
                        false,
                    )?;
                    let s = session::session_dispatcher(&p, cpu, lowered, v).map_err(diag)?;
                    let d = &s.dispatcher;
                    let route = radix_mir_clif::capability::DeviceRoute {
                        dispatch_targets: d.borrow().dispatch_targets().into_iter().collect(),
                        declined: d.borrow().declined().into_iter().collect(),
                        prelaunch_checks: d.borrow().prelaunch_checks_map().into_iter().collect(),
                        counted_functions: Default::default(),
                    };
                    symbols.extend(device::bridge_symbols());
                    let specs =
                        bridge::build_dispatch_value_specs(v, interner, &route.dispatch_targets);
                    device::device_test_hooks::install_resident_probe(&s, &p, specs);
                    radix_mir_clif::emit_jit_with_device(v, interner, &symbols, &route)
                } else if bridge::has_host_tensors(v) {
                    symbols.extend(bridge::host_tensor_bridge_symbols());
                    bridge::install_host_tensors_with_record_specs(
                        v,
                        interner,
                        vec![],
                        p.clone(),
                        package::FailureRendering {
                            mode: radix::services::DiagnosticMode::Normal,
                            pack: None,
                        },
                    );
                    radix_mir_clif::emit_jit_with_device(v, interner, &symbols, &Default::default())
                } else {
                    radix_mir_clif::emit_jit(v, interner, &symbols)
                }
                .map_err(|e| format!("{e:?}"))?;
                // SAFETY: the validated JIT image outlives this invocation.
                Ok(Box::new(move || {
                    Ok(unsafe { faber_rt_clif::run_program(vec![], program.incipit()) })
                }))
            });
        },
    )
    .map_err(diag)
}
fn main() {
    let args: Vec<_> = std::env::args().collect();
    let root = Path::new(&args[1]);
    let mode = std::env::var("FOUR_MODE").unwrap_or_else(|_| "memory".into());
    assert!(matches!(
        mode.as_str(),
        "memory" | "carried" | "artifact" | "save" | "compact" | "bfab"
    ));
    let replay = matches!(mode.as_str(), "compact" | "bfab");
    let snapshots = std::env::var_os("FOUR_SNAPSHOTS").map(PathBuf::from);
    let deadline = Duration::from_millis(
        std::env::var("FOUR_TIMEOUT_MS").map_or(15000, |s| s.parse().expect("integer timeout")),
    );
    assert!(!deadline.is_zero());
    let worker = root.join(format!("worker-{}", std::process::id()));
    fs::create_dir(&worker).unwrap();
    package::register_clif_runtime();
    for line in fs::read_to_string(&args[2])
        .unwrap()
        .lines()
        .filter(|l| !l.is_empty())
    {
        let (id, path) = line.split_once('\t').unwrap();
        let t = Instant::now();
        let dir = root.join(id);
        fs::create_dir(&dir).unwrap();
        let saved = if replay {
            snapshots.as_ref().expect("FOUR_SNAPSHOTS").join(id)
        } else {
            dir.clone()
        };
        let src = if replay {
            String::new()
        } else {
            fs::read_to_string(path).unwrap()
        };
        let want = if replay {
            fs::read_to_string(saved.join("oracle")).unwrap()
        } else {
            let split = split_frontmatter(&src).unwrap();
            let text = split
                .stream_sections()
                .into_iter()
                .find(|s| s.stream == SectionStream::Stdout && s.format == SectionFormat::Text)
                .map(|s| s.content)
                .expect("missing +++ text stdout section");
            normalize_section_text(text)
        };
        if mode == "save" {
            fs::write(saved.join("oracle"), &want).unwrap();
        }
        let mut case = Case {
            dir,
            worker: worker.clone(),
            jobs: vec![],
            deadline,
        };
        let (result, counts) = analyze::phase_counts::measure(|| {
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                one(&mut case, path, &mode, &saved, &src)
            }))
        });
        let prep = t.elapsed();
        if !matches!(result, Ok(Ok(()))) {
            fs::write(case.dir.join("prepare.err"), format!("{result:?}")).unwrap()
        }
        let branches = case.jobs.len();
        let statuses = case.finish(&want);
        println!(
            "{id}\t{path}\t{}\t{}\t{branches}\t{}\t{}\t{}",
            counts.modules_analyzed,
            counts.library_interfaces_analyzed,
            statuses.join("\t"),
            prep.as_micros(),
            t.elapsed().as_micros()
        );
    }
}
