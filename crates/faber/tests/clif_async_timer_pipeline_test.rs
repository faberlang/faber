#![cfg(feature = "mir-clif")]

#[test]
fn await_spike_emits_async_timer_marker() {
    use radix::module::codegen::Target;
    use radix::module::driver::Config;

    let path =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/sermo-spike/await.fab");
    let config = Config::default()
        .with_dev_locale_root()
        .with_target(Target::MirClif);
    faber_cli::package::with_interpreted_lowered_package_mir(&config, &path, |lowered| {
        let object = radix_mir_clif::emit_object(&lowered.validated, &lowered.interner)
            .expect("await spike emits CLIF");
        let marker = b"__faber_clif_v1_async_timer_drain";
        assert!(
            object
                .bytes
                .windows(marker.len())
                .any(|bytes| bytes == marker),
            "the linked async timer must reach the host timer hook"
        );
    })
    .unwrap_or_else(|errors| panic!("await spike lowers: {errors:?}"));
}

#[cfg(any(
    all(unix, any(target_arch = "x86_64", target_arch = "aarch64")),
    all(windows, target_arch = "x86_64")
))]
struct JobEnv {
    arena: *const std::ffi::c_void,
    entry: unsafe extern "C" fn(*const std::ffi::c_void, *mut i64) -> i32,
    result: [i64; 2],
    returned: bool,
}

#[cfg(any(
    all(unix, any(target_arch = "x86_64", target_arch = "aarch64")),
    all(windows, target_arch = "x86_64")
))]
unsafe extern "C" fn run_job(env: *mut std::ffi::c_void) -> i64 {
    let env = unsafe { &mut *env.cast::<JobEnv>() };
    let status = unsafe { (env.entry)(env.arena, env.result.as_mut_ptr()) };
    env.returned = true;
    i64::from(status)
}

#[test]
#[cfg(any(
    all(unix, any(target_arch = "x86_64", target_arch = "aarch64")),
    all(windows, target_arch = "x86_64")
))]
fn await_spike_jobs_park_and_finish_in_deadline_order() {
    use faber_rt_clif::async_timer::{Fiber, TimerJobs};
    use radix::module::{codegen::Target, driver::Config};

    let original = include_str!("../../../tools/sermo-spike/await.fab");
    let source = format!(
        "{original}\nfn slow_probe() async → signed {{ return await job(1, 80) }}\nfn fast_probe() async → signed {{ return await job(2, 1) }}\n"
    );
    let dir = tempfile::tempdir().expect("temporary package");
    let path = dir.path().join("main.fab");
    std::fs::write(&path, source).expect("write fixture");
    let config = Config::default()
        .with_dev_locale_root()
        .with_target(Target::MirClif);
    faber_cli::package::with_interpreted_lowered_package_mir(&config, &path, |lowered| {
        let functions = &lowered.validated.program().functions;
        let image = |name: &str| {
            let id = functions
                .iter()
                .find(|f| f.name.is_some_and(|n| lowered.interner.resolve(n) == name))
                .unwrap_or_else(|| panic!("missing {name}"))
                .id;
            radix_mir_clif::emit_jit_value(
                &lowered.validated,
                &lowered.interner,
                &faber_cli::package::clif_runtime_symbols(),
                id,
            )
            .expect("compile job")
        };
        let slow = image("slow_probe");
        let fast = image("fast_probe");
        unsafe {
            faber_rt_clif::with_run_arena(Vec::new(), |root1| {
                faber_rt_clif::with_run_arena(Vec::new(), |root2| {
                    let mut a = JobEnv {
                        arena: root1,
                        entry: slow.value_entry(),
                        result: [0; 2],
                        returned: false,
                    };
                    let mut b = JobEnv {
                        arena: root2,
                        entry: fast.value_entry(),
                        result: [0; 2],
                        returned: false,
                    };
                    let mut fa = Fiber::new_abandonable(
                        root1.cast(),
                        run_job,
                        std::ptr::from_mut(&mut a).cast(),
                    )
                    .expect("slow fiber");
                    let mut fb = Fiber::new_abandonable(
                        root2.cast(),
                        run_job,
                        std::ptr::from_mut(&mut b).cast(),
                    )
                    .expect("fast fiber");
                    let mut jobs = TimerJobs::new(root1.cast(), 2);
                    let (slow_id, initial) = jobs
                        .submit(Fiber::step, std::ptr::from_mut(&mut fa).cast())
                        .expect("submit slow");
                    assert!(initial.is_none(), "slow timer must park");
                    let (fast_id, initial) = jobs
                        .submit(Fiber::step, std::ptr::from_mut(&mut fb).cast())
                        .expect("submit fast");
                    assert!(initial.is_none(), "fast timer must park");
                    let mut completed = Vec::new();
                    while completed.len() < 2 {
                        if let Some(done) = jobs.next().expect("timer step") {
                            assert_eq!(done.result, Ok(()));
                            completed.push(done.id);
                        }
                    }
                    assert_eq!(completed, [fast_id, slow_id]);
                    assert!(a.returned && b.returned);
                    assert_eq!(a.result[1], 41);
                    assert_eq!(b.result[1], 50);
                });
            });
        }
    })
    .unwrap_or_else(|errors| panic!("await spike lowers: {errors:?}"));
}
