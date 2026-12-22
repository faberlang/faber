//! Exercise generated list-index control flow against the linked runtime in one process.
use radix::module::codegen::Target;
use radix::module::driver::{Config, ModuleCompileRequest, Session, compile};
use radix::module::{ClifEngine, ClifRuntimeTable, Output};
use std::cell::Cell;
use std::process::{Command, Stdio};
use std::sync::{Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

static CONVERSION: OnceLock<usize> = OnceLock::new();
static LIST_GET: OnceLock<usize> = OnceLock::new();
// The failing conversion has completed; the valid execution has completed.
static PHASE: Mutex<(bool, bool)> = Mutex::new((false, false));
static CHANGED: Condvar = Condvar::new();
thread_local! {
    static OVERSIZED: Cell<bool> = const { Cell::new(false) };
    static VALID_READ: Cell<bool> = const { Cell::new(false) };
    static VALID_CONVERSION: Cell<bool> = const { Cell::new(false) };
}

fn wait_for(predicate: impl Fn(&(bool, bool)) -> bool) {
    let phase = PHASE.lock().unwrap();
    let (phase, timeout) = CHANGED
        .wait_timeout_while(phase, Duration::from_secs(10), |p| !predicate(p))
        .unwrap();
    if timeout.timed_out() && !predicate(&phase) {
        eprintln!("synchronization timed out");
        std::process::exit(99);
    }
}

unsafe extern "C" fn synchronized_index(
    arena: *const std::ffi::c_void,
    value: *const u8,
    out: *mut i64,
) -> i32 {
    let convert: unsafe extern "C" fn(*const std::ffi::c_void, *const u8, *mut i64) -> i32 =
        unsafe { std::mem::transmute(*CONVERSION.get().unwrap()) };
    let status = unsafe { convert(arena, value, out) };
    if OVERSIZED.with(Cell::get) {
        if status != 1 {
            eprintln!("oversized conversion unexpectedly succeeded");
            std::process::exit(98);
        }
        PHASE.lock().unwrap().0 = true;
        CHANGED.notify_all();
        wait_for(|phase| phase.1);
    } else if status == 0 {
        VALID_CONVERSION.with(|converted| converted.set(true));
    }
    status
}

unsafe extern "C" fn observed_list_get(
    arena: *const std::ffi::c_void,
    list: *const std::ffi::c_void,
    index: i64,
) -> i64 {
    if OVERSIZED.with(Cell::get) {
        eprintln!("oversized worker accessed list");
        std::process::exit(97);
    }
    let get: unsafe extern "C" fn(*const std::ffi::c_void, *const std::ffi::c_void, i64) -> i64 =
        unsafe { std::mem::transmute(*LIST_GET.get().unwrap()) };
    let value = unsafe { get(arena, list, index) };
    if index == 1 && value == 42 {
        VALID_READ.with(|read| read.set(true));
    }
    value
}

fn compile_entry(source: &str) -> radix::module::ClifJitOutput {
    let mut symbols = faber_rt_clif::runtime_symbols();
    for (name, original, replacement) in [
        (
            "__faber_clif_v1_wide_limbs_index",
            &CONVERSION,
            synchronized_index as *const u8,
        ),
        (
            "__faber_clif_v1_list_get",
            &LIST_GET,
            observed_list_get as *const u8,
        ),
    ] {
        let entry = symbols
            .iter_mut()
            .find(|(symbol, _)| *symbol == name)
            .unwrap();
        let _ = original.set(entry.1 as usize);
        entry.1 = replacement;
    }
    let session = Session::new(
        Config::default()
            .with_target(Target::MirClif)
            .with_latin_locale()
            .with_dev_locale_root()
            .with_clif_engine(ClifEngine::Jit(ClifRuntimeTable::new(symbols))),
    );
    let result = compile(
        &session,
        "wide-index.fab",
        source,
        ModuleCompileRequest::default(),
    );
    assert!(result.success(), "{:?}", result.diagnostics);
    match result.output {
        Some(Output::ClifJit(image)) => image,
        _ => panic!("expected JIT image"),
    }
}

unsafe fn run_entry(entry: unsafe extern "C" fn(*const std::ffi::c_void) -> i32) -> i32 {
    let mut result = None;
    unsafe { faber_rt_clif::with_run_arena(vec![], |arena| result = Some(entry(arena))) };
    result.unwrap()
}

#[test]
fn wide_index_concurrent_pipeline() {
    const CHILD: &str = "WIDE_INDEX_PIPELINE_CHILD";
    if let Ok(mode) = std::env::var(CHILD) {
        let source = r#"+++ toml
locale = "en"

+++ faber
main {
    let list<signed> values ← [41, 42]
    let unsigned[128] index ← INDEX
    print values[index]
}
"#;
        let valid = compile_entry(&source.replace("INDEX", "1"));
        let oversized_source = if mode == "negative" {
            source
                .replace("unsigned[128]", "signed[128]")
                .replace("INDEX", "-9223372036854775809")
        } else {
            source.replace("INDEX", "18446744073709551616")
        };
        let oversized = compile_entry(&oversized_source);
        let valid_entry = valid.program.incipit();
        let oversized_entry = oversized.program.incipit();
        std::thread::scope(|scope| {
            scope.spawn(move || {
                wait_for(|phase| phase.0);
                assert_eq!(unsafe { run_entry(valid_entry) }, 0);
                assert!(
                    VALID_CONVERSION.with(Cell::get),
                    "valid wide conversion was not called"
                );
                assert!(
                    VALID_READ.with(Cell::get),
                    "valid worker did not read index 1 = 42"
                );
                eprintln!("valid worker read 42");
                PHASE.lock().unwrap().1 = true;
                CHANGED.notify_all();
            });
            OVERSIZED.with(|role| role.set(true));
            unsafe { run_entry(oversized_entry) };
            panic!("oversized index returned");
        });
        return;
    }
    for mode in ["oversized", "negative"] {
        let mut child = Command::new(std::env::current_exe().unwrap())
            .arg("--exact")
            .arg("wide_index_pipeline::wide_index_concurrent_pipeline")
            .arg("--nocapture")
            .env(CHILD, mode)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let deadline = Instant::now() + Duration::from_secs(30);
        while child.try_wait().unwrap().is_none() {
            if Instant::now() >= deadline {
                child.kill().unwrap();
                child.wait().unwrap();
                panic!("{mode} child timed out");
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        let output = child.wait_with_output().unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(output.status.code(), Some(70), "{stdout}\n{stderr}");
        assert!(
            stderr.lines().any(|line| line == "valid worker read 42"),
            "{stderr}"
        );
        assert!(
            stderr
                .lines()
                .any(|line| line == "error: integer index out of range"),
            "{stderr}"
        );
        assert!(
            !stderr.contains("oversized worker accessed list"),
            "{stderr}"
        );
    }
}
