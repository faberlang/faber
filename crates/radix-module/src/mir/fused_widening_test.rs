#![cfg(feature = "private-tests")]
//! End-to-end coverage of widened integer conversions at trapping stores.

use crate::Output;
use crate::codegen::Target;
use crate::driver::{Config, ModuleCompileRequest, Session, compile};

fn image(source: &str, capture: bool) -> crate::ClifJitOutput {
    faber_cli::package::register_clif_runtime();
    let mut symbols = crate::installed_clif_runtime().unwrap().symbols();
    if capture {
        for (name, address) in &mut symbols {
            if *name == "__faber_clif_v1_print_i64" {
                *address = print_int as *const u8;
            }
        }
    }
    let session = Session::new(
        Config::default()
            .with_target(Target::MirClif)
            .with_latin_locale()
            .with_dev_locale_root()
            .with_clif_engine(crate::ClifEngine::Jit(crate::ClifRuntimeTable::new(symbols))),
    );
    let source = source.split("+++ text stdout\n").next().unwrap();
    let result = compile(&session, "widening.fab", source, ModuleCompileRequest::default());
    assert!(result.success(), "compile failed: {:?}", result.diagnostics);
    let Some(Output::ClifJit(image)) = result.output else {
        panic!("no JIT image")
    };
    image
}

static OUTPUT: std::sync::Mutex<Vec<i64>> = std::sync::Mutex::new(Vec::new());

unsafe extern "C" fn print_int(_: *const std::ffi::c_void, _: i32, value: i64) {
    OUTPUT.lock().unwrap().push(value);
}

#[test]
fn narrow_widening_store_executes_clif_jit() {
    let image = image(
        include_str!("../../../../corpus/behavior/conversio-matrix/fused-narrow-integer-widening/main.fab"),
        true,
    );
    OUTPUT.lock().unwrap().clear();
    let mut status = None;
    // SAFETY: the host installs a live arena for the lifetime of this JIT call.
    unsafe {
        (crate::installed_clif_host_ops().unwrap().run_with_arena)(Vec::new(), &mut |arena| {
            status = Some((image.program.incipit())(arena.cast_mut()));
        });
    }
    assert_eq!(status, Some(0));
    assert_eq!(*OUTPUT.lock().unwrap(), [-127, 127, -127, 2147483648, 1, 1, 1, 1, 1, 7, -17]);
}

#[test]
fn narrow_widening_store_traps_clif_jit() {
    const CHILD: &str = "RADIX_NARROW_WIDENING_TRAP_CHILD";
    if let Ok(case) = std::env::var(CHILD) {
        let source = match case.as_str() {
            "division" => include_str!(
                "../../../../corpus/behavior/conversio-matrix/fused-unsigned-widening-division-traps/main.fab"
            ),
            _ => include_str!(
                "../../../../corpus/behavior/conversio-matrix/fused-narrow-integer-widening-traps/main.fab"
            ),
        };
        let image = image(source, false);
        match faber_cli::package::run_image_or_refuse(|| Ok(image.program)) {}
    }
    for (case, printed, error) in [
        ("narrow", "127", "128 does not fit in `i8` (declaration of `result`)"),
        ("division", "1", "integer division failed"),
    ] {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "mir::fused_widening_test::narrow_widening_store_traps_clif_jit",
                "--nocapture",
            ])
            .env(CHILD, case)
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(70), "{}", String::from_utf8_lossy(&output.stderr));
        assert!(
            String::from_utf8_lossy(&output.stdout)
                .lines()
                .any(|line| line == printed)
        );
        assert!(
            String::from_utf8_lossy(&output.stderr).contains(error),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
    }
}
