//! End-to-end clif-JIT regression for the optional range-head arithmetic case.
//!
//! `optional-first-f32-arithmetic.fab` narrows `i16 ÷ i16` to binary32 and
//! compares that rounded quotient against a decimal threshold that lies
//! strictly between binary32 neighbors; the sweep reported a stdout mismatch
//! there. This pins the first divergence by running the checked-in case on the
//! JIT with the real host runtime, overriding only the optional print symbol.

#[cfg(feature = "mir-clif")]
#[test]
fn optional_first_f32_arithmetic_executes_clif_jit() {
    use std::ffi::c_void;
    use std::sync::Mutex;

    /// The runtime's tagged optional payload cell (16 bytes, 8-aligned).
    #[repr(C)]
    struct PayloadCell {
        tag: i32,
        bits: i64,
    }
    const TAG_INT: i32 = 0;

    static PRINTED: Mutex<Vec<String>> = Mutex::new(Vec::new());

    unsafe extern "C" fn print_opt(_arena: *const c_void, _stream: i32, handle: *const PayloadCell, _dynamic: i32) {
        // SAFETY: the runtime hands a null or live present optional for this print.
        let text = match unsafe { handle.as_ref() } {
            None => "none".to_owned(),
            Some(cell) if cell.tag == TAG_INT => cell.bits.to_string(),
            Some(cell) => format!("<tag {} bits {}>", cell.tag, cell.bits),
        };
        PRINTED.lock().unwrap().push(text);
    }

    let case =
        include_str!("../../../../corpus/reference/concept/range-head-sugar-en/optional-first-f32-arithmetic.fab");
    let (prefix, faber_and_stdout) = case
        .split_once("+++ faber\n")
        .unwrap_or_else(|| panic!("case has a faber section"));
    let (source, expected_stdout) = faber_and_stdout
        .split_once("+++ text stdout\n")
        .unwrap_or_else(|| panic!("case has a stdout section"));
    let source = format!("{prefix}+++ faber\n{source}");

    faber_cli::package::register_clif_runtime();
    let mut symbols = crate::installed_clif_runtime().unwrap().symbols();
    for (name, address) in &mut symbols {
        if *name == "__faber_clif_v1_print_opt" {
            *address = print_opt as *const u8;
        }
    }
    let session = crate::Session::new(
        crate::Config::default()
            .with_target(crate::Target::MirClif)
            .with_latin_locale()
            .with_dev_locale_root()
            .with_clif_engine(crate::ClifEngine::Jit(crate::ClifRuntimeTable::new(symbols))),
    );
    let result =
        crate::driver::compile(&session, "corpus.fab", &source, crate::driver::ModuleCompileRequest::default());
    assert!(
        result.success(),
        "case declined to compile: {:?}",
        result
            .diagnostics
            .iter()
            .map(|d| format!("{:?}", d.code))
            .collect::<Vec<_>>()
    );
    let Some(crate::Output::ClifJit(output)) = result.output else {
        panic!("case produced no JIT image");
    };
    PRINTED.lock().unwrap().clear();
    let mut status = None;
    // SAFETY: the registered runtime supplies the arena used by this live JIT image.
    unsafe {
        (crate::installed_clif_host_ops().unwrap().run_with_arena)(Vec::new(), &mut |arena| {
            status = Some((output.program.incipit())(arena.cast_mut()));
        });
    }
    assert_eq!(status, Some(0), "case exited with {status:?}");
    let printed = PRINTED.lock().unwrap().join("\n");
    assert_eq!(printed, expected_stdout.trim(), "stdout mismatch");
}
