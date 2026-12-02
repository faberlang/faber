//! The host tensor map's checked Log row (105): positive cells take binary64 ln
//! unrounded, and a non-positive, NaN or infinite cell traps like the scalar log.
//!
//! A trap ends the process, so the invalid-element cases run in a spawned copy of
//! the lib test executable and the parent judges the child's trap line and exit
//! status. The module compiles under the default features: it exercises only the
//! Cranelift host bridge, never the MIR interpreter.

use super::*;

/// Positive cells take the binary64 natural log, and a binary32 result kind keeps
/// the checked row's unrounded binary64 cells like checked Exp's row 103.
#[test]
fn tensor_log_maps_positive_cells_without_narrowing() {
    unsafe extern "C" fn entry(pointer: *const std::ffi::c_void) -> i32 {
        // SAFETY: run_program supplies its live arena to this entry.
        let arena = unsafe { &*pointer.cast::<Arena>() };
        install_host_tensors(
            Vec::new(),
            PathBuf::from("tensor-log-test"),
            FailureRendering {
                mode: radix::services::DiagnosticMode::Normal,
                pack: None,
            },
        );
        let register = |values: &[f64], shape: Vec<i64>, kind| {
            with_bridge(arena, |state| {
                let cells = values.iter().copied().map(Value::Float).collect();
                let Value::Tensor(tensor) =
                    tensor_value_kind(cells, Some(kind), shape, Span::default()).expect("tensor")
                else {
                    panic!("tensor carrier");
                };
                tensor_handle(state, &tensor)
            })
        };
        let cells = |handle| {
            with_bridge(arena, |state| {
                lookup_tensor(arena, state, handle)
                    .borrow()
                    .logical_values()
                    .expect("logical cells")
            })
        };
        let input = register(&[1.0, std::f64::consts::E, 0.25], vec![3], DenseKind::F64);
        // SAFETY: registered tensor handle and live arena.
        let logged = unsafe { tensor_map(arena, input, 105, device::DENSE_KIND_F64) };
        let expected: Vec<Value> = [1.0, std::f64::consts::E, 0.25]
            .map(f64::ln)
            .map(Value::Float)
            .into_iter()
            .collect();
        assert_eq!(cells(logged), expected);
        let input = register(&[0.5], vec![1], DenseKind::F32);
        // SAFETY: registered tensor handle and live arena.
        let logged = unsafe { tensor_map(arena, input, 105, device::DENSE_KIND_F32) };
        assert_eq!(cells(logged), [Value::Float(0.5_f64.ln())]);
        BRIDGE.with(|bridge| *bridge.borrow_mut() = None);
        0
    }
    // SAFETY: entry obeys the runtime's C ABI and does not retain its arena.
    assert_eq!(unsafe { faber_rt_clif::run_program(Vec::new(), entry) }, 0);
}

/// A non-positive or NaN cell traps with the scalar log's domain message and an
/// infinite cell traps with the scalar log's non-finite message (`+inf` passes
/// the strictly positive domain, then `ln` returns `+inf`).
#[test]
fn tensor_log_invalid_elements_trap_like_the_scalar_domain() {
    const PROBE: &str = "FABER_TENSOR_LOG_TRAP_PROBE";
    const TEST_PATH: &str =
        "package::clif_device::log_test::tensor_log_invalid_elements_trap_like_the_scalar_domain";
    let cases: &[(&str, &str)] = &[
        ("zero", "tensor log requires positive input"),
        ("negative", "tensor log requires positive input"),
        ("nan", "tensor log requires positive input"),
        ("infinity", "tensor log produced non-finite result"),
    ];
    if std::env::var(PROBE).is_ok() {
        unsafe extern "C" fn entry(pointer: *const std::ffi::c_void) -> i32 {
            // SAFETY: run_program supplies its live arena to this entry.
            let arena = unsafe { &*pointer.cast::<Arena>() };
            install_host_tensors(
                Vec::new(),
                PathBuf::from("tensor-log-trap-test"),
                FailureRendering {
                    mode: radix::services::DiagnosticMode::Normal,
                    pack: None,
                },
            );
            let cell = match std::env::var("FABER_TENSOR_LOG_TRAP_PROBE")
                .unwrap_or_default()
                .as_str()
            {
                "zero" => 0.0,
                "negative" => -1.5,
                "nan" => f64::NAN,
                _ => f64::INFINITY,
            };
            let register = |values: [f64; 1]| {
                with_bridge(arena, |state| {
                    let cells: Vec<Value> = values.map(Value::Float).into_iter().collect();
                    let Value::Tensor(tensor) =
                        tensor_value_kind(cells, Some(DenseKind::F64), vec![1], Span::default())
                            .expect("tensor")
                    else {
                        panic!("tensor carrier");
                    };
                    tensor_handle(state, &tensor)
                })
            };
            let input = register([cell]);
            // SAFETY: registered tensor handle and live arena. The call below is
            // the checked tensor Log row the lowering emits for `log` over a tensor.
            unsafe { tensor_map(arena, input, 105, device::DENSE_KIND_F64) };
            panic!("tensor log over an invalid cell must trap");
        }
        // SAFETY: entry obeys the runtime's C ABI and does not retain its arena. The trap
        // exits before this returns; reaching the panic means the checked row stopped checking.
        let status = unsafe { faber_rt_clif::run_program(Vec::new(), entry) };
        panic!("tensor log over an invalid cell must trap, entry returned {status}");
    }
    for (name, message) in cases {
        let output = std::process::Command::new(std::env::current_exe().expect("test executable"))
            .args(["--exact", TEST_PATH, "--nocapture"])
            .env(PROBE, name)
            .output()
            .unwrap_or_else(|error| panic!("spawn the tensor log trap probe: {error}"));
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(output.status.code(), Some(70), "{stderr}");
        assert!(stderr.contains(message), "{stderr}");
    }
}

/// Saturating integer tensor rounding clamps `±∞` to the destination type's
/// inclusive min/max bounds while finite out-of-range values clamp identically.
#[test]
fn tensor_saturating_rounding_clamps_infinities_to_bounds() {
    unsafe extern "C" fn entry(pointer: *const std::ffi::c_void) -> i32 {
        // SAFETY: run_program supplies its live arena to this entry.
        let arena = unsafe { &*pointer.cast::<Arena>() };
        install_host_tensors(
            Vec::new(),
            PathBuf::from("tensor-saturating-inf-test"),
            FailureRendering {
                mode: radix::services::DiagnosticMode::Normal,
                pack: None,
            },
        );
        let register = |values: &[f64]| {
            with_bridge(arena, |state| {
                let cells = values.iter().copied().map(Value::Float).collect();
                let Value::Tensor(tensor) = tensor_value_kind(
                    cells,
                    Some(DenseKind::F64),
                    vec![i64::try_from(values.len()).expect("len")],
                    Span::default(),
                )
                .expect("tensor") else {
                    panic!("tensor carrier");
                };
                tensor_handle(state, &tensor)
            })
        };
        let cells = |handle| {
            with_bridge(arena, |state| {
                lookup_tensor(arena, state, handle)
                    .borrow()
                    .logical_values()
                    .expect("logical cells")
            })
        };
        let input = register(&[f64::NEG_INFINITY, -5.2, 0.4, 254.9, f64::INFINITY]);
        // Op 114 is Saturating + Floor.
        // SAFETY: registered tensor handle and live arena.
        let clamped_u8 = unsafe { tensor_map(arena, input, 114, device::DENSE_KIND_U8) };
        assert_eq!(
            cells(clamped_u8),
            vec![
                Value::Int(0),
                Value::Int(0),
                Value::Int(0),
                Value::Int(254),
                Value::Int(255),
            ]
        );
        let input_signed = register(&[f64::NEG_INFINITY, -200.1, 200.9, f64::INFINITY]);
        // SAFETY: registered tensor handle and live arena.
        let clamped_i8 = unsafe { tensor_map(arena, input_signed, 114, device::TENSOR_KIND_I8) };
        assert_eq!(
            cells(clamped_i8),
            vec![
                Value::Int(-128),
                Value::Int(-128),
                Value::Int(127),
                Value::Int(127),
            ]
        );
        BRIDGE.with(|bridge| *bridge.borrow_mut() = None);
        0
    }
    // SAFETY: entry obeys the runtime's C ABI and does not retain its arena.
    assert_eq!(unsafe { faber_rt_clif::run_program(Vec::new(), entry) }, 0);
}

/// Saturating integer tensor rounding still traps on NaN cells.
#[test]
fn tensor_saturating_rounding_traps_on_nan() {
    const PROBE: &str = "FABER_TENSOR_SAT_NAN_TRAP_PROBE";
    const TEST_PATH: &str =
        "package::clif_device::log_test::tensor_saturating_rounding_traps_on_nan";
    if std::env::var(PROBE).is_ok() {
        unsafe extern "C" fn entry(pointer: *const std::ffi::c_void) -> i32 {
            // SAFETY: run_program supplies its live arena to this entry.
            let arena = unsafe { &*pointer.cast::<Arena>() };
            install_host_tensors(
                Vec::new(),
                PathBuf::from("tensor-saturating-nan-trap-test"),
                FailureRendering {
                    mode: radix::services::DiagnosticMode::Normal,
                    pack: None,
                },
            );
            let input = with_bridge(arena, |state| {
                let Value::Tensor(tensor) = tensor_value_kind(
                    vec![Value::Float(f64::NAN)],
                    Some(DenseKind::F64),
                    vec![1],
                    Span::default(),
                )
                .expect("tensor") else {
                    panic!("tensor carrier");
                };
                tensor_handle(state, &tensor)
            });
            // Op 114 is Saturating + Floor; NaN must still trap.
            // SAFETY: registered tensor handle and live arena.
            unsafe { tensor_map(arena, input, 114, device::DENSE_KIND_U8) };
            panic!("saturating tensor rounding on NaN must trap");
        }
        // SAFETY: entry obeys the runtime's C ABI and does not retain its arena.
        let status = unsafe { faber_rt_clif::run_program(Vec::new(), entry) };
        panic!("saturating tensor rounding on NaN must trap, entry returned {status}");
    }
    let output = std::process::Command::new(std::env::current_exe().expect("test executable"))
        .args(["--exact", TEST_PATH, "--nocapture"])
        .env(PROBE, "1")
        .output()
        .unwrap_or_else(|error| panic!("spawn saturating nan trap probe: {error}"));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(70), "{stderr}");
}
