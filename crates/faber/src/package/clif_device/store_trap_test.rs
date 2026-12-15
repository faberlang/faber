//! The JIT bridge's finished-cell tensor stores, judged through a spawned probe.
//!
//! A bridge trap ends the process, so these tests run the bridge call in a spawned copy of
//! the lib test executable and the parent judges the child's trap line and exit status.
//! The module compiles under the default features: it exercises only the Cranelift host
//! bridge, never the MIR interpreter.

use super::*;

/// Unary minus over u8 lanes widens at the operation and traps at the finished-cell store
/// with the store identity, the clif-jit wording of the corpus case
/// `unary-minus-on-u8-lanes-traps-at-the-store` (`-a` over `[200, 1, 100]` traps
/// `-200 does not fit in `u8`` at the u8 result store, not `integer overflow`).
#[test]
fn unary_minus_on_u8_lanes_traps_at_the_store() {
    const PROBE: &str = "FABER_U8_NEG_STORE_TRAP_PROBE";
    if std::env::var(PROBE).is_ok() {
        unsafe extern "C" fn entry(pointer: *const std::ffi::c_void) -> i32 {
            // SAFETY: run_program supplies its live arena to this entry.
            let arena = unsafe { &*pointer.cast::<Arena>() };
            install_host_tensors(
                Vec::new(),
                PathBuf::from("u8-neg-store-trap-test"),
                FailureRendering {
                    mode: radix::services::DiagnosticMode::Normal,
                    pack: None,
                },
            );
            // SAFETY: the lists and the tensor belong to this run's arena and registry, and
            // the call below is the widening arithmetic the lowering emits for `-a`.
            unsafe {
                let flat = faber_rt_clif::__faber_clif_v1_list_new(arena);
                let shape = faber_rt_clif::__faber_clif_v1_list_new(arena);
                for value in [200, 1, 100] {
                    push_cell(arena, flat, abi::TAG_INT as i32, value);
                }
                push_cell(arena, shape, abi::TAG_INT as i32, 3);
                let source = tensor_from_flat(arena, flat, shape, device::DENSE_KIND_U8, 0, 0, 0);
                tensor_arithmetic(
                    arena,
                    5,
                    abi::TAG_TENSOR as i32,
                    source,
                    0,
                    0,
                    device::DENSE_KIND_U8,
                );
            }
            0
        }
        // SAFETY: entry obeys the runtime's C ABI and does not retain its arena. The trap
        // exits before this returns; reaching the panic means the store stopped checking.
        let status = unsafe { faber_rt_clif::run_program(Vec::new(), entry) };
        panic!("unary minus over u8 lanes must trap at the store, entry returned {status}");
    }
    let output = std::process::Command::new(std::env::current_exe().expect("test executable"))
        .args([
            "--exact",
            "package::clif_device::store_trap_test::unary_minus_on_u8_lanes_traps_at_the_store",
            "--nocapture",
        ])
        .env(PROBE, "1")
        .output()
        .expect("spawn the u8 negation trap probe");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(70), "{stderr}");
    assert!(
        stderr.contains("-200 does not fit in `u8` (tensor element)"),
        "{stderr}"
    );
}
