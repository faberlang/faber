//! Denormal f32 arithmetic at the default tier on Metal hardware.
//!
//! The default tier is IEEE-correct (ruling 2026-10-28; `radix-kir`'s charter
//! section "The default tier", `radix_syntax::KernelTier`), with a target-named
//! Metal denormal flush-to-zero exception (operator ruling on #388; MSL permits
//! flushing `f32` and `f16` subnormals): the product compile options keep
//! whole-module fast math off (`SystemMetalDriver::load_module`), yet Apple
//! GPUs flush `f32` denormal *arithmetic* results to zero in hardware under
//! every `MTLCompileOptions` mode. A move keeps the bits, so the flush is in
//! the arithmetic units, not in upload, storage or readback. CUDA PTX / LLVM
//! NVPTX continue to preserve IEEE denormals at the default tier; on Apple M5
//! Max, `f16` (`half`) arithmetic and `fma(half, half, half)` preserve
//! subnormals.
//!
//! Measured record (Apple M5 Max, macOS 27.2.1, 2026-11-23): through the
//! product compile path the copy keeps `0x00000033` while `v + v`, `v * 0.5`
//! and both scaled variants return `0x00000000`; all eight `MTLCompileOptions`
//! rows print `0x00000000` for `v + v`; the timed pass over 8.0 MiB in+out
//! (best of 9) ran copy 180 us, plain add 187 us, scaled add 180 us. This is
//! the packet the operator want carries: no compile option keeps denormals,
//! and the cheap end of software handling still flushes at no measured cost
//! gap, so the working fixup (integer bit fixup in every kernel) costs
//! strictly more than the gap. Re-verified at main 8c10a203c7 (2026-11-23
//! UTC): identical bits in every row across all three passes and all eight
//! option rows still `0x00000000`, copy 175 us, plain add 174 us, scaled add
//! 170 us — plain and scaled equal within noise, so the gap the software
//! fixup must beat is nil (the earlier passes measured 180/187/180 and
//! 163/167/167 us). The M1 mini older-GPU check has not run: no route to the
//! mini is configured on this host and it has refused every key this host
//! offers (re-checked 2026-11-23 UTC), so the flush is pinned to the M5 Max
//! generation only.
//!
//! The tier contract admits no flush, so no test here asserts one. What runs
//! on hardware:
//!
//! * `default_tier_denormal_arithmetic_is_measured_on_hardware` fills a buffer
//!   with `f32::from_bits(51)` (51 * 2^-149 = 7.1e-44, a denormal) and runs,
//!   through the product compile path, a copy, `v + v` and `v * 0.5`, plus a
//!   scale-out/scale-in variant (exact powers of two) that cheap software
//!   denormal handling would use. It prints the observed bits of every
//!   arithmetic result and times the plain add against the scaled add — the
//!   measurement the operator want cites — and asserts only the move (the
//!   copy must keep the bits), so the arithmetic is recorded, never pinned:
//!   even the two-extra-multiply trick cannot produce the denormal, because
//!   the producing multiply itself flushes, so working software handling
//!   needs integer bit fixup in every kernel and costs strictly more than the
//!   measured gap.
//! * `no_compile_option_keeps_denormal_arithmetic_on_hardware` compiles the
//!   add through the raw `metal` crate with every `MTLCompileOptions` switch
//!   macOS offers — fast math on and off, `mathMode` safe/relaxed/restricted
//!   (macOS 13+), `mathFloatingPointFunctions` precise/approximate — and
//!   prints what each returns for `v + v`. Nothing is asserted; the row that
//!   first prints the exact bits names the option to wire into the product
//!   compile options.
//! * `default_tier_denormal_arithmetic_matches_the_exact_bits` is the
//!   hardware probe pin: it asserts the exact IEEE `f32` results (102 and
//!   26 * 2^-149, the same through the scaled variants). It remains ignored
//!   under the #388 target-named Metal `f32` denormal FTZ exception — no
//!   measured `MTLCompileOptions` switch keeps `f32` denormals on Apple GPUs —
//!   and serves as the regression pin if future Metal hardware/compiler modes
//!   preserve them.
//!
//! Only the hardware tests need a Mac. Run them on one:
//!
//! ```text
//! cargo test -p radix-device-metal --release --test integration metal_denormal_test:: -- --ignored --nocapture
//! ```

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    reason = "test data generation and cost accounting over a known element count"
)]

#[cfg(target_os = "macos")]
mod mac {
    use metal::objc::{msg_send, sel, sel_impl};
    use metal::{Device, MTLResourceOptions, MTLSize};
    use radix_device_core::partition::MemoryBudget;
    use radix_device_core::registry::{DeviceRegistry, DeviceSelection};
    use radix_device_core::runtime::{Arg, LaunchGeometry, ModuleSource};
    use radix_device_core::session::{DeviceSession, SessionHandle};
    use radix_device_metal::runtime::MetalRuntime;
    use radix_device_metal::{system_devices, SystemMetalDriver};
    use std::time::Instant;

    /// The denormal the table pins: 51 * 2^-149 = 7.1e-44. A subnormal's raw
    /// mantissa bits are its value in units of 2^-149.
    const DENORMAL_BITS: u32 = 51;
    /// `v + v` of that input is exactly representable: 102 * 2^-149. Not a
    /// rounding tie; only a flush can turn it into zero.
    const DENORMAL_DOUBLE_BITS: u32 = 102;
    /// `v * 0.5` is 25.5 * 2^-149, which rounds to the even mantissa
    /// 26 * 2^-149. A tolerance check cannot tell the exact 3.6e-44 from a
    /// flushed 0.0 (a flush sits inside `KERNEL_ATOL`), so every assertion
    /// here is on the raw bits.
    const DENORMAL_HALF_BITS: u32 = 26;

    const COUNT: u32 = 1 << 20;
    const THREADS: u32 = 128;

    const KERNEL: &[u8] = br#"
kernel void denorm_copy(
    device const float* v [[buffer(0)]],
    device float* out [[buffer(1)]],
    uint i [[thread_position_in_grid]]) {
  if (i >= 1048576u) { return; }
  out[i] = v[i];
}
kernel void denorm_add(
    device const float* v [[buffer(0)]],
    device float* out [[buffer(1)]],
    uint i [[thread_position_in_grid]]) {
  if (i >= 1048576u) { return; }
  out[i] = v[i] + v[i];
}
kernel void denorm_half(
    device const float* v [[buffer(0)]],
    device float* out [[buffer(1)]],
    uint i [[thread_position_in_grid]]) {
  if (i >= 1048576u) { return; }
  out[i] = v[i] * 0.5f;
}
kernel void denorm_add_scaled(
    device const float* v [[buffer(0)]],
    device float* out [[buffer(1)]],
    uint i [[thread_position_in_grid]]) {
  if (i >= 1048576u) { return; }
  float w = v[i] * 0x1p32f;
  w = w + w;
  out[i] = w * 0x1p-32f;
}
kernel void denorm_half_scaled(
    device const float* v [[buffer(0)]],
    device float* out [[buffer(1)]],
    uint i [[thread_position_in_grid]]) {
  if (i >= 1048576u) { return; }
  float w = v[i] * 0x1p32f;
  w = w * 0.5f;
  out[i] = w * 0x1p-32f;
}
"#;

    fn open_session(budget: u64) -> DeviceSession {
        let devices = system_devices();
        assert!(!devices.is_empty(), "no physical Metal devices enumerated");
        let driver = SystemMetalDriver::open(devices[0].registry_id).expect("device opens");
        let mut registry = DeviceRegistry::new();
        registry.register(Box::new(MetalRuntime::new(driver)));
        DeviceSession::open(
            &mut registry,
            DeviceSelection::Auto,
            MemoryBudget::new(budget),
        )
        .expect("the device admits")
    }

    fn bytes(values: &[u32]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_ne_bytes()).collect()
    }

    fn words(raw: &[u8]) -> Vec<u32> {
        raw.chunks_exact(4)
            .map(|c| u32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    fn launch_and_read(
        session: &mut DeviceSession,
        module: SessionHandle,
        entry: &str,
        args: &[Arg; 2],
        geometry: LaunchGeometry,
        out_handle: SessionHandle,
        len: u64,
    ) -> Vec<u32> {
        session.launch(module, entry, args, geometry).unwrap();
        session.sync().unwrap();
        words(&session.read(out_handle, 0, len).unwrap())
    }

    /// One pass of `entry` over COUNT denormals, timed. Returns the minimum
    /// wall time over `runs` passes after two warmups, in microseconds.
    fn timed_pass(
        session: &mut DeviceSession,
        module: SessionHandle,
        entry: &str,
        args: &[Arg; 2],
        geometry: LaunchGeometry,
        runs: u32,
    ) -> u64 {
        let mut best = u64::MAX;
        for pass in 0..runs + 2 {
            let started = Instant::now();
            session.launch(module, entry, args, geometry).unwrap();
            session.sync().unwrap();
            if pass >= 2 {
                best = best.min(u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX));
            }
        }
        best
    }

    /// The default-tier denormal arithmetic the tier contract admits no flush
    /// of, measured on hardware through the product compile path. Asserts the
    /// move only (the copy keeps the bits, so a flush below is arithmetic, not
    /// transport); the arithmetic results are printed at the exact bits,
    /// whatever the hardware returns, for the operator want.
    #[test]
    #[ignore = "physical Metal denormal measurement: requires a real Metal device"]
    fn default_tier_denormal_arithmetic_is_measured_on_hardware() {
        let devices = system_devices();
        assert!(!devices.is_empty(), "no physical Metal devices enumerated");
        eprintln!("Metal device: {}", devices[0].name);
        let input: Vec<u32> = vec![DENORMAL_BITS; COUNT as usize];
        let len = u64::from(COUNT) * 4;
        let mut session = open_session(len * 2 + (1 << 20));
        let module = session
            .compile(&ModuleSource::new(
                KERNEL.to_vec(),
                vec![
                    "denorm_copy".into(),
                    "denorm_add".into(),
                    "denorm_half".into(),
                    "denorm_add_scaled".into(),
                    "denorm_half_scaled".into(),
                ],
            ))
            .expect("the kernel compiles");
        let (in_handle, out_handle) = (session.alloc(len).unwrap(), session.alloc(len).unwrap());
        session.write(in_handle, 0, &bytes(&input)).unwrap();
        let args = [
            Arg::Buffer {
                id: in_handle.id(),
                offset_bytes: 0,
                span_bytes: len,
            },
            Arg::Buffer {
                id: out_handle.id(),
                offset_bytes: 0,
                span_bytes: len,
            },
        ];
        let geometry = LaunchGeometry::new([COUNT.div_ceil(THREADS), 1, 1], [THREADS, 1, 1]);
        let read = |entry: &str, session: &mut DeviceSession| {
            launch_and_read(session, module, entry, &args, geometry, out_handle, len)
        };

        // The move: upload, storage and readback are intact. A flush below is
        // arithmetic, not transport.
        let copy = read("denorm_copy", &mut session);
        assert_eq!(copy[0], DENORMAL_BITS, "copy must keep the denormal bits");
        // The arithmetic is recorded, never asserted: the tier contract
        // (`radix-kir`'s charter, "The default tier"; `radix_syntax::KernelTier`
        // keeps flush-to-zero under `relaxed` alone) admits no flush, so a
        // printed zero is the open defect the operator
        // want carries, and a printed exact result means the hardware or the
        // product options started keeping denormals - un-ignore the pin test
        // below.
        // Software denormal handling by scale-out/scale-in (exact powers of
        // two) cannot rescue the result on flushing hardware: the producing
        // multiply is itself an arithmetic op whose denormal result flushes.
        // Real software handling needs integer bit fixup after every
        // operation, in every kernel.
        let add = read("denorm_add", &mut session);
        let add_scaled = read("denorm_add_scaled", &mut session);
        let half = read("denorm_half", &mut session);
        let half_scaled = read("denorm_half_scaled", &mut session);
        eprintln!(
            "observed bits, element 0: copy {:#010x} (exact {DENORMAL_BITS:#010x}), \
             v + v {:#010x} (exact {DENORMAL_DOUBLE_BITS:#010x}), \
             v * 0.5 {:#010x} (exact {DENORMAL_HALF_BITS:#010x}), \
             scaled v + v {:#010x} (exact {DENORMAL_DOUBLE_BITS:#010x}), \
             scaled v * 0.5 {:#010x} (exact {DENORMAL_HALF_BITS:#010x})",
            copy[0], add[0], half[0], add_scaled[0], half_scaled[0]
        );

        // The measured cost, for the operator want: the scaled variant is the
        // cheap end of software handling (+2 exact multiplies per element),
        // and on flushing hardware (observed above) it still returns zero, so
        // the working fixup costs strictly more than this gap.
        let copy_us = timed_pass(&mut session, module, "denorm_copy", &args, geometry, 9);
        let add_us = timed_pass(&mut session, module, "denorm_add", &args, geometry, 9);
        let add_scaled_us = timed_pass(
            &mut session,
            module,
            "denorm_add_scaled",
            &args,
            geometry,
            9,
        );
        let mib = (len * 2) as f64 / f64::from(1u32 << 20);
        eprintln!(
            "cost over {mib:.1} MiB in+out, best of 9: copy {copy_us} us, plain add {add_us} us, \
             scaled add {add_scaled_us} us"
        );
    }

    /// The compile-option probe kernel: one add, one entry, compiled raw with
    /// each option row.
    const PROBE_KERNEL: &str = "
kernel void denorm_add(
    device const float* v [[buffer(0)]],
    device float* out [[buffer(1)]],
    uint i [[thread_position_in_grid]]) {
  out[i] = v[i] + v[i];
}
";

    /// `MTLMathMode` (macOS 13+): safe, relaxed, restricted.
    const MATH_MODE_SAFE: i64 = 0;
    const MATH_MODE_RELAXED: i64 = 1;
    const MATH_MODE_RESTRICTED: i64 = 2;
    /// `MTLMathFloatingPointFunctions` (macOS 13+): precise, approximate.
    const FP_FUNCTIONS_PRECISE: i64 = 0;
    const FP_FUNCTIONS_APPROXIMATE: i64 = 1;

    /// Sends `setMathMode:` with the raw `NSInteger` value when the option
    /// object responds. The `metal` crate wraps only the fast-math switch, so
    /// the macOS 13+ switches go through the object-c runtime directly.
    fn set_math_mode(options: &metal::CompileOptionsRef, mode: i64) -> bool {
        // SAFETY: `options` is a live `MTLCompileOptions`, and the response
        // check precedes the send, so an unknown selector is never reached.
        let responds: bool = unsafe { msg_send![options, respondsToSelector: sel!(setMathMode:)] };
        if responds {
            let _: () = unsafe { msg_send![options, setMathMode: mode] };
        }
        responds
    }

    /// Sends `setMathFloatingPointFunctions:` the same way.
    fn set_fp_functions(options: &metal::CompileOptionsRef, functions: i64) -> bool {
        let responds: bool =
            unsafe { msg_send![options, respondsToSelector: sel!(setMathFloatingPointFunctions:)] };
        if responds {
            let _: () = unsafe { msg_send![options, setMathFloatingPointFunctions: functions] };
        }
        responds
    }

    /// Compiles the probe kernel with one option row and returns the output
    /// word of `v + v` over one denormal, or `None` when the row cannot run
    /// (option unavailable on this macOS, or the library refuses to compile).
    fn probe_row(
        fast_math: bool,
        math_mode: Option<i64>,
        fp_functions: Option<i64>,
    ) -> Option<u32> {
        let device = Device::system_default()?;
        let options = metal::CompileOptions::new();
        options.set_fast_math_enabled(fast_math);
        if let Some(mode) = math_mode {
            if !set_math_mode(&options, mode) {
                return None;
            }
        }
        if let Some(functions) = fp_functions {
            if !set_fp_functions(&options, functions) {
                return None;
            }
        }
        let library = device
            .new_library_with_source(PROBE_KERNEL, &options)
            .ok()?;
        let function = library.get_function("denorm_add", None).ok()?;
        let pipeline = device
            .new_compute_pipeline_state_with_function(&function)
            .ok()?;
        let input = device.new_buffer(4, MTLResourceOptions::StorageModeShared);
        let output = device.new_buffer(4, MTLResourceOptions::StorageModeShared);
        // SAFETY: both buffers are four-byte shared-storage allocations, and
        // the raw-word writes and reads stay inside them.
        unsafe {
            *(input.contents() as *mut u32) = DENORMAL_BITS;
        }
        let queue = device.new_command_queue();
        let command = queue.new_command_buffer();
        let encoder = command.new_compute_command_encoder();
        encoder.set_compute_pipeline_state(&pipeline);
        encoder.set_buffer(0, Some(&input), 0);
        encoder.set_buffer(1, Some(&output), 0);
        let one = MTLSize::new(1, 1, 1);
        encoder.dispatch_threads(one, one);
        encoder.end_encoding();
        command.commit();
        command.wait_until_completed();
        // SAFETY: the four-byte shared-storage allocation above.
        Some(unsafe { *(output.contents() as *const u32) })
    }

    /// Every `MTLCompileOptions` switch macOS offers, probed on hardware. The
    /// printout is the measured answer to whether any of them keeps denormal
    /// arithmetic; nothing is asserted, so the report runs to completion on
    /// flushing hardware. The row that first prints the exact bits names the
    /// option to wire into the product compile options
    /// (`SystemMetalDriver::load_module`).
    #[test]
    #[ignore = "physical Metal compile-option probe: requires a real Metal device"]
    fn no_compile_option_keeps_denormal_arithmetic_on_hardware() {
        let rows: [(&str, bool, Option<i64>, Option<i64>); 8] = [
            ("product default: fast math off", false, None, None),
            ("fast math on", true, None, None),
            (
                "mathMode safe explicit, fast math off",
                false,
                Some(MATH_MODE_SAFE),
                None,
            ),
            (
                "mathMode relaxed, fast math off",
                false,
                Some(MATH_MODE_RELAXED),
                None,
            ),
            (
                "mathMode restricted, fast math off",
                false,
                Some(MATH_MODE_RESTRICTED),
                None,
            ),
            (
                "fp functions precise, fast math off",
                false,
                None,
                Some(FP_FUNCTIONS_PRECISE),
            ),
            (
                "fp functions approximate, fast math off",
                false,
                None,
                Some(FP_FUNCTIONS_APPROXIMATE),
            ),
            (
                "fast math on, mathMode relaxed",
                true,
                Some(MATH_MODE_RELAXED),
                None,
            ),
        ];
        for (name, fast_math, math_mode, fp_functions) in rows {
            let Some(bits) = probe_row(fast_math, math_mode, fp_functions) else {
                eprintln!("{name}: unavailable on this macOS (skipped)");
                continue;
            };
            if bits == DENORMAL_DOUBLE_BITS {
                eprintln!(
                    "{name}: v + v of denormal -> {bits:#010x} (exact: this option keeps denormals)"
                );
            } else {
                eprintln!("{name}: v + v of denormal -> {bits:#010x}");
            }
        }
    }

    /// The hardware probe pin for exact IEEE `f32` denormal arithmetic at the
    /// raw bits, plain and through the scaled variants. Remains ignored under
    /// the #388 target-named Metal `f32` denormal FTZ exception (no measured
    /// `MTLCompileOptions` switch keeps `f32` denormals on Apple GPUs); kept
    /// as a regression pin if future Metal hardware/compiler modes preserve
    /// them.
    #[test]
    #[ignore = "Metal f32 denormal FTZ exception (#388 ruling): Apple GPUs flush f32 denormal arithmetic under all MTLCompileOptions rows; un-ignore if future hardware preserves them"]
    fn default_tier_denormal_arithmetic_matches_the_exact_bits() {
        let devices = system_devices();
        assert!(!devices.is_empty(), "no physical Metal devices enumerated");
        eprintln!("Metal device: {}", devices[0].name);
        let input: Vec<u32> = vec![DENORMAL_BITS; COUNT as usize];
        let len = u64::from(COUNT) * 4;
        let mut session = open_session(len * 2 + (1 << 20));
        let module = session
            .compile(&ModuleSource::new(
                KERNEL.to_vec(),
                vec![
                    "denorm_copy".into(),
                    "denorm_add".into(),
                    "denorm_half".into(),
                    "denorm_add_scaled".into(),
                    "denorm_half_scaled".into(),
                ],
            ))
            .expect("the kernel compiles");
        let (in_handle, out_handle) = (session.alloc(len).unwrap(), session.alloc(len).unwrap());
        session.write(in_handle, 0, &bytes(&input)).unwrap();
        let args = [
            Arg::Buffer {
                id: in_handle.id(),
                offset_bytes: 0,
                span_bytes: len,
            },
            Arg::Buffer {
                id: out_handle.id(),
                offset_bytes: 0,
                span_bytes: len,
            },
        ];
        let geometry = LaunchGeometry::new([COUNT.div_ceil(THREADS), 1, 1], [THREADS, 1, 1]);
        let read = |entry: &str, session: &mut DeviceSession| {
            launch_and_read(session, module, entry, &args, geometry, out_handle, len)
        };

        let copy = read("denorm_copy", &mut session);
        assert_eq!(copy[0], DENORMAL_BITS, "copy must keep the denormal bits");
        let add = read("denorm_add", &mut session);
        assert_eq!(
            add[0], DENORMAL_DOUBLE_BITS,
            "v + v of 51 * 2^-149 must be the exact 102 * 2^-149"
        );
        let half = read("denorm_half", &mut session);
        assert_eq!(
            half[0], DENORMAL_HALF_BITS,
            "v * 0.5 of 51 * 2^-149 must round to the exact 26 * 2^-149"
        );
        let add_scaled = read("denorm_add_scaled", &mut session);
        assert_eq!(
            add_scaled[0], DENORMAL_DOUBLE_BITS,
            "scale-out/scale-in v + v must land on the exact 102 * 2^-149"
        );
        let half_scaled = read("denorm_half_scaled", &mut session);
        assert_eq!(
            half_scaled[0], DENORMAL_HALF_BITS,
            "scale-out/scale-in v * 0.5 must land on the exact 26 * 2^-149"
        );
    }
}
