//! The device float contract on Metal (kernel math tiers, operator ruling
//! 2026-10-28): what the compiler options the product uses actually give the
//! arithmetic.
//!
//! Inside a kernel a result conforms when it agrees with the reference within
//! the repo kernel tolerance (`radix_kir::KERNEL_ATOL` / `KERNEL_RTOL`).
//! The default tier is IEEE-correct; explicit relaxed/unsafe kernels use per-call
//! fast math. Two hardware tests compare each result with an f64 evaluation of
//! the same inputs.
//! The ulp figures are printed as diagnostics; the assertion is the tolerance, and
//! it goes red if the product compile path ever drifts outside it.
//!
//! * `exp_div_and_sqrt_meet_the_device_float_contract` compiles hand-written MSL
//!   (plain `/`, `sqrt`, `exp`) with the product's compile options: whole-module
//!   fast math is off, and `exp` stays inside the tolerance because of it.
//! * `fast_sqrt_meets_the_device_float_contract` checks the explicit fast MSL
//!   square-root primitive.
//!
//! Only the hardware tests need a Mac. Run them on one:
//!
//! ```text
//! cargo test -p radix-device-metal --release --test integration metal_float_contract:: -- --ignored --nocapture
//! ```

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    reason = "test data generation and ulp accounting over a known element count"
)]

#[cfg(target_os = "macos")]
mod mac {
    use radix_device_core::partition::MemoryBudget;
    use radix_device_core::registry::{DeviceRegistry, DeviceSelection};
    use radix_device_core::runtime::{Arg, LaunchGeometry, ModuleSource};
    use radix_device_core::session::DeviceSession;
    use radix_device_metal::runtime::MetalRuntime;
    use radix_device_metal::{system_devices, SystemMetalDriver};
    const COUNT: u32 = 1 << 20;
    /// The repo tolerance policy: `|got - ref| <= ATOL + RTOL * |ref|`.
    use radix_kir::{KERNEL_ATOL as ATOL, KERNEL_RTOL as RTOL};

    fn within_tolerance(got: f32, exact: f64) -> bool {
        (f64::from(got) - exact).abs() <= ATOL + RTOL * exact.abs()
    }

    const KERNEL: &[u8] = br#"
#include <metal_stdlib>
using namespace metal;
kernel void float_contract(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* out_exp [[buffer(2)]],
    device float* out_div [[buffer(3)]],
    device float* out_sqrt [[buffer(4)]],
    uint index [[thread_position_in_grid]]) {
  if (index >= 1048576u) {
    return;
  }
  out_exp[index] = exp(a[index]);
  out_div[index] = a[index] / b[index];
  out_sqrt[index] = sqrt(fabs(b[index]));
}
"#;

    struct Stream(u64);

    impl Stream {
        fn unit(&mut self) -> f64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 40) as f64 / (1u64 << 24) as f64
        }
    }

    /// The error of `got` against the exact value `exact`, in units of the f32
    /// spacing at `exact` (0.5 is the best any f32 result can do).
    fn ulp_error(got: f32, exact: f64) -> f64 {
        let nearest = exact as f32;
        let spacing = f64::from(f32::from_bits(nearest.to_bits() + 1)) - f64::from(nearest);
        (f64::from(got) - exact).abs() / spacing.abs()
    }

    fn bytes(values: &[f32]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_ne_bytes()).collect()
    }

    fn floats(raw: &[u8]) -> Vec<f32> {
        raw.chunks_exact(4)
            .map(|c| f32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    #[test]
    #[ignore = "physical Metal float-contract check: requires a real Metal device"]
    fn exp_div_and_sqrt_meet_the_device_float_contract() {
        let devices = system_devices();
        assert!(!devices.is_empty(), "no physical Metal devices enumerated");
        eprintln!("Metal device: {}", devices[0].name);
        let driver = SystemMetalDriver::open(devices[0].registry_id).expect("device opens");
        let mut registry = DeviceRegistry::new();
        registry.register(Box::new(MetalRuntime::new(driver)));
        let len = u64::from(COUNT) * 4;
        let mut session = DeviceSession::open(
            &mut registry,
            DeviceSelection::Auto,
            MemoryBudget::new(len * 5 + (1 << 20)),
        )
        .expect("the device admits");
        let module = session
            .compile(&ModuleSource::new(
                KERNEL.to_vec(),
                vec!["float_contract".into()],
            ))
            .expect("the kernel compiles");

        // `a` spans the whole usable `exp` range, so an error that grows with
        // |x| shows; `b` spans many magnitudes, so division sees varied
        // exponents and mantissas.
        let mut stream = Stream(0x9E37_79B9_7F4A_7C15);
        let a: Vec<f32> = (0..COUNT)
            .map(|_| (stream.unit() * 160.0 - 80.0) as f32)
            .collect();
        let b: Vec<f32> = (0..COUNT)
            .map(|_| {
                let scale = 2f64.powi((stream.unit() * 40.0 - 20.0) as i32);
                let value = (stream.unit() + 0.25) * scale;
                (if stream.unit() < 0.5 { -value } else { value }) as f32
            })
            .collect();

        let buffers: Vec<_> = (0..5).map(|_| session.alloc(len).unwrap()).collect();
        session.write(buffers[0], 0, &bytes(&a)).unwrap();
        session.write(buffers[1], 0, &bytes(&b)).unwrap();
        let args: Vec<_> = buffers
            .iter()
            .map(|handle| Arg::Buffer {
                id: handle.id(),
                offset_bytes: 0,
                span_bytes: len,
            })
            .collect();
        session
            .launch(
                module,
                "float_contract",
                &args,
                LaunchGeometry::new([COUNT.div_ceil(128), 1, 1], [128, 1, 1]),
            )
            .unwrap();
        session.sync().unwrap();
        let exp = floats(&session.read(buffers[2], 0, len).unwrap());
        let div = floats(&session.read(buffers[3], 0, len).unwrap());
        let sqrt = floats(&session.read(buffers[4], 0, len).unwrap());

        let mut exp_max = 0f64;
        let mut exp_worst_x = 0f32;
        let (mut exp_out, mut div_out, mut sqrt_out) = (0u32, 0u32, 0u32);
        let (mut div_inexact, mut sqrt_inexact) = (0u32, 0u32);
        for i in 0..COUNT as usize {
            let exp_ref = f64::from(a[i]).exp();
            let err = ulp_error(exp[i], exp_ref);
            if err > exp_max {
                (exp_max, exp_worst_x) = (err, a[i]);
            }
            exp_out += u32::from(!within_tolerance(exp[i], exp_ref));
            // f64 holds a quotient or root of two f32 operands with enough
            // extra bits that rounding it again to f32 equals the correctly
            // rounded f32 result.
            let quotient = f64::from(a[i]) / f64::from(b[i]);
            div_inexact += u32::from(div[i].to_bits() != (quotient as f32).to_bits());
            div_out += u32::from(!within_tolerance(div[i], quotient));
            let root = f64::from(b[i].abs()).sqrt();
            sqrt_inexact += u32::from(sqrt[i].to_bits() != (root as f32).to_bits());
            sqrt_out += u32::from(!within_tolerance(sqrt[i], root));
        }
        eprintln!(
            "exp: max {exp_max:.2} ulp (at x = {exp_worst_x}), {exp_out} of {COUNT} outside tolerance; \
             division: {div_inexact} of {COUNT} not correctly rounded, {div_out} outside tolerance; \
             sqrt: {sqrt_inexact} of {COUNT} not correctly rounded, {sqrt_out} outside tolerance"
        );
        assert_eq!(exp_out, 0, "exp must agree within atol/rtol 1e-6");
        assert_eq!(div_out, 0, "division must agree within atol/rtol 1e-6");
        assert_eq!(sqrt_out, 0, "sqrt must agree within atol/rtol 1e-6");
    }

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

    /// The values the special-case checks run over: zeros of both signs, small
    /// integers, infinities, NaN and the extremes of the normal range.
    fn special_values() -> Vec<f32> {
        vec![
            0.0,
            -0.0,
            1.0,
            -1.0,
            3.0,
            -3.0,
            0.5,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            f32::MAX,
            f32::MIN,
            f32::MIN_POSITIVE,
        ]
    }

    /// `±(0.25 + u) * 2^e`, `e` uniform in `[low, high]`.
    fn magnitude(stream: &mut Stream, low: i32, high: i32, signed: bool) -> f32 {
        let span = f64::from(high - low + 1);
        let scale = 2f64.powi((stream.unit() * span) as i32 + low);
        let value = (stream.unit() + 0.25) * scale;
        (if signed && stream.unit() < 0.5 {
            -value
        } else {
            value
        }) as f32
    }

    /// An exact-semantics expectation for a special case. NaN must come out as NaN;
    /// an infinity or a zero must match bit for bit (so the sign of an infinity or of
    /// a zero is IEEE's); anything else is inside the tolerance.
    fn check_against_ieee(what: &str, got: f32, want: f32) {
        if want.is_nan() {
            assert!(got.is_nan(), "{what}: got {got}, want NaN");
        } else if want.is_infinite() || want == 0.0 {
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "{what}: got {got}, want {want}"
            );
        } else {
            assert!(
                within_tolerance(got, f64::from(want)),
                "{what}: got {got}, want {want}"
            );
        }
    }

    const FAST_SQRT_KERNEL: &[u8] = br#"
#include <metal_stdlib>
using namespace metal;
kernel void fast_root(
    device const float* b [[buffer(0)]],
    device float* out [[buffer(1)]],
    uint index [[thread_position_in_grid]]) {
  if (index >= 1048576u) {
    return;
  }
  out[index] = fast::sqrt(b[index]);
}
"#;

    /// `fast::sqrt`, the explicit relaxed-tier form, on hardware: positive
    /// magnitudes inside the tolerance, and a negative operand, `-0`, infinity and
    /// NaN as IEEE `sqrt` gives them. A bare `sqrt` is not the same thing here: the
    /// product's compile options (fast math off) make it the correctly rounded one.
    #[test]
    #[ignore = "physical Metal float-contract check: requires a real Metal device"]
    fn fast_sqrt_meets_the_device_float_contract() {
        let special = special_values();
        let mut stream = Stream(0xD1B5_4A32_D192_ED03);
        let mut b = vec![0f32; COUNT as usize];
        b[..special.len()].copy_from_slice(&special);
        for value in b.iter_mut().skip(special.len()) {
            *value = magnitude(&mut stream, -60, 60, false);
        }
        let len = u64::from(COUNT) * 4;
        let mut session = open_session(len * 2 + (1 << 20));
        let module = session
            .compile(&ModuleSource::new(
                FAST_SQRT_KERNEL.to_vec(),
                vec!["fast_root".into()],
            ))
            .expect("the kernel compiles");
        let (input, output) = (session.alloc(len).unwrap(), session.alloc(len).unwrap());
        session.write(input, 0, &bytes(&b)).unwrap();
        let args = [input, output].map(|handle| Arg::Buffer {
            id: handle.id(),
            offset_bytes: 0,
            span_bytes: len,
        });
        session
            .launch(
                module,
                "fast_root",
                &args,
                LaunchGeometry::new([COUNT.div_ceil(128), 1, 1], [128, 1, 1]),
            )
            .unwrap();
        session.sync().unwrap();
        let root = floats(&session.read(output, 0, len).unwrap());

        let (mut out, mut inexact, mut worst) = (0u32, 0u32, 0f64);
        for index in 0..COUNT as usize {
            if index < special.len() {
                let y = special[index];
                check_against_ieee(&format!("sqrt({y})"), root[index], y.sqrt());
                continue;
            }
            let exact = f64::from(b[index]).sqrt();
            out += u32::from(!within_tolerance(root[index], exact));
            inexact += u32::from(root[index].to_bits() != (exact as f32).to_bits());
            worst = worst.max(ulp_error(root[index], exact));
        }
        eprintln!(
            "fast::sqrt: {inexact} of {COUNT} not correctly rounded (worst {worst:.2} ulp), {out} outside tolerance"
        );
        assert_eq!(out, 0, "sqrt must agree within atol/rtol 1e-6");
    }
}
