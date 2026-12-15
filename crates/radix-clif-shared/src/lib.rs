//! Shared Cranelift lane ABI and JIT support.

pub mod abi;
pub mod matmul;

pub use abi::{ChunkEntry, PackedArgRepr};

use cranelift_codegen::ir::MemFlagsData;
use cranelift_codegen::isa::TargetIsa;
use cranelift_codegen::settings::{self, Configurable};

/// Byte codec of one scalar tensor cell or inline scalar parameter, mirroring
/// the CPU device's `ElementKind` scalar members. Register-vector lanes use
/// the same packed scalar-cell layout and lower through literal `VectorLane`
/// projections.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CellCodec {
    /// Boolean cell: one 0/1 byte at the start of a four-byte cell.
    Bool,
    /// Binary16 (`f16`) cell, widened exactly on load.
    F16,
    /// Bfloat16 cell, widened exactly on load.
    Bf16,
    /// Binary32 cell.
    F32,
    /// Binary64 cell.
    F64,
    /// Signed 8-bit cell.
    I8,
    /// Signed 32-bit cell.
    I32,
    /// Signed 64-bit cell.
    I64,
    /// Unsigned 8-bit cell.
    U8,
    /// Unsigned 32-bit cell.
    U32,
    /// Unsigned 64-bit cell.
    U64,
}

impl CellCodec {
    /// Cell width in bytes.
    #[must_use]
    pub const fn width(self) -> u32 {
        match self {
            Self::Bool | Self::F32 | Self::I32 | Self::U32 => 4,
            Self::F64 | Self::I64 | Self::U64 => 8,
            Self::F16 | Self::Bf16 => 2,
            Self::I8 | Self::U8 => 1,
        }
    }
}

/// Where one gather site keeps the bindings a gather-bounds fault names: the
/// ids vector and the table's leading-axis extent.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GatherSite {
    /// The launch binding of the gather's ids vector.
    pub ids: usize,
    /// The launch binding of the table's leading-axis (row) extent scalar.
    pub rows: usize,
    /// The cell codec of one id.
    pub id_codec: CellCodec,
}

/// A compiled lane-kernel chunk executor. Keep the value alive as long as the
/// entry pointer may be called: dropping it releases the executable mapping.
///
/// The image is frozen at construction (definitions are finalized before the
/// value is returned), so sharing the handle across threads is sound; the
/// owner must still outlive every call of [`LaneKernelJit::entry`].
pub struct LaneKernelJit<Entry = ChunkEntry> {
    /// Finalized executable image owning the entry's code.
    #[expect(
        dead_code,
        reason = "keeps the executable mapping behind `entry` alive"
    )]
    image: SyncFrozenImage,
    /// The finalized chunk entry inside `image`.
    entry: Entry,
    /// The body's gather sites, in lowering order, so a gather-bounds fault can
    /// name the id and row extent.
    gather: Vec<GatherSite>,
}

/// The finalized JIT image, shareable across worker threads.
///
/// # Safety
///
/// `JITModule` is `Send` but not `Sync` because building it uses interior
/// mutability. Construction finalizes all definitions before the wrapper is
/// formed, and nothing touches the module again until drop; concurrent users
/// only call the plain function pointer in generated, immutable code. The
/// owner must drop the wrapper only after every entry call has returned.
struct SyncFrozenImage(
    #[expect(dead_code, reason = "dropped last, releasing the mapping")]
    Box<cranelift_jit::JITModule>,
);

unsafe impl Send for SyncFrozenImage {}
unsafe impl Sync for SyncFrozenImage {}

impl<Entry: Copy> LaneKernelJit<Entry> {
    /// Wrap a finalized module and the chunk entry inside it.
    ///
    /// # Safety
    ///
    /// `entry` must point into `module`'s finalized code and have the
    /// signature represented by `Entry`.
    pub unsafe fn from_finalized(
        module: cranelift_jit::JITModule,
        entry: Entry,
        gather: Vec<GatherSite>,
    ) -> Self {
        Self {
            image: SyncFrozenImage(Box::new(module)),
            entry,
            gather,
        }
    }

    /// The body's gather sites, in lowering order.
    #[must_use]
    pub fn gather_sites(&self) -> &[GatherSite] {
        &self.gather
    }

    /// The compiled chunk entry. Calling it is subject to the native-boundary
    /// contract in `radix-device-cpu/src/native.rs`: live descriptor views for
    /// the whole call, writes only through scratch pointers.
    #[must_use]
    pub fn entry(&self) -> Entry {
        self.entry
    }
}

/// Host ISA flags shared with the JIT route: speed-optimized, non-PIC, no
/// colocated libcalls. Kernel bodies emit no imports; the libcall table keeps
/// Cranelift's internal fallback honest if that ever changes.
///
/// # Errors
///
/// Returns a rendered error if flag configuration or host-ISA construction fails.
pub fn host_isa() -> Result<std::sync::Arc<dyn TargetIsa>, String> {
    let mut flags = settings::builder();
    flags.set("opt_level", "speed").map_err(|e| e.to_string())?;
    flags.set("is_pic", "false").map_err(|e| e.to_string())?;
    flags
        .set("use_colocated_libcalls", "false")
        .map_err(|error| std::string::ToString::to_string(&error))?;
    cranelift_native::builder_with_options(false)
        .map_err(std::string::ToString::to_string)?
        .finish(settings::Flags::new(flags))
        .map_err(|e| e.to_string())
}

extern "C" fn faber_kernel_half_to_f32(word: u32) -> f32 {
    half_to_f32(u16::try_from(word & 0xffff).unwrap_or(0))
}

extern "C" fn faber_kernel_f32_to_half(value: f32) -> u32 {
    u32::from(f32_to_f16_rn(value))
}

/// Addresses of the libm functions a kernel body imports.
#[must_use]
pub fn libm_symbols() -> Vec<(&'static str, *const u8)> {
    unsafe extern "C" {
        fn exp(value: f64) -> f64;
        fn log(value: f64) -> f64;
        fn log10(value: f64) -> f64;
        fn sin(value: f64) -> f64;
        fn cos(value: f64) -> f64;
        fn tan(value: f64) -> f64;
        fn cbrt(value: f64) -> f64;
        fn asin(value: f64) -> f64;
        fn acos(value: f64) -> f64;
        fn atan(value: f64) -> f64;
        fn sinh(value: f64) -> f64;
        fn cosh(value: f64) -> f64;
        fn tanh(value: f64) -> f64;
        fn asinh(value: f64) -> f64;
        fn acosh(value: f64) -> f64;
        fn atanh(value: f64) -> f64;
        fn exp2(value: f64) -> f64;
        fn log2(value: f64) -> f64;
        fn expm1(value: f64) -> f64;
        fn log1p(value: f64) -> f64;
        fn hypot(y: f64, x: f64) -> f64;
        fn fmod(left: f64, right: f64) -> f64;
        fn atan2(y: f64, x: f64) -> f64;
    }
    vec![
        ("exp", exp as *const u8),
        ("log", log as *const u8),
        ("log10", log10 as *const u8),
        ("sin", sin as *const u8),
        ("cos", cos as *const u8),
        ("tan", tan as *const u8),
        ("cbrt", cbrt as *const u8),
        ("asin", asin as *const u8),
        ("acos", acos as *const u8),
        ("atan", atan as *const u8),
        ("sinh", sinh as *const u8),
        ("cosh", cosh as *const u8),
        ("tanh", tanh as *const u8),
        ("asinh", asinh as *const u8),
        ("acosh", acosh as *const u8),
        ("atanh", atanh as *const u8),
        ("exp2", exp2 as *const u8),
        ("log2", log2 as *const u8),
        ("expm1", expm1 as *const u8),
        ("log1p", log1p as *const u8),
        ("hypot", hypot as *const u8),
        ("fmod", fmod as *const u8),
        ("atan2", atan2 as *const u8),
        (
            "faber_kernel_half_to_f32",
            faber_kernel_half_to_f32 as *const u8,
        ),
        (
            "faber_kernel_f32_to_half",
            faber_kernel_f32_to_half as *const u8,
        ),
    ]
}

/// Supply known libc/libm addresses for Cranelift's lowered memory and floating-point operations.
///
/// These addresses avoid relying on dynamic lookup for the listed helpers and also satisfy
/// the explicit import-name check. `JITBuilder::with_isa` still retains its platform lookup fallback;
/// registering this table does not constrain all compiler-generated relocation targets.
#[must_use]
pub fn jit_libcall_symbols() -> Vec<(&'static str, *const u8)> {
    use std::ffi::c_void;
    unsafe extern "C" {
        fn memcpy(dest: *mut c_void, src: *const c_void, count: usize) -> *mut c_void;
        fn memmove(dest: *mut c_void, src: *const c_void, count: usize) -> *mut c_void;
        fn memset(dest: *mut c_void, byte: i32, count: usize) -> *mut c_void;
        fn memcmp(left: *const c_void, right: *const c_void, count: usize) -> i32;
        fn ceil(value: f64) -> f64;
        fn ceilf(value: f32) -> f32;
        fn floor(value: f64) -> f64;
        fn floorf(value: f32) -> f32;
        fn trunc(value: f64) -> f64;
        fn truncf(value: f32) -> f32;
        fn nearbyint(value: f64) -> f64;
        fn nearbyintf(value: f32) -> f32;
        fn fma(a: f64, b: f64, c: f64) -> f64;
        fn fmaf(a: f32, b: f32, c: f32) -> f32;
    }
    let mut symbols = vec![
        ("memcpy", memcpy as *const u8),
        ("memmove", memmove as *const u8),
        ("memset", memset as *const u8),
        ("memcmp", memcmp as *const u8),
        ("ceil", ceil as *const u8),
        ("ceilf", ceilf as *const u8),
        ("floor", floor as *const u8),
        ("floorf", floorf as *const u8),
        ("trunc", trunc as *const u8),
        ("truncf", truncf as *const u8),
        ("nearbyint", nearbyint as *const u8),
        ("nearbyintf", nearbyintf as *const u8),
        ("fma", fma as *const u8),
        ("fmaf", fmaf as *const u8),
    ];
    symbols.extend(libm_symbols());
    symbols
}

/// Dependency error text for a failed definition. Cranelift's `Display` for a
/// verifier failure is only "Verifier errors"; the decline reason must carry
/// the findings, since a verifier error is a lowering bug that otherwise
/// vanishes into a silent interpreted fallback.
#[must_use]
pub fn define_error(error: cranelift_module::ModuleError) -> String {
    match error {
        cranelift_module::ModuleError::Compilation(cranelift_codegen::CodegenError::Verifier(
            errors,
        )) => format!("verifier: {errors}"),
        other => other.to_string(),
    }
}

/// Flags for loads of launch-invariant data: the argument descriptor rows and
/// the extent words they point at. The caller keeps them valid and unchanged
/// for the whole call, so the loads cannot trap, never alias a store and may be
/// merged or hoisted out of the lane loop.
#[must_use]
pub fn descriptor_flags() -> MemFlagsData {
    MemFlagsData::new()
        .with_readonly()
        .with_notrap()
        .with_can_move()
}

// Match KIR's bit-preserving half conversion, including NaN payloads.
fn half_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exponent = u32::from((bits >> 10) & 0x1f);
    let mantissa = u32::from(bits & 0x3ff);
    match exponent {
        0 => {
            // mantissa * 2^-24, exact in f32.
            let magnitude = f32::from_bits(0x3380_0000) * mantissa as f32;
            if sign == 0 { magnitude } else { -magnitude }
        }
        0x1f => f32::from_bits(sign | 0x7f80_0000 | (mantissa << 13)),
        _ => f32::from_bits(sign | ((exponent + 112) << 23) | (mantissa << 13)),
    }
}

// Round to nearest, ties to even, as in the KIR semantics.
fn f32_to_f16_rn(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    if x.is_nan() {
        return sign | 0x7c00 | ((bits >> 13) & 0x03ff).max(0x0200) as u16;
    }
    let exponent = ((bits >> 23) & 0xff) as i32;
    let mantissa = bits & 0x7f_ffff;
    if exponent == 0xff {
        // Infinity (NaN is handled above).
        return sign | 0x7c00;
    }
    let biased = exponent - 127 + 15;
    if biased >= 0x1f {
        // Overflow to infinity (RN).
        return sign | 0x7c00;
    }
    if biased <= 0 {
        // Subnormal/zero: round the f32 mantissa into f16 subnormal bits.
        if biased < -10 {
            return sign;
        }
        let shift = 14 - biased;
        let half = mantissa | 0x80_0000;
        let rounded = half + (1 << (shift - 1)) - 1 + ((half >> shift) & 1);
        return sign | ((rounded >> shift) as u16);
    }
    let round_bits = mantissa & 0x1fff;
    let mut half_mantissa = (mantissa >> 13) as u16;
    if round_bits > 0x1000 || (round_bits == 0x1000 && (half_mantissa & 1) == 1) {
        half_mantissa += 1;
        if half_mantissa == 0x400 {
            return sign | ((biased as u16 + 1) << 10);
        }
    }
    sign | ((biased as u16) << 10) | half_mantissa
}

pub mod math;
