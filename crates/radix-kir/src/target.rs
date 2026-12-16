//! The target description: facts about a device family that builders read and
//! the validator enforces.
//!
//! ```text
//! Target { id, kind, subgroup_width, max_workgroup, max_grid, shared_bytes,
//!          shared_banks, shared_pad, vector_width_bytes, vector_align,
//!          uniform_control_required, fragments, routines, math_library, fill,
//!          features, ... }
//! ```
//!
//! * **Builders read it:** row-reduction lane width, shared padding, vector
//!   widths and the fill rules (today's 1,024-partial grid cap and
//!   8-rows-per-workgroup GEMV tile).
//! * **The validator refuses** a launch above `max_workgroup` or `max_grid`,
//!   shared or private arrays that do not fit, fragments the target lacks,
//!   and any named operation outside `features` (the capability report).
//! * **Runtime facts are matched in `faber`, never in the runtimes** (for
//!   example an AMD device reporting wave 32 on RDNA picks a different target
//!   row; it does not patch this one).
//! * **Routines are opt-in per target.** `routines` lists the
//!   [`RoutineOpKind`]/element pairs a provider serves (for example Apple's
//!   Accelerate GEMM); every builtin row is empty today. A stage that calls a
//!   routine with no row is refused by name.
//! * **Entries:** Metal (Apple GPU), NVPTX (`sm_80` and up), AMDGCN `gfx942`,
//!   WGSL, and Cranelift (subgroup width 1; the CPU has no shared memory, so
//!   shared arrays lower to per-workgroup host buffers).
//!
//! Every fact carries a source note at its definition. Facts marked
//! "unverified" are design-time figures that no code in this repository
//! confirms yet; confirm each when its printer lands.
//!
//! `features` is data: the set of named operations the target's printer is
//! expected to lower. It follows the printer notes of the design: WGSL has no
//! subgroup operations beyond the one-lane subgroup fold; the first Cranelift
//! cut is lane-grid and barrier-free. Widen a row when its printer learns the operation.
//!
//! The field-by-field source/status inventory and capability review is in
//! `crates/radix-kir/TARGET_FACTS.md`. Unverified family expectations there
//! are not claims of complete printer coverage.

use crate::capability::Feature;
use crate::fragment::{FragPrecision, FragShape, FragmentEntry};
use crate::program::RoutineOpKind;
use crate::types::ScalarType;
use radix_syntax::KernelTier;
use std::fmt;

/// A target's stable name, as programs and artifacts key it.
#[derive(
    Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize,
)]
pub struct TargetId(pub String);

impl TargetId {
    pub fn new(name: &str) -> Self {
        Self(name.to_owned())
    }
}

impl fmt::Display for TargetId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// The AMDGCN architectures with a target row.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AmdgcnArch {
    /// CDNA3 (MI300X).
    Gfx942,
}

impl AmdgcnArch {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Gfx942 => "gfx942",
        }
    }

    /// Parse the architecture spelling used by the AMD LLVM route.
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "gfx942" => Some(Self::Gfx942),
            _ => None,
        }
    }

    /// Stable KIR identity for the architecture.
    pub fn target_id(self) -> TargetId {
        TargetId::new(&format!("amdgcn-{}", self.name()))
    }

    /// Maximum from the LLVM route's `amdgpu-flat-work-group-size` contract
    /// (formerly `nvvm/target.rs::AMDGCN_MAX_WORKGROUP`). CDNA3 hardware
    /// limit: AMD Instinct MI300 ISA, kernel descriptor workgroup limits.
    pub const fn max_workgroup(self) -> u32 {
        match self {
            Self::Gfx942 => 1024,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TargetKind {
    Metal,
    Nvptx,
    Amdgcn(AmdgcnArch),
    Wgsl,
    Cranelift,
}

/// Whether a wide vector access may be issued at element alignment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VectorAlign {
    /// A vector access needs only element alignment (Metal's `packed_float4`).
    Element,
    /// A vector access needs the vector's natural alignment, which the access's
    /// `AlignFact` must prove; otherwise the printer writes scalar accesses.
    Natural,
}

/// The math library a printer lowers `Math` to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MathLibrary {
    /// MSL's `precise::` functions at the default tier, `fast::` under `relaxed`.
    MetalPreciseFast,
    /// libdevice `__nv_*`, with the fast variants under `relaxed`.
    Libdevice,
    /// `ROCm` `ocml` `__ocml_*`, with `native_*` under `relaxed`.
    Ocml,
    /// The built-in functions of the shading language.
    WgslBuiltins,
    /// The MIR runner's host math, which is exact.
    HostExact,
}

/// Shared-memory banking: bank count and bank width in bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SharedBanks {
    pub count: u32,
    pub width_bytes: u32,
}

/// Rules builders use to size their launches and tiles.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FillRules {
    /// The cap on a grid reduction's partial count.
    pub grid_partial_cap: u32,
    /// Rows one workgroup covers in the direct GEMV.
    pub gemv_rows_per_workgroup: u32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Target {
    pub id: TargetId,
    pub kind: TargetKind,
    /// Subgroup (SIMD group, warp, wave) width in lanes.
    pub subgroup_width: u32,
    /// The largest workgroup, in invocations.
    pub max_workgroup: u32,
    /// The largest grid, in workgroups per axis.
    pub max_grid: [u64; 3],
    /// Workgroup memory a kernel may use, in bytes.
    pub shared_bytes: u64,
    /// `None` when the banking is not known.
    pub shared_banks: Option<SharedBanks>,
    /// Elements of padding a builder adds per shared row (builder policy).
    pub shared_pad: u32,
    /// The widest vector access, in bytes.
    pub vector_width_bytes: u32,
    pub vector_align: VectorAlign,
    /// Barriers and subgroup operations must sit in uniform control flow.
    pub uniform_control_required: bool,
    pub fragments: Vec<FragmentEntry>,
    /// The named routines a native provider serves on this target. Empty in
    /// every builtin row: a routine stage is refused until a provider row
    /// lands.
    pub routines: Vec<RoutineEntry>,
    pub math_library: MathLibrary,
    pub fill: FillRules,
    /// The per-thread private memory a kernel may use, in bytes, when known.
    pub max_private_bytes: Option<u64>,
    /// The named operations the target's printer lowers. Each feature appears
    /// at most once; the list is a set.
    pub features: Vec<Feature>,
}

const fn frag(
    elem: ScalarType,
    tier: KernelTier,
    m: u8,
    n: u8,
    k: u8,
    precision: FragPrecision,
) -> FragmentEntry {
    FragmentEntry {
        elem,
        bits: (elem.size_bytes() * 8) as u8,
        acc: ScalarType::F32,
        tier,
        shape: FragShape { m, n, k },
        precision,
    }
}

/// An integer entry: `bits`-wide values read through the 8-bit carrier
/// `elem`, accumulated exactly in `i32`, at every tier.
const fn int_frag(elem: ScalarType, bits: u8, m: u8, n: u8, k: u8) -> FragmentEntry {
    FragmentEntry {
        elem,
        bits,
        acc: ScalarType::I32,
        tier: KernelTier::Default,
        shape: FragShape { m, n, k },
        precision: FragPrecision::Exact,
    }
}

/// A native library whose implementations serve a target's routines.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Provider {
    /// Apple's Accelerate framework (`vDSP`, `cblas`), CPU only.
    Accelerate,
}

impl Provider {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Accelerate => "accelerate",
        }
    }
}

/// One row of a target's routine table: which operation kind the provider
/// serves, at which element type, and the smallest `m*k*n` element count
/// below which the in-KIR path is expected to win (a policy floor, not a
/// fact; see [`ACCELERATE_GEMM_MIN_WORK`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RoutineEntry {
    pub op: RoutineOpKind,
    pub elem: ScalarType,
    pub provider: Provider,
    pub min_work: u64,
}

/// The smallest GEMM the Accelerate row claims to serve, in elements
/// (`m*k*n`). **Provisional:** the value is a placeholder until Part 3
/// measures the handoff against the in-KIR path on the CPU device and sets
/// it from that measurement. Nothing reads it yet.
pub const ACCELERATE_GEMM_MIN_WORK: u64 = 1;

/// The Accelerate routine rows. One row today: `Gemm` on `F32`. Returned
/// fresh each call so a caller can extend its target's table freely.
pub fn accelerate_routines() -> Vec<RoutineEntry> {
    vec![RoutineEntry {
        op: RoutineOpKind::Gemm,
        elem: ScalarType::F32,
        provider: Provider::Accelerate,
        min_work: ACCELERATE_GEMM_MIN_WORK,
    }]
}

/// Today's fill values, shared by every row: the grid partial cap is
/// `grouped_partial_rows`'s 1,024. Eight GEMV rows is a default, not a
/// universal launch fact: the retired Metal recipe selected four below 1,024
/// rows, a policy its deletion removed. See `TARGET_FACTS.md`.
const FILL: FillRules = FillRules {
    grid_partial_cap: 1024,
    gemv_rows_per_workgroup: 8,
};

const GPU_COMMON: [Feature; 13] = [
    Feature::SharedMemory,
    Feature::WorkgroupBarrier,
    Feature::SubgroupFold,
    Feature::SubgroupBroadcast,
    Feature::SubgroupShuffle,
    Feature::AtomicWorkgroup,
    Feature::AtomicDevice,
    Feature::Dot,
    Feature::IntDot,
    Feature::FloatFromBits,
    Feature::FloatToBits,
    Feature::MulHi,
    Feature::Scan,
];

fn gpu_features(extra: &[Feature]) -> Vec<Feature> {
    let mut features: Vec<Feature> = GPU_COMMON.to_vec();
    features.extend_from_slice(&[
        Feature::Decimal128,
        Feature::Packed,
        Feature::TileMma,
        Feature::Int64,
    ]);
    features.extend_from_slice(extra);
    features.sort();
    features
}

impl Target {
    /// Apple GPUs through MSL.
    ///
    /// Sources: SIMD width 32, 1,024 max threadgroup and 32 KiB threadgroup
    /// memory are the Apple GPU family limits (Metal feature set tables).
    /// `packed_float4` loads need only element alignment (the current MSL
    /// emitter relies on it). Fragments: `simdgroup_float8x8` at both tiers
    /// (KIR fragment table), plus f16 inputs accumulating to f32. No `f64`: MSL has no `double`. Grid limit
    /// and banking are unverified.
    pub fn metal() -> Self {
        Self {
            id: TargetId::new("metal"),
            kind: TargetKind::Metal,
            subgroup_width: 32,
            max_workgroup: 1024,
            max_grid: [u64::from(u32::MAX); 3], // unverified
            shared_bytes: 32 * 1024,
            shared_banks: None, // unverified
            shared_pad: 0,
            vector_width_bytes: 16,
            vector_align: VectorAlign::Element,
            uniform_control_required: false,
            fragments: vec![
                frag(
                    ScalarType::F32,
                    KernelTier::Default,
                    8,
                    8,
                    8,
                    FragPrecision::Exact,
                ),
                frag(
                    ScalarType::F32,
                    KernelTier::Relaxed,
                    8,
                    8,
                    8,
                    FragPrecision::Exact,
                ),
                frag(
                    ScalarType::F16,
                    KernelTier::Default,
                    8,
                    8,
                    8,
                    FragPrecision::Exact,
                ),
            ],
            math_library: MathLibrary::MetalPreciseFast,
            fill: FILL,
            max_private_bytes: None, // no published hard limit
            features: gpu_features(&[Feature::WideUnsignedCarrier]),
            routines: Vec::new(),
        }
    }

    /// Apple GPUs with Metal 4 tensor operations (`mpp::tensor_ops::matmul2d`):
    /// same hardware limits as [`Self::metal`] plus [`Feature::Matmul2d`].
    pub fn metal4() -> Self {
        let mut target = Self::metal();
        target.id = TargetId::new("metal4");
        target.features.push(Feature::Matmul2d);
        target
    }

    /// NVIDIA through NVPTX, `sm_80` and up.
    ///
    /// Sources: warp 32, 1,024 max block and 48 KiB default (static) shared
    /// memory per block are CUDA's documented `sm_80` limits; grid is
    /// `2^31 - 1` by `65,535` by `65,535`; 32 banks of 4 bytes; local memory
    /// is 512 KiB per thread. Vector loads need natural alignment (the PTX
    /// emitter never assumes it). Fragments: tensor cores take tf32, so the
    /// f32 entry is `tf32` `m16n8k8` at `relaxed`; f16 and bf16 inputs use
    /// exact `m16n8k16` fragments accumulating to f32. The integer entries are `mma.sync`
    /// `s8`/`u8` `m16n8k32` and `s4`/`u4` `m16n8k64` (the PTX ISA's `sm_80`
    /// shapes), exact at every tier. The `shared_pad` of 1 is the usual
    /// one-element row pad for 4-byte elements on 32 banks (builder policy,
    /// unverified here).
    pub fn nvptx_sm80() -> Self {
        Self {
            id: TargetId::new("nvptx-sm80"),
            kind: TargetKind::Nvptx,
            subgroup_width: 32,
            max_workgroup: 1024,
            max_grid: [0x7fff_ffff, 65_535, 65_535],
            shared_bytes: 48 * 1024,
            shared_banks: Some(SharedBanks {
                count: 32,
                width_bytes: 4,
            }),
            shared_pad: 1,
            vector_width_bytes: 16,
            vector_align: VectorAlign::Natural,
            uniform_control_required: false,
            fragments: vec![
                frag(
                    ScalarType::F32,
                    KernelTier::Relaxed,
                    16,
                    8,
                    8,
                    FragPrecision::Tf32,
                ),
                frag(
                    ScalarType::F16,
                    KernelTier::Default,
                    16,
                    8,
                    16,
                    FragPrecision::Exact,
                ),
                frag(
                    ScalarType::Bf16,
                    KernelTier::Default,
                    16,
                    8,
                    16,
                    FragPrecision::Exact,
                ),
                // `mma.sync` integer shapes: s8/u8 `m16n8k32`, s4/u4 `m16n8k64`.
                int_frag(ScalarType::I8, 8, 16, 8, 32),
                int_frag(ScalarType::U8, 8, 16, 8, 32),
                int_frag(ScalarType::I8, 4, 16, 8, 64),
                int_frag(ScalarType::U8, 4, 16, 8, 64),
            ],
            math_library: MathLibrary::Libdevice,
            fill: FILL,
            max_private_bytes: Some(512 * 1024),
            features: gpu_features(&[Feature::Float64]),
            routines: Vec::new(),
        }
    }

    /// AMD CDNA3 through AMDGCN, `gfx942`.
    ///
    /// Sources: wave 64 is the `+wavefrontsize64` pin in
    /// `radix-kir-llvm/src/target.rs` (the AMD port today keeps 32-lane
    /// cooperation groups on wave64; that is a builder choice, not this
    /// fact). 1,024 max workgroup and 64 KiB LDS are the CDNA3 limits.
    /// Fragments: MFMA `f32_16x16x4f32` (f32-exact) at the default tier and
    /// the `xf32` variant (`16x16x8`) from `relaxed`, and the integer MFMA
    /// `i32_16x16x32_i8` at every tier (no 4-bit MFMA exists on gfx942). No
    /// `f64`: refused pending a verified native AMDGCN path. Grid limit,
    /// banking (32 x 4 bytes) and vector alignment are unverified.
    pub fn amdgcn_gfx942() -> Self {
        Self {
            id: AmdgcnArch::Gfx942.target_id(),
            kind: TargetKind::Amdgcn(AmdgcnArch::Gfx942),
            subgroup_width: 64,
            max_workgroup: AmdgcnArch::Gfx942.max_workgroup(),
            max_grid: [u64::from(u32::MAX); 3], // unverified
            shared_bytes: 64 * 1024,
            shared_banks: Some(SharedBanks {
                count: 32,
                width_bytes: 4,
            }), // unverified
            shared_pad: 1, // unverified policy
            vector_width_bytes: 16,
            vector_align: VectorAlign::Natural,
            uniform_control_required: false,
            fragments: vec![
                frag(
                    ScalarType::F32,
                    KernelTier::Default,
                    16,
                    16,
                    4,
                    FragPrecision::Exact,
                ),
                frag(
                    ScalarType::F32,
                    KernelTier::Relaxed,
                    16,
                    16,
                    8,
                    FragPrecision::Xf32,
                ),
                // MFMA `i32_16x16x32_i8`; gfx942 has no 4-bit MFMA.
                int_frag(ScalarType::I8, 8, 16, 16, 32),
            ],
            math_library: MathLibrary::Ocml,
            fill: FILL,
            max_private_bytes: None, // unverified
            features: gpu_features(&[]),
            routines: Vec::new(),
        }
    }

    /// WebGPU through WGSL (staging only, no runtime).
    ///
    /// Sources, checked 2026-11-20 against the WebGPU spec text
    /// (<https://www.w3.org/TR/webgpu/>, section "Limits", the `Default`
    /// column of the supported-limits table): `maxComputeInvocationsPerWorkgroup`
    /// 256 (128 only in compatibility mode, which this row does not target),
    /// `maxComputeWorkgroupStorageSize` 16384 bytes and
    /// `maxComputeWorkgroupsPerDimension` 65,535 are the defaults, so the
    /// 256-invocation, 16 KiB and 65,535-per-axis values are verified. The
    /// per-axis workgroup sizes (`maxComputeWorkgroupSizeX` and `Y` 256, `Z`
    /// 64) are checked by the printer, not by this row. A device may report
    /// larger limits; this row is the portable floor, and no adapter was
    /// queried (unverified per adapter). Control flow must be uniform around
    /// barriers: the WGSL spec (<https://www.w3.org/TR/WGSL/>) gives
    /// `workgroupBarrier` the call-site requirement "must only be called from
    /// uniform control flow" at error severity (verified).
    ///
    /// The subgroup is one lane (no subgroup operations are assumed), so a
    /// subgroup fold runs on one lane over a private array: the printer
    /// lowers `SubgroupFold`, which is why it is listed. `SubgroupBroadcast`
    /// and `SubgroupShuffle` stay absent. WGSL has no `f64`, and no 64-bit
    /// integers in the core language (so no `MulHi` or `Decimal128`
    /// lowering). No fragments.
    pub fn wgsl() -> Self {
        let mut features = vec![
            Feature::SharedMemory,
            Feature::WorkgroupBarrier,
            Feature::SubgroupFold,
            Feature::AtomicWorkgroup,
            Feature::AtomicDevice,
            Feature::Dot,
            Feature::Packed,
        ];
        features.sort();
        Self {
            id: TargetId::new("wgsl"),
            kind: TargetKind::Wgsl,
            subgroup_width: 1,
            max_workgroup: 256,
            max_grid: [65_535; 3],
            shared_bytes: 16 * 1024,
            shared_banks: None,
            shared_pad: 0,
            vector_width_bytes: 16,
            vector_align: VectorAlign::Natural,
            uniform_control_required: true,
            fragments: Vec::new(),
            math_library: MathLibrary::WgslBuiltins,
            fill: FILL,
            max_private_bytes: None,
            features,
            routines: Vec::new(),
        }
    }

    /// The CPU device through Cranelift.
    ///
    /// Sources: subgroup width 1 (design). The CPU has no shared memory, so
    /// shared arrays lower to per-workgroup host buffers; the size cap is an
    /// unverified placeholder equal to the 32 KiB of the smallest GPU row. The
    /// first printer cut is lane-grid, barrier-free and one-dimensional, so
    /// barriers, subgroup broadcast and shuffle, atomics, scans and fragments
    /// are not listed. The subgroup is one lane, so a subgroup fold is a serial
    /// fold in its defined order: the printer lowers `SubgroupFold`, which is
    /// why it is listed. Workgroup size is capped at 1,024 lanes (the CPU engine's
    /// two-pass lane order); the grid is one-dimensional chunking
    /// (unverified limit).
    pub fn cranelift() -> Self {
        let mut features = vec![
            Feature::SharedMemory,
            Feature::AtomicWorkgroup,
            Feature::AtomicDevice,
            Feature::SubgroupFold,
            Feature::SubgroupBroadcast,
            Feature::SubgroupShuffle,
            Feature::Dot,
            Feature::IntDot,
            Feature::FloatFromBits,
            Feature::FloatToBits,
            Feature::MulHi,
            Feature::Decimal128,
            Feature::Packed,
            Feature::Float64,
            Feature::Int64,
            Feature::WideUnsignedCarrier,
        ];
        features.sort();
        Self {
            id: TargetId::new("cranelift"),
            kind: TargetKind::Cranelift,
            subgroup_width: 1,
            max_workgroup: 1024,
            max_grid: [u64::from(u32::MAX); 3],
            shared_bytes: 32 * 1024, // unverified
            shared_banks: None,
            shared_pad: 0,
            vector_width_bytes: 16,
            vector_align: VectorAlign::Element,
            uniform_control_required: false,
            fragments: Vec::new(),
            math_library: MathLibrary::HostExact,
            fill: FILL,
            max_private_bytes: None,
            features,
            routines: Vec::new(),
        }
    }

    /// The six built-in entries.
    pub fn builtins() -> Vec<Self> {
        vec![
            Self::metal(),
            Self::metal4(),
            Self::nvptx_sm80(),
            Self::amdgcn_gfx942(),
            Self::wgsl(),
            Self::cranelift(),
        ]
    }

    /// The built-in entry with this id.
    pub fn builtin(id: &TargetId) -> Option<Self> {
        Self::builtins().into_iter().find(|target| &target.id == id)
    }

    /// The fragment entry for `elem` at `tier`: among the entries that serve
    /// the tier, the one defined at the highest tier (so `relaxed` prefers the
    /// reduced-precision path where one exists).
    pub fn fragment(&self, elem: ScalarType, tier: KernelTier) -> Option<&FragmentEntry> {
        self.fragment_bits(elem, (elem.size_bytes() * 8) as u8, tier)
    }

    /// The fragment entry for `elem` carrying `bits`-wide values (4 for a
    /// sub-byte entry) at `tier`, chosen as [`Self::fragment`] does.
    pub fn fragment_bits(
        &self,
        elem: ScalarType,
        bits: u8,
        tier: KernelTier,
    ) -> Option<&FragmentEntry> {
        self.fragments
            .iter()
            .filter(|entry| entry.elem == elem && entry.bits == bits && entry.tier <= tier)
            .max_by_key(|entry| entry.tier)
    }

    pub fn supports(&self, feature: Feature) -> bool {
        self.features.contains(&feature)
    }

    /// The routine row serving `op` at `elem`, when the target names a
    /// provider for it.
    pub fn routine(&self, op: RoutineOpKind, elem: ScalarType) -> Option<&RoutineEntry> {
        self.routines
            .iter()
            .find(|entry| entry.op == op && entry.elem == elem)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builtins_have_distinct_ids_and_documented_facts() {
        let all = Target::builtins();
        let mut ids: Vec<_> = all.iter().map(|t| t.id.0.clone()).collect();
        ids.sort();
        ids.dedup();
        assert_eq!(ids.len(), 6);
        let metal = Target::metal();
        assert!(!metal.supports(Feature::Matmul2d));
        let metal4 = Target::metal4();
        assert_eq!(metal4.kind, TargetKind::Metal);
        assert!(metal4.supports(Feature::Matmul2d));
        assert_eq!(
            (
                metal4.subgroup_width,
                metal4.max_workgroup,
                metal4.shared_bytes
            ),
            (
                metal.subgroup_width,
                metal.max_workgroup,
                metal.shared_bytes
            )
        );
        assert_eq!(
            (
                metal.subgroup_width,
                metal.max_workgroup,
                metal.shared_bytes
            ),
            (32, 1024, 32 * 1024)
        );
        let nv = Target::nvptx_sm80();
        assert_eq!(
            (nv.subgroup_width, nv.max_workgroup, nv.shared_bytes),
            (32, 1024, 48 * 1024)
        );
        let amd = Target::amdgcn_gfx942();
        assert_eq!(
            (amd.subgroup_width, amd.max_workgroup, amd.shared_bytes),
            (64, 1024, 64 * 1024)
        );
        let wgsl = Target::wgsl();
        assert_eq!(
            (
                wgsl.max_workgroup,
                wgsl.shared_bytes,
                wgsl.uniform_control_required
            ),
            (256, 16 * 1024, true)
        );
        assert_eq!(Target::cranelift().subgroup_width, 1);
        for target in &all {
            assert_eq!(target.fill.grid_partial_cap, 1024);
            assert_eq!(target.fill.gemv_rows_per_workgroup, 8);
            assert!(Target::builtin(&target.id).is_some());
        }
    }

    #[test]
    fn fragment_tables_follow_the_design() {
        let f32_at = |target: &Target, tier| {
            target
                .fragment(ScalarType::F32, tier)
                .map(|e| (e.shape, e.precision))
        };
        let metal = Target::metal();
        for tier in [KernelTier::Default, KernelTier::Relaxed, KernelTier::Unsafe] {
            assert_eq!(
                f32_at(&metal, tier),
                Some((FragShape { m: 8, n: 8, k: 8 }, FragPrecision::Exact))
            );
        }
        let amd = Target::amdgcn_gfx942();
        assert_eq!(
            f32_at(&amd, KernelTier::Default),
            Some((FragShape { m: 16, n: 16, k: 4 }, FragPrecision::Exact))
        );
        assert_eq!(
            f32_at(&amd, KernelTier::Relaxed),
            Some((FragShape { m: 16, n: 16, k: 8 }, FragPrecision::Xf32))
        );
        assert_eq!(
            f32_at(&amd, KernelTier::Unsafe),
            Some((FragShape { m: 16, n: 16, k: 8 }, FragPrecision::Xf32))
        );
        let nv = Target::nvptx_sm80();
        assert_eq!(f32_at(&nv, KernelTier::Default), None);
        assert_eq!(
            f32_at(&nv, KernelTier::Relaxed).map(|(_, p)| p),
            Some(FragPrecision::Tf32)
        );
        for target in [Target::wgsl(), Target::cranelift()] {
            assert_eq!(target.fragments, Vec::new());
            assert_eq!(f32_at(&target, KernelTier::Unsafe), None);
        }
    }

    #[test]
    fn metal_emitter_protocol_target_descriptor_matches_target_metal() {
        let protocol_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../emitters/metal/src/protocol.fab");
        let source = std::fs::read_to_string(&protocol_path)
            .expect("emitters/metal/src/protocol.fab must exist");
        let fn_start = source
            .find("fn target_descriptor_json()")
            .expect("target_descriptor_json() missing from emitters/metal/src/protocol.fab");
        let rest = &source[fn_start..];
        let open = rest
            .find('«')
            .expect("opening guillemet missing in target_descriptor_json()");
        let after_open = &rest[open + '«'.len_utf8()..];
        let close = after_open
            .find('»')
            .expect("closing guillemet missing in target_descriptor_json()");
        let emitter_json = &after_open[..close];

        let emitter_val: serde_json::Value = serde_json::from_str(emitter_json)
            .expect("target_descriptor_json() must be valid JSON");
        let compiler_json = crate::target_codec::encode_target(&Target::metal())
            .expect("Target::metal() must encode");
        let compiler_val: serde_json::Value = serde_json::from_str(&compiler_json)
            .expect("encode_target(&Target::metal()) must be valid JSON");
        assert_eq!(
            emitter_val, compiler_val,
            "emitters/metal/src/protocol.fab target_descriptor_json() drifted from radix_kir::Target::metal()"
        );
        let decoded = crate::target_codec::decode_target(emitter_json)
            .expect("target_descriptor_json() must decode");
        assert_eq!(decoded, Target::metal());
    }
}
