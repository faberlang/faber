//! Consumer-side target profiles. Lowering and validation do not read these rows.
//! Built-in 64-bit rows share one profile: little-endian, 8-byte pointers, 16-byte stack
//! alignment, 16-byte SIMD, two fast returns, and every [`crate::capability::Feature`]. Rows
//! differ only in `red_zone_bytes`. WASM is not a LIR target, but `wasm32` is kept as a
//! consumer profile (4-byte pointers, reduced features) so [`crate::capability::report`] and
//! the oracle's `run_for_target` can report/execute against a narrowing consumer.

use crate::capability::Feature;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::fmt;

/// Stable target identifier a consumer passes to [`crate::capability::report`].
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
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

/// Target byte order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Endian {
    Little,
    Big,
}

/// Consumer hardware and ABI profile. Not stored on a LIR [`crate::program::Program`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Target {
    pub id: TargetId,
    pub ptr_bytes: u32,
    pub endian: Endian,
    pub stack_align: u32,
    pub red_zone_bytes: u32,
    /// Native SIMD vector width in bytes (`0` if scalar-only, `16` for NEON/SSE/WASM128).
    pub simd_bytes: u32,
    /// Maximum scalar return registers for [`crate::types::CallConv::FaberFast`].
    pub max_fast_returns: usize,
    /// Named operations and type families this target's backend can lower.
    pub features: BTreeSet<Feature>,
}

impl Target {
    /// Returns `true` if `feature` is supported by this target.
    pub fn supports(&self, feature: Feature) -> bool {
        self.features.contains(&feature)
    }

    /// Apple Silicon (`aarch64-apple-darwin`, AAPCS64, 128-bit NEON, 128-byte red zone).
    pub fn aarch64_apple_darwin() -> Self {
        Self {
            id: TargetId::new("aarch64-apple-darwin"),
            ptr_bytes: 8,
            endian: Endian::Little,
            stack_align: 16,
            red_zone_bytes: 128,
            simd_bytes: 16,
            max_fast_returns: 2,
            features: BTreeSet::from([
                Feature::Int64,
                Feature::IntDiv,
                Feature::Float32,
                Feature::Float64,
                Feature::I128Arith,
                Feature::Fma,
                Feature::Simd128,
                Feature::MultiReturn,
                Feature::Atomics,
                Feature::SaturatingArith,
                Feature::MulOvf64,
                Feature::FuncAddr,
            ]),
        }
    }

    /// Linux `AArch64` (`aarch64-unknown-linux-gnu`, AAPCS64, 128-bit NEON, no red zone).
    pub fn aarch64_unknown_linux_gnu() -> Self {
        Self {
            id: TargetId::new("aarch64-unknown-linux-gnu"),
            ptr_bytes: 8,
            endian: Endian::Little,
            stack_align: 16,
            red_zone_bytes: 0,
            simd_bytes: 16,
            max_fast_returns: 2,
            features: BTreeSet::from([
                Feature::Int64,
                Feature::IntDiv,
                Feature::Float32,
                Feature::Float64,
                Feature::I128Arith,
                Feature::Fma,
                Feature::Simd128,
                Feature::MultiReturn,
                Feature::Atomics,
                Feature::SaturatingArith,
                Feature::MulOvf64,
                Feature::FuncAddr,
            ]),
        }
    }

    /// Linux x86-64 (`x86_64-unknown-linux-gnu`, `SysV` AMD64 ABI, 128-byte red zone).
    pub fn x86_64_unknown_linux_gnu() -> Self {
        Self {
            id: TargetId::new("x86_64-unknown-linux-gnu"),
            ptr_bytes: 8,
            endian: Endian::Little,
            stack_align: 16,
            red_zone_bytes: 128,
            simd_bytes: 16,
            max_fast_returns: 2,
            features: BTreeSet::from([
                Feature::Int64,
                Feature::IntDiv,
                Feature::Float32,
                Feature::Float64,
                Feature::I128Arith,
                Feature::Fma,
                Feature::Simd128,
                Feature::MultiReturn,
                Feature::Atomics,
                Feature::SaturatingArith,
                Feature::MulOvf64,
                Feature::FuncAddr,
            ]),
        }
    }

    /// Windows x86-64 (`x86_64-pc-windows-msvc`, Win64 ABI, no red zone).
    pub fn x86_64_pc_windows_msvc() -> Self {
        Self {
            id: TargetId::new("x86_64-pc-windows-msvc"),
            ptr_bytes: 8,
            endian: Endian::Little,
            stack_align: 16,
            red_zone_bytes: 0,
            simd_bytes: 16,
            max_fast_returns: 2,
            features: BTreeSet::from([
                Feature::Int64,
                Feature::IntDiv,
                Feature::Float32,
                Feature::Float64,
                Feature::I128Arith,
                Feature::Fma,
                Feature::Simd128,
                Feature::MultiReturn,
                Feature::Atomics,
                Feature::SaturatingArith,
                Feature::MulOvf64,
                Feature::FuncAddr,
            ]),
        }
    }

    /// 4-byte-pointer consumer profile (`wasm32`). Not a LIR target: canonical LIR pointers
    /// stay 8 bytes and this consumer narrows (`Ptr <-> I64`, `PtrAdd`, `Load`/`Store` of
    /// `Ty::Ptr`) at its own lowering/oracle run. Omits [`Feature::I128Arith`],
    /// [`Feature::Fma`], [`Feature::Simd128`], [`Feature::Atomics`],
    /// [`Feature::SaturatingArith`], and [`Feature::MulOvf64`] so
    /// [`crate::capability::report`] names them missing for this consumer.
    pub fn wasm32() -> Self {
        Self {
            id: TargetId::new("wasm32"),
            ptr_bytes: 4,
            endian: Endian::Little,
            stack_align: 16,
            red_zone_bytes: 0,
            simd_bytes: 16,
            max_fast_returns: 2,
            features: BTreeSet::from([
                Feature::Int64,
                Feature::IntDiv,
                Feature::Float32,
                Feature::Float64,
                Feature::MultiReturn,
            ]),
        }
    }

    /// Cranelift host target (`clif-host`) used during `radix-mir-clif` migration.
    pub fn clif_host() -> Self {
        Self {
            id: TargetId::new("clif-host"),
            ptr_bytes: 8,
            endian: Endian::Little,
            stack_align: 16,
            red_zone_bytes: 0,
            simd_bytes: 16,
            max_fast_returns: 2,
            features: BTreeSet::from([
                Feature::Int64,
                Feature::IntDiv,
                Feature::Float32,
                Feature::Float64,
                Feature::I128Arith,
                Feature::Fma,
                Feature::Simd128,
                Feature::MultiReturn,
                Feature::Atomics,
                Feature::SaturatingArith,
                Feature::MulOvf64,
                Feature::FuncAddr,
            ]),
        }
    }

    /// Look up a built-in target row by its stable [`TargetId`] string.
    pub fn by_id(id: &str) -> Option<Self> {
        match id {
            "aarch64-apple-darwin" => Some(Self::aarch64_apple_darwin()),
            "aarch64-unknown-linux-gnu" => Some(Self::aarch64_unknown_linux_gnu()),
            "x86_64-unknown-linux-gnu" => Some(Self::x86_64_unknown_linux_gnu()),
            "x86_64-pc-windows-msvc" => Some(Self::x86_64_pc_windows_msvc()),
            "wasm32" => Some(Self::wasm32()),
            "clif-host" => Some(Self::clif_host()),
            _ => None,
        }
    }
}
