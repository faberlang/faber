//! Versioned, canonical JSON codec for complete KIR target descriptions.
//!
//! Table order is preserved: fragment and routine lookup uses the first matching
//! row in some cases, so sorting a descriptor would change its meaning.
//!
//! Schema 1 keeps historical fragment spellings so existing descriptors and
//! consumers stay valid:
//! - `"precision": "tf32"` is NVIDIA's 19-bit TensorFloat-32
//!   ([`FragPrecision::Tf32`]), not surface Faber `tf32` (IEEE binary32
//!   `tensor<f32>`). Decode also accepts the unambiguous alias `nvidia_tf32`.
//! - A 4-bit integer MMA fragment is `"elem": "i8"` or `"u8"` with `"bits": 4`
//!   (the 8-bit carrier the sub-byte values are read through). Decode also
//!   accepts `"elem": "i4"` or `"u4"` when `bits` is 4, mapping them onto
//!   those same carriers.

use crate::capability::Feature;
use crate::fragment::{FragPrecision, FragShape, FragmentEntry};
use crate::program::RoutineOpKind;
use crate::target::{
    AmdgcnArch, FillRules, MathLibrary, Provider, RoutineEntry, SharedBanks, Target, TargetId,
    TargetKind, VectorAlign,
};
use crate::types::ScalarType;
use radix_syntax::KernelTier;
use serde::{Deserialize, Serialize};
use std::fmt;

/// The only version accepted by this codec.
pub const TARGET_SCHEMA_VERSION: u32 = 1;

/// Schema-1 precision tag for NVIDIA TensorFloat-32. See the module docs.
pub const NVIDIA_TF32_WIRE: &str = "tf32";
/// Unambiguous decode alias for [`NVIDIA_TF32_WIRE`]. Encode does not emit it.
pub const NVIDIA_TF32_ALIAS: &str = "nvidia_tf32";
/// Schema-1 element tag for a signed 4-bit MMA fragment (`bits` is 4).
pub const SIGNED_4BIT_WIRE: &str = "i8";
/// Decode alias for [`SIGNED_4BIT_WIRE`] when `bits` is 4.
pub const SIGNED_4BIT_ALIAS: &str = "i4";
/// Schema-1 element tag for an unsigned 4-bit MMA fragment (`bits` is 4).
pub const UNSIGNED_4BIT_WIRE: &str = "u8";
/// Decode alias for [`UNSIGNED_4BIT_WIRE`] when `bits` is 4.
pub const UNSIGNED_4BIT_ALIAS: &str = "u4";

/// A malformed, unsupported, or invalid descriptor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TargetCodecError {
    Malformed(String),
    UnsupportedSchema(u64),
    UnknownTag { field: &'static str, tag: String },
    Invalid(&'static str),
}
impl fmt::Display for TargetCodecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for TargetCodecError {}

fn required_option<'de, D, T>(deserializer: D) -> Result<Option<T>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Deserialize<'de>,
{
    Option::deserialize(deserializer)
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Wire {
    schema: u32,
    id: String,
    kind: String,
    subgroup_width: u32,
    max_workgroup: u32,
    max_grid: [u64; 3],
    shared_bytes: u64,
    #[serde(deserialize_with = "required_option")]
    shared_banks: Option<Banks>,
    shared_pad: u32,
    vector_width_bytes: u32,
    vector_align: String,
    uniform_control_required: bool,
    fragments: Vec<Fragment>,
    routines: Vec<Routine>,
    math_library: String,
    fill: Fill,
    #[serde(deserialize_with = "required_option")]
    max_private_bytes: Option<u64>,
    features: Vec<String>,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Banks {
    count: u32,
    width_bytes: u32,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Fill {
    grid_partial_cap: u32,
    gemv_rows_per_workgroup: u32,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Fragment {
    elem: String,
    bits: u8,
    acc: String,
    tier: String,
    shape: Shape,
    precision: String,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Shape {
    m: u8,
    n: u8,
    k: u8,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Routine {
    op: String,
    elem: String,
    provider: String,
    min_work: u64,
}

macro_rules! tags {
    ($to:ident, $from:ident, $ty:ty, $field:literal, { $($variant:path => $tag:literal),+ $(,)? }) => {
        fn $to(v: $ty) -> &'static str { match v { $($variant => $tag),+ } }
        fn $from(s: &str) -> Result<$ty, TargetCodecError> { match s { $($tag => Ok($variant),)+ _ => Err(TargetCodecError::UnknownTag { field: $field, tag: s.to_owned() }) } }
    }
}
const AMD_GFX942: TargetKind = TargetKind::Amdgcn(AmdgcnArch::Gfx942);
tags!(kind_name, kind, TargetKind, "kind", { TargetKind::Metal => "metal", TargetKind::Nvptx => "nvptx", AMD_GFX942 => "amdgcn-gfx942", TargetKind::Wgsl => "wgsl", TargetKind::Cranelift => "cranelift" });
tags!(align_name, align, VectorAlign, "vector_align", { VectorAlign::Element => "element", VectorAlign::Natural => "natural" });
tags!(math_name, math, MathLibrary, "math_library", { MathLibrary::MetalPreciseFast => "metal-precise-fast", MathLibrary::Libdevice => "libdevice", MathLibrary::Ocml => "ocml", MathLibrary::WgslBuiltins => "wgsl-builtins", MathLibrary::HostExact => "host-exact" });
tags!(tier_name, tier, KernelTier, "tier", { KernelTier::Default => "default", KernelTier::Relaxed => "relaxed", KernelTier::Unsafe => "unsafe" });
fn precision_name(v: FragPrecision) -> &'static str {
    match v {
        FragPrecision::Exact => "exact",
        FragPrecision::Xf32 => "xf32",
        FragPrecision::Tf32 => NVIDIA_TF32_WIRE,
    }
}
fn precision(s: &str) -> Result<FragPrecision, TargetCodecError> {
    match s {
        "exact" => Ok(FragPrecision::Exact),
        "xf32" => Ok(FragPrecision::Xf32),
        tag if tag == NVIDIA_TF32_WIRE || tag == NVIDIA_TF32_ALIAS => Ok(FragPrecision::Tf32),
        _ => Err(TargetCodecError::UnknownTag {
            field: "precision",
            tag: s.to_owned(),
        }),
    }
}
fn fragment_elem(tag: &str, bits: u8) -> Result<ScalarType, TargetCodecError> {
    if bits == 4 && tag == SIGNED_4BIT_ALIAS {
        return Ok(ScalarType::I8);
    }
    if bits == 4 && tag == UNSIGNED_4BIT_ALIAS {
        return Ok(ScalarType::U8);
    }
    if tag == SIGNED_4BIT_ALIAS || tag == UNSIGNED_4BIT_ALIAS {
        return Err(TargetCodecError::Invalid("fragment"));
    }
    scalar(tag)
}
tags!(provider_name, provider, Provider, "provider", { Provider::Accelerate => "accelerate" });
tags!(op_name, op, RoutineOpKind, "op", { RoutineOpKind::Gemm => "gemm" });
tags!(scalar_name, scalar, ScalarType, "scalar", { ScalarType::F32 => "f32", ScalarType::F64 => "f64", ScalarType::F16 => "f16", ScalarType::Bf16 => "bf16", ScalarType::I8 => "i8", ScalarType::I16 => "i16", ScalarType::I32 => "i32", ScalarType::I64 => "i64", ScalarType::U8 => "u8", ScalarType::U16 => "u16", ScalarType::U32 => "u32", ScalarType::U64 => "u64", ScalarType::Bool => "bool", ScalarType::B8 => "b8", ScalarType::B16 => "b16", ScalarType::B32 => "b32", ScalarType::B64 => "b64" });
tags!(feature_name, feature, Feature, "feature", { Feature::SharedMemory => "shared-memory", Feature::WorkgroupBarrier => "workgroup-barrier", Feature::SubgroupFold => "subgroup-fold", Feature::SubgroupBroadcast => "subgroup-broadcast", Feature::SubgroupShuffle => "subgroup-shuffle", Feature::AtomicWorkgroup => "atomic-workgroup", Feature::AtomicDevice => "atomic-device", Feature::TileMma => "tile-mma", Feature::Matmul2d => "matmul2d", Feature::Dot => "dot", Feature::IntDot => "int-dot", Feature::FloatFromBits => "float-from-bits", Feature::FloatToBits => "float-to-bits", Feature::MulHi => "mul-hi", Feature::Decimal128 => "decimal128", Feature::Packed => "packed", Feature::Float64 => "float64", Feature::Int64 => "int64", Feature::WideIntegerCarrier => "wide-integer-carrier", Feature::WideUnsignedCarrier => "wide-unsigned-carrier", Feature::Scan => "scan" });

fn validate(t: &Target) -> Result<(), TargetCodecError> {
    if t.id.0.is_empty() {
        return Err(TargetCodecError::Invalid("empty id"));
    }
    let mut seen = std::collections::BTreeSet::new();
    for feature in &t.features {
        if !seen.insert(*feature) {
            return Err(TargetCodecError::Invalid("duplicate feature"));
        }
    }
    if t.subgroup_width == 0
        || t.max_workgroup == 0
        || t.subgroup_width > t.max_workgroup
        || t.max_grid.contains(&0)
    {
        return Err(TargetCodecError::Invalid("launch limits"));
    }
    if t.vector_width_bytes == 0 || !t.vector_width_bytes.is_power_of_two() {
        return Err(TargetCodecError::Invalid("vector width"));
    }
    if let Some(b) = t.shared_banks {
        if b.count == 0 || b.width_bytes == 0 {
            return Err(TargetCodecError::Invalid("shared banks"));
        }
    }
    if t.fill.grid_partial_cap == 0 || t.fill.gemv_rows_per_workgroup == 0 {
        return Err(TargetCodecError::Invalid("fill rules"));
    }
    for f in &t.fragments {
        let integer = matches!(f.elem, ScalarType::I8 | ScalarType::U8);
        let floating = f.elem.is_float();
        let width_ok = u32::from(f.bits) == f.elem.size_bytes() * 8 || (integer && f.bits == 4);
        let precision_ok = if integer {
            f.acc == ScalarType::I32 && f.precision == FragPrecision::Exact
        } else {
            floating
                && f.acc == ScalarType::F32
                && (f.precision == FragPrecision::Exact
                    || (f.elem == ScalarType::F32 && f.tier >= KernelTier::Relaxed))
        };
        if !width_ok || !precision_ok || f.shape.m == 0 || f.shape.n == 0 || f.shape.k == 0 {
            return Err(TargetCodecError::Invalid("fragment"));
        }
    }
    Ok(())
}

/// Encode a descriptor, refusing any descriptor the decoder would reject.
/// A feature listed more than once is refused, because `features` is a set.
pub fn encode_target(target: &Target) -> Result<String, TargetCodecError> {
    validate(target)?;
    let w = Wire {
        schema: TARGET_SCHEMA_VERSION,
        id: target.id.0.clone(),
        kind: kind_name(target.kind).into(),
        subgroup_width: target.subgroup_width,
        max_workgroup: target.max_workgroup,
        max_grid: target.max_grid,
        shared_bytes: target.shared_bytes,
        shared_banks: target.shared_banks.map(|b| Banks {
            count: b.count,
            width_bytes: b.width_bytes,
        }),
        shared_pad: target.shared_pad,
        vector_width_bytes: target.vector_width_bytes,
        vector_align: align_name(target.vector_align).into(),
        uniform_control_required: target.uniform_control_required,
        fragments: target
            .fragments
            .iter()
            .map(|f| Fragment {
                elem: scalar_name(f.elem).into(),
                bits: f.bits,
                acc: scalar_name(f.acc).into(),
                tier: tier_name(f.tier).into(),
                shape: Shape {
                    m: f.shape.m,
                    n: f.shape.n,
                    k: f.shape.k,
                },
                precision: precision_name(f.precision).into(),
            })
            .collect(),
        routines: target
            .routines
            .iter()
            .map(|r| Routine {
                op: op_name(r.op).into(),
                elem: scalar_name(r.elem).into(),
                provider: provider_name(r.provider).into(),
                min_work: r.min_work,
            })
            .collect(),
        math_library: math_name(target.math_library).into(),
        fill: Fill {
            grid_partial_cap: target.fill.grid_partial_cap,
            gemv_rows_per_workgroup: target.fill.gemv_rows_per_workgroup,
        },
        max_private_bytes: target.max_private_bytes,
        features: target
            .features
            .iter()
            .map(|f| feature_name(*f).into())
            .collect(),
    };
    let text = serde_json::to_string(&w).map_err(|e| TargetCodecError::Malformed(e.to_string()))?;
    // Keep the two entry points in agreement even when the schema evolves.
    if decode_target(&text)? != *target {
        return Err(TargetCodecError::Invalid("encoder/decoder disagreement"));
    }
    Ok(text)
}

/// Decode a descriptor after checking its schema version and all tags and limits.
pub fn decode_target(text: &str) -> Result<Target, TargetCodecError> {
    let value: serde_json::Value =
        serde_json::from_str(text).map_err(|e| TargetCodecError::Malformed(e.to_string()))?;
    let version = value
        .get("schema")
        .and_then(serde_json::Value::as_u64)
        .ok_or_else(|| TargetCodecError::Malformed("missing or invalid schema".into()))?;
    if version != u64::from(TARGET_SCHEMA_VERSION) {
        return Err(TargetCodecError::UnsupportedSchema(version));
    }
    let w: Wire =
        serde_json::from_str(text).map_err(|e| TargetCodecError::Malformed(e.to_string()))?;
    let target = Target {
        id: TargetId(w.id),
        kind: kind(&w.kind)?,
        subgroup_width: w.subgroup_width,
        max_workgroup: w.max_workgroup,
        max_grid: w.max_grid,
        shared_bytes: w.shared_bytes,
        shared_banks: w.shared_banks.map(|b| SharedBanks {
            count: b.count,
            width_bytes: b.width_bytes,
        }),
        shared_pad: w.shared_pad,
        vector_width_bytes: w.vector_width_bytes,
        vector_align: align(&w.vector_align)?,
        uniform_control_required: w.uniform_control_required,
        fragments: w
            .fragments
            .into_iter()
            .map(|f| {
                Ok(FragmentEntry {
                    elem: fragment_elem(&f.elem, f.bits)?,
                    bits: f.bits,
                    acc: scalar(&f.acc)?,
                    tier: tier(&f.tier)?,
                    shape: FragShape {
                        m: f.shape.m,
                        n: f.shape.n,
                        k: f.shape.k,
                    },
                    precision: precision(&f.precision)?,
                })
            })
            .collect::<Result<_, TargetCodecError>>()?,
        routines: w
            .routines
            .into_iter()
            .map(|r| {
                Ok(RoutineEntry {
                    op: op(&r.op)?,
                    elem: scalar(&r.elem)?,
                    provider: provider(&r.provider)?,
                    min_work: r.min_work,
                })
            })
            .collect::<Result<_, TargetCodecError>>()?,
        math_library: math(&w.math_library)?,
        fill: FillRules {
            grid_partial_cap: w.fill.grid_partial_cap,
            gemv_rows_per_workgroup: w.fill.gemv_rows_per_workgroup,
        },
        max_private_bytes: w.max_private_bytes,
        features: w
            .features
            .iter()
            .map(|f| feature(f))
            .collect::<Result<_, _>>()?,
    };
    validate(&target)?;
    Ok(target)
}
