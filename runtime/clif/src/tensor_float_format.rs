use super::*;

/// Decode a parameterized/narrow float bridge kind code into the packed `i32` format
/// descriptor expected by `crate::param_float`: `(signed << 16) | (exp_bits << 8) | mant_bits`.
pub(super) fn float_format_from_code(code: i64) -> Option<i32> {
    if code == 8 {
        // TENSOR_KIND_BF16
        return Some((1 << 16) | (8 << 8) | 7);
    }
    if code == 15 {
        // TENSOR_KIND_F16
        return Some((1 << 16) | (5 << 8) | 10);
    }
    if code >= 256 {
        let payload = code - 256;
        if payload < (1 << 11) {
            let s = ((payload >> 10) & 1) as i32;
            let e = ((payload >> 6) & 0xf) as i32;
            let m = (payload & 0x3f) as i32;
            return Some((s << 16) | (e << 8) | m);
        }
    }
    None
}

/// The dense kind and packed float format for a float ABI code: a packed-format
/// code names binary64 storage, otherwise the dense code must be `f32` or `f64`.
pub(super) fn float_target_kind_and_format(code: i64) -> (DenseKind, i32) {
    if let Some(packed_fmt) = float_format_from_code(code) {
        return (DenseKind::F64, packed_fmt);
    }
    let target_kind = DenseKind::from_code(code)
        .unwrap_or_else(|| exit_trap(trap_text::TENSOR_STORE_ELEMENT_KIND, TrapKind::ProgramLogic));
    let packed_fmt = match target_kind {
        DenseKind::F32 => (1 << 16) | (8 << 8) | 23,
        DenseKind::F64 => (1 << 16) | (11 << 8) | 52,
        _ => exit_trap(trap_text::TENSOR_STORE_ELEMENT_KIND, TrapKind::ProgramLogic),
    };
    (target_kind, packed_fmt)
}
