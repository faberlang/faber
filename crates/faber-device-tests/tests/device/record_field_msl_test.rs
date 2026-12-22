//! gpu-reset Q02: the record-field fixtures for a kernel that reads
//! record-element tensor fields. The fixtures are shared with the hardware test
//! (`record_field_hw_test`).

/// Bytes per row: `f16` at 0, `i8 x 4` at 2, `u8` at 6, `u8 x 3` at 7.
pub(super) const ROW: usize = 10;

/// Finite and non-finite half bit patterns the rows cycle through: 1.0, -2.0,
/// 0.5, 10.0, -0.25, the largest finite half, the smallest normal, the
/// smallest subnormal, -0.0, +inf, -inf, a quiet NaN and a value with no short
/// binary form.
pub(super) const SCALES: [u16; 13] = [
    0x3c00, 0xc000, 0x3800, 0x4900, 0xb400, 0x7bff, 0x0400, 0x0001, 0x8000, 0x7c00, 0xfc00, 0x7e00,
    0x2e66,
];

/// Row `r`: a scale from the cycle, signed bytes that cross -128, -1, 0 and
/// 127, a tag and three extras that cross 127 (so a sign extension of a `u8`
/// would show).
pub(super) fn row(r: usize) -> [u8; ROW] {
    let mut bytes = [0_u8; ROW];
    bytes[..2].copy_from_slice(&SCALES[r % SCALES.len()].to_le_bytes());
    for j in 0..4 {
        bytes[2 + j] = ((r * 37 + j * 53 + 128) % 256) as u8;
    }
    bytes[6] = ((r * 11 + 129) % 256) as u8;
    for k in 0..3 {
        bytes[7 + k] = ((r * 5 + k * 61 + 120) % 256) as u8;
    }
    bytes
}

pub(super) fn rows(count: usize) -> Vec<[u8; ROW]> {
    (0..count).map(row).collect()
}

/// The IEEE half `bits` widened to f64 (exact), the independent decoder the
/// fixtures check both devices against.
pub(super) fn half_to_f64(bits: u16) -> f64 {
    let sign = if bits & 0x8000 == 0 { 1.0 } else { -1.0 };
    let exponent = i32::from((bits >> 10) & 0x1f);
    let fraction = f64::from(bits & 0x3ff);
    match exponent {
        0 => sign * fraction * 2.0_f64.powi(-24),
        31 if fraction == 0.0 => sign * f64::INFINITY,
        31 => f64::NAN,
        _ => sign * (1.0 + fraction / 1024.0) * 2.0_f64.powi(exponent - 15),
    }
}

/// The program over `count` rows. `decode` is an ordinary function taking the
/// record by value; `shift` moves the array positions (the operand).
pub(super) fn program(count: usize) -> String {
    let bytes = rows(count)
        .iter()
        .flatten()
        .map(|byte| format!("{byte:02x}"))
        .collect::<Vec<_>>()
        .join(" ");
    format!(
        r#"import from "norma:console"

class Block {{
    let f16 scale
    let list<i8, size 4> values
    let u8 tag
    let list<u8, size 3> extras
}}

@ kernel
fn decode(Block b, i32 k) → f32 {{
    return (b.scale ↦ f32) * (b.values[k] ↦ f32) + (b.extras[k % 3] ↦ f32)
}}

@ kernel
@ public
fn widen_scale(tensor<Block, [{count}]> blocks, mut tensor<f32, [{count}]> out) → void {{
    for from blocks at [i] thread lane let b {{
        out[[i]] ← b.scale ↦ f32
    }}
}}

@ kernel
@ public
fn signed_bytes(tensor<Block, [{count}]> blocks, mut tensor<i32, [{count}]> signed, mut tensor<f32, [{count}]> floats, mut tensor<i32, [{count}]> tags) → void {{
    for from blocks at [i] thread lane let b {{
        let i32 k ← i % 4
        signed[[i]] ← b.values[k] ↦ i32
        floats[[i]] ← b.values[3 - k] ↦ f32
        tags[[i]] ← b.tag ↦ i32
    }}
}}

@ kernel
@ public
fn decode_all(tensor<Block, [{count}]> blocks, tensor<i32, [{count}]> positions, mut tensor<f32, [{count}]> out) → void {{
    for from blocks at [i] thread lane let b {{
        let i32 k ← positions[[i]]
        out[[i]] ← decode(b, k)
    }}
}}

@ cli "q02-record-fields"
@ operand signed shift
main args args {{
    let signed shift ← args.shift
    let list<b8> raw ← |{bytes}|
    let tensor<Block, [{count}]> blocks ← raw ↦ tensor<Block, [{count}]> via le
    mut tensor<f32, [{count}]> scales ← tf32[{count}] {{}}
    widen_scale(blocks, mut scales)
    mut tensor<i32, [{count}]> signed ← tensor<i32, [{count}]> {{}}
    mut tensor<f32, [{count}]> floats ← tf32[{count}] {{}}
    mut tensor<i32, [{count}]> tags ← tensor<i32, [{count}]> {{}}
    signed_bytes(blocks, mut signed, mut floats, mut tags)
    mut tensor<f32, [{count}]> decoded ← tf32[{count}] {{}}
    mut tensor<i32, [{count}]> positions ← tensor<i32, [{count}]> {{}}
    for range 0‥{count} let i {{
        positions[[i]] ← ((i % 4) + shift) ↦ i32
    }}
    decode_all(blocks, positions, mut decoded)
    for range 0‥{count} let i {{
        console.print("§"(scales[[i]]))
        console.print("§"(signed[[i]]))
        console.print("§"(floats[[i]]))
        console.print("§"(tags[[i]]))
        console.print("§"(decoded[[i]]))
    }}
}}
"#
    )
}

/// Preserve every diagnostic field for physical-device failure receipts.
pub(super) fn render_diagnostics(
    diagnostics: &[radix::module::diagnostics::Diagnostic],
) -> Vec<String> {
    diagnostics.iter().map(|d| format!("{d:?}")).collect()
}

#[test]
fn diagnostic_receipt_includes_code_and_source() {
    let mut diagnostic = radix::module::diagnostics::Diagnostic::error("fixture failure");
    diagnostic.code = Some("E0877");
    diagnostic.file = "main.fab".into();
    diagnostic.source_line = Some("console.print(value)".into());
    let receipt = render_diagnostics(&[diagnostic]);
    assert_eq!(receipt.len(), 1);
    // ALLOW_DIAGNOSTIC_RENDER_TEXT: this test verifies the failure receipt renderer.
    assert!(receipt[0].contains("E0877"));
    assert!(receipt[0].contains("main.fab"));
    assert!(receipt[0].contains("console.print(value)"));
}
