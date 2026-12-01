use super::{
    ComplexAbi, ComplexAbiLayout, carrier_alignment, component_width, decode_component,
    decode_packed, encode_component, encode_packed,
};
use radix_types::FloatFormat;

fn layout(format: FloatFormat) -> ComplexAbiLayout {
    ComplexAbiLayout::new(format).expect("byte-aligned component")
}

#[test]
fn complex_abi_layout_matches_ruled_offsets_stride_and_alignment() {
    for (format, width, alignment) in [
        (FloatFormat::F16, 2, align_of::<u16>()),
        (FloatFormat::BF16, 2, align_of::<u16>()),
        (FloatFormat::F32, 4, align_of::<f32>()),
        (FloatFormat::F64, 8, align_of::<f64>()),
    ] {
        let abi = layout(format);
        assert_eq!(abi.format(), format);
        assert_eq!(abi.component_bytes(), width, "{format:?}");
        assert_eq!(abi.real_offset(), 0, "{format:?}");
        assert_eq!(abi.imag_offset(), width, "{format:?}");
        assert_eq!(abi.size(), 2 * width, "{format:?}");
        assert_eq!(abi.stride(), 2 * width, "{format:?}");
        // Alignment is `alignof(T)` of the actual carrier, not `sizeof(T)`.
        assert_eq!(abi.alignment(), alignment, "{format:?}");
        assert_eq!(carrier_alignment(width), Some(alignment), "{format:?}");
    }
}

#[test]
fn complex_abi_refuses_component_formats_without_a_byte_carrier() {
    // `float[4, 7]` is 12 bits: no contiguous component boundary.
    let narrow = FloatFormat::new(true, 4, 7).expect("valid format");
    assert_eq!(narrow.total_bits(), 12);
    assert_eq!(component_width(narrow), None);
    assert_eq!(ComplexAbiLayout::new(narrow), None);
    assert_eq!(encode_component(1.0, narrow, false, &mut Vec::new()), None);
}

#[test]
fn complex_abi_carrier_is_a_repr_c_two_component_struct() {
    assert_eq!(size_of::<ComplexAbi<f32>>(), 8);
    assert_eq!(align_of::<ComplexAbi<f32>>(), align_of::<f32>());
    assert_eq!(core::mem::offset_of!(ComplexAbi<f32>, re), 0);
    assert_eq!(core::mem::offset_of!(ComplexAbi<f32>, im), 4);

    assert_eq!(size_of::<ComplexAbi<f64>>(), 16);
    assert_eq!(align_of::<ComplexAbi<f64>>(), align_of::<f64>());
    assert_eq!(core::mem::offset_of!(ComplexAbi<f64>, re), 0);
    assert_eq!(core::mem::offset_of!(ComplexAbi<f64>, im), 8);

    // The layout's reported alignment matches the carrier the target actually builds.
    assert_eq!(
        layout(FloatFormat::F32).alignment(),
        align_of::<ComplexAbi<f32>>()
    );
    assert_eq!(
        layout(FloatFormat::F64).alignment(),
        align_of::<ComplexAbi<f64>>()
    );
}

#[test]
fn complex_abi_refuses_alignment_without_an_established_carrier() {
    assert_eq!(carrier_alignment(3), None);
    assert_eq!(carrier_alignment(16), None);
}

#[test]
fn complex_abi_packs_real_then_imaginary_with_per_component_endianness() {
    let f32_layout = layout(FloatFormat::F32);
    let mut little = Vec::new();
    assert_eq!(
        encode_packed(1.0, 2.0, f32_layout, false, &mut little),
        Some(8)
    );
    // 1.0f32 = 0x3f800000, 2.0f32 = 0x40000000, each little-endian.
    assert_eq!(little, vec![0x00, 0x00, 0x80, 0x3f, 0x00, 0x00, 0x00, 0x40]);
    assert_eq!(decode_packed(&little, f32_layout, false), Some((1.0, 2.0)));

    let mut big = Vec::new();
    assert_eq!(encode_packed(1.0, 2.0, f32_layout, true, &mut big), Some(8));
    assert_eq!(big, vec![0x3f, 0x80, 0x00, 0x00, 0x40, 0x00, 0x00, 0x00]);
    assert_eq!(decode_packed(&big, f32_layout, true), Some((1.0, 2.0)));
}

#[test]
fn complex_abi_round_trips_every_admitted_component_width() {
    for format in [
        FloatFormat::F16,
        FloatFormat::BF16,
        FloatFormat::F32,
        FloatFormat::F64,
    ] {
        let abi = layout(format);
        for (re, im) in [(1.5, -2.25), (0.0, 0.0), (-0.0, 3.0)] {
            for big_endian in [false, true] {
                let mut bytes = Vec::new();
                assert_eq!(
                    encode_packed(re, im, abi, big_endian, &mut bytes),
                    Some(abi.size())
                );
                let (got_re, got_im) = decode_packed(&bytes, abi, big_endian).expect("round trip");
                // The component format rounds each side independently.
                let expected_re = format.decode_to_f64(format.encode_f64(re));
                let expected_im = format.decode_to_f64(format.encode_f64(im));
                assert_eq!(got_re.to_bits(), expected_re.to_bits(), "{format:?} re");
                assert_eq!(got_im.to_bits(), expected_im.to_bits(), "{format:?} im");
            }
        }
    }
}

#[test]
fn complex_abi_refuses_partial_or_oversized_elements() {
    let f64_layout = layout(FloatFormat::F64);
    // A half element and an element plus a trailing byte both fail closed.
    assert_eq!(decode_packed(&[0; 8], f64_layout, false), None);
    assert_eq!(decode_packed(&[0; 17], f64_layout, false), None);
    assert_eq!(decode_component(&[0; 7], FloatFormat::F64, false), None);
    assert_eq!(decode_component(&[0; 9], FloatFormat::F64, false), None);
}
