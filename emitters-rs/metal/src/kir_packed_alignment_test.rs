use super::*;

#[test]
fn aligned_packed_loads_use_direct_halfword_and_word_accesses() {
    for (width, align, direct) in [
        (AccessWidth::W2, 2, Some("device const ushort*")),
        (AccessWidth::W4, 4, Some("device const uint*")),
        (AccessWidth::W2, 1, None),
        (AccessWidth::W2, 3, None),
        (AccessWidth::W4, 2, None),
    ] {
        let mut k = KernelBuilder::new("k");
        k.param(radix_kir::Param::Buffer {
            name: "p".into(),
            elem: radix_kir::types::ElemType::Packed(radix_kir::types::Packed {
                bits: 8,
                block: 1,
            }),
            access: Access::Read,
            align: radix_kir::AlignFact::Element,
        });
        let out = k.buffer("out", ScalarType::U32, Access::Write);
        let value = k.bind(expr::packed_load_aligned(
            expr::buffer_at("p", lit_u32(0)),
            width,
            radix_kir::AlignFact::Bytes(align),
        ));
        k.store(out.at(lit_u32(0)), value);
        let printed = print(&program_of(k.finish())).expect("packed load prints");
        let text = text(&printed);
        if let Some(direct) = direct {
            assert!(text.contains(direct), "{text}");
            assert!(!text.contains("kir_packed"), "{text}");
        } else {
            assert!(text.contains("kir_packed"), "{text}");
            assert!(!text.contains("reinterpret_cast<device const"), "{text}");
        }
    }
}
