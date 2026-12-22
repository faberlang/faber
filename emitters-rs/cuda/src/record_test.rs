//! A record parameter is one aligned inline `.b8` parameter of its layout size,
//! whatever its field count; the fields a kernel reads are loaded with
//! `ld.param` from their byte offsets in the prologue.
//! A flattened class parameter hands the printer one buffer per live tensor
//! field beside that record of the live scalar and vector fields.

use crate::PtxPrinter;
use radix_kir::build::expr::{add, extract, field_of, lit_u32};
use radix_kir::build::{KernelBuilder, ProgramBuilder};
use radix_kir::param::{Access, BoundParam};
use radix_kir::printer::{BindingSource, Printer};
use radix_kir::types::{Field, Record, Type, VectorWidth};
use radix_kir::{KernelTier, Launch, ScalarType, Size, Target};

#[test]
fn a_record_parameter_is_one_inline_argument_read_by_field_offset() {
    let fields = (0..40)
        .map(|index| Field {
            name: format!("f{index}"),
            offset: 4 * index,
            ty: Type::Scalar(ScalarType::F32),
        })
        .collect();
    let record = Record {
        name: "wide".to_owned(),
        size: 160,
        align: 4,
        fields,
    };
    assert!(record.is_consistent());
    let target = Target::nvptx_sm80();
    let mut k = KernelBuilder::new("wide");
    let out = k.buffer("out", ScalarType::F32, Access::Write);
    k.scalar("p", Type::Record(record));
    k.store(
        out.at(lit_u32(0)),
        add(field_of("p", "f3"), field_of("p", "f39")),
    );
    let mut p = ProgramBuilder::new("t", &target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    let printed = PtxPrinter::nvptx()
        .print(&p.build(), &target)
        .expect("prints");
    let text = printed.artifact.text().unwrap();
    // Two bindings: the buffer pointer and the one inline record.
    let stage = &printed.stages[0];
    assert_eq!(stage.bindings.len(), 2, "{text}");
    assert_eq!(
        stage
            .bindings
            .iter()
            .filter(|binding| matches!(
                &binding.source,
                BindingSource::Param(BoundParam::Scalar { .. })
            ))
            .count(),
        1
    );
    assert_eq!(text.matches(".param .u64").count(), 1, "{text}");
    assert!(
        text.contains(".param .align 4 .b8 kir_wide_p1[160]"),
        "the record is not one 160-byte inline parameter:\n{text}"
    );
    // Only the two fields read are loaded, at their byte offsets.
    assert!(
        text.contains("ld.param.f32 %f1, [kir_wide_p1+12];"),
        "{text}"
    );
    assert!(
        text.contains("ld.param.f32 %f2, [kir_wide_p1+156];"),
        "{text}"
    );
    assert_eq!(text.matches("ld.global.f32").count(), 0, "{text}");
}

/// The shape kir-lower hands the device printers for a class kernel
/// parameter: one buffer per live tensor field (read-only for a `let` field,
/// read-write for a `mut` field), the live scalar and vector fields packed
/// into one record scalar, dead fields absent. Each tensor field is a `.u64`
/// pointer and the record is one inline parameter; the vector field's lanes
/// load individually from their byte offsets and the `mut` field's buffer
/// takes stores.
#[test]
fn a_flattened_class_bundle_binds_each_tensor_field_beside_the_packed_record() {
    let record = Record {
        name: "cfg".to_owned(),
        size: 16,
        align: 8,
        fields: vec![
            Field {
                name: "eps".to_owned(),
                offset: 0,
                ty: Type::Scalar(ScalarType::F32),
            },
            Field {
                name: "pair".to_owned(),
                offset: 8,
                ty: Type::Vector {
                    elem: ScalarType::F32,
                    width: VectorWidth::W2,
                },
            },
        ],
    };
    assert!(record.is_consistent());
    let target = Target::nvptx_sm80();
    let mut k = KernelBuilder::new("bundle");
    let weights = k.buffer("weights", ScalarType::F32, Access::Read);
    let slot = k.buffer("slot", ScalarType::F32, Access::ReadWrite);
    k.scalar("cfg", Type::Record(record));
    k.store(
        slot.at(lit_u32(0)),
        add(field_of("cfg", "eps"), weights.load(lit_u32(0))),
    );
    k.store(slot.at(lit_u32(1)), extract(field_of("cfg", "pair"), 0));
    let mut p = ProgramBuilder::new("t", &target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    let printed = PtxPrinter::nvptx()
        .print(&p.build(), &target)
        .expect("prints");
    let text = printed.artifact.text().unwrap();
    // Three bindings: the read-only tensor field and the read-write one as
    // pointers, and the packed record inline.
    let stage = &printed.stages[0];
    assert_eq!(stage.bindings.len(), 3, "{text}");
    assert_eq!(
        stage
            .bindings
            .iter()
            .filter(|binding| matches!(
                &binding.source,
                BindingSource::Param(BoundParam::Buffer { .. })
            ))
            .count(),
        2
    );
    assert_eq!(
        stage
            .bindings
            .iter()
            .filter(|binding| matches!(
                &binding.source,
                BindingSource::Param(BoundParam::Scalar { .. })
            ))
            .count(),
        1
    );
    assert_eq!(text.matches(".param .u64").count(), 2, "{text}");
    assert!(
        text.contains(".param .align 8 .b8 kir_bundle_p2[16]"),
        "the record is not one 16-byte inline parameter:\n{text}"
    );
    // The scalar field and both lanes of the vector field load at their byte
    // offsets; nothing else is read from the record.
    assert!(
        text.contains("ld.param.f32 %f1, [kir_bundle_p2+0];"),
        "{text}"
    );
    assert!(
        text.contains("ld.param.f32 %f2, [kir_bundle_p2+8];"),
        "{text}"
    );
    assert!(
        text.contains("ld.param.f32 %f3, [kir_bundle_p2+12];"),
        "{text}"
    );
    // One buffer load (`weights`); the record's three values are parameter
    // loads.
    assert_eq!(text.matches("ld.global.f32").count(), 1, "{text}");
    assert_eq!(text.matches("ld.param.f32").count(), 3, "{text}");
    // Both stores land in the `mut` field's buffer.
    assert_eq!(text.matches("st.global.f32").count(), 2, "{text}");
}

#[test]
fn a_record_parameter_promotes_signed_and_unsigned_narrow_fields() {
    use radix_kir::build::expr::convert;
    let record = Record {
        name: "narrow".into(),
        size: 4,
        align: 2,
        fields: vec![
            Field {
                name: "signed".into(),
                offset: 0,
                ty: Type::Scalar(ScalarType::I16),
            },
            Field {
                name: "unsigned".into(),
                offset: 2,
                ty: Type::Scalar(ScalarType::U16),
            },
        ],
    };
    let target = Target::nvptx_sm80();
    let mut kernel = KernelBuilder::new("narrow_record");
    let out = kernel.buffer("out", ScalarType::U32, Access::Write);
    kernel.scalar("cfg", Type::Record(record));
    kernel.store(
        out.at(lit_u32(0)),
        convert(field_of("cfg", "signed"), ScalarType::U32),
    );
    kernel.store(
        out.at(lit_u32(1)),
        convert(field_of("cfg", "unsigned"), ScalarType::U32),
    );
    let mut program = ProgramBuilder::new("narrow_record", &target, KernelTier::Default);
    program.stage(kernel.finish(), Launch::linear(Size::lit(2), Size::lit(1)));
    let printed = PtxPrinter::nvptx()
        .print(&program.build(), &target)
        .expect("prints");
    let text = printed.artifact.text().unwrap();
    assert!(
        text.contains(".param .align 2 .b8 kir_narrow_record_p1[4]"),
        "{text}"
    );
    assert!(
        text.contains("ld.param.s16 %r1, [kir_narrow_record_p1+0];"),
        "{text}"
    );
    assert!(
        text.contains("ld.param.u16 %r2, [kir_narrow_record_p1+2];"),
        "{text}"
    );
}
