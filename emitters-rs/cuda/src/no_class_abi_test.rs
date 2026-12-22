//! No-class ABI captured with this fixture at 603b03d248^ (99b98bd0ef), then
//! updated for the folded constants block and again for its inline parameter
//! transport. The historical test build removed unrelated dev-dependencies,
//! leaving the KIR and PTX printer sources unchanged.

use crate::PtxPrinter;
use radix_kir::build::expr::{lit_u32, mul};
use radix_kir::build::{KernelBuilder, ProgramBuilder};
use radix_kir::param::{Access, BoundParam};
use radix_kir::printer::{Binding, BindingSource, Printer};
use radix_kir::types::{ScalarType, Type};
use radix_kir::{KernelTier, Launch, Param, Size, Target};

const BASELINE: &str = include_str!("no_class_abi.ptx");

fn expected_bindings() -> Vec<Binding> {
    let params = [
        Param::buffer("out", ScalarType::F32, Access::Write),
        Param::buffer("a", ScalarType::F32, Access::Read),
    ];
    let block = radix_kir::ConstantsBlock::layout(
        "stage",
        &[
            Param::Scalar {
                name: "pos".into(),
                ty: Type::Scalar(ScalarType::I32),
            },
            Param::Scalar {
                name: "gain".into(),
                ty: Type::Scalar(ScalarType::F32),
            },
        ],
    )
    .expect("the scalars lay out");
    let mut bindings: Vec<Binding> = params
        .into_iter()
        .enumerate()
        .map(|(slot, param)| Binding {
            slot: slot as u32,
            source: BindingSource::Param(
                BoundParam::of(&param).expect("the fixture binds only buffers and scalars"),
            ),
        })
        .collect();
    bindings.push(Binding {
        slot: 2,
        source: BindingSource::Constants(block),
    });
    bindings
}

#[test]
fn no_class_abi_matches_folded_ptx_and_bindings() {
    let target = Target::nvptx_sm80();
    let mut k = KernelBuilder::new("ka");
    let out = k.buffer("out", ScalarType::F32, Access::Write);
    let a = k.buffer("a", ScalarType::F32, Access::Read);
    let pos = k.scalar("pos", Type::Scalar(ScalarType::I32));
    let gain = k.scalar("gain", Type::Scalar(ScalarType::F32));
    k.store(out.at(lit_u32(0)), mul(a.load(pos), gain));
    let mut p = ProgramBuilder::new("t", &target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    let printed = PtxPrinter::nvptx()
        .print(&p.build(), &target)
        .expect("prints");
    let text = printed.artifact.text().unwrap();
    let bindings = &printed.stages[0].bindings;
    assert_eq!(text, BASELINE);
    assert_eq!(*bindings, expected_bindings());

    // These ABI changes preserve the signature but must not pass the golden.
    let mut swapped = bindings.clone();
    let first = swapped[0].source.clone();
    swapped[0].source = swapped[1].source.clone();
    swapped[1].source = first;
    assert_ne!(swapped, expected_bindings());
    let changed_load = text.replace(
        "ld.param.s32 %r1, [kir_ka_p2_constants+0]",
        "ld.param.u32 %r1, [kir_ka_p2_constants+0]",
    );
    assert_ne!(changed_load, BASELINE);
}

#[test]
fn multiple_programs_share_one_module_and_have_unique_entries() {
    let target = Target::nvptx_sm80();
    let mut kernel = KernelBuilder::new("same");
    let out = kernel.buffer("out", ScalarType::F32, Access::Write);
    kernel.store(out.at(lit_u32(0)), radix_kir::build::expr::lit_f32(1.0));
    let mut builder = ProgramBuilder::new("first", &target, KernelTier::Default);
    builder.stage(kernel.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    let program = builder.build();
    let text = PtxPrinter::nvptx()
        .print_text_module(&[program.clone(), program], &target)
        .expect("print both programs");
    assert_eq!(text.matches(".version ").count(), 1);
    assert!(text.contains(".entry kir_same("), "{text}");
    assert!(text.contains(".entry kir_same_2("), "{text}");
}
