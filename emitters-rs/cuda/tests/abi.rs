//! The kernel ABI: entries, bindings and signatures the CUDA runtime reads.

use crate::common::launch_args::ptx_entry_signatures;
use crate::common::recipes::{self, nvptx};
use faber_emit_cuda::PtxPrinter;
use radix_kir::printer::{BindingSource, Printer};

#[test]
fn every_entry_signature_matches_its_bindings() {
    let mut blocks = 0;
    for case in recipes::all() {
        let printed = PtxPrinter::nvptx().print(&case.program, &nvptx()).unwrap();
        let text = printed.artifact.text().unwrap();
        let signatures = ptx_entry_signatures(text);
        assert_eq!(signatures.len(), printed.stages.len(), "{}", case.label);
        for stage in &printed.stages {
            let signature = signatures
                .get(&stage.entry)
                .unwrap_or_else(|| panic!("{}: no entry {}", case.label, stage.entry));
            // The slot is the position. A buffer, scratch or fault record is
            // an eight-byte pointer; the constants block and a record scalar
            // are inline bytes of exactly their layout size.
            for (index, binding) in stage.bindings.iter().enumerate() {
                assert_eq!(binding.slot as usize, index, "{}", case.label);
                // A `Param` binding is a bound buffer or record scalar; every
                // folded value rides the stage's one constants block.
                assert!(
                    matches!(
                        &binding.source,
                        BindingSource::Param(
                            radix_kir::BoundParam::Buffer { .. }
                                | radix_kir::BoundParam::Scalar { .. }
                        ) | BindingSource::Scratch(_)
                            | BindingSource::FaultRecord
                            | BindingSource::Constants(_)
                    ),
                    "{}: unexpected binding {:?}",
                    case.label,
                    binding.source
                );
                blocks += usize::from(matches!(binding.source, BindingSource::Constants(_)));
            }
            let expected: Vec<u32> = stage
                .bindings
                .iter()
                .map(|binding| match &binding.source {
                    BindingSource::Constants(block) => block.size,
                    BindingSource::Param(radix_kir::BoundParam::Scalar { record, .. }) => {
                        record.size
                    }
                    _ => 8,
                })
                .collect();
            assert_eq!(signature.param_sizes, expected, "{}", case.label);
            for (index, binding) in stage.bindings.iter().enumerate() {
                if matches!(
                    binding.source,
                    BindingSource::Constants(_)
                        | BindingSource::Param(radix_kir::BoundParam::Scalar { .. })
                ) {
                    let symbol = match &binding.source {
                        BindingSource::Constants(_) => {
                            format!("{}_p{index}_constants", stage.entry)
                        }
                        _ => format!("{}_p{index}", stage.entry),
                    };
                    assert!(
                        text.lines().any(|line| {
                            let line = line.trim().trim_end_matches(',');
                            line.starts_with(".param .align")
                                && line
                                    .split_whitespace()
                                    .last()
                                    .is_some_and(|decl| decl.starts_with(&format!("{symbol}[")))
                        }),
                        "{}: `{symbol}` is not an inline `.b8` parameter",
                        case.label
                    );
                }
            }
        }
    }
    assert!(blocks > 0, "no recipe bound a constants block");
}

#[test]
fn entries_are_named_like_the_llvm_printer_names_them() {
    // `kir_` and the kernel name with every character but letters, digits and
    // underscores replaced by an underscore: the entry the dispatcher already
    // looks up for NVPTX. Every recipe, not a sample: a fold identity that
    // changed one entry's name would otherwise pass unnoticed in the rest.
    for case in recipes::all() {
        let printed = PtxPrinter::nvptx().print(&case.program, &nvptx()).unwrap();
        for (stage, source) in printed.stages.iter().zip(&case.program.stages) {
            let name: String = source
                .name()
                .chars()
                .map(|c| {
                    if c.is_ascii_alphanumeric() || c == '_' {
                        c
                    } else {
                        '_'
                    }
                })
                .collect();
            assert_eq!(stage.entry, format!("kir_{name}"), "{}", case.label);
        }
    }
}

#[test]
fn a_scratch_binding_follows_the_parameters() {
    let case = recipes::grid_reduces().remove(0);
    let printed = PtxPrinter::nvptx().print(&case.program, &nvptx()).unwrap();
    let mut saw_scratch = false;
    for stage in &printed.stages {
        let first_scratch = stage
            .bindings
            .iter()
            .position(|b| matches!(b.source, BindingSource::Scratch(_)));
        if let Some(position) = first_scratch {
            saw_scratch = true;
            assert!(
                stage.bindings[position..]
                    .iter()
                    .all(|b| matches!(b.source, BindingSource::Scratch(_))),
                "scratch bindings are last"
            );
        }
    }
    assert!(saw_scratch);
}

#[test]
fn split_constants_block_packs_extent_scalar_window_and_slab_origin_at_expected_offsets() {
    use radix_kir::build::{KernelBuilder, ProgramBuilder};
    use radix_kir::{Access, ConstantValue, KernelTier, Launch, Param, ScalarType, Size, Type};

    let target = nvptx();
    let mut kernel = KernelBuilder::new("split_constants");
    kernel.buffer("out", ScalarType::U32, Access::Write);
    kernel.param(Param::Extent {
        buffer: "out".into(),
        axis: 0,
    });
    kernel.param(Param::Scalar {
        name: "gain".into(),
        ty: Type::Scalar(ScalarType::F32),
    });
    kernel.param(Param::Range {
        name: "window".into(),
    });
    kernel.param(Param::SlabOrigin {
        buffer: "out".into(),
    });
    let mut program = ProgramBuilder::new("split_constants", &target, KernelTier::Default);
    program.stage(kernel.finish(), Launch::linear(Size::lit(8), Size::lit(4)));
    let printed = PtxPrinter::nvptx()
        .print(&program.build(), &target)
        .unwrap();
    let stage = &printed.stages[0];
    let text = printed.artifact.text().unwrap();
    assert!(text.contains(".param .align 8 .b8 kir_split_constants_p1_constants[32]"));
    let BindingSource::Constants(block) = &stage.bindings[1].source else {
        panic!("missing constants block")
    };
    let window = block
        .entries
        .iter()
        .find(|e| matches!(e.value, ConstantValue::Window(_)))
        .unwrap()
        .offset as usize;
    let origin = block
        .entries
        .iter()
        .find(|e| matches!(e.value, ConstantValue::SlabOrigin { .. }))
        .unwrap()
        .offset as usize;
    let mut bytes = Vec::new();
    block
        .pack_into(&mut bytes, |value, out| {
            match value {
                ConstantValue::Scalar { .. } => out.copy_from_slice(&7f32.to_le_bytes()),
                ConstantValue::Extent { .. } => out.copy_from_slice(&8u32.to_le_bytes()),
                ConstantValue::Window(_) => out.copy_from_slice(&[0, 0, 0, 0, 255, 255, 255, 255]),
                ConstantValue::SlabOrigin { .. } => out.fill(0),
            }
            Ok::<_, String>(())
        })
        .unwrap();
    assert_eq!(window, 8);
    assert_eq!(origin, 16);
    let mut initial = vec![0; 32];
    initial[..4].copy_from_slice(&8u32.to_le_bytes());
    initial[4..8].copy_from_slice(&7f32.to_le_bytes());
    initial[12..16].copy_from_slice(&u32::MAX.to_le_bytes());
    assert_eq!(bytes, initial);
}

#[test]
fn inline_constants_block_and_record_param_declare_exact_ptx_byte_sizes() {
    use radix_kir::build::{KernelBuilder, ProgramBuilder};
    use radix_kir::types::{Field, Record};
    use radix_kir::{Access, KernelTier, Launch, ScalarType, Size, Type};

    let target = nvptx();
    let mut kernel = KernelBuilder::new("inline_values");
    kernel.buffer("out", ScalarType::U32, Access::ReadWrite);
    kernel.scalar("value", Type::Scalar(ScalarType::I8));
    kernel.scalar("other", Type::Scalar(ScalarType::U8));
    kernel.scalar(
        "cfg",
        Type::Record(Record {
            name: "cfg".into(),
            size: 16,
            align: 8,
            fields: vec![
                Field {
                    name: "small".into(),
                    offset: 0,
                    ty: Type::Scalar(ScalarType::U8),
                },
                Field {
                    name: "wide".into(),
                    offset: 8,
                    ty: Type::Scalar(ScalarType::U64),
                },
            ],
        }),
    );
    let mut program = ProgramBuilder::new("inline_values", &target, KernelTier::Default);
    program.stage(kernel.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    let printed = PtxPrinter::nvptx()
        .print(&program.build(), &target)
        .unwrap();
    let text = printed.artifact.text().unwrap();
    assert!(text.contains(".param .align 8 .b8 kir_inline_values_p1_constants[8]"));
    assert!(text.contains(".param .align 8 .b8 kir_inline_values_p2[16]"));
}
