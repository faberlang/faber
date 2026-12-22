//! Runtime-width row programs: the printed extent ABI and the launch packing
//! agree, without a device. The physical launches live in `radix-device-cuda`'s
//! `cuda_rowops_runtime_width` test, which packs extents with the same mapping.

use crate::common::launch_args::{LaunchArg, launch_argument, ptx_entry_signatures};
use crate::common::recipes::nvptx;
use faber_emit_cuda::PtxPrinter;
use radix_kir::param::BoundParam;
use radix_kir::printer::{BindingSource, Printed, Printer};
use radix_kir::{Determinism, KernelTier, ScalarType, Size};
use radix_kir_lower::row_stats::{Epsilon, RowClass, RowKind, RowParam, RowStatSpec, build};

/// The runtime-width `[rows, width]` row program the CUDA runtime-width test
/// launches, printed for PTX.
fn printed(name: &str) -> Printed {
    let target = nvptx();
    let mut params = vec![RowParam::Input("x".into(), ScalarType::F32)];
    let kind = match name {
        "softmax" => RowKind::Softmax { mask: None },
        "rmsnorm" => {
            params.push(RowParam::Gamma("gamma".into(), ScalarType::F32));
            RowKind::RmsNorm
        }
        "layernorm" => {
            params.push(RowParam::Gamma("gamma".into(), ScalarType::F32));
            params.push(RowParam::Beta("beta".into(), ScalarType::F32));
            RowKind::LayerNorm {
                gamma: true,
                beta: true,
            }
        }
        other => panic!("unknown row operation {other}"),
    };
    params.push(RowParam::Output("y".into(), ScalarType::F32));
    params.push(RowParam::Extent {
        buffer: "x".into(),
        axis: 0,
    });
    params.push(RowParam::Extent {
        buffer: "x".into(),
        axis: 1,
    });
    let spec = RowStatSpec {
        name: name.into(),
        kind,
        params,
        rows: Size::extent("x", 0),
        width: Size::extent("x", 1),
        epsilon: (name != "softmax").then_some(Epsilon::Literal(1e-5)),
        scale: None,
        determinism: Determinism::Bounded,
    };
    let program = build(&spec, &target, KernelTier::Default, RowClass::Standard)
        .unwrap_or_else(|error| panic!("{name}: {error}"));
    PtxPrinter::nvptx()
        .print(&program, &target)
        .unwrap_or_else(|error| panic!("{name}: {error}"))
}

/// Whether some line loads 32 bits from the inline block `symbol + offset`.
fn loads_param_u32_at(text: &str, symbol: &str, offset: u32) -> bool {
    let tail = format!("{symbol}+{offset}];");
    text.lines()
        .map(str::trim)
        .filter_map(|line| line.strip_prefix("ld.param.u32 "))
        .any(|rest| matches!(rest.split_once(", ["), Some((_, source)) if source == tail))
}

#[test]
fn runtime_width_row_extents_fold_into_one_constants_block() {
    for name in ["softmax", "rmsnorm", "layernorm"] {
        let printed = printed(name);
        let stage = &printed.stages[0];
        let text = printed
            .artifact
            .text()
            .expect("the row program prints text");
        let signatures = ptx_entry_signatures(text);
        assert_eq!(signatures.len(), printed.stages.len(), "{name}");
        let signature = signatures
            .get(&stage.entry)
            .unwrap_or_else(|| panic!("{name}: no signature for `{}`", stage.entry))
            .clone();
        let mut blocks = Vec::new();
        for (index, binding) in stage.bindings.iter().enumerate() {
            assert_eq!(binding.slot as usize, index, "{name}");
            // One source of truth for the width: the printed signature. A
            // buffer argument binds only at an 8-byte (pointer) parameter; the
            // folded parameters share one inline block of its layout size.
            match &binding.source {
                BindingSource::Constants(block) => {
                    assert_eq!(
                        signature.param_sizes[index], block.size,
                        "{name}: the inline block is its layout size"
                    );
                    assert_eq!(
                        launch_argument(&binding.source),
                        LaunchArg::Inline(block.size),
                        "{name}: the folded values bind inline"
                    );
                    blocks.push((index, block));
                }
                BindingSource::Param(BoundParam::Buffer { .. })
                | BindingSource::Scratch(_)
                | BindingSource::FaultRecord => {
                    assert_eq!(signature.param_sizes[index], 8, "{name} parameter {index}");
                    assert_eq!(
                        launch_argument(&binding.source),
                        LaunchArg::Buffer,
                        "{name}: a buffer parameter is a pointer"
                    );
                }
                other => panic!("{name}: unexpected folded binding {other:?}"),
            }
        }
        assert_eq!(blocks.len(), 1, "{name}: one constants block");
        let (index, block) = blocks[0];
        let mut axes = Vec::new();
        let mut windows = 0;
        for entry in &block.entries {
            match &entry.value {
                radix_kir::ConstantValue::Extent { buffer, axis } => {
                    assert_eq!(buffer, "x", "{name}");
                    axes.push(*axis);
                }
                radix_kir::ConstantValue::Window(_) => windows += 1,
                other => panic!("{name}: unexpected block entry {other:?}"),
            }
        }
        assert_eq!(axes, [0, 1], "{name}: a row count and a row width");
        assert!(windows > 0, "{name}: no range window in the block");
        let symbol = format!("{}_p{index}_constants", stage.entry);
        assert!(
            text.contains(&format!(".param .align 8 .b8 {symbol}[{}]", block.size)),
            "{name}: `{symbol}` is not one inline block parameter"
        );
        for entry in &block.entries {
            assert!(
                loads_param_u32_at(text, &symbol, entry.offset),
                "{name}: no parameter load at block offset {}:\n{text}",
                entry.offset
            );
        }
    }
}
