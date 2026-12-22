//! The launch argument a printed stage's binding packs into, as one mapping.
//!
//! The CUDA driver validates every launch against the printed entry signature
//! (`radix_device_cuda::ptx_entry_signatures`): a buffer argument binds only
//! an 8-byte (pointer-width) parameter, and inline bytes must match the
//! parameter width exactly. The printer declares a buffer, scratch buffer and
//! the fault record as `.param .u64` pointers; the constants block its folded
//! extents, scalars, windows and slab origins share and each record scalar are
//! inline `.param .align A .b8 name[size]` bytes.

use radix_kir::param::BoundParam;
use radix_kir::printer::BindingSource;
use std::collections::BTreeMap;

/// Parsed parameter sizes of a single PTX `.entry` declaration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EntrySignature {
    pub param_sizes: Vec<u32>,
}

/// Entry signatures of a PTX module, parsed from its `.entry` declarations.
///
/// Mirrors the parameter-width rules reported by the CUDA driver: scalar
/// `.param .u32` is 4, `.u64` is 8, and an array `.param .align A .b8 name[N]`
/// is `N` bytes.
pub fn ptx_entry_signatures(ptx: &str) -> BTreeMap<String, EntrySignature> {
    let mut signatures = BTreeMap::new();
    let mut rest = ptx;
    while let Some(position) = rest.find(".entry") {
        rest = &rest[position + ".entry".len()..];
        let Some(open) = rest.find('(') else { break };
        let name = rest[..open].trim();
        if name.is_empty() || name.contains(char::is_whitespace) {
            continue;
        }
        let Some(close) = rest[open..].find(')') else {
            break;
        };
        let params = &rest[open + 1..open + close];
        let param_sizes = params
            .split(',')
            .map(str::trim)
            .filter(|declaration| !declaration.is_empty())
            .filter_map(param_width)
            .collect();
        signatures.insert(name.to_owned(), EntrySignature { param_sizes });
        rest = &rest[open + close..];
    }
    signatures
}

fn param_width(declaration: &str) -> Option<u32> {
    let mut tokens = declaration.split_whitespace();
    let mut element = None;
    let mut count = 1_u32;
    while let Some(token) = tokens.next() {
        match token {
            ".param" | ".ptr" | ".global" | ".const" | ".local" | ".shared" => {}
            ".align" => {
                tokens.next();
            }
            ".u8" | ".s8" | ".b8" => element = Some(1),
            ".u16" | ".s16" | ".b16" | ".f16" | ".bf16" => element = Some(2),
            ".u32" | ".s32" | ".b32" | ".f32" => element = Some(4),
            ".u64" | ".s64" | ".b64" | ".f64" => element = Some(8),
            name => {
                if let (Some(open), Some(close)) = (name.find('['), name.find(']')) {
                    count = name[open + 1..close].parse().ok()?;
                }
            }
        }
    }
    element.map(|width| width * count)
}

/// The launch argument one stage binding packs into.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LaunchArg {
    /// A live device window: the driver binds an 8-byte pointer parameter.
    Buffer,
    /// Inline bytes of this length: the driver binds them to a `.param .align
    /// A .b8 name[len]` parameter.
    Inline(u32),
}

/// The argument the CUDA launcher supplies for `source`: the packing the
/// dispatcher uses and therefore the packing a test launcher must use to
/// satisfy the printed signature. A buffer, scratch buffer or fault record
/// packs as a pointer; the constants block and a record scalar pack as their
/// own inline layout bytes.
pub fn launch_argument(source: &BindingSource) -> LaunchArg {
    match source {
        BindingSource::Param(BoundParam::Buffer { .. })
        | BindingSource::Scratch(_)
        | BindingSource::FaultRecord => LaunchArg::Buffer,
        BindingSource::Param(BoundParam::Scalar { record, .. }) => LaunchArg::Inline(record.size),
        BindingSource::Constants(block) => LaunchArg::Inline(block.size),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn folded_values_pack_inline_and_buffers_keep_their_packing() {
        let block = BindingSource::Constants(radix_kir::ConstantsBlock {
            name: "stage".into(),
            entries: Vec::new(),
            size: 0,
        });
        let scalar = BindingSource::Param(BoundParam::Scalar {
            name: "n".into(),
            record: radix_kir::types::Record {
                name: "r".into(),
                size: 4,
                align: 4,
                fields: vec![],
            },
        });
        assert_eq!(launch_argument(&block), LaunchArg::Inline(0));
        assert_eq!(launch_argument(&scalar), LaunchArg::Inline(4));
        assert_eq!(
            launch_argument(&BindingSource::Param(BoundParam::Buffer {
                name: "x".into(),
                elem: radix_kir::ElemType::Value(radix_kir::Type::Scalar(
                    radix_kir::ScalarType::F32,
                )),
                access: radix_kir::Access::Read,
                align: radix_kir::AlignFact::Element,
            })),
            LaunchArg::Buffer
        );
        // Every folded value rides the stage's one constants block, and the
        // block packs as its own inline bytes.
        let folded = BindingSource::Constants(radix_kir::ConstantsBlock {
            name: "stage".into(),
            entries: vec![radix_kir::ConstantEntry {
                offset: 0,
                value: radix_kir::ConstantValue::Extent {
                    buffer: "x".into(),
                    axis: 0,
                },
            }],
            size: 8,
        });
        assert_eq!(launch_argument(&folded), LaunchArg::Inline(8));
    }
}
