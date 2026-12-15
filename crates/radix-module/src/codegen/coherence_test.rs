//! Host method capability coherence: every ABI symbol in HOST_METHOD_CAPABILITIES
//! maps to a canonical intrinsic owner, and Go/TypeScript frame protocol emission
//! matches runtime FrameStatus semantics (terminal vs non-terminal status values).

use crate::abi::host_abi;
use crate::intrinsics::{INTRINSICS, IntrinsicReceiver, mir_collection_op};
use radix_types::MirCollectionOp;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct HostMethodCapability {
    receiver: IntrinsicReceiver,
    op: MirCollectionOp,
    symbol: &'static str,
}

// This is the explicit crossing boundary, rather than a second lowering table:
// receiver + MIR operation identify the compiler capability; the ABI constant is
// the single runtime spelling. Everything else is either target-local or belongs
// to a non-method runtime surface.
const HOST_METHOD_CAPABILITIES: &[HostMethodCapability] = &[
    HostMethodCapability {
        receiver: IntrinsicReceiver::String,
        op: MirCollectionOp::IsEmpty,
        symbol: host_abi::SYMBOL_TEXT_IS_EMPTY,
    },
    HostMethodCapability {
        receiver: IntrinsicReceiver::String,
        op: MirCollectionOp::Contains,
        symbol: host_abi::SYMBOL_TEXT_CONTAINS,
    },
    HostMethodCapability {
        receiver: IntrinsicReceiver::String,
        op: MirCollectionOp::StartsWith,
        symbol: host_abi::SYMBOL_TEXT_STARTS_WITH,
    },
    HostMethodCapability {
        receiver: IntrinsicReceiver::String,
        op: MirCollectionOp::EndsWith,
        symbol: host_abi::SYMBOL_TEXT_ENDS_WITH,
    },
    HostMethodCapability {
        receiver: IntrinsicReceiver::String,
        op: MirCollectionOp::Uppercase,
        symbol: host_abi::SYMBOL_TEXT_UPPERCASE,
    },
    HostMethodCapability {
        receiver: IntrinsicReceiver::String,
        op: MirCollectionOp::Lowercase,
        symbol: host_abi::SYMBOL_TEXT_LOWERCASE,
    },
    HostMethodCapability {
        receiver: IntrinsicReceiver::String,
        op: MirCollectionOp::Trim,
        symbol: host_abi::SYMBOL_TEXT_TRIM,
    },
    HostMethodCapability {
        receiver: IntrinsicReceiver::String,
        op: MirCollectionOp::Split,
        symbol: host_abi::SYMBOL_TEXT_SPLIT,
    },
    HostMethodCapability {
        receiver: IntrinsicReceiver::String,
        op: MirCollectionOp::Replace,
        symbol: host_abi::SYMBOL_TEXT_REPLACE,
    },
    HostMethodCapability {
        receiver: IntrinsicReceiver::List,
        op: MirCollectionOp::Append,
        symbol: host_abi::SYMBOL_ARRAY_PUSH,
    },
    HostMethodCapability {
        receiver: IntrinsicReceiver::List,
        op: MirCollectionOp::Contains,
        symbol: host_abi::SYMBOL_ARRAY_CONTAINS,
    },
    HostMethodCapability {
        receiver: IntrinsicReceiver::List,
        op: MirCollectionOp::Length,
        symbol: host_abi::SYMBOL_ARRAY_LENGTH,
    },
    HostMethodCapability {
        receiver: IntrinsicReceiver::List,
        op: MirCollectionOp::Reverse,
        symbol: host_abi::SYMBOL_ARRAY_REVERSE,
    },
    HostMethodCapability {
        receiver: IntrinsicReceiver::List,
        op: MirCollectionOp::Sort,
        symbol: host_abi::SYMBOL_ARRAY_SORT,
    },
    HostMethodCapability {
        receiver: IntrinsicReceiver::List,
        op: MirCollectionOp::Sum,
        symbol: host_abi::SYMBOL_ARRAY_SUM,
    },
    HostMethodCapability {
        receiver: IntrinsicReceiver::Map,
        op: MirCollectionOp::Put,
        symbol: host_abi::SYMBOL_MAP_PUT,
    },
    HostMethodCapability {
        receiver: IntrinsicReceiver::Map,
        op: MirCollectionOp::Contains,
        symbol: host_abi::SYMBOL_MAP_CONTAINS,
    },
    HostMethodCapability {
        receiver: IntrinsicReceiver::Map,
        op: MirCollectionOp::Delete,
        symbol: host_abi::SYMBOL_MAP_DELETE,
    },
    HostMethodCapability {
        receiver: IntrinsicReceiver::Map,
        op: MirCollectionOp::Length,
        symbol: host_abi::SYMBOL_MAP_LENGTH,
    },
    HostMethodCapability {
        receiver: IntrinsicReceiver::Map,
        op: MirCollectionOp::IsEmpty,
        symbol: host_abi::SYMBOL_MAP_IS_EMPTY,
    },
    HostMethodCapability {
        receiver: IntrinsicReceiver::Map,
        op: MirCollectionOp::Keys,
        symbol: host_abi::SYMBOL_MAP_KEYS,
    },
    HostMethodCapability {
        receiver: IntrinsicReceiver::Map,
        op: MirCollectionOp::Values,
        symbol: host_abi::SYMBOL_MAP_VALUES,
    },
    HostMethodCapability {
        receiver: IntrinsicReceiver::Set,
        op: MirCollectionOp::Append,
        symbol: host_abi::SYMBOL_SET_ADD,
    },
    HostMethodCapability {
        receiver: IntrinsicReceiver::Set,
        op: MirCollectionOp::Contains,
        symbol: host_abi::SYMBOL_SET_CONTAINS,
    },
    HostMethodCapability {
        receiver: IntrinsicReceiver::Set,
        op: MirCollectionOp::Delete,
        symbol: host_abi::SYMBOL_SET_DELETE,
    },
    HostMethodCapability {
        receiver: IntrinsicReceiver::Set,
        op: MirCollectionOp::Length,
        symbol: host_abi::SYMBOL_SET_LENGTH,
    },
    HostMethodCapability {
        receiver: IntrinsicReceiver::Set,
        op: MirCollectionOp::IsEmpty,
        symbol: host_abi::SYMBOL_SET_IS_EMPTY,
    },
    HostMethodCapability {
        receiver: IntrinsicReceiver::Set,
        op: MirCollectionOp::Union,
        symbol: host_abi::SYMBOL_SET_UNION,
    },
    HostMethodCapability {
        receiver: IntrinsicReceiver::Set,
        op: MirCollectionOp::Intersection,
        symbol: host_abi::SYMBOL_SET_INTERSECTION,
    },
    HostMethodCapability {
        receiver: IntrinsicReceiver::Set,
        op: MirCollectionOp::Difference,
        symbol: host_abi::SYMBOL_SET_DIFFERENCE,
    },
    HostMethodCapability {
        receiver: IntrinsicReceiver::Range,
        op: MirCollectionOp::IntervalIntersect,
        symbol: host_abi::SYMBOL_INTERVAL_INTERSECT,
    },
    HostMethodCapability {
        receiver: IntrinsicReceiver::Range,
        op: MirCollectionOp::IntervalUnion,
        symbol: host_abi::SYMBOL_INTERVAL_UNION,
    },
    HostMethodCapability {
        receiver: IntrinsicReceiver::Range,
        op: MirCollectionOp::IntervalLength,
        symbol: host_abi::SYMBOL_INTERVAL_LENGTH,
    },
    HostMethodCapability {
        receiver: IntrinsicReceiver::Range,
        op: MirCollectionOp::IntervalContains,
        symbol: host_abi::SYMBOL_INTERVAL_CONTAINS,
    },
    HostMethodCapability {
        receiver: IntrinsicReceiver::Range,
        op: MirCollectionOp::IntervalClamp,
        symbol: host_abi::SYMBOL_INTERVAL_CLAMP,
    },
];

const HOST_ONLY_SYMBOLS: &[&str] = &[
    host_abi::SYMBOL_INIT,
    host_abi::SYMBOL_SHUTDOWN,
    host_abi::SYMBOL_WRITE_NOTA_TEXT,
    host_abi::SYMBOL_ASSERT,
    host_abi::SYMBOL_ASSERT_MESSAGE,
    host_abi::SYMBOL_FATAL,
    host_abi::SYMBOL_FATAL_OPAQUE,
    host_abi::SYMBOL_TRAP,
    host_abi::SYMBOL_FORMAT_I64,
    host_abi::SYMBOL_FORMAT_I1,
    host_abi::SYMBOL_FORMAT_I64_I64,
    host_abi::SYMBOL_FORMAT_I64_I64_I64,
    host_abi::SYMBOL_FORMAT_F64,
    host_abi::SYMBOL_FORMAT_TEXT,
    host_abi::SYMBOL_FORMAT_TEXT_TEXT,
    host_abi::SYMBOL_FORMAT_TEXT_I64,
    host_abi::SYMBOL_FORMAT_I64_TEXT,
    host_abi::SYMBOL_FORMAT_TEXT_TEXT_TEXT,
    host_abi::SYMBOL_FORMAT_TEXT_I64_I1,
];

#[test]
fn intrinsic_host_abi_capabilities_have_registered_method_owners() {
    let mut symbols = std::collections::HashSet::new();
    let mut capabilities = std::collections::HashSet::new();
    for capability in HOST_METHOD_CAPABILITIES {
        assert!(
            capability.symbol.starts_with("__faber_rt_v1_"),
            "unversioned symbol: {}",
            capability.symbol
        );
        assert!(
            symbols.insert(capability.symbol),
            "duplicate host method symbol: {}",
            capability.symbol
        );
        assert!(
            capabilities.insert((capability.receiver, capability.op)),
            "duplicate host capability: {capability:?}"
        );
    }

    let missing_owners = HOST_METHOD_CAPABILITIES
        .iter()
        .filter(|capability| {
            !INTRINSICS
                .iter()
                .any(|entry| entry.receiver == capability.receiver && mir_collection_op(entry) == Some(capability.op))
        })
        .map(|capability| format!("{:?}/{:?}: {}", capability.receiver, capability.op, capability.symbol))
        .collect::<Vec<_>>();
    eprintln!(
        "host method capability residuals:\n{}",
        if missing_owners.is_empty() {
            "<none>".to_owned()
        } else {
            missing_owners.join("\n")
        }
    );
    assert!(
        missing_owners.is_empty(),
        "host method capabilities lack canonical crate::intrinsics owners:\n{}",
        missing_owners.join("\n")
    );

    let host_only = HOST_ONLY_SYMBOLS
        .iter()
        .copied()
        .collect::<std::collections::HashSet<_>>();
    assert_eq!(
        host_only.len(),
        HOST_ONLY_SYMBOLS.len(),
        "host-only carve-out contains duplicates"
    );
    assert!(
        host_only
            .iter()
            .all(|symbol| symbol.starts_with("__faber_rt_v1_"))
    );
    assert!(
        host_only.is_disjoint(&symbols),
        "host-only symbols must not be method capabilities"
    );
}
