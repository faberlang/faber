//! Bounded contract and state-transition proofs for `LoweringContextMaps`, `ChannelStructDefs`,
//! and `PackageIdentity` in `lower/context.rs`.

use std::collections::{BTreeSet, VecDeque};

use radix_hir::DefId;

use super::{ChannelStructDefs, PackageIdentity};

#[derive(Debug, Clone, Copy)]
enum ChannelOp {
    Sermo(u32),
    Meus(u32),
    Tuus(u32),
    Scrinium(u32),
}

const CHANNEL_OPS: [ChannelOp; 4] = [
    ChannelOp::Sermo(1),
    ChannelOp::Meus(2),
    ChannelOp::Tuus(3),
    ChannelOp::Scrinium(4),
];

#[test]
fn channel_struct_defs_native_resource_bfs_proof() {
    let init = ChannelStructDefs::default();
    let mut visited = BTreeSet::new();
    let mut queue = VecDeque::new();

    let key = |c: ChannelStructDefs| {
        (
            c.sermo.map(|d| d.0),
            c.meus.map(|d| d.0),
            c.tuus.map(|d| d.0),
            c.scrinium.map(|d| d.0),
        )
    };
    visited.insert(key(init));
    queue.push_back(init);

    while let Some(defs) = queue.pop_front() {
        // Invariant: `sermo`, `meus`, `tuus` are native resources; `scrinium` is NEVER one.
        for candidate in 1..=5 {
            let def = DefId(candidate);
            let expected = Some(def) == defs.sermo || Some(def) == defs.meus || Some(def) == defs.tuus;
            assert_eq!(defs.is_native_resource(def), expected);
        }
        if let Some(scrinium) = defs.scrinium {
            assert!(
                !defs.is_native_resource(scrinium)
                    || defs.sermo == Some(scrinium)
                    || defs.meus == Some(scrinium)
                    || defs.tuus == Some(scrinium),
                "scrinium is a regular frame struct, never a native opaque resource"
            );
        }

        for &op in &CHANNEL_OPS {
            let mut next = defs;
            match op {
                ChannelOp::Sermo(id) => next.sermo = Some(DefId(id)),
                ChannelOp::Meus(id) => next.meus = Some(DefId(id)),
                ChannelOp::Tuus(id) => next.tuus = Some(DefId(id)),
                ChannelOp::Scrinium(id) => next.scrinium = Some(DefId(id)),
            }
            if visited.insert(key(next)) {
                queue.push_back(next);
            }
        }
    }

    assert_eq!(visited.len(), 16, "2^4 channel-definition states must all be explored");
}

#[test]
fn package_identity_canonical_segments_gate() {
    let empty_segments = PackageIdentity { product: "demo".to_owned(), module_segments: Vec::new() };
    assert_eq!(empty_segments.canonical_segments(), None);

    let populated =
        PackageIdentity { product: "demo".to_owned(), module_segments: vec!["alpha".to_owned(), "beta".to_owned()] };
    assert_eq!(
        populated.canonical_segments(),
        Some(("demo", &["alpha".to_owned(), "beta".to_owned()][..]))
    );
}
