use super::*;
use std::collections::HashSet;
use std::sync::Arc;

#[test]
fn codec_round_trips_and_formats_boundaries() {
    for (tag, kind) in [
        (b'a', HandleKind::Agent),
        (b't', HandleKind::Task),
        (b'r', HandleKind::Artifact),
        (b'w', HandleKind::Worker),
        (b'e', HandleKind::Event),
    ] {
        for index in [0, 1, 0xfff, 0x1000, INDEX_MASK] {
            let raw = (u32::from(tag) << 24) | index;
            let handle = AgentHandle::try_from(raw).unwrap();
            assert_eq!(handle.raw(), raw);
            assert!(handle.is_kind(kind));
            assert_eq!(handle.index(), index);
            assert_eq!(handle.to_string().parse::<AgentHandle>().unwrap(), handle);
        }
    }
    assert_eq!("a000".parse::<AgentHandle>().unwrap().to_string(), "a000");
    assert_eq!(
        "t00ABCd".parse::<AgentHandle>().unwrap().to_string(),
        "tabcd"
    );
    assert_eq!(
        "rFFFFFF".parse::<AgentHandle>().unwrap().to_string(),
        "rffffff"
    );
    assert_eq!(std::mem::size_of::<AgentHandle>(), 4);
    assert_eq!(std::mem::size_of::<Option<AgentHandle>>(), 4);
    assert_eq!("t004".parse::<AgentHandle>().unwrap().raw(), 0x7400_0004);
}

#[test]
fn rejects_malformed_inputs() {
    for input in [
        "", "a", "a00", "a0000000", "A000", "x000", "a00g", "a+001", " a000", "a000 ", "é000",
        "a💡00",
    ] {
        assert!(input.parse::<AgentHandle>().is_err(), "{input:?}");
    }
    for raw in [0, 1, 0xff00_0000, 0x4100_0000] {
        assert!(AgentHandle::try_from(raw).is_err());
    }
}

#[test]
fn exhaustion_is_permanent() {
    let counter = AtomicU32::new(INDEX_MASK);
    let last = allocate_from(&counter, HandleKind::Agent).unwrap();
    assert_eq!(last.index(), INDEX_MASK);
    for kind in [HandleKind::Task, HandleKind::Artifact] {
        assert!(allocate_from(&counter, kind).is_err());
    }
    assert_eq!(counter.load(Ordering::Relaxed), INDEX_MASK + 1);
}

#[test]
fn concurrent_allocations_are_unique_across_kinds() {
    let counter = Arc::new(AtomicU32::new(1));
    let threads: Vec<_> = [
        HandleKind::Agent,
        HandleKind::Task,
        HandleKind::Artifact,
        HandleKind::Worker,
        HandleKind::Event,
    ]
    .into_iter()
    .map(|kind| {
        let counter = Arc::clone(&counter);
        std::thread::spawn(move || {
            (0..1000)
                .map(|_| allocate_from(&counter, kind).unwrap())
                .collect::<Vec<_>>()
        })
    })
    .collect();
    let handles: Vec<_> = threads
        .into_iter()
        .flat_map(|thread| thread.join().unwrap())
        .collect();
    assert_eq!(
        handles
            .iter()
            .map(|handle| handle.index())
            .collect::<HashSet<_>>()
            .len(),
        5000
    );
    assert_eq!(
        handles
            .iter()
            .map(|handle| handle.raw())
            .collect::<HashSet<_>>()
            .len(),
        5000
    );
}
