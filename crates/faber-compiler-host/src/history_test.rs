use super::*;
use std::mem::size_of;

fn store(bytes: usize, references: usize) -> HistoryStore {
    HistoryStore::new(HistoryBudget {
        max_payload_bytes: bytes,
        max_references: references,
    })
}

#[test]
fn history_round_trip_sharing_and_scope() -> Result<(), String> {
    let mut history = store(1024, 10);
    let message = Content::Message {
        role: Role::System,
        origin: "源".into(),
        body: "こんにちは".as_bytes().into(),
    };
    let call = Content::AssistantCall {
        origin: "provider".into(),
        call_id: "呼び出し".into(),
        name: "tool".into(),
        arguments: vec![0, 255, 123],
    };
    let result = Content::ToolResult {
        origin: "tool".into(),
        call_id: "呼び出し".into(),
        body: "✓".as_bytes().into(),
    };
    let first = history.append(message.clone())?;
    let bytes = history.payload_bytes();
    let second = history.append(message.clone())?;
    assert_ne!(first, second);
    assert_eq!(history.payload_bytes(), bytes);
    let call_ref = history.append(call.clone())?;
    let result_ref = history.append(result.clone())?;
    assert_eq!(history.get(first)?, &message);
    assert_eq!(history.get(call_ref)?, &call);
    assert_eq!(history.get(result_ref)?, &result);
    assert_eq!(history.reference_count(), 4);
    let mut other = store(1024, 10);
    let other_ref = other.append(message.clone())?;
    assert!(other.get(first).is_err());
    assert!(history.get(other_ref).is_err());
    history.remove(first)?;
    assert!(history.get(first).is_err());
    assert_eq!(history.get(second)?, &message);
    history.remove(second)?;
    assert_eq!(
        history.payload_bytes(),
        call.byte_len().ok_or("size")? + result.byte_len().ok_or("size")?
    );
    assert_eq!(size_of::<HistoryRef>(), 4);
    Ok(())
}

#[test]
fn history_preserves_identity_and_rejects_before_mutation() -> Result<(), String> {
    let mut history = store(100, 4);
    let original = Content::Message {
        role: Role::System,
        origin: "a".into(),
        body: b"same".to_vec(),
    };
    let variants = [
        original.clone(),
        Content::Message {
            role: Role::User,
            origin: "a".into(),
            body: b"same".to_vec(),
        },
        Content::Message {
            role: Role::System,
            origin: "b".into(),
            body: b"same".to_vec(),
        },
        Content::ToolResult {
            origin: "a".into(),
            call_id: "id".into(),
            body: b"same".to_vec(),
        },
    ];
    for value in variants {
        history.append(value)?;
    }
    assert_eq!(history.payload_bytes(), 5 + 5 + 5 + 7);
    let before = (history.payload_bytes(), history.reference_count());
    assert!(history.append(original).is_err());
    let wrong = AgentHandle::allocate(HandleKind::Task)?;
    assert!(HistoryRef::try_from(wrong.raw()).is_err());
    assert!(HistoryRef::try_from((u32::from(b'r')) << 24).is_err());
    let stale = HistoryRef::try_from(AgentHandle::allocate(HandleKind::Artifact)?.raw())?;
    assert!(history.remove(stale).is_err());
    assert_eq!((history.payload_bytes(), history.reference_count()), before);
    let mut limited = store(4, 2);
    assert!(
        limited
            .append(Content::Message {
                role: Role::System,
                origin: "a".into(),
                body: b"same".to_vec()
            })
            .is_err()
    );
    assert_eq!((limited.payload_bytes(), limited.reference_count()), (0, 0));
    Ok(())
}

#[test]
fn history_call_identity_is_not_deduplicated() -> Result<(), String> {
    let mut history = store(100, 3);
    let call = |id: &str| Content::AssistantCall {
        origin: "provider".into(),
        call_id: id.into(),
        name: "tool".into(),
        arguments: vec![0, 255],
    };
    let one = call("one");
    let two = call("two");
    let first = history.append(one.clone())?;
    let second = history.append(two.clone())?;
    assert_eq!(history.get(first)?, &one);
    assert_eq!(history.get(second)?, &two);
    assert_eq!(history.payload_bytes(), 2 * (8 + 3 + 4 + 2));
    assert_eq!(HistoryRef::try_from(first.raw())?, first);
    Ok(())
}

#[test]
fn history_views_branch_snapshot_and_reclaim() -> Result<(), String> {
    let session = HistorySession::new(HistoryBudget {
        max_payload_bytes: 20,
        max_references: 4,
    });
    let message = |body: &'static [u8]| Content::Message {
        role: Role::User,
        origin: String::new(),
        body: body.to_vec(),
    };
    for _ in 0..32 {
        let mut parent = session.view();
        let a = parent.append(message(b"a"))?;
        let b = parent.append(message(b"b"))?;
        let full = parent.fork_prefix(2)?;
        assert!(Arc::ptr_eq(&parent.entries, &full.entries));
        drop(full);
        let mut left = parent.fork_prefix(1)?;
        let mut right = parent.fork_prefix(1)?;
        assert!(parent.fork_prefix(3).is_err());
        let c = left.append(message(b"c"))?;
        let d = right.append(message(b"d"))?;
        assert_eq!(parent.iter().map(|(r, _)| r).collect::<Vec<_>>(), [a, b]);
        assert_eq!(left.iter().map(|(r, _)| r).collect::<Vec<_>>(), [a, c]);
        assert_eq!(right.iter().map(|(r, _)| r).collect::<Vec<_>>(), [a, d]);
        assert!(right.append(message(b"overflow")).is_err());
        let snapshot = left.snapshot();
        assert!(Arc::ptr_eq(&left.entries, &snapshot.entries));
        drop(parent);
        assert_eq!(
            session.stats(),
            HistoryStats {
                entries: 3,
                payload_bytes: 3,
                references: 3
            }
        );
        let e = left.append(message(b"e"))?;
        assert!(!Arc::ptr_eq(&left.entries, &snapshot.entries));
        assert_eq!(left.iter().map(|(r, _)| r).collect::<Vec<_>>(), [a, c, e]);
        assert_eq!(snapshot.iter().map(|(r, _)| r).collect::<Vec<_>>(), [a, c]);
        drop(left);
        drop(right);
        assert_eq!(snapshot.iter().map(|(r, _)| r).collect::<Vec<_>>(), [a, c]);
        assert_eq!(
            session.stats(),
            HistoryStats {
                entries: 2,
                payload_bytes: 2,
                references: 2
            }
        );
        drop(snapshot);
        assert_eq!(
            session.stats(),
            HistoryStats {
                entries: 0,
                payload_bytes: 0,
                references: 0
            }
        );
    }
    Ok(())
}

#[test]
fn history_compaction_retains_originals_atomically() -> Result<(), String> {
    let session = HistorySession::new(HistoryBudget {
        max_payload_bytes: 4096,
        max_references: 100,
    });
    let message = |role, body: &[u8]| Content::Message {
        role,
        origin: "source".into(),
        body: body.to_vec(),
    };
    let summary = || message(Role::User, b"summary");
    let mut parent = session.view();
    let items = [
        message(Role::System, b"instructions"),
        message(Role::User, b"before"),
        Content::AssistantCall {
            origin: "p".into(),
            call_id: "id".into(),
            name: "tool".into(),
            arguments: vec![0, 255],
        },
        Content::ToolResult {
            origin: "t".into(),
            call_id: "id".into(),
            body: vec![255, 0],
        },
        message(Role::User, b"after"),
    ];
    for item in &items {
        parent.append(item.clone())?;
    }
    let mut branch = parent.fork_prefix(parent.len())?;
    let sibling = parent.snapshot();
    let before = session.stats();
    assert!(
        branch
            .replace_range(1..2, message(Role::Assistant, b"summary"))
            .is_err()
    );
    assert_eq!(session.stats(), before);
    for range in [0..2, 2..3, 3..4, 4..4, 4..6] {
        assert!(branch.replace_range(range, summary()).is_err());
        assert_eq!(session.stats(), before);
        assert_eq!(
            branch.iter().map(|(_, c)| c.clone()).collect::<Vec<_>>(),
            items
        );
    }
    let original_refs = branch.iter().map(|(r, _)| r).collect::<Vec<_>>();
    let first = branch.replace_range(1..4, summary())?;
    assert_eq!(
        branch.iter().map(|(_, c)| c.clone()).collect::<Vec<_>>(),
        [items[0].clone(), summary(), items[4].clone()]
    );
    assert_eq!(
        parent.iter().map(|(_, c)| c.clone()).collect::<Vec<_>>(),
        items
    );
    assert_eq!(
        sibling.iter().map(|(_, c)| c.clone()).collect::<Vec<_>>(),
        items
    );
    let originals = branch.originals(1).ok_or("missing originals")?;
    let originals_again = branch.originals(1).ok_or("missing originals")?;
    assert!(Arc::ptr_eq(&originals.entries, &originals_again.entries));
    assert!(originals.originals(0).is_none());
    drop(originals_again);
    assert_eq!(
        originals.iter().map(|(r, _)| r).collect::<Vec<_>>(),
        original_refs[1..4]
    );
    assert_eq!(
        originals.iter().map(|(_, c)| c.clone()).collect::<Vec<_>>(),
        items[1..4]
    );
    branch.replace_range(1..2, summary())?;
    let nested = branch.originals(1).ok_or("missing nested")?;
    assert_eq!(nested.iter().next().map(|(r, _)| r), Some(first));
    assert_eq!(
        nested
            .originals(0)
            .ok_or("missing nested originals")?
            .iter()
            .map(|(r, _)| r)
            .collect::<Vec<_>>(),
        original_refs[1..4]
    );
    drop(parent);
    drop(sibling);
    drop(originals);
    drop(nested);
    for _ in 2..MAX_SUMMARY_DEPTH {
        branch.replace_range(1..2, summary())?;
    }
    let at_limit = session.stats();
    assert!(branch.replace_range(1..2, summary()).is_err());
    assert_eq!(session.stats(), at_limit);
    drop(branch);
    assert_eq!(
        session.stats(),
        HistoryStats {
            entries: 0,
            payload_bytes: 0,
            references: 0
        }
    );

    let mut incomplete = session.view();
    incomplete.append(items[2].clone())?;
    let before = session.stats();
    assert!(incomplete.replace_range(0..1, summary()).is_err());
    assert_eq!(session.stats(), before);
    drop(incomplete);
    let mut reused = session.view();
    for item in [&items[2], &items[3], &items[2], &items[3], &items[2]] {
        reused.append(item.clone())?;
    }
    reused.replace_range(0..2, summary())?;
    reused.replace_range(1..3, summary())?;
    let before = session.stats();
    assert!(reused.replace_range(2..3, summary()).is_err());
    assert_eq!(session.stats(), before);
    drop(reused);
    let mut ambiguous = session.view();
    ambiguous.append(items[2].clone())?;
    ambiguous.append(items[2].clone())?;
    ambiguous.append(items[3].clone())?;
    let before = session.stats();
    assert!(ambiguous.replace_range(0..3, summary()).is_err());
    assert_eq!(session.stats(), before);
    drop(ambiguous);
    let limited = HistorySession::new(HistoryBudget {
        max_payload_bytes: 100,
        max_references: 1,
    });
    let mut view = limited.view();
    let reference = view.append(message(Role::User, b"one"))?;
    let before = limited.stats();
    assert!(view.replace_range(0..1, summary()).is_err());
    assert_eq!(limited.stats(), before);
    assert_eq!(view.iter().next().map(|(r, _)| r), Some(reference));
    Ok(())
}
