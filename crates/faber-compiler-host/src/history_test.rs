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
