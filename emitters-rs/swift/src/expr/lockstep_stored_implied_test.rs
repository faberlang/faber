//! A stored lockstep source reads its tuple's implied tag at run time.

use super::*;

/// A stored source's held walk branches on the tuple's implied tag: the
/// length ascends only when it is set (a far bound below the start holds
/// no members, it never walks downward), and the member indexes upward
/// under the tag while an explicit interval keeps the runtime direction.
#[test]
fn stored_length_and_member_branch_on_the_implied_tag() {
    let held = Walk::Range(Held {
        from: "_r.0".to_owned(),
        to: "_r.1".to_owned(),
        step: "UInt(_r.3)".to_owned(),
        oversized_step: None,
        endpoint: Endpoint::Stored("_r".to_owned()),
        wide: Wide::Int,
        binder_swift: None,
        descending: false,
        implied_expr: Some("_r.4".to_owned()),
    });
    let mut writer = CodeWriter::new();
    let entries = [held, Walk::List("_xs".to_owned())];
    emit_mixed_extent_checks(&entries, 7, &mut writer).unwrap();
    let count = writer.finish();
    assert!(
        count.contains("(_r.4) ? ((_r.2) ? _r.0 > _r.1 : _r.0 >= _r.1)"),
        "{count}"
    );
    assert!(count.contains("(_r.4) ? (((_r.0 <= _r.1) ?"), "{count}");
    assert!(count.contains("/ UInt(_r.3)"), "{count}");
    assert!(!count.contains("Swift.min("), "{count}");
    // The member indexes upward under the tag, directionally otherwise.
    let Walk::Range(held_range) = &entries[0] else {
        unreachable!()
    };
    let member = held_range.member("i");
    assert!(
        member.contains("(_r.4) ? (UInt(bitPattern: _r.0) &+ ("),
        "{member}"
    );
    assert!(
        member.contains(" : ((_r.0 <= _r.1) ? (UInt(bitPattern: _r.0) &+ "),
        "{member}"
    );
    // Without the tag the stored count keeps its bidirectional shape.
    let explicit = Walk::Range(Held {
        from: held_range.from.clone(),
        to: held_range.to.clone(),
        step: held_range.step.clone(),
        oversized_step: None,
        endpoint: Endpoint::Stored("_r".to_owned()),
        wide: Wide::Int,
        binder_swift: None,
        descending: false,
        implied_expr: None,
    });
    let mut writer = CodeWriter::new();
    emit_mixed_extent_checks(&[explicit, Walk::List("_xs".to_owned())], 8, &mut writer).unwrap();
    let count = writer.finish();
    assert!(count.contains("((_r.2) || (_r.0 != _r.1))"), "{count}");
}
