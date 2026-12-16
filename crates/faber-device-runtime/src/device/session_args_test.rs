use super::SlotBytes;

#[test]
fn slot_bytes_round_trip_uses_inline_storage_through_32_bytes() {
    for len in [0, 4, 32] {
        let input: Vec<u8> = (0..len).map(|i| i as u8).collect();
        let slot = SlotBytes::from_slice(&input);
        assert_eq!(slot.as_slice(), input);
        assert_eq!(slot.len(), len);
        assert!(matches!(slot, SlotBytes::Inline { .. }));
    }
}

#[test]
fn slot_bytes_round_trip_uses_heap_above_32_bytes() {
    let input: Vec<u8> = (0..33).map(|i| i as u8).collect();
    let slot = SlotBytes::from_slice(&input);
    assert_eq!(slot.as_slice(), input);
    assert_eq!(slot.len(), 33);
    assert!(matches!(slot, SlotBytes::Heap(_)));
}
