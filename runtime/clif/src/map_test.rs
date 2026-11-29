use super::*;

#[test]
fn map_index_slot_masks_high_and_low_hash_bits() {
    assert_eq!(map_index_slot(0xffff_ffff_ffff_ffff, 7), 7);
    assert_eq!(map_index_slot(0x1234_5678_9abc_def0, 15), 0);
    assert_eq!(map_index_slot(0x1234_5678_9abc_def5, 15), 5);
}

#[test]
fn map_module_has_no_clippy_suppressions() {
    assert!(!include_str!("map.rs").contains("clippy::"));
}
