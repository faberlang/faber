use super::{Region, bump_extent, region_block_size};

#[test]
fn region_reuses_blocks_by_class_in_lifo_order() {
    let region = Region::new();
    let mut first = 0_usize;
    let mut second = 0_usize;
    let first_ptr = (&mut first as *mut usize).cast::<u8>();
    let second_ptr = (&mut second as *mut usize).cast::<u8>();
    // SAFETY: both pointer-sized blocks remain exclusively owned and live.
    unsafe {
        assert!(region.take(3).is_null());
        region.put(3, first_ptr);
        region.put(3, second_ptr);
        assert!(region.take(4).is_null());
        assert_eq!(region.take(3), second_ptr);
        assert_eq!(region.take(3), first_ptr);
        assert!(region.take(3).is_null());
    }
}

#[test]
fn alignment_and_capacity_boundaries() {
    assert_eq!(bump_extent(1000, 3, 24, 8, 16), Some((1008, 16)));
    assert_eq!(bump_extent(1000, 3, 15, 8, 16), None);
    assert_eq!(bump_extent(1024, 0, 0, 0, 16), Some((1024, 0)));
    assert_eq!(region_block_size(9, 8, 8), Some(16));
    assert_eq!(region_block_size(0, 16, 8), Some(16));
}

#[test]
fn overflow_is_rejected() {
    assert_eq!(bump_extent(usize::MAX, 1, 4, 1, 1), None);
    assert_eq!(bump_extent(usize::MAX - 1, 0, 4, 1, 1), None);
    assert_eq!(region_block_size(usize::MAX, 1, 8), None);
}
