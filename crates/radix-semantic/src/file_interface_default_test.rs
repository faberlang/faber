use super::{FileInterfaceError, local_slot};

#[test]
fn local_slots_accept_the_u32_boundary() {
    let last_slot = usize::try_from(u32::MAX).expect("u32 fits in usize");
    assert_eq!(local_slot(last_slot), Ok(u32::MAX));
}

#[cfg(target_pointer_width = "64")]
#[test]
fn local_slots_reject_indices_outside_the_u32_namespace() {
    let first_invalid = usize::try_from(u64::from(u32::MAX) + 1).expect("fits in usize");
    assert_eq!(
        local_slot(first_invalid),
        Err(FileInterfaceError::FieldDefaultSlotOverflow)
    );
}
