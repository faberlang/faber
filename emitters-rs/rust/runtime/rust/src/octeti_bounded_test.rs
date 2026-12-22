use super::{OctetiN, OctetiNOverflow};

fn assert_clone<T: Clone>() {}
fn assert_copy<T: Copy>() {}

#[test]
fn construct_n8_of_length_8() {
    let a = OctetiN::<8>::new(&[1, 2, 3, 4, 5, 6, 7, 8]).expect("length 8 fits octeti<8>");
    assert_eq!(a.len(), 8);
    assert_eq!(a.longitudo(), 8);
    assert_eq!(a.as_bytes(), &[1, 2, 3, 4, 5, 6, 7, 8]);
    assert!(!a.vacua());
}

#[test]
fn mutable_slice_is_limited_to_the_initialized_prefix() {
    let mut bytes = OctetiN::<4>::new(&[1, 2]).unwrap();
    bytes.as_mut_slice().reverse();

    assert_eq!(bytes.as_bytes(), &[2, 1]);
    assert_eq!(bytes.bytes, [2, 1, 0, 0]);
}

#[test]
fn append_of_ninth_byte_fails_closed() {
    let mut a = OctetiN::<8>::new(&[1, 2, 3, 4, 5, 6, 7, 8]).expect("length 8 fits");
    let err = a
        .appende(9)
        .expect_err("9th byte must fail against declared N=8");
    assert_eq!(
        err,
        OctetiNOverflow {
            capacity: 8,
            attempted: 9,
        }
    );
    assert_eq!(a.as_bytes(), &[1, 2, 3, 4, 5, 6, 7, 8]);
    assert_eq!(a.len(), 8);
}

#[test]
fn octeti1_is_copy() {
    assert_copy::<OctetiN<1>>();
    let a = OctetiN::<1>::from_byte(0xff);
    let b = a;
    let c = a;
    assert_eq!(b.as_bytes(), &[0xff]);
    assert_eq!(c.as_bytes(), &[0xff]);
    assert_eq!(a.to_byte(), Some(0xff));
    assert_eq!(
        std::mem::size_of::<OctetiN<1>>(),
        std::mem::size_of::<SelfSize>()
    );
}

/// Layout probe: `octeti<1>` is the byte plus `len`, no heap slot.
struct SelfSize {
    _bytes: [u8; 1],
    _len: usize,
}

#[test]
fn octeti8_is_clone() {
    assert_clone::<OctetiN<8>>();
    let a = OctetiN::<8>::new(&[0x80, 0xff]).unwrap();
    let b = a.clone();
    assert_eq!(a, b);
}

#[test]
fn spare_bytes_are_unreadable() {
    let a = OctetiN::<8>::new(&[0xab, 0xcd]).unwrap();
    assert_eq!(a.len(), 2);
    assert_eq!(a.as_bytes(), &[0xab, 0xcd]);
    assert_eq!(a.get(0), Some(0xab));
    assert_eq!(a.get(1), Some(0xcd));
    assert_eq!(a.get(2), None);
    assert_eq!(a.get(7), None);
    assert_eq!(format!("{a:?}"), "OctetiN { n: 8, payload: [171, 205] }");
    assert_eq!(format!("{a}"), "[0xab, 0xcd]");
}

#[test]
fn is_empty_matches_vacua() {
    let empty = OctetiN::<8>::empty();
    assert_eq!(empty.is_empty(), empty.vacua());
    assert!(empty.is_empty());
    let filled = OctetiN::<8>::new(&[0xab, 0xcd]).unwrap();
    assert_eq!(filled.is_empty(), filled.vacua());
    assert!(!filled.is_empty());
}

#[test]
fn n0_is_empty_only() {
    let a = OctetiN::<0>::new(&[]).expect("empty fits octeti<0>");
    assert!(a.vacua());
    assert_eq!(a.len(), 0);
    assert_eq!(a.as_bytes(), b"");
    let err = OctetiN::<0>::new(&[1]).expect_err("any byte overflows N=0");
    assert_eq!(
        err,
        OctetiNOverflow {
            capacity: 0,
            attempted: 1,
        }
    );
    let mut empty = OctetiN::<0>::empty();
    assert!(empty.appende(0xff).is_err());
    assert!(empty.vacua());
}

#[test]
fn new_rejects_payload_longer_than_n() {
    let err = OctetiN::<8>::new(&[0, 1, 2, 3, 4, 5, 6, 7, 8]).expect_err("9-byte payload vs N=8");
    assert_eq!(err.capacity, 8);
    assert_eq!(err.attempted, 9);
}

#[test]
fn removals_and_clear_restore_zeroed_spare_bytes() {
    let mut bytes = OctetiN::<5>::new(&[10, 20, 30, 40]).unwrap();
    assert_eq!(bytes.bytes, [10, 20, 30, 40, 0]);

    assert_eq!(bytes.remove_first(), Some(10));
    assert_eq!(bytes.as_bytes(), &[20, 30, 40]);
    assert_eq!(bytes.bytes, [20, 30, 40, 0, 0]);

    assert_eq!(bytes.pop(), Some(40));
    assert_eq!(bytes.as_bytes(), &[20, 30]);
    assert_eq!(bytes.bytes, [20, 30, 0, 0, 0]);

    bytes.clear();
    assert_eq!(bytes.len(), 0);
    assert_eq!(bytes.bytes, [0; 5]);
}

#[test]
fn conversions_to_from_bare_octeti() {
    let bounded = OctetiN::<8>::new(&[1, 2, 3]).unwrap();
    let unbounded: Vec<u8> = bounded.to_octeti();
    assert_eq!(unbounded, vec![1, 2, 3]);
    let round = OctetiN::<8>::try_from_octeti(&unbounded).unwrap();
    assert_eq!(round, bounded);
    let too_long = vec![0u8; 11];
    assert!(OctetiN::<8>::try_from_octeti(&too_long).is_err());
    let from_ref = Vec::<u8>::from(&bounded);
    assert_eq!(from_ref, unbounded);
    let via_try = OctetiN::<8>::try_from(unbounded.as_slice()).unwrap();
    assert_eq!(via_try.as_bytes(), &[1, 2, 3]);
    let via_vec_ref = OctetiN::<8>::try_from(&unbounded).unwrap();
    assert_eq!(via_vec_ref, bounded);
}

#[test]
fn accepts_non_ascii_bytes() {
    let a = OctetiN::<4>::new(&[0x00, 0x7f, 0x80, 0xff]).unwrap();
    assert_eq!(a.as_bytes(), &[0x00, 0x7f, 0x80, 0xff]);
    let mut b = OctetiN::<2>::empty();
    b.appende(0x80).unwrap();
    b.appende(0xff).unwrap();
    assert_eq!(b.as_bytes(), &[0x80, 0xff]);
    assert_eq!(OctetiN::<1>::from_byte(0x80).to_byte(), Some(0x80));
}

#[test]
fn empty_octeti1_is_copy_and_not_from_byte() {
    let a = OctetiN::<1>::empty();
    let b = a;
    assert!(a.vacua());
    assert_eq!(b.to_byte(), None);
    assert_eq!(OctetiN::<1>::from_byte(0x00).to_byte(), Some(0x00));
}
