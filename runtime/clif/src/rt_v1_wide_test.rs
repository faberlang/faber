use crate::rt_v1_wide::*;
use crate::text::text_bytes;
use crate::with_run_arena;

fn slot_bytes(bits: u16) -> usize {
    8 + usize::from(bits).div_ceil(64) * 8
}

#[repr(C, align(8))]
struct WideSlot {
    words: Vec<u64>,
}

impl WideSlot {
    fn new(bits: u16) -> Self {
        let count = slot_bytes(bits) / 8;
        Self {
            words: vec![0_u64; count],
        }
    }

    fn as_ptr(&self) -> *const u8 {
        self.words.as_ptr().cast::<u8>()
    }

    fn as_mut_ptr(&mut self) -> *mut u8 {
        self.words.as_mut_ptr().cast::<u8>()
    }
}

fn with_text_handle<R>(s: &str, f: impl FnOnce(*const u8) -> R) -> R {
    let raw = s.as_bytes();
    let len = i64::try_from(raw.len()).expect("len fits i64");
    let mut buf = Vec::with_capacity(8 + raw.len());
    buf.extend_from_slice(&len.to_le_bytes());
    buf.extend_from_slice(raw);
    let mut words = vec![0_u64; buf.len().div_ceil(8)];
    unsafe {
        std::ptr::copy_nonoverlapping(buf.as_ptr(), words.as_mut_ptr().cast::<u8>(), buf.len());
    }
    f(words.as_ptr().cast::<u8>())
}

unsafe fn read_text(handle: *const u8) -> String {
    let bytes = unsafe { text_bytes(handle) };
    std::str::from_utf8(bytes).expect("utf8").to_owned()
}

#[test]
fn rt_v1_wide_arithmetic_widening_and_non_power_of_two() {
    unsafe {
        with_run_arena(vec![], |arena| {
            let arena_ptr = arena as *const crate::arena::Arena;
            {
                // u128::MAX + 1 -> u256
                let mut max_u128 = WideSlot::new(256);
                let mut one = WideSlot::new(256);
                let mut sum = WideSlot::new(256);
                __faber_rt_v1_wide_limbs_from_i128(
                    arena_ptr,
                    max_u128.as_mut_ptr(),
                    -1,
                    -1,
                    256,
                    0,
                    0,
                );
                __faber_rt_v1_wide_limbs_from_i64(arena_ptr, one.as_mut_ptr(), 1, 256, 0, 0);
                __faber_rt_v1_wide_limbs_binop(
                    arena_ptr,
                    sum.as_mut_ptr(),
                    0,
                    max_u128.as_ptr(),
                    one.as_ptr(),
                    256,
                    0,
                );
                assert_eq!(
                    read_text(__faber_rt_v1_wide_limbs_text(arena_ptr, sum.as_ptr())),
                    "340282366920938463463374607431768211456"
                );

                // u256 multiply: 2^64 * 2^64 == 2^128
                let mut a = WideSlot::new(256);
                let mut prod = WideSlot::new(256);
                let d = b"18446744073709551616";
                __faber_rt_v1_wide_limbs_from_dec(
                    arena_ptr,
                    a.as_mut_ptr(),
                    d.as_ptr(),
                    i64::try_from(d.len()).unwrap(),
                    256,
                    0,
                    0,
                );
                __faber_rt_v1_wide_limbs_binop(
                    arena_ptr,
                    prod.as_mut_ptr(),
                    2,
                    a.as_ptr(),
                    a.as_ptr(),
                    256,
                    0,
                );
                assert_eq!(
                    __faber_rt_v1_wide_limbs_cmp(arena_ptr, prod.as_ptr(), sum.as_ptr()),
                    0
                );

                // i512 negative + u512 positive == 0
                let mut s512 = WideSlot::new(512);
                let mut u512 = WideSlot::new(512);
                let mut zero512 = WideSlot::new(512);
                let neg = b"-1000000000000000000000000000000";
                let pos = b"1000000000000000000000000000000";
                __faber_rt_v1_wide_limbs_from_dec(
                    arena_ptr,
                    s512.as_mut_ptr(),
                    neg.as_ptr(),
                    i64::try_from(neg.len()).unwrap(),
                    512,
                    1,
                    0,
                );
                __faber_rt_v1_wide_limbs_from_dec(
                    arena_ptr,
                    u512.as_mut_ptr(),
                    pos.as_ptr(),
                    i64::try_from(pos.len()).unwrap(),
                    512,
                    0,
                    0,
                );
                __faber_rt_v1_wide_limbs_binop(
                    arena_ptr,
                    zero512.as_mut_ptr(),
                    0,
                    s512.as_ptr(),
                    u512.as_ptr(),
                    512,
                    1,
                );
                assert_eq!(
                    read_text(__faber_rt_v1_wide_limbs_text(arena_ptr, zero512.as_ptr())),
                    "0"
                );

                // Non-power-of-two i192 unary neg and u300 copy/format
                let mut i192 = WideSlot::new(192);
                let mut neg192 = WideSlot::new(192);
                __faber_rt_v1_wide_limbs_from_i64(arena_ptr, i192.as_mut_ptr(), -42, 192, 1, 0);
                __faber_rt_v1_wide_limbs_unop(
                    arena_ptr,
                    neg192.as_mut_ptr(),
                    0,
                    i192.as_ptr(),
                    192,
                    1,
                );
                assert_eq!(
                    read_text(__faber_rt_v1_wide_limbs_text(arena_ptr, neg192.as_ptr())),
                    "42"
                );

                let mut u300 = WideSlot::new(300);
                __faber_rt_v1_wide_limbs_from_u64(arena_ptr, u300.as_mut_ptr(), 255, 300, 0, 0);
                with_text_handle("0x", |spec| {
                    assert_eq!(
                        read_text(__faber_rt_v1_wide_limbs_format(
                            arena_ptr,
                            u300.as_ptr(),
                            spec
                        )),
                        "ff"
                    );
                });
            }
        })
    };
}

#[test]
fn rt_v1_wide_bits_bitcasts_shifts_and_stores() {
    unsafe {
        with_run_arena(vec![], |arena| {
            let arena_ptr = arena as *const crate::arena::Arena;
            {
                // signed[200] -1 -> bits[200] -> signed[200] -1 and bitwise NOT == 0
                let mut s200 = WideSlot::new(200);
                let mut b200 = WideSlot::new(200);
                let mut back = WideSlot::new(200);
                let mut not_b200 = WideSlot::new(200);
                __faber_rt_v1_wide_limbs_from_i64(arena_ptr, s200.as_mut_ptr(), -1, 200, 1, 0);
                __faber_rt_v1_wide_limbs_reinterpret(
                    arena_ptr,
                    b200.as_mut_ptr(),
                    s200.as_ptr(),
                    200,
                    0,
                    1,
                );
                __faber_rt_v1_wide_limbs_reinterpret(
                    arena_ptr,
                    back.as_mut_ptr(),
                    b200.as_ptr(),
                    200,
                    1,
                    0,
                );
                __faber_rt_v1_wide_bits_not(arena_ptr, not_b200.as_mut_ptr(), b200.as_ptr(), 200);
                assert_eq!(
                    read_text(__faber_rt_v1_wide_limbs_text(arena_ptr, back.as_ptr())),
                    "-1"
                );
                assert_eq!(
                    read_text(__faber_rt_v1_wide_limbs_text(arena_ptr, not_b200.as_ptr())),
                    "0x00000000000000000000000000000000000000000000000000"
                );

                // bits[1024] shift round-trip and MSB overflow
                let mut b_one = WideSlot::new(1024);
                let mut b_hi = WideSlot::new(1024);
                let mut b_back = WideSlot::new(1024);
                let mut b_zero = WideSlot::new(1024);
                __faber_rt_v1_wide_limbs_from_u64(arena_ptr, b_one.as_mut_ptr(), 1, 1024, 0, 1);
                __faber_rt_v1_wide_bits_shift(
                    arena_ptr,
                    b_hi.as_mut_ptr(),
                    0,
                    b_one.as_ptr(),
                    1023,
                    0,
                    1024,
                );
                __faber_rt_v1_wide_bits_shift(
                    arena_ptr,
                    b_back.as_mut_ptr(),
                    1,
                    b_hi.as_ptr(),
                    1023,
                    0,
                    1024,
                );
                __faber_rt_v1_wide_bits_shift(
                    arena_ptr,
                    b_zero.as_mut_ptr(),
                    0,
                    b_hi.as_ptr(),
                    1,
                    0,
                    1024,
                );
                assert_eq!(
                    __faber_rt_v1_wide_limbs_cmp(arena_ptr, b_back.as_ptr(), b_one.as_ptr()),
                    0
                );
                let mut zero_slot = WideSlot::new(1024);
                __faber_rt_v1_wide_limbs_from_u64(arena_ptr, zero_slot.as_mut_ptr(), 0, 1024, 0, 1);
                assert_eq!(
                    __faber_rt_v1_wide_limbs_cmp(arena_ptr, b_zero.as_ptr(), zero_slot.as_ptr()),
                    0
                );

                // Wrapping & saturating store from u256(u128::MAX + 2) -> u128
                let mut big = WideSlot::new(256);
                let mut two = WideSlot::new(256);
                let mut val = WideSlot::new(256);
                let mut wrap = WideSlot::new(128);
                let mut sat = WideSlot::new(128);
                __faber_rt_v1_wide_limbs_from_i128(arena_ptr, big.as_mut_ptr(), -1, -1, 256, 0, 0);
                __faber_rt_v1_wide_limbs_from_u64(arena_ptr, two.as_mut_ptr(), 2, 256, 0, 0);
                __faber_rt_v1_wide_limbs_binop(
                    arena_ptr,
                    val.as_mut_ptr(),
                    0,
                    big.as_ptr(),
                    two.as_ptr(),
                    256,
                    0,
                );
                __faber_rt_v1_wide_limbs_store(
                    arena_ptr,
                    wrap.as_mut_ptr(),
                    val.as_ptr(),
                    128,
                    0,
                    1,
                    std::ptr::null(),
                    0,
                );
                __faber_rt_v1_wide_limbs_store(
                    arena_ptr,
                    sat.as_mut_ptr(),
                    val.as_ptr(),
                    128,
                    0,
                    2,
                    std::ptr::null(),
                    0,
                );
                assert_eq!(
                    read_text(__faber_rt_v1_wide_limbs_text(arena_ptr, wrap.as_ptr())),
                    "1"
                );
                assert_eq!(
                    read_text(__faber_rt_v1_wide_limbs_text(arena_ptr, sat.as_ptr())),
                    "340282366920938463463374607431768211455"
                );

                // Narrow store saturation and status
                let low = __faber_rt_v1_wide_limbs_to_narrow_store(
                    arena_ptr,
                    val.as_ptr(),
                    0,
                    0,
                    u64::MAX.cast_signed(),
                    0,
                    2,
                    std::ptr::null(),
                    0,
                );
                assert_eq!(low, -1);
                assert_eq!(__faber_rt_v1_wide_hi(arena_ptr), 0);
                assert_eq!(__faber_rt_v1_parse_status(arena_ptr), 0);

                // Float & parse round-trips
                let mut parsed = WideSlot::new(256);
                with_text_handle("340282366920938463463374607431768211456", |txt| {
                    __faber_rt_v1_wide_limbs_parse(arena_ptr, parsed.as_mut_ptr(), txt, 10, 256, 0);
                });
                assert_eq!(__faber_rt_v1_parse_status(arena_ptr), 0);
                let f = __faber_rt_v1_wide_limbs_to_float(arena_ptr, parsed.as_ptr(), 0);
                assert_eq!(f, 340_282_366_920_938_463_463_374_607_431_768_211_456.0);
                assert_eq!(
                    __faber_rt_v1_wide_limbs_cmp_float(arena_ptr, parsed.as_ptr(), f),
                    0
                );
                let mut from_f = WideSlot::new(256);
                __faber_rt_v1_wide_limbs_from_float(
                    arena_ptr,
                    from_f.as_mut_ptr(),
                    42.9,
                    3,
                    256,
                    1,
                );
                assert_eq!(__faber_rt_v1_parse_status(arena_ptr), 0);
                assert_eq!(
                    read_text(__faber_rt_v1_wide_limbs_text(arena_ptr, from_f.as_ptr())),
                    "42"
                );
            }
        })
    };
}
