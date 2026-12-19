//! Verify that fixed-width wide integer and wide raw-bits runtime helpers operate
//! strictly on caller-owned stack buffers with zero arena allocation (passing a null
//! arena pointer to prove the arena is never dereferenced).

use std::ptr;

#[repr(C, align(8))]
struct WideSlot<const LIMBS: usize> {
    header: u64,
    limbs: [u64; LIMBS],
}

impl<const LIMBS: usize> WideSlot<LIMBS> {
    const fn zeroed() -> Self {
        Self {
            header: 0,
            limbs: [0; LIMBS],
        }
    }

    fn as_mut_ptr(&mut self) -> *mut u8 {
        ptr::from_mut(self).cast::<u8>()
    }

    fn as_ptr(&self) -> *const u8 {
        ptr::from_ref(self).cast::<u8>()
    }
}

#[test]
fn wide_limbs_arithmetic_executes_purely_on_stack_without_arena() {
    let null_arena = ptr::null();

    // 256-bit stack slots: 1 << 128, then / 2 -> 2^127, all with null arena.
    let mut one = WideSlot::<4>::zeroed();
    let mut shift = WideSlot::<4>::zeroed();
    let mut shifted = WideSlot::<4>::zeroed();
    let mut two = WideSlot::<4>::zeroed();
    let mut half = WideSlot::<4>::zeroed();
    let mut copied = WideSlot::<4>::zeroed();

    unsafe {
        faber_rt_clif::__faber_clif_v1_wide_limbs_from_u64(
            null_arena,
            one.as_mut_ptr(),
            1,
            256,
            0,
            0,
        );
        faber_rt_clif::__faber_clif_v1_wide_limbs_from_u64(
            null_arena,
            shift.as_mut_ptr(),
            128,
            128,
            0,
            0,
        );
        // op 8 = Shl
        faber_rt_clif::__faber_clif_v1_wide_limbs_binop(
            null_arena,
            shifted.as_mut_ptr(),
            8,
            one.as_ptr(),
            shift.as_ptr(),
            256,
            0,
        );
        assert_eq!(shifted.limbs, [0, 0, 1, 0]);

        faber_rt_clif::__faber_clif_v1_wide_limbs_from_u64(
            null_arena,
            two.as_mut_ptr(),
            2,
            256,
            0,
            0,
        );
        // op 3 = Div
        faber_rt_clif::__faber_clif_v1_wide_limbs_binop(
            null_arena,
            half.as_mut_ptr(),
            3,
            shifted.as_ptr(),
            two.as_ptr(),
            256,
            0,
        );
        assert_eq!(half.limbs, [0, 1_u64 << 63, 0, 0]);

        // Value-copy into a second stack slot and verify ordering with null arena.
        faber_rt_clif::__faber_clif_v1_wide_limbs_copy(
            null_arena,
            copied.as_mut_ptr(),
            half.as_ptr(),
            256,
        );
        assert_eq!(
            faber_rt_clif::__faber_clif_v1_wide_limbs_cmp(
                null_arena,
                copied.as_ptr(),
                half.as_ptr(),
            ),
            0
        );

        // Wrapping store of u128::MAX + 2 into u128 on stack with null arena.
        let dec = b"340282366920938463463374607431768211457";
        let mut wide = WideSlot::<4>::zeroed();
        let mut wrapped = WideSlot::<2>::zeroed();
        faber_rt_clif::__faber_clif_v1_wide_limbs_from_dec(
            null_arena,
            wide.as_mut_ptr(),
            dec.as_ptr(),
            i64::try_from(dec.len()).unwrap_or(0),
            256,
            0,
            0,
        );
        faber_rt_clif::__faber_clif_v1_wide_limbs_store(
            null_arena,
            wrapped.as_mut_ptr(),
            wide.as_ptr(),
            128,
            0,
            1, // wrapping
            ptr::null(),
            0,
        );
        assert_eq!(wrapped.limbs, [1, 0]);

        // Wide raw bits NOT / XOR / shift on stack with null arena.
        let mut bits_a = WideSlot::<4>::zeroed();
        let mut bits_not = WideSlot::<4>::zeroed();
        let mut bits_xor = WideSlot::<4>::zeroed();
        faber_rt_clif::__faber_clif_v1_wide_limbs_from_u64(
            null_arena,
            bits_a.as_mut_ptr(),
            0xff,
            200,
            0,
            1,
        );
        faber_rt_clif::__faber_clif_v1_wide_bits_not(
            null_arena,
            bits_not.as_mut_ptr(),
            bits_a.as_ptr(),
            200,
        );
        faber_rt_clif::__faber_clif_v1_wide_bits_binop(
            null_arena,
            bits_xor.as_mut_ptr(),
            2, // Xor
            bits_a.as_ptr(),
            bits_not.as_ptr(),
            200,
        );
        assert_eq!(bits_xor.limbs, [u64::MAX, u64::MAX, u64::MAX, 0xff]);

        // Above-512-bit (u1024 = 16 limbs) arithmetic on stack with null arena and zero heap scratch.
        let mut one_1024 = WideSlot::<16>::zeroed();
        let mut sh600 = WideSlot::<2>::zeroed();
        let mut pow600 = WideSlot::<16>::zeroed();
        let mut three_1024 = WideSlot::<16>::zeroed();
        let mut prod_1024 = WideSlot::<16>::zeroed();
        let mut quot_1024 = WideSlot::<16>::zeroed();
        faber_rt_clif::__faber_clif_v1_wide_limbs_from_u64(
            null_arena,
            one_1024.as_mut_ptr(),
            1,
            1024,
            0,
            0,
        );
        faber_rt_clif::__faber_clif_v1_wide_limbs_from_u64(
            null_arena,
            sh600.as_mut_ptr(),
            600,
            128,
            0,
            0,
        );
        faber_rt_clif::__faber_clif_v1_wide_limbs_binop(
            null_arena,
            pow600.as_mut_ptr(),
            8, // Shl
            one_1024.as_ptr(),
            sh600.as_ptr(),
            1024,
            0,
        );
        faber_rt_clif::__faber_clif_v1_wide_limbs_from_u64(
            null_arena,
            three_1024.as_mut_ptr(),
            3,
            1024,
            0,
            0,
        );
        faber_rt_clif::__faber_clif_v1_wide_limbs_binop(
            null_arena,
            prod_1024.as_mut_ptr(),
            2, // Mul
            pow600.as_ptr(),
            three_1024.as_ptr(),
            1024,
            0,
        );
        faber_rt_clif::__faber_clif_v1_wide_limbs_binop(
            null_arena,
            quot_1024.as_mut_ptr(),
            3, // Div
            prod_1024.as_ptr(),
            three_1024.as_ptr(),
            1024,
            0,
        );
        assert_eq!(
            faber_rt_clif::__faber_clif_v1_wide_limbs_cmp(
                null_arena,
                quot_1024.as_ptr(),
                pow600.as_ptr(),
            ),
            0
        );
    }
}

#[test]
fn bounded_bitwise_shift_and_power_use_caller_slots() {
    for bits in [255, 256, 511, 512] {
        let mut lhs = WideSlot::<8>::zeroed();
        let mut rhs = WideSlot::<8>::zeroed();
        let mut out = WideSlot::<8>::zeroed();
        unsafe {
            faber_rt_clif::__faber_clif_v1_wide_limbs_from_u64(
                ptr::null(),
                lhs.as_mut_ptr(),
                3,
                bits,
                0,
                0,
            );
            faber_rt_clif::__faber_clif_v1_wide_limbs_from_u64(
                ptr::null(),
                rhs.as_mut_ptr(),
                65,
                bits,
                0,
                0,
            );
            for (op, expected) in [
                (5, [1, 0, 0]),
                (6, [67, 0, 0]),
                (7, [66, 0, 0]),
                (8, [0, 6, 0]),
                (9, [0, 0, 0]),
            ] {
                faber_rt_clif::__faber_clif_v1_wide_limbs_binop(
                    ptr::null(),
                    out.as_mut_ptr(),
                    op,
                    lhs.as_ptr(),
                    rhs.as_ptr(),
                    bits,
                    0,
                );
                assert_eq!(out.limbs[..3], expected);
            }
            faber_rt_clif::__faber_clif_v1_wide_limbs_from_u64(
                ptr::null(),
                rhs.as_mut_ptr(),
                65,
                bits,
                0,
                0,
            );
            faber_rt_clif::__faber_clif_v1_wide_limbs_from_u64(
                ptr::null(),
                lhs.as_mut_ptr(),
                2,
                bits,
                0,
                0,
            );
            faber_rt_clif::__faber_clif_v1_wide_limbs_binop(
                ptr::null(),
                out.as_mut_ptr(),
                10,
                lhs.as_ptr(),
                rhs.as_ptr(),
                bits,
                0,
            );
            assert_eq!(out.limbs[..3], [0, 2, 0]);
        }
    }
}

struct CountingAllocator;

thread_local! {
    static ALLOCATIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

// SAFETY: all allocation and deallocation is delegated to the system allocator.
unsafe impl std::alloc::GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: std::alloc::Layout) -> *mut u8 {
        ALLOCATIONS.with(|count| count.set(count.get() + 1));
        // SAFETY: the caller supplies a valid layout.
        unsafe { std::alloc::System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: std::alloc::Layout) {
        // SAFETY: ptr and layout come from the system allocation.
        unsafe { std::alloc::System.dealloc(ptr, layout) };
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

#[test]
fn bounded_integer_operations_do_not_allocate() {
    let mut lhs = WideSlot::<8>::zeroed();
    let mut rhs = WideSlot::<8>::zeroed();
    let mut out = WideSlot::<8>::zeroed();
    unsafe {
        faber_rt_clif::__faber_clif_v1_wide_limbs_from_u64(
            ptr::null(),
            lhs.as_mut_ptr(),
            3,
            512,
            0,
            0,
        );
        faber_rt_clif::__faber_clif_v1_wide_limbs_from_u64(
            ptr::null(),
            rhs.as_mut_ptr(),
            65,
            512,
            0,
            0,
        );
        let before = ALLOCATIONS.with(std::cell::Cell::get);
        for op in [5, 6, 7, 8, 9, 10] {
            faber_rt_clif::__faber_clif_v1_wide_limbs_binop(
                ptr::null(),
                out.as_mut_ptr(),
                op,
                lhs.as_ptr(),
                rhs.as_ptr(),
                512,
                0,
            );
        }
        let after = ALLOCATIONS.with(std::cell::Cell::get);
        assert_eq!(after, before);
    }
}
