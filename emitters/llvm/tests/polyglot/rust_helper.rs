#![no_std]

use core::panic::PanicInfo;

#[panic_handler]
fn panic(_: &PanicInfo) -> ! {
    loop {}
}

extern "C" {
    fn faber_mix_add(a: i64, b: i64) -> i64;
}

#[no_mangle]
pub extern "C" fn rust_polyglot_mix(a: i64, b: i64) -> i64 {
    a.wrapping_mul(31).wrapping_add(b ^ 0x5a5a5a5a)
}

#[no_mangle]
pub extern "C" fn rust_calls_faber(a: i64, b: i64) -> i64 {
    let base = unsafe { faber_mix_add(a, b) };
    base.wrapping_mul(7).wrapping_add(a ^ b)
}
