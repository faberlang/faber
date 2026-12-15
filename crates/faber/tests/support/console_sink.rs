//! Test adapter: observe the real send queue as console output for JIT fixtures.
//!
//! The runtime's generic conversation send enqueues frames; it does not itself
//! attach a console consumer. Keep that send and expose its text to the parent
//! process so these tests can assert every rendered line.

use std::io::Write;

unsafe extern "C" fn send_console(
    arena: *const faber_rt_clif::Arena,
    handle: i64,
    tag: i32,
    bits: i64,
) -> i8 {
    let sent = faber_rt_clif::sermo::__faber_clif_v1_sermo_send(arena, handle, tag, bits);
    if sent != 0 {
        assert_eq!(i64::from(tag), radix_mir_clif::abi::TAG_TEXT);
        let text = bits as *const u8;
        // SAFETY: a successful text send is passed a live CLIF text handle.
        let len = unsafe { std::ptr::read_unaligned(text.cast::<i64>()) };
        let bytes =
            unsafe { std::slice::from_raw_parts(text.add(8), usize::try_from(len).unwrap()) };
        std::io::stdout()
            .lock()
            .write_all(bytes)
            .expect("console output");
    }
    sent
}

pub fn symbols() -> Vec<(&'static str, *const u8)> {
    let mut symbols = faber_rt_clif::runtime_symbols();
    let slot = symbols
        .iter_mut()
        .find(|(name, _)| *name == radix_mir_clif::abi::SERMO_SEND.name)
        .expect("send symbol");
    slot.1 = send_console as *const u8;
    symbols
}
