// Trusted, locally emitted AArch64 Mach-O objects only. Single RX image with
// explicit runtime imports. Never treat foreign objects as safe input.
use object::{Object, ObjectSection, ObjectSymbol, RelocationFlags, RelocationTarget};
use std::collections::HashMap;
pub type Symbols = HashMap<&'static str, *const u8>;
pub fn load(bytes: &[u8], imports: &Symbols) -> Result<faber_rt_clif::Incipit, String> {
    if !cfg!(all(target_arch = "aarch64", target_os = "macos")) {
        return Err("resident loader requires macOS arm64".into());
    }
    let file = object::File::parse(bytes).map_err(|e| e.to_string())?;
    assert_eq!(file.architecture(), object::Architecture::Aarch64);
    let mut buf = vec![];
    for s in file.sections() {
        assert!(matches!(s.name().unwrap(), "__text" | "__const"));
        buf.resize(s.address() as usize, 0);
        buf.extend_from_slice(s.data().unwrap());
    }
    let mut stubs = HashMap::new();
    for s in file.symbols().filter(|s| s.is_undefined()) {
        let name = s.name().unwrap().strip_prefix('_').unwrap();
        let ptr = imports
            .get(name)
            .ok_or_else(|| format!("missing runtime symbol {name}"))?;
        buf.resize(buf.len().next_multiple_of(8), 0);
        stubs.insert(s.index(), buf.len());
        // ldr x16, pc+8 ; br x16 ; .quad address
        buf.extend_from_slice(&0x58000050u32.to_le_bytes());
        buf.extend_from_slice(&0xd61f0200u32.to_le_bytes());
        buf.extend_from_slice(&(*ptr as usize).to_le_bytes());
    }
    for s in file.sections() {
        for (off, r) in s.relocations() {
            let RelocationFlags::MachO {
                r_type,
                r_length: 2,
                ..
            } = r.flags()
            else {
                panic!("unexpected relocation")
            };
            let RelocationTarget::Symbol(id) = r.target() else {
                panic!("not symbol")
            };
            let pc = (off + s.address()) as usize;
            let dest = stubs
                .get(&id)
                .copied()
                .unwrap_or_else(|| file.symbol_by_index(id).unwrap().address() as usize);
            let ins = &mut buf[pc..pc + 4];
            let word = u32::from_le_bytes(ins[..].try_into().unwrap());
            let bits = match r_type {
                2 => {
                    assert_eq!(word & 0x3ffffff, 0);
                    assert!(dest.abs_diff(pc) < 1 << 27);
                    (dest.wrapping_sub(pc) >> 2) as u32 & 0x3ffffff
                }
                3 => {
                    assert!(dest < 1 << 32);
                    let d = ((dest >> 12) as u32).wrapping_sub((pc >> 12) as u32);
                    ((d & 3) << 29) | (((d >> 2) & 0x7ffff) << 5)
                }
                4 => {
                    assert_eq!(word & 0xffc00000, 0x91000000);
                    ((dest & 4095) as u32) << 10
                }
                _ => panic!("unsupported relocation {r_type}"),
            };
            ins.copy_from_slice(&(word | bits).to_le_bytes());
        }
    }
    let entry = file
        .symbol_by_name("___faber_program_entry_v1")
        .ok_or("missing entry")?
        .address() as usize;
    assert!(entry < buf.len());
    // Page-aligned placement preserves the 4KiB ADRP offsets. Keep mappings
    // resident for this short-lived benchmark, shared by forked workers.
    unsafe {
        let p = libc::mmap(
            std::ptr::null_mut(),
            buf.len(),
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANON,
            -1,
            0,
        );
        assert_ne!(p, libc::MAP_FAILED);
        std::ptr::copy_nonoverlapping(buf.as_ptr(), p.cast(), buf.len());
        assert_eq!(
            libc::mprotect(p, buf.len(), libc::PROT_READ | libc::PROT_EXEC),
            0
        );
        extern "C" {
            fn sys_icache_invalidate(p: *mut libc::c_void, n: usize);
        }
        sys_icache_invalidate(p, buf.len());
        Ok(std::mem::transmute::<*mut u8, faber_rt_clif::Incipit>(
            p.cast::<u8>().add(entry),
        ))
    }
}
