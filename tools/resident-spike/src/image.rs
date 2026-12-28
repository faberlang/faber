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
    if file.architecture() != object::Architecture::Aarch64 {
        return Err(format!("unexpected architecture {:?}", file.architecture()));
    }
    let mut buf = vec![];
    for s in file.sections() {
        let name = s.name().map_err(|e| e.to_string())?;
        if !matches!(name, "__text" | "__const") {
            return Err(format!("unsupported section {name}"));
        }
        let addr = usize::try_from(s.address()).map_err(|_| "section address overflow")?;
        if addr < buf.len() {
            return Err(format!(
                "out-of-order or overlapping section {name} at {addr:#x} < {:#x}",
                buf.len()
            ));
        }
        buf.resize(addr, 0);
        let data = s.data().map_err(|e| e.to_string())?;
        buf.extend_from_slice(data);
    }
    let mut stubs = HashMap::new();
    for s in file.symbols().filter(|s| s.is_undefined()) {
        let raw_name = s.name().map_err(|e| e.to_string())?;
        let name = raw_name
            .strip_prefix('_')
            .ok_or_else(|| format!("missing leading underscore on symbol {raw_name}"))?;
        let ptr = imports
            .get(name)
            .ok_or_else(|| format!("missing runtime symbol {name}"))?;
        buf.resize(buf.len().next_multiple_of(8), 0);
        stubs.insert(s.index(), buf.len());
        // ldr x16, pc+8 ; br x16 ; .quad address
        buf.extend_from_slice(&0x5800_0050_u32.to_le_bytes());
        buf.extend_from_slice(&0xd61f_0200_u32.to_le_bytes());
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
                return Err(format!("unexpected relocation flags {:?}", r.flags()));
            };
            let RelocationTarget::Symbol(id) = r.target() else {
                return Err(format!("non-symbol relocation target {:?}", r.target()));
            };
            let pc = usize::try_from(
                off.checked_add(s.address())
                    .ok_or("relocation offset overflow")?,
            )
            .map_err(|_| "relocation address overflow")?;
            if pc.checked_add(4).is_none_or(|end| end > buf.len()) {
                return Err(format!("relocation at {pc:#x} out of bounds"));
            }
            let dest = match stubs.get(&id).copied() {
                Some(addr) => addr,
                None => usize::try_from(
                    file.symbol_by_index(id)
                        .map_err(|e| e.to_string())?
                        .address(),
                )
                .map_err(|_| "symbol address overflow")?,
            };
            let ins = &mut buf[pc..pc + 4];
            let word = u32::from_le_bytes([ins[0], ins[1], ins[2], ins[3]]);
            let bits = match r_type {
                2 => {
                    if word & 0x03ff_ffff != 0 {
                        return Err(format!("nonzero branch26 addend at {pc:#x}"));
                    }
                    if dest.abs_diff(pc) >= (1 << 27) {
                        return Err(format!("branch26 out of range at {pc:#x} -> {dest:#x}"));
                    }
                    ((dest.wrapping_sub(pc) >> 2) as u32) & 0x03ff_ffff
                }
                3 => {
                    if dest >= (1usize << 32) {
                        return Err(format!("page21 target out of range: {dest:#x}"));
                    }
                    let d = ((dest >> 12) as u32).wrapping_sub((pc >> 12) as u32);
                    ((d & 3) << 29) | (((d >> 2) & 0x7ffff) << 5)
                }
                4 => {
                    if word & 0xffc0_0000 != 0x9100_0000 {
                        return Err(format!(
                            "unsupported pageoff12 instruction {word:#010x} at {pc:#x}"
                        ));
                    }
                    ((dest & 4095) as u32) << 10
                }
                _ => return Err(format!("unsupported relocation type {r_type}")),
            };
            ins.copy_from_slice(&(word | bits).to_le_bytes());
        }
    }
    let entry = usize::try_from(
        file.symbol_by_name("___faber_program_entry_v1")
            .ok_or("missing entry")?
            .address(),
    )
    .map_err(|_| "entry address overflow")?;
    if entry >= buf.len() {
        return Err(format!("entry {entry:#x} out of bounds ({:#x})", buf.len()));
    }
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
        if p == libc::MAP_FAILED {
            return Err(format!("mmap failed: {}", std::io::Error::last_os_error()));
        }
        std::ptr::copy_nonoverlapping(buf.as_ptr(), p.cast(), buf.len());
        if libc::mprotect(p, buf.len(), libc::PROT_READ | libc::PROT_EXEC) != 0 {
            let err = std::io::Error::last_os_error();
            libc::munmap(p, buf.len());
            return Err(format!("mprotect failed: {err}"));
        }
        extern "C" {
            fn sys_icache_invalidate(p: *mut libc::c_void, n: usize);
        }
        sys_icache_invalidate(p, buf.len());
        Ok(std::mem::transmute::<*mut u8, faber_rt_clif::Incipit>(
            p.cast::<u8>().add(entry),
        ))
    }
}
