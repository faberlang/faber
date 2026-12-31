//! Opt-in cache for trusted ISA objects emitted by this process on macOS arm64.
//! A worker owns one bounded mapping; each invocation runs in a fresh isolated child.

use object::{Object, ObjectSection, ObjectSymbol, RelocationFlags, RelocationTarget};
use std::cell::RefCell;
use std::collections::HashMap;

const MAX_IMAGE: usize = 8 * 1024 * 1024;

struct Image {
    bytes: Vec<u8>,
    ptr: *mut libc::c_void,
    len: usize,
    entry: usize,
}

impl Drop for Image {
    fn drop(&mut self) {
        // SAFETY: this mapping was created by mmap and is owned by this image.
        unsafe { libc::munmap(self.ptr, self.len) };
    }
}

thread_local! {
    static ENABLED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static CACHE: RefCell<Option<Image>> = const { RefCell::new(None) };
    #[cfg(test)]
    static LOADS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Enable only inside the private whole-case worker, never the coordinator.
pub(super) fn enable_worker() {
    if std::env::var_os("FABER_CORPUS_RESIDENT_ISA").as_deref() == Some(std::ffi::OsStr::new("1")) {
        ENABLED.with(|enabled| enabled.set(true));
    }
}

/// The returned entry remains valid until the next call to this function on this worker.
/// A caller must fork before allowing another cache operation.
pub(super) fn prepare(bytes: &[u8]) -> Option<faber_package::faber_rt_clif::Incipit> {
    if !ENABLED.with(std::cell::Cell::get) || bytes.len() > MAX_IMAGE {
        return None;
    }
    CACHE.with(|cache| {
        let mut cache = cache.borrow_mut();
        if cache.as_ref().is_none_or(|image| image.bytes != bytes) {
            // Drop the previous image before allocating another, keeping the cache bounded.
            *cache = None;
            *cache = load(bytes).ok();
        }
        let image = cache.as_ref()?;
        // SAFETY: load validated the entry is inside the executable text mapping.
        Some(unsafe {
            std::mem::transmute::<*mut u8, faber_package::faber_rt_clif::Incipit>(
                image.ptr.cast::<u8>().add(image.entry),
            )
        })
    })
}

fn load(bytes: &[u8]) -> Result<Image, String> {
    let file = object::File::parse(bytes).map_err(|e| e.to_string())?;
    if file.format() != object::BinaryFormat::MachO
        || file.kind() != object::ObjectKind::Relocatable
        || file.architecture() != object::Architecture::Aarch64
        || !file.is_little_endian()
    {
        return Err("unsupported object format".into());
    }
    let mut buf = Vec::new();
    let mut sections = HashMap::new();
    let mut text_range = None;
    for s in file.sections() {
        let name = s.name().map_err(|e| e.to_string())?;
        if !matches!(name, "__text" | "__const") {
            return Err(format!("unsupported section {name}"));
        }
        let addr = usize::try_from(s.address()).map_err(|_| "section address overflow")?;
        let data = s.data().map_err(|e| e.to_string())?;
        let end = addr.checked_add(data.len()).ok_or("section overflow")?;
        if addr < buf.len() || end > MAX_IMAGE || s.size() != data.len() as u64 {
            return Err("invalid section extent".into());
        }
        if name == "__text" {
            if text_range.replace(addr..end).is_some() {
                return Err("duplicate text section".into());
            }
        }
        sections.insert(s.index(), addr..end);
        buf.resize(addr, 0);
        buf.extend_from_slice(data);
    }
    let text_range = text_range.ok_or("missing text")?;
    let imports: HashMap<_, _> = faber_package::faber_rt_clif::runtime_symbols()
        .into_iter()
        .collect();
    let mut stubs = HashMap::new();
    for s in file.symbols().filter(|s| s.is_undefined()) {
        let raw = s.name().map_err(|e| e.to_string())?;
        let name = raw.strip_prefix('_').ok_or("invalid import")?;
        let ptr = imports
            .get(name)
            .ok_or_else(|| format!("unknown import {name}"))?;
        let aligned = buf.len().checked_add(7).ok_or("image overflow")? & !7;
        if aligned.checked_add(16).is_none_or(|end| end > MAX_IMAGE) {
            return Err("image too large".into());
        }
        buf.resize(aligned, 0);
        stubs.insert(s.index(), buf.len());
        buf.extend_from_slice(&0x5800_0050_u32.to_le_bytes());
        buf.extend_from_slice(&0xd61f_0200_u32.to_le_bytes());
        buf.extend_from_slice(&(*ptr as usize).to_le_bytes());
    }
    for s in file.sections() {
        let range = sections.get(&s.index()).ok_or("missing section")?;
        for (off, r) in s.relocations() {
            let RelocationFlags::MachO {
                r_type,
                r_length: 2,
                r_pcrel,
                ..
            } = r.flags()
            else {
                return Err("unsupported relocation flags".into());
            };
            if r.addend() != 0 {
                return Err("unsupported relocation addend".into());
            }
            let RelocationTarget::Symbol(id) = r.target() else {
                return Err("non-symbol relocation".into());
            };
            let pc = range
                .start
                .checked_add(usize::try_from(off).map_err(|_| "relocation overflow")?)
                .ok_or("relocation overflow")?;
            if pc % 4 != 0 || pc.checked_add(4).is_none_or(|end| end > range.end) {
                return Err("relocation out of bounds".into());
            }
            let dest = if let Some(addr) = stubs.get(&id) {
                *addr
            } else {
                let sym = file.symbol_by_index(id).map_err(|e| e.to_string())?;
                let sym_range = sym
                    .section_index()
                    .and_then(|idx| sections.get(&idx))
                    .ok_or("unsupported symbol section")?;
                let addr = usize::try_from(sym.address()).map_err(|_| "symbol overflow")?;
                if !sym_range.contains(&addr) {
                    return Err("symbol outside section".into());
                }
                addr
            };
            let ins = &mut buf[pc..pc + 4];
            let word = u32::from_le_bytes([ins[0], ins[1], ins[2], ins[3]]);
            let bits = match r_type {
                2 if r_pcrel
                    && word & 0x7c00_0000 == 0x1400_0000
                    && word & 0x03ff_ffff == 0
                    && dest % 4 == 0
                    && dest.abs_diff(pc) < (1 << 27) =>
                {
                    ((dest.wrapping_sub(pc) >> 2) as u32) & 0x03ff_ffff
                }
                3 if r_pcrel && word & 0x9f00_0000 == 0x9000_0000 && word & 0x60ff_ffe0 == 0 => {
                    let delta = (dest >> 12) as i64 - (pc >> 12) as i64;
                    if !(-(1 << 20)..(1 << 20)).contains(&delta) {
                        return Err("page relocation out of range".into());
                    }
                    let d = delta as u32;
                    ((d & 3) << 29) | (((d >> 2) & 0x7ffff) << 5)
                }
                4 if !r_pcrel && word & 0xffc0_0000 == 0x9100_0000 && word & 0x003f_fc00 == 0 => {
                    ((dest & 4095) as u32) << 10
                }
                _ => return Err("unsupported relocation instruction".into()),
            };
            ins.copy_from_slice(&(word | bits).to_le_bytes());
        }
    }
    let entry_sym = file
        .symbol_by_name("___faber_program_entry_v1")
        .ok_or("missing entry")?;
    let entry = usize::try_from(entry_sym.address()).map_err(|_| "entry overflow")?;
    if !text_range.contains(&entry)
        || entry % 4 != 0
        || entry_sym.section_index().and_then(|idx| sections.get(&idx)) != Some(&text_range)
    {
        return Err("invalid entry".into());
    }
    if buf.is_empty() {
        return Err("empty image".into());
    }
    // SAFETY: the mapping is private, initialized before executable protection, and owned by Image.
    unsafe {
        let ptr = libc::mmap(
            std::ptr::null_mut(),
            buf.len(),
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANON,
            -1,
            0,
        );
        if ptr == libc::MAP_FAILED {
            return Err(std::io::Error::last_os_error().to_string());
        }
        std::ptr::copy_nonoverlapping(buf.as_ptr(), ptr.cast(), buf.len());
        if libc::mprotect(ptr, buf.len(), libc::PROT_READ | libc::PROT_EXEC) != 0 {
            let error = std::io::Error::last_os_error();
            libc::munmap(ptr, buf.len());
            return Err(error.to_string());
        }
        unsafe extern "C" {
            fn sys_icache_invalidate(p: *mut libc::c_void, n: usize);
        }
        sys_icache_invalidate(ptr, buf.len());
        #[cfg(test)]
        LOADS.with(|loads| loads.set(loads.get() + 1));
        Ok(Image {
            bytes: bytes.to_vec(),
            ptr,
            len: buf.len(),
            entry,
        })
    }
}

#[cfg(test)]
#[path = "resident_isa_test.rs"]
mod resident_isa_test;
