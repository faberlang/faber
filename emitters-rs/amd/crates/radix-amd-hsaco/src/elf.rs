use crate::{HsacoModule, msgpack};

fn align(n: usize, a: usize) -> usize {
    (n + a - 1) & !(a - 1)
}
fn pad(b: &mut Vec<u8>, a: usize) {
    b.resize(align(b.len(), a), 0);
}
fn u16at(b: &mut [u8], o: usize, v: u16) {
    b[o..o + 2].copy_from_slice(&v.to_le_bytes());
}
fn u32at(b: &mut [u8], o: usize, v: u32) {
    b[o..o + 4].copy_from_slice(&v.to_le_bytes());
}
fn u64at(b: &mut [u8], o: usize, v: u64) {
    b[o..o + 8].copy_from_slice(&v.to_le_bytes());
}
fn push32(b: &mut Vec<u8>, v: u32) {
    b.extend(v.to_le_bytes());
}
fn push64(b: &mut Vec<u8>, v: u64) {
    b.extend(v.to_le_bytes());
}
fn string(b: &mut Vec<u8>, s: &str) -> u32 {
    let n = b.len() as u32;
    b.extend(s.as_bytes());
    b.push(0);
    n
}
fn program(
    b: &mut [u8],
    index: usize,
    kind: u32,
    flags: u32,
    offset: usize,
    size: usize,
    alignment: u64,
) {
    let p = 64 + index * 56;
    u32at(b, p, kind);
    u32at(b, p + 4, flags);
    u64at(b, p + 8, offset as u64);
    u64at(b, p + 16, offset as u64);
    u64at(b, p + 24, offset as u64);
    u64at(b, p + 32, size as u64);
    u64at(b, p + 40, size as u64);
    u64at(b, p + 48, alignment);
}
struct Section {
    name: u32,
    kind: u32,
    flags: u64,
    offset: usize,
    size: usize,
    link: u32,
    info: u32,
    align: u64,
    entsize: u64,
    alloc: bool,
}
fn section(b: &mut Vec<u8>, s: Section) {
    push32(b, s.name);
    push32(b, s.kind);
    push64(b, s.flags);
    push64(b, if s.alloc { s.offset as u64 } else { 0 });
    push64(b, s.offset as u64);
    push64(b, s.size as u64);
    push32(b, s.link);
    push32(b, s.info);
    push64(b, s.align);
    push64(b, s.entsize);
}
fn symbol(
    b: &mut Vec<u8>,
    name: u32,
    info: u8,
    other: u8,
    section: u16,
    value: usize,
    size: usize,
) {
    push32(b, name);
    b.push(info);
    b.push(other);
    b.extend(section.to_le_bytes());
    push64(b, value as u64);
    push64(b, size as u64);
}

fn add(n: &mut usize, v: usize) -> Result<(), String> {
    *n = n.checked_add(v).ok_or("image too large")?;
    Ok(())
}
fn mul(a: usize, b: usize) -> Result<usize, String> {
    a.checked_mul(b).ok_or_else(|| "image too large".into())
}

// Preflight all variable-size regions before any layout arithmetic or allocation.
// The metadata estimate deliberately includes generous per-record overhead.
fn layout_bound(module: &HsacoModule) -> Result<usize, String> {
    let mut metadata = 256usize;
    add(&mut metadata, module.target_triple.len())?;
    let mut strings = 1usize;
    let mut code = 0usize;
    for k in &module.kernels {
        add(&mut metadata, 512)?;
        add(&mut metadata, mul(k.name.len(), 2)?)?;
        add(&mut strings, mul(k.name.len(), 2)?)?;
        add(&mut strings, 5)?;
        add(&mut code, 255)?;
        add(&mut code, k.code.len())?;
        for a in &k.args {
            add(&mut metadata, 128)?;
            add(&mut metadata, a.name.len())?;
            add(&mut metadata, a.value_kind.len())?;
            if let Some(space) = &a.address_space {
                add(&mut metadata, space.len())?;
            }
        }
    }
    if metadata > u32::MAX as usize || strings > u32::MAX as usize {
        return Err("metadata or string table too large".into());
    }
    let symbols = module
        .kernels
        .len()
        .checked_mul(2)
        .and_then(|n| n.checked_add(1))
        .ok_or("too many symbols")?;
    if symbols > u32::MAX as usize {
        return Err("too many symbols".into());
    }
    let mut total = 32768usize; // fixed headers, sections and alignment padding
    for size in [
        metadata,
        strings,
        code,
        mul(symbols, 24)?,
        mul(symbols, 8)?,
        mul(module.kernels.len(), 64)?,
    ] {
        add(&mut total, size)?;
    }
    if total > isize::MAX as usize {
        return Err("image too large".into());
    }
    Ok(total)
}

fn sysv_hash(name: &str) -> u32 {
    let mut h = 0u32;
    for c in name.bytes() {
        h = (h << 4).wrapping_add(u32::from(c));
        let g = h & 0xf000_0000;
        h ^= g >> 24;
        h &= !g;
    }
    h
}

pub(crate) fn emit(module: &HsacoModule) -> Result<Vec<u8>, String> {
    let bound = layout_bound(module)?;
    // Offsets equal virtual addresses, so every PT_LOAD is page-congruent.
    // Note and tables are read-only; code and dynamic data occupy separate pages.
    let mut b = Vec::new();
    b.try_reserve_exact(bound)
        .map_err(|_| "image allocation failed")?;
    b.resize(64 + 5 * 56, 0);
    pad(&mut b, 4);
    let note = b.len();
    let metadata = msgpack::metadata(module);
    let metadata_len = u32::try_from(metadata.len()).map_err(|_| "metadata too large")?;
    push32(&mut b, 7);
    push32(&mut b, metadata_len);
    push32(&mut b, 32);
    b.extend(b"AMDGPU\0");
    pad(&mut b, 4);
    b.extend(metadata);
    pad(&mut b, 4);
    let note_size = b.len() - note;

    let mut strings = vec![0];
    let mut names = Vec::new();
    for k in &module.kernels {
        for name in [k.name.clone(), format!("{}.kd", k.name)] {
            names.push(string(&mut strings, &name));
        }
    }
    let count = u32::try_from(names.len() + 1).map_err(|_| "too many symbols")?;
    pad(&mut b, 8);
    let dynsym = b.len();
    b.resize(dynsym + count as usize * 24, 0);
    let dynsym_size = b.len() - dynsym;
    // SysV hash buckets contain symbol indices; chains link collisions.
    pad(&mut b, 4);
    let hash_offset = b.len();
    let bucket_count = count.max(1);
    let mut buckets = vec![0u32; bucket_count as usize];
    let mut chains = vec![0u32; count as usize];
    for (i, &name_offset) in names.iter().enumerate() {
        let tail = &strings[name_offset as usize..];
        let end = tail.iter().position(|&c| c == 0).ok_or("invalid symbol")?;
        let name = std::str::from_utf8(&tail[..end]).map_err(|_| "invalid symbol")?;
        let bucket = sysv_hash(name) as usize % buckets.len();
        let index = (i + 1) as u32;
        chains[index as usize] = buckets[bucket];
        buckets[bucket] = index;
    }
    push32(&mut b, bucket_count);
    push32(&mut b, count);
    for value in buckets.into_iter().chain(chains) {
        push32(&mut b, value);
    }
    let hash_size = b.len() - hash_offset;
    let dynstr = b.len();
    b.extend(&strings);
    let dynstr_size = strings.len();
    pad(&mut b, 64);
    let rodata = b.len();
    b.resize(rodata + module.kernels.len() * 64, 0);
    let rodata_size = b.len() - rodata;
    let rsize = b.len();
    pad(&mut b, 4096);
    let text = b.len();
    let mut entries = Vec::new();
    for k in &module.kernels {
        pad(&mut b, 256);
        entries.push(b.len());
        b.extend(&k.code);
    }
    let text_size = b.len() - text;
    pad(&mut b, 4096);
    let dynamic = b.len();
    for (tag, value) in [
        (6, dynsym as u64),
        (11, 24),
        (5, dynstr as u64),
        (10, dynstr_size as u64),
        (4, hash_offset as u64),
        (0, 0),
    ] {
        push64(&mut b, tag);
        push64(&mut b, value);
    }
    let dynamic_size = b.len() - dynamic;
    // Populate the reserved dynsym and descriptor slots once code addresses are known.
    let mut syms = vec![0; 24];
    for (i, k) in module.kernels.iter().enumerate() {
        let kd = rodata + i * 64;
        let delta = i64::try_from(entries[i]).map_err(|_| "image too large")?
            - i64::try_from(kd).map_err(|_| "image too large")?;
        b[kd..kd + 64].copy_from_slice(&k.descriptor.encode(delta));
        symbol(
            &mut syms,
            names[2 * i],
            0x12,
            3,
            6,
            entries[i],
            k.code.len(),
        );
        symbol(&mut syms, names[2 * i + 1], 0x11, 0, 5, kd, 64);
    }
    b[dynsym..dynsym + dynsym_size].copy_from_slice(&syms);
    let mut shstr = vec![0];
    let sn: Vec<_> = [
        ".note",
        ".dynsym",
        ".hash",
        ".dynstr",
        ".rodata",
        ".text",
        ".dynamic",
        ".shstrtab",
    ]
    .iter()
    .map(|s| string(&mut shstr, s))
    .collect();
    let shstr_offset = b.len();
    b.extend(&shstr);
    pad(&mut b, 8);
    let shoff = b.len();
    b.resize(shoff + 64, 0);
    let sections = [
        Section {
            name: sn[0],
            kind: 7,
            flags: 2,
            offset: note,
            size: note_size,
            link: 0,
            info: 0,
            align: 4,
            entsize: 0,
            alloc: true,
        },
        Section {
            name: sn[1],
            kind: 11,
            flags: 2,
            offset: dynsym,
            size: dynsym_size,
            link: 4,
            info: 1,
            align: 8,
            entsize: 24,
            alloc: true,
        },
        Section {
            name: sn[2],
            kind: 5,
            flags: 2,
            offset: hash_offset,
            size: hash_size,
            link: 2,
            info: 0,
            align: 4,
            entsize: 4,
            alloc: true,
        },
        Section {
            name: sn[3],
            kind: 3,
            flags: 2,
            offset: dynstr,
            size: dynstr_size,
            link: 0,
            info: 0,
            align: 1,
            entsize: 0,
            alloc: true,
        },
        Section {
            name: sn[4],
            kind: 1,
            flags: 2,
            offset: rodata,
            size: rodata_size,
            link: 0,
            info: 0,
            align: 64,
            entsize: 0,
            alloc: true,
        },
        Section {
            name: sn[5],
            kind: 1,
            flags: 6,
            offset: text,
            size: text_size,
            link: 0,
            info: 0,
            align: 256,
            entsize: 0,
            alloc: true,
        },
        Section {
            name: sn[6],
            kind: 6,
            flags: 3,
            offset: dynamic,
            size: dynamic_size,
            link: 4,
            info: 0,
            align: 8,
            entsize: 16,
            alloc: true,
        },
        Section {
            name: sn[7],
            kind: 3,
            flags: 0,
            offset: shstr_offset,
            size: shstr.len(),
            link: 0,
            info: 0,
            align: 1,
            entsize: 0,
            alloc: false,
        },
    ];
    for s in sections {
        section(&mut b, s);
    }
    b[0..4].copy_from_slice(b"\x7fELF");
    b[4] = 2;
    b[5] = 1;
    b[6] = 1;
    b[7] = 64;
    b[8] = 3;
    u16at(&mut b, 16, 3);
    u16at(&mut b, 18, 224);
    u32at(&mut b, 20, 1);
    u64at(&mut b, 32, 64);
    u64at(&mut b, 40, shoff as u64);
    // XNACK_ANY (0x100) and SRAMECC_ANY (0x400), not UNSUPPORTED.
    u32at(&mut b, 48, module.ef_amdgpu_mach | 0x500);
    u16at(&mut b, 52, 64);
    u16at(&mut b, 54, 56);
    u16at(&mut b, 56, 5);
    u16at(&mut b, 58, 64);
    u16at(&mut b, 60, 9);
    u16at(&mut b, 62, 8);
    program(&mut b, 0, 1, 4, 0, rsize, 4096);
    program(&mut b, 1, 1, 5, text, text_size, 4096);
    program(&mut b, 2, 1, 6, dynamic, dynamic_size, 4096);
    program(&mut b, 3, 2, 6, dynamic, dynamic_size, 8);
    program(&mut b, 4, 4, 4, note, note_size, 4);
    Ok(b)
}

#[cfg(test)]
#[path = "elf_test.rs"]
mod tests;
