//! Direct zero-dependency Mach-O 64-bit relocatable object (`.o`) writer for `CPU_TYPE_ARM64`.

use std::collections::BTreeMap;

const MH_MAGIC_64: u32 = 0xfeed_facf;
const CPU_TYPE_ARM64: u32 = 0x0100_000c;
const CPU_SUBTYPE_ARM64_ALL: u32 = 0;
const MH_OBJECT: u32 = 1;

const LC_SEGMENT_64: u32 = 0x19;
const LC_SYMTAB: u32 = 0x02;
const LC_BUILD_VERSION: u32 = 0x32;

const VM_PROT_ALL: u32 = 0x07;
const S_ZEROFILL: u32 = 0x0000_0001;
const S_ATTR_PURE_INSTRUCTIONS: u32 = 0x8000_0000;
const S_ATTR_SOME_INSTRUCTIONS: u32 = 0x0000_0400;

const PLATFORM_MACOS: u32 = 1;
const MACOS_14_0: u32 = 0x000e_0000;

const N_EXT: u8 = 0x01;
const N_SECT: u8 = 0x0e;
const N_UNDF: u8 = 0x00;

/// Supported ARM64 Mach-O relocation kinds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Arm64RelocKind {
    /// 64-bit unsigned absolute pointer (`ARM64_RELOC_UNSIGNED`, for data tables).
    Unsigned64,
    /// 26-bit PC-relative call/branch (`BL` / `B`).
    Branch26,
    /// 21-bit PC-relative page address (`ADRP`).
    Page21,
    /// 12-bit page offset (`ADD` / `LDR` immediate).
    PageOff12,
}

impl Arm64RelocKind {
    const fn macho_fields(self) -> (u32, u32, u32) {
        // Returns (r_type, r_pcrel, r_length).
        match self {
            Self::Unsigned64 => (0, 0, 3),
            Self::Branch26 => (2, 1, 2),
            Self::Page21 => (3, 1, 2),
            Self::PageOff12 => (4, 0, 2),
        }
    }
}

/// Which Mach-O section a defined symbol lives in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SectionKind {
    Text,
    Const,
    Data,
    Bss,
}

/// One symbol defined inside this object.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DefinedSymbol {
    /// Mach-O symbol name (typically prefixed with `_` for C ABI).
    pub name: String,
    pub section: SectionKind,
    pub offset: u64,
    pub global: bool,
}

/// One relocation entry inside `__TEXT,__text`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TextReloc {
    pub offset: u32,
    /// Mach-O symbol name (either defined in this object or undefined external).
    pub symbol: String,
    pub kind: Arm64RelocKind,
}

/// One 64-bit pointer relocation entry inside `__DATA,__data`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DataReloc {
    pub offset: u32,
    pub symbol: String,
}

/// Input bundle for emitting a 64-bit ARM64 Mach-O relocatable `.o` file.
#[derive(Debug, Default, Clone)]
pub struct MachOInput {
    pub text: Vec<u8>,
    pub const_data: Vec<u8>,
    pub data: Vec<u8>,
    pub data_align: u32,
    pub bss_size: u64,
    pub bss_align: u32,
    pub symbols: Vec<DefinedSymbol>,
    pub text_relocs: Vec<TextReloc>,
    pub data_relocs: Vec<DataReloc>,
}

/// Emit a valid 64-bit ARM64 Mach-O relocatable object file (`.o`).
pub fn emit_arm64_object(input: &MachOInput) -> Vec<u8> {
    let has_const = !input.const_data.is_empty()
        || input
            .symbols
            .iter()
            .any(|s| s.section == SectionKind::Const);
    let has_data =
        !input.data.is_empty() || input.symbols.iter().any(|s| s.section == SectionKind::Data);
    let has_bss = input.bss_size > 0 || input.symbols.iter().any(|s| s.section == SectionKind::Bss);

    // Assign 1-based Mach-O section indices deterministically:
    //   1: __TEXT,__text
    //   optional: __TEXT,__const
    //   optional: __DATA,__data
    //   optional: __DATA,__bss (S_ZEROFILL)
    let mut next_sect: u8 = 1;
    let text_sect = next_sect;
    next_sect += 1;
    let const_sect = if has_const {
        let idx = next_sect;
        next_sect += 1;
        Some(idx)
    } else {
        None
    };
    let data_sect = if has_data {
        let idx = next_sect;
        next_sect += 1;
        Some(idx)
    } else {
        None
    };
    let bss_sect = if has_bss {
        let idx = next_sect;
        next_sect += 1;
        Some(idx)
    } else {
        None
    };
    let nsects = u32::from(next_sect - 1);

    let header_size: u32 = 32;
    let seg_cmd_size: u32 = 72 + 80 * nsects;
    let build_ver_size: u32 = 24;
    let symtab_cmd_size: u32 = 24;
    let sizeofcmds: u32 = seg_cmd_size + build_ver_size + symtab_cmd_size;
    let ncmds: u32 = 3;

    // File layout:
    //   [0 .. header + load commands]
    //   [text_fileoff .. +text.len()]
    //   [const_fileoff .. +const_data.len()] (if any)
    //   [data_fileoff .. +data.len()] (if any)
    //   (bss is S_ZEROFILL: contributes to vmsize only, 0 file bytes)
    //   [text_reloff .. +text_relocs.len() * 8] (4-byte aligned)
    //   [data_reloff .. +data_relocs.len() * 8] (4-byte aligned)
    //   [symoff .. +nsyms * 16] (8-byte aligned)
    //   [stroff .. +strtab.len()]
    let text_fileoff = align_up(header_size + sizeofcmds, 8);
    let text_size = input.text.len() as u64;
    let mut cursor_vm = text_size;

    let const_vmaddr = if has_const {
        cursor_vm = align_up64(cursor_vm, 8);
        let addr = cursor_vm;
        cursor_vm += input.const_data.len() as u64;
        addr
    } else {
        0
    };
    let const_fileoff = text_fileoff + const_vmaddr as u32;
    let const_size = input.const_data.len() as u64;

    let data_align = input.data_align.max(8);
    let data_vmaddr = if has_data {
        cursor_vm = align_up64(cursor_vm, u64::from(data_align));
        let addr = cursor_vm;
        cursor_vm += input.data.len() as u64;
        addr
    } else {
        0
    };
    let data_fileoff = text_fileoff + data_vmaddr as u32;
    let data_size = input.data.len() as u64;

    let seg_filesize = cursor_vm;

    let bss_align = input.bss_align.max(8);
    let bss_vmaddr = if has_bss {
        cursor_vm = align_up64(cursor_vm, u64::from(bss_align));
        let addr = cursor_vm;
        cursor_vm += input.bss_size;
        addr
    } else {
        0
    };
    let seg_vmsize = cursor_vm;

    // Build deterministic symbol table:
    // 1) Defined local symbols
    // 2) Defined external symbols
    // 3) Undefined external symbols referenced by relocations
    let mut defined_map: BTreeMap<String, &DefinedSymbol> = BTreeMap::new();
    for sym in &input.symbols {
        defined_map.insert(sym.name.clone(), sym);
    }

    let mut local_syms: Vec<&DefinedSymbol> = Vec::new();
    let mut ext_syms: Vec<&DefinedSymbol> = Vec::new();
    for sym in defined_map.values() {
        if sym.global {
            ext_syms.push(sym);
        } else {
            local_syms.push(sym);
        }
    }

    let mut undef_names: Vec<String> = Vec::new();
    for reloc in &input.text_relocs {
        if !defined_map.contains_key(&reloc.symbol) && !undef_names.contains(&reloc.symbol) {
            undef_names.push(reloc.symbol.clone());
        }
    }
    for reloc in &input.data_relocs {
        if !defined_map.contains_key(&reloc.symbol) && !undef_names.contains(&reloc.symbol) {
            undef_names.push(reloc.symbol.clone());
        }
    }
    undef_names.sort();

    // String table starts with a single NUL byte so index 0 is the empty string.
    let mut strtab: Vec<u8> = vec![0];
    let mut intern = |name: &str| -> u32 {
        let idx = strtab.len() as u32;
        strtab.extend_from_slice(name.as_bytes());
        strtab.push(0);
        idx
    };

    struct NListEntry {
        strx: u32,
        n_type: u8,
        n_sect: u8,
        n_desc: u16,
        n_value: u64,
    }

    let mut nlist: Vec<NListEntry> = Vec::new();
    let mut sym_index: BTreeMap<String, u32> = BTreeMap::new();

    for sym in local_syms.into_iter().chain(ext_syms.into_iter()) {
        let idx = nlist.len() as u32;
        sym_index.insert(sym.name.clone(), idx);
        let (n_sect, base_addr) = match sym.section {
            SectionKind::Text => (text_sect, 0u64),
            SectionKind::Const => (const_sect.expect("const section exists"), const_vmaddr),
            SectionKind::Data => (data_sect.expect("data section exists"), data_vmaddr),
            SectionKind::Bss => (bss_sect.expect("bss section exists"), bss_vmaddr),
        };
        let n_type = if sym.global { N_SECT | N_EXT } else { N_SECT };
        nlist.push(NListEntry {
            strx: intern(&sym.name),
            n_type,
            n_sect,
            n_desc: 0,
            n_value: base_addr + sym.offset,
        });
    }

    for name in undef_names {
        let idx = nlist.len() as u32;
        sym_index.insert(name.clone(), idx);
        nlist.push(NListEntry {
            strx: intern(&name),
            n_type: N_UNDF | N_EXT,
            n_sect: 0,
            n_desc: 0,
            n_value: 0,
        });
    }

    // Pad string table to 8-byte boundary.
    while strtab.len() % 8 != 0 {
        strtab.push(0);
    }

    let mut file_cursor = text_fileoff + seg_filesize as u32;
    let reloff = if input.text_relocs.is_empty() {
        0u32
    } else {
        file_cursor = align_up(file_cursor, 4);
        let off = file_cursor;
        file_cursor += (input.text_relocs.len() as u32) * 8;
        off
    };
    let data_reloff = if input.data_relocs.is_empty() {
        0u32
    } else {
        file_cursor = align_up(file_cursor, 4);
        let off = file_cursor;
        file_cursor += (input.data_relocs.len() as u32) * 8;
        off
    };
    let symoff = align_up(file_cursor, 8);
    let stroff = symoff + (nlist.len() as u32) * 16;

    let mut out = Vec::with_capacity((stroff as usize) + strtab.len());

    // 1. mach_header_64 (32 bytes)
    push_u32(&mut out, MH_MAGIC_64);
    push_u32(&mut out, CPU_TYPE_ARM64);
    push_u32(&mut out, CPU_SUBTYPE_ARM64_ALL);
    push_u32(&mut out, MH_OBJECT);
    push_u32(&mut out, ncmds);
    push_u32(&mut out, sizeofcmds);
    push_u32(&mut out, 0); // flags
    push_u32(&mut out, 0); // reserved

    // 2. LC_SEGMENT_64 (72 + 80 * nsects)
    push_u32(&mut out, LC_SEGMENT_64);
    push_u32(&mut out, seg_cmd_size);
    out.extend_from_slice(&[0u8; 16]); // segname (empty for MH_OBJECT)
    push_u64(&mut out, 0); // vmaddr
    push_u64(&mut out, seg_vmsize); // vmsize
    push_u64(&mut out, text_fileoff as u64); // fileoff
    push_u64(&mut out, seg_filesize); // filesize
    push_u32(&mut out, VM_PROT_ALL); // maxprot
    push_u32(&mut out, VM_PROT_ALL); // initprot
    push_u32(&mut out, nsects);
    push_u32(&mut out, 0); // flags

    // Section 1: __TEXT,__text
    push_fixed16(&mut out, b"__text");
    push_fixed16(&mut out, b"__TEXT");
    push_u64(&mut out, 0); // addr
    push_u64(&mut out, text_size); // size
    push_u32(&mut out, text_fileoff); // offset
    push_u32(&mut out, 2); // align = 2^2 = 4 bytes
    push_u32(&mut out, reloff);
    push_u32(&mut out, input.text_relocs.len() as u32);
    push_u32(
        &mut out,
        S_ATTR_PURE_INSTRUCTIONS | S_ATTR_SOME_INSTRUCTIONS,
    );
    push_u32(&mut out, 0); // reserved1
    push_u32(&mut out, 0); // reserved2
    push_u32(&mut out, 0); // reserved3

    // Optional: __TEXT,__const
    if has_const {
        push_fixed16(&mut out, b"__const");
        push_fixed16(&mut out, b"__TEXT");
        push_u64(&mut out, const_vmaddr); // addr
        push_u64(&mut out, const_size); // size
        push_u32(&mut out, const_fileoff); // offset
        push_u32(&mut out, 3); // align = 2^3 = 8 bytes
        push_u32(&mut out, 0); // reloff
        push_u32(&mut out, 0); // nreloc
        push_u32(&mut out, 0); // flags = S_REGULAR
        push_u32(&mut out, 0); // reserved1
        push_u32(&mut out, 0); // reserved2
        push_u32(&mut out, 0); // reserved3
    }

    // Optional: __DATA,__data
    if has_data {
        push_fixed16(&mut out, b"__data");
        push_fixed16(&mut out, b"__DATA");
        push_u64(&mut out, data_vmaddr); // addr
        push_u64(&mut out, data_size); // size
        push_u32(&mut out, data_fileoff); // offset
        push_u32(&mut out, align_log2(data_align)); // align = 2^n
        push_u32(&mut out, data_reloff); // reloff
        push_u32(&mut out, input.data_relocs.len() as u32); // nreloc
        push_u32(&mut out, 0); // flags = S_REGULAR
        push_u32(&mut out, 0); // reserved1
        push_u32(&mut out, 0); // reserved2
        push_u32(&mut out, 0); // reserved3
    }

    // Optional: __DATA,__bss (S_ZEROFILL)
    if has_bss {
        push_fixed16(&mut out, b"__bss");
        push_fixed16(&mut out, b"__DATA");
        push_u64(&mut out, bss_vmaddr); // addr
        push_u64(&mut out, input.bss_size); // size
        push_u32(&mut out, 0); // offset = 0 for S_ZEROFILL
        push_u32(&mut out, align_log2(bss_align)); // align = 2^n
        push_u32(&mut out, 0); // reloff
        push_u32(&mut out, 0); // nreloc
        push_u32(&mut out, S_ZEROFILL); // flags = S_ZEROFILL
        push_u32(&mut out, 0); // reserved1
        push_u32(&mut out, 0); // reserved2
        push_u32(&mut out, 0); // reserved3
    }

    // 3. LC_BUILD_VERSION (24 bytes)
    push_u32(&mut out, LC_BUILD_VERSION);
    push_u32(&mut out, build_ver_size);
    push_u32(&mut out, PLATFORM_MACOS);
    push_u32(&mut out, MACOS_14_0);
    push_u32(&mut out, MACOS_14_0);
    push_u32(&mut out, 0); // ntools

    // 4. LC_SYMTAB (24 bytes)
    push_u32(&mut out, LC_SYMTAB);
    push_u32(&mut out, symtab_cmd_size);
    push_u32(&mut out, symoff);
    push_u32(&mut out, nlist.len() as u32);
    push_u32(&mut out, stroff);
    push_u32(&mut out, strtab.len() as u32);

    // 5. Section payloads
    pad_to(&mut out, text_fileoff as usize);
    out.extend_from_slice(&input.text);
    if has_const {
        pad_to(&mut out, const_fileoff as usize);
        out.extend_from_slice(&input.const_data);
    }
    if has_data {
        pad_to(&mut out, data_fileoff as usize);
        out.extend_from_slice(&input.data);
    }

    // 6. __text relocations (8 bytes each)
    if !input.text_relocs.is_empty() {
        pad_to(&mut out, reloff as usize);
        for reloc in &input.text_relocs {
            let sym_idx = sym_index[&reloc.symbol];
            let (r_type, r_pcrel, r_length) = reloc.kind.macho_fields();
            let packed = (sym_idx & 0x00ff_ffff)
                | (r_pcrel << 24)
                | (r_length << 25)
                | (1u32 << 27) // r_extern = 1
                | ((r_type & 0x0f) << 28);
            push_u32(&mut out, reloc.offset);
            push_u32(&mut out, packed);
        }
    }

    // 6b. __data relocations (8 bytes each, ARM64_RELOC_UNSIGNED 64-bit)
    if !input.data_relocs.is_empty() {
        pad_to(&mut out, data_reloff as usize);
        for reloc in &input.data_relocs {
            let sym_idx = sym_index[&reloc.symbol];
            let (r_type, r_pcrel, r_length) = Arm64RelocKind::Unsigned64.macho_fields();
            let packed = (sym_idx & 0x00ff_ffff)
                | (r_pcrel << 24)
                | (r_length << 25)
                | (1u32 << 27) // r_extern = 1
                | ((r_type & 0x0f) << 28);
            push_u32(&mut out, reloc.offset);
            push_u32(&mut out, packed);
        }
    }

    // 7. Symbol table (16 bytes each)
    pad_to(&mut out, symoff as usize);
    for entry in &nlist {
        push_u32(&mut out, entry.strx);
        out.push(entry.n_type);
        out.push(entry.n_sect);
        push_u16(&mut out, entry.n_desc);
        push_u64(&mut out, entry.n_value);
    }

    // 8. String table
    debug_assert_eq!(out.len(), stroff as usize);
    out.extend_from_slice(&strtab);
    out
}

fn align_log2(align: u32) -> u32 {
    if align <= 1 {
        0
    } else {
        align.next_power_of_two().trailing_zeros()
    }
}

fn push_u16(out: &mut Vec<u8>, v: u16) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn push_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn push_u64(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn push_fixed16(out: &mut Vec<u8>, name: &[u8]) {
    let mut buf = [0u8; 16];
    let n = name.len().min(16);
    buf[..n].copy_from_slice(&name[..n]);
    out.extend_from_slice(&buf);
}

fn pad_to(out: &mut Vec<u8>, target: usize) {
    assert!(out.len() <= target, "output exceeded planned offset");
    out.resize(target, 0);
}

const fn align_up(v: u32, align: u32) -> u32 {
    let rem = v % align;
    if rem == 0 { v } else { v + (align - rem) }
}

const fn align_up64(v: u64, align: u64) -> u64 {
    let rem = v % align;
    if rem == 0 { v } else { v + (align - rem) }
}
