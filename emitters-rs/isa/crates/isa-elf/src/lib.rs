//! Direct zero-dependency ELF64 relocatable object (`.o`) writer for `EM_X86_64`.

use std::collections::BTreeMap;

const ELF_MAGIC: [u8; 4] = [0x7f, b'E', b'L', b'F'];
const ELFCLASS64: u8 = 2;
const ELFDATA2LSB: u8 = 1;
const EV_CURRENT_U8: u8 = 1;
const EV_CURRENT_U32: u32 = 1;
const ELFOSABI_NONE: u8 = 0;

const ET_REL: u16 = 1;
const EM_X86_64: u16 = 62;

const SHT_PROGBITS: u32 = 1;
const SHT_SYMTAB: u32 = 2;
const SHT_STRTAB: u32 = 3;
const SHT_RELA: u32 = 4;
const SHT_NOBITS: u32 = 8;

const SHF_WRITE: u64 = 0x1;
const SHF_ALLOC: u64 = 0x2;
const SHF_EXECINSTR: u64 = 0x4;
const SHF_INFO_LINK: u64 = 0x40;

const SHN_UNDEF: u16 = 0;

const STB_LOCAL: u8 = 0;
const STB_GLOBAL: u8 = 1;

const STT_NOTYPE: u8 = 0;
const STT_OBJECT: u8 = 1;
const STT_FUNC: u8 = 2;

const R_X86_64_64: u32 = 1;
const R_X86_64_PC32: u32 = 2;
const R_X86_64_PLT32: u32 = 4;

/// Supported x86-64 ELF64 relocation kinds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum X86_64RelocKind {
    /// 64-bit absolute pointer (for static data tables).
    Abs64,
    /// 32-bit PC-relative displacement (`lea reg, [rip + sym]`, `r_addend = -4`).
    Pc32,
    /// 32-bit PLT-relative call displacement (`call sym`, `r_addend = -4`).
    Plt32,
}

impl X86_64RelocKind {
    const fn elf_type(self) -> u32 {
        match self {
            Self::Abs64 => R_X86_64_64,
            Self::Pc32 => R_X86_64_PC32,
            Self::Plt32 => R_X86_64_PLT32,
        }
    }
}

/// Which ELF section a defined symbol lives in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SectionKind {
    Text,
    Rodata,
    Data,
    Bss,
}

/// One symbol defined inside this ELF object.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DefinedSymbol {
    pub name: String,
    pub section: SectionKind,
    pub offset: u64,
    pub size: u64,
    pub global: bool,
}

/// One relocation entry inside `.rela.text` or `.rela.data`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TextReloc {
    /// Byte offset inside the relocated section of the field to patch.
    pub offset: u64,
    /// Symbol name (either defined in this object or undefined external).
    pub symbol: String,
    pub kind: X86_64RelocKind,
    pub addend: i64,
}

/// Input bundle for emitting a 64-bit x86-64 ELF relocatable `.o` file.
#[derive(Debug, Default, Clone)]
pub struct ElfInput {
    pub text: Vec<u8>,
    pub rodata: Vec<u8>,
    pub rodata_align: u64,
    pub data: Vec<u8>,
    pub data_align: u64,
    pub bss_size: u64,
    pub bss_align: u64,
    pub symbols: Vec<DefinedSymbol>,
    pub text_relocs: Vec<TextReloc>,
    pub data_relocs: Vec<TextReloc>,
}

struct SectionSpec {
    name: &'static str,
    sh_type: u32,
    sh_flags: u64,
    sh_link: u32,
    sh_info: u32,
    sh_addralign: u64,
    sh_entsize: u64,
    sh_size_override: Option<u64>,
    data: Vec<u8>,
}

/// Emit a valid 64-bit x86-64 ELF relocatable object file (`.o`).
pub fn emit_x86_64_object(input: &ElfInput) -> Vec<u8> {
    let has_rodata = !input.rodata.is_empty()
        || input
            .symbols
            .iter()
            .any(|s| s.section == SectionKind::Rodata);
    let has_data =
        !input.data.is_empty() || input.symbols.iter().any(|s| s.section == SectionKind::Data);
    let has_bss = input.bss_size > 0 || input.symbols.iter().any(|s| s.section == SectionKind::Bss);
    let has_text_relocs = !input.text_relocs.is_empty();
    let has_data_relocs = !input.data_relocs.is_empty();

    // Assign deterministic section indices:
    //   0: NULL
    //   1: .text
    //   [optional] .rodata
    //   [optional] .data
    //   [optional] .bss
    //   [optional] .rela.text
    //   [optional] .rela.data
    //   .note.GNU-stack
    //   .symtab
    //   .strtab
    //   .shstrtab
    let mut next_idx: u16 = 1;
    let text_shndx = next_idx;
    next_idx += 1;

    let rodata_shndx = if has_rodata {
        let idx = next_idx;
        next_idx += 1;
        Some(idx)
    } else {
        None
    };

    let data_shndx = if has_data {
        let idx = next_idx;
        next_idx += 1;
        Some(idx)
    } else {
        None
    };

    let bss_shndx = if has_bss {
        let idx = next_idx;
        next_idx += 1;
        Some(idx)
    } else {
        None
    };

    let rela_text_shndx = if has_text_relocs {
        let idx = next_idx;
        next_idx += 1;
        Some(idx)
    } else {
        None
    };

    let rela_data_shndx = if has_data_relocs {
        let idx = next_idx;
        next_idx += 1;
        Some(idx)
    } else {
        None
    };

    let _note_stack_shndx = next_idx;
    next_idx += 1;

    let symtab_shndx = next_idx;
    next_idx += 1;

    let strtab_shndx = next_idx;
    next_idx += 1;

    let shstrtab_shndx = next_idx;

    // Build deterministic symbol table:
    //   0: null symbol (STN_UNDEF)
    //   1..first_global: defined STB_LOCAL symbols
    //   first_global..: defined STB_GLOBAL symbols, then undefined STB_GLOBAL symbols
    let mut defined_map: BTreeMap<String, &DefinedSymbol> = BTreeMap::new();
    for sym in &input.symbols {
        defined_map.insert(sym.name.clone(), sym);
    }

    let mut local_syms: Vec<&DefinedSymbol> = Vec::new();
    let mut global_syms: Vec<&DefinedSymbol> = Vec::new();
    for sym in defined_map.values() {
        if sym.global {
            global_syms.push(sym);
        } else {
            local_syms.push(sym);
        }
    }

    let mut undef_names: Vec<String> = Vec::new();
    for reloc in input.text_relocs.iter().chain(input.data_relocs.iter()) {
        if !defined_map.contains_key(&reloc.symbol) && !undef_names.contains(&reloc.symbol) {
            undef_names.push(reloc.symbol.clone());
        }
    }
    undef_names.sort();

    let mut strtab: Vec<u8> = vec![0];
    let mut intern_str = |name: &str| -> u32 {
        let idx = strtab.len() as u32;
        strtab.extend_from_slice(name.as_bytes());
        strtab.push(0);
        idx
    };

    struct ElfSym {
        st_name: u32,
        st_info: u8,
        st_other: u8,
        st_shndx: u16,
        st_value: u64,
        st_size: u64,
    }

    let mut syms: Vec<ElfSym> = Vec::new();
    // Index 0: STN_UNDEF
    syms.push(ElfSym {
        st_name: 0,
        st_info: 0,
        st_other: 0,
        st_shndx: SHN_UNDEF,
        st_value: 0,
        st_size: 0,
    });

    let mut sym_index: BTreeMap<String, u32> = BTreeMap::new();

    for sym in &local_syms {
        let idx = syms.len() as u32;
        sym_index.insert(sym.name.clone(), idx);
        let (shndx, stt) = match sym.section {
            SectionKind::Text => (text_shndx, STT_FUNC),
            SectionKind::Rodata => (rodata_shndx.expect("rodata section exists"), STT_OBJECT),
            SectionKind::Data => (data_shndx.expect("data section exists"), STT_OBJECT),
            SectionKind::Bss => (bss_shndx.expect("bss section exists"), STT_OBJECT),
        };
        syms.push(ElfSym {
            st_name: intern_str(&sym.name),
            st_info: (STB_LOCAL << 4) | stt,
            st_other: 0,
            st_shndx: shndx,
            st_value: sym.offset,
            st_size: sym.size,
        });
    }

    // ELF specification: sh_info of SHT_SYMTAB is 1 + index of last local symbol.
    let first_global_sym = syms.len() as u32;

    for sym in &global_syms {
        let idx = syms.len() as u32;
        sym_index.insert(sym.name.clone(), idx);
        let (shndx, stt) = match sym.section {
            SectionKind::Text => (text_shndx, STT_FUNC),
            SectionKind::Rodata => (rodata_shndx.expect("rodata section exists"), STT_OBJECT),
            SectionKind::Data => (data_shndx.expect("data section exists"), STT_OBJECT),
            SectionKind::Bss => (bss_shndx.expect("bss section exists"), STT_OBJECT),
        };
        syms.push(ElfSym {
            st_name: intern_str(&sym.name),
            st_info: (STB_GLOBAL << 4) | stt,
            st_other: 0,
            st_shndx: shndx,
            st_value: sym.offset,
            st_size: sym.size,
        });
    }

    for name in undef_names {
        let idx = syms.len() as u32;
        sym_index.insert(name.clone(), idx);
        syms.push(ElfSym {
            st_name: intern_str(&name),
            st_info: (STB_GLOBAL << 4) | STT_NOTYPE,
            st_other: 0,
            st_shndx: SHN_UNDEF,
            st_value: 0,
            st_size: 0,
        });
    }

    // Encode .symtab bytes (24 bytes per Elf64_Sym)
    let mut symtab_bytes = Vec::with_capacity(syms.len() * 24);
    for s in &syms {
        push_u32(&mut symtab_bytes, s.st_name);
        symtab_bytes.push(s.st_info);
        symtab_bytes.push(s.st_other);
        push_u16(&mut symtab_bytes, s.st_shndx);
        push_u64(&mut symtab_bytes, s.st_value);
        push_u64(&mut symtab_bytes, s.st_size);
    }

    // Encode .rela.text bytes (24 bytes per Elf64_Rela)
    let mut rela_bytes = Vec::with_capacity(input.text_relocs.len() * 24);
    for reloc in &input.text_relocs {
        let sym_idx = sym_index[&reloc.symbol];
        let r_info = (u64::from(sym_idx) << 32) | u64::from(reloc.kind.elf_type());
        push_u64(&mut rela_bytes, reloc.offset);
        push_u64(&mut rela_bytes, r_info);
        push_i64(&mut rela_bytes, reloc.addend);
    }

    // Encode .rela.data bytes (24 bytes per Elf64_Rela)
    let mut rela_data_bytes = Vec::with_capacity(input.data_relocs.len() * 24);
    for reloc in &input.data_relocs {
        let sym_idx = sym_index[&reloc.symbol];
        let r_info = (u64::from(sym_idx) << 32) | u64::from(reloc.kind.elf_type());
        push_u64(&mut rela_data_bytes, reloc.offset);
        push_u64(&mut rela_data_bytes, r_info);
        push_i64(&mut rela_data_bytes, reloc.addend);
    }

    // Assemble ordered non-null sections matching the indices assigned above.
    let mut sections: Vec<SectionSpec> = Vec::new();
    sections.push(SectionSpec {
        name: ".text",
        sh_type: SHT_PROGBITS,
        sh_flags: SHF_ALLOC | SHF_EXECINSTR,
        sh_link: 0,
        sh_info: 0,
        sh_addralign: 16,
        sh_entsize: 0,
        sh_size_override: None,
        data: input.text.clone(),
    });
    if has_rodata {
        sections.push(SectionSpec {
            name: ".rodata",
            sh_type: SHT_PROGBITS,
            sh_flags: SHF_ALLOC,
            sh_link: 0,
            sh_info: 0,
            sh_addralign: input.rodata_align.max(8),
            sh_entsize: 0,
            sh_size_override: None,
            data: input.rodata.clone(),
        });
    }
    if has_data {
        sections.push(SectionSpec {
            name: ".data",
            sh_type: SHT_PROGBITS,
            sh_flags: SHF_ALLOC | SHF_WRITE,
            sh_link: 0,
            sh_info: 0,
            sh_addralign: input.data_align.max(8),
            sh_entsize: 0,
            sh_size_override: None,
            data: input.data.clone(),
        });
    }
    if has_bss {
        sections.push(SectionSpec {
            name: ".bss",
            sh_type: SHT_NOBITS,
            sh_flags: SHF_ALLOC | SHF_WRITE,
            sh_link: 0,
            sh_info: 0,
            sh_addralign: input.bss_align.max(8),
            sh_entsize: 0,
            sh_size_override: Some(input.bss_size),
            data: Vec::new(),
        });
    }
    if rela_text_shndx.is_some() {
        sections.push(SectionSpec {
            name: ".rela.text",
            sh_type: SHT_RELA,
            sh_flags: SHF_INFO_LINK,
            sh_link: u32::from(symtab_shndx),
            sh_info: u32::from(text_shndx),
            sh_addralign: 8,
            sh_entsize: 24,
            sh_size_override: None,
            data: rela_bytes,
        });
    }
    if rela_data_shndx.is_some() {
        sections.push(SectionSpec {
            name: ".rela.data",
            sh_type: SHT_RELA,
            sh_flags: SHF_INFO_LINK,
            sh_link: u32::from(symtab_shndx),
            sh_info: u32::from(data_shndx.expect("data section exists")),
            sh_addralign: 8,
            sh_entsize: 24,
            sh_size_override: None,
            data: rela_data_bytes,
        });
    }
    sections.push(SectionSpec {
        name: ".note.GNU-stack",
        sh_type: SHT_PROGBITS,
        sh_flags: 0,
        sh_link: 0,
        sh_info: 0,
        sh_addralign: 1,
        sh_entsize: 0,
        sh_size_override: None,
        data: Vec::new(),
    });
    sections.push(SectionSpec {
        name: ".symtab",
        sh_type: SHT_SYMTAB,
        sh_flags: 0,
        sh_link: u32::from(strtab_shndx),
        sh_info: first_global_sym,
        sh_addralign: 8,
        sh_entsize: 24,
        sh_size_override: None,
        data: symtab_bytes,
    });
    sections.push(SectionSpec {
        name: ".strtab",
        sh_type: SHT_STRTAB,
        sh_flags: 0,
        sh_link: 0,
        sh_info: 0,
        sh_addralign: 1,
        sh_entsize: 0,
        sh_size_override: None,
        data: strtab,
    });

    // Build .shstrtab after collecting all section names (including itself).
    let mut shstrtab: Vec<u8> = vec![0];
    let mut section_name_offsets = Vec::with_capacity(sections.len() + 1);
    for sec in &sections {
        let off = shstrtab.len() as u32;
        shstrtab.extend_from_slice(sec.name.as_bytes());
        shstrtab.push(0);
        section_name_offsets.push(off);
    }
    let shstrtab_name_off = shstrtab.len() as u32;
    shstrtab.extend_from_slice(b".shstrtab\0");
    section_name_offsets.push(shstrtab_name_off);

    sections.push(SectionSpec {
        name: ".shstrtab",
        sh_type: SHT_STRTAB,
        sh_flags: 0,
        sh_link: 0,
        sh_info: 0,
        sh_addralign: 1,
        sh_entsize: 0,
        sh_size_override: None,
        data: shstrtab,
    });

    let shnum = (sections.len() + 1) as u16;
    debug_assert_eq!(shstrtab_shndx, shnum - 1);

    // Reserve space for the 64-byte Elf64_Ehdr, write section payloads, then section headers.
    let mut out = vec![0u8; 64];
    let mut section_offsets = Vec::with_capacity(sections.len());
    for sec in &sections {
        let align = sec.sh_addralign.max(1) as usize;
        pad_align(&mut out, align);
        let off = out.len() as u64;
        section_offsets.push(off);
        out.extend_from_slice(&sec.data);
    }

    pad_align(&mut out, 8);
    let e_shoff = out.len() as u64;

    // Section header 0: SHT_NULL (64 zero bytes)
    out.extend_from_slice(&[0u8; 64]);

    // Section headers 1..shnum
    for ((sec, &sh_name), &sh_offset) in sections
        .iter()
        .zip(section_name_offsets.iter())
        .zip(section_offsets.iter())
    {
        push_u32(&mut out, sh_name);
        push_u32(&mut out, sec.sh_type);
        push_u64(&mut out, sec.sh_flags);
        push_u64(&mut out, 0); // sh_addr
        push_u64(&mut out, sh_offset);
        push_u64(
            &mut out,
            sec.sh_size_override.unwrap_or(sec.data.len() as u64),
        );
        push_u32(&mut out, sec.sh_link);
        push_u32(&mut out, sec.sh_info);
        push_u64(&mut out, sec.sh_addralign);
        push_u64(&mut out, sec.sh_entsize);
    }

    // Patch Elf64_Ehdr at bytes 0..64.
    let mut hdr = Vec::with_capacity(64);
    hdr.extend_from_slice(&ELF_MAGIC);
    hdr.push(ELFCLASS64);
    hdr.push(ELFDATA2LSB);
    hdr.push(EV_CURRENT_U8);
    hdr.push(ELFOSABI_NONE);
    hdr.extend_from_slice(&[0u8; 8]); // padding
    push_u16(&mut hdr, ET_REL);
    push_u16(&mut hdr, EM_X86_64);
    push_u32(&mut hdr, EV_CURRENT_U32);
    push_u64(&mut hdr, 0); // e_entry
    push_u64(&mut hdr, 0); // e_phoff
    push_u64(&mut hdr, e_shoff);
    push_u32(&mut hdr, 0); // e_flags
    push_u16(&mut hdr, 64); // e_ehsize
    push_u16(&mut hdr, 0); // e_phentsize
    push_u16(&mut hdr, 0); // e_phnum
    push_u16(&mut hdr, 64); // e_shentsize
    push_u16(&mut hdr, shnum);
    push_u16(&mut hdr, shstrtab_shndx);
    debug_assert_eq!(hdr.len(), 64);
    out[..64].copy_from_slice(&hdr);

    out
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

fn push_i64(out: &mut Vec<u8>, v: i64) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn pad_align(out: &mut Vec<u8>, align: usize) {
    if align <= 1 {
        return;
    }
    let rem = out.len() % align;
    if rem != 0 {
        out.resize(out.len() + (align - rem), 0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn emits_valid_elf64_header_and_sections() {
        let obj = emit_x86_64_object(&ElfInput {
            text: vec![0xb8, 42, 0, 0, 0, 0xc3], // mov eax, 42; ret
            rodata: b"hello\0".to_vec(),
            rodata_align: 8,
            data: Vec::new(),
            data_align: 8,
            bss_size: 0,
            bss_align: 8,
            symbols: vec![
                DefinedSymbol {
                    name: ".Lmsg".to_owned(),
                    section: SectionKind::Rodata,
                    offset: 0,
                    size: 6,
                    global: false,
                },
                DefinedSymbol {
                    name: "answer".to_owned(),
                    section: SectionKind::Text,
                    offset: 0,
                    size: 6,
                    global: true,
                },
            ],
            text_relocs: vec![TextReloc {
                offset: 1,
                symbol: "external_fn".to_owned(),
                kind: X86_64RelocKind::Plt32,
                addend: -4,
            }],
            data_relocs: Vec::new(),
        });

        assert_eq!(&obj[0..4], &ELF_MAGIC);
        assert_eq!(obj[4], ELFCLASS64);
        assert_eq!(obj[5], ELFDATA2LSB);
        assert_eq!(u16::from_le_bytes([obj[16], obj[17]]), ET_REL);
        assert_eq!(u16::from_le_bytes([obj[18], obj[19]]), EM_X86_64);
        let shnum = u16::from_le_bytes([obj[60], obj[61]]);
        assert_eq!(shnum, 8); // NULL, .text, .rodata, .rela.text, .note.GNU-stack, .symtab, .strtab, .shstrtab
    }
}
