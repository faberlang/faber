//! Zero-dependency, subprocess-free relocatable object parser for CLIF baseline tests.
//!
//! Supports Mach-O 64-bit (little-endian) and ELF 64-bit (little-endian), extracting
//! defined symbol names, undefined symbol names, and section byte sizes without spawning
//! `nm` or `size`.

use std::collections::BTreeMap;

/// Structural summary of an emitted relocatable object file.
#[derive(Debug, Clone)]
pub(super) struct ObjectSummary {
    pub(super) format: &'static str,
    pub(super) total_bytes: usize,
    pub(super) defined_symbols: Vec<String>,
    pub(super) undefined_symbols: Vec<String>,
    pub(super) sections: BTreeMap<String, u64>,
}

impl ObjectSummary {
    /// Count defined or undefined symbols matching a predicate.
    pub(super) fn has_undefined(&self, predicate: impl Fn(&str) -> bool) -> bool {
        self.undefined_symbols.iter().any(|name| predicate(name))
    }

    /// Collect undefined symbols matching a predicate.
    pub(super) fn matching_undefined(&self, predicate: impl Fn(&str) -> bool) -> Vec<&str> {
        self.undefined_symbols
            .iter()
            .map(String::as_str)
            .filter(|name| predicate(name))
            .collect()
    }

    /// Collect defined symbols matching a predicate.
    pub(super) fn matching_defined(&self, predicate: impl Fn(&str) -> bool) -> Vec<&str> {
        self.defined_symbols
            .iter()
            .map(String::as_str)
            .filter(|name| predicate(name))
            .collect()
    }

    /// Count defined emitted function bodies (`faber_clif_fn_*`).
    pub(super) fn emitted_fn_count(&self) -> usize {
        self.defined_symbols
            .iter()
            .filter(|name| name.starts_with("faber_clif_fn_"))
            .count()
    }

    /// Sum of code section sizes (`__TEXT,__text` on Mach-O, `.text` on ELF).
    pub(super) fn code_bytes(&self) -> u64 {
        self.sections
            .iter()
            .filter(|(name, _)| *name == "__TEXT,__text" || *name == ".text")
            .map(|(_, size)| *size)
            .sum()
    }
}

/// Returns whether `needle` appears verbatim inside `bytes`.
pub(super) fn contains_literal(bytes: &[u8], needle: &str) -> bool {
    let target = needle.as_bytes();
    if target.is_empty() {
        return true;
    }
    bytes.windows(target.len()).any(|window| window == target)
}

/// Parse a host relocatable object (Mach-O 64-bit LE or ELF 64-bit LE).
pub(super) fn parse_object(bytes: &[u8]) -> Result<ObjectSummary, String> {
    if bytes.len() >= 4 && read_u32_le(bytes, 0) == Some(0xfeed_facf) {
        parse_macho64(bytes)
    } else if bytes.starts_with(b"\x7fELF") {
        parse_elf64(bytes)
    } else {
        Err(format!(
            "unsupported object format ({} bytes, magic={:?})",
            bytes.len(),
            bytes.get(..4)
        ))
    }
}

fn read_u16_le(bytes: &[u8], offset: usize) -> Option<u16> {
    let slice: [u8; 2] = bytes.get(offset..offset.checked_add(2)?)?.try_into().ok()?;
    Some(u16::from_le_bytes(slice))
}

fn read_u32_le(bytes: &[u8], offset: usize) -> Option<u32> {
    let slice: [u8; 4] = bytes.get(offset..offset.checked_add(4)?)?.try_into().ok()?;
    Some(u32::from_le_bytes(slice))
}

fn read_u64_le(bytes: &[u8], offset: usize) -> Option<u64> {
    let slice: [u8; 8] = bytes.get(offset..offset.checked_add(8)?)?.try_into().ok()?;
    Some(u64::from_le_bytes(slice))
}

fn read_cstr(table: &[u8], offset: usize) -> Option<String> {
    let tail = table.get(offset..)?;
    let end = tail.iter().position(|&b| b == 0).unwrap_or(tail.len());
    Some(String::from_utf8_lossy(&tail[..end]).into_owned())
}

fn fixed_name(slice: &[u8]) -> String {
    let end = slice.iter().position(|&b| b == 0).unwrap_or(slice.len());
    String::from_utf8_lossy(&slice[..end]).into_owned()
}

fn parse_macho64(bytes: &[u8]) -> Result<ObjectSummary, String> {
    const LC_SEGMENT_64: u32 = 0x19;
    const LC_SYMTAB: u32 = 0x02;
    const N_STAB: u8 = 0xe0;
    const N_TYPE: u8 = 0x0e;
    const N_UNDF: u8 = 0x00;

    let ncmds = read_u32_le(bytes, 16).ok_or("truncated mach_header_64")? as usize;
    let mut offset = 32_usize;
    let mut sections = BTreeMap::new();
    let mut symtab: Option<(usize, usize, usize, usize)> = None;

    for _ in 0..ncmds {
        let cmd = read_u32_le(bytes, offset).ok_or("truncated load command")?;
        let cmdsize = read_u32_le(bytes, offset + 4).ok_or("truncated load command size")? as usize;
        if cmdsize < 8
            || offset
                .checked_add(cmdsize)
                .is_none_or(|end| end > bytes.len())
        {
            return Err("invalid Mach-O load command size".to_owned());
        }
        match cmd {
            LC_SEGMENT_64 => {
                let nsects =
                    read_u32_le(bytes, offset + 64).ok_or("truncated LC_SEGMENT_64")? as usize;
                let mut sect_off = offset + 72;
                for _ in 0..nsects {
                    let sect = bytes
                        .get(sect_off..sect_off + 80)
                        .ok_or("truncated section_64")?;
                    let sectname = fixed_name(&sect[..16]);
                    let segname = fixed_name(&sect[16..32]);
                    let size = read_u64_le(sect, 40).ok_or("truncated section_64 size")?;
                    sections.insert(format!("{segname},{sectname}"), size);
                    sect_off += 80;
                }
            }
            LC_SYMTAB => {
                let symoff = read_u32_le(bytes, offset + 8).ok_or("truncated symoff")? as usize;
                let nsyms = read_u32_le(bytes, offset + 12).ok_or("truncated nsyms")? as usize;
                let stroff = read_u32_le(bytes, offset + 16).ok_or("truncated stroff")? as usize;
                let strsize = read_u32_le(bytes, offset + 20).ok_or("truncated strsize")? as usize;
                symtab = Some((symoff, nsyms, stroff, strsize));
            }
            _ => {}
        }
        offset += cmdsize;
    }

    let mut defined_symbols = Vec::new();
    let mut undefined_symbols = Vec::new();
    if let Some((symoff, nsyms, stroff, strsize)) = symtab {
        let strtab = bytes
            .get(stroff..stroff.checked_add(strsize).ok_or("strtab overflow")?)
            .ok_or("truncated Mach-O strtab")?;
        for idx in 0..nsyms {
            let entry_off = symoff
                .checked_add(idx * 16)
                .ok_or("Mach-O symtab overflow")?;
            let n_strx = read_u32_le(bytes, entry_off).ok_or("truncated nlist_64")? as usize;
            let n_type = *bytes.get(entry_off + 4).ok_or("truncated n_type")?;
            if (n_type & N_STAB) != 0 || n_strx == 0 {
                continue;
            }
            let raw_name = read_cstr(strtab, n_strx).ok_or("invalid Mach-O string index")?;
            let name = raw_name.strip_prefix('_').unwrap_or(&raw_name).to_owned();
            if name.is_empty() {
                continue;
            }
            if (n_type & N_TYPE) == N_UNDF {
                undefined_symbols.push(name);
            } else {
                defined_symbols.push(name);
            }
        }
    }
    defined_symbols.sort();
    defined_symbols.dedup();
    undefined_symbols.sort();
    undefined_symbols.dedup();

    Ok(ObjectSummary {
        format: "macho64",
        total_bytes: bytes.len(),
        defined_symbols,
        undefined_symbols,
        sections,
    })
}

fn parse_elf64(bytes: &[u8]) -> Result<ObjectSummary, String> {
    const ELFCLASS64: u8 = 2;
    const ELFDATA2LSB: u8 = 1;
    const SHT_SYMTAB: u32 = 2;
    const SHN_UNDEF: u16 = 0;
    const STT_SECTION: u8 = 3;
    const STT_FILE: u8 = 4;

    if bytes.get(4).copied() != Some(ELFCLASS64) || bytes.get(5).copied() != Some(ELFDATA2LSB) {
        return Err("expected 64-bit little-endian ELF object".to_owned());
    }
    let e_shoff = read_u64_le(bytes, 40).ok_or("truncated ELF e_shoff")? as usize;
    let e_shentsize = read_u16_le(bytes, 58).ok_or("truncated ELF e_shentsize")? as usize;
    let e_shnum = read_u16_le(bytes, 60).ok_or("truncated ELF e_shnum")? as usize;
    let e_shstrndx = read_u16_le(bytes, 62).ok_or("truncated ELF e_shstrndx")? as usize;

    let shdr_at = |index: usize| -> Result<&[u8], String> {
        let start = e_shoff
            .checked_add(index * e_shentsize)
            .ok_or("ELF shdr overflow")?;
        bytes
            .get(
                start
                    ..start
                        .checked_add(e_shentsize)
                        .ok_or("ELF shdr end overflow")?,
            )
            .ok_or_else(|| "truncated ELF section header".to_owned())
    };
    let shstr_hdr = shdr_at(e_shstrndx)?;
    let shstr_off = read_u64_le(shstr_hdr, 24).ok_or("shstr offset")? as usize;
    let shstr_size = read_u64_le(shstr_hdr, 32).ok_or("shstr size")? as usize;
    let shstr = bytes
        .get(shstr_off..shstr_off.checked_add(shstr_size).ok_or("shstr overflow")?)
        .ok_or("truncated ELF shstrtab")?;

    let mut sections = BTreeMap::new();
    let mut defined_symbols = Vec::new();
    let mut undefined_symbols = Vec::new();

    for idx in 0..e_shnum {
        let shdr = shdr_at(idx)?;
        let sh_name = read_u32_le(shdr, 0).ok_or("sh_name")? as usize;
        let sh_type = read_u32_le(shdr, 4).ok_or("sh_type")?;
        let sh_offset = read_u64_le(shdr, 24).ok_or("sh_offset")? as usize;
        let sh_size = read_u64_le(shdr, 32).ok_or("sh_size")?;
        let name = read_cstr(shstr, sh_name).unwrap_or_default();
        if !name.is_empty() && sh_size > 0 {
            sections.insert(name, sh_size);
        }
        if sh_type == SHT_SYMTAB {
            let sh_link = read_u32_le(shdr, 40).ok_or("sh_link")? as usize;
            let sh_entsize = read_u64_le(shdr, 56).ok_or("sh_entsize")? as usize;
            if sh_entsize < 24 {
                continue;
            }
            let str_hdr = shdr_at(sh_link)?;
            let str_off = read_u64_le(str_hdr, 24).ok_or("sym strtab off")? as usize;
            let str_size = read_u64_le(str_hdr, 32).ok_or("sym strtab size")? as usize;
            let strtab = bytes
                .get(str_off..str_off.checked_add(str_size).ok_or("strtab overflow")?)
                .ok_or("truncated ELF strtab")?;
            let count = (sh_size as usize) / sh_entsize;
            for sym_idx in 0..count {
                let sym_off = sh_offset + sym_idx * sh_entsize;
                let st_name = read_u32_le(bytes, sym_off).ok_or("st_name")? as usize;
                let st_info = *bytes.get(sym_off + 4).ok_or("st_info")?;
                let st_shndx = read_u16_le(bytes, sym_off + 6).ok_or("st_shndx")?;
                let st_type = st_info & 0x0f;
                if st_name == 0 || st_type == STT_SECTION || st_type == STT_FILE {
                    continue;
                }
                let sym_name = read_cstr(strtab, st_name).ok_or("invalid ELF sym name")?;
                if sym_name.is_empty() {
                    continue;
                }
                if st_shndx == SHN_UNDEF {
                    undefined_symbols.push(sym_name);
                } else {
                    defined_symbols.push(sym_name);
                }
            }
        }
    }
    defined_symbols.sort();
    defined_symbols.dedup();
    undefined_symbols.sort();
    undefined_symbols.dedup();

    Ok(ObjectSummary {
        format: "elf64",
        total_bytes: bytes.len(),
        defined_symbols,
        undefined_symbols,
        sections,
    })
}
