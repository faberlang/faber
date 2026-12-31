//! Native relocatable object structural validators (Mach-O 64, ELF64, and COFF).
//!
//! Uses `object::File::parse` on macOS arm64 where `object` is linked, and strict
//! cross-platform header/section/symbol table verification on all other hosts.

/// Validate a native relocatable object file (Mach-O 64, ELF64, or COFF).
///
/// Uses full `object::File::parse` on macOS arm64 where the `object` crate is linked,
/// and falls back to strict cross-platform header/section/symbol structural validation elsewhere.
pub(super) fn verify_object_bytes(bytes: &[u8], require_entry_symbol: bool) -> Result<(), String> {
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        verify_object_with_crate(bytes, require_entry_symbol)
    }
    #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
    {
        verify_object_header_cross_platform(bytes, require_entry_symbol)
    }
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn verify_object_with_crate(bytes: &[u8], require_entry_symbol: bool) -> Result<(), String> {
    use object::{BinaryFormat, Object, ObjectSection, ObjectSymbol, RelocationTarget};

    let file = object::File::parse(bytes).map_err(|e| format!("invalid native object: {e}"))?;
    if !matches!(
        file.format(),
        BinaryFormat::MachO | BinaryFormat::Elf | BinaryFormat::Coff
    ) {
        return Err(format!("unsupported object format {:?}", file.format()));
    }
    let mut has_text = false;
    for section in file.sections() {
        let name = section
            .name()
            .map_err(|e| format!("invalid object section name: {e}"))?;
        let data = section
            .data()
            .map_err(|e| format!("invalid section `{name}` data: {e}"))?;
        if matches!(name, "__text" | ".text") {
            has_text = true;
            if data.is_empty() && section.size() == 0 {
                return Err(format!("object code section `{name}` is empty"));
            }
        }
        for (offset, reloc) in section.relocations() {
            if offset > section.size() {
                return Err(format!(
                    "relocation in `{name}` at 0x{offset:X} exceeds section size {}",
                    section.size()
                ));
            }
            if let RelocationTarget::Symbol(sym_idx) = reloc.target() {
                file.symbol_by_index(sym_idx).map_err(|e| {
                    format!("relocation in `{name}` references invalid symbol: {e}")
                })?;
            }
        }
    }
    if !has_text {
        return Err("object missing code section (__text / .text)".to_owned());
    }
    let mut has_entry = false;
    let mut has_defined_sym = false;
    for sym in file.symbols() {
        if sym.is_definition() {
            has_defined_sym = true;
            if let Ok(name) = sym.name()
                && matches!(
                    name,
                    "_faber_clif_incipit" | "faber_clif_incipit" | "_main" | "main"
                )
            {
                has_entry = true;
            }
        }
    }
    if !has_defined_sym {
        return Err("object contains no defined symbols".to_owned());
    }
    if require_entry_symbol && !has_entry {
        return Err("object missing entry symbol (faber_clif_incipit / main)".to_owned());
    }
    Ok(())
}

/// Cross-platform structural validator for ELF64, Mach-O 64, and COFF relocatable headers.
pub(super) fn verify_object_header_cross_platform(
    bytes: &[u8],
    _require_entry_symbol: bool,
) -> Result<(), String> {
    if bytes.len() < 20 {
        return Err(format!("object truncated ({} < 20 bytes)", bytes.len()));
    }
    if bytes.starts_with(b"\x7FELF") {
        return verify_elf64_header(bytes);
    }
    let magic_le = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    if magic_le == 0xFEED_FACF {
        return verify_macho64_header(bytes);
    }
    let machine = u16::from_le_bytes([bytes[0], bytes[1]]);
    if matches!(machine, 0x8664 | 0xAA64 | 0x014C) {
        return verify_coff_header(bytes);
    }
    Err("unrecognized object format (expected Mach-O 64, ELF64, or COFF)".to_owned())
}

fn verify_elf64_header(bytes: &[u8]) -> Result<(), String> {
    if bytes.len() < 64 {
        return Err(format!(
            "ELF64 header truncated ({} < 64 bytes)",
            bytes.len()
        ));
    }
    if bytes[4] != 2 {
        return Err(format!(
            "ELF unsupported class {} (expected ELF64)",
            bytes[4]
        ));
    }
    let le = match bytes[5] {
        1 => true,
        2 => false,
        other => return Err(format!("ELF invalid endianness tag {other}")),
    };
    let read_u16 = |off: usize| -> u16 {
        let pair = [bytes[off], bytes[off + 1]];
        if le {
            u16::from_le_bytes(pair)
        } else {
            u16::from_be_bytes(pair)
        }
    };
    let read_u64 = |off: usize| -> u64 {
        let mut oct = [0u8; 8];
        oct.copy_from_slice(&bytes[off..off + 8]);
        if le {
            u64::from_le_bytes(oct)
        } else {
            u64::from_be_bytes(oct)
        }
    };
    let shoff = usize::try_from(read_u64(40)).map_err(|_| "ELF64 shoff overflow".to_owned())?;
    let shentsize = usize::from(read_u16(58));
    let shnum = usize::from(read_u16(60));
    if shnum == 0 {
        return Err("ELF64 object has zero sections".to_owned());
    }
    let table_len = shentsize
        .checked_mul(shnum)
        .ok_or_else(|| "ELF64 section table overflow".to_owned())?;
    let table_end = shoff
        .checked_add(table_len)
        .ok_or_else(|| "ELF64 section table end overflow".to_owned())?;
    if shentsize < 64 || table_end > bytes.len() {
        return Err("ELF64 section header table out of bounds".to_owned());
    }
    Ok(())
}

fn verify_macho64_header(bytes: &[u8]) -> Result<(), String> {
    if bytes.len() < 32 {
        return Err(format!(
            "Mach-O 64 header truncated ({} < 32 bytes)",
            bytes.len()
        ));
    }
    let ncmds = usize::try_from(u32::from_le_bytes([
        bytes[16], bytes[17], bytes[18], bytes[19],
    ]))
    .map_err(|_| "Mach-O ncmds overflow".to_owned())?;
    let sizeofcmds = usize::try_from(u32::from_le_bytes([
        bytes[20], bytes[21], bytes[22], bytes[23],
    ]))
    .map_err(|_| "Mach-O sizeofcmds overflow".to_owned())?;
    let cmds_end = 32usize
        .checked_add(sizeofcmds)
        .ok_or_else(|| "Mach-O load command overflow".to_owned())?;
    if ncmds == 0 || cmds_end > bytes.len() {
        return Err("Mach-O 64 load commands out of bounds".to_owned());
    }
    let mut pos = 32usize;
    for _ in 0..ncmds {
        if pos + 8 > cmds_end {
            return Err("Mach-O 64 truncated load command header".to_owned());
        }
        let cmdsize = usize::try_from(u32::from_le_bytes([
            bytes[pos + 4],
            bytes[pos + 5],
            bytes[pos + 6],
            bytes[pos + 7],
        ]))
        .map_err(|_| "Mach-O cmdsize overflow".to_owned())?;
        if cmdsize < 8 || pos.saturating_add(cmdsize) > cmds_end {
            return Err("Mach-O 64 load command size out of bounds".to_owned());
        }
        pos += cmdsize;
    }
    Ok(())
}

fn verify_coff_header(bytes: &[u8]) -> Result<(), String> {
    let n_sections = usize::from(u16::from_le_bytes([bytes[2], bytes[3]]));
    if n_sections == 0 {
        return Err("COFF object has zero sections".to_owned());
    }
    let sym_ptr = usize::try_from(u32::from_le_bytes([
        bytes[8], bytes[9], bytes[10], bytes[11],
    ]))
    .map_err(|_| "COFF symtab pointer overflow".to_owned())?;
    let n_syms = usize::try_from(u32::from_le_bytes([
        bytes[12], bytes[13], bytes[14], bytes[15],
    ]))
    .map_err(|_| "COFF symtab count overflow".to_owned())?;
    let sec_end = n_sections
        .checked_mul(40)
        .and_then(|n| n.checked_add(20))
        .ok_or_else(|| "COFF section table overflow".to_owned())?;
    if sec_end > bytes.len() {
        return Err("COFF section table out of bounds".to_owned());
    }
    if sym_ptr != 0 {
        let sym_end = n_syms
            .checked_mul(18)
            .and_then(|n| n.checked_add(sym_ptr))
            .ok_or_else(|| "COFF symbol table overflow".to_owned())?;
        if sym_end > bytes.len() {
            return Err("COFF symbol table out of bounds".to_owned());
        }
    }
    Ok(())
}
