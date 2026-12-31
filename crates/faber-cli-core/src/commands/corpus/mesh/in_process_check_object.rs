//! Native relocatable object structural validators (Mach-O 64, ELF64, and COFF).
//!
//! Uses full `object::File::parse` unconditionally on all hosts to validate binary format,
//! code section presence, section data extents, relocation bounds/symbol indices, defined
//! symbols, and optional entry symbol presence.

use object::{BinaryFormat, Object, ObjectSection, ObjectSymbol, RelocationTarget};

/// Validate a native relocatable object file (Mach-O 64, ELF64, or COFF) on all platforms.
pub(super) fn verify_object_bytes(
    bytes: &[u8],
    require_code_and_entry: bool,
) -> Result<(), String> {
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
            if require_code_and_entry && data.is_empty() && section.size() == 0 {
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
    if require_code_and_entry && !has_text {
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
                    "_faber_clif_incipit"
                        | "faber_clif_incipit"
                        | "_main"
                        | "main"
                        | "___faber_program_entry_v1"
                        | "__faber_program_entry_v1"
                )
            {
                has_entry = true;
            }
        }
    }
    if require_code_and_entry && !has_defined_sym {
        return Err("object contains no defined symbols".to_owned());
    }
    if require_code_and_entry && !has_entry {
        return Err(
            "object missing entry symbol (faber_clif_incipit / main / __faber_program_entry_v1)"
                .to_owned(),
        );
    }
    Ok(())
}
