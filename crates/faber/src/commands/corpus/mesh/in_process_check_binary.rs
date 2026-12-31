//! Pure-Rust binary and text structural verifiers for check-tier corpus artifacts.
//!
//! Validates Wasm 1.0 binaries, Commodore 64 BASIC V2 listings, and Shanghai EVM bytecode
//! in memory with zero subprocesses and zero mutation of `Cargo.lock`.

/// EIP-170 maximum deployed EVM runtime bytecode size (24 KiB).
pub(super) const EVM_MAX_RUNTIME_BYTES: usize = 24_576;
/// Commodore 64 BASIC V2 maximum line number.
pub(super) const BASIC_MAX_LINE: u32 = 63_999;
/// Commodore 64 BASIC V2 maximum logical line length (matches `emitters/basic/src/listing.fab`).
pub(super) const BASIC_MAX_LINE_LEN: usize = 80;

const WASM_MAGIC: [u8; 4] = [0x00, b'a', b's', b'm'];
const WASM_VERSION_1: [u8; 4] = [0x01, 0x00, 0x00, 0x00];

/// Exact 15-byte deployment prefix emitted by `emitters/evm/src/assemble.fab::deployment`.
const EVM_DEPLOY_PREFIX_LEN: usize = 15;
/// Exact 27-byte nonpayable prefix emitted by `emitters/evm/src/assemble.fab::nonpayable_deployment`.
const EVM_NONPAYABLE_PREFIX_LEN: usize = 27;

/// Validate a Wasm 1.0 binary module without spawning any external tool.
///
/// Checks magic/version, strictly ordered section IDs (allowing custom section `0`
/// anywhere), LEB128 `u32` bounds, custom section UTF-8 names, type/function/code
/// count parity, code body byte bounds with trailing `0x0B` (`end`), and no trailing bytes.
pub(super) fn verify_wasm_bytes(bytes: &[u8]) -> Result<(), String> {
    if bytes.len() < 8 {
        return Err(format!("wasm binary truncated ({} < 8 bytes)", bytes.len()));
    }
    if bytes[..4] != WASM_MAGIC {
        return Err("wasm invalid magic header (expected \\0asm)".to_owned());
    }
    if bytes[4..8] != WASM_VERSION_1 {
        return Err(format!(
            "wasm unsupported version {:?} (expected version 1)",
            &bytes[4..8]
        ));
    }
    let mut pos = 8usize;
    let mut last_order = 0u8;
    let mut type_count: Option<u32> = None;
    let mut func_count: Option<u32> = None;
    let mut code_count: Option<u32> = None;

    while pos < bytes.len() {
        let sec_id = bytes[pos];
        pos += 1;
        let sec_size = read_leb_u32(bytes, &mut pos, "section size")?;
        let size =
            usize::try_from(sec_size).map_err(|_| "wasm section size overflow".to_owned())?;
        let end = pos
            .checked_add(size)
            .ok_or_else(|| "wasm section offset overflow".to_owned())?;
        if end > bytes.len() {
            return Err(format!(
                "wasm section {sec_id} truncated (need {end}, have {})",
                bytes.len()
            ));
        }
        let payload = &bytes[pos..end];
        pos = end;

        if sec_id == 0 {
            verify_wasm_custom_section(payload)?;
            continue;
        }
        let order = wasm_section_order(sec_id)?;
        if order <= last_order {
            return Err(format!(
                "wasm section {sec_id} out of order (order {order} after {last_order})"
            ));
        }
        last_order = order;

        match sec_id {
            1 => type_count = Some(verify_wasm_type_section(payload)?),
            2 | 4..=9 | 11 => verify_wasm_count_section(sec_id, payload)?,
            3 => func_count = Some(verify_wasm_func_section(payload, type_count.unwrap_or(0))?),
            10 => code_count = Some(verify_wasm_code_section(payload)?),
            12 => {
                let mut sp = 0usize;
                read_leb_u32(payload, &mut sp, "data count")?;
                if sp != payload.len() {
                    return Err("wasm data count section has trailing bytes".to_owned());
                }
            }
            _ => return Err(format!("wasm unknown section id {sec_id}")),
        }
    }

    if func_count.unwrap_or(0) != code_count.unwrap_or(0) {
        return Err(format!(
            "wasm function/code count mismatch (functions={}, bodies={})",
            func_count.unwrap_or(0),
            code_count.unwrap_or(0)
        ));
    }
    Ok(())
}

/// Wasm 1.0 canonical section ordering (`DataCount` 12 precedes `Code` 10).
fn wasm_section_order(sec_id: u8) -> Result<u8, String> {
    match sec_id {
        1..=9 => Ok(sec_id),
        12 => Ok(10),
        10 => Ok(11),
        11 => Ok(12),
        _ => Err(format!("wasm unknown section id {sec_id}")),
    }
}

fn read_leb_u32(bytes: &[u8], pos: &mut usize, label: &str) -> Result<u32, String> {
    let mut result = 0u32;
    let mut shift = 0u32;
    for idx in 0..5u32 {
        let Some(&byte) = bytes.get(*pos) else {
            return Err(format!("wasm truncated LEB128 {label}"));
        };
        *pos += 1;
        if idx == 4 && (byte & 0xF0) != 0 {
            return Err(format!("wasm overflowing LEB128 {label}"));
        }
        result |= u32::from(byte & 0x7F) << shift;
        if (byte & 0x80) == 0 {
            return Ok(result);
        }
        shift += 7;
    }
    Err(format!("wasm unterminated LEB128 {label}"))
}

fn verify_wasm_custom_section(payload: &[u8]) -> Result<(), String> {
    let mut pos = 0usize;
    let name_len = read_leb_u32(payload, &mut pos, "custom section name length")?;
    let len = usize::try_from(name_len).map_err(|_| "wasm custom name overflow".to_owned())?;
    let end = pos
        .checked_add(len)
        .ok_or_else(|| "wasm custom name offset overflow".to_owned())?;
    let slice = payload
        .get(pos..end)
        .ok_or_else(|| "wasm custom section name truncated".to_owned())?;
    std::str::from_utf8(slice)
        .map_err(|e| format!("wasm custom section name is invalid UTF-8: {e}"))?;
    Ok(())
}

fn verify_wasm_count_section(sec_id: u8, payload: &[u8]) -> Result<(), String> {
    let mut pos = 0usize;
    read_leb_u32(payload, &mut pos, &format!("section {sec_id} count"))?;
    Ok(())
}

fn verify_wasm_type_section(payload: &[u8]) -> Result<u32, String> {
    let mut pos = 0usize;
    let count = read_leb_u32(payload, &mut pos, "type count")?;
    for _ in 0..count {
        let Some(&form) = payload.get(pos) else {
            return Err("wasm truncated function type tag".to_owned());
        };
        pos += 1;
        if form != 0x60 {
            return Err(format!(
                "wasm invalid type form 0x{form:02X} (expected 0x60)"
            ));
        }
        for label in ["param count", "result count"] {
            let n = read_leb_u32(payload, &mut pos, label)?;
            let n_usize = usize::try_from(n).map_err(|_| format!("wasm {label} overflow"))?;
            let end = pos
                .checked_add(n_usize)
                .ok_or_else(|| format!("wasm {label} offset overflow"))?;
            if end > payload.len() {
                return Err(format!("wasm truncated type vector ({label})"));
            }
            for &vt in &payload[pos..end] {
                if !matches!(vt, 0x7F | 0x7E | 0x7D | 0x7C | 0x7B | 0x70 | 0x6F) {
                    return Err(format!("wasm invalid value type 0x{vt:02X}"));
                }
            }
            pos = end;
        }
    }
    if pos != payload.len() {
        return Err("wasm type section has trailing bytes".to_owned());
    }
    Ok(count)
}

fn verify_wasm_func_section(payload: &[u8], type_count: u32) -> Result<u32, String> {
    let mut pos = 0usize;
    let count = read_leb_u32(payload, &mut pos, "function count")?;
    for _ in 0..count {
        let ty = read_leb_u32(payload, &mut pos, "function type index")?;
        if ty >= type_count {
            return Err(format!(
                "wasm function type index {ty} out of bounds (type_count={type_count})"
            ));
        }
    }
    if pos != payload.len() {
        return Err("wasm function section has trailing bytes".to_owned());
    }
    Ok(count)
}

fn verify_wasm_code_section(payload: &[u8]) -> Result<u32, String> {
    let mut pos = 0usize;
    let count = read_leb_u32(payload, &mut pos, "code body count")?;
    for idx in 0..count {
        let body_size = read_leb_u32(payload, &mut pos, "code body size")?;
        let size = usize::try_from(body_size).map_err(|_| "wasm body size overflow".to_owned())?;
        let end = pos
            .checked_add(size)
            .ok_or_else(|| "wasm body offset overflow".to_owned())?;
        let body = payload
            .get(pos..end)
            .ok_or_else(|| format!("wasm code body {idx} truncated"))?;
        pos = end;

        let mut bp = 0usize;
        let local_groups = read_leb_u32(body, &mut bp, "local decl count")?;
        for _ in 0..local_groups {
            read_leb_u32(body, &mut bp, "local group count")?;
            if bp >= body.len() {
                return Err(format!("wasm code body {idx} truncated local type"));
            }
            let vt = body[bp];
            bp += 1;
            if !matches!(vt, 0x7F | 0x7E | 0x7D | 0x7C | 0x7B | 0x70 | 0x6F) {
                return Err(format!("wasm invalid local value type 0x{vt:02X}"));
            }
        }
        if bp >= body.len() || body.last().copied() != Some(0x0B) {
            return Err(format!(
                "wasm code body {idx} missing terminating end opcode (0x0B)"
            ));
        }
    }
    if pos != payload.len() {
        return Err("wasm code section has trailing bytes".to_owned());
    }
    Ok(count)
}

/// Validate a Commodore 64 BASIC V2 listing.
///
/// Enforces non-empty output, line numbers in `0..=63999` strictly monotonically
/// increasing, logical line length `<= 80` characters, non-empty statement bodies,
/// balanced double quotes outside `REM`, and non-empty colon-separated statements.
pub(super) fn verify_basic_v2(text: &str) -> Result<(), String> {
    let mut prev_line: Option<u32> = None;
    let mut count = 0usize;

    for raw_line in text.lines() {
        let line = raw_line.strip_suffix('\r').unwrap_or(raw_line);
        if line.trim().is_empty() {
            continue;
        }
        count += 1;
        let char_len = line.chars().count();
        if char_len > BASIC_MAX_LINE_LEN {
            return Err(format!(
                "BASIC line {count} exceeds {BASIC_MAX_LINE_LEN} chars ({char_len})"
            ));
        }
        let digit_end = line
            .bytes()
            .position(|b| !b.is_ascii_digit())
            .unwrap_or(line.len());
        if digit_end == 0 {
            return Err(format!("BASIC line {count} missing leading line number"));
        }
        let num = line[..digit_end]
            .parse::<u32>()
            .map_err(|_| format!("BASIC line {count} line number overflow"))?;
        if num > BASIC_MAX_LINE {
            return Err(format!(
                "BASIC line number {num} exceeds maximum {BASIC_MAX_LINE}"
            ));
        }
        if let Some(prev) = prev_line
            && num <= prev
        {
            return Err(format!(
                "BASIC line number {num} is not strictly greater than previous {prev}"
            ));
        }
        prev_line = Some(num);

        let body = line[digit_end..].trim();
        if body.is_empty() {
            return Err(format!("BASIC line {num} has empty statement body"));
        }
        verify_basic_statement_body(num, body)?;
    }

    if count == 0 {
        return Err("BASIC listing is empty".to_owned());
    }
    Ok(())
}

fn verify_basic_statement_body(line_num: u32, body: &str) -> Result<(), String> {
    let mut in_quotes = false;
    let mut seg_start = 0usize;
    let bytes = body.as_bytes();
    for (idx, &b) in bytes.iter().enumerate() {
        if b == b'"' {
            in_quotes = !in_quotes;
        } else if !in_quotes && b == b':' {
            let seg = body[seg_start..idx].trim();
            if seg.is_empty() {
                return Err(format!("BASIC line {line_num} has empty `:` statement"));
            }
            if is_basic_rem(seg) {
                return Ok(());
            }
            seg_start = idx + 1;
        }
    }
    let tail = body[seg_start..].trim();
    if is_basic_rem(tail) {
        return Ok(());
    }
    if in_quotes {
        return Err(format!("BASIC line {line_num} has unbalanced quotes"));
    }
    if tail.is_empty() {
        return Err(format!(
            "BASIC line {line_num} has trailing empty `:` statement"
        ));
    }
    Ok(())
}

fn is_basic_rem(seg: &str) -> bool {
    let bytes = seg.as_bytes();
    bytes.len() >= 3
        && bytes[0..3].eq_ignore_ascii_case(b"REM")
        && (bytes.len() == 3 || bytes[3].is_ascii_whitespace())
}

/// Validate Shanghai EVM bytecode: opcode legality, `PUSH1..PUSH32` immediate bounds,
/// and EIP-170 runtime size (`<= 24,576` bytes).
///
/// Recognizes the exact 15-byte `deployment` and 27-byte `nonpayable_deployment` prefixes
/// emitted by `emitters/evm/src/assemble.fab` so runtime size is checked accurately for
/// both deployment-framed and raw runtime bytecode.
pub(super) fn verify_evm_shanghai(bytes: &[u8]) -> Result<(), String> {
    if bytes.is_empty() {
        return Err("EVM bytecode is empty".to_owned());
    }
    let runtime = extract_evm_runtime(bytes)?;
    if runtime.len() > EVM_MAX_RUNTIME_BYTES {
        return Err(format!(
            "EVM runtime bytecode exceeds EIP-170 limit ({} > {EVM_MAX_RUNTIME_BYTES} bytes)",
            runtime.len()
        ));
    }
    let mut pc = 0usize;
    while pc < bytes.len() {
        let op = bytes[pc];
        if !is_shanghai_opcode(op) {
            return Err(format!(
                "EVM illegal Shanghai opcode 0x{op:02X} at offset {pc}"
            ));
        }
        let imm_len = if (0x60..=0x7F).contains(&op) {
            usize::from(op - 0x5F)
        } else {
            0
        };
        let next = pc
            .checked_add(1 + imm_len)
            .ok_or_else(|| "EVM offset overflow".to_owned())?;
        if next > bytes.len() {
            return Err(format!(
                "EVM truncated PUSH{imm_len} immediate at offset {pc} (need {next}, have {})",
                bytes.len()
            ));
        }
        pc = next;
    }
    Ok(())
}

fn extract_evm_runtime(bytes: &[u8]) -> Result<&[u8], String> {
    if bytes.len() >= EVM_DEPLOY_PREFIX_LEN
        && bytes[0] == 0x61
        && bytes[3..9] == [0x61, 0x00, 0x0F, 0x60, 0x00, 0x39]
        && bytes[9] == 0x61
        && bytes[12..15] == [0x60, 0x00, 0xF3]
    {
        if bytes[1] != bytes[10] || bytes[2] != bytes[11] {
            return Err("EVM deployment header length fields disagree".to_owned());
        }
        let declared = usize::from(u16::from_be_bytes([bytes[1], bytes[2]]));
        let runtime = &bytes[EVM_DEPLOY_PREFIX_LEN..];
        if declared != runtime.len() {
            return Err(format!(
                "EVM deployment header length mismatch (declared={declared}, actual={})",
                runtime.len()
            ));
        }
        return Ok(runtime);
    }
    if bytes.len() >= EVM_NONPAYABLE_PREFIX_LEN
        && bytes[0..13]
            == [
                0x34, 0x15, 0x61, 0x00, 0x0B, 0x57, 0x60, 0x00, 0x60, 0x00, 0xFD, 0x5B, 0x61,
            ]
        && bytes[15..21] == [0x61, 0x00, 0x1B, 0x60, 0x00, 0x39]
        && bytes[21] == 0x61
        && bytes[24..27] == [0x60, 0x00, 0xF3]
    {
        if bytes[13] != bytes[22] || bytes[14] != bytes[23] {
            return Err("EVM nonpayable deployment header length fields disagree".to_owned());
        }
        let declared = usize::from(u16::from_be_bytes([bytes[13], bytes[14]]));
        let runtime = &bytes[EVM_NONPAYABLE_PREFIX_LEN..];
        if declared != runtime.len() {
            return Err(format!(
                "EVM nonpayable deployment header length mismatch (declared={declared}, actual={})",
                runtime.len()
            ));
        }
        return Ok(runtime);
    }
    Ok(bytes)
}

/// Complete Shanghai (EIP-3855) opcode legality predicate.
const fn is_shanghai_opcode(op: u8) -> bool {
    matches!(
        op,
        0x00..=0x0B
            | 0x10..=0x1D
            | 0x20
            | 0x30..=0x3F
            | 0x40..=0x48
            | 0x50..=0x5B
            | 0x5F..=0x7F
            | 0x80..=0x8F
            | 0x90..=0x9F
            | 0xA0..=0xA4
            | 0xF0..=0xF5
            | 0xFA
            | 0xFD..=0xFF
    )
}
