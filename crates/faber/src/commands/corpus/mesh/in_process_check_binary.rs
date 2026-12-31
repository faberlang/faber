//! Binary and text structural verifiers for check-tier corpus artifacts.
//!
//! Validates Wasm binaries via `wasmparser::Validator`, Commodore 64 BASIC V2 listings,
//! and Shanghai EVM bytecode in memory with zero subprocesses.

/// EIP-170 maximum deployed EVM runtime bytecode size (24 KiB).
pub(super) const EVM_MAX_RUNTIME_BYTES: usize = 24_576;
/// Commodore 64 BASIC V2 maximum line number.
pub(super) const BASIC_MAX_LINE: u32 = 63_999;
/// Commodore 64 BASIC V2 maximum statement-body length (matches `emitters/basic/src/listing.fab`).
pub(super) const BASIC_MAX_LINE_LEN: usize = 80;

/// Exact 15-byte deployment prefix emitted by `emitters/evm/src/assemble.fab::deployment`.
const EVM_DEPLOY_PREFIX_LEN: usize = 15;
/// Exact 27-byte nonpayable prefix emitted by `emitters/evm/src/assemble.fab::nonpayable_deployment`.
const EVM_NONPAYABLE_PREFIX_LEN: usize = 27;

/// Validate a Wasm binary module (all sections, types, indices, UTF-8, and instructions)
/// via `wasmparser::Validator::new_with_features`.
pub(super) fn verify_wasm_bytes(bytes: &[u8]) -> Result<(), String> {
    let mut validator =
        wasmparser::Validator::new_with_features(wasmparser::WasmFeatures::default());
    validator
        .validate_all(bytes)
        .map(drop)
        .map_err(|err| format!("wasm validation failed: {err}"))
}

/// Validate a Commodore 64 BASIC V2 listing.
///
/// Enforces non-empty output, line numbers in `0..=63999` strictly monotonically
/// increasing, statement-body length `<= 80` characters (matching `listing.fab`
/// which checks `MAX_LINE_TEXT` before prepending `<line_num> `), non-empty statement
/// bodies, balanced double quotes outside `REM`, and non-empty colon-separated statements.
pub(super) fn verify_basic_v2(text: &str) -> Result<(), String> {
    let mut prev_line: Option<u32> = None;
    let mut count = 0usize;

    for raw_line in text.lines() {
        let line = raw_line.strip_suffix('\r').unwrap_or(raw_line);
        if line.trim().is_empty() {
            continue;
        }
        count += 1;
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

        // `emitters/basic/src/listing.fab` enforces `MAX_LINE_TEXT` (80) on the statement text
        // *before* prepending `<line_num> `.
        let raw_body = line[digit_end..]
            .strip_prefix(' ')
            .unwrap_or(&line[digit_end..]);
        let body_len = raw_body.chars().count();
        if body_len > BASIC_MAX_LINE_LEN {
            return Err(format!(
                "BASIC line {num} statement exceeds {BASIC_MAX_LINE_LEN} chars ({body_len})"
            ));
        }
        let body = raw_body.trim();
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
///
/// Notes:
/// - `0x50..=0x5B` covers `POP`, `MLOAD`, `MSTORE`, `MSTORE8`, `SLOAD`, `SSTORE`, `JUMP`, `JUMPI`,
///   `PC`, `MSIZE`, `GAS` (`0x5A`, Frontier+ per Ethereum Yellow Paper Appendix H), and `JUMPDEST`
///   (`0x5B`).
/// - `0x49..=0x4A` (`BLOBHASH`, `BLOBBASEFEE`) and `0x5C..=0x5E` (`TLOAD`, `TSTORE`, `MCOPY`) are
///   Cancun opcodes and are excluded here.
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
