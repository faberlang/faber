//! Encoding is checked before any bytes are returned.
use crate::inst::{
    Carry, GlobalAddress, Inst, ScalarLoadDst, ScalarPairDst, ScalarSource, Sgpr, SgprPair, VCmpOp,
    VectorOp, VectorOp64, VectorSource,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EncodeError {
    RegisterOutOfRange(u8),
    InlineOutOfRange(i32),
    UnsupportedInlineFloat(u32),
    WaitCountOutOfRange,
    MultipleLiterals,
    MisalignedRegister(u8),
    OffsetOutOfRange(i32),
    LiteralNotAllowed,
    ConstantBusConflict,
    BranchOutOfRange(i32),
}

fn pair_dst(dst: ScalarPairDst) -> Result<u32, EncodeError> {
    match dst {
        ScalarPairDst::Pair(p) => pair(p),
        ScalarPairDst::Exec => Ok(0x7e),
        ScalarPairDst::Vcc => Ok(0x6a),
    }
}

fn reg(Sgpr(n): Sgpr) -> Result<u32, EncodeError> {
    if n > 101 {
        Err(EncodeError::RegisterOutOfRange(n))
    } else {
        Ok(n.into())
    }
}

fn source(src: ScalarSource) -> Result<(u32, Option<u32>), EncodeError> {
    match src {
        ScalarSource::Sgpr(r) => Ok((reg(r)?, None)),
        ScalarSource::Inline(n @ 0..=64) => Ok((128 + n as u32, None)),
        ScalarSource::Inline(n @ -16..=-1) => Ok(((192 - n) as u32, None)),
        ScalarSource::Inline(n) => Err(EncodeError::InlineOutOfRange(n)),
        ScalarSource::InlineFloat(bits) => {
            let code = match bits {
                0x3f00_0000 => 240,
                0xbf00_0000 => 241,
                0x3f80_0000 => 242,
                0xbf80_0000 => 243,
                0x4000_0000 => 244,
                0xc000_0000 => 245,
                0x4080_0000 => 246,
                0xc080_0000 => 247,
                0x3e22_f983 => 248,
                _ => return Err(EncodeError::UnsupportedInlineFloat(bits)),
            };
            Ok((code, None))
        }
        ScalarSource::Literal(n) => Ok((255, Some(n))),
        ScalarSource::Exec => Ok((126, None)),
        ScalarSource::Vcc => Ok((106, None)),
        ScalarSource::Scc => Ok((253, None)),
    }
}

fn pair(SgprPair(n): SgprPair) -> Result<u32, EncodeError> {
    if n % 2 != 0 {
        return Err(EncodeError::MisalignedRegister(n));
    }
    reg(Sgpr(n))?;
    reg(Sgpr(n + 1))?;
    Ok(u32::from(n))
}

fn address(addr: GlobalAddress) -> Result<(u32, u32), EncodeError> {
    match addr {
        GlobalAddress::ScalarBase { base, offset } => Ok((u32::from(offset.0), pair(base)?)),
        GlobalAddress::Vector(v) => {
            if v.0 % 2 != 0 {
                return Err(EncodeError::MisalignedRegister(v.0));
            }
            Ok((u32::from(v.0), 127))
        }
    }
}

fn vector_source(src: VectorSource) -> Result<(u32, Option<u32>), EncodeError> {
    match src {
        VectorSource::Scalar(s) => source(s),
        VectorSource::Vgpr(v) => Ok((256 + u32::from(v.0), None)),
    }
}
fn carry(c: Carry) -> Result<u32, EncodeError> {
    match c {
        Carry::Vcc => Ok(106),
        Carry::Pair(p) => pair(p),
    }
}
fn uses_scalar_bus(src: VectorSource) -> bool {
    matches!(
        src,
        VectorSource::Scalar(
            ScalarSource::Sgpr(_)
                | ScalarSource::Exec
                | ScalarSource::Vcc
                | ScalarSource::Scc
                | ScalarSource::Literal(_)
        )
    )
}

/// Encode one instruction into little-endian instruction and optional literal words.
pub fn encode(inst: Inst) -> Result<Vec<u8>, EncodeError> {
    let (word, literal) = match inst {
        Inst::VectorMov { dst, src } => {
            let (s, lit) = vector_source(src)?;
            let mut out = (0x7e00_0200_u32 | (u32::from(dst.0) << 17) | s)
                .to_le_bytes()
                .to_vec();
            if let Some(n) = lit {
                out.extend(n.to_le_bytes());
            }
            return Ok(out);
        }
        Inst::VectorAlu32 {
            op,
            dst,
            src0,
            src1,
        } => {
            if matches!(op, VectorOp::AddcCoU32) && uses_scalar_bus(src0) {
                return Err(EncodeError::ConstantBusConflict);
            }
            let (s, lit) = vector_source(src0)?;
            let opcode = match op {
                VectorOp::LshlRevB32 => 0x2400_0000,
                VectorOp::LshrRevB32 => 0x2000_0000,
                VectorOp::AddCoU32 => 0x3200_0000,
                VectorOp::AddcCoU32 => 0x3800_0000,
                VectorOp::AddF32 => 0x0200_0000,
            };
            let mut out = (opcode | (u32::from(dst.0) << 17) | (u32::from(src1.0) << 9) | s)
                .to_le_bytes()
                .to_vec();
            if let Some(n) = lit {
                out.extend(n.to_le_bytes());
            }
            return Ok(out);
        }
        Inst::VectorAlu64 {
            op,
            dst,
            src0,
            src1,
        } => {
            if matches!(op, VectorOp64::AddcCoU32 { .. }) && uses_scalar_bus(src0) {
                return Err(EncodeError::ConstantBusConflict);
            }
            let (s, lit) = vector_source(src0)?;
            if lit.is_some() {
                return Err(EncodeError::LiteralNotAllowed);
            }
            let (opcode, cout, cin) = match op {
                VectorOp64::AddF32 => (0xd101_0000_u32, 0, 0),
                VectorOp64::AddCoU32 { carry_out } => (0xd119_0000, carry(carry_out)?, 0),
                VectorOp64::AddcCoU32 {
                    carry_out,
                    carry_in,
                } => (0xd11c_0000, carry(carry_out)?, carry(carry_in)?),
            };
            let first = opcode | u32::from(dst.0) | (cout << 8);
            let second = s | ((256 + u32::from(src1.0)) << 9) | (cin << 18);
            let mut out = first.to_le_bytes().to_vec();
            out.extend(second.to_le_bytes());
            return Ok(out);
        }
        Inst::ScalarLoad { dst, base, offset } => {
            if !(-1048576..=1048575).contains(&offset) {
                return Err(EncodeError::OffsetOutOfRange(offset));
            }
            let (op, d) = match dst {
                ScalarLoadDst::Dword(r) => (0, reg(r)?),
                ScalarLoadDst::Dwordx2(r) => (1, pair(r)?),
                ScalarLoadDst::Dwordx4(r) => {
                    if r.0 % 4 != 0 {
                        return Err(EncodeError::MisalignedRegister(r.0));
                    }
                    reg(Sgpr(r.0))?;
                    reg(Sgpr(r.0 + 3))?;
                    (2, u32::from(r.0))
                }
            };
            let word = 0xc002_0000 | (op << 18) | (d << 6) | (pair(base)? >> 1);
            let mut result = word.to_le_bytes().to_vec();
            result.extend(((offset as u32) & 0x1f_ffff).to_le_bytes());
            return Ok(result);
        }
        Inst::GlobalLoad {
            dst,
            address: addr,
            offset,
        }
        | Inst::GlobalStore {
            src: dst,
            address: addr,
            offset,
        } => {
            if !(-4096..=4095).contains(&offset) {
                return Err(EncodeError::OffsetOutOfRange(offset));
            }
            let (vaddr, saddr) = address(addr)?;
            let load = matches!(inst, Inst::GlobalLoad { .. });
            let word = (if load {
                0xdc50_8000_u32
            } else {
                0xdc70_8000_u32
            }) | ((offset as u32) & 0x1fff);
            let second = vaddr
                | (saddr << 16)
                | if load {
                    u32::from(dst.0) << 24
                } else {
                    u32::from(dst.0) << 8
                };
            let mut result = word.to_le_bytes().to_vec();
            result.extend(second.to_le_bytes());
            return Ok(result);
        }
        Inst::EndPgm => (0xbf81_0000, None),
        Inst::Nop(n) => (0xbf80_0000 | u32::from(n), None),
        Inst::WaitCnt(w) => {
            if w.vmcnt > 63 || w.lgkmcnt > 15 || w.expcnt > 7 {
                return Err(EncodeError::WaitCountOutOfRange);
            }
            let vm = u32::from(w.vmcnt);
            (
                0xbf8c_0000
                    | (vm & 15)
                    | ((vm & 48) << 10)
                    | (u32::from(w.expcnt) << 4)
                    | (u32::from(w.lgkmcnt) << 8),
                None,
            )
        }
        Inst::MovB32 { dst, src } => {
            let (src, lit) = source(src)?;
            (0xbe80_0000 | (reg(dst)? << 16) | src, lit)
        }
        Inst::AddU32 { dst, src0, src1 }
        | Inst::AddcU32 { dst, src0, src1 }
        | Inst::LshlB32 { dst, src0, src1 } => {
            let opcode = match inst {
                Inst::AddU32 { .. } => 0x8000_0000,
                Inst::AddcU32 { .. } => 0x8200_0000,
                _ => 0x8e00_0000,
            };
            let (a, la) = source(src0)?;
            let (b, lb) = source(src1)?;
            if la.is_some() && lb.is_some() {
                return Err(EncodeError::MultipleLiterals);
            }
            (opcode | (reg(dst)? << 16) | (b << 8) | a, la.or(lb))
        }
        Inst::MovB64 { dst, src } => {
            let (src, lit) = source(src)?;
            (0xbe80_0100 | (pair_dst(dst)? << 16) | src, lit)
        }
        Inst::AndSaveExecB64 { dst, src } => {
            let (src, lit) = source(src)?;
            (0xbe80_2400 | (pair_dst(dst)? << 16) | src, lit)
        }
        Inst::Andn2B64 { dst, src0, src1 } | Inst::OrB64 { dst, src0, src1 } => {
            let opcode = match inst {
                Inst::Andn2B64 { .. } => 0x8a80_0000,
                _ => 0x8780_0000,
            };
            let (a, la) = source(src0)?;
            let (b, lb) = source(src1)?;
            if la.is_some() && lb.is_some() {
                return Err(EncodeError::MultipleLiterals);
            }
            (opcode | (pair_dst(dst)? << 16) | (b << 8) | a, la.or(lb))
        }
        Inst::VCmp32 { op, src0, src1 } => {
            let (s, lit) = vector_source(src0)?;
            // ENC_VOPC: encoding 0x3e in [31:25], OP in [24:17]. gfx942 uses the
            // VI/CDNA3 OP map (u32 0xc8.., i32 0xc0.., f32 ordered 0x40..;
            // NeF32 is unordered neq 0x4d).
            let opcode = match op {
                VCmpOp::LtU32 => 0x7d92_0000,
                VCmpOp::EqU32 => 0x7d94_0000,
                VCmpOp::LeU32 => 0x7d96_0000,
                VCmpOp::GtU32 => 0x7d98_0000,
                VCmpOp::NeU32 => 0x7d9a_0000,
                VCmpOp::GeU32 => 0x7d9c_0000,
                VCmpOp::LtI32 => 0x7d82_0000,
                VCmpOp::EqI32 => 0x7d84_0000,
                VCmpOp::LeI32 => 0x7d86_0000,
                VCmpOp::GtI32 => 0x7d88_0000,
                VCmpOp::NeI32 => 0x7d8a_0000,
                VCmpOp::GeI32 => 0x7d8c_0000,
                VCmpOp::LtF32 => 0x7c82_0000,
                VCmpOp::EqF32 => 0x7c84_0000,
                VCmpOp::LeF32 => 0x7c86_0000,
                VCmpOp::GtF32 => 0x7c88_0000,
                VCmpOp::NeF32 => 0x7c9a_0000,
                VCmpOp::GeF32 => 0x7c8c_0000,
            };
            let mut out = (opcode | (u32::from(src1.0) << 9) | s)
                .to_le_bytes()
                .to_vec();
            if let Some(n) = lit {
                out.extend(n.to_le_bytes());
            }
            return Ok(out);
        }
        Inst::Branch { simm16 } => (0xbf82_0000 | u32::from(simm16 as u16), None),
        Inst::CBranchScc0 { simm16 } => (0xbf84_0000 | u32::from(simm16 as u16), None),
        Inst::CBranchScc1 { simm16 } => (0xbf85_0000 | u32::from(simm16 as u16), None),
        Inst::CBranchExecz { simm16 } => (0xbf88_0000 | u32::from(simm16 as u16), None),
    };
    let mut bytes = word.to_le_bytes().to_vec();
    if let Some(lit) = literal {
        bytes.extend(lit.to_le_bytes());
    }
    Ok(bytes)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BranchKind {
    Unconditional,
    Scc0,
    Scc1,
    Execz,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockItem {
    Inst(Inst),
    Branch {
        kind: BranchKind,
        target_block: usize,
    },
}

/// Encode a sequence of basic blocks, resolving PC-relative 16-bit branch
/// displacements after literal words, `s_waitcnt`, and `s_nop` insertions.
pub fn encode_blocks(blocks: &[Vec<BlockItem>]) -> Result<Vec<u8>, EncodeError> {
    let mut block_dwords = Vec::with_capacity(blocks.len());
    let mut total_dwords = 0usize;
    let mut encoded_blocks = Vec::with_capacity(blocks.len());

    for block in blocks {
        block_dwords.push(total_dwords);
        let mut items = Vec::with_capacity(block.len());
        for &item in block {
            match item {
                BlockItem::Inst(inst) => {
                    let bytes = encode(inst)?;
                    total_dwords += bytes.len() / 4;
                    items.push((None, bytes));
                }
                BlockItem::Branch { kind, target_block } => {
                    total_dwords += 1;
                    items.push((Some((kind, target_block)), Vec::new()));
                }
            }
        }
        encoded_blocks.push(items);
    }

    let mut out = Vec::with_capacity(total_dwords * 4);
    let mut cursor_dword = 0usize;
    for items in encoded_blocks {
        for (branch, bytes) in items {
            if let Some((kind, target_block)) = branch {
                let target_dword = block_dwords[target_block];
                let pc_next = cursor_dword + 1;
                let delta = target_dword as isize - pc_next as isize;
                let simm16 = i16::try_from(delta)
                    .map_err(|_| EncodeError::BranchOutOfRange(delta as i32))?;
                let inst = match kind {
                    BranchKind::Unconditional => Inst::Branch { simm16 },
                    BranchKind::Scc0 => Inst::CBranchScc0 { simm16 },
                    BranchKind::Scc1 => Inst::CBranchScc1 { simm16 },
                    BranchKind::Execz => Inst::CBranchExecz { simm16 },
                };
                out.extend(encode(inst)?);
                cursor_dword += 1;
            } else {
                cursor_dword += bytes.len() / 4;
                out.extend(bytes);
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
#[path = "encode_test.rs"]
mod tests;
