//! Native AArch64 instruction encoder, local-label patcher, and textual `.s` formatter.

use isa_macho::{Arm64RelocKind, TextReloc};
use std::collections::BTreeMap;

/// AArch64 general-purpose register number (`0..=31`; `31` is `sp` or `xzr` by context).
pub type Reg = u8;

pub const XZR: Reg = 31;
pub const SP: Reg = 31;
pub const FP: Reg = 29;
pub const LR: Reg = 30;

/// AArch64 condition codes (4-bit encoding).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Cond {
    Eq = 0b0000,
    Ne = 0b0001,
    Cs = 0b0010, // unsigned >= (HS)
    Cc = 0b0011, // unsigned < (LO)
    Mi = 0b0100, // minus / negative (ordered FP <)
    Pl = 0b0101, // plus / non-negative
    Vs = 0b0110, // signed overflow
    Vc = 0b0111, // no signed overflow
    Hi = 0b1000, // unsigned >
    Ls = 0b1001, // unsigned <= (ordered FP <=)
    Ge = 0b1010, // signed >= (ordered FP >=)
    Lt = 0b1011, // signed <
    Gt = 0b1100, // signed > (ordered FP >)
    Le = 0b1101, // signed <=
}

impl Cond {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Eq => "eq",
            Self::Ne => "ne",
            Self::Cs => "hs",
            Self::Cc => "lo",
            Self::Mi => "mi",
            Self::Pl => "pl",
            Self::Vs => "vs",
            Self::Vc => "vc",
            Self::Hi => "hi",
            Self::Ls => "ls",
            Self::Ge => "ge",
            Self::Lt => "lt",
            Self::Gt => "gt",
            Self::Le => "le",
        }
    }

    pub const fn invert(self) -> Self {
        match self {
            Self::Eq => Self::Ne,
            Self::Ne => Self::Eq,
            Self::Cs => Self::Cc,
            Self::Cc => Self::Cs,
            Self::Mi => Self::Pl,
            Self::Pl => Self::Mi,
            Self::Vs => Self::Vc,
            Self::Vc => Self::Vs,
            Self::Hi => Self::Ls,
            Self::Ls => Self::Hi,
            Self::Ge => Self::Lt,
            Self::Lt => Self::Ge,
            Self::Gt => Self::Le,
            Self::Le => Self::Gt,
        }
    }
}

/// Scalar floating-point register width (`s` = 32-bit, `d` = 64-bit).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FpWidth {
    F32,
    F64,
}

impl FpWidth {
    const fn ftype(self) -> u32 {
        match self {
            Self::F32 => 0,
            Self::F64 => 1,
        }
    }

    fn reg_name(self, r: Reg) -> String {
        match self {
            Self::F32 => format!("s{r}"),
            Self::F64 => format!("d{r}"),
        }
    }
}

/// Operand width for AArch64 integer instructions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Width {
    W32,
    X64,
}

impl Width {
    const fn sf(self) -> u32 {
        match self {
            Self::W32 => 0,
            Self::X64 => 1,
        }
    }

    fn reg_name(self, r: Reg) -> String {
        if r == 31 {
            return match self {
                Self::W32 => "wzr".to_owned(),
                Self::X64 => "xzr".to_owned(),
            };
        }
        match self {
            Self::W32 => format!("w{r}"),
            Self::X64 => format!("x{r}"),
        }
    }
}

/// Memory access byte width.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemSize {
    B1,
    B2,
    B4,
    B8,
}

/// Local branch fixup within a single function.
#[derive(Debug, Clone)]
enum LocalFixup {
    B26 {
        word_idx: usize,
        label: String,
    },
    BCond19 {
        word_idx: usize,
        cond: Cond,
        label: String,
    },
    Cbz19 {
        word_idx: usize,
        width: Width,
        rt: Reg,
        label: String,
    },
    Cbnz19 {
        word_idx: usize,
        width: Width,
        rt: Reg,
        label: String,
    },
}

/// Accumulates fixed 32-bit AArch64 machine words, textual assembly lines, local labels,
/// and external Mach-O relocations for one function.
#[derive(Debug, Default)]
pub struct Emitter {
    words: Vec<u32>,
    asm: Vec<String>,
    labels: BTreeMap<String, usize>,
    fixups: Vec<LocalFixup>,
    relocs: Vec<TextReloc>,
}

impl Emitter {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn bind_label(&mut self, label: impl Into<String>) {
        let label = label.into();
        self.asm.push(format!("{label}:"));
        self.labels.insert(label, self.words.len());
    }

    fn push(&mut self, word: u32, text: String) {
        self.words.push(word);
        self.asm.push(format!("    {text}"));
    }

    pub fn stp_pre(&mut self, rt1: Reg, rt2: Reg, rn: Reg, imm_bytes: i32) {
        debug_assert!(imm_bytes % 8 == 0);
        let imm7 = (imm_bytes / 8) as u32 & 0x7f;
        let w = 0xa980_0000
            | (imm7 << 15)
            | (u32::from(rt2) << 10)
            | (u32::from(rn) << 5)
            | u32::from(rt1);
        self.push(
            w,
            format!(
                "stp {}, {}, [{}, #{imm_bytes}]!",
                x_sp(rt1),
                x_sp(rt2),
                x_sp(rn)
            ),
        );
    }

    pub fn ldp_post(&mut self, rt1: Reg, rt2: Reg, rn: Reg, imm_bytes: i32) {
        debug_assert!(imm_bytes % 8 == 0);
        let imm7 = (imm_bytes / 8) as u32 & 0x7f;
        let w = 0xa8c0_0000
            | (imm7 << 15)
            | (u32::from(rt2) << 10)
            | (u32::from(rn) << 5)
            | u32::from(rt1);
        self.push(
            w,
            format!(
                "ldp {}, {}, [{}], #{imm_bytes}",
                x_sp(rt1),
                x_sp(rt2),
                x_sp(rn)
            ),
        );
    }

    pub fn add_imm(&mut self, rd: Reg, rn: Reg, imm12: u16) {
        debug_assert!(imm12 < 4096);
        let w = 0x9100_0000 | (u32::from(imm12) << 10) | (u32::from(rn) << 5) | u32::from(rd);
        self.push(w, format!("add {}, {}, #{imm12}", x_sp(rd), x_sp(rn)));
    }

    pub fn sub_imm(&mut self, rd: Reg, rn: Reg, imm12: u16) {
        debug_assert!(imm12 < 4096);
        let w = 0xd100_0000 | (u32::from(imm12) << 10) | (u32::from(rn) << 5) | u32::from(rd);
        self.push(w, format!("sub {}, {}, #{imm12}", x_sp(rd), x_sp(rn)));
    }

    pub fn mov_reg(&mut self, width: Width, rd: Reg, rm: Reg) {
        // `orr rd, xzr, rm`
        let w = 0x2a00_03e0 | (width.sf() << 31) | (u32::from(rm) << 16) | u32::from(rd);
        self.push(
            w,
            format!("mov {}, {}", width.reg_name(rd), width.reg_name(rm)),
        );
    }

    pub fn movz(&mut self, rd: Reg, imm16: u16, shift: u8) {
        let hw = u32::from(shift / 16) & 0x3;
        let w = 0xd280_0000 | (hw << 21) | (u32::from(imm16) << 5) | u32::from(rd);
        if shift == 0 {
            self.push(w, format!("movz x{rd}, #0x{imm16:x}"));
        } else {
            self.push(w, format!("movz x{rd}, #0x{imm16:x}, lsl #{shift}"));
        }
    }

    pub fn movk(&mut self, rd: Reg, imm16: u16, shift: u8) {
        let hw = u32::from(shift / 16) & 0x3;
        let w = 0xf280_0000 | (hw << 21) | (u32::from(imm16) << 5) | u32::from(rd);
        self.push(w, format!("movk x{rd}, #0x{imm16:x}, lsl #{shift}"));
    }

    /// Materialize any 64-bit constant into `rd`.
    pub fn mov_imm64(&mut self, rd: Reg, value: u64) {
        let mut emitted = false;
        for chunk in 0..4u8 {
            let bits = ((value >> (chunk * 16)) & 0xffff) as u16;
            if bits != 0 {
                if !emitted {
                    self.movz(rd, bits, chunk * 16);
                    emitted = true;
                } else {
                    self.movk(rd, bits, chunk * 16);
                }
            }
        }
        if !emitted {
            self.movz(rd, 0, 0);
        }
    }

    /// Add an arbitrary byte offset to `rn` (supports `rn == sp`) into `rd`, using `scratch` if >= 4096.
    pub fn add_offset(&mut self, rd: Reg, rn: Reg, offset: u32, scratch: Reg) {
        if offset < 4096 {
            self.add_imm(rd, rn, offset as u16);
        } else {
            self.mov_imm64(scratch, u64::from(offset));
            // ADD Xd, Xn|SP, Xm, UXTX #0 (extended register form supports SP)
            let w = 0x8b20_6000 | (u32::from(scratch) << 16) | (u32::from(rn) << 5) | u32::from(rd);
            self.push(w, format!("add {}, {}, x{scratch}", x_sp(rd), x_sp(rn)));
        }
    }

    pub fn sub_sp(&mut self, bytes: u32, scratch: Reg) {
        if bytes == 0 {
            return;
        }
        if bytes < 4096 {
            self.sub_imm(SP, SP, bytes as u16);
        } else {
            self.mov_imm64(scratch, u64::from(bytes));
            let w = 0xcb20_6000 | (u32::from(scratch) << 16) | (u32::from(SP) << 5) | u32::from(SP);
            self.push(w, format!("sub sp, sp, x{scratch}"));
        }
    }

    pub fn add_sp(&mut self, bytes: u32, scratch: Reg) {
        if bytes == 0 {
            return;
        }
        self.add_offset(SP, SP, bytes, scratch);
    }

    pub fn ldr_uoff(&mut self, size: MemSize, rt: Reg, rn: Reg, byte_offset: u32) {
        let (base, scale, mnem, rname) = match size {
            MemSize::B1 => (0x3940_0000u32, 1u32, "ldrb", format!("w{rt}")),
            MemSize::B2 => (0x7940_0000u32, 2u32, "ldrh", format!("w{rt}")),
            MemSize::B4 => (0xb940_0000u32, 4u32, "ldr", format!("w{rt}")),
            MemSize::B8 => (0xf940_0000u32, 8u32, "ldr", format!("x{rt}")),
        };
        debug_assert!(byte_offset % scale == 0);
        let imm12 = byte_offset / scale;
        debug_assert!(imm12 < 4096);
        let w = base | (imm12 << 10) | (u32::from(rn) << 5) | u32::from(rt);
        self.push(w, format!("{mnem} {rname}, [{}, #{byte_offset}]", x_sp(rn)));
    }

    pub fn str_uoff(&mut self, size: MemSize, rt: Reg, rn: Reg, byte_offset: u32) {
        let (base, scale, mnem, rname) = match size {
            MemSize::B1 => (0x3900_0000u32, 1u32, "strb", Width::W32.reg_name(rt)),
            MemSize::B2 => (0x7900_0000u32, 2u32, "strh", Width::W32.reg_name(rt)),
            MemSize::B4 => (0xb900_0000u32, 4u32, "str", Width::W32.reg_name(rt)),
            MemSize::B8 => (0xf900_0000u32, 8u32, "str", Width::X64.reg_name(rt)),
        };
        debug_assert!(byte_offset % scale == 0);
        let imm12 = byte_offset / scale;
        debug_assert!(imm12 < 4096);
        let w = base | (imm12 << 10) | (u32::from(rn) << 5) | u32::from(rt);
        self.push(w, format!("{mnem} {rname}, [{}, #{byte_offset}]", x_sp(rn)));
    }

    pub fn add_reg(&mut self, width: Width, rd: Reg, rn: Reg, rm: Reg) {
        let w = 0x0b00_0000
            | (width.sf() << 31)
            | (u32::from(rm) << 16)
            | (u32::from(rn) << 5)
            | u32::from(rd);
        self.push(
            w,
            format!(
                "add {}, {}, {}",
                width.reg_name(rd),
                width.reg_name(rn),
                width.reg_name(rm)
            ),
        );
    }

    pub fn adds_reg(&mut self, width: Width, rd: Reg, rn: Reg, rm: Reg) {
        let w = 0x2b00_0000
            | (width.sf() << 31)
            | (u32::from(rm) << 16)
            | (u32::from(rn) << 5)
            | u32::from(rd);
        self.push(
            w,
            format!(
                "adds {}, {}, {}",
                width.reg_name(rd),
                width.reg_name(rn),
                width.reg_name(rm)
            ),
        );
    }

    pub fn sub_reg(&mut self, width: Width, rd: Reg, rn: Reg, rm: Reg) {
        let w = 0x4b00_0000
            | (width.sf() << 31)
            | (u32::from(rm) << 16)
            | (u32::from(rn) << 5)
            | u32::from(rd);
        self.push(
            w,
            format!(
                "sub {}, {}, {}",
                width.reg_name(rd),
                width.reg_name(rn),
                width.reg_name(rm)
            ),
        );
    }

    pub fn subs_reg(&mut self, width: Width, rd: Reg, rn: Reg, rm: Reg) {
        let w = 0x6b00_0000
            | (width.sf() << 31)
            | (u32::from(rm) << 16)
            | (u32::from(rn) << 5)
            | u32::from(rd);
        self.push(
            w,
            format!(
                "subs {}, {}, {}",
                width.reg_name(rd),
                width.reg_name(rn),
                width.reg_name(rm)
            ),
        );
    }

    pub fn adc_reg(&mut self, width: Width, rd: Reg, rn: Reg, rm: Reg) {
        let w = 0x1a00_0000
            | (width.sf() << 31)
            | (u32::from(rm) << 16)
            | (u32::from(rn) << 5)
            | u32::from(rd);
        self.push(
            w,
            format!(
                "adc {}, {}, {}",
                width.reg_name(rd),
                width.reg_name(rn),
                width.reg_name(rm)
            ),
        );
    }

    pub fn adcs_reg(&mut self, width: Width, rd: Reg, rn: Reg, rm: Reg) {
        let w = 0x3a00_0000
            | (width.sf() << 31)
            | (u32::from(rm) << 16)
            | (u32::from(rn) << 5)
            | u32::from(rd);
        self.push(
            w,
            format!(
                "adcs {}, {}, {}",
                width.reg_name(rd),
                width.reg_name(rn),
                width.reg_name(rm)
            ),
        );
    }

    pub fn sbc_reg(&mut self, width: Width, rd: Reg, rn: Reg, rm: Reg) {
        let w = 0x5a00_0000
            | (width.sf() << 31)
            | (u32::from(rm) << 16)
            | (u32::from(rn) << 5)
            | u32::from(rd);
        self.push(
            w,
            format!(
                "sbc {}, {}, {}",
                width.reg_name(rd),
                width.reg_name(rn),
                width.reg_name(rm)
            ),
        );
    }

    pub fn sbcs_reg(&mut self, width: Width, rd: Reg, rn: Reg, rm: Reg) {
        let w = 0x7a00_0000
            | (width.sf() << 31)
            | (u32::from(rm) << 16)
            | (u32::from(rn) << 5)
            | u32::from(rd);
        self.push(
            w,
            format!(
                "sbcs {}, {}, {}",
                width.reg_name(rd),
                width.reg_name(rn),
                width.reg_name(rm)
            ),
        );
    }

    /// Width-parameterized `ADD Rd, Rn, #imm12{, lsl #12}` (GPRs only; `31` encodes SP here).
    pub fn add_imm_w(&mut self, width: Width, rd: Reg, rn: Reg, imm12: u16, shift12: bool) {
        debug_assert!(imm12 < 4096 && rd != 31 && rn != 31);
        let sh = u32::from(shift12);
        let w = 0x1100_0000
            | (width.sf() << 31)
            | (sh << 22)
            | (u32::from(imm12) << 10)
            | (u32::from(rn) << 5)
            | u32::from(rd);
        let suffix = if shift12 { ", lsl #12" } else { "" };
        self.push(
            w,
            format!(
                "add {}, {}, #{imm12}{suffix}",
                width.reg_name(rd),
                width.reg_name(rn)
            ),
        );
    }

    /// Width-parameterized `ADDS Rd, Rn, #imm12{, lsl #12}` (`rd == XZR` encodes `CMN`).
    pub fn adds_imm_w(&mut self, width: Width, rd: Reg, rn: Reg, imm12: u16, shift12: bool) {
        debug_assert!(imm12 < 4096 && rn != 31);
        let sh = u32::from(shift12);
        let w = 0x3100_0000
            | (width.sf() << 31)
            | (sh << 22)
            | (u32::from(imm12) << 10)
            | (u32::from(rn) << 5)
            | u32::from(rd);
        let suffix = if shift12 { ", lsl #12" } else { "" };
        self.push(
            w,
            format!(
                "adds {}, {}, #{imm12}{suffix}",
                width.reg_name(rd),
                width.reg_name(rn)
            ),
        );
    }

    /// Width-parameterized `SUB Rd, Rn, #imm12{, lsl #12}` (GPRs only; `31` encodes SP here).
    pub fn sub_imm_w(&mut self, width: Width, rd: Reg, rn: Reg, imm12: u16, shift12: bool) {
        debug_assert!(imm12 < 4096 && rd != 31 && rn != 31);
        let sh = u32::from(shift12);
        let w = 0x5100_0000
            | (width.sf() << 31)
            | (sh << 22)
            | (u32::from(imm12) << 10)
            | (u32::from(rn) << 5)
            | u32::from(rd);
        let suffix = if shift12 { ", lsl #12" } else { "" };
        self.push(
            w,
            format!(
                "sub {}, {}, #{imm12}{suffix}",
                width.reg_name(rd),
                width.reg_name(rn)
            ),
        );
    }

    /// Width-parameterized `SUBS Rd, Rn, #imm12{, lsl #12}` (`rd == XZR` encodes `CMP`).
    pub fn subs_imm_w(&mut self, width: Width, rd: Reg, rn: Reg, imm12: u16, shift12: bool) {
        debug_assert!(imm12 < 4096 && rn != 31);
        let sh = u32::from(shift12);
        let w = 0x7100_0000
            | (width.sf() << 31)
            | (sh << 22)
            | (u32::from(imm12) << 10)
            | (u32::from(rn) << 5)
            | u32::from(rd);
        let suffix = if shift12 { ", lsl #12" } else { "" };
        self.push(
            w,
            format!(
                "subs {}, {}, #{imm12}{suffix}",
                width.reg_name(rd),
                width.reg_name(rn)
            ),
        );
    }

    pub fn cmp_imm(&mut self, width: Width, rn: Reg, imm12: u16, shift12: bool) {
        self.subs_imm_w(width, XZR, rn, imm12, shift12);
    }

    pub fn nop(&mut self) {
        self.push(0xd503_201f, "nop".to_owned());
    }

    /// Pad with `nop` instructions until the current code offset is a multiple of `align_bytes`.
    pub fn align_to(&mut self, align_bytes: usize) {
        debug_assert!(align_bytes.is_power_of_two() && align_bytes >= 4);
        let align_words = align_bytes / 4;
        while self.words.len() % align_words != 0 {
            self.nop();
        }
    }

    pub fn mul_reg(&mut self, width: Width, rd: Reg, rn: Reg, rm: Reg) {
        let w = 0x1b00_7c00
            | (width.sf() << 31)
            | (u32::from(rm) << 16)
            | (u32::from(rn) << 5)
            | u32::from(rd);
        self.push(
            w,
            format!(
                "mul {}, {}, {}",
                width.reg_name(rd),
                width.reg_name(rn),
                width.reg_name(rm)
            ),
        );
    }

    pub fn smulh(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        let w = 0x9b40_7c00 | (u32::from(rm) << 16) | (u32::from(rn) << 5) | u32::from(rd);
        self.push(w, format!("smulh x{rd}, x{rn}, x{rm}"));
    }

    pub fn umulh(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        let w = 0x9bc0_7c00 | (u32::from(rm) << 16) | (u32::from(rn) << 5) | u32::from(rd);
        self.push(w, format!("umulh x{rd}, x{rn}, x{rm}"));
    }

    pub fn sdiv(&mut self, width: Width, rd: Reg, rn: Reg, rm: Reg) {
        let w = 0x1ac0_0c00
            | (width.sf() << 31)
            | (u32::from(rm) << 16)
            | (u32::from(rn) << 5)
            | u32::from(rd);
        self.push(
            w,
            format!(
                "sdiv {}, {}, {}",
                width.reg_name(rd),
                width.reg_name(rn),
                width.reg_name(rm)
            ),
        );
    }

    pub fn udiv(&mut self, width: Width, rd: Reg, rn: Reg, rm: Reg) {
        let w = 0x1ac0_0800
            | (width.sf() << 31)
            | (u32::from(rm) << 16)
            | (u32::from(rn) << 5)
            | u32::from(rd);
        self.push(
            w,
            format!(
                "udiv {}, {}, {}",
                width.reg_name(rd),
                width.reg_name(rn),
                width.reg_name(rm)
            ),
        );
    }

    pub fn msub(&mut self, width: Width, rd: Reg, rn: Reg, rm: Reg, ra: Reg) {
        let w = 0x1b00_8000
            | (width.sf() << 31)
            | (u32::from(rm) << 16)
            | (u32::from(ra) << 10)
            | (u32::from(rn) << 5)
            | u32::from(rd);
        self.push(
            w,
            format!(
                "msub {}, {}, {}, {}",
                width.reg_name(rd),
                width.reg_name(rn),
                width.reg_name(rm),
                width.reg_name(ra)
            ),
        );
    }

    pub fn and_reg(&mut self, width: Width, rd: Reg, rn: Reg, rm: Reg) {
        let w = 0x0a00_0000
            | (width.sf() << 31)
            | (u32::from(rm) << 16)
            | (u32::from(rn) << 5)
            | u32::from(rd);
        self.push(
            w,
            format!(
                "and {}, {}, {}",
                width.reg_name(rd),
                width.reg_name(rn),
                width.reg_name(rm)
            ),
        );
    }

    pub fn orr_reg(&mut self, width: Width, rd: Reg, rn: Reg, rm: Reg) {
        let w = 0x2a00_0000
            | (width.sf() << 31)
            | (u32::from(rm) << 16)
            | (u32::from(rn) << 5)
            | u32::from(rd);
        self.push(
            w,
            format!(
                "orr {}, {}, {}",
                width.reg_name(rd),
                width.reg_name(rn),
                width.reg_name(rm)
            ),
        );
    }

    pub fn eor_reg(&mut self, width: Width, rd: Reg, rn: Reg, rm: Reg) {
        let w = 0x4a00_0000
            | (width.sf() << 31)
            | (u32::from(rm) << 16)
            | (u32::from(rn) << 5)
            | u32::from(rd);
        self.push(
            w,
            format!(
                "eor {}, {}, {}",
                width.reg_name(rd),
                width.reg_name(rn),
                width.reg_name(rm)
            ),
        );
    }

    pub fn mvn_reg(&mut self, width: Width, rd: Reg, rm: Reg) {
        let w = 0x2a20_03e0 | (width.sf() << 31) | (u32::from(rm) << 16) | u32::from(rd);
        self.push(
            w,
            format!("mvn {}, {}", width.reg_name(rd), width.reg_name(rm)),
        );
    }

    pub fn lslv(&mut self, width: Width, rd: Reg, rn: Reg, rm: Reg) {
        let w = 0x1ac0_2000
            | (width.sf() << 31)
            | (u32::from(rm) << 16)
            | (u32::from(rn) << 5)
            | u32::from(rd);
        self.push(
            w,
            format!(
                "lsl {}, {}, {}",
                width.reg_name(rd),
                width.reg_name(rn),
                width.reg_name(rm)
            ),
        );
    }

    pub fn lsrv(&mut self, width: Width, rd: Reg, rn: Reg, rm: Reg) {
        let w = 0x1ac0_2400
            | (width.sf() << 31)
            | (u32::from(rm) << 16)
            | (u32::from(rn) << 5)
            | u32::from(rd);
        self.push(
            w,
            format!(
                "lsr {}, {}, {}",
                width.reg_name(rd),
                width.reg_name(rn),
                width.reg_name(rm)
            ),
        );
    }

    pub fn asrv(&mut self, width: Width, rd: Reg, rn: Reg, rm: Reg) {
        let w = 0x1ac0_2800
            | (width.sf() << 31)
            | (u32::from(rm) << 16)
            | (u32::from(rn) << 5)
            | u32::from(rd);
        self.push(
            w,
            format!(
                "asr {}, {}, {}",
                width.reg_name(rd),
                width.reg_name(rn),
                width.reg_name(rm)
            ),
        );
    }

    pub fn rorv(&mut self, width: Width, rd: Reg, rn: Reg, rm: Reg) {
        let w = 0x1ac0_2c00
            | (width.sf() << 31)
            | (u32::from(rm) << 16)
            | (u32::from(rn) << 5)
            | u32::from(rd);
        self.push(
            w,
            format!(
                "ror {}, {}, {}",
                width.reg_name(rd),
                width.reg_name(rn),
                width.reg_name(rm)
            ),
        );
    }

    pub fn asr_imm64(&mut self, rd: Reg, rn: Reg, shift: u8) {
        debug_assert!(shift < 64);
        // SBFM Xd, Xn, #shift, #63
        let w = 0x9340_fc00 | (u32::from(shift) << 16) | (u32::from(rn) << 5) | u32::from(rd);
        self.push(w, format!("asr x{rd}, x{rn}, #{shift}"));
    }

    pub fn lsr_imm64(&mut self, rd: Reg, rn: Reg, shift: u8) {
        debug_assert!(shift < 64);
        // UBFM Xd, Xn, #shift, #63
        let w = 0xd340_fc00 | (u32::from(shift) << 16) | (u32::from(rn) << 5) | u32::from(rd);
        self.push(w, format!("lsr x{rd}, x{rn}, #{shift}"));
    }

    pub fn lsl_imm64(&mut self, rd: Reg, rn: Reg, shift: u8) {
        debug_assert!(shift < 64);
        if shift == 0 {
            if rd != rn {
                self.mov_reg(Width::X64, rd, rn);
            }
            return;
        }
        let immr = u32::from(64 - shift);
        let imms = u32::from(63 - shift);
        // UBFM Xd, Xn, #immr, #imms
        let w = 0xd340_0000 | (immr << 16) | (imms << 10) | (u32::from(rn) << 5) | u32::from(rd);
        self.push(w, format!("lsl x{rd}, x{rn}, #{shift}"));
    }

    pub fn cmp_reg(&mut self, width: Width, rn: Reg, rm: Reg) {
        self.subs_reg(width, XZR, rn, rm);
    }

    pub fn cset(&mut self, rd: Reg, cond: Cond) {
        let inv = (cond as u32) ^ 1;
        let w = 0x1a9f_07e0 | (inv << 12) | u32::from(rd);
        self.push(w, format!("cset w{rd}, {}", cond.name()));
    }

    pub fn csel(&mut self, width: Width, rd: Reg, rn: Reg, rm: Reg, cond: Cond) {
        let w = 0x1a80_0000
            | (width.sf() << 31)
            | (u32::from(rm) << 16)
            | ((cond as u32) << 12)
            | (u32::from(rn) << 5)
            | u32::from(rd);
        self.push(
            w,
            format!(
                "csel {}, {}, {}, {}",
                width.reg_name(rd),
                width.reg_name(rn),
                width.reg_name(rm),
                cond.name()
            ),
        );
    }

    pub fn sxtb(&mut self, rd: Reg, rn: Reg) {
        let w = 0x9340_1c00 | (u32::from(rn) << 5) | u32::from(rd);
        self.push(w, format!("sxtb x{rd}, w{rn}"));
    }

    pub fn sxth(&mut self, rd: Reg, rn: Reg) {
        let w = 0x9340_3c00 | (u32::from(rn) << 5) | u32::from(rd);
        self.push(w, format!("sxth x{rd}, w{rn}"));
    }

    pub fn sxtw(&mut self, rd: Reg, rn: Reg) {
        let w = 0x9340_7c00 | (u32::from(rn) << 5) | u32::from(rd);
        self.push(w, format!("sxtw x{rd}, w{rn}"));
    }

    pub fn uxtb(&mut self, rd: Reg, rn: Reg) {
        let w = 0x5300_1c00 | (u32::from(rn) << 5) | u32::from(rd);
        self.push(w, format!("uxtb w{rd}, w{rn}"));
    }

    pub fn uxth(&mut self, rd: Reg, rn: Reg) {
        let w = 0x5300_3c00 | (u32::from(rn) << 5) | u32::from(rd);
        self.push(w, format!("uxth w{rd}, w{rn}"));
    }

    pub fn b_label(&mut self, label: impl Into<String>) {
        let label = label.into();
        let word_idx = self.words.len();
        self.push(0x1400_0000, format!("b {label}"));
        self.fixups.push(LocalFixup::B26 { word_idx, label });
    }

    pub fn b_cond_label(&mut self, cond: Cond, label: impl Into<String>) {
        let label = label.into();
        let word_idx = self.words.len();
        self.push(
            0x5400_0000 | (cond as u32),
            format!("b.{} {label}", cond.name()),
        );
        self.fixups.push(LocalFixup::BCond19 {
            word_idx,
            cond,
            label,
        });
    }

    pub fn cbz_label(&mut self, width: Width, rt: Reg, label: impl Into<String>) {
        let label = label.into();
        let word_idx = self.words.len();
        self.push(
            0x3400_0000 | (width.sf() << 31) | u32::from(rt),
            format!("cbz {}, {label}", width.reg_name(rt)),
        );
        self.fixups.push(LocalFixup::Cbz19 {
            word_idx,
            width,
            rt,
            label,
        });
    }

    pub fn cbnz_label(&mut self, width: Width, rt: Reg, label: impl Into<String>) {
        let label = label.into();
        let word_idx = self.words.len();
        self.push(
            0x3500_0000 | (width.sf() << 31) | u32::from(rt),
            format!("cbnz {}, {label}", width.reg_name(rt)),
        );
        self.fixups.push(LocalFixup::Cbnz19 {
            word_idx,
            width,
            rt,
            label,
        });
    }

    pub fn bl_symbol(&mut self, symbol: impl Into<String>) {
        let symbol = symbol.into();
        let offset = (self.words.len() * 4) as u32;
        self.push(0x9400_0000, format!("bl {symbol}"));
        self.relocs.push(TextReloc {
            offset,
            symbol,
            kind: Arm64RelocKind::Branch26,
        });
    }

    pub fn blr(&mut self, rn: Reg) {
        let w = 0xd63f_0000 | (u32::from(rn) << 5);
        self.push(w, format!("blr x{rn}"));
    }

    pub fn dmb_ish(&mut self) {
        self.push(0xd503_3bbf, "dmb ish".to_owned());
    }

    pub fn ldrb_post1(&mut self, rt: Reg, rn: Reg) {
        let w = 0x3840_1400 | (u32::from(rn) << 5) | u32::from(rt);
        self.push(w, format!("ldrb w{rt}, [x{rn}], #1"));
    }

    pub fn strb_post1(&mut self, rt: Reg, rn: Reg) {
        let w = 0x3800_1400 | (u32::from(rn) << 5) | u32::from(rt);
        self.push(w, format!("strb {}, [x{rn}], #1", Width::W32.reg_name(rt)));
    }

    // --- Scalar Floating-Point (ARMv8-A) ---

    pub fn fmov_from_gpr(&mut self, fp: FpWidth, fd: Reg, rn: Reg) {
        let (base, gpr) = match fp {
            FpWidth::F32 => (0x1e27_0000u32, Width::W32.reg_name(rn)),
            FpWidth::F64 => (0x9e67_0000u32, Width::X64.reg_name(rn)),
        };
        let w = base | (u32::from(rn) << 5) | u32::from(fd);
        self.push(w, format!("fmov {}, {gpr}", fp.reg_name(fd)));
    }

    pub fn fmov_to_gpr(&mut self, fp: FpWidth, rd: Reg, fn_reg: Reg) {
        let (base, gpr) = match fp {
            FpWidth::F32 => (0x1e26_0000u32, Width::W32.reg_name(rd)),
            FpWidth::F64 => (0x9e66_0000u32, Width::X64.reg_name(rd)),
        };
        let w = base | (u32::from(fn_reg) << 5) | u32::from(rd);
        self.push(w, format!("fmov {gpr}, {}", fp.reg_name(fn_reg)));
    }

    pub fn fadd(&mut self, fp: FpWidth, fd: Reg, fn_reg: Reg, fm: Reg) {
        let w = 0x1e20_2800
            | (fp.ftype() << 22)
            | (u32::from(fm) << 16)
            | (u32::from(fn_reg) << 5)
            | u32::from(fd);
        self.push(
            w,
            format!(
                "fadd {}, {}, {}",
                fp.reg_name(fd),
                fp.reg_name(fn_reg),
                fp.reg_name(fm)
            ),
        );
    }

    pub fn fsub(&mut self, fp: FpWidth, fd: Reg, fn_reg: Reg, fm: Reg) {
        let w = 0x1e20_3800
            | (fp.ftype() << 22)
            | (u32::from(fm) << 16)
            | (u32::from(fn_reg) << 5)
            | u32::from(fd);
        self.push(
            w,
            format!(
                "fsub {}, {}, {}",
                fp.reg_name(fd),
                fp.reg_name(fn_reg),
                fp.reg_name(fm)
            ),
        );
    }

    pub fn fmul(&mut self, fp: FpWidth, fd: Reg, fn_reg: Reg, fm: Reg) {
        let w = 0x1e20_0800
            | (fp.ftype() << 22)
            | (u32::from(fm) << 16)
            | (u32::from(fn_reg) << 5)
            | u32::from(fd);
        self.push(
            w,
            format!(
                "fmul {}, {}, {}",
                fp.reg_name(fd),
                fp.reg_name(fn_reg),
                fp.reg_name(fm)
            ),
        );
    }

    pub fn fdiv(&mut self, fp: FpWidth, fd: Reg, fn_reg: Reg, fm: Reg) {
        let w = 0x1e20_1800
            | (fp.ftype() << 22)
            | (u32::from(fm) << 16)
            | (u32::from(fn_reg) << 5)
            | u32::from(fd);
        self.push(
            w,
            format!(
                "fdiv {}, {}, {}",
                fp.reg_name(fd),
                fp.reg_name(fn_reg),
                fp.reg_name(fm)
            ),
        );
    }

    pub fn fcmp(&mut self, fp: FpWidth, fn_reg: Reg, fm: Reg) {
        let w = 0x1e20_2000 | (fp.ftype() << 22) | (u32::from(fm) << 16) | (u32::from(fn_reg) << 5);
        self.push(
            w,
            format!("fcmp {}, {}", fp.reg_name(fn_reg), fp.reg_name(fm)),
        );
    }

    pub fn fcsel(&mut self, fp: FpWidth, fd: Reg, fn_reg: Reg, fm: Reg, cond: Cond) {
        let w = 0x1e20_0c00
            | (fp.ftype() << 22)
            | (u32::from(fm) << 16)
            | ((cond as u32) << 12)
            | (u32::from(fn_reg) << 5)
            | u32::from(fd);
        self.push(
            w,
            format!(
                "fcsel {}, {}, {}, {}",
                fp.reg_name(fd),
                fp.reg_name(fn_reg),
                fp.reg_name(fm),
                cond.name()
            ),
        );
    }

    /// Promote `f32` (`Sn`) -> `f64` (`Dd`).
    pub fn fcvt_s_to_d(&mut self, dd: Reg, sn: Reg) {
        let w = 0x1e22_c000 | (u32::from(sn) << 5) | u32::from(dd);
        self.push(w, format!("fcvt d{dd}, s{sn}"));
    }

    /// Demote `f64` (`Dn`) -> `f32` (`Sd`).
    pub fn fcvt_d_to_s(&mut self, sd: Reg, dn: Reg) {
        let w = 0x1e62_4000 | (u32::from(dn) << 5) | u32::from(sd);
        self.push(w, format!("fcvt s{sd}, d{dn}"));
    }

    /// Round to integral floating-point: nearest ties-to-even (`frintn`).
    pub fn frintn(&mut self, fp: FpWidth, fd: Reg, fn_reg: Reg) {
        let w = 0x1e24_4000 | (fp.ftype() << 22) | (u32::from(fn_reg) << 5) | u32::from(fd);
        self.push(
            w,
            format!("frintn {}, {}", fp.reg_name(fd), fp.reg_name(fn_reg)),
        );
    }

    /// Round to integral floating-point: toward +Inf (`frintp` / ceil).
    pub fn frintp(&mut self, fp: FpWidth, fd: Reg, fn_reg: Reg) {
        let w = 0x1e24_c000 | (fp.ftype() << 22) | (u32::from(fn_reg) << 5) | u32::from(fd);
        self.push(
            w,
            format!("frintp {}, {}", fp.reg_name(fd), fp.reg_name(fn_reg)),
        );
    }

    /// Round to integral floating-point: toward -Inf (`frintm` / floor).
    pub fn frintm(&mut self, fp: FpWidth, fd: Reg, fn_reg: Reg) {
        let w = 0x1e25_4000 | (fp.ftype() << 22) | (u32::from(fn_reg) << 5) | u32::from(fd);
        self.push(
            w,
            format!("frintm {}, {}", fp.reg_name(fd), fp.reg_name(fn_reg)),
        );
    }

    /// Round to integral floating-point: toward zero (`frintz` / trunc).
    pub fn frintz(&mut self, fp: FpWidth, fd: Reg, fn_reg: Reg) {
        let w = 0x1e25_c000 | (fp.ftype() << 22) | (u32::from(fn_reg) << 5) | u32::from(fd);
        self.push(
            w,
            format!("frintz {}, {}", fp.reg_name(fd), fp.reg_name(fn_reg)),
        );
    }

    pub fn scvtf(&mut self, fp: FpWidth, int_w: Width, fd: Reg, rn: Reg) {
        let w = 0x1e22_0000
            | (int_w.sf() << 31)
            | (fp.ftype() << 22)
            | (u32::from(rn) << 5)
            | u32::from(fd);
        self.push(
            w,
            format!("scvtf {}, {}", fp.reg_name(fd), int_w.reg_name(rn)),
        );
    }

    pub fn ucvtf(&mut self, fp: FpWidth, int_w: Width, fd: Reg, rn: Reg) {
        let w = 0x1e23_0000
            | (int_w.sf() << 31)
            | (fp.ftype() << 22)
            | (u32::from(rn) << 5)
            | u32::from(fd);
        self.push(
            w,
            format!("ucvtf {}, {}", fp.reg_name(fd), int_w.reg_name(rn)),
        );
    }

    pub fn fcvtzs(&mut self, int_w: Width, fp: FpWidth, rd: Reg, fn_reg: Reg) {
        let w = 0x1e38_0000
            | (int_w.sf() << 31)
            | (fp.ftype() << 22)
            | (u32::from(fn_reg) << 5)
            | u32::from(rd);
        self.push(
            w,
            format!("fcvtzs {}, {}", int_w.reg_name(rd), fp.reg_name(fn_reg)),
        );
    }

    pub fn fcvtzu(&mut self, int_w: Width, fp: FpWidth, rd: Reg, fn_reg: Reg) {
        let w = 0x1e39_0000
            | (int_w.sf() << 31)
            | (fp.ftype() << 22)
            | (u32::from(fn_reg) << 5)
            | u32::from(rd);
        self.push(
            w,
            format!("fcvtzu {}, {}", int_w.reg_name(rd), fp.reg_name(fn_reg)),
        );
    }

    /// Fused multiply-add: `fd = (fn_reg * fm) + fa` (single IEEE-754 rounding).
    pub fn fmadd(&mut self, fp: FpWidth, fd: Reg, fn_reg: Reg, fm: Reg, fa: Reg) {
        let w = 0x1f00_0000
            | (fp.ftype() << 22)
            | (u32::from(fm) << 16)
            | (u32::from(fa) << 10)
            | (u32::from(fn_reg) << 5)
            | u32::from(fd);
        self.push(
            w,
            format!(
                "fmadd {}, {}, {}, {}",
                fp.reg_name(fd),
                fp.reg_name(fn_reg),
                fp.reg_name(fm),
                fp.reg_name(fa)
            ),
        );
    }

    // --- Atomic Memory Operations (ARMv8.0 LDAR/STLR + ARMv8.1 LSE LDADD/SWP/CAS) ---

    fn atomic_size_bits(size: MemSize) -> (u32, &'static str, Width) {
        match size {
            MemSize::B1 => (0, "b", Width::W32),
            MemSize::B2 => (1, "h", Width::W32),
            MemSize::B4 => (2, "", Width::W32),
            MemSize::B8 => (3, "", Width::X64),
        }
    }

    /// Load-acquire (`LDARB`/`LDARH`/`LDAR`).
    pub fn ldar(&mut self, size: MemSize, rt: Reg, rn: Reg) {
        let (sz, suf, w_ty) = Self::atomic_size_bits(size);
        let w = (sz << 30) | 0x08df_fc00 | (u32::from(rn) << 5) | u32::from(rt);
        self.push(w, format!("ldar{suf} {}, [x{rn}]", w_ty.reg_name(rt)));
    }

    /// Store-release (`STLRB`/`STLRH`/`STLR`).
    pub fn stlr(&mut self, size: MemSize, rt: Reg, rn: Reg) {
        let (sz, suf, w_ty) = Self::atomic_size_bits(size);
        let w = (sz << 30) | 0x089f_fc00 | (u32::from(rn) << 5) | u32::from(rt);
        self.push(w, format!("stlr{suf} {}, [x{rn}]", w_ty.reg_name(rt)));
    }

    /// ARMv8.1 LSE atomic add returning old value (`LDADD{,A,L,AL}{B,H,,}`).
    pub fn ldadd(&mut self, size: MemSize, acq: bool, rel: bool, rs: Reg, rt: Reg, rn: Reg) {
        let (sz, suf, w_ty) = Self::atomic_size_bits(size);
        let a = u32::from(acq) << 23;
        let r = u32::from(rel) << 22;
        let w = (sz << 30)
            | 0x3820_0000
            | a
            | r
            | (u32::from(rs) << 16)
            | (u32::from(rn) << 5)
            | u32::from(rt);
        let ord = match (acq, rel) {
            (false, false) => "",
            (true, false) => "a",
            (false, true) => "l",
            (true, true) => "al",
        };
        self.push(
            w,
            format!(
                "ldadd{ord}{suf} {}, {}, [x{rn}]",
                w_ty.reg_name(rs),
                w_ty.reg_name(rt)
            ),
        );
    }

    /// ARMv8.1 LSE atomic exchange returning old value (`SWP{,A,L,AL}{B,H,,}`).
    pub fn swp(&mut self, size: MemSize, acq: bool, rel: bool, rs: Reg, rt: Reg, rn: Reg) {
        let (sz, suf, w_ty) = Self::atomic_size_bits(size);
        let a = u32::from(acq) << 23;
        let r = u32::from(rel) << 22;
        let w = (sz << 30)
            | 0x3820_8000
            | a
            | r
            | (u32::from(rs) << 16)
            | (u32::from(rn) << 5)
            | u32::from(rt);
        let ord = match (acq, rel) {
            (false, false) => "",
            (true, false) => "a",
            (false, true) => "l",
            (true, true) => "al",
        };
        self.push(
            w,
            format!(
                "swp{ord}{suf} {}, {}, [x{rn}]",
                w_ty.reg_name(rs),
                w_ty.reg_name(rt)
            ),
        );
    }

    /// ARMv8.1 LSE compare-and-swap (`CAS{,A,L,AL}{B,H,,}`).
    /// Compares `[rn]` against `rs`; if equal writes `rt`; always writes old memory value to `rs`.
    pub fn cas(&mut self, size: MemSize, acq: bool, rel: bool, rs: Reg, rt: Reg, rn: Reg) {
        let (sz, suf, w_ty) = Self::atomic_size_bits(size);
        let l = u32::from(acq) << 22;
        let o0 = u32::from(rel) << 15;
        let w = (sz << 30)
            | 0x08a0_7c00
            | l
            | o0
            | (u32::from(rs) << 16)
            | (u32::from(rn) << 5)
            | u32::from(rt);
        let ord = match (acq, rel) {
            (false, false) => "",
            (true, false) => "a",
            (false, true) => "l",
            (true, true) => "al",
        };
        self.push(
            w,
            format!(
                "cas{ord}{suf} {}, {}, [x{rn}]",
                w_ty.reg_name(rs),
                w_ty.reg_name(rt)
            ),
        );
    }

    // --- 128-bit NEON (`v128`) Loads, Stores & Moves ---

    /// `LDR Qt, [Xn|SP, #byte_offset]` (`byte_offset` must be a multiple of 16 and `< 65536`).
    pub fn ldr_q_uoff(&mut self, qt: Reg, rn: Reg, byte_offset: u32) {
        debug_assert!(byte_offset % 16 == 0 && byte_offset / 16 < 4096);
        let imm12 = byte_offset / 16;
        let w = 0x3dc0_0000 | (imm12 << 10) | (u32::from(rn) << 5) | u32::from(qt);
        let base = if rn == SP {
            "sp".to_owned()
        } else {
            format!("x{rn}")
        };
        if byte_offset == 0 {
            self.push(w, format!("ldr q{qt}, [{base}]"));
        } else {
            self.push(w, format!("ldr q{qt}, [{base}, #{byte_offset}]"));
        }
    }

    /// `STR Qt, [Xn|SP, #byte_offset]` (`byte_offset` must be a multiple of 16 and `< 65536`).
    pub fn str_q_uoff(&mut self, qt: Reg, rn: Reg, byte_offset: u32) {
        debug_assert!(byte_offset % 16 == 0 && byte_offset / 16 < 4096);
        let imm12 = byte_offset / 16;
        let w = 0x3d80_0000 | (imm12 << 10) | (u32::from(rn) << 5) | u32::from(qt);
        let base = if rn == SP {
            "sp".to_owned()
        } else {
            format!("x{rn}")
        };
        if byte_offset == 0 {
            self.push(w, format!("str q{qt}, [{base}]"));
        } else {
            self.push(w, format!("str q{qt}, [{base}, #{byte_offset}]"));
        }
    }

    /// `MOV Vd.16B, Vn.16B` (encoded as `ORR Vd.16B, Vn.16B, Vn.16B`).
    pub fn mov_v16b(&mut self, vd: Reg, vn: Reg) {
        let w = 0x4ea0_1c00 | (u32::from(vn) << 16) | (u32::from(vn) << 5) | u32::from(vd);
        self.push(w, format!("mov v{vd}.16b, v{vn}.16b"));
    }

    pub fn adrp_add_symbol(&mut self, rd: Reg, symbol: impl Into<String>) {
        let symbol = symbol.into();
        let adrp_off = (self.words.len() * 4) as u32;
        self.push(
            0x9000_0000 | u32::from(rd),
            format!("adrp x{rd}, {symbol}@PAGE"),
        );
        self.relocs.push(TextReloc {
            offset: adrp_off,
            symbol: symbol.clone(),
            kind: Arm64RelocKind::Page21,
        });
        let add_off = (self.words.len() * 4) as u32;
        self.push(
            0x9100_0000 | (u32::from(rd) << 5) | u32::from(rd),
            format!("add x{rd}, x{rd}, {symbol}@PAGEOFF"),
        );
        self.relocs.push(TextReloc {
            offset: add_off,
            symbol,
            kind: Arm64RelocKind::PageOff12,
        });
    }

    pub fn ret(&mut self) {
        self.push(0xd65f_03c0, "ret".to_owned());
    }

    pub fn brk(&mut self, imm16: u16) {
        let w = 0xd420_0000 | (u32::from(imm16) << 5);
        self.push(w, format!("brk #0x{imm16:x}"));
    }

    /// Resolve local branch labels and return `(machine_bytes, relocs, asm_text)`.
    pub fn finish(
        mut self,
        base_text_offset: u32,
    ) -> Result<(Vec<u8>, Vec<TextReloc>, String), String> {
        for fixup in self.fixups {
            match fixup {
                LocalFixup::B26 { word_idx, label } => {
                    let target = *self
                        .labels
                        .get(&label)
                        .ok_or_else(|| format!("unresolved branch label `{label}`"))?;
                    let delta = (target as isize) - (word_idx as isize);
                    let imm26 = (delta as i32) as u32 & 0x03ff_ffff;
                    self.words[word_idx] = 0x1400_0000 | imm26;
                }
                LocalFixup::BCond19 {
                    word_idx,
                    cond,
                    label,
                } => {
                    let target = *self
                        .labels
                        .get(&label)
                        .ok_or_else(|| format!("unresolved branch label `{label}`"))?;
                    let delta = (target as isize) - (word_idx as isize);
                    let imm19 = ((delta as i32) as u32 & 0x7_ffff) << 5;
                    self.words[word_idx] = 0x5400_0000 | imm19 | (cond as u32);
                }
                LocalFixup::Cbz19 {
                    word_idx,
                    width,
                    rt,
                    label,
                } => {
                    let target = *self
                        .labels
                        .get(&label)
                        .ok_or_else(|| format!("unresolved branch label `{label}`"))?;
                    let delta = (target as isize) - (word_idx as isize);
                    let imm19 = ((delta as i32) as u32 & 0x7_ffff) << 5;
                    self.words[word_idx] = 0x3400_0000 | (width.sf() << 31) | imm19 | u32::from(rt);
                }
                LocalFixup::Cbnz19 {
                    word_idx,
                    width,
                    rt,
                    label,
                } => {
                    let target = *self
                        .labels
                        .get(&label)
                        .ok_or_else(|| format!("unresolved branch label `{label}`"))?;
                    let delta = (target as isize) - (word_idx as isize);
                    let imm19 = ((delta as i32) as u32 & 0x7_ffff) << 5;
                    self.words[word_idx] = 0x3500_0000 | (width.sf() << 31) | imm19 | u32::from(rt);
                }
            }
        }

        let mut bytes = Vec::with_capacity(self.words.len() * 4);
        for word in &self.words {
            bytes.extend_from_slice(&word.to_le_bytes());
        }
        for reloc in &mut self.relocs {
            reloc.offset += base_text_offset;
        }
        Ok((bytes, self.relocs, self.asm.join("\n")))
    }
}

fn x_sp(r: Reg) -> String {
    if r == SP {
        "sp".to_owned()
    } else {
        format!("x{r}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn words_of(e: Emitter) -> Vec<u32> {
        let (bytes, _, _) = e.finish(0).expect("finish");
        bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect()
    }

    #[test]
    fn golden_armv8_machine_words() {
        let mut e = Emitter::new();
        e.stp_pre(FP, LR, SP, -16);
        e.add_imm(FP, SP, 0);
        e.ldp_post(FP, LR, SP, 16);
        e.ret();
        e.blr(16);
        e.dmb_ish();
        e.fadd(FpWidth::F64, 0, 1, 2);
        e.fcmp(FpWidth::F64, 0, 1);
        e.frintn(FpWidth::F64, 0, 1);
        e.fcvtzs(Width::X64, FpWidth::F64, 0, 1);
        e.add_imm_w(Width::W32, 0, 1, 4, false);
        e.add_imm_w(Width::X64, 0, 1, 1, true);
        e.adds_imm_w(Width::W32, 0, 1, 4, false);
        e.sub_imm_w(Width::W32, 0, 1, 4, false);
        e.cmp_imm(Width::W32, 1, 4, false);
        e.nop();

        assert_eq!(
            words_of(e),
            vec![
                0xa9bf_7bfd, // stp x29, x30, [sp, #-16]!
                0x9100_03fd, // mov x29, sp
                0xa8c1_7bfd, // ldp x29, x30, [sp], #16
                0xd65f_03c0, // ret
                0xd63f_0200, // blr x16
                0xd503_3bbf, // dmb ish
                0x1e62_2820, // fadd d0, d1, d2
                0x1e61_2000, // fcmp d0, d1
                0x1e64_4020, // frintn d0, d1
                0x9e78_0020, // fcvtzs x0, d1
                0x1100_1020, // add w0, w1, #4
                0x9140_0420, // add x0, x1, #1, lsl #12
                0x3100_1020, // adds w0, w1, #4
                0x5100_1020, // sub w0, w1, #4
                0x7100_103f, // cmp w1, #4
                0xd503_201f, // nop
            ]
        );
    }
}
