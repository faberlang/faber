//! Direct x86-64 machine-code encoder + textual Intel `.s` debug printer.

use isa_elf::{TextReloc, X86_64RelocKind};
use std::collections::BTreeMap;

/// x86-64 general-purpose register number (`0..=15`).
pub type Reg = u8;

/// x86-64 XMM register number (`0..=15`).
pub type Xmm = u8;

pub const RAX: Reg = 0;
pub const RCX: Reg = 1;
pub const RDX: Reg = 2;
pub const RBX: Reg = 3;
pub const RSP: Reg = 4;
pub const RBP: Reg = 5;
pub const RSI: Reg = 6;
pub const RDI: Reg = 7;
pub const R8: Reg = 8;
pub const R9: Reg = 9;
pub const R10: Reg = 10;
pub const R11: Reg = 11;
pub const R12: Reg = 12;
pub const R13: Reg = 13;
pub const R14: Reg = 14;
pub const R15: Reg = 15;

/// SysV AMD64 integer argument registers (in order).
pub const SYSV_GPR_ARGS: [Reg; 6] = [RDI, RSI, RDX, RCX, R8, R9];
/// SysV AMD64 / FaberFast integer return registers (in order).
pub const SYSV_GPR_RETS: [Reg; 2] = [RAX, RDX];

/// Register width for integer instructions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Width {
    W32,
    W64,
}

/// Scalar floating-point width.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FpWidth {
    F32,
    F64,
}

/// Memory access size.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemSize {
    B1,
    B2,
    B4,
    B8,
}

/// x86-64 condition codes (`0x0..=0xF`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Cond {
    O = 0x0,
    No = 0x1,
    B = 0x2,  // unsigned < / CF=1 (also C)
    Ae = 0x3, // unsigned >= / CF=0 (also NC)
    E = 0x4,  // == / ZF=1
    Ne = 0x5, // != / ZF=0
    Be = 0x6, // unsigned <= / CF=1 || ZF=1
    A = 0x7,  // unsigned > / CF=0 && ZF=0
    S = 0x8,  // SF=1
    Ns = 0x9, // SF=0
    P = 0xA,  // PF=1 (parity / unordered)
    Np = 0xB, // PF=0 (no parity / ordered)
    L = 0xC,  // signed <
    Ge = 0xD, // signed >=
    Le = 0xE, // signed <=
    G = 0xF,  // signed >
}

impl Cond {
    pub const fn invert(self) -> Self {
        match self {
            Self::O => Self::No,
            Self::No => Self::O,
            Self::B => Self::Ae,
            Self::Ae => Self::B,
            Self::E => Self::Ne,
            Self::Ne => Self::E,
            Self::Be => Self::A,
            Self::A => Self::Be,
            Self::S => Self::Ns,
            Self::Ns => Self::S,
            Self::P => Self::Np,
            Self::Np => Self::P,
            Self::L => Self::Ge,
            Self::Ge => Self::L,
            Self::Le => Self::G,
            Self::G => Self::Le,
        }
    }

    pub const fn asm_suffix(self) -> &'static str {
        match self {
            Self::O => "o",
            Self::No => "no",
            Self::B => "b",
            Self::Ae => "ae",
            Self::E => "e",
            Self::Ne => "ne",
            Self::Be => "be",
            Self::A => "a",
            Self::S => "s",
            Self::Ns => "ns",
            Self::P => "p",
            Self::Np => "np",
            Self::L => "l",
            Self::Ge => "ge",
            Self::Le => "le",
            Self::G => "g",
        }
    }
}

/// SSE4.1 `ROUNDSD` rounding mode immediates (with `0x08` to suppress precision exception).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum RoundImm {
    NearestEven = 0x08,
    Floor = 0x09,
    Ceil = 0x0A,
    Trunc = 0x0B,
}

struct BranchFixup {
    /// Byte offset inside `bytes` of the 4-byte `rel32` immediate.
    patch_offset: usize,
    target_label: String,
}

/// Direct x86-64 binary instruction emitter + Intel-syntax `.s` debug printer.
#[derive(Default)]
pub struct Emitter {
    bytes: Vec<u8>,
    asm: Vec<String>,
    labels: BTreeMap<String, usize>,
    fixups: Vec<BranchFixup>,
    relocs: Vec<TextReloc>,
}

impl Emitter {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn bind_label(&mut self, name: impl Into<String>) {
        let name = name.into();
        let off = self.bytes.len();
        self.labels.insert(name.clone(), off);
        self.asm.push(format!("{name}:"));
    }

    // ---- Prefix & ModRM helpers ----

    fn emit_rex(&mut self, w: bool, r: Reg, x: Reg, b: Reg, force: bool) {
        let rex = 0x40
            | (u8::from(w) << 3)
            | (((r >> 3) & 1) << 2)
            | (((x >> 3) & 1) << 1)
            | ((b >> 3) & 1);
        if rex != 0x40 || force {
            self.bytes.push(rex);
        }
    }

    fn emit_modrm_reg(&mut self, reg: Reg, rm: Reg) {
        self.bytes.push(0xC0 | ((reg & 7) << 3) | (rm & 7));
    }

    fn emit_modrm_mem(&mut self, reg: Reg, base: Reg, disp: i32) {
        let r_field = (reg & 7) << 3;
        let b_low = base & 7;
        if disp == 0 && b_low != 5 {
            self.bytes.push(r_field | b_low);
            if b_low == 4 {
                self.bytes.push(0x24); // SIB: scale=0, index=none(4), base=4
            }
        } else if (i32::from(i8::MIN)..=i32::from(i8::MAX)).contains(&disp) {
            self.bytes.push(0x40 | r_field | b_low);
            if b_low == 4 {
                self.bytes.push(0x24);
            }
            self.bytes.push((disp as i8) as u8);
        } else {
            self.bytes.push(0x80 | r_field | b_low);
            if b_low == 4 {
                self.bytes.push(0x24);
            }
            self.bytes.extend_from_slice(&disp.to_le_bytes());
        }
    }

    // ---- Stack & Frame ----

    pub fn push(&mut self, r: Reg) {
        self.emit_rex(false, 0, 0, r, false);
        self.bytes.push(0x50 + (r & 7));
        self.asm.push(format!("    push {}", reg64_name(r)));
    }

    pub fn pop(&mut self, r: Reg) {
        self.emit_rex(false, 0, 0, r, false);
        self.bytes.push(0x58 + (r & 7));
        self.asm.push(format!("    pop {}", reg64_name(r)));
    }

    pub fn sub_rsp_imm(&mut self, bytes: u32) {
        if bytes == 0 {
            return;
        }
        if bytes <= 127 {
            self.emit_rex(true, 0, 0, RSP, false);
            self.bytes.push(0x83);
            self.emit_modrm_reg(5, RSP);
            self.bytes.push(bytes as u8);
        } else {
            self.emit_rex(true, 0, 0, RSP, false);
            self.bytes.push(0x81);
            self.emit_modrm_reg(5, RSP);
            self.bytes.extend_from_slice(&bytes.to_le_bytes());
        }
        self.asm.push(format!("    sub rsp, {bytes}"));
    }

    pub fn add_rsp_imm(&mut self, bytes: u32) {
        if bytes == 0 {
            return;
        }
        if bytes <= 127 {
            self.emit_rex(true, 0, 0, RSP, false);
            self.bytes.push(0x83);
            self.emit_modrm_reg(0, RSP);
            self.bytes.push(bytes as u8);
        } else {
            self.emit_rex(true, 0, 0, RSP, false);
            self.bytes.push(0x81);
            self.emit_modrm_reg(0, RSP);
            self.bytes.extend_from_slice(&bytes.to_le_bytes());
        }
        self.asm.push(format!("    add rsp, {bytes}"));
    }

    // ---- Moves & Immediates ----

    pub fn mov_reg(&mut self, w: Width, dst: Reg, src: Reg) {
        self.emit_rex(w == Width::W64, src, 0, dst, false);
        self.bytes.push(0x89);
        self.emit_modrm_reg(src, dst);
        self.asm.push(format!(
            "    mov {}, {}",
            reg_name(w, dst),
            reg_name(w, src)
        ));
    }

    pub fn mov_imm64(&mut self, dst: Reg, val: u64) {
        if val == 0 {
            self.xor_reg(Width::W32, dst, dst);
            return;
        }
        if val <= u64::from(u32::MAX) {
            self.emit_rex(false, 0, 0, dst, false);
            self.bytes.push(0xB8 + (dst & 7));
            self.bytes.extend_from_slice(&(val as u32).to_le_bytes());
            self.asm
                .push(format!("    mov {}, 0x{val:x}", reg32_name(dst)));
            return;
        }
        self.emit_rex(true, 0, 0, dst, false);
        self.bytes.push(0xB8 + (dst & 7));
        self.bytes.extend_from_slice(&val.to_le_bytes());
        self.asm
            .push(format!("    movabs {}, 0x{val:x}", reg64_name(dst)));
    }

    pub fn align_to(&mut self, align: usize) {
        if align <= 1 {
            return;
        }
        debug_assert!(align.is_power_of_two());
        let rem = self.bytes.len() & (align - 1);
        if rem == 0 {
            return;
        }
        let mut pad = align - rem;
        while pad > 0 {
            let chunk: &[u8] = match pad {
                1 => &[0x90],
                2 => &[0x66, 0x90],
                3 => &[0x0F, 0x1F, 0x00],
                4 => &[0x0F, 0x1F, 0x40, 0x00],
                5 => &[0x0F, 0x1F, 0x44, 0x00, 0x00],
                6 => &[0x66, 0x0F, 0x1F, 0x44, 0x00, 0x00],
                7 => &[0x0F, 0x1F, 0x80, 0x00, 0x00, 0x00, 0x00],
                8 => &[0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00],
                _ => &[0x66, 0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00],
            };
            self.bytes.extend_from_slice(chunk);
            pad -= chunk.len();
        }
        self.asm
            .push(format!("    .p2align {}", align.trailing_zeros()));
    }

    pub fn lea_mem(&mut self, dst: Reg, base: Reg, disp: i32) {
        self.emit_rex(true, dst, 0, base, false);
        self.bytes.push(0x8D);
        self.emit_modrm_mem(dst, base, disp);
        self.asm.push(format!(
            "    lea {}, [{} + {disp}]",
            reg64_name(dst),
            reg64_name(base)
        ));
    }

    /// 3-operand non-destructive `dst = base + disp` without modifying EFLAGS.
    pub fn lea_add_imm(&mut self, w: Width, dst: Reg, base: Reg, disp: i32) {
        self.emit_rex(w == Width::W64, dst, 0, base, false);
        self.bytes.push(0x8D);
        self.emit_modrm_mem(dst, base, disp);
        self.asm.push(format!(
            "    lea {}, [{} + {disp}]",
            reg_name(w, dst),
            reg64_name(base)
        ));
    }

    /// 3-operand non-destructive `dst = base + index` without modifying EFLAGS.
    /// Caller must ensure not both `base` and `index` are `RSP`.
    pub fn lea_add_reg(&mut self, w: Width, dst: Reg, mut base: Reg, mut index: Reg) {
        if index == RSP {
            std::mem::swap(&mut base, &mut index);
        }
        debug_assert_ne!(index, RSP, "RSP cannot be encoded as SIB index");
        if (base & 7) == 5 && (index & 7) != 5 {
            std::mem::swap(&mut base, &mut index);
        }
        self.emit_rex(w == Width::W64, dst, index, base, false);
        self.bytes.push(0x8D);
        if (base & 7) == 5 {
            // RBP/R13 as SIB base requires mod=01 with disp8=0.
            self.bytes.push(0x40 | ((dst & 7) << 3) | 4);
            self.bytes.push(((index & 7) << 3) | (base & 7));
            self.bytes.push(0x00);
        } else {
            self.bytes.push(((dst & 7) << 3) | 4);
            self.bytes.push(((index & 7) << 3) | (base & 7));
        }
        self.asm.push(format!(
            "    lea {}, [{} + {}]",
            reg_name(w, dst),
            reg64_name(base),
            reg64_name(index)
        ));
    }

    pub fn lea_rip_symbol(&mut self, dst: Reg, sym: impl Into<String>) {
        let sym = sym.into();
        self.emit_rex(true, dst, 0, 0, false);
        self.bytes.push(0x8D);
        // mod=00, reg=dst&7, rm=5 (RIP-relative)
        self.bytes.push(((dst & 7) << 3) | 5);
        let reloc_off = self.bytes.len() as u64;
        self.bytes.extend_from_slice(&0i32.to_le_bytes());
        self.relocs.push(TextReloc {
            offset: reloc_off,
            symbol: sym.clone(),
            kind: X86_64RelocKind::Pc32,
            addend: -4,
        });
        self.asm
            .push(format!("    lea {}, [rip + {sym}]", reg64_name(dst)));
    }

    // ---- Memory Load & Store ----

    pub fn load_mem(&mut self, size: MemSize, dst: Reg, base: Reg, disp: i32) {
        match size {
            MemSize::B1 => {
                // movzx r32, byte ptr [base + disp]
                self.emit_rex(false, dst, 0, base, false);
                self.bytes.extend_from_slice(&[0x0F, 0xB6]);
                self.emit_modrm_mem(dst, base, disp);
                self.asm.push(format!(
                    "    movzx {}, byte ptr [{} + {disp}]",
                    reg32_name(dst),
                    reg64_name(base)
                ));
            }
            MemSize::B2 => {
                // movzx r32, word ptr [base + disp]
                self.emit_rex(false, dst, 0, base, false);
                self.bytes.extend_from_slice(&[0x0F, 0xB7]);
                self.emit_modrm_mem(dst, base, disp);
                self.asm.push(format!(
                    "    movzx {}, word ptr [{} + {disp}]",
                    reg32_name(dst),
                    reg64_name(base)
                ));
            }
            MemSize::B4 => {
                // mov r32, dword ptr [base + disp] (zero-extends to 64-bit)
                self.emit_rex(false, dst, 0, base, false);
                self.bytes.push(0x8B);
                self.emit_modrm_mem(dst, base, disp);
                self.asm.push(format!(
                    "    mov {}, dword ptr [{} + {disp}]",
                    reg32_name(dst),
                    reg64_name(base)
                ));
            }
            MemSize::B8 => {
                // mov r64, qword ptr [base + disp]
                self.emit_rex(true, dst, 0, base, false);
                self.bytes.push(0x8B);
                self.emit_modrm_mem(dst, base, disp);
                self.asm.push(format!(
                    "    mov {}, qword ptr [{} + {disp}]",
                    reg64_name(dst),
                    reg64_name(base)
                ));
            }
        }
    }

    pub fn store_mem(&mut self, size: MemSize, base: Reg, disp: i32, src: Reg) {
        match size {
            MemSize::B1 => {
                // mov byte ptr [base + disp], r8 (force REX for SPL/BPL/SIL/DIL!)
                self.emit_rex(false, src, 0, base, src >= 4);
                self.bytes.push(0x88);
                self.emit_modrm_mem(src, base, disp);
                self.asm.push(format!(
                    "    mov byte ptr [{} + {disp}], {}",
                    reg64_name(base),
                    reg8_name(src)
                ));
            }
            MemSize::B2 => {
                self.bytes.push(0x66);
                self.emit_rex(false, src, 0, base, false);
                self.bytes.push(0x89);
                self.emit_modrm_mem(src, base, disp);
                self.asm.push(format!(
                    "    mov word ptr [{} + {disp}], {}",
                    reg64_name(base),
                    reg16_name(src)
                ));
            }
            MemSize::B4 => {
                self.emit_rex(false, src, 0, base, false);
                self.bytes.push(0x89);
                self.emit_modrm_mem(src, base, disp);
                self.asm.push(format!(
                    "    mov dword ptr [{} + {disp}], {}",
                    reg64_name(base),
                    reg32_name(src)
                ));
            }
            MemSize::B8 => {
                self.emit_rex(true, src, 0, base, false);
                self.bytes.push(0x89);
                self.emit_modrm_mem(src, base, disp);
                self.asm.push(format!(
                    "    mov qword ptr [{} + {disp}], {}",
                    reg64_name(base),
                    reg64_name(src)
                ));
            }
        }
    }

    // ---- Integer ALU ----

    fn emit_alu_rr(&mut self, opcode: u8, mnem: &str, w: Width, dst: Reg, src: Reg) {
        self.emit_rex(w == Width::W64, src, 0, dst, false);
        self.bytes.push(opcode);
        self.emit_modrm_reg(src, dst);
        self.asm.push(format!(
            "    {mnem} {}, {}",
            reg_name(w, dst),
            reg_name(w, src)
        ));
    }

    pub fn add_reg(&mut self, w: Width, dst: Reg, src: Reg) {
        self.emit_alu_rr(0x01, "add", w, dst, src);
    }

    pub fn adc_reg(&mut self, w: Width, dst: Reg, src: Reg) {
        self.emit_alu_rr(0x11, "adc", w, dst, src);
    }

    pub fn sub_reg(&mut self, w: Width, dst: Reg, src: Reg) {
        self.emit_alu_rr(0x29, "sub", w, dst, src);
    }

    pub fn sbb_reg(&mut self, w: Width, dst: Reg, src: Reg) {
        self.emit_alu_rr(0x19, "sbb", w, dst, src);
    }

    pub fn neg_reg(&mut self, w: Width, dst: Reg) {
        self.emit_rex(w == Width::W64, 0, 0, dst, false);
        self.bytes.push(0xF7);
        self.emit_modrm_reg(3, dst);
        self.asm.push(format!("    neg {}", reg_name(w, dst)));
    }

    pub fn and_reg(&mut self, w: Width, dst: Reg, src: Reg) {
        self.emit_alu_rr(0x21, "and", w, dst, src);
    }

    pub fn or_reg(&mut self, w: Width, dst: Reg, src: Reg) {
        self.emit_alu_rr(0x09, "or", w, dst, src);
    }

    pub fn xor_reg(&mut self, w: Width, dst: Reg, src: Reg) {
        self.emit_alu_rr(0x31, "xor", w, dst, src);
    }

    pub fn cmp_reg(&mut self, w: Width, lhs: Reg, rhs: Reg) {
        self.emit_alu_rr(0x39, "cmp", w, lhs, rhs);
    }

    pub fn test_reg(&mut self, w: Width, lhs: Reg, rhs: Reg) {
        self.emit_alu_rr(0x85, "test", w, lhs, rhs);
    }

    fn emit_alu_ri(&mut self, ext: Reg, mnem: &str, w: Width, dst: Reg, imm: i32) {
        self.emit_rex(w == Width::W64, 0, 0, dst, false);
        if let Ok(imm8) = i8::try_from(imm) {
            self.bytes.push(0x83);
            self.emit_modrm_reg(ext, dst);
            self.bytes.push(imm8 as u8);
        } else {
            self.bytes.push(0x81);
            self.emit_modrm_reg(ext, dst);
            self.bytes.extend_from_slice(&imm.to_le_bytes());
        }
        self.asm
            .push(format!("    {mnem} {}, {imm}", reg_name(w, dst)));
    }

    pub fn add_imm(&mut self, w: Width, dst: Reg, imm: i32) {
        self.emit_alu_ri(0, "add", w, dst, imm);
    }

    pub fn sub_imm(&mut self, w: Width, dst: Reg, imm: i32) {
        self.emit_alu_ri(5, "sub", w, dst, imm);
    }

    pub fn cmp_imm(&mut self, w: Width, lhs: Reg, imm: i32) {
        self.emit_alu_ri(7, "cmp", w, lhs, imm);
    }

    pub fn add_imm8(&mut self, w: Width, dst: Reg, imm: i8) {
        self.emit_alu_ri(0, "add", w, dst, i32::from(imm));
    }

    pub fn and_imm8(&mut self, w: Width, dst: Reg, imm: i8) {
        self.emit_rex(w == Width::W64, 0, 0, dst, false);
        self.bytes.push(0x83);
        self.emit_modrm_reg(4, dst);
        self.bytes.push(imm as u8);
        self.asm
            .push(format!("    and {}, {imm}", reg_name(w, dst)));
    }

    pub fn not_reg(&mut self, w: Width, dst: Reg) {
        self.emit_rex(w == Width::W64, 0, 0, dst, false);
        self.bytes.push(0xF7);
        self.emit_modrm_reg(2, dst);
        self.asm.push(format!("    not {}", reg_name(w, dst)));
    }

    /// Two-operand signed multiply `dst *= src` (sets OF/CF on signed overflow).
    pub fn imul_reg(&mut self, w: Width, dst: Reg, src: Reg) {
        self.emit_rex(w == Width::W64, dst, 0, src, false);
        self.bytes.extend_from_slice(&[0x0F, 0xAF]);
        self.emit_modrm_reg(dst, src);
        self.asm.push(format!(
            "    imul {}, {}",
            reg_name(w, dst),
            reg_name(w, src)
        ));
    }

    /// One-operand unsigned multiply `RDX:RAX = RAX * src` (sets OF/CF if high half != 0).
    pub fn mul_reg(&mut self, w: Width, src: Reg) {
        self.emit_rex(w == Width::W64, 0, 0, src, false);
        self.bytes.push(0xF7);
        self.emit_modrm_reg(4, src);
        self.asm.push(format!("    mul {}", reg_name(w, src)));
    }

    /// Unsigned divide `RDX:RAX / src` -> quotient in `RAX`, remainder in `RDX`.
    pub fn div_reg(&mut self, w: Width, src: Reg) {
        self.emit_rex(w == Width::W64, 0, 0, src, false);
        self.bytes.push(0xF7);
        self.emit_modrm_reg(6, src);
        self.asm.push(format!("    div {}", reg_name(w, src)));
    }

    /// Signed divide `RDX:RAX / src` -> quotient in `RAX`, remainder in `RDX`.
    pub fn idiv_reg(&mut self, w: Width, src: Reg) {
        self.emit_rex(w == Width::W64, 0, 0, src, false);
        self.bytes.push(0xF7);
        self.emit_modrm_reg(7, src);
        self.asm.push(format!("    idiv {}", reg_name(w, src)));
    }

    pub fn cdq(&mut self) {
        self.bytes.push(0x99);
        self.asm.push("    cdq".to_owned());
    }

    pub fn cqo(&mut self) {
        self.bytes.extend_from_slice(&[0x48, 0x99]);
        self.asm.push("    cqo".to_owned());
    }

    // ---- Shifts ----

    pub fn shl_cl(&mut self, w: Width, dst: Reg) {
        self.emit_rex(w == Width::W64, 0, 0, dst, false);
        self.bytes.push(0xD3);
        self.emit_modrm_reg(4, dst);
        self.asm.push(format!("    shl {}, cl", reg_name(w, dst)));
    }

    pub fn shr_cl(&mut self, w: Width, dst: Reg) {
        self.emit_rex(w == Width::W64, 0, 0, dst, false);
        self.bytes.push(0xD3);
        self.emit_modrm_reg(5, dst);
        self.asm.push(format!("    shr {}, cl", reg_name(w, dst)));
    }

    pub fn sar_cl(&mut self, w: Width, dst: Reg) {
        self.emit_rex(w == Width::W64, 0, 0, dst, false);
        self.bytes.push(0xD3);
        self.emit_modrm_reg(7, dst);
        self.asm.push(format!("    sar {}, cl", reg_name(w, dst)));
    }

    pub fn shr_imm(&mut self, w: Width, dst: Reg, imm: u8) {
        self.emit_rex(w == Width::W64, 0, 0, dst, false);
        self.bytes.push(0xC1);
        self.emit_modrm_reg(5, dst);
        self.bytes.push(imm);
        self.asm
            .push(format!("    shr {}, {imm}", reg_name(w, dst)));
    }

    pub fn shl_imm(&mut self, w: Width, dst: Reg, imm: u8) {
        self.emit_rex(w == Width::W64, 0, 0, dst, false);
        self.bytes.push(0xC1);
        self.emit_modrm_reg(4, dst);
        self.bytes.push(imm);
        self.asm
            .push(format!("    shl {}, {imm}", reg_name(w, dst)));
    }

    pub fn sar_imm(&mut self, w: Width, dst: Reg, imm: u8) {
        self.emit_rex(w == Width::W64, 0, 0, dst, false);
        self.bytes.push(0xC1);
        self.emit_modrm_reg(7, dst);
        self.bytes.push(imm);
        self.asm
            .push(format!("    sar {}, {imm}", reg_name(w, dst)));
    }

    // ---- Extensions ----

    pub fn movzx_b(&mut self, dst: Reg, src: Reg) {
        self.emit_rex(false, dst, 0, src, src >= 4);
        self.bytes.extend_from_slice(&[0x0F, 0xB6]);
        self.emit_modrm_reg(dst, src);
        self.asm
            .push(format!("    movzx {}, {}", reg32_name(dst), reg8_name(src)));
    }

    pub fn movzx_w(&mut self, dst: Reg, src: Reg) {
        self.emit_rex(false, dst, 0, src, false);
        self.bytes.extend_from_slice(&[0x0F, 0xB7]);
        self.emit_modrm_reg(dst, src);
        self.asm.push(format!(
            "    movzx {}, {}",
            reg32_name(dst),
            reg16_name(src)
        ));
    }

    pub fn movsx_b(&mut self, dst: Reg, src: Reg) {
        self.emit_rex(true, dst, 0, src, true);
        self.bytes.extend_from_slice(&[0x0F, 0xBE]);
        self.emit_modrm_reg(dst, src);
        self.asm
            .push(format!("    movsx {}, {}", reg64_name(dst), reg8_name(src)));
    }

    pub fn movsx_w(&mut self, dst: Reg, src: Reg) {
        self.emit_rex(true, dst, 0, src, false);
        self.bytes.extend_from_slice(&[0x0F, 0xBF]);
        self.emit_modrm_reg(dst, src);
        self.asm.push(format!(
            "    movsx {}, {}",
            reg64_name(dst),
            reg16_name(src)
        ));
    }

    pub fn movsxd(&mut self, dst: Reg, src: Reg) {
        self.emit_rex(true, dst, 0, src, false);
        self.bytes.push(0x63);
        self.emit_modrm_reg(dst, src);
        self.asm.push(format!(
            "    movsxd {}, {}",
            reg64_name(dst),
            reg32_name(src)
        ));
    }

    // ---- Conditional Set & Move ----

    pub fn setcc(&mut self, cond: Cond, dst: Reg) {
        self.emit_rex(false, 0, 0, dst, dst >= 4);
        self.bytes.extend_from_slice(&[0x0F, 0x90 + (cond as u8)]);
        self.emit_modrm_reg(0, dst);
        self.asm
            .push(format!("    set{} {}", cond.asm_suffix(), reg8_name(dst)));
    }

    pub fn cmovcc(&mut self, w: Width, cond: Cond, dst: Reg, src: Reg) {
        self.emit_rex(w == Width::W64, dst, 0, src, false);
        self.bytes.extend_from_slice(&[0x0F, 0x40 + (cond as u8)]);
        self.emit_modrm_reg(dst, src);
        self.asm.push(format!(
            "    cmov{} {}, {}",
            cond.asm_suffix(),
            reg_name(w, dst),
            reg_name(w, src)
        ));
    }

    // ---- Control Flow, Memory Bulk Ops & Fence ----

    pub fn jmp_label(&mut self, label: impl Into<String>) {
        let label = label.into();
        self.bytes.push(0xE9);
        let patch_offset = self.bytes.len();
        self.bytes.extend_from_slice(&0i32.to_le_bytes());
        self.fixups.push(BranchFixup {
            patch_offset,
            target_label: label.clone(),
        });
        self.asm.push(format!("    jmp {label}"));
    }

    pub fn jcc_label(&mut self, cond: Cond, label: impl Into<String>) {
        let label = label.into();
        self.bytes.extend_from_slice(&[0x0F, 0x80 + (cond as u8)]);
        let patch_offset = self.bytes.len();
        self.bytes.extend_from_slice(&0i32.to_le_bytes());
        self.fixups.push(BranchFixup {
            patch_offset,
            target_label: label.clone(),
        });
        self.asm.push(format!("    j{} {label}", cond.asm_suffix()));
    }

    pub fn call_symbol(&mut self, sym: impl Into<String>) {
        let sym = sym.into();
        self.bytes.push(0xE8);
        let reloc_off = self.bytes.len() as u64;
        self.bytes.extend_from_slice(&0i32.to_le_bytes());
        self.relocs.push(TextReloc {
            offset: reloc_off,
            symbol: sym.clone(),
            kind: X86_64RelocKind::Plt32,
            addend: -4,
        });
        self.asm.push(format!("    call {sym}"));
    }

    pub fn call_reg(&mut self, r: Reg) {
        self.emit_rex(false, 0, 0, r, false);
        self.bytes.push(0xFF);
        self.emit_modrm_reg(2, r);
        self.asm.push(format!("    call {}", reg64_name(r)));
    }

    pub fn ret(&mut self) {
        self.bytes.push(0xC3);
        self.asm.push("    ret".to_owned());
    }

    pub fn ud2(&mut self) {
        self.bytes.extend_from_slice(&[0x0F, 0x0B]);
        self.asm.push("    ud2".to_owned());
    }

    pub fn mfence(&mut self) {
        self.bytes.extend_from_slice(&[0x0F, 0xAE, 0xF0]);
        self.asm.push("    mfence".to_owned());
    }

    pub fn rep_movsb(&mut self) {
        self.bytes.extend_from_slice(&[0xF3, 0xA4]);
        self.asm.push("    rep movsb".to_owned());
    }

    pub fn rep_stosb(&mut self) {
        self.bytes.extend_from_slice(&[0xF3, 0xAA]);
        self.asm.push("    rep stosb".to_owned());
    }

    // ---- Scalar SSE2 / SSE4.1 Floating-Point ----

    pub fn mov_gpr_to_xmm(&mut self, fp: FpWidth, dst: Xmm, src: Reg) {
        self.bytes.push(0x66);
        self.emit_rex(fp == FpWidth::F64, dst, 0, src, false);
        self.bytes.extend_from_slice(&[0x0F, 0x6E]);
        self.emit_modrm_reg(dst, src);
        let (mnem, gpr) = match fp {
            FpWidth::F32 => ("movd", reg32_name(src)),
            FpWidth::F64 => ("movq", reg64_name(src)),
        };
        self.asm.push(format!("    {mnem} xmm{dst}, {gpr}"));
    }

    pub fn mov_xmm_to_gpr(&mut self, fp: FpWidth, dst: Reg, src: Xmm) {
        self.bytes.push(0x66);
        self.emit_rex(fp == FpWidth::F64, src, 0, dst, false);
        self.bytes.extend_from_slice(&[0x0F, 0x7E]);
        self.emit_modrm_reg(src, dst);
        let (mnem, gpr) = match fp {
            FpWidth::F32 => ("movd", reg32_name(dst)),
            FpWidth::F64 => ("movq", reg64_name(dst)),
        };
        self.asm.push(format!("    {mnem} {gpr}, xmm{src}"));
    }

    fn emit_sse_rr(&mut self, fp: FpWidth, opcode: u8, mnem: &str, dst: Xmm, src: Xmm) {
        let prefix = match fp {
            FpWidth::F32 => 0xF3,
            FpWidth::F64 => 0xF2,
        };
        let suffix = match fp {
            FpWidth::F32 => "ss",
            FpWidth::F64 => "sd",
        };
        self.bytes.push(prefix);
        self.emit_rex(false, dst, 0, src, false);
        self.bytes.extend_from_slice(&[0x0F, opcode]);
        self.emit_modrm_reg(dst, src);
        self.asm
            .push(format!("    {mnem}{suffix} xmm{dst}, xmm{src}"));
    }

    pub fn fadd(&mut self, fp: FpWidth, dst: Xmm, src: Xmm) {
        self.emit_sse_rr(fp, 0x58, "add", dst, src);
    }

    pub fn fsub(&mut self, fp: FpWidth, dst: Xmm, src: Xmm) {
        self.emit_sse_rr(fp, 0x5C, "sub", dst, src);
    }

    pub fn fmul(&mut self, fp: FpWidth, dst: Xmm, src: Xmm) {
        self.emit_sse_rr(fp, 0x59, "mul", dst, src);
    }

    pub fn fdiv(&mut self, fp: FpWidth, dst: Xmm, src: Xmm) {
        self.emit_sse_rr(fp, 0x5E, "div", dst, src);
    }

    pub fn ucomi(&mut self, fp: FpWidth, lhs: Xmm, rhs: Xmm) {
        if fp == FpWidth::F64 {
            self.bytes.push(0x66);
        }
        self.emit_rex(false, lhs, 0, rhs, false);
        self.bytes.extend_from_slice(&[0x0F, 0x2E]);
        self.emit_modrm_reg(lhs, rhs);
        let mnem = match fp {
            FpWidth::F32 => "ucomiss",
            FpWidth::F64 => "ucomisd",
        };
        self.asm.push(format!("    {mnem} xmm{lhs}, xmm{rhs}"));
    }

    pub fn cvtss2sd(&mut self, dst: Xmm, src: Xmm) {
        self.bytes.push(0xF3);
        self.emit_rex(false, dst, 0, src, false);
        self.bytes.extend_from_slice(&[0x0F, 0x5A]);
        self.emit_modrm_reg(dst, src);
        self.asm.push(format!("    cvtss2sd xmm{dst}, xmm{src}"));
    }

    pub fn cvtsd2ss(&mut self, dst: Xmm, src: Xmm) {
        self.bytes.push(0xF2);
        self.emit_rex(false, dst, 0, src, false);
        self.bytes.extend_from_slice(&[0x0F, 0x5A]);
        self.emit_modrm_reg(dst, src);
        self.asm.push(format!("    cvtsd2ss xmm{dst}, xmm{src}"));
    }

    pub fn cvtsi2fp_i64(&mut self, fp: FpWidth, dst: Xmm, src: Reg) {
        let (prefix, mnem) = match fp {
            FpWidth::F32 => (0xF3, "cvtsi2ss"),
            FpWidth::F64 => (0xF2, "cvtsi2sd"),
        };
        self.bytes.push(prefix);
        self.emit_rex(true, dst, 0, src, false);
        self.bytes.extend_from_slice(&[0x0F, 0x2A]);
        self.emit_modrm_reg(dst, src);
        self.asm
            .push(format!("    {mnem} xmm{dst}, {}", reg64_name(src)));
    }

    pub fn cvttsd2si_i64(&mut self, dst: Reg, src: Xmm) {
        self.bytes.push(0xF2);
        self.emit_rex(true, dst, 0, src, false);
        self.bytes.extend_from_slice(&[0x0F, 0x2C]);
        self.emit_modrm_reg(dst, src);
        self.asm
            .push(format!("    cvttsd2si {}, xmm{src}", reg64_name(dst)));
    }

    pub fn roundsd(&mut self, dst: Xmm, src: Xmm, imm: RoundImm) {
        self.bytes.push(0x66);
        self.emit_rex(false, dst, 0, src, false);
        self.bytes.extend_from_slice(&[0x0F, 0x3A, 0x0B]);
        self.emit_modrm_reg(dst, src);
        self.bytes.push(imm as u8);
        self.asm.push(format!(
            "    roundsd xmm{dst}, xmm{src}, 0x{:02x}",
            imm as u8
        ));
    }

    // ---- FMA3 (requires x86-64-v3 / CPUID.FMA) ----

    /// Fused multiply-add: `dst = (dst * src2) + src3` (`VFMADD213SS` / `VFMADD213SD`).
    ///
    /// Uses 3-byte VEX encoding (`0xC4`). Requires FMA3 (standard on x86-64-v3 / Haswell+).
    pub fn vfmadd213(&mut self, fp: FpWidth, dst: Xmm, src2: Xmm, src3: Xmm) {
        let r_inv = u8::from((dst & 8) == 0);
        let x_inv = 1u8;
        let b_inv = u8::from((src3 & 8) == 0);
        let byte1 = (r_inv << 7) | (x_inv << 6) | (b_inv << 5) | 0x02;
        let w = u8::from(fp == FpWidth::F64);
        let vvvv = (!src2) & 0x0F;
        let byte2 = (w << 7) | (vvvv << 3) | 0x01;
        self.bytes.extend_from_slice(&[0xC4, byte1, byte2, 0xA9]);
        self.emit_modrm_reg(dst, src3);
        let mnem = match fp {
            FpWidth::F32 => "vfmadd213ss",
            FpWidth::F64 => "vfmadd213sd",
        };
        self.asm
            .push(format!("    {mnem} xmm{dst}, xmm{src2}, xmm{src3}"));
    }

    // ---- Atomic Memory Operations (x86-64 TSO) ----

    /// `LOCK XADD [base], src` — atomically adds `src` to `[base]` and writes old value to `src`.
    pub fn lock_xadd(&mut self, size: MemSize, base: Reg, src: Reg) {
        match size {
            MemSize::B1 => {
                self.bytes.push(0xF0);
                self.emit_rex(false, src, 0, base, src >= 4);
                self.bytes.extend_from_slice(&[0x0F, 0xC0]);
                self.emit_modrm_mem(src, base, 0);
                self.asm.push(format!(
                    "    lock xadd byte ptr [{}], {}",
                    reg64_name(base),
                    reg8_name(src)
                ));
            }
            MemSize::B2 => {
                self.bytes.extend_from_slice(&[0x66, 0xF0]);
                self.emit_rex(false, src, 0, base, false);
                self.bytes.extend_from_slice(&[0x0F, 0xC1]);
                self.emit_modrm_mem(src, base, 0);
                self.asm.push(format!(
                    "    lock xadd word ptr [{}], {}",
                    reg64_name(base),
                    reg16_name(src)
                ));
            }
            MemSize::B4 => {
                self.bytes.push(0xF0);
                self.emit_rex(false, src, 0, base, false);
                self.bytes.extend_from_slice(&[0x0F, 0xC1]);
                self.emit_modrm_mem(src, base, 0);
                self.asm.push(format!(
                    "    lock xadd dword ptr [{}], {}",
                    reg64_name(base),
                    reg32_name(src)
                ));
            }
            MemSize::B8 => {
                self.bytes.push(0xF0);
                self.emit_rex(true, src, 0, base, false);
                self.bytes.extend_from_slice(&[0x0F, 0xC1]);
                self.emit_modrm_mem(src, base, 0);
                self.asm.push(format!(
                    "    lock xadd qword ptr [{}], {}",
                    reg64_name(base),
                    reg64_name(src)
                ));
            }
        }
    }

    /// `XCHG [base], src` — implicitly locked on x86-64 (full SeqCst barrier).
    pub fn xchg_mem(&mut self, size: MemSize, base: Reg, src: Reg) {
        match size {
            MemSize::B1 => {
                self.emit_rex(false, src, 0, base, src >= 4);
                self.bytes.push(0x86);
                self.emit_modrm_mem(src, base, 0);
                self.asm.push(format!(
                    "    xchg byte ptr [{}], {}",
                    reg64_name(base),
                    reg8_name(src)
                ));
            }
            MemSize::B2 => {
                self.bytes.push(0x66);
                self.emit_rex(false, src, 0, base, false);
                self.bytes.push(0x87);
                self.emit_modrm_mem(src, base, 0);
                self.asm.push(format!(
                    "    xchg word ptr [{}], {}",
                    reg64_name(base),
                    reg16_name(src)
                ));
            }
            MemSize::B4 => {
                self.emit_rex(false, src, 0, base, false);
                self.bytes.push(0x87);
                self.emit_modrm_mem(src, base, 0);
                self.asm.push(format!(
                    "    xchg dword ptr [{}], {}",
                    reg64_name(base),
                    reg32_name(src)
                ));
            }
            MemSize::B8 => {
                self.emit_rex(true, src, 0, base, false);
                self.bytes.push(0x87);
                self.emit_modrm_mem(src, base, 0);
                self.asm.push(format!(
                    "    xchg qword ptr [{}], {}",
                    reg64_name(base),
                    reg64_name(src)
                ));
            }
        }
    }

    /// `LOCK CMPXCHG [base], src` — compares `[base]` with `RAX`/`EAX`/`AX`/`AL`;
    /// writes `src` if equal; always writes old memory value to `RAX` (narrow widths need zext).
    pub fn lock_cmpxchg(&mut self, size: MemSize, base: Reg, src: Reg) {
        match size {
            MemSize::B1 => {
                self.bytes.push(0xF0);
                self.emit_rex(false, src, 0, base, src >= 4);
                self.bytes.extend_from_slice(&[0x0F, 0xB0]);
                self.emit_modrm_mem(src, base, 0);
                self.asm.push(format!(
                    "    lock cmpxchg byte ptr [{}], {}",
                    reg64_name(base),
                    reg8_name(src)
                ));
            }
            MemSize::B2 => {
                self.bytes.extend_from_slice(&[0x66, 0xF0]);
                self.emit_rex(false, src, 0, base, false);
                self.bytes.extend_from_slice(&[0x0F, 0xB1]);
                self.emit_modrm_mem(src, base, 0);
                self.asm.push(format!(
                    "    lock cmpxchg word ptr [{}], {}",
                    reg64_name(base),
                    reg16_name(src)
                ));
            }
            MemSize::B4 => {
                self.bytes.push(0xF0);
                self.emit_rex(false, src, 0, base, false);
                self.bytes.extend_from_slice(&[0x0F, 0xB1]);
                self.emit_modrm_mem(src, base, 0);
                self.asm.push(format!(
                    "    lock cmpxchg dword ptr [{}], {}",
                    reg64_name(base),
                    reg32_name(src)
                ));
            }
            MemSize::B8 => {
                self.bytes.push(0xF0);
                self.emit_rex(true, src, 0, base, false);
                self.bytes.extend_from_slice(&[0x0F, 0xB1]);
                self.emit_modrm_mem(src, base, 0);
                self.asm.push(format!(
                    "    lock cmpxchg qword ptr [{}], {}",
                    reg64_name(base),
                    reg64_name(src)
                ));
            }
        }
    }

    // ---- 128-bit SSE2 (`v128`) Loads, Stores & Moves ----

    /// `MOVDQU dst, [base + disp]` (handles both aligned and unaligned 16-byte loads).
    pub fn movdqu_load(&mut self, dst: Xmm, base: Reg, disp: i32) {
        self.bytes.push(0xF3);
        self.emit_rex(false, dst, 0, base, false);
        self.bytes.extend_from_slice(&[0x0F, 0x6F]);
        self.emit_modrm_mem(dst, base, disp);
        self.asm.push(format!(
            "    movdqu xmm{dst}, [{} + {disp}]",
            reg64_name(base)
        ));
    }

    /// `MOVDQU [base + disp], src` (handles both aligned and unaligned 16-byte stores).
    pub fn movdqu_store(&mut self, base: Reg, disp: i32, src: Xmm) {
        self.bytes.push(0xF3);
        self.emit_rex(false, src, 0, base, false);
        self.bytes.extend_from_slice(&[0x0F, 0x7F]);
        self.emit_modrm_mem(src, base, disp);
        self.asm.push(format!(
            "    movdqu [{} + {disp}], xmm{src}",
            reg64_name(base)
        ));
    }

    /// `MOVDQA dst, src` (128-bit register-to-register move).
    pub fn movdqa_rr(&mut self, dst: Xmm, src: Xmm) {
        self.bytes.push(0x66);
        self.emit_rex(false, dst, 0, src, false);
        self.bytes.extend_from_slice(&[0x0F, 0x6F]);
        self.emit_modrm_reg(dst, src);
        self.asm.push(format!("    movdqa xmm{dst}, xmm{src}"));
    }

    // ---- Finalize ----

    pub fn finish(
        mut self,
        base_text_offset: u64,
    ) -> Result<(Vec<u8>, Vec<TextReloc>, String), String> {
        for fixup in self.fixups {
            let Some(&target_off) = self.labels.get(&fixup.target_label) else {
                return Err(format!("unresolved label `{}`", fixup.target_label));
            };
            let rel = (target_off as i64) - ((fixup.patch_offset + 4) as i64);
            let disp = i32::try_from(rel).map_err(|_| {
                format!(
                    "branch displacement out of 32-bit range for `{}`: {rel}",
                    fixup.target_label
                )
            })?;
            self.bytes[fixup.patch_offset..fixup.patch_offset + 4]
                .copy_from_slice(&disp.to_le_bytes());
        }
        for reloc in &mut self.relocs {
            reloc.offset += base_text_offset;
        }
        Ok((self.bytes, self.relocs, self.asm.join("\n")))
    }
}

fn reg64_name(r: Reg) -> &'static str {
    const NAMES: [&str; 16] = [
        "rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi", "r8", "r9", "r10", "r11", "r12",
        "r13", "r14", "r15",
    ];
    NAMES[(r & 15) as usize]
}

fn reg32_name(r: Reg) -> &'static str {
    const NAMES: [&str; 16] = [
        "eax", "ecx", "edx", "ebx", "esp", "ebp", "esi", "edi", "r8d", "r9d", "r10d", "r11d",
        "r12d", "r13d", "r14d", "r15d",
    ];
    NAMES[(r & 15) as usize]
}

fn reg16_name(r: Reg) -> &'static str {
    const NAMES: [&str; 16] = [
        "ax", "cx", "dx", "bx", "sp", "bp", "si", "di", "r8w", "r9w", "r10w", "r11w", "r12w",
        "r13w", "r14w", "r15w",
    ];
    NAMES[(r & 15) as usize]
}

fn reg8_name(r: Reg) -> &'static str {
    const NAMES: [&str; 16] = [
        "al", "cl", "dl", "bl", "spl", "bpl", "sil", "dil", "r8b", "r9b", "r10b", "r11b", "r12b",
        "r13b", "r14b", "r15b",
    ];
    NAMES[(r & 15) as usize]
}

fn reg_name(w: Width, r: Reg) -> &'static str {
    match w {
        Width::W32 => reg32_name(r),
        Width::W64 => reg64_name(r),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encodes_prologue_epilogue_and_rsp_sib() {
        let mut e = Emitter::new();
        e.push(RBP);
        e.mov_reg(Width::W64, RBP, RSP);
        e.sub_rsp_imm(32);
        e.store_mem(MemSize::B8, RSP, 0, RDI);
        e.load_mem(MemSize::B8, RAX, RSP, 0);
        e.add_rsp_imm(32);
        e.pop(RBP);
        e.ret();
        let (bytes, relocs, _asm) = e.finish(0).unwrap();
        assert!(relocs.is_empty());
        assert_eq!(
            bytes,
            vec![
                0x55, // push rbp
                0x48, 0x89, 0xE5, // mov rbp, rsp
                0x48, 0x83, 0xEC, 0x20, // sub rsp, 32
                0x48, 0x89, 0x3C, 0x24, // mov qword ptr [rsp], rdi
                0x48, 0x8B, 0x04, 0x24, // mov rax, qword ptr [rsp]
                0x48, 0x83, 0xC4, 0x20, // add rsp, 32
                0x5D, // pop rbp
                0xC3, // ret
            ]
        );
    }

    #[test]
    fn encodes_8bit_rex_for_sil_and_dil() {
        let mut e = Emitter::new();
        e.setcc(Cond::E, RDI);
        e.movzx_b(RAX, RDI);
        let (bytes, _, _) = e.finish(0).unwrap();
        assert_eq!(
            bytes,
            vec![
                0x40, 0x0F, 0x94, 0xC7, // sete dil (with 0x40 REX!)
                0x40, 0x0F, 0xB6, 0xC7, // movzx eax, dil (with 0x40 REX!)
            ]
        );
    }

    #[test]
    fn encodes_imm8_and_imm32_alu_and_cmp() {
        let mut e = Emitter::new();
        e.add_imm(Width::W32, R12, 1);
        e.sub_imm(Width::W32, RSI, 1_000_000);
        e.cmp_imm(Width::W32, RSI, 1_000_000);
        let (bytes, _, _) = e.finish(0).unwrap();
        assert_eq!(
            bytes,
            vec![
                0x41, 0x83, 0xC4, 0x01, // add r12d, 1
                0x81, 0xEE, 0x40, 0x42, 0x0F, 0x00, // sub esi, 1000000
                0x81, 0xFE, 0x40, 0x42, 0x0F, 0x00, // cmp esi, 1000000
            ]
        );
    }

    #[test]
    fn encodes_lea_add_reg_and_imm_special_regs() {
        let mut e = Emitter::new();
        e.lea_add_reg(Width::W32, RSI, RAX, RDX); // lea esi, [rax + rdx]
        e.lea_add_reg(Width::W32, R10, R13, R12); // swaps to [r12 + r13] (no disp8!)
        e.lea_add_reg(Width::W32, RAX, R13, R13); // [r13 + r13 + 0] (mod=01 disp8=0)
        e.lea_add_imm(Width::W32, RAX, R8, -1_000_000); // lea eax, [r8 - 1000000]
        let (bytes, _, _) = e.finish(0).unwrap();
        assert_eq!(
            bytes,
            vec![
                0x8D, 0x34, 0x10, // lea esi, [rax + rdx]
                0x47, 0x8D, 0x14, 0x2C, // lea r10d, [r12 + r13]
                0x43, 0x8D, 0x44, 0x2D, 0x00, // lea eax, [r13 + r13 + 0]
                0x41, 0x8D, 0x80, 0xC0, 0xBD, 0xF0, 0xFF, // lea eax, [r8 - 1000000]
            ]
        );
    }
}
