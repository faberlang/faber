//! Synthetic fixture for Charon global_decls, lookup tables, and Read/Global operands (Issue #660).

use core::sync::atomic::AtomicU32;

// 1. Immutable scalar constants and statics
pub const CEN_MUL: u32 = 42_949_673;
pub const DAYS_IN_400_YEARS: i32 = 146_097;

pub static MAX_TILES: u64 = 128;
pub static MIN_TEMP_C: i32 = -40;
pub static OFFSET_I64: i64 = -1_000_000_000_000;
pub static ENABLED: bool = true;
pub static SEPARATOR: char = '§';

// 2. Immutable &'static str constants with escapes and Unicode
pub static PTX_HEADER: &str = ".version 8.0\n.target sm_80";
pub static UNICODE_LABEL: &str = "café\t→ \"ok\"";

// 3. Immutable fixed-size lookup arrays
pub static OPCODE_WIDTHS: [u32; 6] = [1, 2, 4, 8, 16, 32];
pub static KEYWORDS: [&str; 4] = ["add", "sub", "mul", "fma"];

// 4. Immutable concrete struct lookup table
pub struct OpInfo {
    pub code: u32,
    pub name: &'static str,
}

pub static OPS: [OpInfo; 3] = [
    OpInfo {
        code: 1,
        name: "add",
    },
    OpInfo {
        code: 2,
        name: "mul",
    },
    OpInfo {
        code: 3,
        name: "fma",
    },
];

// 5. Functions reading constants and lookup tables
pub fn calendar_century_year(year: i32) -> i32 {
    let cen = (((year as u32 as u64) * (CEN_MUL as u64)) >> 32) as i32;
    cen * DAYS_IN_400_YEARS + MIN_TEMP_C
}

pub fn opcode_width(idx: usize) -> u32 {
    OPCODE_WIDTHS[idx]
}

pub fn op_code_at(idx: usize) -> u32 {
    OPS[idx].code
}

// 6. Negative controls (must fail closed on admission/lowering)
pub static mut COUNTER: u32 = 0;
pub static ATOMIC_FLAG: AtomicU32 = AtomicU32::new(1);

extern "C" {
    pub static EXT_VAL: u32;
}
