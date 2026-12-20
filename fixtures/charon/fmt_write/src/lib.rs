use core::fmt::{self, Write};

pub fn fmt_mov(reg: u32, imm: i64) -> String {
    format!("mov.u32 %r{}, {};", reg, imm)
}

pub fn fmt_display_types(s: &str, own: &String, b: bool, c: char) -> String {
    format!("s={} o={} b={} c={}", s, own, b, c)
}

pub fn write_hex_padded(buf: &mut String, val: u32) {
    let _ = write!(buf, "0x{:08x}", val);
}

pub fn writeln_hex_braces(buf: &mut String, hi: u32, lo: u32) {
    let _ = writeln!(buf, "0x{:X} ({:04x}) {{braces}}", hi, lo);
}

pub fn fmt_hex_variants(v: u32, n: u32) -> String {
    format!("{:x} {:04X} {:04}", v, v, n)
}

pub fn fmt_debug_values(name: &str, own: &String, num: i64, flag: bool, ch: char) -> String {
    format!("{:?} {:?} {:?} {:?} {:?}", name, own, num, flag, ch)
}

pub fn emit_ptx_snippet(buf: &mut String, label: &str, reg: u32, imm: u32) {
    let tag = format!("{:?}", label);
    let _ = writeln!(buf, "{}: {{", label);
    let _ = write!(buf, "  mov.u32 %r{}, 0x{:08x}; // {}\n", reg, imm, tag);
    let _ = writeln!(buf, "}}");
}

pub fn next_with_log(log: &mut String, val: u32) -> u32 {
    let _ = write!(log, "[{}]", val);
    val + 1
}

pub fn fmt_eval_order(log: &mut String, a: u32, b: u32) -> String {
    format!("{}:{}", next_with_log(log, a), next_with_log(log, b))
}

pub struct CustomThing {
    pub code: u32,
}

impl fmt::Display for CustomThing {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "custom({})", self.code)
    }
}

pub fn bad_custom_display(item: &CustomThing) -> String {
    format!("{}", item)
}

pub fn bad_format_spec_center(s: &str) -> String {
    format!("{:^10}", s)
}

pub fn bad_format_spec_prec(x: f64) -> String {
    format!("{:.3}", x)
}
