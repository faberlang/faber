//! A scalar interpreter for the PTX subset the `d64` library uses, so the
//! library's arithmetic can be checked against `radix_kir::decimal` on a
//! machine with no GPU. It runs one function on one thread: integer and
//! predicate instructions, the carry chain, `.param` memory, the `.const`
//! table, branches. It is not a PTX implementation: an instruction it does not
//! know is a panic.

use std::collections::HashMap;

#[derive(Debug, Clone)]
enum Operand {
    Reg(usize),
    Imm(u64),
    /// `[name+offset]` of a parameter, or a register address.
    Mem(String, u64),
    RegMem(usize, u64),
    Symbol,
    Name(String),
}

#[derive(Debug, Clone)]
struct Instruction {
    guard: Option<(usize, bool)>,
    op: Vec<String>,
    operands: Vec<Operand>,
}

struct Function {
    instructions: Vec<Instruction>,
    labels: HashMap<String, usize>,
    registers: usize,
}

pub struct Module {
    functions: HashMap<String, Function>,
    consts: Vec<u8>,
}

fn parse_number(text: &str) -> Option<u64> {
    let (negative, body) = match text.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, text),
    };
    let value = if let Some(hex) = body.strip_prefix("0x") {
        u64::from_str_radix(hex, 16).ok()?
    } else {
        body.parse::<u64>().ok()?
    };
    Some(if negative {
        value.wrapping_neg()
    } else {
        value
    })
}

impl Module {
    /// Parse the `.const` table and the `.func`s of `text`.
    pub fn parse(text: &str) -> Self {
        let mut functions = HashMap::new();
        let mut consts = Vec::new();
        let mut lines = text.lines().map(str::trim).peekable();
        while let Some(line) = lines.next() {
            if line.starts_with(".const") {
                let mut body = String::new();
                if let Some((_, rest)) = line.split_once('=') {
                    body.push_str(rest);
                }
                while !body.contains("};") {
                    body.push_str(lines.next().expect("unterminated table"));
                }
                for word in body
                    .trim_start_matches([' ', '{'])
                    .split("};")
                    .next()
                    .unwrap()
                    .split(',')
                {
                    let word = word.trim();
                    if !word.is_empty() {
                        let value = parse_number(word).expect("table word");
                        consts.extend_from_slice(&value.to_le_bytes());
                    }
                }
            } else if line.starts_with(".func") {
                let mut header = vec![line.to_owned()];
                for next in lines.by_ref() {
                    header.push(next.to_owned());
                    if next == "{" {
                        break;
                    }
                }
                let name = header
                    .iter()
                    .find_map(|l| l.strip_prefix(") ").and_then(|l| l.strip_suffix('(')))
                    .expect("function name")
                    .to_owned();
                let mut body = Vec::new();
                for next in lines.by_ref() {
                    if next == "}" {
                        break;
                    }
                    body.push(next.to_owned());
                }
                functions.insert(name, Function::parse(&body));
            }
        }
        Self { functions, consts }
    }

    /// Run `name` with its `.param` arguments (byte arrays by name) and return
    /// the byte array named `ret`.
    pub fn call(&self, name: &str, params: &[(&str, Vec<u8>)]) -> Vec<u8> {
        self.call_returning(name, params, "ret")
    }

    /// Run `name` with its `.param` arguments and return the byte array of the
    /// `.param` named `result`.
    pub fn call_returning(&self, name: &str, params: &[(&str, Vec<u8>)], result: &str) -> Vec<u8> {
        self.run(name, params, result).0
    }

    /// Run `name` like [`Module::call_returning`] and also report how many
    /// instructions it executed, so a test can bound the work it does.
    pub fn call_steps(&self, name: &str, params: &[(&str, Vec<u8>)]) -> (Vec<u8>, u64) {
        self.run(name, params, "ret")
    }

    /// Run `name` and return its result bytes and its executed step count.
    fn run(&self, name: &str, params: &[(&str, Vec<u8>)], result: &str) -> (Vec<u8>, u64) {
        let function = &self.functions[name];
        let mut memory: HashMap<String, Vec<u8>> = params
            .iter()
            .map(|(n, bytes)| ((*n).to_owned(), bytes.clone()))
            .collect();
        memory
            .entry(result.to_owned())
            .or_insert_with(|| vec![0; 24]);
        let mut registers = vec![0u64; function.registers];
        let mut carry = 0u64;
        let mut pc = 0;
        let mut steps = 0u64;
        while pc < function.instructions.len() {
            steps += 1;
            assert!(steps < 50_000_000, "runaway function {name}");
            let ins = &function.instructions[pc];
            pc += 1;
            if let Some((reg, negated)) = ins.guard
                && (registers[reg] != 0) == negated
            {
                continue;
            }
            let op: Vec<&str> = ins.op.iter().map(String::as_str).collect();
            let ty = *op.last().unwrap();
            let bits: u32 = if ty.ends_with("64") { 64 } else { 32 };
            let mask = if bits == 64 {
                u64::MAX
            } else {
                u64::from(u32::MAX)
            };
            let get = |registers: &[u64], o: &Operand| -> u64 {
                match o {
                    Operand::Reg(r) => registers[*r],
                    Operand::Imm(v) => *v,
                    Operand::Symbol => 0,
                    other => panic!("operand {other:?}"),
                }
            };
            let sign = |value: u64| -> i64 {
                if bits == 64 {
                    value as i64
                } else {
                    i64::from(value as u32 as i32)
                }
            };
            let dest = |o: &Operand| match o {
                Operand::Reg(r) => *r,
                other => panic!("destination {other:?}"),
            };
            let o = &ins.operands;
            match op[0] {
                "ret" => return (memory.remove(result).unwrap(), steps),
                "bra" => {
                    let Operand::Name(label) = &o[0] else {
                        panic!()
                    };
                    pc = function.labels[label];
                }
                "mov" => {
                    let value = match &o[1] {
                        Operand::Symbol => 0, // the table starts at address 0
                        other => get(&registers, other),
                    };
                    registers[dest(&o[0])] = value & mask;
                }
                "add" | "addc" | "sub" | "subc" | "mul" | "and" | "or" | "xor" | "shl" | "shr"
                | "rem" | "div" => {
                    let (a, b) = (get(&registers, &o[1]) & mask, get(&registers, &o[2]) & mask);
                    let cc = op.contains(&"cc");
                    let is_pred = ty == "pred";
                    let result = match op[0] {
                        "add" | "addc" => {
                            let cin = if op[0] == "addc" { carry } else { 0 };
                            let wide = u128::from(a) + u128::from(b) + u128::from(cin);
                            if cc {
                                carry = u64::from(wide >> bits != 0);
                            }
                            wide as u64
                        }
                        "sub" | "subc" => {
                            let bin = if op[0] == "subc" { carry } else { 0 };
                            let need = u128::from(b) + u128::from(bin);
                            if cc {
                                carry = u64::from(u128::from(a) < need);
                            }
                            (u128::from(a).wrapping_sub(need)) as u64
                        }
                        "mul" => {
                            let full = if ty.starts_with('s') {
                                (i128::from(sign(a)) * i128::from(sign(b))) as u128
                            } else {
                                u128::from(a) * u128::from(b)
                            };
                            if op.contains(&"hi") {
                                (full >> bits) as u64
                            } else {
                                full as u64
                            }
                        }
                        "and" => a & b,
                        "or" => a | b,
                        "xor" => a ^ b,
                        "shl" => {
                            if b >= u64::from(bits) {
                                0
                            } else {
                                a << b
                            }
                        }
                        "shr" => {
                            if ty.starts_with('s') {
                                let shift = b.min(u64::from(bits) - 1);
                                (sign(a) >> shift) as u64
                            } else if b >= u64::from(bits) {
                                0
                            } else {
                                a >> b
                            }
                        }
                        "rem" if ty.starts_with('s') => sign(a).wrapping_rem(sign(b)) as u64,
                        "div" if ty.starts_with('s') => sign(a).wrapping_div(sign(b)) as u64,
                        "rem" => a % b,
                        "div" => a / b,
                        _ => unreachable!(),
                    };
                    registers[dest(&o[0])] = if is_pred { result & 1 } else { result & mask };
                }
                "neg" => {
                    registers[dest(&o[0])] = get(&registers, &o[1]).wrapping_neg() & mask;
                }
                "cvt" if op.as_slice() == ["cvt", "s64", "s32"] => {
                    registers[dest(&o[0])] = (get(&registers, &o[1]) as u32 as i32 as i64) as u64;
                }
                "not" => {
                    let a = get(&registers, &o[1]);
                    registers[dest(&o[0])] = if ty == "pred" { (a & 1) ^ 1 } else { !a & mask };
                }
                "clz" => {
                    let a = get(&registers, &o[1]) & mask;
                    let zeros = if bits == 64 {
                        a.leading_zeros()
                    } else {
                        (a as u32).leading_zeros()
                    };
                    registers[dest(&o[0])] = u64::from(zeros);
                }
                "setp" => {
                    let (a, b) = (get(&registers, &o[1]) & mask, get(&registers, &o[2]) & mask);
                    let signed = ty.starts_with('s');
                    let ord = if signed {
                        sign(a).cmp(&sign(b))
                    } else {
                        a.cmp(&b)
                    };
                    let holds = match op[1] {
                        "eq" => ord.is_eq(),
                        "ne" => ord.is_ne(),
                        "lt" => ord.is_lt(),
                        "le" => ord.is_le(),
                        "gt" => ord.is_gt(),
                        "ge" => ord.is_ge(),
                        other => panic!("setp.{other}"),
                    };
                    registers[dest(&o[0])] = u64::from(holds);
                }
                "selp" => {
                    let chosen = if get(&registers, &o[3]) != 0 {
                        &o[1]
                    } else {
                        &o[2]
                    };
                    registers[dest(&o[0])] = get(&registers, chosen) & mask;
                }
                "mad" => {
                    // mad.wide.u32 d, a, b, c
                    let (a, b, c) = (
                        get(&registers, &o[1]) & 0xFFFF_FFFF,
                        get(&registers, &o[2]) & 0xFFFF_FFFF,
                        get(&registers, &o[3]),
                    );
                    registers[dest(&o[0])] = a * b + c;
                }
                "ld" => {
                    let width = if ty.ends_with("64") { 8 } else { 4 };
                    let value = match &o[1] {
                        Operand::Mem(name, offset) => {
                            let bytes = &memory[name];
                            let at = *offset as usize;
                            let mut word = [0u8; 8];
                            word[..width].copy_from_slice(&bytes[at..at + width]);
                            u64::from_le_bytes(word)
                        }
                        Operand::RegMem(reg, offset) => {
                            let at = (registers[*reg] + offset) as usize;
                            let mut word = [0u8; 8];
                            word[..width].copy_from_slice(&self.consts[at..at + width]);
                            u64::from_le_bytes(word)
                        }
                        other => panic!("ld from {other:?}"),
                    };
                    registers[dest(&o[0])] = value;
                }
                "st" => {
                    let width = if ty.ends_with("64") { 8 } else { 4 };
                    let Operand::Mem(name, offset) = &o[0] else {
                        panic!()
                    };
                    let value = get(&registers, &o[1]);
                    let bytes = memory.get_mut(name).unwrap();
                    let at = *offset as usize;
                    bytes[at..at + width].copy_from_slice(&value.to_le_bytes()[..width]);
                }
                other => panic!("the simulator does not know `{other}`"),
            }
        }
        panic!("function {name} fell off its end");
    }
}

impl Function {
    fn parse(body: &[String]) -> Self {
        let mut registers: HashMap<String, usize> = HashMap::new();
        let mut instructions = Vec::new();
        let mut labels = HashMap::new();
        let mut intern = |name: &str| -> usize {
            let next = registers.len();
            *registers.entry(name.to_owned()).or_insert(next)
        };
        for line in body {
            if line.starts_with(".reg") {
                continue;
            }
            if let Some(label) = line.strip_suffix(':') {
                labels.insert(label.to_owned(), instructions.len());
                continue;
            }
            let statement = line.strip_suffix(';').expect("a semicolon");
            let (guard, statement) = match statement.strip_prefix('@') {
                Some(rest) => {
                    let (guard, rest) = rest.split_once(' ').unwrap();
                    let negated = guard.starts_with('!');
                    (Some((intern(guard.trim_start_matches('!')), negated)), rest)
                }
                None => (None, statement),
            };
            let (mnemonic, rest) = statement.split_once(' ').unwrap_or((statement, ""));
            let operands = rest
                .split(',')
                .map(str::trim)
                .filter(|t| !t.is_empty())
                .map(|token| {
                    if let Some(inner) = token.strip_prefix('[').and_then(|t| t.strip_suffix(']')) {
                        let (base, offset) = inner.split_once('+').unwrap_or((inner, "0"));
                        let offset = offset.parse().unwrap();
                        if base.starts_with('%') {
                            Operand::RegMem(intern(base), offset)
                        } else {
                            Operand::Mem(base.to_owned(), offset)
                        }
                    } else if token.starts_with('%') {
                        Operand::Reg(intern(token))
                    } else if let Some(value) = parse_number(token) {
                        Operand::Imm(value)
                    } else if token.starts_with("kir_") {
                        Operand::Symbol
                    } else {
                        Operand::Name(token.to_owned())
                    }
                })
                .collect();
            instructions.push(Instruction {
                guard,
                op: mnemonic.split('.').map(str::to_owned).collect(),
                operands,
            });
        }
        let registers = registers.len();
        Self {
            instructions,
            labels,
            registers,
        }
    }
}
