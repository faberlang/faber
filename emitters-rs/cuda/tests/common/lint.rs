//! A structural PTX checker for the printed text.
//!
//! There is no `ptxas` on macOS, so this reads the module the way an
//! assembler's front end would and checks what the printer can get wrong:
//! the module header, every `.entry`, every register declared before its use
//! and used in the class its instruction's type demands, every branch target
//! defined, every shared symbol declared, every opcode one the printer is
//! known to emit, with the operand shape of its form. It is not `ptxas`: it
//! does not check the full ISA, scoping of registers across control flow, or
//! alignment. A `ptxas -arch=sm_80` run on Linux is the real syntax check.

use std::collections::{BTreeMap, BTreeSet};

/// Check `text`; the error names the offending line.
pub fn lint(text: &str) -> Result<(), String> {
    let mut lines = text.lines().peekable();
    let mut saw = (false, false, false);
    // Symbols a `mov` may take the address of: `.shared` arrays and `.const`
    // tables.
    let mut shared: BTreeSet<String> = BTreeSet::new();
    let mut functions: BTreeSet<String> = BTreeSet::new();
    let mut entries = 0;
    while let Some(line) = lines.next() {
        let line = line.trim();
        if line.is_empty() || line.starts_with("//") {
            continue;
        }
        if line.starts_with(".version") {
            saw.0 = true;
        } else if line == ".target sm_80" {
            saw.1 = true;
        } else if line == ".address_size 64" {
            saw.2 = true;
        } else if line.starts_with(".shared") {
            // `.shared .align A .b8 name[N];`
            shared.insert(array_decl_name(line, "shared")?);
        } else if line.starts_with(".const") {
            // `.const .align 8 .u64 name[N] = {` ... `};`
            shared.insert(array_decl_name(line, "const")?);
            if !line.ends_with(';') {
                for next in lines.by_ref() {
                    if next.trim() == "};" {
                        break;
                    }
                }
            }
        } else if line.starts_with(".func") {
            let mut function = vec![line.to_owned()];
            for next in lines.by_ref() {
                function.push(next.trim().to_owned());
                if next == "}" {
                    break;
                }
            }
            let name = function
                .iter()
                .find_map(|l| l.strip_prefix(") ").and_then(|l| l.strip_suffix('(')))
                .ok_or_else(|| format!("a function with no name:\n{}", function.join("\n")))?;
            check_entry(&function, &shared, &functions, false)
                .map_err(|e| format!("{e}\nin function:\n{}", function.join("\n")))?;
            functions.insert(name.to_owned());
        } else if line.starts_with(".visible .entry") {
            entries += 1;
            let mut entry = vec![line.to_owned()];
            for next in lines.by_ref() {
                entry.push(next.trim().to_owned());
                if next == "}" {
                    break;
                }
            }
            check_entry(&entry, &shared, &functions, true)
                .map_err(|e| format!("{e}\nin entry:\n{}", entry.join("\n")))?;
        } else {
            return Err(format!("unexpected line at module level: {line}"));
        }
    }
    if !(saw.0 && saw.1 && saw.2) {
        return Err("missing .version, .target or .address_size".to_owned());
    }
    if entries == 0 {
        return Err("no entries".to_owned());
    }
    Ok(())
}

/// The register class prefix of `%name`, and whether it is a register token.
fn class_of(token: &str) -> Option<&str> {
    let rest = token.strip_prefix('%')?;
    let letters: String = rest.chars().take_while(char::is_ascii_alphabetic).collect();
    let digits = &rest[letters.len()..];
    if letters.is_empty() || digits.is_empty() || !digits.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    Some(&rest[..letters.len()])
}

/// Extract the symbol name from `.shared` / `.const` / `.local` array declarations.
fn array_decl_name(line: &str, kind: &str) -> Result<String, String> {
    line.split_whitespace()
        .nth(4)
        .and_then(|n| n.split('[').next())
        .map(str::to_owned)
        .ok_or_else(|| format!("bad {kind} declaration: {line}"))
}

/// The register class an instruction type suffix demands.
/// The state space a memory instruction names, wherever its qualifiers put
/// it (`ld.global.f32`, `ld.relaxed.gpu.global.u32`).
fn state_space<'a>(parts: &[&'a str]) -> Result<&'a str, String> {
    parts
        .iter()
        .copied()
        .find(|part| matches!(*part, "global" | "shared" | "param" | "const" | "local"))
        .ok_or_else(|| format!("`{}` names no state space", parts.join(".")))
}

fn class_for_type(ty: &str) -> Option<&'static str> {
    match ty {
        "f32" => Some("f"),
        "f64" => Some("fd"),
        // A byte moves through a 32-bit register: a load zero-extends it, a
        // store writes the low byte. A narrow signed load sign-extends into
        // the same word (`ld.global.s8`, which the NVPTX backend emits for a
        // sign-extended byte load).
        "u32" | "s32" | "b32" | "tf32" | "u8" | "s8" | "s16" => Some("r"),
        "u64" | "s64" | "b64" => Some("rd"),
        "pred" => Some("p"),
        "b16" | "u16" | "bf16" | "f16" => Some("h"),
        _ => None,
    }
}

const SPECIALS: [&str; 7] = [
    "%tid.x", "%tid.y", "%tid.z", "%ctaid.x", "%ntid.x", "%laneid", "%ctaid.y",
];

/// Split `text` at top-level commas (outside braces and brackets).
fn operands(text: &str) -> Vec<String> {
    let mut parts = Vec::new();
    let mut depth = 0;
    let mut current = String::new();
    for c in text.chars() {
        match c {
            '{' | '[' => depth += 1,
            '}' | ']' => depth -= 1,
            ',' if depth == 0 => {
                parts.push(current.trim().to_owned());
                current.clear();
                continue;
            }
            _ => {}
        }
        current.push(c);
    }
    if !current.trim().is_empty() {
        parts.push(current.trim().to_owned());
    }
    parts
}

fn is_immediate(token: &str) -> bool {
    let body = token.strip_prefix('-').unwrap_or(token);
    !body.is_empty()
        && (body.chars().all(|c| c.is_ascii_digit())
            || (body.starts_with("0f") && body.len() == 10)
            || (body.starts_with("0d") && body.len() == 18)
            || (body.starts_with("0x") && body[2..].chars().all(|c| c.is_ascii_hexdigit())))
}

struct Entry<'a> {
    decls: BTreeMap<String, (String, u32)>,
    params: BTreeSet<String>,
    shared: &'a BTreeSet<String>,
    local_symbols: BTreeSet<String>,
    functions: &'a BTreeSet<String>,
    written: BTreeSet<String>,
    read: BTreeSet<String>,
}

impl Entry<'_> {
    /// Check `token` is a declared register of class `want` (or any class when
    /// `want` is `None`), and record it as read or written.
    fn reg(&mut self, token: &str, want: Option<&str>, write: bool) -> Result<(), String> {
        if SPECIALS.contains(&token) {
            return if write {
                Err(format!("write to special register {token}"))
            } else {
                Ok(())
            };
        }
        let Some(class) = class_of(token) else {
            return Err(format!("`{token}` is not a register"));
        };
        let Some((declared, count)) = self.decls.get(class).cloned() else {
            return Err(format!("register class of `{token}` is not declared"));
        };
        let number: u32 = token[1 + class.len()..]
            .parse()
            .map_err(|_| "bad register")?;
        if number >= count {
            return Err(format!("`{token}` is past its declared count {count}"));
        }
        let _ = declared;
        if let Some(want) = want
            && want != class
        {
            return Err(format!(
                "`{token}` has class {class}, the instruction needs {want}"
            ));
        }
        if write {
            self.written.insert(token.to_owned());
        } else {
            self.read.insert(token.to_owned());
        }
        Ok(())
    }

    /// A register of `want`'s class or an immediate.
    fn value(&mut self, token: &str, want: &str) -> Result<(), String> {
        if is_immediate(token) {
            Ok(())
        } else {
            self.reg(token, Some(want), false)
        }
    }

    /// An address operand `[%rd1]`, `[%rd1+8]`, `[param]`, `[param+4]`.
    fn address(&mut self, token: &str, space: &str) -> Result<(), String> {
        let inner = token
            .strip_prefix('[')
            .and_then(|t| t.strip_suffix(']'))
            .ok_or_else(|| format!("`{token}` is not an address"))?;
        let base = inner.split('+').next().unwrap_or(inner);
        match space {
            "param" => {
                if self.params.contains(base) {
                    Ok(())
                } else {
                    Err(format!("`{base}` is not a declared parameter"))
                }
            }
            "global" | "const" | "local" => self.reg(base, Some("rd"), false),
            "shared" => self.reg(base, Some("r"), false),
            other => Err(format!("unknown space {other}")),
        }
    }
}

/// Check one `.entry` (`is_entry`) or one `.func`.
fn check_entry(
    entry: &[String],
    shared: &BTreeSet<String>,
    functions: &BTreeSet<String>,
    is_entry: bool,
) -> Result<(), String> {
    let mut state = Entry {
        decls: BTreeMap::new(),
        params: BTreeSet::new(),
        shared,
        local_symbols: BTreeSet::new(),
        functions,
        written: BTreeSet::new(),
        read: BTreeSet::new(),
    };
    let mut labels = BTreeSet::new();
    let mut branches = Vec::new();
    let mut in_body = false;
    let mut depth = 0;
    let mut saw_maxntid = false;
    let mut saw_ret = false;
    for line in entry {
        if !in_body {
            if let Some(rest) = line.strip_prefix(".param") {
                // `.param .u64 name,` or `.param .align 8 .b8 name[8],`
                let name = rest
                    .trim_end_matches(',')
                    .split_whitespace()
                    .last()
                    .ok_or("bad param")?;
                state
                    .params
                    .insert(name.split('[').next().unwrap_or(name).to_owned());
            } else if line.starts_with(".maxntid") {
                saw_maxntid = true;
            } else if line == "{" {
                in_body = true;
                depth = 1;
            }
            continue;
        }
        // A nested block holds the parameters of a call.
        if line == "{" {
            depth += 1;
            continue;
        }
        if line == "}" {
            depth -= 1;
            if depth == 0 {
                break;
            }
            continue;
        }
        if let Some(rest) = line.strip_prefix(".param") {
            let name = rest
                .trim_end_matches(';')
                .split_whitespace()
                .last()
                .ok_or("bad param")?;
            state
                .params
                .insert(name.split('[').next().unwrap_or(name).to_owned());
            continue;
        }
        if line.starts_with(".reg") {
            // `.reg .b32 %r<12>;`
            let parts: Vec<&str> = line.trim_end_matches(';').split_whitespace().collect();
            let [_, ty, name] = parts[..] else {
                return Err(format!("bad register declaration: {line}"));
            };
            let (prefix, count) = name
                .strip_prefix('%')
                .and_then(|n| n.strip_suffix('>'))
                .and_then(|n| n.split_once('<'))
                .ok_or_else(|| format!("bad register declaration: {line}"))?;
            let count: u32 = count.parse().map_err(|_| "bad count")?;
            if count < 2 {
                return Err(format!("declares no registers: {line}"));
            }
            state
                .decls
                .insert(prefix.to_owned(), (ty.to_owned(), count));
            continue;
        }
        if line.starts_with(".local") {
            state.local_symbols.insert(array_decl_name(line, "local")?);
            continue;
        }
        if let Some(label) = line.strip_suffix(':') {
            if !labels.insert(label.to_owned()) {
                return Err(format!("label {label} defined twice"));
            }
            continue;
        }
        let Some(statement) = line.strip_suffix(';') else {
            return Err(format!("instruction without a semicolon: {line}"));
        };
        // A guard `@%p1 ` or `@!%p1 `.
        let statement = if let Some(rest) = statement.strip_prefix('@') {
            let (guard, rest) = rest.split_once(' ').ok_or("guard without an instruction")?;
            state.reg(guard.trim_start_matches('!'), Some("p"), false)?;
            rest
        } else {
            statement
        };
        let (mnemonic, rest) = statement.split_once(' ').unwrap_or((statement, ""));
        saw_ret |= mnemonic == "ret";
        check_instruction(&mut state, mnemonic, rest, &mut branches)
            .map_err(|e| format!("{e}: `{line}`"))?;
    }
    if is_entry && !saw_maxntid {
        return Err("entry without .maxntid".to_owned());
    }
    if !saw_ret {
        return Err("entry or function without ret".to_owned());
    }
    for target in branches {
        if !labels.contains(&target) {
            return Err(format!("branch to undefined label {target}"));
        }
    }
    for token in &state.read {
        if !state.written.contains(token) {
            return Err(format!("register {token} is read and never written"));
        }
    }
    Ok(())
}

#[allow(clippy::too_many_lines, reason = "one arm per instruction form")]
fn check_instruction(
    state: &mut Entry,
    mnemonic: &str,
    rest: &str,
    branches: &mut Vec<String>,
) -> Result<(), String> {
    let parts: Vec<&str> = mnemonic.split('.').collect();
    let ops = operands(rest);
    let ty = *parts.last().ok_or("empty mnemonic")?;
    let class = class_for_type(ty);
    let need = |n: usize| {
        if ops.len() == n {
            Ok(())
        } else {
            Err(format!("expects {n} operands, has {}", ops.len()))
        }
    };
    match parts[0] {
        "ret" => need(0),
        "call" => {
            // `call.uni (ret), function, (args)`: every name a parameter in
            // scope, the function one defined above.
            let text = rest.trim();
            let (ret, after) = text
                .strip_prefix('(')
                .and_then(|t| t.split_once(')'))
                .ok_or("a call without a return list")?;
            let (name, args) = after
                .trim_start_matches([',', ' '])
                .split_once(',')
                .ok_or("a call without arguments")?;
            let args = args
                .trim()
                .strip_prefix('(')
                .and_then(|t| t.strip_suffix(')'))
                .ok_or("a call argument list without parentheses")?;
            if !state.functions.contains(name.trim()) {
                return Err(format!("a call of undefined function {}", name.trim()));
            }
            for param in ret.split(',').chain(args.split(',')) {
                let param = param.trim();
                if !param.is_empty() && !state.params.contains(param) {
                    return Err(format!("`{param}` is not a declared parameter"));
                }
            }
            Ok(())
        }
        "bra" => {
            need(1)?;
            branches.push(ops[0].clone());
            Ok(())
        }
        "bar" if parts.get(1) == Some(&"red") => {
            need(3)?;
            state.reg(&ops[0], Some("p"), true)?;
            state.value(&ops[1], "r")?;
            state.reg(ops[2].trim_start_matches('!'), Some("p"), false)
        }
        "bar" | "fence" => Ok(()),
        "vote" => {
            need(3)?;
            state.reg(&ops[0], Some("p"), true)?;
            state.reg(ops[1].trim_start_matches('!'), Some("p"), false)?;
            state.value(&ops[2], "r")
        }
        "mov" => {
            need(2)?;
            let d = ops[0].as_str();
            let a = ops[1].as_str();
            if d.starts_with('{') {
                // Unpack `mov.b64 {lo, hi}, src`.
                let inner = operands(d.trim_start_matches('{').trim_end_matches('}'));
                for r in inner {
                    state.reg(&r, Some("r"), true)?;
                }
                return state.reg(a, None, false);
            }
            if a.starts_with('{') {
                let inner = operands(a.trim_start_matches('{').trim_end_matches('}'));
                for r in inner {
                    state.reg(&r, Some("r"), false)?;
                }
                return state.reg(d, None, true);
            }
            if matches!(ty, "b32" | "b64") && class_of(a).is_some() {
                // A bit cast between the integer and float registers of a width:
                // both sides must be registers of exactly that width.
                let width: &[&str] = if ty == "b32" {
                    &["r", "f"]
                } else {
                    &["rd", "fd"]
                };
                for token in [d, a] {
                    let class = class_of(token).unwrap_or_default();
                    if !width.contains(&class) {
                        return Err(format!("`{token}` is not a {ty} register"));
                    }
                }
                state.reg(d, None, true)?;
                return state.reg(a, None, false);
            }
            let class = class.ok_or("mov of an unknown type")?;
            state.reg(d, Some(class), true)?;
            if matches!(ty, "u32" | "u64")
                && (state.shared.contains(a) || state.local_symbols.contains(a))
            {
                return Ok(());
            }
            state.value(a, class)
        }
        "ld" => {
            need(2)?;
            let space = state_space(&parts)?;
            if parts.contains(&"v2") || parts.contains(&"v4") {
                let inner = operands(ops[0].trim_start_matches('{').trim_end_matches('}'));
                let class = if ty == "u16" && inner.iter().all(|r| class_of(r) == Some("r")) {
                    // PTX ISA allows vector `ld.u16` to zero-extend directly into 32-bit registers.
                    "r"
                } else {
                    class.ok_or("a vector ld of an unknown type")?
                };
                for r in inner {
                    state.reg(&r, Some(class), true)?;
                }
            } else if ty == "u16" && class_of(&ops[0]) == Some("r") {
                // PTX ISA allows `ld.u16` to zero-extend directly into a 32-bit register.
                state.reg(&ops[0], Some("r"), true)?;
            } else {
                state.reg(&ops[0], Some(class.ok_or("ld of an unknown type")?), true)?;
            }
            state.address(&ops[1], space)
        }
        "st" => {
            need(2)?;
            state.address(&ops[0], state_space(&parts)?)?;
            let class = class.ok_or("st of an unknown type")?;
            if parts.contains(&"v2") || parts.contains(&"v4") {
                let inner = operands(ops[1].trim_start_matches('{').trim_end_matches('}'));
                for r in inner {
                    state.reg(&r, Some(class), false)?;
                }
                Ok(())
            } else if ty == "u16" && class_of(&ops[1]) == Some("r") {
                // PTX ISA allows `st.u16` to store the low 16 bits of a 32-bit register.
                state.reg(&ops[1], Some("r"), false)
            } else {
                state.reg(&ops[1], Some(class), false)
            }
        }
        "cvta" => {
            need(2)?;
            state.reg(&ops[0], Some("rd"), true)?;
            state.reg(&ops[1], Some("rd"), false)
        }
        "cvt" => {
            need(2)?;
            // cvt[.rnd].dtype.stype
            let dt = parts[parts.len() - 2];
            let (dc, sc) = (
                class_for_type(dt).ok_or("cvt to an unknown type")?,
                class.ok_or("cvt from an unknown type")?,
            );
            state.reg(&ops[0], Some(dc), true)?;
            state.reg(&ops[1], Some(sc), false)
        }
        "setp" => {
            need(3)?;
            state.reg(&ops[0], Some("p"), true)?;
            let class = class.ok_or("setp of an unknown type")?;
            state.value(&ops[1], class)?;
            state.value(&ops[2], class)
        }
        "testp" => {
            need(2)?;
            state.reg(&ops[0], Some("p"), true)?;
            let class = class.ok_or("testp of an unknown type")?;
            state.reg(&ops[1], Some(class), false)
        }
        "selp" => {
            need(4)?;
            let class = class.ok_or("selp of an unknown type")?;
            state.reg(&ops[0], Some(class), true)?;
            state.value(&ops[1], class)?;
            state.value(&ops[2], class)?;
            state.reg(&ops[3], Some("p"), false)
        }
        "mad" if parts[1] == "wide" => {
            need(4)?;
            state.reg(&ops[0], Some("rd"), true)?;
            state.reg(&ops[1], Some("r"), false)?;
            state.value(&ops[2], "r")?;
            state.reg(&ops[3], Some("rd"), false)
        }
        "shfl" => {
            need(5)?;
            state.reg(&ops[0], Some("r"), true)?;
            state.reg(&ops[1], Some("r"), false)?;
            state.value(&ops[2], "r")?;
            state.value(&ops[3], "r")?;
            state.value(&ops[4], "r")
        }
        "atom" => {
            // A compare-and-swap takes the expected and the new value.
            let cas = parts.contains(&"cas");
            need(if cas { 4 } else { 3 })?;
            let class = class.ok_or("atomic of an unknown type")?;
            state.reg(&ops[0], Some(class), true)?;
            state.address(&ops[1], state_space(&parts)?)?;
            for operand in &ops[2..] {
                state.reg(operand, Some(class), false)?;
            }
            Ok(())
        }
        "dp4a" => {
            need(4)?;
            state.reg(&ops[0], Some("r"), true)?;
            for operand in &ops[1..] {
                state.value(operand, "r")?;
            }
            Ok(())
        }
        "mma" => {
            need(4)?;
            for (index, group) in ops.iter().enumerate() {
                let inner = operands(group.trim_start_matches('{').trim_end_matches('}'));
                let want = if matches!(index, 0 | 3) { "f" } else { "r" };
                for r in inner {
                    state.reg(&r, Some(want), index == 0)?;
                }
            }
            Ok(())
        }
        "add" | "sub" | "addc" | "subc" | "mul" | "div" | "rem" | "min" | "max" | "and" | "or"
        | "xor" | "shl" | "shr" | "neg" | "abs" | "not" | "sqrt" | "fma" | "mad" => {
            let class = class.ok_or("arithmetic of an unknown type")?;
            let want = match parts[0] {
                "neg" | "abs" | "not" | "sqrt" => 2,
                "fma" | "mad" => 4,
                _ => 3,
            };
            need(want)?;
            state.reg(&ops[0], Some(class), true)?;
            for (index, operand) in ops[1..].iter().enumerate() {
                // A shift count is a 32-bit register whatever the width shifted.
                let want = if matches!(parts[0], "shl" | "shr") && index == 1 {
                    "r"
                } else {
                    class
                };
                state.value(operand, want)?;
            }
            Ok(())
        }
        // The count of leading zeros: a 32-bit result of a 32- or 64-bit operand.
        "clz" => {
            need(2)?;
            let class = class.ok_or("clz of an unknown type")?;
            state.reg(&ops[0], Some("r"), true)?;
            state.value(&ops[1], class)
        }
        // The approximate unary functions of the `relaxed` tier.
        "ex2" | "lg2" | "sin" | "cos" | "tanh" | "rsqrt" => {
            need(2)?;
            state.reg(&ops[0], Some("f"), true)?;
            state.value(&ops[1], "f")
        }
        other => Err(format!("unknown opcode `{other}`")),
    }
}
