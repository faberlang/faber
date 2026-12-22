//! The printed PTX of every expansion runs, in a small interpreter written
//! here from the PTX ISA's definitions of the instructions, to the same bits as
//! the reference evaluator. No GPU is needed: this checks that the printer's
//! one-instruction-per-operation lowering means what the program means.

use faber_emit_cuda::expand::lines;
use radix_kir_math::Function;
use radix_kir_math::eval::Evaluator;
use radix_kir_math::ir::Ty;
use std::collections::HashMap;

/// Registers hold bit patterns; a predicate is 0 or 1.
struct Machine {
    regs: HashMap<String, u64>,
}

impl Machine {
    fn operand(&self, text: &str) -> u64 {
        if text.starts_with('%') {
            // A register written only inside a skipped guard block is read
            // (by the select that merges the block) as zero here; the lint
            // checks each is written somewhere.
            self.regs.get(text).copied().unwrap_or(0)
        } else if let Some(hex) = text.strip_prefix("0f") {
            u64::from(u32::from_str_radix(hex, 16).unwrap())
        } else if let Some(hex) = text.strip_prefix("0d") {
            u64::from_str_radix(hex, 16).unwrap()
        } else if let Ok(value) = text.parse::<i64>() {
            value as u64
        } else if let Ok(value) = text.parse::<u64>() {
            value
        } else {
            panic!("operand {text}")
        }
    }

    /// Run `lines` in order, taking `@!%p bra L` to the line `L:`.
    fn run_all(&mut self, lines: &[String]) {
        let mut pc = 0;
        while pc < lines.len() {
            let line = lines[pc].as_str();
            if line.ends_with(':') {
                pc += 1;
            } else if let Some(rest) = line.strip_prefix("@!") {
                let (predicate, target) = rest
                    .trim_end_matches(';')
                    .split_once(" bra ")
                    .expect("a guarded branch");
                if self.operand(predicate) == 0 {
                    let label = format!("{target}:");
                    pc = lines
                        .iter()
                        .position(|l| *l == label)
                        .expect("a defined label");
                } else {
                    pc += 1;
                }
            } else {
                self.run(line);
                pc += 1;
            }
        }
    }

    fn run(&mut self, line: &str) {
        let line = line.trim_end_matches(';');
        let (opcode, rest) = line.split_once(' ').unwrap();
        let operands: Vec<&str> = rest.split(", ").collect();
        let dest = operands[0].to_owned();
        let arg = |n: usize| self.operand(operands[n]);
        let f32_ = |n: usize| f32::from_bits(arg(n) as u32);
        let f64_ = |n: usize| f64::from_bits(arg(n));
        let word = |n: usize| arg(n) as u32;
        let parts: Vec<&str> = opcode.split('.').collect();
        let bits32 = |x: f32| u64::from(x.to_bits());
        let w = |x: u32| u64::from(x);
        let result: u64 = match parts.as_slice() {
            ["mov", _] => arg(1),
            ["add", "rn", "f32"] => bits32(f32_(1) + f32_(2)),
            ["add", "rn", "f64"] => (f64_(1) + f64_(2)).to_bits(),
            ["sub", "rn", "f32"] => bits32(f32_(1) - f32_(2)),
            ["sub", "rn", "f64"] => (f64_(1) - f64_(2)).to_bits(),
            ["mul", "rn", "f32"] => bits32(f32_(1) * f32_(2)),
            ["mul", "rn", "f64"] => (f64_(1) * f64_(2)).to_bits(),
            ["div", "rn", "f32"] => bits32(f32_(1) / f32_(2)),
            ["div", "rn", "f64"] => (f64_(1) / f64_(2)).to_bits(),
            ["fma", "rn", "f32"] => bits32(f32_(1).mul_add(f32_(2), f32_(3))),
            ["fma", "rn", "f64"] => f64_(1).mul_add(f64_(2), f64_(3)).to_bits(),
            ["neg", "f32"] => bits32(-f32_(1)),
            ["neg", "f64"] => (-f64_(1)).to_bits(),
            ["abs", "f32"] => bits32(f32_(1).abs()),
            ["abs", "f64"] => f64_(1).abs().to_bits(),
            ["sqrt", "rn", "f32"] => bits32(f32_(1).sqrt()),
            ["sqrt", "rn", "f64"] => f64_(1).sqrt().to_bits(),
            ["cvt", "rni", "f32", "f32"] => bits32(f32_(1).round_ties_even()),
            ["cvt", "rni", "f64", "f64"] => f64_(1).round_ties_even().to_bits(),
            ["add", "u32" | "s32"] => w(word(1).wrapping_add(word(2))),
            ["sub", "u32" | "s32"] => w(word(1).wrapping_sub(word(2))),
            ["add", "u64"] => arg(1).wrapping_add(arg(2)),
            ["sub", "u64"] => arg(1).wrapping_sub(arg(2)),
            ["mul", "lo", "u32" | "s32"] => w(word(1).wrapping_mul(word(2))),
            ["mul", "lo", "u64"] => arg(1).wrapping_mul(arg(2)),
            ["mul", "hi", "u32"] => w(((arg(1) * arg(2)) >> 32) as u32),
            ["mul", "hi", "u64"] => ((u128::from(arg(1)) * u128::from(arg(2))) >> 64) as u64,
            ["and", "b32" | "b64" | "pred"] => arg(1) & arg(2),
            ["or", "b32" | "b64" | "pred"] => arg(1) | arg(2),
            ["xor", "b32" | "b64" | "pred"] => arg(1) ^ arg(2),
            ["not", "pred"] => u64::from(arg(1) == 0),
            ["not", "b32"] => w(!word(1)),
            ["not", "b64"] => !arg(1),
            ["shl", "b32"] => w(word(1)
                .checked_shl(word(2))
                .filter(|_| word(2) < 32)
                .unwrap_or(0)),
            ["shl", "b64"] => arg(1)
                .checked_shl(word(2))
                .filter(|_| word(2) < 64)
                .unwrap_or(0),
            ["shr", "u32"] => w(word(1)
                .checked_shr(word(2))
                .filter(|_| word(2) < 32)
                .unwrap_or(0)),
            ["shr", "s32"] => w((word(1).cast_signed() >> word(2).min(31)).cast_unsigned()),
            ["shr", "u64"] => arg(1)
                .checked_shr(word(2))
                .filter(|_| word(2) < 64)
                .unwrap_or(0),
            ["setp", cmp, ty] => {
                let holds = match *ty {
                    "f32" => compare(cmp, f32_(1).partial_cmp(&f32_(2))),
                    "f64" => compare(cmp, f64_(1).partial_cmp(&f64_(2))),
                    "s32" => compare(
                        cmp,
                        word(1).cast_signed().partial_cmp(&word(2).cast_signed()),
                    ),
                    "u32" => compare(cmp, word(1).partial_cmp(&word(2))),
                    "u64" => compare(cmp, arg(1).partial_cmp(&arg(2))),
                    other => panic!("setp type {other}"),
                };
                u64::from(holds)
            }
            ["selp", _] => {
                if arg(3) != 0 {
                    arg(1)
                } else {
                    arg(2)
                }
            }
            ["cvt", "rni", "s32", "f32"] => w(f32_(1).round_ties_even() as i32 as u32),
            ["cvt", "rni", "s32", "f64"] => w(f64_(1).round_ties_even() as i32 as u32),
            ["cvt", "rn", "f32", "s32"] => bits32(word(1).cast_signed() as f32),
            ["cvt", "rn", "f64", "s32"] => f64::from(word(1).cast_signed()).to_bits(),
            ["cvt", "rn", "f64", "u32"] => f64::from(word(1)).to_bits(),
            ["cvt", "f64", "f32"] => f64::from(f32_(1)).to_bits(),
            ["cvt", "rn", "f32", "f64"] => bits32(f64_(1) as f32),
            ["cvt", "u64", "u32"] => w(word(1)),
            ["cvt", "s64", "s32"] => i64::from(word(1).cast_signed()) as u64,
            ["cvt", "u32", "u64"] => w(arg(1) as u32),
            other => panic!("opcode {other:?}"),
        };
        self.regs.insert(dest, result);
    }
}

/// PTX `setp` comparison names; an unordered pair (`None`) satisfies only `neu`.
fn compare(name: &str, ordering: Option<std::cmp::Ordering>) -> bool {
    use std::cmp::Ordering::{Equal, Greater, Less};
    match (name, ordering) {
        ("neu", None) => true,
        (_, None) => false,
        ("eq", Some(o)) => o == Equal,
        ("ne" | "neu", Some(o)) => o != Equal,
        ("lt", Some(o)) => o == Less,
        ("le", Some(o)) => o != Greater,
        ("gt", Some(o)) => o == Greater,
        ("ge", Some(o)) => o != Less,
        _ => panic!("comparison {name}"),
    }
}

fn nan_or_equal(a: u32, b: u32) -> bool {
    a == b || (f32::from_bits(a).is_nan() && f32::from_bits(b).is_nan())
}

#[test]
fn printed_ptx_matches_the_evaluator_bit_for_bit() {
    let mut samples: Vec<f32> = vec![
        0.0,
        -0.0,
        1.0,
        -1.0,
        0.5,
        88.7,
        -103.9,
        -104.5,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        f32::MAX,
        f32::MIN_POSITIVE,
        f32::from_bits(1),
        f32::from_bits(0x007f_ffff),
    ];
    // A spread over every exponent and both signs.
    let stride = 0x0001_0001_u32 | 1;
    let mut bits = 0u32;
    for _ in 0..20_000 {
        samples.push(f32::from_bits(bits));
        bits = bits.wrapping_add(stride.wrapping_mul(0x9e37));
    }
    for function in Function::ALL {
        let prog = function.expand_f32();
        let (text, outputs) = lines(&prog);
        assert_eq!(outputs.len(), 1);
        assert_eq!(outputs[0].1, Ty::F32);
        let mut evaluator = Evaluator::new();
        for (index, x) in samples.iter().enumerate() {
            // A second operand (pow's exponent) from the same spread, offset.
            let y = samples[(index * 7 + 3) % samples.len()];
            let mut machine = Machine {
                regs: HashMap::new(),
            };
            machine
                .regs
                .insert("%f1".to_owned(), u64::from(x.to_bits()));
            let mut inputs = vec![u64::from(x.to_bits())];
            if function.arity() == 2 {
                machine
                    .regs
                    .insert("%f2".to_owned(), u64::from(y.to_bits()));
                inputs.push(u64::from(y.to_bits()));
            }
            machine.run_all(&text);
            let got = machine.regs[&outputs[0].0] as u32;
            let want = evaluator.run(&prog, &inputs)[0] as u32;
            assert!(
                nan_or_equal(got, want),
                "{} of {x:e}, {y:e}: ptx {got:#010x}, evaluator {want:#010x}",
                function.name()
            );
        }
    }
}

#[test]
fn every_expansion_instruction_is_exactly_rounded() {
    for function in Function::ALL {
        let (text, _) = lines(&function.expand_f32());
        for line in &text {
            let opcode = line.split(' ').next().unwrap();
            // No contractible form and no flush-to-zero anywhere.
            assert!(
                !opcode.contains("ftz") && !opcode.contains("approx"),
                "{line}"
            );
            if ["add", "sub", "mul", "div", "fma", "sqrt"]
                .iter()
                .any(|name| opcode.starts_with(&format!("{name}.")) && opcode.ends_with("f32"))
            {
                assert!(opcode.contains(".rn."), "{line}");
            }
        }
    }
}

#[test]
fn printed_f64_ptx_matches_the_evaluator_bit_for_bit() {
    let mut samples: Vec<f64> = vec![
        0.0,
        -0.0,
        1.0,
        -1.0,
        0.5,
        709.7,
        -745.0,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
        f64::MAX,
        f64::MIN_POSITIVE,
        f64::from_bits(1),
    ];
    let mut bits = 0u64;
    for _ in 0..4_000 {
        samples.push(f64::from_bits(bits));
        bits = bits.wrapping_add(0x0001_2345_6789_abcd);
    }
    for function in Function::ALL {
        let Some(prog) = function.expand_f64() else {
            continue;
        };
        let (text, outputs) = lines(&prog);
        assert_eq!(outputs[0].1, Ty::F64);
        let mut evaluator = Evaluator::new();
        for x in &samples {
            let mut machine = Machine {
                regs: HashMap::new(),
            };
            machine.regs.insert("%fd1".to_owned(), x.to_bits());
            machine.run_all(&text);
            let got = machine.regs[&outputs[0].0];
            let want = evaluator.f64(&prog, *x).to_bits();
            assert!(
                got == want || (f64::from_bits(got).is_nan() && f64::from_bits(want).is_nan()),
                "{} of {x:e}: ptx {got:#018x}, evaluator {want:#018x}",
                function.name()
            );
        }
    }
}

/// Sine and cosine take both reductions: the Cody-Waite one below 2^20 and the
/// integer Payne-Hanek one above, which a stride over bit patterns never reaches.
#[test]
fn printed_f64_trig_ptx_matches_the_evaluator_on_both_reductions() {
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut samples = vec![
        1048575.9,
        1048576.0,
        1e22,
        -1e22,
        6_381_956_970_095_103.0 * 2f64.powi(797),
    ];
    for _ in 0..3_000 {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let exponent = 1000 + (state >> 40) % 1047;
        let mantissa = state.rotate_left(17) & 0x000f_ffff_ffff_ffff;
        let sign = (state >> 63) << 63;
        samples.push(f64::from_bits(sign | (exponent << 52) | mantissa));
    }
    for function in [Function::Sin, Function::Cos] {
        let prog = function.expand_f64().expect("an f64 expansion");
        let (text, outputs) = lines(&prog);
        let mut evaluator = Evaluator::new();
        for x in &samples {
            let mut machine = Machine {
                regs: HashMap::new(),
            };
            machine.regs.insert("%fd1".to_owned(), x.to_bits());
            machine.run_all(&text);
            let got = machine.regs[&outputs[0].0];
            let want = evaluator.f64(&prog, *x).to_bits();
            assert!(
                got == want || (f64::from_bits(got).is_nan() && f64::from_bits(want).is_nan()),
                "{} of {x:e}: ptx {got:#018x}, evaluator {want:#018x}",
                function.name()
            );
        }
    }
}

#[test]
fn a_select_of_predicates_prints_instructions_ptx_has() {
    use radix_kir_math::ir::Builder;
    // select(x < 0, y < 1, y > 1)
    let mut b = Builder::new(&[Ty::F32, Ty::F32]);
    let (x, y) = (b.input(0), b.input(1));
    let zero = b.f32(0.0);
    let one = b.f32(1.0);
    let cond = b.lt(x, zero);
    let (a, c) = (b.lt(y, one), b.gt(y, one));
    let chosen = b.select(cond, a, c);
    let prog = b.finish(&[chosen]);
    let (text, outputs) = lines(&prog);
    // PTX has no `selp` on predicates.
    assert!(
        text.iter().all(|line| !line.contains("selp.pred")),
        "{text:?}"
    );
    let mut evaluator = Evaluator::new();
    for x in [-1.0f32, 0.0, 1.0, f32::NAN] {
        for y in [0.5f32, 1.0, 2.0] {
            let mut machine = Machine {
                regs: HashMap::new(),
            };
            machine
                .regs
                .insert("%f1".to_owned(), u64::from(x.to_bits()));
            machine
                .regs
                .insert("%f2".to_owned(), u64::from(y.to_bits()));
            machine.run_all(&text);
            let got = machine.regs[&outputs[0].0];
            let want = evaluator.run(&prog, &[u64::from(x.to_bits()), u64::from(y.to_bits())])[0];
            assert_eq!(got, want, "select on x = {x}, y = {y}");
        }
    }
}
