//! The reference evaluator: runs a [`Prog`] on the host, bit for bit.
//!
//! Values are 64-bit words holding the value's bit pattern (an `f32` in the
//! low 32 bits, a word zero-extended). Host `f32` and `f64` operations are
//! IEEE 754, `f32::mul_add` is a true fused multiply-add, and nothing here
//! contracts or flushes, so a result is what any executor of the exact
//! operations produces.

use crate::ir::{Cmp, Op, Prog, Ty};

/// An evaluator with reusable register storage.
#[derive(Debug, Default)]
pub struct Evaluator {
    regs: Vec<u64>,
}

fn f32_of(bits: u64) -> f32 {
    f32::from_bits(bits as u32)
}

fn f64_of(bits: u64) -> f64 {
    f64::from_bits(bits)
}

fn bits_f32(value: f32) -> u64 {
    u64::from(value.to_bits())
}

fn word(value: u32) -> u64 {
    u64::from(value)
}

fn compare<T: PartialOrd>(op: Cmp, a: T, b: T) -> bool {
    match op {
        Cmp::Eq => a == b,
        Cmp::Ne => a != b,
        Cmp::Lt => a < b,
        Cmp::Le => a <= b,
        Cmp::Gt => a > b,
        Cmp::Ge => a >= b,
    }
}

impl Evaluator {
    pub fn new() -> Self {
        Self::default()
    }

    /// Run `prog` on `inputs` (bit patterns) and return the output bit patterns.
    pub fn run(&mut self, prog: &Prog, inputs: &[u64]) -> Vec<u64> {
        assert_eq!(inputs.len(), prog.inputs.len());
        self.regs.clear();
        self.regs.resize(prog.ops.len(), 0);
        let mut index = 0;
        while index < prog.ops.len() {
            let op = prog.ops[index];
            if let Op::Guard(cond, len) = op {
                // A skipped block leaves its registers zero.
                if self.regs[cond.0 as usize] == 0 {
                    index += len as usize;
                }
                index += 1;
                continue;
            }
            let ty = prog.tys[index];
            self.regs[index] = self.step(prog, op, ty, inputs);
            index += 1;
        }
        prog.outputs
            .iter()
            .map(|v| self.regs[v.0 as usize])
            .collect()
    }

    /// Run a one-input, one-output `f32` program.
    pub fn f32(&mut self, prog: &Prog, x: f32) -> f32 {
        f32_of(self.run(prog, &[bits_f32(x)])[0])
    }

    /// Run a two-input, one-output `f32` program.
    pub fn f32x2(&mut self, prog: &Prog, x: f32, y: f32) -> f32 {
        f32_of(self.run(prog, &[bits_f32(x), bits_f32(y)])[0])
    }

    /// Run a one-input, one-output `f64` program.
    pub fn f64(&mut self, prog: &Prog, x: f64) -> f64 {
        f64_of(self.run(prog, &[x.to_bits()])[0])
    }

    /// Run a two-input, one-output `f64` program.
    pub fn f64x2(&mut self, prog: &Prog, x: f64, y: f64) -> f64 {
        f64_of(self.run(prog, &[x.to_bits(), y.to_bits()])[0])
    }

    #[allow(clippy::too_many_lines, reason = "one arm per operation")]
    fn step(&self, prog: &Prog, op: Op, ty: Ty, inputs: &[u64]) -> u64 {
        let r = |v: crate::ir::V| self.regs[v.0 as usize];
        let ty_of = |v: crate::ir::V| prog.tys[v.0 as usize];
        match op {
            Op::Input(n) => inputs[n as usize],
            Op::ConstFloat(bits) | Op::ConstInt(bits) => bits,
            Op::Add(a, b) => match ty {
                Ty::F32 => bits_f32(f32_of(r(a)) + f32_of(r(b))),
                Ty::F64 => (f64_of(r(a)) + f64_of(r(b))).to_bits(),
                Ty::U64 => r(a).wrapping_add(r(b)),
                _ => word((r(a) as u32).wrapping_add(r(b) as u32)),
            },
            Op::Sub(a, b) => match ty {
                Ty::F32 => bits_f32(f32_of(r(a)) - f32_of(r(b))),
                Ty::F64 => (f64_of(r(a)) - f64_of(r(b))).to_bits(),
                Ty::U64 => r(a).wrapping_sub(r(b)),
                _ => word((r(a) as u32).wrapping_sub(r(b) as u32)),
            },
            Op::Mul(a, b) => match ty {
                Ty::F32 => bits_f32(f32_of(r(a)) * f32_of(r(b))),
                _ => (f64_of(r(a)) * f64_of(r(b))).to_bits(),
            },
            Op::Div(a, b) => match ty {
                Ty::F32 => bits_f32(f32_of(r(a)) / f32_of(r(b))),
                _ => (f64_of(r(a)) / f64_of(r(b))).to_bits(),
            },
            Op::Fma(a, b, c) => match ty {
                Ty::F32 => bits_f32(f32_of(r(a)).mul_add(f32_of(r(b)), f32_of(r(c)))),
                _ => f64_of(r(a)).mul_add(f64_of(r(b)), f64_of(r(c))).to_bits(),
            },
            Op::Neg(a) => match ty {
                Ty::F32 => bits_f32(-f32_of(r(a))),
                _ => (-f64_of(r(a))).to_bits(),
            },
            Op::Abs(a) => match ty {
                Ty::F32 => bits_f32(f32_of(r(a)).abs()),
                _ => f64_of(r(a)).abs().to_bits(),
            },
            Op::Sqrt(a) => match ty {
                Ty::F32 => bits_f32(f32_of(r(a)).sqrt()),
                _ => f64_of(r(a)).sqrt().to_bits(),
            },
            Op::RoundEven(a) => match ty {
                Ty::F32 => bits_f32(f32_of(r(a)).round_ties_even()),
                _ => f64_of(r(a)).round_ties_even().to_bits(),
            },
            Op::MulLo(a, b) => match ty {
                Ty::U64 => r(a).wrapping_mul(r(b)),
                _ => word((r(a) as u32).wrapping_mul(r(b) as u32)),
            },
            Op::MulHi(a, b) => match ty {
                Ty::U64 => ((u128::from(r(a)) * u128::from(r(b))) >> 64) as u64,
                _ => word(((r(a) * r(b)) >> 32) as u32),
            },
            Op::And(a, b) => r(a) & r(b),
            Op::Or(a, b) => r(a) | r(b),
            Op::Xor(a, b) => r(a) ^ r(b),
            Op::Not(a) => match ty {
                Ty::Bool => u64::from(r(a) == 0),
                Ty::U64 => !r(a),
                _ => word(!(r(a) as u32)),
            },
            Op::Shl(a, n) => {
                let count = r(n) as u32;
                match ty {
                    Ty::U64 => r(a).checked_shl(count).filter(|_| count < 64).unwrap_or(0),
                    _ => (r(a) as u32)
                        .checked_shl(count)
                        .filter(|_| count < 32)
                        .map_or(0, word),
                }
            }
            Op::Shr(a, n) => {
                let count = r(n) as u32;
                match ty {
                    Ty::U64 => r(a).checked_shr(count).filter(|_| count < 64).unwrap_or(0),
                    Ty::I32 => word(((r(a) as u32).cast_signed() >> count.min(31)).cast_unsigned()),
                    _ => (r(a) as u32)
                        .checked_shr(count)
                        .filter(|_| count < 32)
                        .map_or(0, word),
                }
            }
            Op::Cmp(op, a, b) => {
                let holds = match ty_of(a) {
                    Ty::F32 => compare(op, f32_of(r(a)), f32_of(r(b))),
                    Ty::F64 => compare(op, f64_of(r(a)), f64_of(r(b))),
                    Ty::I32 => {
                        compare(op, (r(a) as u32).cast_signed(), (r(b) as u32).cast_signed())
                    }
                    _ => compare(op, r(a), r(b)),
                };
                u64::from(holds)
            }
            Op::Select(c, a, b) => {
                if r(c) != 0 {
                    r(a)
                } else {
                    r(b)
                }
            }
            Op::Convert(a, to) => match (ty_of(a), to) {
                (Ty::F32, Ty::I32) => word(f32_of(r(a)).round_ties_even() as i32 as u32),
                (Ty::F32, Ty::F64) => f64::from(f32_of(r(a))).to_bits(),
                (Ty::F64, Ty::F32) => bits_f32(f64_of(r(a)) as f32),
                (Ty::F64, Ty::I32) => word(f64_of(r(a)).round_ties_even() as i32 as u32),
                (Ty::I32, Ty::F32) => bits_f32((r(a) as u32).cast_signed() as f32),
                (Ty::I32, Ty::F64) => f64::from((r(a) as u32).cast_signed()).to_bits(),
                (Ty::U32, Ty::F64) => f64::from(r(a) as u32).to_bits(),
                (Ty::U32, Ty::U64) => r(a),
                (Ty::I32, Ty::U64) => i64::from((r(a) as u32).cast_signed()) as u64,
                (Ty::U64, Ty::U32 | Ty::I32) => word(r(a) as u32),
                (from, to) if from == to => r(a),
                (from, to) => panic!("no conversion {from:?} to {to:?}"),
            },
            Op::Bitcast(a, _) => r(a),
            Op::Guard(..) => unreachable!("handled by the caller"),
        }
    }
}
