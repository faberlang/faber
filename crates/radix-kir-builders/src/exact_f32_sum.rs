//! Exact binary32 sums in binary64 floating-point expansions.
//!
//! Each finite binary32 input is an integer multiple of 2^-149. With at most
//! the KIR index limit inputs, its exact sum spans fewer than 320 bits. Eight
//! nonoverlapping binary64 partials are therefore sufficient. Insertion and
//! final rounding use error-free FastTwoSum and a round-to-odd intermediate.

use radix_kir::build::expr::{
    add, and, bit_and, bitcast, convert, eq, gt, lit_bool, lit_f64, lit_u32, lit_u64, lt, ne, neg,
    not, or, select, sub,
};
use radix_kir::build::{KernelBuilder, Local};
use radix_kir::{Expr, ScalarType};

const PARTIALS: usize = 8;

#[doc(hidden)]
pub struct ExactF32Sum {
    parts: [Local; PARTIALS],
    count: Local,
    nan: Local,
    positive: Local,
    negative: Local,
}

impl ExactF32Sum {
    #[doc(hidden)]
    pub fn new(k: &mut KernelBuilder) -> Self {
        Self {
            parts: std::array::from_fn(|_| k.var(ScalarType::F64, lit_f64(0.0))),
            count: k.var(ScalarType::U32, lit_u32(0)),
            nan: k.var(ScalarType::Bool, lit_bool(false)),
            positive: k.var(ScalarType::Bool, lit_bool(false)),
            negative: k.var(ScalarType::Bool, lit_bool(false)),
        }
    }

    fn set_part(&self, k: &mut KernelBuilder, index: Expr, value: Expr) {
        for (i, part) in self.parts.iter().enumerate() {
            k.if_then(eq(index.clone(), lit_u32(i as u32)), |k| {
                k.assign(*part, value.clone())
            });
        }
    }

    #[doc(hidden)]
    pub fn add(&self, k: &mut KernelBuilder, value: Expr) {
        let value = k.bind(radix_kir::build::expr::convert(value, ScalarType::F64));
        k.assign(
            self.nan,
            or(self.nan.get(), ne(value.clone(), value.clone())),
        );
        k.assign(
            self.positive,
            or(
                self.positive.get(),
                eq(value.clone(), lit_f64(f64::INFINITY)),
            ),
        );
        k.assign(
            self.negative,
            or(
                self.negative.get(),
                eq(value.clone(), lit_f64(f64::NEG_INFINITY)),
            ),
        );
        k.if_then(
            and(
                lt(value.clone(), lit_f64(f64::INFINITY)),
                gt(value.clone(), lit_f64(f64::NEG_INFINITY)),
            ),
            |k| {
                let x = k.var(ScalarType::F64, value);
                let next = k.var(ScalarType::U32, lit_u32(0));
                for (i, part) in self.parts.iter().enumerate() {
                    k.if_then(lt(lit_u32(i as u32), self.count.get()), |k| {
                        let a = x.get();
                        let b = part.get();
                        let abs = |v: Expr| select(lt(v.clone(), lit_f64(0.0)), neg(v.clone()), v);
                        let swap = lt(abs(a.clone()), abs(b.clone()));
                        let large = k.bind(select(swap.clone(), b.clone(), a.clone()));
                        let small = k.bind(select(swap, a, b));
                        let hi = k.bind(add(large.clone(), small.clone()));
                        let lo = k.bind(sub(small, sub(hi.clone(), large)));
                        k.if_then(ne(lo.clone(), lit_f64(0.0)), |k| {
                            self.set_part(k, next.get(), lo);
                            k.assign(next, add(next.get(), lit_u32(1)));
                        });
                        k.assign(x, hi);
                    });
                }
                self.set_part(k, next.get(), x.get());
                k.assign(self.count, add(next.get(), lit_u32(1)));
            },
        );
    }

    #[doc(hidden)]
    pub fn total(&self, k: &mut KernelBuilder) -> Expr {
        let hi = k.var(ScalarType::F64, lit_f64(0.0));
        let lo = k.var(ScalarType::F64, lit_f64(0.0));
        let stopped = k.var(ScalarType::Bool, lit_bool(false));
        for (i, part) in self.parts.iter().enumerate().rev() {
            k.if_then(
                and(not(stopped.get()), lt(lit_u32(i as u32), self.count.get())),
                |k| {
                    let x = k.bind(hi.get());
                    let y = k.bind(part.get());
                    let sum = k.bind(add(x.clone(), y.clone()));
                    let err = k.bind(sub(y, sub(sum.clone(), x)));
                    k.assign(hi, sum);
                    k.assign(lo, err.clone());
                    k.if_then(ne(err, lit_f64(0.0)), |k| {
                        k.assign(stopped, lit_bool(true));
                    });
                },
            );
        }
        // A nearest-even binary64 followed by binary32 can double-round at a
        // binary32 midpoint. Instead make an inexact intermediate odd: its
        // low bit records all discarded expansion terms. Since binary64 has
        // more than one extra precision bit, the final nearest-even cast then
        // makes exactly the same decision as rounding the expansion to f32.
        // At the first nonzero FastTwoSum error, its sign is the sign of the
        // entire remaining tail (the partials are nonoverlapping).
        let bits = k.bind(bitcast(hi.get(), ScalarType::U64));
        let inexact_even = and(
            stopped.get(),
            eq(bit_and(bits.clone(), lit_u64(1)), lit_u64(0)),
        );
        k.if_then(inexact_even, |k| {
            let away = eq(lt(hi.get(), lit_f64(0.0)), lt(lo.get(), lit_f64(0.0)));
            let odd_bits = select(
                away,
                add(bits.clone(), lit_u64(1)),
                sub(bits.clone(), lit_u64(1)),
            );
            k.assign(hi, bitcast(odd_bits, ScalarType::F64));
        });
        convert(
            select(
                or(
                    self.nan.get(),
                    and(self.positive.get(), self.negative.get()),
                ),
                lit_f64(f64::NAN),
                select(
                    self.positive.get(),
                    lit_f64(f64::INFINITY),
                    select(self.negative.get(), lit_f64(f64::NEG_INFINITY), hi.get()),
                ),
            ),
            ScalarType::F32,
        )
    }
}
