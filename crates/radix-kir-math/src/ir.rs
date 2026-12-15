//! The straight-line program an expansion is written in.
//!
//! A [`Prog`] is a list of exactly rounded operations over typed values. There
//! is no control flow and no memory: special cases are selects, so the same
//! program runs identically in every lane. Every operation has one meaning on
//! every executor that implements IEEE 754 (the reference evaluator, a PTX
//! interpreter, a GPU): `Add`, `Sub`, `Mul`, `Div` and `Sqrt` round to nearest
//! even, `Fma` is fused, nothing contracts, and nothing flushes subnormals.

/// A value type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Ty {
    F32,
    F64,
    /// A 32-bit integer read as unsigned.
    U32,
    /// A 32-bit integer read as signed.
    I32,
    /// A 64-bit integer read as unsigned.
    U64,
    Bool,
}

impl Ty {
    pub const fn is_float(self) -> bool {
        matches!(self, Self::F32 | Self::F64)
    }

    pub const fn is_word(self) -> bool {
        matches!(self, Self::U32 | Self::I32)
    }
}

/// The index of the value an operation produced.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct V(pub u32);

/// A comparison. For floats every relation but `Ne` is false when an operand
/// is NaN and `Ne` is true, as in PTX `setp.{eq,neu,lt,le,gt,ge}`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Cmp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

/// One operation. Operand types are checked by the [`Builder`], which records
/// each result's type in [`Prog::tys`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Op {
    /// The `n`th input.
    Input(u32),
    /// A float constant, by bit pattern (an `f32` in the low 32 bits for `F32`).
    ConstFloat(u64),
    /// An integer constant, by bit pattern.
    ConstInt(u64),
    /// Float addition, or integer addition modulo the width.
    Add(V, V),
    /// Float subtraction, or integer subtraction modulo the width.
    Sub(V, V),
    Mul(V, V),
    /// Float division (`div.rn`).
    Div(V, V),
    /// A fused multiply-add: `a * b + c` with one rounding.
    Fma(V, V, V),
    Neg(V),
    Abs(V),
    /// Correctly rounded square root.
    Sqrt(V),
    /// A float rounded to an integral float, ties to even (`cvt.rni.f.f`).
    RoundEven(V),
    /// Integer `a * b` modulo the width (`mul.lo`).
    MulLo(V, V),
    /// The high half of an unsigned product at the width (`mul.hi.u32`, `mul.hi.u64`).
    MulHi(V, V),
    And(V, V),
    Or(V, V),
    Xor(V, V),
    Not(V),
    /// A shift left; a count of the width or more gives zero.
    Shl(V, V),
    /// A right shift: logical for `U32` and `U64`, arithmetic for `I32`. A
    /// count of the width or more gives zero (or the sign for `I32`).
    Shr(V, V),
    Cmp(Cmp, V, V),
    /// `cond ? a : b`.
    Select(V, V, V),
    /// A numeric conversion to the type: `I32` to `F32` rounds to nearest;
    /// `F32` to `I32` rounds to nearest even and saturates (NaN gives zero);
    /// `U32` to `F64` is exact; `F32` to `F64` is exact, `F64` to `F32` rounds to nearest.
    Convert(V, Ty),
    /// A bit reinterpretation between same-width types.
    Bitcast(V, Ty),
    /// The next `len` operations run only when the condition holds. A value
    /// they define is read after the block only through a select on the same
    /// condition. A printer branches around the block, so a rare slow path
    /// costs the lanes that skip it nothing.
    Guard(V, u32),
}

/// A straight-line program: inputs, operations and outputs.
#[derive(Debug, Clone, PartialEq)]
pub struct Prog {
    pub inputs: Vec<Ty>,
    pub ops: Vec<Op>,
    /// The type of each operation's result.
    pub tys: Vec<Ty>,
    pub outputs: Vec<V>,
}

impl Prog {
    pub fn ty(&self, v: V) -> Ty {
        self.tys[v.0 as usize]
    }

    pub fn output_tys(&self) -> Vec<Ty> {
        self.outputs.iter().map(|v| self.ty(*v)).collect()
    }
}

/// Builds a [`Prog`], checking operand types as it goes.
#[derive(Debug)]
pub struct Builder {
    inputs: Vec<Ty>,
    ops: Vec<Op>,
    tys: Vec<Ty>,
}

impl Builder {
    pub fn new(inputs: &[Ty]) -> Self {
        let mut builder = Self {
            inputs: inputs.to_vec(),
            ops: Vec::new(),
            tys: Vec::new(),
        };
        for (n, ty) in inputs.iter().enumerate() {
            builder.push(Op::Input(u32::try_from(n).expect("few inputs")), *ty);
        }
        builder
    }

    /// The `n`th input value.
    pub fn input(&self, n: usize) -> V {
        V(u32::try_from(n).expect("few inputs"))
    }

    pub fn finish(self, outputs: &[V]) -> Prog {
        Prog {
            inputs: self.inputs,
            ops: self.ops,
            tys: self.tys,
            outputs: outputs.to_vec(),
        }
    }

    fn push(&mut self, op: Op, ty: Ty) -> V {
        let v = V(u32::try_from(self.ops.len()).expect("a short program"));
        self.ops.push(op);
        self.tys.push(ty);
        v
    }

    pub fn ty(&self, v: V) -> Ty {
        self.tys[v.0 as usize]
    }

    fn same(&self, a: V, b: V) -> Ty {
        let (ta, tb) = (self.ty(a), self.ty(b));
        assert_eq!(ta, tb, "operand types differ: {ta:?} and {tb:?}");
        ta
    }

    // Constants.

    pub fn f32(&mut self, value: f32) -> V {
        self.push(Op::ConstFloat(u64::from(value.to_bits())), Ty::F32)
    }

    pub fn f32_bits(&mut self, bits: u32) -> V {
        self.push(Op::ConstFloat(u64::from(bits)), Ty::F32)
    }

    pub fn f64(&mut self, value: f64) -> V {
        self.push(Op::ConstFloat(value.to_bits()), Ty::F64)
    }

    pub fn u32(&mut self, value: u32) -> V {
        self.push(Op::ConstInt(u64::from(value)), Ty::U32)
    }

    pub fn i32(&mut self, value: i32) -> V {
        self.push(Op::ConstInt(u64::from(value.cast_unsigned())), Ty::I32)
    }

    pub fn u64(&mut self, value: u64) -> V {
        self.push(Op::ConstInt(value), Ty::U64)
    }

    // Arithmetic.

    fn float(&self, a: V, b: V) -> Ty {
        let ty = self.same(a, b);
        assert!(ty.is_float(), "a float operation on {ty:?}");
        ty
    }

    pub fn add(&mut self, a: V, b: V) -> V {
        let ty = self.same(a, b);
        assert_ne!(ty, Ty::Bool);
        self.push(Op::Add(a, b), ty)
    }

    pub fn sub(&mut self, a: V, b: V) -> V {
        let ty = self.same(a, b);
        assert_ne!(ty, Ty::Bool);
        self.push(Op::Sub(a, b), ty)
    }

    pub fn mul(&mut self, a: V, b: V) -> V {
        let ty = self.float(a, b);
        self.push(Op::Mul(a, b), ty)
    }

    pub fn div(&mut self, a: V, b: V) -> V {
        let ty = self.float(a, b);
        self.push(Op::Div(a, b), ty)
    }

    pub fn fma(&mut self, a: V, b: V, c: V) -> V {
        let ty = self.float(a, b);
        assert_eq!(self.ty(c), ty);
        self.push(Op::Fma(a, b, c), ty)
    }

    pub fn neg(&mut self, a: V) -> V {
        let ty = self.ty(a);
        assert!(ty.is_float());
        self.push(Op::Neg(a), ty)
    }

    pub fn abs(&mut self, a: V) -> V {
        let ty = self.ty(a);
        assert!(ty.is_float());
        self.push(Op::Abs(a), ty)
    }

    pub fn sqrt(&mut self, a: V) -> V {
        let ty = self.ty(a);
        assert!(ty.is_float());
        self.push(Op::Sqrt(a), ty)
    }

    pub fn round_even(&mut self, a: V) -> V {
        let ty = self.ty(a);
        assert!(ty.is_float());
        self.push(Op::RoundEven(a), ty)
    }

    // Integers and bits.

    pub fn mul_lo(&mut self, a: V, b: V) -> V {
        let ty = self.same(a, b);
        assert!(ty.is_word() || ty == Ty::U64);
        self.push(Op::MulLo(a, b), ty)
    }

    pub fn mul_hi(&mut self, a: V, b: V) -> V {
        let ty = self.same(a, b);
        assert!(matches!(ty, Ty::U32 | Ty::U64));
        self.push(Op::MulHi(a, b), ty)
    }

    fn bitwise(&self, a: V, b: V) -> Ty {
        let ty = self.same(a, b);
        assert!(!ty.is_float());
        ty
    }

    pub fn and(&mut self, a: V, b: V) -> V {
        let ty = self.bitwise(a, b);
        self.push(Op::And(a, b), ty)
    }

    pub fn or(&mut self, a: V, b: V) -> V {
        let ty = self.bitwise(a, b);
        self.push(Op::Or(a, b), ty)
    }

    pub fn xor(&mut self, a: V, b: V) -> V {
        let ty = self.bitwise(a, b);
        self.push(Op::Xor(a, b), ty)
    }

    pub fn not(&mut self, a: V) -> V {
        let ty = self.ty(a);
        assert!(!ty.is_float());
        self.push(Op::Not(a), ty)
    }

    /// `a << count`; the count is a `U32`.
    pub fn shl(&mut self, a: V, count: V) -> V {
        assert_eq!(self.ty(count), Ty::U32);
        let ty = self.ty(a);
        assert!(ty.is_word() || ty == Ty::U64);
        self.push(Op::Shl(a, count), ty)
    }

    /// `a >> count`; the count is a `U32`.
    pub fn shr(&mut self, a: V, count: V) -> V {
        assert_eq!(self.ty(count), Ty::U32);
        let ty = self.ty(a);
        assert!(ty.is_word() || ty == Ty::U64);
        self.push(Op::Shr(a, count), ty)
    }

    pub fn shl_by(&mut self, a: V, count: u32) -> V {
        let count = self.u32(count);
        self.shl(a, count)
    }

    pub fn shr_by(&mut self, a: V, count: u32) -> V {
        let count = self.u32(count);
        self.shr(a, count)
    }

    pub fn cmp(&mut self, op: Cmp, a: V, b: V) -> V {
        self.same(a, b);
        self.push(Op::Cmp(op, a, b), Ty::Bool)
    }

    pub fn lt(&mut self, a: V, b: V) -> V {
        self.cmp(Cmp::Lt, a, b)
    }

    pub fn le(&mut self, a: V, b: V) -> V {
        self.cmp(Cmp::Le, a, b)
    }

    pub fn gt(&mut self, a: V, b: V) -> V {
        self.cmp(Cmp::Gt, a, b)
    }

    pub fn ge(&mut self, a: V, b: V) -> V {
        self.cmp(Cmp::Ge, a, b)
    }

    pub fn eq(&mut self, a: V, b: V) -> V {
        self.cmp(Cmp::Eq, a, b)
    }

    pub fn ne(&mut self, a: V, b: V) -> V {
        self.cmp(Cmp::Ne, a, b)
    }

    /// `cond ? a : b`.
    pub fn select(&mut self, cond: V, a: V, b: V) -> V {
        assert_eq!(self.ty(cond), Ty::Bool);
        let ty = self.same(a, b);
        self.push(Op::Select(cond, a, b), ty)
    }

    pub fn convert(&mut self, a: V, to: Ty) -> V {
        self.push(Op::Convert(a, to), to)
    }

    pub fn bitcast(&mut self, a: V, to: Ty) -> V {
        self.push(Op::Bitcast(a, to), to)
    }

    /// Run `body` only when `cond` holds. Its results must be merged with a
    /// select on `cond` before they are used.
    pub fn guarded<T>(&mut self, cond: V, body: impl FnOnce(&mut Self) -> T) -> T {
        assert_eq!(self.ty(cond), Ty::Bool);
        let at = self.ops.len();
        self.push(Op::Guard(cond, 0), Ty::Bool);
        let result = body(self);
        let len = u32::try_from(self.ops.len() - at - 1).expect("a short block");
        self.ops[at] = Op::Guard(cond, len);
        result
    }
}
