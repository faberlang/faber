//! Exhaustive instruction projection; no wire-format round trip is involved.
use super::{types, vals};
use faber_gen_norma::lir::ir as d;
use radix_lir as s;
macro_rules! simple { ($fn:ident, $kind:ident, $($v:ident),+ $(,)?) => { fn $fn(v: s::$kind) -> d::$kind { match v { $(s::$kind::$v => d::$kind::$v),+ } } }; }
simple!(
    int_bin, IntBinOp, Add, Sub, Mul, SDivFloor, SRemFloor, UDiv, URem
);
simple!(
    int_ovf, IntOvfOp, SAddOvf, SSubOvf, SMulOvf, UAddOvf, USubOvf, UMulOvf
);
simple!(int_sat, IntSatOp, SAddSat, SSubSat, UAddSat, USubSat);
simple!(float_bin, FloatBinOp, Add, Sub, Mul, Div);
simple!(bit, BitOp, And, Or, Xor, Shl, LShr, AShr);
simple!(
    cmp, CmpOp, Eq, Ne, SLt, SLe, SGt, SGe, ULt, ULe, UGt, UGe, FEq, FNe, FLt, FLe, FGt, FGe
);
simple!(
    ordering, Ordering, Relaxed, Acquire, Release, AcqRel, SeqCst
);
simple!(
    atomic,
    AtomicOp,
    Load,
    Store,
    Add,
    Exchange,
    CompareExchange
);
fn convert(v: s::ConvertOp) -> d::ConvertOp {
    match v {
        s::ConvertOp::SExt => d::ConvertOp::SExt,
        s::ConvertOp::ZExt => d::ConvertOp::ZExt,
        s::ConvertOp::Trunc => d::ConvertOp::Trunc,
        s::ConvertOp::SIntToFloat => d::ConvertOp::SIntToFloat,
        s::ConvertOp::UIntToFloat => d::ConvertOp::UIntToFloat,
        s::ConvertOp::FloatToSInt(mode) => d::ConvertOp::FloatToSInt {
            mode: types::round(mode),
        },
        s::ConvertOp::FloatToUInt(mode) => d::ConvertOp::FloatToUInt {
            mode: types::round(mode),
        },
        s::ConvertOp::FloatPromote => d::ConvertOp::FloatPromote,
        s::ConvertOp::FloatDemote => d::ConvertOp::FloatDemote,
        s::ConvertOp::Bitcast => d::ConvertOp::Bitcast,
    }
}
fn constant(v: s::Constant) -> Result<d::Constant, String> {
    Ok(match v {
        s::Constant::I8(value) => d::Constant::I8 {
            value: value.into(),
        },
        s::Constant::I16(value) => d::Constant::I16 {
            value: value.into(),
        },
        s::Constant::I32(value) => d::Constant::I32 {
            value: value.into(),
        },
        s::Constant::I64(value) => d::Constant::I64 { value },
        s::Constant::I128(value) => d::Constant::I128 {
            value: value.to_string(),
        },
        s::Constant::F32(value) => {
            let bits = value.to_bits();
            // The generated f32 consumer quiets NaNs, so refuse signalling NaNs.
            if value.is_nan() && bits & 0x0040_0000 == 0 {
                return Err("signalling f32 NaN cannot be represented losslessly".into());
            }
            let raw = if value.is_nan() {
                let widened = ((u64::from(bits & 0x8000_0000)) << 32)
                    | 0x7ff8_0000_0000_0000
                    | (u64::from(bits & 0x003f_ffff) << 29);
                format!("+nan.0x{widened:016x}")
            } else if value.is_infinite() {
                if value.is_sign_negative() {
                    "-inf.0"
                } else {
                    "+inf.0"
                }
                .into()
            } else {
                format!("{value:?}")
            };
            d::Constant::F32 { raw }
        }
        s::Constant::F64(value) => d::Constant::F64 {
            raw: if value.is_nan() {
                format!("+nan.0x{:016x}", value.to_bits())
            } else if value.is_infinite() {
                if value.is_sign_negative() {
                    "-inf.0"
                } else {
                    "+inf.0"
                }
                .into()
            } else {
                format!("{value:?}")
            },
        },
        s::Constant::NullPtr => d::Constant::NullPtr,
    })
}
pub(super) fn op(v: &s::Op) -> Result<d::Op, String> {
    Ok(match v {
        s::Op::Const(v) => d::Op::Const {
            value: constant(*v)?,
        },
        s::Op::IntBin { op, lhs, rhs } => d::Op::IntBin {
            op: int_bin(*op),
            lhs: lhs.0.into(),
            rhs: rhs.0.into(),
        },
        s::Op::IntBinOvf { op, lhs, rhs } => d::Op::IntBinOvf {
            op: int_ovf(*op),
            lhs: lhs.0.into(),
            rhs: rhs.0.into(),
        },
        s::Op::IntBinSat { op, lhs, rhs } => d::Op::IntBinSat {
            op: int_sat(*op),
            lhs: lhs.0.into(),
            rhs: rhs.0.into(),
        },
        s::Op::FloatBin { op, lhs, rhs } => d::Op::FloatBin {
            op: float_bin(*op),
            lhs: lhs.0.into(),
            rhs: rhs.0.into(),
        },
        s::Op::Fma { a, b, c } => d::Op::Fma {
            a: a.0.into(),
            b: b.0.into(),
            c: c.0.into(),
        },
        s::Op::Bit { op, lhs, rhs } => d::Op::Bit {
            op: bit(*op),
            lhs: lhs.0.into(),
            rhs: rhs.0.into(),
        },
        s::Op::BitNot(val) => d::Op::BitNot { val: val.0.into() },
        s::Op::Cmp { op, lhs, rhs } => d::Op::Cmp {
            op: cmp(*op),
            lhs: lhs.0.into(),
            rhs: rhs.0.into(),
        },
        s::Op::Select {
            cond,
            when_true,
            when_false,
        } => d::Op::Select {
            cond: cond.0.into(),
            when_true: when_true.0.into(),
            when_false: when_false.0.into(),
        },
        s::Op::Convert { op, src, dst } => d::Op::Convert {
            op: convert(*op),
            src: src.0.into(),
            dst: types::ty(*dst),
        },
        s::Op::StackAddr(slot) => d::Op::StackAddr {
            slot: slot.0.into(),
        },
        s::Op::DataAddr(data) => d::Op::DataAddr {
            data: data.0.into(),
        },
        s::Op::FuncAddr(func) => d::Op::FuncAddr {
            func: func.0.into(),
        },
        s::Op::PtrAdd { base, offset } => d::Op::PtrAdd {
            base: base.0.into(),
            offset: offset.0.into(),
        },
        s::Op::Load {
            addr,
            offset,
            ty,
            flags,
        } => d::Op::Load {
            addr: addr.0.into(),
            offset: (*offset).into(),
            ty: types::ty(*ty),
            flags: types::flags(*flags),
        },
        s::Op::Store {
            addr,
            offset,
            val,
            flags,
        } => d::Op::Store {
            addr: addr.0.into(),
            offset: (*offset).into(),
            val: val.0.into(),
            flags: types::flags(*flags),
        },
        s::Op::Fence(v) => d::Op::Fence {
            ordering: ordering(*v),
        },
        s::Op::MemCopy { dst, src, len } => d::Op::MemCopy {
            dst: dst.0.into(),
            src: src.0.into(),
            len: len.0.into(),
        },
        s::Op::MemZero { dst, len } => d::Op::MemZero {
            dst: dst.0.into(),
            len: len.0.into(),
        },
        s::Op::Call { func, args } => d::Op::Call {
            func: func.0.into(),
            args: vals(args),
        },
        s::Op::CallImport { import, args } => d::Op::CallImport {
            import_id: import.0.into(),
            args: vals(args),
        },
        s::Op::CallIndirect { callee, sig, args } => d::Op::CallIndirect {
            callee: callee.0.into(),
            sig: types::sig(sig),
            args: vals(args),
        },
        s::Op::Atomic {
            op,
            addr,
            val,
            expected,
            ordering: ord,
        } => d::Op::Atomic {
            op: atomic(*op),
            addr: addr.0.into(),
            val: val.map(|v| v.0.into()),
            expected: expected.map(|v| v.0.into()),
            ordering: ordering(*ord),
        },
    })
}
