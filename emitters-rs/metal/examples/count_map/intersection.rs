//! Match the packed input intersection and its addressing, leaving bounds and
//! surrounding effects to the caller.
use radix_kir::ir::{ArithOp, Constant, Rounding, StorePolicy};
use radix_kir::types::AccessWidth;
use radix_kir::{Expr, Place, ScalarType, VarId};

fn binary(e: &Expr, op: ArithOp) -> Option<(&Expr, &Expr)> {
    match e {
        Expr::Arith(actual, a, b) if *actual == op => Some((a, b)),
        _ => None,
    }
}
fn literal(e: &Expr) -> Option<u32> {
    match e {
        Expr::Const(Constant::Int {
            ty: ScalarType::I64,
            value,
        }) => u32::try_from(*value).ok(),
        _ => None,
    }
}
fn scalar<'a>(e: &'a Expr, name: &str) -> Option<&'a Expr> {
    match e {
        Expr::Convert {
            value,
            to: ScalarType::I64,
            policy: StorePolicy::Plain,
            rounding: Rounding::NearestEven,
        } if matches!(&**value, Expr::ScalarOf(s) if s == name) => Some(e),
        _ => None,
    }
}
fn load_index<'a>(e: &'a Expr, input: &str) -> Option<&'a Expr> {
    let Expr::Convert {
        value,
        to: ScalarType::I64,
        policy: StorePolicy::Plain,
        rounding: Rounding::NearestEven,
    } = e
    else {
        return None;
    };
    match &**value {
        Expr::Load {
            from: Place::Buffer { param, index },
            width: AccessWidth::W1,
            ..
        } if param == input => Some(index),
        _ => None,
    }
}
fn address(e: &Expr, counter: VarId) -> Option<(u32, &Expr)> {
    let (row, column) = binary(e, ArithOp::Add)?;
    let (word, stride) = binary(row, ArithOp::Mul)?;
    if *word != Expr::Var(counter) {
        return None;
    }
    Some((literal(stride)?, column))
}

/// Match the mandatory four-way intersection. Its result supplies the row
/// pitch and four column offsets; the first offset is zero and the first
/// coordinate includes the admitted start scalar.
pub fn mandatory(
    e: &Expr,
    input: &str,
    counter: VarId,
    coords: [VarId; 4],
    start: &str,
) -> Option<(u32, [u32; 4])> {
    let (abc, d) = binary(e, ArithOp::BitAnd)?;
    let (ab, c) = binary(abc, ArithOp::BitAnd)?;
    let (a, b) = binary(ab, ArithOp::BitAnd)?;
    let terms = [a, b, c, d];
    let mut pitch = None;
    let mut offsets = [0; 4];
    for (i, term) in terms.into_iter().enumerate() {
        let (stride, col) = address(load_index(term, input)?, counter)?;
        if pitch.is_some_and(|p| p != stride) {
            return None;
        }
        pitch = Some(stride);
        let (base, coord) = binary(col, ArithOp::Add)?;
        if *coord != Expr::Var(coords[i]) {
            return None;
        }
        if i == 0 {
            scalar(base, start)?;
        } else {
            offsets[i] = literal(base)?;
        }
    }
    Some((pitch?, offsets))
}

/// Match the optional fifth-column update, using the pre-update intersection
/// variable as an explicit leaf.
pub fn optional(
    e: &Expr,
    intersection: VarId,
    input: &str,
    counter: VarId,
    selector: &str,
    expected_stride: u32,
) -> Option<u32> {
    let (base, term) = binary(e, ArithOp::BitAnd)?;
    if *base != Expr::Var(intersection) {
        return None;
    }
    let (stride, col) = address(load_index(term, input)?, counter)?;
    if stride != expected_stride {
        return None;
    }
    let (offset, sel) = binary(col, ArithOp::Add)?;
    scalar(sel, selector)?;
    literal(offset)
}
