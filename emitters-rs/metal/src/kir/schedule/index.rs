//! Index renderer for the experimental rescheduled kernel.
//!
//! The caller must verify the sole scalar is the signed start, the nested
//! buffer is the read-only u8 prefixes table, all indices and arithmetic are
//! in range, and the remapped linear lane `group * extent + e` does not wrap
//! u32 with `e < extent`. Those facts are not represented in an Expr.

use radix_kir::ir::{ArithOp, Axis, CompareOp, Constant, Place, StorePolicy};
use radix_kir::types::AccessWidth;
use radix_kir::{Expr, ScalarType, VarId};

#[derive(Debug)]
pub struct Index {
    pub text: String,
    /// Depends on the element coordinate `e`.
    pub lane: bool,
    /// Depends on the inner loop counter `f`.
    pub inner: bool,
}

#[derive(Clone, Copy)]
enum Kind {
    Signed,
    Unsigned,
}
struct Value {
    index: Index,
    kind: Kind,
}
fn value(text: String, lane: bool, inner: bool, kind: Kind) -> Value {
    Value {
        index: Index { text, lane, inner },
        kind,
    }
}

// Conversions are ignored only for recognizing the global-lane identity:
// the explicit scheduling contract proves it fits the intermediate widths.
fn strip(mut e: &Expr) -> &Expr {
    while let Expr::Convert {
        value,
        to: ScalarType::U32 | ScalarType::I64 | ScalarType::U64,
        policy: StorePolicy::Plain,
        ..
    } = e
    {
        e = value;
    }
    e
}
fn linear_lane(e: &Expr) -> bool {
    let Expr::Arith(ArithOp::Add, a, b) = strip(e) else {
        return false;
    };
    let Expr::Arith(ArithOp::Mul, g, s) = strip(a) else {
        return false;
    };
    matches!(strip(g), Expr::GroupId(Axis::X))
        && matches!(strip(s), Expr::GroupSize(Axis::X))
        && matches!(strip(b), Expr::ThreadId(Axis::X))
}
fn lit(e: &Expr) -> Option<i128> {
    match strip(e) {
        Expr::Const(Constant::Int { value, .. }) => Some(*value),
        _ => None,
    }
}

fn contains_load(expr: &Expr) -> bool {
    matches!(expr, Expr::Load { .. } | Expr::PackedLoad { .. })
        || expr.children().iter().any(|child| contains_load(child))
}

fn render(
    e: &Expr,
    counter: VarId,
    extent: u32,
    depth: usize,
    narrow: bool,
) -> Result<Value, String> {
    if depth > 128 {
        return Err("index expression too deep".into());
    }
    let next = depth + 1;
    if linear_lane(e) {
        return Ok(value(
            format!("(group * {extent}u + e)"),
            true,
            false,
            Kind::Unsigned,
        ));
    }
    match e {
        Expr::Const(Constant::Int { ty, value: n }) => {
            let (suffix, kind) = match ty {
                ScalarType::I8 | ScalarType::I16 | ScalarType::I32 | ScalarType::I64 => {
                    ("l", Kind::Signed)
                }
                ScalarType::U8 | ScalarType::U16 | ScalarType::U32 | ScalarType::U64 => {
                    ("ul", Kind::Unsigned)
                }
                _ => return Err("non-integer index constant".into()),
            };
            if *n < i128::from(i64::MIN)
                || *n > i128::from(u64::MAX)
                || matches!(kind, Kind::Unsigned) && *n < 0
                || matches!(kind, Kind::Signed) && *n > i128::from(i64::MAX)
            {
                return Err("index literal exceeds 64 bits".into());
            }
            if *n == i128::from(i64::MIN) {
                return Ok(value(
                    "(-9223372036854775807l - 1l)".into(),
                    false,
                    false,
                    kind,
                ));
            }
            Ok(value(format!("({n}{suffix})"), false, false, kind))
        }
        Expr::Var(v) if *v == counter => Ok(value("f".into(), false, true, Kind::Signed)),
        Expr::ScalarOf(_) => Ok(value("start".into(), false, false, Kind::Signed)),
        Expr::Convert {
            value: inner,
            to,
            policy: StorePolicy::Plain,
            ..
        } => {
            let v = render(inner, counter, extent, next, narrow)?;
            let (ty, kind) = match to {
                ScalarType::I64 => ("long", Kind::Signed),
                ScalarType::U64 => ("ulong", Kind::Unsigned),
                ScalarType::I32 => ("int", Kind::Signed),
                ScalarType::U32 => ("uint", Kind::Unsigned),
                _ => return Err("unsupported index conversion".into()),
            };
            Ok(value(
                format!("(({ty})({}))", v.index.text),
                v.index.lane,
                v.index.inner,
                kind,
            ))
        }
        Expr::Arith(op @ (ArithOp::Div | ArithOp::Rem), a, b)
            if linear_lane(a) && lit(b) == Some(i128::from(extent)) =>
        {
            let (s, lane) = if *op == ArithOp::Div {
                ("group", false)
            } else {
                ("e", true)
            };
            Ok(value(s.into(), lane, false, Kind::Unsigned))
        }
        Expr::Arith(op, a, b) => {
            let symbol = match op {
                ArithOp::Add => "+",
                ArithOp::Sub => "-",
                ArithOp::Mul => "*",
                ArithOp::Div => "/",
                ArithOp::Rem => "%",
                ArithOp::Shr => ">>",
                ArithOp::BitAnd => "&",
                ArithOp::BitOr => "|",
                ArithOp::BitXor => "^",
                _ => return Err(format!("unsupported index arithmetic {op:?}")),
            };
            if matches!(op, ArithOp::Div | ArithOp::Rem) && !lit(b).is_some_and(|n| n > 0) {
                return Err("index divisor is not a positive constant".into());
            }
            if *op == ArithOp::Shr && !lit(b).is_some_and(|n| (0..32).contains(&n)) {
                return Err("index shift is not a valid constant".into());
            }
            let a = render(a, counter, extent, next, narrow)?;
            let b = render(b, counter, extent, next, narrow)?;
            let kind = if matches!((a.kind, b.kind), (Kind::Unsigned, Kind::Unsigned)) {
                Kind::Unsigned
            } else {
                Kind::Signed
            };
            let cast = if narrow {
                "uint"
            } else if matches!(kind, Kind::Unsigned) {
                "ulong"
            } else {
                "long"
            };
            Ok(value(
                format!(
                    "((({cast})({})) {symbol} (({cast})({})))",
                    a.index.text, b.index.text
                ),
                a.index.lane || b.index.lane,
                a.index.inner || b.index.inner,
                kind,
            ))
        }
        Expr::Select {
            cond,
            then,
            otherwise,
        } => {
            let Expr::Compare(
                op @ (CompareOp::Lt | CompareOp::Le | CompareOp::Gt | CompareOp::Ge),
                a,
                b,
            ) = cond.as_ref()
            else {
                return Err("unsupported index select condition".into());
            };
            if !((a == then && b == otherwise) || (a == otherwise && b == then))
                || contains_load(a)
                || contains_load(b)
            {
                return Err("index select is not a pure min/max".into());
            }
            let a = render(a, counter, extent, next, narrow)?;
            let b = render(b, counter, extent, next, narrow)?;
            if std::mem::discriminant(&a.kind) != std::mem::discriminant(&b.kind) {
                return Err("mixed signedness in index select".into());
            }
            let (yes, no) = if then.as_ref() == cond_compare_left(cond) {
                (&a.index.text, &b.index.text)
            } else {
                (&b.index.text, &a.index.text)
            };
            Ok(value(
                format!(
                    "(({} {} {}) ? {} : {})",
                    a.index.text,
                    op.symbol(),
                    b.index.text,
                    yes,
                    no
                ),
                a.index.lane || b.index.lane,
                a.index.inner || b.index.inner,
                a.kind,
            ))
        }
        Expr::Load {
            from: Place::Buffer { index, .. },
            width: AccessWidth::W1,
            ..
        } => {
            if contains_load(index) {
                return Err("nested prefix index load".into());
            }
            let v = render(index, counter, extent, next, narrow)?;
            Ok(value(
                format!("prefixes[{}]", v.index.text),
                v.index.lane,
                v.index.inner,
                Kind::Unsigned,
            ))
        }
        _ => Err(format!("unsupported index expression {e:?}")),
    }
}

fn cond_compare_left(cond: &Expr) -> &Expr {
    if let Expr::Compare(_, left, _) = cond {
        left
    } else {
        unreachable!()
    }
}

#[derive(Clone, Copy)]
struct Interval {
    lo: u64,
    hi: u64,
}
impl Interval {
    fn new(lo: u64, hi: u64) -> Result<Self, String> {
        if lo > hi || hi > u64::from(u32::MAX) {
            return Err("index interval outside u32".into());
        }
        Ok(Self { lo, hi })
    }
}
struct Proof {
    counter: VarId,
    extent: u32,
    groups: u32,
    prefix_count: u32,
    prefix_max: u32,
    start_max: u32,
}
impl Proof {
    fn range(&self, expr: &Expr, depth: usize) -> Result<Interval, String> {
        if depth > 128 {
            return Err("index proof too deep".into());
        }
        let next = depth + 1;
        if linear_lane(expr) {
            let size = u64::from(self.groups) * u64::from(self.extent);
            return Interval::new(0, size.checked_sub(1).ok_or("empty dispatch")?);
        }
        match expr {
            Expr::Const(Constant::Int { ty, value }) => {
                let v = u64::try_from(*value).map_err(|_| "negative index constant")?;
                let limit = match ty {
                    ScalarType::I8 => i8::MAX as u64,
                    ScalarType::U8 => u8::MAX as u64,
                    ScalarType::I16 => i16::MAX as u64,
                    ScalarType::U16 => u16::MAX as u64,
                    ScalarType::I32 => i32::MAX as u64,
                    ScalarType::U32 | ScalarType::I64 | ScalarType::U64 => u64::from(u32::MAX),
                    _ => return Err("non-integer index constant".into()),
                };
                if v > limit {
                    return Err("index constant outside its declared type".into());
                }
                Interval::new(v, v)
            }
            Expr::Var(var) if *var == self.counter => Interval::new(0, u64::from(self.extent - 1)),
            Expr::ScalarOf(_) => Interval::new(0, u64::from(self.start_max)),
            Expr::Convert {
                value,
                to,
                policy: StorePolicy::Plain,
                ..
            } => {
                let interval = self.range(value, next)?;
                let limit = match to {
                    ScalarType::U32 | ScalarType::U64 | ScalarType::I64 => u64::from(u32::MAX),
                    ScalarType::I32 => i32::MAX as u64,
                    _ => return Err("unsupported proven index conversion".into()),
                };
                if interval.hi > limit {
                    return Err("index conversion may narrow".into());
                }
                Ok(interval)
            }
            Expr::Arith(op @ (ArithOp::Div | ArithOp::Rem), a, b)
                if linear_lane(a) && lit(b) == Some(i128::from(self.extent)) =>
            {
                self.range(a, next)?;
                if *op == ArithOp::Div {
                    Interval::new(0, u64::from(self.groups - 1))
                } else {
                    Interval::new(0, u64::from(self.extent - 1))
                }
            }
            Expr::Arith(op, a, b) => {
                let a = self.range(a, next)?;
                let b = self.range(b, next)?;
                let (lo, hi) = match op {
                    ArithOp::Add => (a.lo + b.lo, a.hi + b.hi),
                    ArithOp::Sub if a.lo >= b.hi => (a.lo - b.hi, a.hi - b.lo),
                    ArithOp::Mul => (a.lo * b.lo, a.hi * b.hi),
                    ArithOp::Div if b.lo == b.hi && b.lo > 0 => (a.lo / b.lo, a.hi / b.lo),
                    ArithOp::Rem if b.lo == b.hi && b.lo > 0 => (0, a.hi.min(b.lo - 1)),
                    ArithOp::Shr if b.lo == b.hi && b.lo < 32 => (a.lo >> b.lo, a.hi >> b.lo),
                    ArithOp::BitAnd => (0, a.hi.min(b.hi)),
                    _ => return Err(format!("unproved index arithmetic {op:?}")),
                };
                Interval::new(lo, hi)
            }
            Expr::Select {
                cond,
                then,
                otherwise,
            } => {
                let Expr::Compare(
                    op @ (CompareOp::Lt | CompareOp::Le | CompareOp::Gt | CompareOp::Ge),
                    a,
                    b,
                ) = cond.as_ref()
                else {
                    return Err("unsupported proof select".into());
                };
                if !((a == then && b == otherwise) || (a == otherwise && b == then))
                    || contains_load(a)
                    || contains_load(b)
                {
                    return Err("unproved proof select".into());
                }
                let left = self.range(a, next)?;
                let right = self.range(b, next)?;
                let min = matches!(op, CompareOp::Lt | CompareOp::Le) == (a == then);
                if min {
                    Interval::new(left.lo.min(right.lo), left.hi.min(right.hi))
                } else {
                    Interval::new(left.lo.max(right.lo), left.hi.max(right.hi))
                }
            }
            Expr::Load {
                from: Place::Buffer { index, .. },
                width: AccessWidth::W1,
                ..
            } => {
                if contains_load(index) {
                    return Err("nested prefix index load".into());
                }
                let index = self.range(index, next)?;
                if index.hi >= u64::from(self.prefix_count) {
                    return Err(format!(
                        "prefix index {} exceeds {}",
                        index.hi, self.prefix_count
                    ));
                }
                Interval::new(0, u64::from(self.prefix_max))
            }
            _ => Err(format!("unproved index expression {expr:?}")),
        }
    }
}

/// Prove the complete primary index and every prefix index against explicit
/// host-certified bounds. The caller independently validates buffer identities,
/// prefix values, start == 0, access ordering, and alias/dispatch constraints.
pub fn prove_index(
    expr: &Expr,
    counter: VarId,
    extent: u32,
    groups: u32,
    prefix_count: u32,
    prefix_max: u32,
    table_count: u32,
) -> Result<(), String> {
    if extent == 0
        || groups == 0
        || prefix_count == 0
        || table_count == 0
        || prefix_max > u32::from(u8::MAX)
    {
        return Err("invalid index proof domain".into());
    }
    let proof = Proof {
        counter,
        extent,
        groups,
        prefix_count,
        prefix_max,
        start_max: 0,
    };
    let result = proof.range(expr, 0)?;
    if result.hi >= u64::from(table_count) {
        return Err(format!("table index {} exceeds {}", result.hi, table_count));
    }
    Ok(())
}

/// Prove the original tiled index with every start in the supplied interval.
pub fn prove_tiled_index(
    expr: &Expr,
    counter: VarId,
    extent: u32,
    groups: u32,
    prefix_count: u32,
    prefix_max: u32,
    table_count: u32,
    start_max: u32,
) -> Result<(), String> {
    if extent == 0
        || groups == 0
        || prefix_count == 0
        || table_count == 0
        || prefix_max > u32::from(u8::MAX)
        || start_max > i32::MAX as u32
    {
        return Err("invalid tiled index proof domain".into());
    }
    let proof = Proof {
        counter,
        extent,
        groups,
        prefix_count,
        prefix_max,
        start_max,
    };
    if proof.range(expr, 0)?.hi >= u64::from(table_count) {
        return Err("tiled table index out of bounds".into());
    }
    Ok(())
}

/// Render with u32 operations only after proving every intermediate in range.
pub fn proven_index(
    expr: &Expr,
    counter: VarId,
    extent: u32,
    groups: u32,
    prefix_count: u32,
    prefix_max: u32,
    table_count: u32,
) -> Result<Index, String> {
    prove_index(
        expr,
        counter,
        extent,
        groups,
        prefix_count,
        prefix_max,
        table_count,
    )?;
    render(expr, counter, extent, 0, true).map(|value| value.index)
}

#[cfg(test)]
mod tests {
    use super::*;
    use radix_kir::build::KernelBuilder;
    use radix_kir::build::expr::{
        add, convert, div, group_size_x, group_x, lit_int, mul, thread_x,
    };
    use radix_kir::param::Access;

    #[test]
    fn proof_checks_table_prefix_and_intermediate_limits() {
        let mut kernel = KernelBuilder::new("proof");
        let prefix = kernel.buffer("prefix", ScalarType::U8, Access::Read);
        let lane = add(
            mul(
                convert(group_x(), ScalarType::U64),
                convert(group_size_x(), ScalarType::U64),
            ),
            convert(thread_x(), ScalarType::U64),
        );
        let group = div(convert(lane, ScalarType::U32), lit_int(ScalarType::U32, 4));
        let lookup = prefix.load(group);
        let address = add(convert(lookup, ScalarType::I64), Expr::Var(VarId(99)));
        let args = (VarId(99), 4, 2, 2, 7, 11);
        assert!(prove_index(&address, args.0, args.1, args.2, args.3, args.4, args.5).is_ok());
        assert!(
            proven_index(&address, args.0, args.1, args.2, args.3, args.4, args.5)
                .unwrap()
                .text
                .contains("uint")
        );
        assert!(prove_index(&address, args.0, args.1, args.2, 1, args.4, args.5).is_err());
        assert!(prove_index(&address, args.0, args.1, args.2, args.3, args.4, 10).is_err());
        let overflow = add(
            lit_int(ScalarType::U64, i128::from(u32::MAX)),
            lit_int(ScalarType::U64, 1),
        );
        assert!(prove_index(&overflow, args.0, args.1, args.2, args.3, args.4, u32::MAX).is_err());
        let negative = lit_int(ScalarType::I64, -1);
        assert!(prove_index(&negative, args.0, args.1, args.2, args.3, args.4, args.5).is_err());
    }
}

// Structural proof of the tile/global coordinate substitution. Bounds and
// conversion exactness must already have been established by `prove_index` for
// both dispatch domains; the caller validates the sole scalar and loop var.
fn remap_group(expr: &Expr, extent: u32) -> bool {
    matches!(strip(expr), Expr::Arith(ArithOp::Div, lane, divisor)
        if linear_lane(lane) && lit(divisor) == Some(i128::from(extent)))
}

fn remap_prefix(expr: &Expr, extent: u32, shift: u32) -> bool {
    matches!(strip(expr), Expr::Arith(ArithOp::Shr, group, count)
        if remap_group(group, extent) && lit(count) == Some(i128::from(shift)))
}

fn remap_expr(expr: &Expr, extent: u32, per_outer: u32, depth: usize) -> Result<(), String> {
    if depth > 128 {
        return Err("remap proof too deep".into());
    }
    let expr = strip(expr);
    if let Expr::Arith(ArithOp::Rem, lane, divisor) = expr
        && linear_lane(lane)
        && lit(divisor) == Some(i128::from(extent))
    {
        return Ok(());
    }
    if let Expr::Arith(ArithOp::BitAnd, group, mask) = expr
        && remap_group(group, extent)
        && lit(mask) == Some(i128::from(per_outer - 1))
    {
        return Ok(());
    }
    if let Expr::Arith(ArithOp::Add, a, b) = expr {
        let shift = per_outer.trailing_zeros();
        if (matches!(strip(a), Expr::ScalarOf(_)) && remap_prefix(b, extent, shift))
            || (matches!(strip(b), Expr::ScalarOf(_)) && remap_prefix(a, extent, shift))
        {
            return Ok(());
        }
    }
    match expr {
        Expr::Const(Constant::Int { .. }) | Expr::Var(_) => Ok(()),
        Expr::Convert {
            value,
            to: ScalarType::I32,
            policy: StorePolicy::Plain,
            ..
        } => remap_expr(value, extent, per_outer, depth + 1),
        Expr::Arith(
            op @ (ArithOp::Add
            | ArithOp::Sub
            | ArithOp::Mul
            | ArithOp::Div
            | ArithOp::Rem
            | ArithOp::Shr
            | ArithOp::BitAnd
            | ArithOp::BitOr
            | ArithOp::BitXor),
            a,
            b,
        ) => {
            let _ = op;
            remap_expr(a, extent, per_outer, depth + 1)?;
            remap_expr(b, extent, per_outer, depth + 1)
        }
        Expr::Compare(_, a, b) => {
            remap_expr(a, extent, per_outer, depth + 1)?;
            remap_expr(b, extent, per_outer, depth + 1)
        }
        Expr::Select {
            cond,
            then,
            otherwise,
        } => {
            remap_expr(cond, extent, per_outer, depth + 1)?;
            remap_expr(then, extent, per_outer, depth + 1)?;
            remap_expr(otherwise, extent, per_outer, depth + 1)
        }
        Expr::Load {
            from: Place::Buffer { index, .. },
            width: AccessWidth::W1,
            ..
        } if !contains_load(index) => remap_expr(index, extent, per_outer, depth + 1),
        _ => Err(format!("unproved tiled/global index remapping: {expr:?}")),
    }
}

/// Prove this index has the same value in a tile `(start=s, group=g)` and
/// global dispatch `(start=0, group=s*groups_per_outer+g)`, for a power-of-two
/// group count and `g < groups_per_outer`. The caller must independently
/// establish no overflow or narrowing in both domains, and validate the sole
/// scalar and variable identities. `prove_index` assumes start=0 and proves
/// only the global domain.
pub fn prove_remap(expr: &Expr, extent: u32, groups_per_outer: u32) -> Result<(), String> {
    if extent == 0 || !groups_per_outer.is_power_of_two() {
        return Err("invalid remap domain".into());
    }
    remap_expr(expr, extent, groups_per_outer, 0)
}

#[cfg(test)]
mod remap_tests {
    use super::*;
    use radix_kir::build::expr::{
        add, convert, div, group_size_x, group_x, lit_int, mul, thread_x,
    };

    #[test]
    fn remap_accepts_only_the_declared_group_partition() {
        let lane = add(
            mul(
                convert(group_x(), ScalarType::U64),
                convert(group_size_x(), ScalarType::U64),
            ),
            convert(thread_x(), ScalarType::U64),
        );
        let group = div(
            convert(lane.clone(), ScalarType::U32),
            lit_int(ScalarType::U32, 254),
        );
        let masked = Expr::arith(ArithOp::BitAnd, group.clone(), lit_int(ScalarType::U32, 31));
        let prefix = add(
            Expr::ScalarOf("start".into()),
            Expr::arith(ArithOp::Shr, group.clone(), lit_int(ScalarType::U32, 5)),
        );
        let e = Expr::arith(ArithOp::Rem, lane, lit_int(ScalarType::U32, 254));
        let expression = add(add(masked, prefix), e);
        assert!(prove_remap(&expression, 254, 32).is_ok());
        assert!(prove_remap(&expression, 254, 16).is_err());
        assert!(prove_remap(&group, 254, 32).is_err());
        assert!(prove_remap(&Expr::ScalarOf("start".into()), 254, 32).is_err());
        assert!(prove_remap(&expression, 254, 3).is_err());
    }
}
