//! Fail-closed proof for a straight-line, lane-local integer minimum combine.
//!
//! The caller supplies the exact launch lane count, groups per outer point and
//! the inclusive range of legal `start` values; it must enforce those bounds,
//! disjoint buffers and the producer's contiguous `groups * extent` output.
//! For every lane this interpreter proves every input column occurs in the min,
//! with no other effects, and the output index is `start * groups_per_outer + lane`.
use radix_kir::ir::{ArithOp, Axis, CompareOp, Constant, StorePolicy};
use radix_kir::param::{Access, Param};
use radix_kir::program::Kernel;
use radix_kir::types::{ElemType, ScalarType, Type};
use radix_kir::{Expr, Place, Stmt, VarId};
use std::collections::HashMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Aff {
    a: i128,
    b: i128,
}
impl Aff {
    fn constant(b: i128) -> Self {
        Self { a: 0, b }
    }
}
#[derive(Clone, Debug, PartialEq, Eq)]
enum V {
    Num(Aff),
    Bool(bool),
    Min([u64; 4]),
    Vec { first: usize, len: usize },
    Less([u64; 4], [u64; 4]),
}
fn number(v: V) -> Result<Aff, String> {
    if let V::Num(x) = v {
        Ok(x)
    } else {
        Err("expected integer".into())
    }
}
fn minval(v: V) -> Result<[u64; 4], String> {
    match v {
        V::Min(x) => Ok(x),
        V::Num(Aff { a: 0, b }) if b == i128::from(i32::MAX) => Ok([0; 4]),
        _ => Err("invalid minimum identity or operand".into()),
    }
}
#[derive(Default)]
struct Vars {
    dense: Vec<Option<V>>,
    sparse: HashMap<VarId, V>,
}
impl Vars {
    fn get(&self, id: &VarId) -> Option<&V> {
        if id.0 < 4096 {
            self.dense.get(id.0 as usize).and_then(Option::as_ref)
        } else {
            self.sparse.get(id)
        }
    }
    fn insert(&mut self, id: VarId, value: V) -> Option<V> {
        if id.0 < 4096 {
            let index = id.0 as usize;
            if self.dense.len() <= index {
                self.dense.resize_with(index + 1, || None);
            }
            self.dense[index].replace(value)
        } else {
            self.sparse.insert(id, value)
        }
    }
    fn remove(&mut self, id: &VarId) -> Option<V> {
        if id.0 < 4096 {
            self.dense.get_mut(id.0 as usize).and_then(Option::take)
        } else {
            self.sparse.remove(id)
        }
    }
}
struct Run<'a> {
    vars: Vars,
    scalar: &'a str,
    input: &'a str,
    output: &'a str,
    lane: u32,
    workgroup: u32,
    width: u32,
    per_outer: u32,
    max_start: u32,
    stores: u32,
    fuel: u32,
}
impl Run<'_> {
    fn limits(&self, n: Aff) -> Result<(i128, i128), String> {
        let end =
            n.a.checked_mul(i128::from(self.max_start))
                .and_then(|x| x.checked_add(n.b))
                .ok_or("affine overflow")?;
        Ok((n.b.min(end), n.b.max(end)))
    }
    fn expr(&self, e: &Expr) -> Result<V, String> {
        let n = |e: &Expr| -> Result<Aff, String> { number(self.expr(e)?) };
        Ok(match e {
            Expr::Const(Constant::Int { value, .. }) => V::Num(Aff::constant(*value)),
            Expr::Const(Constant::Bool(b)) => V::Bool(*b),
            Expr::Var(id) => self.vars.get(id).cloned().ok_or("uninitialized variable")?,
            Expr::ScalarOf(s) if s == self.scalar => V::Num(Aff { a: 1, b: 0 }),
            Expr::GroupId(Axis::X) => V::Num(Aff::constant(i128::from(self.lane / self.workgroup))),
            Expr::ThreadId(Axis::X) => {
                V::Num(Aff::constant(i128::from(self.lane % self.workgroup)))
            }
            Expr::GroupSize(Axis::X) => V::Num(Aff::constant(i128::from(self.workgroup))),
            Expr::Convert {
                value,
                to,
                policy: StorePolicy::Plain,
                ..
            } => {
                let v = self.expr(value)?;
                if let V::Num(x) = v {
                    let (lo, hi) = self.limits(x)?;
                    let (min, max) = match to {
                        ScalarType::I32 => (i32::MIN as i128, i32::MAX as i128),
                        ScalarType::U32 => (0, u32::MAX as i128),
                        ScalarType::I64 => (i64::MIN as i128, i64::MAX as i128),
                        ScalarType::U64 => (0, u64::MAX as i128),
                        _ => return Err("unsupported conversion".into()),
                    };
                    if lo < min || hi > max {
                        return Err("conversion may overflow".into());
                    }
                    V::Num(x)
                } else {
                    match v {
                        V::Min(_) if matches!(to, ScalarType::I32 | ScalarType::I64) => v,
                        _ => return Err("unsupported value conversion".into()),
                    }
                }
            }
            Expr::Arith(op, a, b) => {
                if matches!(op, ArithOp::And | ArithOp::Or) {
                    let (V::Bool(x), V::Bool(y)) = (self.expr(a)?, self.expr(b)?) else {
                        return Err("nonconstant boolean".into());
                    };
                    V::Bool(if *op == ArithOp::And { x && y } else { x || y })
                } else {
                    let x = n(a)?;
                    let y = n(b)?;
                    let z = match op {
                        ArithOp::Add => Aff {
                            a: x.a.checked_add(y.a).ok_or("overflow")?,
                            b: x.b.checked_add(y.b).ok_or("overflow")?,
                        },
                        ArithOp::Sub => Aff {
                            a: x.a.checked_sub(y.a).ok_or("overflow")?,
                            b: x.b.checked_sub(y.b).ok_or("overflow")?,
                        },
                        ArithOp::Mul if x.a == 0 => Aff {
                            a: y.a.checked_mul(x.b).ok_or("overflow")?,
                            b: y.b.checked_mul(x.b).ok_or("overflow")?,
                        },
                        ArithOp::Mul if y.a == 0 => Aff {
                            a: x.a.checked_mul(y.b).ok_or("overflow")?,
                            b: x.b.checked_mul(y.b).ok_or("overflow")?,
                        },
                        ArithOp::Div | ArithOp::Rem | ArithOp::Shr | ArithOp::BitAnd
                            if x.a == 0 && y.a == 0 =>
                        {
                            Aff::constant(
                                match op {
                                    ArithOp::Div => x.b.checked_div(y.b),
                                    ArithOp::Rem => x.b.checked_rem(y.b),
                                    ArithOp::Shr => {
                                        u32::try_from(y.b).ok().and_then(|s| x.b.checked_shr(s))
                                    }
                                    ArithOp::BitAnd => Some(x.b & y.b),
                                    _ => None,
                                }
                                .ok_or("invalid arithmetic")?,
                            )
                        }
                        _ => return Err("unsupported or nonlinear arithmetic".into()),
                    };
                    V::Num(z)
                }
            }
            Expr::Compare(op, a, b) => {
                let x = self.expr(a)?;
                let y = self.expr(b)?;
                match (x, y) {
                    (V::Num(x), V::Num(y)) => {
                        let d = Aff {
                            a: x.a.checked_sub(y.a).ok_or("overflow")?,
                            b: x.b.checked_sub(y.b).ok_or("overflow")?,
                        };
                        let (lo, hi) = self.limits(d)?;
                        let r = match op {
                            CompareOp::Lt if hi < 0 => Some(true),
                            CompareOp::Lt if lo >= 0 => Some(false),
                            CompareOp::Gt if lo > 0 => Some(true),
                            CompareOp::Gt if hi <= 0 => Some(false),
                            CompareOp::Le if hi <= 0 => Some(true),
                            CompareOp::Le if lo > 0 => Some(false),
                            CompareOp::Ge if lo >= 0 => Some(true),
                            CompareOp::Ge if hi < 0 => Some(false),
                            CompareOp::Eq if lo == 0 && hi == 0 => Some(true),
                            CompareOp::Eq if hi < 0 || lo > 0 => Some(false),
                            CompareOp::Ne if hi < 0 || lo > 0 => Some(true),
                            CompareOp::Ne if lo == 0 && hi == 0 => Some(false),
                            _ => None,
                        }
                        .ok_or("start-dependent control flow")?;
                        V::Bool(r)
                    }
                    (x, y) if *op == CompareOp::Lt => V::Less(minval(x)?, minval(y)?),
                    _ => return Err("unsupported comparison".into()),
                }
            }
            Expr::Load {
                from: Place::Buffer { param, index },
                width,
                ..
            } if param == self.input => {
                let idx = n(index)?;
                if idx.a != 0 {
                    return Err("start-dependent load".into());
                }
                let base = i128::from(self.lane) * i128::from(self.width);
                let count = width.lanes();
                let first = idx.b.checked_sub(base).ok_or("load index overflow")?;
                for i in 0..count {
                    let j = idx
                        .b
                        .checked_add(i as i128)
                        .and_then(|x| x.checked_sub(base))
                        .ok_or("load index overflow")?;
                    if j < 0 || j >= i128::from(self.width) {
                        return Err("load outside lane row".into());
                    }
                }
                if count == 1 {
                    let j = first as usize;
                    let mut bits = [0; 4];
                    bits[j / 64] |= 1u64 << (j % 64);
                    V::Min(bits)
                } else {
                    V::Vec {
                        first: first as usize,
                        len: count as usize,
                    }
                }
            }
            Expr::Extract { vector, lane } => {
                let V::Vec { first, len } = self.expr(vector)? else {
                    return Err("extract of nonvector".into());
                };
                if *lane as usize >= len {
                    return Err("extract out of range".into());
                }
                let j = first + *lane as usize;
                let mut bits = [0; 4];
                bits[j / 64] |= 1u64 << (j % 64);
                V::Min(bits)
            }
            _ => return Err(format!("unsupported combine expression: {e:?}")),
        })
    }
    fn block(&mut self, b: &[Stmt]) -> Result<bool, String> {
        for s in b {
            self.fuel = self
                .fuel
                .checked_sub(1)
                .ok_or("combine interpreter fuel exhausted")?;
            match s {
                Stmt::Var { var, .. } => {
                    self.vars.remove(var);
                }
                Stmt::Let { var, value } | Stmt::Assign { var, value } => {
                    let v = self.expr(value)?;
                    self.vars.insert(*var, v);
                }
                Stmt::If {
                    cond,
                    then_block,
                    else_block,
                } => match self.expr(cond)? {
                    V::Bool(x) => {
                        if self.block(if x { then_block } else { else_block })? {
                            return Ok(true);
                        }
                    }
                    V::Less(a, b) => {
                        if !else_block.is_empty() {
                            return Err("minimum branch has else".into());
                        }
                        let mut saved = Vec::with_capacity(then_block.len().saturating_sub(1));
                        let Some((Stmt::Assign { var, value }, prelude)) = then_block.split_last()
                        else {
                            return Err("empty minimum branch".into());
                        };
                        for stmt in prelude {
                            let Stmt::Let { var, value } = stmt else {
                                return Err("minimum branch has effects".into());
                            };
                            let v = self.expr(value)?;
                            saved.push((*var, self.vars.insert(*var, v)));
                        }
                        let old = minval(
                            self.vars
                                .get(var)
                                .cloned()
                                .ok_or("minimum target uninitialized")?,
                        )?;
                        let new = minval(self.expr(value)?)?;
                        if old != b || new != a {
                            return Err("minimum branch operands differ".into());
                        }
                        let mut merged = [0; 4];
                        for i in 0..4 {
                            merged[i] = a[i] | b[i]
                        }
                        for (id, previous) in saved.into_iter().rev() {
                            if let Some(value) = previous {
                                self.vars.insert(id, value);
                            } else {
                                self.vars.remove(&id);
                            }
                        }
                        self.vars.insert(*var, V::Min(merged));
                    }
                    _ => return Err("invalid branch condition".into()),
                },
                Stmt::Loop { body } => {
                    let mut ended = false;
                    for _ in 0..=self.width + 4 {
                        if self.block(body)? {
                            ended = true;
                            break;
                        }
                    }
                    if !ended {
                        return Err("loop not bounded".into());
                    }
                }
                Stmt::Break => return Ok(true),
                Stmt::Store {
                    target: Place::Buffer { param, index },
                    value,
                    width,
                    policy: StorePolicy::Plain,
                    ..
                } if param == self.output && width.lanes() == 1 => {
                    let idx = number(self.expr(index)?)?;
                    if idx
                        != (Aff {
                            a: i128::from(self.per_outer),
                            b: i128::from(self.lane),
                        })
                    {
                        return Err("output mapping differs".into());
                    }
                    let bits = minval(self.expr(value)?)?;
                    for j in 0..256 {
                        let expected = j < self.width as usize;
                        if ((bits[j / 64] >> (j % 64)) & 1 != 0) != expected {
                            return Err("minimum does not cover exactly one row".into());
                        }
                    }
                    self.stores += 1;
                }
                Stmt::Return => return Err("unexpected early return".into()),
                _ => return Err("unsupported combine effect".into()),
            }
        }
        Ok(false)
    }
}

/// Verifies k1 for a launch of exactly `groups` lanes, with legal scalar start
/// in `0..=max_start`; the caller must enforce these bounds and buffer nonalias.
pub fn verify(
    k0: &Kernel,
    k1: &Kernel,
    extent: u32,
    groups_per_outer: u32,
    groups: u32,
    workgroup: u32,
    max_start: u32,
) -> Result<(), String> {
    if extent == 0
        || extent > 256
        || groups == 0
        || workgroup == 0
        || groups % workgroup != 0
        || groups_per_outer == 0
        || groups % groups_per_outer != 0
    {
        return Err("invalid extent or launch shape".into());
    }
    let reduction = super::recognize::recognize(k0)?;
    if reduction.extent != extent {
        return Err("producer and combine extent differ".into());
    }
    verify_recognized(k1, extent, groups_per_outer, groups, workgroup, max_start)
}

/// Verify the combine after the caller has already proven the producer and
/// established its matching reduction extent.
pub(super) fn verify_recognized(
    k1: &Kernel,
    extent: u32,
    groups_per_outer: u32,
    groups: u32,
    workgroup: u32,
    max_start: u32,
) -> Result<(), String> {
    if extent == 0
        || extent > 256
        || groups == 0
        || workgroup == 0
        || groups % workgroup != 0
        || groups_per_outer == 0
        || groups % groups_per_outer != 0
    {
        return Err("invalid extent or launch shape".into());
    }
    let [
        Param::Scalar {
            name: scalar,
            ty: Type::Scalar(ScalarType::I32),
        },
        Param::Buffer {
            name: input,
            elem: ElemType::Value(Type::Scalar(ScalarType::I32)),
            access: Access::Read,
            ..
        },
        Param::Buffer {
            name: output,
            elem: ElemType::Value(Type::Scalar(ScalarType::I32)),
            access: Access::Write | Access::ReadWrite,
            ..
        },
    ] = k1.params.as_slice()
    else {
        return Err("combine ABI differs".into());
    };
    if !k1.shared.is_empty() || !k1.private.is_empty() {
        return Err("combine has local storage".into());
    }
    for lane in 0..groups {
        let mut run = Run {
            vars: Vars::default(),
            scalar,
            input,
            output,
            lane,
            workgroup,
            width: extent,
            per_outer: groups_per_outer,
            max_start,
            stores: 0,
            fuel: 100_000,
        };
        let body = match k1.body.last() {
            Some(Stmt::Return) => &k1.body[..k1.body.len() - 1],
            _ => &k1.body[..],
        };
        run.block(body)?;
        if run.stores != 1 {
            return Err(format!("lane {lane} does not store exactly once"));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use radix_kir::param::AlignFact;
    use radix_kir::types::AccessWidth;

    fn run() -> Run<'static> {
        Run {
            vars: Vars::default(),
            scalar: "start",
            input: "input",
            output: "output",
            lane: 0,
            workgroup: 1,
            width: 4,
            per_outer: 1,
            max_start: 0,
            stores: 0,
            fuel: 100,
        }
    }
    fn load(index: Expr) -> Expr {
        Expr::Load {
            from: Place::Buffer {
                param: "input".into(),
                index: Box::new(index),
            },
            width: AccessWidth::W4,
            align: AlignFact::Element,
        }
    }
    fn int(value: i128) -> Expr {
        Expr::Const(Constant::Int {
            ty: ScalarType::I64,
            value,
        })
    }
    #[test]
    fn dense_and_sparse_slots_preserve_updates_and_removals() {
        let mut vars = Vars::default();
        for id in [VarId(0), VarId(4095), VarId(4096), VarId(u32::MAX)] {
            assert_eq!(vars.insert(id, V::Bool(true)), None);
            assert_eq!(vars.insert(id, V::Bool(false)), Some(V::Bool(true)));
            assert_eq!(vars.get(&id), Some(&V::Bool(false)));
            assert_eq!(vars.remove(&id), Some(V::Bool(false)));
            assert_eq!(vars.get(&id), None);
        }
    }
    #[test]
    fn load_and_extract_reject_invalid_indices() {
        let mut r = run();
        assert!(
            r.expr(&Expr::Extract {
                vector: Box::new(load(int(0))),
                lane: 4
            })
            .is_err()
        );
        assert!(r.expr(&load(int(1))).is_err());
        r.lane = 1;
        assert!(r.expr(&load(int(i128::MIN))).is_err());
        r.lane = 0;
        assert!(r.expr(&load(int(i128::MAX))).is_err());
    }
    #[test]
    fn minimum_branch_restores_duplicate_prelude_writes() {
        let mut r = run();
        let (a, b, temp) = (VarId(1), VarId(2), VarId(3));
        r.vars.insert(a, V::Min([1, 0, 0, 0]));
        r.vars.insert(b, V::Min([2, 0, 0, 0]));
        r.vars.insert(temp, V::Bool(true));
        let branch = Stmt::If {
            cond: Expr::Compare(
                CompareOp::Lt,
                Box::new(Expr::Var(a)),
                Box::new(Expr::Var(b)),
            ),
            then_block: vec![
                Stmt::Let {
                    var: temp,
                    value: Expr::Const(Constant::Bool(false)),
                },
                Stmt::Let {
                    var: temp,
                    value: Expr::Const(Constant::Bool(true)),
                },
                Stmt::Assign {
                    var: b,
                    value: Expr::Var(a),
                },
            ],
            else_block: vec![],
        };
        assert_eq!(r.block(&[branch]), Ok(false));
        assert_eq!(r.vars.get(&temp), Some(&V::Bool(true)));
        assert_eq!(r.vars.get(&b), Some(&V::Min([3, 0, 0, 0])));
    }
}
