//! KIR expression and control-flow emission for factor-table preparation.

use super::{
    SpaceOptPrepSource, SpaceOptRowAtom, SpaceOptRowConstAtom, SpaceOptRowResidual,
    SpaceOptRowWeight, width_to_scalar,
};
use radix_kir::build::expr::{add, convert, eq, lit_int, lt, mul, select, sub};
use radix_kir::build::{BufferRef, KernelBuilder, Local};
use radix_kir::ir::ArithOp;
use radix_kir::{Expr, ScalarType, Size};
use radix_mir::{
    MirDeviceAxisDomain, MirDeviceFactorTerm, MirDeviceIntWidth, MirDevicePairFactor,
    MirDeviceRowAxisIndexMode, MirDeviceSpaceFactorPlan, MirDeviceUnaryFactor, MirFactorCaptureId,
};

pub(super) enum BoundCapture {
    Scalar {
        expr: Expr,
        width: MirDeviceIntWidth,
    },
    Tensor {
        buf: BufferRef,
        elem_width: MirDeviceIntWidth,
        shape: Vec<u64>,
    },
}

struct PrepEmitter<'a> {
    k: &'a mut KernelBuilder,
    plan: &'a MirDeviceSpaceFactorPlan,
    captures: &'a [BoundCapture],
    acc_scalar: ScalarType,
    index_scalar: ScalarType,
}

impl<'a> PrepEmitter<'a> {
    fn lit_acc(&self, val: i64) -> Expr {
        lit_int(self.acc_scalar, i128::from(val))
    }

    fn lit_idx(&self, val: u64) -> Expr {
        lit_int(self.index_scalar, i128::from(val))
    }

    fn emit_binop(&mut self, op: ArithOp, lhs: Expr, rhs: Expr) -> Expr {
        let out = self.k.declare(self.acc_scalar);
        let raw = Expr::arith(op, lhs, rhs);
        let assigned = if self.acc_scalar == ScalarType::I32 {
            convert(raw, ScalarType::I32)
        } else {
            raw
        };
        self.k.assign(out, assigned);
        out.get()
    }

    fn emit_add_into(&mut self, acc: Local, term: Expr) {
        let raw = add(acc.get(), term);
        let assigned = if self.acc_scalar == ScalarType::I32 {
            convert(raw, ScalarType::I32)
        } else {
            raw
        };
        self.k.assign(acc, assigned);
    }

    fn scale_by_coeff(&mut self, val: Expr, coeff: i64) -> Option<Expr> {
        match coeff {
            0 => None,
            1 => Some(val),
            _ => Some(self.emit_binop(ArithOp::Mul, val, self.lit_acc(coeff))),
        }
    }

    fn decode_axis_expr(&mut self, axis_idx: usize, pos: &Expr) -> Expr {
        match &self.plan.axis_domains[axis_idx] {
            MirDeviceAxisDomain::Range { start, step, .. } => {
                let pos_acc = convert(pos.clone(), self.acc_scalar);
                let scaled = if *step == 1 {
                    pos_acc
                } else {
                    self.emit_binop(ArithOp::Mul, pos_acc, self.lit_acc(*step))
                };
                if *start == 0 {
                    scaled
                } else {
                    self.emit_binop(ArithOp::Add, self.lit_acc(*start), scaled)
                }
            }
            MirDeviceAxisDomain::ExplicitValues(values) => {
                let expr = self.build_explicit_select_tree(pos, values, 0, values.len());
                self.k.bind(expr)
            }
        }
    }

    fn build_explicit_select_tree(&self, pos: &Expr, values: &[i64], lo: usize, hi: usize) -> Expr {
        if hi - lo == 1 {
            return self.lit_acc(values[lo]);
        }
        let mid = lo + (hi - lo) / 2;
        let then_expr = self.build_explicit_select_tree(pos, values, lo, mid);
        let else_expr = self.build_explicit_select_tree(pos, values, mid, hi);
        let mid_idx = lit_int(self.index_scalar, mid as i128);
        select(lt(pos.clone(), mid_idx), then_expr, else_expr)
    }

    fn load_scalar_capture(&mut self, id: MirFactorCaptureId) -> Expr {
        let Some(BoundCapture::Scalar { expr, width }) = self.captures.get(id.0 as usize) else {
            return self.lit_acc(0);
        };
        if width_to_scalar(*width) == self.acc_scalar {
            expr.clone()
        } else {
            convert(expr.clone(), self.acc_scalar)
        }
    }

    fn load_tensor_at(&mut self, id: MirFactorCaptureId, flat_index: Expr) -> Expr {
        let Some(BoundCapture::Tensor {
            buf, elem_width, ..
        }) = self.captures.get(id.0 as usize)
        else {
            return self.lit_acc(0);
        };
        let loaded = buf.load(flat_index);
        if width_to_scalar(*elem_width) == self.acc_scalar {
            self.k.bind(loaded)
        } else {
            self.k.bind(convert(loaded, self.acc_scalar))
        }
    }

    fn tensor_flat_index(
        &self,
        id: MirFactorCaptureId,
        r: &Expr,
        row_dim: u8,
        axis_spec: Option<(u8, &Expr, &Expr, MirDeviceRowAxisIndexMode)>,
    ) -> Expr {
        let Some(BoundCapture::Tensor { shape, .. }) = self.captures.get(id.0 as usize) else {
            return self.lit_idx(0);
        };
        let Some((_, pos, x_val, mode)) = axis_spec else {
            return r.clone();
        };
        let axis_idx = match mode {
            MirDeviceRowAxisIndexMode::CoordinatePosition => pos.clone(),
            MirDeviceRowAxisIndexMode::AxisValue => convert(x_val.clone(), self.index_scalar),
        };
        let (idx0, idx1) = if row_dim == 0 {
            (r.clone(), axis_idx)
        } else {
            (axis_idx, r.clone())
        };
        add(mul(idx0, self.lit_idx(shape[1])), idx1)
    }

    fn emit_mir_terms(
        &mut self,
        acc: Local,
        terms: &[MirDeviceFactorTerm],
        axis_ctx: &[(u32, Expr, Expr)],
    ) {
        let find_axis = |axis: u32| -> Option<(&Expr, &Expr)> {
            axis_ctx
                .iter()
                .find(|(a, _, _)| *a == axis)
                .map(|(_, pos, x)| (pos, x))
        };

        for &term in terms {
            match term {
                MirDeviceFactorTerm::Constant { value } => {
                    if value != 0 {
                        self.emit_add_into(acc, self.lit_acc(value));
                    }
                }
                MirDeviceFactorTerm::AxisLinear { axis, coeff } => {
                    if let Some((_, x)) = find_axis(axis)
                        && let Some(scaled) = self.scale_by_coeff(x.clone(), coeff)
                    {
                        self.emit_add_into(acc, scaled);
                    }
                }
                MirDeviceFactorTerm::AxisSquare { axis, coeff } => {
                    if coeff != 0
                        && let Some((_, x)) = find_axis(axis)
                    {
                        let sq = self.emit_binop(ArithOp::Mul, x.clone(), x.clone());
                        if let Some(scaled) = self.scale_by_coeff(sq, coeff) {
                            self.emit_add_into(acc, scaled);
                        }
                    }
                }
                MirDeviceFactorTerm::AxisPairProduct {
                    left_axis,
                    right_axis,
                    coeff,
                } => {
                    if coeff != 0
                        && let (Some((_, xl)), Some((_, xr))) =
                            (find_axis(left_axis), find_axis(right_axis))
                    {
                        let prod = self.emit_binop(ArithOp::Mul, xl.clone(), xr.clone());
                        if let Some(scaled) = self.scale_by_coeff(prod, coeff) {
                            self.emit_add_into(acc, scaled);
                        }
                    }
                }
                MirDeviceFactorTerm::ScalarCapture { capture, coeff } => {
                    let cap = self.load_scalar_capture(capture);
                    if let Some(scaled) = self.scale_by_coeff(cap, coeff) {
                        self.emit_add_into(acc, scaled);
                    }
                }
                MirDeviceFactorTerm::AxisByScalarCapture {
                    axis,
                    capture,
                    coeff,
                } => {
                    if coeff != 0
                        && let Some((_, x)) = find_axis(axis)
                    {
                        let cap = self.load_scalar_capture(capture);
                        let prod = self.emit_binop(ArithOp::Mul, x.clone(), cap);
                        if let Some(scaled) = self.scale_by_coeff(prod, coeff) {
                            self.emit_add_into(acc, scaled);
                        }
                    }
                }
                MirDeviceFactorTerm::RowSumTerm {
                    row_extent,
                    row_tensor_capture,
                    row_dim,
                    axis_dim,
                    coeff,
                } => {
                    if coeff == 0 {
                        continue;
                    }
                    let zero_idx = self.lit_idx(0);
                    let end_idx = self.lit_idx(row_extent);
                    let axis_owned = axis_dim.and_then(|(dim, axis, mode)| {
                        find_axis(axis).map(|(p, x)| (dim, p.clone(), x.clone(), mode))
                    });
                    self.k.for_range(zero_idx, end_idx, Size::lit(1), |k, r| {
                        let mut inner = PrepEmitter {
                            k,
                            plan: self.plan,
                            captures: self.captures,
                            acc_scalar: self.acc_scalar,
                            index_scalar: self.index_scalar,
                        };
                        let axis_ref = axis_owned.as_ref().map(|(d, p, x, m)| (*d, p, x, *m));
                        let flat =
                            inner.tensor_flat_index(row_tensor_capture, &r, row_dim, axis_ref);
                        let loaded = inner.load_tensor_at(row_tensor_capture, flat);
                        if let Some(scaled) = inner.scale_by_coeff(loaded, coeff) {
                            inner.emit_add_into(acc, scaled);
                        }
                    });
                }
            }
        }
    }

    fn eval_row_const(&mut self, r: &Expr, atoms: &[SpaceOptRowConstAtom]) -> Option<Expr> {
        let mut sum: Option<Expr> = None;
        for &atom in atoms {
            let term = match atom {
                SpaceOptRowConstAtom::Constant(v) => (v != 0).then(|| self.lit_acc(v)),
                SpaceOptRowConstAtom::RowTensorRead {
                    capture,
                    row_dim,
                    coeff,
                } => {
                    if coeff == 0 {
                        None
                    } else {
                        let flat = self.tensor_flat_index(capture, r, row_dim, None);
                        let loaded = self.load_tensor_at(capture, flat);
                        self.scale_by_coeff(loaded, coeff)
                    }
                }
            };
            if let Some(term) = term {
                sum = Some(match sum {
                    None => term,
                    Some(prev) => self.emit_binop(ArithOp::Add, prev, term),
                });
            }
        }
        sum
    }

    fn eval_row_axis(
        &mut self,
        r: &Expr,
        pos: &Expr,
        x_val: &Expr,
        atoms: &[SpaceOptRowAtom],
    ) -> Option<Expr> {
        let mut sum: Option<Expr> = None;
        for &atom in atoms {
            let term = match atom {
                SpaceOptRowAtom::AxisValue { coeff } => self.scale_by_coeff(x_val.clone(), coeff),
                SpaceOptRowAtom::AxisTensorRead {
                    capture,
                    row_dim,
                    axis_dim,
                    mode,
                    coeff,
                } => {
                    if coeff == 0 {
                        None
                    } else {
                        let flat = self.tensor_flat_index(
                            capture,
                            r,
                            row_dim,
                            Some((axis_dim, pos, x_val, mode)),
                        );
                        let loaded = self.load_tensor_at(capture, flat);
                        self.scale_by_coeff(loaded, coeff)
                    }
                }
            };
            if let Some(term) = term {
                sum = Some(match sum {
                    None => term,
                    Some(prev) => self.emit_binop(ArithOp::Add, prev, term),
                });
            }
        }
        sum
    }

    fn eval_row_weight(&mut self, r: &Expr, weight: Option<SpaceOptRowWeight>) -> Option<Expr> {
        match weight {
            None => None,
            Some(SpaceOptRowWeight::Constant(1)) => None,
            Some(SpaceOptRowWeight::Constant(w)) => Some(self.lit_acc(w)),
            Some(SpaceOptRowWeight::RowTensorRead { capture, row_dim }) => {
                let flat = self.tensor_flat_index(capture, r, row_dim, None);
                Some(self.load_tensor_at(capture, flat))
            }
        }
    }

    fn emit_row_residual_constant(
        &mut self,
        acc: Local,
        row_extent: u64,
        scalar_constant: i64,
        residuals: &[SpaceOptRowResidual],
    ) {
        if scalar_constant != 0 {
            self.emit_add_into(acc, self.lit_acc(scalar_constant));
        }
        let has_const_work = residuals.iter().any(|res| !res.constant_atoms.is_empty());
        if !has_const_work {
            return;
        }
        let zero_idx = self.lit_idx(0);
        let end_idx = self.lit_idx(row_extent);
        self.k.for_range(zero_idx, end_idx, Size::lit(1), |k, r| {
            let mut inner = PrepEmitter {
                k,
                plan: self.plan,
                captures: self.captures,
                acc_scalar: self.acc_scalar,
                index_scalar: self.index_scalar,
            };
            for res in residuals {
                if let Some(c) = inner.eval_row_const(&r, &res.constant_atoms) {
                    let sq = inner.emit_binop(ArithOp::Mul, c.clone(), c);
                    let weighted = match inner.eval_row_weight(&r, res.weight) {
                        Some(w) => inner.emit_binop(ArithOp::Mul, w, sq),
                        None => sq,
                    };
                    inner.emit_add_into(acc, weighted);
                }
            }
        });
    }

    fn emit_row_residual_unary(
        &mut self,
        acc: Local,
        row_extent: u64,
        residuals: &[SpaceOptRowResidual],
        axis: u32,
        pos: &Expr,
        x_val: &Expr,
    ) {
        let has_axis_work = residuals
            .iter()
            .any(|res| res.axis_atoms.contains_key(&axis));
        if !has_axis_work {
            return;
        }
        let zero_idx = self.lit_idx(0);
        let end_idx = self.lit_idx(row_extent);
        self.k.for_range(zero_idx, end_idx, Size::lit(1), |k, r| {
            let mut inner = PrepEmitter {
                k,
                plan: self.plan,
                captures: self.captures,
                acc_scalar: self.acc_scalar,
                index_scalar: self.index_scalar,
            };
            for res in residuals {
                let Some(atoms) = res.axis_atoms.get(&axis) else {
                    continue;
                };
                let Some(u) = inner.eval_row_axis(&r, pos, x_val, atoms) else {
                    continue;
                };
                let u_sq = inner.emit_binop(ArithOp::Mul, u.clone(), u.clone());
                let term = match inner.eval_row_const(&r, &res.constant_atoms) {
                    Some(c) => {
                        let two_c = inner.emit_binop(ArithOp::Mul, inner.lit_acc(2), c);
                        let cross = inner.emit_binop(ArithOp::Mul, two_c, u);
                        inner.emit_binop(ArithOp::Add, u_sq, cross)
                    }
                    None => u_sq,
                };
                let weighted = match inner.eval_row_weight(&r, res.weight) {
                    Some(w) => inner.emit_binop(ArithOp::Mul, w, term),
                    None => term,
                };
                inner.emit_add_into(acc, weighted);
            }
        });
    }

    fn emit_row_residual_pair(
        &mut self,
        acc: Local,
        row_extent: u64,
        residuals: &[SpaceOptRowResidual],
        left: (u32, &Expr, &Expr),
        right: (u32, &Expr, &Expr),
    ) {
        let has_pair_work = residuals.iter().any(|res| {
            res.axis_atoms.contains_key(&left.0) && res.axis_atoms.contains_key(&right.0)
        });
        if !has_pair_work {
            return;
        }
        let zero_idx = self.lit_idx(0);
        let end_idx = self.lit_idx(row_extent);
        self.k.for_range(zero_idx, end_idx, Size::lit(1), |k, r| {
            let mut inner = PrepEmitter {
                k,
                plan: self.plan,
                captures: self.captures,
                acc_scalar: self.acc_scalar,
                index_scalar: self.index_scalar,
            };
            for res in residuals {
                let (Some(l_atoms), Some(r_atoms)) =
                    (res.axis_atoms.get(&left.0), res.axis_atoms.get(&right.0))
                else {
                    continue;
                };
                let Some(ul) = inner.eval_row_axis(&r, left.1, left.2, l_atoms) else {
                    continue;
                };
                let Some(ur) = inner.eval_row_axis(&r, right.1, right.2, r_atoms) else {
                    continue;
                };
                let prod = inner.emit_binop(ArithOp::Mul, ul, ur);
                let two_prod = inner.emit_binop(ArithOp::Mul, inner.lit_acc(2), prod);
                let weighted = match inner.eval_row_weight(&r, res.weight) {
                    Some(w) => inner.emit_binop(ArithOp::Mul, w, two_prod),
                    None => two_prod,
                };
                inner.emit_add_into(acc, weighted);
            }
        });
    }
}

pub(super) enum SliceTarget<'a> {
    Constant,
    Unary(&'a MirDeviceUnaryFactor),
    Pair(&'a MirDevicePairFactor),
}

impl SliceTarget<'_> {
    const fn end_cells(&self, plan: &MirDeviceSpaceFactorPlan) -> u64 {
        match self {
            Self::Constant => plan.constant.slice.offset_cells + plan.constant.slice.len_cells,
            Self::Unary(u) => u.slice.offset_cells + u.slice.len_cells,
            Self::Pair(p) => p.slice.offset_cells + p.slice.len_cells,
        }
    }
}

fn emit_slice_body(
    emitter: &mut PrepEmitter<'_>,
    source: &SpaceOptPrepSource,
    slice: &SliceTarget<'_>,
    gid: &Expr,
    acc: Local,
) {
    match slice {
        SliceTarget::Constant => match source {
            SpaceOptPrepSource::FromMirPlan { plan, .. } => {
                emitter.emit_mir_terms(acc, &plan.constant.terms, &[]);
            }
            SpaceOptPrepSource::RowResiduals {
                row_extent,
                scalar_constant,
                residuals,
                ..
            } => {
                emitter.emit_row_residual_constant(acc, *row_extent, *scalar_constant, residuals);
            }
        },
        SliceTarget::Unary(u) => {
            let pos = emitter
                .k
                .bind(sub(gid.clone(), emitter.lit_idx(u.slice.offset_cells)));
            let x_val = emitter.decode_axis_expr(u.axis as usize, &pos);
            match source {
                SpaceOptPrepSource::FromMirPlan { .. } => {
                    emitter.emit_mir_terms(acc, &u.terms, &[(u.axis, pos, x_val)]);
                }
                SpaceOptPrepSource::RowResiduals {
                    row_extent,
                    residuals,
                    ..
                } => {
                    emitter.emit_row_residual_unary(
                        acc,
                        *row_extent,
                        residuals,
                        u.axis,
                        &pos,
                        &x_val,
                    );
                }
            }
        }
        SliceTarget::Pair(p) => {
            let local = emitter
                .k
                .bind(sub(gid.clone(), emitter.lit_idx(p.slice.offset_cells)));
            let right_ext = emitter.lit_idx(p.right_extent);
            let pos_l = emitter
                .k
                .bind(Expr::arith(ArithOp::Div, local.clone(), right_ext.clone()));
            let pos_r = emitter.k.bind(Expr::arith(ArithOp::Rem, local, right_ext));
            let xl = emitter.decode_axis_expr(p.left_axis as usize, &pos_l);
            let xr = emitter.decode_axis_expr(p.right_axis as usize, &pos_r);
            match source {
                SpaceOptPrepSource::FromMirPlan { .. } => {
                    emitter.emit_mir_terms(
                        acc,
                        &p.terms,
                        &[(p.left_axis, pos_l, xl), (p.right_axis, pos_r, xr)],
                    );
                }
                SpaceOptPrepSource::RowResiduals {
                    row_extent,
                    residuals,
                    ..
                } => {
                    emitter.emit_row_residual_pair(
                        acc,
                        *row_extent,
                        residuals,
                        (p.left_axis, &pos_l, &xl),
                        (p.right_axis, &pos_r, &xr),
                    );
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_slice_chain(
    k: &mut KernelBuilder,
    plan: &MirDeviceSpaceFactorPlan,
    captures: &[BoundCapture],
    acc_scalar: ScalarType,
    index_scalar: ScalarType,
    source: &SpaceOptPrepSource,
    slices: &[SliceTarget<'_>],
    gid: &Expr,
    acc: Local,
) {
    let Some((first, rest)) = slices.split_first() else {
        return;
    };
    if rest.is_empty() {
        let mut emitter = PrepEmitter {
            k,
            plan,
            captures,
            acc_scalar,
            index_scalar,
        };
        emit_slice_body(&mut emitter, source, first, gid, acc);
        return;
    }

    let cond = match first {
        SliceTarget::Constant => eq(gid.clone(), lit_int(index_scalar, 0)),
        SliceTarget::Unary(_) | SliceTarget::Pair(_) => {
            let end = first.end_cells(plan);
            lt(gid.clone(), lit_int(index_scalar, i128::from(end)))
        }
    };

    k.if_else(
        cond,
        |then_k| {
            let mut emitter = PrepEmitter {
                k: then_k,
                plan,
                captures,
                acc_scalar,
                index_scalar,
            };
            emit_slice_body(&mut emitter, source, first, gid, acc);
        },
        |else_k| {
            emit_slice_chain(
                else_k,
                plan,
                captures,
                acc_scalar,
                index_scalar,
                source,
                rest,
                gid,
                acc,
            );
        },
    );
}
