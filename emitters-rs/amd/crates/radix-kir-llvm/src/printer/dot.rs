//! `Dot` and wide loads for the LLVM KIR printer.

use super::{
    AccessWidth, AlignFact, Expr, KernelPrinter, Place, PrintError, StorePolicy, Ty, VarId,
    internal, not_yet,
};

impl KernelPrinter<'_> {
    /// The lanes of a supported wide load as scalar values.
    ///
    /// A load whose alignment is proven to the vector's natural alignment
    /// (`AlignFact::Bytes`) is one vector load; with element alignment only,
    /// each lane is its own element load (a vector access on NVPTX and AMDGCN
    /// needs the natural alignment the access must prove).
    fn wide_lanes(&mut self, expr: &Expr) -> Result<(Vec<String>, Ty), PrintError> {
        let Expr::Load { from, width, align } = expr else {
            return Err(internal("a wide operand that is not a wide load"));
        };
        if *width == AccessWidth::W1 {
            return Err(internal("a wide operand that is a scalar load"));
        }
        let (pointer, elem) = self.place(from)?;
        // The follow-on lanes stay in the place's own address space.
        let space = if matches!(from, Place::Shared { .. }) {
            3
        } else {
            1
        };
        if !matches!(
            elem,
            Ty::F32
                | Ty::F64
                | Ty::I32
                | Ty::U32
                | Ty::I64
                | Ty::U64
                | Ty::I16
                | Ty::U16
                | Ty::I8
                | Ty::U8
                | Ty::F16
                | Ty::Bf16
        ) {
            return Err(not_yet(format!(
                "a wide load of {} elements (unsupported type)",
                elem.name()
            )));
        }
        let llvm = elem.llvm();
        let lanes = width.lanes();
        let natural = lanes * elem.align();
        let values = if matches!(align, AlignFact::Bytes(bytes) if *bytes >= natural && *bytes % natural == 0)
        {
            let (vector, _) = self.bind(
                &format!("load <{lanes} x {llvm}>, {pointer}, align {natural}"),
                elem,
            );
            (0..lanes)
                .map(|lane| {
                    self.bind(
                        &format!("extractelement <{lanes} x {llvm}> {vector}, i32 {lane}"),
                        elem,
                    )
                    .0
                })
                .collect::<Vec<_>>()
        } else {
            let mut values = Vec::new();
            for lane in 0..lanes {
                let at = if lane == 0 {
                    pointer.clone()
                } else {
                    let next = self.fresh("p");
                    self.line(&format!(
                        "{next} = getelementptr inbounds {llvm}, {pointer}, i64 {lane}"
                    ));
                    format!("ptr addrspace({space}) {next}")
                };
                values.push(
                    self.bind(&format!("load {llvm}, {at}, align {}", elem.align()), elem)
                        .0,
                );
            }
            values
        };
        if matches!(elem, Ty::F16 | Ty::Bf16) {
            let values = values
                .into_iter()
                .map(|value| {
                    self.bind(&format!("fpext {llvm} {value} to float"), Ty::F32)
                        .0
                })
                .collect();
            Ok((values, Ty::F32))
        } else {
            Ok((values, elem))
        }
    }

    /// `let var = <wide load>`: the lanes, loaded once.
    pub(super) fn wide_let(&mut self, var: VarId, value: &Expr) -> Result<(), PrintError> {
        let lanes = self.wide_lanes(value)?;
        self.wide_vars.insert(var, lanes);
        Ok(())
    }

    /// One lane of a wide variable.
    pub(super) fn wide_lane(&self, var: VarId, lane: u8) -> Result<(String, Ty), PrintError> {
        self.wide_vars
            .get(&var)
            .and_then(|(lanes, ty)| lanes.get(usize::from(lane)).map(|lane| (lane.clone(), *ty)))
            .ok_or_else(|| internal("an extract from a variable that is not a wide load"))
    }

    /// A wide store: the lanes gathered into one vector stored at element
    /// alignment, the write side of a wide load. The value is a `Let`-bound
    /// wide variable or a wide load; a policy that would narrow the value is
    /// refused by name (a vector has no single width to narrow).
    pub(super) fn wide_store(
        &mut self,
        pointer: &str,
        elem: Ty,
        value: &Expr,
        width: AccessWidth,
        policy: StorePolicy,
    ) -> Result<(), PrintError> {
        if policy != StorePolicy::Plain {
            return Err(not_yet(format!(
                "a wide store under the {} policy",
                policy.name()
            )));
        }
        if !matches!(elem, Ty::F32 | Ty::I32) {
            return Err(not_yet(format!(
                "a wide store of {} elements (only f32 and i32)",
                elem.name()
            )));
        }
        let lanes = width.lanes();
        let (values, value_elem) = match value {
            Expr::Var(var) => {
                let Some((lane_values, value_elem)) = self.wide_vars.get(var).cloned() else {
                    return Err(internal(
                        "a wide store of a variable that is not a wide load",
                    ));
                };
                (lane_values, value_elem)
            }
            Expr::Pack { lanes: lane_exprs } => {
                if lane_exprs.len() != lanes as usize {
                    return Err(internal("a pack whose lane count is not the stated width"));
                }
                let mut typed = Vec::with_capacity(lane_exprs.len());
                for lane in lane_exprs {
                    typed.push(self.expr(lane)?);
                }
                let elem = typed[0].1;
                if typed.iter().any(|(_, ty)| *ty != elem) {
                    return Err(internal("a pack whose lanes are of different types"));
                }
                (typed.into_iter().map(|(text, _)| text).collect(), elem)
            }
            other => self.wide_lanes(other)?,
        };
        if values.len() != lanes as usize {
            return Err(internal("a wide store whose value is not the stated width"));
        }
        if value_elem != elem {
            return Err(internal(format!(
                "a wide store of {} into a {} element",
                value_elem.name(),
                elem.name()
            )));
        }
        let llvm = elem.llvm();
        let mut vector = self
            .bind(
                &format!(
                    "insertelement <{lanes} x {llvm}> zeroinitializer, {llvm} {}, i32 0",
                    values[0]
                ),
                elem,
            )
            .0;
        for (lane, lane_value) in values.iter().enumerate().skip(1) {
            vector = self
                .bind(
                    &format!(
                        "insertelement <{lanes} x {llvm}> {vector}, {llvm} {lane_value}, i32 {lane}"
                    ),
                    elem,
                )
                .0;
        }
        self.line(&format!(
            "store <{lanes} x {llvm}> {vector}, {pointer}, align 4"
        ));
        Ok(())
    }

    /// The `f32` lanes of a `Dot` operand of `width` lanes.
    fn dot_lanes(&mut self, expr: &Expr, width: AccessWidth) -> Result<Vec<String>, PrintError> {
        if !matches!(expr, Expr::Load { width: wide, .. } if *wide == width && width != AccessWidth::W1)
        {
            return Err(internal(
                "a dot whose operand width is not the stated width",
            ));
        }
        let (lanes, elem) = self.wide_lanes(expr)?;
        if elem != Ty::F32 {
            return Err(not_yet("a wide load of i32 elements in a dot (only f32)"));
        }
        Ok(lanes)
    }

    /// `Dot`: the products of two wide `f32` loads accumulated lane by lane
    /// with fused multiply-adds (the target-defined order).
    pub(super) fn dot(
        &mut self,
        a: &Expr,
        b: &Expr,
        width: AccessWidth,
    ) -> Result<(String, Ty), PrintError> {
        let a = self.dot_lanes(a, width)?;
        let b = self.dot_lanes(b, width)?;
        self.module
            .declarations
            .insert("declare float @llvm.fma.f32(float, float, float)".to_owned());
        let mut lanes = a.iter().zip(&b);
        let Some((x, y)) = lanes.next() else {
            return Err(internal("a dot of no lanes"));
        };
        let mut sum = self.bind(&format!("fmul float {x}, {y}"), Ty::F32).0;
        for (x, y) in lanes {
            sum = self
                .bind(
                    &format!("call float @llvm.fma.f32(float {x}, float {y}, float {sum})"),
                    Ty::F32,
                )
                .0;
        }
        Ok((sum, Ty::F32))
    }
}
