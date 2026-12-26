//! `Dot` and wide loads for the MSL KIR printer.
//!
//! A wide load reads `width` consecutive elements as a packed vector (element
//! alignment is enough). Half-precision storage widens to float lanes.
//! A `Let` of a wide load binds that vector, and
//! `Extract` of the variable reads one of its lanes.

use super::*;

/// The address-space qualifier of a wide access to `place`: a shared array
/// is threadgroup memory, everything else device memory.
fn wide_space(place: &Place) -> &'static str {
    if matches!(place, Place::Shared { .. }) {
        "threadgroup"
    } else {
        "device"
    }
}

impl KernelPrinter<'_> {
    /// The MSL value of a wide load, and its element type.
    fn wide_load(&mut self, expr: &Expr) -> Result<(String, Ty, u32), PrintError> {
        let Expr::Load { from, width, .. } = expr else {
            return Err(internal("a wide operand that is not a wide load"));
        };
        if *width == AccessWidth::W1 {
            return Err(internal("a wide operand that is a scalar load"));
        }
        let (place, elem) = self.place(from)?;
        let lanes = width.lanes();
        let space = wide_space(from);
        let msl = match elem {
            Ty::F32 => "float",
            Ty::I32 => "int",
            Ty::U32 => "uint",
            Ty::I64 => "long",
            Ty::U64 => "ulong",
            Ty::I16 => "short",
            Ty::U16 => "ushort",
            Ty::I8 => "char",
            Ty::U8 => "uchar",
            Ty::F16 => "half",
            Ty::Bf16 => "float",
            other => {
                return Err(not_yet(format!(
                    "a wide load of {} elements (unsupported type)",
                    other.name()
                )));
            }
        };
        let load = if elem == Ty::Bf16 {
            self.helpers.insert(Helper::Bfloat16);
            let fn_name = match lanes {
                2 => "kir_bf16x2_to_f32",
                4 => "kir_bf16x4_to_f32",
                _ => {
                    return Err(not_yet(format!("a wide load of {lanes} bf16 elements")));
                }
            };
            format!("{fn_name}(ushort{lanes}(*({space} const packed_ushort{lanes}*)(&{place})))")
        } else if elem == Ty::F16 {
            format!("float{lanes}(*({space} const packed_half{lanes}*)(&{place}))")
        } else {
            format!("{msl}{lanes}(*({space} const packed_{msl}{lanes}*)(&{place}))")
        };
        Ok((
            load,
            if matches!(elem, Ty::F16 | Ty::Bf16) {
                Ty::F32
            } else {
                elem
            },
            lanes,
        ))
    }

    /// A wide store: one packed write of `width` consecutive elements at
    /// element alignment, the write side of a wide load. The value is a
    /// `Let`-bound wide variable or a wide load; a policy that would narrow
    /// the value is refused by name (a vector has no single width to
    /// narrow).
    pub(super) fn wide_store(
        &mut self,
        target: &Place,
        place: &str,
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
        if elem == Ty::Bf16 {
            return Err(not_yet("a wide store of bf16 elements"));
        }
        let space = wide_space(target);
        let (text, value_elem, lanes) = match value {
            Expr::Var(var) => {
                let Some((elem, lanes)) = self.wide_vars.get(var).copied() else {
                    return Err(internal(
                        "a wide store of a variable that is not a wide load",
                    ));
                };
                (format!("v{}", var.0), elem, lanes)
            }
            Expr::Pack { lanes: lane_exprs } => {
                if lane_exprs.len() != width.lanes() as usize {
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
                let joined = typed
                    .iter()
                    .map(|(text, _)| text.as_str())
                    .collect::<Vec<_>>()
                    .join(", ");
                (
                    format!("{}{}({})", elem.msl(), typed.len(), joined),
                    elem,
                    typed.len() as u32,
                )
            }
            other => self.wide_load(other)?,
        };
        if lanes != width.lanes() {
            return Err(internal("a wide store whose value is not the stated width"));
        }
        if value_elem != elem {
            return Err(internal(format!(
                "a wide store of {} into a {} element",
                value_elem.name(),
                elem.name()
            )));
        }
        if !matches!(elem, Ty::F32 | Ty::I32) {
            return Err(not_yet(format!(
                "a wide store of {} elements (only f32 and i32)",
                elem.name()
            )));
        }
        let msl = elem.msl();
        self.line(&format!(
            "*({space} packed_{msl}{lanes}*)(&{place}) = {text};"
        ));
        Ok(())
    }

    /// `let var = <wide load>`: the vector, bound once.
    pub(super) fn wide_let(&mut self, var: VarId, value: &Expr) -> Result<(), PrintError> {
        let (text, elem, lanes) = self.wide_load(value)?;
        self.wide_vars.insert(var, (elem, lanes));
        self.line(&format!("const {}{lanes} v{} = {text};", elem.msl(), var.0));
        Ok(())
    }

    /// One lane of a wide variable.
    pub(super) fn wide_lane(&mut self, var: VarId, lane: u8) -> Result<(String, Ty), PrintError> {
        let Some((elem, lanes)) = self.wide_vars.get(&var).copied() else {
            return Err(internal(
                "an extract from a variable that is not a wide load",
            ));
        };
        let field = match lane {
            0 => "x",
            1 => "y",
            2 => "z",
            3 => "w",
            _ => return Err(internal("a vector lane past 3")),
        };
        if u32::from(lane) >= lanes {
            return Err(internal("a vector lane outside its vector"));
        }
        Ok((format!("v{}.{field}", var.0), elem))
    }

    /// The MSL value of a `Dot` operand: a wide `f32` load.
    fn vector_load(&mut self, expr: &Expr, width: AccessWidth) -> Result<String, PrintError> {
        let Expr::Load { width: wide, .. } = expr else {
            return Err(internal("a dot operand that is not a wide load"));
        };
        if *wide != width || width == AccessWidth::W1 {
            return Err(internal(
                "a dot whose operand width is not the stated width",
            ));
        }
        let (text, elem, _) = self.wide_load(expr)?;
        if elem != Ty::F32 {
            return Err(not_yet(format!(
                "a wide load of {} elements (only f32)",
                elem.name()
            )));
        }
        Ok(text)
    }

    /// `Dot`: the native `dot` of two wide `f32` loads, in the hardware's
    /// order.
    pub(super) fn dot(
        &mut self,
        a: &Expr,
        b: &Expr,
        width: AccessWidth,
    ) -> Result<(String, Ty), PrintError> {
        let a = self.vector_load(a, width)?;
        let b = self.vector_load(b, width)?;
        Ok((format!("dot({a}, {b})"), Ty::F32))
    }
}
