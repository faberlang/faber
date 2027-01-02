//! Matrix fragments for the PTX printer: NVIDIA `mma.sync` tf32, f16 and bf16.
//!
//! A fragment is a register tile of one warp, laid out across its lanes by the
//! hardware. A fragment's role (the left operand `A`, the right operand `B` or
//! the accumulator `C`) is read from its `TileMma` uses, because the per-lane
//! layout differs by role; a fragment used in two roles is refused by name.
//!
//! | Spec (`m x n x k`) | Instruction | Operand registers per lane |
//! | --- | --- | --- |
//! | `f32` `16x8x8` (relaxed, tf32) | `mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32` | `A` four, `B` two (`tf32` bits, rounded to nearest from `f32` by `cvt.rna.tf32.f32`), `C` four `f32` |
//!
//! With lane `l`, group `g = l / 4` and `t = l % 4`: `A[g][t]`, `A[g + 8][t]`,
//! `A[g][t + 4]`, `A[g + 8][t + 4]`; `B[t][g]`, `B[t + 4][g]`; `C[g][2t]`,
//! `C[g][2t + 1]`, `C[g + 8][2t]`, `C[g + 8][2t + 1]`. `FragLoad`'s `transpose`
//! flag reads element `(r, c)` at `c * pitch + r` instead of `r * pitch + c`.
//! Narrow input fragments read 16-bit memory directly and accumulate to `f32`. The integer
//! `mma.sync` shapes are not printed yet and are refused by name.

use crate::kernel::KernelPrinter;
use crate::memory::{Addr, Space};
use crate::types::{Class, Ty, float_literal};
use crate::{internal, not_yet};
use radix_kir::printer::PrintError;
use radix_kir::{Expr, FragEpilogue, FragId, FragShape, FragmentSpec, Place, Stmt};
use std::collections::BTreeMap;

/// What a fragment is in a multiply: the left operand, the right operand or
/// the accumulator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Role {
    A,
    B,
    C,
}

/// A fragment's registers.
#[derive(Debug, Clone)]
pub(crate) enum Fragment {
    /// The four `f32` registers of an accumulator.
    Acc(Vec<String>),
    /// The `tf32` bit registers of an operand.
    Operand(Vec<String>),
}

/// Validated operands for a fragment store epilogue, hoisted before the element loop.
enum PreparedEpilogue {
    Plain,
    Bias(Addr),
    BiasSilu(Addr),
    Silu,
    ScaledResidual {
        residual: Addr,
        scale: String,
    },
    PairedSwiGLU {
        gate: Vec<String>,
        bias_a: Option<Addr>,
        bias_b: Option<Addr>,
    },
    PairedGlu {
        gate: Vec<String>,
        bias_a: Option<Addr>,
        bias_b: Option<Addr>,
    },
}

fn roles_of(block: &[Stmt], roles: &mut BTreeMap<FragId, Vec<Role>>) {
    for stmt in block {
        match stmt {
            Stmt::TileMma { a, b, acc, .. } => {
                for (frag, role) in [(*a, Role::A), (*b, Role::B), (*acc, Role::C)] {
                    let seen = roles.entry(frag).or_default();
                    if !seen.contains(&role) {
                        seen.push(role);
                    }
                }
            }
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                roles_of(then_block, roles);
                roles_of(else_block, roles);
            }
            Stmt::For { body, .. } | Stmt::Loop { body } => roles_of(body, roles),
            _ => {}
        }
    }
}

impl KernelPrinter<'_> {
    fn check_spec(spec: FragmentSpec) -> Result<(), PrintError> {
        let FragShape { m, n, k } = spec.shape;
        if (spec.elem == radix_kir::ScalarType::F32 && (m, n, k) == (16, 8, 8))
            || (matches!(
                spec.elem,
                radix_kir::ScalarType::Bf16 | radix_kir::ScalarType::F16
            ) && (m, n, k) == (16, 8, 16))
        {
            Ok(())
        } else {
            Err(not_yet(format!(
                "a {} {m}x{n}x{k} fragment on this target",
                spec.elem
            )))
        }
    }

    /// The role of `frag`, from the multiplies of the kernel. A fragment no
    /// multiply uses is an operand `A` (it is only loaded).
    fn role(&self, frag: FragId) -> Result<Role, PrintError> {
        let mut roles = BTreeMap::new();
        roles_of(&self.kernel.body, &mut roles);
        match roles.get(&frag).map(Vec::as_slice) {
            None => Ok(Role::A),
            Some([role]) => Ok(*role),
            Some(_) => Err(not_yet(
                "a fragment used as more than one of left operand, right operand and accumulator",
            )),
        }
    }

    /// `op.u32 a, b` into a fresh register.
    fn int(&mut self, op: &str, a: &str, b: impl std::fmt::Display) -> String {
        let out = self.reg(Class::Word);
        self.line(format!("{op} {out}, {a}, {b};"));
        out
    }

    /// The offset of element `(row, col)` of a tile with `pitch`.
    fn tile_offset(&mut self, row: &str, col: &str, pitch: &str, transpose: bool) -> String {
        let (major, minor) = if transpose { (col, row) } else { (row, col) };
        let product = self.int("mul.lo.u32", major, pitch);
        self.int("add.u32", &product, minor)
    }

    /// The base address of a fragment place, validated once per fragment op.
    fn tile_base(&mut self, place: &Place, elem: Ty) -> Result<Addr, PrintError> {
        if matches!(place, Place::Private { .. }) {
            return Err(not_yet("a fragment in private memory"));
        }
        let base = self.place(place)?;
        if base.elem != elem {
            return Err(not_yet(format!(
                "a fragment access to a {} element",
                base.elem.name()
            )));
        }
        match base.space {
            Space::Const => return Err(crate::not_yet("a fragment in constant memory")),
            Space::Local => return Err(crate::not_yet("a fragment in local memory")),
            Space::Global | Space::Shared => {}
        }
        Ok(base)
    }

    /// The address of the element `offset` past the validated place base.
    fn tile_element(&mut self, base: &Addr, offset: &str) -> String {
        let bytes = base.elem.bytes();
        if base.space == Space::Global {
            let out = self.reg(Class::Double);
            self.line(format!(
                "mad.wide.u32 {out}, {offset}, {bytes}, {};",
                base.reg
            ));
            out
        } else {
            // `tile_base` admits only global and shared addresses here.
            let out = self.reg(Class::Word);
            self.line(format!(
                "mad.lo.s32 {out}, {offset}, {bytes}, {};",
                base.reg
            ));
            out
        }
    }

    fn pitch(&mut self, pitch: &Expr) -> Result<String, PrintError> {
        let value = self.expr(pitch)?;
        if !value.ty.is_word() {
            return Err(internal("a fragment pitch that is not a 32-bit integer"));
        }
        Ok(value.reg)
    }

    pub(crate) fn frag_fill(
        &mut self,
        frag: FragId,
        spec: FragmentSpec,
        value: &Expr,
    ) -> Result<(), PrintError> {
        Self::check_spec(spec)?;
        if self.role(frag)? != Role::C {
            return Err(internal("a filled fragment that is not an accumulator"));
        }
        let value = self.expr(value)?;
        if value.ty != Ty::F32 {
            return Err(not_yet("a fragment fill that is not an f32"));
        }
        // A fragment written again (under a branch, say) keeps its registers.
        let registers = match self.frags.get(&frag) {
            Some(Fragment::Acc(registers)) => registers.clone(),
            _ => (0..4).map(|_| self.reg(Class::Float)).collect(),
        };
        for register in &registers {
            self.line(format!("mov.f32 {register}, {};", value.reg));
        }
        self.frags.insert(frag, Fragment::Acc(registers));
        Ok(())
    }

    pub(crate) fn frag_load(
        &mut self,
        frag: FragId,
        spec: FragmentSpec,
        from: &Place,
        pitch: &Expr,
        transpose: bool,
    ) -> Result<(), PrintError> {
        Self::check_spec(spec)?;
        let role = self.role(frag)?;
        if role == Role::C {
            return Err(not_yet("a fragment load into an accumulator"));
        }
        if matches!(
            spec.elem,
            radix_kir::ScalarType::Bf16 | radix_kir::ScalarType::F16
        ) {
            let elem = if spec.elem == radix_kir::ScalarType::Bf16 {
                Ty::Bf16
            } else {
                Ty::F16
            };
            return self.frag_load_narrow(frag, from, pitch, transpose, role, elem);
        }
        let pitch = self.pitch(pitch)?;
        let lane = self.special("%laneid").reg;
        let group = self.int("shr.u32", &lane, 2);
        let group_plus = self.int("add.u32", &group, 8);
        let t = self.int("and.b32", &lane, 3);
        let t_plus = self.int("add.u32", &t, 4);
        // `(row, col)` of each register.
        let cells: Vec<(String, String)> = match role {
            Role::A => vec![
                (group.clone(), t.clone()),
                (group_plus.clone(), t.clone()),
                (group.clone(), t_plus.clone()),
                (group_plus, t_plus),
            ],
            _ => vec![(t, group.clone()), (t_plus, group)],
        };
        // A fragment loaded again (under a branch, say) keeps its registers.
        let earlier = match self.frags.get(&frag) {
            Some(Fragment::Operand(values)) if values.len() == cells.len() => values.clone(),
            _ => Vec::new(),
        };
        let base = self.tile_base(from, Ty::F32)?;
        let mut values = Vec::new();
        for (position, (row, col)) in cells.into_iter().enumerate() {
            let offset = self.tile_offset(&row, &col, &pitch, transpose);
            let address = self.tile_element(&base, &offset);
            let value = self.reg(Class::Float);
            self.line(format!(
                "ld.{}.f32 {value}, [{address}];",
                base.space.name()
            ));
            // The multiply reads `tf32` bits: round to nearest from `f32`.
            let bits = earlier
                .get(position)
                .cloned()
                .unwrap_or_else(|| self.reg(Class::Word));
            self.line(format!("cvt.rna.tf32.f32 {bits}, {value};"));
            values.push(bits);
        }
        self.frags.insert(frag, Fragment::Operand(values));
        Ok(())
    }

    fn frag_load_narrow(
        &mut self,
        frag: FragId,
        from: &Place,
        pitch: &Expr,
        transpose: bool,
        role: Role,
        elem: Ty,
    ) -> Result<(), PrintError> {
        let pitch = self.pitch(pitch)?;
        let lane = self.special("%laneid").reg;
        let group = self.int("shr.u32", &lane, 2);
        let group_plus = self.int("add.u32", &group, 8);
        let t = self.int("and.b32", &lane, 3);
        let even = self.int("shl.b32", &t, 1);
        let odd = self.int("add.u32", &even, 1);
        let even_plus = self.int("add.u32", &even, 8);
        let odd_plus = self.int("add.u32", &odd, 8);
        // Each register packs two adjacent K coordinates, low half first.
        let pairs = match role {
            Role::A => vec![
                ((group.clone(), even.clone()), (group.clone(), odd.clone())),
                (
                    (group_plus.clone(), even.clone()),
                    (group_plus.clone(), odd.clone()),
                ),
                (
                    (group.clone(), even_plus.clone()),
                    (group, odd_plus.clone()),
                ),
                ((group_plus.clone(), even_plus), (group_plus, odd_plus)),
            ],
            Role::B => vec![
                ((even, group.clone()), (odd, group.clone())),
                ((even_plus, group.clone()), (odd_plus, group)),
            ],
            Role::C => return Err(internal("a fragment load into an accumulator")),
        };
        let earlier = match self.frags.get(&frag) {
            Some(Fragment::Operand(values)) if values.len() == pairs.len() => values.clone(),
            _ => Vec::new(),
        };
        let base = self.tile_base(from, elem)?;
        let mut values = Vec::new();
        for (position, (lo, hi)) in pairs.into_iter().enumerate() {
            let mut halves = Vec::new();
            for (row, col) in [lo, hi] {
                let offset = self.tile_offset(&row, &col, &pitch, transpose);
                let address = self.tile_element(&base, &offset);
                let half = self.reg(Class::Half);
                self.line(format!("ld.{}.b16 {half}, [{address}];", base.space.name()));
                halves.push(half);
            }
            let bits = earlier
                .get(position)
                .cloned()
                .unwrap_or_else(|| self.reg(Class::Word));
            self.line(format!("mov.b32 {bits}, {{{}, {}}};", halves[0], halves[1]));
            values.push(bits);
        }
        self.frags.insert(frag, Fragment::Operand(values));
        Ok(())
    }

    fn acc_registers(&self, frag: FragId, message: &str) -> Result<Vec<String>, PrintError> {
        let Some(Fragment::Acc(registers)) = self.frags.get(&frag).cloned() else {
            return Err(internal(message));
        };
        Ok(registers)
    }

    fn div_f32_op(&self) -> &'static str {
        if self.fast() {
            "div.approx.ftz.f32"
        } else {
            "div.rn.f32"
        }
    }

    fn load_bias_add(&mut self, base: &Addr, col: &str, value: &str, plain_add: bool) -> String {
        let address = self.tile_element(base, col);
        let bias = self.reg(Class::Float);
        self.line(format!("ld.{}.f32 {bias}, [{address}];", base.space.name()));
        let out = self.reg(Class::Float);
        let add = if plain_add {
            "add.f32".to_owned()
        } else {
            self.contractible_op("add", Ty::F32)
        };
        self.line(format!("{add} {out}, {value}, {bias};"));
        out
    }

    /// `numerator / (1.0f + exp(-x))`: `silu` passes `x`, `sigmoid` passes `0f3F800000`.
    fn emit_activation_f32(&mut self, x: &str, numerator: &str) -> Result<String, PrintError> {
        let one = float_literal(1.0);
        let neg = self.reg(Class::Float);
        self.line(format!("neg.f32 {neg}, {x};"));
        let exp = self.exp_f32(&neg)?;
        let denom = self.reg(Class::Float);
        let add = self.contractible_op("add", Ty::F32);
        self.line(format!("{add} {denom}, {exp}, {one};"));
        let out = self.reg(Class::Float);
        self.line(format!(
            "{} {out}, {numerator}, {denom};",
            self.div_f32_op()
        ));
        Ok(out)
    }

    fn prepare_paired_epilogue(
        &mut self,
        gate: FragId,
        bias_a: Option<&Place>,
        bias_b: Option<&Place>,
        acc_len: usize,
        is_swiglu: bool,
    ) -> Result<PreparedEpilogue, PrintError> {
        let gate = self.acc_registers(
            gate,
            "a paired fragment epilogue gate that is not an accumulator",
        )?;
        if gate.len() != acc_len {
            return Err(internal(
                "a paired fragment epilogue whose gate does not match the accumulator",
            ));
        }
        let bias_a = bias_a
            .map(|place| self.tile_base(place, Ty::F32))
            .transpose()?;
        let bias_b = bias_b
            .map(|place| self.tile_base(place, Ty::F32))
            .transpose()?;
        if is_swiglu {
            Ok(PreparedEpilogue::PairedSwiGLU {
                gate,
                bias_a,
                bias_b,
            })
        } else {
            Ok(PreparedEpilogue::PairedGlu {
                gate,
                bias_a,
                bias_b,
            })
        }
    }

    fn prepare_epilogue(
        &mut self,
        epilogue: Option<&FragEpilogue>,
        acc_len: usize,
    ) -> Result<PreparedEpilogue, PrintError> {
        match epilogue {
            None => Ok(PreparedEpilogue::Plain),
            Some(FragEpilogue::Bias { place }) => {
                Ok(PreparedEpilogue::Bias(self.tile_base(place, Ty::F32)?))
            }
            Some(FragEpilogue::BiasSilu { place }) => {
                Ok(PreparedEpilogue::BiasSilu(self.tile_base(place, Ty::F32)?))
            }
            Some(FragEpilogue::Silu) => Ok(PreparedEpilogue::Silu),
            Some(FragEpilogue::ScaledResidual { residual, scale }) => {
                let residual = self.tile_base(residual, Ty::F32)?;
                let scale = self.expr(scale)?;
                if scale.ty != Ty::F32 {
                    return Err(not_yet("a residual scale that is not an f32"));
                }
                Ok(PreparedEpilogue::ScaledResidual {
                    residual,
                    scale: scale.reg,
                })
            }
            Some(FragEpilogue::PairedSwiGLU {
                gate,
                bias_a,
                bias_b,
            }) => {
                self.prepare_paired_epilogue(*gate, bias_a.as_ref(), bias_b.as_ref(), acc_len, true)
            }
            Some(FragEpilogue::PairedGlu {
                gate,
                bias_a,
                bias_b,
            }) => self.prepare_paired_epilogue(
                *gate,
                bias_a.as_ref(),
                bias_b.as_ref(),
                acc_len,
                false,
            ),
        }
    }

    fn apply_paired_epilogue(
        &mut self,
        register: &str,
        gate: &str,
        bias_a: Option<&Addr>,
        bias_b: Option<&Addr>,
        col: &str,
        is_swiglu: bool,
    ) -> Result<String, PrintError> {
        let v = match bias_a {
            Some(base) => self.load_bias_add(base, col, register, false),
            None => register.to_owned(),
        };
        let g = match bias_b {
            Some(base) => self.load_bias_add(base, col, gate, false),
            None => gate.to_owned(),
        };
        let (lhs, rhs) = if is_swiglu {
            (self.emit_activation_f32(&v, &v)?, g)
        } else {
            let one = float_literal(1.0);
            (v, self.emit_activation_f32(&g, &one)?)
        };
        let out = self.reg(Class::Float);
        let mul = self.contractible_op("mul", Ty::F32);
        self.line(format!("{mul} {out}, {lhs}, {rhs};"));
        Ok(out)
    }

    fn emit_scaled_residual_elem(
        &mut self,
        residual: &Addr,
        scale: &str,
        register: &str,
        row: &str,
        col: &str,
        pitch: &str,
    ) {
        let offset = self.tile_offset(row, col, pitch, false);
        let address = self.tile_element(residual, &offset);
        let prev = self.reg(Class::Float);
        self.line(format!(
            "ld.{}.f32 {prev}, [{address}];",
            residual.space.name()
        ));
        let scaled = self.reg(Class::Float);
        let mul = self.contractible_op("mul", Ty::F32);
        self.line(format!("{mul} {scaled}, {scale}, {register};"));
        let out = self.reg(Class::Float);
        let add = self.contractible_op("add", Ty::F32);
        self.line(format!("{add} {out}, {prev}, {scaled};"));
        self.line(format!(
            "st.{}.f32 [{address}], {out};",
            residual.space.name()
        ));
    }

    pub(crate) fn frag_store(
        &mut self,
        frag: FragId,
        to: &Place,
        pitch: &Expr,
        epilogue: Option<&FragEpilogue>,
    ) -> Result<(), PrintError> {
        let registers =
            self.acc_registers(frag, "a store of a fragment that is not an accumulator")?;
        let pitch = self.pitch(pitch)?;
        let lane = self.special("%laneid").reg;
        let group = self.int("shr.u32", &lane, 2);
        let group_plus = self.int("add.u32", &group, 8);
        let t = self.int("and.b32", &lane, 3);
        let even = self.int("shl.b32", &t, 1);
        let odd = self.int("add.u32", &even, 1);
        let rows = [group.clone(), group, group_plus.clone(), group_plus];
        let cols = [even.clone(), odd.clone(), even, odd];
        let is_residual = matches!(epilogue, Some(FragEpilogue::ScaledResidual { .. }));
        let base = if is_residual {
            None
        } else {
            Some(self.tile_base(to, Ty::F32)?)
        };
        let prepared = self.prepare_epilogue(epilogue, registers.len())?;
        for (index, register) in registers.iter().enumerate() {
            let value = match &prepared {
                PreparedEpilogue::Plain => register.clone(),
                PreparedEpilogue::Bias(bias_base) => {
                    self.load_bias_add(bias_base, &cols[index], register, true)
                }
                PreparedEpilogue::BiasSilu(bias_base) => {
                    let biased = self.load_bias_add(bias_base, &cols[index], register, false);
                    self.emit_activation_f32(&biased, &biased)?
                }
                PreparedEpilogue::Silu => self.emit_activation_f32(register, register)?,
                PreparedEpilogue::ScaledResidual { residual, scale } => {
                    self.emit_scaled_residual_elem(
                        residual,
                        scale,
                        register,
                        &rows[index],
                        &cols[index],
                        &pitch,
                    );
                    continue;
                }
                PreparedEpilogue::PairedSwiGLU {
                    gate,
                    bias_a,
                    bias_b,
                } => self.apply_paired_epilogue(
                    register,
                    &gate[index],
                    bias_a.as_ref(),
                    bias_b.as_ref(),
                    &cols[index],
                    true,
                )?,
                PreparedEpilogue::PairedGlu {
                    gate,
                    bias_a,
                    bias_b,
                } => self.apply_paired_epilogue(
                    register,
                    &gate[index],
                    bias_a.as_ref(),
                    bias_b.as_ref(),
                    &cols[index],
                    false,
                )?,
            };
            let Some(base) = base.as_ref() else {
                return Err(PrintError::internal(
                    "non-residual store missing base",
                    "ptx",
                ));
            };
            let offset = self.tile_offset(&rows[index], &cols[index], &pitch, false);
            let address = self.tile_element(base, &offset);
            self.line(format!(
                "st.{}.f32 [{address}], {value};",
                base.space.name()
            ));
        }
        Ok(())
    }

    pub(crate) fn tile_mma(
        &mut self,
        spec: FragmentSpec,
        a: FragId,
        b: FragId,
        acc: FragId,
    ) -> Result<(), PrintError> {
        Self::check_spec(spec)?;
        let operand = |printer: &Self, frag: FragId| match printer.frags.get(&frag) {
            Some(Fragment::Operand(values)) => Ok(values.clone()),
            _ => Err(internal("a multiply of a fragment that is not loaded")),
        };
        let (a_values, b_values) = (operand(self, a)?, operand(self, b)?);
        let Some(Fragment::Acc(registers)) = self.frags.get(&acc).cloned() else {
            return Err(internal("a multiply into a fragment that is not filled"));
        };
        let c = registers.join(", ");
        let opcode = if spec.elem == radix_kir::ScalarType::Bf16 {
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32"
        } else if spec.elem == radix_kir::ScalarType::F16 {
            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32"
        } else {
            "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32"
        };
        self.line(format!(
            "{opcode} {{{c}}}, {{{}}}, {{{}}}, {{{c}}};",
            a_values.join(", "),
            b_values.join(", ")
        ));
        Ok(())
    }
}
