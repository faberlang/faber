//! Matrix fragments for the LLVM KIR printer: NVIDIA `mma.sync` tf32 and AMD
//! MFMA.
//!
//! A fragment is a register tile of one subgroup, laid out across its lanes by
//! the hardware. A fragment's role (the left operand `A`, the right operand `B`
//! or the accumulator `C`) is read from its `TileMma` uses, because the
//! per-lane layout differs by role; a fragment used in two roles is refused by
//! name. Accumulators live in private slots (an `alloca` per register, promoted
//! by the backend) so a loop can update them; operands are SSA values loaded
//! where they are used.
//!
//! | Target | Spec (`m x n x k`) | Instruction | Operand registers per lane |
//! | --- | --- | --- | --- |
//! | NVPTX `sm_80` | `f32` `16x8x8` (relaxed, tf32) | `mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32` | `A` four, `B` two (`tf32` as `i32`, rounded to nearest from `f32` by `cvt.rna.tf32.f32`), `C` four floats |
//! | AMDGCN `gfx942` | `f32` `16x16x4` | `llvm.amdgcn.mfma.f32.16x16x4f32` | `A` one, `B` one float, `C` `<4 x float>` |
//! | AMDGCN `gfx942` | `f32` `16x16x8` (relaxed, xf32) | `llvm.amdgcn.mfma.f32.16x16x8.xf32` | `A` and `B` `<2 x float>`, `C` `<4 x float>` |
//!
//! With lane `l`, group `g = l / 4` and `t = l % 4` on NVIDIA: `A[g][t]`,
//! `A[g + 8][t]`, `A[g][t + 4]`, `A[g + 8][t + 4]`; `B[t][g]`, `B[t + 4][g]`;
//! `C[g][2t]`, `C[g][2t + 1]`, `C[g + 8][2t]`, `C[g + 8][2t + 1]`. With `i = l %
//! 16` and `q = l / 16` on AMD (wave64): `A[i][q]`, `B[q][i]` (xf32: `A[i][2q +
//! j]`, `B[2q + j][i]`, the same `k` pairing in both operands, which is all the
//! hardware's sum over `k` needs), and `C[4q + r][i]` for register `r`.
//! `FragLoad`'s `transpose` flag reads element `(r, c)` at `c * pitch + r`
//! instead of `r * pitch + c`. Only `f32` memory is a fragment's source or
//! destination.

use super::{
    BTreeMap, Expr, GpuTarget, KernelPrinter, Place, PrintError, ScalarType, Stmt, Ty, internal,
    not_yet,
};
use radix_kir::{FragId, FragShape, FragmentSpec};

/// What a fragment is in a multiply: the left operand, the right operand or
/// the accumulator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Role {
    A,
    B,
    C,
}

/// A fragment's registers.
#[derive(Debug, Clone)]
pub(super) enum Fragment {
    /// The slots of an accumulator.
    Acc(Vec<String>),
    /// The values of an operand that is defined once: SSA values.
    Operand(Vec<String>),
    /// The slots of an operand that is defined more than once, each with its
    /// LLVM type: a definition under a branch writes the slots of the first,
    /// so a multiply after the branch reads the same registers on every path.
    OperandSlots(Vec<(String, &'static str)>),
}

/// The multiply a target's fragment entry selects.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mma {
    Tf32M16N8K8,
    MfmaF32M16N16K4,
    MfmaXf32M16N16K8,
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

/// How many `FragFill` and `FragLoad` statements define each fragment.
fn definitions_of(block: &[Stmt], counts: &mut BTreeMap<FragId, usize>) {
    for stmt in block {
        match stmt {
            Stmt::FragFill { frag, .. } | Stmt::FragLoad { frag, .. } => {
                *counts.entry(*frag).or_default() += 1;
            }
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                definitions_of(then_block, counts);
                definitions_of(else_block, counts);
            }
            Stmt::For { body, .. } | Stmt::Loop { body } => definitions_of(body, counts),
            _ => {}
        }
    }
}

impl KernelPrinter<'_> {
    /// Whether more than one statement defines `frag`. Its first definition
    /// does not dominate the uses after the second (a fill or load under a
    /// branch, say), so its registers must be memory, written by each
    /// definition and read at each use.
    fn defined_again(&self, frag: FragId) -> bool {
        let mut counts = BTreeMap::new();
        definitions_of(&self.kernel.body, &mut counts);
        counts.get(&frag).copied().unwrap_or(0) > 1
    }

    /// The values of an operand fragment: its SSA values, or a load of each
    /// of its slots.
    fn operand_values(&mut self, frag: FragId) -> Result<Vec<String>, PrintError> {
        match self.frags.get(&frag).cloned() {
            Some(Fragment::Operand(values)) => Ok(values),
            Some(Fragment::OperandSlots(slots)) => Ok(slots
                .into_iter()
                .map(|(slot, ty)| {
                    let value = self.fresh("ov");
                    self.line(&format!(
                        "{value} = load {ty}, ptr {slot}, align {}",
                        if ty == "<2 x float>" { 8 } else { 4 }
                    ));
                    value
                })
                .collect()),
            _ => Err(internal("a multiply of a fragment that is not loaded")),
        }
    }

    fn mma(&self, spec: FragmentSpec) -> Result<Mma, PrintError> {
        let FragShape { m, n, k } = spec.shape;
        let refuse = || {
            not_yet(format!(
                "a {} {m}x{n}x{k} fragment on this target",
                spec.elem
            ))
        };
        if spec.elem != ScalarType::F32 {
            return Err(refuse());
        }
        match (self.gpu, (m, n, k)) {
            (GpuTarget::Nvptx, (16, 8, 8)) => Ok(Mma::Tf32M16N8K8),
            (GpuTarget::Amdgcn(_), (16, 16, 4)) => Ok(Mma::MfmaF32M16N16K4),
            (GpuTarget::Amdgcn(_), (16, 16, 8)) => Ok(Mma::MfmaXf32M16N16K8),
            _ => Err(refuse()),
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

    /// The lane's index within its subgroup, as an `i32`.
    fn lane_id(&mut self) -> String {
        match self.gpu {
            GpuTarget::Nvptx => {
                self.module
                    .declarations
                    .insert("declare i32 @llvm.nvvm.read.ptx.sreg.laneid()".to_owned());
                let lane = self.fresh("lane");
                self.line(&format!(
                    "{lane} = call i32 @llvm.nvvm.read.ptx.sreg.laneid()"
                ));
                lane
            }
            GpuTarget::Amdgcn(_) => {
                let low = self.fresh("mb");
                self.line(&format!(
                    "{low} = call i32 @llvm.amdgcn.mbcnt.lo(i32 -1, i32 0)"
                ));
                let lane = self.fresh("lane");
                self.line(&format!(
                    "{lane} = call i32 @llvm.amdgcn.mbcnt.hi(i32 -1, i32 {low})"
                ));
                lane
            }
        }
    }

    /// `op i32 a, b`.
    fn int(&mut self, op: &str, a: &str, b: impl std::fmt::Display) -> String {
        let out = self.fresh("f");
        self.line(&format!("{out} = {op} i32 {a}, {b}"));
        out
    }

    /// The integer offset of element `(row, col)` of a tile with `pitch`.
    fn tile_offset(&mut self, row: &str, col: &str, pitch: &str, transpose: bool) -> String {
        let (major, minor) = if transpose { (col, row) } else { (row, col) };
        let product = self.int("mul", major, pitch);
        self.int("add", &product, minor)
    }

    /// A typed pointer (`ptr addrspace(N) %p`) to the element `offset` past the
    /// place's own.
    fn tile_pointer(&mut self, place: &Place, offset: &str) -> Result<String, PrintError> {
        if matches!(place, Place::Private { .. }) {
            return Err(not_yet("a fragment in private memory"));
        }
        let (pointer, elem) = self.place(place)?;
        if elem != Ty::F32 {
            return Err(not_yet(format!(
                "a fragment access to a {} element",
                elem.name()
            )));
        }
        let wide = self.index64(offset, Ty::U32);
        let out = self.fresh("fp");
        self.line(&format!(
            "{out} = getelementptr inbounds float, {pointer}, i64 {wide}"
        ));
        // The result keeps the place's address space: `ptr addrspace(N)`.
        let space = pointer
            .rsplit_once(' ')
            .map_or(pointer.as_str(), |(space, _)| space);
        Ok(format!("{space} {out}"))
    }

    fn pitch(&mut self, pitch: &Expr) -> Result<String, PrintError> {
        let (text, ty) = self.expr(pitch)?;
        if !matches!(ty, Ty::U32 | Ty::I32) {
            return Err(internal("a fragment pitch that is not a 32-bit integer"));
        }
        Ok(text)
    }

    /// Load one float at element `(row, col)`, and convert it to `tf32` bits
    /// when `tf32`.
    fn load_element(
        &mut self,
        place: &Place,
        row: &str,
        col: &str,
        pitch: &str,
        transpose: bool,
        tf32: bool,
    ) -> Result<String, PrintError> {
        let offset = self.tile_offset(row, col, pitch, transpose);
        let pointer = self.tile_pointer(place, &offset)?;
        let value = self.fresh("fv");
        // Shared and global memory both hold f32 here; the address space is
        // part of `pointer`'s type through its definition.
        self.line(&format!("{value} = load float, {pointer}, align 4"));
        if !tf32 {
            return Ok(value);
        }
        self.module
            .declarations
            .insert("declare i32 @llvm.nvvm.f2tf32.rna(float)".to_owned());
        let bits = self.fresh("tf");
        self.line(&format!(
            "{bits} = call i32 @llvm.nvvm.f2tf32.rna(float {value})"
        ));
        Ok(bits)
    }

    pub(super) fn frag_fill(
        &mut self,
        frag: FragId,
        spec: FragmentSpec,
        value: &Expr,
    ) -> Result<(), PrintError> {
        let mma = self.mma(spec)?;
        if self.role(frag)? != Role::C {
            return Err(internal("a filled fragment that is not an accumulator"));
        }
        let (value, ty) = self.expr(value)?;
        if ty != Ty::F32 {
            return Err(not_yet("a fragment fill that is not an f32"));
        }
        // A fragment filled again (under a branch, say) keeps its slots.
        let earlier = match self.frags.get(&frag) {
            Some(Fragment::Acc(slots)) => Some(slots.clone()),
            _ => None,
        };
        let slots = match mma {
            Mma::Tf32M16N8K8 => {
                let slots = earlier.unwrap_or_else(|| (0..4).map(|_| self.slot(Ty::F32)).collect());
                for slot in &slots {
                    self.line(&format!("store float {value}, ptr {slot}, align 4"));
                }
                slots
            }
            Mma::MfmaF32M16N16K4 | Mma::MfmaXf32M16N16K8 => {
                let slot = earlier.map_or_else(
                    || {
                        let slot = self.fresh("acc");
                        self.allocas
                            .push(format!("{slot} = alloca <4 x float>, align 16"));
                        slot
                    },
                    |slots| slots[0].clone(),
                );
                let mut vector = "zeroinitializer".to_owned();
                for lane in 0..4 {
                    let next = self.fresh("accv");
                    self.line(&format!(
                        "{next} = insertelement <4 x float> {vector}, float {value}, i32 {lane}"
                    ));
                    vector = next;
                }
                self.line(&format!("store <4 x float> {vector}, ptr {slot}, align 16"));
                vec![slot]
            }
        };
        self.frags.insert(frag, Fragment::Acc(slots));
        Ok(())
    }

    pub(super) fn frag_load(
        &mut self,
        frag: FragId,
        spec: FragmentSpec,
        from: &Place,
        pitch: &Expr,
        transpose: bool,
    ) -> Result<(), PrintError> {
        let mma = self.mma(spec)?;
        let role = self.role(frag)?;
        if role == Role::C {
            return Err(not_yet("a fragment load into an accumulator"));
        }
        let pitch = self.pitch(pitch)?;
        let lane = self.lane_id();
        let values = match mma {
            Mma::Tf32M16N8K8 => {
                let group = self.int("lshr", &lane, 2);
                let group_plus = self.int("add", &group, 8);
                let t = self.int("and", &lane, 3);
                let t_plus = self.int("add", &t, 4);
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
                let mut values = Vec::new();
                for (row, col) in cells {
                    values.push(self.load_element(from, &row, &col, &pitch, transpose, true)?);
                }
                values
            }
            Mma::MfmaF32M16N16K4 | Mma::MfmaXf32M16N16K8 => {
                let i = self.int("and", &lane, 15);
                let q = self.int("lshr", &lane, 4);
                let wide = mma == Mma::MfmaXf32M16N16K8;
                let ks: Vec<String> = if wide {
                    let q2 = self.int("shl", &q, 1);
                    let q2_plus = self.int("add", &q2, 1);
                    vec![q2, q2_plus]
                } else {
                    vec![q]
                };
                let mut elements = Vec::new();
                for k in &ks {
                    let (row, col) = if role == Role::A { (&i, k) } else { (k, &i) };
                    elements.push(self.load_element(from, row, col, &pitch, transpose, false)?);
                }
                if wide {
                    let mut vector = "zeroinitializer".to_owned();
                    for (lane_index, element) in elements.iter().enumerate() {
                        let next = self.fresh("opv");
                        self.line(&format!(
                            "{next} = insertelement <2 x float> {vector}, float {element}, i32 {lane_index}"
                        ));
                        vector = next;
                    }
                    vec![vector]
                } else {
                    elements
                }
            }
        };
        if !self.defined_again(frag) {
            self.frags.insert(frag, Fragment::Operand(values));
            return Ok(());
        }
        // Defined again: the registers are memory. A later definition writes
        // the slots of the first.
        let (ty, align) = match mma {
            Mma::Tf32M16N8K8 => ("i32", 4),
            Mma::MfmaF32M16N16K4 => ("float", 4),
            Mma::MfmaXf32M16N16K8 => ("<2 x float>", 8),
        };
        let slots = match self.frags.get(&frag) {
            Some(Fragment::OperandSlots(slots)) if slots.len() == values.len() => slots.clone(),
            _ => values
                .iter()
                .map(|_| {
                    let slot = self.fresh("opslot");
                    self.allocas
                        .push(format!("{slot} = alloca {ty}, align {align}"));
                    (slot, ty)
                })
                .collect(),
        };
        for (value, (slot, _)) in values.iter().zip(&slots) {
            self.line(&format!("store {ty} {value}, ptr {slot}, align {align}"));
        }
        self.frags.insert(frag, Fragment::OperandSlots(slots));
        Ok(())
    }

    pub(super) fn frag_store(
        &mut self,
        frag: FragId,
        to: &Place,
        pitch: &Expr,
    ) -> Result<(), PrintError> {
        let Some(Fragment::Acc(slots)) = self.frags.get(&frag).cloned() else {
            return Err(internal("a store of a fragment that is not an accumulator"));
        };
        let pitch = self.pitch(pitch)?;
        let lane = self.lane_id();
        // The `(row, col)` of each accumulator register, and its slot value.
        let mut cells: Vec<(String, String, String)> = Vec::new();
        if slots.len() == 4 {
            let group = self.int("lshr", &lane, 2);
            let group_plus = self.int("add", &group, 8);
            let t = self.int("and", &lane, 3);
            let col0 = self.int("shl", &t, 1);
            let col1 = self.int("add", &col0, 1);
            let rows = [group.clone(), group.clone(), group_plus.clone(), group_plus];
            let columns = [col0.clone(), col1.clone(), col0, col1];
            for (index, slot) in slots.iter().enumerate() {
                let value = self.fresh("cv");
                self.line(&format!("{value} = load float, ptr {slot}, align 4"));
                cells.push((rows[index].clone(), columns[index].clone(), value));
            }
        } else {
            let i = self.int("and", &lane, 15);
            let q = self.int("lshr", &lane, 4);
            let base = self.int("shl", &q, 2);
            let vector = self.fresh("cv");
            self.line(&format!(
                "{vector} = load <4 x float>, ptr {}, align 16",
                slots[0]
            ));
            for register in 0..4u32 {
                let row = self.int("add", &base, register);
                let value = self.fresh("cv");
                self.line(&format!(
                    "{value} = extractelement <4 x float> {vector}, i32 {register}"
                ));
                cells.push((row, i.clone(), value));
            }
        }
        for (row, col, value) in cells {
            let offset = self.tile_offset(&row, &col, &pitch, false);
            let pointer = self.tile_pointer(to, &offset)?;
            self.line(&format!("store float {value}, {pointer}, align 4"));
        }
        Ok(())
    }

    pub(super) fn tile_mma(
        &mut self,
        spec: FragmentSpec,
        a: FragId,
        b: FragId,
        acc: FragId,
    ) -> Result<(), PrintError> {
        let mma = self.mma(spec)?;
        let (a_values, b_values) = (self.operand_values(a)?, self.operand_values(b)?);
        let Some(Fragment::Acc(slots)) = self.frags.get(&acc).cloned() else {
            return Err(internal("a multiply into a fragment that is not filled"));
        };
        match mma {
            Mma::Tf32M16N8K8 => {
                self.module.declarations.insert(
                    "declare { float, float, float, float } @llvm.nvvm.mma.m16n8k8.row.col.tf32(i32, i32, i32, i32, i32, i32, float, float, float, float)"
                        .to_owned(),
                );
                let mut c = Vec::new();
                for slot in &slots {
                    let value = self.fresh("cv");
                    self.line(&format!("{value} = load float, ptr {slot}, align 4"));
                    c.push(value);
                }
                let integers: Vec<String> = a_values
                    .iter()
                    .chain(&b_values)
                    .map(|v| format!("i32 {v}"))
                    .collect();
                let floats: Vec<String> = c.iter().map(|v| format!("float {v}")).collect();
                let result = self.fresh("mma");
                self.line(&format!(
                    "{result} = call {{ float, float, float, float }} @llvm.nvvm.mma.m16n8k8.row.col.tf32({}, {})",
                    integers.join(", "),
                    floats.join(", ")
                ));
                for (index, slot) in slots.iter().enumerate() {
                    let value = self.fresh("cv");
                    self.line(&format!(
                        "{value} = extractvalue {{ float, float, float, float }} {result}, {index}"
                    ));
                    self.line(&format!("store float {value}, ptr {slot}, align 4"));
                }
            }
            Mma::MfmaF32M16N16K4 | Mma::MfmaXf32M16N16K8 => {
                let (symbol, ty, declaration) = if mma == Mma::MfmaF32M16N16K4 {
                    (
                        "llvm.amdgcn.mfma.f32.16x16x4f32",
                        "float",
                        "declare <4 x float> @llvm.amdgcn.mfma.f32.16x16x4f32(float, float, <4 x float>, i32, i32, i32)",
                    )
                } else {
                    (
                        "llvm.amdgcn.mfma.f32.16x16x8.xf32",
                        "<2 x float>",
                        "declare <4 x float> @llvm.amdgcn.mfma.f32.16x16x8.xf32(<2 x float>, <2 x float>, <4 x float>, i32, i32, i32)",
                    )
                };
                self.module.declarations.insert(declaration.to_owned());
                let current = self.fresh("cv");
                self.line(&format!(
                    "{current} = load <4 x float>, ptr {}, align 16",
                    slots[0]
                ));
                let result = self.fresh("mfma");
                self.line(&format!(
                    "{result} = call <4 x float> @{symbol}({ty} {}, {ty} {}, <4 x float> {current}, i32 0, i32 0, i32 0)",
                    a_values[0], b_values[0]
                ));
                self.line(&format!(
                    "store <4 x float> {result}, ptr {}, align 16",
                    slots[0]
                ));
            }
        }
        Ok(())
    }
}
