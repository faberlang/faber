//! Work-item registers, math, lane shuffles and float moves for the LLVM KIR printer.

use super::numbers::Typed;
use super::{
    Axis, Expr, GpuAxis, GpuTarget, KernelPrinter, MathFn, PrintError, Ty, WorkItem, expansion,
    internal, not_yet,
};

impl KernelPrinter<'_> {
    pub(super) fn work_item(&mut self, item: WorkItem, axis: Axis) -> (String, Ty) {
        let value = self.fresh("wi");
        let axis = match axis {
            Axis::X => GpuAxis::X,
            Axis::Y => GpuAxis::Y,
            Axis::Z => GpuAxis::Z,
        };
        let text = self.gpu.work_item(&value, item, axis);
        self.line(&text);
        (value, Ty::U32)
    }

    pub(super) fn math(&mut self, func: MathFn, args: &[Expr]) -> Result<(String, Ty), PrintError> {
        if args.len() != func.arity() {
            return Err(internal(format!(
                "{} with {} arguments",
                func.name(),
                args.len()
            )));
        }
        let mut printed = Vec::with_capacity(args.len());
        for arg in args {
            printed.push(self.expr(arg)?);
        }
        let ty = printed[0].1;
        if func == MathFn::Ldexp {
            if !ty.is_float() {
                return Err(internal("ldexp of anything but a float"));
            }
            let (ref k_text, k_ty) = printed[1];
            let k_i32 = self.clamp_ldexp_exponent_i32(k_text, k_ty)?;
            let double = ty == Ty::F64;
            let symbol = match (self.gpu, double) {
                (GpuTarget::Nvptx, false) => "__nv_ldexpf",
                (GpuTarget::Nvptx, true) => "__nv_ldexp",
                (GpuTarget::Amdgcn(_), false) => "__ocml_ldexp_f32",
                (GpuTarget::Amdgcn(_), true) => "__ocml_ldexp_f64",
            };
            let llvm = ty.llvm();
            self.module
                .declarations
                .insert(format!("declare {llvm} @{symbol}({llvm}, i32)"));
            let flags = self.fp_flags(false);
            return Ok(self.bind(
                &format!(
                    "call {flags}{llvm} @{symbol}({llvm} {}, i32 {k_i32})",
                    printed[0].0
                ),
                ty,
            ));
        }
        if !ty.is_float() || printed.iter().any(|(_, t)| *t != ty) {
            return Err(internal(format!(
                "{} of anything but one float type",
                func.name()
            )));
        }
        if func == MathFn::PointwiseExtremum {
            return Ok(printed[0].clone());
        }
        // An exact remainder and every transcendental with an expansion print as module helpers,
        // so the module links no device library for them.
        if func == MathFn::Fmod {
            return Ok(self.fmod(&printed[0], &printed[1]));
        }
        if let Some(function) = expansion::function_of(func)
            && let Some(call) = self.expanded(function, ty, &printed)
        {
            return Ok(call);
        }
        let flags = self.fp_flags(false);
        let double = ty == Ty::F64;
        let library = |stem: &str| match (self.gpu, double) {
            (GpuTarget::Nvptx, false) => format!("__nv_{stem}f"),
            (GpuTarget::Nvptx, true) => format!("__nv_{stem}"),
            (GpuTarget::Amdgcn(_), false) => format!("__ocml_{stem}_f32"),
            (GpuTarget::Amdgcn(_), true) => format!("__ocml_{stem}_f64"),
        };
        let suffix = ty.name();
        let symbol = match func {
            MathFn::Abs => format!("llvm.fabs.{suffix}"),
            MathFn::Floor => format!("llvm.floor.{suffix}"),
            MathFn::Ceil => format!("llvm.ceil.{suffix}"),
            MathFn::Trunc => format!("llvm.trunc.{suffix}"),
            MathFn::Sqrt => format!("llvm.sqrt.{suffix}"),
            MathFn::Rsqrt => library("rsqrt"),
            MathFn::Exp => library("exp"),
            MathFn::Exp2 => library("exp2"),
            MathFn::Log => library("log"),
            MathFn::Log2 => library("log2"),
            MathFn::Sin => library("sin"),
            MathFn::Cos => library("cos"),
            MathFn::Tanh => library("tanh"),
            MathFn::Erf => library("erf"),
            MathFn::Pow => library("pow"),
            MathFn::Hypot => library("hypot"),
            MathFn::Fmod => library("fmod"),
            MathFn::Atan2 => library("atan2"),
            MathFn::SinCos => return Err(not_yet("math sincos")),
            MathFn::PointwiseExtremum => return Err(internal("extremum handled above")),
            MathFn::Ldexp => return Err(internal("ldexp handled above")),
        };
        let llvm = ty.llvm();
        let params = vec![llvm; args.len()].join(", ");
        self.module
            .declarations
            .insert(format!("declare {llvm} @{symbol}({params})"));
        let list = printed
            .iter()
            .map(|(text, _)| format!("{llvm} {text}"))
            .collect::<Vec<_>>()
            .join(", ");
        Ok(self.bind(&format!("call {flags}{llvm} @{symbol}({list})"), ty))
    }

    /// Clamp an integer `ldexp` exponent into `[-4096, 4096]` as `i32` without wrapping
    /// wide signed/unsigned values.
    fn clamp_ldexp_exponent_i32(&mut self, value: &str, ty: Ty) -> Result<String, PrintError> {
        let (llvm, signed, widen_or_narrow) = match ty {
            Ty::I8 => ("i8", true, 1),
            Ty::U8 => ("i8", false, 1),
            Ty::I16 => ("i16", true, 1),
            Ty::U16 => ("i16", false, 1),
            Ty::I32 => ("i32", true, 0),
            Ty::U32 => ("i32", false, 0),
            Ty::I64 => ("i64", true, -1),
            Ty::U64 => ("i64", false, -1),
            _ => return Err(internal("ldexp exponent is not an integer")),
        };
        if widen_or_narrow > 0 {
            let ext = if signed { "sext" } else { "zext" };
            let out = self.fresh("ldk");
            self.line(&format!("{out} = {ext} {llvm} {value} to i32"));
            return Ok(out);
        }
        let clamped = if signed {
            let gt = self.fresh("ldgt");
            self.line(&format!("{gt} = icmp sgt {llvm} {value}, 4096"));
            let hi = self.fresh("ldhi");
            self.line(&format!(
                "{hi} = select i1 {gt}, {llvm} 4096, {llvm} {value}"
            ));
            let lt = self.fresh("ldlt");
            self.line(&format!("{lt} = icmp slt {llvm} {hi}, -4096"));
            let lo = self.fresh("ldlo");
            self.line(&format!("{lo} = select i1 {lt}, {llvm} -4096, {llvm} {hi}"));
            lo
        } else {
            let gt = self.fresh("ldgt");
            self.line(&format!("{gt} = icmp ugt {llvm} {value}, 4096"));
            let hi = self.fresh("ldhi");
            self.line(&format!(
                "{hi} = select i1 {gt}, {llvm} 4096, {llvm} {value}"
            ));
            hi
        };
        if widen_or_narrow < 0 {
            let out = self.fresh("ldk");
            self.line(&format!("{out} = trunc {llvm} {clamped} to i32"));
            Ok(out)
        } else {
            Ok(clamped)
        }
    }

    /// The `i32` `bits` of the lane `step` above this one in its subgroup.
    /// Lanes whose partner is outside the subgroup read an unspecified value;
    /// a halving tree never uses it.
    pub(super) fn shuffle_down(&mut self, bits: &str, step: u32) -> String {
        let out = self.fresh("sh");
        let clamp = self.subgroup - 1;
        match self.gpu {
            GpuTarget::Nvptx => {
                self.module.declarations.insert(
                    "declare i32 @llvm.nvvm.shfl.sync.down.i32(i32, i32, i32, i32)".to_owned(),
                );
                self.line(&format!(
                    "{out} = call i32 @llvm.nvvm.shfl.sync.down.i32(i32 -1, i32 {bits}, i32 {step}, i32 {clamp})"
                ));
            }
            GpuTarget::Amdgcn(_) => {
                let low = self.fresh("mb");
                self.line(&format!(
                    "{low} = call i32 @llvm.amdgcn.mbcnt.lo(i32 -1, i32 0)"
                ));
                let lane = self.fresh("mb");
                self.line(&format!(
                    "{lane} = call i32 @llvm.amdgcn.mbcnt.hi(i32 -1, i32 {low})"
                ));
                let partner = self.fresh("partner");
                self.line(&format!("{partner} = add i32 {lane}, {step}"));
                let address = self.fresh("addr");
                self.line(&format!("{address} = shl i32 {partner}, 2"));
                self.line(&format!(
                    "{out} = call i32 @llvm.amdgcn.ds.bpermute(i32 {address}, i32 {bits})"
                ));
            }
        }
        out
    }

    /// The `i32` `bits` of lane 0 of this lane's subgroup.
    pub(super) fn first_lane(&mut self, bits: &str) -> String {
        let out = self.fresh("first");
        let clamp = self.subgroup - 1;
        match self.gpu {
            GpuTarget::Nvptx => {
                self.module.declarations.insert(
                    "declare i32 @llvm.nvvm.shfl.sync.idx.i32(i32, i32, i32, i32)".to_owned(),
                );
                self.line(&format!(
                    "{out} = call i32 @llvm.nvvm.shfl.sync.idx.i32(i32 -1, i32 {bits}, i32 0, i32 {clamp})"
                ));
            }
            GpuTarget::Amdgcn(_) => {
                self.module
                    .declarations
                    .insert("declare i32 @llvm.amdgcn.readfirstlane.i32(i32)".to_owned());
                self.line(&format!(
                    "{out} = call i32 @llvm.amdgcn.readfirstlane.i32(i32 {bits})"
                ));
            }
        }
        out
    }

    /// A float or 64-bit integer value of `ty` moved across lanes 32 bits at a
    /// time: `move`
    /// takes and returns each `i32` word.
    pub(super) fn move_float(
        &mut self,
        value: &str,
        ty: Ty,
        mut transfer: impl FnMut(&mut Self, &str) -> String,
    ) -> String {
        if ty == Ty::F32 {
            let bits = self.fresh("vb");
            self.line(&format!("{bits} = bitcast float {value} to i32"));
            let moved = transfer(self, &bits);
            let out = self.fresh("mv");
            self.line(&format!("{out} = bitcast i32 {moved} to float"));
            return out;
        }
        // f64 and the 64-bit integers: the low and high words move separately.
        let integer = ty.is_integer();
        let wide = if integer {
            value.to_owned()
        } else {
            let wide = self.fresh("vb");
            self.line(&format!("{wide} = bitcast double {value} to i64"));
            wide
        };
        let low = self.fresh("lo");
        self.line(&format!("{low} = trunc i64 {wide} to i32"));
        let shifted = self.fresh("hi");
        self.line(&format!("{shifted} = lshr i64 {wide}, 32"));
        let high = self.fresh("hi");
        self.line(&format!("{high} = trunc i64 {shifted} to i32"));
        let moved_low = transfer(self, &low);
        let moved_high = transfer(self, &high);
        let low64 = self.fresh("lo");
        self.line(&format!("{low64} = zext i32 {moved_low} to i64"));
        let high64 = self.fresh("hi");
        self.line(&format!("{high64} = zext i32 {moved_high} to i64"));
        let high_up = self.fresh("hi");
        self.line(&format!("{high_up} = shl i64 {high64}, 32"));
        let joined = self.fresh("mv");
        self.line(&format!("{joined} = or i64 {high_up}, {low64}"));
        if integer {
            return joined;
        }
        let out = self.fresh("mv");
        self.line(&format!("{out} = bitcast i64 {joined} to double"));
        out
    }

    /// The lane index within the hardware subgroup (`0..subgroup_width`).
    pub(super) fn subgroup_lane(&mut self) -> Typed {
        match self.gpu {
            GpuTarget::Nvptx => {
                self.module
                    .declarations
                    .insert("declare i32 @llvm.nvvm.read.ptx.sreg.laneid()".to_owned());
                self.bind("call i32 @llvm.nvvm.read.ptx.sreg.laneid()", Ty::U32)
            }
            GpuTarget::Amdgcn(_) => {
                self.module
                    .declarations
                    .insert("declare i32 @llvm.amdgcn.mbcnt.lo(i32, i32)".to_owned());
                self.module
                    .declarations
                    .insert("declare i32 @llvm.amdgcn.mbcnt.hi(i32, i32)".to_owned());
                let low = self.fresh("mb");
                self.line(&format!(
                    "{low} = call i32 @llvm.amdgcn.mbcnt.lo(i32 -1, i32 0)"
                ));
                self.bind(
                    &format!("call i32 @llvm.amdgcn.mbcnt.hi(i32 -1, i32 {low})"),
                    Ty::U32,
                )
            }
        }
    }

    /// The `i32` `bits` read from `lane_i32` of this lane's subgroup.
    pub(super) fn shuffle_idx(&mut self, bits: &str, lane_i32: &str) -> String {
        let out = self.fresh("sh");
        let clamp = self.subgroup - 1;
        match self.gpu {
            GpuTarget::Nvptx => {
                self.module.declarations.insert(
                    "declare i32 @llvm.nvvm.shfl.sync.idx.i32(i32, i32, i32, i32)".to_owned(),
                );
                self.line(&format!(
                    "{out} = call i32 @llvm.nvvm.shfl.sync.idx.i32(i32 -1, i32 {bits}, i32 {lane_i32}, i32 {clamp})"
                ));
            }
            GpuTarget::Amdgcn(_) => {
                self.module
                    .declarations
                    .insert("declare i32 @llvm.amdgcn.ds.bpermute(i32, i32)".to_owned());
                let address = self.fresh("addr");
                self.line(&format!("{address} = shl i32 {lane_i32}, 2"));
                self.line(&format!(
                    "{out} = call i32 @llvm.amdgcn.ds.bpermute(i32 {address}, i32 {bits})"
                ));
            }
        }
        out
    }

    /// Read `value` from `lane` of the current subgroup (`SubgroupBroadcast`
    /// and `SubgroupShuffle`).
    pub(super) fn subgroup_exchange(
        &mut self,
        (value, ty): Typed,
        (lane, lane_ty): Typed,
    ) -> Result<Typed, PrintError> {
        if !lane_ty.is_integer() {
            return Err(internal("subgroup shuffle with a non-integer lane"));
        }
        let lane_i32 = self.int_cast(&lane, lane_ty, Ty::U32);
        match ty {
            Ty::F32 | Ty::F64 => {
                let moved = self.move_float(&value, ty, |printer, bits| {
                    printer.shuffle_idx(bits, &lane_i32)
                });
                Ok((moved, ty))
            }
            Ty::I32 | Ty::U32 => Ok((self.shuffle_idx(&value, &lane_i32), ty)),
            Ty::I64 | Ty::U64 => {
                let low = self.fresh("lo");
                self.line(&format!("{low} = trunc i64 {value} to i32"));
                let shifted = self.fresh("hi");
                self.line(&format!("{shifted} = lshr i64 {value}, 32"));
                let high = self.fresh("hi");
                self.line(&format!("{high} = trunc i64 {shifted} to i32"));
                let moved_low = self.shuffle_idx(&low, &lane_i32);
                let moved_high = self.shuffle_idx(&high, &lane_i32);
                let low64 = self.fresh("lo");
                self.line(&format!("{low64} = zext i32 {moved_low} to i64"));
                let high64 = self.fresh("hi");
                self.line(&format!("{high64} = zext i32 {moved_high} to i64"));
                let high_up = self.fresh("hi");
                self.line(&format!("{high_up} = shl i64 {high64}, 32"));
                Ok(self.bind(&format!("or i64 {high_up}, {low64}"), ty))
            }
            other if other.is_integer() => {
                let wide = self.int_cast(&value, other, Ty::U32);
                let moved = self.shuffle_idx(&wide, &lane_i32);
                Ok((self.int_cast(&moved, Ty::U32, other), other))
            }
            _ => Err(not_yet(format!("subgroup shuffle of {}", ty.name()))),
        }
    }
}
