//! Packed buffers, the integer dot and the half-float widening for the LLVM
//! KIR printer (NVPTX and AMDGCN).
//!
//! A `Packed` buffer parameter is a global pointer to bytes; its only read is
//! `PackedLoad`, printed as `1`, `2` or `4` single-byte loads (align 1, so any
//! byte offset is legal) joined little-endian into an `i32`. `IntDot` calls a
//! module helper over the four byte lanes. When both operands have the same
//! signedness the helper is the target's native four-lane dot
//! (`llvm.nvvm.idp4a.*` on NVPTX, `llvm.amdgcn.sdot4` and `udot4` on AMDGCN);
//! AMDGCN mixed signedness uses signed dots with a bias correction.
//! `FloatFromBits` is `fpext half` of the low 16 bits (binary16) or a shift of them into the high half of a `float` (bfloat16).

use super::{
    AccessWidth, Expr, GpuTarget, Helper, KernelPrinter, Place, PrintError, Ty, internal, not_yet,
};
use radix_kir::ir::FloatBits;

/// The target an integer dot helper lowers for: the native intrinsic where one
/// takes the operands' signedness, expanded lanes where none does.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum DotLowering {
    Nvptx,
    Amdgcn,
}

impl Helper {
    /// The text of an integer dot helper.
    pub(super) fn int_dot_text(a_signed: bool, b_signed: bool, lowering: DotLowering) -> String {
        let symbol = Self::int_dot_symbol(a_signed, b_signed);
        let sign = |signed| if signed { "s" } else { "u" };
        let head = format!(
            "define internal i32 {symbol}(i32 %a, i32 %b, i32 %c) alwaysinline {{\nentry:\n"
        );
        let body = match (lowering, a_signed == b_signed) {
            (DotLowering::Nvptx, _) => format!(
                "  %r = call i32 @llvm.nvvm.idp4a.{}.{}(i32 %a, i32 %b, i32 %c)\n",
                sign(a_signed),
                sign(b_signed)
            ),
            (DotLowering::Amdgcn, true) => format!(
                "  %r = call i32 @llvm.amdgcn.{}dot4(i32 %a, i32 %b, i32 %c, i1 false)\n",
                sign(a_signed)
            ),
            (DotLowering::Amdgcn, false) => {
                // Reinterpret unsigned bytes u as signed bytes (u - 128).
                // dot(s, u) = dot(s, u xor 0x80) + 128 * dot(s, 1).
                let (signed, unsigned) = if a_signed { ("%a", "%b") } else { ("%b", "%a") };
                format!(
                    "  %biased = xor i32 {unsigned}, -2139062144\n  %dot = call i32 @llvm.amdgcn.sdot4(i32 {signed}, i32 %biased, i32 %c, i1 false)\n  %sum = call i32 @llvm.amdgcn.sdot4(i32 {signed}, i32 16843009, i32 0, i1 false)\n  %correction = shl i32 %sum, 7\n  %r = add i32 %dot, %correction\n"
                )
            }
        };
        format!("{head}{body}  ret i32 %r\n}}\n")
    }

    pub(super) fn int_dot_symbol(a_signed: bool, b_signed: bool) -> String {
        let sign = |signed| if signed { 's' } else { 'u' };
        format!("@kir.dot4.{}{}", sign(a_signed), sign(b_signed))
    }

    /// The intrinsic a native lowering calls, declared once per module.
    pub(super) fn int_dot_declaration(
        a_signed: bool,
        b_signed: bool,
        lowering: DotLowering,
    ) -> Option<String> {
        let sign = |signed| if signed { "s" } else { "u" };
        match (lowering, a_signed == b_signed) {
            (DotLowering::Nvptx, _) => Some(format!(
                "declare i32 @llvm.nvvm.idp4a.{}.{}(i32, i32, i32)",
                sign(a_signed),
                sign(b_signed)
            )),
            (DotLowering::Amdgcn, _) => Some(format!(
                "declare i32 @llvm.amdgcn.{}dot4(i32, i32, i32, i1 immarg)",
                sign(a_signed || b_signed)
            )),
        }
    }
}

impl KernelPrinter<'_> {
    /// `width` bytes of the packed buffer at the byte offset of `from`.
    pub(super) fn packed_load(
        &mut self,
        from: &Place,
        width: AccessWidth,
    ) -> Result<(String, Ty), PrintError> {
        let Place::Buffer { param, index } = from else {
            return Err(internal("a packed load outside a buffer parameter"));
        };
        let base = self
            .packed
            .get(param)
            .cloned()
            .ok_or_else(|| internal(format!("`{param}` is not a packed buffer parameter")))?;
        let (index, index_ty) = self.expr(index)?;
        if !index_ty.is_integer() {
            return Err(internal("a packed load offset that is not an integer"));
        }
        let offset = self.index64(&index, index_ty);
        let mut word: Option<String> = None;
        for byte in 0..width.lanes() {
            let at = if byte == 0 {
                offset.clone()
            } else {
                let next = self.fresh("o");
                self.line(&format!("{next} = add i64 {offset}, {byte}"));
                next
            };
            let pointer = self.fresh("p");
            self.line(&format!(
                "{pointer} = getelementptr inbounds i8, ptr addrspace(1) {base}, i64 {at}"
            ));
            let (loaded, _) = self.bind(
                &format!("load i8, ptr addrspace(1) {pointer}, align 1"),
                Ty::U32,
            );
            let (wide, _) = self.bind(&format!("zext i8 {loaded} to i32"), Ty::U32);
            let placed = if byte == 0 {
                wide
            } else {
                self.bind(&format!("shl i32 {wide}, {}", 8 * byte), Ty::U32)
                    .0
            };
            word = Some(match word {
                None => placed,
                Some(low) => self.bind(&format!("or i32 {low}, {placed}"), Ty::U32).0,
            });
        }
        Ok((word.unwrap_or_default(), Ty::U32))
    }

    /// `acc` plus the four-lane integer dot product of the words `a` and `b`.
    pub(super) fn int_dot(
        &mut self,
        (a, b, acc): (&Expr, &Expr, &Expr),
        (a_signed, b_signed): (bool, bool),
    ) -> Result<(String, Ty), PrintError> {
        let (a, a_ty) = self.expr(a)?;
        let (b, b_ty) = self.expr(b)?;
        let (acc, acc_ty) = self.expr(acc)?;
        if a_ty != Ty::U32 || b_ty != Ty::U32 || acc_ty != Ty::I32 {
            return Err(not_yet(
                "an integer dot of anything but u32 words and an i32 accumulator",
            ));
        }
        let lowering = match self.gpu {
            GpuTarget::Nvptx => DotLowering::Nvptx,
            GpuTarget::Amdgcn(_) => DotLowering::Amdgcn,
        };
        if let Some(declaration) = Helper::int_dot_declaration(a_signed, b_signed, lowering) {
            self.module.declarations.insert(declaration);
        }
        self.module
            .helpers
            .insert(Helper::IntDot(a_signed, b_signed, lowering));
        let symbol = Helper::int_dot_symbol(a_signed, b_signed);
        Ok(self.bind(
            &format!("call i32 {symbol}(i32 {a}, i32 {b}, i32 {acc})"),
            Ty::I32,
        ))
    }

    /// A 16-bit float widened from the low half of the word `bits`.
    pub(super) fn float_from_bits(
        &mut self,
        bits: &Expr,
        format: FloatBits,
    ) -> Result<(String, Ty), PrintError> {
        let (bits, ty) = self.expr(bits)?;
        if ty != Ty::U32 {
            return Err(not_yet("a float widened from anything but a u32 word"));
        }
        Ok(match format {
            FloatBits::Half => {
                let (low, _) = self.bind(&format!("trunc i32 {bits} to i16"), Ty::U32);
                let (half, _) = self.bind(&format!("bitcast i16 {low} to half"), Ty::F32);
                self.bind(&format!("fpext half {half} to float"), Ty::F32)
            }
            FloatBits::Brain => {
                let (low, _) = self.bind(&format!("and i32 {bits}, 65535"), Ty::U32);
                let (high, _) = self.bind(&format!("shl i32 {low}, 16"), Ty::U32);
                self.bind(&format!("bitcast i32 {high} to float"), Ty::F32)
            }
        })
    }

    /// An `f32` rounded (nearest-even) to a 16-bit float in the low 16 bits
    /// of a `u32` word.
    pub(super) fn float_to_bits(
        &mut self,
        value: &Expr,
        format: FloatBits,
    ) -> Result<(String, Ty), PrintError> {
        let (value, ty) = self.expr(value)?;
        if ty != Ty::F32 {
            return Err(not_yet("float to bits of anything but an f32"));
        }
        let target = match format {
            FloatBits::Half => "half",
            FloatBits::Brain => "bfloat",
        };
        let (narrow, _) = self.bind(&format!("fptrunc float {value} to {target}"), Ty::U32);
        let (bits16, _) = self.bind(&format!("bitcast {target} {narrow} to i16"), Ty::U32);
        Ok(self.bind(&format!("zext i16 {bits16} to i32"), Ty::U32))
    }
}
