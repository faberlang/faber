//! Packed buffers, the integer dot and the half-float widening for the MSL
//! KIR printer.
//!
//! A `Packed` buffer parameter is bound as `device const uchar*`; its only
//! read is `PackedLoad`, which reads `1`, `2` or `4` bytes little-endian
//! into a `uint`. A proven aligned
//! halfword or word uses a direct load; otherwise a byte-aligned packed vector
//! load is legal at any byte offset. `IntDot` prints
//! as a helper over the four byte lanes of its operands (`as_type<char4>` or
//! `as_type<uchar4>` per signedness) with `int` accumulation, exact for any
//! admitted operands. `FloatFromBits` prints
//! as `as_type<half>` (binary16) or a shift into the high half of a
//! `float` (bfloat16): both exact.
//!
//! The in-tree Metal printer supplies only scalar lane products for `IntDot`;
//! its target capability model has no hardware-dot selection gate. Metal
//! hardware instruction selection therefore remains unmet; testing execution
//! of this fallback requires a physical device.

use super::*;
use radix_kir::ir::FloatBits;

impl KernelPrinter<'_> {
    /// `width` bytes of the packed buffer at the byte offset of `from`.
    pub(super) fn packed_load(
        &mut self,
        from: &Place,
        width: AccessWidth,
        align: radix_kir::AlignFact,
    ) -> Result<(String, Ty), PrintError> {
        let Place::Buffer { param, index } = from else {
            return Err(internal("a packed load outside a buffer parameter"));
        };
        let buffer = self
            .packed
            .get(param)
            .cloned()
            .ok_or_else(|| internal(format!("`{param}` is not a packed buffer parameter")))?;
        let (index, index_ty) = self.expr(index)?;
        if !index_ty.is_integer() {
            return Err(internal("a packed load offset that is not an integer"));
        }
        let aligned =
            |n| matches!(align, radix_kir::AlignFact::Bytes(bytes) if bytes >= n && bytes % n == 0);
        let text = match width {
            AccessWidth::W2 if aligned(2) => {
                format!("uint(*reinterpret_cast<device const ushort*>({buffer} + ulong({index})))")
            }
            AccessWidth::W4 if aligned(4) => {
                format!("*reinterpret_cast<device const uint*>({buffer} + ulong({index}))")
            }
            AccessWidth::W1 => format!("uint({buffer}[{index}])"),
            AccessWidth::W2 => {
                self.helpers.insert(Helper::PackedLoad2);
                format!("kir_packed2({buffer}, ulong({index}))")
            }
            AccessWidth::W4 => {
                self.helpers.insert(Helper::PackedLoad4);
                format!("kir_packed4({buffer}, ulong({index}))")
            }
        };
        Ok((text, Ty::U32))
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
        self.helpers.insert(Helper::IntDot(a_signed, b_signed));
        let name = Helper::IntDot(a_signed, b_signed).symbol();
        Ok((format!("{name}({a}, {b}, {acc})"), Ty::I32))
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
        let text = match format {
            FloatBits::Half => format!("float(as_type<half>(ushort({bits} & 0xffffu)))"),
            FloatBits::Brain => format!("as_type<float>(({bits} & 0xffffu) << 16)"),
        };
        Ok((text, Ty::F32))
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
        let text = match format {
            FloatBits::Half => format!("uint(as_type<ushort>(half({value})))"),
            FloatBits::Brain => {
                self.helpers.insert(Helper::Bfloat16);
                format!("uint(kir_f32_to_bf16_rne({value}))")
            }
        };
        Ok((text, Ty::U32))
    }
}
