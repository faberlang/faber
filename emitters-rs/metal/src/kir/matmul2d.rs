//! Metal 4 `mpp::tensor_ops::matmul2d` emission for the MSL KIR printer.
//!
//! Emits cooperative workgroup matrix multiply using Metal 4
//! `mpp::tensor_ops::matmul2d` over `tensor<..., dextents<int, 2>, tensor_inline>`
//! slices with `f32` cooperative accumulators and `f32` or `half` outputs.
//! Because `tensor_inline::slice` bounds-clips at the tensor extents, non-tile-multiple
//! shapes (`M = 65, 138, 397`, etc.) never read or write out of bounds.

use super::*;

impl KernelPrinter<'_> {
    fn matmul2d_device_pointer(
        &mut self,
        place: &Place,
        expected: Ty,
        role: &str,
    ) -> Result<String, PrintError> {
        if !matches!(place, Place::Buffer { .. } | Place::Scratch { .. }) {
            return Err(not_yet(format!("matmul2d {role} outside device memory")));
        }
        let (lvalue, elem) = self.place(place)?;
        if elem != expected {
            return Err(not_yet(format!(
                "matmul2d {role} element type {} (expected {})",
                elem.name(),
                expected.name()
            )));
        }
        Ok(format!("&{lvalue}"))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn matmul2d(
        &mut self,
        tile_m: u16,
        tile_n: u16,
        simdgroups: u8,
        transpose_right: bool,
        elem: ScalarType,
        acc: ScalarType,
        out_elem: ScalarType,
        a: &Place,
        b: &Place,
        c: &Place,
        m: &Expr,
        n: &Expr,
        k: &Expr,
        tile_row: &Expr,
        tile_col: &Expr,
    ) -> Result<(), PrintError> {
        if elem != ScalarType::F16 {
            return Err(not_yet(format!("matmul2d input element {elem}")));
        }
        if acc != ScalarType::F32 {
            return Err(not_yet(format!("matmul2d accumulator {acc}")));
        }
        let out_ty = match out_elem {
            ScalarType::F32 => Ty::F32,
            ScalarType::F16 => Ty::F16,
            other => return Err(not_yet(format!("matmul2d output element {other}"))),
        };
        self.uses_matmul2d = true;

        let a_ptr = self.matmul2d_device_pointer(a, Ty::F16, "left operand")?;
        let b_ptr = self.matmul2d_device_pointer(b, Ty::F16, "right operand")?;
        let c_ptr = self.matmul2d_device_pointer(c, out_ty, "output")?;
        let (m_expr, _) = self.expr(m)?;
        let (n_expr, _) = self.expr(n)?;
        let (k_expr, _) = self.expr(k)?;
        let (row_expr, _) = self.expr(tile_row)?;
        let (col_expr, _) = self.expr(tile_col)?;

        let (b_ext0, b_ext1, b_slice0, b_slice1) = if transpose_right {
            (
                format!("int({k_expr})"),
                format!("int({n_expr})"),
                "0".to_owned(),
                format!("int({col_expr})"),
            )
        } else {
            (
                format!("int({n_expr})"),
                format!("int({k_expr})"),
                format!("int({col_expr})"),
                "0".to_owned(),
            )
        };

        self.line("{");
        self.depth += 1;
        self.line("using namespace mpp::tensor_ops;");
        self.line(&format!(
            "mpp::tensor_ops::matmul2d<matmul2d_descriptor({tile_m}, {tile_n}, dynamic_extent, false, {transpose_right}, false, matmul2d_descriptor::mode::multiply), execution_simdgroups<{simdgroups}>> kir_mm_op;"
        ));
        self.line(&format!(
            "auto kir_mm_a = tensor<device const half, dextents<int, 2>, tensor_inline>({a_ptr}, dextents<int, 2>(int({k_expr}), int({m_expr})));"
        ));
        self.line(&format!(
            "auto kir_mm_b = tensor<device const half, dextents<int, 2>, tensor_inline>({b_ptr}, dextents<int, 2>({b_ext0}, {b_ext1}));"
        ));
        self.line(&format!(
            "auto kir_mm_c = tensor<device {}, dextents<int, 2>, tensor_inline>({c_ptr}, dextents<int, 2>(int({n_expr}), int({m_expr})));",
            out_ty.msl()
        ));
        self.line(&format!(
            "auto kir_mm_a_tile = kir_mm_a.slice(0, int({row_expr}));"
        ));
        self.line(&format!(
            "auto kir_mm_b_tile = kir_mm_b.slice({b_slice0}, {b_slice1});"
        ));
        self.line(&format!(
            "auto kir_mm_c_tile = kir_mm_c.slice(int({col_expr}), int({row_expr}));"
        ));
        self.line(
            "auto kir_mm_acc = kir_mm_op.get_destination_cooperative_tensor<decltype(kir_mm_a_tile), decltype(kir_mm_b_tile), float>();",
        );
        self.line("kir_mm_op.run(kir_mm_a_tile, kir_mm_b_tile, kir_mm_acc);");
        self.line("kir_mm_acc.store(kir_mm_c_tile);");
        self.depth -= 1;
        self.line("}");
        Ok(())
    }
}

#[cfg(test)]
#[path = "matmul2d_test.rs"]
mod tests;
