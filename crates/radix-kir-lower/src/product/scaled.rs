//! Bound scale/bias buffers and group-width helpers for block-scaled products.

use super::{ProductSpec, RightLayout, at, index_product};
use crate::LowerError;
use radix_kir::build::expr::{add, convert, div, index, lit_u32, lit_u64, mul};
use radix_kir::build::{BufferRef, KernelBuilder};
use radix_kir::{Access, Expr, ScalarType};

/// Bound scale/bias buffers and group width for a scaled product.
#[derive(Clone)]
pub(super) struct ScaledBuffers {
    orientation: radix_types::scaled_contraction::ScaledOrientation,
    weight_elem: ScalarType,
    scales: BufferRef,
    biases: Option<BufferRef>,
    groups: u64,
    group_width: Expr,
}

impl ScaledBuffers {
    pub(super) fn new(
        kernel: &mut KernelBuilder,
        spec: &ProductSpec,
        m: &Expr,
        k: &Expr,
        n: &Expr,
    ) -> Result<Option<Self>, LowerError> {
        use radix_types::scaled_contraction::ScaledOrientation;
        let Some(scaled) = &spec.scaled else {
            return Ok(None);
        };
        let weight_elem = match scaled.orientation {
            ScaledOrientation::Left | ScaledOrientation::TransposedLeft => spec.left.1,
            ScaledOrientation::TransposedRight | ScaledOrientation::UntransposedRight => {
                spec.right.1
            }
        };
        let scales = kernel.buffer(&scaled.scales.0, scaled.scales.1, Access::Read);
        let biases = scaled
            .biases
            .as_ref()
            .map(|b| kernel.buffer(&b.0, b.1, Access::Read));
        let gw = match scaled.group_width {
            Some(w) => lit_u32(u32::try_from(w).unwrap_or(u32::MAX)),
            None => {
                let physical_k = match scaled.orientation {
                    ScaledOrientation::Left | ScaledOrientation::TransposedRight => k.clone(),
                    ScaledOrientation::TransposedLeft => m.clone(),
                    ScaledOrientation::UntransposedRight => n.clone(),
                };
                div(
                    physical_k,
                    lit_u32(u32::try_from(scaled.groups).unwrap_or(u32::MAX)),
                )
            }
        };
        let group_width = kernel.bind(gw);
        Ok(Some(Self {
            orientation: scaled.orientation,
            weight_elem,
            scales,
            biases,
            groups: scaled.groups,
            group_width,
        }))
    }

    fn dequant(&self, raw_w: Expr, n_phys: Expr, k_phys: Expr) -> Expr {
        let w_f32 = if matches!(
            self.weight_elem,
            ScalarType::F32 | ScalarType::F16 | ScalarType::Bf16
        ) {
            raw_w
        } else {
            convert(raw_w, ScalarType::F32)
        };
        let g = div(k_phys, self.group_width.clone());
        let s_addr = add(
            mul(convert(n_phys, ScalarType::U64), lit_u64(self.groups)),
            convert(g, ScalarType::U64),
        );
        let scaled = mul(w_f32, self.scales.load(s_addr.clone()));
        match &self.biases {
            Some(biases) => add(scaled, biases.load(s_addr)),
            None => scaled,
        }
    }

    pub(super) fn load_left(
        &self,
        left: &BufferRef,
        a_base: &Expr,
        row: Expr,
        kk: Expr,
        m: Expr,
        k: Expr,
    ) -> Expr {
        use radix_types::scaled_contraction::ScaledOrientation;
        match self.orientation {
            ScaledOrientation::Left => {
                let raw_w = left.load(at(
                    a_base,
                    index(add(index_product(row.clone(), k), kk.clone())),
                ));
                self.dequant(raw_w, row, kk)
            }
            ScaledOrientation::TransposedLeft => {
                let raw_w = left.load(at(
                    a_base,
                    index(add(index_product(kk.clone(), m), row.clone())),
                ));
                self.dequant(raw_w, kk, row)
            }
            ScaledOrientation::TransposedRight | ScaledOrientation::UntransposedRight => {
                left.load(at(a_base, index(add(index_product(row, k), kk))))
            }
        }
    }

    pub(super) fn load_right(
        &self,
        right: &BufferRef,
        b_base: &Expr,
        layout: RightLayout,
        kk: Expr,
        col: Expr,
        k: Expr,
        n: Expr,
    ) -> Expr {
        use radix_types::scaled_contraction::ScaledOrientation;
        let source = layout.in_batch(kk.clone(), col.clone(), k, n);
        let raw_b = right.load(at(b_base, source));
        match self.orientation {
            ScaledOrientation::TransposedRight => self.dequant(raw_b, col, kk),
            ScaledOrientation::UntransposedRight => self.dequant(raw_b, kk, col),
            ScaledOrientation::Left | ScaledOrientation::TransposedLeft => raw_b,
        }
    }
}
