//! Same-shape `[batch, M, N]` and per-channel column `[N]` bias epilogue
//! support for matrix products.

use super::ProductSpec;
use crate::{LowerError, RefusalClass};
use radix_kir::build::expr::add;
use radix_kir::build::{BufferRef, KernelBuilder};
use radix_kir::{Access, Expr, FragEpilogue, ScalarType};

/// Whether a product bias matches the full output shape or indexes only the
/// output column axis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BiasKind {
    /// Same-shape `[batch, M, N]` bias indexed by flat output address.
    SameShape,
    /// Rank-one `[N]` column bias indexed by output column.
    Column,
}

/// Operand order of a bias addition fused into a product epilogue, preserved
/// to match IEEE-754 addition order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BiasOrder {
    /// `product + bias`.
    ProductFirst,
    /// `bias + product`.
    BiasFirst,
}

/// Bias epilogue added to a matrix product result before storing to the output
/// buffer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProductBias {
    /// The bias buffer name and element type.
    pub buffer: (String, ScalarType),
    /// Whether the bias is same-shape (`[batch, M, N]`) or rank-one (`[N]`).
    pub kind: BiasKind,
    /// Addition operand order (`product + bias` or `bias + product`).
    pub order: BiasOrder,
}

/// A bound bias buffer and its shape/order metadata inside one kernel body.
#[derive(Clone)]
pub(crate) struct BoundBias {
    buffer: BufferRef,
    elem: ScalarType,
    kind: BiasKind,
    order: BiasOrder,
}

impl BoundBias {
    /// Apply the bias at flat element address `addr` (same-shape) or output
    /// column `col` (column bias) to `product`.
    pub(crate) fn apply(&self, addr: Expr, col: Expr, product: Expr) -> Expr {
        let index = match self.kind {
            BiasKind::SameShape => addr,
            BiasKind::Column => col,
        };
        let bias = self.buffer.load(index);
        match self.order {
            BiasOrder::ProductFirst => add(product, bias),
            BiasOrder::BiasFirst => add(bias, product),
        }
    }

    /// Whether this bias can be fused directly into `FragEpilogue::Bias`.
    /// Both Metal and CUDA fragment epilogue printers emit `f32` `product + b`
    /// indexed by column.
    pub(crate) fn supports_frag_epilogue(&self) -> bool {
        self.kind == BiasKind::Column
            && self.order == BiasOrder::ProductFirst
            && self.elem == ScalarType::F32
    }

    /// Build the direct `FragEpilogue::Bias` anchored at output column `col`.
    pub(crate) fn frag_epilogue(&self, col: Expr) -> FragEpilogue {
        FragEpilogue::Bias {
            place: self.buffer.at(col),
        }
    }
}

/// Validate `spec.bias` against the product operands and output.
pub(crate) fn check(
    spec: &ProductSpec,
    supported: impl Fn(ScalarType) -> bool,
) -> Result<(), LowerError> {
    let shape = |reason| LowerError::Shape {
        reason,
        class: RefusalClass::Impossible,
    };
    let Some(bias) = &spec.bias else {
        return Ok(());
    };
    if !supported(bias.buffer.1) {
        return Err(shape("a product bias that is not f32, f16 or bf16"));
    }
    if bias.buffer.0 == spec.output.0 {
        return Err(shape("a product whose operands share a buffer"));
    }
    if (bias.buffer.0 == spec.left.0 && bias.buffer.1 != spec.left.1)
        || (bias.buffer.0 == spec.right.0 && bias.buffer.1 != spec.right.1)
    {
        return Err(shape(
            "shared product operands with different element types",
        ));
    }
    Ok(())
}

/// Bind `spec.bias`, reusing `left` or `right` when the bias aliases one of
/// them so each physical read resource is declared once.
pub(crate) fn bind(
    kernel: &mut KernelBuilder,
    spec: &ProductSpec,
    left: &BufferRef,
    right: &BufferRef,
) -> Option<BoundBias> {
    let bias = spec.bias.as_ref()?;
    let buffer = if bias.buffer.0 == spec.left.0 {
        left.clone()
    } else if bias.buffer.0 == spec.right.0 {
        right.clone()
    } else {
        kernel.buffer(&bias.buffer.0, bias.buffer.1, Access::Read)
    };
    Some(BoundBias {
        buffer,
        elem: bias.buffer.1,
        kind: bias.kind,
        order: bias.order,
    })
}

/// Apply an optional bound bias at `addr` (same-shape) or `col` (column) to
/// `product`.
pub(crate) fn apply(bias: Option<&BoundBias>, addr: Expr, col: Expr, product: Expr) -> Expr {
    match bias {
        Some(bias) => bias.apply(addr, col, product),
        None => product,
    }
}
