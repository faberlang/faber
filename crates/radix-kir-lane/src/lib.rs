//! User lane-kernel and term-helper MIR-to-KIR lowering.

pub mod lane;

pub(crate) use radix_kir_builders::{
    LowerError, RefusalClass, gemv, records, row_stats, signature,
};
pub(crate) use radix_kir_plan::kernel_plan;
#[cfg(test)]
pub(crate) use radix_kir_plan::{CollectionKernelPlan, device_program_plans, kernel_decomposition};
pub(crate) mod grid_recipe {
    pub(crate) use radix_kir_builders::helpers::{
        bound_extents, constant_capture_expr, extents_are_the_sources,
    };
}
pub(crate) mod product_recipe {
    pub(crate) use radix_kir_builders::helpers::{Slot, slot_of_operand};
}
pub(crate) mod scan {
    pub(crate) use radix_kir_builders::helpers::guarded;
}
pub(crate) mod shaped_compare {
    pub(crate) use radix_kir_builders::helpers::kir_compare_op;
}
