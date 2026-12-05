//! Standalone scatter-add fact carrier. It is not yet a device-program variant.
//!
//! Decoding this record is not device admission: resource bindings and dispatch must be
//! checked separately when a containing program representation is introduced.

#[cfg(feature = "kir")]
use radix_kir_lower::kernel_plan::{PlanDim, ScatterAddPlan};
use radix_mir::MirScalarLayout;
use serde::{Deserialize, Serialize};

/// One literal extent or an extent supplied at launch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum WireScatterExtent {
    /// A compile-time extent, including zero.
    Literal(u64),
    /// An extent supplied at launch.
    Runtime,
}

/// Typed scatter-add facts, not yet embedded in a versioned device program.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WireScatterAddFacts {
    /// Number of IDs.
    pub id_count: WireScatterExtent,
    /// Number of update rows.
    pub update_rows: WireScatterExtent,
    /// Update row width.
    pub update_cols: WireScatterExtent,
    /// Result row count.
    pub result_rows: WireScatterExtent,
    /// Result row width.
    pub result_cols: WireScatterExtent,
    /// Physical ID carrier.
    pub ids_layout: MirScalarLayout,
    /// Physical updates and result carrier.
    pub element_layout: MirScalarLayout,
}

#[cfg(feature = "kir")]
impl From<PlanDim> for WireScatterExtent {
    fn from(value: PlanDim) -> Self {
        match value {
            PlanDim::Literal(n) => Self::Literal(n),
            PlanDim::Runtime => Self::Runtime,
        }
    }
}

#[cfg(feature = "kir")]
impl From<WireScatterExtent> for PlanDim {
    fn from(value: WireScatterExtent) -> Self {
        match value {
            WireScatterExtent::Literal(n) => Self::Literal(n),
            WireScatterExtent::Runtime => Self::Runtime,
        }
    }
}

#[cfg(feature = "kir")]
impl From<ScatterAddPlan> for WireScatterAddFacts {
    fn from(plan: ScatterAddPlan) -> Self {
        Self {
            id_count: plan.id_count.into(),
            update_rows: plan.update_rows.into(),
            update_cols: plan.update_cols.into(),
            result_rows: plan.result_rows.into(),
            result_cols: plan.result_cols.into(),
            ids_layout: plan.ids_layout,
            element_layout: plan.element_layout,
        }
    }
}

impl WireScatterAddFacts {
    pub(crate) fn validate(self) -> Result<(), &'static str> {
        let facts = self;
        if facts.id_count != facts.update_rows || facts.update_cols != facts.result_cols {
            return Err("scatter-add paired extents differ");
        }
        if matches!(facts.result_rows, WireScatterExtent::Literal(0))
            || matches!(facts.result_cols, WireScatterExtent::Literal(0))
        {
            return Err("scatter-add result extents must be positive");
        }
        if facts.ids_layout != MirScalarLayout::U32
            || !matches!(
                facts.element_layout,
                MirScalarLayout::F16
                    | MirScalarLayout::Bf16
                    | MirScalarLayout::F32
                    | MirScalarLayout::F64
            )
        {
            return Err("scatter-add has unsupported element layouts");
        }
        Ok(())
    }
}

#[cfg(feature = "kir")]
impl TryFrom<WireScatterAddFacts> for ScatterAddPlan {
    type Error = &'static str;

    fn try_from(facts: WireScatterAddFacts) -> Result<Self, Self::Error> {
        facts.validate()?;
        Ok(Self {
            id_count: facts.id_count.into(),
            update_rows: facts.update_rows.into(),
            update_cols: facts.update_cols.into(),
            result_rows: facts.result_rows.into(),
            result_cols: facts.result_cols.into(),
            ids_layout: facts.ids_layout,
            element_layout: facts.element_layout,
        })
    }
}
