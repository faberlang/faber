//! Shared AIR→MIR context and diagnostic types.
//!
//! Re-lowering lives in `to_mir`.

use radix_lexer::{Interner, Span};
use radix_types::TypeTable;

use radix_air::fusion::FusionTable;
use radix_air::nodes::AirValueId;

pub struct AirToMirContext<'a> {
    pub interner: Option<&'a Interner>,
    pub types: Option<&'a TypeTable>,

    /// Optional fusion metadata from the AIR pass. MIR lowering retains all
    /// operations; device planning decides whether they can be combined.
    pub fusion_table: Option<&'a FusionTable>,
}

impl<'a> AirToMirContext<'a> {
    #[must_use]
    pub fn new() -> Self {
        Self {
            interner: None,
            types: None,
            fusion_table: None,
        }
    }

    #[must_use]
    pub fn with_interner(interner: &'a Interner) -> Self {
        Self {
            interner: Some(interner),
            types: None,
            fusion_table: None,
        }
    }

    #[must_use]
    pub fn with_interner_and_types(interner: &'a Interner, types: &'a TypeTable) -> Self {
        Self {
            interner: Some(interner),
            types: Some(types),
            fusion_table: None,
        }
    }

    #[must_use]
    pub fn with_interner_and_fusion_table(
        interner: &'a Interner,
        fusion_table: &'a FusionTable,
    ) -> Self {
        Self {
            interner: Some(interner),
            types: None,
            fusion_table: Some(fusion_table),
        }
    }
}

impl Default for AirToMirContext<'_> {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AirToMirError {
    pub message: String,
    pub issue: String,
    pub span: Span,
}

impl AirToMirError {
    pub fn unsupported(span: Span, what: impl Into<String>) -> Self {
        Self {
            message: format!("unsupported AIR to MIR lowering: {}", what.into()),
            issue: "air_to_mir_unsupported".to_owned(),
            span,
        }
    }

    /// A feature this crate will never support (language rule, target or ABI
    /// limit, or operator ruling).
    pub fn impossible(span: Span, what: impl Into<String>) -> Self {
        Self::unsupported(span, what)
    }

    /// A valid feature this crate has not implemented yet.
    ///
    /// Carries issue `air_to_mir_unsupported_not_yet` so a designed gap is
    /// distinguishable from [`Self::impossible`].
    pub fn not_yet(span: Span, what: impl Into<String>) -> Self {
        Self {
            message: format!("unsupported AIR to MIR lowering: {}", what.into()),
            issue: "air_to_mir_unsupported_not_yet".to_owned(),
            span,
        }
    }

    #[must_use]
    pub fn missing_value(span: Span, value: AirValueId) -> Self {
        Self {
            message: format!("AIR value v{} is not available for MIR lowering", value.0),
            issue: "air_to_mir_missing_value".to_owned(),
            span,
        }
    }

    /// A gather over AIR's literal id carrier cannot lower to MIR: the MIR
    /// `TensorGather` ids operand is a runtime `tensor<u32, [n]>` (K7c), and
    /// the AIR lane has no tensor-literal form to hand it, so it fails closed
    /// under its own issue identity.
    #[must_use]
    pub fn gather_literal_ids(span: Span) -> Self {
        Self {
            message: "gather lowering to MIR is not supported for AIR literal ids (MIR gather takes a tensor<u32, [n]> ids operand)"
                .to_owned(),
            issue: "air_to_mir_gather_literal_ids".to_owned(),
            span,
        }
    }

    /// `ScatterAdd` is a reverse-AD-only AIR node: MIR has no indexed
    /// scatter-add lowering, so it fails closed under its own issue
    /// identity rather than the generic unsupported issue.
    #[must_use]
    pub fn scatter_add_reverse_only(span: Span) -> Self {
        Self {
            message: "scatter_add lowering to MIR is not supported (AIR reverse-only node)"
                .to_owned(),
            issue: "air_to_mir_scatter_add_reverse_only".to_owned(),
            span,
        }
    }
}
