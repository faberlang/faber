//! TEU3: Rust emit primaries for `@ commune` union fields.
//!
//! Construction prepends the shared field to every variant payload, match arms
//! bind it, and `e.message` reads it by matching every variant.

use super::*;
use radix_codegen_shared::Codegen;
use radix_hir::{
    DefId, HirEnum, HirId, HirItem, HirItemKind, HirModule, HirVariant, HirVariantField,
};
use radix_lexer::{Interner, Span};
use radix_types::{Primitive, Type, TypeTable};

fn span() -> Span {
    Span::new(0, 0)
}

// ── SCR-06: planned `@ commune` enum derive emission ────────────────────────

#[test]
fn planned_row_decides_shared_field_enum_derives() {
    use crate::representation_plan::{
        DeriveEligibility, IndexFidelity, RustDerives, RustRepresentationPlan,
        TypeRepresentationPlan,
    };
    use radix_types::CapabilityReason;

    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let span = span();
    let name = interner.intern("Status");
    let message = interner.intern("message");
    let ok = interner.intern("Ok");
    let number = types.primitive(Primitive::Int);

    let enum_def = DefId(9501);
    let enum_ty = types.intern(Type::Enum(enum_def));
    let hir = HirModule {
        items: vec![HirItem {
            annotations: Vec::new(),
            id: HirId(1),
            def_id: enum_def,
            kind: HirItemKind::Enum(HirEnum {
                name,
                type_params: Vec::new(),
                commune_fields: vec![HirVariantField {
                    name: message,
                    ty: number,
                    span,
                }],
                variants: vec![HirVariant {
                    def_id: DefId(9502),
                    name: ok,
                    fields: Vec::new(),
                    span,
                }],
            }),
            span,
        }],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };

    let row = |partial_eq: bool| TypeRepresentationPlan {
        derives: RustDerives {
            clone: DeriveEligibility::Eligible,
            copy: DeriveEligibility::Ineligible(CapabilityReason::MissingFact),
            partial_eq: if partial_eq {
                DeriveEligibility::Eligible
            } else {
                DeriveEligibility::Ineligible(CapabilityReason::MissingFact)
            },
            eq: DeriveEligibility::Ineligible(CapabilityReason::MissingFact),
            hash: DeriveEligibility::Eligible,
            debug: DeriveEligibility::Eligible,
        },
        const_generics: Vec::new(),
        index_fidelity: IndexFidelity::Unsupported(CapabilityReason::MissingFact),
        generic_bounds: Vec::new(),
    };

    // Proven rows: PartialEq + Hash + Debug render even though the fallback
    // never grants Hash.
    let mut plan = RustRepresentationPlan::default();
    plan.types.insert(enum_ty, row(true));
    let mut codegen = RustCodegen::new_with_types(&hir, &interner, &types);
    codegen.set_representation_plan(plan);
    let code = codegen
        .generate(&hir, &types, &interner)
        .expect("planned enum emit succeeds")
        .code;
    assert!(
        code.contains("#[derive(Clone, PartialEq, Hash)]"),
        "derive line follows the proven plan row, including Hash:\n{code}"
    );
    assert!(
        code.contains("impl ::core::fmt::Debug for Status {")
            && code.contains(
                "Self::Ok { message: __f0 } => write!(f, \"Status.Ok {{ message = {:?} }}\", __f0),"
            ),
        "a discretio variant prints qualified with its declared (commune) fields (D2.8):\n{code}"
    );

    // Refused strict equality: PartialEq drops even though every field is
    // integer (the carrier fallback would grant it).
    let mut plan = RustRepresentationPlan::default();
    plan.types.insert(enum_ty, row(false));
    let mut codegen = RustCodegen::new_with_types(&hir, &interner, &types);
    codegen.set_representation_plan(plan);
    let code = codegen
        .generate(&hir, &types, &interner)
        .expect("planned enum emit succeeds")
        .code;
    assert!(
        code.contains("#[derive(Clone, Hash)]"),
        "an unproven strict-equality row refuses PartialEq for the commune enum:\n{code}"
    );
}

// ── D2.8 (pr3): an all-unit enum prints `Type.Member`, no braces ────────────
