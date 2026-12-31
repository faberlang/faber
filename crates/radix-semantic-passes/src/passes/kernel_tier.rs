//! Apply the default-tier policy to lowered kernel annotations.
//!
//! The semantic coordinator calls `deny_tiers` immediately after HIR lowering
//! when `PassConfig::deny_kernel_tiers` is set. This module removes normalized
//! `tier` fields; annotation parsing and validity checks live in lowering, and
//! tier interpretation lives in `radix_hir::HirAnnotation::kernel_tier`.
//! Requirement analysis and later HIR/MIR consumers then see the default tier.
//!
//! Input HIR and its interner must belong to the same analysis. Only function
//! and struct-method annotations are changed; bodies, IDs, types, and other
//! fields are retained. The rewrite is idempotent, emits no diagnostics, and
//! performs no file, environment, or process access. It does not validate HIR.

use radix_hir::{HirAnnotation, HirItemKind, HirModule};
use radix_lexer::Interner;

/// Remove all `tier` fields from `nucleum` annotations on functions and methods.
///
/// Supply lowered, canonical annotation names and their owning `interner`.
/// Other annotation families and non-tier fields are preserved in order. An
/// absent tier already means the default; repeated calls have no further effect.
/// Non-function items, including entry annotations, are not inspected. No
/// diagnostics are returned, so callers must establish annotation legality
/// separately rather than using this rewrite as validation.
///
/// # Panics
///
/// Panics if an inspected annotation family or kernel-field name is not a valid
/// symbol in `interner`.
pub fn deny_tiers(hir: &mut HirModule, interner: &Interner) {
    for item in &mut hir.items {
        match &mut item.kind {
            HirItemKind::Function(_) => strip_tier(&mut item.annotations, interner),
            HirItemKind::Struct(strukt) => {
                for method in &mut strukt.methods {
                    strip_tier(&mut method.annotations, interner);
                }
            }
            _ => {}
        }
    }
}

/// Filter by typed family and field identities, not by locale-specific tier values.
fn strip_tier(annotations: &mut [HirAnnotation], interner: &Interner) {
    for annotation in annotations {
        if radix_syntax::AnnotationFamily::from_symbol(annotation.family, interner)
            == Some(radix_syntax::AnnotationFamily::Kernel)
        {
            // Removing the field uses the HIR reader's default without having to
            // manufacture or intern a replacement tier identity.
            annotation.fields.retain(|field| {
                radix_syntax::AnnotationFieldKey::from_symbol(field.name, interner)
                    != Some(radix_syntax::AnnotationFieldKey::Tier)
            });
        }
    }
}
