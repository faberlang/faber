//! Kernel lane coordinates, sequential coordinates, and size reads keep the
//! program's `int` type (ruling 27). The device carrying them in 32 bits is a
//! launch requirement, not a different source type.

use crate::test_support::analyze_source_la;
use crate::{Primitive, TypeId};
use radix_hir::visit::{HirVisitor, walk_expr};
use radix_hir::{DefId, HirExpression, HirExpressionKind};

#[derive(Default)]
struct Uses {
    /// Typed path uses, in visit order.
    typed: Vec<(DefId, TypeId)>,
    /// Coordinate binder definitions from every `apud` clause.
    coordinates: Vec<DefId>,
}

impl HirVisitor for Uses {
    fn visit_expr(&mut self, expr: &HirExpression) {
        if let HirExpressionKind::Itera { coordinates, .. } = &expr.kind {
            self.coordinates
                .extend(coordinates.iter().map(|(def, _)| *def));
        }
        if let HirExpressionKind::Path(def) = expr.kind
            && let Some(ty) = expr.ty
        {
            self.typed.push((def, ty));
        }
        walk_expr(self, expr);
    }
}

/// The type of a coordinate binder as its first typed body use records it.
fn coordinate_types(source: &str) -> Vec<TypeId> {
    let fixture = analyze_source_la(source);
    assert!(fixture.is_ok(), "{:?}", fixture.diagnostics);
    let mut uses = Uses::default();
    uses.visit_program(fixture.hir.as_ref().expect("hir"));
    assert_eq!(uses.coordinates.len(), 2, "two coordinate binders");
    uses.coordinates
        .iter()
        .map(|def| {
            uses.typed
                .iter()
                .find(|(used, _)| used == def)
                .map(|(_, ty)| *ty)
                .unwrap_or_else(|| panic!("coordinate binder {def:?} has a typed body use"))
        })
        .collect()
}

fn assert_all_int(types: &[TypeId], int_ty: TypeId) {
    for ty in types {
        assert_eq!(
            *ty, int_ty,
            "a coordinate binder keeps the program's int type"
        );
    }
}

#[test]
fn a_lane_coordinate_binder_is_int() {
    let source = r"
@ nucleum
functio k<magnitudo H, magnitudo W>(tensor<f32, [H, W]> src, varia tensor<f32, [H, W]> dst) → vacuum {
    itera ex src apud [i, j] filum f sit v {
        dst[[i, j]] ← v
    }
}
";
    let fixture = analyze_source_la(source);
    let int_ty = fixture.types.primitive(Primitive::Numerus);
    assert_all_int(&coordinate_types(source), int_ty);
}

#[test]
fn a_sequential_kernel_coordinate_binder_is_int() {
    let source = r"
@ nucleum
functio k<magnitudo H, magnitudo W>(tensor<f32, [H, W]> src, varia tensor<f32, [H, W]> dst) → vacuum {
    itera ex src apud [i, j] sit v {
        dst[[i, j]] ← v
    }
}
";
    let fixture = analyze_source_la(source);
    let int_ty = fixture.types.primitive(Primitive::Numerus);
    assert_all_int(&coordinate_types(source), int_ty);
}

#[test]
fn a_size_read_in_a_kernel_is_int() {
    let source = r"
@ nucleum
functio k<magnitudo W>(tensor<f32, [W]> src, varia tensor<numerus, [W]> counts) → vacuum {
    itera ex src apud [i] filum f sit v {
        counts[i] ← W
    }
}
";
    let fixture = analyze_source_la(source);
    assert!(fixture.is_ok(), "{:?}", fixture.diagnostics);
    let int_ty = fixture.types.primitive(Primitive::Numerus);
    let size_param = fixture
        .hir
        .as_ref()
        .expect("hir")
        .items
        .iter()
        .find_map(|item| match &item.kind {
            radix_hir::HirItemKind::Function(function) => function
                .type_params
                .iter()
                .find(|param| param.kind == radix_syntax::GenericParamKind::Magnitudo)
                .map(|param| param.def_id),
            _ => None,
        })
        .expect("the kernel declares a size parameter");
    let mut uses = Uses::default();
    uses.visit_program(fixture.hir.as_ref().expect("hir"));
    let size_reads: Vec<_> = uses
        .typed
        .iter()
        .filter(|(def, _)| *def == size_param)
        .collect();
    assert_eq!(size_reads.len(), 1, "the body reads the one size parameter");
    assert_eq!(
        size_reads[0].1, int_ty,
        "a size read keeps the program's int type"
    );
}
