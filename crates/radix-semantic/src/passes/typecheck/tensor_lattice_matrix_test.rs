//! Exhaustive lattice coverage for tensor element-width conversion.
//!
//! A single parameterised test pairs every distinct tensor element type with
//! every target width, verifying that `↠` converts each pair through the scalar
//! conversion rows and that the scalar arrow `↦` refuses every distinct-element
//! same-shape pair by naming the shaped arrows.

use crate::tensor_element_lattice;
use radix_diagnostics::DiagnosticId;

fn compile(source: &str) -> crate::test_support::AnalyzedFixture {
    crate::test_support::analyze_source_la(source)
}

fn rejects_with_id(result: &crate::SemanticResult, id: DiagnosticId) {
    assert!(
        !result.is_ok(),
        "expected failure, got: {:?}",
        result.diagnostics
    );
    assert!(
        result
            .diagnostics
            .iter()
            .any(|diag| diag.is_error() && diag.diagnostic_id == Some(id)),
        "expected diagnostic {id:?} ({}), got: {:?}",
        id.code(),
        result.diagnostics
    );
}

/// Exhaustive `tensor<A> ↠ B` lattice: every distinct element type × every target.
///
/// `↠` applies the scalar `↦` rows to each element, so every numeric pair converts.
/// The scalar arrow refuses every same-shape pair, including identity.
#[test]
fn tensor_element_width_lattice_matrix_typecheck() {
    for from in tensor_element_lattice::SPECS {
        for to in tensor_element_lattice::SPECS {
            let case = format!("{}_to_{}", from.label, to.label);
            let shaped = compile(&tensor_element_lattice::shaped_conversion_source(from, to));
            assert!(shaped.is_ok(), "{case}: {:?}", shaped.diagnostics);
            let scalar = compile(&tensor_element_lattice::conversion_source(from, to));
            rejects_with_id(&scalar, DiagnosticId::MatrixConversionRequiresShapedArrow);
        }
    }
}
