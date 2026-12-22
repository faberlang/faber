#![cfg(feature = "private-tests")]
//! Regression coverage for typecheck-level `↦` conversion and `↤` assignment.
//!
//! These tests lock the conversion matrix and conversion-directed assignment
//! contracts without depending on codegen emission.

use crate::passes::typecheck::test_support;
use radix_diagnostics::DiagnosticId;

#[test]
fn regex_literal_pattern_has_no_length_cap() {
    // The conversion is the one place a pattern is compiled; there is no
    // check-time length policy on the literal.
    let pattern = "a".repeat(1100);
    let source = format!(r#"incipit {{ sit _ r ← "{pattern}" ↦ regex }}"#);
    test_support::assert_accepts_la(&source);
}

#[test]
fn numeric_truthiness_conversion_rejects_recovery_slot() {
    for source in ["0 ↦ bivalens ⊥ verum", "0.0 ↦ bivalens ⊥ verum"] {
        test_support::assert_rejects_with_id_la(
            &format!("incipit {{ sit _ b ← {source} }}"),
            radix_diagnostics::DiagnosticId::BoolRecoveryUnsupported,
        );
    }
}

/// Q-B4: a text or ASCII word parse is fallible, so an inline ⊥ default is legal even though numeric truthiness has nothing to recover.
#[test]
fn text_truthiness_conversion_accepts_recovery_slot() {
    for source in ["\"salve\" ↦ bivalens ⊥ falsum", "'no' ↦ bivalens ⊥ falsum"] {
        test_support::assert_accepts_la(&format!("incipit {{ sit _ b ← {source} }}"));
    }
}

enum MatrixExpect {
    Accepts,
    RejectsId(DiagnosticId),
}

struct ConversionMatrixCase {
    name: &'static str,
    source: &'static str,
    expect: MatrixExpect,
}

fn primitive_conversion_matrix_cases() -> &'static [ConversionMatrixCase] {
    &[
        ConversionMatrixCase {
            name: "numerus_to_fractus",
            source: "incipit { sit _ f ← 42 ↦ fractus }",
            expect: MatrixExpect::Accepts,
        },
        ConversionMatrixCase {
            name: "numerus_to_bivalens",
            source: "incipit { sit _ b ← 42 ↦ bivalens }",
            expect: MatrixExpect::Accepts,
        },
        ConversionMatrixCase {
            name: "numerus_to_textus",
            source: "incipit { sit _ s ← 42 ↦ textus }",
            expect: MatrixExpect::Accepts,
        },
        ConversionMatrixCase {
            name: "fractus_to_numerus",
            source: "incipit { sit _ n ← 1.5 ↦ signatus via trunc }",
            expect: MatrixExpect::Accepts,
        },
        ConversionMatrixCase {
            name: "fractus_to_bivalens",
            source: "incipit { sit _ b ← 1.5 ↦ bivalens }",
            expect: MatrixExpect::Accepts,
        },
        ConversionMatrixCase {
            name: "fractus_to_textus",
            source: "incipit { sit _ s ← 1.5 ↦ textus }",
            expect: MatrixExpect::Accepts,
        },
        ConversionMatrixCase {
            name: "bivalens_to_numerus",
            source: "incipit { sit _ n ← verum ↦ signatus }",
            expect: MatrixExpect::Accepts,
        },
        ConversionMatrixCase {
            name: "bivalens_to_fractus",
            source: "incipit { sit _ f ← verum ↦ fractus }",
            expect: MatrixExpect::Accepts,
        },
        ConversionMatrixCase {
            name: "bivalens_to_textus",
            source: "incipit { sit _ s ← verum ↦ textus }",
            expect: MatrixExpect::Accepts,
        },
        ConversionMatrixCase {
            name: "textus_to_numerus",
            source: r#"incipit { sit _ n ← "42" ↦ signatus }"#,
            expect: MatrixExpect::Accepts,
        },
        ConversionMatrixCase {
            name: "textus_to_fractus",
            source: r#"incipit { sit _ f ← "1.5" ↦ fractus }"#,
            expect: MatrixExpect::Accepts,
        },
        ConversionMatrixCase {
            name: "textus_to_bivalens",
            source: r#"incipit { sit _ b ← "hi" ↦ bivalens }"#,
            expect: MatrixExpect::Accepts,
        },
        ConversionMatrixCase {
            name: "ascii_to_bivalens",
            source: "incipit { sit _ b ← 'hi' ↦ bivalens }",
            expect: MatrixExpect::Accepts,
        },
        ConversionMatrixCase {
            name: "ascii_to_textus",
            source: "incipit { sit _ s ← 'hi' ↦ textus }",
            expect: MatrixExpect::Accepts,
        },
        ConversionMatrixCase {
            name: "numerus_to_octeti",
            source: "incipit { sit _ b ← 42 ↦ lista<b8> }",
            expect: MatrixExpect::RejectsId(DiagnosticId::NumericToBytesUnspecified),
        },
        ConversionMatrixCase {
            name: "octeti_to_numerus",
            source: "incipit { sit _ n ← |00| ↦ signatus }",
            expect: MatrixExpect::RejectsId(DiagnosticId::BytesToIntUnspecified),
        },
        ConversionMatrixCase {
            name: "octeti_to_bivalens",
            source: "incipit { sit _ b ← |00| ↦ bivalens }",
            expect: MatrixExpect::RejectsId(DiagnosticId::BytesToBoolUnsupported),
        },
        ConversionMatrixCase {
            name: "non_text_to_regex",
            source: "incipit { sit _ r ← 42 ↦ regex }",
            expect: MatrixExpect::RejectsId(DiagnosticId::RegexOperandUnsupported),
        },
        ConversionMatrixCase {
            name: "instans_widen_to_millis",
            source: "functio widen(instans t) → instans<ms> { redde t ↦ instans<ms> }",
            expect: MatrixExpect::Accepts,
        },
        ConversionMatrixCase {
            name: "instans_narrow_to_seconds",
            source: "functio narrow(instans<ns> t) → instans { redde t ↦ instans }",
            expect: MatrixExpect::Accepts,
        },
        ConversionMatrixCase {
            name: "valor_to_instans",
            source: r#"incipit { sit valor v ← "1979-05-27T07:32:00Z" sit instans t ← v ↦ instans }"#,
            expect: MatrixExpect::Accepts,
        },
        ConversionMatrixCase {
            name: "valor_to_instans_offset",
            source: r#"incipit { sit valor v ← "1979-05-27T07:32:00-04:00" sit instans t ← v ↦ instans }"#,
            expect: MatrixExpect::Accepts,
        },
        ConversionMatrixCase {
            name: "instans_to_textus",
            source: "functio wire(instans t) → textus { redde t ↦ textus }",
            expect: MatrixExpect::Accepts,
        },
        ConversionMatrixCase {
            name: "valor_to_numerus",
            source: r"incipit { sit valor v ← 42 sit signatus n ← v ↦ signatus }",
            expect: MatrixExpect::Accepts,
        },
        ConversionMatrixCase {
            name: "valor_to_fractus_widen",
            source: r"incipit { sit valor v ← 7 sit fractus f ← v ↦ fractus }",
            expect: MatrixExpect::Accepts,
        },
        ConversionMatrixCase {
            name: "valor_to_textus_instans_wire",
            source: r#"incipit { sit valor v ← "1979-05-27T07:32:00Z" sit textus s ← v ↦ textus }"#,
            expect: MatrixExpect::Accepts,
        },
        ConversionMatrixCase {
            name: "valor_to_bivalens",
            source: r"incipit { sit valor v ← verum sit bivalens b ← v ↦ bivalens }",
            expect: MatrixExpect::Accepts,
        },
        ConversionMatrixCase {
            name: "valor_to_ascii",
            source: r"incipit { sit valor v ← 'ok' sit ascii a ← v ↦ ascii }",
            expect: MatrixExpect::Accepts,
        },
        ConversionMatrixCase {
            name: "valor_to_numerus_recovery",
            source: r#"incipit { sit valor v ← "x" sit signatus n ← v ↦ signatus ⊥ 0 }"#,
            expect: MatrixExpect::Accepts,
        },
        ConversionMatrixCase {
            name: "valor_to_lista",
            source: r"incipit { sit valor v ← [1, 2, 3] sit lista<signatus> xs ← v ↦ lista<signatus> }",
            expect: MatrixExpect::Accepts,
        },
        ConversionMatrixCase {
            name: "valor_to_tabula",
            source: r#"incipit { sit valor v ← { "a": 1 } ↦ valor sit tabula<textus, signatus> m ← v ↦ tabula<textus, signatus> }"#,
            expect: MatrixExpect::Accepts,
        },
        ConversionMatrixCase {
            name: "lista_to_valor",
            source: r"incipit { sit lista<signatus> xs ← [1, 2] sit valor v ← xs ↦ valor }",
            expect: MatrixExpect::Accepts,
        },
        ConversionMatrixCase {
            name: "tensor_to_valor_compose",
            source: r"incipit { sit tensor<signatus, [2]> t ← [1, 2] ↦ tensor<signatus, [2]> sit valor v ← t ↦ valor }",
            expect: MatrixExpect::Accepts,
        },
        ConversionMatrixCase {
            name: "valor_verte_numerus",
            source: r"incipit { sit valor v ← 42 sit signatus n ← v ∷ signatus }",
            expect: MatrixExpect::RejectsId(DiagnosticId::ValorVerteUnsupported),
        },
        ConversionMatrixCase {
            name: "valor_verte_tabula",
            source: r#"incipit { sit valor v ← { "a": 1 } ↦ valor sit _ m ← v ∷ tabula<textus, signatus> }"#,
            expect: MatrixExpect::RejectsId(DiagnosticId::ValorVerteUnsupported),
        },
        ConversionMatrixCase {
            name: "valor_to_cursor",
            source: r"incipit { sit valor v ← [1] sit _ c ← v ↦ cursor<signatus> }",
            expect: MatrixExpect::RejectsId(DiagnosticId::ValorToCursorBoundary),
        },
        ConversionMatrixCase {
            name: "valor_to_promissum",
            source: r"incipit { sit valor v ← 1 sit _ p ← v ↦ fiet<signatus> }",
            expect: MatrixExpect::RejectsId(DiagnosticId::ValorToPromiseBoundary),
        },
        ConversionMatrixCase {
            name: "valor_to_regex",
            source: r#"incipit { sit valor v ← "x" sit _ r ← v ↦ regex }"#,
            expect: MatrixExpect::RejectsId(DiagnosticId::ValorToRegexUnsupported),
        },
        ConversionMatrixCase {
            name: "promissum_to_valor",
            source: r"functio box(fiet<signatus> p) → valor { redde p ↦ valor }",
            expect: MatrixExpect::RejectsId(DiagnosticId::PromiseToValorBoundary),
        },
        ConversionMatrixCase {
            name: "cursor_to_valor",
            source: r"functio box(cursor<signatus> c) → valor { redde c ↦ valor }",
            expect: MatrixExpect::RejectsId(DiagnosticId::CursorToValorBoundary),
        },
    ]
}

#[test]
fn primitive_conversion_matrix_typecheck() {
    for case in primitive_conversion_matrix_cases() {
        let result = test_support::compile_and_get_result_la(case.source);
        match case.expect {
            MatrixExpect::Accepts => {
                assert!(result.is_ok(), "{}: {:?}", case.name, result.diagnostics);
            }
            MatrixExpect::RejectsId(id) => {
                assert!(!result.is_ok(), "{}: {:?}", case.name, result.diagnostics);
                assert!(
                    result
                        .diagnostics
                        .iter()
                        .any(|diag| diag.is_error() && diag.diagnostic_id == Some(id)),
                    "{}: expected diagnostic {id:?}, got: {:?}",
                    case.name,
                    result.diagnostics
                );
            }
        }
    }
}

struct CollectionMatrixCase {
    name: &'static str,
    source: &'static str,
    expect: MatrixExpect,
}

fn collection_conversion_matrix_cases() -> &'static [CollectionMatrixCase] {
    &[
        CollectionMatrixCase {
            name: "lista_to_copia",
            source: "incipit { sit _ s ← [1, 2] ↦ copia<signatus> }",
            expect: MatrixExpect::Accepts,
        },
        CollectionMatrixCase {
            name: "copia_to_lista",
            source: "incipit {\n  sit copia<signatus> s ← [1, 2] ↦ copia<signatus>\n  sit _ xs ← s ↦ lista<signatus>\n}",
            expect: MatrixExpect::Accepts,
        },
        CollectionMatrixCase {
            name: "tensor_to_lista",
            source: "incipit {\n  sit tensor<signatus, []> t ← vacua\n  sit _ xs ← t ↦ lista<signatus>\n}",
            expect: MatrixExpect::Accepts,
        },
        CollectionMatrixCase {
            name: "lista_to_tensor",
            source: "incipit { sit _ t ← [1, 2, 3] ↦ tensor<signatus, [3]> }",
            expect: MatrixExpect::Accepts,
        },
        CollectionMatrixCase {
            name: "cursor_to_lista",
            source: "incipit { sit _ xs ← [1, 2] ↦ cursor<signatus> ↦ lista<signatus> }",
            expect: MatrixExpect::Accepts,
        },
        CollectionMatrixCase {
            name: "lista_to_cursor",
            source: "incipit { sit _ c ← [1, 2] ↦ cursor<signatus> }",
            expect: MatrixExpect::Accepts,
        },
        CollectionMatrixCase {
            name: "tabula_to_lista_keys",
            source: r#"incipit {
  sit tabula<textus, signatus> m ← { "a": 1 }
  sit _ ks ← m ↦ lista<textus>
}"#,
            expect: MatrixExpect::Accepts,
        },
        CollectionMatrixCase {
            name: "tabula_to_lista_values",
            source: r#"incipit {
  sit tabula<textus, signatus> m ← { "a": 1 }
  sit _ vs ← m ↦ lista<signatus>
}"#,
            expect: MatrixExpect::Accepts,
        },
        CollectionMatrixCase {
            name: "lista_to_tabula",
            source: "incipit { sit _ m ← [1] ↦ tabula<textus, signatus> }",
            expect: MatrixExpect::RejectsId(DiagnosticId::ListToMapUnsupported),
        },
        CollectionMatrixCase {
            name: "sync_to_promissum",
            source: "incipit { sit _ p ← 1 ↦ fiet<signatus> }",
            expect: MatrixExpect::RejectsId(DiagnosticId::PromiseTargetBoundary),
        },
        CollectionMatrixCase {
            name: "promissum_to_sync",
            source: r"functio takesPromissum(fiet<signatus> p) → signatus {
  sit _ n ← p ↦ signatus
  redde n
}",
            expect: MatrixExpect::RejectsId(DiagnosticId::PromiseSourceBoundary),
        },
        CollectionMatrixCase {
            name: "copia_to_tabula",
            source: "incipit {\n  sit copia<signatus> s ← [1] ↦ copia<signatus>\n  sit _ m ← s ↦ tabula<textus, signatus>\n}",
            expect: MatrixExpect::RejectsId(DiagnosticId::CrossCollectionUnsupported),
        },
        CollectionMatrixCase {
            name: "tabula_to_copia",
            source: r#"incipit {
  sit tabula<textus, signatus> m ← { "a": 1 }
  sit _ s ← m ↦ copia<signatus>
}"#,
            expect: MatrixExpect::RejectsId(DiagnosticId::CrossCollectionUnsupported),
        },
        CollectionMatrixCase {
            name: "tensor_to_copia",
            source: "incipit {\n  sit tensor<signatus, []> t ← vacua\n  sit _ s ← t ↦ copia<signatus>\n}",
            expect: MatrixExpect::RejectsId(DiagnosticId::CrossCollectionUnsupported),
        },
    ]
}

struct TensorMatrixCase {
    name: &'static str,
    source: &'static str,
    expect: MatrixExpect,
}

fn tensor_conversion_matrix_cases() -> &'static [TensorMatrixCase] {
    &[
        TensorMatrixCase {
            name: "lista_to_tensor",
            source: "incipit { sit _ t ← [1, 2, 3] ↦ tensor<signatus, [3]> }",
            expect: MatrixExpect::Accepts,
        },
        TensorMatrixCase {
            name: "tensor_to_lista",
            source: "incipit {\n  sit tensor<signatus, []> t ← vacua\n  sit _ xs ← t ↦ lista<signatus>\n}",
            expect: MatrixExpect::Accepts,
        },
        TensorMatrixCase {
            name: "tensor_numerus_to_fractus",
            source: "incipit {\n  sit tensor<signatus, []> a ← vacua\n  sit _ b ← a ↠ fractus\n}",
            expect: MatrixExpect::Accepts,
        },
        TensorMatrixCase {
            name: "tensor_fractus_to_numerus",
            source: "incipit {\n  sit tensor<fractus, []> b ← vacua\n  sit _ a ← b ↠ signatus via trunc\n}",
            expect: MatrixExpect::Accepts,
        },
        // Element-width lattice pairs: see `tensor_element_width_lattice_matrix_typecheck` (100 cells).
        TensorMatrixCase {
            name: "tensor_sized_to_scalar_rejects",
            source: "incipit {\n  sit tensor<i32, []> t ← vacua\n  sit _ n ← t ↦ i32\n}",
            expect: MatrixExpect::RejectsId(DiagnosticId::TensorToScalarUnsupported),
        },
        TensorMatrixCase {
            name: "tensor_to_scalar",
            source: "incipit {\n  sit tensor<signatus, []> t ← vacua\n  sit _ n ← t ↦ signatus\n}",
            expect: MatrixExpect::RejectsId(DiagnosticId::TensorToScalarUnsupported),
        },
        TensorMatrixCase {
            name: "scalar_to_tensor",
            source: "incipit { sit _ t ← 1 ↦ tensor<signatus, []> }",
            expect: MatrixExpect::RejectsId(DiagnosticId::ScalarToTensorUnsupported),
        },
    ]
}

#[test]
fn tensor_conversion_matrix_typecheck() {
    for case in tensor_conversion_matrix_cases() {
        let result = test_support::compile_and_get_result_la(case.source);
        match case.expect {
            MatrixExpect::Accepts => {
                assert!(result.is_ok(), "{}: {:?}", case.name, result.diagnostics);
            }
            MatrixExpect::RejectsId(id) => {
                assert!(!result.is_ok(), "{}: {:?}", case.name, result.diagnostics);
                assert!(
                    result
                        .diagnostics
                        .iter()
                        .any(|diag| diag.is_error() && diag.diagnostic_id == Some(id)),
                    "{}: expected diagnostic {id:?}, got: {:?}",
                    case.name,
                    result.diagnostics
                );
            }
        }
    }
}

#[test]
fn collection_conversion_matrix_typecheck() {
    for case in collection_conversion_matrix_cases() {
        let result = test_support::compile_and_get_result_la(case.source);
        match case.expect {
            MatrixExpect::Accepts => {
                assert!(result.is_ok(), "{}: {:?}", case.name, result.diagnostics);
            }
            MatrixExpect::RejectsId(id) => {
                assert!(!result.is_ok(), "{}: {:?}", case.name, result.diagnostics);
                assert!(
                    result
                        .diagnostics
                        .iter()
                        .any(|diag| diag.is_error() && diag.diagnostic_id == Some(id)),
                    "{}: expected diagnostic {id:?}, got: {:?}",
                    case.name,
                    result.diagnostics
                );
            }
        }
    }
}

// ---- GSF-2: declared symbolic tensor-target pins ----

// ---- `sermo ↦ T` materialization conversion ----

// Conversion-directed assignment (`↤`)

#[test]
fn conversion_registry_duplicate_conflict_reports_dual_spans() {
    use crate::scope::{ConversionPair, ConversionRowConflict};
    use radix_lexer::Span;
    use radix_types::TypeId;

    let error = super::convert::conversion_registry_conflict_error(
        ConversionPair::new(TypeId(3), TypeId(9)),
        ConversionRowConflict::Duplicate {
            first_span: Span::new(4, 8),
            second_span: Span::new(40, 44),
        },
    );
    assert_eq!(
        error.diagnostic_id,
        Some(radix_diagnostics::DiagnosticId::ConversionRegistryDuplicatePair)
    );
    assert_eq!(error.span, Span::new(4, 44));
    assert!(error.args.iter().any(|arg| arg.name == "first_span"));
    assert!(error.args.iter().any(|arg| arg.name == "second_span"));
}

#[test]
fn conversion_registry_builtin_shadow_conflict_reports_dual_spans() {
    use crate::scope::{ConversionPair, ConversionRowConflict};
    use radix_lexer::Span;
    use radix_types::TypeId;

    let error = super::convert::conversion_registry_conflict_error(
        ConversionPair::new(TypeId(3), TypeId(9)),
        ConversionRowConflict::BuiltinShadow {
            builtin_span: Span::new(0, 0),
            user_span: Span::new(50, 54),
        },
    );
    assert_eq!(
        error.diagnostic_id,
        Some(radix_diagnostics::DiagnosticId::ConversionRegistryBuiltinShadow)
    );
    assert_eq!(error.span, Span::new(0, 54));
    assert!(error.args.iter().any(|arg| arg.name == "first_span"));
    assert!(error.args.iter().any(|arg| arg.name == "second_span"));
}

// =============================================================================
// CTR-02: registered-row failure-channel composition
// =============================================================================
//
// The full `analyze_source_la` pipeline builds its own resolver with no enrolled
// rows (standalone-function enrollment lands with CTR-04), so the
// registry-backed contract below is proven by driving `TypeChecker` directly
// against a hand-seeded coherence registry. Under test (delivery CTR-02):
//
// - a row whose conversion function declares `⇥ E` composes that declared
//   channel through the function/use-site channel for explicit `↦` and
//   failable-call propagation;
// - inline `⊥` default stays target-typed, never channel-typed;
// - lookup is direct only: rows `A → B` and `B → C` never admit `A → C`;
// - local `fac/cape`, `iace` (hence `requirit`, which lowers to
//   `si non (cond) { iace err }`), and `↤` never consult the failable-call
//   seam, and a channel mismatch retains the SEM010-shaped
//   `failable_call_conversion_absent` diagnostic.

use super::TypeChecker;
use crate::scope::ConversionPair;
use crate::{FuncSig, ParamType, Primitive, Resolver, SemanticParamMode, TypeId, TypeTable};
use radix_hir::{DefId, HirConversionTarget, HirExpression, HirExpressionKind, HirId, HirLiteral};
use radix_lexer::{Interner, Span, Symbol};
use radix_target::Target;

/// Direct-checker harness with a hand-seeded coherence registry.
struct RowHarness {
    resolver: Resolver,
    types: TypeTable,
    interner: Interner,
}

impl RowHarness {
    fn new() -> Self {
        Self {
            resolver: Resolver::new(),
            types: TypeTable::new(),
            interner: Interner::new(),
        }
    }

    fn enroll_user(&mut self, source: TypeId, destination: TypeId, fn_id: DefId) {
        self.resolver
            .register_user_conversion(
                ConversionPair::new(source, destination),
                fn_id,
                Span::new(1, 2),
            )
            .expect("unique row enrollment");
    }

    fn checker(&mut self) -> TypeChecker<'_> {
        TypeChecker::new(
            &self.resolver,
            &mut self.types,
            Some(&self.interner),
            Target::HirRust,
        )
    }

    fn total_sig(&mut self) -> FuncSig {
        FuncSig {
            type_params: Vec::new(),
            params: Vec::new(),
            ret: self.types.primitive(Primitive::Void),
            err: None,
            is_async: false,
            is_generator: false,
            is_capturing: false,
            is_pure: false,
            is_readonly: false,
            is_static: false,
        }
    }

    fn conversion_fn_sig(&mut self, err: Option<TypeId>) -> FuncSig {
        FuncSig {
            type_params: Vec::new(),
            params: vec![ParamType {
                ty: self.types.primitive(Primitive::Void),
                mode: SemanticParamMode::Owned,
                optional: false,
                sponte: false,
            }],
            ret: self.types.primitive(Primitive::Void),
            err,
            is_async: false,
            is_generator: false,
            is_capturing: false,
            is_pure: false,
            is_readonly: false,
            is_static: false,
        }
    }
}

fn text_literal_expr(id: u32) -> HirExpression {
    HirExpression {
        id: HirId(id),
        kind: HirExpressionKind::Literal(HirLiteral::String(Symbol(7))),
        ty: None,
        span: crate::test_support::test_span(),
    }
}

fn int_literal_expr(id: u32, value: u64) -> HirExpression {
    HirExpression {
        id: HirId(id),
        kind: HirExpressionKind::Literal(HirLiteral::Int(value)),
        ty: None,
        span: crate::test_support::test_span(),
    }
}

fn bool_literal_expr(id: u32, value: bool) -> HirExpression {
    HirExpression {
        id: HirId(id),
        kind: HirExpressionKind::Literal(HirLiteral::Bool(value)),
        ty: None,
        span: crate::test_support::test_span(),
    }
}

fn has_id(checker: &TypeChecker<'_>, id: DiagnosticId) -> bool {
    checker
        .errors
        .iter()
        .any(|diag| diag.is_error() && diag.diagnostic_id == Some(id))
}

#[test]
fn failable_call_propagation_composes_declared_row_channel() {
    // A failable call throwing `textus` into a `⇥ numerus` function is
    // admitted by the direct row `textus → numerus` whose conversion function
    // declares `⇥ numerus` — the declared channel is assignable to the
    // use-site channel, and the row `DefId` is recorded as the conversion.
    let mut h = RowHarness::new();
    let text = h.types.primitive(Primitive::String);
    let number = h.types.primitive(Primitive::Int);
    let row_fn = DefId(2100);
    h.enroll_user(text, number, row_fn);
    let row_sig = h.conversion_fn_sig(Some(number));
    let call_sig = h.total_sig();
    let call_sig = FuncSig {
        err: Some(text),
        ..call_sig
    };

    let mut checker = h.checker();
    checker.callables.functions.insert(row_fn, row_sig);
    checker.body.error_sink = Some(super::ErrorSink::Function(number));

    let admitted = checker.reject_failable_call(&call_sig, crate::test_support::test_span());
    assert!(!admitted, "registered row admits the failable call");
    assert_eq!(checker.expr_handoff.pending_conversion, Some(row_fn));
    assert!(
        checker.errors.is_empty(),
        "no diagnostics expected: {:?}",
        checker.errors
    );
}

#[test]
fn failable_call_propagation_rejects_declared_channel_mismatch() {
    // The row's declared `⇥ bivalens` is not assignable to the use-site
    // `⇥ numerus` channel: the mismatch retains the SEM010-shaped
    // `failable_call_conversion_absent` diagnostic with the declared channel
    // as `source` and the use-site channel as `destination`.
    let mut h = RowHarness::new();
    let text = h.types.primitive(Primitive::String);
    let number = h.types.primitive(Primitive::Int);
    let bivalens = h.types.primitive(Primitive::Bool);
    let row_fn = DefId(2101);
    h.enroll_user(text, number, row_fn);
    let row_sig = h.conversion_fn_sig(Some(bivalens));
    let mut call_sig = h.total_sig();
    call_sig.err = Some(text);

    let mut checker = h.checker();
    checker.callables.functions.insert(row_fn, row_sig);
    checker.body.error_sink = Some(super::ErrorSink::Function(number));

    let admitted = checker.reject_failable_call(&call_sig, crate::test_support::test_span());
    assert!(!admitted);
    assert_eq!(
        checker.expr_handoff.pending_conversion, None,
        "a channel mismatch must not select the row"
    );
    let err = checker
        .errors
        .iter()
        .find(|diag| {
            diag.diagnostic_id
                == Some(radix_diagnostics::DiagnosticId::FailableCallConversionAbsent)
        })
        .expect("SEM010-shaped conversion-absent diagnostic");
    assert!(
        err.args
            .iter()
            .any(|arg| arg.name == "source" && arg.value == "bivalens")
    );
    assert!(
        err.args
            .iter()
            .any(|arg| arg.name == "destination" && arg.value == "signatus")
    );
}

#[test]
fn failable_call_propagation_requires_direct_row_only() {
    // Rows `textus → numerus` and `numerus → fractus` exist, but the call
    // throws `textus` into a `⇥ fractus` channel: direct-only lookup means
    // `textus → fractus` is a miss and the SEM010-shaped diagnostic fires.
    let mut h = RowHarness::new();
    let text = h.types.primitive(Primitive::String);
    let number = h.types.primitive(Primitive::Int);
    let float = h.types.primitive(Primitive::Float);
    h.enroll_user(text, number, DefId(2102));
    h.enroll_user(number, float, DefId(2103));
    let mut call_sig = h.total_sig();
    call_sig.err = Some(text);

    let mut checker = h.checker();
    checker.body.error_sink = Some(super::ErrorSink::Function(float));

    let admitted = checker.reject_failable_call(&call_sig, crate::test_support::test_span());
    assert!(!admitted);
    assert_eq!(checker.expr_handoff.pending_conversion, None);
    let err = checker
        .errors
        .iter()
        .find(|diag| {
            diag.diagnostic_id
                == Some(radix_diagnostics::DiagnosticId::FailableCallConversionAbsent)
        })
        .expect("SEM010-shaped conversion-absent diagnostic");
    assert!(
        err.args
            .iter()
            .any(|arg| arg.name == "source" && arg.value == "textus")
    );
    assert!(
        err.args
            .iter()
            .any(|arg| arg.name == "destination" && arg.value == "fractus")
    );
}

#[test]
fn local_handler_keeps_original_error_with_registered_row_present() {
    // A `fac/cape` local handler typed as the source error admits the call
    // directly; the registered row for `textus → numerus` with a declared
    // channel is never consulted.
    let mut h = RowHarness::new();
    let text = h.types.primitive(Primitive::String);
    let number = h.types.primitive(Primitive::Int);
    let bivalens = h.types.primitive(Primitive::Bool);
    let row_fn = DefId(2104);
    h.enroll_user(text, number, row_fn);
    let row_sig = h.conversion_fn_sig(Some(bivalens));
    let mut call_sig = h.total_sig();
    call_sig.err = Some(text);

    let mut checker = h.checker();
    checker.callables.functions.insert(row_fn, row_sig);
    checker.body.error_sink = Some(super::ErrorSink::Local(text));

    let admitted = checker.reject_failable_call(&call_sig, crate::test_support::test_span());
    assert!(!admitted, "local handler admits the call");
    assert_eq!(
        checker.expr_handoff.pending_conversion, None,
        "the local handler must not select the registry row"
    );
    assert!(
        checker.errors.is_empty(),
        "original-error handler type needs no conversion: {:?}",
        checker.errors
    );
}

#[test]
fn local_handler_mismatch_keeps_handler_issue_not_registry_seam() {
    // A mismatched local handler reports the handler issue; the registered
    // row for `textus → numerus` does not turn the mismatch into a
    // failable-call conversion lookup.
    let mut h = RowHarness::new();
    let text = h.types.primitive(Primitive::String);
    let number = h.types.primitive(Primitive::Int);
    let bivalens = h.types.primitive(Primitive::Bool);
    let row_fn = DefId(2105);
    h.enroll_user(text, number, row_fn);
    let row_sig = h.conversion_fn_sig(Some(bivalens));
    let mut call_sig = h.total_sig();
    call_sig.err = Some(text);

    let mut checker = h.checker();
    checker.callables.functions.insert(row_fn, row_sig);
    checker.body.error_sink = Some(super::ErrorSink::Local(number));

    let admitted = checker.reject_failable_call(&call_sig, crate::test_support::test_span());
    assert!(!admitted);
    assert_eq!(checker.expr_handoff.pending_conversion, None);
    assert!(has_id(
        &checker,
        DiagnosticId::FailableCallHandlerErrorTypeMismatch
    ));
    assert!(
        !has_id(&checker, DiagnosticId::FailableCallConversionAbsent),
        "the local sink must not consult the failable-call seam"
    );
}

#[test]
fn raise_throw_never_consults_registry_seam() {
    // `iace` (and `requirit`, which lowers to `si non (cond) { iace err }`)
    // throws the payload straight into the channel: with a registered row
    // `textus → numerus` present, throwing a `textus` value into a
    // `⇥ numerus` channel still reports `iace_value_type_mismatch`, never
    // `failable_call_conversion_absent`.
    let mut h = RowHarness::new();
    let text = h.types.primitive(Primitive::String);
    let number = h.types.primitive(Primitive::Int);
    let bivalens = h.types.primitive(Primitive::Bool);
    let row_fn = DefId(2106);
    h.enroll_user(text, number, row_fn);
    let row_sig = h.conversion_fn_sig(Some(bivalens));

    let mut checker = h.checker();
    checker.callables.functions.insert(row_fn, row_sig);
    checker.body.error_sink = Some(super::ErrorSink::Function(number));

    let thrown = text_literal_expr(1);
    let mut throw_expr = HirExpression {
        id: HirId(2),
        kind: HirExpressionKind::Throw(Box::new(thrown)),
        ty: None,
        span: crate::test_support::test_span(),
    };
    let result = checker.check_expr(&mut throw_expr);
    assert_eq!(result, checker.vacuum_type());
    assert!(has_id(&checker, DiagnosticId::ThrowValueTypeMismatch));
    assert!(
        !has_id(&checker, DiagnosticId::FailableCallConversionAbsent),
        "iace must not use the failable-call seam: {:?}",
        checker.errors
    );
}

#[test]
fn bare_arrow_through_registered_row_composes_declared_channel() {
    // A bare `textus ↦ numerus` through the row admits the pair and composes
    // the row's declared `⇥ bivalens` against the use-site `⇥ numerus`
    // channel: the mismatch retains the SEM010 shape.
    let mut h = RowHarness::new();
    let text = h.types.primitive(Primitive::String);
    let number = h.types.primitive(Primitive::Int);
    let bivalens = h.types.primitive(Primitive::Bool);
    let row_fn = DefId(2107);
    h.enroll_user(text, number, row_fn);
    let row_sig = h.conversion_fn_sig(Some(bivalens));

    let mut checker = h.checker();
    checker.callables.functions.insert(row_fn, row_sig);
    checker.body.error_sink = Some(super::ErrorSink::Function(number));

    let mut source = text_literal_expr(1);
    let mut target = HirConversionTarget::Type(number);
    let result = checker.check_conversion(
        &mut source,
        &mut target,
        &[],
        None,
        &mut None,
        crate::test_support::test_span(),
    );
    assert_eq!(result, number);
    let err = checker
        .errors
        .iter()
        .find(|diag| {
            diag.diagnostic_id
                == Some(radix_diagnostics::DiagnosticId::FailableCallConversionAbsent)
        })
        .expect("SEM010-shaped conversion-absent diagnostic");
    assert!(
        err.args
            .iter()
            .any(|arg| arg.name == "source" && arg.value == "bivalens")
    );
    assert!(
        err.args
            .iter()
            .any(|arg| arg.name == "destination" && arg.value == "signatus")
    );
}

#[test]
fn bare_arrow_through_registered_row_accepts_assignable_declared_channel() {
    // The same bare conversion is admitted without diagnostics when the
    // declared channel (`⇥ numerus`) is assignable to the use-site channel.
    let mut h = RowHarness::new();
    let text = h.types.primitive(Primitive::String);
    let number = h.types.primitive(Primitive::Int);
    let row_fn = DefId(2108);
    h.enroll_user(text, number, row_fn);
    let row_sig = h.conversion_fn_sig(Some(number));

    let mut checker = h.checker();
    checker.callables.functions.insert(row_fn, row_sig);
    checker.body.error_sink = Some(super::ErrorSink::Function(number));

    let mut source = text_literal_expr(1);
    let mut target = HirConversionTarget::Type(number);
    let result = checker.check_conversion(
        &mut source,
        &mut target,
        &[],
        None,
        &mut None,
        crate::test_support::test_span(),
    );
    assert_eq!(result, number);
    assert!(
        checker.errors.is_empty(),
        "declared channel assignable to the use-site channel: {:?}",
        checker.errors
    );
}

#[test]
fn inline_recovery_stays_target_typed() {
    // Inline `⊥` default is typed against the conversion target, not the
    // row's declared channel: a `numerus` recovery is accepted even though
    // the row declares `⇥ bivalens`, and a `bivalens` recovery rejects with
    // `conversion_recovery_type_mismatch`.
    let mut h = RowHarness::new();
    let text = h.types.primitive(Primitive::String);
    let number = h.types.primitive(Primitive::Int);
    let bivalens = h.types.primitive(Primitive::Bool);
    let row_fn = DefId(2109);
    h.enroll_user(text, number, row_fn);
    let row_sig = h.conversion_fn_sig(Some(bivalens));

    let mut checker = h.checker();
    checker.callables.functions.insert(row_fn, row_sig);
    checker.body.error_sink = Some(super::ErrorSink::Function(number));

    // Target-typed recovery: `⊥ 0` (number) admits, despite the declared channel.
    let mut source = text_literal_expr(1);
    let mut target = HirConversionTarget::Type(number);
    let mut recovery = int_literal_expr(2, 0);
    let result = checker.check_conversion(
        &mut source,
        &mut target,
        &[],
        Some(&mut recovery),
        &mut None,
        crate::test_support::test_span(),
    );
    assert_eq!(result, number);
    assert!(
        checker.errors.is_empty(),
        "target-typed recovery: {:?}",
        checker.errors
    );

    // Channel-typed recovery would be the wrong seam: `⊥ verum` (bivalens) is
    // rejected against the number target.
    let mut source = text_literal_expr(3);
    let mut target = HirConversionTarget::Type(number);
    let mut recovery = bool_literal_expr(4, true);
    checker.check_conversion(
        &mut source,
        &mut target,
        &[],
        Some(&mut recovery),
        &mut None,
        crate::test_support::test_span(),
    );
    assert!(has_id(
        &checker,
        DiagnosticId::ConversionRecoveryTypeMismatch
    ));
    assert!(
        !has_id(&checker, DiagnosticId::FailableCallConversionAbsent),
        "recovery stays on the conversion seam: {:?}",
        checker.errors
    );
}

#[test]
fn conversion_assign_composes_declared_channel_through_conversion_seam() {
    // `↤` routes through `check_conversion` (the conversion seam): a
    // `numerus` local receiving a `textus` value is admitted by the direct
    // row whose declared channel matches the use-site channel.
    let mut h = RowHarness::new();
    let text = h.types.primitive(Primitive::String);
    let number = h.types.primitive(Primitive::Int);
    let row_fn = DefId(2110);
    h.enroll_user(text, number, row_fn);
    let row_sig = h.conversion_fn_sig(Some(number));

    let sample = h.interner.intern("42");
    let mut checker = h.checker();
    checker.callables.functions.insert(row_fn, row_sig);
    checker.body.error_sink = Some(super::ErrorSink::Function(number));
    checker.push_scope();
    checker.insert_binding(DefId(500), number);

    let mut target = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Path(DefId(500)),
        ty: None,
        span: crate::test_support::test_span(),
    };
    let mut source = HirExpression {
        kind: HirExpressionKind::Literal(HirLiteral::String(sample)),
        ..text_literal_expr(2)
    };
    let result = checker.check_conversion_assign(
        HirId(0),
        &mut target,
        &mut source,
        None,
        &[],
        crate::test_support::test_span(),
    );
    assert_eq!(result, number);
    assert!(
        checker.errors.is_empty(),
        "↤ admits through the conversion seam: {:?}",
        checker.errors
    );
}

#[test]
fn conversion_assign_channel_mismatch_keeps_sem010_shape() {
    // A `↤` whose row declares `⇥ bivalens` against a `⇥ numerus` use-site
    // channel reports the SEM010-shaped mismatch — the conversion seam, not a
    // different failable-call diagnostic.
    let mut h = RowHarness::new();
    let text = h.types.primitive(Primitive::String);
    let number = h.types.primitive(Primitive::Int);
    let bivalens = h.types.primitive(Primitive::Bool);
    let row_fn = DefId(2111);
    h.enroll_user(text, number, row_fn);
    let row_sig = h.conversion_fn_sig(Some(bivalens));

    let sample = h.interner.intern("42");
    let mut checker = h.checker();
    checker.callables.functions.insert(row_fn, row_sig);
    checker.body.error_sink = Some(super::ErrorSink::Function(number));
    checker.push_scope();
    checker.insert_binding(DefId(501), number);

    let mut target = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Path(DefId(501)),
        ty: None,
        span: crate::test_support::test_span(),
    };
    let mut source = HirExpression {
        kind: HirExpressionKind::Literal(HirLiteral::String(sample)),
        ..text_literal_expr(2)
    };
    checker.check_conversion_assign(
        HirId(0),
        &mut target,
        &mut source,
        None,
        &[],
        crate::test_support::test_span(),
    );
    let err = checker
        .errors
        .iter()
        .find(|diag| {
            diag.diagnostic_id
                == Some(radix_diagnostics::DiagnosticId::FailableCallConversionAbsent)
        })
        .expect("SEM010-shaped conversion-absent diagnostic");
    assert!(
        err.args
            .iter()
            .any(|arg| arg.name == "source" && arg.value == "bivalens")
    );
    assert!(
        err.args
            .iter()
            .any(|arg| arg.name == "destination" && arg.value == "signatus")
    );
}

// design note: two nominal genus types with no declared relation are not a provable
// `∷` fact — the ascription is a conversion (`↦`), and the diagnostic names
// both sides.

#[test]
fn cast_ascription_rejects_unrelated_record_pair() {
    test_support::assert_rejects_with_id_and_args_la(
        r"
genus P { varia signatus x }

genus Q { varia signatus y }

functio probe(P p) → Q {
    redde p ∷ Q
}
",
        radix_diagnostics::DiagnosticId::NominalAscriptionNotProvable,
        &[
            radix_diagnostics::DiagnosticArg::new("found", "P"),
            radix_diagnostics::DiagnosticArg::new("expected", "Q"),
        ],
    );
}

// A generic constructor-like call can leave its result carrying an inference
// hole (`mk(1)` is `Box<?>` until something constrains `?`). Ascribing the
// result to `Box<numerus>` states the missing witness; it is a refinement of
// the same genus, not an unprovable nominal pair.

// The no-argument form leaves the witness entirely to the ascription:
// `mk()` has no argument to solve `T`, so `∷ Box<numerus>` is the only
// statement of the fact.

// A variant narrowed by `est` is the variant's own nominal
// (`Type::Struct(variant_def)`), while its parent is the `discretio`
// (`Type::Enum(enum_def)`). Ascribing the narrowed binding back to the parent
// restates the membership the test already proved; it is not an unprovable
// nominal pair (design note).

// The shared row tail after the family helpers: an identical pair settles
// without a diagnostic, an unclaimed pair is refused, and a `via` hint no row
// accepts is refused with the hint name.
#[test]
fn conversion_row_tail_settles_identical_and_keeps_row_refusals() {
    test_support::assert_accepts_la("incipit { sit signatus x ← 1\nsit _ y ← x ↦ signatus }");
    test_support::assert_rejects_with_id_la(
        "incipit { sit _ y ← verum ↦ regex }",
        DiagnosticId::RegexOperandUnsupported,
    );
    test_support::assert_rejects_with_id_la(
        "incipit { sit _ y ← 1 ↦ u64 via nope }",
        DiagnosticId::ConversionViaUnknownHint,
    );
}

// design note ruling 24: `↦` into `wrapping`/`saturating` applies the policy and
// cannot fail — no `⊥`, no failure channel, integer and `d64` sources only.

#[test]
fn policy_word_conversion_rejects_recovery_slot() {
    for target in ["modulus<u8>", "saturatus<u8>"] {
        test_support::assert_rejects_with_id_la(
            &format!("incipit {{ sit signatus x ← 300\nsit _ b ← x ↦ {target} ⊥ 0 }}"),
            radix_diagnostics::DiagnosticId::WordConversionRecoveryUnsupported,
        );
    }
}

#[test]
fn policy_word_conversion_rejects_float_and_text_sources() {
    // prior work: a float source names its rounding; text stays unsupported.
    for (source, target, id) in [
        (
            "1.5",
            "modulus<u8>",
            DiagnosticId::FloatToIntegerRequiresRounding,
        ),
        (
            "1.5",
            "saturatus<u8>",
            DiagnosticId::FloatToIntegerRequiresRounding,
        ),
        ("\"7\"", "modulus<u8>", DiagnosticId::UnsupportedConversion),
        (
            "\"7\"",
            "saturatus<u8>",
            DiagnosticId::UnsupportedConversion,
        ),
    ] {
        test_support::assert_rejects_with_id_la(
            &format!("incipit {{ sit _ b ← {source} ↦ {target} }}"),
            id,
        );
    }
}

#[test]
fn policy_word_conversion_accepts_a_rounded_float_source() {
    for target in ["modulus<u8>", "saturatus<u8>"] {
        test_support::assert_accepts_la(&format!(
            "incipit {{ sit _ b ← 1.5 ↦ {target} via floor }}"
        ));
    }
}

#[test]
fn via_lowercase_policy_words_accepted() {
    for source in [
        r#"incipit { sit _ n ← "ff" ↦ u32 via hex }"#,
        "functio f(lista<b8> corpus) → f32 { redde corpus[0‥4] ↦ f32 via le }",
    ] {
        test_support::assert_accepts_la(source);
    }
    for target in ["modulus<u8>", "saturatus<u8>"] {
        test_support::assert_accepts_la(&format!(
            "incipit {{ sit _ b ← 1.5 ↦ {target} via floor }}"
        ));
        test_support::assert_accepts_la(&format!(
            "incipit {{ sit _ c ← 1.5 ↦ {target} via half_even }}"
        ));
    }
}

#[test]
fn empty_list_conversion_to_value_requires_element_annotation() {
    let source = r#"incipit {
    varia tabula<textus, valor> raw ← {}
    raw.pone("headers", [] ↦ valor)
}"#;
    let analyzed = test_support::analyze_source_la(source);
    let errors: Vec<_> = analyzed
        .diagnostics
        .iter()
        .filter(|error| {
            error.diagnostic_id
                == Some(radix_diagnostics::DiagnosticId::CannotInferEmptyListElementType)
        })
        .collect();
    assert_eq!(errors.len(), 1, "{:?}", analyzed.diagnostics);
    assert_eq!(
        errors[0].kind,
        crate::SemanticErrorKind::TypeAnnotationAbsent
    );
    assert_eq!(
        &source[errors[0].span.start as usize..errors[0].span.end as usize],
        "[]"
    );
}

// Ruling 16: `tensor ↔ vector` and `tensor ↔ matrix` are family crossings, so
// they always need the explicit `↦` — and the crossing is exact (equal element
// type, equal static extents).

#[test]
fn matrix_conversion_firewall_distinguishes_shape_mismatch() {
    for (target, id) in [
        (
            "matrix<i32, [2, 2]>",
            DiagnosticId::MatrixConversionRequiresShapedArrow,
        ),
        (
            "matrix<i32, [3, 2]>",
            DiagnosticId::MatrixConversionShapeMismatch,
        ),
        (
            "matrix<f32, [2, 2]>",
            DiagnosticId::MatrixConversionRequiresShapedArrow,
        ),
        (
            "matrix<f32, [2, 3]>",
            DiagnosticId::MatrixConversionShapeMismatch,
        ),
    ] {
        let source =
            format!("functio convert(matrix<i32, [2, 2]> a) → {target} {{ redde a ↦ {target} }}");
        test_support::assert_rejects_with_id_la(&source, id);
        let assignment = format!(
            "functio assign(matrix<i32, [2, 2]> a, {target} b) {{ varia {target} x ← b
 x ↤ a }}"
        );
        test_support::assert_rejects_with_id_la(&assignment, id);
    }
}

#[test]
fn matrix_conversion_firewall_mismatch_never_suggests_shaped_arrow() {
    for source in [
        "functio convert(matrix<i32, [2, 2]> a) → matrix<f32, [2, 3]> { redde a ↦ matrix<f32, [2, 3]> }",
        "functio assign(matrix<i32, [2, 2]> a, matrix<f32, [3, 2]> b) { varia matrix<f32, [3, 2]> x ← b\n x ↤ a }",
    ] {
        let result = test_support::analyze_source_la(source);
        let ids: Vec<_> = result
            .diagnostics
            .iter()
            .filter_map(|d| d.diagnostic_id)
            .collect();
        assert!(
            ids.contains(&DiagnosticId::MatrixConversionShapeMismatch),
            "{ids:?}"
        );
        assert!(
            !ids.contains(&DiagnosticId::MatrixConversionRequiresShapedArrow),
            "{ids:?}"
        );
    }
}

#[test]
fn matrix_conversion_firewall_english_corpus_sources() {
    let cases = [
        (
            include_str!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../../corpus/behavior/matrix-conversio/matrix-same-shape-assignment-en-rejects/main.fab"
            )),
            DiagnosticId::MatrixConversionRequiresShapedArrow,
        ),
        (
            include_str!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../../corpus/behavior/matrix-conversio/matrix-shape-mismatch-expression-en-rejects/main.fab"
            )),
            DiagnosticId::MatrixConversionShapeMismatch,
        ),
        (
            include_str!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../../corpus/behavior/matrix-conversio/matrix-same-shape-en-rejects/main.fab"
            )),
            DiagnosticId::MatrixConversionRequiresShapedArrow,
        ),
        (
            include_str!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../../corpus/behavior/matrix-conversio/matrix-shape-mismatch-en-rejects/main.fab"
            )),
            DiagnosticId::MatrixConversionShapeMismatch,
        ),
    ];
    for (fixture, expected) in cases {
        let source = fixture.split_once("+++ faber\n").unwrap().1;
        let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
        config.locale_pack = Some(
            crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(
                "en",
            ))
            .expect("English locale pack"),
        );
        let result = test_support::analyze_source_with_config(source, config);
        assert!(
            result
                .diagnostics
                .iter()
                .any(|d| d.is_error() && d.diagnostic_id == Some(expected)),
            "expected {expected:?}: {:?}",
            result.diagnostics
        );
        if expected == DiagnosticId::MatrixConversionShapeMismatch {
            assert!(
                !result.diagnostics.iter().any(|d| {
                    d.diagnostic_id == Some(DiagnosticId::MatrixConversionRequiresShapedArrow)
                }),
                "mismatched shapes must not suggest shaped arrows: {:?}",
                result.diagnostics
            );
        }
    }
}

#[test]
fn matrix_conversion_firewall_symbolic_shape_and_family_crossing() {
    test_support::assert_rejects_with_id_la(
        "functio convert<magnitudo R, magnitudo C>(matrix<i32, [R, C]> a) → matrix<f32, [R, C]> { redde a ↦ matrix<f32, [R, C]> }",
        radix_diagnostics::DiagnosticId::MatrixConversionRequiresShapedArrow,
    );
    test_support::assert_rejects_with_id_la(
        "functio convert<magnitudo R, magnitudo C>(matrix<i32, [R, 2]> a) → matrix<f32, [C, 2]> { redde a ↦ matrix<f32, [C, 2]> }",
        radix_diagnostics::DiagnosticId::UnsupportedConversion,
    );
    for source in [
        "functio convert<magnitudo R>(matrix<i32, [R, 2]> a) → matrix<f32, [R, 3]> { redde a ↦ matrix<f32, [R, 3]> }",
        "functio assign<magnitudo R>(matrix<i32, [2, R]> a, matrix<f32, [3, R]> b) { varia matrix<f32, [3, R]> x ← b\n x ↤ a }",
    ] {
        test_support::assert_rejects_with_id_la(
            source,
            radix_diagnostics::DiagnosticId::MatrixConversionShapeMismatch,
        );
    }
    test_support::assert_accepts_la(
        "functio convert(tensor<f32, [2, 2]> a) → matrix<f32, [2, 2]> { redde a ↦ matrix<f32, [2, 2]> }",
    );
}

#[test]
fn matrix_conversion_firewall_unknown_shapes_do_not_suggest_shaped_arrow() {
    for source in [
        "functio convert<magnitudo R, magnitudo C>(matrix<i32, [R, 2]> a) → matrix<f32, [C, 2]> { redde a ↦ matrix<f32, [C, 2]> }",
        "functio assign<magnitudo R, magnitudo C>(matrix<i32, [R, 2]> a, matrix<f32, [C, 2]> b) { varia matrix<f32, [C, 2]> x ← b\n x ↤ a }",
    ] {
        let result = test_support::analyze_source_la(source);
        let ids: Vec<_> = result
            .diagnostics
            .iter()
            .filter(|d| d.is_error())
            .filter_map(|d| d.diagnostic_id)
            .collect();
        assert!(
            ids.contains(&DiagnosticId::UnsupportedConversion),
            "{ids:?}"
        );
        assert!(
            !ids.contains(&DiagnosticId::MatrixConversionRequiresShapedArrow),
            "{ids:?}"
        );
        assert!(
            !ids.contains(&DiagnosticId::MatrixConversionShapeMismatch),
            "{ids:?}"
        );
    }
}

#[test]
fn matrix_conversion_firewall_english_unknown_shapes_do_not_suggest_shaped_arrow() {
    for source in [
        "fn convert<size R, size C>(matrix<i32, [R, 2]> a) → matrix<f32, [C, 2]> { return a ↦ matrix<f32, [C, 2]> }",
        "fn assign<size R, size C>(matrix<i32, [R, 2]> a, matrix<f32, [C, 2]> b) { mut matrix<f32, [C, 2]> x ← b\n x ↤ a }",
    ] {
        let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
        config.locale_pack = Some(
            crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(
                "en",
            ))
            .expect("English locale pack"),
        );
        let result = test_support::analyze_source_with_config(source, config);
        let ids: Vec<_> = result
            .diagnostics
            .iter()
            .filter(|d| d.is_error())
            .filter_map(|d| d.diagnostic_id)
            .collect();
        assert!(
            ids.contains(&DiagnosticId::UnsupportedConversion),
            "{ids:?}"
        );
        assert!(
            !ids.contains(&DiagnosticId::MatrixConversionRequiresShapedArrow),
            "{ids:?}"
        );
        assert!(
            !ids.contains(&DiagnosticId::MatrixConversionShapeMismatch),
            "{ids:?}"
        );
    }
}

#[test]
fn matrix_conversion_firewall_divided_affine_axis_mismatch() {
    for (locale, sources) in [
        (
            "la",
            [
                "functio convert<magnitudo R>(matrix<i32, [(R + 1) / 2, 2]> a) → matrix<f32, [(R + 3) / 2, 2]> { redde a ↦ matrix<f32, [(R + 3) / 2, 2]> }",
                "functio assign<magnitudo R>(matrix<i32, [2, (R + 3) / 2]> a, matrix<f32, [2, (R + 1) / 2]> b) { varia matrix<f32, [2, (R + 1) / 2]> x ← b\n x ↤ a }",
            ],
        ),
        (
            "en",
            [
                "fn convert<size R>(matrix<i32, [(R + 1) / 2, 2]> a) → matrix<f32, [(R + 3) / 2, 2]> { return a ↦ matrix<f32, [(R + 3) / 2, 2]> }",
                "fn assign<size R>(matrix<i32, [2, (R + 3) / 2]> a, matrix<f32, [2, (R + 1) / 2]> b) { mut matrix<f32, [2, (R + 1) / 2]> x ← b\n x ↤ a }",
            ],
        ),
    ] {
        for source in sources {
            let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
            config.locale_pack = Some(
                crate::locale::LocalePack::from_toml_path(
                    crate::locale::workspace_locale_pack_path(locale),
                )
                .expect("locale pack"),
            );
            let result = test_support::analyze_source_with_config(source, config);
            let ids: Vec<_> = result
                .diagnostics
                .iter()
                .filter_map(|d| d.diagnostic_id)
                .collect();
            assert!(
                ids.contains(&DiagnosticId::MatrixConversionShapeMismatch),
                "{locale}: {ids:?}"
            );
            assert!(
                !ids.contains(&DiagnosticId::MatrixConversionRequiresShapedArrow),
                "{locale}: {ids:?}"
            );
        }
    }
    test_support::assert_rejects_with_id_la(
        "functio convert<magnitudo R>(matrix<i32, [(R + 1) / 2, 2]> a) → matrix<f32, [(R + 3) / 3, 2]> { redde a ↦ matrix<f32, [(R + 3) / 3, 2]> }",
        radix_diagnostics::DiagnosticId::UnsupportedConversion,
    );
    test_support::assert_rejects_with_id_la(
        "functio convert<magnitudo R>(matrix<i32, [(R + 1) / 2, 2]> a) → matrix<f32, [(R + 1) / 2, 2]> { redde a ↦ matrix<f32, [(R + 1) / 2, 2]> }",
        radix_diagnostics::DiagnosticId::MatrixConversionRequiresShapedArrow,
    );
}

#[test]
fn matrix_conversion_firewall_affine_axis_mismatch() {
    for source in [
        "functio convert<magnitudo R>(matrix<i32, [R, 2]> a) → matrix<f32, [R + 1, 2]> { redde a ↦ matrix<f32, [R + 1, 2]> }",
        "functio assign<magnitudo R>(matrix<i32, [2, R + 1]> a, matrix<f32, [2, R]> b) { varia matrix<f32, [2, R]> x ← b\n x ↤ a }",
    ] {
        test_support::assert_rejects_with_id_la(
            source,
            radix_diagnostics::DiagnosticId::MatrixConversionShapeMismatch,
        );
    }
    test_support::assert_rejects_with_id_la(
        "functio convert<magnitudo R>(matrix<i32, [R + 1, 2]> a) → matrix<f32, [R + 1, 2]> { redde a ↦ matrix<f32, [R + 1, 2]> }",
        radix_diagnostics::DiagnosticId::MatrixConversionRequiresShapedArrow,
    );
}

#[test]
fn conversio_ascii_pack_literal_capacity_and_recovery() {
    test_support::assert_rejects_with_id_la(
        "incipit { sit _ x ← 255 ↦ ascii<magnitudo 1> via hex }",
        radix_diagnostics::DiagnosticId::AsciiPackWidthOverflow,
    );
    test_support::assert_accepts_la("incipit { sit _ x ← 255 ↦ ascii<magnitudo 2> via hex }");
    test_support::assert_accepts_la("incipit { sit _ x ← 255 ↦ ascii<magnitudo 1> via hex ⊥ 'x' }");
    test_support::assert_rejects_with_id_la(
        "incipit { sit _ x ← -1 ↦ ascii<magnitudo 2> via hex }",
        radix_diagnostics::DiagnosticId::AsciiPackNegativeSource,
    );
}

#[test]
fn conversio_assign_ascii_pack_literal_capacity_and_recovery() {
    test_support::assert_rejects_with_id_la(
        "incipit { varia ascii<magnitudo 1> x ← 'x'\n x ↤ 255 via hex }",
        radix_diagnostics::DiagnosticId::AsciiPackWidthOverflow,
    );
    test_support::assert_accepts_la(
        "incipit { varia ascii<magnitudo 2> x ← 'xx'\n x ↤ 255 via hex }",
    );
    test_support::assert_accepts_la(
        "incipit { varia ascii<magnitudo 1> x ← 'x'\n x ↤ 255 via hex ⊥ 'x' }",
    );
    test_support::assert_rejects_with_id_la(
        "incipit { varia ascii<magnitudo 2> x ← 'xx'\n x ↤ -1 via hex }",
        radix_diagnostics::DiagnosticId::AsciiPackNegativeSource,
    );
}

#[test]
fn conversio_endian_read_length_distinguishes_window_and_capacity() {
    use super::convert::endian_read_length_issue;
    let mismatch = Some(radix_diagnostics::DiagnosticId::BytesEndianWidthMismatch);
    assert_eq!(endian_read_length_issue(4, Some(3), Some(8)), mismatch);
    assert_eq!(endian_read_length_issue(4, Some(5), Some(8)), mismatch);
    assert_eq!(endian_read_length_issue(4, None, Some(3)), mismatch);
    assert_eq!(endian_read_length_issue(4, Some(4), Some(3)), mismatch);
    assert_eq!(endian_read_length_issue(4, Some(4), Some(8)), None);
    assert_eq!(endian_read_length_issue(4, None, Some(8)), None);
    assert_eq!(endian_read_length_issue(4, None, None), None);
}

#[test]
fn conversio_decimal_target_policy_verdict() {
    use super::convert::decimal_target_policy_issue;

    for hint in ["hex", "bin", "oct"] {
        assert_eq!(
            decimal_target_policy_issue(true, [hint]),
            Some(radix_diagnostics::DiagnosticId::DecimalRadixHintRejected)
        );
        assert_eq!(decimal_target_policy_issue(false, [hint]), None);
    }
    for hint in ["be", "le"] {
        assert_eq!(
            decimal_target_policy_issue(true, [hint]),
            Some(radix_diagnostics::DiagnosticId::DecimalEndiannessHintRejected)
        );
        assert_eq!(decimal_target_policy_issue(false, [hint]), None);
    }
    assert_eq!(decimal_target_policy_issue(true, ["trunc"]), None);
    assert_eq!(
        decimal_target_policy_issue(true, ["other", "le", "hex"]),
        Some(radix_diagnostics::DiagnosticId::DecimalEndiannessHintRejected)
    );
    assert_eq!(
        decimal_target_policy_issue(true, ["hex", "le"]),
        Some(radix_diagnostics::DiagnosticId::DecimalRadixHintRejected)
    );
    assert_eq!(decimal_target_policy_issue(true, []), None);
}

#[test]
fn conversio_endian_scalar_read_verdict() {
    use super::convert::endian_scalar_read_issue;
    let missing = radix_diagnostics::DiagnosticId::BytesToIntUnspecified;
    let mismatch = Some(radix_diagnostics::DiagnosticId::BytesEndianWidthMismatch);
    assert_eq!(
        endian_scalar_read_issue(false, true, None, None, None, missing),
        Some(missing)
    );
    assert_eq!(
        endian_scalar_read_issue(true, true, None, Some(1), Some(1), missing),
        None
    );
    assert_eq!(
        endian_scalar_read_issue(true, false, None, None, None, missing),
        Some(missing)
    );
    assert_eq!(
        endian_scalar_read_issue(true, false, Some(4), Some(3), Some(8), missing),
        mismatch
    );
    assert_eq!(
        endian_scalar_read_issue(true, false, Some(4), None, Some(3), missing),
        mismatch
    );
    assert_eq!(
        endian_scalar_read_issue(true, false, Some(4), None, Some(8), missing),
        None
    );
}

#[test]
fn conversio_ascii_format_policy_radix_selects_first_recognized_word() {
    use super::convert::ascii_format_policy_radix;

    assert_eq!(ascii_format_policy_radix(["hex"]), Some(16));
    assert_eq!(ascii_format_policy_radix(["bin"]), Some(2));
    assert_eq!(ascii_format_policy_radix(["oct"]), Some(8));
    assert_eq!(ascii_format_policy_radix(["other", "oct", "hex"]), Some(8));
    assert_eq!(ascii_format_policy_radix(["be", "unknown"]), None);
    assert_eq!(ascii_format_policy_radix([]), None);
}

#[test]
fn conversio_code_point_pair_and_failure_channel() {
    test_support::assert_accepts_la("functio f(textus[1] c) → u32 { redde c ↦ u32 via code }");
    test_support::assert_accepts_la("functio f(ascii[1] c) → u32 { redde c ↦ u32 via code }");
    test_support::assert_rejects_with_id_la(
        "functio f(textus[1] c) → i64 { redde c ↦ i64 via code }",
        radix_diagnostics::DiagnosticId::CodeHintPairMismatch,
    );
    test_support::assert_rejects_with_id_la(
        "functio f(signatus n) → textus[1] ⇥ signatus { redde n ↦ textus[1] via code }",
        radix_diagnostics::DiagnosticId::ConversionFailureChannelFaultRequired,
    );
    test_support::assert_accepts_la(
        "functio f(signatus n) → textus[1] { redde n ↦ textus[1] via code ⊥ \"?\" }",
    );
    test_support::assert_accepts_la(
        "functio f(signatus n) → ascii[1] { redde n ↦ ascii[1] via code ⊥ '?' }",
    );
    test_support::assert_rejects_with_id_la(
        "functio f(textus s) → textus[1] { redde s ↦ textus[1] via code ⊥ \"?\" }",
        radix_diagnostics::DiagnosticId::CodeHintPairMismatch,
    );
    test_support::assert_accepts_la(
        "functio f(signatus n) → textus[1] ⇥ textus { redde n ↦ textus[1] via code }",
    );
    test_support::assert_rejects_with_id_la(
        "functio f(signatus n) ⇥ signatus { varia textus[1] c ← \"?\"\n c ↤ n via code }",
        radix_diagnostics::DiagnosticId::ConversionFailureChannelFaultRequired,
    );
    test_support::assert_accepts_la(
        "functio f(signatus n) { varia textus[1] c ← \"?\"\n c ↤ n via code ⊥ \"?\" }",
    );
    test_support::assert_rejects_with_id_la(
        "functio f(textus[1] c) { varia i64 n ← 0\n n ↤ c via code }",
        radix_diagnostics::DiagnosticId::CodeHintPairMismatch,
    );
}

#[test]
fn matrix_conversion_firewall_applied_aliases_preserve_shape_guidance() {
    for (target, id) in [
        (
            "Matrix<2, 2>",
            DiagnosticId::MatrixConversionRequiresShapedArrow,
        ),
        ("Matrix<2, 3>", DiagnosticId::MatrixConversionShapeMismatch),
    ] {
        let source = format!(
            "typus Matrix<magnitudo R, magnitudo C> = matrix<f32, [R, C]>\n\
             functio convert(Matrix<2, 2> a) → {target} {{ redde a ↦ {target} }}"
        );
        let result = test_support::analyze_source_la(&source);
        let ids: Vec<_> = result
            .diagnostics
            .iter()
            .filter(|d| d.is_error())
            .filter_map(|d| d.diagnostic_id)
            .collect();
        assert!(ids.contains(&id), "{ids:?}");
        if id == DiagnosticId::MatrixConversionShapeMismatch {
            assert!(
                !ids.contains(&DiagnosticId::MatrixConversionRequiresShapedArrow),
                "{ids:?}"
            );
        }
    }
}

#[test]
fn matrix_conversion_firewall_alias_corpus_sources() {
    let cases = [
        (
            include_str!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../../corpus/behavior/matrix-conversio/matrix-alias-equal-en-rejects/main.fab"
            )),
            "en",
            DiagnosticId::MatrixConversionRequiresShapedArrow,
        ),
        (
            include_str!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../../corpus/behavior/matrix-conversio/matrix-alias-mismatch-la-rejects/main.fab"
            )),
            "la",
            DiagnosticId::MatrixConversionShapeMismatch,
        ),
    ];
    for (fixture, locale, expected) in cases {
        let source = fixture.split_once("+++ faber\n").unwrap().1;
        let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
        config.locale_pack = Some(
            crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(
                locale,
            ))
            .expect("locale pack"),
        );
        let result = test_support::analyze_source_with_config(source, config);
        let ids: Vec<_> = result
            .diagnostics
            .iter()
            .filter(|d| d.is_error())
            .filter_map(|d| d.diagnostic_id)
            .collect();
        assert!(ids.contains(&expected), "{ids:?}");
        if expected == DiagnosticId::MatrixConversionShapeMismatch {
            assert!(
                !ids.contains(&DiagnosticId::MatrixConversionRequiresShapedArrow),
                "{ids:?}"
            );
        }
    }
}

#[test]
fn matrix_conversion_firewall_preserves_staged_scalar_bridges() {
    for (locale, fixture) in [
        (
            "la",
            include_str!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../../corpus/behavior/matrix-conversio/staged-scalar-bridges-la-accepts/main.fab"
            )),
        ),
        (
            "en",
            include_str!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../../corpus/behavior/matrix-conversio/staged-scalar-bridges-en-accepts/main.fab"
            )),
        ),
    ] {
        let source = fixture.split_once("+++ faber\n").unwrap().1;
        let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
        config.locale_pack = Some(
            crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(
                locale,
            ))
            .expect("locale pack"),
        );
        let result = test_support::analyze_source_with_config(source, config);
        assert!(result.is_ok(), "{locale}: {:?}", result.diagnostics);
    }
}

#[test]
fn matrix_conversion_firewall_typed_declarations() {
    let cases = [
        (
            "la",
            include_str!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../../corpus/behavior/matrix-conversio/matrix-declaration-equal-la-rejects/main.fab"
            )),
            DiagnosticId::MatrixConversionRequiresShapedArrow,
        ),
        (
            "la",
            include_str!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../../corpus/behavior/matrix-conversio/matrix-declaration-mismatch-la-rejects/main.fab"
            )),
            DiagnosticId::MatrixConversionShapeMismatch,
        ),
        (
            "en",
            include_str!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../../corpus/behavior/matrix-conversio/matrix-declaration-equal-en-rejects/main.fab"
            )),
            DiagnosticId::MatrixConversionRequiresShapedArrow,
        ),
        (
            "en",
            include_str!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../../corpus/behavior/matrix-conversio/matrix-declaration-mismatch-en-rejects/main.fab"
            )),
            DiagnosticId::MatrixConversionShapeMismatch,
        ),
    ];
    for (locale, fixture, expected) in cases {
        let source = fixture.split_once("+++ faber\n").unwrap().1;
        let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
        config.locale_pack = Some(
            crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(
                locale,
            ))
            .expect("locale pack"),
        );
        let result = test_support::analyze_source_with_config(source, config);
        let ids: Vec<_> = result
            .diagnostics
            .iter()
            .filter(|d| d.is_error())
            .filter_map(|d| d.diagnostic_id)
            .collect();
        assert!(ids.contains(&expected), "{locale}: {ids:?}");
        if expected == DiagnosticId::MatrixConversionShapeMismatch {
            assert!(
                !ids.contains(&DiagnosticId::MatrixConversionRequiresShapedArrow),
                "{locale}: {ids:?}"
            );
        }
    }
}

#[test]
fn shaped_conversion_scalar_legality_baseline() {
    // Shaped element checking must use the scalar conversion rules, not the
    // narrower tensor bridge lattice (which does not admit i32 → f32).
    for source in [
        "functio convert(i32 x) → f32 { redde x ↦ f32 }",
        "functio convert(f32 x) → i32 { redde x ↦ i32 via trunc ⊥ 0 }",
        "functio convert(i32 x) → i32 { redde x ↦ i32 }",
    ] {
        test_support::assert_accepts_la(source);
    }
    test_support::assert_rejects_with_id_la(
        "functio convert(f32 x) → i32 { redde x ↦ i32 via trunc }",
        radix_diagnostics::DiagnosticId::FailableConversionRequiresHandler,
    );
}

/// A flat literal whose untyped float constants adopt the tensor element is
/// admitted into a rank-two literal target exactly as into a rank-one target:
/// the mse reference kernel case refuses no more at analysis.
#[test]
fn flat_literal_adopting_element_converts_to_rank_two_tensor() {
    test_support::assert_accepts_la(
        "incipit { sit tensor<f32, [2, 2]> p ← [1.0, 2.0, 3.0, 4.0] ↦ tensor<f32, [2, 2]> }",
    );
    test_support::assert_accepts_la(
        "incipit { sit tensor<f32, [4]> a ← [1.0, 2.0, 3.0, 4.0] ↦ tensor<f32, [4]> }",
    );
}

#[test]
fn flat_literal_integer_tensor_and_bounded_neighbor() {
    let fixture = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../corpus/behavior/list/flat-literal-and-window/main.fab"
    ));
    let source = fixture
        .split_once("+++ faber\n")
        .unwrap()
        .1
        .split_once("+++ text stdout")
        .unwrap()
        .0;
    test_support::assert_accepts_la(source);
    test_support::assert_rejects_with_id_la(
        "functio selecta(lista<f32, magnitudo 8> src) → tensor<f32, [8, 3]> { redde src ↦ tensor<f32, [8, 3]> }",
        DiagnosticId::ListToTensorCapacityMismatch,
    );
}

/// Adoption is per cell: a genuinely wrong element (text into a numeric
/// tensor) keeps the named element-mismatch refusal on every target rank.
#[test]
fn flat_literal_non_adopting_cells_still_refuse() {
    for target_rank in ["tensor<f32, [2]>", "tensor<f32, [2, 2]>"] {
        test_support::assert_rejects_with_id_la(
            &format!("incipit {{ sit {target_rank} p ← [\"quattro\"] ↦ {target_rank} }}"),
            radix_diagnostics::DiagnosticId::ListToTensorElementMismatch,
        );
    }
}

/// A non-literal source keeps the strict element rule adoption exists for:
/// a named float list does not adopt a narrower element through `↦ tensor`.
#[test]
fn named_float_list_to_narrower_tensor_refuses() {
    test_support::assert_rejects_with_id_la(
        "incipit {\n  sit lista<fractus> xs ← [1.0, 2.0, 3.0, 4.0]\n  sit _ t ← xs ↦ tensor<f32, [2, 2]>\n}",
        radix_diagnostics::DiagnosticId::ListToTensorElementMismatch,
    );
}

#[test]
fn integer_conversion_facts_preserve_signed_width_boundaries() {
    test_support::assert_accepts_la("functio widen(u8 x) → u16 { redde x ∷ u16 }");
    test_support::assert_rejects_with_id_la(
        "functio narrow(u16 x) → u8 { redde x ∷ u8 }",
        radix_diagnostics::DiagnosticId::NumericAscriptionRequiresConversion,
    );
    test_support::assert_rejects_with_id_la(
        "functio narrow(u64 x) → i64 { redde x ∷ i64 }",
        radix_diagnostics::DiagnosticId::NumericAscriptionRequiresConversion,
    );
}

#[test]
fn verte_integer_literal_rejects_aggregate_targets() {
    for source in [
        "incipit { sit _ x ← 1 ∷ ratio<g: signatus> }",
        "incipit { sit _ x ← 1 ∷ tabula<textus, signatus> }",
        "incipit { sit _ x ← 1 ∷ lista<signatus> }",
        "incipit { sit _ x ← 1 ∷ vector<f32, magnitudo 4> }",
        "incipit { sit _ x ← 1 ∷ copia<signatus> }",
        "discretio Color { ruber } incipit { sit _ x ← 1 ∷ Color }",
        "incipit { sit _ x ← 1 ∷ complexus<f32> }",
        "genus Punctum { sit signatus g } incipit { sit _ x ← 1 ∷ Punctum }",
    ] {
        let result = test_support::analyze_source_la(source);
        let errors: Vec<_> = result.diagnostics.iter().filter(|d| d.is_error()).collect();
        assert_eq!(errors.len(), 1, "{source}: {errors:?}");
        assert_eq!(crate::semantic_spec(errors[0].kind).code, "SEM011");
        assert_eq!(
            errors[0].diagnostic_id,
            Some(radix_diagnostics::DiagnosticId::VerteSourceNotConstructor)
        );
    }
    test_support::assert_accepts_la("incipit { sit _ x ← [1, 2] ∷ lista<signatus> }");
}

fn verte_error_signatures(source: &str) -> Vec<(String, Option<DiagnosticId>)> {
    let result = test_support::analyze_source_la(source);
    result
        .diagnostics
        .iter()
        .filter(|d| d.is_error())
        .map(|d| {
            (
                crate::semantic_spec(d.kind).code.to_owned(),
                d.diagnostic_id,
            )
        })
        .collect()
}

/// A definite-typed non-constructor source ascribed to an aggregate target is
/// refused by name (SEM011 `verte_source_not_constructor`): only object
/// entries, a variant/constructor call for the target, a JSON object for a
/// map or ledger, a list literal for a list-family target, a 2-tuple for a
/// complex, or a value the target already has may construct it.
#[test]
fn verte_non_constructor_source_rejects_aggregate_targets() {
    for source in [
        // plain call -> record / list / set / vector / complex / enum
        "functio f() → signatus { redde 1 } incipit { sit _ x ← f() ∷ ratio<g: signatus> }",
        "functio f() → signatus { redde 1 } incipit { sit _ x ← f() ∷ lista<signatus> }",
        "functio f() → signatus { redde 1 } incipit { sit _ x ← f() ∷ copia<signatus> }",
        "functio f() → f32 { redde 1.0 } incipit { sit _ x ← f() ∷ vector<f32, magnitudo 2> }",
        "functio f() → f32 { redde 1.0 } incipit { sit _ x ← f() ∷ complexus<f32> }",
        "discretio Color { ruber } functio f() → signatus { redde 1 } incipit { sit _ x ← f() ∷ Color }",
        // float and text literals are not aggregate constructors either
        "incipit { sit _ x ← 1.0 ∷ complexus<f32> }",
        "incipit { sit _ x ← \"quinque\" ∷ lista<signatus> }",
        // a variant-constructor call is accepted only for its own enum
        "discretio Color { ruber } incipit { sit _ x ← finge Color.ruber {} ∷ ratio<g: signatus> }",
        // a generic type parameter is not a construction of the target
        "functio f<T>(T x) → lista<signatus> { redde x ∷ lista<signatus> }",
        // a union value is not a value of the bare list type
        "incipit { sit lista<signatus> ∪ nihil xs ← [1] sit _ ys ← xs ∷ lista<signatus> }",
    ] {
        let signatures = verte_error_signatures(source);
        assert_eq!(
            signatures,
            vec![(
                "SEM011".to_owned(),
                Some(DiagnosticId::VerteSourceNotConstructor)
            )],
            "{source}: {signatures:?}"
        );
    }
    // A nested ascription carrying object entries gets no blanket exemption
    // either: pointed at a foreign genus, the entries check refuses by name
    // (SEM010) instead of staying silent for MIR.
    let signatures = verte_error_signatures(
        "genus Punctum { sit signatus g } genus Altera { sit textus t } incipit { sit _ x ← ({ g = 1 } ∷ Punctum) ∷ Altera }",
    );
    assert_eq!(
        signatures,
        vec![(
            "SEM010".to_owned(),
            Some(DiagnosticId::ExpressionTypeMismatch)
        )],
        "{signatures:?}"
    );
}

/// The accepts the shape guard must preserve: existing target values, list
/// literals for list-family targets, JSON objects for maps, constructor calls
/// for their own type, generic witness refinement, and narrowed variants.
#[test]
fn verte_shape_guard_accepts_construction_sources() {
    for source in [
        "incipit { sit lista<signatus> xs ← [1, 2] sit _ ys ← xs ∷ lista<signatus> }",
        "incipit { sit copia<signatus> s ← [1] ∷ copia<signatus> sit _ t ← s ∷ copia<signatus> }",
        "incipit { sit _ x ← [1, 2] ∷ lista<signatus> }",
        "incipit { sit _ x ← [1] ∷ copia<signatus> }",
        "incipit { sit _ v ← [1.0, 2.0] ∷ vector<f32, magnitudo 2> }",
        "incipit { sit _ m ← { \"k\": 1 } ∷ tabula<textus, signatus> }",
        "discretio Color { ruber } incipit { sit _ x ← finge Color.ruber {} ∷ Color }",
        "genus Forma { sit signatus res } incipit { sit _ x ← Forma { res = 1 } ∷ Forma }",
        "functio mk<T>(T v) → lista<T> { redde [v] } incipit { sit _ x ← mk(1) ∷ lista<signatus> }",
        // a discerne/est-narrowed variant still ascribes to its parent enum
        "genus Detalia { varia textus corpus } \
         discretio Porta { DetaliaPorta { Detalia detalia }, TextusPorta { textus textus } } \
         functio proba(Porta p) → textus { adfirma p ⊨ DetaliaPorta sit _ s ← p ∷ Porta redde p.detalia.corpus }",
    ] {
        let signatures = verte_error_signatures(source);
        assert!(signatures.is_empty(), "{source}: {signatures:?}");
    }
}

/// The narrowed-variant accept is exercised through the variant struct, not
/// the parent enum: the ascription source carries `Type::Struct(variant_def)`,
/// the target is the `Type::Enum`, and the two are table-distinct, so the
/// `variant_parent` membership is the only proof that can accept it. The
/// variant field read in the accepted source proves the narrowing itself.
#[test]
fn verte_narrowed_variant_source_carries_variant_struct_type() {
    use radix_hir::visit::{HirVisitor, walk_expr};
    use radix_hir::{HirExpression, HirExpressionKind};
    use radix_types::Type;

    struct Ascribes(Vec<(Option<radix_types::TypeId>, Option<radix_types::TypeId>)>);
    impl HirVisitor for Ascribes {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if let HirExpressionKind::Ascribe { source, target, .. } = &expr.kind {
                self.0.push((source.ty, Some(*target)));
            }
            walk_expr(self, expr);
        }
    }

    let source = "genus Detalia { varia textus corpus } \
        discretio Porta { DetaliaPorta { Detalia detalia }, TextusPorta { textus textus } } \
        functio proba(Porta p) → textus { adfirma p ⊨ DetaliaPorta sit _ s ← p ∷ Porta redde p.detalia.corpus }";
    let fixture = test_support::analyze_source_la(source);
    assert!(fixture.success(), "{:?}", fixture.result.diagnostics);
    let hir = fixture.result.hir.as_ref().expect("analyzed HIR");
    let mut walker = Ascribes(Vec::new());
    walker.visit_program(hir);
    let types = &fixture.result.types;
    let narrowed = walker
        .0
        .iter()
        .filter_map(|(source_ty, target_ty)| {
            let source_ty = source_ty.expect("source type");
            let target_ty = target_ty.expect("target type");
            let (Type::Struct(_), Type::Enum(_)) = (types.get(source_ty), types.get(target_ty))
            else {
                return None;
            };
            Some((source_ty, target_ty))
        })
        .collect::<Vec<_>>();
    assert_eq!(
        narrowed.len(),
        1,
        "one narrowed-variant ascription expected: {:?}",
        walker.0
    );
    let (source_ty, target_ty) = narrowed[0];
    let (Type::Struct(variant_def), Type::Enum(enum_def)) =
        (types.get(source_ty), types.get(target_ty))
    else {
        unreachable!("filtered above");
    };
    assert_ne!(
        variant_def, enum_def,
        "the source must be the variant struct carrier, not the parent enum"
    );
    assert!(
        !types.equals(source_ty, target_ty),
        "the ascription source and target must be table-distinct so the variant_parent membership, not type identity, accepts it"
    );
}

/// An error-typed source stays silent for the aggregate shape guard: the
/// analysis keeps the source's own diagnostics and never adds SEM011.
#[test]
fn verte_error_typed_source_stays_silent() {
    let source = "genus Punctum { sit signatus g } incipit { sit Punctum p ← Punctum { g = 1 } sit _ x ← p.nihil ∷ lista<signatus> }";
    let signatures = verte_error_signatures(source);
    assert!(
        signatures.iter().all(|(code, _)| code != "SEM011"),
        "{signatures:?}"
    );
    assert!(
        !signatures.is_empty(),
        "the source's own diagnostics must remain"
    );
}

/// An array-family source ascribed to a map keeps the cross-kind law
/// (`array_ascription_to_map`, SEM016); the shape guard does not take it.
#[test]
fn verte_array_literal_to_map_keeps_array_ascription_to_map() {
    let signatures = verte_error_signatures("incipit { sit _ x ← [1] ∷ tabula<textus, signatus> }");
    assert_eq!(
        signatures,
        vec![(
            "SEM016".to_owned(),
            Some(DiagnosticId::ArrayAscriptionToMap)
        )],
        "{signatures:?}"
    );
}

#[test]
fn runtime_count_mismatch_handler_corpus_typechecks() {
    let case = include_str!(
        "../../../../../corpus/behavior/lista-tensor-conversio/runtime-count-mismatch-caught-locally/main.fab"
    );
    let source = case.split_once("+++ faber\n").unwrap().1;
    let source = source.split_once("+++ text stdout").unwrap().0;
    test_support::assert_accepts_la(source);
}

#[test]
fn aliased_list_tensor_conversion_requires_failure_handler() {
    for (prefix, source_type, target) in [
        ("", "lista<f32>", "tensor<f32, [4]>"),
        ("typus T = tensor<f32, [4]>\n", "lista<f32>", "T"),
        (
            "typus T<magnitudo N> = tensor<f32, [N]>\n",
            "lista<f32>",
            "T<4>",
        ),
        ("typus L = lista<f32>\n", "L", "tensor<f32, [4]>"),
    ] {
        let source =
            format!("{prefix}functio f({source_type} xs) → {target} {{ redde xs ↦ {target} }}");
        test_support::assert_rejects_with_id_la(
            &source,
            DiagnosticId::FailableConversionRequiresHandler,
        );
        let handled = format!(
            "{prefix}functio f({source_type} xs) → {target} ⇥ textus {{ redde xs ↦ {target} }}"
        );
        test_support::assert_accepts_la(&handled);
        let wrong_channel = format!(
            "{prefix}functio f({source_type} xs) → {target} ⇥ signatus {{ redde xs ↦ {target} }}"
        );
        test_support::assert_rejects_with_id_la(
            &wrong_channel,
            DiagnosticId::ConversionFailureChannelFaultRequired,
        );
    }
}
