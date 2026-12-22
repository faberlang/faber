#![allow(clippy::doc_markdown)]

//! Ranged store policies: a range is its own generic-argument
//! slot, `saturatus<u32, 0‥8>`. Both ends are always written, `∞` / `-∞` mean
//! "no bound on that side", and a one-sided range is refused by name.

use crate::test_support::parse_ok_la;
use crate::{ParseResult, parse};
use radix_lexer::{KeywordPack, TokenKind, lex_with_locale_pack};
use radix_syntax::{GenericArgExpr, RangeBoundExpr, RangeKind, StmtKind, TypeExprKind};

fn range_of(source: &str) -> (RangeBoundExpr, RangeBoundExpr, RangeKind) {
    let result = parse_ok_la(source);
    let program = result.program.as_ref().expect("program");
    let StmtKind::Var(decl) = &program.statements[0].kind else {
        panic!("expected a binding: {:?}", program.statements[0].kind);
    };
    let ty = decl.ty.as_ref().expect("annotation");
    let TypeExprKind::Named(_, args) = &ty.kind else {
        panic!("expected a named type: {:?}", ty.kind);
    };
    assert_eq!(args.len(), 2, "width then range: {args:?}");
    assert!(matches!(args[0], GenericArgExpr::Type(_)), "{:?}", args[0]);
    let GenericArgExpr::Range(range) = &args[1] else {
        panic!("expected a range slot: {:?}", args[1]);
    };
    (range.lo.clone(), range.hi.clone(), range.kind)
}

fn literal(bound: &RangeBoundExpr) -> i128 {
    match bound {
        RangeBoundExpr::Literal { value, .. } => *value,
        other => panic!("expected a literal bound: {other:?}"),
    }
}

#[test]
fn the_half_open_glyph_is_an_exclusive_range_argument() {
    let (lo, hi, kind) = range_of("sit saturatus<u32, 0‥8> x ← 1\n");
    assert_eq!(literal(&lo), 0);
    assert_eq!(literal(&hi), 8);
    assert!(matches!(kind, RangeKind::Exclusive));
}

#[test]
fn the_inclusive_glyph_is_an_inclusive_range_argument() {
    let (lo, hi, kind) = range_of("sit exactus<u8, 1…5> x ← 1\n");
    assert_eq!(literal(&lo), 1);
    assert_eq!(literal(&hi), 5);
    assert!(matches!(kind, RangeKind::Inclusive));
}

#[test]
fn negative_bounds_parse_as_signed_literals() {
    let (lo, hi, _) = range_of("sit exactus<i32, -2‥3> x ← 1\n");
    assert_eq!(literal(&lo), -2);
    assert_eq!(literal(&hi), 3);
}

#[test]
fn infinity_is_an_unbounded_end_with_its_sign() {
    let (lo, hi, _) = range_of("sit saturatus<i32, -∞‥∞> x ← 1\n");
    assert!(matches!(
        lo,
        RangeBoundExpr::Unbounded { negative: true, .. }
    ));
    assert!(matches!(
        hi,
        RangeBoundExpr::Unbounded {
            negative: false,
            ..
        }
    ));
}

#[test]
fn a_name_is_a_named_bound_left_to_the_checker() {
    let (lo, hi, _) = range_of("sit modulus<u32, 0‥W> x ← 1\n");
    assert_eq!(literal(&lo), 0);
    assert!(matches!(hi, RangeBoundExpr::Name { lifted: false, .. }));
}

#[test]
fn a_size_lift_is_a_lifted_named_bound() {
    let (_, hi, _) = range_of("sit modulus<u32, 0‥magnitudo W> x ← 1\n");
    assert!(matches!(hi, RangeBoundExpr::Name { lifted: true, .. }));
}

#[test]
fn affine_size_terms_parse_with_their_witness_and_offset() {
    let (lo, hi, _) = range_of("sit modulus<u32, A + 2‥B - 1> x ← 1\n");
    assert!(matches!(lo, RangeBoundExpr::Affine { offset: 2, .. }));
    assert!(matches!(hi, RangeBoundExpr::Affine { offset: -1, .. }));
}

#[test]
fn a_size_lift_can_be_adjusted_by_a_literal() {
    let (_, hi, _) = range_of("sit modulus<u32, 0‥magnitudo A - 1> x ← 1\n");
    assert!(matches!(
        hi,
        RangeBoundExpr::Affine {
            lifted: true,
            offset: -1,
            ..
        }
    ));
}

#[test]
fn a_range_missing_its_low_end_is_a_parse_error() {
    let result = crate::test_support::parse_program_la("sit saturatus<u32, ‥8> x ← 1\n");
    assert!(!result.success(), "a low end is always written");
}

/// The English surface refuses the same malformed ranges: a one-sided range
/// fails by the same issue identity as the Latin surface, and a missing low
/// end is a parse error, never a silent half-range. Both sources use only
/// words the en pack maps.
#[test]
fn malformed_ranges_are_refused_in_en() {
    let one_sided = parse_en("let saturating<u32, 0…> x ← 1\n");
    assert!(
        one_sided
            .errors
            .iter()
            .any(|err| crate::test_support::has_id(
                err,
                radix_diagnostics::DiagnosticId::RangeBoundRequired
            )),
        "expected range_bound_required, got {:?}",
        one_sided.errors
    );
    assert!(
        !parse_en("let trapping<u32, ‥8> x ← 1\n").success(),
        "a low end is always written"
    );
}

#[test]
fn a_range_does_not_displace_the_size_argument_of_other_heads() {
    // `list<signed, size 4>` style arguments stay types and sizes; only `lo‥hi` is a
    // range slot.
    let result = parse_ok_la("sit lista<signatus> xs ← [1, 2]\n");
    let program = result.program.as_ref().expect("program");
    let StmtKind::Var(decl) = &program.statements[0].kind else {
        panic!("expected a binding");
    };
    let ty = decl.ty.as_ref().expect("annotation");
    let TypeExprKind::Named(_, args) = &ty.kind else {
        panic!("expected a named type: {:?}", ty.kind);
    };
    assert!(
        args.iter()
            .all(|arg| !matches!(arg, GenericArgExpr::Range(_)))
    );
}

fn list_args(source: &str) -> Vec<GenericArgExpr> {
    let result = parse_ok_la(source);
    let program = result.program.as_ref().expect("program");
    let StmtKind::Var(decl) = &program.statements[0].kind else {
        panic!("expected a binding");
    };
    let ty = decl.ty.as_ref().expect("annotation");
    let TypeExprKind::Named(_, args) = &ty.kind else {
        panic!("expected a named type: {:?}", ty.kind);
    };
    args.clone()
}

#[test]
fn a_range_after_size_is_a_sized_range_on_a_list() {
    for (source, kind) in [
        (
            "sit lista<signatus, magnitudo 1…8> xs ← [1]\n",
            RangeKind::Inclusive,
        ),
        (
            "sit lista<signatus, magnitudo 1‥8> xs ← [1]\n",
            RangeKind::Exclusive,
        ),
    ] {
        let args = list_args(source);
        let GenericArgExpr::Range(range) = &args[1] else {
            panic!("expected a range slot: {:?}", args[1]);
        };
        assert!(range.sized, "the size marker covers the range");
        assert_eq!(literal(&range.lo), 1);
        assert_eq!(literal(&range.hi), 8);
        assert!(matches!(
            (range.kind, kind),
            (RangeKind::Inclusive, RangeKind::Inclusive)
                | (RangeKind::Exclusive, RangeKind::Exclusive)
        ));
    }
}

#[test]
fn a_bare_range_on_a_list_is_not_sized() {
    let args = list_args("sit lista<signatus, 1…8> xs ← [1]\n");
    let GenericArgExpr::Range(range) = &args[1] else {
        panic!("expected a range slot: {:?}", args[1]);
    };
    assert!(!range.sized);
}

#[test]
fn size_before_a_single_count_is_a_lift_not_a_range() {
    let args = list_args("sit lista<signatus, magnitudo 4> xs ← [1]\n");
    assert!(matches!(args[1], GenericArgExpr::Size(_)), "{:?}", args[1]);
}

/// English surface pack for the spacing tests: the en words these sources
/// use, mapped to their Latin registry identities.
struct EnRangePack;

impl KeywordPack for EnRangePack {
    fn pack_id(&self) -> &'static str {
        "en-range-test"
    }

    fn keyword_token_kind(&self, _text: &str) -> Option<TokenKind> {
        None
    }

    fn keyword_latin_key(&self, text: &str) -> Option<&str> {
        match text {
            "let" => Some("sit"),
            "size" => Some("magnitudo"),
            _ => None,
        }
    }

    fn type_latin_key(&self, text: &str) -> Option<&str> {
        match text {
            "signed" => Some("signatus"),
            "list" => Some("lista"),
            "trapping" => Some("exactus"),
            "saturating" => Some("saturatus"),
            _ => None,
        }
    }

    fn keyword_suggestion(&self, _text: &str) -> Option<String> {
        None
    }
}

fn parse_en(source: &str) -> ParseResult {
    parse(lex_with_locale_pack(source, &EnRangePack))
}

/// The range slot of a one-binding program, by kind.
fn policy_range(result: ParseResult, context: &str) -> (RangeBoundExpr, RangeBoundExpr, RangeKind) {
    let program = result
        .program
        .as_ref()
        .unwrap_or_else(|| panic!("program parses: {context}"));
    let StmtKind::Var(decl) = &program.statements[0].kind else {
        panic!("expected a binding: {context}");
    };
    let ty = decl.ty.as_ref().expect("annotation");
    let TypeExprKind::Named(_, args) = &ty.kind else {
        panic!("expected a named type: {context}");
    };
    let GenericArgExpr::Range(range) = args
        .iter()
        .find(|arg| matches!(arg, GenericArgExpr::Range(_)))
        .unwrap_or_else(|| panic!("expected a range slot: {context}"))
    else {
        unreachable!("filtered above");
    };
    (range.lo.clone(), range.hi.clone(), range.kind)
}

/// The formatter prints every range glyph space-padded in type positions, and the grammar's range_argument
/// is a token sequence — so the spaced form already parses beside the tight
/// one, in every locale. Both spellings must yield the same range.
#[test]
fn spaced_and_tight_policy_ranges_parse_the_same_in_la() {
    for (source, lo_want, hi_want, kind_want) in [
        (
            "sit exactus<i32, -2‥3> x ← 1\n",
            -2,
            3,
            RangeKind::Exclusive,
        ),
        (
            "sit exactus<i32, -2 ‥ 3> x ← 1\n",
            -2,
            3,
            RangeKind::Exclusive,
        ),
        (
            "sit saturatus<u8, 0…255> x ← 1\n",
            0,
            255,
            RangeKind::Inclusive,
        ),
        (
            "sit saturatus<u8, 0 … 255> x ← 1\n",
            0,
            255,
            RangeKind::Inclusive,
        ),
    ] {
        let (lo, hi, kind) = policy_range(parse_ok_la(source), source);
        assert_eq!(literal(&lo), lo_want, "{source}");
        assert_eq!(literal(&hi), hi_want, "{source}");
        assert!(
            matches!(
                (kind, kind_want),
                (RangeKind::Exclusive, RangeKind::Exclusive)
                    | (RangeKind::Inclusive, RangeKind::Inclusive)
            ),
            "{source}"
        );
    }
}

#[test]
fn spaced_and_tight_policy_ranges_parse_the_same_in_en() {
    for (source, lo_want, hi_want, kind_want) in [
        (
            "let trapping<i32, -2‥3> x ← 1\n",
            -2,
            3,
            RangeKind::Exclusive,
        ),
        (
            "let trapping<i32, -2 ‥ 3> x ← 1\n",
            -2,
            3,
            RangeKind::Exclusive,
        ),
        (
            "let saturating<u8, 0…255> x ← 1\n",
            0,
            255,
            RangeKind::Inclusive,
        ),
        (
            "let saturating<u8, 0 … 255> x ← 1\n",
            0,
            255,
            RangeKind::Inclusive,
        ),
    ] {
        let (lo, hi, kind) = policy_range(parse_en(source), source);
        assert_eq!(literal(&lo), lo_want, "{source}");
        assert_eq!(literal(&hi), hi_want, "{source}");
        assert!(
            matches!(
                (kind, kind_want),
                (RangeKind::Exclusive, RangeKind::Exclusive)
                    | (RangeKind::Inclusive, RangeKind::Inclusive)
            ),
            "{source}"
        );
    }
}

#[test]
fn spaced_and_tight_list_size_ranges_parse_the_same_in_la() {
    for (source, kind_want) in [
        (
            "sit lista<signatus, magnitudo 1…8> xs ← [1]\n",
            RangeKind::Inclusive,
        ),
        (
            "sit lista<signatus, magnitudo 1 … 8> xs ← [1]\n",
            RangeKind::Inclusive,
        ),
        (
            "sit lista<signatus, magnitudo 1‥8> xs ← [1]\n",
            RangeKind::Exclusive,
        ),
        (
            "sit lista<signatus, magnitudo 1 ‥ 8> xs ← [1]\n",
            RangeKind::Exclusive,
        ),
    ] {
        let (lo, hi, kind) = policy_range(parse_ok_la(source), source);
        assert_eq!(literal(&lo), 1, "{source}");
        assert_eq!(literal(&hi), 8, "{source}");
        assert!(
            matches!(
                (kind, kind_want),
                (RangeKind::Exclusive, RangeKind::Exclusive)
                    | (RangeKind::Inclusive, RangeKind::Inclusive)
            ),
            "{source}"
        );
    }
}

#[test]
fn spaced_and_tight_list_size_ranges_parse_the_same_in_en() {
    for (source, kind_want) in [
        (
            "let list<signed, size 1…8> xs ← [1]\n",
            RangeKind::Inclusive,
        ),
        (
            "let list<signed, size 1 … 8> xs ← [1]\n",
            RangeKind::Inclusive,
        ),
        (
            "let list<signed, size 1‥8> xs ← [1]\n",
            RangeKind::Exclusive,
        ),
        (
            "let list<signed, size 1 ‥ 8> xs ← [1]\n",
            RangeKind::Exclusive,
        ),
    ] {
        let (lo, hi, kind) = policy_range(parse_en(source), source);
        assert_eq!(literal(&lo), 1, "{source}");
        assert_eq!(literal(&hi), 8, "{source}");
        assert!(
            matches!(
                (kind, kind_want),
                (RangeKind::Exclusive, RangeKind::Exclusive)
                    | (RangeKind::Inclusive, RangeKind::Inclusive)
            ),
            "{source}"
        );
    }
}

#[test]
fn size_witness_range_parsed_affine_ends_lower_with_resolved_snapshots() {
    let parsed = parse_ok_la("sit exactus<i32, A + 1 ‥ B - 1> x ← 1\n");
    let program = parsed.program.as_ref().expect("program");
    let StmtKind::Var(decl) = &program.statements[0].kind else {
        panic!("expected a declaration");
    };
    let TypeExprKind::Named(_, params) = &decl.ty.as_ref().expect("annotation").kind else {
        panic!("expected a named type");
    };
    let mut types = radix_types::TypeTable::new();
    let ty = radix_types::lower_ranged_word_with_sizes(
        radix_types::IntPolicy::Trapping,
        params,
        &parsed.interner,
        &mut types,
        &mut |ident| match parsed.interner.resolve(ident.name) {
            "A" => Some(2),
            "B" => Some(8),
            _ => None,
        },
        &mut |_| None,
        &mut |issue| panic!("unexpected lowering issue: {issue:?}"),
    )
    .expect("ranged syntax");
    assert_eq!(
        types.ranged_int_parts(ty),
        Some((
            radix_types::IntPolicy::Trapping,
            radix_types::NumericWidth::I32,
            3,
            6
        ))
    );
}

#[test]
fn a_float_bound_parses_in_a_ranged_policy() {
    let (lo, hi, kind) = policy_range(
        parse_en("let trapping<f32, 0.0…1.0> x ← 0.0\n"),
        "trapping<f32, 0.0…1.0>",
    );
    assert!(matches!(lo, RangeBoundExpr::Float { value, .. } if value == 0.0));
    assert!(matches!(hi, RangeBoundExpr::Float { value, .. } if value == 1.0));
    assert!(matches!(kind, RangeKind::Inclusive));
}

#[test]
fn a_negative_float_bound_keeps_its_sign() {
    let result = parse_en("let saturating<f64, -1.5‥∞> x ← 0.0\n");
    assert!(result.success(), "parse errors: {:?}", result.errors);
    let text = {
        let program = result.program.as_ref().expect("program");
        let StmtKind::Var(decl) = &program.statements[0].kind else {
            panic!("expected a binding: {:?}", program.statements[0].kind);
        };
        let ty = decl.ty.as_ref().expect("annotation");
        let TypeExprKind::Named(_, args) = &ty.kind else {
            panic!("expected a named type: {:?}", ty.kind);
        };
        let GenericArgExpr::Range(range) = &args[1] else {
            panic!("expected a range slot: {:?}", args[1]);
        };
        let RangeBoundExpr::Float { value, text, .. } = range.lo else {
            panic!("expected a float bound: {:?}", range.lo);
        };
        assert_eq!(value, -1.5);
        assert!(matches!(
            range.hi,
            RangeBoundExpr::Unbounded {
                negative: false,
                ..
            }
        ));
        assert!(matches!(range.kind, RangeKind::Exclusive));
        text
    };
    assert_eq!(result.interner.resolve(text), "-1.5");
}
