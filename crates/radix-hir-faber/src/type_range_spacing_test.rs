//! Range-spacing law for type positions: the `‥`/`…` glyphs are always space-padded wherever they
//! print, extending the 2026-10-17 expression law (`intervallum_spacing_test`)
//! to ranged policies and list length ranges. Tight input still parses; only
//! the formatter's canonical output changes.

use crate::{FaberCodegen, KeywordSurface, TypeBindingKind};
use handroll::FxHashMap;
use radix_hir::{
    DefId, HirOwnerRef, HirRangeArgument, HirRangeBound, HirTypeForm, HirTypeFormArg,
    HirTypeFormHead, HirTypeSite, HirTypeSlot,
};
use radix_lexer::{Interner, Symbol, TokenKind};
use radix_syntax::TypeFormLevel;
use radix_types::{CollectionKind, IntPolicy, NumericWidth, Primitive, TypeId, TypeTable};

/// Latin reader surface (`la`): the canonical built-in vocabulary.
struct LaSurface;

impl KeywordSurface for LaSurface {
    fn keyword(&self, kind: TokenKind) -> &str {
        match kind {
            TokenKind::Magnitudo => "magnitudo",
            other => panic!("unexpected keyword: {other:?}"),
        }
    }

    fn type_surface(&self, kind: TypeBindingKind) -> &str {
        match kind {
            TypeBindingKind::Primitive(Primitive::Numerus) => "numerus",
            TypeBindingKind::TrappingWord => "exactus",
            TypeBindingKind::SaturatingWord => "saturatus",
            TypeBindingKind::ModularWord => "modulus",
            TypeBindingKind::Collection(CollectionKind::Lista) => "lista",
            other => panic!("unexpected type binding: {other:?}"),
        }
    }
}

/// English reader surface: built-in vocabulary projects (`list` → `list`,
/// `number` → `int`); the size lift is `size`.
struct EnSurface;

impl KeywordSurface for EnSurface {
    fn keyword(&self, kind: TokenKind) -> &str {
        match kind {
            TokenKind::Magnitudo => "size",
            other => panic!("unexpected keyword: {other:?}"),
        }
    }

    fn contextual_keyword(&self, latin_key: &'static str) -> &str {
        match latin_key {
            "modulus" => "wrapping",
            other => other,
        }
    }

    fn type_surface(&self, kind: TypeBindingKind) -> &str {
        match kind {
            TypeBindingKind::Primitive(Primitive::Numerus) => "int",
            TypeBindingKind::TrappingWord => "trapping",
            TypeBindingKind::SaturatingWord => "saturating",
            TypeBindingKind::ModularWord => "wrapping",
            TypeBindingKind::Collection(CollectionKind::Lista) => "list",
            other => panic!("unexpected type binding: {other:?}"),
        }
    }
}

struct Fixture {
    types: TypeTable,
    interner: Interner,
    /// `trapping<i32, -2 ‥ 3>`: inclusive witness ends -2..2.
    trapping_cell: TypeId,
    /// `saturating<u8, 0 … 255>`: the whole width, so the witness is the bare
    /// policy word and only the authored form keeps the range.
    saturating_word: TypeId,
    /// `wrapping<u32, 0 ‥ 6>`: the third policy word, with witness ends `0..=5`.
    wrapping_cell: TypeId,
    /// `trapping<u64, 1 … 18446744073709551615>` (written `1‥∞`): the witness
    /// ends touch the top of the width, so no exclusive spelling exists.
    top_u64_cell: TypeId,
    /// `list<int, size 1 … 8>`.
    ranged_list: TypeId,
    /// `list<int, size 1 … ∞>`.
    open_list: TypeId,
    plain_int: TypeId,
}

impl Fixture {
    fn new() -> Self {
        let mut types = TypeTable::new();
        let trapping_cell = types.ranged_int(IntPolicy::Trapping, NumericWidth::I32, -2, 2);
        let saturating_word = types.ranged_int(IntPolicy::Saturating, NumericWidth::U8, 0, 255);
        let wrapping_cell = types.ranged_int(IntPolicy::Wrapping, NumericWidth::U32, 0, 5);
        let top_u64_cell = types.ranged_int(
            IntPolicy::Trapping,
            NumericWidth::U64,
            1,
            i128::from(u64::MAX),
        );
        let plain_int = types.primitive(Primitive::Numerus);
        let ranged_list = types.ranged_array(plain_int, 1, Some(8));
        let open_list = types.ranged_array(plain_int, 1, None);
        Self {
            types,
            interner: Interner::new(),
            trapping_cell,
            saturating_word,
            wrapping_cell,
            top_u64_cell,
            ranged_list,
            open_list,
            plain_int,
        }
    }

    fn symbol(&mut self, name: &str) -> Symbol {
        self.interner.intern(name)
    }

    fn codegen(&self) -> FaberCodegen<'_> {
        FaberCodegen::new(&self.types, &self.interner)
    }
}

fn declared_site(def: u32) -> HirTypeSite {
    HirTypeSite {
        owner: HirOwnerRef::Def(DefId(def)),
        slot: HirTypeSlot::Declared,
    }
}

fn semantic_form(level: TypeFormLevel, ty: TypeId, args: Vec<HirTypeFormArg>) -> HirTypeForm {
    HirTypeForm {
        ty,
        head: HirTypeFormHead::Semantic(level),
        args,
        label: None,
    }
}

fn type_arg(form: HirTypeForm) -> HirTypeFormArg {
    HirTypeFormArg::Type(Box::new(form))
}

fn literal_range(lo: &str, hi: &str, inclusive: bool) -> HirTypeFormArg {
    HirTypeFormArg::Range(HirRangeArgument {
        lo: HirRangeBound::Literal(lo.to_owned()),
        hi: HirRangeBound::Literal(hi.to_owned()),
        inclusive,
    })
}

/// The canonical (form-less) ranged-policy cell pads its glyph: the fallback
/// printer spells the half-open form `lo ‥ hi + 1`.
#[test]
fn canonical_ranged_policy_prints_space_padded() {
    let fx = Fixture::new();
    let codegen = fx.codegen();
    assert_eq!(
        codegen.type_to_faber(fx.trapping_cell, &FxHashMap::default(), &EnSurface),
        "trapping<i32, -2 ‥ 3>"
    );
    assert_eq!(
        codegen.type_to_faber(fx.trapping_cell, &FxHashMap::default(), &LaSurface),
        "exactus<i32, -2 ‥ 3>"
    );
}

/// An authored range keeps its written glyph and bounds, padded: the
/// whole-width `saturating<u8, 0 … 255>` cell carries the range only in its
/// authored form (the witness is the bare policy word).
#[test]
fn authored_policy_range_prints_space_padded() {
    let fx = Fixture::new();
    // `saturatus` keeps the LONG level (the parser marks only `exactus`
    // POLICY); the width child is the witness, the range is the one arg.
    let form = semantic_form(
        TypeFormLevel::LONG,
        fx.saturating_word,
        vec![literal_range("0", "255", true)],
    );
    let mut codegen = fx.codegen();
    codegen.authored_type_forms.insert(declared_site(1), form);
    assert_eq!(
        codegen
            .type_to_faber_at(
                &declared_site(1),
                fx.saturating_word,
                &FxHashMap::default(),
                &EnSurface
            )
            .expect("renders"),
        "saturating<u8, 0 … 255>"
    );
    assert_eq!(
        codegen
            .type_to_faber_at(
                &declared_site(1),
                fx.saturating_word,
                &FxHashMap::default(),
                &LaSurface
            )
            .expect("renders"),
        "saturatus<u8, 0 … 255>"
    );
}

/// An authored exclusive range over a narrowed cell also prints padded, and a
/// named bound is padded like any other endpoint.
#[test]
fn authored_exclusive_and_named_bounds_print_space_padded() {
    let mut fx = Fixture::new();
    let form = semantic_form(
        TypeFormLevel::POLICY,
        fx.trapping_cell,
        vec![literal_range("-2", "3", false)],
    );
    let mut codegen = fx.codegen();
    codegen.authored_type_forms.insert(declared_site(1), form);
    assert_eq!(
        codegen
            .type_to_faber_at(
                &declared_site(1),
                fx.trapping_cell,
                &FxHashMap::default(),
                &EnSurface
            )
            .expect("renders"),
        "trapping<i32, -2 ‥ 3>"
    );

    let w = fx.symbol("W");
    let form = semantic_form(
        TypeFormLevel::POLICY,
        fx.trapping_cell,
        vec![HirTypeFormArg::Range(HirRangeArgument {
            lo: HirRangeBound::Literal("0".to_owned()),
            hi: HirRangeBound::Name {
                name: w,
                lifted: false,
            },
            inclusive: false,
        })],
    );
    let mut codegen = fx.codegen();
    codegen.authored_type_forms.insert(declared_site(1), form);
    assert_eq!(
        codegen
            .type_to_faber_at(
                &declared_site(1),
                fx.trapping_cell,
                &FxHashMap::default(),
                &EnSurface
            )
            .expect("renders"),
        "trapping<i32, 0 ‥ W>"
    );

    let form = semantic_form(
        TypeFormLevel::POLICY,
        fx.trapping_cell,
        vec![HirTypeFormArg::Range(HirRangeArgument {
            lo: HirRangeBound::Literal("0".to_owned()),
            hi: HirRangeBound::Affine {
                name: w,
                lifted: true,
                offset: -1,
            },
            inclusive: false,
        })],
    );
    let mut codegen = fx.codegen();
    codegen.authored_type_forms.insert(declared_site(1), form);
    assert_eq!(
        codegen
            .type_to_faber_at(
                &declared_site(1),
                fx.trapping_cell,
                &FxHashMap::default(),
                &EnSurface
            )
            .expect("renders"),
        "trapping<i32, 0 ‥ size W - 1>"
    );
}

/// A wrapping cell prints the third policy word with its padded half-open
/// range: `0 ‥ 6` for the witness ends `0..=5`.
#[test]
fn canonical_wrapping_policy_prints_space_padded() {
    let fx = Fixture::new();
    let codegen = fx.codegen();
    assert_eq!(
        codegen.type_to_faber(fx.wrapping_cell, &FxHashMap::default(), &EnSurface),
        "wrapping<u32, 0 ‥ 6>"
    );
    assert_eq!(
        codegen.type_to_faber(fx.wrapping_cell, &FxHashMap::default(), &LaSurface),
        "modulus<u32, 0 ‥ 6>"
    );
}

/// A range whose witness ends touch the top of the width (`1‥∞` over `u64`)
/// has no exclusive spelling: the fallback printer keeps the inclusive glyph
/// instead of printing a `hi + 1` end the width could not store.
#[test]
fn the_u64_top_fallback_prints_the_inclusive_glyph() {
    let fx = Fixture::new();
    let codegen = fx.codegen();
    assert_eq!(
        codegen.type_to_faber(fx.top_u64_cell, &FxHashMap::default(), &EnSurface),
        "trapping<u64, 1 … 18446744073709551615>"
    );
    assert_eq!(
        codegen.type_to_faber(fx.top_u64_cell, &FxHashMap::default(), &LaSurface),
        "exactus<u64, 1 … 18446744073709551615>"
    );
}

/// The canonical list length range pads its glyph, `size`/`magnitudo`
/// included: `list<int, size 1 … 8>` and the open `size 1 … ∞`.
#[test]
fn canonical_list_length_range_prints_space_padded() {
    let fx = Fixture::new();
    let codegen = fx.codegen();
    assert_eq!(
        codegen.type_to_faber(fx.ranged_list, &FxHashMap::default(), &EnSurface),
        "list<int, size 1 … 8>"
    );
    assert_eq!(
        codegen.type_to_faber(fx.ranged_list, &FxHashMap::default(), &LaSurface),
        "lista<numerus, magnitudo 1 … 8>"
    );
    assert_eq!(
        codegen.type_to_faber(fx.open_list, &FxHashMap::default(), &EnSurface),
        "list<int, size 1 … ∞>"
    );
    assert_eq!(
        codegen.type_to_faber(fx.open_list, &FxHashMap::default(), &LaSurface),
        "lista<numerus, magnitudo 1 … ∞>"
    );
}

/// An authored list range keeps its written glyph and bounds, padded: the
/// authored form rides the list witness as an element child plus a range
/// argument.
#[test]
fn authored_list_range_prints_space_padded() {
    let fx = Fixture::new();
    let form = semantic_form(
        TypeFormLevel::LONG,
        fx.ranged_list,
        vec![
            type_arg(semantic_form(TypeFormLevel::LONG, fx.plain_int, Vec::new())),
            literal_range("1", "8", true),
        ],
    );
    let mut codegen = fx.codegen();
    codegen.authored_type_forms.insert(declared_site(1), form);
    assert_eq!(
        codegen
            .type_to_faber_at(
                &declared_site(1),
                fx.ranged_list,
                &FxHashMap::default(),
                &EnSurface
            )
            .expect("renders"),
        "list<int, size 1 … 8>"
    );
    assert_eq!(
        codegen
            .type_to_faber_at(
                &declared_site(1),
                fx.ranged_list,
                &FxHashMap::default(),
                &LaSurface
            )
            .expect("renders"),
        "lista<numerus, magnitudo 1 … 8>"
    );
}
