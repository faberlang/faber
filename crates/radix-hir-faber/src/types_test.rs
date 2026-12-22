use super::*;
use crate::{FaberCodegen, KeywordSurface, TypeBindingKind, empty_presentation};
use radix_hir::{
    DefId, HirBlock, HirExpression, HirExpressionKind, HirFunction, HirId, HirItem, HirItemKind,
    HirLiteral, HirLocal, HirModule, HirPattern, HirPresentation, HirStatement, HirStatementKind,
};
use radix_lexer::{Interner, Span, TokenKind};
use radix_types::TypeTable;

/// Minimal Latin surface so the leaf crate can unit-test without the façade pack.
struct LatinSurface;

impl KeywordSurface for LatinSurface {
    fn keyword(&self, kind: TokenKind) -> &str {
        match kind {
            TokenKind::Fiet => "fiet",
            TokenKind::Fiunt => "fiunt",
            TokenKind::Incipit => "incipit",
            TokenKind::Argumenta => "argumenta",
            TokenKind::De => "de",
            TokenKind::In => "in",
            TokenKind::Own => "own",
            TokenKind::Copy => "copy",
            TokenKind::Functio => "functio",
            TokenKind::Redde => "redde",
            TokenKind::Secus => "secus",
            TokenKind::Si => "si",
            TokenKind::Sin => "sin",
            TokenKind::Ergo => "ergo",
            TokenKind::Sit => "sit",
            TokenKind::Fixum => "fixum",
            TokenKind::Cape => "cape",
            TokenKind::Fac => "fac",
            TokenKind::Discerne => "discerne",
            TokenKind::Omnia => "omnia",
            TokenKind::Casu => "casu",
            TokenKind::Ut => "ut",
            TokenKind::Verum => "verum",
            TokenKind::Falsum => "falsum",
            TokenKind::Importa => "importa",
            TokenKind::Ex => "ex",
            TokenKind::Publica => "publica",
            TokenKind::Privata => "privata",
            TokenKind::Sparge => "sparge",
            TokenKind::Lege => "lege",
            TokenKind::Rumpe => "rumpe",
            TokenKind::Vide => "vide",
            TokenKind::Mone => "mone",
            TokenKind::Nota => "nota",
            TokenKind::Adfirma => "adfirma",
            TokenKind::Requirit => "requirit",
            TokenKind::Reice => "reice",
            TokenKind::Mori => "mori",
            TokenKind::Iace => "iace",
            TokenKind::Finge => "finge",
            TokenKind::Cede => "cede",
            TokenKind::Tacet => "tacet",
            TokenKind::Perge => "perge",
            TokenKind::Custodi => "custodi",
            TokenKind::Varia => "varia",
            TokenKind::Itera => "itera",
            TokenKind::Nulla => "nihil",
            TokenKind::Non => "non",
            TokenKind::Est => "est",
            TokenKind::Sponte => "sponte",
            TokenKind::Vel => "vel",
            TokenKind::Scriptum => "scriptum",
            TokenKind::Proba => "proba",
            TokenKind::Omitte => "omitte",
            TokenKind::Futurum => "futurum",
            TokenKind::Solum => "solum",
            TokenKind::Tag => "tag",
            TokenKind::Temporis => "temporis",
            TokenKind::Metior => "metior",
            TokenKind::Repete => "repete",
            TokenKind::Fragilis => "fragilis",
            TokenKind::SolumIn => "solum_in",
            TokenKind::Magnitudo => "magnitudo",
            TokenKind::Per => "per",
            TokenKind::Ad => "ad",
            TokenKind::Genus => "genus",
            TokenKind::Discretio => "discretio",
            TokenKind::Implendum => "implendum",
            TokenKind::Typus => "typus",
            TokenKind::Implet => "implet",
            TokenKind::Generis => "generis",
            TokenKind::Ordo => "ordo",
            TokenKind::Schema => "schema",
            TokenKind::Columna => "columna",
            _ => "?",
        }
    }

    fn type_surface(&self, kind: TypeBindingKind) -> &str {
        match kind {
            TypeBindingKind::Primitive(Primitive::String) => "textus",
            TypeBindingKind::ParamSigned => "signatus",
            TypeBindingKind::Primitive(Primitive::Int) => "signatus",
            TypeBindingKind::Primitive(Primitive::Float) => "fractus",
            TypeBindingKind::Primitive(Primitive::Bool) => "bivalens",
            TypeBindingKind::Primitive(Primitive::None) => "nihil",
            TypeBindingKind::Primitive(Primitive::Void) => "vacuum",
            TypeBindingKind::Primitive(Primitive::Value) => "valor",
            TypeBindingKind::Primitive(Primitive::Ascii) => "ascii",
            TypeBindingKind::Primitive(Primitive::Bytes) => "octeti",
            TypeBindingKind::Primitive(Primitive::Instant) => "instans",
            TypeBindingKind::Collection(CollectionKind::List) => "lista",
            TypeBindingKind::Collection(CollectionKind::Queue) => "queue",
            TypeBindingKind::Collection(CollectionKind::Stack) => "stack",
            TypeBindingKind::Collection(CollectionKind::Map) => "tabula",
            TypeBindingKind::Collection(CollectionKind::Set) => "copia",
            TypeBindingKind::Collection(CollectionKind::Promise) => "fiet",
            TypeBindingKind::Collection(CollectionKind::Cursor) => "fiunt",
            TypeBindingKind::TensorFamily(TensorFamilyKind::Tensor) => "tensor",
            TypeBindingKind::TensorFamily(TensorFamilyKind::Vector) => "vector",
            TypeBindingKind::TensorFamily(TensorFamilyKind::Matrix) => "matrix",
            TypeBindingKind::TensorFamily(TensorFamilyKind::Sparse) => "sparsa",
            TypeBindingKind::TensorFamily(TensorFamilyKind::Atomic) => "atomic",
            TypeBindingKind::TensorFamily(TensorFamilyKind::Range) => "intervallum",
            TypeBindingKind::ModularWord => "modulus",
            TypeBindingKind::Ratio => "ratio",
            TypeBindingKind::Words => "verba",
            TypeBindingKind::Pages => "paginae",
            _ => "ignotum",
        }
    }
}

#[test]
fn type_to_faber_prints_imported_qualified_spelling() {
    // Regression: an imported nominal (`base.Vector3`) has no local def
    // name, so the emitter printed the `def_N` fallback. The qualified
    // spelling carried from the import contract must win.
    let mut types = TypeTable::new();
    let names = FxHashMap::default();
    let interner = Interner::new();
    let surface = LatinSurface;

    let type_id = types.intern(Type::Struct(DefId(0x9000_0001)));
    let mut codegen = FaberCodegen::new(&types, &interner);
    codegen
        .imported
        .types
        .insert(type_id, "base.Vector3".to_owned());
    assert_eq!(
        codegen.type_to_faber(type_id, &names, &surface),
        "base.Vector3"
    );
}

#[test]
fn type_to_faber_renders_intervallum_step() {
    let mut types = TypeTable::new();
    let names = FxHashMap::default();
    let interner = Interner::new();
    let surface = LatinSurface;

    let number = types.primitive(Primitive::Int);
    let step_two = types.intern_index(radix_types::IndexExpr::Literal(2));
    let step_one = types.intern_index(radix_types::IndexExpr::Literal(1));
    let stepped = types.intervallum_with_step(number, step_two);
    let bare = types.intervallum(number);
    let explicit_one = types.intervallum_with_step(number, step_one);
    let codegen = FaberCodegen::new(&types, &interner);

    assert_eq!(
        codegen.type_to_faber(stepped, &names, &surface),
        "intervallum<signatus, 2>"
    );
    // Step 1 is canonical silence: bare and explicit `1` share one spelling.
    assert_eq!(
        codegen.type_to_faber(bare, &names, &surface),
        "intervallum<signatus>"
    );
    assert_eq!(
        codegen.type_to_faber(explicit_one, &names, &surface),
        "intervallum<signatus>"
    );
}

#[test]
fn flatten_option_strips_nested_wrappers() {
    let mut types = TypeTable::new();
    let text = types.primitive(Primitive::String);
    let once = types.option(text);
    let twice = types.option(once);
    let interner = Interner::new();
    let codegen = FaberCodegen::new(&types, &interner);
    assert_eq!(codegen.flatten_option(twice), text);
    assert_eq!(codegen.flatten_option(text), text);
}

#[test]
fn emit_empty_hir_program_succeeds() {
    let hir = HirModule {
        items: Vec::new(),
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let types = TypeTable::new();
    let interner = Interner::new();
    let out = FaberCodegen::new(&types, &interner)
        .generate(&hir, &empty_presentation(), &LatinSurface)
        .expect("empty HIR must emit");
    assert!(
        out.code.is_empty(),
        "empty program should emit empty source, got {:?}",
        out.code
    );
}

// ── Tensor-family + vacua surface routing probe ───────────────────────

/// Probe surface that maps tensor-family and vacua identities to markers.
///
/// If the emitter printed hardcoded Latin, the markers would never appear.
struct ProbeSurface;

impl KeywordSurface for ProbeSurface {
    fn keyword(&self, _kind: TokenKind) -> &'static str {
        "kw"
    }

    fn contextual_keyword(&self, id: radix_lexer::KeywordId) -> &str {
        let latin_key = id.canonical_key();
        match latin_key {
            "vacua" => "VACUA_MARKER",
            key => key,
        }
    }

    fn type_surface(&self, kind: TypeBindingKind) -> &str {
        match kind {
            TypeBindingKind::TensorFamily(TensorFamilyKind::Tensor) => "TENSOR_MARKER",
            TypeBindingKind::TensorFamily(TensorFamilyKind::Vector) => "VECTOR_MARKER",
            TypeBindingKind::TensorFamily(TensorFamilyKind::Matrix) => "MATRIX_MARKER",
            TypeBindingKind::TensorFamily(TensorFamilyKind::Sparse) => "SPARSA_MARKER",
            TypeBindingKind::TensorFamily(TensorFamilyKind::Atomic) => "ATOMIC_MARKER",
            TypeBindingKind::TensorFamily(TensorFamilyKind::Range) => "INTERVALLUM_MARKER",
            TypeBindingKind::Primitive(Primitive::Int) => "signatus",
            _ => "ignotum",
        }
    }
}

#[test]
fn vacua_emit_uses_canonical_when_surface_spelling_is_bound() {
    // A collected binding that shares the marker surface does not divert
    // emission: the marker always prints the canonical surface. Re-parse
    // re-claims the spelling as the marker (null-like shadowing).
    let mut interner = Interner::new();
    let bound = interner.intern("VACUA_MARKER");
    let hir = HirModule {
        items: Vec::new(),
        entry: Some(HirBlock::simple(
            vec![HirStatement {
                id: HirId(1),
                kind: HirStatementKind::Local(HirLocal {
                    def_id: DefId(1),
                    name: bound,
                    ty: None,
                    init: Some(HirExpression {
                        id: HirId(2),
                        kind: HirExpressionKind::Empty,
                        ty: None,
                        span: span(),
                    }),
                    mutable: false,
                    is_await: false,
                    runtime_provided: false,
                    await_store: None,
                    size: radix_hir::HirLocalSize::None,
                }),
                span: span(),
            }],
            None,
            span(),
        )),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let types = TypeTable::new();
    let out = FaberCodegen::new(&types, &interner)
        .generate(&hir, &empty_presentation(), &ProbeSurface)
        .expect("shadowed vacua program must emit");
    assert!(
        out.code.contains("← VACUA_MARKER"),
        "Vacua emit must stay canonical when a same-spelled binding exists, got:\n{}",
        out.code
    );
    assert!(
        !out.code.contains("VACUA_ALIAS"),
        "Vacua emit must not fall back to a pack alias, got:\n{}",
        out.code
    );
}

fn span() -> Span {
    Span::default()
}

fn generate_faber(program: &HirModule, codegen: &mut FaberCodegen<'_>) -> String {
    generate_faber_with_presentation(program, &empty_presentation(), codegen)
}

fn generate_faber_with_presentation(
    program: &HirModule,
    presentation: &HirPresentation,
    codegen: &mut FaberCodegen<'_>,
) -> String {
    codegen
        .generate(program, presentation, &LatinSurface)
        .expect("codegen")
        .code
}

#[test]
fn record_type_renders_as_sorted_ratio() {
    let mut types = TypeTable::new();
    let names = FxHashMap::default();
    let mut interner = Interner::new();
    let surface = LatinSurface;

    let g = interner.intern("g");
    let w = interner.intern("w");
    let f32_ty = types.sized_numeric(Primitive::Float, radix_types::NumericWidth::F32);
    let number = types.primitive(Primitive::Int);
    let record = types.record([(w, number), (g, f32_ty)]);
    let codegen = FaberCodegen::new(&types, &interner);

    assert_eq!(
        codegen.type_to_faber(record, &names, &surface),
        "ratio<g: f32, w: signatus>"
    );
}

#[test]
fn closure_params_preserve_sponte_and_defaults() {
    let mut interner = Interner::new();
    let name_f = interner.intern("f");
    let name_x = interner.intern("x");
    let name_y = interner.intern("y");

    let types = TypeTable::new();
    let text = types.primitive(Primitive::String);

    let closure = HirExpression {
        id: HirId(10),
        kind: HirExpressionKind::Closure(
            vec![
                radix_hir::HirParam {
                    def_id: DefId(1),
                    name: name_x,
                    ty: text,
                    mode: radix_hir::HirParamMode::Owned,
                    optional: false,
                    sponte: false,
                    default: None,
                    span: span(),
                },
                radix_hir::HirParam {
                    def_id: DefId(2),
                    name: name_y,
                    ty: text,
                    mode: radix_hir::HirParamMode::Owned,
                    optional: true,
                    sponte: true,
                    default: Some(HirExpression {
                        id: HirId(20),
                        kind: HirExpressionKind::Literal(HirLiteral::String(
                            interner.intern("default"),
                        )),
                        ty: Some(text),
                        span: span(),
                    }),
                    span: span(),
                },
            ],
            Some(text),
            None,
            Box::new(HirExpression {
                id: HirId(30),
                kind: HirExpressionKind::Block(HirBlock {
                    statements: vec![],
                    expr: Some(Box::new(HirExpression {
                        id: HirId(31),
                        kind: HirExpressionKind::Path(DefId(1)),
                        ty: Some(text),
                        span: span(),
                    })),
                    span: span(),
                    ..Default::default()
                }),
                ty: Some(text),
                span: span(),
            }),
        ),
        ty: Some(text),
        span: span(),
    };

    let function = HirFunction {
        cli_args: None,
        name: name_f,
        type_params: Vec::new(),
        params: Vec::new(),
        ret_ty: Some(text),
        err_ty: None,
        body: Some(HirBlock {
            statements: vec![HirStatement {
                id: HirId(22),
                kind: HirStatementKind::Expr(closure),
                span: span(),
            }],
            expr: None,
            span: span(),
            ..Default::default()
        }),
        posture: radix_syntax::CallablePosture::SyncFinite,
        is_async: false,
        is_generator: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
        is_arena: false,
        is_kernel: false,
        field_walk_instance: false,
        field_walk_template: false,
        test: None,
    };

    let program = HirModule {
        items: vec![HirItem {
            annotations: Vec::new(),
            id: HirId(0),
            def_id: DefId(radix_types::USER_DEF_ID_BASE),
            kind: HirItemKind::Function(Box::new(function)),
            span: span(),
        }],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };

    let code = generate_faber(&program, &mut FaberCodegen::new(&types, &interner));
    assert!(
        code.contains("sponte"),
        "closure param with sponte must emit 'sponte', got:\n{code}"
    );
    assert!(
        code.contains("vel"),
        "closure param with default must emit 'vel', got:\n{code}"
    );
    assert!(
        code.contains("default"),
        "closure param default value must appear, got:\n{code}"
    );
}

// ── Emitter convert-defect regressions (VM-U3 / gradus S1) ──────────────

#[test]
fn imported_variant_pattern_uses_qualified_spelling() {
    // S1-U2 convert defect: a `discerne` arm matching an imported union
    // variant (`manifestum.Cognita`) re-emitted as the `def_N` fallback,
    // which the converted module re-parse rejected with SEM001. The
    // import contract's qualified spelling must win.
    let names = FxHashMap::default();
    let interner = Interner::new();
    let surface = LatinSurface;
    let types = TypeTable::new();
    let mut writer = radix_codegen_shared::CodeWriter::new();
    let variant_def = DefId(0x9000_0001);
    let mut codegen = FaberCodegen::new(&types, &interner);
    codegen
        .imported
        .defs
        .insert(variant_def, "manifestum.Cognita".to_owned());
    codegen.write_pattern(
        &HirPattern::Variant(variant_def, Vec::new()),
        &names,
        &surface,
        &mut writer,
    );
    assert_eq!(
        writer.as_str(),
        "manifestum.Cognita",
        "imported variant pattern must use the qualified spelling, not def_N"
    );
}

// ── ⇇ copy-into re-emission ─────────────────────────────────────────

// ── ⇇ sink-into re-emission ───────────────────────────────────────────

// ── Bounded type + marker-hole surface routing ─────────────────────────

#[test]
fn marker_hole_prints_its_family() {
    // A marker hole's family is identity (`instans<_>` is not `modulus<_>`);
    // re-emission must keep the family the semantic layer interned.
    let mut types = TypeTable::new();
    let names = FxHashMap::default();
    let interner = Interner::new();

    let holes = [
        (MarkerFamily::Wrapping, "modulus<_>"),
        (MarkerFamily::Instant, "instans<_>"),
    ]
    .map(|(family, expected)| {
        (
            types.intern(radix_types::Type::MarkerHole {
                family,
                var: radix_types::InferVar(0),
            }),
            expected,
        )
    });
    let codegen = FaberCodegen::new(&types, &interner);
    for (hole, expected) in holes {
        assert_eq!(codegen.type_to_faber(hole, &names, &LatinSurface), expected);
    }
}

// ── erratum carrier surface routing probe ───────────────────────────

#[test]
fn applied_user_type_size_arguments_keep_the_generic_marker() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let mut names = FxHashMap::default();
    let size_name = interner.intern("C");
    let size = types.intern_index(IndexExpr::Param(size_name));
    let def_id = DefId(radix_types::USER_DEF_ID_BASE + 1);
    let base = types.intern(Type::Struct(def_id));
    let applied = types.intern(Type::Applied(
        base,
        vec![radix_types::AppliedArg::Size(size)],
    ));
    names.insert(def_id, interner.intern("Session"));

    assert_eq!(
        FaberCodegen::new(&types, &interner).type_to_faber(applied, &names, &LatinSurface),
        "Session<magnitudo C>"
    );
}

#[test]
fn bounded_capacities_emit_canonical_bracket_syntax() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let names = FxHashMap::default();
    let int_ty = types.primitive(Primitive::Int);
    let f32_ty = types.sized_numeric(Primitive::Float, radix_types::NumericWidth::F32);
    let eight = types.intern_index(IndexExpr::Literal(8));
    let four = types.intern_index(IndexExpr::Literal(4));
    let hole = types.intern_index(IndexExpr::Unspecified);
    let sym_n = interner.intern("N");
    let param_n = types.intern_index(IndexExpr::Param(sym_n));
    let n_plus_1 = types.intern_index(IndexExpr::Affine {
        base: param_n,
        offset: 1,
    });
    let words_n = types.intern_index(IndexExpr::Scale {
        base: param_n,
        factor: 32,
    });

    let cases = [
        (types.bounded_textus(eight), "textus[8]"),
        (types.bounded_textus(hole), "textus[_]"),
        (types.bounded_textus(n_plus_1), "textus[N + 1]"),
        (types.bounded_ascii(eight), "ascii[8]"),
        (types.bounded_ascii(hole), "ascii[_]"),
        (types.vector_with_width(f32_ty, four), "vector<f32, [4]>"),
        (types.vector_with_width(f32_ty, hole), "vector<f32, [_]>"),
        (
            types.vector_with_width(f32_ty, n_plus_1),
            "vector<f32, [N + 1]>",
        ),
        (types.bounded_array(int_ty, eight), "lista<signatus, [8]>"),
        (types.bounded_array(int_ty, hole), "lista<signatus, [_]>"),
        (
            types.ranged_array(int_ty, 1, Some(8)),
            "lista<signatus, [1 … 8]>",
        ),
        (
            types.ranged_array(int_ty, 1, None),
            "lista<signatus, [1 … ∞]>",
        ),
        (types.bounded_octeti(four), "lista<b8, [4]>"),
        (types.bounded_queue(int_ty, eight), "queue<signatus, [8]>"),
        (types.bounded_queue(int_ty, hole), "queue<signatus, [_]>"),
        (types.bounded_stack(int_ty, eight), "stack<signatus, [8]>"),
        (types.bounded_stack(int_ty, hole), "stack<signatus, [_]>"),
        // words[N] unifies with bits[32 * N] and pages[N] uses bracket syntax.
        (types.symbolic_bits(words_n), "verba[N]"),
        (types.pages(param_n), "paginae[N]"),
        (types.pages(four), "paginae[4]"),
    ];

    let codegen = FaberCodegen::new(&types, &interner);
    for (ty, expected) in cases {
        assert_eq!(codegen.type_to_faber(ty, &names, &LatinSurface), expected);
    }
}

/// Probe surface that maps the `erratum` carrier identity to an English
/// marker. If the emitter printed the definition name, the marker would
/// never appear.
struct ErratumProbeSurface;

impl KeywordSurface for ErratumProbeSurface {
    fn keyword(&self, _kind: TokenKind) -> &'static str {
        "kw"
    }

    fn type_surface(&self, kind: TypeBindingKind) -> &str {
        match kind {
            TypeBindingKind::Erratum => "error",
            TypeBindingKind::ParamSigned => "signatus",
            _ => "ignotum",
        }
    }
}

#[test]
fn erratum_type_head_projects_through_the_pack_surface() {
    // `erratum` is a compiler-owned builtin genus, so its head must project
    // through the target pack (`error` in en) instead of re-emitting the
    // Latin definition name. A user genus that happens to be named
    // `erratum` keeps its own spelling.
    let mut types = TypeTable::new();
    let mut names = FxHashMap::default();
    let mut interner = Interner::new();
    let surface = ErratumProbeSurface;

    let number = types.primitive(Primitive::Int);
    let builtin_base = types.intern(Type::Struct(DefId(1)));
    let builtin = types.intern(Type::Applied(
        builtin_base,
        vec![radix_types::AppliedArg::Type(number)],
    ));
    names.insert(DefId(1), interner.intern("erratum"));

    let user_base = DefId(radix_types::USER_DEF_ID_BASE + 1);
    let user_head = types.intern(Type::Struct(user_base));
    let user = types.intern(Type::Applied(
        user_head,
        vec![radix_types::AppliedArg::Type(number)],
    ));
    names.insert(user_base, interner.intern("erratum"));

    let codegen = FaberCodegen::new(&types, &interner);
    assert_eq!(
        codegen.type_to_faber(builtin, &names, &surface),
        "error<signatus>"
    );
    assert_eq!(
        codegen.type_to_faber(user, &names, &surface),
        "erratum<signatus>"
    );
}
