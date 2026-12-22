//! Authored type-form registry + renderer tests (authored-type-forms ATF-6).
//!
//! Contract: `type_to_faber_at` renders the recorded form node-exactly
//! through the target keyword surface, falls back to the canonical spelling
//! when a site carries no form, and fails closed on malformed forms (witness
//! mismatch, illegal level, wrong child arity/kind).

use super::*;
use crate::{FaberCodegen, empty_presentation};
use radix_hir::{
    HirAuthoredTypeUse, HirBlock, HirExpression, HirExpressionKind, HirId, HirLiteral, HirLocal,
    HirModule, HirOwnerRef, HirStatement, HirStatementKind, HirTypeSlot,
};
use radix_lexer::{Span, TokenKind};
use radix_types::{IndexExpr, IndexVar, InferVar, NumericWidth, RuntimeExtentId, TypeTable};

/// Latin reader surface (`la`): the canonical built-in vocabulary.
struct LaSurface;

impl KeywordSurface for LaSurface {
    fn keyword(&self, kind: TokenKind) -> &'static str {
        if kind == TokenKind::Magnitudo {
            "magnitudo"
        } else {
            "kw"
        }
    }

    fn type_surface(&self, kind: TypeBindingKind) -> &str {
        match kind {
            TypeBindingKind::Primitive(Primitive::Int) => "signatus",
            TypeBindingKind::Primitive(Primitive::Float) => "fractus",
            TypeBindingKind::ParamSigned => "signatus",
            TypeBindingKind::ParamUnsigned => "insignatus",
            TypeBindingKind::Primitive(Primitive::String) => "textus",
            TypeBindingKind::Primitive(Primitive::Bytes) => "octeti",
            TypeBindingKind::Ratio => "ratio",
            TypeBindingKind::Words => "verba",
            TypeBindingKind::Pages => "paginae",
            TypeBindingKind::TrappingWord => "exactus",
            TypeBindingKind::SaturatingWord => "saturatus",
            TypeBindingKind::Collection(CollectionKind::List) => "lista",
            TypeBindingKind::Collection(CollectionKind::Map) => "tabula",
            TypeBindingKind::TensorFamily(TensorFamilyKind::Tensor) => "tensor",
            TypeBindingKind::TensorFamily(TensorFamilyKind::Vector) => "vector",
            TypeBindingKind::TensorFamily(TensorFamilyKind::Matrix) => "matrix",
            TypeBindingKind::TensorFamily(TensorFamilyKind::Sparse) => "sparsa",
            TypeBindingKind::TensorFamily(TensorFamilyKind::Range) => "intervallum",
            _ => "ignotum",
        }
    }
}

struct Fixture {
    types: TypeTable,
    interner: Interner,
    u32_ty: TypeId,
    f32_ty: TypeId,
    list_u32: TypeId,
}

fn fixture() -> Fixture {
    let mut types = TypeTable::new();
    let u32_ty = types.sized_numeric(Primitive::Int, NumericWidth::U32);
    let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let list_u32 = types.array(u32_ty);
    Fixture {
        interner: Interner::new(),
        u32_ty,
        f32_ty,
        list_u32,
        types,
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

fn codegen_with_forms(fx: &Fixture, forms: Vec<(HirTypeSite, HirTypeForm)>) -> FaberCodegen<'_> {
    let mut codegen = FaberCodegen::new(&fx.types, &fx.interner);
    codegen.presentation.authored_type_forms = forms.into_iter().collect();
    codegen
}

fn render_at(
    codegen: &FaberCodegen<'_>,
    site: &HirTypeSite,
    type_id: TypeId,
    surface: &impl KeywordSurface,
) -> String {
    codegen
        .type_to_faber_at(site, type_id, &FxHashMap::default(), surface)
        .expect("form must render")
}

fn short_width(ty: TypeId) -> HirTypeForm {
    semantic_form(TypeFormLevel::SHORT, ty, Vec::new())
}

/// An authored `iuncta` element label rides the child form and re-emits as
/// `label: type`; unlabeled slots keep the bare spelling.
#[test]
fn labeled_iuncta_elements_render_with_their_authored_labels() {
    let mut fx = fixture();
    let tuple_ty = fx.types.tuple(vec![fx.u32_ty, fx.f32_ty]);
    let mut labeled = semantic_form(TypeFormLevel::LONG, fx.u32_ty, Vec::new());
    labeled.label = Some(fx.interner.intern("gx"));
    let form = semantic_form(
        TypeFormLevel::LONG,
        tuple_ty,
        vec![type_arg(labeled), type_arg(short_width(fx.f32_ty))],
    );
    let site = declared_site(1);
    let codegen = codegen_with_forms(&fx, vec![(site.clone(), form)]);
    assert_eq!(
        render_at(&codegen, &site, tuple_ty, &LaSurface),
        "iuncta<gx: u32, f32>"
    );
}

#[test]
fn missing_presentation_falls_back_to_canonical() {
    let fx = fixture();
    let codegen = FaberCodegen::new(&fx.types, &fx.interner);
    let site = declared_site(1);

    // No form at the site: exact canonical/default spelling, including the
    // presentation-absent defaults (sized numerics are the bare width).
    assert_eq!(
        render_at(&codegen, &site, fx.list_u32, &LaSurface),
        "lista<u32>"
    );
    assert_eq!(
        codegen.type_to_faber(fx.list_u32, &FxHashMap::default(), &LaSurface),
        render_at(&codegen, &site, fx.list_u32, &LaSurface)
    );
    assert_eq!(render_at(&codegen, &site, fx.f32_ty, &LaSurface), "f32");
}

#[test]
fn named_generic_size_argument_keeps_its_kind_marker() {
    let mut fx = fixture();
    let def_id = DefId(radix_types::USER_DEF_ID_BASE + 1);
    let size_name = fx.interner.intern("C");
    let size = fx.types.intern_index(IndexExpr::Param(size_name));
    let base = fx.types.intern(Type::Struct(def_id));
    let applied = fx.types.intern(Type::Applied(
        base,
        vec![radix_types::AppliedArg::Size(size)],
    ));
    let head = fx.interner.intern("Session");
    let form = HirTypeForm {
        ty: applied,
        head: HirTypeFormHead::Named {
            def_id,
            path: vec![head],
        },
        args: vec![HirTypeFormArg::Size(size)],
        label: None,
    };
    let site = declared_site(1);
    let codegen = codegen_with_forms(&fx, vec![(site.clone(), form)]);

    assert_eq!(
        render_at(&codegen, &site, applied, &LaSurface),
        "Session<magnitudo C>"
    );
}

#[test]
fn generic_size_arguments_keep_extent_aware_marker_spelling() {
    let mut fx = fixture();
    let def_id = DefId(radix_types::USER_DEF_ID_BASE + 1);
    let head = fx.interner.intern("Session");
    let param_name = fx.interner.intern("C");
    let param = fx.types.intern_index(IndexExpr::Param(param_name));
    let affine = fx.types.intern_index(IndexExpr::Affine {
        base: param,
        offset: 1,
    });
    let hole = fx.types.intern_index(IndexExpr::Infer(IndexVar(0)));
    let two = fx.types.intern_index(IndexExpr::Literal(2));
    let three = fx.types.intern_index(IndexExpr::Literal(3));
    let shape = fx.types.intern_index(IndexExpr::Tuple(vec![two, three]));
    let runtime = fx
        .types
        .intern_index(IndexExpr::Runtime(RuntimeExtentId::ScalarParameter {
            parameter: 0,
        }));
    let runtime_affine = fx.types.intern_index(IndexExpr::Affine {
        base: runtime,
        offset: -1,
    });
    let base = fx.types.intern(Type::Struct(def_id));

    let cases = [
        (affine, "Session<magnitudo (C + 1)>", 10),
        (hole, "Session<magnitudo _>", 11),
        (shape, "Session<[2, 3]>", 12),
        (runtime, "Session<magnitudo n>", 13),
        (runtime_affine, "Session<magnitudo (n - 1)>", 14),
    ];
    let mut forms = Vec::new();
    let mut rendered = Vec::new();
    for (size, expected, site_id) in cases {
        let applied = fx.types.intern(Type::Applied(
            base,
            vec![radix_types::AppliedArg::Size(size)],
        ));
        let site = declared_site(site_id);
        forms.push((
            site.clone(),
            HirTypeForm {
                ty: applied,
                head: HirTypeFormHead::Named {
                    def_id,
                    path: vec![head],
                },
                args: vec![HirTypeFormArg::Size(size)],
                label: None,
            },
        ));
        rendered.push((site, applied, expected));
    }
    let runtime_name = fx.interner.intern("n");
    let codegen = codegen_with_forms(&fx, forms);
    codegen
        .render_state
        .borrow_mut()
        .insert_parameter_name(0, runtime_name);

    for (site, applied, expected) in rendered {
        assert_eq!(render_at(&codegen, &site, applied, &LaSurface), expected);
    }
}

#[test]
fn intervallum_form_keeps_step_argument() {
    let mut fx = fixture();
    let number = fx.types.primitive(Primitive::Int);
    let lit2 = fx.types.intern_index(IndexExpr::Literal(2));
    let stepped = fx.types.intervallum_with_step(number, lit2);
    let bare = fx.types.intervallum(number);

    let long = semantic_form(
        TypeFormLevel::LONG,
        stepped,
        vec![
            type_arg(semantic_form(TypeFormLevel::LONG, number, Vec::new())),
            HirTypeFormArg::Size(lit2),
        ],
    );
    let one_arg = semantic_form(
        TypeFormLevel::LONG,
        bare,
        vec![type_arg(semantic_form(
            TypeFormLevel::LONG,
            number,
            Vec::new(),
        ))],
    );
    let codegen = codegen_with_forms(
        &fx,
        vec![(declared_site(1), long), (declared_site(2), one_arg)],
    );

    assert_eq!(
        render_at(&codegen, &declared_site(1), stepped, &LaSurface),
        "intervallum<signatus, 2>"
    );
    assert_eq!(
        render_at(&codegen, &declared_site(2), bare, &LaSurface),
        "intervallum<signatus>"
    );
}

#[test]
fn deep_nesting_changes_only_the_inner_node() {
    let mut fx = fixture();
    let lit2 = fx.types.intern_index(IndexExpr::Literal(2));
    let square = fx.types.intern_index(IndexExpr::Tuple(vec![lit2, lit2]));
    let tensor = fx.types.tensor_with_shape(fx.f32_ty, square);

    // list<list<lu32>>
    let fused_list = semantic_form(
        TypeFormLevel::SHORT,
        fx.list_u32,
        vec![type_arg(short_width(fx.u32_ty))],
    );
    let list_of_inner_list = fx.types.array(fx.list_u32);
    let list_of_list = fx.types.array(list_of_inner_list);
    let list_fused = codegen_with_forms(
        &fx,
        vec![(
            declared_site(1),
            semantic_form(
                TypeFormLevel::LONG,
                list_of_list,
                vec![type_arg(semantic_form(
                    TypeFormLevel::LONG,
                    list_of_inner_list,
                    vec![type_arg(fused_list)],
                ))],
            ),
        )],
    );
    assert_eq!(
        render_at(&list_fused, &declared_site(1), list_of_list, &LaSurface),
        "lista<lista<lu32>>"
    );

    // list<list<list<tensor<f32, [2, 2]>>>>: only the tensor node's level
    // separates the two spellings.
    let inner_list = fx.types.array(tensor);
    let mid_list = fx.types.array(inner_list);
    let outer_list = fx.types.array(mid_list);
    let tensor_args = || {
        vec![
            type_arg(short_width(fx.f32_ty)),
            HirTypeFormArg::Size(square),
        ]
    };
    let wrap = |tensor_form: HirTypeForm| {
        semantic_form(
            TypeFormLevel::LONG,
            outer_list,
            vec![type_arg(semantic_form(
                TypeFormLevel::LONG,
                mid_list,
                vec![type_arg(semantic_form(
                    TypeFormLevel::LONG,
                    inner_list,
                    vec![type_arg(tensor_form)],
                ))],
            ))],
        )
    };
    let long = codegen_with_forms(
        &fx,
        vec![(
            declared_site(2),
            wrap(semantic_form(TypeFormLevel::LONG, tensor, tensor_args())),
        )],
    );
    let short = codegen_with_forms(
        &fx,
        vec![(
            declared_site(3),
            wrap(semantic_form(TypeFormLevel::SHORT, tensor, tensor_args())),
        )],
    );

    assert_eq!(
        render_at(&long, &declared_site(2), outer_list, &LaSurface),
        "lista<lista<lista<tensor<f32, [2, 2]>>>>"
    );
    assert_eq!(
        render_at(&short, &declared_site(3), outer_list, &LaSurface),
        "lista<lista<lista<tf32[2, 2]>>>"
    );
}

#[test]
fn shared_type_id_branches_keep_independent_forms() {
    // tabula<list<u32>, lu32>: both branches intern the same element type,
    // yet keep their own authored form at their own site.
    let mut fx = fixture();
    let map = fx.types.map(fx.list_u32, fx.list_u32);
    let codegen = codegen_with_forms(
        &fx,
        vec![(
            declared_site(1),
            semantic_form(
                TypeFormLevel::LONG,
                map,
                vec![
                    type_arg(semantic_form(
                        TypeFormLevel::LONG,
                        fx.list_u32,
                        vec![type_arg(short_width(fx.u32_ty))],
                    )),
                    type_arg(semantic_form(
                        TypeFormLevel::SHORT,
                        fx.list_u32,
                        vec![type_arg(short_width(fx.u32_ty))],
                    )),
                ],
            ),
        )],
    );
    assert_eq!(
        render_at(&codegen, &declared_site(1), map, &LaSurface),
        "tabula<lista<u32>, lu32>"
    );
}

#[test]
fn named_heads_render_authored_paths_and_args() {
    let mut fx = fixture();
    let alias_def = DefId(0x9000_0010);
    let alias_ty = fx.types.intern(Type::Alias(alias_def, fx.u32_ty));
    let module = fx.interner.intern("module");
    let word = fx.interner.intern("Word");
    let form = HirTypeForm {
        ty: alias_ty,
        head: HirTypeFormHead::Named {
            def_id: alias_def,
            path: vec![module, word],
        },
        args: vec![type_arg(short_width(fx.u32_ty))],
        label: None,
    };
    let codegen = codegen_with_forms(&fx, vec![(declared_site(1), form)]);
    assert_eq!(
        render_at(&codegen, &declared_site(1), alias_ty, &LaSurface),
        "module.Word<u32>"
    );
}

#[test]
fn named_head_over_unrelated_def_fails_closed() {
    let mut fx = fixture();
    let alias_ty = fx.types.intern(Type::Alias(DefId(0x9000_0010), fx.u32_ty));
    let word = fx.interner.intern("Word");
    let form = HirTypeForm {
        ty: alias_ty,
        head: HirTypeFormHead::Named {
            def_id: DefId(0x9000_0020),
            path: vec![word],
        },
        args: Vec::new(),
        label: None,
    };
    let codegen = codegen_with_forms(&fx, vec![(declared_site(1), form)]);
    assert!(
        codegen
            .type_to_faber_at(
                &declared_site(1),
                alias_ty,
                &FxHashMap::default(),
                &LaSurface
            )
            .is_err(),
        "named head spelling an unrelated definition must fail closed"
    );
}

#[test]
fn witness_mismatch_fails_closed() {
    let mut fx = fixture();
    let other = fx.types.array(fx.f32_ty);
    let codegen = codegen_with_forms(
        &fx,
        vec![(
            declared_site(1),
            semantic_form(
                TypeFormLevel::LONG,
                fx.list_u32,
                vec![type_arg(short_width(fx.u32_ty))],
            ),
        )],
    );
    let err = codegen
        .type_to_faber_at(&declared_site(1), other, &FxHashMap::default(), &LaSurface)
        .expect_err("witness mismatch must fail closed");
    assert!(
        err.args
            .iter()
            .any(|arg| arg.name == "issue" && arg.value == "authored_type_form_witness_mismatch"),
        "expected structured authored_type_form_witness_mismatch issue, got: {err:?}"
    );
}

#[test]
fn illegal_levels_and_arity_fail_closed() {
    let mut fx = fixture();
    let number = fx.types.primitive(Primitive::Int);
    let lit2 = fx.types.intern_index(IndexExpr::Literal(2));
    let square = fx.types.intern_index(IndexExpr::Tuple(vec![lit2, lit2]));
    let tensor = fx.types.tensor_with_shape(fx.f32_ty, square);
    let other_shape = fx.types.intern_index(IndexExpr::Literal(9));

    // (site, requested type, form) triples that must all be rejected.
    let rejects: Vec<(HirTypeSite, TypeId, HirTypeForm)> = vec![
        // SHORT on a constructor with no compression form.
        (
            declared_site(1),
            number,
            semantic_form(TypeFormLevel::SHORT, number, Vec::new()),
        ),
        // Unknown level.
        (
            declared_site(2),
            fx.u32_ty,
            semantic_form(TypeFormLevel(3), fx.u32_ty, Vec::new()),
        ),
        // POLICY over a float witness: `trapping<f32>` is not a form.
        (
            declared_site(9),
            fx.f32_ty,
            semantic_form(TypeFormLevel::POLICY, fx.f32_ty, Vec::new()),
        ),
        // POLICY on a constructor with no policy word.
        (
            declared_site(10),
            number,
            semantic_form(TypeFormLevel::POLICY, number, Vec::new()),
        ),
        // LONG list with no children.
        (
            declared_site(3),
            fx.list_u32,
            semantic_form(TypeFormLevel::LONG, fx.list_u32, Vec::new()),
        ),
        // LONG sized numeric carrying a width child (widths ride the witness).
        (
            declared_site(4),
            fx.u32_ty,
            semantic_form(
                TypeFormLevel::LONG,
                fx.u32_ty,
                vec![type_arg(short_width(fx.u32_ty))],
            ),
        ),
        // Fused root whose child is not a SHORT width.
        (
            declared_site(5),
            fx.list_u32,
            semantic_form(
                TypeFormLevel::SHORT,
                fx.list_u32,
                vec![type_arg(semantic_form(
                    TypeFormLevel::LONG,
                    fx.u32_ty,
                    Vec::new(),
                ))],
            ),
        ),
        // Fused root over a non-numeric child witness.
        (
            declared_site(6),
            fx.list_u32,
            semantic_form(
                TypeFormLevel::SHORT,
                fx.list_u32,
                vec![type_arg(short_width(number))],
            ),
        ),
        // Tensor missing its size argument.
        (
            declared_site(7),
            tensor,
            semantic_form(
                TypeFormLevel::LONG,
                tensor,
                vec![type_arg(short_width(fx.f32_ty))],
            ),
        ),
        // Tensor size argument contradicting the witness.
        (
            declared_site(8),
            tensor,
            semantic_form(
                TypeFormLevel::SHORT,
                tensor,
                vec![
                    type_arg(short_width(fx.f32_ty)),
                    HirTypeFormArg::Size(other_shape),
                ],
            ),
        ),
        // Hole heads carrying children.
        (
            declared_site(9),
            fx.u32_ty,
            HirTypeForm {
                ty: fx.u32_ty,
                head: HirTypeFormHead::Infer,
                args: vec![type_arg(short_width(fx.u32_ty))],
                label: None,
            },
        ),
    ];

    for (site, type_id, form) in rejects {
        let codegen = codegen_with_forms(&fx, vec![(site.clone(), form)]);
        assert!(
            codegen
                .type_to_faber_at(&site, type_id, &FxHashMap::default(), &LaSurface)
                .is_err(),
            "malformed form at {site:?} must fail closed"
        );
    }
}

#[test]
fn generate_local_hole_uses_authored_form_without_legacy_flags() {
    let mut fx = fixture();
    let name = fx.interner.intern("x");
    let infer_ty = fx.types.intern(Type::Infer(InferVar(0)));
    let def_id = DefId(1);
    let site = declared_site(def_id.0);
    let local = HirLocal {
        def_id,
        name,
        ty: Some(infer_ty),
        init: Some(HirExpression {
            id: HirId(2),
            kind: HirExpressionKind::Literal(HirLiteral::Int(1)),
            ty: Some(infer_ty),
            span: Span::default(),
        }),
        mutable: false,
        is_await: false,
        runtime_provided: false,
        await_store: None,
        size: radix_hir::HirLocalSize::None,
    };
    let hir = HirModule {
        items: Vec::new(),
        entry: Some(HirBlock::simple(
            vec![HirStatement {
                id: HirId(3),
                kind: HirStatementKind::Local(local),
                span: Span::default(),
            }],
            None,
            Span::default(),
        )),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let mut presentation = empty_presentation();
    presentation.authored_types.push(HirAuthoredTypeUse {
        site,
        form: HirTypeForm {
            ty: infer_ty,
            head: HirTypeFormHead::Infer,
            args: Vec::new(),
            label: None,
        },
    });

    let output = FaberCodegen::new(&fx.types, &fx.interner)
        .generate(&hir, &presentation, &LaSurface)
        .expect("authored hole must emit");
    assert!(
        output.code.contains("sit _ x ←"),
        "authored infer form must re-emit as a hole: {}",
        output.code
    );
}

#[test]
fn generate_builds_the_type_site_index_from_presentation() {
    let fx = fixture();
    let site = declared_site(7);
    let form = short_width(fx.u32_ty);
    let mut presentation = empty_presentation();
    presentation.authored_types.push(HirAuthoredTypeUse {
        site: site.clone(),
        form,
    });

    let hir = HirModule {
        items: Vec::new(),
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let mut codegen = FaberCodegen::new(&fx.types, &fx.interner);
    codegen
        .generate(&hir, &presentation, &LaSurface)
        .expect("empty program must emit");
    assert_eq!(
        codegen.presentation.authored_type_forms.get(&site),
        presentation
            .authored_types
            .first()
            .map(|authored| &authored.form),
        "generate must index authored forms by site"
    );

    // Empty presentation keeps everything canonical.
    let empty = empty_presentation();
    let mut fresh = FaberCodegen::new(&fx.types, &fx.interner);
    fresh
        .generate(&hir, &empty, &LaSurface)
        .expect("empty program must emit");
    assert!(fresh.presentation.authored_type_forms.is_empty());
}

#[test]
fn symbolic_integer_forms_and_fallback_use_integer_heads() {
    let mut fx = fixture();
    let name = fx.interner.intern("W");
    let width = fx.types.intern_index(IndexExpr::Param(name));
    let signed = fx.types.symbolic_signed(width);
    let unsigned = fx.types.symbolic_unsigned(width);
    for (ty, expected) in [(signed, "signatus[W]"), (unsigned, "insignatus[W]")] {
        let site = declared_site(1);
        let form = semantic_form(TypeFormLevel::LONG, ty, Vec::new());
        let codegen = codegen_with_forms(&fx, vec![(site.clone(), form)]);
        assert_eq!(render_at(&codegen, &site, ty, &LaSurface), expected);
        assert_eq!(
            render_at(&codegen, &declared_site(2), ty, &LaSurface),
            expected
        );
        let malformed = semantic_form(TypeFormLevel::LONG, ty, vec![HirTypeFormArg::Size(width)]);
        let codegen = codegen_with_forms(&fx, vec![(site.clone(), malformed)]);
        assert!(
            codegen
                .type_to_faber_at(&site, ty, &FxHashMap::default(), &LaSurface)
                .is_err()
        );
    }
}

#[test]
fn non_byte_integer_widths_render_localized_without_fused_sugar() {
    let mut fx = fixture();
    let signed = fx
        .types
        .sized_numeric(Primitive::Int, NumericWidth::SignedBits(7));
    let unsigned = fx
        .types
        .sized_numeric(Primitive::Int, NumericWidth::UnsignedBits(4));
    let cg = codegen_with_forms(&fx, vec![]);
    assert_eq!(
        render_at(&cg, &declared_site(1), signed, &LaSurface),
        "signatus[7]"
    );
    assert_eq!(
        render_at(&cg, &declared_site(2), unsigned, &LaSurface),
        "insignatus[4]"
    );
    let child = semantic_form(TypeFormLevel::SHORT, unsigned, vec![]);
    assert!(cg.fused_child_marker(&child).is_err());
}
