//! Analysis-setup registration and end-of-lowering injection of compiler-owned builtins.
//!
//! This gateway owns phase order and usage gates; leaf modules own canonical identities, type
//! shapes, and synthesis details. `analyze_with_cli` registers `forma`, GPU calls, implicit vertex
//! locals, `erratum`, `trapped`, and conversion rows before user declaration collection. Builtin
//! IDs are allocated sequentially from a separate low range, so this order is deterministic and
//! does not advance the ordinary definition counter. Frame registration uses a conservative
//! syntax scan; imported interfaces can also install frame identities for their metadata.
//!
//! All syntax, resolver state, type IDs, symbols, and HIR items must describe the same analysis.
//! `lower` calls the injection gateway after lowering user items and before typechecking.
//! Declaration gates are conservative: `forma` has a syntax gate, the error carriers have
//! type-table gates (plus a capture flag for `trapped`), and frame shells repeat the syntax gate
//! rather than inferring use from registration. GPU calls and vertex locals do not inject
//! top-level items.
//!
//! No entry point emits diagnostics, performs I/O, or executes user code. Existing names/items
//! are generally skipped by leaves, but registration as a whole must run exactly once: duplicate
//! conversion seeding asserts in debug builds. Other definition failures may assert, panic, or
//! return silently as documented by the leaves. This is setup and declaration synthesis, not
//! semantic acceptance; `passes::collect`, resolution, lowering, and typechecking own source
//! errors.

/// Error-channel carrier identity and generic payload-struct injection.
pub mod erratum;
/// Captured-template identity, conservative usage scan, and fixed struct declaration.
pub mod forma;
/// Frame stream identities, conversation type helpers, and conditional HIR shells.
pub mod frame_types;
/// GPU callable symbols and ordered intrinsic identity metadata for MIR lowering.
pub mod gpu;
/// Capture-outcome enum identity, contextual variants, and generic declaration injection.
pub mod trapped;

use crate::{ConversionPair, Primitive, Resolver, TypeTable};
use radix_hir::{DefId, HirItem};
use radix_lexer::Interner;

/// Seed unconditional builtin symbols and conversion rows before user declaration collection.
///
/// Call exactly once per resolver/type-table/interner analysis, while its global scope is
/// current. The fixed order gives repeatable builtin identities without advancing the ordinary
/// definition counter. Leaves preserve preexisting bindings according to their lookup rules;
/// this does not verify that such bindings are equivalent to the builtins. No HIR is appended.
/// Frame types are separately gated by [`register_frame_types_if_needed`].
///
/// # Panics
///
/// In debug builds, panics if either builtin conversion direction was seeded before, or a leaf's
/// registration assertion fails. GPU and vertex-local definition failures panic in every profile.
/// Duplicate conversion errors are ignored in release builds, not returned as diagnostics; this
/// does not make repeated calls a supported contract.
pub fn register(resolver: &mut Resolver, types: &mut TypeTable, interner: &mut Interner) {
    forma::register(resolver, types, interner);
    gpu::register(resolver, types, interner);
    register_vertex_shader_locals(resolver, types, interner);
    erratum::register(resolver, types, interner);
    trapped::register(resolver, types, interner);
    register_builtin_conversion_rows(resolver, types);
}

/// Seed the compiler-shipped conversion rows in the coherence registry.
///
/// The pairs are the builtin `textus <-> octeti` (`lista<b8>`)
/// re-presentations that the typecheck conversion checks already admit.
/// Seeding them as builtin rows makes the single coherence registry the
/// authority for their identity: a user `@ conversio` row enrolling the same
/// ordered pair later fails closed as a builtin shadow instead of silently
/// competing with the compiler's row. Both ordered directions are seeded
/// exactly once per analysis; the `debug_assert` pins that invariant (the
/// registry itself would reject a second seeding as a duplicate conflict).
fn register_builtin_conversion_rows(resolver: &mut Resolver, types: &mut TypeTable) {
    let textus = types.primitive(Primitive::Textus);
    let octeti = types.octeti_list();
    for (source, destination) in [(textus, octeti), (octeti, textus)] {
        let result = resolver.register_builtin_conversion(
            ConversionPair::new(source, destination),
            radix_lexer::Span::default(),
        );
        debug_assert!(
            result.is_ok(),
            "builtin conversion rows must seed exactly once per analysis"
        );
    }
}

/// Pre-register the implicit `@vertex` shader input/output identifiers.
///
/// `position` (a 3-element `f32` vector input) and `out_position` (a mutable
/// 4-element `f32` vector output) are nameable inside a `@vertex` function
/// without a declaration. Binding them here keeps resolution from reporting
/// `unknown_identifier`; the binding is global, HIR lowering mints the
/// per-function stage locals that actually carry values. MIR lowering handles their
/// runtime-provided storage and stage annotations; registration grants no stage capability.
/// A name that is already bound is left untouched. An unexpected definition failure panics
/// in every profile; the preceding lookup normally prevents that collision.
fn register_vertex_shader_locals(
    resolver: &mut Resolver,
    types: &mut TypeTable,
    interner: &mut Interner,
) {
    use crate::{IndexExpr, NumericWidth, Primitive, SymbolKind};

    let f32_ty = types.sized_numeric(Primitive::Fractus, NumericWidth::F32);
    let width3 = types.intern_index(IndexExpr::Literal(3));
    let width4 = types.intern_index(IndexExpr::Literal(4));
    let vec3_ty = types.vector_with_width(f32_ty, width3);
    let vec4_ty = types.vector_with_width(f32_ty, width4);
    let span = radix_lexer::Span::default();

    for (spelling, ty, mutable) in [
        ("position", vec3_ty, false),
        ("out_position", vec4_ty, true),
    ] {
        let name = interner.intern(spelling);
        if resolver.lookup(name).is_some() {
            continue;
        }
        let def_id = resolver.fresh_builtin_def_id();
        resolver
            .define(crate::Symbol {
                def_id,
                name,
                kind: SymbolKind::Local,
                ty: Some(ty),
                mutable,
                span,
            })
            .expect("vertex shader locals must have unique names");
    }
}

/// Register frame identities only when the parsed syntax conservatively requires them.
///
/// [`frame_types::program_needs_frame_types`] covers stream expressions, recognized member/type
/// spellings, `norma:db` imports, and incomplete depth-limited walks. `locale_pack == None`
/// disables pack-specific spellings, not the hard-coded canonical/historical ones. Supply the
/// same parse interner, analysis tables, and locale selection used by lowering's injection gate.
/// A negative scan changes nothing; a positive one calls the leaf registration, which skips
/// existing type bindings and emits no diagnostics. It does not append HIR declarations.
///
/// # Panics
///
/// Inherits the scan's foreign-symbol panic and the leaf's debug-only definition assertions.
pub fn register_frame_types_if_needed(
    program: &radix_syntax::Program,
    resolver: &mut Resolver,
    types: &mut TypeTable,
    interner: &mut Interner,
    locale_pack: Option<&crate::locale::LocalePack>,
) {
    if frame_types::program_needs_frame_types(program, interner, locale_pack) {
        frame_types::register(resolver, types, interner);
    }
}

/// Append needed builtin declarations after lowering the program's user items.
///
/// Supply syntax, resolver, type table, interner, and existing items from the same analysis,
/// after registration and source type lowering but before typechecking. `locale_pack` must
/// agree with the registration scan. The gate order is `forma`, `erratum`, `trapped`, then
/// frame types; leaves preserve existing items and prevent duplicate definition IDs. Frame
/// leaves use `status` before `scrinium` so the lifecycle enum precedes its envelope.
///
/// Missing registration rows silently skip the affected items. Appended items use synthetic
/// spans and placeholder HIR IDs, with no authored presentation anchors; fresh field/parameter
/// IDs advance the ordinary resolver counter. Type-table use is conservative and may include
/// unreachable applications. This function does not establish that the HIR has been typechecked
/// or accepted, and emits no diagnostic.
///
/// # Panics
///
/// Panics if a syntax symbol inspected by the frame scan is foreign to `interner`.
pub fn inject_hir_items(
    items: &mut Vec<HirItem>,
    program: &radix_syntax::Program,
    resolver: &mut Resolver,
    types: &mut TypeTable,
    interner: &mut Interner,
    locale_pack: Option<&crate::locale::LocalePack>,
) {
    if forma::program_uses_forma(program, resolver) {
        forma::inject_hir_item(items, resolver, types, interner);
    }
    erratum::inject_hir_item(items, resolver, types, interner);
    trapped::inject_hir_item(items, resolver, types, interner);
    // Imported interface installation may register these identities so its
    // private field/signature snapshots can be remapped. Registration alone is
    // not a source-level use: injecting all five HIR items here leaks the
    // compiler's frame preamble into otherwise unrelated modules (for example
    // when an imported library keeps a private `channel` lease).
    if frame_types::program_needs_frame_types(program, interner, locale_pack) {
        frame_types::inject_hir_items(items, resolver, types, interner);
    }
}

/// Return the builtin `forma` definition id when registered.
///
/// `None` means the genus was never registered in this resolver, either
/// because registration did not run, skipped an existing type binding, or could not define
/// the symbol. A present ID belongs to this resolver's analysis and does not prove that a
/// declaration was injected.
#[must_use]
pub fn forma_def_id(resolver: &Resolver) -> Option<DefId> {
    forma::def_id(resolver)
}

/// Return whether a parsed program references captured `forma` templates.
///
/// Delegates to [`forma::program_uses_forma`]: literals and non-member identifier spellings
/// count, and an incomplete walk conservatively returns `true` once registration exists.
/// `false` also covers missing builtin metadata. Syntax and resolver must share an interner;
/// this read-only spelling scan emits no diagnostic and does not prove resolved use.
#[must_use]
pub fn program_uses_forma(program: &radix_syntax::Program, resolver: &Resolver) -> bool {
    forma::program_uses_forma(program, resolver)
}
