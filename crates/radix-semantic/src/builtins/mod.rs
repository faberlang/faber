//! Compiler-injected builtin genera and types: the registration gateway.
//!
//! Every genus the compiler itself owns reaches the resolver through this
//! module: `forma` (template literals), the GPU builtin calls, the implicit
//! `@vertex` shader locals, `erratum<T>` (the error-channel carrier), and
//! `trapped<R, T>` (the trap-outcome carrier) are always registered, while
//! the frame stream types (`scrinium`, `status`, `sermo`, `meus`, `tuus`)
//! are registered only when a syntax scan says the program needs them.
//! Each leaf module owns its genus; this module owns the order and the
//! gates that decide when something is registered or injected.
//!
//! Boundary: registration runs during analysis setup, before user
//! declaration collection, and takes the shared `Resolver`, `TypeTable`
//! and `Interner`. HIR items are injected later, at lowering, and only for
//! the genera the program actually uses, so unrelated modules never see a
//! compiler-owned preamble. The order is fixed (forma, gpu, vertex locals,
//! erratum, trapped, then the builtin conversion rows) because builtin
//! `DefId`s are handed out sequentially from a reserved low range and
//! shared resolver state must stay deterministic across runs.
//!
//! Failure policy: nothing here emits diagnostics, reads files, or launches
//! tools. Each leaf skips a name that is already bound, so registration is
//! idempotent and never shadows; a later user declaration of a reserved
//! name is rejected as a duplicate by the collection pass. Invariants that
//! must hold across profiles are pinned with `debug_assert`s.

pub mod erratum;
pub mod forma;
pub mod frame_types;
pub mod gpu;
pub mod trapped;

use crate::{ConversionPair, Primitive, Resolver, TypeTable};
use radix_hir::{DefId, HirItem};
use radix_lexer::Interner;

/// Register the unconditionally available builtin genera in the resolver.
///
/// Called once during analysis setup (see `analyze_with_cli`). The frame
/// stream types are deliberately not registered here; they are gated on a
/// syntax scan by [`register_frame_types_if_needed`]. Every leaf skips a
/// name that is already bound, so calling this twice changes nothing.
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
/// re-presentations that the typecheck conversio checks already admit.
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
/// per-function stage locals that actually carry values, and MIR lowering
/// validates real usage against the function's stage. A name that is
/// already bound is left untouched.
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

/// Register the frame stream builtins when the parsed program uses stream
/// `ad`.
///
/// The gate is the [`frame_types::program_needs_frame_types`] scan, so the
/// five frame types exist only for programs that stream, name a frame type,
/// or import `norma:db` (whose values own private compiler frame leases).
/// Registration itself is unconditional inside the gate and idempotent.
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

/// Inject the builtin HIR items the program uses.
///
/// Called once at the end of module lowering; the builtin items are
/// appended after the user's own items, in the fixed order the leaves
/// establish (the frame types, for example, need `status` before
/// `scrinium`). Each genus has its own use gate: `forma` when the program
/// contains forma literals, `erratum` and `trapped` when a type applies the
/// genus, and the frame types under the same scan that gated registration.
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
/// because registration did not run or because the name was already bound
/// by something else when it did.
#[must_use]
pub fn forma_def_id(resolver: &Resolver) -> Option<DefId> {
    forma::def_id(resolver)
}

/// Return whether a parsed program references captured `forma` templates.
///
/// The answer gates `forma` HIR injection: a program with no forma literal
/// never sees the builtin item.
#[must_use]
pub fn program_uses_forma(program: &radix_syntax::Program, resolver: &Resolver) -> bool {
    forma::program_uses_forma(program, resolver)
}
