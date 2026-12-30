//! Rust declaration emission for the backend item boundary.
//!
//! This module turns top-level HIR declarations into Rust items: functions,
//! tests, structs, enums, traits, type aliases, and constants. Expression and
//! statement lowering live in sibling modules; this file owns the declaration
//! shape around them, including visibility, type parameters, function return
//! contracts, receiver policy for interfaces, and where generated bodies are
//! allowed to wrap values for Rust's `Result` type.
//!
//! INVARIANTS
//! ==========
//! - Failable functions are emitted as `Result<T, E_rust>` according to the
//!   precomputed failable set and declared `err_ty` owned by [`RustCodegen`].
//! - Faber tests become Rust `#[test]` functions with generated names so user
//!   definitions and test entrypoints do not compete for one Rust symbol.
//! - Generated structs, fields, inherent genus methods, traits, aliases, and
//!   constants are public at the Rust item boundary. Free-function visibility
//!   follows the representation plan or positional defaults; binding probes
//!   stay private. Interface signatures remain bare `fn` inside a `pub trait`.
//! - Struct methods are emitted in inherent `impl` blocks. Interface methods
//!   have an implicit receiver whose mutability agrees across the trait and its
//!   implementations; the HIR contract for implendum methods is receiver-oriented.
//! - HIR import items are not emitted by these declaration helpers; the parent
//!   Rust backend collects them for the generated prelude alongside helper-type
//!   imports discovered from emitted Rust.
//!
//! TRADE-OFFS
//! ==========
//! Declared `⇥ E` channels lower to `E_rust`; undeclared throw paths keep
//! `String`. Missing or wrong type information should be fixed before this
//! module receives HIR.

// SCR-08 sweep: narrowed from the former crate-wide allowances.
// Long emitters stay single-scan by design.
// Owned-arg signatures are the emitter contract.
// ABI-flagged emitter params.
#![allow(
    clippy::too_many_lines,
    clippy::needless_pass_by_value,
    clippy::fn_params_excessive_bools
)]
use crate::generic_bounds::Bound;
use crate::module::{RustCodegen, SelfReceiverForm};
use crate::runtime_spelling::runtime_item;
use crate::scratch::Scratch;
use crate::type_shape::{type_from_id, type_id_is_option};
use crate::types::{
    failable_error_type_to_rust, owned_type_to_rust, parameter_type_to_rust,
    plan_preserves_const_generics, plan_requires_boundary_validation, plan_row_for_enum_name,
    plan_row_for_nominal, plan_row_for_param, plan_row_for_type, planned_derive_attributes,
    planned_derive_attributes_manual_debug, planned_item_visibility, type_is_function_value,
    type_supports_hash, type_supports_partial_eq, type_to_rust,
};
use handroll::{FxHashMap, FxHashSet};
use radix_codegen_shared::CodeWriter;
use radix_codegen_shared::CodegenError;
use radix_codegen_shared::hygiene::RUST_TENSOR_ELEMENT_PARAM as TENSOR_ELEMENT_PARAM;
use radix_codegen_shared::runtime_api::{
    GEN_ASYNC_CURSOR, GEN_ASYNC_CURSOR_SHARED, GEN_BLOCK_ON, GEN_GEN, GEN_YIELD,
};
use radix_diagnostics::DiagnosticArg;
use radix_hir::visit::{HirVisitor, walk_expr};
use radix_hir::{
    DefId, HirArgMarker, HirBinOp, HirBlock, HirCallArg, HirConst, HirConversionTarget, HirEnum,
    HirExpression, HirExpressionKind, HirField, HirFunction, HirInterface, HirInterfaceMethod,
    HirLiteral, HirMethod, HirParam, HirParamMode, HirReceiver, HirStatement, HirStatementKind,
    HirStruct, HirTypeAlias, HirTypeParam,
};
use radix_intrinsics::IntrinsicId;
use radix_lexer::Symbol;
use radix_syntax::GenericParamKind;
use radix_types::{
    AccessMarker, CapabilityReason, IndexExpr, Primitive, ReturnedBorrowProvenance, Type, TypeId,
    TypeTable,
};
use std::collections::BTreeSet;
use std::fmt::Write as _;

use crate::representation_plan::{
    ConditionalBound, DeriveEligibility, GenericBoundDecision, ItemVisibility, ValueForm,
};
use crate::shape_boundary::{ShapeRelationBoundary, ShapeValueScope, write_relation_guard};

/// Rust item visibility for a generated function or inherent method.
///
/// Inherent genus methods default to [`Self::Pub`] so crate-root tests and
/// downstream crates can call them on `pub struct` types. File-namespace free
/// functions use [`Self::PubCrate`]. Binding probes and ordinary top-level
/// helpers stay [`Self::Private`].
#[derive(Clone, Copy, Default)]
enum FunctionVisibility {
    #[default]
    Private,
    PubCrate,
    Pub,
}

/// Emit named carriers for user structural record types.
///
/// Rust has no anonymous struct type, so the type renderer assigns stable
/// per-output names before item emission. CLI record declarations remain owned
/// by `cli.rs` and are deliberately excluded from this list.
pub(super) fn generate_record_type_declarations(
    codegen: &RustCodegen<'_>,
    types: &TypeTable,
    writer: &mut CodeWriter,
) {
    if !codegen.record_type_declarations().is_empty() {
        crate::record_display::write_order_type(writer);
    }
    for (type_id, name) in codegen.record_type_declarations() {
        let Type::Record(fields) = types.get(type_id) else {
            continue;
        };
        let manual_debug = write_declaration_derives(
            codegen,
            plan_row_for_type(codegen, type_id),
            Some(type_id),
            fields.values().copied().collect::<Vec<_>>(),
            false,
            false,
            false,
            DebugImpl::ConstructionLiteral,
            types,
            writer,
        );
        let order_field = crate::record_display::order_field(codegen, fields);
        writer.write("pub struct ");
        writer.write(&name);
        writer.writeln(" {");
        let mut ordered_fields = fields.iter().collect::<Vec<_>>();
        ordered_fields.sort_by_key(|(field, _)| codegen.resolve_symbol(**field));
        writer.indented(|writer| {
            writer.writeln(&format!("pub {order_field}: __FaberRecordOrder,"));
            for (field, field_ty) in &ordered_fields {
                writer.write("pub ");
                writer.write(&codegen.rust_field_ident(**field));
                writer.write(": ");
                writer.write(&owned_type_to_rust(codegen, **field_ty, types));
                writer.writeln(",");
            }
        });
        writer.writeln("}");
        writer.writeln(&format!("impl faber::FaberZero for {name} {{"));
        writer.indented(|writer| {
            writer.writeln("fn faber_zero() -> Self {");
            writer.indented(|writer| {
                writer.writeln("Self {");
                writer.indented(|writer| {
                    crate::record_display::write_order_value(
                        writer,
                        &order_field,
                        ordered_fields
                            .iter()
                            .map(|(field, _)| codegen.resolve_symbol(**field)),
                    );
                    for (field, field_ty) in &ordered_fields {
                        writer.write(&codegen.rust_field_ident(**field));
                        writer.write(": <");
                        writer.write(&owned_type_to_rust(codegen, **field_ty, types));
                        writer.writeln(" as faber::FaberZero>::faber_zero(),");
                    }
                });
                writer.writeln("}");
            });
            writer.writeln("}");
        });
        writer.writeln("}");
        if manual_debug {
            crate::record_display::write_debug_impl(codegen, &name, fields, types, writer);
        }
        writer.newline();
    }
}

/// Which half of a sync generator's dual emission a function item is.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
enum GeneratorVariant {
    /// Not a sync generator, or not yet split.
    #[default]
    Unsplit,
    /// `name__faber_lazy`: returns the lazy `faber::Gen`.
    Lazy,
    /// `name`: returns the materialized `Vec` (the Faber `lista` type).
    Eager,
    /// Single `name` returning the `Vec`, with the lazy machinery inlined and
    /// collected in the body. Fallback for trait-impl copies, failable methods
    /// (whose `Result` channel has no lazy form), and owned-receiver methods
    /// (whose lazy carrier would need an unproven `Self` lifetime bound).
    Inline,
}

/// Lifetime argument of the lazy carrier in a generator's signature.
///
/// The suspended body borrows the parameters, so the carrier must not force
/// `'static` (F12). Exactly one borrowed parameter lets `'_` elide to it;
/// none borrows nothing. Generic captures use an inferred named lifetime so
/// their types need not be `'static`; owned cursor inputs retain their named
/// producer lifetime. Every borrowed parameter shares `'__faber_gen` when
/// there is more than one, and the declaration and each parameter render it.
///
/// A generator parameter is never an inferred borrow: `param_borrow`'s
/// `function_is_plain` excludes generators, so `borrowed` here counts every
/// reference the emitted signature carries.
pub(crate) fn lazy_generator_lifetime(func: &HirFunction, types: &TypeTable) -> &'static str {
    let borrowed = func
        .params
        .iter()
        .filter(|param| {
            matches!(
                types.peel_access_marker(param.ty).0,
                Some(AccessMarker::Ref | AccessMarker::Mut)
            )
        })
        .count();
    if cursor_parameter_lifetime(func, types) {
        return "'faber_cursor";
    }
    if borrowed <= 1
        && HirTypeParam::typus_params(&func.type_params)
            .next()
            .is_some()
    {
        return "'__faber_gen";
    }
    match borrowed {
        0 => "'static",
        1 => "'_",
        _ => "'__faber_gen",
    }
}

/// An owned cursor input carries its producer's lifetime even though it is
/// not a Rust reference. Name that lifetime when a cursor leaves the function.
fn cursor_parameter_lifetime(func: &HirFunction, types: &TypeTable) -> bool {
    let is_cursor = |ty| matches!(type_from_id(ty, types), Type::Cursor(_));
    (func.is_generator || func.ret_ty.is_some_and(is_cursor))
        && func
            .params
            .iter()
            .any(|param| is_cursor(types.peel_access_marker(param.ty).1))
}

#[derive(Clone, Copy, Default)]
struct FunctionEmitContext<'a> {
    generator_variant: GeneratorVariant,
    cli_args_type: Option<&'a str>,
    receiver: Option<&'a str>,
    return_type_override: Option<&'a str>,
    visibility: FunctionVisibility,
}

/// How a declaration carrier gets `Debug`.
#[derive(Clone, Copy, PartialEq, Eq)]
enum DebugImpl {
    /// An ordinary Rust `#[derive(Debug)]`.
    Derived,
    /// No derive: the caller writes a construction-literal `impl Debug`
    /// (D2.8) when [`write_declaration_derives`] reports it is owed.
    ConstructionLiteral,
}

pub(crate) fn rust_clone_supported(
    ty: TypeId,
    types: &TypeTable,
    seen: &mut FxHashSet<TypeId>,
) -> bool {
    if !seen.insert(ty) {
        return true;
    }
    let child = |ty, seen: &mut FxHashSet<TypeId>| rust_clone_supported(ty, types, seen);
    match types.get(ty) {
        Type::Interface(_) | Type::Atomic(_) | Type::Space(_) | Type::Point(_) => false,
        Type::Array(inner)
        | Type::BoundedArray { element: inner, .. }
        | Type::RangedArray { element: inner, .. }
        | Type::Queue(inner)
        | Type::BoundedQueue { element: inner, .. }
        | Type::Stack(inner)
        | Type::BoundedStack { element: inner, .. }
        | Type::Set(inner)
        | Type::Option(inner)
        | Type::Promise(inner)
        | Type::Cursor(inner)
        | Type::Range(inner, _)
        | Type::Tensor(inner, _)
        | Type::Vector(inner, _)
        | Type::Matrix(inner, _)
        | Type::Sparse(inner, _)
        | Type::Alias(_, inner)
        | Type::Ref(_, inner) => child(*inner, seen),
        Type::Map(key, value)
        | Type::Ledger(key, value)
        | Type::PromiseFailable(key, value)
        | Type::AsyncCursor(key, value) => child(*key, seen) && child(*value, seen),
        Type::Record(fields) => fields.values().all(|field| child(*field, seen)),
        Type::Tuple(members) | Type::Union(members) | Type::Intersection(members) => {
            members.iter().all(|member| child(*member, seen))
        }
        Type::Applied(base, args) => {
            child(*base, seen)
                && args.iter().all(|arg| match arg {
                    radix_types::AppliedArg::Type(arg) => child(*arg, seen),
                    radix_types::AppliedArg::Size(_) | radix_types::AppliedArg::Policy(_) => true,
                })
        }
        _ => true,
    }
}

fn opaque_debug_label(
    ty: TypeId,
    types: &TypeTable,
    seen: &mut FxHashSet<TypeId>,
) -> Option<&'static str> {
    if !seen.insert(ty) {
        return None;
    }
    match types.get(ty) {
        Type::Func(_) => Some("<callable>"),
        Type::Interface(_) => Some("<interface>"),
        Type::Array(inner)
        | Type::BoundedArray { element: inner, .. }
        | Type::RangedArray { element: inner, .. }
        | Type::Option(inner)
        | Type::Queue(inner)
        | Type::Stack(inner)
        | Type::Set(inner)
        | Type::Alias(_, inner) => opaque_debug_label(*inner, types, seen),
        Type::Map(key, value) | Type::Ledger(key, value) => opaque_debug_label(*key, types, seen)
            .or_else(|| opaque_debug_label(*value, types, seen)),
        Type::Tuple(members) | Type::Union(members) | Type::Intersection(members) => members
            .iter()
            .find_map(|member| opaque_debug_label(*member, types, seen)),
        Type::Record(fields) => fields
            .values()
            .find_map(|field| opaque_debug_label(*field, types, seen)),
        Type::Space(_) | Type::Point(_) => None,
        _ => None,
    }
}

/// Write the derive attribute line for one declaration carrier (SCR-06,
/// R-PLAN-03/R-PLAN-05). Returns whether a hand-written `Debug` impl is owed
/// (`DebugImpl::ConstructionLiteral` and `Debug` would have been derived).
///
/// A representation-plan row is the authority: every derive renders only when
/// the row proves semantics and carrier, and a checked-boundary row also
/// emits the structured revalidation attribute. Without a row (plan not
/// installed for this declaration) the conservative carrier fallback applies
/// until the SCR-10 audit removes it.
fn write_declaration_derives(
    codegen: &RustCodegen<'_>,
    plan_row: Option<&crate::representation_plan::TypeRepresentationPlan>,
    type_id: Option<TypeId>,
    fallback_field_tys: Vec<TypeId>,
    cyclic: bool,
    shared_mutable_fields: bool,
    manual_partial_eq: bool,
    debug: DebugImpl,
    types: &TypeTable,
    writer: &mut CodeWriter,
) -> bool {
    let manual = debug != DebugImpl::Derived;
    let attributes = |row: &crate::representation_plan::TypeRepresentationPlan| {
        if manual {
            planned_derive_attributes_manual_debug(row)
        } else {
            planned_derive_attributes(row)
        }
    };
    if type_id.is_some_and(|type_id| plan_requires_boundary_validation(codegen, type_id)) {
        writer.writeln(
            "#[doc = \"faber: revalidates erased indexed distinctions at this boundary\"]",
        );
    }
    if let Some(row) = plan_row {
        let mut row = row.clone();
        if manual_partial_eq {
            row.derives.partial_eq =
                DeriveEligibility::Ineligible(CapabilityReason::UnsupportedRepresentation);
            row.derives.eq =
                DeriveEligibility::Ineligible(CapabilityReason::UnsupportedRepresentation);
            row.derives.hash =
                DeriveEligibility::Ineligible(CapabilityReason::UnsupportedRepresentation);
        }
        if !fallback_field_tys
            .iter()
            .all(|field| rust_clone_supported(*field, types, &mut FxHashSet::default()))
        {
            row.derives.clone =
                DeriveEligibility::Ineligible(CapabilityReason::UnsupportedRepresentation);
        }
        if cyclic && matches!(row.derives.copy, DeriveEligibility::Eligible) {
            // D12.2: a cyclic type stores a `Box` field, and `Box` is not Copy.
            row.derives.copy =
                DeriveEligibility::Ineligible(CapabilityReason::UnsupportedRecursion);
        }
        if shared_mutable_fields
            || fallback_field_tys
                .iter()
                .any(|field| crate::class_state::shares_class_state(codegen, *field, types))
        {
            // The semantic row does not describe the Rust-only cells, which
            // are neither Copy nor Hash (also when nested in another class).
            row.derives.copy =
                DeriveEligibility::Ineligible(CapabilityReason::UnsupportedRepresentation);
            row.derives.hash =
                DeriveEligibility::Ineligible(CapabilityReason::UnsupportedRepresentation);
        }
        let rendered = attributes(&row);
        if rendered != "#[derive()]" {
            writer.writeln(&rendered);
        }
        manual && matches!(row.derives.debug, DeriveEligibility::Eligible)
    } else {
        // A generic parameter is conditionally equal: the derived impl carries
        // `T: PartialEq` bounds, so a mixed generic carrier (one param field plus
        // concrete fields) derives alongside a parameter-only one.
        let derives_partial_eq = fallback_field_tys
            .iter()
            .all(|field| type_supports_partial_eq(codegen, *field, types));
        let derives_clone = fallback_field_tys
            .iter()
            .all(|field| rust_clone_supported(*field, types, &mut FxHashSet::default()));
        let derives_hash = !shared_mutable_fields
            && derives_partial_eq
            && fallback_field_tys
                .iter()
                .all(|field| type_supports_hash(codegen, *field, types));
        let mut derives = Vec::new();
        if derives_clone {
            derives.push("Clone");
        }
        if !manual {
            derives.push("Debug");
        }
        if derives_partial_eq && !manual_partial_eq {
            derives.push("PartialEq");
        }
        if derives_hash && !manual_partial_eq {
            derives.extend(["Eq", "Hash"]);
        }
        if !derives.is_empty() {
            writer.writeln(&format!("#[derive({})]", derives.join(", ")));
        }
        manual
    }
}

/// Emit one Rust function item from a HIR function.
///
/// The declaration layer decides the Rust signature: async marker, generated
/// test name, optional CLI argument type, type parameters, and `Result`
/// wrapping for precomputed failable functions. Body emission is delegated to
/// [`generate_block`] with the same failable context so `redde` and tail
/// expressions can produce values matching the signature.
///
/// # Errors
///
/// Returns [`CodegenError`] when a target gap, unsupported lowering
/// combination, or internal pipeline violation is discovered during emission.
pub fn generate_function(
    codegen: &RustCodegen<'_>,
    def_id: DefId,
    func: &HirFunction,
    types: &TypeTable,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    generate_function_with_cli_args_type(codegen, def_id, func, types, writer, None)
}

/// # Errors
///
/// Returns [`CodegenError`] when a target gap, unsupported lowering
/// combination, or internal pipeline violation is discovered during emission.
pub fn generate_function_with_cli_args_type(
    codegen: &RustCodegen<'_>,
    def_id: DefId,
    func: &HirFunction,
    types: &TypeTable,
    writer: &mut CodeWriter,
    cli_args_type: Option<&str>,
) -> Result<(), CodegenError> {
    generate_function_inner(
        codegen,
        def_id,
        func,
        types,
        writer,
        FunctionEmitContext {
            cli_args_type,
            visibility: planned_function_visibility(
                codegen,
                def_id,
                if cli_args_type.is_some() {
                    FunctionVisibility::PubCrate
                } else {
                    FunctionVisibility::Private
                },
            ),
            ..FunctionEmitContext::default()
        },
    )
}

/// # Errors
///
/// Returns [`CodegenError`] when a target gap, unsupported lowering
/// combination, or internal pipeline violation is discovered during emission.
pub fn generate_module_function(
    codegen: &RustCodegen<'_>,
    def_id: DefId,
    func: &HirFunction,
    types: &TypeTable,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    generate_function_inner(
        codegen,
        def_id,
        func,
        types,
        writer,
        FunctionEmitContext {
            visibility: planned_function_visibility(codegen, def_id, FunctionVisibility::PubCrate),
            ..FunctionEmitContext::default()
        },
    )
}

/// Visibility for a free function boundary (SCR-06, R-PLAN-07): a settled
/// plan row overrides the positional default; when no plan row is present, an
/// explicit `@ public` / `@ publica` item annotation exports `pub fn` so
/// standalone Rust library crates expose their public Faber API across crate
/// boundaries.
fn planned_function_visibility(
    codegen: &RustCodegen<'_>,
    def_id: DefId,
    fallback: FunctionVisibility,
) -> FunctionVisibility {
    match planned_item_visibility(codegen, def_id) {
        Some(ItemVisibility::Public) => FunctionVisibility::Pub,
        Some(ItemVisibility::Package) => FunctionVisibility::PubCrate,
        Some(ItemVisibility::ModulePrivate) => FunctionVisibility::Private,
        Some(ItemVisibility::Unknown(_)) | None => {
            if codegen.is_public_item(def_id) {
                FunctionVisibility::Pub
            } else {
                fallback
            }
        }
    }
}

// Multiple Rust borrow inputs make a bounded ref return ambiguous even if
// only one input is bounded. Name the proven origin, never an inferred one.
fn bounded_return_origin(
    codegen: &RustCodegen<'_>,
    def_id: DefId,
    func: &HirFunction,
    types: &TypeTable,
    has_receiver: bool,
) -> Result<Option<Vec<DefId>>, CodegenError> {
    if !func.ret_ty.is_some_and(|ty| {
        types.is_ref_view(ty)
            && (types.is_bounded_buffer(ty)
                || crate::types::is_byte_slice_view_payload(types.peel_access_marker(ty).1, types))
    }) || func
        .params
        .iter()
        .filter(|param| {
            matches!(
                types.peel_access_marker(param.ty).0,
                Some(AccessMarker::Ref | AccessMarker::Mut)
            ) || codegen.param_is_inferred_borrow(param.def_id, param.ty)
        })
        .count()
        + usize::from(has_receiver)
        <= 1
    {
        return Ok(None);
    }
    let origins = match codegen.returned_borrow_origin(def_id) {
        Some(ReturnedBorrowProvenance::Parameter(id)) => vec![*id],
        Some(ReturnedBorrowProvenance::Parameters(ids)) if !ids.is_empty() => ids.clone(),
        Some(ReturnedBorrowProvenance::Receiver(id))
            if has_receiver && codegen.current_self_def() == Some(*id) =>
        {
            vec![*id]
        }
        Some(ReturnedBorrowProvenance::ReceiverAndParameters {
            receiver,
            parameters,
        }) if has_receiver && codegen.current_self_def() == Some(*receiver) => {
            let mut origins = parameters.clone();
            origins.push(*receiver);
            origins
        }
        _ => return Err(unsupported_bounded_return()),
    };
    if origins.iter().all(|id| {
        (has_receiver && codegen.current_self_def() == Some(*id))
            || func.params.iter().any(|p| {
                p.def_id == *id && matches!(p.mode, radix_hir::HirParamMode::Ref) && !p.optional
            })
    }) {
        Ok(Some(origins))
    } else {
        Err(unsupported_bounded_return())
    }
}

fn unsupported_bounded_return() -> CodegenError {
    CodegenError::not_yet(
        "multiple bounded ref return origins need a shared Rust lifetime".to_owned(),
        vec![DiagnosticArg::new(
            "issue",
            "rust_planned_borrow_boundary_unsupported",
        )],
    )
}

fn generate_function_inner(
    codegen: &RustCodegen<'_>,
    def_id: DefId,
    func: &HirFunction,
    types: &TypeTable,
    writer: &mut CodeWriter,
    context: FunctionEmitContext<'_>,
) -> Result<(), CodegenError> {
    if !crate::module::is_policy_specialized(func) || context.receiver.is_some() {
        return generate_function_body(codegen, def_id, func, types, writer, context);
    }
    for bindings in crate::module::policy_instances(&func.type_params)? {
        let previous = codegen.replace_policy_bindings(bindings);
        let result = generate_function_body(codegen, def_id, func, types, writer, context);
        codegen.replace_policy_bindings(previous);
        result?;
    }
    Ok(())
}

fn generated_function_name(
    codegen: &RustCodegen<'_>,
    func: &HirFunction,
    has_receiver: bool,
) -> String {
    let mut name = codegen.rust_ident(func.name).into_owned();
    if crate::module::is_policy_specialized(func) && !has_receiver {
        let members: Vec<_> = func
            .type_params
            .iter()
            .filter(|param| param.kind == GenericParamKind::Policy)
            .filter_map(|param| codegen.policy_binding(param.name))
            .collect();
        name.push_str(&codegen.policy_suffix(&members));
    }
    name
}

fn generate_function_body(
    codegen: &RustCodegen<'_>,
    def_id: DefId,
    func: &HirFunction,
    types: &TypeTable,
    writer: &mut CodeWriter,
    context: FunctionEmitContext<'_>,
) -> Result<(), CodegenError> {
    reject_unsupported_planned_borrow_boundary(codegen, def_id)?;
    let bounded_return_origin =
        bounded_return_origin(codegen, def_id, func, types, context.receiver.is_some())?;
    if bounded_return_origin.is_some()
        && (func.is_generator
            || cursor_parameter_lifetime(func, types)
            || context.return_type_override.is_some())
    {
        return Err(unsupported_bounded_return());
    }
    if func.is_generator && !codegen.shape_function_relations(def_id).is_empty() {
        return Err(CodegenError::not_yet(
            format!(
                "generator `{}` has runtime shape boundary obligations that the Rust generator ABI cannot check",
                codegen.resolve_symbol(func.name)
            ),
            vec![DiagnosticArg::new(
                "issue",
                "rust_runtime_shape_boundary_generator_unsupported",
            )],
        ));
    }
    let is_failable = codegen.is_failable_def(def_id);
    if func.is_generator && !func.is_async && context.generator_variant == GeneratorVariant::Unsplit
    {
        // Two items: the lazy producer, and a wrapper materializing it for
        // legacy consumers. Same-module cursor values select the lazy item.
        // Free functions always split; an inherent method splits when its
        // definition satisfies the lazy-method predicate (sync, non-failable,
        // borrowed receiver, outside every contract surface it implements).
        // Trait-impl copies, failable methods and owned-receiver methods emit
        // one materializing item instead.
        let variants: &[GeneratorVariant] =
            if context.receiver.is_none() || codegen.is_lazy_generator_method(def_id) {
                &[GeneratorVariant::Lazy, GeneratorVariant::Eager]
            } else {
                &[GeneratorVariant::Inline]
            };
        for &generator_variant in variants {
            generate_function_body(
                codegen,
                def_id,
                func,
                types,
                writer,
                FunctionEmitContext {
                    generator_variant,
                    ..context
                },
            )?;
        }
        return Ok(());
    }
    let is_test = func.test.is_some();

    // Faber tests are compiled as Rust tests while preserving selection state
    // through ignore reasons rather than deleting unselected tests from output.
    if is_test {
        writer.writeln("#[test]");
        if let Some(reason) = codegen.test_ignore_reason(func) {
            writer.writeln(&format!(
                "#[ignore = \"{}\"]",
                escape_ignore_reason(&reason)
            ));
        }
    }

    // Visibility must precede `async` so generated Rust stays valid
    // (`pub async fn` / `pub(crate) async fn`, not `async pub fn`).
    match context.visibility {
        FunctionVisibility::Private => {}
        FunctionVisibility::PubCrate => writer.write("pub(crate) "),
        FunctionVisibility::Pub => writer.write("pub "),
    }

    let is_async_stream = func.is_async && func.is_generator;

    // Finite `@ futura`/`fiet` maps directly to `async fn`. Async streams
    // return their cursor carrier immediately and run their producer body on a
    // background task, so the Rust item itself is not an `async fn`.
    if func.is_async && !func.is_generator {
        writer.write("async ");
    }
    writer.write("fn ");
    if is_test {
        writer.write(&format!("proba_{}", def_id.0));
    } else {
        writer.write(&generated_function_name(
            codegen,
            func,
            context.receiver.is_some(),
        ));
        if context.generator_variant == GeneratorVariant::Lazy {
            writer.write("__faber_lazy");
        }
    }

    let lazy_lifetime = (context.generator_variant == GeneratorVariant::Lazy).then(|| {
        // A borrowed receiver makes every signature lifetime-bound: elision
        // would tie `'_` to the receiver alone, so the shared carrier
        // lifetime is named explicitly and the receiver renders it too.
        if context.receiver.is_some() {
            if cursor_parameter_lifetime(func, types) {
                "'faber_cursor"
            } else {
                "'__faber_gen"
            }
        } else {
            lazy_generator_lifetime(func, types)
        }
    });
    let generic_lifetime = match context.generator_variant {
        GeneratorVariant::Lazy => {
            lazy_lifetime.filter(|lifetime| matches!(*lifetime, "'__faber_gen" | "'faber_cursor"))
        }
        // The wrapper forwards the cursor unchanged, so it must satisfy the
        // lazy producer's bound on the cursor's invariant lifetime too.
        GeneratorVariant::Eager if cursor_parameter_lifetime(func, types) => Some("'faber_cursor"),
        _ => None,
    };
    let cursor_lifetime = if cursor_parameter_lifetime(func, types) {
        "'faber_cursor"
    } else if context.receiver.is_some()
        || func.params.iter().any(|param| {
            matches!(
                types.peel_access_marker(param.ty).0,
                Some(AccessMarker::Ref | AccessMarker::Mut)
            ) || codegen.param_is_inferred_borrow(param.def_id, param.ty)
        })
    {
        "'_"
    } else {
        "'static"
    };
    let previous_cursor_lifetime =
        codegen.replace_cursor_lifetime(if cursor_lifetime == "'faber_cursor" {
            cursor_lifetime
        } else {
            "'_"
        });
    let previous_generic_map_hashers = codegen
        .replace_current_generic_map_hashers(function_map_hasher_bindings(codegen, func, types));
    write_function_type_params(
        codegen,
        def_id,
        func,
        types,
        generic_lifetime.or(bounded_return_origin.as_ref().map(|_| "'__faber_view")),
        writer,
    );

    // CLI-mounted functions get one synthetic argument slot supplied by the
    // package CLI adapter. Ordinary functions use only HIR parameters.
    // The Lazy variant names its carrier lifetime, so a borrowed receiver
    // renders that lifetime too (`&'__faber_gen self`); every other variant
    // keeps the receiver verbatim.
    let receiver_is_origin = bounded_return_origin.as_ref().is_some_and(|origins| {
        codegen
            .current_self_def()
            .is_some_and(|id| origins.contains(&id))
    });
    if receiver_is_origin && !matches!(context.receiver, Some("&self" | "&mut self")) {
        return Err(unsupported_bounded_return());
    }
    let receiver_param = context.receiver.map(|receiver| match receiver {
        "&mut self" if receiver_is_origin => "&'__faber_view mut self".to_owned(),
        "&self" if receiver_is_origin => "&'__faber_view self".to_owned(),
        "&mut self" if context.generator_variant == GeneratorVariant::Lazy => {
            format!("&{} mut self", generic_lifetime.unwrap_or("'_"))
        }
        "&self" if context.generator_variant == GeneratorVariant::Lazy => {
            format!("&{} self", generic_lifetime.unwrap_or("'_"))
        }
        other => other.to_string(),
    });
    write_function_params(
        codegen,
        def_id,
        func,
        types,
        receiver_param.as_deref(),
        context.cli_args_type,
        generic_lifetime,
        bounded_return_origin.as_deref(),
        writer,
    )?;

    codegen.replace_cursor_lifetime(cursor_lifetime);

    // Failable status is a whole-function ABI decision: every explicit return
    // and tail expression in the body must match this `Result` wrapper.
    write_function_return_contract(
        codegen,
        func,
        types,
        is_failable,
        context.return_type_override,
        lazy_lifetime,
        bounded_return_origin.is_some(),
        writer,
    )?;
    write_function_where_bounds(codegen, def_id, func, types, writer);

    codegen.replace_cursor_lifetime(previous_cursor_lifetime);

    // Bodyless free functions should be rejected before codegen. Keep a
    // defensive trap here so malformed HIR cannot silently emit a provider call.
    let previous_temps = codegen.begin_temp_scope(codegen.function_temp_scope(func));
    let previous_return_ty = codegen.replace_current_return_ty(func.ret_ty);
    let previous_err_ty = codegen.replace_current_err_ty(func.err_ty);
    let previous_kernel = codegen.replace_current_kernel(func.is_kernel);
    let previous_generic_bounds = codegen.replace_current_generic_bounds(&func.type_params);
    let previous_generator_yield_ty = codegen.replace_current_generator_yield_ty(
        func.is_generator.then_some(
            func.ret_ty
                .unwrap_or_else(|| types.primitive(Primitive::Void)),
        ),
    );
    let previous_async_stream_generator =
        codegen.replace_current_async_stream_generator(is_async_stream);
    let previous_shape_function =
        codegen.replace_current_shape_function(Some((def_id, func.params.clone())));
    let previous_self_receiver =
        codegen.replace_current_self_receiver(receiver_param.as_deref().map_or(
            SelfReceiverForm::None,
            SelfReceiverForm::from_receiver_param,
        ));
    let previous_self_return_borrowed = codegen.replace_current_self_return_borrowed(
        context
            .return_type_override
            .is_some_and(|ret| ret.starts_with("&mut ")),
    );
    let previous_return_shape = codegen.replace_current_return_shape(
        context
            .receiver
            .is_none()
            .then(|| function_return_shape(codegen, func, types))
            .flatten(),
    );
    let body_result = if let Some(body) = &func.body {
        writer.write(" ");
        if is_async_stream {
            function_prologue_locals(codegen, func, types).and_then(|size_locals| {
                generate_async_generator_block(
                    codegen,
                    body,
                    func.ret_ty,
                    func.err_ty,
                    types,
                    writer,
                    &size_locals,
                )
            })
        } else if context.generator_variant == GeneratorVariant::Eager {
            // The wrapper forwards to the lazy half; on a method that half is
            // reached through the same receiver the signature declares.
            let name = generated_function_name(codegen, func, context.receiver.is_some());
            let receiver = if context.receiver.is_some() {
                "self."
            } else {
                ""
            };
            let mut call = format!("{receiver}{name}__faber_lazy");
            // Forward every emitted generic slot, including slots that cannot
            // be inferred from the value arguments alone.
            let mut generic_args: Vec<String> = HirTypeParam::typus_params(&func.type_params)
                .map(|param| codegen.rust_ident(param.name).into_owned())
                .collect();
            let mut signature_tys: Vec<_> = func.params.iter().map(|param| param.ty).collect();
            signature_tys.extend(func.ret_ty);
            let map_hasher_keys = crate::types::generic_map_hasher_keys(&signature_tys, types);
            generic_args.extend(map_hasher_keys.iter().map(|key| {
                codegen
                    .generic_map_hasher(*key)
                    .unwrap_or_else(|| format!("__FaberMapHasher_{}", key.0))
            }));
            generic_args.extend(
                emitted_size_params(codegen, &func.type_params, &signature_tys, types)
                    .iter()
                    .map(|param| codegen.rust_ident(param.name).into_owned()),
            );
            if !generic_args.is_empty() {
                write!(call, "::<{}>", generic_args.join(", ")).ok();
            }
            call.push('(');
            let mut wrote_arg = false;
            if context.receiver.is_none() {
                for &(_, policy_sym, _) in codegen.word_policy_params(def_id) {
                    if wrote_arg {
                        call.push_str(", ");
                    }
                    wrote_arg = true;
                    call.push_str(&crate::expr::call::word_policy_param_ident(
                        codegen, policy_sym,
                    ));
                }
            }
            for param in &func.params {
                if wrote_arg {
                    call.push_str(", ");
                }
                wrote_arg = true;
                call.push_str(codegen.resolve_def(param.def_id));
            }
            call.push_str(if is_failable {
                ").collect_result()"
            } else {
                ").collect()"
            });
            writer.writeln("{");
            writer.indented(|writer| writer.writeln(&call));
            writer.write("}");
            Ok(())
        } else if func.is_generator {
            function_prologue_locals(codegen, func, types).and_then(|size_locals| {
                generate_generator_block(
                    codegen,
                    body,
                    func.ret_ty,
                    types,
                    writer,
                    context.generator_variant == GeneratorVariant::Inline,
                    is_failable,
                    &size_locals,
                )
            })
        } else {
            let plans = crate::expr::plan_region(codegen, func, types);
            if plans.is_empty() {
                function_prologue_locals(codegen, func, types).and_then(|size_locals| {
                    generate_block(
                        codegen,
                        body,
                        types,
                        writer,
                        is_failable,
                        false,
                        true,
                        func.is_async,
                        Some((def_id, &func.params)),
                        &size_locals,
                    )
                })
            } else {
                let size_locals = function_prologue_locals(codegen, func, types)?;
                writer.write(" ");
                emit_read_region_chain(
                    codegen,
                    def_id,
                    func,
                    types,
                    writer,
                    is_failable,
                    &plans,
                    0,
                    &size_locals,
                )
            }
        }
    } else {
        writer.write(" {");
        writer.newline();
        writer.indented(|writer| {
            writer.write("panic!(\"");
            writer.write(codegen.resolve_symbol(func.name));
            writer.writeln(" reached Rust codegen without a body\");");
        });
        writer.write("}");
        Ok(())
    };
    codegen.restore_current_generic_map_hashers(previous_generic_map_hashers);
    codegen.replace_current_return_ty(previous_return_ty);
    codegen.replace_current_err_ty(previous_err_ty);
    codegen.replace_current_kernel(previous_kernel);
    codegen.restore_current_generic_bounds(previous_generic_bounds);
    codegen.replace_current_generator_yield_ty(previous_generator_yield_ty);
    codegen.replace_current_async_stream_generator(previous_async_stream_generator);
    codegen.replace_current_shape_function(previous_shape_function);
    codegen.replace_current_self_receiver(previous_self_receiver);
    codegen.replace_current_self_return_borrowed(previous_self_return_borrowed);
    codegen.replace_current_return_shape(previous_return_shape);
    codegen.end_temp_scope(previous_temps);
    body_result?;

    writer.newline();
    Ok(())
}

/// Emit the planned read regions of a function body: region `index` takes its
/// borrow, guards it, and runs the rest of the chain as its fast body; its
/// fallback re-emits the body with only the enclosing regions bound, so the
/// chain costs one body copy per region.
#[allow(clippy::too_many_arguments)]
fn emit_read_region_chain(
    codegen: &RustCodegen<'_>,
    def_id: DefId,
    func: &HirFunction,
    types: &TypeTable,
    writer: &mut CodeWriter,
    is_failable: bool,
    plans: &[crate::expr::ReadRegionPlan],
    index: usize,
    size_locals: &[String],
) -> Result<(), CodegenError> {
    let body = func.body.as_ref().ok_or_else(|| CodegenError {
        message: "read-region body of a bodiless function".to_owned(),
        args: Vec::new(),
    })?;
    let Some(plan) = plans.get(index) else {
        return generate_block(
            codegen,
            body,
            types,
            writer,
            is_failable,
            false,
            true,
            func.is_async,
            Some((def_id, &func.params)),
            size_locals,
        );
    };
    let flat = crate::expr::region_flat_name(codegen, plan.root_param);
    let packed = crate::types::packed_tensor_element_width(plan.element, types);
    let element_ty = packed.map_or_else(
        || crate::types::type_to_rust(codegen, plan.element, types),
        |(_, carrier)| carrier.to_owned(),
    );
    // Only the `varia` tensor parameters that can share the root's storage
    // need the runtime comparison (the plan proved the rest disjoint).
    let root_name = codegen.resolve_def(plan.root_param);
    let guards: Vec<String> = plan
        .alias_guards
        .iter()
        .map(|param| {
            format!(
                "!{}.shares_storage_with(&{root_name})",
                codegen.resolve_def(*param)
            )
        })
        .collect();
    let guard_expr = if guards.is_empty() {
        "true".to_owned()
    } else {
        guards.join(" && ")
    };
    // The binding is keyed by the canonical alias-bind root: the read and
    // call rewrites resolve roots the same way.
    let binding_root = codegen.alias_bind_root(plan.root_param);
    codegen.set_read_region_binding(binding_root, &flat, &plan.dims, plan.access);
    writer.writeln("{");
    // `indented` takes a unit closure, so the region body carries no extra
    // indentation: generated Rust is whitespace-insensitive.
    match plan.access {
        crate::expr::RegionAccess::Snapshot => {
            let snapshot = packed.map_or_else(
                || "snapshot_flat()".to_owned(),
                |(_, carrier)| format!("snapshot_flat::<{carrier}>()"),
            );
            writer.writeln(&format!(
                "let {flat}: Option<Vec<{element_ty}>> = if {guard_expr} {{ {root_name}.{snapshot} }} else {{ None }};"
            ));
            writer.writeln(&format!("if let Some({flat}) = &{flat} {{"));
            codegen.set_read_region_callees(&plan.callees);
        }
        crate::expr::RegionAccess::Dense => {
            // A symbolic axis has no Rust binding of its own (a tensor-only
            // size param erases with the shape), so bind every size the shape
            // guard compares from the root's own extents before the guard. A
            // const-generic size is already in scope.
            let mut bound: Vec<String> = Vec::new();
            for (axis, dim) in plan.dims.iter().enumerate() {
                let crate::expr::RegionDim::Size(size_def) = *dim else {
                    continue;
                };
                if codegen
                    .const_generic_size_value_name(size_def, types)
                    .is_some()
                {
                    continue;
                }
                let name = codegen.resolve_def(size_def).to_owned();
                if bound.contains(&name) {
                    continue;
                }
                bound.push(name.clone());
                writer.writeln(&format!(
                    "let {name}: usize = ({root_name}.magnitudines()[{axis}]) as usize;"
                ));
            }
            let dims = plan
                .dims
                .iter()
                .map(|dim| crate::expr::render_dim_usize(codegen, *dim))
                .collect::<Vec<_>>()
                .join(", ");
            // A bit-packed root decodes into a fresh owned dense read; the
            // region surface (`shape`, `at`, `at_checked`) is identical.
            let packed_read = crate::types::packed_tensor_element_width(plan.element, types)
                .map(|(bits, carrier)| format!("dense_read::<{carrier}>() /* {bits}b */"))
                .unwrap_or_else(|| "try_read_dense()".to_owned());
            writer.writeln(&format!(
                "let {flat} = if {guard_expr} {{ {root_name}.{packed_read} }} else {{ None }};"
            ));
            writer.writeln(&format!(
                "if let Some({flat}) = {flat}.as_ref().filter(|read| read.shape() == &[{dims}][..]) {{"
            ));
        }
    }
    emit_read_region_chain(
        codegen,
        def_id,
        func,
        types,
        writer,
        is_failable,
        plans,
        index + 1,
        size_locals,
    )?;
    if plan.access == crate::expr::RegionAccess::Snapshot {
        codegen.clear_read_region_callees();
    }
    // The fallback re-emits the body with today's checked reads on the tensor
    // itself: the region binding ends with the fast body, or the fallback
    // would read a binding that is not in scope.
    codegen.clear_read_region_binding(binding_root);
    writer.writeln("} else {");
    generate_block(
        codegen,
        body,
        types,
        writer,
        is_failable,
        false,
        true,
        func.is_async,
        Some((def_id, &func.params)),
        size_locals,
    )?;
    writer.write("}");
    writer.write("}");
    Ok(())
}

/// # Errors
///
/// Returns [`CodegenError`] when a target gap, unsupported lowering
/// combination, or internal pipeline violation is discovered during emission.
pub fn generate_binding_probe(
    codegen: &RustCodegen<'_>,
    def_id: DefId,
    func: &HirFunction,
    types: &TypeTable,
    symbol: &str,
    probe_name: &str,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let bounded_return_origin = bounded_return_origin(codegen, def_id, func, types, false)?;
    if bounded_return_origin.is_some()
        && (func.is_generator || cursor_parameter_lifetime(func, types))
    {
        return Err(unsupported_bounded_return());
    }
    writer.writeln("#[allow(dead_code)]");
    // Same convention as the real emitter: only a finite async function is an
    // `async fn`. An async generator returns its cursor carrier immediately and
    // its call sites never `.await` it.
    let awaits_shim = func.is_async && !func.is_generator;
    if awaits_shim {
        writer.write("async ");
    }
    writer.write("fn ");
    writer.write(probe_name);
    let previous_generic_map_hashers = codegen
        .replace_current_generic_map_hashers(function_map_hasher_bindings(codegen, func, types));
    write_function_type_params(
        codegen,
        def_id,
        func,
        types,
        bounded_return_origin.as_ref().map(|_| "'__faber_view"),
        writer,
    );
    write_function_params(
        codegen,
        def_id,
        func,
        types,
        None,
        None,
        None,
        bounded_return_origin.as_deref(),
        writer,
    )?;
    write_function_return_contract(
        codegen,
        func,
        types,
        codegen.is_failable_def(def_id),
        None,
        None,
        bounded_return_origin.is_some(),
        writer,
    )?;
    write_function_where_bounds(codegen, def_id, func, types, writer);
    writer.writeln(" {");
    writer.indented(|writer| {
        writer.write(symbol);
        let typus_params = HirTypeParam::typus_params(&func.type_params).collect::<Vec<_>>();
        let map_hasher_count = crate::types::generic_map_hasher_keys(
            &func
                .params
                .iter()
                .map(|param| param.ty)
                .chain(func.ret_ty)
                .collect::<Vec<_>>(),
            types,
        )
        .len();
        let generic_arg_count = typus_params.len() + map_hasher_count;
        if generic_arg_count > 0 {
            writer.write("::<");
            let mut first = true;
            for param in typus_params {
                if !first {
                    writer.write(", ");
                }
                first = false;
                writer.write(&codegen.rust_ident(param.name));
            }
            for _ in 0..map_hasher_count {
                if !first {
                    writer.write(", ");
                }
                first = false;
                writer.write("_");
            }
            writer.write(">");
        }
        writer.write("(");
        let mut wrote_arg = false;
        for &(_, policy_sym, _) in codegen.word_policy_params(def_id) {
            if wrote_arg {
                writer.write(", ");
            }
            wrote_arg = true;
            writer.write(&crate::expr::call::word_policy_param_ident(
                codegen, policy_sym,
            ));
        }
        for param in &func.params {
            if wrote_arg {
                writer.write(", ");
            }
            wrote_arg = true;
            writer.write(&codegen.rust_binding_ident(param.def_id, param.name));
        }
        writer.write(")");
        if awaits_shim {
            writer.write(".await");
        }
        writer.newline();
    });
    writer.writeln("}");
    codegen.restore_current_generic_map_hashers(previous_generic_map_hashers);
    Ok(())
}

/// Fail closed on a planned borrow-returning boundary (SCR-06, R-PLAN-02).
///
/// A proven returned-borrow provenance or a proven required region
/// relationship is an open Rust boundary this emitter cannot yet render; the
/// plan rejects rather than letting HIR shape guess an owned return form.
fn reject_unsupported_planned_borrow_boundary(
    codegen: &RustCodegen<'_>,
    def_id: DefId,
) -> Result<(), CodegenError> {
    let Some(row) = codegen
        .representation_plan()
        .and_then(|plan| plan.functions.get(&def_id))
    else {
        return Ok(());
    };
    let borrow_returning = matches!(
        row.signature_lifetimes.returned_borrow,
        Ok(ReturnedBorrowProvenance::Parameter(_)
            | ReturnedBorrowProvenance::Parameters(_)
            | ReturnedBorrowProvenance::Receiver(_)
            | ReturnedBorrowProvenance::ReceiverAndParameters { .. }
            | ReturnedBorrowProvenance::Definition(_))
    );
    let regions_required = row
        .signature_lifetimes
        .required_relationships
        .as_ref()
        .is_ok_and(|relationships| !relationships.is_empty());
    if borrow_returning || regions_required {
        return Err(CodegenError::not_yet(
            format!(
                "function def {def_id:?} has a planned returned-borrow boundary the Rust emitter cannot render"
            ),
            vec![DiagnosticArg::new(
                "issue",
                "rust_planned_borrow_boundary_unsupported",
            )],
        ));
    }
    Ok(())
}

fn function_map_hasher_bindings(
    codegen: &RustCodegen<'_>,
    func: &HirFunction,
    types: &TypeTable,
) -> FxHashMap<TypeId, String> {
    let mut signature_tys: Vec<_> = func.params.iter().map(|param| param.ty).collect();
    signature_tys.extend(func.ret_ty);
    let mut reserved = func
        .type_params
        .iter()
        .map(|param| codegen.resolve_symbol(param.name).to_owned())
        .collect::<FxHashSet<_>>();
    let mut bindings = FxHashMap::default();
    for key in crate::types::generic_map_hasher_keys(&signature_tys, types) {
        let mut name = format!("__FaberMapHasher_{}", key.0);
        while !reserved.insert(name.clone()) {
            name.push('_');
        }
        bindings.insert(key, name);
    }
    bindings
}

fn write_function_type_params(
    codegen: &RustCodegen<'_>,
    def_id: DefId,
    func: &HirFunction,
    types: &TypeTable,
    capture_lifetime: Option<&str>,
    writer: &mut CodeWriter,
) {
    // Size params referenced by a width-capable signature position (vector/
    // matrix width, bounded capacities) lower as const generics (S0-G3R);
    // tensor-era signatures whose carrier erases shape keep them dropped so
    // rustc never sees an uninferable `const N: usize`. Typus params stay
    // ahead of const generics so positional call-site turbofish `<T>` keeps
    // binding the type slot.
    let typus_params = HirTypeParam::typus_params(&func.type_params).collect::<Vec<_>>();
    let mut signature_tys: Vec<TypeId> = func.params.iter().map(|param| param.ty).collect();
    if let Some(ret) = func.ret_ty {
        signature_tys.push(ret);
    }
    let map_hasher_keys = crate::types::generic_map_hasher_keys(&signature_tys, types);
    let size_params = emitted_size_params(codegen, &func.type_params, &signature_tys, types);
    // A cursor's producer lifetime also bounds generic captures in a lazy
    // body; use one declaration rather than introducing an unrelated lifetime.
    let named_lifetime = cursor_parameter_lifetime(func, types)
        .then_some("'faber_cursor")
        .or(capture_lifetime);
    if typus_params.is_empty()
        && size_params.is_empty()
        && map_hasher_keys.is_empty()
        && named_lifetime.is_none()
    {
        return;
    }
    writer.write("<");
    if let Some(lifetime) = named_lifetime {
        writer.write(lifetime);
    }
    for (index, param) in typus_params.iter().enumerate() {
        if named_lifetime.is_some() || index > 0 {
            writer.write(", ");
        }
        writer.write(&codegen.rust_ident(param.name));
        write_type_param_bounds(codegen, def_id, func, param, types, writer);
        if let Some(lifetime) = capture_lifetime {
            writer.write(" + ");
            writer.write(lifetime);
        }
    }
    for (index, key) in map_hasher_keys.iter().enumerate() {
        if named_lifetime.is_some() || !typus_params.is_empty() || index > 0 {
            writer.write(", ");
        }
        if let Some(name) = codegen.generic_map_hasher(*key) {
            writer.write(&name);
        } else {
            writer.write(&format!("__FaberMapHasher_{}", key.0));
        }
        writer.write(": std::hash::BuildHasher + Default + Clone");
    }
    for (index, param) in size_params.iter().enumerate() {
        if named_lifetime.is_some()
            || !typus_params.is_empty()
            || !map_hasher_keys.is_empty()
            || index > 0
        {
            writer.write(", ");
        }
        writer.write("const ");
        writer.write(codegen.resolve_symbol(param.name));
        writer.write(": usize");
    }
    writer.write(">");
}

/// Size params referenced by a width-capable signature position, or used as
/// runtime values without an exact tensor-axis witness, lower as Rust const
/// generics. Tensor-only signatures whose carrier erases shape still drop the
/// otherwise uninferable slots. Returns params in source declaration order.
pub(crate) fn emitted_size_params<'p>(
    codegen: &RustCodegen<'_>,
    params: &'p [HirTypeParam],
    signature_tys: &[TypeId],
    types: &TypeTable,
) -> Vec<&'p HirTypeParam> {
    let mut seen_nominals = FxHashSet::default();
    emitted_size_params_in(codegen, params, signature_tys, types, &mut seen_nominals)
}

pub(crate) fn emitted_size_params_in<'p>(
    codegen: &RustCodegen<'_>,
    params: &'p [HirTypeParam],
    signature_tys: &[TypeId],
    types: &TypeTable,
    seen_nominals: &mut FxHashSet<DefId>,
) -> Vec<&'p HirTypeParam> {
    params
        .iter()
        .filter(|param| param.kind == GenericParamKind::Size)
        .filter(|param| {
            let referenced_by_width = signature_tys.iter().any(|ty| {
                crate::vector_width::size_params_in_type_in_module(
                    codegen,
                    *ty,
                    types,
                    seen_nominals,
                )
                .contains(&param.name)
            });
            (referenced_by_width || function_needs_runtime_size_generic(codegen, param, types))
                && plan_admits_const_generic(
                    codegen,
                    param.name,
                    signature_tys,
                    types,
                    seen_nominals,
                )
        })
        .collect()
}

/// Tensor shapes are erased by Rust's dynamic tensor carrier. A size parameter
/// used to construct a value with no tensor-axis witness must therefore remain
/// a const generic so its run-time extent is available in the function body.
fn function_needs_runtime_size_generic(
    codegen: &RustCodegen<'_>,
    param: &HirTypeParam,
    types: &TypeTable,
) -> bool {
    let Some(function) = codegen.function_for_type_param(param.def_id) else {
        return false;
    };
    let Some(body) = &function.body else {
        return false;
    };
    let mut uses = SizeParamValueUse {
        defs: vec![param.def_id],
        found: Vec::new(),
    };
    uses.visit_block(body);
    uses.found.contains(&param.def_id)
        && !function.params.iter().any(|candidate| {
            !candidate.optional
                && !candidate.sponte
                && tensor_axis_of_size(candidate.ty, param.name, types).is_some()
        })
}

/// Whether the plan still admits a const-generic slot for one size param
/// (SCR-06, R-PLAN-04/R-PLAN-05): every signature type that references the
/// param must either lack a plan row or preserve its indexed identity. A
/// row that erases, checks, or refuses the distinction drops the slot.
fn plan_admits_const_generic(
    codegen: &RustCodegen<'_>,
    size_param: Symbol,
    signature_tys: &[radix_types::TypeId],
    types: &TypeTable,
    seen_nominals: &mut FxHashSet<DefId>,
) -> bool {
    signature_tys.iter().all(|ty| {
        !crate::vector_width::size_params_in_type_in_module(codegen, *ty, types, seen_nominals)
            .contains(&size_param)
            || plan_preserves_const_generics(codegen, *ty).unwrap_or(true)
    })
}

/// Write the bound list for one typus param (SCR-06, R-PLAN-04).
///
/// `Clone`/`Default` are carrier mechanics the generated body relies on; the
/// plan can refuse `Clone` (duplication unproven) and appends further
/// canonical bounds only when a conditional capability is proven.
fn write_type_param_bounds(
    codegen: &RustCodegen<'_>,
    def_id: DefId,
    func: &HirFunction,
    param: &HirTypeParam,
    types: &TypeTable,
    writer: &mut CodeWriter,
) {
    let plan_row = plan_row_for_param(codegen, types, param.name);
    let clone_refused = plan_row.is_some_and(|row| {
        row.generic_bounds.iter().any(|decision| {
            matches!(
                decision,
                GenericBoundDecision::BoundRefused {
                    bound: ConditionalBound::Clone,
                    ..
                }
            )
        })
    });
    let mut bounds: Vec<String> = Vec::new();
    let signature_tys: Vec<_> = func
        .params
        .iter()
        .map(|param| param.ty)
        .chain(func.ret_ty)
        .collect();
    if crate::types::generic_map_hasher_keys(&signature_tys, types)
        .iter()
        .any(|key| matches!(type_from_id(*key, types), Type::Param(name) if name == param.name))
    {
        bounds.push("Eq".to_owned());
        bounds.push("std::hash::Hash".to_owned());
    }
    if !clone_refused {
        bounds.push("Clone".to_owned());
    }
    // D1.1: `T implet Orderable<T>` becomes the trait bound `T: Orderable<T>`.
    // A bounded parameter's witnesses are genus types, which do not derive
    // `Default`, so the zero-value carrier bound is left off for it.
    if let radix_hir::HirTypeParamConstraint::Implements(contracts) = &param.constraint {
        for contract in contracts {
            // D1.4: the ordering bound is the generated `FaberOrd` trait,
            // which built-ins, tuples, and conforming genera implement.
            if types.ordering_contract == Some(contract.contract) {
                bounds.push(crate::ordering::FABER_ORD_TRAIT.to_owned());
                continue;
            }
            let mut spelling = codegen.resolve_def(contract.contract).to_owned();
            if !contract.args.is_empty() {
                let args: Vec<String> = contract
                    .args
                    .iter()
                    .map(|arg| crate::types::type_to_rust(codegen, *arg, types))
                    .collect();
                spelling.push('<');
                spelling.push_str(&args.join(", "));
                spelling.push('>');
            }
            bounds.push(spelling);
        }
    } else if param_emits_default(codegen, def_id, param, types) {
        bounds.push("Default".to_owned());
    }
    // What the body applies to the parameter, and what the callees it passes
    // the parameter to apply in turn. `Default` is the carrier bound decided
    // above, never inherited from a callee.
    let name = codegen.resolve_symbol(param.name);
    for bound in codegen
        .generic_bounds(types)
        .demands(def_id, param.name)
        .filter(|bound| *bound != Bound::Default && !bound.is_where_predicate())
    {
        let spelling = bound.render(name);
        if !bounds.contains(&spelling) {
            bounds.push(spelling);
        }
    }
    if func.is_async && func.is_generator {
        bounds.push("Send + 'static".to_owned());
    }
    if function_type_param_needs_from_value(func, param.name, types) {
        // 'static: try_sermo_materialize_auto monomorph TypeId dispatch.
        if !(func.is_async && func.is_generator)
            && !bounds
                .iter()
                .any(|existing| existing == "'static" || existing == "Send + 'static")
        {
            bounds.push("'static".to_owned());
        }
        if !bounds.iter().any(|existing| existing == "faber::FromValor") {
            bounds.push("faber::FromValor".to_owned());
        }
    }
    if let Some(row) = plan_row {
        for decision in &row.generic_bounds {
            if let GenericBoundDecision::BoundProven(bound) = decision {
                let spelling = match bound {
                    ConditionalBound::Clone => "Clone",
                    ConditionalBound::Copy => "Copy",
                    ConditionalBound::PartialEq => "PartialEq",
                    ConditionalBound::Eq => "Eq",
                    ConditionalBound::Hash => "Hash",
                };
                if !bounds.iter().any(|existing| existing == spelling) {
                    bounds.push(spelling.to_owned());
                }
            }
        }
    }
    for requirement in codegen.tensor_edge_policy_requirements(def_id) {
        if matches!(type_from_id(requirement.policy_type, types), Type::Param(name) if name == param.name)
        {
            let element = crate::types::type_to_rust(codegen, requirement.element_type, types);
            let provider = format!(
                "faber::TensorEdgePolicyProvider<{element}, {}>",
                requirement.rank
            );
            if !bounds.contains(&provider) {
                bounds.push(provider);
            }
        }
    }
    writer.write(": ");
    writer.write(&bounds.join(" + "));
}

fn write_function_where_bounds(
    codegen: &RustCodegen<'_>,
    def_id: DefId,
    func: &HirFunction,
    types: &TypeTable,
    writer: &mut CodeWriter,
) {
    let mut predicates: Vec<String> = Vec::new();
    for param in HirTypeParam::typus_params(&func.type_params) {
        let name = codegen.resolve_symbol(param.name);
        for bound in codegen
            .generic_bounds(types)
            .demands(def_id, param.name)
            .filter(|bound| bound.is_where_predicate())
        {
            let predicate = bound.render(name);
            if !predicates.contains(&predicate) {
                predicates.push(predicate);
            }
        }
    }
    if !predicates.is_empty() {
        writer.write(" where ");
        writer.write(&predicates.join(", "));
    }
}

/// Whether a typus param's bounds start with `Default`, the zero-value
/// carrier every plain generic function declares.
///
/// A constrained (`implet`) param's witnesses are genus types, which do not
/// derive `Default`. A tensor edge-policy param is only a `limes<P>` type
/// argument; its witnesses are genus types without a derived `Default`, and
/// the `TensorEdgePolicyProvider` bound carries everything it needs.
pub(crate) fn param_emits_default(
    codegen: &RustCodegen<'_>,
    def_id: DefId,
    param: &HirTypeParam,
    types: &TypeTable,
) -> bool {
    if matches!(
        param.constraint,
        radix_hir::HirTypeParamConstraint::Implements(_)
    ) {
        return false;
    }
    !codegen
        .tensor_edge_policy_requirements(def_id)
        .iter()
        .any(|requirement| {
            matches!(type_from_id(requirement.policy_type, types), Type::Param(name) if name == param.name)
        })
}

fn write_param_mode_type(
    marker: Option<AccessMarker>,
    ty_str: &str,
    capture_lifetime: Option<&str>,
    writer: &mut CodeWriter,
) {
    match marker {
        Some(AccessMarker::Ref | AccessMarker::Mut) => {
            writer.write("&");
            if let Some(lifetime) = capture_lifetime {
                writer.write(lifetime);
                writer.write(" ");
            }
            if marker == Some(AccessMarker::Mut) {
                writer.write("mut ");
            }
            writer.write(ty_str);
        }
        Some(AccessMarker::Own | AccessMarker::Copy) | None => writer.write(ty_str),
    }
}

fn write_function_params(
    codegen: &RustCodegen<'_>,
    def_id: DefId,
    func: &HirFunction,
    types: &TypeTable,
    receiver: Option<&str>,
    cli_args_type: Option<&str>,
    capture_lifetime: Option<&str>,
    bounded_return_origin: Option<&[DefId]>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    // F-CAP-01 revalidation: proven parameter postures from the plan must
    // agree with the declared access markers before any carrier is rendered.
    let parameter_forms = codegen
        .representation_plan()
        .and_then(|plan| plan.functions.get(&def_id))
        .map(|row| &row.parameter_forms);
    // P-CAP-03 at the declaration: an unmarked/`own` Faber parameter renders
    // as an owned Rust binding, so a body that mutates it needs the Rust
    // `mut` binding modifier (E0596 otherwise).
    let mutated_params = func
        .body
        .as_ref()
        .map(|body| body_mutated_params(codegen, func, body, types))
        .unwrap_or_default();
    writer.write("(");
    let mut wrote_param = false;
    if let Some(receiver) = receiver {
        writer.write(receiver);
        wrote_param = true;
    } else {
        for &(_, policy_sym, slot) in codegen.word_policy_params(def_id) {
            if wrote_param {
                writer.write(", ");
            }
            wrote_param = true;
            writer.write(&crate::expr::call::word_policy_param_ident(
                codegen, policy_sym,
            ));
            writer.write(": ");
            writer.write(crate::expr::call::word_policy_rust_type(slot));
        }
    }
    for param in &func.params {
        let capture_lifetime = capture_lifetime.or_else(|| {
            bounded_return_origin
                .is_some_and(|ids| ids.contains(&param.def_id))
                .then_some("'__faber_view")
        });
        if wrote_param {
            writer.write(", ");
        }
        wrote_param = true;
        // Access is a fact on the declared type. HIR keeps `HirParamMode` as
        // derived plumbing for analyses, but it is not an ABI input here.
        let (declared_marker, payload_ty) = types.peel_access_marker(param.ty);
        // A read-only unmarked parameter is lent, not copied (`param_borrow`).
        let inferred_borrow =
            declared_marker.is_none() && codegen.param_is_inferred_borrow(param.def_id, param.ty);
        let marker = if inferred_borrow {
            Some(AccessMarker::Ref)
        } else {
            declared_marker
        };
        if let Some(forms) = parameter_forms
            && let Some(planned) = forms
                .iter()
                .find(|form| form.parameter == param.def_id)
                .and_then(|form| form.form.as_ref().ok())
            && planned_parameter_form_conflicts(*planned, declared_marker)
        {
            return Err(CodegenError {
                message: format!(
                    "planned parameter posture for `{}` conflicts with its declared access marker",
                    codegen.resolve_symbol(param.name)
                ),
                args: vec![DiagnosticArg::new(
                    "issue",
                    "rust_planned_parameter_posture_conflict",
                )],
            });
        }
        let optional_wrapper = param.optional && param.default.is_none();
        let function_borrow = !optional_wrapper
            && matches!(marker, Some(AccessMarker::Ref | AccessMarker::Mut))
            && type_is_function_value(payload_ty, types);
        if (matches!(marker, Some(AccessMarker::Mut)) && optional_wrapper)
            || (matches!(marker, None | Some(AccessMarker::Own | AccessMarker::Copy))
                && !function_borrow
                && !codegen.is_rebound_alias_cell(param.def_id)
                && mutated_params.contains(&param.def_id))
            // Bounded re-pointable `ref` parameters instead get an inferred
            // local carrier, so its lifetime need not equal the input lifetime.
            || (matches!(marker, Some(AccessMarker::Ref))
                && !optional_wrapper
                && !function_borrow
                && !is_bounded_ref_parameter(param, types)
                && mutated_params.contains(&param.def_id))
        {
            writer.write("mut ");
        }
        writer.write(&codegen.rust_binding_ident(param.def_id, param.name));
        writer.write(": ");
        // Function values are shared `Rc<dyn Fn>` in every slot (operator
        // ruling 2026-09-24), so capturing closures inhabit parameters,
        // optional slots, and returns alike; an access marker adds `&` or
        // `&mut` around the `Rc`.
        //
        // U2: dispatch-typed payloads (interfaces, `∩`) render `dyn Trait`,
        // which is unsized — a bare
        // parameter slot takes it by reference (`&dyn Trait`), matching Faber's
        // receiver-oriented method analysis. Owned-marker slots keep
        // `Box<dyn Trait>`.
        let payload_renders_dyn =
            crate::heritage::type_renders_as_dyn_trait(codegen, types.get(payload_ty));
        let inferred_slice = codegen.param_is_inferred_slice_borrow(param.def_id, param.ty);
        let ty_str = if marker == Some(AccessMarker::Ref)
            && let Some(view) = crate::types::bounded_list_view_type(codegen, payload_ty, types)
        {
            view
        } else if function_borrow
            || inferred_borrow
            || inferred_slice
            || (marker.is_none() && !optional_wrapper)
        {
            if inferred_slice
                && let Type::Array(element) = crate::type_shape::type_from_id(payload_ty, types)
            {
                // A proven list parameter needs only the contiguous view,
                // not Vec's capacity/ownership metadata. Keep the element
                // carrier identical to Vec storage (notably for dyn interfaces).
                format!("[{}]", owned_type_to_rust(codegen, element, types))
            } else {
                parameter_type_to_rust(codegen, payload_ty, types)
            }
        } else {
            match marker {
                Some(AccessMarker::Own | AccessMarker::Copy) | None => {
                    owned_type_to_rust(codegen, payload_ty, types)
                }
                Some(AccessMarker::Ref | AccessMarker::Mut) => {
                    type_to_rust(codegen, payload_ty, types)
                }
            }
        };
        // An unmarked contract-typed parameter whose body calls a `&mut self`
        // contract method borrows mutably; call sites read the same fact.
        let dyn_mutable = marker == Some(AccessMarker::Mut)
            || (marker.is_none() && codegen.local_requires_mutable_binding(param.def_id));
        let dyn_prefix = format!(
            "&{}{}",
            capture_lifetime.map_or_else(String::new, |lifetime| format!("{lifetime} ")),
            if dyn_mutable { "mut " } else { "" }
        );
        let dyn_by_reference =
            payload_renders_dyn && !matches!(marker, Some(AccessMarker::Own | AccessMarker::Copy));
        if inferred_borrow
            && let Some(inner_ty) = crate::type_shape::optional_value_type(payload_ty, types)
        {
            writer.write("Option<");
            write_param_mode_type(
                Some(AccessMarker::Ref),
                &parameter_type_to_rust(codegen, inner_ty, types),
                capture_lifetime,
                writer,
            );
            writer.write(">");
        } else if optional_wrapper {
            writer.write("Option<");
            if dyn_by_reference && marker.is_none() {
                writer.write(&dyn_prefix);
            }
            write_param_mode_type(marker, &ty_str, capture_lifetime, writer);
            writer.write(">");
        } else if function_borrow && matches!(marker, Some(AccessMarker::Mut)) {
            writer.write(&ty_str.replacen('&', "&mut ", 1));
        } else if function_borrow {
            writer.write(&ty_str);
        } else if dyn_by_reference {
            writer.write(&dyn_prefix);
            writer.write(&ty_str);
        } else {
            write_param_mode_type(marker, &ty_str, capture_lifetime, writer);
        }
    }
    if receiver.is_none()
        && let Some((ident, _)) = function_return_shape(codegen, func, types)
    {
        if wrote_param {
            writer.write(", ");
        }
        wrote_param = true;
        writer.write(&ident);
        writer.write(": ");
        writer.write(crate::return_shape::RETURN_SHAPE_RUST_TYPE);
    }
    if let Some(param) = &func.cli_args {
        if wrote_param {
            writer.write(", ");
        }
        writer.write(&codegen.rust_binding_ident(param.def_id, param.name));
        writer.write(": ");
        writer.write(cli_args_type.unwrap_or("CliArgs"));
    }
    writer.write(")");
    Ok(())
}

/// The trailing result-shape argument of a free generic function returning
/// `tensor<T, S>` for a size parameter `S` no parameter mentions: its Rust
/// identifier and `S`. See `crate::return_shape`.
fn function_return_shape(
    codegen: &RustCodegen<'_>,
    func: &HirFunction,
    types: &TypeTable,
) -> Option<(String, Symbol)> {
    let param_tys: Vec<TypeId> = func.params.iter().map(|param| param.ty).collect();
    let size = crate::return_shape::return_shape_param(
        func.type_params
            .iter()
            .filter(|param| param.kind == GenericParamKind::Size)
            .map(|param| param.name),
        &param_tys,
        func.ret_ty,
        types,
    )?;
    Some((
        crate::return_shape::return_shape_ident(codegen.resolve_symbol(size)),
        size,
    ))
}

/// Whether a proven parameter posture contradicts the declared access
/// marker (F-CAP-01): a shared/move posture cannot back a mutable marker, a
/// mutable posture cannot back a shared or unmarked slot, and a move posture
/// cannot back a shared marker.
fn planned_parameter_form_conflicts(form: ValueForm, marker: Option<AccessMarker>) -> bool {
    matches!(
        (form, marker),
        (ValueForm::SharedBorrow, Some(AccessMarker::Mut))
            | (ValueForm::MutableBorrow, None | Some(AccessMarker::Ref))
            | (ValueForm::Moved, Some(AccessMarker::Ref))
    )
}

/// Writes ` -> T` for a signature, omitting the clause for the unit type.
fn write_return_clause(ret_ty: &str, writer: &mut CodeWriter) {
    if ret_ty != "()" {
        writer.write(" -> ");
        writer.write(ret_ty);
    }
}

fn bounded_return_type(
    codegen: &RustCodegen<'_>,
    ret_ty: TypeId,
    types: &TypeTable,
    bounded_return: bool,
) -> Result<String, CodegenError> {
    let rendered = owned_type_to_rust(codegen, ret_ty, types);
    if bounded_return {
        let payload = rendered
            .strip_prefix('&')
            .ok_or_else(unsupported_bounded_return)?;
        Ok(format!("&'__faber_view {payload}"))
    } else {
        Ok(rendered)
    }
}

fn write_function_return_contract(
    codegen: &RustCodegen<'_>,
    func: &HirFunction,
    types: &TypeTable,
    is_failable: bool,
    return_type_override: Option<&str>,
    lazy_generator: Option<&str>,
    bounded_return: bool,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if func.is_async && func.is_generator {
        writer.write(&format!(" -> {}<", runtime_item(&GEN_ASYNC_CURSOR)?));
        if let Some(ret_ty) = return_type_override {
            writer.write(ret_ty);
        } else if let Some(ret_ty) = func.ret_ty {
            writer.write(&owned_type_to_rust(codegen, ret_ty, types));
        } else {
            writer.write("()");
        }
        writer.write(", ");
        writer.write(&async_stream_error_type_to_rust(
            codegen,
            func.err_ty,
            types,
        )?);
        writer.write(">");
    } else if func.is_generator {
        let item_ty = if let Some(ret_ty) = func.ret_ty {
            owned_type_to_rust(codegen, ret_ty, types)
        } else {
            "()".to_owned()
        };
        if let Some(lifetime) = lazy_generator {
            writer.write(&format!(
                " -> {}<{lifetime}, {item_ty}",
                runtime_item(&GEN_GEN)?
            ));
            if is_failable {
                writer.write(", ");
                writer.write(&failable_error_type_to_rust(codegen, func.err_ty, types)?);
            }
            writer.write(">");
        } else if is_failable {
            writer.write(" -> Result<Vec<");
            writer.write(&item_ty);
            writer.write(">, ");
            writer.write(&failable_error_type_to_rust(codegen, func.err_ty, types)?);
            writer.write(">");
        } else {
            writer.write(" -> Vec<");
            writer.write(&item_ty);
            writer.write(">");
        }
    } else if is_failable {
        writer.write(" -> Result<");
        if let Some(ret_ty) = return_type_override {
            writer.write(ret_ty);
        } else if let Some(ret_ty) = func.ret_ty {
            if types.equals(ret_ty, types.primitive(Primitive::Never)) {
                // `Result<! , E>` still requires the unstable never_type feature.
                // Infallible preserves the contract: the success branch cannot
                // contain a value, while the host failure remains representable.
                writer.write("std::convert::Infallible");
            } else {
                writer.write(&bounded_return_type(
                    codegen,
                    ret_ty,
                    types,
                    bounded_return,
                )?);
            }
        } else {
            writer.write("()");
        }
        writer.write(", ");
        writer.write(&failable_error_type_to_rust(codegen, func.err_ty, types)?);
        writer.write(">");
    } else if let Some(ret_ty) = return_type_override {
        write_return_clause(ret_ty, writer);
    } else if let Some(ret_ty) = func.ret_ty {
        let rendered = bounded_return_type(codegen, ret_ty, types, bounded_return)?;
        write_return_clause(&rendered, writer);
    }
    Ok(())
}

fn generate_generator_block(
    codegen: &RustCodegen<'_>,
    block: &HirBlock,
    yield_ty: Option<TypeId>,
    types: &TypeTable,
    writer: &mut CodeWriter,
    collect: bool,
    is_failable: bool,
    size_locals: &[String],
) -> Result<(), CodegenError> {
    // Lazy sync generator: the body becomes an `async` block, which rustc
    // lowers to a state machine (locals hoisted, one state per `cede`). The
    // consumer polls it by hand with a no-op waker, so nothing runs until a
    // value is pulled and no thread, `Send`, or executor is involved.
    let item_ty = yield_ty.map_or_else(
        || "()".to_owned(),
        |yield_ty| type_to_rust(codegen, yield_ty, types),
    );
    let gen_type = runtime_item(&GEN_GEN)?;
    let yield_type = runtime_item(&GEN_YIELD)?;
    let slot = codegen.scratch(Scratch::Slot);
    let yield_handle = codegen.scratch(Scratch::Yield);
    writer.writeln("{");
    let mut block_result = Ok(());
    writer.indented(|writer| {
        writer.writeln(&format!(
            "let {slot} = std::rc::Rc::new(std::cell::RefCell::new(None::<{item_ty}>));"
        ));
        writer.writeln(&format!(
            "let {yield_handle} = {yield_type}::new(std::rc::Rc::clone(&{slot}));"
        ));
        writer.writeln(&format!("{gen_type}::new({slot}, async move {{"));
        writer.indented(|writer| {
            for local in size_locals {
                writer.writeln(local);
            }
            for stmt in &block.statements {
                if block_result.is_err() {
                    return;
                }
                block_result = crate::stmt::generate_stmt(
                    codegen,
                    stmt,
                    types,
                    writer,
                    is_failable,
                    false,
                    false,
                );
            }
            if let Some(expr) = &block.expr {
                if block_result.is_err() {
                    return;
                }
                block_result = crate::expr::generate_expr(
                    codegen,
                    expr,
                    types,
                    writer,
                    is_failable,
                    false,
                    false,
                );
                writer.writeln(";");
            }
            writer.writeln("Ok(())");
        });
        writer.writeln(if collect && is_failable {
            "}).collect_result()"
        } else if collect {
            "}).collect()"
        } else {
            "})"
        });
    });
    block_result?;
    writer.write("}");
    Ok(())
}

fn generate_async_generator_block(
    codegen: &RustCodegen<'_>,
    block: &HirBlock,
    yield_ty: Option<TypeId>,
    err_ty: Option<TypeId>,
    types: &TypeTable,
    writer: &mut CodeWriter,
    size_locals: &[String],
) -> Result<(), CodegenError> {
    let cursor_type = runtime_item(&GEN_ASYNC_CURSOR)?;
    let shared_type = runtime_item(&GEN_ASYNC_CURSOR_SHARED)?;
    let block_on = runtime_item(&GEN_BLOCK_ON)?;
    let yield_handle = codegen.scratch(Scratch::Yield);
    let cursor = codegen.scratch(Scratch::Cursor);
    let finish = codegen.scratch(Scratch::Finish);
    let result = codegen.scratch(Scratch::Result);
    writer.writeln("{");
    let mut block_result = Ok(());
    writer.indented(|writer| {
        let item_ty = yield_ty.map_or_else(
            || "()".to_owned(),
            |yield_ty| owned_type_to_rust(codegen, yield_ty, types),
        );
        let err_ty = match async_stream_error_type_to_rust(codegen, err_ty, types) {
            Ok(err_ty) => err_ty,
            Err(err) => {
                block_result = Err(err);
                return;
            }
        };
        let can_propagate_failure = err_ty != "std::convert::Infallible";
        writer.write(&format!(
            "let {yield_handle} = std::sync::Arc::new({shared_type}::<"
        ));
        writer.write(&item_ty);
        writer.write(", ");
        writer.write(&err_ty);
        writer.writeln(">::new());");
        writer.writeln(&format!(
            "let {cursor} = std::sync::Arc::clone(&{yield_handle});"
        ));
        writer.writeln("std::thread::spawn(move || {");
        writer.indented(|writer| {
            writer.writeln(&format!("let {finish} = {yield_handle};"));
            writer.writeln(&format!(
                "let {yield_handle} = std::sync::Arc::clone(&{finish});"
            ));
            writer.write(&format!("let {result}: Result<(), "));
            writer.write(&err_ty);
            writer.writeln(&format!("> = {block_on}(async move {{"));
            writer.indented(|writer| {
                for local in size_locals {
                    writer.writeln(local);
                }
                writer.writeln(&format!(
                    "if !{yield_handle}.wait_for_request() {{ return Ok(()); }}"
                ));
                for stmt in &block.statements {
                    if block_result.is_err() {
                        return;
                    }
                    block_result = crate::stmt::generate_stmt_with_async_materialization(
                        codegen,
                        stmt,
                        types,
                        writer,
                        can_propagate_failure,
                        false,
                        false,
                        true,
                    );
                }
                if let Some(expr) = &block.expr {
                    if block_result.is_err() {
                        return;
                    }
                    block_result = crate::expr::generate_expr_with_async_materialization(
                        codegen,
                        expr,
                        types,
                        writer,
                        can_propagate_failure,
                        false,
                        false,
                        true,
                    );
                    writer.writeln(";");
                }
                writer.writeln("Ok(())");
            });
            writer.writeln("});");
            writer.writeln(&format!("{finish}.finish({result});"));
        });
        writer.writeln("});");
        writer.writeln(&format!("{cursor_type}::new({cursor})"));
    });
    block_result?;
    writer.write("}");
    Ok(())
}

fn async_stream_error_type_to_rust(
    codegen: &RustCodegen<'_>,
    err_ty: Option<TypeId>,
    types: &TypeTable,
) -> Result<String, CodegenError> {
    if err_ty.is_none() {
        return Ok("std::convert::Infallible".to_owned());
    }
    failable_error_type_to_rust(codegen, err_ty, types)
}

fn escape_ignore_reason(reason: &str) -> String {
    reason.replace('\\', r"\\").replace('"', "\\\"")
}

/// Emit a Rust struct and any inherent items declared on the Faber `genus`.
///
/// Instance fields become public Rust fields. Static `generis` fields become
/// associated constants in the inherent `impl` block so they do not duplicate
/// instance storage.
///
/// Synthesized `impl Contract for Struct` blocks for `implet` live in
/// [`crate::heritage`].
///
/// # Errors
///
/// Returns [`CodegenError`] when a target gap, unsupported lowering
/// combination, or internal pipeline violation is discovered during emission.
pub fn generate_struct(
    codegen: &RustCodegen<'_>,
    def_id: DefId,
    s: &HirStruct,
    types: &TypeTable,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if !crate::module::has_finite_policies(&s.type_params) {
        return generate_struct_body(codegen, def_id, s, types, writer);
    }
    for bindings in crate::module::policy_instances(&s.type_params)? {
        let previous = codegen.replace_policy_bindings(bindings);
        let result = generate_struct_body(codegen, def_id, s, types, writer);
        codegen.replace_policy_bindings(previous);
        result?;
    }
    Ok(())
}

pub(crate) fn struct_declaration_name(codegen: &RustCodegen<'_>, s: &HirStruct) -> String {
    let mut name = codegen.rust_ident(s.name).into_owned();
    if crate::module::has_finite_policies(&s.type_params) {
        match codegen.bound_nominal_policy_suffix(&s.type_params) {
            Ok(suffix) => name.push_str(&suffix),
            Err(error) => codegen.record_deferred_error(error),
        }
    }
    name
}

fn generate_struct_body(
    codegen: &RustCodegen<'_>,
    def_id: DefId,
    s: &HirStruct,
    types: &TypeTable,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    // Own instance fields, from the same registry that drives struct literals.
    let fields = codegen.struct_instance_fields(def_id);

    reject_rust_field_name_collisions(
        codegen,
        "genus",
        s.name,
        fields.iter().map(|field| field.name),
    )?;

    let (plan_type_id, plan_row) = plan_row_for_nominal(codegen, types, def_id)
        .map_or((None, None), |(id, row)| (Some(id), Some(row)));
    let manual_partial_eq = crate::module::has_finite_policies(&s.type_params)
        && fields
            .iter()
            .any(|field| matches!(types.get(field.ty), Type::Map(..) | Type::Ledger(..)))
        && fields.iter().all(|field| {
            !field.shared
                && !field.sponte
                && codegen.boxed_field(def_id, field.name).is_none()
                && type_supports_partial_eq(codegen, field.ty, types)
        });
    let manual_debug = write_declaration_derives(
        codegen,
        plan_row,
        plan_type_id,
        fields.iter().map(|field| field.ty).collect::<Vec<_>>(),
        fields
            .iter()
            .any(|field| codegen.boxed_field(def_id, field.name).is_some()),
        fields.iter().any(|field| field.shared),
        manual_partial_eq,
        DebugImpl::ConstructionLiteral,
        types,
        writer,
    );
    writer.write("pub struct ");
    writer.write(&struct_declaration_name(codegen, s));
    write_type_param_list(
        codegen,
        &s.type_params,
        &fields.iter().map(|field| field.ty).collect::<Vec<_>>(),
        types,
        writer,
    );

    writer.writeln(" {");
    let unused_type_params = if fields.is_empty() {
        HirTypeParam::typus_params(&s.type_params)
            .map(|param| param.name)
            .collect()
    } else {
        Vec::new()
    };
    writer.indented(|writer| {
        for field in &fields {
            writer.write("pub ");
            writer.write(&codegen.rust_field_ident(field.name));
            writer.write(": ");
            let ty_str = owned_type_to_rust(codegen, field.ty, types);
            if let Some(boxed) = codegen.boxed_field(def_id, field.name) {
                // D12.2: this field closes a type cycle; Rust needs indirection.
                writer.write(&crate::recursive_fields::boxed_field_rust_type(
                    codegen, boxed, field.ty, types,
                ));
            } else if field.shared {
                let stored = if field.sponte && !type_id_is_option(field.ty, types) {
                    format!("Option<{ty_str}>")
                } else {
                    ty_str
                };
                writer.write(&format!("std::rc::Rc<std::cell::RefCell<{stored}>>"));
            } else if field.sponte && !type_id_is_option(field.ty, types) {
                // sponte (voluntary declaration) represented as Option<T> in Rust for
                // partial construction support.
                writer.write(&format!("Option<{ty_str}>"));
            } else {
                writer.write(&ty_str);
            }
            writer.writeln(",");
        }
        if !unused_type_params.is_empty() {
            write_struct_type_marker(&unused_type_params, codegen, writer);
        }
    });
    writer.writeln("}");

    if manual_partial_eq {
        write_struct_partial_eq_impl(codegen, s, &fields, types, writer);
    }

    write_struct_faber_zero_impl(codegen, def_id, s, &fields, types, writer)?;

    if manual_debug {
        write_struct_debug_impl(codegen, def_id, s, &fields, types, writer);
    }

    let has_static_fields = s.fields.iter().any(radix_hir::HirField::is_static);
    let methods: Vec<&HirMethod> = s.methods.iter().collect();
    if has_static_fields || !methods.is_empty() {
        writer.newline();
        write_struct_impl_header(codegen, def_id, s, types, writer);
        writer.writeln(" {");
        let mut impl_result = Ok(());
        writer.indented(|writer| {
            for field in s.fields.iter().filter(|field| field.is_static()) {
                if impl_result.is_err() {
                    return;
                }
                impl_result = generate_static_field_const(codegen, field, types, writer);
            }
            for method in &methods {
                if impl_result.is_err() {
                    return;
                }
                impl_result = generate_method(codegen, def_id, method, &methods, types, writer);
            }
        });
        impl_result?;
        writer.writeln("}");
    }

    Ok(())
}

pub(crate) use radix_codegen_shared::hygiene::RUST_STRUCT_TYPE_MARKER_FIELD as STRUCT_TYPE_MARKER_FIELD;

fn write_struct_partial_eq_impl(
    codegen: &RustCodegen<'_>,
    strukt: &HirStruct,
    fields: &[crate::module::StructFieldInfo<'_>],
    types: &TypeTable,
    writer: &mut CodeWriter,
) {
    let field_tys: Vec<_> = fields.iter().map(|field| field.ty).collect();
    writer.write("impl");
    write_type_param_list(codegen, &strukt.type_params, &field_tys, types, writer);
    writer.write(&format!(
        " PartialEq for {}",
        struct_declaration_name(codegen, strukt)
    ));
    write_type_param_arg_list(codegen, &strukt.type_params, &field_tys, types, writer);
    writer.write(" where ");
    for field in fields {
        writer.write(&owned_type_to_rust(codegen, field.ty, types));
        writer.write(": PartialEq, ");
    }
    writer.writeln(" {");
    writer.indented(|writer| {
        writer.writeln("fn eq(&self, other: &Self) -> bool {");
        writer.indented(|writer| {
            writer.write("true");
            for field in fields {
                let name = codegen.rust_field_ident(field.name);
                writer.write(&format!(" && self.{name} == other.{name}"));
            }
            writer.newline();
        });
        writer.writeln("}");
    });
    writer.writeln("}");
}

fn write_struct_faber_zero_impl(
    codegen: &RustCodegen<'_>,
    def_id: DefId,
    strukt: &HirStruct,
    fields: &[crate::module::StructFieldInfo<'_>],
    types: &TypeTable,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    // A bounded field must initialize every spare element. Detect the one
    // refusal before the broader support check omits the containing FaberZero
    // implementation and thereby hides why that buffer cannot be emitted.
    for field in fields {
        let needs_bounded_zero =
            match (codegen.boxed_field(def_id, field.name), types.get(field.ty)) {
                (
                    Some(crate::recursive_fields::BoxedField::Direct),
                    Type::BoundedArray { element, .. },
                ) => !bounded_zero_reenters_owner(codegen, def_id, *element, types),
                (Some(_), _) => false,
                (None, Type::BoundedArray { .. }) => {
                    !(field.sponte && !type_id_is_option(field.ty, types))
                }
                (None, _) => false,
            };
        if needs_bounded_zero {
            zero_expression_for_type(codegen, field.ty, types)?;
        }
    }
    let field_tys = fields.iter().map(|field| field.ty).collect::<Vec<_>>();
    let emitted_sizes: FxHashSet<Symbol> =
        emitted_size_params(codegen, &strukt.type_params, &field_tys, types)
            .into_iter()
            .map(|param| param.name)
            .collect();
    if fields.iter().any(|field| {
        let in_scope = if field.sponte && !type_id_is_option(field.ty, types) {
            None
        } else {
            Some(&emitted_sizes)
        };
        !zero_type_supported_in_scope(codegen, field.ty, types, in_scope)
            || (codegen.boxed_field(def_id, field.name)
                == Some(crate::recursive_fields::BoxedField::Direct)
                && !matches!(types.get(field.ty), Type::BoundedArray { .. }))
    }) {
        return Ok(());
    }
    let field_zeroes = fields
        .iter()
        .map(|field| {
            field_faber_zero_expression(codegen, def_id, field.name, field.ty, field.sponte, types)
        })
        .collect::<Result<Vec<_>, _>>()?;
    write_faber_zero_impl_header(
        codegen,
        &strukt.type_params,
        &field_tys,
        &field_tys,
        &struct_declaration_name(codegen, strukt),
        types,
        writer,
    );
    writer.writeln(" {");
    writer.indented(|writer| {
        writer.writeln("fn faber_zero() -> Self {");
        writer.indented(|writer| {
            writer.writeln("Self {");
            writer.indented(|writer| {
                for (field, zero) in fields.iter().zip(&field_zeroes) {
                    writer.write(&codegen.rust_field_ident(field.name));
                    writer.write(": ");
                    writer.write(zero);
                    writer.writeln(",");
                }
                if fields.is_empty() && !unused_struct_type_params(codegen, def_id).is_empty() {
                    writer.write(STRUCT_TYPE_MARKER_FIELD);
                    writer.writeln(": faber::FaberZero::faber_zero(),");
                }
            });
            writer.writeln("}");
        });
        writer.writeln("}");
    });
    writer.writeln("}");
    writer.newline();
    Ok(())
}

fn field_faber_zero_expression(
    codegen: &RustCodegen<'_>,
    owner: DefId,
    field_name: Symbol,
    field_ty: TypeId,
    sponte: bool,
    types: &TypeTable,
) -> Result<String, CodegenError> {
    let expression = match codegen.boxed_field(owner, field_name) {
        Some(crate::recursive_fields::BoxedField::Direct)
            if matches!(types.get(field_ty), Type::BoundedArray { .. }) =>
        {
            let list_ty =
                owned_type_to_rust(codegen, field_ty, types).replacen("ListaN<", "ListaN::<", 1);
            if let Type::BoundedArray { element, .. } = types.get(field_ty)
                && !bounded_zero_reenters_owner(codegen, owner, *element, types)
            {
                let storage_ty =
                    field_storage_type(codegen, owner, field_name, field_ty, sponte, types);
                format!("<{storage_ty} as faber::FaberZero>::faber_zero()")
            } else {
                let box_ty = codegen.rust_box_path();
                format!("{box_ty}::new({list_ty}::empty_uninitialized())")
            }
        }
        Some(
            crate::recursive_fields::BoxedField::Nullable
            | crate::recursive_fields::BoxedField::Direct,
        ) => {
            let rust_ty = field_storage_type(codegen, owner, field_name, field_ty, sponte, types);
            format!("<{rust_ty} as faber::FaberZero>::faber_zero()")
        }
        None if sponte && !type_id_is_option(field_ty, types) => {
            let rust_ty = format!("Option<{}>", owned_type_to_rust(codegen, field_ty, types));
            format!("<{rust_ty} as faber::FaberZero>::faber_zero()")
        }
        None => zero_expression_for_type(codegen, field_ty, types)?
            .unwrap_or_else(|| "unreachable!(\"unsupported typed zero\")".to_owned()),
    };
    Ok(
        if codegen
            .struct_field_info(owner, field_name)
            .is_some_and(|field| field.shared)
        {
            format!("std::rc::Rc::new(std::cell::RefCell::new({expression}))")
        } else {
            expression
        },
    )
}

fn field_storage_type(
    codegen: &RustCodegen<'_>,
    owner: DefId,
    field_name: Symbol,
    field_ty: TypeId,
    sponte: bool,
    types: &TypeTable,
) -> String {
    if let Some(boxed) = codegen.boxed_field(owner, field_name) {
        crate::recursive_fields::boxed_field_rust_type(codegen, boxed, field_ty, types)
    } else {
        let ty = owned_type_to_rust(codegen, field_ty, types);
        let stored = if sponte && !type_id_is_option(field_ty, types) {
            format!("Option<{ty}>")
        } else {
            ty
        };
        if codegen
            .struct_field_info(owner, field_name)
            .is_some_and(|field| field.shared)
        {
            format!("std::rc::Rc<std::cell::RefCell<{stored}>>")
        } else {
            stored
        }
    }
}

fn bounded_zero_reenters_owner(
    codegen: &RustCodegen<'_>,
    owner: DefId,
    element: TypeId,
    types: &TypeTable,
) -> bool {
    fn visits_nominal(ty: TypeId, owner: DefId, types: &TypeTable, depth: usize) -> bool {
        if depth > 64 {
            return true;
        }
        let next = depth + 1;
        match types.get(ty) {
            Type::Struct(def_id) | Type::Enum(def_id) => *def_id == owner,
            Type::Alias(_, inner) => visits_nominal(*inner, owner, types, next),
            Type::BoundedArray { element, .. }
            | Type::RangedArray { element, .. }
            | Type::BoundedQueue { element, .. }
            | Type::BoundedStack { element, .. }
            | Type::Array(element)
            | Type::Queue(element)
            | Type::Stack(element) => visits_nominal(*element, owner, types, next),
            Type::Tuple(members) | Type::Union(members) | Type::Intersection(members) => members
                .iter()
                .any(|member| visits_nominal(*member, owner, types, next)),
            Type::Record(fields) => fields
                .values()
                .any(|field| visits_nominal(*field, owner, types, next)),
            Type::Applied(base, args) => {
                visits_nominal(*base, owner, types, next)
                    || args.iter().any(|arg| match arg {
                        radix_types::AppliedArg::Type(argument) => {
                            visits_nominal(*argument, owner, types, next)
                        }
                        radix_types::AppliedArg::Size(_) | radix_types::AppliedArg::Policy(_) => {
                            false
                        }
                    })
            }
            Type::Space(_) | Type::Point(_) => false,
            _ => false,
        }
    }

    if type_id_is_option(element, types) {
        return false;
    }
    let nominal_owner = codegen
        .variant_info(owner)
        .map_or(owner, |variant| variant.enum_def);
    visits_nominal(element, nominal_owner, types, 0)
}

pub(crate) fn zero_expression_for_type(
    codegen: &RustCodegen<'_>,
    ty: TypeId,
    types: &TypeTable,
) -> Result<Option<String>, CodegenError> {
    match types.get(ty) {
        Type::Space(_) | Type::Point(_) => {
            return Err(radix_codegen_shared::space_loop_unsupported(
                radix_target::Target::HirRust,
            ));
        }
        Type::Tensor(element, shape) => {
            let Some(dimensions) = tensor_zero_dimensions(*shape, codegen, types) else {
                return Ok(None);
            };
            let elem_ty = owned_type_to_rust(codegen, *element, types);
            let Some(elem_zero) = zero_expression_for_type(codegen, *element, types)? else {
                return Ok(None);
            };
            // A bit-packed element zeroes through the packed carrier; the
            // zero value is the carrier's own zero.
            if let Some((bits, carrier)) =
                crate::types::packed_tensor_element_width(*element, types)
            {
                let packed_zero = format!(
                    "faber::TensorPacked::crea::<{carrier}>({bits}_u8, &[{dimensions}], {carrier}::default())"
                );
                return Ok(Some(format!(
                    "{packed_zero}.expect(\"declared tensor zero shape\")"
                )));
            }
            Ok(Some(format!(
                "faber::Tensor::<{elem_ty}>::crea(&[{dimensions}], {elem_zero}).expect(\"declared tensor zero shape\")"
            )))
        }
        Type::BoundedArray { element, .. } => {
            let list_ty = owned_type_to_rust(codegen, ty, types);
            if !zero_type_supported(codegen, *element, types) {
                return Err(
                    radix_codegen_shared::unsupported::bounded_element_zero_unsupported(
                        "rust",
                        &format!("{:?}", types.get(*element)),
                    ),
                );
            }
            if matches!(types.get(*element), Type::Enum(_)) {
                // A recursive enum's own zero implementation chooses a finite
                // variant. Let the runtime collection zero use that selection
                // for every spare slot instead of spelling the element closure
                // again at this containing field.
                Ok(Some(format!(
                    "<{list_ty} as faber::FaberZero>::faber_zero()"
                )))
            } else {
                let list_ty = list_ty.replacen("ListaN<", "ListaN::<", 1);
                let Some(element_zero) = zero_expression_for_type(codegen, *element, types)? else {
                    return Err(
                        radix_codegen_shared::unsupported::bounded_element_zero_unsupported(
                            "rust",
                            &format!("{:?}", types.get(*element)),
                        ),
                    );
                };
                Ok(Some(format!("{list_ty}::empty_with(|| {element_zero})")))
            }
        }
        _ => {
            let rust_ty = owned_type_to_rust(codegen, ty, types);
            Ok(Some(format!(
                "<{rust_ty} as faber::FaberZero>::faber_zero()"
            )))
        }
    }
}

fn tensor_zero_dimensions(
    shape: radix_types::IndexId,
    codegen: &RustCodegen<'_>,
    types: &TypeTable,
) -> Option<String> {
    fn dimension(
        id: radix_types::IndexId,
        codegen: &RustCodegen<'_>,
        types: &TypeTable,
        depth: usize,
    ) -> Option<String> {
        if depth > 64 {
            return None;
        }
        Some(match types.get_index(id) {
            IndexExpr::Literal(value) => format!("{value}i64"),
            IndexExpr::Param(param) => format!(
                "i64::try_from({}).expect(\"tensor extent fits i64\")",
                codegen.resolve_symbol(*param)
            ),
            IndexExpr::Affine { base, offset } => format!(
                "i64::try_from(({} as i128) + ({offset}i128)).expect(\"tensor extent fits i64\")",
                dimension(*base, codegen, types, depth + 1)?
            ),
            IndexExpr::Add { lhs, rhs } => format!(
                "i64::try_from(({} as i128) + ({} as i128)).expect(\"tensor extent fits i64\")",
                dimension(*lhs, codegen, types, depth + 1)?,
                dimension(*rhs, codegen, types, depth + 1)?
            ),
            IndexExpr::Subtract { lhs, rhs } => format!(
                "i64::try_from(({} as i128) - ({} as i128)).expect(\"tensor extent fits i64\")",
                dimension(*lhs, codegen, types, depth + 1)?,
                dimension(*rhs, codegen, types, depth + 1)?
            ),
            IndexExpr::Divide { numerator, divisor } => format!(
                "i64::try_from(({} as i128) / ({divisor}i128)).expect(\"tensor extent fits i64\")",
                dimension(*numerator, codegen, types, depth + 1)?
            ),
            _ => return None,
        })
    }

    match types.get_index(shape) {
        IndexExpr::Tuple(dimensions) => Some(
            dimensions
                .iter()
                .map(|dimension_id| dimension(*dimension_id, codegen, types, 0))
                .collect::<Option<Vec<_>>>()?
                .join(", "),
        ),
        IndexExpr::Unspecified => Some(String::new()),
        _ => None,
    }
}

fn tensor_shape_params_in_scope(
    shape: radix_types::IndexId,
    types: &TypeTable,
    in_scope: &FxHashSet<Symbol>,
) -> bool {
    fn dim_in_scope(
        id: radix_types::IndexId,
        types: &TypeTable,
        in_scope: &FxHashSet<Symbol>,
        depth: usize,
    ) -> bool {
        if depth > 64 {
            return false;
        }
        match types.get_index(id) {
            IndexExpr::Literal(_) | IndexExpr::Unspecified => true,
            IndexExpr::Param(param) => in_scope.contains(param),
            IndexExpr::Affine { base, .. } => dim_in_scope(*base, types, in_scope, depth + 1),
            IndexExpr::Add { lhs, rhs } | IndexExpr::Subtract { lhs, rhs } => {
                dim_in_scope(*lhs, types, in_scope, depth + 1)
                    && dim_in_scope(*rhs, types, in_scope, depth + 1)
            }
            IndexExpr::Divide { numerator, .. } => {
                dim_in_scope(*numerator, types, in_scope, depth + 1)
            }
            _ => false,
        }
    }
    match types.get_index(shape) {
        IndexExpr::Tuple(dimensions) => dimensions
            .iter()
            .all(|dimension| dim_in_scope(*dimension, types, in_scope, 0)),
        IndexExpr::Unspecified => true,
        _ => false,
    }
}

pub(crate) fn zero_type_supported(
    codegen: &RustCodegen<'_>,
    ty: TypeId,
    types: &TypeTable,
) -> bool {
    zero_type_supported_in_scope(codegen, ty, types, None)
}

fn zero_type_supported_in_scope(
    codegen: &RustCodegen<'_>,
    ty: TypeId,
    types: &TypeTable,
    in_scope_sizes: Option<&FxHashSet<Symbol>>,
) -> bool {
    // Cache only positive nominal proofs that did not rely on a cycle cut.
    // Nominals establish their own size scope; other types can depend on the
    // caller's scope. A failed walk may succeed under a different cycle cut.
    #[derive(Default)]
    struct ProvenNominals {
        supported: FxHashSet<DefId>,
        cycle_hits: usize,
    }

    fn visit(
        codegen: &RustCodegen<'_>,
        ty: TypeId,
        types: &TypeTable,
        in_scope_sizes: Option<&FxHashSet<Symbol>>,
        seen: &mut FxHashSet<TypeId>,
        seen_nominals: &mut FxHashSet<DefId>,
        proofs: &mut ProvenNominals,
    ) -> bool {
        if !seen.insert(ty) {
            proofs.cycle_hits += 1;
            return true;
        }
        let before = proofs.cycle_hits;
        let nominal = match types.get(ty) {
            Type::Struct(def_id) | Type::Enum(def_id) => Some(*def_id),
            _ => None,
        };
        if nominal.is_some_and(|id| proofs.supported.contains(&id)) {
            return true;
        }
        let child = |ty,
                     in_scope_sizes: Option<&FxHashSet<Symbol>>,
                     seen: &mut FxHashSet<TypeId>,
                     seen_nominals: &mut FxHashSet<DefId>,
                     proofs: &mut ProvenNominals| {
            let mut type_path = seen.clone();
            let mut nominal_path = seen_nominals.clone();
            visit(
                codegen,
                ty,
                types,
                in_scope_sizes,
                &mut type_path,
                &mut nominal_path,
                proofs,
            )
        };
        let supported = match types.get(ty) {
            Type::Interface(_)
            | Type::Func(_)
            | Type::Ref(_, _)
            | Type::Cursor(_)
            | Type::AsyncCursor(_, _)
            | Type::Promise(_)
            | Type::PromiseFailable(_, _)
            | Type::Atomic(_)
            | Type::Space(_)
            | Type::Point(_)
            | Type::Primitive(Primitive::Never | Primitive::Unknown)
            | Type::Error
            | Type::Infer(_)
            | Type::InferUnion(_)
            | Type::MarkerHole { .. } => false,
            Type::Struct(def_id) => {
                // Frame handles and their directional views are live
                // capabilities, not values with a meaningful zero state; a
                // field of one must omit the synthesized `FaberZero` impl
                // rather than emit an impossible obligation.
                if codegen.is_frame_stream_def(*def_id)
                    || codegen.is_runtime_frame_carrier_def(*def_id)
                {
                    return false;
                }
                if !seen_nominals.insert(*def_id) {
                    proofs.cycle_hits += 1;
                    return true;
                }
                let struct_sizes =
                    nominal_def_params(codegen, *def_id, types).map(|(_, sizes)| sizes);
                let supported = codegen.struct_instance_fields(*def_id).iter().all(|field| {
                    if codegen.boxed_field(*def_id, field.name)
                        == Some(crate::recursive_fields::BoxedField::Nullable)
                    {
                        return true;
                    }
                    if codegen.boxed_field(*def_id, field.name)
                        == Some(crate::recursive_fields::BoxedField::Direct)
                    {
                        return matches!(types.get(field.ty), Type::BoundedArray { .. })
                            && child(field.ty, struct_sizes.as_ref(), seen, seen_nominals, proofs);
                    }
                    if field.sponte && !type_id_is_option(field.ty, types) {
                        return true;
                    }
                    child(field.ty, struct_sizes.as_ref(), seen, seen_nominals, proofs)
                });
                seen_nominals.remove(def_id);
                supported
            }
            Type::Enum(def_id) => {
                if !seen_nominals.insert(*def_id) {
                    proofs.cycle_hits += 1;
                    return true;
                }
                let enum_sizes =
                    nominal_def_params(codegen, *def_id, types).map(|(_, sizes)| sizes);
                let supported = codegen.enum_item(*def_id).is_none_or(|item| {
                    item.variants.iter().any(|variant| {
                        item.commune_fields.iter().all(|field| {
                            child(field.ty, enum_sizes.as_ref(), seen, seen_nominals, proofs)
                        }) && variant.fields.iter().all(|field| {
                            let boxed = codegen.boxed_field(variant.def_id, field.name);
                            if boxed == Some(crate::recursive_fields::BoxedField::Nullable) {
                                return true;
                            }
                            if boxed == Some(crate::recursive_fields::BoxedField::Direct) {
                                return matches!(types.get(field.ty), Type::BoundedArray { .. })
                                    && child(
                                        field.ty,
                                        enum_sizes.as_ref(),
                                        seen,
                                        seen_nominals,
                                        proofs,
                                    );
                            }
                            child(field.ty, enum_sizes.as_ref(), seen, seen_nominals, proofs)
                        })
                    })
                });
                seen_nominals.remove(def_id);
                supported
            }
            Type::Tensor(element, shape) => {
                tensor_zero_dimensions(*shape, codegen, types).is_some()
                    && in_scope_sizes
                        .is_none_or(|sizes| tensor_shape_params_in_scope(*shape, types, sizes))
                    && child(*element, in_scope_sizes, seen, seen_nominals, proofs)
            }
            Type::BoundedArray { element, .. }
            | Type::BoundedQueue { element, .. }
            | Type::BoundedStack { element, .. } => {
                child(*element, in_scope_sizes, seen, seen_nominals, proofs)
            }
            Type::Record(fields) => fields
                .values()
                .all(|field| child(*field, in_scope_sizes, seen, seen_nominals, proofs)),
            Type::Tuple(members) | Type::Union(members) | Type::Intersection(members) => members
                .iter()
                .all(|member| child(*member, in_scope_sizes, seen, seen_nominals, proofs)),
            Type::Alias(_, inner) => child(*inner, in_scope_sizes, seen, seen_nominals, proofs),
            Type::Applied(base, _) => child(*base, in_scope_sizes, seen, seen_nominals, proofs),
            _ => true,
        };
        if supported
            && proofs.cycle_hits == before
            && let Some(id) = nominal
        {
            proofs.supported.insert(id);
        }
        supported
    }
    visit(
        codegen,
        ty,
        types,
        in_scope_sizes,
        &mut FxHashSet::default(),
        &mut FxHashSet::default(),
        &mut ProvenNominals::default(),
    )
}

fn collect_faber_zero_collection_bounds(
    types: &TypeTable,
    ty: TypeId,
    bounds: &mut FxHashMap<Symbol, BTreeSet<Bound>>,
    seen: &mut FxHashSet<TypeId>,
) {
    if !seen.insert(ty) {
        return;
    }
    let visit =
        |child, bounds: &mut FxHashMap<Symbol, BTreeSet<Bound>>, seen: &mut FxHashSet<TypeId>| {
            collect_faber_zero_collection_bounds(types, child, bounds, seen);
        };
    let collection_key_bounds = |key: TypeId, bounds: &mut FxHashMap<Symbol, BTreeSet<Bound>>| {
        for param in crate::generic_bounds::params_in(types, key) {
            bounds
                .entry(param)
                .or_default()
                .extend([Bound::Eq, Bound::Hash]);
        }
    };
    match types.get(ty) {
        Type::Map(key, value) | Type::Ledger(key, value) => {
            collection_key_bounds(*key, bounds);
            visit(*key, bounds, seen);
            visit(*value, bounds, seen);
        }
        Type::Set(member) => {
            collection_key_bounds(*member, bounds);
            visit(*member, bounds, seen);
        }
        Type::Array(inner)
        | Type::BoundedArray { element: inner, .. }
        | Type::RangedArray { element: inner, .. }
        | Type::Queue(inner)
        | Type::BoundedQueue { element: inner, .. }
        | Type::Stack(inner)
        | Type::BoundedStack { element: inner, .. }
        | Type::Promise(inner)
        | Type::Cursor(inner)
        | Type::Tensor(inner, _)
        | Type::Vector(inner, _)
        | Type::Matrix(inner, _)
        | Type::Sparse(inner, _)
        | Type::Atomic(inner)
        | Type::Range(inner, _)
        | Type::Option(inner)
        | Type::Ref(_, inner)
        | Type::Alias(_, inner) => visit(*inner, bounds, seen),
        Type::PromiseFailable(success, error) | Type::AsyncCursor(success, error) => {
            visit(*success, bounds, seen);
            visit(*error, bounds, seen);
        }
        Type::Record(fields) => {
            for field in fields.values() {
                visit(*field, bounds, seen);
            }
        }
        Type::Tuple(members) | Type::Union(members) | Type::Intersection(members) => {
            for member in members {
                visit(*member, bounds, seen);
            }
        }
        Type::Applied(_, args) => {
            for arg in args {
                if let radix_types::AppliedArg::Type(child) = arg {
                    visit(*child, bounds, seen);
                }
            }
        }
        Type::Space(_) | Type::Point(_) => {}
        _ => {}
    }
}

fn write_faber_zero_impl_header(
    codegen: &RustCodegen<'_>,
    params: &[HirTypeParam],
    field_tys: &[TypeId],
    zero_field_tys: &[TypeId],
    name: &str,
    types: &TypeTable,
    writer: &mut CodeWriter,
) {
    let mut collection_bounds: FxHashMap<radix_lexer::Symbol, BTreeSet<Bound>> =
        FxHashMap::default();
    for field_ty in zero_field_tys {
        collect_faber_zero_collection_bounds(
            types,
            *field_ty,
            &mut collection_bounds,
            &mut FxHashSet::default(),
        );
    }
    writer.write("impl");
    write_type_param_list_bounded(
        codegen,
        params,
        field_tys,
        types,
        &|param| {
            let name = codegen.rust_ident(param);
            let mut bounds = vec!["faber::FaberZero".to_owned()];
            if let Some(required) = collection_bounds.get(&param) {
                bounds.extend(required.iter().map(|bound| bound.render(&name)));
            }
            Some(bounds.join(" + "))
        },
        writer,
    );
    writer.write(" faber::FaberZero for ");
    writer.write(name);
    write_type_param_arg_list(codegen, params, field_tys, types, writer);
}

pub(crate) fn unused_struct_type_params(codegen: &RustCodegen<'_>, def_id: DefId) -> Vec<Symbol> {
    let Some(strukt) = codegen.heritage().struct_item(def_id) else {
        return Vec::new();
    };
    let fields = codegen.struct_instance_fields(def_id);
    if !fields.is_empty() {
        return Vec::new();
    }
    HirTypeParam::typus_params(&strukt.type_params)
        .map(|param| param.name)
        .collect()
}

fn write_struct_type_marker(params: &[Symbol], codegen: &RustCodegen<'_>, writer: &mut CodeWriter) {
    writer.write("pub ");
    writer.write(STRUCT_TYPE_MARKER_FIELD);
    writer.write(": ::core::marker::PhantomData<fn() -> (");
    for (index, param) in params.iter().enumerate() {
        if index > 0 {
            writer.write(", ");
        }
        writer.write(codegen.resolve_symbol(*param));
    }
    if params.len() == 1 {
        writer.write(",");
    }
    writer.writeln(")>,");
}

/// Emit the concrete Rust providers retained by semantic analysis.
///
/// These impls are emitted in the source unit that carries each concrete
/// obligation. The package adapter is responsible for routing provider rows
/// to one generated unit and deduplicating equal `(policy, element, rank)`
/// keys before it reaches this leaf.
pub(super) fn generate_tensor_edge_policy_provider_impls(
    codegen: &RustCodegen<'_>,
    types: &TypeTable,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let generic_remap_only = codegen
        .tensor_edge_policy_provider_rows()
        .iter()
        .filter_map(|provider| {
            let radix_hir::ResolvedTensorEdgePolicy::Custom {
                policy_def,
                transform: None,
                ..
            } = provider.policy
            else {
                return None;
            };
            matches!(types.get(provider.element_type), Type::Param(_)).then_some((
                provider.policy_type,
                policy_def,
                provider.rank,
            ))
        })
        .collect::<FxHashSet<_>>();
    let mut emitted_generic = FxHashSet::default();
    let mut emitted_concrete = FxHashSet::default();
    for provider in codegen.tensor_edge_policy_provider_impls_to_emit() {
        let radix_hir::ResolvedTensorEdgePolicy::Custom {
            policy_def,
            remap,
            transform,
        } = provider.policy
        else {
            continue;
        };
        let Some(nominal_def) = tensor_policy_nominal_def(provider.policy_type, types) else {
            return Err(CodegenError {
                message: "checked tensor edge policy provider is not a nominal Rust class".into(),
                args: Vec::new(),
            });
        };
        if nominal_def != policy_def {
            return Err(CodegenError {
                message: "checked tensor edge policy provider identity does not match its type"
                    .into(),
                args: Vec::new(),
            });
        }

        let generic_element = matches!(types.get(provider.element_type), Type::Param(_));
        if !generic_element
            && generic_remap_only.contains(&(provider.policy_type, policy_def, provider.rank))
        {
            continue;
        }
        if generic_element {
            if !emitted_generic.insert((provider.policy_type, provider.rank)) {
                continue;
            }
        } else {
            let key = (
                provider.policy_type,
                Some(provider.element_type),
                provider.rank,
            );
            if !emitted_concrete.insert(key) {
                continue;
            }
        }
        let element = if generic_element {
            TENSOR_ELEMENT_PARAM.to_owned()
        } else {
            crate::types::type_arg_to_rust(codegen, provider.element_type, types)
        };
        let policy_type = tensor_policy_path(
            codegen,
            provider.policy_type,
            provider.element_type,
            generic_element,
            false,
            types,
        )?;
        let policy_instance = tensor_policy_path(
            codegen,
            provider.policy_type,
            provider.element_type,
            generic_element,
            true,
            types,
        )?;
        let policy_initializer = if tensor_policy_has_applied_class(provider.policy_type, types) {
            format!(" {{ {STRUCT_TYPE_MARKER_FIELD}: ::core::marker::PhantomData }}.")
        } else {
            " {}.".to_owned()
        };
        let remap_name = tensor_policy_callback_name(codegen, policy_def, remap)?;
        let transform_name = transform
            .map(|def_id| tensor_policy_callback_name(codegen, policy_def, def_id))
            .transpose()?;

        if generic_element {
            // A generic policy class hosts its methods in an inherent impl
            // bounded by `T: Clone`, so the provider calling them carries the
            // same bound on the element it passes as `T`.
            let bound = if tensor_policy_has_applied_class(provider.policy_type, types) {
                ": Clone"
            } else {
                ""
            };
            writer.write(&format!("impl<{TENSOR_ELEMENT_PARAM}{bound}> "));
        } else {
            writer.write("impl ");
        }
        writer.write("faber::TensorEdgePolicyProvider<");
        writer.write(&element);
        writer.write(", ");
        writer.write(&provider.rank.to_string());
        writer.write("> for ");
        writer.write(&policy_type);
        writer.writeln(" {");
        writer.indented(|writer| {
            writer.write("fn edge_policy() -> faber::TensorEdgePolicy<");
            writer.write(&element);
            writer.writeln("> {");
            writer.indented(|writer| {
                writer.writeln("faber::TensorEdgePolicy::Custom {");
                writer.indented(|writer| {
                    writer.write("remap: |coord: &[i64]| -> Vec<i64> { ");
                    writer.write(&policy_instance);
                    writer.write(&policy_initializer);
                    writer.write(&remap_name);
                    writer.write("(std::array::from_fn::<i64, ");
                    writer.write(&provider.rank.to_string());
                    writer.write(", _>(|axis| coord[axis])).to_vec() },\n");
                    if let Some(transform_name) = &transform_name {
                        writer.write("transform: Some(|coord: &[i64], value: ");
                        writer.write(&element);
                        writer.write("| -> ");
                        writer.write(&element);
                        writer.write(" { ");
                        writer.write(&policy_instance);
                        writer.write(&policy_initializer);
                        writer.write(transform_name);
                        writer.write("(std::array::from_fn::<i64, ");
                        writer.write(&provider.rank.to_string());
                        writer.write(", _>(|axis| coord[axis]), value) }),\n");
                    } else {
                        writer.writeln("transform: None,");
                    }
                });
                writer.writeln("}");
            });
            writer.writeln("}");
        });
        writer.writeln("}");
    }
    Ok(())
}

fn tensor_policy_nominal_def(policy_type: TypeId, types: &TypeTable) -> Option<DefId> {
    match types.get(policy_type) {
        Type::Struct(def_id) => Some(*def_id),
        Type::Applied(base, _) => match types.get(*base) {
            Type::Struct(def_id) => Some(*def_id),
            _ => None,
        },
        Type::Alias(_, inner) => tensor_policy_nominal_def(*inner, types),
        _ => None,
    }
}

fn tensor_policy_path(
    codegen: &RustCodegen<'_>,
    policy_type: TypeId,
    element_type: TypeId,
    generic_element: bool,
    instance: bool,
    types: &TypeTable,
) -> Result<String, CodegenError> {
    match types.get(policy_type) {
        Type::Struct(_) => Ok(crate::types::type_to_rust(codegen, policy_type, types)),
        Type::Applied(base, args) if matches!(types.get(*base), Type::Struct(_)) => {
            let base_path = crate::types::type_to_rust(codegen, *base, types);
            let args = tensor_policy_applied_args_to_rust(
                codegen,
                *base,
                args,
                element_type,
                generic_element,
                types,
            );
            if args.is_empty() {
                Ok(base_path)
            } else if instance {
                Ok(format!("{base_path}::<{}>", args.join(", ")))
            } else {
                Ok(format!("{base_path}<{}>", args.join(", ")))
            }
        }
        Type::Alias(_, inner) => tensor_policy_path(
            codegen,
            *inner,
            element_type,
            generic_element,
            instance,
            types,
        ),
        _ => Err(CodegenError::not_yet(
            "checked tensor edge policy provider cannot construct its policy type",
            Vec::new(),
        )),
    }
}

fn tensor_policy_applied_args_to_rust(
    codegen: &RustCodegen<'_>,
    base: TypeId,
    args: &[radix_types::AppliedArg],
    element_type: TypeId,
    generic_element: bool,
    types: &TypeTable,
) -> Vec<String> {
    let mut rendered = applied_args_to_rust(codegen, base, args, types);
    if !generic_element {
        return rendered;
    }
    let nominal_params = match types.get(base) {
        Type::Struct(def_id) | Type::Enum(def_id) => nominal_def_params(codegen, *def_id, types),
        _ => None,
    };
    let mut output_index = 0usize;
    if let Some((params, emitted_sizes)) = nominal_params
        && params.len() == args.len()
    {
        for (param, arg) in params.iter().zip(args) {
            if matches!(
                (param.kind, arg),
                (GenericParamKind::Size, radix_types::AppliedArg::Size(_))
            ) && !emitted_sizes.contains(&param.name)
            {
                continue;
            }
            replace_generic_element_arg(&mut rendered, &mut output_index, arg, element_type, types);
        }
    } else {
        for arg in args {
            replace_generic_element_arg(&mut rendered, &mut output_index, arg, element_type, types);
        }
    }
    rendered
}

fn replace_generic_element_arg(
    rendered: &mut [String],
    output_index: &mut usize,
    arg: &radix_types::AppliedArg,
    element_type: TypeId,
    types: &TypeTable,
) {
    if let radix_types::AppliedArg::Type(type_id) = arg
        && types.equals(*type_id, element_type)
        && let Some(rendered) = rendered.get_mut(*output_index)
    {
        rendered.clear();
        rendered.push_str(TENSOR_ELEMENT_PARAM);
    }
    *output_index += 1;
}

fn tensor_policy_has_applied_class(policy_type: TypeId, types: &TypeTable) -> bool {
    match types.get(policy_type) {
        Type::Applied(base, args) => {
            matches!(types.get(*base), Type::Struct(_))
                && args
                    .iter()
                    .any(|arg| matches!(arg, radix_types::AppliedArg::Type(_)))
        }
        Type::Alias(_, inner) => tensor_policy_has_applied_class(*inner, types),
        _ => false,
    }
}

fn tensor_policy_callback_name(
    codegen: &RustCodegen<'_>,
    policy_def: DefId,
    callback: DefId,
) -> Result<String, CodegenError> {
    if codegen.can_resolve_def(callback) {
        Ok(crate::ident::rust_ident(codegen.resolve_def(callback)).into_owned())
    } else {
        let Some((owner, route, name)) = codegen.tensor_edge_policy_callback_identity(callback)
        else {
            return Err(CodegenError {
                message: "checked tensor edge policy callback has no Rust import identity".into(),
                args: Vec::new(),
            });
        };
        if owner != policy_def {
            return Err(CodegenError {
                message: format!(
                    "checked tensor edge policy callback `{route}` belongs to a different policy type"
                ),
                args: Vec::new(),
            });
        }
        Ok(crate::ident::rust_ident(name).into_owned())
    }
}

const DEBUG_TRAIT: &str = "::core::fmt::Debug";
const DEBUG_FMT_SIGNATURE: &str =
    "fn fmt(&self, f: &mut ::core::fmt::Formatter<'_>) -> ::core::fmt::Result {";

/// `impl Debug` for a `genus` carrier: the construction literal
/// `Name { field = value, ... }` in declaration order (D2.8), `Name {}` when
/// there are no fields. Labels are the Faber field names, whatever the Rust
/// field-name policy renamed them to.
fn write_struct_debug_impl(
    codegen: &RustCodegen<'_>,
    def_id: DefId,
    s: &HirStruct,
    fields: &[crate::module::StructFieldInfo<'_>],
    types: &TypeTable,
    writer: &mut CodeWriter,
) {
    let name = codegen.resolve_symbol(s.name);
    let field_tys = fields.iter().map(|field| field.ty).collect::<Vec<_>>();
    writer.newline();
    writer.write("impl");
    write_type_param_list_bounded(
        codegen,
        &s.type_params,
        &field_tys,
        types,
        &|_| Some(DEBUG_TRAIT.to_owned()),
        writer,
    );
    writer.write(&format!(
        " {DEBUG_TRAIT} for {}",
        struct_declaration_name(codegen, s)
    ));
    write_type_param_arg_list(codegen, &s.type_params, &field_tys, types, writer);
    writer.writeln(" {");
    writer.indented(|writer| {
        writer.writeln(DEBUG_FMT_SIGNATURE);
        writer.indented(|writer| {
            if fields.is_empty() {
                writer.writeln(&format!("f.write_str(\"{name} {{}}\")"));
                return;
            }
            let members = fields
                .iter()
                .map(|field| {
                    if let Some(label) =
                        opaque_debug_label(field.ty, types, &mut FxHashSet::default())
                    {
                        return crate::show::MemberFormat {
                            slot: "{}",
                            arg: format!("{label:?}.to_owned()"),
                        };
                    }
                    let field_name = codegen.rust_field_ident(field.name);
                    let place = if field.shared && codegen.boxed_field(def_id, field.name).is_none()
                    {
                        format!("(*self.{field_name}.borrow())")
                    } else {
                        format!("self.{field_name}")
                    };
                    crate::show::member_format_with_shared_collections(
                        field.ty,
                        field.sponte,
                        &place,
                        false,
                        types,
                        codegen.display_tokens(),
                        codegen.uses_shared_collection_handles(),
                    )
                })
                .collect::<Vec<_>>();
            let labels = fields
                .iter()
                .zip(&members)
                .map(|(field, member)| {
                    format!("{} = {}", codegen.resolve_symbol(field.name), member.slot)
                })
                .collect::<Vec<_>>()
                .join(", ");
            let values = members
                .iter()
                .map(|member| member.arg.as_str())
                .collect::<Vec<_>>()
                .join(", ");
            writer.writeln(&format!(
                "write!(f, \"{name} {{{{ {labels} }}}}\", {values})"
            ));
        });
        writer.writeln("}");
    });
    writer.writeln("}");
}

/// `impl Debug` for a `discretio` or `ordo` carrier: each variant prints
/// qualified as `Discretio.Variant { field = value, ... }` (D2.8), fields in
/// declaration order (common fields first), `Discretio.Variant` for a unit
/// variant.
fn write_enum_debug_impl(
    codegen: &RustCodegen<'_>,
    e: &HirEnum,
    types: &TypeTable,
    writer: &mut CodeWriter,
) {
    let name = codegen.resolve_symbol(e.name);
    writer.newline();
    writer.write("impl");
    if !e.type_params.is_empty() {
        let params = e
            .type_params
            .iter()
            .map(|param| format!("{}: {DEBUG_TRAIT}", codegen.rust_ident(param.name)))
            .collect::<Vec<_>>()
            .join(", ");
        writer.write(&format!("<{params}>"));
    }
    writer.write(&format!(
        " {DEBUG_TRAIT} for {}",
        codegen.rust_ident(e.name)
    ));
    if !e.type_params.is_empty() {
        let args = e
            .type_params
            .iter()
            .map(|param| codegen.rust_ident(param.name))
            .collect::<Vec<_>>()
            .join(", ");
        writer.write(&format!("<{args}>"));
    }
    writer.writeln(" {");
    writer.indented(|writer| {
        writer.writeln(DEBUG_FMT_SIGNATURE);
        writer.indented(|writer| {
            writer.writeln("match self {");
            writer.indented(|writer| {
                for variant in &e.variants {
                    write_variant_debug_arm(codegen, e, variant, name, types, writer);
                }
            });
            writer.writeln("}");
        });
        writer.writeln("}");
    });
    writer.writeln("}");
}

fn write_variant_debug_arm(
    codegen: &RustCodegen<'_>,
    e: &HirEnum,
    variant: &radix_hir::HirVariant,
    enum_name: &str,
    types: &TypeTable,
    writer: &mut CodeWriter,
) {
    let variant_name = codegen.resolve_symbol(variant.name);
    let fields = e
        .commune_fields
        .iter()
        .chain(variant.fields.iter())
        .collect::<Vec<_>>();
    if fields.is_empty() {
        writer.writeln(&format!(
            "Self::{variant_name} => f.write_str(\"{enum_name}.{variant_name}\"),"
        ));
        return;
    }
    let bindings = fields
        .iter()
        .enumerate()
        .map(|(index, field)| format!("{}: __f{index}", codegen.rust_field_ident(field.name)))
        .collect::<Vec<_>>()
        .join(", ");
    let members = fields
        .iter()
        .enumerate()
        .map(|(index, field)| {
            if let Some(label) = opaque_debug_label(field.ty, types, &mut FxHashSet::default()) {
                return crate::show::MemberFormat {
                    slot: "{}",
                    arg: format!("{label:?}.to_owned()"),
                };
            }
            crate::show::member_format_with_shared_collections(
                field.ty,
                false,
                &format!("__f{index}"),
                true,
                types,
                codegen.display_tokens(),
                codegen.uses_shared_collection_handles(),
            )
        })
        .collect::<Vec<_>>();
    let labels = fields
        .iter()
        .zip(&members)
        .map(|(field, member)| format!("{} = {}", codegen.resolve_symbol(field.name), member.slot))
        .collect::<Vec<_>>()
        .join(", ");
    let values = members
        .iter()
        .map(|member| member.arg.as_str())
        .collect::<Vec<_>>()
        .join(", ");
    writer.writeln(&format!(
        "Self::{variant_name} {{ {bindings} }} => write!(f, \"{enum_name}.{variant_name} {{{{ {labels} }}}}\", {values}),"
    ));
}

fn generate_static_field_const(
    codegen: &RustCodegen<'_>,
    field: &HirField,
    types: &TypeTable,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let Some(init) = &field.init else {
        return Err(CodegenError {
            message: format!(
                "static genus field `{}` requires an initializer for Rust associated const emission",
                codegen.resolve_symbol(field.name)
            ),
            args: Vec::new(),
        });
    };
    writer.write("pub const ");
    writer.write(&static_field_const_name(codegen, field));
    writer.write(": ");
    writer.write(&static_field_const_type(codegen, field, types));
    writer.write(" = ");
    generate_static_field_const_init(codegen, field, init, types, writer)?;
    writer.writeln(";");
    Ok(())
}

fn static_field_const_name(codegen: &RustCodegen<'_>, field: &HirField) -> String {
    codegen.resolve_symbol(field.name).to_ascii_uppercase()
}

fn static_field_const_type(
    codegen: &RustCodegen<'_>,
    field: &HirField,
    types: &TypeTable,
) -> String {
    if matches!(
        type_from_id(field.ty, types),
        Type::Primitive(Primitive::String)
    ) {
        "&'static str".to_owned()
    } else if const_bytes_uses_static_slice(field.ty, types) {
        "&'static [u8]".to_owned()
    } else if const_list_uses_static_slice(field.ty, types) {
        const_list_static_slice_type(codegen, field.ty, types)
    } else {
        type_to_rust(codegen, field.ty, types)
    }
}

fn const_text_uses_static_str(ty: TypeId, value: &HirExpression, types: &TypeTable) -> bool {
    matches!(type_from_id(ty, types), Type::Primitive(Primitive::String))
        && const_text_initializer_is_foldable(value)
}

fn const_text_initializer_is_foldable(value: &HirExpression) -> bool {
    match &value.kind {
        HirExpressionKind::Literal(HirLiteral::String(_)) => true,
        HirExpressionKind::Binary(HirBinOp::Add, lhs, rhs) => {
            const_text_initializer_is_foldable(lhs) && const_text_initializer_is_foldable(rhs)
        }
        _ => false,
    }
}

/// A const `octeti` cannot be a `Vec<u8>` in a Rust const item (E0015); it
/// emits as `&'static [u8]` and use sites own it with `.to_vec()`.
fn const_bytes_uses_static_slice(ty: TypeId, types: &TypeTable) -> bool {
    matches!(type_from_id(ty, types), Type::Primitive(Primitive::Bytes))
}

fn const_list_uses_static_slice(ty: TypeId, types: &TypeTable) -> bool {
    matches!(type_from_id(ty, types), Type::Array(_))
}

fn const_list_initializer_is_literal(value: &HirExpression) -> bool {
    match &value.kind {
        // The `|de ad|` byte literal of a `lista<b8>` static.
        HirExpressionKind::Literal(HirLiteral::Bytes(_)) => true,
        HirExpressionKind::Array(elements) => elements.iter().all(|element| match element {
            radix_hir::HirArrayElement::Expr(inner) => const_list_element_is_literal(inner),
            radix_hir::HirArrayElement::Spread(_) | radix_hir::HirArrayElement::Infer(_) => false,
        }),
        _ => false,
    }
}

fn const_list_element_is_literal(value: &HirExpression) -> bool {
    match &value.kind {
        HirExpressionKind::Literal(_) => true,
        HirExpressionKind::Unary(_, operand) => const_list_element_is_literal(operand),
        HirExpressionKind::Array(_) => const_list_initializer_is_literal(value),
        _ => false,
    }
}

fn const_list_static_slice_type(
    codegen: &RustCodegen<'_>,
    ty: TypeId,
    types: &TypeTable,
) -> String {
    format!(
        "&'static [{}]",
        const_list_static_slice_elem(codegen, array_elem_or_self(ty, types), types)
    )
}

fn array_elem_or_self(ty: TypeId, types: &TypeTable) -> TypeId {
    match type_from_id(ty, types) {
        Type::Array(elem) => elem,
        _ => ty,
    }
}

fn const_list_static_slice_elem(
    codegen: &RustCodegen<'_>,
    elem: TypeId,
    types: &TypeTable,
) -> String {
    match type_from_id(elem, types) {
        Type::Primitive(Primitive::String) => "&str".to_owned(),
        Type::Array(inner) => format!(
            "&'static [{}]",
            const_list_static_slice_elem(codegen, inner, types)
        ),
        _ => type_to_rust(codegen, elem, types),
    }
}

fn generate_static_field_const_init(
    codegen: &RustCodegen<'_>,
    field: &HirField,
    init: &HirExpression,
    types: &TypeTable,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if matches!(
        type_from_id(field.ty, types),
        Type::Primitive(Primitive::String)
    ) && !matches!(init.kind, HirExpressionKind::Literal(HirLiteral::String(_)))
    {
        return Err(CodegenError {
            message: format!(
                "static textus genus field `{}` requires a string literal initializer for Rust associated const emission",
                codegen.resolve_symbol(field.name)
            ),
            args: Vec::new(),
        });
    }
    if const_list_uses_static_slice(field.ty, types) && !const_list_initializer_is_literal(init) {
        return Err(CodegenError {
            message: format!(
                "static list genus field `{}` requires a literal list initializer for Rust associated const emission",
                codegen.resolve_symbol(field.name)
            ),
            args: Vec::new(),
        });
    }
    crate::expr::generate_const_item_expr(codegen, init, types, writer)
}

fn write_struct_impl_header(
    codegen: &RustCodegen<'_>,
    def_id: DefId,
    s: &HirStruct,
    types: &TypeTable,
    writer: &mut CodeWriter,
) {
    let field_tys = struct_field_tys(s);
    writer.write("impl");
    // The inherent impl hosts every method body, which reads and rebuilds
    // generic-typed fields through `self` (a `self.v.clone()`); those clones
    // need the same carrier bound a generic function's params carry. Beyond
    // that, the impl carries what its methods and their callees demand of each
    // param (a map key hashes, a sorted list orders, a callee's own bounds):
    // one impl block hosts them all, so the header is their union. Size params
    // are `usize` and take none.
    write_type_param_list_bounded(
        codegen,
        &s.type_params,
        &field_tys,
        types,
        &|param| {
            let name = codegen.resolve_symbol(param);
            let mut spelled = vec!["Clone".to_owned()];
            spelled.extend(
                codegen
                    .generic_bounds(types)
                    .genus_demands(def_id, param)
                    .into_iter()
                    .filter(|bound| !bound.is_where_predicate())
                    .map(|bound| bound.render(name)),
            );
            Some(spelled.join(" + "))
        },
        writer,
    );
    writer.write(" ");
    writer.write(&struct_declaration_name(codegen, s));
    write_type_param_arg_list(codegen, &s.type_params, &field_tys, types, writer);
    let mut predicates: Vec<String> = Vec::new();
    for param in HirTypeParam::typus_params(&s.type_params) {
        let name = codegen.resolve_symbol(param.name);
        for bound in codegen
            .generic_bounds(types)
            .genus_demands(def_id, param.name)
            .into_iter()
            .filter(|bound| bound.is_where_predicate())
        {
            let predicate = bound.render(name);
            if !predicates.contains(&predicate) {
                predicates.push(predicate);
            }
        }
    }
    if !predicates.is_empty() {
        writer.write(" where ");
        writer.write(&predicates.join(", "));
    }
}

fn struct_field_tys(s: &HirStruct) -> Vec<TypeId> {
    s.fields.iter().map(|field| field.ty).collect()
}

/// Param list for a generic nominal def: typus params, then const-generic
/// size params referenced by width-capable field positions (S0-G3R mechanism,
/// consumed by S0-G4).
fn write_type_param_list(
    codegen: &RustCodegen<'_>,
    params: &[HirTypeParam],
    signature_tys: &[TypeId],
    types: &TypeTable,
    writer: &mut CodeWriter,
) {
    write_type_param_list_bounded(codegen, params, signature_tys, types, &|_| None, writer);
}

/// [`write_type_param_list`] with an optional trait bound list per typus
/// param (`impl<T: Bound>` headers).
pub(super) fn write_type_param_list_bounded(
    codegen: &RustCodegen<'_>,
    params: &[HirTypeParam],
    signature_tys: &[TypeId],
    types: &TypeTable,
    bound_of: &dyn Fn(Symbol) -> Option<String>,
    writer: &mut CodeWriter,
) {
    let typus_params: Vec<_> = HirTypeParam::typus_params(params).collect();
    let size_params = emitted_size_params(codegen, params, signature_tys, types);
    if typus_params.is_empty() && size_params.is_empty() {
        return;
    }
    writer.write("<");
    for (i, param) in typus_params.iter().enumerate() {
        if i > 0 {
            writer.write(", ");
        }
        writer.write(&codegen.rust_ident(param.name));
        if let Some(bound) = bound_of(param.name) {
            writer.write(": ");
            writer.write(&bound);
        }
    }
    for (i, param) in size_params.iter().enumerate() {
        if !typus_params.is_empty() || i > 0 {
            writer.write(", ");
        }
        writer.write("const ");
        writer.write(codegen.resolve_symbol(param.name));
        writer.write(": usize");
    }
    writer.write(">");
}

/// Generic argument list for a nominal self reference: bare names.
pub(super) fn write_type_param_arg_list(
    codegen: &RustCodegen<'_>,
    params: &[HirTypeParam],
    signature_tys: &[TypeId],
    types: &TypeTable,
    writer: &mut CodeWriter,
) {
    let typus_params: Vec<_> = HirTypeParam::typus_params(params).collect();
    let size_params = emitted_size_params(codegen, params, signature_tys, types);
    if typus_params.is_empty() && size_params.is_empty() {
        return;
    }
    writer.write("<");
    for (i, param) in typus_params.iter().enumerate() {
        if i > 0 {
            writer.write(", ");
        }
        writer.write(&codegen.rust_ident(param.name));
    }
    for (i, param) in size_params.iter().enumerate() {
        if !typus_params.is_empty() || i > 0 {
            writer.write(", ");
        }
        writer.write(codegen.resolve_symbol(param.name));
    }
    writer.write(">");
}

/// Declared params of a local nominal def plus the size params its Rust def
/// emission keeps (U5): a struct keeps the size params surviving in its
/// lowered instance-field types (the `write_type_param_list` policy,
/// single-sourced); an enum renders every declared param as a plain generic.
/// `None` when the base is not a struct or enum declared in this module.
pub(crate) fn nominal_def_params<'a>(
    codegen: &RustCodegen<'a>,
    def_id: DefId,
    types: &TypeTable,
) -> Option<(&'a [HirTypeParam], FxHashSet<Symbol>)> {
    let mut seen_nominals = FxHashSet::default();
    nominal_def_params_in(codegen, def_id, types, &mut seen_nominals)
}

pub(crate) fn nominal_def_params_in<'a>(
    codegen: &RustCodegen<'a>,
    def_id: DefId,
    types: &TypeTable,
    seen_nominals: &mut FxHashSet<DefId>,
) -> Option<(&'a [HirTypeParam], FxHashSet<Symbol>)> {
    if let Some(strukt) = codegen.heritage().struct_item(def_id) {
        if !seen_nominals.insert(def_id) {
            return None;
        }
        let field_tys = codegen
            .struct_instance_fields(def_id)
            .iter()
            .map(|field| field.ty)
            .collect::<Vec<_>>();
        let emitted = emitted_size_params_in(
            codegen,
            &strukt.type_params,
            &field_tys,
            types,
            seen_nominals,
        )
        .into_iter()
        .map(|param| param.name)
        .collect();
        seen_nominals.remove(&def_id);
        return Some((&strukt.type_params, emitted));
    }
    let enum_item = codegen.enum_item(def_id)?;
    Some((
        &enum_item.type_params,
        enum_item
            .type_params
            .iter()
            .filter(|param| param.kind == GenericParamKind::Size)
            .map(|param| param.name)
            .collect(),
    ))
}

/// Render applied-nominal arguments with def/use arity agreement (U5, cause
/// F): args zip to the declared params in source order and a size arg whose
/// param the def does not emit as a const generic drops, so the use renders
/// the arity the def actually declares. Typus args stay; order is preserved.
/// Bases without a local nominal def — and mismatched arities — render every
/// arg, as before.
pub(crate) fn applied_args_to_rust(
    codegen: &RustCodegen<'_>,
    base: TypeId,
    args: &[radix_types::AppliedArg],
    types: &TypeTable,
) -> Vec<String> {
    let render = |arg: &radix_types::AppliedArg| match arg {
        radix_types::AppliedArg::Type(id) => {
            Some(crate::types::type_arg_to_rust(codegen, *id, types))
        }
        radix_types::AppliedArg::Size(index) => Some(crate::figura::format_figura(
            *index,
            types,
            codegen.interner(),
        )),
        radix_types::AppliedArg::Policy(_) => None,
    };
    let def_id = match types.get(base) {
        Type::Struct(def_id) | Type::Enum(def_id) => *def_id,
        _ => return args.iter().filter_map(render).collect(),
    };
    let Some((params, emitted)) = nominal_def_params(codegen, def_id, types) else {
        return args.iter().filter_map(render).collect();
    };
    if params.len() != args.len() {
        return args.iter().filter_map(render).collect();
    }
    params
        .iter()
        .zip(args)
        .filter_map(|(param, arg)| match (param.kind, arg) {
            (GenericParamKind::Size, radix_types::AppliedArg::Size(_))
                if !emitted.contains(&param.name) =>
            {
                None
            }
            (GenericParamKind::Policy, _) => None,
            _ => render(arg),
        })
        .collect()
}

/// Receiver string for one method as declared on its own genus.
pub(crate) fn trait_method_receiver(
    codegen: &RustCodegen<'_>,
    struct_def: DefId,
    method: &HirMethod,
    siblings: &[&HirMethod],
) -> &'static str {
    let returns_self = method_returns_self(&method.func, struct_def);
    let mutates_self =
        method_mutates_self(codegen, method.def_id, &method.func, struct_def, siblings);
    match method.receiver {
        HirReceiver::MutRef => "&mut self",
        // Returning `ego` is lowered to `&mut Self`; the receiver must match.
        HirReceiver::None if mutates_self || returns_self => "&mut self",
        // An owned receiver is a Rust binding: its body may borrow it mutably
        // (for example when aliasing `ego`), so the binding needs `mut`.
        HirReceiver::Owned if mutates_self => "mut self",
        HirReceiver::Owned => "self",
        HirReceiver::Ref | HirReceiver::None => "&self",
    }
}

/// True when any genus implementing `contract` declares method `name` with a
/// `&mut self` receiver. The trait declaration and every implementation must
/// agree on one receiver (E0053), so a single mutating implementor makes the
/// contract method `&mut self` for all of them.
pub(crate) fn contract_method_takes_mut_self(
    codegen: &RustCodegen<'_>,
    contract: DefId,
    name: &str,
) -> bool {
    // The sinking contract's `sink` writes through its receiver, so its trait
    // declaration and every impl spell `&mut self` regardless of which
    // implementors a single module happens to see. Any other method, `flush`
    // included, follows the implementors: a stateful sink whose `flush` clears
    // or updates a field must agree with its declaration (E0053), just as a
    // read-only one keeps `&self`.
    if codegen.is_sinking_contract(contract) && name == "sink" {
        return true;
    }
    let heritage = codegen.heritage();
    heritage
        .implementors(contract)
        .into_iter()
        .any(|struct_def| {
            let Some(strukt) = heritage.struct_item(struct_def) else {
                return false;
            };
            let siblings: Vec<&HirMethod> = strukt.methods.iter().collect();
            strukt
                .methods
                .iter()
                .filter(|candidate| codegen.resolve_symbol(candidate.func.name) == name)
                .any(|candidate| {
                    trait_method_receiver(codegen, struct_def, candidate, &siblings) == "&mut self"
                })
        })
}

/// Rust name for a `LazyLock` const static: module consts may share a name
/// with function parameters (legal Faber), and Rust forbids a parameter
/// shadowing a static (E0530), so the static carries a hygiene prefix.
pub(crate) fn lazy_const_rust_name(codegen: &RustCodegen<'_>, name: radix_lexer::Symbol) -> String {
    format!("__faber_const_{}", codegen.resolve_symbol(name))
}

/// Emit one method inside a synthesized `impl Contract for Struct` block. The
/// body is the struct's own method declaration.
///
/// # Errors
///
/// Returns [`CodegenError`] when a target gap, unsupported lowering
/// combination, or internal pipeline violation is discovered during emission.
pub(crate) fn emit_trait_impl_method(
    codegen: &RustCodegen<'_>,
    struct_def: DefId,
    method: &HirMethod,
    siblings: &[&HirMethod],
    trait_takes_mut_self: bool,
    types: &TypeTable,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let receiver = if trait_takes_mut_self {
        "&mut self"
    } else {
        trait_method_receiver(codegen, struct_def, method, siblings)
    };
    let return_type_override =
        method_self_return_type_override(codegen, struct_def, method, receiver, types);
    let previous_self = codegen.replace_current_self_def(Some(struct_def));
    let result = generate_function_inner(
        codegen,
        method.def_id,
        &method.func,
        types,
        writer,
        FunctionEmitContext {
            receiver: Some(receiver),
            return_type_override: return_type_override.as_deref(),
            // Trait impl items share the trait's visibility (E0449) — no
            // qualifier in `impl Trait for Struct` blocks. The variant is
            // pinned Inline: a trait surface has no lazy item to name, even
            // when the same method splits in the inherent impl.
            generator_variant: GeneratorVariant::Inline,
            visibility: FunctionVisibility::Private,
            ..FunctionEmitContext::default()
        },
    );
    codegen.replace_current_self_def(previous_self);
    result
}

fn generate_method(
    codegen: &RustCodegen<'_>,
    struct_def: DefId,
    method: &HirMethod,
    siblings: &[&HirMethod],
    types: &TypeTable,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let sharing = codegen
        .instance_sharing_method_owner(method.def_id)
        .is_some();
    let receiver = if sharing {
        // An escaping closure owns the receiver: the method takes the shared
        // instance carrier its caller's binding already holds.
        Some(format!(
            "__faber_self: std::rc::Rc<std::cell::RefCell<{}>>",
            codegen.rust_type_path_for_def(struct_def)
        ))
    } else {
        Some(trait_method_receiver(codegen, struct_def, method, siblings).to_owned())
    };
    let return_type_override = receiver.as_deref().and_then(|recv| {
        method_self_return_type_override(codegen, struct_def, method, recv, types)
    });
    let previous_self = codegen.replace_current_self_def(Some(struct_def));
    let previous_carrier = codegen.replace_current_self_carrier(sharing);
    let result = generate_function_inner(
        codegen,
        method.def_id,
        &method.func,
        types,
        writer,
        FunctionEmitContext {
            receiver: receiver.as_deref(),
            return_type_override: return_type_override.as_deref(),
            // Match `pub struct` / `pub` fields so crate-root proba and
            // downstream crates can call inherent methods.
            visibility: FunctionVisibility::Pub,
            ..FunctionEmitContext::default()
        },
    );
    codegen.replace_current_self_carrier(previous_carrier);
    codegen.replace_current_self_def(previous_self);
    result
}

fn method_self_return_type_override(
    codegen: &RustCodegen<'_>,
    struct_def: DefId,
    method: &HirMethod,
    receiver: &str,
    types: &TypeTable,
) -> Option<String> {
    if receiver != "&mut self" {
        return None;
    }
    let ret_ty = method.func.ret_ty?;
    if !matches!(type_from_id(ret_ty, types), Type::Struct(def_id) if def_id == struct_def) {
        return None;
    }
    if !method_returns_self(&method.func, struct_def) {
        return None;
    }

    Some(format!("&mut {}", codegen.resolve_def(struct_def)))
}

fn method_mutates_self(
    codegen: &RustCodegen<'_>,
    method_def: DefId,
    func: &HirFunction,
    self_def: DefId,
    siblings: &[&HirMethod],
) -> bool {
    method_mutates_self_rec(
        codegen,
        method_def,
        func,
        self_def,
        siblings,
        &mut FxHashMap::default(),
    )
}

/// True when the body assigns through `ego` or calls a sibling that does.
///
/// Sibling calls need a fixpoint: `adiunge` only mutates via `ego._reple(...)`,
/// and `_reple` alone assigns `ego.slots[...]`. Direct assignment detection is
/// not enough for the public mutator surface.
fn method_mutates_self_rec(
    codegen: &RustCodegen<'_>,
    method_def: DefId,
    func: &HirFunction,
    self_def: DefId,
    siblings: &[&HirMethod],
    visiting: &mut FxHashMap<DefId, bool>,
) -> bool {
    if let Some(known) = visiting.get(&method_def) {
        return *known;
    }
    // Cycle: treat as non-mutating while exploring to avoid infinite recursion.
    visiting.insert(method_def, false);

    let mut detector = SelfMutationDetector {
        codegen,
        self_def,
        siblings,
        visiting,
        found: false,
    };
    detector.visit_function(func);
    let found = detector.found;
    visiting.insert(method_def, found);
    found
}

struct SelfMutationDetector<'a> {
    codegen: &'a RustCodegen<'a>,
    self_def: DefId,
    siblings: &'a [&'a HirMethod],
    visiting: &'a mut FxHashMap<DefId, bool>,
    found: bool,
}

impl HirVisitor for SelfMutationDetector<'_> {
    fn visit_stmt(&mut self, stmt: &HirStatement) {
        if let HirStatementKind::Local(local) = &stmt.kind
            && self.codegen.local_is_explicit_mut_alias(local.def_id)
            && local
                .init
                .as_ref()
                .is_some_and(|init| place_writes_through_self(self.codegen, init, self.self_def))
        {
            // `mut T alias ← ego` borrows the receiver mutably at the bind,
            // even when every later use only reads through the alias.
            self.found = true;
            return;
        }
        if let HirStatementKind::IncDec(inc_dec) = &stmt.kind
            && place_writes_through_self(self.codegen, &inc_dec.target, self.self_def)
        {
            self.found = true;
            return;
        }
        radix_hir::visit::walk_stmt(self, stmt);
    }

    fn visit_expr(&mut self, expr: &HirExpression) {
        if self.found {
            return;
        }
        match &expr.kind {
            HirExpressionKind::Assign(target, _)
                if place_writes_through_self(self.codegen, target, self.self_def) =>
            {
                self.found = true;
                return;
            }
            HirExpressionKind::Call(callee, _, args, _) => {
                if self.args_mutate_self(callee, None, args) {
                    self.found = true;
                    return;
                }
            }
            HirExpressionKind::MethodCall(receiver, method_name, _, args, _) => {
                if self.args_mutate_self(receiver, Some(*method_name), args) {
                    self.found = true;
                    return;
                }
                if place_writes_through_self(self.codegen, receiver, self.self_def) {
                    let is_direct_self = matches!(
                        receiver.kind,
                        HirExpressionKind::Path(def_id)
                            if self.codegen.alias_bind_root(def_id) == self.self_def
                    );
                    let mutates =
                        param_call_verb_mutates(self.codegen.resolve_symbol(*method_name))
                            || if is_direct_self {
                                self.siblings.iter().any(|sibling| {
                                    sibling.func.name == *method_name
                                        && (matches!(sibling.receiver, HirReceiver::MutRef)
                                            || method_mutates_self_rec(
                                                self.codegen,
                                                sibling.def_id,
                                                &sibling.func,
                                                self.self_def,
                                                self.siblings,
                                                self.visiting,
                                            ))
                                })
                            } else {
                                self.codegen
                                    .imported_method_takes_mut_self(receiver, *method_name)
                                    || self.codegen.types_table().is_some_and(|types| {
                                        genus_method_takes_mut_self(
                                            self.codegen,
                                            types,
                                            receiver,
                                            *method_name,
                                        ) || contract_call_takes_mut_self(
                                            self.codegen,
                                            types,
                                            receiver,
                                            *method_name,
                                        )
                                    })
                            };
                    if mutates {
                        self.found = true;
                        return;
                    }
                }
            }
            _ => {}
        }
        walk_expr(self, expr);
    }
}

impl SelfMutationDetector<'_> {
    fn args_mutate_self(
        &self,
        callee_or_receiver: &HirExpression,
        method: Option<radix_lexer::Symbol>,
        args: &[HirCallArg],
    ) -> bool {
        if args.iter().any(|arg| {
            arg.marker == Some(HirArgMarker::Mut)
                && place_writes_through_self(self.codegen, &arg.expr, self.self_def)
        }) {
            return true;
        }
        let Some(types) = self.codegen.types_table() else {
            return false;
        };
        let param_types: Option<Vec<TypeId>> = match method {
            Some(method_name) => self
                .codegen
                .method_call_params(callee_or_receiver, method_name)
                .map(|(_, params)| params.iter().map(|param| param.ty).collect()),
            None => {
                if let HirExpressionKind::Path(def_id) = callee_or_receiver.kind
                    && let Some(params) = self.codegen.function_params(def_id)
                {
                    Some(params.iter().map(|param| param.ty).collect())
                } else {
                    match callee_or_receiver.ty.map(|ty| type_from_id(ty, types)) {
                        Some(Type::Func(sig)) => {
                            Some(sig.params.iter().map(|param| param.ty).collect())
                        }
                        _ => None,
                    }
                }
            }
        };
        let Some(param_types) = param_types else {
            return false;
        };
        args.iter().zip(param_types).any(|(arg, ty)| {
            matches!(types.peel_access_marker(ty).0, Some(AccessMarker::Mut))
                && place_writes_through_self(self.codegen, &arg.expr, self.self_def)
        })
    }
}

fn method_returns_self(func: &HirFunction, self_def: DefId) -> bool {
    /// Fluent builders return only `ego`. A single `redde ego` among value
    /// returns (e.g. `translata` rebuilds a new Box3) must not force `&mut Self`.
    struct SelfReturnDetector {
        self_def: DefId,
        self_returns: usize,
        other_returns: usize,
    }

    impl HirVisitor for SelfReturnDetector {
        fn visit_stmt(&mut self, stmt: &HirStatement) {
            if let HirStatementKind::Return(Some(expr)) = &stmt.kind {
                if matches!(expr.kind, HirExpressionKind::Path(def_id) if def_id == self.self_def) {
                    self.self_returns += 1;
                } else {
                    self.other_returns += 1;
                }
                // Do not walk into the returned expression; nested redde is not a thing.
                return;
            }
            if matches!(&stmt.kind, HirStatementKind::Return(None)) {
                self.other_returns += 1;
                return;
            }
            radix_hir::visit::walk_stmt(self, stmt);
        }
    }

    let mut detector = SelfReturnDetector {
        self_def,
        self_returns: 0,
        other_returns: 0,
    };
    detector.visit_function(func);
    detector.self_returns > 0 && detector.other_returns == 0
}

/// True when a write to `expr` lands in `ego`: the place is rooted at the
/// receiver, directly or through an alias-bind local (`mut list<int> v ←
/// ego.xs` aliases the field, so `v.append(..)` mutates `ego`).
fn place_writes_through_self(
    codegen: &RustCodegen<'_>,
    expr: &HirExpression,
    self_def: DefId,
) -> bool {
    param_place_root(expr).is_some_and(|root| codegen.alias_bind_root(root) == self_def)
}

/// Parameters proven mutated by their own function body (SCR-09M-b): direct
/// assignment, increment/decrement, or an in-place mutating collection verb
/// on a receiver rooted at the parameter. Feeds the `mut` binding modifier
/// for unmarked/`own` by-value parameters.
pub(crate) fn body_mutated_params(
    codegen: &RustCodegen<'_>,
    func: &HirFunction,
    body: &HirBlock,
    types: &TypeTable,
) -> FxHashSet<DefId> {
    let params: FxHashSet<DefId> = func.params.iter().map(|param| param.def_id).collect();
    let mut detector = ParamMutationDetector {
        codegen,
        types,
        params: &params,
        mutated: FxHashSet::default(),
    };
    detector.visit_block(body);
    detector.mutated
}

struct ParamMutationDetector<'a> {
    codegen: &'a RustCodegen<'a>,
    types: &'a TypeTable,
    params: &'a FxHashSet<DefId>,
    mutated: FxHashSet<DefId>,
}

impl HirVisitor for ParamMutationDetector<'_> {
    fn visit_stmt(&mut self, stmt: &HirStatement) {
        if let HirStatementKind::IncDec(inc_dec) = &stmt.kind
            && let Some(def_id) =
                param_place_root(&inc_dec.target).map(|root| self.codegen.alias_bind_root(root))
            && self.params.contains(&def_id)
        {
            self.mutated.insert(def_id);
        }
        radix_hir::visit::walk_stmt(self, stmt);
    }

    fn visit_expr(&mut self, expr: &HirExpression) {
        match &expr.kind {
            HirExpressionKind::Assign(target, _) => {
                if let Some(def_id) =
                    param_place_root(target).map(|root| self.codegen.alias_bind_root(root))
                    && self.params.contains(&def_id)
                {
                    self.mutated.insert(def_id);
                }
            }
            HirExpressionKind::MethodCall(receiver, method, _, args, _) => {
                if let Some(def_id) =
                    param_place_root(receiver).map(|root| self.codegen.alias_bind_root(root))
                    && self.params.contains(&def_id)
                    && (param_call_verb_mutates(self.codegen.resolve_symbol(*method))
                        || self
                            .codegen
                            .imported_method_takes_mut_self(receiver, *method)
                        || genus_method_takes_mut_self(self.codegen, self.types, receiver, *method)
                        || contract_call_takes_mut_self(
                            self.codegen,
                            self.types,
                            receiver,
                            *method,
                        ))
                {
                    self.mutated.insert(def_id);
                }
                let param_types = self.method_param_types(receiver, *method);
                self.note_mut_arguments(&param_types, args);
            }
            HirExpressionKind::Call(callee, _, args, _) => {
                let param_types = self.callee_param_types(callee);
                self.note_mut_arguments(&param_types, args);
            }
            _ => {}
        }
        walk_expr(self, expr);
    }
}

impl ParamMutationDetector<'_> {
    /// An owned parameter (or a field/element path off it) passed to a callee
    /// parameter marked `mut` is emitted as `&mut place`, so the binding needs
    /// the Rust `mut` modifier (E0596 otherwise).
    fn note_mut_arguments(&mut self, param_types: &Option<Vec<TypeId>>, args: &[HirCallArg]) {
        let Some(param_types) = param_types else {
            return;
        };
        for (arg, ty) in args.iter().zip(param_types) {
            if !matches!(
                self.types.peel_access_marker(*ty).0,
                Some(AccessMarker::Mut)
            ) {
                continue;
            }
            if let Some(def_id) =
                param_place_root(&arg.expr).map(|root| self.codegen.alias_bind_root(root))
                && self.params.contains(&def_id)
            {
                self.mutated.insert(def_id);
            }
        }
    }

    /// Declared parameter types of a call target: the named function's
    /// signature when the callee resolves to one, else the function-value
    /// type carried on the callee expression.
    fn callee_param_types(&self, callee: &HirExpression) -> Option<Vec<TypeId>> {
        if let HirExpressionKind::Path(def_id) = callee.kind
            && !self.params.contains(&def_id)
            && let Some(params) = self.codegen.function_params(def_id)
        {
            return Some(params.iter().map(|param| param.ty).collect());
        }
        match callee.ty.map(|ty| type_from_id(ty, self.types)) {
            Some(Type::Func(sig)) => Some(sig.params.iter().map(|param| param.ty).collect()),
            _ => None,
        }
    }

    fn method_param_types(
        &self,
        receiver: &HirExpression,
        method: radix_lexer::Symbol,
    ) -> Option<Vec<TypeId>> {
        let (_, params) = self.codegen.method_call_params(receiver, method)?;
        Some(params.iter().map(|param| param.ty).collect())
    }
}

/// True when `receiver.method(..)` resolves to a genus method emitted with a
/// `&mut self` receiver, so an owned (`copy`/`own`/unmarked) parameter
/// receiver needs a `mut` Rust binding (E0596 otherwise).
pub(crate) fn genus_method_takes_mut_self(
    codegen: &RustCodegen<'_>,
    types: &TypeTable,
    receiver: &HirExpression,
    method: radix_lexer::Symbol,
) -> bool {
    let Some(Type::Struct(struct_def)) = receiver.ty.map(|ty| {
        let (_, payload) = types.peel_access_marker(ty);
        type_from_id(payload, types)
    }) else {
        return false;
    };
    struct_method_takes_mut_self(codegen, struct_def, method)
}

/// True when the genus `struct_def` declares `method` with a `&mut self`
/// receiver. A union dispatch asks it per member, to borrow the wrapper
/// mutably exactly when some member's method mutates.
pub(crate) fn struct_method_takes_mut_self(
    codegen: &RustCodegen<'_>,
    struct_def: DefId,
    method: radix_lexer::Symbol,
) -> bool {
    let Some(strukt) = codegen.heritage().struct_item(struct_def) else {
        return false;
    };
    let siblings: Vec<&HirMethod> = strukt.methods.iter().collect();
    strukt
        .methods
        .iter()
        .filter(|candidate| candidate.func.name == method)
        .any(|candidate| {
            trait_method_receiver(codegen, struct_def, candidate, &siblings) == "&mut self"
        })
}

/// True when `receiver.method(..)` dispatches through a contract-typed value to
/// a contract method emitted with a `&mut self` receiver.
pub(crate) fn contract_call_takes_mut_self(
    codegen: &RustCodegen<'_>,
    types: &TypeTable,
    receiver: &HirExpression,
    method: radix_lexer::Symbol,
) -> bool {
    let Some(ty) = receiver.ty else {
        return false;
    };
    let (_, payload) = types.peel_access_marker(ty);
    match type_from_id(payload, types) {
        Type::Interface(contract) => {
            contract_method_takes_mut_self(codegen, contract, codegen.resolve_symbol(method))
        }
        _ => false,
    }
}

fn param_place_root(expr: &HirExpression) -> Option<DefId> {
    match &expr.kind {
        HirExpressionKind::Path(def_id) => Some(*def_id),
        HirExpressionKind::Field(object, _) | HirExpressionKind::Index(object, _) => {
            param_place_root(object)
        }
        _ => None,
    }
}

/// In-place mutating collection verbs on a parameter receiver. Mirrors
/// `generic_receiver_method_mutates` (expr/call/mod.rs — SCR-09M-c write
/// scope, left untouched here); keep the two verb sets in sync.
pub(crate) fn param_call_verb_mutates(method: &str) -> bool {
    matches!(
        IntrinsicId::from_canonical_key(method),
        Some(
            IntrinsicId::Add
                | IntrinsicId::Append
                | IntrinsicId::Put
                | IntrinsicId::Delete
                | IntrinsicId::RemoveFirst
                | IntrinsicId::RemoveLast
                | IntrinsicId::Reverse
                | IntrinsicId::Truncate
        )
    ) || matches!(
        method,
        // en-pack imperative verbs (fall through the Latin-keyed registry), and
        // the two non-catalog Latin verbs.
        "push"
            | "pop"
            | "insert"
            | "remove"
            | "sort"
            | "reverse"
            | "shift"
            | "unshift"
            | "clear"
            | "extend"
            | "retain"
            | "splice"
            | "append"
            | "prepend"
            | "delete"
            | "fill"
            | "funda"
            | "tene"
    )
}

/// Emit a Rust enum using struct-like variants for any variant payloads.
///
/// Faber enum fields are named in HIR, so the Rust backend preserves that
/// shape instead of lowering to tuple variants. This keeps generated pattern
/// syntax aligned with the source-level field names.
///
/// # Errors
///
/// Returns [`CodegenError`] when a target gap, unsupported lowering
/// combination, or internal pipeline violation is discovered during emission.
pub fn generate_enum(
    codegen: &RustCodegen<'_>,
    e: &HirEnum,
    types: &TypeTable,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    for variant in &e.variants {
        reject_rust_field_name_collisions(
            codegen,
            "discretio variant",
            variant.name,
            e.commune_fields
                .iter()
                .chain(variant.fields.iter())
                .map(|field| field.name),
        )?;
    }

    reject_boxed_shared_fields(codegen, e)?;

    let (plan_type_id, plan_row) = plan_row_for_enum_name(codegen, types, e.name)
        .map_or((None, None), |(id, row)| (Some(id), Some(row)));
    let manual_debug = write_declaration_derives(
        codegen,
        plan_row,
        plan_type_id,
        e.commune_fields
            .iter()
            .chain(e.variants.iter().flat_map(|variant| variant.fields.iter()))
            .map(|field| field.ty)
            .collect::<Vec<_>>(),
        e.variants.iter().any(|variant| {
            variant
                .fields
                .iter()
                .any(|field| codegen.boxed_field(variant.def_id, field.name).is_some())
        }),
        false,
        false,
        DebugImpl::ConstructionLiteral,
        types,
        writer,
    );
    writer.write("pub enum ");
    writer.write(&codegen.rust_ident(e.name));

    if !e.type_params.is_empty() {
        writer.write("<");
        for (i, param) in e.type_params.iter().enumerate() {
            if i > 0 {
                writer.write(", ");
            }
            writer.write(&codegen.rust_ident(param.name));
        }
        writer.write(">");
    }

    writer.writeln(" {");
    writer.indented(|writer| {
        for variant in &e.variants {
            writer.write(codegen.resolve_symbol(variant.name));
            let fields = e
                .commune_fields
                .iter()
                .chain(variant.fields.iter())
                .collect::<Vec<_>>();
            if !fields.is_empty() {
                writer.writeln(" {");
                writer.indented(|writer| {
                    for field in &fields {
                        writer.write(&codegen.rust_field_ident(field.name));
                        writer.write(": ");
                        if let Some(boxed) = codegen.boxed_field(variant.def_id, field.name) {
                            // D12.2: this payload field closes a type cycle.
                            writer.write(&crate::recursive_fields::boxed_field_rust_type(
                                codegen, boxed, field.ty, types,
                            ));
                        } else {
                            writer.write(&owned_type_to_rust(codegen, field.ty, types));
                        }
                        writer.writeln(",");
                    }
                });
                writer.write("}");
            }
            writer.writeln(",");
        }
    });
    writer.writeln("}");

    write_enum_faber_zero_impl(codegen, e, types, writer)?;

    if manual_debug {
        write_enum_debug_impl(codegen, e, types, writer);
    }

    if let Some(family) = builtin_fault_family_for_enum(codegen, e, types) {
        write_enum_display_impl(codegen, e, family, writer);
    }

    // CTR-06: named conversion functions lower as ordinary functions through
    // the standard item path; the coherence registry, not the destination
    // enum, owns the pair → function mapping. No `impl From` carrier is
    // generated for registry rows.

    Ok(())
}

fn resolve_underlying_type(types: &TypeTable, ty: TypeId) -> TypeId {
    let peeled = types.peel_access_marker(ty).1;
    match types.get(peeled) {
        Type::Alias(_, underlying) => resolve_underlying_type(types, *underlying),
        _ => peeled,
    }
}

fn is_conversio_fault_variant_fields(
    codegen: &RustCodegen<'_>,
    fields: impl Iterator<Item = (Symbol, TypeId)>,
    types: &TypeTable,
) -> bool {
    let mut has_from = false;
    let mut has_to = false;
    let mut count = 0usize;
    for (name, ty) in fields {
        count += 1;
        if !matches!(
            types.get(resolve_underlying_type(types, ty)),
            Type::Primitive(Primitive::String)
        ) {
            return false;
        }
        match codegen.resolve_symbol(name) {
            "from" => has_from = true,
            "to" => has_to = true,
            _ => return false,
        }
    }
    count == 2 && has_from && has_to
}

fn matching_builtin_fault_family<'a>(
    name: &str,
    type_params_empty: bool,
    commune_fields_empty: bool,
    variants: impl Iterator<Item = (&'a str, bool)>,
) -> Option<&'static str> {
    if !type_params_empty || !commune_fields_empty {
        return None;
    }
    let family = radix_runtime_contract::fault_codes::BUILTIN_FAMILIES
        .iter()
        .copied()
        .find(|candidate| *candidate == name)?;
    if family == "ConversioFault" {
        let mut has_failed = false;
        let mut has_out_of_range = false;
        for (variant_name, fields_ok) in variants {
            if !fields_ok {
                return None;
            }
            match variant_name {
                "Failed" => has_failed = true,
                "OutOfRange" => has_out_of_range = true,
                _ => return None,
            }
        }
        return (has_failed && has_out_of_range).then_some(family);
    }
    let mut any = false;
    for (variant_name, fields_ok) in variants {
        any = true;
        if !fields_ok
            || radix_runtime_contract::fault_codes::fault_code(family, variant_name).is_none()
        {
            return None;
        }
    }
    any.then_some(family)
}

fn builtin_fault_family_for_enum(
    codegen: &RustCodegen<'_>,
    e: &HirEnum,
    types: &TypeTable,
) -> Option<&'static str> {
    let name = codegen.resolve_symbol(e.name);
    matching_builtin_fault_family(
        name,
        e.type_params.is_empty(),
        e.commune_fields.is_empty(),
        e.variants.iter().map(|variant| {
            let fields_ok = if name == "ConversioFault" {
                is_conversio_fault_variant_fields(
                    codegen,
                    variant.fields.iter().map(|field| (field.name, field.ty)),
                    types,
                )
            } else {
                variant.fields.is_empty()
            };
            (codegen.resolve_symbol(variant.name), fields_ok)
        }),
    )
}

/// Whether `ty` names one of the five built-in fault unions from
/// `runtime/faults.fab` with the registered variant and payload shape.
pub(crate) fn is_builtin_fault_enum_type(
    codegen: &RustCodegen<'_>,
    ty: TypeId,
    types: &TypeTable,
) -> bool {
    let resolved = resolve_underlying_type(types, ty);
    let Type::Enum(def_id) = types.get(resolved) else {
        return false;
    };
    if !codegen.can_resolve_def(*def_id) {
        return false;
    }
    let name = codegen.resolve_def(*def_id);
    if !radix_runtime_contract::fault_codes::is_builtin_family(name) {
        return false;
    }
    let variants = codegen.enum_variant_infos(*def_id);
    if variants.is_empty()
        || !variants
            .iter()
            .all(|variant| codegen.can_resolve_def(variant.variant_def))
    {
        return false;
    }
    matching_builtin_fault_family(
        name,
        true,
        true,
        variants.iter().map(|variant| {
            let vname = codegen.resolve_def(variant.variant_def);
            let fields_ok = if name == "ConversioFault" {
                variant.fields.len() == variant.field_types.len()
                    && is_conversio_fault_variant_fields(
                        codegen,
                        variant
                            .fields
                            .iter()
                            .copied()
                            .zip(variant.field_types.iter().copied()),
                        types,
                    )
            } else {
                variant.fields.is_empty() && variant.field_types.is_empty()
            };
            (vname, fields_ok)
        }),
    )
    .is_some()
}

/// `impl Display` for a built-in fault union (`runtime/faults.fab`): renders
/// `[ERRnnn] <text>` through `faber::trap::fault_display`, matching CLIF.
fn write_enum_display_impl(
    codegen: &RustCodegen<'_>,
    e: &HirEnum,
    family: &str,
    writer: &mut CodeWriter,
) {
    writer.newline();
    writer.writeln(&format!(
        "impl ::core::fmt::Display for {} {{",
        codegen.rust_ident(e.name)
    ));
    writer.indented(|writer| {
        writer.writeln(DEBUG_FMT_SIGNATURE);
        writer.indented(|writer| {
            writer.writeln("let __text = match self {");
            writer.indented(|writer| {
                for variant in &e.variants {
                    let vname = codegen.resolve_symbol(variant.name);
                    if family == "ConversioFault" {
                        writer.writeln(&format!(
                            "Self::{vname} {{ from: __from, to: __to }} => faber::trap::fault_display({family:?}, {vname:?}, __from, __to),"
                        ));
                    } else {
                        writer.writeln(&format!(
                            "Self::{vname} => faber::trap::fault_display({family:?}, {vname:?}, \"\", \"\"),"
                        ));
                    }
                }
            });
            writer.writeln("};");
            writer.writeln("match __text {");
            writer.indented(|writer| {
                writer.writeln("Some(__s) => f.write_str(&__s),");
                writer.writeln("None => ::core::fmt::Debug::fmt(self, f),");
            });
            writer.writeln("}");
        });
        writer.writeln("}");
    });
    writer.writeln("}");
}

/// Emit the enum's typed zero by selecting a valid variant and recursively
/// constructing its payload. Prefer a payload-free variant when one exists;
/// Rust's `Default` derive cannot express this for general enums.
fn write_enum_faber_zero_impl(
    codegen: &RustCodegen<'_>,
    e: &HirEnum,
    types: &TypeTable,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let variant_is_zeroable = |variant: &radix_hir::HirVariant| {
        e.commune_fields.iter().all(|field| {
            zero_type_supported(codegen, field.ty, types)
                && codegen.boxed_field(variant.def_id, field.name).is_none()
        }) && variant.fields.iter().all(|field| {
            zero_type_supported(codegen, field.ty, types)
                && (codegen.boxed_field(variant.def_id, field.name)
                    != Some(crate::recursive_fields::BoxedField::Direct)
                    || matches!(types.get(field.ty), Type::BoundedArray { .. }))
        })
    };
    let variant_has_recursive_bounded_field = |variant: &radix_hir::HirVariant| {
        variant.fields.iter().any(|field| {
            codegen.boxed_field(variant.def_id, field.name)
                == Some(crate::recursive_fields::BoxedField::Direct)
                && matches!(types.get(field.ty), Type::BoundedArray { .. })
        })
    };
    let Some(variant) = e
        .variants
        .iter()
        .find(|variant| variant.fields.is_empty() && variant_is_zeroable(variant))
        .or_else(|| {
            e.variants.iter().find(|variant| {
                variant_is_zeroable(variant) && !variant_has_recursive_bounded_field(variant)
            })
        })
        .or_else(|| {
            e.variants
                .iter()
                .find(|variant| variant_is_zeroable(variant))
        })
    else {
        return Ok(());
    };
    let fields = e
        .commune_fields
        .iter()
        .chain(variant.fields.iter())
        .collect::<Vec<_>>();
    let field_zeroes = fields
        .iter()
        .map(|field| {
            field_faber_zero_expression(codegen, variant.def_id, field.name, field.ty, false, types)
        })
        .collect::<Result<Vec<_>, _>>()?;
    let all_field_tys = e
        .commune_fields
        .iter()
        .chain(e.variants.iter().flat_map(|variant| variant.fields.iter()))
        .map(|field| field.ty)
        .collect::<Vec<_>>();
    let zero_field_tys = e
        .commune_fields
        .iter()
        .chain(variant.fields.iter())
        .map(|field| field.ty)
        .collect::<Vec<_>>();
    write_faber_zero_impl_header(
        codegen,
        &e.type_params,
        &all_field_tys,
        &zero_field_tys,
        &codegen.rust_ident(e.name),
        types,
        writer,
    );
    writer.writeln(" {");
    writer.indented(|writer| {
        writer.writeln("fn faber_zero() -> Self {");
        writer.indented(|writer| {
            if fields.is_empty() {
                writer.write("Self::");
                writer.writeln(codegen.resolve_symbol(variant.name));
            } else {
                writer.write("Self::");
                writer.write(codegen.resolve_symbol(variant.name));
                writer.writeln(" {");
                writer.indented(|writer| {
                    for (field, zero) in fields.iter().zip(&field_zeroes) {
                        writer.write(&codegen.rust_field_ident(field.name));
                        writer.write(": ");
                        writer.write(zero);
                        writer.writeln(",");
                    }
                });
                writer.writeln("}");
            }
        });
        writer.writeln("}");
    });
    writer.writeln("}");
    writer.newline();
    Ok(())
}

/// A commune field that closes a type cycle would need boxed reads through
/// the commune projection match; that path is not built. Fail closed instead
/// of emitting Rust that does not compile.
fn reject_boxed_shared_fields(codegen: &RustCodegen<'_>, e: &HirEnum) -> Result<(), CodegenError> {
    for field in &e.commune_fields {
        if e.variants
            .iter()
            .any(|variant| codegen.boxed_field(variant.def_id, field.name).is_some())
        {
            return Err(CodegenError::not_yet(
                format!(
                    "recursive commune field `{}` is not supported on the Rust target",
                    codegen.resolve_symbol(field.name)
                ),
                vec![DiagnosticArg::new(
                    "issue",
                    "recursive_commune_field_unsupported",
                )],
            ));
        }
    }
    Ok(())
}

fn reject_rust_field_name_collisions(
    codegen: &RustCodegen<'_>,
    owner_kind: &str,
    owner_name: Symbol,
    fields: impl IntoIterator<Item = Symbol>,
) -> Result<(), CodegenError> {
    let mut seen: FxHashMap<String, Symbol> = FxHashMap::default();
    for field in fields {
        let rust_name = codegen.rust_field_ident(field);
        if let Some(previous) = seen.insert(rust_name.clone(), field) {
            return Err(CodegenError {
                message: format!(
                    "Rust field-name policy maps {owner_kind} `{}` fields `{}` and `{}` to duplicate Rust field `{rust_name}`",
                    codegen.resolve_symbol(owner_name),
                    codegen.resolve_symbol(previous),
                    codegen.resolve_symbol(field),
                ),
                args: vec![
                    DiagnosticArg::new("issue", "rust_field_name_collision"),
                    DiagnosticArg::new("owner_kind", owner_kind),
                    DiagnosticArg::new("owner", codegen.resolve_symbol(owner_name)),
                    DiagnosticArg::new("previous_field", codegen.resolve_symbol(previous)),
                    DiagnosticArg::new("field", codegen.resolve_symbol(field)),
                    DiagnosticArg::new("rust_field", rust_name),
                ],
            });
        }
    }
    Ok(())
}

/// # Errors
///
/// Returns [`CodegenError`] when a target gap, unsupported lowering
/// combination, or internal pipeline violation is discovered during emission.
pub fn generate_trait(
    codegen: &RustCodegen<'_>,
    trait_def: DefId,
    i: &HirInterface,
    types: &TypeTable,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("pub trait ");
    writer.write(&codegen.rust_ident(i.name));

    if !i.type_params.is_empty() {
        writer.write("<");
        for (idx, param) in i.type_params.iter().enumerate() {
            if idx > 0 {
                writer.write(", ");
            }
            writer.write(&codegen.rust_ident(param.name));
        }
        writer.write(">");
    }

    let return_clauses = i
        .methods
        .iter()
        .map(|method| interface_method_return_clause(codegen, method, types))
        .collect::<Result<Vec<_>, _>>()?;

    writer.writeln(" {");
    writer.indented(|writer| {
        for (method, return_clause) in i.methods.iter().zip(&return_clauses) {
            let bounded_ref_return = method
                .ret_ty
                .is_some_and(|ty| types.is_ref_view(ty) && types.is_bounded_buffer(ty));
            writer.write("fn ");
            writer.write(&codegen.rust_ident(method.name));
            if bounded_ref_return {
                writer.write("<'__faber_view>");
            }
            writer.write("(");
            let method_name = codegen.resolve_symbol(method.name);
            if contract_method_takes_mut_self(codegen, trait_def, method_name) {
                writer.write(if bounded_ref_return {
                    "&'__faber_view mut self"
                } else {
                    "&mut self"
                });
            } else {
                writer.write(if bounded_ref_return {
                    "&'__faber_view self"
                } else {
                    "&self"
                });
            }
            for param in &method.params {
                writer.write(", ");
                writer.write(&codegen.rust_binding_ident(param.def_id, param.name));
                writer.write(": ");
                let rendered = if type_is_function_value(param.ty, types) {
                    parameter_type_to_rust(codegen, param.ty, types)
                } else {
                    owned_type_to_rust(codegen, param.ty, types)
                };
                if bounded_ref_return && rendered.starts_with('&') {
                    writer.write("&'__faber_view ");
                    writer.write(&rendered[1..]);
                } else {
                    writer.write(&rendered);
                }
            }
            writer.write(")");
            writer.write(return_clause);
            writer.writeln(";");
        }
    });
    writer.writeln("}");

    Ok(())
}

/// Rust return clause for one interface method signature.
///
/// A contract method that declares `⇥ E` reports through a checked carrier in
/// every implementation, so the trait item must spell the same `Result`
/// return or rustc rejects each impl with E0053. Mirrors
/// [`write_function_return_contract`]'s failable arm for the signature-only
/// interface surface.
fn interface_method_return_clause(
    codegen: &RustCodegen<'_>,
    method: &HirInterfaceMethod,
    types: &TypeTable,
) -> Result<String, CodegenError> {
    let bounded_ref_return = method
        .ret_ty
        .is_some_and(|ty| types.is_ref_view(ty) && types.is_bounded_buffer(ty));
    if let Some(err_ty) = method.err_ty {
        let success = match method.ret_ty {
            Some(ret) if matches!(types.get(ret), Type::Primitive(Primitive::Never)) => {
                // `Result<! , E>` still requires the unstable never_type
                // feature; Infallible preserves the contract.
                "std::convert::Infallible".to_owned()
            }
            Some(ret) => bounded_return_type(codegen, ret, types, bounded_ref_return)?,
            None => "()".to_owned(),
        };
        let err = failable_error_type_to_rust(codegen, Some(err_ty), types)?;
        return Ok(format!(" -> Result<{success}, {err}>"));
    }
    Ok(match method.ret_ty {
        Some(ret) => {
            let text = bounded_return_type(codegen, ret, types, bounded_ref_return)?;
            if text == "()" {
                String::new()
            } else {
                format!(" -> {text}")
            }
        }
        None => String::new(),
    })
}

/// # Errors
///
/// Returns [`CodegenError`] when a target gap, unsupported lowering
/// combination, or internal pipeline violation is discovered during emission.
pub fn generate_type_alias(
    codegen: &RustCodegen<'_>,
    a: &HirTypeAlias,
    types: &TypeTable,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    // Aliases intentionally render their resolved target type. Name retention
    // is tracked by semantic definitions, not by emitting a Rust newtype here.
    // Generic aliases (`type X<T> = …`) must serialize their type parameters
    // so applied uses (`X<i64>`) resolve against the declared generic.
    //
    // U2: an `∩` alias is supertrait composition, not an erased type alias —
    // `type Reversible = Readable ∩ Seekable` emits
    // `pub trait Reversible: Readable + Seekable {}` and claims the alias
    // name for every dispatch position that renders this member set.
    if let radix_types::Type::Intersection(members) = crate::type_shape::type_from_id(a.ty, types) {
        // Claim the alias name; the composed-trait declaration itself is
        // emitted once by the heritage synthesis pass (crate::heritage), which
        // reads this registry after the full item walk.
        codegen.claim_composed_trait(&members, codegen.resolve_symbol(a.name));
        return Ok(());
    }
    writer.write("pub type ");
    writer.write(codegen.resolve_symbol(a.name));
    write_type_param_list(codegen, &a.type_params, &[a.ty], types, writer);
    writer.write(" = ");
    writer.write(&type_to_rust(codegen, a.ty, types));
    writer.writeln(";");

    Ok(())
}

/// # Errors
///
/// Returns [`CodegenError`] when a target gap, unsupported lowering
/// combination, or internal pipeline violation is discovered during emission.
pub fn generate_const(
    codegen: &RustCodegen<'_>,
    def_id: DefId,
    c: &HirConst,
    types: &TypeTable,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    // A missing const annotation type has already survived semantic analysis;
    // this backend emits `()` rather than guessing from the initializer.
    // Free `const string` cannot be `const String = "..."`: Rust rejects heap
    // String construction in a const item. A string-literal initializer — or a
    // nested literal concatenation — uses `&'static str`, matching static genus
    // text constants, so concat/compare uses keep Faber text semantics via
    // Display/PartialEq.
    // Free `const list<T>` cannot be `const Vec<T> = vec![…]` for the same
    // reason. A literal list initializer uses `&'static [T]` (nested lists
    // `&'static [&'static [T]]`, text lists `&'static [&str]`). Non-literal
    // list initializers are rejected rather than guessed as runtime init.
    // A call-bearing initializer is not const-callable in Rust (E0015): the
    // const emits as a `LazyLock` static initialized once at first use, and
    // use sites clone through the `Deref` carrier.
    if codegen.const_item_is_lazy(def_id) {
        // The list-slice law survives the lazy form: `const list<T>` keeps
        // its literal-initializer requirement (`vacua` stays rejected).
        if c.ty
            .is_some_and(|ty| const_list_uses_static_slice(ty, types))
            && !const_list_initializer_is_literal(&c.value)
        {
            return Err(CodegenError {
                message: format!(
                    "const list `{}` requires a literal list initializer for Rust const slice emission",
                    codegen.resolve_symbol(c.name)
                ),
                args: Vec::new(),
            });
        }
        let lazy_name = lazy_const_rust_name(codegen, c.name);
        let shared_set_elem = c.ty.and_then(|ty| {
            if codegen.uses_shared_collection_handles()
                && let Type::Set(elem) = type_from_id(ty, types)
            {
                Some(type_to_rust(codegen, elem, types))
            } else {
                None
            }
        });
        writer.write("pub static ");
        writer.write(&lazy_name);
        writer.write(": std::sync::LazyLock<");
        if let Some(elem_rust) = &shared_set_elem {
            // `std::sync::LazyLock` requires `Send + Sync`: when shared
            // collection handles wrap sets in `Rc<RefCell<...>>`, keep the
            // static's payload as plain `HashSet<...>` and expose a
            // thread-local cached handle for read-only `ref` borrows.
            writer.write("std::collections::HashSet<");
            writer.write(elem_rust);
            writer.write(">");
        } else if let Some(ty) = c.ty {
            writer.write(&type_to_rust(codegen, ty, types));
        } else {
            writer.write("()");
        }
        writer.write("> = std::sync::LazyLock::new(|| ");
        crate::expr::generate_const_item_expr(codegen, &c.value, types, writer)?;
        writer.writeln(");");
        if let Some(elem_rust) = &shared_set_elem {
            writer.write("thread_local! { pub static ");
            writer.write(&lazy_name);
            writer.write("__SHARED: std::cell::LazyCell<std::rc::Rc<std::cell::RefCell<std::collections::HashSet<");
            writer.write(elem_rust);
            writer.write(
                ">>>> = std::cell::LazyCell::new(|| std::rc::Rc::new(std::cell::RefCell::new(",
            );
            writer.write(&lazy_name);
            writer.writeln(".clone()))); }");
        }
        return Ok(());
    }
    writer.write("pub const ");
    writer.write(&codegen.rust_ident(c.name));
    writer.write(": ");
    let option_payload = const_option_value_type(c, types);
    if let Some(ty) = c.ty {
        if const_text_uses_static_str(ty, &c.value, types) {
            writer.write("&'static str");
        } else if const_bytes_uses_static_slice(ty, types) {
            writer.write("&'static [u8]");
        } else if const_list_uses_static_slice(ty, types) {
            if !const_list_initializer_is_literal(&c.value) {
                return Err(CodegenError {
                    message: format!(
                        "const list `{}` requires a literal list initializer for Rust const slice emission",
                        codegen.resolve_symbol(c.name)
                    ),
                    args: Vec::new(),
                });
            }
            writer.write(&const_list_static_slice_type(codegen, ty, types));
        } else {
            writer.write(&type_to_rust(codegen, ty, types));
        }
    } else {
        writer.write("()");
    }
    writer.write(" = ");
    // A `T ∪ none` const with a plain `T` initializer stores `Some(T)`;
    // an initializer that already yields an option (a `null` literal, an
    // optional call) keeps its own carrier.
    if option_payload.is_some()
        && !crate::expr::expr_may_already_produce_option(codegen, &c.value, types)
    {
        writer.write("Some(");
        crate::expr::generate_const_item_expr(codegen, &c.value, types, writer)?;
        writer.write(")");
    } else {
        crate::expr::generate_const_item_expr(codegen, &c.value, types, writer)?;
    }
    writer.writeln(";");

    Ok(())
}

/// The payload type of an optional const (`T ∪ none`), for `Some(..)`
/// wrapping of a plain `T` initializer.
fn const_option_value_type(c: &HirConst, types: &TypeTable) -> Option<TypeId> {
    let ty = c.ty?;
    if !type_id_is_option(ty, types) {
        return None;
    }
    Some(crate::type_shape::option_inner_or_self(ty, types))
}

/// Emit a function body. The outermost body owns the guard rebindings
/// (`let Some(x) = &x else { … };`) emitted inside it: when one meets a use
/// it cannot express, the body is emitted again with that binding excluded.
pub(crate) fn generate_block(
    codegen: &RustCodegen<'_>,
    block: &HirBlock,
    types: &TypeTable,
    writer: &mut CodeWriter,
    in_failable_fn: bool,
    in_entry: bool,
    wrap_tail_ok: bool,
    async_materialization: bool,
    shape_entry: Option<(DefId, &[HirParam])>,
    size_locals: &[String],
) -> Result<(), CodegenError> {
    let outermost = codegen.enter_body();
    let mark = writer.mark();
    let result = loop {
        let result = generate_block_pass(
            codegen,
            block,
            types,
            writer,
            in_failable_fn,
            in_entry,
            wrap_tail_ok,
            async_materialization,
            shape_entry,
            size_locals,
        );
        if !outermost || !codegen.finish_body_pass() {
            break result;
        }
        writer.rewind(mark);
    };
    codegen.leave_body();
    result
}

fn generate_block_pass(
    codegen: &RustCodegen<'_>,
    block: &HirBlock,
    types: &TypeTable,
    writer: &mut CodeWriter,
    in_failable_fn: bool,
    in_entry: bool,
    wrap_tail_ok: bool,
    async_materialization: bool,
    shape_entry: Option<(DefId, &[HirParam])>,
    size_locals: &[String],
) -> Result<(), CodegenError> {
    let breakable = radix_codegen_shared::breakable::is_breakable(block);
    let mut block_result = Ok(());
    // SCR-09P-02: the fn-body statement loop routes through the tail-aware
    // statement emitter (trailing `redde` becomes the tail expression); the
    // wiring lives in stmt.rs, this is only the call shape.
    // SCR-09P-04: the whole body (statements + tail) feeds local-binding
    // hygiene facts so binding sites can prove mutability and elision.
    let hygiene =
        crate::stmt::LocalUseFacts::collect(&block.statements, block.expr.as_deref(), types);
    let body_policy = crate::expr::ExprEmitPolicy::new(in_failable_fn, in_entry, false)
        .with_async_materialization(async_materialization);
    let mut tail_consumed = false;
    let mut shape_result = Ok(());
    let label = codegen
        .perge_routes()
        .wrapper(block)
        .map(|route| codegen.temp_name('k', route));
    let loop_wrapped = radix_codegen_shared::breakable::write_labeled_breakable_scope(
        block,
        writer,
        radix_codegen_shared::breakable::BreakableLoopStyle::Rust,
        label.as_deref(),
        |writer| {
            for local in size_locals {
                writer.writeln(local);
            }
            if let Some((function, params)) = shape_entry {
                shape_result =
                    write_function_shape_entry_checks(codegen, function, params, types, writer);
                if shape_result.is_err() {
                    return;
                }
            }
            if breakable {
                for stmt in &block.statements {
                    if block_result.is_err() {
                        return;
                    }
                    block_result = crate::stmt::generate_stmt_with_async_materialization(
                        codegen,
                        stmt,
                        types,
                        writer,
                        in_failable_fn,
                        in_entry,
                        false,
                        async_materialization,
                    );
                }
            } else {
                block_result = crate::stmt::generate_statements_with_fn_tail(
                    codegen,
                    &block.statements,
                    types,
                    writer,
                    body_policy,
                    block.expr.is_none(),
                    &mut tail_consumed,
                    &hygiene,
                );
            }
            if !breakable {
                if block_result.is_err() {
                    return;
                }
                if let Some(expr) = block.expr.as_deref() {
                    write_block_tail_expr(
                        codegen,
                        expr,
                        types,
                        writer,
                        in_failable_fn,
                        in_entry,
                        wrap_tail_ok,
                        async_materialization,
                        &mut block_result,
                    );
                } else if wrap_tail_ok
                    && in_failable_fn
                    && !in_entry
                    && !tail_consumed
                    && current_return_is_unit(codegen, types)
                {
                    writer.writeln("Ok(())");
                }
            }
        },
    );
    shape_result?;
    block_result?;
    // Reaching here means no earlier error; rebind a fresh accumulator for the
    // tail expression so the closure-captured slot is not reused after `?`.
    let mut block_result = Ok(());
    if loop_wrapped && let Some(expr) = block.expr.as_deref() {
        write_block_tail_expr(
            codegen,
            expr,
            types,
            writer,
            in_failable_fn,
            in_entry,
            wrap_tail_ok,
            async_materialization,
            &mut block_result,
        );
    }
    block_result
}

fn is_bounded_ref_parameter(param: &HirParam, types: &TypeTable) -> bool {
    types.is_ref_view(param.ty)
        && types.is_bounded_buffer(param.ty)
        && (!param.optional || param.default.is_some())
}

fn function_prologue_locals(
    codegen: &RustCodegen<'_>,
    func: &HirFunction,
    types: &TypeTable,
) -> Result<Vec<String>, CodegenError> {
    let mut locals = size_param_value_locals(codegen, func, types)?;
    for param in &func.params {
        if codegen.is_rebound_alias_cell(param.def_id) {
            let name = codegen.resolve_def(param.def_id);
            locals.push(format!(
                "let mut {name} = std::rc::Rc::new(std::cell::RefCell::new({name}));"
            ));
        }
    }
    if let Some(body) = &func.body
        && func
            .params
            .iter()
            .any(|param| is_bounded_ref_parameter(param, types))
    {
        let mutated = body_mutated_params(codegen, func, body, types);
        for param in &func.params {
            if is_bounded_ref_parameter(param, types) && mutated.contains(&param.def_id) {
                let name = codegen.resolve_def(param.def_id);
                // Copy only the shared reference. Rust infers the local's borrow
                // lifetime instead of requiring every assignment to match the ABI.
                locals.push(format!("let mut {name} = {name};"));
            }
        }
    }
    Ok(locals)
}

/// `let N: i64 = t.magnitudines()[axis];` entry locals for the size names a
/// function body reads as values (`return Rows * Cols`).
///
/// A size that rides a const generic (`const N: usize`) is already in scope.
/// Every other size has no Rust binding, so each one the body reads is read
/// back, at function entry, from the extent of the first tensor parameter
/// axis that names it. A size read as a value with no such axis (an
/// explicit-only generic, or one that only appears inside an arithmetic axis)
/// has nothing to read it from and stops emission by name.
pub(crate) fn size_param_value_locals(
    codegen: &RustCodegen<'_>,
    func: &HirFunction,
    types: &TypeTable,
) -> Result<Vec<String>, CodegenError> {
    let Some(body) = &func.body else {
        return Ok(Vec::new());
    };
    let sizes = func
        .type_params
        .iter()
        .filter(|param| param.kind == GenericParamKind::Size)
        .collect::<Vec<_>>();
    if sizes.is_empty() {
        return Ok(Vec::new());
    }
    let mut signature_tys: Vec<TypeId> = func.params.iter().map(|param| param.ty).collect();
    if let Some(ret) = func.ret_ty {
        signature_tys.push(ret);
    }
    let in_scope = emitted_size_params(codegen, &func.type_params, &signature_tys, types)
        .into_iter()
        .map(|param| param.def_id)
        .collect::<Vec<_>>();
    let mut uses = SizeParamValueUse {
        defs: sizes
            .iter()
            .map(|param| param.def_id)
            .filter(|def| !in_scope.contains(def))
            .collect(),
        found: Vec::new(),
    };
    uses.visit_block(body);
    let mut locals = Vec::new();
    for param in sizes
        .iter()
        .filter(|param| uses.found.contains(&param.def_id))
    {
        let Some((tensor, axis)) = func.params.iter().find_map(|candidate| {
            if candidate.optional || candidate.sponte {
                return None;
            }
            tensor_axis_of_size(candidate.ty, param.name, types)
                .map(|axis| (codegen.resolve_def(candidate.def_id), axis))
        }) else {
            return Err(CodegenError {
                message: format!(
                    "size parameter `{}` is read as a value in `{}` but no tensor parameter axis names it, so Rust has no extent to read it from",
                    codegen.resolve_symbol(param.name),
                    codegen.resolve_symbol(func.name)
                ),
                args: vec![
                    DiagnosticArg::new("issue", "rust_size_param_value_unbound"),
                    DiagnosticArg::new("size", codegen.resolve_symbol(param.name)),
                ],
            });
        };
        locals.push(format!(
            "let {}: i64 = {tensor}.magnitudines()[{axis}];",
            codegen.resolve_def(param.def_id)
        ));
    }
    Ok(locals)
}

/// The axis of a tensor parameter type (through aliases, access markers and
/// borrows) whose extent is exactly the size name `size`.
fn tensor_axis_of_size(ty: TypeId, size: Symbol, types: &TypeTable) -> Option<usize> {
    let (_, payload) = types.peel_access_marker(ty);
    let mut current = type_from_id(payload, types);
    while let Type::Ref(_, inner) = current {
        current = type_from_id(inner, types);
    }
    let Type::Tensor(_, shape) = current else {
        return None;
    };
    let radix_types::IndexExpr::Tuple(dims) = types.get_index(shape) else {
        return None;
    };
    dims.iter().position(
        |dim| matches!(types.get_index(*dim), radix_types::IndexExpr::Param(name) if *name == size),
    )
}

struct SizeParamValueUse {
    defs: Vec<DefId>,
    found: Vec<DefId>,
}

impl HirVisitor for SizeParamValueUse {
    fn visit_expr(&mut self, expr: &HirExpression) {
        if let HirExpressionKind::Path(def) = &expr.kind
            && self.defs.contains(def)
            && !self.found.contains(def)
        {
            self.found.push(*def);
        }
        walk_expr(self, expr);
    }
}

fn write_function_shape_entry_checks(
    codegen: &RustCodegen<'_>,
    function: DefId,
    params: &[HirParam],
    types: &TypeTable,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let relations: Vec<_> = codegen
        .shape_function_relations(function)
        .iter()
        .copied()
        .filter(|relation| relation.boundary == ShapeRelationBoundary::FunctionEntry)
        .collect();
    if relations.is_empty() {
        return Ok(());
    }
    write_relation_guard(
        codegen,
        types,
        writer,
        &relations,
        ShapeValueScope::Function { function, params },
        crate::expr::ExprEmitPolicy::new(codegen.is_failable_def(function), false, false),
    )
}

fn current_return_is_unit(codegen: &RustCodegen<'_>, types: &TypeTable) -> bool {
    match codegen.current_return_ty() {
        Some(ty) => matches!(types.get(ty), Type::Primitive(Primitive::Void)),
        None => true,
    }
}

fn function_type_param_needs_from_value(
    func: &HirFunction,
    param: Symbol,
    types: &TypeTable,
) -> bool {
    let Some(body) = &func.body else { return false };
    let mut visitor = FromValueTypeParamUse {
        param,
        types,
        found: false,
    };
    visitor.visit_block(body);
    visitor.found
}

struct FromValueTypeParamUse<'a> {
    param: Symbol,
    types: &'a TypeTable,
    found: bool,
}

impl HirVisitor for FromValueTypeParamUse<'_> {
    fn visit_expr(&mut self, expr: &HirExpression) {
        if self.found {
            return;
        }
        match &expr.kind {
            HirExpressionKind::Conversion {
                target: HirConversionTarget::Type(target_ty),
                ..
            } if matches!(self.types.get(*target_ty), Type::Param(sym) if *sym == self.param) => {
                self.found = true;
                return;
            }
            _ => {}
        }
        walk_expr(self, expr);
    }
}

/// WHY: eight params carry the full codegen context; grouping the boolean
/// trio into a struct is tracked as deferred cleanup and would diverge from
/// sibling block-emission helpers that share the same call shape.
fn write_block_tail_expr(
    codegen: &RustCodegen<'_>,
    expr: &HirExpression,
    types: &TypeTable,
    writer: &mut CodeWriter,
    in_failable_fn: bool,
    in_entry: bool,
    wrap_tail_ok: bool,
    async_materialization: bool,
    block_result: &mut Result<(), CodegenError>,
) {
    if codegen
        .current_return_ty()
        .is_some_and(|ty| types.is_ref_view(ty) && types.is_bounded_buffer(ty))
        || crate::stmt::has_shape_return_guard(codegen, expr, types)
    {
        let policy = crate::expr::ExprEmitPolicy::new(in_failable_fn, in_entry, false)
            .with_async_materialization(async_materialization);
        if wrap_tail_ok && in_failable_fn && !in_entry {
            writer.write("Ok(");
            *block_result =
                crate::stmt::generate_return_value_expr(codegen, expr, types, writer, policy);
            writer.writeln(")");
        } else {
            *block_result =
                crate::stmt::generate_return_value_expr(codegen, expr, types, writer, policy);
        }
        return;
    }
    if wrap_tail_ok && in_failable_fn && !in_entry {
        writer.write("Ok(");
        *block_result = crate::expr::generate_expr_with_async_materialization(
            codegen,
            expr,
            types,
            writer,
            in_failable_fn,
            in_entry,
            false,
            async_materialization,
        );
        writer.writeln(")");
    } else if !in_failable_fn && !in_entry {
        *block_result =
            crate::expr::generate_fn_tail_expr(codegen, expr, types, writer, async_materialization);
    } else {
        *block_result = crate::expr::generate_expr_with_async_materialization(
            codegen,
            expr,
            types,
            writer,
            in_failable_fn,
            in_entry,
            false,
            async_materialization,
        );
    }
}

/// Emit one queued read-region variant (fusion receipts perf-2026-11-04,
/// increment 2): the callee's signature with parameter `position` replaced
/// by a flat slice reference, then its body with the read-region binding
/// installed for that parameter.
pub(crate) fn generate_read_region_variant(
    codegen: &RustCodegen<'_>,
    func_def: DefId,
    position: usize,
    name: &str,
    func: &HirFunction,
    types: &TypeTable,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let Some(param) = func.params.get(position) else {
        return Err(CodegenError {
            message: "read-region variant lost its parameter".to_owned(),
            args: Vec::new(),
        });
    };
    let Some((element, _, dims)) = crate::expr::literal_scalar_tensor(types, param.ty) else {
        return Err(CodegenError {
            message: "read-region variant parameter is not a literal tensor".to_owned(),
            args: Vec::new(),
        });
    };
    // The reserved prefix keeps the slice clear of user locals, as the
    // function-level snapshot does.
    let flat = crate::expr::region_flat_name(codegen, param.def_id);
    writer.write("fn ");
    writer.write(name);
    writer.write("(");
    for (index, other) in func.params.iter().enumerate() {
        if index > 0 {
            writer.write(", ");
        }
        if index == position {
            writer.write(&flat);
            writer.write(": &Vec<");
            writer.write(&crate::types::type_to_rust(codegen, element, types));
            writer.write(">");
        } else {
            writer.write(codegen.resolve_def(other.def_id));
            writer.write(": ");
            match other.mode {
                HirParamMode::Mut => writer.write("&mut "),
                HirParamMode::Ref => writer.write("&"),
                HirParamMode::Owned | HirParamMode::From | HirParamMode::Axis => {}
            }
            writer.write(&crate::types::type_to_rust(codegen, other.ty, types));
        }
    }
    writer.write(")");
    if let Some(ret) = func.ret_ty {
        writer.write(" -> ");
        writer.write(&crate::types::type_to_rust(codegen, ret, types));
    }
    writer.write(" ");
    let body = func.body.as_ref().ok_or_else(|| CodegenError {
        message: "read-region variant of a bodiless function".to_owned(),
        args: Vec::new(),
    })?;
    let size_locals = function_prologue_locals(codegen, func, types)?;
    // Nested admitted calls inside the variant rewrite to their own variants:
    // the variant has no tensor to hand them. The callees are re-derived from
    // the variant's own root, since the plan that queued it is gone.
    let callees =
        crate::expr::variant_callees(codegen, func, position, types).ok_or_else(|| {
            CodegenError {
                message: "read-region variant no longer admits its parameter".to_owned(),
                args: Vec::new(),
            }
        })?;
    let dims = dims
        .into_iter()
        .map(crate::expr::RegionDim::Literal)
        .collect::<Vec<_>>();
    codegen.set_read_region_binding(
        param.def_id,
        &flat,
        &dims,
        crate::expr::RegionAccess::Snapshot,
    );
    codegen.set_read_region_callees(&callees);
    let result = generate_block(
        codegen,
        body,
        types,
        writer,
        codegen.is_failable_def(func_def),
        false,
        true,
        false,
        Some((func_def, &func.params)),
        &size_locals,
    );
    codegen.clear_read_region_callees();
    codegen.clear_read_region_binding(param.def_id);
    result
}
