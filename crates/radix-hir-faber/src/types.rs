//! Type spelling for the HIR-to-Faber source emitter.
//!
//! This module owns canonical rendering from semantic [`Type`] values and rendering from authored
//! `HirTypeForm` trees at individual `HirTypeSite` occurrences. It does not resolve names, infer
//! types, or assemble declarations. `crate::decl` and `crate::expr` supply the occurrence and consume
//! the resulting strings; `crate::figura` owns index-expression spelling.
//!
//! The `FaberCodegen` context supplies one coherent type/index arena, interner, and imported-type
//! spelling map. `FaberCodegen::generate` installs the authored-form map from `HirPresentation`.
//! Callers supply the definition-name map and output [`KeywordSurface`]. Every reachable type/index
//! ID must belong to that arena and every `Symbol` to that interner. Recursive type and form
//! traversal assumes terminating input; arena bounds and cycles are not validated here.
//!
//! An absent site uses canonical spelling; a present site must have the identical root `TypeId`.
//! Authored rendering checks the selected constructor's level and argument shape, but is not a full
//! semantic or artifact validator: some constructors deliberately fall back to their witness type.
//! Per-occurrence forms preserve distinctions that a shared semantic type cannot retain, including
//! nested short spellings, labels, and range glyphs. Canonical records instead sort field spellings
//! so hash-map iteration cannot affect output.
//!
//! Checked form failures return `CodegenError` for the enclosing emitter to record and reject at
//! the end of generation. Canonical rendering is not fallible and can expose holes, synthetic names,
//! or `<error>` sentinels; a returned string alone is not proof of valid source. Figura helpers may
//! also record an unrepresentable runtime extent on the generator while returning a placeholder.
//! These routines allocate strings but perform no file/process I/O and emit no diagnostics themselves.

use crate::surface::{KeywordSurface, TypeBindingKind};
use handroll::FxHashMap;
use radix_codegen_shared::{CodegenError, FormatStyle};
use radix_diagnostics::DiagnosticArg;
use radix_hir::{
    DefId, HirRangeArgument, HirRangeBound, HirTypeForm, HirTypeFormArg, HirTypeFormHead,
    HirTypeSite,
};
use radix_lexer::{Interner, Symbol, TokenKind};
use radix_syntax::TypeFormLevel;
use radix_types::{
    BitsWidth, CollectionKind, IndexExpr, IndexId, MarkerFamily, Primitive, SemanticMutability,
    SemanticParamMode, TensorFamilyKind, Type, TypeId,
};

impl super::FaberCodegen<'_> {
    /// Return the first non-option type beneath zero or more semantic option wrappers.
    ///
    /// Canonical nullable syntax needs only one null member even when the arena contains nested
    /// options. A non-option input is returned unchanged; this does not unwrap aliases or unions.
    /// The chain must terminate and all IDs must belong to the generator's type arena.
    ///
    /// # Panics
    ///
    /// Panics if a visited type ID is outside that arena.
    pub(super) fn flatten_option(&self, mut type_id: TypeId) -> TypeId {
        while let Type::Option(inner) = self.types.get(type_id) {
            type_id = *inner;
        }
        type_id
    }

    /// Find the value-side ownership marker for an exclusive binding initializer (`T b ← copy a`).
    ///
    /// Only an outer `Ref(Own, _)` or `Ref(Copy, _)` produces a marker. `None` means no such outer
    /// wrapper, not a failed lookup; aliases and inner types are not inspected.
    ///
    /// # Panics
    ///
    /// Panics if `ty` is outside the generator's type arena.
    pub(super) fn exclusive_binding_marker(&self, ty: TypeId) -> Option<radix_lexer::TokenKind> {
        match self.types.get(ty) {
            Type::Ref(SemanticMutability::Own, _) => Some(radix_lexer::TokenKind::Own),
            Type::Ref(SemanticMutability::Copy, _) => Some(radix_lexer::TokenKind::Copy),
            _ => None,
        }
    }

    /// Render a semantic type without consulting per-occurrence authored forms.
    ///
    /// `type_id` and reachable indices must belong to this generator's arena; `names` maps resolved
    /// definitions to symbols in its interner. Imported nominal spellings take precedence over
    /// collected names. A missing nominal name becomes `def_N`; an unnamed alias expands its
    /// resolved type. Builtin frame/error carriers use the output surface rather than local names.
    ///
    /// This is a spelling fallback, not validation: ordinary inference holes remain `_` or `∪`,
    /// marker holes retain their head with `<_>`, and error types become `<error>`. Unsupported
    /// sized-numeric families and empty unions use the unknown-type spelling; an empty intersection
    /// produces an empty string. Tuple/union member order is retained, record fields are sorted, and
    /// nested options collapse. Figura rendering can record a deferred error despite returning text.
    ///
    /// # Panics
    ///
    /// Panics if a traversed type/index ID or symbol is out of bounds in its companion arena.
    /// Recursive type references must terminate; there is no cycle guard.
    pub(super) fn type_to_faber(
        &self,
        type_id: TypeId,
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl KeywordSurface,
    ) -> String {
        if self.format_style.is_compact()
            && let Some(compact) = self.try_compact_fused_type(type_id, surface)
        {
            return compact;
        }
        let ty = self.types.get(type_id);

        match ty {
            Type::Rational => surface.type_surface(TypeBindingKind::Rational).to_owned(),
            // The retired `bytes`/`bytes` word re-emits as a list of `b8`,
            // bounded or not.
            Type::Primitive(Primitive::Bytes) => format!(
                "{}<{}>",
                surface.type_surface(TypeBindingKind::Collection(CollectionKind::List)),
                BitsWidth::B8.faber_marker()
            ),
            Type::Primitive(Primitive::Int | Primitive::Signed) => surface
                .type_surface(TypeBindingKind::ParamSigned)
                .to_owned(),
            Type::Primitive(Primitive::Unsigned) => surface
                .type_surface(TypeBindingKind::ParamUnsigned)
                .to_owned(),
            Type::Primitive(Primitive::Decimal) => surface
                .type_surface(TypeBindingKind::ParamDecimal)
                .to_owned(),
            Type::Primitive(prim) => surface
                .type_surface(TypeBindingKind::Primitive(*prim))
                .to_owned(),
            Type::TensorEdgePolicy(policy) => surface
                .type_surface(TypeBindingKind::TensorEdgePolicy(*policy))
                .to_owned(),

            Type::SizedInstant(precision) => format!(
                "{}<{}>",
                surface.type_surface(TypeBindingKind::Primitive(Primitive::Instant)),
                precision.faber_marker()
            ),

            Type::Array(elem) => self.format_unary_type(
                surface.type_surface(TypeBindingKind::Collection(CollectionKind::List)),
                *elem,
                names,
                surface,
            ),

            Type::Queue(elem) => self.format_unary_type(
                surface.type_surface(TypeBindingKind::Collection(CollectionKind::Queue)),
                *elem,
                names,
                surface,
            ),

            Type::Stack(elem) => self.format_unary_type(
                surface.type_surface(TypeBindingKind::Collection(CollectionKind::Stack)),
                *elem,
                names,
                surface,
            ),

            Type::Heap {
                element,
                capacity,
                direction,
            } => {
                let mut out = format!(
                    "{}<{}",
                    surface.type_surface(TypeBindingKind::Collection(CollectionKind::Heap)),
                    self.type_to_faber(*element, names, surface)
                );
                if let Some(capacity) = capacity {
                    out.push_str(&format!(
                        ", {} {}",
                        surface.keyword(TokenKind::Magnitudo),
                        self.format_figura(*capacity, surface)
                    ));
                }
                if *direction != radix_types::HeapDirection::Ascending {
                    out.push_str(&format!(
                        ", {} {}",
                        surface.keyword(TokenKind::Via),
                        surface.contextual_keyword(radix_lexer::KeywordId::Descendens)
                    ));
                }
                out.push('>');
                out
            }

            Type::Map(key, value) => self.format_binary_type(
                surface.type_surface(TypeBindingKind::Collection(CollectionKind::Map)),
                *key,
                *value,
                names,
                surface,
            ),

            Type::Ledger(key, value) => self.format_binary_type(
                surface.type_surface(TypeBindingKind::Collection(CollectionKind::Ledger)),
                *key,
                *value,
                names,
                surface,
            ),

            Type::Record(fields) => self.format_record_type(fields, names, surface),

            Type::Set(elem) => self.format_unary_type(
                surface.type_surface(TypeBindingKind::Collection(CollectionKind::Set)),
                *elem,
                names,
                surface,
            ),

            Type::Promise(inner) => {
                self.format_unary_type(surface.keyword(TokenKind::Fiet), *inner, names, surface)
            }

            Type::PromiseFailable(success, alternate) => format!(
                "{}<{} ⇥ {}>",
                surface.keyword(TokenKind::Fiet),
                self.type_to_faber(*success, names, surface),
                self.type_to_faber(*alternate, names, surface)
            ),

            Type::Cursor(inner) => {
                self.format_unary_type(surface.keyword(TokenKind::Fiunt), *inner, names, surface)
            }

            Type::AsyncCursor(item, alternate) => {
                if self
                    .types
                    .equals(*alternate, self.types.primitive(Primitive::Never))
                {
                    self.format_unary_type(
                        surface.keyword(TokenKind::Flumen),
                        *item,
                        names,
                        surface,
                    )
                } else {
                    format!(
                        "{}<{} ⇥ {}>",
                        surface.keyword(TokenKind::Flumen),
                        self.type_to_faber(*item, names, surface),
                        self.type_to_faber(*alternate, names, surface)
                    )
                }
            }

            Type::Tensor(elem, shape) => self.format_tensor_family_type(
                TensorFamilyKind::Tensor,
                *elem,
                *shape,
                names,
                surface,
            ),

            Type::Vector(elem, width) => self.format_tensor_family_type(
                TensorFamilyKind::Vector,
                *elem,
                *width,
                names,
                surface,
            ),

            Type::Matrix(elem, shape) => self.format_tensor_family_type(
                TensorFamilyKind::Matrix,
                *elem,
                *shape,
                names,
                surface,
            ),

            Type::Sparse(elem, shape) => self.format_tensor_family_type(
                TensorFamilyKind::Sparse,
                *elem,
                *shape,
                names,
                surface,
            ),

            Type::Atomic(elem) => self.format_unary_type(
                surface.type_surface(TypeBindingKind::TensorFamily(TensorFamilyKind::Atomic)),
                *elem,
                names,
                surface,
            ),

            Type::Complex(elem) => self.format_unary_type(
                surface.type_surface(TypeBindingKind::Complex),
                *elem,
                names,
                surface,
            ),

            Type::Range(bound, step) => {
                let head =
                    surface.type_surface(TypeBindingKind::TensorFamily(TensorFamilyKind::Range));
                match self.types.get_index(*step) {
                    // Step 1 is the canonical silence: both a bare interval
                    // and an explicit `1` re-emit as `intervallum<T>`.
                    IndexExpr::Literal(value) if *value != 1 => format!(
                        "{}<{}, {}>",
                        head,
                        self.type_to_faber(*bound, names, surface),
                        value
                    ),
                    // Resolution admits positive literal steps only, so the remaining valid
                    // case is the default 1. Hand-built nonliteral steps are also omitted here.
                    _ => self.format_unary_type(head, *bound, names, surface),
                }
            }

            // Bare width marker (`u8`, `i128`, `f32`, `d64`, `inf`) or localized
            // `signed[W]`/`unsigned[W]` for non-shorthand widths: valid in every
            // locale and every type position.
            Type::SizedNumeric(prim, width) => match prim {
                Primitive::Int => Self::int_width_to_faber(*width, surface),
                Primitive::Float => width
                    .faber_spelling(
                        surface.type_surface(TypeBindingKind::Primitive(Primitive::Float)),
                    )
                    .into_owned(),
                _ => surface
                    .type_surface(TypeBindingKind::Primitive(Primitive::Unknown))
                    .to_owned(),
            },

            Type::ModularWord(width) => format!(
                "{}<{}>",
                surface.contextual_keyword(radix_lexer::KeywordId::Modulus),
                Self::int_width_to_faber(*width, surface)
            ),

            // A bare shorthand marker (`b8`..`b512`) or localized parameterized `bits[W]`.
            Type::Bits(width) => {
                if let Some(short) = width.shorthand_marker() {
                    short.to_owned()
                } else {
                    format!(
                        "{}[{}]",
                        surface.type_surface(TypeBindingKind::ParamBits),
                        width.bits()
                    )
                }
            }

            Type::SaturatingWord(width) => format!(
                "{}<{}>",
                surface.type_surface(TypeBindingKind::SaturatingWord),
                Self::int_width_to_faber(*width, surface)
            ),

            Type::RangedInt {
                policy,
                width,
                lo,
                hi,
            } => Self::ranged_int_to_faber(*policy, *width, *lo, *hi, surface),

            Type::RangedFloat {
                policy,
                width,
                lo,
                hi,
                hi_inclusive,
            } => Self::ranged_float_to_faber(*policy, *width, *lo, *hi, *hi_inclusive, surface),

            Type::WitnessRangedInt {
                policy,
                width,
                lo,
                hi,
            } => {
                let range = format!(
                    "{} … {}",
                    self.format_figura_term(*lo, surface),
                    self.format_figura_term(*hi, surface)
                );
                Self::policy_type_to_faber(*policy, *width, Some(&range), surface)
            }

            Type::PolicyFloat(policy, width) => format!(
                "{}<{}>",
                surface.type_surface(policy_word_binding(*policy)),
                width.faber_spelling(
                    surface.type_surface(TypeBindingKind::Primitive(Primitive::Float))
                )
            ),

            Type::Option(inner) => {
                let inner = self.type_to_faber(self.flatten_option(*inner), names, surface);
                // Nullable type: both members are type positions, so the null
                // constituent uses the null *type* surface (en `none`,
                // la `nihil`), never the value literal.
                format!(
                    "{inner} ∪ {}",
                    surface.type_surface(TypeBindingKind::Primitive(Primitive::None))
                )
            }

            Type::Ref(mutability, inner) => {
                let prefix = match mutability {
                    SemanticMutability::Immutable => surface.keyword(radix_lexer::TokenKind::De),
                    SemanticMutability::Mutable => surface.keyword(radix_lexer::TokenKind::In),
                    SemanticMutability::Own => surface.keyword(radix_lexer::TokenKind::Own),
                    SemanticMutability::Copy => surface.keyword(radix_lexer::TokenKind::Copy),
                };
                format!("{} {}", prefix, self.type_to_faber(*inner, names, surface))
            }

            Type::Struct(def_id) if let Some(frame) = self.builtin_frame_family(*def_id, names) => {
                surface
                    .type_surface(TypeBindingKind::Frame(frame))
                    .to_owned()
            }
            Type::Struct(def_id) if self.builtin_erratum_carrier(*def_id, names).is_some() => {
                surface.type_surface(TypeBindingKind::Erratum).to_owned()
            }
            Type::Enum(def_id) if let Some(binding) = self.builtin_fault_family(*def_id, names) => {
                surface.type_surface(binding).to_owned()
            }
            Type::Struct(def_id) if self.module_defs.is_variant(*def_id) => {
                self.resolve_variant_spelling_for(*def_id, false, names, surface)
            }
            Type::Struct(def_id) | Type::Enum(def_id) | Type::Interface(def_id) => self
                .imported
                .types
                .get(&type_id)
                .cloned()
                .unwrap_or_else(|| self.name_for_def(*def_id, names)),

            Type::Alias(def_id, resolved) => names.get(def_id).map_or_else(
                || self.type_to_faber(*resolved, names, surface),
                |sym| self.symbol_to_string(*sym),
            ),

            Type::Func(sig) => {
                let params: Vec<String> = sig
                    .params
                    .iter()
                    .map(|p| {
                        let ty = self.type_to_faber(p.ty, names, surface);
                        // A type-position marker already rides the param type
                        // (`de T` / `in T`); synthesize that marker only when
                        // an imported signature carries the mode separately.
                        let type_carries_mode = matches!(self.types.get(p.ty), Type::Ref(..));
                        match p.mode {
                            SemanticParamMode::Ref if !type_carries_mode => {
                                format!("{} {}", surface.keyword(radix_lexer::TokenKind::De), ty)
                            }
                            SemanticParamMode::MutRef if !type_carries_mode => {
                                format!("{} {}", surface.keyword(radix_lexer::TokenKind::In), ty)
                            }
                            SemanticParamMode::Move => {
                                format!("{} {}", surface.keyword(radix_lexer::TokenKind::Own), ty)
                            }
                            _ => ty,
                        }
                    })
                    .collect();
                let ret = self.type_to_faber(sig.ret, names, surface);
                let mut signature = format!("({})", params.join(", "));
                if sig.is_readonly {
                    signature.push(' ');
                    signature.push_str(surface.keyword(TokenKind::Immutata));
                }
                if sig.is_capturing {
                    signature.push(' ');
                    signature.push_str(surface.keyword(TokenKind::Captura));
                }
                if sig.is_pure {
                    signature.push(' ');
                    signature.push_str(surface.keyword(TokenKind::Purus));
                }
                if sig.is_static {
                    signature.push(' ');
                    signature.push_str(surface.keyword(TokenKind::Generis));
                }
                if let Some(err) = sig.err {
                    let err = self.type_to_faber(err, names, surface);
                    format!("{} → {} ⇥ {}", signature, ret, err)
                } else {
                    format!("{} → {}", signature, ret)
                }
            }

            Type::Param(sym) => self.symbol_to_string(*sym),

            Type::Applied(base, args) => {
                let base_str = self.type_to_faber(*base, names, surface);
                let args_str: Vec<String> = args
                    .iter()
                    .map(|arg| match arg {
                        radix_types::AppliedArg::Type(id) => {
                            self.type_to_faber(*id, names, surface)
                        }
                        radix_types::AppliedArg::Size(id) => {
                            self.generic_size_arg_to_faber(*id, surface)
                        }
                        radix_types::AppliedArg::Policy(radix_types::GenericPolicyArg::Policy(
                            sym,
                        )) => format!(
                            "{} {}",
                            surface.keyword(TokenKind::Via),
                            self.symbol_to_string(*sym)
                        ),
                        radix_types::AppliedArg::Policy(radix_types::GenericPolicyArg::Param(
                            sym,
                        )) => format!(
                            "{} {}",
                            surface.keyword(TokenKind::Via),
                            self.symbol_to_string(*sym)
                        ),
                        radix_types::AppliedArg::Policy(radix_types::GenericPolicyArg::Infer(
                            _,
                        )) => {
                            format!("{} _", surface.keyword(TokenKind::Via))
                        }
                    })
                    .collect();
                format!("{}<{}>", base_str, args_str.join(", "))
            }

            Type::Infer(_) => "_".to_owned(),
            Type::InferUnion(_) => "∪".to_owned(),
            Type::MarkerHole { family, .. } => {
                let head = match family {
                    MarkerFamily::Wrapping => {
                        surface.contextual_keyword(radix_lexer::KeywordId::Modulus)
                    }
                    MarkerFamily::Saturating => {
                        surface.type_surface(TypeBindingKind::SaturatingWord)
                    }
                    MarkerFamily::Instant => {
                        surface.type_surface(TypeBindingKind::Primitive(Primitive::Instant))
                    }
                };
                format!("{head}<_>")
            }
            Type::Tuple(members) => {
                let members = members
                    .iter()
                    .map(|member| self.type_to_faber(*member, names, surface))
                    .collect::<Vec<_>>()
                    .join(", ");
                format!(
                    "{}<{members}>",
                    surface.contextual_keyword(radix_lexer::KeywordId::Iuncta)
                )
            }
            Type::Union(members) => self.format_union_type(members, names, surface),
            Type::Intersection(members) => members
                .iter()
                .map(|member| self.type_to_faber(*member, names, surface))
                .collect::<Vec<_>>()
                .join(" ∩ "),
            Type::Error => "<error>".to_owned(),
            Type::BoundedArray { element, capacity } => format!(
                "{}<{}, {}>",
                surface.type_surface(TypeBindingKind::Collection(CollectionKind::List)),
                self.type_to_faber(*element, names, surface),
                self.bracketed_capacity_to_faber(*capacity, surface)
            ),
            Type::RangedArray { element, min, max } => format!(
                "{}<{}, {}>",
                surface.type_surface(TypeBindingKind::Collection(CollectionKind::List)),
                self.type_to_faber(*element, names, surface),
                Self::list_range_to_faber(*min, *max)
            ),
            Type::BoundedQueue { element, capacity } => format!(
                "{}<{}, {}>",
                surface.type_surface(TypeBindingKind::Collection(CollectionKind::Queue)),
                self.type_to_faber(*element, names, surface),
                self.bracketed_capacity_to_faber(*capacity, surface)
            ),
            Type::BoundedStack { element, capacity } => format!(
                "{}<{}, {}>",
                surface.type_surface(TypeBindingKind::Collection(CollectionKind::Stack)),
                self.type_to_faber(*element, names, surface),
                self.bracketed_capacity_to_faber(*capacity, surface)
            ),
            Type::BoundedString { capacity } => {
                self.bounded_primitive_head(Primitive::String, *capacity, surface)
            }
            Type::BoundedAscii { capacity } => {
                self.bounded_primitive_head(Primitive::Ascii, *capacity, surface)
            }
            Type::BoundedBytes { capacity } => format!(
                "{}<{}, {}>",
                surface.type_surface(TypeBindingKind::Collection(CollectionKind::List)),
                BitsWidth::B8.faber_marker(),
                self.bracketed_capacity_to_faber(*capacity, surface)
            ),
            Type::Pages { count } => format!(
                "{}[{}]",
                surface.type_surface(TypeBindingKind::Pages),
                self.format_figura(*count, surface)
            ),
            Type::SymbolicFloat { sign, exp, mant } => {
                let head = surface.type_surface(TypeBindingKind::Primitive(Primitive::Float));
                let exp_s = self.format_figura(*exp, surface);
                let mant_s = self.format_figura(*mant, surface);
                if matches!(self.types.get_index(*sign), IndexExpr::Literal(1)) {
                    format!("{head}[{exp_s}, {mant_s}]")
                } else {
                    let sign_s = self.format_figura(*sign, surface);
                    format!("{head}[{sign_s}, {exp_s}, {mant_s}]")
                }
            }
            Type::SymbolicSigned { width } => {
                let head = surface.type_surface(TypeBindingKind::ParamSigned);
                let width_s = self.format_figura(*width, surface);
                format!("{head}[{width_s}]")
            }
            Type::SymbolicUnsigned { width } => {
                let head = surface.type_surface(TypeBindingKind::ParamUnsigned);
                let width_s = self.format_figura(*width, surface);
                format!("{head}[{width_s}]")
            }
            Type::SymbolicBits { width } => match self.types.get_index(*width) {
                IndexExpr::Scale { base, factor: 32 } => {
                    let head = surface.type_surface(TypeBindingKind::Words);
                    let count_s = self.format_figura(*base, surface);
                    format!("{head}[{count_s}]")
                }
                _ => {
                    let head = surface.type_surface(TypeBindingKind::ParamBits);
                    let width_s = self.format_figura(*width, surface);
                    format!("{head}[{width_s}]")
                }
            },
            Type::SymbolicDecimal { width, scale } => {
                let head = surface.type_surface(TypeBindingKind::ParamDecimal);
                let scale_s = self.format_figura(*scale, surface);
                if matches!(self.types.get_index(*width), IndexExpr::Literal(64)) {
                    format!("{head}[{scale_s}]")
                } else {
                    let width_s = self.format_figura(*width, surface);
                    format!("{head}[{width_s}, {scale_s}]")
                }
            }
            Type::Space(def_id) => self
                .imported
                .types
                .get(&type_id)
                .cloned()
                .unwrap_or_else(|| self.name_for_def_imported(*def_id, names)),
            Type::Point(space) => {
                let punctum = surface.contextual_keyword(radix_lexer::KeywordId::Punctum);
                let inner = self.format_space_ref(space, names, surface);
                format!("{punctum}<{inner}>")
            }
            Type::Field {
                domain,
                element,
                layout,
            } => {
                let head = surface.contextual_keyword(radix_lexer::KeywordId::Ager);
                let inner = self.format_space_ref(domain, names, surface);
                let element = self.type_to_faber(*element, names, surface);
                let suffix = if *layout == radix_syntax::FieldLayout::Masked {
                    format!(", {} masked", surface.keyword(TokenKind::Via))
                } else {
                    String::new()
                };
                format!("{head}<{inner}, {element}{suffix}>")
            }
        }
    }

    fn format_space_ref(
        &self,
        space: &radix_types::SpaceRef,
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl KeywordSurface,
    ) -> String {
        self.format_space_ref_prec(space, 0, names, surface)
    }

    fn format_space_ref_prec(
        &self,
        space: &radix_types::SpaceRef,
        parent_prec: u8,
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl KeywordSurface,
    ) -> String {
        match space {
            radix_types::SpaceRef::Apply { .. } => {
                self.record_type_emission_error(CodegenError::impossible(
                    "family application requires authored witness expressions",
                    vec![],
                ))
            }
            radix_types::SpaceRef::Binder { .. } => {
                self.record_type_emission_error(CodegenError::impossible(
                    "dependent space binder requires authored binder expression",
                    vec![],
                ))
            }
            radix_types::SpaceRef::Named(def_id) => self.name_for_def_imported(*def_id, names),
            radix_types::SpaceRef::Specialize { base, args } => {
                let base_s = self.format_space_ref_prec(base, 4, names, surface);
                let args_s: Vec<String> = args
                    .iter()
                    .map(|arg| match arg {
                        radix_types::AppliedArg::Type(id) => {
                            self.type_to_faber(*id, names, surface)
                        }
                        radix_types::AppliedArg::Size(id) => {
                            self.generic_size_arg_to_faber(*id, surface)
                        }
                        radix_types::AppliedArg::Policy(policy) => {
                            self.generic_policy_arg_to_faber(*policy, surface)
                        }
                    })
                    .collect();
                format!("{base_s}<{}>", args_s.join(", "))
            }
            radix_types::SpaceRef::Refine { base, .. } => {
                self.format_space_ref_prec(base, parent_prec, names, surface)
            }
            radix_types::SpaceRef::Mapping { domain, codomain } => {
                let l = self.format_space_ref_prec(domain, 1, names, surface);
                let r = self.format_space_ref_prec(
                    codomain,
                    u8::from(matches!(
                        codomain.as_ref(),
                        radix_types::SpaceRef::Relation { .. }
                    )),
                    names,
                    surface,
                );
                if parent_prec > 0 {
                    format!("({l} → {r})")
                } else {
                    format!("{l} → {r}")
                }
            }
            radix_types::SpaceRef::Relation { left, right } => {
                let l = self.format_space_ref_prec(left, 1, names, surface);
                let r = self.format_space_ref_prec(right, 1, names, surface);
                if parent_prec > 0 {
                    format!("({l} ↔ {r})")
                } else {
                    format!("{l} ↔ {r}")
                }
            }
            radix_types::SpaceRef::Binary { left, op, right } => {
                let my_prec = space_binop_precedence(*op);
                let l = self.format_space_ref_prec(left, my_prec, names, surface);
                let r = self.format_space_ref_prec(right, my_prec + 1, names, surface);
                let op_s = space_binop_symbol(*op);
                if my_prec < parent_prec {
                    format!("({l} {op_s} {r})")
                } else {
                    format!("{l} {op_s} {r}")
                }
            }
        }
    }

    /// Render the authored type form at `site`, or canonical spelling if that site has no entry.
    ///
    /// A missing entry is legitimate for synthesized or hand-built HIR; it is not an error or an
    /// instruction to infer an authored form. Present roots must match `type_id` by arena identity,
    /// not just semantic equivalence. `site` must be from the presentation installed for this HIR,
    /// with types, names, and symbols drawn from the generator's companion arenas.
    ///
    /// Success supplies spelling, not a proof of complete form validation. Constructors without a
    /// retained child shape may use canonical rendering; holes/error witnesses remain printable.
    /// Callers that cannot propagate errors use `render_type_at` or `record_type_emission_error` so
    /// `FaberCodegen::generate` discards the output rather than returning a partial replacement.
    ///
    /// # Errors
    ///
    /// Returns `CodegenError` with issue `authored_type_form_witness_mismatch` for a different root
    /// ID, or `malformed_authored_type_form` for an unsupported level, inconsistent named head, or
    /// argument shape rejected by the selected renderer. Nested rendering errors propagate.
    /// Unrepresentable runtime extents are recorded separately by Figura rendering.
    ///
    /// # Panics
    ///
    /// Panics on out-of-bounds arena IDs or symbols encountered during rendering, as on the
    /// canonical path. Recursive inputs must terminate.
    pub(super) fn type_to_faber_at(
        &self,
        site: &HirTypeSite,
        type_id: TypeId,
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl KeywordSurface,
    ) -> Result<String, CodegenError> {
        let Some(form) = self.presentation.authored_type_forms.get(site) else {
            return Ok(self.type_to_faber(type_id, names, surface));
        };
        // Equal-looking types can share spellings while carrying different presentation trees.
        // Require the exact reconciled root instead of applying a stale form to another type.
        if form.ty != type_id {
            return Err(CodegenError {
                message: format!(
                    "authored type form witness TypeId({}) does not match the site's type TypeId({})",
                    form.ty.0, type_id.0
                ),
                args: vec![DiagnosticArg::new(
                    "issue",
                    "authored_type_form_witness_mismatch",
                )],
            });
        }
        self.type_form_to_faber(form, names, surface)
    }

    /// Match a retained local alias against its resolved witness without accepting unrelated heads.
    fn alias_resolves_to(&self, def_id: DefId, witness: TypeId) -> bool {
        let Some(mut target) = self.module_defs.aliases.get(&def_id).copied() else {
            return false;
        };
        let mut seen = handroll::FxHashSet::default();
        loop {
            if target == witness {
                return true;
            }
            if !seen.insert(target) {
                return false;
            }
            match self.types.get(target) {
                Type::Alias(_, inner) => target = *inner,
                _ => return false,
            }
        }
    }

    /// Dispatch one authored node without replacing its spelling from the solved witness alone.
    ///
    /// Hole heads stay holes even if their witness has been solved. Named heads preserve paths and
    /// arguments; imported aliases preserve their path and reject arguments. Semantic heads select
    /// the constructor/level renderer. This trusts upstream path resolution and propagates checked
    /// child-shape failures; it does not re-resolve a retained path or check every child witness.
    fn type_form_to_faber(
        &self,
        form: &HirTypeForm,
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl KeywordSurface,
    ) -> Result<String, CodegenError> {
        match &form.head {
            HirTypeFormHead::Infer => {
                Self::expect_no_form_args(form)?;
                Ok("_".to_owned())
            }
            HirTypeFormHead::UnionHole => {
                Self::expect_no_form_args(form)?;
                Ok("∪".to_owned())
            }
            HirTypeFormHead::Named { def_id, path } => {
                self.named_form_to_faber(form, *def_id, path, names, surface)
            }
            HirTypeFormHead::ImportedAlias { path } => {
                Self::expect_no_form_args(form)?;
                Ok(self.render_imported_type_path(None, path, surface))
            }
            HirTypeFormHead::Semantic(level) => {
                self.semantic_form_to_faber(form, *level, names, surface)
            }
        }
    }

    /// Render a named head from its retained source path and authored arguments.
    ///
    /// The path's symbols must belong to this interner. Builtin frame heads are localized instead
    /// of copying their path. Arguments need not mirror an alias expansion's children.
    /// A nominal/alias witness naming a different definition, or a parameter witness with a
    /// different final path symbol, returns a malformed-form error. Other witness kinds are
    /// trusted; full instantiation equivalence and path validity belong to upstream validation.
    fn named_form_to_faber(
        &self,
        form: &HirTypeForm,
        def_id: DefId,
        path: &[Symbol],
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl KeywordSurface,
    ) -> Result<String, CodegenError> {
        match self.types.get(form.ty) {
            // A def-carrying witness that resolves elsewhere means the head
            // names an unrelated definition.
            Type::Struct(id) | Type::Enum(id) | Type::Interface(id) | Type::Alias(id, _)
                if *id != def_id && !self.alias_resolves_to(def_id, form.ty) =>
            {
                return Err(malformed_type_form(format!(
                    "named type form spells def DefId({}) but its witness resolves DefId({})",
                    def_id.0, id.0
                )));
            }
            Type::Param(symbol) if path.last() != Some(symbol) => {
                return Err(malformed_type_form(
                    "named type form spells a different generic parameter than its witness"
                        .to_owned(),
                ));
            }
            _ => {}
        }
        let head = match self.builtin_fault_family(def_id, names) {
            Some(binding) => surface.type_surface(binding).to_owned(),
            None => match self.builtin_frame_family(def_id, names) {
                Some(frame) => surface
                    .type_surface(TypeBindingKind::Frame(frame))
                    .to_owned(),
                None => self.render_imported_type_path(Some(def_id), path, surface),
            },
        };
        let mut args = self.type_form_args_to_faber(&form.args, names, surface)?;
        // Authored type forms do not yet carry a dedicated `HirTypeFormArg`
        // variant for `via` policy arguments, so restore trailing policy
        // witnesses from the canonical `Type::Applied` witness when missing.
        if let Type::Applied(_, applied_args) = self.types.get(form.ty) {
            let policy_args: Vec<String> = applied_args
                .iter()
                .filter_map(|arg| match arg {
                    radix_types::AppliedArg::Policy(
                        radix_types::GenericPolicyArg::Policy(sym)
                        | radix_types::GenericPolicyArg::Param(sym),
                    ) => Some(format!(
                        "{} {}",
                        surface.keyword(TokenKind::Via),
                        self.symbol_to_string(*sym)
                    )),
                    radix_types::AppliedArg::Policy(radix_types::GenericPolicyArg::Infer(_)) => {
                        Some(format!("{} _", surface.keyword(TokenKind::Via)))
                    }
                    radix_types::AppliedArg::Type(_) | radix_types::AppliedArg::Size(_) => None,
                })
                .collect();
            if !policy_args.is_empty() && args.len() + policy_args.len() == applied_args.len() {
                args.extend(policy_args);
            }
        }
        if args.is_empty() {
            return Ok(head);
        }
        Ok(format!("{head}<{}>", args.join(", ")))
    }

    /// Select the spelling renderer for a semantic head's retained compression level.
    ///
    /// LONG uses explicit heads and retained children where supported. SHORT uses bare widths or
    /// fused `l/t/v/m/s` prefixes, whose tokens are locale-independent. POLICY retains an explicit
    /// policy head, while the two unbounded-policy levels retain wrapping/saturating words whose
    /// semantic witness is only `inf`. Unknown levels and constructor/level combinations rejected
    /// by the selected renderer return malformed-form errors; an error witness remains `<error>`.
    fn semantic_form_to_faber(
        &self,
        form: &HirTypeForm,
        level: TypeFormLevel,
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl KeywordSurface,
    ) -> Result<String, CodegenError> {
        match level.0 {
            0 => self.semantic_long_form_to_faber(form, names, surface),
            1 => self.semantic_short_form_to_faber(form, names, surface),
            2 => self.semantic_policy_form_to_faber(form, surface),
            3 => self.semantic_inf_word_form_to_faber(form, TypeBindingKind::ModularWord, surface),
            4 => {
                self.semantic_inf_word_form_to_faber(form, TypeBindingKind::SaturatingWord, surface)
            }
            6 => self.semantic_ranged_int_width_form_to_faber(form, surface),
            8 => self.semantic_words_long_form_to_faber(form, surface),
            9 => {
                if self.format_style.is_preserve() {
                    if let Type::SizedNumeric(Primitive::Int, width) = self.types.get(form.ty) {
                        Self::expect_no_form_args(form)?;
                        if let Some(bits) = width.int_bit_width() {
                            let head = if width.is_signed_int() {
                                TypeBindingKind::ParamSigned
                            } else {
                                TypeBindingKind::ParamUnsigned
                            };
                            return Ok(format!("{}[{bits}]", surface.type_surface(head)));
                        }
                    }
                }
                self.semantic_long_form_to_faber(form, names, surface)
            }
            _ => Err(malformed_type_form(format!(
                "authored type form carries unsupported level {}",
                level.0
            ))),
        }
    }

    /// Retain `words[N]` (`verba[N]`) bracket spelling over a unified `bits[32 * N]` witness.
    fn semantic_words_long_form_to_faber(
        &self,
        form: &HirTypeForm,
        surface: &impl KeywordSurface,
    ) -> Result<String, CodegenError> {
        match self.types.get(form.ty) {
            Type::Error => Ok("<error>".to_owned()),
            Type::Bits(width) => {
                Self::expect_no_form_args(form)?;
                match width.word_count() {
                    Some(n) => Ok(format!(
                        "{}[{n}]",
                        surface.type_surface(TypeBindingKind::Words)
                    )),
                    None => Err(malformed_type_form(
                        "long words form requires a 32-bit-aligned bits witness".to_owned(),
                    )),
                }
            }
            Type::SymbolicBits { width } => {
                Self::expect_no_form_args(form)?;
                match self.types.get_index(*width) {
                    IndexExpr::Scale { base, factor: 32 } => Ok(format!(
                        "{}[{}]",
                        surface.type_surface(TypeBindingKind::Words),
                        self.format_figura(*base, surface)
                    )),
                    _ => Err(malformed_type_form(
                        "long symbolic words form requires a 32x scaled width".to_owned(),
                    )),
                }
            }
            _ => Err(malformed_type_form(
                "authored WORDS_LONG level is illegal for this constructor".to_owned(),
            )),
        }
    }

    /// Retain an explicit policy head, such as `trapping<u8>` (Latin `exactus<u8>`).
    ///
    /// Default-policy integer witnesses need the level to distinguish this from a bare marker;
    /// policy-float and ranged-integer witnesses already carry their policy. Range forms preserve
    /// authored endpoints when present. Unexpected arguments or other non-error constructors
    /// return malformed-form errors.
    fn semantic_policy_form_to_faber(
        &self,
        form: &HirTypeForm,
        surface: &impl KeywordSurface,
    ) -> Result<String, CodegenError> {
        match self.types.get(form.ty) {
            Type::Error => Ok("<error>".to_owned()),
            Type::SizedNumeric(Primitive::Int, width) => {
                let range = self.authored_range(form)?;
                Ok(Self::policy_type_to_faber(
                    radix_types::IntPolicy::Trapping,
                    *width,
                    range.as_deref(),
                    surface,
                ))
            }
            Type::WitnessRangedInt { policy, width, .. } => Ok(Self::policy_type_to_faber(
                *policy,
                *width,
                self.authored_range(form)?.as_deref(),
                surface,
            )),
            Type::PolicyFloat(policy, width) => {
                Self::expect_no_form_args(form)?;
                Ok(format!(
                    "{}<{}>",
                    surface.type_surface(policy_word_binding(*policy)),
                    width.faber_spelling(
                        surface.type_surface(TypeBindingKind::Primitive(Primitive::Float))
                    )
                ))
            }
            Type::RangedFloat {
                policy,
                width,
                lo,
                hi,
                hi_inclusive,
            } => match self.authored_range(form)? {
                Some(range) => Ok(format!(
                    "{}<{}, {}>",
                    surface.type_surface(policy_word_binding(*policy)),
                    width.faber_spelling(
                        surface.type_surface(TypeBindingKind::Primitive(Primitive::Float))
                    ),
                    range
                )),
                None => Ok(Self::ranged_float_to_faber(
                    *policy,
                    *width,
                    *lo,
                    *hi,
                    *hi_inclusive,
                    surface,
                )),
            },
            Type::RangedInt {
                policy,
                width,
                lo,
                hi,
            } => match self.authored_range(form)? {
                Some(range) => Ok(Self::policy_type_to_faber(
                    *policy,
                    *width,
                    Some(&range),
                    surface,
                )),
                None => Ok(Self::ranged_int_to_faber(
                    *policy, *width, *lo, *hi, surface,
                )),
            },
            _ => Err(malformed_type_form(
                "authored POLICY level is illegal for this constructor".to_owned(),
            )),
        }
    }

    /// Retain `wrapping<int, lo ‥ hi>`, `saturating<int, lo ‥ hi>`, and `trapping<int, lo ‥ hi>`
    /// where the author spelled `int` / `numerus` as the range width rather than `i64`.
    fn semantic_ranged_int_width_form_to_faber(
        &self,
        form: &HirTypeForm,
        surface: &impl KeywordSurface,
    ) -> Result<String, CodegenError> {
        let marker = surface.type_surface(TypeBindingKind::ParamSigned);
        match self.types.get(form.ty) {
            Type::Error => Ok("<error>".to_owned()),
            Type::SizedNumeric(Primitive::Int, radix_types::NumericWidth::I64) => {
                let range = self.authored_range(form)?;
                Ok(Self::policy_type_to_faber_marker(
                    radix_types::IntPolicy::Trapping,
                    marker,
                    range.as_deref(),
                    surface,
                ))
            }
            Type::ModularWord(radix_types::NumericWidth::I64) => {
                let range = self.authored_range(form)?;
                Ok(Self::policy_type_to_faber_marker(
                    radix_types::IntPolicy::Wrapping,
                    marker,
                    range.as_deref(),
                    surface,
                ))
            }
            Type::SaturatingWord(radix_types::NumericWidth::I64) => {
                let range = self.authored_range(form)?;
                Ok(Self::policy_type_to_faber_marker(
                    radix_types::IntPolicy::Saturating,
                    marker,
                    range.as_deref(),
                    surface,
                ))
            }
            Type::RangedInt {
                policy,
                width: radix_types::NumericWidth::I64,
                lo,
                hi,
            } => {
                let range = self
                    .authored_range(form)?
                    .unwrap_or_else(|| Self::ranged_int_range_to_faber(*lo, *hi));
                Ok(Self::policy_type_to_faber_marker(
                    *policy,
                    marker,
                    Some(&range),
                    surface,
                ))
            }
            Type::WitnessRangedInt {
                policy,
                width: radix_types::NumericWidth::I64,
                ..
            } => {
                let range = self.authored_range(form)?;
                Ok(Self::policy_type_to_faber_marker(
                    *policy,
                    marker,
                    range.as_deref(),
                    surface,
                ))
            }
            _ => Err(malformed_type_form(
                "authored ranged-int-width level is illegal for this constructor".to_owned(),
            )),
        }
    }

    /// Retain `wrapping<inf>` or `saturating<inf>` over an unbounded integer witness.
    ///
    /// The witness is bare `inf` because wrapping/clamping adds no bound; only the authored level
    /// remembers the word. `word` must select the modular or saturating binding. Other bindings,
    /// bounded/non-integer witnesses, and unexpected range arguments return malformed-form errors;
    /// an error witness remains printable without further checks.
    fn semantic_inf_word_form_to_faber(
        &self,
        form: &HirTypeForm,
        word: TypeBindingKind,
        surface: &impl KeywordSurface,
    ) -> Result<String, CodegenError> {
        match self.types.get(form.ty) {
            Type::Error => Ok("<error>".to_owned()),
            Type::SizedNumeric(Primitive::Int, width) if width.is_unbounded() => {
                let range = self.authored_range(form)?;
                let policy = match word {
                    TypeBindingKind::ModularWord => radix_types::IntPolicy::Wrapping,
                    TypeBindingKind::SaturatingWord => radix_types::IntPolicy::Saturating,
                    _ => {
                        return Err(malformed_type_form(
                            "invalid unbounded policy word".to_owned(),
                        ));
                    }
                };
                Ok(Self::policy_type_to_faber(
                    policy,
                    *width,
                    range.as_deref(),
                    surface,
                ))
            }
            _ => Err(malformed_type_form(
                "authored wrapping/saturating-inf level is illegal for this constructor".to_owned(),
            )),
        }
    }

    /// Render bare width markers and fused `l/t/v/m/s` roots without localizing their tokens.
    ///
    /// Scalar widths reject arguments. Fused roots require a SHORT sized-numeric child (or
    /// raw-bits child for lists); tensor roots also require a retained size whose rendered
    /// spelling matches the witness shape.
    /// Vector, matrix, and sparse shapes come only from the witness. Unsupported constructors or
    /// checked shape/arity mismatches return malformed-form errors; error witnesses stay `<error>`.
    fn semantic_short_form_to_faber(
        &self,
        form: &HirTypeForm,
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl KeywordSurface,
    ) -> Result<String, CodegenError> {
        // Canonical and Common modes expand fused container and complex sugar
        // (`tf32[4, 2]` → `tensor<f32, [4, 2]>`, `lb8` → `lista<b8>`,
        // `cf32` → `complexus<f32>`) while keeping scalar width markers
        // (`f32`, `i32`, `u8`, `b8`, `d64`) short.
        if matches!(
            self.format_style,
            FormatStyle::Canonical | FormatStyle::Common
        ) && matches!(
            self.types.get(form.ty),
            Type::Array(_)
                | Type::Complex(_)
                | Type::Tensor(_, _)
                | Type::Vector(_, _)
                | Type::Matrix(_, _)
                | Type::Sparse(_, _)
        ) {
            return Ok(self.type_to_faber(form.ty, names, surface));
        }
        match self.types.get(form.ty) {
            // Lowering's fail-closed bail-out keeps the authored level over an
            // Error witness; render it like the canonical path.
            Type::Error => Ok("<error>".to_owned()),
            Type::SizedNumeric(prim, width) => {
                Self::expect_no_form_args(form)?;
                Ok(match prim {
                    Primitive::Float => width
                        .faber_spelling(
                            surface.type_surface(TypeBindingKind::Primitive(Primitive::Float)),
                        )
                        .into_owned(),
                    _ => Self::int_width_to_faber(*width, surface),
                })
            }
            // Bits shorthand markers (`b8`..`b512`) are bare, locale-neutral tokens;
            // other `bits[W]` widths use the localized `bits` type head.
            Type::Bits(width) => {
                Self::expect_no_form_args(form)?;
                Ok(if let Some(short) = width.shorthand_marker() {
                    short.to_owned()
                } else {
                    format!(
                        "{}[{}]",
                        surface.type_surface(TypeBindingKind::ParamBits),
                        width.bits()
                    )
                })
            }
            Type::Array(_) => Ok(format!("l{}", self.fused_width_marker(form)?)),
            Type::Complex(_) => Ok(format!("c{}", self.fused_width_marker(form)?)),
            Type::Tensor(_, shape) => match form.args.as_slice() {
                [HirTypeFormArg::Type(child), HirTypeFormArg::Size(index)]
                    if self.same_figura(*index, *shape, surface) =>
                {
                    let marker = self.fused_child_marker(child)?;
                    Ok(fused_with_shape(
                        "t",
                        &marker,
                        &self.format_figura(*shape, surface),
                    ))
                }
                _ => Err(malformed_type_form(
                    "fused tensor root requires one width child and one size argument matching its witness"
                        .to_owned(),
                )),
            },
            // Vector/matrix/sparsa lowering records the element child only;
            // the figura rides the witness.
            Type::Vector(_, width) => {
                let marker = self.fused_width_marker(form)?;
                Ok(fused_with_shape(
                    "v",
                    &marker,
                    &self.format_figura(*width, surface),
                ))
            }
            Type::Matrix(_, shape) => {
                let marker = self.fused_width_marker(form)?;
                Ok(fused_with_shape(
                    "m",
                    &marker,
                    &self.format_figura(*shape, surface),
                ))
            }
            Type::Sparse(_, shape) => {
                let marker = self.fused_width_marker(form)?;
                Ok(fused_with_shape(
                    "s",
                    &marker,
                    &self.format_figura(*shape, surface),
                ))
            }
            _ => Err(malformed_type_form(
                "authored SHORT level is illegal for this constructor".to_owned(),
            )),
        }
    }

    /// Render the long semantic form, preserving authored children where their shape is retained.
    ///
    /// Explicit heads use the target surface; bare numeric/bit markers remain locale-independent.
    /// Labeled record/tuple children and authored ranges preserve order and spelling. Witness-only
    /// constructors such as union forms use canonical emission. Some branches tolerate
    /// absent or unusual children for normalized/legacy forms; only the shapes checked by each
    /// branch produce malformed-form errors.
    fn semantic_long_form_to_faber(
        &self,
        form: &HirTypeForm,
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl KeywordSurface,
    ) -> Result<String, CodegenError> {
        if self.format_style.is_compact()
            && !form
                .args
                .iter()
                .any(|arg| matches!(arg, HirTypeFormArg::Range(_)))
            && form.args.iter().all(|arg| match arg {
                HirTypeFormArg::Type(child) => {
                    matches!(child.head, HirTypeFormHead::Semantic(_))
                }
                _ => true,
            })
            && let Some(compact) = self.try_compact_fused_type(form.ty, surface)
        {
            return Ok(compact);
        }
        let ty = self.types.get(form.ty);
        match ty {
            Type::Rational => {
                Self::expect_no_form_args(form)?;
                Ok(surface.type_surface(TypeBindingKind::Rational).to_owned())
            }
            Type::Error => Ok("<error>".to_owned()),
            // A list length range keeps its authored spelling:
            // the glyph, the bounds as written and the `size` marker. The
            // resolved witness may be any list shape (`size 0 … 8` is a bounded
            // list, `size 0 … ∞` the plain one), so the authored range wins.
            Type::Array(_)
            | Type::BoundedArray { .. }
            | Type::BoundedBytes { .. }
            | Type::RangedArray { .. }
                if form
                    .args
                    .iter()
                    .any(|arg| matches!(arg, HirTypeFormArg::Range(_))) =>
            {
                let [HirTypeFormArg::Type(child), HirTypeFormArg::Range(range)] =
                    form.args.as_slice()
                else {
                    return Err(malformed_type_form(
                        "a list size range form requires an element and one range".to_owned(),
                    ));
                };
                Ok(format!(
                    "{}<{}, [{}]>",
                    surface.type_surface(TypeBindingKind::Collection(CollectionKind::List)),
                    self.type_form_to_faber(child, names, surface)?,
                    self.range_argument_to_faber(range)
                ))
            }
            Type::Primitive(Primitive::Bytes) => {
                Self::expect_no_form_args(form)?;
                Ok(format!(
                    "{}<{}>",
                    surface.type_surface(TypeBindingKind::Collection(CollectionKind::List)),
                    BitsWidth::B8.faber_marker()
                ))
            }
            Type::Primitive(Primitive::Int | Primitive::Signed) => {
                Self::expect_no_form_args(form)?;
                Ok(surface
                    .type_surface(TypeBindingKind::ParamSigned)
                    .to_owned())
            }
            Type::Primitive(Primitive::Unsigned) => {
                Self::expect_no_form_args(form)?;
                Ok(surface
                    .type_surface(TypeBindingKind::ParamUnsigned)
                    .to_owned())
            }
            Type::Primitive(Primitive::Decimal) => {
                Self::expect_no_form_args(form)?;
                Ok(surface
                    .type_surface(TypeBindingKind::ParamDecimal)
                    .to_owned())
            }
            Type::Primitive(prim) => {
                Self::expect_no_form_args(form)?;
                Ok(surface
                    .type_surface(TypeBindingKind::Primitive(*prim))
                    .to_owned())
            }
            Type::TensorEdgePolicy(policy) => {
                Self::expect_no_form_args(form)?;
                Ok(surface
                    .type_surface(TypeBindingKind::TensorEdgePolicy(*policy))
                    .to_owned())
            }
            Type::SizedNumeric(prim, width) => {
                Self::expect_no_form_args(form)?;
                match prim {
                    Primitive::Int => Ok(Self::int_width_to_faber(*width, surface)),
                    Primitive::Float => Ok(width
                        .faber_spelling(
                            surface.type_surface(TypeBindingKind::Primitive(Primitive::Float)),
                        )
                        .into_owned()),
                    _ => Err(malformed_type_form(
                        "sized numeric witness carries an unsupported primitive family".to_owned(),
                    )),
                }
            }
            Type::SymbolicFloat { sign, exp, mant } => {
                Self::expect_no_form_args(form)?;
                let head = surface.type_surface(TypeBindingKind::Primitive(Primitive::Float));
                let exp_s = self.format_figura(*exp, surface);
                let mant_s = self.format_figura(*mant, surface);
                if matches!(self.types.get_index(*sign), IndexExpr::Literal(1)) {
                    Ok(format!("{head}[{exp_s}, {mant_s}]"))
                } else {
                    let sign_s = self.format_figura(*sign, surface);
                    Ok(format!("{head}[{sign_s}, {exp_s}, {mant_s}]"))
                }
            }
            Type::SymbolicSigned { width } => {
                Self::expect_no_form_args(form)?;
                let head = surface.type_surface(TypeBindingKind::ParamSigned);
                let width_s = self.format_figura(*width, surface);
                Ok(format!("{head}[{width_s}]"))
            }
            Type::SymbolicUnsigned { width } => {
                Self::expect_no_form_args(form)?;
                let head = surface.type_surface(TypeBindingKind::ParamUnsigned);
                let width_s = self.format_figura(*width, surface);
                Ok(format!("{head}[{width_s}]"))
            }
            Type::SymbolicBits { width } => {
                Self::expect_no_form_args(form)?;
                let head = surface.type_surface(TypeBindingKind::ParamBits);
                let width_s = self.format_figura(*width, surface);
                Ok(format!("{head}[{width_s}]"))
            }
            Type::SymbolicDecimal { width, scale } => {
                Self::expect_no_form_args(form)?;
                let head = surface.type_surface(TypeBindingKind::ParamDecimal);
                let scale_s = self.format_figura(*scale, surface);
                if matches!(self.types.get_index(*width), IndexExpr::Literal(64)) {
                    Ok(format!("{head}[{scale_s}]"))
                } else {
                    let width_s = self.format_figura(*width, surface);
                    Ok(format!("{head}[{width_s}, {scale_s}]"))
                }
            }
            Type::SizedInstant(precision) => {
                Self::expect_no_form_args(form)?;
                Ok(format!(
                    "{}<{}>",
                    surface.type_surface(TypeBindingKind::Primitive(Primitive::Instant)),
                    precision.faber_marker()
                ))
            }
            Type::Bits(width) => {
                Self::expect_no_form_args(form)?;
                Ok(format!(
                    "{}[{}]",
                    surface.type_surface(TypeBindingKind::ParamBits),
                    width.bits()
                ))
            }
            Type::Pages { count } => {
                Self::expect_no_form_args(form)?;
                Ok(format!(
                    "{}[{}]",
                    surface.type_surface(TypeBindingKind::Pages),
                    self.format_figura(*count, surface)
                ))
            }
            Type::ModularWord(width) => {
                let range = self.authored_range(form)?;
                Ok(Self::policy_type_to_faber(
                    radix_types::IntPolicy::Wrapping,
                    *width,
                    range.as_deref(),
                    surface,
                ))
            }
            Type::SaturatingWord(width) => {
                let range = self.authored_range(form)?;
                Ok(Self::policy_type_to_faber(
                    radix_types::IntPolicy::Saturating,
                    *width,
                    range.as_deref(),
                    surface,
                ))
            }
            Type::WitnessRangedInt { policy, width, .. } => Ok(Self::policy_type_to_faber(
                *policy,
                *width,
                self.authored_range(form)?.as_deref(),
                surface,
            )),
            Type::PolicyFloat(policy, width) => {
                Self::expect_no_form_args(form)?;
                Ok(format!(
                    "{}<{}>",
                    surface.type_surface(policy_word_binding(*policy)),
                    width.faber_spelling(
                        surface.type_surface(TypeBindingKind::Primitive(Primitive::Float))
                    )
                ))
            }
            Type::RangedFloat {
                policy,
                width,
                lo,
                hi,
                hi_inclusive,
            } => match self.authored_range(form)? {
                Some(range) => Ok(format!(
                    "{}<{}, {}>",
                    surface.type_surface(policy_word_binding(*policy)),
                    width.faber_spelling(
                        surface.type_surface(TypeBindingKind::Primitive(Primitive::Float))
                    ),
                    range
                )),
                None => Ok(Self::ranged_float_to_faber(
                    *policy,
                    *width,
                    *lo,
                    *hi,
                    *hi_inclusive,
                    surface,
                )),
            },
            Type::RangedInt {
                policy,
                width,
                lo,
                hi,
            } => match self.authored_range(form)? {
                Some(range) => Ok(Self::policy_type_to_faber(
                    *policy,
                    *width,
                    Some(&range),
                    surface,
                )),
                None => Ok(Self::ranged_int_to_faber(
                    *policy, *width, *lo, *hi, surface,
                )),
            },
            Type::BoundedString { capacity } => {
                Self::expect_no_form_args(form)?;
                Ok(self.bounded_primitive_head(Primitive::String, *capacity, surface))
            }
            Type::BoundedAscii { capacity } => {
                Self::expect_no_form_args(form)?;
                Ok(self.bounded_primitive_head(Primitive::Ascii, *capacity, surface))
            }
            Type::BoundedBytes { capacity } => {
                // A bounded byte buffer spells `list<b8, magnitudo N>`,
                // so the live authored form carries the `b8` type child; the
                // retired `bytes<N>`/`bytes<N>` word carried none. Both
                // re-emit as the list form.
                let element = if form.args.is_empty() {
                    BitsWidth::B8.faber_marker().into_owned()
                } else {
                    self.single_type_form_child(form, names, surface)?
                };
                Ok(format!(
                    "{}<{}, {}>",
                    surface.type_surface(TypeBindingKind::Collection(CollectionKind::List)),
                    element,
                    self.bracketed_capacity_to_faber(*capacity, surface)
                ))
            }
            // An authored empty-arg array form witnesses the retired
            // `bytes`/`bytes` word; it re-emits as the list form.
            Type::Array(element)
                if form.args.is_empty()
                    && matches!(self.types.get(*element), Type::Bits(BitsWidth::B8)) =>
            {
                Ok(format!(
                    "{}<{}>",
                    surface.type_surface(TypeBindingKind::Collection(CollectionKind::List)),
                    BitsWidth::B8.faber_marker()
                ))
            }
            Type::Array(_) => Ok(format!(
                "{}<{}>",
                surface.type_surface(TypeBindingKind::Collection(CollectionKind::List)),
                self.single_type_form_child(form, names, surface)?
            )),
            Type::Queue(_) => Ok(format!(
                "{}<{}>",
                surface.type_surface(TypeBindingKind::Collection(CollectionKind::Queue)),
                self.single_type_form_child(form, names, surface)?
            )),
            Type::Stack(_) => Ok(format!(
                "{}<{}>",
                surface.type_surface(TypeBindingKind::Collection(CollectionKind::Stack)),
                self.single_type_form_child(form, names, surface)?
            )),
            Type::Set(_) => Ok(format!(
                "{}<{}>",
                surface.type_surface(TypeBindingKind::Collection(CollectionKind::Set)),
                self.single_type_form_child(form, names, surface)?
            )),
            Type::Cursor(_) => Ok(format!(
                "{}<{}>",
                surface.keyword(TokenKind::Fiunt),
                self.single_type_form_child(form, names, surface)?
            )),
            Type::Promise(_) => {
                // An authored `⇥ never` has two children even though its semantic
                // promise is infallible. Preserve the success spelling only.
                let success = if form.args.len() == 2 {
                    self.exact_type_form_children(form, 2, names, surface)?[0].clone()
                } else {
                    self.single_type_form_child(form, names, surface)?
                };
                Ok(format!("{}<{}>", surface.keyword(TokenKind::Fiet), success))
            }
            Type::PromiseFailable(_, _) => {
                let members = self.exact_type_form_children(form, 2, names, surface)?;
                Ok(format!(
                    "{}<{} ⇥ {}>",
                    surface.keyword(TokenKind::Fiet),
                    members[0],
                    members[1]
                ))
            }
            Type::AsyncCursor(_, alternate) => {
                if self
                    .types
                    .equals(*alternate, self.types.primitive(Primitive::Never))
                {
                    let item = if form.args.len() == 2 {
                        self.exact_type_form_children(form, 2, names, surface)?[0].clone()
                    } else {
                        self.single_type_form_child(form, names, surface)?
                    };
                    Ok(format!("{}<{}>", surface.keyword(TokenKind::Flumen), item))
                } else {
                    let members = self.exact_type_form_children(form, 2, names, surface)?;
                    Ok(format!(
                        "{}<{} ⇥ {}>",
                        surface.keyword(TokenKind::Flumen),
                        members[0],
                        members[1]
                    ))
                }
            }
            Type::Map(_, _) => {
                // `series` (the `tabula<text, value>` synonym) lowers with
                // no form children; the synonym itself is not captured, so it
                // re-emits through the canonical path.
                if form.args.is_empty() {
                    return Ok(self.type_to_faber(form.ty, names, surface));
                }
                let members = self.exact_type_form_children(form, 2, names, surface)?;
                Ok(format!(
                    "{}<{}, {}>",
                    surface.type_surface(TypeBindingKind::Collection(CollectionKind::Map)),
                    members[0],
                    members[1]
                ))
            }
            Type::Ledger(_, _) => {
                let members = self.exact_type_form_children(form, 2, names, surface)?;
                Ok(format!(
                    "{}<{}, {}>",
                    surface.type_surface(TypeBindingKind::Collection(CollectionKind::Ledger)),
                    members[0],
                    members[1]
                ))
            }
            Type::Record(fields) => {
                // Authored children carry the label and the authored field
                // order, so a hole (`ratio<g: _, w: int>`) and an authored
                // nested spelling survive. A solved or hand-built record has
                // no complete labeled child list and re-emits canonically.
                let labeled = form.args.len() == fields.len()
                    && form.args.iter().all(
                        |arg| matches!(arg, HirTypeFormArg::Type(child) if child.label.is_some()),
                    );
                if !labeled {
                    return Ok(self.type_to_faber(form.ty, names, surface));
                }
                let rendered = self.labeled_iuncta_children(form, fields.len(), names, surface)?;
                Ok(format!(
                    "{}<{}>",
                    surface.type_surface(TypeBindingKind::Ratio),
                    rendered.join(", ")
                ))
            }
            Type::Tensor(_, shape) => {
                let (element, authored_shape) =
                    self.tensor_element_child(form, *shape, names, surface)?;
                let extent = self.format_figura(authored_shape, surface);
                Ok(format!(
                    "{}<{element}, {extent}>",
                    surface.type_surface(TypeBindingKind::TensorFamily(TensorFamilyKind::Tensor)),
                ))
            }
            Type::Vector(_, width) => {
                let elem = self.single_type_form_child(form, names, surface)?;
                Ok(self.figura_tensor_head(TensorFamilyKind::Vector, &elem, *width, surface))
            }
            Type::Matrix(_, shape) => {
                let elem = self.single_type_form_child(form, names, surface)?;
                Ok(self.figura_tensor_head(TensorFamilyKind::Matrix, &elem, *shape, surface))
            }
            Type::Sparse(_, shape) => {
                let elem = self.single_type_form_child(form, names, surface)?;
                Ok(self.figura_tensor_head(TensorFamilyKind::Sparse, &elem, *shape, surface))
            }
            Type::Atomic(_) => Ok(format!(
                "{}<{}>",
                surface.type_surface(TypeBindingKind::TensorFamily(TensorFamilyKind::Atomic)),
                self.single_type_form_child(form, names, surface)?
            )),
            Type::Complex(_) => Ok(format!(
                "{}<{}>",
                surface.type_surface(TypeBindingKind::Complex),
                self.single_type_form_child(form, names, surface)?
            )),
            Type::Range(_, step) => match form.args.as_slice() {
                [HirTypeFormArg::Type(child)]
                    if matches!(self.types.get_index(*step), IndexExpr::Literal(1)) =>
                {
                    Ok(format!(
                        "{}<{}>",
                        surface
                            .type_surface(TypeBindingKind::TensorFamily(TensorFamilyKind::Range)),
                        self.type_form_to_faber(child, names, surface)?
                    ))
                }
                [
                    HirTypeFormArg::Type(child),
                    HirTypeFormArg::Size(authored_step),
                ] if authored_step == step => Ok(format!(
                    "{}<{}, {}>",
                    surface.type_surface(TypeBindingKind::TensorFamily(TensorFamilyKind::Range)),
                    self.type_form_to_faber(child, names, surface)?,
                    self.format_figura(*step, surface)
                )),
                [HirTypeFormArg::Type(child), ..] => Ok(format!(
                    "{}<{}, {}>",
                    surface.type_surface(TypeBindingKind::TensorFamily(TensorFamilyKind::Range)),
                    self.type_form_to_faber(child, names, surface)?,
                    self.format_figura(*step, surface)
                )),
                // Prefer the witness step over inconsistent retained arguments. With no type
                // child, use the canonical path and its own step-printing rules.
                _ => Ok(self.type_to_faber(form.ty, names, surface)),
            },
            Type::BoundedArray { capacity, .. } => {
                let elem = self.single_type_form_child(form, names, surface)?;
                Ok(format!(
                    "{}<{elem}, {}>",
                    surface.type_surface(TypeBindingKind::Collection(CollectionKind::List)),
                    self.bracketed_capacity_to_faber(*capacity, surface)
                ))
            }
            Type::RangedArray { min, max, .. } => {
                let elem = self.single_type_form_child(form, names, surface)?;
                Ok(format!(
                    "{}<{elem}, {}>",
                    surface.type_surface(TypeBindingKind::Collection(CollectionKind::List)),
                    Self::list_range_to_faber(*min, *max)
                ))
            }
            Type::BoundedQueue { capacity, .. } => {
                let elem = self.single_type_form_child(form, names, surface)?;
                Ok(format!(
                    "{}<{elem}, {}>",
                    surface.type_surface(TypeBindingKind::Collection(CollectionKind::Queue)),
                    self.bracketed_capacity_to_faber(*capacity, surface)
                ))
            }
            Type::BoundedStack { capacity, .. } => {
                let elem = self.single_type_form_child(form, names, surface)?;
                Ok(format!(
                    "{}<{elem}, {}>",
                    surface.type_surface(TypeBindingKind::Collection(CollectionKind::Stack)),
                    self.bracketed_capacity_to_faber(*capacity, surface)
                ))
            }
            // The priority queue re-emits from its canonical witness: the
            // authored form does not carry a separate direction argument list.
            Type::Heap {
                capacity,
                direction,
                ..
            } => {
                if form.args.is_empty() {
                    return Ok(self.type_to_faber(form.ty, names, surface));
                }
                let elem = self.single_type_form_child(form, names, surface)?;
                let mut out = format!(
                    "{}<{elem}",
                    surface.type_surface(TypeBindingKind::Collection(CollectionKind::Heap))
                );
                if let Some(capacity) = capacity {
                    out.push_str(&format!(
                        ", {} {}",
                        surface.keyword(TokenKind::Magnitudo),
                        self.format_figura(*capacity, surface)
                    ));
                }
                if *direction != radix_types::HeapDirection::Ascending {
                    out.push_str(&format!(
                        ", {} {}",
                        surface.keyword(TokenKind::Via),
                        surface.contextual_keyword(radix_lexer::KeywordId::Descendens)
                    ));
                }
                out.push('>');
                Ok(out)
            }
            Type::Option(_) => match form.args.as_slice() {
                // Union-normalized or solved option witnesses carry no
                // authored child and delegate canonically.
                [] => Ok(self.type_to_faber(form.ty, names, surface)),
                [HirTypeFormArg::Type(child)] => {
                    // Witness reconciliation can wrap an authored alias in a
                    // semantic form when the checker flattens `Alias ∪ none`
                    // to its payload. In this option position the nested named
                    // form is the source spelling we must retain; rendering the
                    // semantic function/constructor witness would expand it.
                    let payload = match child.args.as_slice() {
                        [HirTypeFormArg::Type(authored_alias)]
                            if matches!(&child.head, HirTypeFormHead::Semantic(_))
                                && matches!(
                                    &authored_alias.head,
                                    HirTypeFormHead::Named { .. }
                                )
                                && matches!(
                                    self.types.get(authored_alias.ty),
                                    Type::Alias(_, _)
                                ) =>
                        {
                            authored_alias.as_ref()
                        }
                        _ => child.as_ref(),
                    };
                    let inner = self.type_form_to_faber(payload, names, surface)?;
                    Ok(format!(
                        "{inner} ∪ {}",
                        surface.type_surface(TypeBindingKind::Primitive(Primitive::None))
                    ))
                }
                _ => Err(malformed_type_form(
                    "option form carries unexpected children".to_owned(),
                )),
            },
            Type::Ref(mutability, _) => {
                let [HirTypeFormArg::Type(child)] = form.args.as_slice() else {
                    return Err(malformed_type_form(
                        "reference form requires exactly one type child".to_owned(),
                    ));
                };
                let prefix = match mutability {
                    SemanticMutability::Immutable => surface.keyword(radix_lexer::TokenKind::De),
                    SemanticMutability::Mutable => surface.keyword(radix_lexer::TokenKind::In),
                    SemanticMutability::Own => surface.keyword(radix_lexer::TokenKind::Own),
                    SemanticMutability::Copy => surface.keyword(radix_lexer::TokenKind::Copy),
                };
                let inner = self.type_form_to_faber(child, names, surface)?;
                Ok(format!("{prefix} {inner}"))
            }
            Type::Tuple(members) => {
                let rendered = self.labeled_iuncta_children(form, members.len(), names, surface)?;
                Ok(format!(
                    "{}<{}>",
                    surface.contextual_keyword(radix_lexer::KeywordId::Iuncta),
                    rendered.join(", ")
                ))
            }
            // A builtin frame carrier (`sermo`) keeps no type arguments in its
            // erased witness, but the author's `sermo<O, R>` rides the form:
            // print the head over the authored arguments, or the re-emit
            // would drop them.
            Type::Struct(def_id)
                if !form.args.is_empty() && self.builtin_frame_family(*def_id, names).is_some() =>
            {
                let head = self.type_to_faber(form.ty, names, surface);
                let args = self.type_form_args_to_faber(&form.args, names, surface)?;
                Ok(format!("{head}<{}>", args.join(", ")))
            }
            Type::Func(sig)
                if form.args.len() == sig.params.len() + 1 + usize::from(sig.err.is_some()) =>
            {
                let mut parts = form.args.iter().map(|arg| match arg {
                    HirTypeFormArg::Type(child) => self.type_form_to_faber(child, names, surface),
                    _ => Err(malformed_type_form(
                        "function form requires type children".to_owned(),
                    )),
                });
                let mut params = Vec::new();
                for param in &sig.params {
                    let ty = parts.next().ok_or_else(|| {
                        malformed_type_form("function parameter form missing".to_owned())
                    })??;
                    let carries_mode = matches!(self.types.get(param.ty), Type::Ref(..));
                    params.push(match param.mode {
                        SemanticParamMode::Ref if !carries_mode => {
                            format!("{} {ty}", surface.keyword(TokenKind::De))
                        }
                        SemanticParamMode::MutRef if !carries_mode => {
                            format!("{} {ty}", surface.keyword(TokenKind::In))
                        }
                        SemanticParamMode::Move => {
                            format!("{} {ty}", surface.keyword(TokenKind::Own))
                        }
                        _ => ty,
                    });
                }
                let ret = parts.next().ok_or_else(|| {
                    malformed_type_form("function return form missing".to_owned())
                })??;
                let mut signature = format!("({})", params.join(", "));
                for (enabled, keyword) in [
                    (sig.is_readonly, TokenKind::Immutata),
                    (sig.is_capturing, TokenKind::Captura),
                    (sig.is_pure, TokenKind::Purus),
                    (sig.is_static, TokenKind::Generis),
                ] {
                    if enabled {
                        signature.push(' ');
                        signature.push_str(surface.keyword(keyword));
                    }
                }
                signature.push_str(&format!(" → {ret}"));
                if let Some(err) = parts.next() {
                    signature.push_str(&format!(" ⇥ {}", err?));
                }
                Ok(signature)
            }
            Type::Point(_) => {
                let punctum = surface.contextual_keyword(radix_lexer::KeywordId::Punctum);
                match form.args.as_slice() {
                    [HirTypeFormArg::Space(space)] => {
                        let mut writer = radix_codegen_shared::CodeWriter::new();
                        self.write_space_expr(space, names, surface, &mut writer);
                        Ok(format!("{punctum}<{}>", writer.finish()))
                    }
                    [] => Ok(self.type_to_faber(form.ty, names, surface)),
                    _ => Err(malformed_type_form(
                        "point type form expects a single space argument".to_owned(),
                    )),
                }
            }
            Type::Field { layout, .. } => {
                let head = surface.contextual_keyword(radix_lexer::KeywordId::Ager);
                match form.args.as_slice() {
                    [HirTypeFormArg::Space(space), HirTypeFormArg::Type(element)]
                    | [
                        HirTypeFormArg::Space(space),
                        HirTypeFormArg::Type(element),
                        HirTypeFormArg::Policy(_),
                    ] => {
                        let mut writer = radix_codegen_shared::CodeWriter::new();
                        self.write_space_expr(space, names, surface, &mut writer);
                        let element = self.type_form_to_faber(element, names, surface)?;
                        let suffix = if form.args.len() == 3 {
                            let word = if *layout == radix_syntax::FieldLayout::Masked {
                                "masked"
                            } else {
                                "compact"
                            };
                            format!(", {} {word}", surface.keyword(TokenKind::Via))
                        } else {
                            String::new()
                        };
                        Ok(format!("{head}<{}, {element}{suffix}>", writer.finish()))
                    }
                    [] => Ok(self.type_to_faber(form.ty, names, surface)),
                    _ => Err(malformed_type_form(
                        "field type form expects a domain and element".to_owned(),
                    )),
                }
            }
            Type::Func(_)
            | Type::Union(_)
            | Type::Intersection(_)
            | Type::Param(_)
            | Type::Applied(_, _)
            | Type::Alias(_, _)
            | Type::Struct(_)
            | Type::Enum(_)
            | Type::Interface(_)
            | Type::Space(_)
            | Type::Infer(_)
            | Type::InferUnion(_)
            | Type::MarkerHole { .. } => {
                // These witness-only forms have no usable 1:1 authored child shape here
                // (parameter modes, normalized unions, solved holes, or definition identities).
                Ok(self.type_to_faber(form.ty, names, surface))
            }
        }
    }

    /// Render a size actual in a generic type-argument slot using the same marker policy as a
    /// vector width: literal/parameter terms need an explicit marker, compound terms are grouped,
    /// while holes, shapes, and already-lifted runtime extents retain their own spelling.
    pub(super) fn generic_size_arg_to_faber(
        &self,
        index: IndexId,
        surface: &impl KeywordSurface,
    ) -> String {
        self.vector_width_to_faber(index, surface)
    }

    /// Render mixed authored arguments in order, including an empty list as an empty vector.
    ///
    /// Type children recurse through their own forms; size/name/range arguments use the companion
    /// arena, interner, or retained range spelling. Nested form errors propagate without emitting a
    /// partial argument list. This does not check the named constructor's generic signature.
    fn type_form_args_to_faber(
        &self,
        args: &[HirTypeFormArg],
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl KeywordSurface,
    ) -> Result<Vec<String>, CodegenError> {
        args.iter()
            .map(|arg| match arg {
                HirTypeFormArg::Type(child) => self.type_form_to_faber(child, names, surface),
                HirTypeFormArg::Size(index) => Ok(self.generic_size_arg_to_faber(*index, surface)),
                HirTypeFormArg::Name(symbol) => Ok(self.symbol_to_string(*symbol)),
                HirTypeFormArg::Range(range) => Ok(self.range_argument_to_faber(range)),
                HirTypeFormArg::Policy(policy) => {
                    Ok(self.generic_policy_arg_to_faber(*policy, surface))
                }
                HirTypeFormArg::Space(_) => Err(malformed_type_form(
                    "space argument is only valid inside a point type form".to_owned(),
                )),
            })
            .collect()
    }

    pub(super) fn generic_policy_arg_to_faber(
        &self,
        policy: radix_types::GenericPolicyArg,
        surface: &impl KeywordSurface,
    ) -> String {
        match policy {
            radix_types::GenericPolicyArg::Policy(sym) => format!(
                "{} {}",
                surface.keyword(TokenKind::Via),
                self.symbol_to_string(sym)
            ),
            radix_types::GenericPolicyArg::Param(sym) => format!(
                "{} {}",
                surface.keyword(TokenKind::Via),
                self.symbol_to_string(sym)
            ),
            radix_types::GenericPolicyArg::Infer(_) => {
                format!("{} _", surface.keyword(TokenKind::Via))
            }
        }
    }

    /// Render one type child; reject missing children, extra arguments, and non-type arguments.
    /// Nested form errors propagate from the common exact-children renderer.
    fn single_type_form_child(
        &self,
        form: &HirTypeForm,
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl KeywordSurface,
    ) -> Result<String, CodegenError> {
        let children = self.exact_type_form_children(form, 1, names, surface)?;
        let [child] = children.as_slice() else {
            return Err(malformed_type_form(
                "form requires exactly one type child".to_owned(),
            ));
        };
        Ok(child.clone())
    }

    /// Require exactly `count` arguments, all type children, and render them in authored order.
    ///
    /// Zero accepts only an empty argument list. Shape mismatches and nested form failures return
    /// malformed-form errors; size/name/range arguments are not silently filtered out.
    fn exact_type_form_children(
        &self,
        form: &HirTypeForm,
        count: usize,
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl KeywordSurface,
    ) -> Result<Vec<String>, CodegenError> {
        let children = form
            .args
            .iter()
            .map(|arg| match arg {
                HirTypeFormArg::Type(child) => Some(child.as_ref()),
                _ => None,
            })
            .collect::<Option<Vec<_>>>()
            .filter(|children| children.len() == count);
        let Some(children) = children else {
            return Err(malformed_type_form(format!(
                "form requires exactly {count} type children, got {} arguments",
                form.args.len()
            )));
        };
        children
            .iter()
            .map(|child| self.type_form_to_faber(child, names, surface))
            .collect()
    }

    /// Return the retained label at a construction's `iuncta` element type site.
    ///
    /// Construction arguments store each element as its own root form, so its label is on that
    /// root. `None` means no form at the site or an unlabeled root; no label is inferred from the
    /// semantic tuple. A returned symbol belongs to the generator's interner. This lookup does not
    /// validate the form's witness or inspect the interner.
    pub(super) fn authored_element_label(&self, site: &HirTypeSite) -> Option<Symbol> {
        self.presentation.authored_type_forms.get(site)?.label
    }

    /// Render exactly `count` type children, prefixing labels (`iuncta<gx: int, gw: int>`).
    ///
    /// Unlabeled children stay bare and authored order is retained. Arity/kind and nested-form
    /// errors propagate; label uniqueness or correspondence to semantic record fields is not
    /// checked here. Label symbols must belong to the generator's interner.
    fn labeled_iuncta_children(
        &self,
        form: &HirTypeForm,
        count: usize,
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl KeywordSurface,
    ) -> Result<Vec<String>, CodegenError> {
        let rendered = self.exact_type_form_children(form, count, names, surface)?;
        Ok(form
            .args
            .iter()
            .zip(rendered)
            .map(|(arg, spelling)| match arg {
                HirTypeFormArg::Type(child) => match child.label {
                    Some(label) => format!("{}: {spelling}", self.symbol_to_string(label)),
                    None => spelling,
                },
                HirTypeFormArg::Size(_)
                | HirTypeFormArg::Name(_)
                | HirTypeFormArg::Range(_)
                | HirTypeFormArg::Policy(_)
                | HirTypeFormArg::Space(_) => spelling,
            })
            .collect())
    }

    /// Render a tensor's element and retained extent from its `[Type, Size]` argument pair.
    ///
    /// The size and witness `shape` must have equal Figura spellings, not necessarily equal IDs.
    /// Other argument shapes or a different spelling return a malformed-form error. This does not
    /// establish semantic equivalence of the element witness; child rendering errors propagate.
    fn tensor_element_child(
        &self,
        form: &HirTypeForm,
        shape: IndexId,
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl KeywordSurface,
    ) -> Result<(String, IndexId), CodegenError> {
        match form.args.as_slice() {
            [HirTypeFormArg::Type(child), HirTypeFormArg::Size(index)]
                if self.same_figura(*index, shape, surface) =>
            {
                Ok((self.type_form_to_faber(child, names, surface)?, *index))
            }
            _ => Err(malformed_type_form(
                "tensor form requires one type child and one size argument matching its witness"
                    .to_owned(),
            )),
        }
    }

    /// Extract the width marker for a fused short root (`lu32`).
    ///
    /// Requires exactly one type argument, then checks its SHORT head and width witness.
    /// Raw-bits witnesses are admitted for lists only.
    /// Wrong argument arity/kind or an unsuitable child returns a malformed-form error.
    fn fused_width_marker(&self, form: &HirTypeForm) -> Result<String, CodegenError> {
        let [HirTypeFormArg::Type(child)] = form.args.as_slice() else {
            return Err(malformed_type_form(format!(
                "fused short root requires exactly one type child, got {} arguments",
                form.args.len()
            )));
        };
        if matches!(self.types.get(form.ty), Type::Array(_))
            && child.head == HirTypeFormHead::Semantic(TypeFormLevel::SHORT)
            && let Type::Bits(width) = self.types.get(child.ty)
        {
            return Ok(width.faber_marker().into_owned());
        }
        self.fused_child_marker(child)
    }

    /// Extract a locale-independent width only from a SHORT sized-numeric child.
    ///
    /// Other heads or witness constructors return a malformed-form error. This checks neither the
    /// child's own arguments nor equality with the parent's element type; those facts must already
    /// be coherent in the supplied form.
    fn fused_child_marker(&self, child: &HirTypeForm) -> Result<String, CodegenError> {
        if child.head != HirTypeFormHead::Semantic(TypeFormLevel::SHORT) {
            return Err(malformed_type_form(
                "fused short root requires a SHORT width child".to_owned(),
            ));
        }
        match self.types.get(child.ty) {
            Type::SizedNumeric(_, width) => {
                width.shorthand_marker().map(str::to_owned).ok_or_else(|| {
                    malformed_type_form("fused short root requires a shorthand width".to_owned())
                })
            }
            _ => Err(malformed_type_form(
                "fused short root child must be a sized numeric width".to_owned(),
            )),
        }
    }

    /// Compare rendered extents, allowing separately interned but identically spelled shapes.
    ///
    /// This is a presentation comparison, not symbolic arithmetic or semantic type equality.
    /// Both indices must belong to this arena; Figura rendering may record a deferred error.
    fn same_figura(&self, left: IndexId, right: IndexId, surface: &impl KeywordSurface) -> bool {
        self.format_figura(left, surface) == self.format_figura(right, surface)
    }

    /// Assemble a localized tensor-family head around an already-rendered element and extent.
    /// `figura` is an index in this arena; vectors use the lane-count spelling rather than the
    /// general Figura spelling. Unsupported runtime extents can record a deferred emission error.
    fn figura_tensor_head(
        &self,
        kind: TensorFamilyKind,
        child: &str,
        figura: IndexId,
        surface: &impl KeywordSurface,
    ) -> String {
        let extent = if matches!(kind, TensorFamilyKind::Vector) {
            self.bracketed_capacity_to_faber(figura, surface)
        } else {
            self.format_figura(figura, surface)
        };
        format!(
            "{}<{child}, {extent}>",
            surface.type_surface(TypeBindingKind::TensorFamily(kind)),
        )
    }

    /// Spell a bounded primitive head with its arena-local capacity in canonical bracket form.
    /// The caller selects the primitive family; runtime capacities share Figura's error policy.
    fn bounded_primitive_head(
        &self,
        prim: Primitive,
        capacity: IndexId,
        surface: &impl KeywordSurface,
    ) -> String {
        format!(
            "{}{}",
            surface.type_surface(TypeBindingKind::Primitive(prim)),
            self.bracketed_capacity_to_faber(capacity, surface)
        )
    }

    /// Recover a retained policy range without reconstructing its resolved bounds.
    ///
    /// An empty argument list returns `None` so the caller can use its canonical witness range.
    /// Exactly one range returns its authored glyph/endpoints; any other shape is a malformed-form
    /// error. This does not evaluate names or check that endpoints match the semantic bounds.
    fn authored_range(&self, form: &HirTypeForm) -> Result<Option<String>, CodegenError> {
        match form.args.as_slice() {
            [] => Ok(None),
            [HirTypeFormArg::Range(range)] => Ok(Some(self.range_argument_to_faber(range))),
            _ => Err(malformed_type_form(
                "a ranged policy form requires exactly one range argument".to_owned(),
            )),
        }
    }

    /// Preserve a range's literal text, infinity signs, names, and inclusive/exclusive glyph.
    ///
    /// Symbols use this interner; endpoints are neither evaluated nor reordered. A lifted name is
    /// currently written with the fixed `size` word rather than consulting a keyword surface.
    fn range_argument_to_faber(&self, range: &HirRangeArgument) -> String {
        let bound_to_string = |bound: &HirRangeBound| match bound {
            HirRangeBound::Literal(value) => value.clone(),
            HirRangeBound::Unbounded { negative: true } => "-∞".to_owned(),
            HirRangeBound::Unbounded { negative: false } => "∞".to_owned(),
            HirRangeBound::Name { name, lifted } => {
                let name = self.symbol_to_string(*name);
                if *lifted {
                    format!("size {name}")
                } else {
                    name
                }
            }
            HirRangeBound::Affine {
                name,
                lifted,
                offset,
            } => {
                let name = self.symbol_to_string(*name);
                let name = if *lifted {
                    format!("size {name}")
                } else {
                    name
                };
                let sign = if *offset < 0 { "-" } else { "+" };
                format!("{name} {sign} {}", offset.unsigned_abs())
            }
        };
        let glyph = if range.inclusive { "…" } else { "‥" };
        // Keep range spacing consistent with expression positions.
        format!(
            "{} {glyph} {}",
            bound_to_string(&range.lo),
            bound_to_string(&range.hi)
        )
    }

    /// Render rounded float bounds when no authored range spelling is available.
    fn ranged_float_to_faber(
        policy: radix_types::FloatPolicy,
        width: radix_types::NumericWidth,
        lo: u64,
        hi: u64,
        hi_inclusive: bool,
        surface: &impl KeywordSurface,
    ) -> String {
        let range = radix_types::ranged_float_range_display(lo, hi, hi_inclusive);
        format!(
            "{}<{}, {range}>",
            surface.type_surface(policy_word_binding(policy)),
            width
                .faber_spelling(surface.type_surface(TypeBindingKind::Primitive(Primitive::Float)))
        )
    }

    /// Assemble a localized integer policy head with its locale-independent width marker.
    /// `None` omits the range argument; `Some` is already-rendered range text and is not validated.
    /// Render an integer width as a bare shorthand (`u8`, `i128`, `u256`, `d64`, `inf`) or
    /// localized `signed[W]`/`unsigned[W]` lazily (only consulting the surface when needed).
    fn int_width_to_faber(
        width: radix_types::NumericWidth,
        surface: &impl KeywordSurface,
    ) -> String {
        if let Some(short) = width.shorthand_marker() {
            return short.to_owned();
        }
        match width {
            radix_types::NumericWidth::DecimalBits(format) => {
                format.format_spelling(surface.type_surface(TypeBindingKind::ParamDecimal))
            }
            radix_types::NumericWidth::SignedBits(w) => format!(
                "{}[{w}]",
                surface.type_surface(TypeBindingKind::ParamSigned)
            ),
            radix_types::NumericWidth::UnsignedBits(w) => format!(
                "{}[{w}]",
                surface.type_surface(TypeBindingKind::ParamUnsigned)
            ),
            _ => width.faber_marker().into_owned(),
        }
    }

    fn policy_type_to_faber(
        policy: radix_types::IntPolicy,
        width: radix_types::NumericWidth,
        range: Option<&str>,
        surface: &impl KeywordSurface,
    ) -> String {
        let marker = Self::int_width_to_faber(width, surface);
        Self::policy_type_to_faber_marker(policy, &marker, range, surface)
    }

    /// Assemble a localized integer policy head with an explicit width marker spelling.
    fn policy_type_to_faber_marker(
        policy: radix_types::IntPolicy,
        marker: &str,
        range: Option<&str>,
        surface: &impl KeywordSurface,
    ) -> String {
        let head = match policy {
            radix_types::IntPolicy::Trapping => surface.type_surface(TypeBindingKind::TrappingWord),
            radix_types::IntPolicy::Wrapping => {
                surface.contextual_keyword(radix_lexer::KeywordId::Modulus)
            }
            radix_types::IntPolicy::Saturating => {
                surface.type_surface(TypeBindingKind::SaturatingWord)
            }
        };
        match range {
            Some(range) => format!("{head}<{marker}, {range}>"),
            None => format!("{head}<{marker}>"),
        }
    }

    fn ranged_int_range_to_faber(lo: i128, hi: i128) -> String {
        if hi < i128::from(u64::MAX) {
            format!("{lo} ‥ {}", hi + 1)
        } else {
            format!("{lo} … {hi}")
        }
    }

    /// Render inclusive semantic integer bounds when no authored range spelling is available.
    ///
    /// Bounds are assumed valid for the policy/width. Use an exclusive upper endpoint when `hi`
    /// is below `u64::MAX`, where adding one is safe and stays within that endpoint threshold;
    /// otherwise retain an inclusive upper endpoint. Authored forms bypass this normalization.
    fn ranged_int_to_faber(
        policy: radix_types::IntPolicy,
        width: radix_types::NumericWidth,
        lo: i128,
        hi: i128,
        surface: &impl KeywordSurface,
    ) -> String {
        let range = Self::ranged_int_range_to_faber(lo, hi);
        Self::policy_type_to_faber(policy, width, Some(&range), surface)
    }

    /// Render an inclusive list-length range in canonical bracket form (`[min … max]`, `[min … ∞]`).
    /// `None` means an unbounded maximum (`∞`), not an unknown bound. The caller must provide
    /// ordered bounds when `max` is present; this helper does not validate them.
    fn list_range_to_faber(min: u64, max: Option<u64>) -> String {
        match max {
            None => format!("[{min} … ∞]"),
            Some(max) => format!("[{min} … {max}]"),
        }
    }

    /// Reject arguments on a leaf form rather than silently dropping retained source structure.
    /// An empty list succeeds; any argument kind produces a malformed-form error.
    fn expect_no_form_args(form: &HirTypeForm) -> Result<(), CodegenError> {
        if form.args.is_empty() {
            Ok(())
        } else {
            Err(malformed_type_form(format!(
                "form head carries {} unexpected child arguments",
                form.args.len()
            )))
        }
    }

    /// Put a caller-selected head around one canonically rendered arena-local type.
    /// Authored child forms are deliberately not consulted on this fallback path.
    fn format_unary_type(
        &self,
        head: &str,
        inner: TypeId,
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl KeywordSurface,
    ) -> String {
        format!("{head}<{}>", self.type_to_faber(inner, names, surface))
    }

    /// Render two canonical arena-local type arguments under a caller-selected head, left first.
    /// This preserves argument roles, such as map key/value, without sorting or deduplication.
    fn format_binary_type(
        &self,
        head: &str,
        left: TypeId,
        right: TypeId,
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl KeywordSurface,
    ) -> String {
        format!(
            "{head}<{}, {}>",
            self.type_to_faber(left, names, surface),
            self.type_to_faber(right, names, surface)
        )
    }

    /// Render canonical union members in stored order, without normalization or deduplication.
    /// An empty union uses the output surface's unknown-type spelling rather than an empty string.
    fn format_union_type(
        &self,
        members: &[TypeId],
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl KeywordSurface,
    ) -> String {
        if members.is_empty() {
            return surface
                .type_surface(TypeBindingKind::Primitive(Primitive::Unknown))
                .to_owned();
        }
        members
            .iter()
            .map(|member| self.type_to_faber(*member, names, surface))
            .collect::<Vec<_>>()
            .join(" ∪ ")
    }

    /// Render a canonical structural record in label-spelling order, independent of map order.
    /// Field symbols and types must belong to this generator's arenas. An empty map produces a
    /// record head with an empty argument list; authored labels/order use the form-tree path.
    fn format_record_type(
        &self,
        fields: &handroll::FxHashMap<Symbol, TypeId>,
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl KeywordSurface,
    ) -> String {
        let entries: Vec<String> = sorted_record_fields(fields, self.interner)
            .into_iter()
            .map(|(name, ty)| {
                format!(
                    "{}: {}",
                    self.symbol_to_string(name),
                    self.type_to_faber(ty, names, surface)
                )
            })
            .collect();
        format!(
            "{}<{}>",
            surface.type_surface(TypeBindingKind::Ratio),
            entries.join(", ")
        )
    }

    /// Render a type in its shortest fused sugar spelling for `FormatStyle::Compact`,
    /// returning `None` when no valid fused shorthand exists.
    fn try_compact_fused_type(
        &self,
        type_id: TypeId,
        surface: &impl KeywordSurface,
    ) -> Option<String> {
        match self.types.get(type_id) {
            Type::Primitive(Primitive::Bytes) => Some(format!("l{}", BitsWidth::B8.faber_marker())),
            Type::Bits(width) => width.shorthand_marker().map(str::to_owned),
            Type::Array(elem) => match self.types.get(*elem) {
                Type::Bits(width) => {
                    let marker = width.shorthand_marker()?;
                    let candidate = format!("l{marker}");
                    radix_types::numeric_width::lista_sugar_width_marker(&candidate)
                        .is_some()
                        .then_some(candidate)
                }
                Type::SizedNumeric(_, width) => {
                    let marker = width.shorthand_marker()?;
                    let candidate = format!("l{marker}");
                    radix_types::numeric_width::lista_sugar_width_marker(&candidate)
                        .is_some()
                        .then_some(candidate)
                }
                _ => None,
            },
            Type::Complex(elem) => match self.types.get(*elem) {
                Type::SizedNumeric(Primitive::Float, width) => {
                    let marker = width.shorthand_marker()?;
                    let candidate = format!("c{marker}");
                    radix_types::numeric_width::complex_sugar_width_marker(&candidate)
                        .is_some()
                        .then_some(candidate)
                }
                _ => None,
            },
            Type::Tensor(elem, shape) => {
                let Type::SizedNumeric(_, width) = self.types.get(*elem) else {
                    return None;
                };
                let marker = width.shorthand_marker()?;
                let head = format!("t{marker}");
                radix_types::numeric_width::tensor_sugar_width_marker(&head)?;
                let shape_s = self.format_figura(*shape, surface);
                if shape_s == "_" || shape_s.starts_with('[') {
                    Some(fused_with_shape("t", marker, &shape_s))
                } else {
                    None
                }
            }
            Type::Vector(elem, width_idx) => {
                let Type::SizedNumeric(_, width) = self.types.get(*elem) else {
                    return None;
                };
                let marker = width.shorthand_marker()?;
                let head = format!("v{marker}");
                radix_types::numeric_width::vector_sugar_width_marker(&head)?;
                let shape_s = self.format_figura(*width_idx, surface);
                if shape_s == "_"
                    || shape_s.starts_with('[')
                    || matches!(
                        self.types.get_index(*width_idx),
                        IndexExpr::Literal(_) | IndexExpr::Param(_)
                    )
                {
                    Some(fused_with_shape("v", marker, &shape_s))
                } else {
                    None
                }
            }
            Type::Matrix(elem, shape) => {
                let Type::SizedNumeric(_, width) = self.types.get(*elem) else {
                    return None;
                };
                let marker = width.shorthand_marker()?;
                let head = format!("m{marker}");
                radix_types::numeric_width::matrix_sugar_width_marker(&head)?;
                let shape_s = self.format_figura(*shape, surface);
                if shape_s.starts_with('[') {
                    Some(fused_with_shape("m", marker, &shape_s))
                } else {
                    None
                }
            }
            Type::Sparse(elem, shape) => {
                let Type::SizedNumeric(_, width) = self.types.get(*elem) else {
                    return None;
                };
                let marker = width.shorthand_marker()?;
                let head = format!("s{marker}");
                radix_types::numeric_width::sparsa_sugar_width_marker(&head)?;
                let shape_s = self.format_figura(*shape, surface);
                if shape_s == "_" || shape_s.starts_with('[') {
                    Some(fused_with_shape("s", marker, &shape_s))
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    /// Render a canonical tensor-family head when no authored form is available for the occurrence.
    /// The head and extent markers use the supplied surface; the element is recursively canonical.
    /// Authored fused roots instead go through `type_to_faber_at`, preserving their retained level.
    fn format_tensor_family_type(
        &self,
        kind: TensorFamilyKind,
        elem: TypeId,
        figura: IndexId,
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl KeywordSurface,
    ) -> String {
        let child = self.type_to_faber(elem, names, surface);
        self.figura_tensor_head(kind, &child, figura, surface)
    }
}

/// Copy record fields in lexicographic label-spelling order, not interner allocation order.
/// Empty input yields an empty vector; every symbol must belong to `interner` or resolution panics.
/// Sorting here keeps canonical output independent of hash-map iteration and leaves authored order
/// to the separate form renderer.
fn sorted_record_fields(
    fields: &FxHashMap<Symbol, TypeId>,
    interner: &Interner,
) -> Vec<(Symbol, TypeId)> {
    let mut ordered: Vec<_> = fields.iter().map(|(&name, &ty)| (name, ty)).collect();
    ordered.sort_by(|(left, _), (right, _)| interner.resolve(*left).cmp(interner.resolve(*right)));
    ordered
}

/// Fused short spelling: the figura string is already bracketed by
/// `format_figura` (`[2, 3]`); an inference hole (authored without brackets)
/// emits the bare fused token. A single-literal figura prints unbracketed
/// from `format_figura` (lowering interns `vf32[4]`'s width as a bare
/// `Literal`), so bracket it here — the sugar grammar has no `vf324` form.
fn fused_with_shape(prefix: &str, marker: &str, shape: &str) -> String {
    if shape == "_" {
        format!("{prefix}{marker}")
    } else if shape.starts_with('[') {
        format!("{prefix}{marker}{shape}")
    } else {
        format!("{prefix}{marker}[{shape}]")
    }
}

/// Construct a malformed-form error carrying the stable `malformed_authored_type_form` issue.
/// This does not emit a diagnostic or mutate the generator; the enclosing emitter owns refusal.
fn malformed_type_form(message: String) -> CodegenError {
    CodegenError {
        message,
        args: vec![DiagnosticArg::new("issue", "malformed_authored_type_form")],
    }
}

#[cfg(test)]
#[path = "types_test.rs"]
mod tests;

#[cfg(test)]
#[path = "types_form_test.rs"]
mod form_test;

/// Type-surface binding of a policy-float cell's policy word: the same
/// `TrappingWord` / `SaturatingWord` bindings the integer cells use.
fn policy_word_binding(policy: radix_types::FloatPolicy) -> TypeBindingKind {
    match policy {
        radix_types::FloatPolicy::Trapping => TypeBindingKind::TrappingWord,
        radix_types::FloatPolicy::Saturating => TypeBindingKind::SaturatingWord,
    }
}

/// Precedence level of a binary computational space operator (tightest → loosest:
/// postfix 4 > product `×` 3 > intersection `∩` 2 > union/difference `∪`/`∖` 1).
pub(super) const fn space_binop_precedence(op: radix_syntax::SpaceBinOp) -> u8 {
    match op {
        radix_syntax::SpaceBinOp::Product => 3,
        radix_syntax::SpaceBinOp::Intersection => 2,
        radix_syntax::SpaceBinOp::Union | radix_syntax::SpaceBinOp::Difference => 1,
    }
}

/// Canonical Faber infix glyph for a binary computational space operator.
pub(super) const fn space_binop_symbol(op: radix_syntax::SpaceBinOp) -> &'static str {
    match op {
        radix_syntax::SpaceBinOp::Product => "×",
        radix_syntax::SpaceBinOp::Intersection => "∩",
        radix_syntax::SpaceBinOp::Union => "∪",
        radix_syntax::SpaceBinOp::Difference => "∖",
    }
}
