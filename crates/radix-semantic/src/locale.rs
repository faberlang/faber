//! Reader-locale pack loading, validation, compiler-identity projection, and row images.
//!
//! TOML rows bind source spellings and diagnostic templates to existing keyword,
//! type, intrinsic, and diagnostic registries; they do not introduce compiler
//! identities. This module produces owned `LocalePack` values and their derived
//! lookup tables, with no HIR, interner, or type arena to carry alongside them.
//! Product locale selection belongs to `faber` and the module driver, not to this
//! schema. Pack-aware lexing consumes `radix_lexer::KeywordPack`; semantic resolution
//! and typechecking consume type/member projections; HIR-to-Faber emission consumes
//! `KeywordSurface`. The phase coordinator lives in this crate's `analyze_with_cli`.
//!
//! Text loading validates only the supplied document. File loading additionally
//! checks local exemplar files and merges non-Latin parents before validating the
//! result. `inherits = "la"` declares fallback, without loading Latin rows. Validation
//! checks known identities, keyword-group closure, raw spelling collisions, template
//! syntax, and required LLM artifacts; it is not a complete registry-coverage check.
//! Library-member fragments use a narrower metadata/member validation boundary.
//! `LocalePackImage` carries owned rows without caches: reconstruction checks two
//! revisions but trusts row contents. The producer must validate rows before embedding
//! them, as `faber/build.rs` does with the full file loader. Decoding an image neither
//! resolves inheritance nor checks exemplar files again.
//!
//! Constructors finalize lookup caches before returning; callers must keep public
//! spelling rows unchanged and map keys consistent with binding keys to retain that
//! coherence. Validation does not repair caches. Lookup misses do not implicitly
//! accept Latin input: emit-side Latin fallback and source acceptance are distinct.
//! Templates use named placeholders, optional `{?name|prefix|suffix}` fragments,
//! and `{{` for a literal `{`; a lone `}` is literal, not a second escape form.
//!
//! Loaders return structured errors rather than emitting diagnostics or returning
//! partial packs. Path loaders read pack text and may query exemplar metadata;
//! string loading, image conversion, and rendering do no file I/O. Cache construction
//! registers synchronized process-wide suggestion memos, bounded per spelling table
//! but not in the number of tables. No path here writes files, launches processes,
//! or executes source programs.

use crate::file_interface::{InterfaceLibraryIdentity, InterfaceMemberKind};
use crate::{
    BuiltinTensorEdgePolicy, CollectionKind, Primitive, TensorFamilyKind, collection_type_specs,
    primitive_type_specs, tensor_family_type_specs,
};
use radix_diagnostics::{
    Diagnostic, DiagnosticArg, DiagnosticFix, DiagnosticId, DiagnosticPhase, Edition,
    FixApplicability, SemanticErrorKind, WarningKind,
};
use radix_intrinsics::{INTRINSICS, IntrinsicReceiver, SERMO_VIEW_METHODS, SermoViewKind};
use radix_lexer::{
    KeywordGroupSpec, KeywordSpec, TokenKind, keyword_group_specs, keyword_specs,
    keyword_spelling_for_token, keyword_token_kind, lookup_keyword_spec,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};
use unicode_normalization::{UnicodeNormalization, char::is_combining_mark};

/// Resolve a reader-written conversion policy without validating its conversion.
/// Input must already be NFKC-normalized, as for [`LocalePack::keyword_latin_key`].
#[must_use]
pub fn conversion_policy_word(
    pack: &LocalePack,
    word: &str,
) -> Option<radix_syntax::ConversionPolicy> {
    let id = lookup_keyword_spec(pack.keyword_latin_key(word)?)?.id;
    radix_syntax::ConversionPolicy::from_keyword_id(id)
}

/// Resolve a reader-written reduction policy to its HIR operator.
///
/// This only resolves the word; the caller must check slot and operand compatibility.
/// Input must already be NFKC-normalized, as for [`LocalePack::keyword_latin_key`].
#[must_use]
pub fn reduction_policy_word(pack: &LocalePack, word: &str) -> Option<radix_hir::HirReductionOp> {
    use radix_hir::HirReductionOp as Op;
    use radix_lexer::KeywordId as Key;
    let id = lookup_keyword_spec(pack.keyword_latin_key(word)?)?.id;
    Some(match id {
        Key::Summa => Op::Sum,
        Key::Factum => Op::Product,
        Key::Maxima => Op::Max,
        Key::Minima => Op::Min,
        Key::Argmaxima => Op::ArgMax,
        Key::Argminima => Op::ArgMin,
        Key::Omnia => Op::All,
        Key::Quilibet => Op::Any,
        Key::Numeratio => Op::Count,
        Key::Prima => Op::First,
        _ => return None,
    })
}

/// Resolve a reader-written sort policy; this does not validate its operand.
/// Input must already be NFKC-normalized.
#[must_use]
pub fn sort_policy_word(pack: &LocalePack, word: &str) -> Option<radix_hir::HirSortDirection> {
    use radix_hir::HirSortDirection as Direction;
    use radix_lexer::KeywordId as Key;
    let id = lookup_keyword_spec(pack.keyword_latin_key(word)?)?.id;
    Some(match id {
        Key::Ascendens => Direction::Ascending,
        Key::Descendens => Direction::Descending,
        _ => return None,
    })
}

/// A resolved concrete word for an operator `via` slot. Operand and result
/// compatibility must still be checked before replacing a symbolic HIR operator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpecializedOperatorPolicy {
    /// A reduction or scan operator.
    Reduction(radix_hir::HirReductionOp),
    /// A sort direction.
    Sort(radix_hir::HirSortDirection),
}

/// The operator slot whose policy word is being specialized.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OperatorPolicySlot {
    /// A reduction or scan operator; scan-specific restrictions are checked separately.
    ReductionOrScan,
    /// A sort direction (not a scan's independent order clause).
    Sort,
}

/// Outcome of resolving a specialization binding in a policy slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpecializedPolicyLookup<T> {
    /// A forwarded parameter or inference hole needs a later binding.
    Unresolved,
    /// The concrete word is unknown or does not name a policy for this slot.
    IncompatibleWord,
    /// The word names a policy; type and structural compatibility remain unchecked.
    Resolved(T),
}

/// Resolve a concrete policy binding in the reader's locale for the given slot.
/// A successful lookup does not establish operand, result, fallibility, or scan compatibility.
#[must_use]
pub fn specialized_operator_policy(
    pack: &LocalePack,
    interner: &radix_lexer::Interner,
    binding: radix_types::GenericPolicyArg,
    slot: OperatorPolicySlot,
) -> SpecializedPolicyLookup<SpecializedOperatorPolicy> {
    let radix_types::GenericPolicyArg::Policy(word) = binding else {
        return SpecializedPolicyLookup::Unresolved;
    };
    let word = interner.resolve(word);
    let resolved = match slot {
        OperatorPolicySlot::ReductionOrScan => {
            // Typechecking canonicalizes these four witnesses before specialization.
            reduction_policy_word(pack, word)
                .or_else(|| match radix_lexer::KeywordId::from_canonical_key(word) {
                    Some(
                        key @ (radix_lexer::KeywordId::Summa
                        | radix_lexer::KeywordId::Factum
                        | radix_lexer::KeywordId::Maxima
                        | radix_lexer::KeywordId::Minima),
                    ) => radix_hir::HirReductionOp::from_keyword_id(key),
                    _ => None,
                })
                .map(SpecializedOperatorPolicy::Reduction)
        }
        OperatorPolicySlot::Sort => {
            use radix_hir::HirSortDirection as Direction;
            use radix_lexer::KeywordId as Key;
            // Typechecking stores resolved direction witnesses as canonical keys,
            // even when the authored word came from a different reader locale.
            let direction =
                sort_policy_word(pack, word).or_else(|| match Key::from_canonical_key(word) {
                    Some(Key::Ascendens) => Some(Direction::Ascending),
                    Some(Key::Descendens) => Some(Direction::Descending),
                    _ => None,
                });
            direction.map(SpecializedOperatorPolicy::Sort)
        }
    };
    resolved.map_or(
        SpecializedPolicyLookup::IncompatibleWord,
        SpecializedPolicyLookup::Resolved,
    )
}

/// Resolve a conversion policy binding in the reader's locale. This checks only
/// the word, not its source, target, or failure-channel compatibility.
#[must_use]
pub fn specialized_conversion_policy(
    pack: &LocalePack,
    interner: &radix_lexer::Interner,
    binding: radix_types::GenericPolicyArg,
) -> SpecializedPolicyLookup<radix_syntax::ConversionPolicy> {
    let radix_types::GenericPolicyArg::Policy(word) = binding else {
        return SpecializedPolicyLookup::Unresolved;
    };
    conversion_policy_word(pack, interner.resolve(word)).map_or(
        SpecializedPolicyLookup::IncompatibleWord,
        SpecializedPolicyLookup::Resolved,
    )
}

/// Reader-pack schema version required by metadata validation.
///
/// Omitted TOML `schema_version` fields default to this value; other values
/// produce `LocalePackIssue::UnsupportedSchemaVersion` rather than migration.
/// Image reconstruction also checks this revision, independently of the row
/// layout revision in [`LOCALE_PACK_IMAGE_VERSION`].
pub const LOCALE_PACK_SCHEMA_VERSION: u32 = 2;

/// Reader spellings, member projections, diagnostic templates, and derived lookups.
///
/// TOML reader-pack constructors validate against the current registries; the
/// member-fragment constructor deliberately validates only metadata and member
/// rows. Image constructors trust previously validated rows and check revisions
/// only. `latin_locale_pack` builds a registry scaffold without loading files.
///
/// Treat `keywords`, `types`, and `intrinsics` as immutable after construction:
/// their public mutability does not refresh private caches, and validation does
/// not repair caches. Map keys must agree with each binding's `key`. Cloning
/// copies rows and caches but shares the suggestion memo for the same spelling
/// table; equality ignores memo contents.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LocalePack {
    /// Pack identity, schema version, and explicitly declared fallback policy.
    pub metadata: LocalePackMetadata,
    /// Registry keyword key to canonical reader spelling and accepted aliases.
    /// Changing rows after construction leaves keyword lookup caches stale.
    pub keywords: BTreeMap<String, KeywordBinding>,
    /// Registry type key to reader spellings and semantic family identity.
    /// Changing rows after construction leaves type lookup caches stale.
    pub types: BTreeMap<String, TypeBinding>,
    /// Scoped public library-member projections keyed by stable module identity.
    ///
    /// The value is the primary surface used for HIR/codegen projection. A
    /// canonical member may have additional explicitly declared surfaces in
    /// `library_member_surfaces` (for example, an English surface plus an
    /// identity row for a provider's existing public spelling). Use
    /// `merge_library_members_from` to keep both views aligned; direct map edits
    /// can leave the private alias/reverse-lookup table stale.
    pub library_members: BTreeMap<InterfaceLibraryIdentity, BTreeMap<LibraryMemberKey, String>>,
    /// All explicitly declared surfaces for each canonical library member.
    ///
    /// Distinct surfaces retain declaration order even if a later translated
    /// row replaces an identity row as the primary emission spelling. Repeated
    /// identical surfaces for the same key are deduplicated during projection.
    library_member_surfaces:
        BTreeMap<InterfaceLibraryIdentity, BTreeMap<LibraryMemberKey, Vec<String>>>,
    /// Canonical intrinsic registry name to reader spellings, shared across all
    /// receiver families owning that name. Emit lookup keeps an absent name
    /// unchanged; reverse lookup requires an explicit row. Mutation leaves
    /// intrinsic lookup caches stale.
    pub intrinsics: BTreeMap<String, IntrinsicBinding>,
    /// Deprecated keyword, type, and intrinsic aliases (`alias → (key, retired)`).
    pub deprecated: DeprecatedSpellings,
    /// Deprecated scoped library-member surfaces alongside active member rows.
    pub deprecated_library_members: BTreeMap<
        InterfaceLibraryIdentity,
        BTreeMap<LibraryMemberKey, Vec<DeprecatedLibraryMember>>,
    >,
    /// Stable diagnostic code to message/help templates and issue-specific rows.
    /// Missing codes are allowed and cause rendering to return `Ok(None)`.
    pub diagnostics: BTreeMap<String, DiagnosticTemplate>,
    /// Prompt and exemplar references carried for source-generation consumers.
    pub llm: LlmArtifacts,

    /// Parse-time schema defects from `[deprecated.*]` or `[[library_members]]`
    /// (such as unknown edition names or cross-edition duplicate aliases).
    /// Always empty on valid packs and reconstructed images.
    deprecated_parse_issues: Vec<LocalePackIssue>,

    // Reverse-lookup surface caches for the HIR→Faber emit direction.
    //
    // WHY: `TokenKind` carries `Float(f64)` and cannot be `Hash`/`Eq`, so the
    // keyword cache is keyed by the Latin spelling (`&'static str` from the
    // static keyword registry) — the stable identity joining a `TokenKind` to
    // a pack row. These caches are derived data, built once at construction by
    // `rebuild_surfaces`, and never hand-set.
    keyword_surfaces: HashMap<&'static str, String>,
    type_surfaces: HashMap<TypeBindingKind, String>,
    keyword_fallbacks: Vec<&'static str>,
    type_fallbacks: Vec<TypeBindingKind>,

    // Precomputed suggestion-key forms of every keyword canonical + alias.
    //
    // WHY: pack-aware lexing used to run Levenshtein over every pack spelling
    // for every ordinary identifier. Folding and length bounds are fixed at
    // construction, so the miss path can reject impossible inputs before any
    // edit-distance work.
    keyword_folded_spellings: Vec<KeywordFoldedSpelling>,
    /// Inclusive lower bound on folded input char-length that can match any
    /// spelling under the edit-distance threshold.
    suggestion_input_len_min: usize,
    /// Inclusive upper bound on folded input char-length that can match any
    /// spelling under the edit-distance threshold.
    suggestion_input_len_max: usize,
    /// Memo of [`LocalePack::keyword_suggestion`] results, shared by every pack
    /// whose folded spelling table is identical. Derived data, set by
    /// `rebuild_surfaces`.
    suggestion_memo: SuggestionMemoHandle,

    // Exact spelling → token/type kind maps, paid once at rebuild_surfaces.
    // Canonical spellings and aliases are NFKC-normalized as cache keys, not
    // rewritten in the public rows. Raw-spelling validation does not detect
    // distinct raw spellings that become equal after normalization; insertion
    // order decides which binding survives such a collision.
    // Keyword map stores the Latin registry key (TokenKind is not Eq/Hash).
    keyword_latin_key_by_spelling: HashMap<String, String>,
    type_binding_by_spelling: HashMap<String, TypeBindingKind>,

    // Intrinsic-name reverse caches for the surface → canonical direction.
    // Canonical faber_name → localized surface (emit direction; keys borrow
    // the static intrinsic registry, mirroring `keyword_surfaces`).
    intrinsic_surfaces: HashMap<&'static str, String>,
    // (receiver family, surface spelling) → canonical registry name. Family
    // scoping is required: one surface may map to different canonicals in
    // different families, and validation rejects family-local collisions.
    intrinsic_canonical_by_surface: HashMap<IntrinsicReceiver, HashMap<String, String>>,
    // (sermo view, surface spelling) → canonical view-method name. The view
    // methods share the `[intrinsics]` rows but are checked bespoke, so they
    // keep their own family-scoped reverse cache.
    sermo_view_canonical_by_surface: HashMap<SermoViewKind, HashMap<String, String>>,

    // NFKC-normalized reverse caches for `[deprecated.*]` tables, built by `rebuild_surfaces`.
    deprecated_keywords_by_spelling: HashMap<String, DeprecatedSpelling>,
    deprecated_types_by_spelling: HashMap<String, DeprecatedSpelling>,
    deprecated_intrinsics_by_surface:
        HashMap<IntrinsicReceiver, HashMap<String, DeprecatedSpelling>>,
    deprecated_sermo_views_by_surface: HashMap<SermoViewKind, HashMap<String, DeprecatedSpelling>>,
}

impl LocalePack {
    /// Build and validate only the rows in TOML text, without filesystem access.
    ///
    /// `inherits` is retained as metadata, not resolved, and exemplar paths are
    /// not checked for existence. Missing registry rows are permitted except
    /// when a partially declared keyword group requires its remaining members.
    ///
    /// # Errors
    ///
    /// Returns [`LocalePackLoadError::Toml`] for invalid TOML or incompatible
    /// schema field shapes, or [`LocalePackLoadError::Validation`] when the
    /// projected pack data fails semantic validation.
    pub fn from_toml_str(source: &str) -> Result<Self, LocalePackLoadError> {
        let document: ReaderPackToml = toml::from_str(source).map_err(LocalePackLoadError::Toml)?;
        let pack = document.into_pack();
        let issues = validate_locale_pack(&pack);
        if issues.is_empty() {
            Ok(pack)
        } else {
            Err(LocalePackLoadError::Validation(issues))
        }
    }

    /// Read a UTF-8 TOML pack, resolve inheritance, and validate the merged rows.
    ///
    /// Every document's exemplar paths are checked relative to its own file
    /// before inheritance. Non-`la` parents load recursively from sibling pack
    /// directories for `pack.toml`, or sibling `<parent>.toml` files otherwise.
    /// Child rows replace parent rows by key, not by individual alias or issue;
    /// metadata and LLM artifacts remain the child's. Latin inheritance only
    /// declares fallback and does not read or merge a Latin parent.
    ///
    /// # Errors
    ///
    /// Returns any [`LocalePackLoadError`] variant: I/O errors, TOML parse
    /// errors, inheritance cycles, missing inherited packs, or validation
    /// failures.
    pub fn from_toml_path(path: impl AsRef<Path>) -> Result<Self, LocalePackLoadError> {
        Self::from_toml_path_inner(path.as_ref(), &mut BTreeSet::new())
    }

    /// Read a UTF-8 TOML pack and its diagnostic shards, without inheritance.
    ///
    /// Directory-backed packs (`…/<id>/pack.toml`) fold in
    /// `…/<id>/diagnostics/*.toml` the same way [`Self::from_toml_path`] does,
    /// then validate only those owned rows. Parent `inherits` rows are not
    /// merged, so completeness and identical-to-en gates can see the child's
    /// own diagnostic coverage — including Wave 0 shard layouts — without the
    /// Latin parent filling gaps.
    ///
    /// # Errors
    ///
    /// Returns any [`LocalePackLoadError`] variant raised while reading,
    /// merging shards, or validating the local pack.
    pub fn from_local_toml_path(path: impl AsRef<Path>) -> Result<Self, LocalePackLoadError> {
        let path = normalize_locale_pack_path(path.as_ref());
        let pack = Self::load_local_toml_pack(&path)?;
        validate_loaded_locale_pack(pack)
    }

    /// Track the active inheritance chain, then validate each completed pack.
    ///
    /// Path canonicalization joins equivalent existing paths for cycle detection.
    /// The set is local to one top-level load, so an error discards the entire chain;
    /// only successful recursive loads need remove their active-path entry.
    fn from_toml_path_inner(
        path: &Path,
        loading: &mut BTreeSet<PathBuf>,
    ) -> Result<Self, LocalePackLoadError> {
        let path = normalize_locale_pack_path(path);
        begin_locale_pack_load(&path, loading)?;

        let pack = Self::load_local_toml_pack(&path)?;
        let pack = Self::apply_inherited_pack(&path, pack, loading)?;
        loading.remove(&path);

        validate_loaded_locale_pack(pack)
    }

    /// Deserialize and project local rows before checking their exemplar paths.
    ///
    /// Checking before inheritance preserves the declaring file as each exemplar's
    /// base directory; parent and child may use identical relative names.
    fn load_local_toml_pack(path: &Path) -> Result<Self, LocalePackLoadError> {
        let document = read_locale_pack_toml(path)?;
        let pack = document.into_pack();
        validate_local_exemplar_paths(path, &pack)?;
        Ok(pack)
    }

    /// Load a non-Latin parent recursively before applying child row overrides.
    ///
    /// The parent must independently validate before its rows can be inherited;
    /// a child cannot repair an invalid parent by replacing the offending rows.
    fn apply_inherited_pack(
        path: &Path,
        pack: LocalePack,
        loading: &mut BTreeSet<PathBuf>,
    ) -> Result<Self, LocalePackLoadError> {
        let Some(parent_id) = inherited_parent_id(&pack) else {
            return Ok(pack);
        };

        let parent_path = inherited_pack_path(path, parent_id);
        if !parent_path.is_file() {
            return Err(LocalePackLoadError::InheritedPackNotFound {
                path: path.to_path_buf(),
                parent: parent_id.to_string(),
            });
        }

        let parent = Self::from_toml_path_inner(&parent_path, loading)?;
        Ok(merge_inherited_pack(parent, pack))
    }

    /// Return the token kind bound to an exact localized keyword spelling.
    ///
    /// Supply NFKC-normalized text, as the lexer does: cached canonical/alias
    /// keys are normalized during construction, but this method does not
    /// normalize its argument. Returns `None` for an absent spelling or a
    /// contextual keyword with no token kind. Use `keyword_latin_key` to
    /// distinguish the latter. No implicit Latin spelling is accepted.
    #[must_use]
    pub fn keyword_token_kind(&self, text: &str) -> Option<TokenKind> {
        let key = self.keyword_latin_key_by_spelling.get(text)?;
        keyword_token_kind(key)
    }

    /// Resolve a surface spelling to its Latin keyword registry identity.
    ///
    /// Unlike [`Self::keyword_token_kind`], this also resolves contextual
    /// keywords whose `token_kind` is `None` (recognized by spelling in
    /// parser-owned grammar slots). Returns the Latin registry key, or `None`
    /// when the spelling is not a declared keyword in this pack. Input must
    /// already be NFKC-normalized; the result borrows this pack, not the registry.
    #[must_use]
    pub fn keyword_latin_key(&self, text: &str) -> Option<&str> {
        self.keyword_latin_key_by_spelling
            .get(text)
            .map(String::as_str)
    }

    /// Suggest an owned canonical reader keyword spelling for arbitrary text.
    ///
    /// Exact accent/width-folded matches win in registry-key/alias order, even
    /// for already accepted spellings. Otherwise one edit is the whole budget:
    /// an insertion, deletion, substitution, or adjacent transposition; ties
    /// prefer the lexicographically smaller canonical. Retired declaration
    /// keywords are never candidates, because the grammar refuses them. These
    /// are suggestions only and do not authorize source acceptance.
    ///
    /// Returns `None` for the reserved `inf` marker, for a non-exact folded
    /// input of length at most one, or when no candidate meets the threshold.
    /// Pack-level and per-spelling length bounds avoid impossible distance
    /// work. Results, including misses, are memoized by original text in a
    /// synchronized process-wide memo shared by identical spelling tables.
    #[must_use]
    pub fn keyword_suggestion(&self, text: &str) -> Option<String> {
        self.suggestion_memo
            .0
            .get_or_compute(text, || self.compute_keyword_suggestion(text))
    }

    /// Uncached [`Self::keyword_suggestion`]; the memo's reference semantics.
    fn compute_keyword_suggestion(&self, text: &str) -> Option<String> {
        // `inf` is a reserved, locale-invariant width marker (the unbounded
        // integer), one edit from the English `if`; it is never a typo.
        if text == radix_types::NumericWidth::Inf.faber_marker() {
            return None;
        }
        let folded = suggestion_key(text);

        // Phase 1: exact accent/width match against precomputed folded keys.
        if let Some(spelling) = self
            .keyword_folded_spellings
            .iter()
            .find(|spelling| spelling.folded == folded)
        {
            return Some(spelling.canonical.clone());
        }

        // Phase 2: edit-distance only when length can still hit a keyword.
        // One-character identifiers are common parameter and local names; do
        // not treat them as keyword typos just because they are one edit away
        // from short keywords like the English `fn`.
        let input_len = folded.chars().count();
        if input_len <= 1 {
            return None;
        }
        if input_len < self.suggestion_input_len_min || input_len > self.suggestion_input_len_max {
            return None;
        }

        self.keyword_folded_spellings
            .iter()
            .filter_map(|spelling| keyword_suggestion_candidate(&folded, input_len, spelling))
            .min_by(|left, right| {
                left.distance
                    .cmp(&right.distance)
                    .then_with(|| left.canonical.cmp(&right.canonical))
            })
            .map(|candidate| candidate.canonical)
    }

    /// Return the type family bound to a declared canonical or alias spelling.
    ///
    /// Supply NFKC-normalized text; only cache keys are normalized here. `None`
    /// means no declared spelling, with no implicit Latin fallback. The result
    /// is a registry family identity, not an instantiated arena `TypeId`.
    #[must_use]
    pub fn type_binding_kind(&self, text: &str) -> Option<TypeBindingKind> {
        self.type_binding_by_spelling.get(text).copied()
    }

    /// Resolve an NFKC-normalized declared type spelling to its Latin identity.
    ///
    /// Returns a static registry spelling, or `None` on the same misses as
    /// `type_binding_kind`; does not instantiate parameterized types.
    #[must_use]
    pub fn type_latin_key(&self, text: &str) -> Option<&'static str> {
        self.type_binding_kind(text).map(latin_type_surface)
    }

    /// Whether this pack explicitly permits canonical Latin fallback.
    ///
    /// True for either `inherits = "la"` or an explicit `"la"` fallback entry.
    /// This reports policy only: it neither merges Latin rows nor expands
    /// exact keyword/type lookups. The parser uses it for type-spelling policy.
    #[must_use]
    pub fn has_latin_fallback(&self) -> bool {
        self.metadata.inherits.as_deref() == Some("la")
            || self.metadata.fallback.iter().any(|id| id == "la")
    }

    /// Return the localized surface spelling for a keyword token kind.
    ///
    /// This is the emit-direction counterpart to [`Self::keyword_token_kind`]:
    /// given a `TokenKind`, resolve the reader pack's canonical surface
    /// spelling. A keyword kind with no localized row falls back visibly to the
    /// Latin spelling from the static keyword registry; a non-keyword kind has
    /// no reader surface and returns `None`.
    ///
    /// Callers that only ever pass real keyword kinds (e.g. the HIR→Faber
    /// emitter) always receive `Some`; the borrow is either into this pack's
    /// cache or the `'static` registry.
    #[must_use]
    // WHY: `TokenKind` is a small Copy enum; the by-value signature keeps the
    // reader and emitter call sites free of a borrow.
    #[allow(clippy::needless_pass_by_value)]
    pub fn keyword_surface(&self, kind: TokenKind) -> Option<&str> {
        let latin = keyword_spelling_for_token(&kind)?;
        Some(
            self.keyword_surfaces
                .get(latin)
                .map_or(latin, String::as_str),
        )
    }

    /// Return a contextual keyword's canonical reader spelling, or `latin_key`.
    ///
    /// Callers normally supply a static keyword registry key. An unrecognized
    /// key is returned unchanged; no registry-membership check is performed.
    #[must_use]
    pub fn contextual_keyword_surface(&self, latin_key: &'static str) -> &str {
        self.keyword_surfaces
            .get(latin_key)
            .map_or(latin_key, String::as_str)
    }

    /// Pack aliases for a contextual keyword identity.
    ///
    /// Returns the declared alias slice in row order, or an empty slice if the
    /// row is absent or has no aliases. The canonical spelling is not included;
    /// aliases need not exist merely because a row translates its key.
    #[must_use]
    pub fn contextual_keyword_aliases(&self, latin_key: &'static str) -> &[String] {
        self.keywords
            .get(latin_key)
            .map_or(&[], |binding| binding.aliases.as_slice())
    }

    /// Return the canonical reader spelling for any supported type family.
    ///
    /// Returns a cached declared spelling when present, otherwise the family’s
    /// Latin spelling. A missing primitive/collection/tensor registry entry
    /// defensively yields `ignotum`. This emit-side fallback does not authorize
    /// Latin source input.
    #[must_use]
    pub fn type_surface(&self, kind: TypeBindingKind) -> &str {
        self.type_surfaces
            .get(&kind)
            .map_or_else(|| latin_type_surface(kind), String::as_str)
    }

    /// Keyword registry keys absent from this pack, in registry declaration order.
    ///
    /// Includes contextual keywords. An empty slice means all keyword keys
    /// have rows; it does not establish any other section's completeness or
    /// authorize input fallback. The inventory is cached at construction.
    #[must_use]
    pub fn keyword_fallbacks(&self) -> &[&'static str] {
        &self.keyword_fallbacks
    }

    /// Missing type families in primitive, collection, tensor, word, then edge-policy order.
    ///
    /// This cached inventory omits relational, record, error, trap-result, and
    /// conversation families. An empty slice is therefore not full type coverage.
    #[must_use]
    pub fn type_fallbacks(&self) -> &[TypeBindingKind] {
        &self.type_fallbacks
    }

    /// Return the primary declared emission spelling for one library member.
    ///
    /// `identity` supplies provider/package/module scope, `owner` is `None`
    /// for a module-level member or the canonical containing type name, and
    /// `kind` distinguishes member categories. Returns `None` if that exact
    /// key is absent; this accessor does not apply canonical fallback.
    #[must_use]
    pub fn library_member_surface(
        &self,
        identity: &InterfaceLibraryIdentity,
        owner: Option<&str>,
        kind: InterfaceMemberKind,
        canonical: &str,
    ) -> Option<&str> {
        let key = LibraryMemberKey {
            owner: owner.map(str::to_owned),
            kind,
            canonical: canonical.to_owned(),
        };
        self.library_members
            .get(identity)
            .and_then(|members| members.get(&key))
            .map(String::as_str)
    }

    /// Return every explicitly declared surface for one canonical member.
    ///
    /// Uses the same exact scope as `library_member_surface`. Distinct surfaces
    /// retain TOML declaration order, which need not put the primary emission
    /// spelling first: a later translation supersedes an initial identity row
    /// for emission. Returns a new vector borrowing this pack, or an empty
    /// vector when no row exists; canonical fallback remains the caller's policy.
    #[must_use]
    pub fn library_member_surfaces(
        &self,
        identity: &InterfaceLibraryIdentity,
        owner: Option<&str>,
        kind: InterfaceMemberKind,
        canonical: &str,
    ) -> Vec<&str> {
        let key = LibraryMemberKey {
            owner: owner.map(str::to_owned),
            kind,
            canonical: canonical.to_owned(),
        };
        self.library_member_surfaces
            .get(identity)
            .and_then(|members| members.get(&key))
            .map(|surfaces| surfaces.iter().map(String::as_str).collect())
            .or_else(|| {
                self.library_members
                    .get(identity)
                    .and_then(|members| members.get(&key))
                    .map(|surface| vec![surface.as_str()])
            })
            .unwrap_or_default()
    }

    /// Whether this pack declares any member rows for `identity`.
    ///
    /// A non-`la` pack that defines an identity is total for that library:
    /// unmapped members are not installed and undeclared canonical aliases
    /// are not accepted. A pack with no rows for the identity leaves the library
    /// on the identity surface (names as written).
    #[must_use]
    pub fn defines_library_identity(&self, identity: &InterfaceLibraryIdentity) -> bool {
        self.library_members
            .get(identity)
            .is_some_and(|members| !members.is_empty())
    }

    /// Resolve an exact declared library-member spelling to its canonical name.
    ///
    /// `identity`, `owner`, and `kind` must match the original row; `None` owner
    /// means module scope. Searches all declared surfaces before primary rows,
    /// returning a borrow into this pack, or `None` without canonical fallback.
    #[must_use]
    pub fn library_member_canonical(
        &self,
        identity: &InterfaceLibraryIdentity,
        owner: Option<&str>,
        kind: InterfaceMemberKind,
        surface: &str,
    ) -> Option<&str> {
        self.library_member_surfaces
            .get(identity)
            .into_iter()
            .flat_map(|members| members.iter())
            .find_map(|(key, surfaces)| {
                (key.owner.as_deref() == owner
                    && key.kind == kind
                    && surfaces.iter().any(|candidate| candidate == surface))
                .then_some(key.canonical.as_str())
            })
            .or_else(|| {
                self.library_members
                    .get(identity)?
                    .iter()
                    .find_map(|(key, value)| {
                        (key.owner.as_deref() == owner && key.kind == kind && value == surface)
                            .then_some(key.canonical.as_str())
                    })
            })
    }

    /// Load a library-owned member fragment (`<lib>/locale/<id>/pack.toml`).
    ///
    /// Unlike [`Self::from_toml_path`], this validates only metadata and member
    /// rows. Intended input is `[pack]` plus `[[library_members]]`. Other TOML
    /// sections may deserialize but are not checked by this narrower validation.
    /// Inheritance and exemplar existence are not resolved or checked.
    ///
    /// # Errors
    ///
    /// Returns [`LocalePackLoadError`] when the file cannot be read, is not
    /// valid TOML, or fails metadata / library-member validation.
    pub fn from_library_members_path(path: impl AsRef<Path>) -> Result<Self, LocalePackLoadError> {
        let path = path.as_ref();
        let document = read_locale_pack_toml(path)?;
        let pack = document.into_pack();
        let issues = validate_library_member_pack(&pack);
        if issues.is_empty() {
            Ok(pack)
        } else {
            Err(LocalePackLoadError::Validation(issues))
        }
    }

    /// Overlay `fragment` library-member rows onto this pack.
    ///
    /// Existing consumer-pack rows for the same identity and member key are
    /// replaced, including each key's full declared alias set. Other libraries
    /// and reader-pack surfaces are left intact. No I/O or revalidation occurs;
    /// the caller must provide a suitable fragment. Cross-fragment surface
    /// collisions are not checked here.
    pub fn merge_library_members_from(&mut self, fragment: &Self) {
        for (identity, members) in &fragment.library_members {
            self.library_members
                .entry(identity.clone())
                .or_default()
                .extend(members.clone());
        }
        for (identity, members) in &fragment.library_member_surfaces {
            self.library_member_surfaces
                .entry(identity.clone())
                .or_default()
                .extend(members.clone());
        }
        for (identity, members) in &fragment.deprecated_library_members {
            self.deprecated_library_members
                .entry(identity.clone())
                .or_default()
                .extend(members.clone());
        }
    }

    /// Look up a deprecated keyword alias (NFKC-normalized) and derive its active replacement.
    #[must_use]
    pub fn deprecated_keyword(&self, text: &str) -> Option<DeprecatedSpellingMatch<'_>> {
        let entry = lookup_nfkc_deprecated(&self.deprecated_keywords_by_spelling, text)?;
        let replacement = self
            .keyword_surfaces
            .get(entry.key.as_str())
            .map_or(entry.key.as_str(), String::as_str);
        Some(DeprecatedSpellingMatch {
            alias: entry.alias.as_str(),
            key: entry.key.as_str(),
            replacement,
            retired: entry.retired,
        })
    }

    /// Look up a deprecated type alias (NFKC-normalized) and derive its active replacement.
    #[must_use]
    pub fn deprecated_type(&self, text: &str) -> Option<DeprecatedSpellingMatch<'_>> {
        let entry = lookup_nfkc_deprecated(&self.deprecated_types_by_spelling, text)?;
        let replacement = self
            .types
            .get(entry.key.as_str())
            .map(|binding| binding.canonical.as_str())
            .or_else(|| type_binding_kind_for_key(&entry.key).map(|kind| self.type_surface(kind)))
            .unwrap_or(entry.key.as_str());
        Some(DeprecatedSpellingMatch {
            alias: entry.alias.as_str(),
            key: entry.key.as_str(),
            replacement,
            retired: entry.retired,
        })
    }

    /// Look up a deprecated value-method intrinsic alias within `receiver` and derive its active replacement.
    #[must_use]
    pub fn deprecated_intrinsic(
        &self,
        receiver: IntrinsicReceiver,
        surface: &str,
    ) -> Option<DeprecatedSpellingMatch<'_>> {
        let by_surface = self.deprecated_intrinsics_by_surface.get(&receiver)?;
        let entry = lookup_nfkc_deprecated(by_surface, surface)?;
        let replacement = self.intrinsic_surface(entry.key.as_str());
        Some(DeprecatedSpellingMatch {
            alias: entry.alias.as_str(),
            key: entry.key.as_str(),
            replacement,
            retired: entry.retired,
        })
    }

    /// Look up a deprecated directional sermo view-method alias and derive its active replacement.
    #[must_use]
    pub fn deprecated_sermo_view_method(
        &self,
        view: SermoViewKind,
        surface: &str,
    ) -> Option<DeprecatedSpellingMatch<'_>> {
        let by_surface = self.deprecated_sermo_views_by_surface.get(&view)?;
        let entry = lookup_nfkc_deprecated(by_surface, surface)?;
        let replacement = self.intrinsic_surface(entry.key.as_str());
        Some(DeprecatedSpellingMatch {
            alias: entry.alias.as_str(),
            key: entry.key.as_str(),
            replacement,
            retired: entry.retired,
        })
    }

    /// Return all deprecated surface declarations for one canonical library member,
    /// deriving the active localized replacement from this pack.
    #[must_use]
    pub fn deprecated_library_member_surfaces(
        &self,
        identity: &InterfaceLibraryIdentity,
        owner: Option<&str>,
        kind: InterfaceMemberKind,
        canonical: &str,
    ) -> Vec<DeprecatedLibraryMemberMatch<'_>> {
        let key = LibraryMemberKey {
            owner: owner.map(str::to_owned),
            kind,
            canonical: canonical.to_owned(),
        };
        let Some((stored_key, entries)) = self
            .deprecated_library_members
            .get(identity)
            .and_then(|members| members.get_key_value(&key))
        else {
            return Vec::new();
        };
        let replacement = self
            .library_member_surface(identity, owner, kind, canonical)
            .unwrap_or(stored_key.canonical.as_str());
        entries
            .iter()
            .map(|entry| DeprecatedLibraryMemberMatch {
                alias: entry.surface.as_str(),
                canonical: stored_key.canonical.as_str(),
                replacement,
                retired: entry.retired,
            })
            .collect()
    }

    /// Look up a deprecated library-member surface within `(identity, owner, kind)`.
    #[must_use]
    pub fn deprecated_library_member(
        &self,
        identity: &InterfaceLibraryIdentity,
        owner: Option<&str>,
        kind: InterfaceMemberKind,
        surface: &str,
    ) -> Option<DeprecatedLibraryMemberMatch<'_>> {
        let normalized_query: Option<String> =
            (!surface.is_ascii()).then(|| surface.nfkc().collect());
        let query = normalized_query.as_deref().unwrap_or(surface);
        self.deprecated_library_members
            .get(identity)?
            .iter()
            .find_map(|(key, entries)| {
                if key.owner.as_deref() != owner || key.kind != kind {
                    return None;
                }
                let matched = entries.iter().find(|entry| {
                    if entry.surface == query {
                        true
                    } else if !entry.surface.is_ascii() {
                        entry.surface.nfkc().collect::<String>() == query
                    } else {
                        false
                    }
                })?;
                let replacement = self
                    .library_member_surface(identity, owner, kind, &key.canonical)
                    .unwrap_or(key.canonical.as_str());
                Some(DeprecatedLibraryMemberMatch {
                    alias: matched.surface.as_str(),
                    canonical: key.canonical.as_str(),
                    replacement,
                    retired: matched.retired,
                })
            })
    }

    /// Return the localized (or canonical identity) surface spelling for one
    /// intrinsic name.
    ///
    /// A canonical with no row keeps its own spelling, mirroring the Latin
    /// identity fallback used by [`Self::type_surface`]. Unknown names also
    /// pass through unchanged. No registry-membership check or input
    /// normalization is performed; this is an emission-only accessor.
    #[must_use]
    pub fn intrinsic_surface<'a>(&'a self, canonical: &'a str) -> &'a str {
        self.intrinsic_surfaces
            .get(canonical)
            .map_or(canonical, String::as_str)
    }

    /// Resolve one localized intrinsic surface spelling to its canonical
    /// registry name within a receiver family.
    ///
    /// The receiver family scopes the resolution: the same surface spelling
    /// may map to different canonicals in different families, and validation
    /// rejects two canonicals sharing one surface within a family. Returns
    /// `None` when this pack has no explicit row for the surface in that
    /// family — surface-only (identity) fallback is the caller's decision.
    #[must_use]
    pub fn intrinsic_canonical(&self, receiver: IntrinsicReceiver, surface: &str) -> Option<&str> {
        self.intrinsic_canonical_by_surface
            .get(&receiver)
            .and_then(|by_surface| by_surface.get(surface))
            .map(String::as_str)
    }

    /// Resolve one localized view-method spelling to its canonical name on a
    /// directional sermo view (`t.get()` → `accipe` on a `tuus`).
    ///
    /// Matching is exact and view-scoped, without normalization or implicit
    /// canonical fallback. `None` means there is no explicit row for that
    /// surface on the view; typechecking decides whether that miss is a
    /// wrong-locale canonical spelling. View-local collisions are not rejected
    /// by pack validation; the first registry entry wins in this reverse cache.
    #[must_use]
    pub fn sermo_view_method_canonical(&self, view: SermoViewKind, surface: &str) -> Option<&str> {
        self.sermo_view_canonical_by_surface
            .get(&view)
            .and_then(|by_surface| by_surface.get(surface))
            .map(String::as_str)
    }

    /// Sum of the cached `keyword_fallbacks` and `type_fallbacks` inventories.
    ///
    /// Zero does not prove full registry coverage: the type inventory covers
    /// only the families described by `type_fallbacks`, and other sections
    /// are not counted.
    #[must_use]
    pub fn fallback_count(&self) -> usize {
        self.keyword_fallbacks.len() + self.type_fallbacks.len()
    }

    /// Derive keyword, type, intrinsic, suggestion, and fallback caches together.
    ///
    /// Construction and inheritance call this only after finalizing their row
    /// maps so emit and parse directions see the same surfaces. This rebuilds
    /// derived data without validating it; public row mutation alone is not a
    /// supported way to update a pack's lookup behavior.
    fn rebuild_surfaces(&mut self) {
        self.keyword_surfaces = build_keyword_surfaces(&self.keywords);
        self.keyword_fallbacks = build_keyword_fallbacks(&self.keywords);
        self.type_surfaces = build_type_surfaces(&self.types);
        self.type_fallbacks = build_type_fallbacks(&self.type_surfaces);
        let (folded, len_min, len_max) = build_keyword_folded_spellings(&self.keywords);
        self.keyword_folded_spellings = folded;
        self.suggestion_input_len_min = len_min;
        self.suggestion_input_len_max = len_max;
        self.suggestion_memo = suggestion_memo_for(&self.keyword_folded_spellings);
        self.keyword_latin_key_by_spelling = build_keyword_latin_key_by_spelling(&self.keywords);
        self.type_binding_by_spelling = build_type_binding_by_spelling(&self.types);
        self.intrinsic_surfaces = build_intrinsic_surfaces(&self.intrinsics);
        self.intrinsic_canonical_by_surface =
            build_intrinsic_canonical_by_surface(&self.intrinsics);
        self.sermo_view_canonical_by_surface =
            build_sermo_view_canonical_by_surface(&self.intrinsics);
        self.deprecated_keywords_by_spelling =
            build_deprecated_spelling_map(&self.deprecated.keywords);
        self.deprecated_types_by_spelling = build_deprecated_spelling_map(&self.deprecated.types);
        self.deprecated_intrinsics_by_surface =
            build_deprecated_intrinsic_by_surface(&self.deprecated.intrinsics);
        self.deprecated_sermo_views_by_surface =
            build_deprecated_sermo_view_by_surface(&self.deprecated.intrinsics);
    }

    /// Render localized message/help text for a normalized diagnostic when this
    /// pack contains a template row for the diagnostic's flat code.
    ///
    /// `Ok(None)` means the diagnostic has no code or the pack has no row for it.
    ///
    /// Required placeholders resolve from the first named diagnostic argument,
    /// then keyword rows, type rows, then registered intrinsic spellings. The record-type
    /// placeholder `ratio` resolves through types before the annotation keyword.
    /// Optional fragments omit prefix, value, and suffix together when unresolved;
    /// an empty but present argument still counts as present. No diagnostics are
    /// emitted and the supplied diagnostic is not mutated.
    ///
    /// # Errors
    ///
    /// Returns [`DiagnosticTemplateRenderError`] if a template contains unclosed
    /// or malformed placeholders or a required placeholder value is missing. A
    /// doubled open brace `{{` is the literal-brace escape, not an error.
    pub fn render_diagnostic_text(
        &self,
        diagnostic: &Diagnostic,
    ) -> Result<Option<RenderedDiagnosticText>, DiagnosticTemplateRenderError> {
        let issue = issue_arg(&diagnostic.args);
        let flat_code = diagnostic
            .diagnostic_id()
            .map(radix_diagnostics::DiagnosticId::code)
            .or_else(|| {
                diagnostic
                    .code
                    .filter(|code| radix_diagnostics::is_flat_diagnostic_code(code))
            });
        if let Some(flat_code) = flat_code {
            // Backend refusal slugs identify uncatalogued backend capability gaps, not
            // localized diagnostic issues. Preserve the backend's specific explanation when
            // only the generic codegen envelope (`E0002`) or `_not_yet` gap (`E1765`) matched.
            if flat_code == radix_diagnostics::DiagnosticId::CodegenUnsupportedNotYet.code()
                || (flat_code
                    == radix_diagnostics::DiagnosticId::CodegenSourceReemissionFailed.code()
                    && diagnostic.phase == DiagnosticPhase::Codegen
                    && issue.is_some())
            {
                return Ok(Some(RenderedDiagnosticText {
                    message: diagnostic.message.clone(),
                    help: diagnostic.help.clone(),
                }));
            }
            // Structured package refusals whose detail has no dedicated flat row must not
            // silently substitute the generic `E0470` or `E1741` envelope prose.
            let skip_generic_pkg_envelope = flat_code
                == radix_diagnostics::DiagnosticId::PackageFeatureNotYet.code()
                || (flat_code == radix_diagnostics::DiagnosticId::PackageBuildFailed.code()
                    && issue.is_some());
            if !skip_generic_pkg_envelope && let Some(template) = self.diagnostics.get(flat_code) {
                let mut args = diagnostic.args.clone();
                if flat_code == radix_diagnostics::DiagnosticId::RetiredPrefixPredicate.code()
                    && let Some(predicate) = args.iter_mut().find(|arg| arg.name == "predicate")
                    && let Some(binding) = self.keywords.get(predicate.value.as_str())
                {
                    predicate.value.clone_from(&binding.canonical);
                }
                if flat_code == radix_diagnostics::DiagnosticId::ComplexityBudgetExceeded.code()
                    && template.complexity_labels.len() == 7
                {
                    let keys = [
                        "complexity_branches",
                        "complexity_nesting",
                        "complexity_loops",
                        "complexity_logical",
                        "complexity_handlers",
                        "complexity_closures",
                    ];
                    let counts: Option<Vec<u32>> = keys
                        .iter()
                        .map(|key| args.iter().find(|arg| arg.name == *key)?.value.parse().ok())
                        .collect();
                    if let Some(counts) = counts {
                        let mut ranked: Vec<_> = counts
                            .into_iter()
                            .enumerate()
                            .filter(|(_, count)| *count > 0)
                            .collect();
                        ranked.sort_by_key(|(_, count)| std::cmp::Reverse(*count));
                        let top = if ranked.is_empty() {
                            template.complexity_labels[6].clone()
                        } else {
                            ranked
                                .iter()
                                .map(|(index, count)| {
                                    format!("{} {count}", template.complexity_labels[*index])
                                })
                                .collect::<Vec<_>>()
                                .join(", ")
                        };
                        args.push(DiagnosticArg::new("top", top));
                    }
                }
                // E1654 carries the route keyword as a canonical effect identity.
                // Other effect labels are not necessarily keyword identities.
                if flat_code == radix_diagnostics::DiagnosticId::ComptimeForbidden.code()
                    && let Some(arg) = args.iter_mut().find(|arg| {
                        arg.name == "effect"
                            && arg.value == radix_lexer::KeywordId::Ad.canonical_key()
                    })
                    && let Some(binding) = self
                        .keywords
                        .get(radix_lexer::KeywordId::Ad.canonical_key())
                {
                    arg.value.clone_from(&binding.canonical);
                }
                let message = self.render_template(
                    flat_code,
                    TemplateField::Message,
                    &template.message,
                    &args,
                )?;
                let help = template
                    .help
                    .as_ref()
                    .map(|help| self.render_template(flat_code, TemplateField::Help, help, &args))
                    .transpose()?;
                return Ok(Some(RenderedDiagnosticText { message, help }));
            }
            if !skip_generic_pkg_envelope
                && self
                    .diagnostics
                    .keys()
                    .any(|key| radix_diagnostics::is_flat_diagnostic_code(key))
            {
                let base = if diagnostic.message.trim().is_empty() {
                    flat_code
                } else {
                    diagnostic.message.as_str()
                };
                return Ok(Some(RenderedDiagnosticText {
                    message: format!("{base} [locale pack missing row: {flat_code}]"),
                    help: diagnostic.help.clone(),
                }));
            }
            return Ok(None);
        }

        let Some(code) = diagnostic.effective_code() else {
            return Ok(None);
        };
        let Some(template) = self.diagnostics.get(code) else {
            return Ok(None);
        };
        let message = self.render_template(
            code,
            TemplateField::Message,
            &template.message,
            &diagnostic.args,
        )?;
        let help = template
            .help
            .as_ref()
            .map(|help| self.render_template(code, TemplateField::Help, help, &diagnostic.args))
            .transpose()?;
        Ok(Some(RenderedDiagnosticText { message, help }))
    }

    /// Render one template, substituting placeholders from `args`.
    ///
    /// `{{` is the literal-brace escape: the pair renders one `{` and is not a
    /// placeholder. This lets a diagnostic quote the language's braced syntax
    /// (`u{...}`, `_ { … }`). A lone `}` is literal, and a single-brace
    /// placeholder's behavior is unchanged.
    fn render_template(
        &self,
        code: &str,
        field: TemplateField,
        template: &str,
        args: &[DiagnosticArg],
    ) -> Result<String, DiagnosticTemplateRenderError> {
        let mut rendered = String::with_capacity(template.len());
        let mut rest = template;

        while let Some(start) = rest.find('{') {
            rendered.push_str(&rest[..start]);
            let after_open = &rest[start + 1..];
            // WHY: `{{` is the literal-brace escape, so a diagnostic can quote
            // the language's braced forms without a placeholder parse.
            if let Some(literal) = after_open.strip_prefix('{') {
                rendered.push('{');
                rest = literal;
                continue;
            }
            let Some(end) = after_open.find('}') else {
                return Err(DiagnosticTemplateRenderError::UnclosedPlaceholder {
                    code: code.to_string(),
                    field,
                });
            };
            let placeholder = &after_open[..end];
            self.render_template_placeholder(code, field, placeholder, args, &mut rendered)?;
            rest = &after_open[end + 1..];
        }

        rendered.push_str(rest);
        Ok(rendered)
    }

    /// Append a resolved placeholder or its optional fragment to the output.
    ///
    /// Required misses are structured errors. Optional misses append nothing,
    /// including neither affix, so callers need not preassemble conditional prose.
    fn render_template_placeholder(
        &self,
        code: &str,
        field: TemplateField,
        placeholder: &str,
        args: &[DiagnosticArg],
        rendered: &mut String,
    ) -> Result<(), DiagnosticTemplateRenderError> {
        let project_keyword_arg = should_project_keyword_arg(code, args);
        // Translated templates may still carry the retired type keys until the
        // localization sweep. This is metadata compatibility, not a type alias.
        let legacy_carrier = |name: &str| {
            if self.metadata.id == "en"
                || self.metadata.id == "la"
                || args.iter().any(|arg| arg.name == name)
            {
                return None;
            }
            match (code, name) {
                (
                    "E0432" | "E0709" | "E1401" | "E1402" | "E1403" | "E1432" | "E1820",
                    "promissum",
                ) => Some(radix_lexer::KeywordId::Fiet.canonical_key()),
                ("E0611" | "E1364" | "E1431", "cursor") => {
                    Some(radix_lexer::KeywordId::Fiunt.canonical_key())
                }
                _ => None,
            }
        };
        match parse_template_placeholder(placeholder)
            .map_err(|issue| issue.into_render_error(code, field))?
        {
            TemplatePlaceholder::Required(name) => {
                let Some(value) = self.placeholder_value(
                    args,
                    legacy_carrier(name).unwrap_or(name),
                    project_keyword_arg,
                ) else {
                    return Err(DiagnosticTemplateRenderError::MissingPlaceholder {
                        code: code.to_string(),
                        field,
                        placeholder: name.to_string(),
                    });
                };
                rendered.push_str(&value);
            }
            TemplatePlaceholder::Optional {
                name,
                prefix,
                suffix,
            } => {
                if let Some(value) = self.placeholder_value(
                    args,
                    legacy_carrier(name).unwrap_or(name),
                    project_keyword_arg,
                ) {
                    rendered.push_str(prefix);
                    rendered.push_str(&value);
                    rendered.push_str(suffix);
                }
            }
        }
        Ok(())
    }

    /// Resolve a template placeholder name to this pack's spelling without a diagnostic
    /// instance.
    ///
    /// Reference surfaces such as `faber explain` quote a template before a diagnostic
    /// exists, so they can render pack-owned words (`{redde}`) but cannot supply call-site
    /// values. Lookup uses the same keyword, type, then intrinsic precedence as
    /// [`Self::render_diagnostic_text`], with no explicit arguments. `None` means no row in
    /// any consulted namespace defines the name, which leaves it to the reporting site.
    #[must_use]
    pub fn template_placeholder_spelling(&self, name: &str) -> Option<String> {
        self.placeholder_value(&[], name, true)
    }

    /// Resolve a name with explicit arguments taking precedence over pack words.
    ///
    /// The first duplicate argument wins, including an empty value. When
    /// `project_keyword_arg` is true, a `keyword` argument carries a canonical
    /// keyword identity rather than a reader spelling, so it is projected
    /// through this pack's keyword rows before substitution; a value with no
    /// row keyed by it (an already-localized surface) stays as authored.
    /// Diagnostics whose `keyword` argument is the offending authored token
    /// (`E0411` / `WrongLocaleKeyword`) suppress that projection so a foreign
    /// Latin keyword like `functio` is not rewritten to the active pack's
    /// expected spelling (`fn`). Keyword/type fallbacks use row keys, not
    /// aliases. The record-type placeholder `ratio` prefers the type row;
    /// only intrinsic fallback can return an undeclared canonical
    /// spelling from the static registry.
    fn placeholder_value(
        &self,
        args: &[DiagnosticArg],
        placeholder: &str,
        project_keyword_arg: bool,
    ) -> Option<String> {
        if let Some(arg) = args.iter().find(|arg| arg.name == placeholder) {
            let projected = if project_keyword_arg && arg.name == "keyword" {
                self.keywords.get(arg.value.as_str())
            } else {
                None
            };
            return Some(
                projected
                    .map(|binding| binding.canonical.clone())
                    .unwrap_or_else(|| arg.value.clone()),
            );
        }
        // `{ratio}` in diagnostic templates names the record type, not the
        // identically keyed annotation field. Keep type projection for that collision.
        if placeholder == radix_lexer::KeywordId::Ratio.canonical_key()
            && let Some(binding) = self.types.get(placeholder)
        {
            return Some(binding.canonical.clone());
        }
        self.keywords
            .get(placeholder)
            .map(|binding| binding.canonical.clone())
            .or_else(|| {
                self.types
                    .get(placeholder)
                    .map(|binding| binding.canonical.clone())
            })
            .or_else(|| self.intrinsic_placeholder_value(placeholder))
    }

    /// A placeholder naming a registered intrinsic canonical (`{limes}`)
    /// renders the pack's own spelling of that intrinsic, so a diagnostic can
    /// name a method without hard-coding another pack's word. Keywords and
    /// types win a name collision; a pack with no row keeps the canonical.
    fn intrinsic_placeholder_value(&self, placeholder: &str) -> Option<String> {
        let is_intrinsic = INTRINSICS
            .iter()
            .any(|entry| entry.faber_name == placeholder)
            || SERMO_VIEW_METHODS
                .iter()
                .any(|entry| entry.faber_name == placeholder);
        is_intrinsic.then(|| self.intrinsic_surface(placeholder).to_owned())
    }
}

/// Whether an explicit `keyword` diagnostic argument carries a canonical
/// keyword identity that should be projected through the rendering pack.
///
/// `E0411` (`WrongLocaleKeyword`) carries the authored foreign token in
/// `keyword` and the reader pack's spelling in `expected`; projecting `keyword`
/// through the pack would turn the offending token (e.g. `functio`) into the
/// expected active-pack spelling (e.g. `fn`).
fn should_project_keyword_arg(code: &str, args: &[DiagnosticArg]) -> bool {
    code != radix_diagnostics::DiagnosticId::WrongLocaleKeyword.code()
        && issue_arg(args) != Some("wrong_locale_keyword")
}

/// Build the Latin-spelling → localized-canonical keyword cache.
///
/// Keys borrow the static keyword registry so the cache never entangles the
/// pack's lifetime. All registered keyword rows are indexed, including
/// contextual entries (`token_kind: None`) recognized by spelling in
/// parser-owned grammar slots — they are emit surfaces too.
fn build_keyword_surfaces(
    keywords: &BTreeMap<String, KeywordBinding>,
) -> HashMap<&'static str, String> {
    keyword_specs()
        .iter()
        .filter_map(|spec| {
            let binding = keywords.get(spec.text)?;
            Some((spec.text, binding.canonical.clone()))
        })
        .collect()
}

/// Collect keyword kinds with no localized row.
/// Deterministic declaration order from the static keyword registry.
fn build_keyword_fallbacks(keywords: &BTreeMap<String, KeywordBinding>) -> Vec<&'static str> {
    keyword_specs()
        .iter()
        .filter(|spec| !keywords.contains_key(spec.text))
        .map(|spec| spec.text)
        .collect()
}

/// Build the family-to-emission cache from rows in map-key order.
///
/// Different registry keys can denote the same family. The last row for that
/// kind wins here; validation checks key/kind agreement and duplicate spellings,
/// not uniqueness of family identities.
fn build_type_surfaces(types: &BTreeMap<String, TypeBinding>) -> HashMap<TypeBindingKind, String> {
    types
        .values()
        .map(|binding| (binding.kind, binding.canonical.clone()))
        .collect()
}

/// Spelling (canonical + aliases) → Latin keyword registry key.
///
/// Resolves any registered keyword spelling — including contextual entries
/// (`token_kind: None`) — to its Latin identity. This lets the parser's
/// contextual spelling dispatch (`eat_identifier_text`) work under localized
/// packs whose surface spellings map to these registry keys.
fn build_keyword_latin_key_by_spelling(
    keywords: &BTreeMap<String, KeywordBinding>,
) -> HashMap<String, String> {
    let mut map = HashMap::new();
    for binding in keywords.values() {
        if lookup_keyword_spec(&binding.key).is_none() {
            continue;
        }
        // The scanner looks spellings up after NFKC-normalizing the source
        // text, so reverse-map keys must be NFKC too: a pack spelling with a
        // compatibility-decomposable character (Thai SARA AM `ำ`) otherwise
        // never matches its own source form and lexes as an identifier.
        map.insert(
            binding.canonical.nfkc().collect::<String>(),
            binding.key.clone(),
        );
        for alias in &binding.aliases {
            map.insert(alias.nfkc().collect::<String>(), binding.key.clone());
        }
    }
    // A range word and a scan-total word may share one spelling (`exclusive`
    // is both `ante` and `scan_exclusive`). The range word owns that spelling,
    // so the range parser sees the operator it expects; the scan-total slot
    // accepts the same pack surface by identity instead of relying on which
    // row the reverse map happened to visit last.
    for range_key in ["ante", "usque"] {
        let Some(binding) = keywords.get(range_key) else {
            continue;
        };
        map.insert(
            binding.canonical.nfkc().collect::<String>(),
            binding.key.clone(),
        );
        for alias in &binding.aliases {
            map.insert(alias.nfkc().collect::<String>(), binding.key.clone());
        }
    }
    map
}

/// Spelling (canonical + aliases) → [`TypeBindingKind`].
fn build_type_binding_by_spelling(
    types: &BTreeMap<String, TypeBinding>,
) -> HashMap<String, TypeBindingKind> {
    let mut map = HashMap::new();
    for binding in types.values() {
        // NFKC keys for the same reason as the keyword reverse map above.
        map.insert(binding.canonical.nfkc().collect::<String>(), binding.kind);
        for alias in &binding.aliases {
            map.insert(alias.nfkc().collect::<String>(), binding.kind);
        }
    }
    map
}

/// Build the canonical intrinsic name → localized surface cache.
///
/// Keys borrow the static intrinsic registry (`&'static str` from
/// `INTRINSICS`, staged indexed rows, constructors, and view methods), mirroring
/// `build_keyword_surfaces`. Pack rows whose
/// canonical key the registry does not own are skipped here and reported as
/// [`LocalePackIssue::UnknownIntrinsic`] at validation. Repeated registry rows
/// for one canonical name (same family, different arity, e.g. `laminatio`)
/// collapse onto the same surface.
fn build_intrinsic_surfaces(
    intrinsics: &BTreeMap<String, IntrinsicBinding>,
) -> HashMap<&'static str, String> {
    let mut surfaces = HashMap::new();
    for entry in INTRINSICS.iter() {
        if let Some(binding) = intrinsics.get(entry.faber_name) {
            surfaces.insert(entry.faber_name, binding.canonical.clone());
        }
    }
    for entry in SERMO_VIEW_METHODS {
        if let Some(binding) = intrinsics.get(entry.faber_name) {
            surfaces.insert(entry.faber_name, binding.canonical.clone());
        }
    }
    surfaces
}

/// Build the (receiver family, surface) → canonical reverse cache.
///
/// Every pack row expands to one entry per receiver family that owns the
/// canonical name, for the canonical surface and each alias. Validation
/// rejects two different canonicals sharing one surface within a family, so a
/// family-scoped surface lookup is unambiguous. `or_insert` keeps the first
/// canonical when a (family, surface) pair repeats (same canonical, multiple
/// registry rows).
fn build_intrinsic_canonical_by_surface(
    intrinsics: &BTreeMap<String, IntrinsicBinding>,
) -> HashMap<IntrinsicReceiver, HashMap<String, String>> {
    let mut by_family: HashMap<IntrinsicReceiver, HashMap<String, String>> = HashMap::new();
    for entry in INTRINSICS.iter() {
        let Some(binding) = intrinsics.get(entry.faber_name) else {
            continue;
        };
        let surfaces = by_family.entry(entry.receiver).or_default();
        surfaces
            .entry(binding.canonical.clone())
            .or_insert_with(|| entry.faber_name.to_owned());
        for alias in &binding.aliases {
            surfaces
                .entry(alias.clone())
                .or_insert_with(|| entry.faber_name.to_owned());
        }
    }
    by_family
}

/// Build the (sermo view, surface) → canonical view-method reverse cache from
/// the same `[intrinsics]` rows the receiver families use.
fn build_sermo_view_canonical_by_surface(
    intrinsics: &BTreeMap<String, IntrinsicBinding>,
) -> HashMap<SermoViewKind, HashMap<String, String>> {
    let mut by_view: HashMap<SermoViewKind, HashMap<String, String>> = HashMap::new();
    for entry in SERMO_VIEW_METHODS {
        let Some(binding) = intrinsics.get(entry.faber_name) else {
            continue;
        };
        let surfaces = by_view.entry(entry.view).or_default();
        surfaces
            .entry(binding.canonical.clone())
            .or_insert_with(|| entry.faber_name.to_owned());
        for alias in &binding.aliases {
            surfaces
                .entry(alias.clone())
                .or_insert_with(|| entry.faber_name.to_owned());
        }
    }
    by_view
}

/// Look up an entry in an NFKC-keyed deprecated spelling map with an ASCII fast path.
fn lookup_nfkc_deprecated<'a>(
    map: &'a HashMap<String, DeprecatedSpelling>,
    surface: &str,
) -> Option<&'a DeprecatedSpelling> {
    if let Some(entry) = map.get(surface) {
        return Some(entry);
    }
    if surface.is_ascii() {
        return None;
    }
    let normalized: String = surface.nfkc().collect();
    map.get(&normalized)
}

/// Build an NFKC-keyed deprecated spelling cache for keywords or types.
fn build_deprecated_spelling_map(
    rows: &BTreeMap<String, DeprecatedSpelling>,
) -> HashMap<String, DeprecatedSpelling> {
    rows.values()
        .map(|entry| (entry.alias.nfkc().collect::<String>(), entry.clone()))
        .collect()
}

/// Build the (receiver family, NFKC alias) → deprecated intrinsic cache.
fn build_deprecated_intrinsic_by_surface(
    rows: &BTreeMap<String, DeprecatedSpelling>,
) -> HashMap<IntrinsicReceiver, HashMap<String, DeprecatedSpelling>> {
    let mut by_family: HashMap<IntrinsicReceiver, HashMap<String, DeprecatedSpelling>> =
        HashMap::new();
    for entry in rows.values() {
        let normalized: String = entry.alias.nfkc().collect();
        for intrinsic in INTRINSICS.iter() {
            if intrinsic.faber_name == entry.key {
                by_family
                    .entry(intrinsic.receiver)
                    .or_default()
                    .entry(normalized.clone())
                    .or_insert_with(|| entry.clone());
            }
        }
    }
    by_family
}

/// Build the (sermo view, NFKC alias) → deprecated view-method cache.
fn build_deprecated_sermo_view_by_surface(
    rows: &BTreeMap<String, DeprecatedSpelling>,
) -> HashMap<SermoViewKind, HashMap<String, DeprecatedSpelling>> {
    let mut by_view: HashMap<SermoViewKind, HashMap<String, DeprecatedSpelling>> = HashMap::new();
    for entry in rows.values() {
        let normalized: String = entry.alias.nfkc().collect();
        for method in SERMO_VIEW_METHODS {
            if method.faber_name == entry.key {
                by_view
                    .entry(method.view)
                    .or_default()
                    .entry(normalized.clone())
                    .or_insert_with(|| entry.clone());
            }
        }
    }
    by_view
}

/// Collect canonical type identities with no localized row, by diffing the
/// cache against the static type registry's canonical kinds.
fn build_type_fallbacks(type_surfaces: &HashMap<TypeBindingKind, String>) -> Vec<TypeBindingKind> {
    primitive_type_specs()
        .iter()
        .filter(|spec| spec.canonical)
        .map(|spec| TypeBindingKind::Primitive(spec.primitive))
        .chain(
            collection_type_specs()
                .iter()
                .filter(|spec| spec.canonical)
                .map(|spec| TypeBindingKind::Collection(spec.kind)),
        )
        .chain(
            tensor_family_type_specs()
                .iter()
                .filter(|spec| spec.canonical)
                .map(|spec| TypeBindingKind::TensorFamily(spec.kind)),
        )
        .chain([
            TypeBindingKind::ModularWord,
            TypeBindingKind::SaturatingWord,
            TypeBindingKind::TrappingWord,
        ])
        .chain(
            BuiltinTensorEdgePolicy::ALL
                .into_iter()
                .map(TypeBindingKind::TensorEdgePolicy),
        )
        .filter(|kind| !type_surfaces.contains_key(kind))
        .collect()
}

/// Return the canonical Latin spelling for a type identity.
///
/// The visible fallback when a pack has no localized row. Every canonical
/// primitive, collection, and tensor-family kind has exactly one registry
/// spelling. If a primitive/collection/tensor registry entry is missing,
/// returns `ignotum` defensively rather than failing during emission.
pub(crate) fn latin_type_surface(kind: TypeBindingKind) -> &'static str {
    match kind {
        TypeBindingKind::Primitive(primitive) => primitive_type_specs()
            .iter()
            .find(|spec| spec.canonical && spec.primitive == primitive)
            .map_or("ignotum", |spec| spec.text),
        TypeBindingKind::Collection(collection) => collection_type_specs()
            .iter()
            .find(|spec| spec.canonical && spec.kind == collection)
            .map_or("ignotum", |spec| spec.text),
        TypeBindingKind::TensorFamily(family) => tensor_family_type_specs()
            .iter()
            .find(|spec| spec.canonical && spec.kind == family)
            .map_or("ignotum", |spec| spec.text),
        TypeBindingKind::ParamSigned => "signatus",
        TypeBindingKind::ParamUnsigned => "insignatus",
        TypeBindingKind::ParamBits => "bits",
        TypeBindingKind::ParamDecimal => "decimalis",
        TypeBindingKind::ModularWord => "modulus",
        TypeBindingKind::SaturatingWord => "saturatus",
        TypeBindingKind::TrappingWord => "exactus",
        TypeBindingKind::TensorEdgePolicy(policy) => policy.latin(),
        // Relational type names keep the canonical Latin spelling as the
        // Latin fallback (identity surface; all 8 packs own rows today).
        TypeBindingKind::Relational(kind) => match kind {
            RelationalTypeKind::Filtrum => "filtrum",
            RelationalTypeKind::Series => "series",
            RelationalTypeKind::Census => "census",
        },
        TypeBindingKind::Ratio => "ratio",
        TypeBindingKind::Words => "verba",
        TypeBindingKind::Pages => "paginae",
        TypeBindingKind::Complex => "complexus",
        TypeBindingKind::Rational => radix_lexer::RATIONAL_TYPE_KEY,
        TypeBindingKind::Erratum => "erratum",
        // The registry identity is the canonical genus name `trapped` (the
        // builtin registers that symbol); a pack's surface row spells it for
        // its readers (`la` `interceptum`), exactly as `erratum`'s identity
        // stays `erratum` under the en surface `error`.
        TypeBindingKind::Trapped => "trapped",
        TypeBindingKind::FaultFamily(kind) => kind.latin(),
        TypeBindingKind::Frame(kind) => kind.latin(),
    }
}

/// Borrowed keyword, type, and intrinsic projection for HIR-to-Faber emission.
///
/// Adapters in `radix-module::codegen::faber` expose this view to the emitter
/// without handing it diagnostics, LLM artifacts, or loading policy. Returned
/// spellings borrow the pack or static registries. The view always requires an
/// explicit pack; callers wanting Latin can supply `latin_locale_pack`.
/// Neither constructor validates rows or mutates the borrowed pack.
#[derive(Debug, Clone, Copy)]
pub struct KeywordSurface<'a> {
    pack: &'a LocalePack,
    /// Reader-locale emit mode: preserves glyph-shape sugar (template
    /// application `"…"(args)`) while localizing keywords. Canonical emit
    /// (the default, [`Self::new`]) expands sugar to named builtin calls.
    preserve_sugar: bool,
}

impl<'a> KeywordSurface<'a> {
    /// Borrow a reader pack for surface emission.
    ///
    /// This mode expands glyph sugar: template application `"…"(args)` becomes
    /// `scriptum("…", …)`. This selects the canonical-emission sugar policy,
    /// not a different locale: spellings still come from `pack`. Use
    /// [`Self::locale`] to retain the postfix template-application form.
    #[must_use]
    pub fn new(pack: &'a LocalePack) -> Self {
        Self {
            pack,
            preserve_sugar: false,
        }
    }

    /// Borrow a reader pack for reader-locale surface emission.
    ///
    /// Reader-locale emission re-renders the same semantic program with
    /// localized keyword spellings while retaining glyph shapes and
    /// identifiers, so template application stays in its postfix `"…"(args)`
    /// form instead of expanding to a named builtin call.
    #[must_use]
    pub fn locale(pack: &'a LocalePack) -> Self {
        Self {
            pack,
            preserve_sugar: true,
        }
    }

    /// Whether template-application glyph sugar is preserved in emission.
    #[must_use]
    pub fn preserve_template_application_sugar(&self) -> bool {
        self.preserve_sugar
    }

    /// Localized surface spelling for a keyword token kind, with Latin fallback.
    ///
    /// Infallible for keyword kinds (the only kinds the emitter passes): every
    /// keyword resolves to at least its Latin spelling. A non-keyword kind
    /// returns an empty surface — a caller bug, not a pack failure.
    #[must_use]
    pub fn keyword(&self, kind: TokenKind) -> &'a str {
        self.pack.keyword_surface(kind).unwrap_or("")
    }

    /// Canonical reader spelling for a typed [`radix_lexer::KeywordId`].
    ///
    /// Falls back to the identity's canonical Latin key when the pack omits a row.
    #[must_use]
    pub fn contextual_keyword(&self, id: radix_lexer::KeywordId) -> &'a str {
        self.pack.contextual_keyword_surface(id.canonical_key())
    }

    /// Declared aliases for a contextual registry key, excluding its canonical.
    ///
    /// The slice borrows the pack and is empty when the row is missing or has
    /// no aliases; alias declaration order is retained.
    #[must_use]
    pub fn contextual_keyword_aliases(&self, latin_key: &'static str) -> &'a [String] {
        self.pack.contextual_keyword_aliases(latin_key)
    }

    /// Canonical reader spelling for a type family, with Latin emission fallback.
    ///
    /// Delegates to `LocalePack::type_surface`, including its defensive
    /// `ignotum` sentinel for a missing registry entry. Never instantiates a type.
    #[must_use]
    pub fn type_surface(&self, kind: TypeBindingKind) -> &'a str {
        self.pack.type_surface(kind)
    }

    /// Borrow the underlying reader pack backing this surface view.
    #[must_use]
    pub const fn pack(&self) -> &'a LocalePack {
        self.pack
    }

    /// Localized (or canonical identity) surface spelling for one intrinsic
    /// method name.
    ///
    /// Always returns `Some`, borrowing a declared surface or the supplied
    /// canonical spelling when no row exists. The optional return shape is for
    /// surface adapters that can also represent the absence of a pack.
    #[must_use]
    pub fn intrinsic_surface<'b>(&'b self, canonical: &'b str) -> Option<&'b str> {
        Some(self.pack.intrinsic_surface(canonical))
    }

    /// Primary declared surface spelling for one public library member, when
    /// the pack owns a row for `(identity, owner, kind, canonical)`.
    #[must_use]
    pub fn library_member_surface(
        &self,
        identity: &InterfaceLibraryIdentity,
        owner: Option<&str>,
        kind: InterfaceMemberKind,
        canonical: &str,
    ) -> Option<&'a str> {
        self.pack
            .library_member_surface(identity, owner, kind, canonical)
    }
}

/// Pack identity and fallback policy.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LocalePackMetadata {
    /// Reader identifier used for diagnostics and library-fragment discovery.
    /// Validation rejects whitespace-only IDs but does not validate path syntax.
    pub id: String,
    /// Required schema revision; must equal `LOCALE_PACK_SCHEMA_VERSION`.
    pub schema_version: u32,
    /// Optional parent identifier. `None` means no inheritance; `Some("la")`
    /// declares Latin fallback only. Other parents merge during path loading,
    /// not string loading. Self-inheritance is invalid.
    pub inherits: Option<String>,
    /// Explicit fallback identifiers; empty means none declared. Only `"la"`
    /// affects `has_latin_fallback` here. Entries do not trigger file loading;
    /// validation rejects the pack's own ID but does not resolve other IDs.
    pub fallback: Vec<String>,
}

/// Reader spellings for a token-shaped or contextual keyword registry identity.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KeywordBinding {
    /// Keyword registry key, also required as the containing map's key.
    pub key: String,
    /// Preferred reader spelling for emission and suggestions.
    pub canonical: String,
    /// Additional accepted spellings, in declaration order; empty means none.
    /// Lookup keys are NFKC-normalized when caches are constructed.
    pub aliases: Vec<String>,
}

/// Reader spellings and family identity for a known type registry key.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TypeBinding {
    /// Type registry key, also required as the containing map's key.
    pub key: String,
    /// Preferred reader spelling used in source emission.
    pub canonical: String,
    /// Additional accepted spellings, in declaration order; empty means none.
    /// Canonical and alias lookup keys are NFKC-normalized during construction.
    pub aliases: Vec<String>,
    /// Compiler family denoted by `key`; validation rejects a mismatched kind.
    /// Parameterized families do not identify an instantiated arena type.
    pub kind: TypeBindingKind,
}

/// Source spelling rows for one canonical intrinsic name.
///
/// `key` is the canonical registry name (`MethodIntrinsic::faber_name`);
/// `canonical` is the localized surface spelling for this pack; `aliases` are
/// additional accepted surface spellings. A row applies to every receiver
/// family that owns the canonical name.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IntrinsicBinding {
    /// Canonical registry name, also required as the containing map's key.
    pub key: String,
    /// Preferred reader method spelling used in emission.
    pub canonical: String,
    /// Additional exact accepted method spellings; empty means none. Unlike
    /// keyword/type reverse keys, these are cached without normalization.
    pub aliases: Vec<String>,
}

/// Canonical identity of one public library member within a module interface.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Ord, PartialOrd, Serialize, Deserialize)]
pub struct LibraryMemberKey {
    /// Canonical containing type name for methods/fields, or `None` for a
    /// module-level member. Whitespace-only owner names are invalid.
    pub owner: Option<String>,
    /// Interface declaration category, part of exact member lookup identity.
    pub kind: InterfaceMemberKind,
    /// Nonempty source/interface name before reader-locale projection.
    pub canonical: String,
}

/// Which reader-pack spelling table owned a deprecated spelling entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DeprecatedSpellingKind {
    /// Keyword spelling from `[deprecated.*.keywords]`.
    Keyword,
    /// Type spelling from `[deprecated.*.types]`.
    Type,
    /// Intrinsic method/constructor/view spelling from `[deprecated.*.intrinsics]`.
    Intrinsic,
    /// Library member spelling from `[[library_members]]` (`deprecated = true` / `retired = ...`).
    LibraryMember,
}

impl DeprecatedSpellingKind {
    /// Stable diagnostic `kind` argument rendered in `LOCALE005`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Keyword => "keyword",
            Self::Type => "type",
            Self::Intrinsic => "intrinsic",
            Self::LibraryMember => "library member",
        }
    }
}

/// One deprecated spelling row (`alias = "key"`) from `[deprecated.*]` tables.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeprecatedSpelling {
    /// Deprecated reader surface spelling written in source.
    pub alias: String,
    /// Target canonical Latin registry key.
    pub key: String,
    /// Edition at which this alias becomes a hard error, or `None` for warn-only.
    pub retired: Option<Edition>,
}

/// Deprecated keyword, type, and intrinsic spelling tables owned by a [`LocalePack`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeprecatedSpellings {
    /// Deprecated keyword aliases keyed by raw TOML alias string.
    pub keywords: BTreeMap<String, DeprecatedSpelling>,
    /// Deprecated type aliases keyed by raw TOML alias string.
    pub types: BTreeMap<String, DeprecatedSpelling>,
    /// Deprecated intrinsic aliases keyed by raw TOML alias string.
    pub intrinsics: BTreeMap<String, DeprecatedSpelling>,
}

impl DeprecatedSpellings {
    /// Whether no deprecated keyword, type, or intrinsic aliases are declared.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.keywords.is_empty() && self.types.is_empty() && self.intrinsics.is_empty()
    }
}

/// One deprecated surface row on a scoped `[[library_members]]` entry.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeprecatedLibraryMember {
    /// Deprecated surface spelling written by consumers.
    pub surface: String,
    /// Edition at which this surface becomes a hard error, or `None` for warn-only.
    pub retired: Option<Edition>,
}

/// Result of matching a deprecated keyword, type, or intrinsic spelling against a [`LocalePack`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeprecatedSpellingMatch<'a> {
    /// Deprecated source spelling declared in the pack.
    pub alias: &'a str,
    /// Canonical Latin registry key.
    pub key: &'a str,
    /// Active localized replacement spelling derived from the file's active [`LocalePack`].
    pub replacement: &'a str,
    /// Edition at which this spelling becomes a hard error, or `None` for warn-only.
    pub retired: Option<Edition>,
}

/// Result of matching a deprecated library-member spelling against a [`LocalePack`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeprecatedLibraryMemberMatch<'a> {
    /// Deprecated source spelling declared in the pack.
    pub alias: &'a str,
    /// Canonical library member name.
    pub canonical: &'a str,
    /// Active localized replacement spelling derived from the file's active [`LocalePack`].
    pub replacement: &'a str,
    /// Edition at which this spelling becomes a hard error, or `None` for warn-only.
    pub retired: Option<Edition>,
}

/// Build the shared `LOCALE005` / `I0008` semantic diagnostic and `MachineApplicable` `TextEdit`
/// for a deprecated or retired intrinsic or library-member spelling.
///
/// When `retired` is `Some(r)` and `edition >= r`, produces a hard semantic error
/// (`SemanticError::is_error() == true`); otherwise produces a soft `DeprecatedSpelling`
/// advisory governed by `DiagnosticPolicy` (`Info` by default, promoted by `--deny-deprecated`).
#[must_use]
pub fn deprecated_spelling_semantic_error(
    edition: Edition,
    kind: DeprecatedSpellingKind,
    alias: &str,
    replacement: &str,
    retired: Option<Edition>,
    span: radix_lexer::Span,
) -> crate::SemanticError {
    let is_retired = retired.is_some_and(|r| edition >= r);
    let mut err = crate::SemanticError::from_id(
        DiagnosticId::LocaleSpellingDeprecated,
        SemanticErrorKind::Warning(WarningKind::DeprecatedSpelling),
        span,
    )
    .with_hard_error(is_retired)
    .with_arg("kind", kind.as_str())
    .with_arg("alias", alias)
    .with_arg("replacement", replacement)
    .with_fix(DiagnosticFix::single(
        FixApplicability::MachineApplicable,
        span,
        replacement.to_owned(),
    ));
    if let Some(retired_edition) = retired {
        err = err.with_arg("retired", retired_edition.name());
    }
    err
}

/// Compiler-owned identity behind a pack's type row, independent of spelling.
///
/// This selects a primitive or parameterized family; it does not allocate a
/// `TypeId`, carry generic arguments, or describe target layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TypeBindingKind {
    /// Primitive identity from the semantic primitive registry.
    Primitive(Primitive),
    /// Parameterized collection family from the collection registry.
    Collection(CollectionKind),
    /// Tensor/container family from the tensor type registry.
    TensorFamily(TensorFamilyKind),
    /// Signed integer syntax identity.
    ParamSigned,
    /// Unsigned integer syntax identity.
    ParamUnsigned,
    /// Parameterized raw-bits syntax identity (`bits[W]`).
    ParamBits,
    /// Fixed-point decimal syntax identity.
    ParamDecimal,
    /// Wrapping integer family `modulus<W>`; the width argument is supplied elsewhere.
    ModularWord,
    /// Clamping integer family `saturatus<W>` (English `saturating<W>`).
    SaturatingWord,
    /// `exactus<W>` (English `trapping<W>`): the trapping policy word. It
    /// names the default overflow policy outright, so `exactus<u8>` is the
    /// very type the bare marker `u8` denotes.
    TrappingWord,
    /// Compiler-owned, type-only selectors for `limes<Policy>()`.
    TensorEdgePolicy(BuiltinTensorEdgePolicy),
    /// Relational plan, admitted-row, or finite-result family identity.
    Relational(RelationalTypeKind),
    /// Labeled ad-hoc aggregate (`ratio<label: T, …>` → `Type::Record`).
    Ratio,
    /// Multi-word value family (`verba<magnitudo N>`, en `words<size N>`).
    Words,
    /// 4 KiB page-aligned buffer family (`paginae<magnitudo N>`, en `pages<size N>`).
    Pages,
    /// Complex floating-point pair family (`complexus<T>`, en `complex<T>`).
    Complex,
    /// Rational type spelling; admission is determined by the resolver.
    Rational,
    /// Compiler-owned error carrier `erratum<T>` (en `error`): the generic
    /// payload genus a `⇥ T` channel names.
    Erratum,
    /// Compiler-owned trap-result carrier `trapped<R, T>`: the two-variant
    /// genus a `trap { … }` block returns.
    Trapped,
    /// Compiler-owned built-in fault union resolved through the implicit
    /// prelude (`ConversioFault`, `IndexFault`, `MapFault`, `RangeFault`,
    /// `ArithmeticaFault`). The row carries the family identity; resolution
    /// goes through the prelude-registered union symbol, and the en pack
    /// re-spells two families (`ConversionFault`, `ArithmeticFault`).
    FaultFamily(crate::builtins::faults::FaultFamilyKind),
    /// Compiler-owned conversation family (`sermo`, `scrinium`, and the
    /// `meus`/`tuus` directional views). The view rows also spell the sermo
    /// view methods `s.meus<T>()` / `s.tuus<T>()`.
    Frame(FrameTypeKind),
}

/// The four conversation-family type identities behind
/// [`TypeBindingKind::Frame`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FrameTypeKind {
    /// Conversation carrier, canonically named `sermo`.
    Sermo,
    /// Mailbox carrier, canonically named `scrinium`.
    Scrinium,
    /// Directional `meus` conversation view.
    Meus,
    /// Directional `tuus` conversation view.
    Tuus,
}

impl FrameTypeKind {
    /// Every conversation-family identity, in registry order.
    pub const ALL: [Self; 4] = [Self::Sermo, Self::Scrinium, Self::Meus, Self::Tuus];

    /// Canonical Latin spelling (the builtin struct name).
    #[must_use]
    pub const fn latin(self) -> &'static str {
        match self {
            Self::Sermo => "sermo",
            Self::Scrinium => "scrinium",
            Self::Meus => "meus",
            Self::Tuus => "tuus",
        }
    }

    /// Identity for an exact canonical Latin spelling, or `None` if unknown.
    ///
    /// Does not accept localized spellings or normalize the supplied text.
    #[must_use]
    pub fn from_latin(text: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|kind| kind.latin() == text)
    }
}

/// The three census relational type identities behind
/// [`TypeBindingKind::Relational`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RelationalTypeKind {
    /// Inert relational plan family `filtrum`.
    Filtrum,
    /// Admitted row family `series`.
    Series,
    /// Finite result family `census`.
    Census,
}

/// Message/help template row keyed by a flat `[EWI]nnnn` (or `ERRnnn`) diagnostic code.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiagnosticTemplate {
    /// Message template using named placeholders and optional fragments.
    /// An empty message is allowed by validation.
    pub message: String,
    /// Optional help template. `None` means no help for this row.
    /// `Some("")` renders an empty help string.
    pub help: Option<String>,
    /// W0046 labels in order: branches, nesting, loops, logical, handlers, closures, empty.
    #[serde(default)]
    pub complexity_labels: Vec<String>,
}

/// Localized text produced from one pack template row.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RenderedDiagnosticText {
    /// Substituted message, including any missing-issue-row note.
    pub message: String,
    /// Substituted help from the selected row, or `None` if that row has none.
    pub help: Option<String>,
}

/// Prompt material carried by packs for source-generation consumers.
///
/// Full validation requires a nonblank snippet and at least one exemplar;
/// member-fragment validation permits the empty default. This module carries
/// references only: it never reads exemplar contents or invokes a model.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct LlmArtifacts {
    /// Reader-specific source-generation guidance; whitespace-only is invalid
    /// for full reader packs.
    pub system_prompt_snippet: String,
    /// Exemplar file references, resolved relative to the declaring pack file
    /// during full path loading. String loading checks only that the list is
    /// nonempty; fragments do not require exemplars.
    pub exemplars: Vec<String>,
}

/// One accumulated pack-data defect, separate from TOML and I/O failures.
///
/// Validators can report multiple issues per row and do not attach source
/// spans. Template fields identify message/help but not a nested issue path.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LocalePackIssue {
    /// The pack ID is empty or whitespace-only.
    EmptyPackId,
    /// The declared schema revision differs from the supported revision.
    UnsupportedSchemaVersion {
        /// Schema revision supplied by the pack.
        found: u32,
        /// Schema revision this implementation accepts.
        expected: u32,
    },
    /// The pack names itself as its parent.
    SelfInherits {
        /// Pack ID participating in the invalid self-reference.
        id: String,
    },
    /// The fallback list contains the pack's own ID.
    SelfFallback {
        /// Pack ID participating in the invalid self-reference.
        id: String,
    },
    /// A keyword binding key is absent from the keyword registry.
    UnknownKeyword {
        /// Offending canonical registry key, not a reader surface.
        key: String,
    },
    /// A partially declared keyword group lacks a required member.
    MissingKeywordGroupMember {
        /// Keyword-group registry identifier.
        group: String,
        /// Registry key of the missing group member.
        keyword: String,
    },
    /// A type key is unknown or its binding kind disagrees with the registry.
    UnknownType {
        /// Offending canonical registry key, not a reader surface.
        key: String,
    },
    /// An intrinsic map key belongs to neither receiver nor view-method registries.
    UnknownIntrinsic {
        /// Offending canonical registry key, not a reader surface.
        key: String,
    },
    /// A diagnostic row uses a code absent from the live diagnostic catalog,
    /// other than the explicitly accepted `CODEGEN001` backend envelope.
    UnknownDiagnosticCode {
        /// Stable diagnostic code being checked.
        code: String,
    },
    /// A raw spelling repeats within the keyword or type section.
    DuplicateSpelling {
        /// Repeated canonical or alias text, before Unicode normalization.
        spelling: String,
    },
    /// An identity or member row has an empty required name/component.
    InvalidLibraryMemberMapping {
        /// Display key of the provider/package/module identity.
        interface: String,
        /// Empty metadata/member component, such as `provider` or `surface`.
        field: String,
    },
    /// A raw member surface repeats within one interface/owner scope, regardless of kind.
    DuplicateLibraryMemberSurface {
        /// Display key of the provider/package/module identity.
        interface: String,
        /// Canonical owner name, or `None` for module-level members.
        owner: Option<String>,
        /// Reader spelling that collided within the indicated scope.
        surface: String,
    },
    /// Different intrinsic canonicals share a raw surface in one receiver family.
    DuplicateIntrinsicSurface {
        /// Receiver family in which two canonicals collide.
        receiver: IntrinsicReceiver,
        /// Reader spelling that collided within the indicated scope.
        surface: String,
    },
    /// The full reader pack has no nonblank prompt snippet.
    EmptyLlmPromptSnippet,
    /// The full reader pack has no exemplar references.
    EmptyLlmExemplars,
    /// An exemplar reference did not resolve to a file during path loading.
    MissingLlmExemplar {
        /// Resolved exemplar path displayed as text.
        path: String,
    },
    /// A placeholder name consists entirely of ASCII digits.
    PositionalTemplatePlaceholder {
        /// Stable diagnostic code being checked.
        code: String,
        /// Message or help field containing the invalid placeholder.
        field: TemplateField,
        /// Rejected placeholder name, excluding braces and optional affixes.
        placeholder: String,
    },
    /// A nonescaped opening brace has no following closing brace.
    UnclosedTemplatePlaceholder {
        /// Stable diagnostic code being checked.
        code: String,
        /// Message or help field containing the invalid placeholder.
        field: TemplateField,
    },
    /// A required or optional placeholder has an empty name.
    EmptyTemplatePlaceholder {
        /// Stable diagnostic code being checked.
        code: String,
        /// Message or help field containing the invalid placeholder.
        field: TemplateField,
    },
    /// A `[deprecated.<edition>.*]` table or `[[library_members]]` `retired` field named an unknown edition.
    UnknownDeprecatedEdition {
        /// Unrecognized edition string supplied by the pack.
        edition: String,
    },
    /// A `[deprecated.*]` row declared an empty or whitespace-only alias.
    EmptyDeprecatedAlias {
        /// Section name (`"keywords"`, `"types"`, or `"intrinsics"`).
        section: &'static str,
    },
    /// Two `[deprecated.*]` rows in the same section declared the same (NFKC-normalized) alias.
    DuplicateDeprecatedSpelling {
        /// Section name (`"keywords"`, `"types"`, or `"intrinsics"`).
        section: &'static str,
        /// Repeated deprecated alias text.
        alias: String,
    },
    /// A `[deprecated.*]` alias collides with an active surface in the same table (NFKC-normalized).
    DeprecatedAliasCollidesWithActive {
        /// Section name (`"keywords"`, `"types"`, or `"intrinsics"`).
        section: &'static str,
        /// Colliding deprecated alias text.
        alias: String,
    },
    /// A deprecated `[[library_members]]` surface collides with an active surface in the same scope.
    DeprecatedLibraryMemberCollidesWithActive {
        /// Display key of the provider/package/module identity.
        interface: String,
        /// Canonical owner name, or `None` for module-level members.
        owner: Option<String>,
        /// Colliding deprecated surface spelling.
        surface: String,
    },
    /// Two deprecated `[[library_members]]` rows declare the same surface in the same scope.
    DuplicateDeprecatedLibraryMemberSurface {
        /// Display key of the provider/package/module identity.
        interface: String,
        /// Canonical owner name, or `None` for module-level members.
        owner: Option<String>,
        /// Repeated deprecated surface spelling.
        surface: String,
    },
}

/// Which text field of a diagnostic row owns a template error.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TemplateField {
    /// Primary diagnostic message.
    Message,
    /// Optional diagnostic help text.
    Help,
}

/// Rendering failure, without fallback text or mutation of the diagnostic.
///
/// Full pack loading rejects syntax defects, but public template rows can be
/// mutated afterward. A missing runtime argument can occur even for a validated
/// template because validation checks syntax, not call-site argument coverage.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DiagnosticTemplateRenderError {
    /// A required name has no argument or keyword/type/intrinsic fallback.
    MissingPlaceholder {
        /// Diagnostic code whose template failed.
        code: String,
        /// Message or help field being rendered.
        field: TemplateField,
        /// Unresolved or rejected placeholder name, without braces.
        placeholder: String,
    },

    /// A nonescaped opening brace has no following closing brace.
    UnclosedPlaceholder {
        /// Diagnostic code whose template failed.
        code: String,
        /// Message or help field being rendered.
        field: TemplateField,
    },

    /// A required or optional placeholder has an empty name.
    EmptyPlaceholder {
        /// Diagnostic code whose template failed.
        code: String,
        /// Message or help field being rendered.
        field: TemplateField,
    },

    /// A placeholder name consists entirely of ASCII digits.
    PositionalPlaceholder {
        /// Diagnostic code whose template failed.
        code: String,
        /// Message or help field being rendered.
        field: TemplateField,
        /// Unresolved or rejected placeholder name, without braces.
        placeholder: String,
    },
}

impl std::fmt::Display for DiagnosticTemplateRenderError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::MissingPlaceholder { .. } => "diagnostic template placeholder is missing",
            Self::UnclosedPlaceholder { .. } => "diagnostic template placeholder is unclosed",
            Self::EmptyPlaceholder { .. } => "diagnostic template placeholder is empty",
            Self::PositionalPlaceholder { .. } => "diagnostic template uses positional placeholder",
        })
    }
}

impl std::error::Error for DiagnosticTemplateRenderError {}

/// Failure to read, deserialize, inherit, or validate a pack.
///
/// Loading returns no partial pack. `Display` summarizes validation without
/// enumerating issues; use `format_locale_pack_load_error` for those details.
/// Only `Read`, `Toml`, and the shard variants expose a chained error source.
#[derive(Debug)]
pub enum LocalePackLoadError {
    /// A pack file could not be read as UTF-8 text.
    Read {
        /// File whose read failed.
        path: PathBuf,
        /// Underlying filesystem or UTF-8 decoding error.
        source: std::io::Error,
    },

    /// Recursive inheritance revisited a path already being loaded.
    InheritanceCycle {
        /// Revisited path, canonicalized when the filesystem allows it.
        path: PathBuf,
    },

    /// The computed non-Latin parent path is not a file.
    InheritedPackNotFound {
        /// Child pack that requested the missing parent.
        path: PathBuf,
        /// Parent identifier from the child's metadata, not the computed path.
        parent: String,
    },

    /// TOML syntax or schema deserialization failed before pack validation.
    Toml(toml::de::Error),

    /// A `diagnostics/*.toml` shard beside `pack.toml` repeats a code already
    /// declared by `pack.toml` or an earlier shard.
    DuplicateDiagnosticShardCode {
        /// Shard file that repeats the code.
        path: PathBuf,
        /// Repeated diagnostic code.
        code: String,
    },

    /// A `diagnostics/*.toml` shard beside `pack.toml` declares a top-level
    /// key other than `diagnostics`.
    UnexpectedDiagnosticShardSection {
        /// Shard file that declares the key.
        path: PathBuf,
        /// Offending top-level key.
        key: String,
    },

    /// A `diagnostics/*.toml` shard beside `pack.toml` is not a TOML table of
    /// `[diagnostics.<code>]` message/help rows.
    DiagnosticShardToml {
        /// Shard file that failed to parse.
        path: PathBuf,
        /// Underlying TOML syntax or row-schema error.
        source: toml::de::Error,
    },

    /// Accumulated validation defects; loaders produce a nonempty list.
    Validation(Vec<LocalePackIssue>),
}

impl std::fmt::Display for LocalePackLoadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Read { path, source } => {
                write!(f, "cannot read reader pack '{}': {source}", path.display())
            }
            Self::InheritanceCycle { path } => {
                write!(
                    f,
                    "reader pack inheritance cycle includes '{}'",
                    path.display()
                )
            }
            Self::InheritedPackNotFound { path, parent } => {
                write!(
                    f,
                    "reader pack '{}' inherits missing parent '{parent}'",
                    path.display()
                )
            }
            Self::Toml(_) => f.write_str("reader pack TOML is invalid"),
            Self::DuplicateDiagnosticShardCode { path, code } => write!(
                f,
                "diagnostic shard '{}' repeats diagnostic code '{code}'",
                path.display()
            ),
            Self::UnexpectedDiagnosticShardSection { path, key } => write!(
                f,
                "diagnostic shard '{}' declares top-level key '{key}'; only [diagnostics.*] is allowed",
                path.display()
            ),
            Self::DiagnosticShardToml { path, .. } => write!(
                f,
                "diagnostic shard '{}' is not a table of [diagnostics.<code>] rows",
                path.display()
            ),
            Self::Validation(_) => f.write_str("reader pack validation failed"),
        }
    }
}

impl std::error::Error for LocalePackLoadError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Read { source, .. } => Some(source),
            Self::Toml(source) => Some(source),
            Self::DiagnosticShardToml { source, .. } => Some(source),
            _ => None,
        }
    }
}

/// Assemble a Latin reader scaffold and its lookups from the live compiler registries.
///
/// Does no file I/O and does not load the installed `la` pack. Keyword/type
/// rows include spelling disambiguations; library and intrinsic sections are
/// empty, and diagnostic messages are stable codes rather than translations.
/// LLM exemplar references are carried without existence checks. Construction
/// rebuilds caches but does not call pack validation.
#[must_use]
pub fn latin_locale_pack() -> LocalePack {
    // Registry identity is not always a Latin source spelling: `own` / `copy`
    // project to `penes` / `exemplum`, and the writable parameter marker `in`
    // shares `varia` with writable locals. Scan keys likewise need their
    // reader spellings rather than the registry's `scan_` prefixes.
    const LATIN_KEYWORD_SPELLINGS: &[(&str, &str)] = &[
        ("own", "penes"),
        ("copy", "exemplum"),
        ("in", "varia"),
        ("nonnumerus", "NaN"),
        ("scan", "scan"),
        ("scan_order", "order"),
        ("scan_total", "total"),
        ("scan_inclusive", "inclusive"),
        ("scan_exclusive", "exclusive"),
    ];

    let keywords = keyword_specs()
        .iter()
        .map(|spec| {
            let canonical = LATIN_KEYWORD_SPELLINGS
                .iter()
                .find_map(|&(key, latin)| (key == spec.text).then_some(latin))
                .unwrap_or(spec.text);
            (
                spec.text.to_string(),
                KeywordBinding {
                    key: spec.text.to_string(),
                    canonical: canonical.to_string(),
                    aliases: Vec::new(),
                },
            )
        })
        .collect();

    let mut types = latin_spec_type_bindings();
    insert_latin_extra_types(&mut types);

    let mut pack = LocalePack {
        metadata: LocalePackMetadata {
            id: "la".to_string(),
            schema_version: LOCALE_PACK_SCHEMA_VERSION,
            inherits: None,
            fallback: Vec::new(),
        },
        keywords,
        types,
        library_members: BTreeMap::new(),
        library_member_surfaces: BTreeMap::new(),
        intrinsics: BTreeMap::new(),
        deprecated: DeprecatedSpellings::default(),
        deprecated_library_members: BTreeMap::new(),
        diagnostics: latin_diagnostic_templates(),
        llm: LlmArtifacts {
            system_prompt_snippet:
                "Emit canonical Latin Faber source using the registered Latin keywords and glyphs."
                    .to_string(),
            exemplars: vec!["corpus/reference/keyword/incipit/salve-munde.fab".to_string()],
        },
        deprecated_parse_issues: Vec::new(),
        keyword_surfaces: HashMap::new(),
        type_surfaces: HashMap::new(),
        keyword_fallbacks: Vec::new(),
        type_fallbacks: Vec::new(),
        keyword_folded_spellings: Vec::new(),
        suggestion_input_len_min: 0,
        suggestion_input_len_max: 0,
        suggestion_memo: SuggestionMemoHandle::default(),
        keyword_latin_key_by_spelling: HashMap::new(),
        type_binding_by_spelling: HashMap::new(),
        intrinsic_surfaces: HashMap::new(),
        intrinsic_canonical_by_surface: HashMap::new(),
        sermo_view_canonical_by_surface: HashMap::new(),
        deprecated_keywords_by_spelling: HashMap::new(),
        deprecated_types_by_spelling: HashMap::new(),
        deprecated_intrinsics_by_surface: HashMap::new(),
        deprecated_sermo_views_by_surface: HashMap::new(),
    };
    pack.rebuild_surfaces();
    pack
}

/// Build primitive, collection, and tensor rows without collapsing registry aliases.
///
/// Rows remain keyed by registry text even when multiple keys denote one kind;
/// `build_type_surfaces` later selects the emission spelling for that kind.
fn latin_spec_type_bindings() -> BTreeMap<String, TypeBinding> {
    let mut types = BTreeMap::new();
    for spec in primitive_type_specs() {
        // Retain the scaffold's `_t` disambiguation for `modulus` so emission
        // and reparsing with this same pack use a registered type spelling.
        // Keyword/type validation is separate and does not itself require
        // cross-section uniqueness.
        let canonical = match spec.text {
            // The null type `nihil` stays unsuffixed; the null value's
            // canonical keyword spelling is `nulla`.
            "modulus" => "modulus_t".to_owned(),
            text => text.to_owned(),
        };
        let entry = TypeBinding {
            key: spec.text.to_string(),
            canonical,
            aliases: Vec::new(),
            kind: TypeBindingKind::Primitive(spec.primitive),
        };
        types.insert(spec.text.to_string(), entry);
    }
    for spec in collection_type_specs() {
        let canonical = spec.text.to_owned();
        let entry = TypeBinding {
            key: spec.text.to_string(),
            canonical,
            aliases: Vec::new(),
            kind: TypeBindingKind::Collection(spec.kind),
        };
        types.insert(spec.text.to_string(), entry);
    }
    for spec in tensor_family_type_specs() {
        // None of the six tensor-family spellings collide with a keyword
        // spelling, so the identity canonicals need no `_t` disambiguation.
        let entry = TypeBinding {
            key: spec.text.to_string(),
            canonical: spec.text.to_owned(),
            aliases: Vec::new(),
            kind: TypeBindingKind::TensorFamily(spec.kind),
        };
        types.insert(spec.text.to_string(), entry);
    }
    types
}

/// Extend the scaffold with compiler-owned families outside the base registries.
///
/// The modular family intentionally supersedes a primitive row at `modulus`.
/// Other special families supply stable keys used by pack coverage consumers.
fn insert_latin_extra_types(types: &mut BTreeMap<String, TypeBinding>) {
    // These rows select parameterized word families rather than primitive
    // IDs. In particular `modulus` replaces the earlier primitive row at the
    // same key while retaining its scaffold spelling disambiguation.
    for (key, canonical, kind) in [
        ("modulus", "modulus_t", TypeBindingKind::ModularWord),
        ("saturatus", "saturatus", TypeBindingKind::SaturatingWord),
        ("exactus", "exactus", TypeBindingKind::TrappingWord),
    ] {
        types.insert(
            key.to_owned(),
            TypeBinding {
                key: key.to_owned(),
                canonical: canonical.to_owned(),
                aliases: Vec::new(),
                kind,
            },
        );
    }
    for policy in BuiltinTensorEdgePolicy::ALL {
        let key = policy.latin().to_owned();
        types.insert(
            key.clone(),
            TypeBinding {
                key,
                canonical: policy.latin().to_owned(),
                aliases: Vec::new(),
                kind: TypeBindingKind::TensorEdgePolicy(policy),
            },
        );
    }
    // `trapped<R, T>` (builtin trap-result genus): the la reader surface is a
    // past participle of `intercipio` (`interceptum`), not the registry key.
    types.insert(
        "trapped".to_owned(),
        TypeBinding {
            key: "trapped".to_owned(),
            canonical: "interceptum".to_owned(),
            aliases: Vec::new(),
            kind: TypeBindingKind::Trapped,
        },
    );
    // The built-in fault unions keep their registry spelling in the la
    // scaffold: the implicit prelude registers the canonical names, and the
    // identity rows carry the same `[types]` keys every installed pack must
    // own (the en pack re-spells two families for its readers).
    for kind in crate::builtins::faults::FaultFamilyKind::ALL {
        types.insert(
            kind.latin().to_owned(),
            TypeBinding {
                key: kind.latin().to_owned(),
                canonical: kind.latin().to_owned(),
                aliases: Vec::new(),
                kind: TypeBindingKind::FaultFamily(kind),
            },
        );
    }
    // Identity rows so the la scaffold carries the same `[types]` keys every
    // installed pack must own (completeness gates compare key sets against
    // this scaffold).
    for (key, kind) in [
        (
            "filtrum",
            TypeBindingKind::Relational(RelationalTypeKind::Filtrum),
        ),
        (
            "series",
            TypeBindingKind::Relational(RelationalTypeKind::Series),
        ),
        (
            "census",
            TypeBindingKind::Relational(RelationalTypeKind::Census),
        ),
        ("signatus", TypeBindingKind::ParamSigned),
        ("insignatus", TypeBindingKind::ParamUnsigned),
        ("bits", TypeBindingKind::ParamBits),
        ("decimalis", TypeBindingKind::ParamDecimal),
        ("ratio", TypeBindingKind::Ratio),
        ("verba", TypeBindingKind::Words),
        ("paginae", TypeBindingKind::Pages),
        ("complexus", TypeBindingKind::Complex),
        (radix_lexer::RATIONAL_TYPE_KEY, TypeBindingKind::Rational),
        ("erratum", TypeBindingKind::Erratum),
        ("sermo", TypeBindingKind::Frame(FrameTypeKind::Sermo)),
        ("scrinium", TypeBindingKind::Frame(FrameTypeKind::Scrinium)),
        ("meus", TypeBindingKind::Frame(FrameTypeKind::Meus)),
        ("tuus", TypeBindingKind::Frame(FrameTypeKind::Tuus)),
    ] {
        types.insert(
            key.to_owned(),
            TypeBinding {
                key: key.to_owned(),
                canonical: key.to_owned(),
                aliases: Vec::new(),
                kind,
            },
        );
    }
}

/// Accumulate full reader-pack defects against the live registries.
///
/// Returns an empty vector when metadata, declared identities, keyword-group
/// closure, member/intrinsic scopes, template syntax, LLM presence, and raw
/// keyword/type spelling uniqueness pass. Missing whole sections or unmentioned
/// registry keys are not coverage errors, except for LLM requirements and
/// partially declared keyword groups. Collisions introduced by NFKC
/// normalization and collisions within a directional sermo view are not checked.
/// Matching map keys to each binding's `key` remains the caller's obligation.
/// Paths and placeholder argument coverage are not checked, caches are not
/// rebuilt, and the pack is not mutated.
#[must_use]
pub fn validate_locale_pack(pack: &LocalePack) -> Vec<LocalePackIssue> {
    let mut issues = Vec::new();

    validate_metadata(&pack.metadata, &mut issues);
    issues.extend(pack.deprecated_parse_issues.iter().cloned());
    validate_keywords(pack, &mut issues);
    validate_types(pack, &mut issues);
    validate_library_members(pack, &mut issues);
    validate_intrinsics(pack, &mut issues);
    validate_deprecated_spellings(pack, &mut issues);
    validate_diagnostics(pack, &mut issues);
    validate_llm(&pack.llm, &mut issues);
    validate_unique_spellings(pack, &mut issues);

    issues
}

/// Accumulate only metadata and library-member defects for a fragment.
///
/// An empty vector means those checks pass, not that the value is a valid full
/// reader pack. Other sections, inheritance files, and LLM artifacts are not
/// checked; this operation performs no I/O and does not rebuild caches.
#[must_use]
pub fn validate_library_member_pack(pack: &LocalePack) -> Vec<LocalePackIssue> {
    let mut issues = Vec::new();
    validate_metadata(&pack.metadata, &mut issues);
    issues.extend(pack.deprecated_parse_issues.iter().cloned());
    validate_library_members(pack, &mut issues);
    issues
}

/// Compile-time embedded text of `locale/registry.toml`.
pub const EMBEDDED_LOCALE_REGISTRY_TOML: &str = include_str!("../../../locale/registry.toml");

/// Schema version required by `locale/registry.toml`.
pub const LOCALE_REGISTRY_SCHEMA_VERSION: u32 = 1;

/// Role of an installed reader locale pack in `locale/registry.toml`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum LocaleRole {
    /// Core product/canonical pack (`en`, `la`).
    Core,
    /// Translated reader locale pack.
    Translated,
}

/// One installed reader locale entry declared in `locale/registry.toml`.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LocaleRegistryEntry {
    /// Exact BCP-47 locale pack identifier (directory name under `locale/`).
    pub id: String,
    /// Whether this pack is a core pack or a translated pack.
    pub role: LocaleRole,
    /// Whether `LOCALE002` auto-detection probes this pack on untagged input.
    pub detectable: bool,
    /// Whether `scripta/grammar-pipeline.py --render-locales` renders `grammar/EBNF.<id>.md`.
    pub render_ebnf: bool,
}

/// Parsed manifest of installed reader locale packs (`locale/registry.toml`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LocaleRegistry {
    /// Schema revision checked by [`load_locale_registry_from_str`].
    pub schema_version: u32,
    /// Ordered list of installed reader locale packs.
    #[serde(default)]
    pub locales: Vec<LocaleRegistryEntry>,
}

impl LocaleRegistry {
    /// All installed locale IDs in registry display order.
    #[must_use]
    pub fn all_ids(&self) -> Vec<&str> {
        self.locales.iter().map(|entry| entry.id.as_str()).collect()
    }

    /// Installed core locale IDs (`en` and `la`).
    #[must_use]
    pub fn core_ids(&self) -> Vec<&str> {
        self.locales
            .iter()
            .filter(|entry| entry.role == LocaleRole::Core)
            .map(|entry| entry.id.as_str())
            .collect()
    }

    /// Installed translated locale IDs (excluding `core` packs `en` and `la`).
    #[must_use]
    pub fn translated_ids(&self) -> Vec<&str> {
        self.locales
            .iter()
            .filter(|entry| entry.role == LocaleRole::Translated)
            .map(|entry| entry.id.as_str())
            .collect()
    }

    /// Installed non-Latin locale IDs (`en` plus all translated packs).
    #[must_use]
    pub fn non_latin_ids(&self) -> Vec<&str> {
        self.locales
            .iter()
            .filter(|entry| entry.id != "la")
            .map(|entry| entry.id.as_str())
            .collect()
    }

    /// Installed locale IDs probed by `LOCALE002` auto-detection (core packs first,
    /// then translated packs in registry order).
    #[must_use]
    pub fn detectable_ids(&self) -> Vec<&str> {
        let mut ids: Vec<&str> = self
            .locales
            .iter()
            .filter(|entry| entry.detectable && entry.role == LocaleRole::Core)
            .map(|entry| entry.id.as_str())
            .collect();
        ids.extend(
            self.locales
                .iter()
                .filter(|entry| entry.detectable && entry.role == LocaleRole::Translated)
                .map(|entry| entry.id.as_str()),
        );
        ids
    }

    /// Installed locale IDs for which `grammar/EBNF.<id>.md` is generated.
    #[must_use]
    pub fn ebnf_ids(&self) -> Vec<&str> {
        self.locales
            .iter()
            .filter(|entry| entry.render_ebnf)
            .map(|entry| entry.id.as_str())
            .collect()
    }
}

/// Parse and validate a `locale/registry.toml` document.
///
/// # Errors
///
/// Returns an error description if the TOML fails to parse, uses an unsupported
/// `schema_version`, declares no locales, or contains an empty or duplicate `id`.
pub fn load_locale_registry_from_str(source: &str) -> Result<LocaleRegistry, String> {
    let registry: LocaleRegistry =
        toml::from_str(source).map_err(|err| format!("parse locale registry: {err}"))?;
    if registry.schema_version != LOCALE_REGISTRY_SCHEMA_VERSION {
        return Err(format!(
            "unsupported locale registry schema_version {} (expected {LOCALE_REGISTRY_SCHEMA_VERSION})",
            registry.schema_version
        ));
    }
    if registry.locales.is_empty() {
        return Err("locale registry declares no locales".to_owned());
    }
    let mut seen = BTreeSet::new();
    for entry in &registry.locales {
        if entry.id.trim().is_empty() {
            return Err("locale registry contains an empty locale id".to_owned());
        }
        if !seen.insert(entry.id.as_str()) {
            return Err(format!("locale registry repeats locale id {:?}", entry.id));
        }
    }
    Ok(registry)
}

/// One build-time-validated installed reader locale entry from `locale/registry.toml`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InstalledLocaleSpec {
    /// Exact BCP-47 locale pack identifier (directory name under `locale/`).
    pub id: &'static str,
    /// Whether this pack is a core pack or a translated pack.
    pub role: LocaleRole,
    /// Whether `LOCALE002` auto-detection probes this pack on untagged input.
    pub detectable: bool,
    /// Whether `scripta/grammar-pipeline.py --render-locales` renders `grammar/EBNF.<id>.md`.
    pub render_ebnf: bool,
}

include!(concat!(env!("OUT_DIR"), "/installed_locale_registry.rs"));

/// Cached process-wide view of the build-time-validated `locale/registry.toml`.
#[must_use]
pub fn installed_locale_registry() -> &'static LocaleRegistry {
    static REGISTRY: OnceLock<LocaleRegistry> = OnceLock::new();
    REGISTRY.get_or_init(|| LocaleRegistry {
        schema_version: LOCALE_REGISTRY_SCHEMA_VERSION,
        locales: INSTALLED_LOCALE_SPECS
            .iter()
            .map(|spec| LocaleRegistryEntry {
                id: spec.id.to_owned(),
                role: spec.role,
                detectable: spec.detectable,
                render_ebnf: spec.render_ebnf,
            })
            .collect(),
    })
}

/// Compile-time workspace `locale` directory, relative to this crate's manifest.
///
/// Constructs a path without filesystem access, normalization, or an existence
/// guarantee. Installed binaries may no longer have this source checkout, so
/// discovery callers must check availability before selecting it.
#[must_use]
pub fn workspace_locale_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../locale")
}

/// Construct `workspace_locale_root()/locale_id/pack.toml` without reading it.
///
/// `locale_id` is joined as a path component without validation or containment
/// checks; callers needing a locale identifier rather than an arbitrary path
/// must establish that policy before calling.
#[must_use]
pub fn workspace_locale_pack_path(locale_id: &str) -> PathBuf {
    workspace_locale_root().join(locale_id).join("pack.toml")
}

/// Construct `package_root/locale/locale_id/pack.toml` without reading it.
///
/// Neither argument is canonicalized, checked for existence, or confined to
/// the package root. Callers must supply an appropriate locale identifier.
#[must_use]
pub fn library_locale_pack_path(package_root: impl AsRef<Path>, locale_id: &str) -> PathBuf {
    package_root
        .as_ref()
        .join("locale")
        .join(locale_id)
        .join("pack.toml")
}

/// Load `{package_root}/locale/{locale_id}/pack.toml` when the file exists.
///
/// # Errors
///
/// Returns [`LocalePackLoadError`] when the file exists but cannot be loaded
/// as a member fragment. Any path for which `Path::is_file` is false is
/// `Ok(None)`, including absent files, directories, and metadata-query failures.
/// Callers can keep canonical names for libraries without a fragment; this
/// loader does not decide import fallback policy.
pub fn load_library_locale_pack(
    package_root: impl AsRef<Path>,
    locale_id: &str,
) -> Result<Option<LocalePack>, LocalePackLoadError> {
    let path = library_locale_pack_path(package_root, locale_id);
    if !path.is_file() {
        return Ok(None);
    }
    LocalePack::from_library_members_path(path).map(Some)
}

/// Merge every present library-owned pack for `pack.metadata.id` into `pack`.
///
/// Roots are deduplicated by canonical path when possible, otherwise by their
/// supplied path. Missing/non-file fragments are skipped. In iteration order,
/// later fragments replace earlier rows for the same identity/member key.
/// Metadata and reader keyword/type/intrinsic rows are not changed, and merged
/// member scopes are not revalidated for cross-fragment collisions.
///
/// # Errors
///
/// Returns the first [`LocalePackLoadError`] from a present fragment. Already
/// merged fragments remain installed on error: this operation is not atomic.
pub fn merge_library_locale_packs(
    pack: &mut LocalePack,
    package_roots: impl IntoIterator<Item = impl AsRef<Path>>,
) -> Result<(), LocalePackLoadError> {
    let locale_id = pack.metadata.id.clone();
    let mut seen = BTreeSet::new();
    for root in package_roots {
        let root = root.as_ref();
        let key = normalize_locale_pack_path(root);
        if !seen.insert(key.clone()) {
            continue;
        }
        if let Some(fragment) = load_library_locale_pack(&key, &locale_id)? {
            pack.merge_library_members_from(&fragment);
        }
    }
    Ok(())
}

/// Format a load error so validation issues are visible (the `Display` for
/// [`LocalePackLoadError::Validation`] is only the summary line).
#[must_use]
pub fn format_locale_pack_load_error(err: &LocalePackLoadError) -> String {
    match err {
        LocalePackLoadError::Validation(issues) => {
            let details = issues
                .iter()
                .map(|issue| format!("{issue:?}"))
                .collect::<Vec<_>>()
                .join("; ");
            format!("reader pack validation failed ({details})")
        }
        other => other.to_string(),
    }
}

/// Fold suggestion text by NFKC, canonical decomposition, then removing marks.
///
/// Two spellings with the same key are accent/width-equivalent, which is the
/// phase-1 match of [`LocalePack::keyword_suggestion`]. Diagnostics layers use
/// the same fold to tell that match apart from an edit-distance suggestion.
/// Case is preserved; this is suggestion matching, not exact-source acceptance.
/// Empty input returns an empty owned string.
#[must_use]
pub fn suggestion_key(text: &str) -> String {
    text.nfkc()
        .nfd()
        .filter(|ch| !is_combining_mark(*ch))
        .collect()
}

/// Largest number of distinct identifier texts one memo retains. Past it,
/// results are computed but not stored, so a long-lived process (a language
/// server fed unbounded distinct identifiers) cannot grow the memo forever.
const SUGGESTION_MEMO_CAPACITY: usize = 1 << 16;

/// Process-wide memo of `keyword_suggestion` results for one folded spelling
/// table. The result is a pure function of (table, text), so packs that carry
/// the same table share one memo and packs that differ never do.
#[derive(Default)]
struct SuggestionMemo {
    entries: Mutex<HashMap<String, Option<String>>>,
    /// Number of uncached computations, for the call-count test.
    #[cfg(test)]
    computed: std::sync::atomic::AtomicUsize,
}

impl SuggestionMemo {
    /// Cache hits and misses without holding the mutex during distance work.
    ///
    /// Poisoned locks retain their inner data rather than turning a performance
    /// cache into a compiler failure. At capacity, existing hits remain usable
    /// and new texts compute normally without retention; there is no eviction.
    fn get_or_compute(
        &self,
        text: &str,
        compute: impl FnOnce() -> Option<String>,
    ) -> Option<String> {
        if let Some(hit) = self
            .entries
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(text)
        {
            return hit.clone();
        }
        // The lock is released while computing; two threads racing on one
        // text compute the same pure value and the later insert is identical.
        let value = compute();
        #[cfg(test)]
        self.computed
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let mut entries = self.entries.lock().unwrap_or_else(PoisonError::into_inner);
        if entries.len() < SUGGESTION_MEMO_CAPACITY {
            entries.insert(text.to_owned(), value.clone());
        }
        value
    }
}

/// Pack field wrapper: equality ignores the memo (derived data) and cloning
/// shares it (same table by construction).
#[derive(Clone, Default)]
struct SuggestionMemoHandle(Arc<SuggestionMemo>);

impl std::fmt::Debug for SuggestionMemoHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("SuggestionMemoHandle")
    }
}

impl PartialEq for SuggestionMemoHandle {
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}

impl Eq for SuggestionMemoHandle {}

/// The shared memo for a folded spelling table: one per distinct
/// `(canonical, folded)` sequence in the process.
///
/// Tables and their memos remain registered for the process lifetime; only the
/// number of text entries within each memo is bounded, not the number of tables.
fn suggestion_memo_for(spellings: &[KeywordFoldedSpelling]) -> SuggestionMemoHandle {
    type TableKey = Vec<(String, String)>;
    static MEMOS: OnceLock<Mutex<HashMap<TableKey, Arc<SuggestionMemo>>>> = OnceLock::new();
    let key: TableKey = spellings
        .iter()
        .map(|spelling| (spelling.canonical.clone(), spelling.folded.clone()))
        .collect();
    let mut memos = MEMOS
        .get_or_init(Mutex::default)
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    SuggestionMemoHandle(Arc::clone(memos.entry(key).or_default()))
}

/// One pack spelling folded for suggestion matching.
#[derive(Debug, Clone, PartialEq, Eq)]
struct KeywordFoldedSpelling {
    /// Canonical surface returned when this spelling is the nearest hit.
    canonical: String,
    /// `suggestion_key` form of a canonical or alias spelling.
    folded: String,
    /// Char length of `folded` (cached for the length gate).
    folded_char_len: usize,
}

/// Owned suggestion plus its scalar-value edit distance, used for deterministic ranking.
struct KeywordSuggestionCandidate {
    canonical: String,
    distance: usize,
}

/// Build precomputed folded keyword spellings and the input-length window that
/// can still produce an edit-distance suggestion under the threshold rules.
///
/// Retired declaration and membership keywords are left out entirely: their
/// declaration or operator shape is refused, so a suggestion must never name one.
fn build_keyword_folded_spellings(
    keywords: &BTreeMap<String, KeywordBinding>,
) -> (Vec<KeywordFoldedSpelling>, usize, usize) {
    let mut folded_spellings = Vec::new();
    let mut input_len_min = usize::MAX;
    let mut input_len_max = 0usize;

    for binding in keywords.values() {
        if lookup_keyword_spec(&binding.key).is_some_and(|spec| {
            spec.is_retired_declaration()
                || matches!(spec.scope, radix_lexer::KeywordScope::Contextual(owners)
                    if owners.contains(&radix_lexer::KeywordOwner::RetiredMembership)
                        || owners.contains(&radix_lexer::KeywordOwner::RetiredTypeTest))
        }) {
            continue;
        }
        let surfaces = std::iter::once(binding.canonical.as_str())
            .chain(binding.aliases.iter().map(String::as_str));
        for surface in surfaces {
            let folded = suggestion_key(surface);
            let folded_char_len = folded.chars().count();
            input_len_min =
                input_len_min.min(folded_char_len.saturating_sub(SUGGESTION_EDIT_THRESHOLD));
            input_len_max = input_len_max.max(folded_char_len + SUGGESTION_EDIT_THRESHOLD);
            folded_spellings.push(KeywordFoldedSpelling {
                canonical: binding.canonical.clone(),
                folded,
                folded_char_len,
            });
        }
    }

    if folded_spellings.is_empty() {
        (folded_spellings, 0, 0)
    } else {
        (folded_spellings, input_len_min, input_len_max)
    }
}

/// Score one precomputed spelling when the pack-level length gate has already
/// passed. Returns `None` when the per-spelling length gate or distance
/// threshold rejects the candidate — without calling edit-distance on a length
/// miss.
fn keyword_suggestion_candidate(
    folded_input: &str,
    input_len: usize,
    spelling: &KeywordFoldedSpelling,
) -> Option<KeywordSuggestionCandidate> {
    let threshold = SUGGESTION_EDIT_THRESHOLD;
    if input_len.abs_diff(spelling.folded_char_len) > threshold {
        return None;
    }
    let distance = edit_distance(folded_input, &spelling.folded);
    (distance <= SUGGESTION_EDIT_THRESHOLD).then(|| KeywordSuggestionCandidate {
        canonical: spelling.canonical.clone(),
        distance,
    })
}

/// The whole edit budget for a spelling suggestion: one edit, short or long.
///
/// Two-edit matches are ordinary words as often as typos (`status` against the
/// English `static`, `suite` against `write`), so only an unambiguous
/// single-edit miss is suggested.
const SUGGESTION_EDIT_THRESHOLD: usize = 1;

/// Optimal string alignment distance over Unicode scalar values: Levenshtein
/// plus adjacent transposition.
///
/// Insertion, deletion, and substitution cost one, and a swap of two adjacent
/// characters also costs one (`whlie` against `while`). Empty strings work
/// through the initialized boundary row.
fn edit_distance(left: &str, right: &str) -> usize {
    let left: Vec<char> = left.chars().collect();
    let right: Vec<char> = right.chars().collect();
    let mut two_back = vec![0; right.len() + 1];
    let mut previous: Vec<usize> = (0..=right.len()).collect();
    let mut current = vec![0; right.len() + 1];

    for (left_index, left_ch) in left.iter().enumerate() {
        current[0] = left_index + 1;
        for (right_index, right_ch) in right.iter().enumerate() {
            let substitution = previous[right_index] + usize::from(left_ch != right_ch);
            let insertion = current[right_index] + 1;
            let deletion = previous[right_index + 1] + 1;
            let mut best = substitution.min(insertion).min(deletion);
            if left_index > 0
                && right_index > 0
                && *left_ch == right[right_index - 1]
                && left[left_index - 1] == *right_ch
            {
                best = best.min(two_back[right_index - 1] + 1);
            }
            current[right_index + 1] = best;
        }
        std::mem::swap(&mut two_back, &mut previous);
        std::mem::swap(&mut previous, &mut current);
    }

    previous[right.len()]
}

/// Use filesystem identity when available, otherwise retain the caller's path.
///
/// This best-effort canonicalization supports inheritance-cycle and duplicate-root
/// checks without converting an absent path into a separate normalization error.
fn normalize_locale_pack_path(path: &Path) -> PathBuf {
    path.canonicalize().unwrap_or_else(|_| path.to_path_buf())
}

/// Reject a path already on the current recursive inheritance stack.
///
/// This is an active-chain set, not a cache of all packs ever loaded.
fn begin_locale_pack_load(
    path: &Path,
    loading: &mut BTreeSet<PathBuf>,
) -> Result<(), LocalePackLoadError> {
    if loading.insert(path.to_path_buf()) {
        Ok(())
    } else {
        Err(LocalePackLoadError::InheritanceCycle {
            path: path.to_path_buf(),
        })
    }
}

/// Read one UTF-8 document, fold in its diagnostic shards, and deserialize it
/// without semantic validation.
///
/// Only read failures retain the path in their structured error; TOML errors
/// retain the deserializer's details instead.
fn read_locale_pack_toml(path: &Path) -> Result<ReaderPackToml, LocalePackLoadError> {
    let source = std::fs::read_to_string(path).map_err(|source| LocalePackLoadError::Read {
        path: path.to_path_buf(),
        source,
    })?;
    let mut document: ReaderPackToml =
        toml::from_str(&source).map_err(LocalePackLoadError::Toml)?;
    merge_diagnostic_shards(path, &mut document)?;
    Ok(document)
}

/// Directory holding the diagnostic shards of a directory-backed pack.
///
/// Only `<dir>/pack.toml` has a shard directory; other filenames (sibling
/// `<id>.toml` packs, fragments passed by other names) share their directory
/// with unrelated packs, so no `<dir>/diagnostics` is consulted for them.
fn diagnostic_shard_dir(path: &Path) -> Option<PathBuf> {
    if path.file_name()?.to_str() != Some("pack.toml") {
        None
    } else {
        Some(path.parent()?.join("diagnostics"))
    }
}

/// Merge the `[diagnostics.<code>]` rows of `<dir>/diagnostics/*.toml` into a
/// `pack.toml` document.
///
/// Shards are read in sorted filename order and own `[diagnostics.*]` only.
/// Loading fails when a code repeats across `pack.toml` and a shard or across
/// two shards, when a shard carries another top-level key, or when a shard is
/// unreadable or malformed. A repeated key inside one code is malformed TOML,
/// and a nested `issues` table is refused by the row schema. A pack without a
/// shard directory loads exactly as before.
fn merge_diagnostic_shards(
    path: &Path,
    document: &mut ReaderPackToml,
) -> Result<(), LocalePackLoadError> {
    let Some(dir) = diagnostic_shard_dir(path) else {
        return Ok(());
    };

    let entries = match std::fs::read_dir(&dir) {
        Ok(entries) => entries,
        Err(source) if source.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(source) => {
            return Err(LocalePackLoadError::Read { path: dir, source });
        }
    };
    let mut shards = Vec::new();
    for entry in entries {
        let shard = entry
            .map_err(|source| LocalePackLoadError::Read {
                path: dir.clone(),
                source,
            })?
            .path();
        if shard.extension().is_some_and(|ext| ext == "toml") {
            shards.push(shard);
        }
    }
    shards.sort();

    for shard in shards {
        for (code, row) in read_diagnostic_shard(&shard)? {
            if document.diagnostics.contains_key(&code) {
                return Err(LocalePackLoadError::DuplicateDiagnosticShardCode {
                    path: shard,
                    code,
                });
            }
            document.diagnostics.insert(code, row);
        }
    }
    Ok(())
}

/// Read one diagnostic shard: a `diagnostics` table of `<code>` rows.
///
/// An empty shard contributes no rows. Every failure names the shard file.
fn read_diagnostic_shard(
    path: &Path,
) -> Result<BTreeMap<String, DiagnosticTemplateToml>, LocalePackLoadError> {
    let source = std::fs::read_to_string(path).map_err(|source| LocalePackLoadError::Read {
        path: path.to_path_buf(),
        source,
    })?;
    let mut table: toml::Table =
        toml::from_str(&source).map_err(|source| LocalePackLoadError::DiagnosticShardToml {
            path: path.to_path_buf(),
            source,
        })?;

    if let Some(key) = table.keys().find(|key| key.as_str() != "diagnostics") {
        return Err(LocalePackLoadError::UnexpectedDiagnosticShardSection {
            path: path.to_path_buf(),
            key: key.clone(),
        });
    }
    // TOML refuses a repeated top-level key, so at most one `diagnostics` exists.
    let Some(rows) = table.remove("diagnostics") else {
        return Ok(BTreeMap::new());
    };
    rows.try_into()
        .map_err(|source| LocalePackLoadError::DiagnosticShardToml {
            path: path.to_path_buf(),
            source,
        })
}

/// Reject unresolved exemplar files relative to this document, before inheritance.
fn validate_local_exemplar_paths(
    path: &Path,
    pack: &LocalePack,
) -> Result<(), LocalePackLoadError> {
    let base_dir = path.parent().unwrap_or_else(|| Path::new("."));
    let issues = validate_exemplar_paths(base_dir, &pack.llm);
    if issues.is_empty() {
        Ok(())
    } else {
        Err(LocalePackLoadError::Validation(issues))
    }
}

/// Extract a file-loading parent; Latin inheritance is policy, not a parent read.
fn inherited_parent_id(pack: &LocalePack) -> Option<&str> {
    match pack.metadata.inherits.as_deref() {
        Some("la") | None => None,
        Some(parent_id) => Some(parent_id),
    }
}

/// Resolve a parent using the directory layout of the requesting pack.
///
/// `<root>/<id>/pack.toml` selects a sibling `<parent>/pack.toml`; other filenames
/// select `<parent>.toml` beside the child. Parent text is not path-sanitized.
fn inherited_pack_path(path: &Path, parent_id: &str) -> PathBuf {
    let Some(dir) = path.parent() else {
        return PathBuf::from(parent_id);
    };

    if path.file_name().and_then(|name| name.to_str()) == Some("pack.toml")
        && let Some(root) = dir.parent()
    {
        return root.join(parent_id).join("pack.toml");
    }

    dir.join(format!("{parent_id}.toml"))
}

/// Overlay whole child rows on parent maps, preserving child metadata and LLM data.
///
/// Member maps merge within each library identity. Diagnostic replacement is
/// at code-row granularity, so a child code row does not inherit parent issue
/// children or help. Rebuild caches only after all inherited rows are finalized.
fn merge_inherited_pack(parent: LocalePack, mut child: LocalePack) -> LocalePack {
    let mut keywords = parent.keywords;
    keywords.extend(child.keywords);
    child.keywords = keywords;

    let mut types = parent.types;
    types.extend(child.types);
    child.types = types;

    let mut library_members = parent.library_members;
    for (identity, members) in child.library_members {
        library_members.entry(identity).or_default().extend(members);
    }
    child.library_members = library_members;

    let mut library_member_surfaces = parent.library_member_surfaces;
    for (identity, members) in child.library_member_surfaces {
        library_member_surfaces
            .entry(identity)
            .or_default()
            .extend(members);
    }
    child.library_member_surfaces = library_member_surfaces;

    let mut intrinsics = parent.intrinsics;
    intrinsics.extend(child.intrinsics);
    child.intrinsics = intrinsics;

    let mut deprecated = parent.deprecated;
    deprecated.keywords.extend(child.deprecated.keywords);
    deprecated.types.extend(child.deprecated.types);
    deprecated.intrinsics.extend(child.deprecated.intrinsics);
    child.deprecated = deprecated;

    let mut deprecated_library_members = parent.deprecated_library_members;
    for (identity, members) in child.deprecated_library_members {
        deprecated_library_members
            .entry(identity)
            .or_default()
            .extend(members);
    }
    child.deprecated_library_members = deprecated_library_members;

    let mut deprecated_parse_issues = parent.deprecated_parse_issues;
    deprecated_parse_issues.extend(child.deprecated_parse_issues);
    child.deprecated_parse_issues = deprecated_parse_issues;

    let mut diagnostics = parent.diagnostics;
    diagnostics.extend(child.diagnostics);
    child.diagnostics = diagnostics;

    // WHY: merged keyword/type rows differ from either parent or child alone, so
    // the surface caches must be rebuilt against the merged surface.
    child.rebuild_surfaces();
    child
}

/// Return ownership only if full validation passes; do not expose a partial pack.
fn validate_loaded_locale_pack(pack: LocalePack) -> Result<LocalePack, LocalePackLoadError> {
    let issues = validate_locale_pack(&pack);
    if issues.is_empty() {
        Ok(pack)
    } else {
        Err(LocalePackLoadError::Validation(issues))
    }
}

/// Check nonblank identity, exact schema revision, and direct self-references.
///
/// Other fallback identifiers and path syntax are not resolved or constrained.
fn validate_metadata(metadata: &LocalePackMetadata, issues: &mut Vec<LocalePackIssue>) {
    if metadata.id.trim().is_empty() {
        issues.push(LocalePackIssue::EmptyPackId);
    }
    if metadata.schema_version != LOCALE_PACK_SCHEMA_VERSION {
        issues.push(LocalePackIssue::UnsupportedSchemaVersion {
            found: metadata.schema_version,
            expected: LOCALE_PACK_SCHEMA_VERSION,
        });
    }
    if metadata.inherits.as_deref() == Some(metadata.id.as_str()) {
        issues.push(LocalePackIssue::SelfInherits {
            id: metadata.id.clone(),
        });
    }
    if metadata
        .fallback
        .iter()
        .any(|fallback| fallback == &metadata.id)
    {
        issues.push(LocalePackIssue::SelfFallback {
            id: metadata.id.clone(),
        });
    }
}

/// Check declared keyword identities, then close every partially localized group.
fn validate_keywords(pack: &LocalePack, issues: &mut Vec<LocalePackIssue>) {
    let localized_tokens = localized_keyword_tokens(pack, issues);
    validate_keyword_groups(&localized_tokens, issues);
}

/// Collect known keyword identities while retaining unknown-key issues.
///
/// The set uses token identities, not spellings, so registry synonyms can satisfy
/// the same group's token-shaped member.
fn localized_keyword_tokens(
    pack: &LocalePack,
    issues: &mut Vec<LocalePackIssue>,
) -> BTreeSet<String> {
    pack.keywords
        .values()
        .filter_map(|binding| validate_keyword_binding(binding, issues))
        .collect()
}

/// Map a known registry key to its group-completeness identity, or record a miss.
fn validate_keyword_binding(
    binding: &KeywordBinding,
    issues: &mut Vec<LocalePackIssue>,
) -> Option<String> {
    let Some(spec) = lookup_keyword_spec(&binding.key) else {
        issues.push(LocalePackIssue::UnknownKeyword {
            key: binding.key.clone(),
        });
        return None;
    };
    Some(keyword_localized_name(spec))
}

/// The pack-localization identity of a keyword row: the token Debug name for
/// token-shaped keywords, or a synthetic `__ctx__{key}` name for tokenless
/// (contextual) keywords. Both the binding validator and keyword-group
/// completeness use this so tokenless group members (`si`/`sin`/`secus`, …)
/// still participate in group validation.
fn keyword_localized_name(spec: &KeywordSpec) -> String {
    spec.token_kind
        .as_ref()
        .map_or_else(|| format!("__ctx__{}", spec.text), keyword_token_name)
}

/// Check each registry group's all-or-none localization requirement.
fn validate_keyword_groups(localized_tokens: &BTreeSet<String>, issues: &mut Vec<LocalePackIssue>) {
    for group in keyword_group_specs() {
        validate_keyword_group(group, localized_tokens, issues);
    }
}

/// Require the remaining members only when at least one group identity is present.
///
/// Entirely absent groups are legal partial packs; this is not a coverage gate.
fn validate_keyword_group(
    group: &KeywordGroupSpec,
    localized_tokens: &BTreeSet<String>,
    issues: &mut Vec<LocalePackIssue>,
) {
    let members: Vec<(&'static str, String)> = group
        .members
        .iter()
        .map(|key| {
            let name = lookup_keyword_spec(key)
                .map_or_else(|| format!("__ctx__{key}"), keyword_localized_name);
            (*key, name)
        })
        .collect();

    if !members
        .iter()
        .any(|(_, name)| localized_tokens.contains(name))
    {
        return;
    }

    for (key, name) in members {
        if localized_tokens.contains(&name) {
            continue;
        }
        issues.push(LocalePackIssue::MissingKeywordGroupMember {
            group: group.id.to_string(),
            keyword: key.to_string(),
        });
    }
}

/// Use token debug names as internal set keys, never as reader source spellings.
fn keyword_token_name(token_kind: &TokenKind) -> String {
    format!("{token_kind:?}")
}

/// Validate every row's key/kind agreement without requiring full type coverage.
fn validate_types(pack: &LocalePack, issues: &mut Vec<LocalePackIssue>) {
    for binding in pack.types.values() {
        validate_type_binding(binding, issues);
    }
}

/// Reject unknown keys and known keys paired with a different semantic family.
fn validate_type_binding(binding: &TypeBinding, issues: &mut Vec<LocalePackIssue>) {
    match (type_binding_kind_for_key(&binding.key), binding.kind) {
        (Some(expected), found) if expected == found => {}
        _ => issues.push(LocalePackIssue::UnknownType {
            key: binding.key.clone(),
        }),
    }
}

/// Check required identity/member names and raw surfaces within each owner scope.
///
/// Kind is part of lookup identity but deliberately absent from the collision
/// scope: fields and methods on one owner cannot reuse a surface. Distinct owners
/// or module identities can. No provider interface is loaded to verify membership.
fn validate_library_members(pack: &LocalePack, issues: &mut Vec<LocalePackIssue>) {
    for (identity, members) in &pack.library_members {
        if identity.provider.trim().is_empty() {
            issues.push(LocalePackIssue::InvalidLibraryMemberMapping {
                interface: identity.display_key(),
                field: "provider".to_owned(),
            });
        }
        if identity.module_path.is_empty()
            || identity
                .module_path
                .iter()
                .any(|part| part.trim().is_empty())
        {
            issues.push(LocalePackIssue::InvalidLibraryMemberMapping {
                interface: identity.display_key(),
                field: "module_path".to_owned(),
            });
        }

        let mut surfaces: BTreeSet<(Option<String>, String)> = BTreeSet::new();
        for (key, primary_surface) in members {
            if key.canonical.trim().is_empty() {
                issues.push(LocalePackIssue::InvalidLibraryMemberMapping {
                    interface: identity.display_key(),
                    field: "canonical".to_owned(),
                });
            }
            if key
                .owner
                .as_deref()
                .is_some_and(|owner| owner.trim().is_empty())
            {
                issues.push(LocalePackIssue::InvalidLibraryMemberMapping {
                    interface: identity.display_key(),
                    field: "owner".to_owned(),
                });
            }

            let declared = pack
                .library_member_surfaces
                .get(identity)
                .and_then(|rows| rows.get(key))
                .map_or(std::slice::from_ref(primary_surface), Vec::as_slice);
            for surface in declared {
                if surface.trim().is_empty() {
                    issues.push(LocalePackIssue::InvalidLibraryMemberMapping {
                        interface: identity.display_key(),
                        field: "surface".to_owned(),
                    });
                }

                let scope = (key.owner.clone(), surface.clone());
                if !surfaces.insert(scope) {
                    issues.push(LocalePackIssue::DuplicateLibraryMemberSurface {
                        interface: identity.display_key(),
                        owner: key.owner.clone(),
                        surface: surface.clone(),
                    });
                }
            }
        }
    }

    for (identity, members) in &pack.deprecated_library_members {
        if identity.provider.trim().is_empty() {
            issues.push(LocalePackIssue::InvalidLibraryMemberMapping {
                interface: identity.display_key(),
                field: "provider".to_owned(),
            });
        }
        if identity.module_path.is_empty()
            || identity
                .module_path
                .iter()
                .any(|part| part.trim().is_empty())
        {
            issues.push(LocalePackIssue::InvalidLibraryMemberMapping {
                interface: identity.display_key(),
                field: "module_path".to_owned(),
            });
        }

        let mut active_nfkc: BTreeSet<(Option<String>, String)> = BTreeSet::new();
        if let Some(active_members) = pack.library_members.get(identity) {
            for (key, primary) in active_members {
                let declared = pack
                    .library_member_surfaces
                    .get(identity)
                    .and_then(|rows| rows.get(key))
                    .map_or(std::slice::from_ref(primary), Vec::as_slice);
                for surface in declared {
                    active_nfkc.insert((key.owner.clone(), surface.nfkc().collect()));
                }
            }
        }

        let mut deprecated_nfkc: BTreeSet<(Option<String>, String)> = BTreeSet::new();
        for (key, entries) in members {
            if key.canonical.trim().is_empty() {
                issues.push(LocalePackIssue::InvalidLibraryMemberMapping {
                    interface: identity.display_key(),
                    field: "canonical".to_owned(),
                });
            }
            if key
                .owner
                .as_deref()
                .is_some_and(|owner| owner.trim().is_empty())
            {
                issues.push(LocalePackIssue::InvalidLibraryMemberMapping {
                    interface: identity.display_key(),
                    field: "owner".to_owned(),
                });
            }
            for entry in entries {
                if entry.surface.trim().is_empty() {
                    issues.push(LocalePackIssue::InvalidLibraryMemberMapping {
                        interface: identity.display_key(),
                        field: "surface".to_owned(),
                    });
                    continue;
                }
                let normalized: String = entry.surface.nfkc().collect();
                let scope = (key.owner.clone(), normalized);
                if active_nfkc.contains(&scope) {
                    issues.push(LocalePackIssue::DeprecatedLibraryMemberCollidesWithActive {
                        interface: identity.display_key(),
                        owner: key.owner.clone(),
                        surface: entry.surface.clone(),
                    });
                }
                if !deprecated_nfkc.insert(scope) {
                    issues.push(LocalePackIssue::DuplicateDeprecatedLibraryMemberSurface {
                        interface: identity.display_key(),
                        owner: key.owner.clone(),
                        surface: entry.surface.clone(),
                    });
                }
            }
        }
    }
}

/// Validate `[deprecated.*]` keyword, type, and intrinsic spelling tables.
///
/// Rejects empty aliases, unknown target registry keys, NFKC collisions with active
/// surfaces in the same table (or receiver/constructor/view scope for intrinsics),
/// and duplicate NFKC aliases within the same deprecated section.
fn validate_deprecated_spellings(pack: &LocalePack, issues: &mut Vec<LocalePackIssue>) {
    // Active keyword spellings (NFKC-normalized).
    let mut active_keywords: BTreeSet<String> = BTreeSet::new();
    for binding in pack.keywords.values() {
        active_keywords.insert(binding.canonical.nfkc().collect());
        for alias in &binding.aliases {
            active_keywords.insert(alias.nfkc().collect());
        }
    }
    let mut seen_dep_keywords: BTreeSet<String> = BTreeSet::new();
    for entry in pack.deprecated.keywords.values() {
        if entry.alias.trim().is_empty() {
            issues.push(LocalePackIssue::EmptyDeprecatedAlias {
                section: "keywords",
            });
            continue;
        }
        if lookup_keyword_spec(&entry.key).is_none() {
            issues.push(LocalePackIssue::UnknownKeyword {
                key: entry.key.clone(),
            });
        }
        let normalized: String = entry.alias.nfkc().collect();
        if active_keywords.contains(&normalized) {
            issues.push(LocalePackIssue::DeprecatedAliasCollidesWithActive {
                section: "keywords",
                alias: entry.alias.clone(),
            });
        }
        if !seen_dep_keywords.insert(normalized) {
            issues.push(LocalePackIssue::DuplicateDeprecatedSpelling {
                section: "keywords",
                alias: entry.alias.clone(),
            });
        }
    }

    // Active type spellings (NFKC-normalized).
    let mut active_types: BTreeSet<String> = BTreeSet::new();
    for binding in pack.types.values() {
        active_types.insert(binding.canonical.nfkc().collect());
        for alias in &binding.aliases {
            active_types.insert(alias.nfkc().collect());
        }
    }
    let mut seen_dep_types: BTreeSet<String> = BTreeSet::new();
    for entry in pack.deprecated.types.values() {
        if entry.alias.trim().is_empty() {
            issues.push(LocalePackIssue::EmptyDeprecatedAlias { section: "types" });
            continue;
        }
        if type_binding_kind_for_key(&entry.key).is_none() {
            issues.push(LocalePackIssue::UnknownType {
                key: entry.key.clone(),
            });
        }
        let normalized: String = entry.alias.nfkc().collect();
        if active_types.contains(&normalized) {
            issues.push(LocalePackIssue::DeprecatedAliasCollidesWithActive {
                section: "types",
                alias: entry.alias.clone(),
            });
        }
        if !seen_dep_types.insert(normalized) {
            issues.push(LocalePackIssue::DuplicateDeprecatedSpelling {
                section: "types",
                alias: entry.alias.clone(),
            });
        }
    }

    // Active intrinsic spellings per family/sermo-view (NFKC-normalized).
    let mut active_intrinsics_by_family: HashMap<IntrinsicReceiver, BTreeSet<String>> =
        HashMap::new();
    let mut active_sermo_views: HashMap<SermoViewKind, BTreeSet<String>> = HashMap::new();
    for (key, binding) in &pack.intrinsics {
        let spellings: Vec<String> = std::iter::once(&binding.canonical)
            .chain(binding.aliases.iter())
            .map(|s| s.nfkc().collect())
            .collect();
        for row in INTRINSICS.iter() {
            if row.faber_name == key {
                active_intrinsics_by_family
                    .entry(row.receiver)
                    .or_default()
                    .extend(spellings.iter().cloned());
            }
        }
        for row in SERMO_VIEW_METHODS {
            if row.faber_name == key {
                active_sermo_views
                    .entry(row.view)
                    .or_default()
                    .extend(spellings.iter().cloned());
            }
        }
    }

    let mut seen_dep_intrinsics: BTreeSet<String> = BTreeSet::new();
    for entry in pack.deprecated.intrinsics.values() {
        if entry.alias.trim().is_empty() {
            issues.push(LocalePackIssue::EmptyDeprecatedAlias {
                section: "intrinsics",
            });
            continue;
        }
        let normalized: String = entry.alias.nfkc().collect();
        let mut registered = false;
        let mut collides = false;
        for row in INTRINSICS.iter() {
            if row.faber_name == entry.key {
                registered = true;
                if active_intrinsics_by_family
                    .get(&row.receiver)
                    .is_some_and(|set| set.contains(&normalized))
                {
                    collides = true;
                }
            }
        }
        for row in SERMO_VIEW_METHODS {
            if row.faber_name == entry.key {
                registered = true;
                if active_sermo_views
                    .get(&row.view)
                    .is_some_and(|set| set.contains(&normalized))
                {
                    collides = true;
                }
            }
        }
        if !registered {
            issues.push(LocalePackIssue::UnknownIntrinsic {
                key: entry.key.clone(),
            });
        }
        if collides {
            issues.push(LocalePackIssue::DeprecatedAliasCollidesWithActive {
                section: "intrinsics",
                alias: entry.alias.clone(),
            });
        }
        if !seen_dep_intrinsics.insert(normalized) {
            issues.push(LocalePackIssue::DuplicateDeprecatedSpelling {
                section: "intrinsics",
                alias: entry.alias.clone(),
            });
        }
    }
}

/// Check known canonical keys and collisions among receiver-family surfaces.
///
/// One canonical can have several registry rows, so repeated spellings for that
/// same canonical are allowed. View-method keys count as known, but their separate
/// view-scoped reverse cache is not collision-checked here.
fn validate_intrinsics(pack: &LocalePack, issues: &mut Vec<LocalePackIssue>) {
    let mut surfaces_by_family: HashMap<IntrinsicReceiver, BTreeMap<String, String>> =
        HashMap::new();
    for (key, binding) in &pack.intrinsics {
        // Translated packs retain this retired key until the localization sweep.
        if key == "swizzle"
            && installed_locale_registry()
                .translated_ids()
                .contains(&pack.metadata.id.as_str())
        {
            continue;
        }
        let mut registered = false;
        for entry in INTRINSICS.iter() {
            if entry.faber_name != key {
                continue;
            }
            registered = true;
            let scope = surfaces_by_family.entry(entry.receiver).or_default();
            for surface in std::iter::once(&binding.canonical).chain(binding.aliases.iter()) {
                if let Some(previous) = scope.insert(surface.clone(), key.clone())
                    && &previous != key
                {
                    issues.push(LocalePackIssue::DuplicateIntrinsicSurface {
                        receiver: entry.receiver,
                        surface: surface.clone(),
                    });
                }
            }
        }
        registered |= SERMO_VIEW_METHODS
            .iter()
            .any(|entry| entry.faber_name == key);
        if !registered {
            issues.push(LocalePackIssue::UnknownIntrinsic { key: key.clone() });
        }
    }
}

/// Validate supplied diagnostic code rows against a snapshot of the live catalog.
fn validate_diagnostics(pack: &LocalePack, issues: &mut Vec<LocalePackIssue>) {
    let codes = known_diagnostic_codes();
    for (code, template) in &pack.diagnostics {
        validate_diagnostic_row(code, template, &codes, issues);
    }
}

/// Check a code's existence and template syntax independently to accumulate both defects.
fn validate_diagnostic_row(
    code: &str,
    template: &DiagnosticTemplate,
    known_codes: &BTreeSet<String>,
    issues: &mut Vec<LocalePackIssue>,
) {
    if !known_codes.contains(code) && radix_diagnostics::lookup_by_code(code).is_none() {
        issues.push(LocalePackIssue::UnknownDiagnosticCode {
            code: code.to_string(),
        });
    }
    validate_diagnostic_template(code, template, issues);
}

/// Validate message/help syntax without checking available arguments.
fn validate_diagnostic_template(
    code: &str,
    template: &DiagnosticTemplate,
    issues: &mut Vec<LocalePackIssue>,
) {
    validate_template(code, TemplateField::Message, &template.message, issues);
    if let Some(help) = &template.help {
        validate_template(code, TemplateField::Help, help, issues);
    }
}

/// Require prompt text and a nonempty exemplar list, without filesystem access.
fn validate_llm(llm: &LlmArtifacts, issues: &mut Vec<LocalePackIssue>) {
    if llm.system_prompt_snippet.trim().is_empty() {
        issues.push(LocalePackIssue::EmptyLlmPromptSnippet);
    }
    if llm.exemplars.is_empty() {
        issues.push(LocalePackIssue::EmptyLlmExemplars);
    }
}

/// Report each exemplar whose joined path is not a file, without reading its contents.
///
/// Paths may be absolute or escape the base directory; this check is existence,
/// not containment or content validation.
fn validate_exemplar_paths(base_dir: &Path, llm: &LlmArtifacts) -> Vec<LocalePackIssue> {
    llm.exemplars
        .iter()
        .filter_map(|exemplar| {
            let path = base_dir.join(exemplar);
            if path.is_file() {
                None
            } else {
                Some(LocalePackIssue::MissingLlmExemplar {
                    path: path.display().to_string(),
                })
            }
        })
        .collect()
}

/// Accumulate raw spelling duplicates separately for keywords and types.
///
/// The shared writable-cell keyword exception below skips the entire `in` row,
/// including aliases, when its canonical equals the `varia` canonical. The
/// shared range-word exception skips the scan-total rows the same way when
/// their canonicals equal the `ante` / `usque` canonicals.
fn validate_unique_spellings(pack: &LocalePack, issues: &mut Vec<LocalePackIssue>) {
    // Keyword and type contexts may legitimately share a spelling, so
    // uniqueness is per section, not across the whole pack. These checks use
    // raw row text, unlike the NFKC-normalized keyword/type lookup caches.
    let mut keyword_spellings = BTreeSet::new();
    // `varia` (writable local) and `in` (writable parameter) are one binding
    // cell: a pack spells both with one word, so the shared spelling is the
    // single sanctioned duplicate.
    let mut sanctioned_shared_spellings = BTreeSet::new();
    if let (Some(local), Some(parameter)) = (pack.keywords.get("varia"), pack.keywords.get("in"))
        && local.canonical == parameter.canonical
    {
        sanctioned_shared_spellings.insert("in");
    }
    // `ante` / `usque` and the scan-total modes may share their surface words
    // (`0 exclusive 3` and `scan via sum total exclusive from xs`). The scan
    // row is sanctioned only when it repeats the range word exactly.
    for (range_key, scan_key) in [("ante", "scan_exclusive"), ("usque", "scan_inclusive")] {
        if let (Some(range), Some(scan)) =
            (pack.keywords.get(range_key), pack.keywords.get(scan_key))
            && range.canonical == scan.canonical
        {
            sanctioned_shared_spellings.insert(scan_key);
        }
    }
    for (latin, binding) in &pack.keywords {
        if sanctioned_shared_spellings.contains(latin.as_str()) {
            continue;
        }
        insert_spelling(&mut keyword_spellings, &binding.canonical, issues);
        for alias in &binding.aliases {
            insert_spelling(&mut keyword_spellings, alias, issues);
        }
    }

    let mut type_spellings = BTreeSet::new();
    for binding in pack.types.values() {
        insert_spelling(&mut type_spellings, &binding.canonical, issues);
        for alias in &binding.aliases {
            insert_spelling(&mut type_spellings, alias, issues);
        }
    }
}

/// Keep checking after a raw spelling repeats so validation can report all collisions.
fn insert_spelling<'a>(
    seen: &mut BTreeSet<&'a str>,
    spelling: &'a str,
    issues: &mut Vec<LocalePackIssue>,
) {
    if !seen.insert(spelling) {
        issues.push(LocalePackIssue::DuplicateSpelling {
            spelling: spelling.to_string(),
        });
    }
}

/// Use the first `issue` argument exactly as supplied, including an empty value.
fn issue_arg(args: &[DiagnosticArg]) -> Option<&str> {
    args.iter()
        .find(|arg| arg.name == "issue")
        .map(|arg| arg.value.as_str())
}

/// Borrowed parsed placeholder, sharing syntax between validation and rendering.
///
/// Optional affixes are literal slices, not recursively parsed templates.
enum TemplatePlaceholder<'a> {
    Required(&'a str),
    Optional {
        name: &'a str,
        prefix: &'a str,
        suffix: &'a str,
    },
}

/// Syntax defects shared by pack validation and runtime template rendering.
enum TemplatePlaceholderIssue<'a> {
    Empty,
    Positional { placeholder: &'a str },
}

impl TemplatePlaceholderIssue<'_> {
    /// Attach runtime diagnostic context to a shared placeholder syntax defect.
    fn into_render_error(self, code: &str, field: TemplateField) -> DiagnosticTemplateRenderError {
        match self {
            Self::Empty => DiagnosticTemplateRenderError::EmptyPlaceholder {
                code: code.to_string(),
                field,
            },
            Self::Positional { placeholder } => {
                DiagnosticTemplateRenderError::PositionalPlaceholder {
                    code: code.to_string(),
                    field,
                    placeholder: placeholder.to_string(),
                }
            }
        }
    }

    /// Attach validation context and accumulate a shared placeholder syntax defect.
    fn push_locale_pack_issue(
        self,
        code: &str,
        field: TemplateField,
        issues: &mut Vec<LocalePackIssue>,
    ) {
        match self {
            Self::Empty => issues.push(LocalePackIssue::EmptyTemplatePlaceholder {
                code: code.to_string(),
                field,
            }),
            Self::Positional { placeholder } => {
                issues.push(LocalePackIssue::PositionalTemplatePlaceholder {
                    code: code.to_string(),
                    field,
                    placeholder: placeholder.to_string(),
                });
            }
        }
    }
}

/// Split required names or `?name|prefix|suffix` optional fragments.
///
/// Missing affixes are empty. Only the first two separators split fields; further
/// `|` characters belong to the suffix. Names are checked by the same rule in
/// validation and rendering, and affixes are inserted literally.
fn parse_template_placeholder(
    placeholder: &str,
) -> Result<TemplatePlaceholder<'_>, TemplatePlaceholderIssue<'_>> {
    let Some(optional) = placeholder.strip_prefix('?') else {
        validate_template_placeholder_name(placeholder)?;
        return Ok(TemplatePlaceholder::Required(placeholder));
    };

    let mut parts = optional.splitn(3, '|');
    let name = parts.next().unwrap_or_default();
    validate_template_placeholder_name(name)?;
    Ok(TemplatePlaceholder::Optional {
        name,
        prefix: parts.next().unwrap_or_default(),
        suffix: parts.next().unwrap_or_default(),
    })
}

/// Reject empty and all-ASCII-digit names; other text is accepted without trimming.
fn validate_template_placeholder_name(name: &str) -> Result<(), TemplatePlaceholderIssue<'_>> {
    if name.is_empty() {
        return Err(TemplatePlaceholderIssue::Empty);
    }
    if name.chars().all(|ch| ch.is_ascii_digit()) {
        return Err(TemplatePlaceholderIssue::Positional { placeholder: name });
    }
    Ok(())
}

/// Scan braces with the rendering escape rules and accumulate placeholder defects.
///
/// An unclosed placeholder stops this field's scan because no later boundary can
/// be identified. Name defects can recover at the next closing brace. This checks
/// syntax only; it cannot know which arguments a future diagnostic will supply.
fn validate_template(
    code: &str,
    field: TemplateField,
    template: &str,
    issues: &mut Vec<LocalePackIssue>,
) {
    let mut rest = template;

    while let Some(start) = rest.find('{') {
        let after_open = &rest[start + 1..];
        // WHY: `{{` is the literal-brace escape; it must validate the same way
        // it renders, so pack rows can quote the language's braced forms.
        if let Some(literal) = after_open.strip_prefix('{') {
            rest = literal;
            continue;
        }
        let Some(end) = after_open.find('}') else {
            issues.push(LocalePackIssue::UnclosedTemplatePlaceholder {
                code: code.to_string(),
                field,
            });
            return;
        };
        let placeholder = &after_open[..end];
        if let Err(issue) = parse_template_placeholder(placeholder) {
            issue.push_locale_pack_issue(code, field, issues);
        }
        rest = &after_open[end + 1..];
    }
}

/// Snapshot active flat diagnostic codes plus runtime fault codes (`ERRnnn`, pending prior work).
fn known_diagnostic_codes() -> BTreeSet<String> {
    radix_diagnostics::DIAGNOSTIC_CODES
        .iter()
        .map(|entry| entry.code.to_string())
        .chain(
            radix_runtime_contract::fault_codes::FAULT_CODES
                .iter()
                .map(|fault| fault.code.to_string()),
        )
        .collect()
}

/// Build safe code-only messages for every registered flat code and runtime fault code.
fn latin_diagnostic_templates() -> BTreeMap<String, DiagnosticTemplate> {
    let mut templates: BTreeMap<_, _> = radix_diagnostics::DIAGNOSTIC_CODES
        .iter()
        .map(|entry| {
            (
                entry.code.to_string(),
                DiagnosticTemplate {
                    message: entry.code.to_string(),
                    help: None,
                    complexity_labels: Vec::new(),
                },
            )
        })
        .collect();

    for fault in radix_runtime_contract::fault_codes::FAULT_CODES {
        templates.insert(
            fault.code.to_string(),
            DiagnosticTemplate {
                message: fault.code.to_string(),
                help: None,
                complexity_labels: Vec::new(),
            },
        );
    }

    templates
}

/// Deserialization schema shared by full reader packs and member fragments.
///
/// Most sections default to empty so fragments and partial reader packs can share
/// one loader. Projection and validation, not Serde, establish registry contracts.
#[derive(Debug, Deserialize)]
struct ReaderPackToml {
    pack: PackHeaderToml,
    #[serde(default)]
    keywords: BTreeMap<String, SurfaceToml>,
    #[serde(default, alias = "keywords_aliases")]
    keyword_aliases: BTreeMap<String, Vec<String>>,
    #[serde(default)]
    types: BTreeMap<String, SurfaceToml>,
    #[serde(default, alias = "types_aliases")]
    type_aliases: BTreeMap<String, Vec<String>>,
    #[serde(default)]
    library_members: Vec<LibraryMemberToml>,
    #[serde(default)]
    intrinsics: BTreeMap<String, SurfaceToml>,
    #[serde(default)]
    deprecated: DeprecatedSectionToml,
    #[serde(default)]
    diagnostics: BTreeMap<String, DiagnosticTemplateToml>,
    llm: Option<LlmToml>,
}

/// Flat sibling `[deprecated.*]` tables:
/// `[deprecated.keywords|types|intrinsics]` (warn-only) and
/// `[deprecated.<edition>.keywords|types|intrinsics]` (edition-scheduled).
#[derive(Debug, Default, Deserialize)]
struct DeprecatedSectionToml {
    #[serde(default)]
    keywords: BTreeMap<String, String>,
    #[serde(default)]
    types: BTreeMap<String, String>,
    #[serde(default)]
    intrinsics: BTreeMap<String, String>,
    #[serde(flatten)]
    editions: BTreeMap<String, DeprecatedEditionTablesToml>,
}

/// Edition-scoped `[deprecated.<edition>.keywords|types|intrinsics]` tables.
#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct DeprecatedEditionTablesToml {
    #[serde(default)]
    keywords: BTreeMap<String, String>,
    #[serde(default)]
    types: BTreeMap<String, String>,
    #[serde(default)]
    intrinsics: BTreeMap<String, String>,
}

/// One explicitly scoped member surface; repeated canonical keys may declare aliases.
#[derive(Debug, Deserialize)]
struct LibraryMemberToml {
    provider: String,
    #[serde(default)]
    package: Option<String>,
    module_path: Vec<String>,
    #[serde(default)]
    owner: Option<String>,
    kind: InterfaceMemberKind,
    canonical: String,
    surface: String,
    #[serde(default)]
    deprecated: bool,
    #[serde(default)]
    retired: Option<String>,
}

/// Row-layout revision checked when admitting a [`LocalePackImage`].
///
/// Keep this revision aligned with the serialized layout, including nested row
/// types and enum variants. It is independent of the TOML pack schema revision.
/// `from_image` rejects mismatches without migration; `from_postcard` must first
/// deserialize the bytes before it can check either revision, so an incompatible
/// layout can instead produce a decode error.
pub const LOCALE_PACK_IMAGE_VERSION: u32 = 4;

/// Owned, serializable rows of a reader pack, without any derived lookup caches.
///
/// Intended for build-time embedding: `faber/build.rs` loads each pack through
/// [`LocalePack::from_toml_path`], extracts an image with [`LocalePack::to_image`],
/// then encodes it with postcard. [`LocalePack::from_postcard`] decodes that
/// representation and [`LocalePack::from_image`] reconstructs the caches.
/// No exemplar contents, pack-file locations, or validation proof are stored.
///
/// Public construction, field mutation, Serde decoding, and `to_image` do not
/// establish validity. The producer must supply rows already validated against
/// the same compiler registries, with coherent primary/alias member maps.
/// Reconstruction checks only image and pack schema revisions: neither check
/// proves row validity, registry coverage, or that inheritance has been merged.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LocalePackImage {
    /// Row-layout revision; must equal [`LOCALE_PACK_IMAGE_VERSION`] on reconstruction.
    pub image_version: u32,
    /// Pack identity and fallback policy; `schema_version` must match the current schema.
    /// Inheritance/fallback declarations are retained, not replayed when decoding.
    pub metadata: LocalePackMetadata,
    /// Keyword registry key to reader spellings; has the row contract of `LocalePack::keywords`.
    /// Empty means no declared keyword rows, not an instruction to load Latin rows.
    pub keywords: BTreeMap<String, KeywordBinding>,
    /// Type registry key to spellings and family identity, as in `LocalePack::types`.
    /// Empty means no declared type rows; it does not prevent emit-side fallback.
    pub types: BTreeMap<String, TypeBinding>,
    /// Primary emission spelling for each scoped library-member key.
    /// Empty leaves all library identities without explicit member projections.
    pub library_members: BTreeMap<InterfaceLibraryIdentity, BTreeMap<LibraryMemberKey, String>>,
    /// Explicit accepted surfaces for each scoped canonical member, in declaration order.
    ///
    /// Images extracted from loaded packs contain distinct surfaces including
    /// the primary spelling. Publicly constructed images must preserve that
    /// relationship; reconstruction does not reconcile these two member maps.
    /// A missing entry lets member accessors fall back to the primary map.
    pub library_member_surfaces:
        BTreeMap<InterfaceLibraryIdentity, BTreeMap<LibraryMemberKey, Vec<String>>>,
    /// Intrinsic registry name to exact reader spellings, as in `LocalePack::intrinsics`.
    /// Empty preserves canonical emission names but declares no reverse-lookup surfaces.
    pub intrinsics: BTreeMap<String, IntrinsicBinding>,
    /// Deprecated keyword, type, and intrinsic spelling rows, as in `LocalePack::deprecated`.
    pub deprecated: DeprecatedSpellings,
    /// Deprecated library-member surface rows, as in `LocalePack::deprecated_library_members`.
    pub deprecated_library_members: BTreeMap<
        InterfaceLibraryIdentity,
        BTreeMap<LibraryMemberKey, Vec<DeprecatedLibraryMember>>,
    >,
    /// Diagnostic code to message/help templates; absent codes render as `Ok(None)`.
    pub diagnostics: BTreeMap<String, DiagnosticTemplate>,
    /// Prompt text and exemplar path strings, not file contents.
    /// Decoding neither opens exemplars nor checks that these artifacts are nonempty.
    pub llm: LlmArtifacts,
}

/// Failure decoding a [`LocalePackImage`] or admitting its declared revisions.
///
/// No variant reports content-level pack validation: image loading trusts rows
/// after checking revisions. `Display` summarizes the failure; only `Decode`
/// exposes an underlying error through `std::error::Error::source`.
#[derive(Debug)]
pub enum LocalePackImageError {
    /// The image's row-shape revision differs from this build's.
    UnsupportedImageVersion {
        /// Revision carried by the image.
        found: u32,
        /// Revision this build accepts.
        expected: u32,
    },
    /// The pack rows declare an unsupported pack schema revision.
    UnsupportedPackSchema {
        /// Revision declared by the embedded rows.
        found: u32,
        /// Revision this build accepts.
        expected: u32,
    },
    /// The bytes cannot be deserialized into the current image row layout.
    /// This can occur before either declared revision has been checked.
    Decode(postcard::Error),
}

impl std::fmt::Display for LocalePackImageError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnsupportedImageVersion { found, expected } => write!(
                f,
                "reader-pack image revision {found} is not supported (expected {expected}); rebuild the binary"
            ),
            Self::UnsupportedPackSchema { found, expected } => write!(
                f,
                "embedded reader pack declares schema {found}, expected {expected}"
            ),
            Self::Decode(err) => write!(f, "cannot decode reader-pack image: {err}"),
        }
    }
}

impl std::error::Error for LocalePackImageError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Decode(err) => Some(err),
            _ => None,
        }
    }
}

impl LocalePack {
    /// Clone this pack's rows into an owned image, omitting all derived caches.
    ///
    /// Sets the current image revision and copies metadata, surfaces, templates,
    /// and LLM references unchanged; does not encode bytes or validate rows.
    /// Changes to the returned image do not affect this pack. Use postcard to
    /// encode the image for [`Self::from_postcard`].
    ///
    /// The producer must establish validity before embedding the image. The
    /// product's `faber/build.rs` uses [`Self::from_toml_path`] for that check,
    /// including inheritance and exemplar existence. This method does not
    /// enforce that provenance and can copy invalid or publicly mutated rows.
    #[must_use]
    pub fn to_image(&self) -> LocalePackImage {
        LocalePackImage {
            image_version: LOCALE_PACK_IMAGE_VERSION,
            metadata: self.metadata.clone(),
            keywords: self.keywords.clone(),
            types: self.types.clone(),
            library_members: self.library_members.clone(),
            library_member_surfaces: self.library_member_surfaces.clone(),
            intrinsics: self.intrinsics.clone(),
            deprecated: self.deprecated.clone(),
            deprecated_library_members: self.deprecated_library_members.clone(),
            diagnostics: self.diagnostics.clone(),
            llm: self.llm.clone(),
        }
    }

    /// Consume trusted image rows and rebuild all derived lookup caches.
    ///
    /// The producer must have validated rows against the current registries
    /// and merged any inherited rows before creating the image. This method
    /// preserves the supplied rows, including metadata and exemplar references;
    /// it neither performs I/O nor repeats content validation, inheritance, or
    /// path checks. Successful reconstruction proves revision compatibility
    /// and cache construction, not semantic validity of the rows.
    ///
    /// Cache construction joins the process-wide suggestion memo for an
    /// identical folded keyword table, just as TOML pack construction does.
    ///
    /// # Errors
    ///
    /// Returns [`LocalePackImageError::UnsupportedImageVersion`] for an image
    /// revision mismatch, checked first, or
    /// [`LocalePackImageError::UnsupportedPackSchema`] for a pack schema mismatch.
    /// No partially reconstructed pack is returned.
    pub fn from_image(image: LocalePackImage) -> Result<Self, LocalePackImageError> {
        if image.image_version != LOCALE_PACK_IMAGE_VERSION {
            return Err(LocalePackImageError::UnsupportedImageVersion {
                found: image.image_version,
                expected: LOCALE_PACK_IMAGE_VERSION,
            });
        }
        if image.metadata.schema_version != LOCALE_PACK_SCHEMA_VERSION {
            return Err(LocalePackImageError::UnsupportedPackSchema {
                found: image.metadata.schema_version,
                expected: LOCALE_PACK_SCHEMA_VERSION,
            });
        }
        let LocalePackImage {
            image_version: _,
            metadata,
            keywords,
            types,
            library_members,
            library_member_surfaces,
            intrinsics,
            deprecated,
            deprecated_library_members,
            diagnostics,
            llm,
        } = image;
        let mut pack = LocalePack {
            metadata,
            keywords,
            types,
            library_members,
            library_member_surfaces,
            intrinsics,
            deprecated,
            deprecated_library_members,
            diagnostics,
            llm,
            deprecated_parse_issues: Vec::new(),
            keyword_surfaces: HashMap::new(),
            type_surfaces: HashMap::new(),
            keyword_fallbacks: Vec::new(),
            type_fallbacks: Vec::new(),
            keyword_folded_spellings: Vec::new(),
            suggestion_input_len_min: 0,
            suggestion_input_len_max: 0,
            suggestion_memo: SuggestionMemoHandle::default(),
            keyword_latin_key_by_spelling: HashMap::new(),
            type_binding_by_spelling: HashMap::new(),
            intrinsic_surfaces: HashMap::new(),
            intrinsic_canonical_by_surface: HashMap::new(),
            sermo_view_canonical_by_surface: HashMap::new(),
            deprecated_keywords_by_spelling: HashMap::new(),
            deprecated_types_by_spelling: HashMap::new(),
            deprecated_intrinsics_by_surface: HashMap::new(),
            deprecated_sermo_views_by_surface: HashMap::new(),
        };
        pack.rebuild_surfaces();
        Ok(pack)
    }

    /// Decode postcard-encoded image rows and rebuild their lookup caches.
    ///
    /// Supply trusted bytes encoded from a [`LocalePackImage`] compatible with
    /// this build. This is an in-memory operation, not a compressed TOML or file
    /// loader. Decoding precedes revision checks; after decoding, the validity
    /// preconditions and cache effects of [`Self::from_image`] apply unchanged.
    /// In particular, a decodable image is not proof that its rows were validated.
    ///
    /// # Errors
    ///
    /// Returns [`LocalePackImageError::Decode`] when postcard cannot deserialize
    /// the image, or either revision error returned by [`Self::from_image`].
    /// No fallback pack or partial result is produced.
    pub fn from_postcard(bytes: &[u8]) -> Result<Self, LocalePackImageError> {
        let image: LocalePackImage =
            postcard::from_bytes(bytes).map_err(LocalePackImageError::Decode)?;
        Self::from_image(image)
    }
}

impl ReaderPackToml {
    /// Project TOML surface forms into owned rows and coherent caches, without validation.
    ///
    /// Unknown type keys temporarily carry `Primitive::Ignotum`; full validation
    /// still rejects the unknown key, so the sentinel cannot legitimize that row.
    /// Missing LLM data defaults empty for fragment loading and is invalid in a
    /// full reader pack.
    fn into_pack(self) -> LocalePack {
        let keyword_keys = surface_keys(&self.keywords, &self.keyword_aliases);
        let keywords = keyword_keys
            .into_iter()
            .map(|(key, row)| {
                let (canonical, aliases) =
                    canonical_and_aliases(row, self.keyword_aliases.get(&key), &key);
                (
                    key.clone(),
                    KeywordBinding {
                        key,
                        canonical,
                        aliases,
                    },
                )
            })
            .collect();

        let type_keys = surface_keys(&self.types, &self.type_aliases);
        let types = type_keys
            .into_iter()
            .map(|(key, row)| {
                let (canonical, aliases) =
                    canonical_and_aliases(row, self.type_aliases.get(&key), &key);
                let kind = type_binding_kind_for_key(&key)
                    .unwrap_or(TypeBindingKind::Primitive(Primitive::Unknown));
                (
                    key.clone(),
                    TypeBinding {
                        key,
                        canonical,
                        aliases,
                        kind,
                    },
                )
            })
            .collect();

        let mut deprecated_parse_issues = Vec::new();
        let (library_members, library_member_surfaces, deprecated_library_members) =
            project_library_members(self.library_members, &mut deprecated_parse_issues);
        let deprecated =
            project_deprecated_spellings(self.deprecated, &mut deprecated_parse_issues);

        let intrinsics = self
            .intrinsics
            .into_iter()
            .map(|(key, row)| {
                let (canonical, aliases) = canonical_and_aliases(Some(&row), None, &key);
                (
                    key.clone(),
                    IntrinsicBinding {
                        key,
                        canonical,
                        aliases,
                    },
                )
            })
            .collect();

        let mut pack = LocalePack {
            metadata: LocalePackMetadata {
                id: self.pack.id,
                schema_version: self.pack.schema_version,
                inherits: self.pack.inherits,
                fallback: self.pack.fallback,
            },
            keywords,
            types,
            library_members,
            library_member_surfaces,
            intrinsics,
            deprecated,
            deprecated_library_members,
            diagnostics: self
                .diagnostics
                .into_iter()
                .map(|(code, row)| (code, row.into_template()))
                .collect(),
            llm: self.llm.map(LlmToml::into_artifacts).unwrap_or_default(),
            deprecated_parse_issues,
            keyword_surfaces: HashMap::new(),
            type_surfaces: HashMap::new(),
            keyword_fallbacks: Vec::new(),
            type_fallbacks: Vec::new(),
            keyword_folded_spellings: Vec::new(),
            suggestion_input_len_min: 0,
            suggestion_input_len_max: 0,
            suggestion_memo: SuggestionMemoHandle::default(),
            keyword_latin_key_by_spelling: HashMap::new(),
            type_binding_by_spelling: HashMap::new(),
            intrinsic_surfaces: HashMap::new(),
            intrinsic_canonical_by_surface: HashMap::new(),
            sermo_view_canonical_by_surface: HashMap::new(),
            deprecated_keywords_by_spelling: HashMap::new(),
            deprecated_types_by_spelling: HashMap::new(),
            deprecated_intrinsics_by_surface: HashMap::new(),
            deprecated_sermo_views_by_surface: HashMap::new(),
        };
        pack.rebuild_surfaces();
        pack
    }
}

/// Interface-library identity to its members, keyed by member key.
type LibraryMemberMap<V> = BTreeMap<InterfaceLibraryIdentity, BTreeMap<LibraryMemberKey, V>>;

/// Build primary emission rows, accepted active surfaces, and deprecated surface rows
/// from ordered `[[library_members]]` declarations.
fn project_library_members(
    members: Vec<LibraryMemberToml>,
    parse_issues: &mut Vec<LocalePackIssue>,
) -> (
    LibraryMemberMap<String>,
    LibraryMemberMap<Vec<String>>,
    LibraryMemberMap<Vec<DeprecatedLibraryMember>>,
) {
    let mut library_members: LibraryMemberMap<String> = BTreeMap::new();
    let mut library_member_surfaces: LibraryMemberMap<Vec<String>> = BTreeMap::new();
    let mut deprecated_library_members: LibraryMemberMap<Vec<DeprecatedLibraryMember>> =
        BTreeMap::new();
    for member in members {
        let identity = InterfaceLibraryIdentity {
            provider: member.provider,
            package: member.package,
            module_path: member.module_path,
        };
        let key = LibraryMemberKey {
            owner: member.owner,
            kind: member.kind,
            canonical: member.canonical,
        };
        let retired_edition = match member.retired.as_deref() {
            Some(raw) => match Edition::parse(raw) {
                Some(edition) => Some(edition),
                None => {
                    parse_issues.push(LocalePackIssue::UnknownDeprecatedEdition {
                        edition: raw.to_owned(),
                    });
                    None
                }
            },
            None => None,
        };
        if member.deprecated || member.retired.is_some() {
            deprecated_library_members
                .entry(identity)
                .or_default()
                .entry(key)
                .or_default()
                .push(DeprecatedLibraryMember {
                    surface: member.surface,
                    retired: retired_edition,
                });
            continue;
        }
        let primary = library_members.entry(identity.clone()).or_default();
        // Keep a translated surface as the primary projection when a pack
        // also declares an identity row for the same canonical member.
        // This makes both spellings explicit without changing the
        // consumer-locale emission surface.
        match primary.get(&key) {
            None => {
                primary.insert(key.clone(), member.surface.clone());
            }
            Some(existing) if existing == &key.canonical && member.surface != key.canonical => {
                primary.insert(key.clone(), member.surface.clone());
            }
            Some(_) => {}
        }
        let surfaces = library_member_surfaces
            .entry(identity)
            .or_default()
            .entry(key)
            .or_default();
        if !surfaces.iter().any(|surface| surface == &member.surface) {
            surfaces.push(member.surface);
        }
    }
    (
        library_members,
        library_member_surfaces,
        deprecated_library_members,
    )
}

/// Project `[deprecated.*]` and `[deprecated.<edition>.*]` TOML tables into typed rows.
fn project_deprecated_spellings(
    section: DeprecatedSectionToml,
    parse_issues: &mut Vec<LocalePackIssue>,
) -> DeprecatedSpellings {
    fn insert_table(
        target: &mut BTreeMap<String, DeprecatedSpelling>,
        table: BTreeMap<String, String>,
        section_name: &'static str,
        retired: Option<Edition>,
        parse_issues: &mut Vec<LocalePackIssue>,
    ) {
        for (alias, key) in table {
            let entry = DeprecatedSpelling {
                alias: alias.clone(),
                key,
                retired,
            };
            if target.insert(alias.clone(), entry).is_some() {
                parse_issues.push(LocalePackIssue::DuplicateDeprecatedSpelling {
                    section: section_name,
                    alias,
                });
            }
        }
    }

    let mut out = DeprecatedSpellings::default();
    insert_table(
        &mut out.keywords,
        section.keywords,
        "keywords",
        None,
        parse_issues,
    );
    insert_table(&mut out.types, section.types, "types", None, parse_issues);
    insert_table(
        &mut out.intrinsics,
        section.intrinsics,
        "intrinsics",
        None,
        parse_issues,
    );

    for (raw_edition, tables) in section.editions {
        let Some(edition) = Edition::parse(&raw_edition) else {
            parse_issues.push(LocalePackIssue::UnknownDeprecatedEdition {
                edition: raw_edition,
            });
            continue;
        };
        insert_table(
            &mut out.keywords,
            tables.keywords,
            "keywords",
            Some(edition),
            parse_issues,
        );
        insert_table(
            &mut out.types,
            tables.types,
            "types",
            Some(edition),
            parse_issues,
        );
        insert_table(
            &mut out.intrinsics,
            tables.intrinsics,
            "intrinsics",
            Some(edition),
            parse_issues,
        );
    }

    out
}

/// Union canonical-row and separate-alias-table keys before projecting either section.
///
/// An alias-only key is retained as `None` so it can still form a complete binding.
fn surface_keys<'a>(
    rows: &'a BTreeMap<String, SurfaceToml>,
    aliases: &'a BTreeMap<String, Vec<String>>,
) -> BTreeMap<String, Option<&'a SurfaceToml>> {
    let mut keys = BTreeMap::new();
    for (key, row) in rows {
        keys.insert(key.clone(), Some(row));
    }
    for key in aliases.keys() {
        keys.entry(key.clone()).or_insert(None);
    }
    keys
}

/// Prefer an explicit row's canonical and concatenate inline then table aliases.
///
/// For alias-only rows, the first alias becomes canonical; absent/empty data uses
/// the registry key. Duplicates are preserved here for later validation.
fn canonical_and_aliases(
    row: Option<&SurfaceToml>,
    table_aliases: Option<&Vec<String>>,
    fallback: &str,
) -> (String, Vec<String>) {
    if let Some(row) = row {
        let aliases = row
            .aliases()
            .iter()
            .chain(table_aliases.into_iter().flatten())
            .cloned()
            .collect();
        (row.canonical(), aliases)
    } else {
        let Some((canonical, aliases)) = table_aliases.and_then(|aliases| aliases.split_first())
        else {
            return (fallback.to_string(), Vec::new());
        };
        (canonical.clone(), aliases.to_vec())
    }
}

/// Resolve a registry key, including compiler-owned families, without reader spelling lookup.
///
/// Special families take precedence over base registry entries at the same key;
/// unknown text returns `None` for the caller to reject during validation.
pub(crate) fn type_binding_kind_for_key(key: &str) -> Option<TypeBindingKind> {
    if key == "modulus" {
        return Some(TypeBindingKind::ModularWord);
    }
    if key == "saturatus" {
        return Some(TypeBindingKind::SaturatingWord);
    }
    if key == "exactus" {
        return Some(TypeBindingKind::TrappingWord);
    }
    if let Some(policy) = BuiltinTensorEdgePolicy::from_latin(key) {
        return Some(TypeBindingKind::TensorEdgePolicy(policy));
    }
    // These compiler-owned families have no primitive/collection registry
    // row, but still need stable keys for pack loading and validation.
    match key {
        "signatus" => return Some(TypeBindingKind::ParamSigned),
        "insignatus" => return Some(TypeBindingKind::ParamUnsigned),
        "bits" => return Some(TypeBindingKind::ParamBits),
        "decimalis" => return Some(TypeBindingKind::ParamDecimal),
        "filtrum" => return Some(TypeBindingKind::Relational(RelationalTypeKind::Filtrum)),
        "series" => return Some(TypeBindingKind::Relational(RelationalTypeKind::Series)),
        "census" => return Some(TypeBindingKind::Relational(RelationalTypeKind::Census)),
        "ratio" => return Some(TypeBindingKind::Ratio),
        "verba" => return Some(TypeBindingKind::Words),
        "paginae" => return Some(TypeBindingKind::Pages),
        "complexus" => return Some(TypeBindingKind::Complex),
        radix_lexer::RATIONAL_TYPE_KEY => return Some(TypeBindingKind::Rational),
        "erratum" => return Some(TypeBindingKind::Erratum),
        "trapped" => return Some(TypeBindingKind::Trapped),
        "ConversioFault" => {
            return Some(TypeBindingKind::FaultFamily(
                crate::builtins::faults::FaultFamilyKind::Conversio,
            ));
        }
        "IndexFault" => {
            return Some(TypeBindingKind::FaultFamily(
                crate::builtins::faults::FaultFamilyKind::Index,
            ));
        }
        "MapFault" => {
            return Some(TypeBindingKind::FaultFamily(
                crate::builtins::faults::FaultFamilyKind::Map,
            ));
        }
        "RangeFault" => {
            return Some(TypeBindingKind::FaultFamily(
                crate::builtins::faults::FaultFamilyKind::Range,
            ));
        }
        "ArithmeticaFault" => {
            return Some(TypeBindingKind::FaultFamily(
                crate::builtins::faults::FaultFamilyKind::Arithmetica,
            ));
        }
        "sermo" => return Some(TypeBindingKind::Frame(FrameTypeKind::Sermo)),
        "scrinium" => return Some(TypeBindingKind::Frame(FrameTypeKind::Scrinium)),
        "meus" => return Some(TypeBindingKind::Frame(FrameTypeKind::Meus)),
        "tuus" => return Some(TypeBindingKind::Frame(FrameTypeKind::Tuus)),
        _ => {}
    }
    primitive_type_specs()
        .iter()
        .find(|spec| spec.text == key)
        .map(|spec| TypeBindingKind::Primitive(spec.primitive))
        .or_else(|| {
            collection_type_specs()
                .iter()
                .find(|spec| spec.text == key)
                .map(|spec| TypeBindingKind::Collection(spec.kind))
        })
        .or_else(|| {
            tensor_family_type_specs()
                .iter()
                .find(|spec| spec.text == key)
                .map(|spec| TypeBindingKind::TensorFamily(spec.kind))
        })
}

/// Required pack identity with optional inheritance/fallback and default schema revision.
#[derive(Debug, Deserialize)]
struct PackHeaderToml {
    id: String,
    #[serde(default = "default_schema_version")]
    schema_version: u32,
    inherits: Option<String>,
    #[serde(default)]
    fallback: Vec<String>,
}

/// Treat omitted revisions as the current schema; explicit revisions still validate exactly.
fn default_schema_version() -> u32 {
    LOCALE_PACK_SCHEMA_VERSION
}

/// Accept either a canonical string or a row with canonical text and inline aliases.
#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum SurfaceToml {
    Canonical(String),
    Row {
        canonical: String,
        #[serde(default)]
        aliases: Vec<String>,
    },
}

impl SurfaceToml {
    /// Own the canonical spelling from either supported TOML surface shape.
    fn canonical(&self) -> String {
        match self {
            Self::Canonical(value) => value.clone(),
            Self::Row { canonical, .. } => canonical.clone(),
        }
    }

    /// Borrow inline aliases; a string-only surface has none.
    fn aliases(&self) -> &[String] {
        match self {
            Self::Canonical(_) => &[],
            Self::Row { aliases, .. } => aliases,
        }
    }
}

/// Flat TOML message/help row for a single diagnostic code.
///
/// Unknown fields (including retired nested `issues` tables) are rejected at parse time.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct DiagnosticTemplateToml {
    #[serde(default)]
    message: String,
    help: Option<String>,
    #[serde(default)]
    complexity_labels: Vec<String>,
}

impl DiagnosticTemplateToml {
    fn into_template(self) -> DiagnosticTemplate {
        DiagnosticTemplate {
            message: self.message,
            help: self.help,
            complexity_labels: self.complexity_labels,
        }
    }
}

/// TOML prompt payload; an omitted exemplar list becomes empty for validation to classify.
#[derive(Debug, Deserialize)]
struct LlmToml {
    system_prompt_snippet: String,
    #[serde(default)]
    exemplars: Vec<String>,
}

impl LlmToml {
    /// Carry prompt and path strings unchanged; path checks belong to full file loading.
    fn into_artifacts(self) -> LlmArtifacts {
        LlmArtifacts {
            system_prompt_snippet: self.system_prompt_snippet,
            exemplars: self.exemplars,
        }
    }
}

// The lexer consumes only this trait, keeping pack loading and semantic type
// registries downstream of lexing. Exact lookups expose declared rows, not the
// broader Latin fallbacks used when emitting source.
impl radix_lexer::KeywordPack for LocalePack {
    fn pack_id(&self) -> &str {
        self.metadata.id.as_str()
    }

    fn keyword_token_kind(&self, text: &str) -> Option<radix_lexer::TokenKind> {
        LocalePack::keyword_token_kind(self, text)
    }

    fn keyword_latin_key(&self, text: &str) -> Option<&str> {
        LocalePack::keyword_latin_key(self, text)
    }

    /// Return only a declared surface; unlike emit lookup, an absent row stays `None`.
    fn keyword_spelling(&self, latin_key: &str) -> Option<&str> {
        self.keyword_surfaces.get(latin_key).map(String::as_str)
    }

    fn type_latin_key(&self, text: &str) -> Option<&str> {
        LocalePack::type_latin_key(self, text)
    }

    /// The declared method spelling; an absent row stays `None`.
    fn intrinsic_spelling(&self, latin_key: &str) -> Option<&str> {
        self.intrinsic_surfaces.get(latin_key).map(String::as_str)
    }

    /// Enumerate cached canonical surfaces, not aliases, for lexer-side locale diagnostics.
    ///
    /// Hash-map iteration order is unspecified; consumers must treat this as a row
    /// set rather than declaration order.
    fn type_surfaces(&self) -> Vec<(String, String)> {
        // The reverse view of `type_latin_key`: the lexer has no type registry
        // to enumerate, so the pack supplies `(latin identity, surface)` pairs
        // from its own rows.
        self.type_surfaces
            .iter()
            .map(|(kind, surface)| (latin_type_surface(*kind).to_owned(), surface.clone()))
            .collect()
    }

    fn has_latin_fallback(&self) -> bool {
        LocalePack::has_latin_fallback(self)
    }

    fn keyword_suggestion(&self, text: &str) -> Option<String> {
        LocalePack::keyword_suggestion(self, text)
    }

    fn deprecated_keyword_spelling(
        &self,
        text: &str,
    ) -> Option<radix_lexer::DeprecatedSpellingEntry> {
        LocalePack::deprecated_keyword(self, text).map(|matched| {
            radix_lexer::DeprecatedSpellingEntry {
                key: matched.key.to_owned(),
                replacement: matched.replacement.to_owned(),
                retired: matched.retired,
            }
        })
    }

    fn deprecated_type_spelling(&self, text: &str) -> Option<radix_lexer::DeprecatedSpellingEntry> {
        LocalePack::deprecated_type(self, text).map(|matched| {
            radix_lexer::DeprecatedSpellingEntry {
                key: matched.key.to_owned(),
                replacement: matched.replacement.to_owned(),
                retired: matched.retired,
            }
        })
    }
}

#[cfg(test)]
#[path = "locale_suggestion_test.rs"]
mod suggestion_tests;

#[cfg(test)]
#[path = "locale_schema_test.rs"]
pub(crate) mod schema_tests;

#[cfg(test)]
#[path = "locale_diagnostics_test.rs"]
mod diagnostic_tests;

#[cfg(test)]
#[path = "locale_rational_test.rs"]
mod rational_tests;
