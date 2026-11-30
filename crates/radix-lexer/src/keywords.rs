//! Canonical Latin keyword identities, ownership metadata, and lookup indexes.
//!
//! This registry describes token-bearing and tokenless spellings for scanner,
//! parser, diagnostic, and reader-pack consumers. Forward lookup accepts exact
//! Latin keys, not arbitrary translated source text: pack lookup and identifier
//! NFKC normalization happen before registry lookup in their owning layers.
//! Scanning emits identifiers, not reserved keyword tokens; the parser uses a
//! row's token identity or Latin key to claim it in a grammar slot.
//!
//! Each spelling is intended to have one row. Token-bearing rows use unit
//! `TokenKind` variants so a discriminant can index identity without payload
//! comparison. Multiple spellings can share an identity; the last declaration
//! wins reverse lookup, so the canonical row must follow a shared-identity
//! alias. Alias metadata alone does not redirect a distinct token identity.
//! Registry tests check spelling uniqueness and token round trips.
//!
//! Owner lists describe contextual slots rather than global reservations.
//! Keyword groups declare families for downstream reader-pack completeness
//! checks; local validation checks only nonempty groups and known member keys.
//! Missing lookups return `None`, group problems return data, and no diagnostics
//! are emitted here. Lazily initialized, process-wide read-only indexes allocate
//! once with `OnceLock`; there is no file loading, process launch, or symbol table.
//! Pack loading and localization policy live in `radix-semantic::locale`;
//! grammar claiming and name-slot checks live in `radix-parser`.

use std::mem;
use std::sync::OnceLock;

use handroll::FxHashMap;

use super::token::TokenKind;

/// Ownership metadata for one registry spelling, not a scanner reservation.
///
/// Consumers must interpret this together with the row's identity and grammar
/// position. [`keyword_allowed_as_ident`] applies owner-list rules, except that
/// its four unrestricted name owners accept every registered token identity.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KeywordScope {
    /// Parser slots permitted to claim this spelling; the slice lists owners, not priority.
    ///
    /// An empty slice permits no specialized owner in `keyword_allowed_as_ident`.
    Contextual(&'static [KeywordOwner]),

    /// Annotation-owned spelling; the identifier query admits the annotation-name owner.
    Annotation,

    /// Test-owned spelling; the identifier query admits only unrestricted name owners.
    TestOwned,

    /// Alias metadata whose `canonical` field names another Latin registry spelling.
    ///
    /// This does not redirect lookups or validate the destination. Shared token
    /// identities can resolve to the canonical row through reverse-index order;
    /// otherwise the identifier query admits only unrestricted name owners.
    Alias { canonical: &'static str },
}

/// Parser or tooling slot that can own a contextual keyword spelling.
///
/// The registry lists these slots without reserving words globally. For
/// [`keyword_allowed_as_ident`], `DeclarationName`, `ParameterName`,
/// `MemberIdentifier`, and `BindingTarget` are unrestricted name slots; other
/// owners require matching scope metadata. `TypeName` is deliberately restricted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KeywordOwner {
    /// Entrypoint-level modifier or command metadata.
    EntryModifier,

    /// Function declaration modifier.
    FunctionModifier,

    /// Class-like `genus` header syntax.
    GenusHeader,

    /// Class-like `genus` member syntax.
    GenusMember,

    /// Rest binding in patterns or parameters.
    RestPattern,

    /// Spread expression syntax.
    SpreadExpression,

    /// Annotation name position.
    AnnotationName,

    /// Annotation argument or modifier position.
    AnnotationModifier,

    /// Member name position where keyword-looking words may be accepted.
    MemberIdentifier,

    /// Top-level declaration name (`implendum`, `genus`, `typus`, `ordo`, …).
    DeclarationName,

    /// Parameter or field name after the type expression.
    ParameterName,

    /// Binding target in `fixum`/`varia`/`sit` patterns and captures.
    BindingTarget,

    /// Import visibility surface.
    ImportVisibility,

    /// Field name inside a braced import record (`visibilitas = publica`).
    ///
    /// The record's other field names are the existing identities `ex`,
    /// `nomen`, `ut` and `omnia`; the parser resolves all five through the
    /// reader pack.
    ImportField,

    /// Type-parameter modifier surface.
    TypeParameter,

    /// Parameter passing mode.
    ParameterMode,

    /// Import or binding alias marker.
    AliasMarker,

    /// Kernel mode word in a kernel declaration head's signature slot, after
    /// the parameter list (`laxus` / `intutus` / `fragment`).
    KernelMode,

    /// Iteration mode keyword.
    IterationMode,

    /// Optional callable-posture spelling in a signature slot
    /// (`fiet` / `fiunt` / `fient`).
    CallablePosture,

    /// Await/yield control-operation spelling in a statement or declaration slot
    /// (`figendum` / `variandum` / `reddet` / `tacebit`).
    ControlOperation,

    /// Type-name position in a type expression (`modulus<W>`, `iuncta<T, U>`).
    TypeName,

    /// Constructor-expression position (`iuncta<T, U> [a, b]`).
    Constructor,

    /// Output statement in statement-initial position
    /// (`scribe` / `vide` / `mone` / `nota`).
    ScribeStatement,

    /// Builtin call in expression-primary position
    /// (`lege` / `lineam` / `scriptum`).
    BuiltinCall,

    /// Literal value in expression or pattern position
    /// (`verum` / `falsum` / `nulla`).
    Literal,

    /// Logical or equality operator in expression position
    /// (`aut` / `et` / `non` / `est` / `vel`; `et` also separates
    /// arm-head patterns).
    Operator,

    /// Statement-initial declaration introducer
    /// (`functio` / `genus` / `ordo` / `implendum` / `typus` / `discretio` /
    /// `fixum` / `varia` / `sit`; `fixum`/`varia` also mark mutability in
    /// binding statements and pattern captures; `nucleum` introduces a kernel
    /// declaration when a declaration name follows).
    DeclarationIntroducer,

    /// Control-flow keyword in statement or expression position
    /// (`si` / `secus` / `sin` / `ergo` / `discerne` / `elige` / `dum` /
    /// `fac` / `casu` / `ceterum` / `rumpe` / `perge` / `redde`; `casu` also
    /// marks pattern guards).
    ControlFlow,

    /// Expression-introducing keyword in primary position
    /// (`ego` / `finge` / `clausura` / `praefixum`).
    ExpressionIntroducer,

    /// Range-operator keyword in expression position
    /// (`per` / `usque` / `ante`).
    RangeOperator,

    /// Retired membership-operator spelling in operator position
    /// (`intra` / `inter`, and every reader pack's spelling of them).
    ///
    /// The words stay recognized only so the parser can answer them with the
    /// migration diagnostic `membership_keyword_retired` (`∈` is the one
    /// spelling); elsewhere they are ordinary identifiers.
    RetiredMembership,

    /// Retired range-operator spelling in range position (`before` / `until`).
    ///
    /// The words stay recognized only so the parser can answer them with the
    /// migration diagnostic `range_keyword_retired`; elsewhere they are ordinary
    /// identifiers.
    RetiredRangeOperator,

    /// Statement-initial transfer keyword (`tacet`).
    StatementIntroducer,

    /// Marker inside a declaration or dispatch
    /// (`sub` / `implet` / `omnia` / `sponte`).
    DeclarationMarker,

    /// Modifier word directly after `fac` (`omnia` / `gregatim` / `machina` / `idonea`).
    FacModifier,

    /// Route expression in expression or statement position (`ad`).
    RouteExpression,

    /// Convert-hint clause after a `↦` target type (`u32 via hex`).
    ConversionHint,

    /// Conversion policy word after `via` (`le` / `be` / `hex` / `bin` / `oct` /
    /// `code` / `floor` / `ceil` / `trunc` / `half_even`).
    ConversionPolicy,

    /// Policy word in a tensor method generic argument.
    TensorMethodPolicy,

    /// Head of a reduce expression (`reducta via Op ex source …`; `reducta`, and
    /// `via` as the mandatory operator introducer).
    ReductionHead,

    /// Operator word after `reducta via` (`summa` / `factum` / `maxima` /
    /// `minima` / `argmaxima` / `argminima` / `omnia` / `quilibet` /
    /// `numeratio` / `prima`).
    ReductionOperator,

    /// Grouping word after the source and optional `apud` clause (`pro`).
    ReductionGroup,

    /// Element-wise modifier right after `vel` (`vel singula v`): fill each none cell.
    CoalesceEach,

    /// Grouping word in an ordered prefix scan (`pro`).
    ScanGroup,

    /// Head of the `ordinata via Dir ex source …` sort expression
    /// (`ordinata`, with `via` as the mandatory direction introducer).
    SortHead,

    /// Direction word after `ordinata via` (`ascendens` / `descendens`).
    SortDirection,

    /// Pairing / lockstep separator (`cum`) in `itera`, `reducta`, and `discerne`.
    PairingSeparator,

    /// `fer` clause introducer in a carried reduction expression.
    CarriedReductionCarry,

    /// Statement-initial `siste` inside a carried reduction body.
    CarriedReductionStop,

    /// Head of the ordered `scan` expression.
    ScanHead,

    /// Inclusive/exclusive mode introducer in a scan expression.
    ScanTotal,

    /// Inclusive or exclusive scan mode after `total`.
    ScanTotalMode,

    /// Ordering clause introducer in a scan expression.
    ScanOrder,
}

/// Descriptive category for diagnostics and reference tooling.
///
/// Categories do not determine lexical acceptance or permitted parser slots;
/// use [`KeywordScope`] for ownership. A category can include tokenless rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KeywordKind {
    /// Declaration-introducing syntax.
    Declaration,

    /// Declaration or behavior modifier.
    Modifier,

    /// Branching, looping, or pattern-control syntax.
    ControlFlow,

    /// Function or loop transfer syntax.
    Transfer,

    /// Error and assertion syntax.
    ErrorHandling,

    /// Async, generator, or closure-adjacent syntax.
    Async,

    /// Built-in literal spelling.
    Literal,

    /// Word operator.
    Operator,

    /// Object, self, contract, or construction syntax.
    Object,

    /// Type conversion or construction syntax.
    TypeOperation,

    /// User-visible output helper.
    Output,

    /// Program entrypoint surface.
    EntryPoint,

    /// Endpoint binding syntax.
    Endpoint,

    /// Miscellaneous language surface not yet split into a narrower category.
    Misc,

    /// Range operator word.
    Range,

    /// Test declaration or test modifier syntax.
    Testing,

    /// Annotation metadata.
    Annotation,
}

/// One canonical-registry spelling and its keyword identity and ownership.
///
/// Rows describe the Latin registry, not a localized reader's accepted words.
/// Both token-bearing and tokenless rows can be claimed contextually by the
/// parser. Neither `token_kind` nor `scope` makes a word globally reserved.
#[derive(Debug, Clone)]
pub struct KeywordSpec {
    /// Exact Latin spelling used as a registry key; no reader-locale translation is stored.
    pub text: &'static str,

    /// Locale-independent unit token identity, never emitted as a keyword by the scanner.
    ///
    /// `None` means the parser must claim the word by Latin key rather than a
    /// token variant, not that the spelling is unused or unrecognized.
    pub token_kind: Option<TokenKind>,

    /// Contextual ownership, annotation/test status, or alias metadata for this spelling.
    pub scope: KeywordScope,

    /// Taxonomy bucket used by diagnostics and reference tooling.
    pub category: KeywordKind,
}

impl KeywordSpec {
    /// Return whether this keyword has an identity token.
    ///
    /// The lexer never emits keyword tokens, so this is identity presence, not
    /// lexer emission. Tokenless rows such as `vacua` return false.
    #[must_use]
    pub fn currently_lexes_as_keyword(&self) -> bool {
        self.token_kind.is_some()
    }
}

/// Keyword family used for downstream reader-pack completeness checks.
///
/// Local validation establishes that the member list is nonempty and every
/// member has a registry row. It does not validate any translated pack.
#[derive(Debug, Clone)]
pub struct KeywordGroupSpec {
    /// Stable diagnostic group id, independent of locale spelling and declaration order.
    pub id: &'static str,

    /// Required Latin registry keys in declaration order.
    ///
    /// Keys rather than tokens keep tokenless members referenceable. Static
    /// groups must be nonempty; uniqueness is not checked by the group validator.
    pub members: &'static [&'static str],
}

/// Structural problem found in the static group registry, not in a reader pack.
///
/// Test-only shape of the registry self-check: `validate_keyword_groups`
/// returns these in group/member declaration order.
#[cfg(test)]
#[derive(Debug, Clone, PartialEq, Eq)]
enum KeywordGroupValidationError {
    /// The member slice is empty; `group` is the static diagnostic group id.
    MissingGroupMembers { group: &'static str },

    /// An unknown member key: `group` is its group id and `key` owns the missing Latin key.
    ///
    /// A tokenless row still counts as a known member and does not cause this error.
    UnknownMember { group: &'static str, key: String },
}

// Shared owner slices keep multi-slot spellings on one policy row rather than
// duplicating a text key. They are metadata; the parser still checks its grammar.
const GENUS_HEADER: &[KeywordOwner] = &[KeywordOwner::GenusHeader];
const GENUS_MEMBER_OR_FUNCTION_MODIFIER: &[KeywordOwner] =
    &[KeywordOwner::GenusMember, KeywordOwner::FunctionModifier];
const IMPORT_VISIBILITY_ANNOTATION_OR_MEMBER: &[KeywordOwner] = &[
    KeywordOwner::ImportVisibility,
    KeywordOwner::AnnotationName,
    KeywordOwner::MemberIdentifier,
];
const IMPORT_FIELD: &[KeywordOwner] = &[KeywordOwner::ImportField];
const ENTRY_FUNCTION_OR_PARAM_OR_MEMBER: &[KeywordOwner] = &[
    KeywordOwner::EntryModifier,
    KeywordOwner::FunctionModifier,
    KeywordOwner::DeclarationName,
    KeywordOwner::ParameterName,
    KeywordOwner::MemberIdentifier,
];
const NUCLEUM_HEAD: &[KeywordOwner] = &[
    KeywordOwner::AnnotationName,
    KeywordOwner::DeclarationIntroducer,
];
const ANNOTATION_MODIFIER_OR_KERNEL_MODE: &[KeywordOwner] =
    &[KeywordOwner::AnnotationModifier, KeywordOwner::KernelMode];
const ANNOTATION_NAME_OR_KERNEL_MODE: &[KeywordOwner] =
    &[KeywordOwner::AnnotationName, KeywordOwner::KernelMode];
const ANNOTATION_NAME: &[KeywordOwner] = &[KeywordOwner::AnnotationName];
const TYPE_PARAMETER: &[KeywordOwner] = &[KeywordOwner::TypeParameter];
const REST_PATTERN: &[KeywordOwner] =
    &[KeywordOwner::RestPattern, KeywordOwner::AnnotationModifier];
const FUNCTION_MODIFIER: &[KeywordOwner] = &[KeywordOwner::FunctionModifier];
const ENTRY_OR_FUNCTION_MODIFIER: &[KeywordOwner] =
    &[KeywordOwner::EntryModifier, KeywordOwner::FunctionModifier];
const PARAMETER_MODE: &[KeywordOwner] = &[KeywordOwner::ParameterMode, KeywordOwner::IterationMode];
const ALIAS_MARKER: &[KeywordOwner] = &[KeywordOwner::AliasMarker];
const ITERATION_MODE: &[KeywordOwner] = &[KeywordOwner::IterationMode];
const SPREAD_EXPRESSION: &[KeywordOwner] = &[KeywordOwner::SpreadExpression];
const CALLABLE_POSTURE: &[KeywordOwner] = &[KeywordOwner::CallablePosture];
const CONTROL_OPERATION: &[KeywordOwner] = &[KeywordOwner::ControlOperation];
const TYPE_NAME: &[KeywordOwner] = &[KeywordOwner::TypeName];
const TYPE_NAME_OR_CONSTRUCTOR: &[KeywordOwner] =
    &[KeywordOwner::TypeName, KeywordOwner::Constructor];
const SCRIBE_STATEMENT: &[KeywordOwner] = &[KeywordOwner::ScribeStatement];
const BUILTIN_CALL: &[KeywordOwner] = &[KeywordOwner::BuiltinCall];
const LITERAL: &[KeywordOwner] = &[KeywordOwner::Literal];
const OPERATOR: &[KeywordOwner] = &[KeywordOwner::Operator];
const DECLARATION_INTRODUCER: &[KeywordOwner] = &[KeywordOwner::DeclarationIntroducer];
/// The writable-binding cell: `varia` (local, field, binder) and `in`
/// (parameter, argument marker) are one cell, so a pack spells them with one
/// word and the word is claimed in every position either key was.
const MUT_CELL: &[KeywordOwner] = &[
    KeywordOwner::DeclarationIntroducer,
    KeywordOwner::ParameterMode,
    KeywordOwner::IterationMode,
];
const CONTROL_FLOW: &[KeywordOwner] = &[KeywordOwner::ControlFlow];
const EXPRESSION_INTRODUCER: &[KeywordOwner] = &[KeywordOwner::ExpressionIntroducer];
const RANGE_OPERATOR: &[KeywordOwner] = &[KeywordOwner::RangeOperator];
const RETIRED_MEMBERSHIP: &[KeywordOwner] = &[KeywordOwner::RetiredMembership];
const RETIRED_RANGE_OPERATOR: &[KeywordOwner] = &[KeywordOwner::RetiredRangeOperator];
const STATEMENT_INTRODUCER: &[KeywordOwner] = &[KeywordOwner::StatementIntroducer];
const DECLARATION_MARKER: &[KeywordOwner] = &[KeywordOwner::DeclarationMarker];
const REDUCTION_HEAD: &[KeywordOwner] = &[KeywordOwner::ReductionHead];
const REDUCTION_OPERATOR: &[KeywordOwner] = &[KeywordOwner::ReductionOperator];
const CONVERSION_POLICY: &[KeywordOwner] = &[KeywordOwner::ConversionPolicy];
const TENSOR_METHOD_POLICY: &[KeywordOwner] = &[KeywordOwner::TensorMethodPolicy];
const COALESCE_EACH: &[KeywordOwner] = &[KeywordOwner::CoalesceEach];
const REDUCTION_SCAN_GROUP: &[KeywordOwner] =
    &[KeywordOwner::ReductionGroup, KeywordOwner::ScanGroup];
const SORT_HEAD: &[KeywordOwner] = &[KeywordOwner::SortHead];
const SORT_DIRECTION: &[KeywordOwner] = &[KeywordOwner::SortDirection];
const PAIRING_SEPARATOR: &[KeywordOwner] = &[KeywordOwner::PairingSeparator];
const CARRIED_REDUCTION_CARRY: &[KeywordOwner] = &[KeywordOwner::CarriedReductionCarry];
const CARRIED_REDUCTION_STOP: &[KeywordOwner] = &[KeywordOwner::CarriedReductionStop];
const SCAN_HEAD: &[KeywordOwner] = &[KeywordOwner::ScanHead];
const SCAN_TOTAL: &[KeywordOwner] = &[KeywordOwner::ScanTotal];
const SCAN_TOTAL_MODE: &[KeywordOwner] = &[KeywordOwner::ScanTotalMode];
const SCAN_ORDER: &[KeywordOwner] = &[KeywordOwner::ScanOrder];
// `omnia` serves declaration markers, reduction operators, and `fac` modifiers;
// those slots share one spelling but still belong to separate grammar productions.
const DECLARATION_MARKER_OR_REDUCTION_OPERATOR: &[KeywordOwner] = &[
    KeywordOwner::DeclarationMarker,
    KeywordOwner::ReductionOperator,
    KeywordOwner::FacModifier,
];
// WHY: `machina` (en `device`) is claimed only directly after `fac`; everywhere
// else it stays an ordinary identifier, so `let int device ← 1` is legal.
const FAC_MODIFIER: &[KeywordOwner] = &[KeywordOwner::FacModifier];
const CONVERSION_HINT_REDUCTION_SCAN_HEAD: &[KeywordOwner] = &[
    KeywordOwner::ConversionHint,
    KeywordOwner::ReductionHead,
    KeywordOwner::ScanHead,
];
// WHY: `ad` opens the route expression; the `@ '<route>'` handler annotation
// moved to its own registry identity (`responsum`) so reader packs can spell
// the two ends apart (en: `call` opens, `answer` receives).
const ROUTE_EXPRESSION: &[KeywordOwner] = &[KeywordOwner::RouteExpression];
const ANNOTATION_MODIFIER: &[KeywordOwner] = &[KeywordOwner::AnnotationModifier];
// Test annotation spellings can be claimed after `@` as well as in the named
// contextual slots below. General name-slot exemptions are handled separately
// by `keyword_owner_is_identifier_like`; they are not encoded by these lists.
const TEST_ANNOTATION_NAME: &[KeywordOwner] = &[
    KeywordOwner::AnnotationName,
    KeywordOwner::DeclarationName,
    KeywordOwner::ParameterName,
    KeywordOwner::MemberIdentifier,
];

// Families are keyed by Latin spelling so completeness checks do not depend on
// token variants or on which reader locale supplies the source spelling.
const CONDITIONAL_GROUP: &[&str] = &["si", "sin", "secus"];
const CHOICE_GROUP: &[&str] = &["elige", "casu", "ceterum"];
const PATTERN_CHOICE_GROUP: &[&str] = &["discerne", "casu", "ceterum"];
const TRY_RECOVERY_GROUP: &[&str] = &["cape"];
const LOOP_GROUP: &[&str] = &["dum", "fac", "itera", "apud", "perge", "rumpe"];
const CLOSURE_GROUP: &[&str] = &["clausura", "nucleum"];
const RELATIONAL_VIEW_GROUP: &[&str] = &["schema", "columna"];

/// Static keyword families in declaration order, exposed through [`keyword_group_specs`].
///
/// Member keys refer into the Latin registry, including tokenless rows if listed.
/// The test-only group self-check validates structural references, not pack
/// translations.
pub static KEYWORD_GROUP_SPECS: &[KeywordGroupSpec] = &[
    KeywordGroupSpec {
        id: "conditional",
        members: CONDITIONAL_GROUP,
    },
    KeywordGroupSpec {
        id: "choice",
        members: CHOICE_GROUP,
    },
    KeywordGroupSpec {
        id: "pattern_choice",
        members: PATTERN_CHOICE_GROUP,
    },
    KeywordGroupSpec {
        id: "try_recovery",
        members: TRY_RECOVERY_GROUP,
    },
    KeywordGroupSpec {
        id: "loop",
        members: LOOP_GROUP,
    },
    KeywordGroupSpec {
        id: "closure",
        members: CLOSURE_GROUP,
    },
    KeywordGroupSpec {
        id: "relational_view",
        members: RELATIONAL_VIEW_GROUP,
    },
];

/// Latin spelling registry in deterministic declaration order.
///
/// Exposed through [`keyword_specs`]. Text keys must be unique, and token
/// identities must be unit variants for discriminant lookup. For shared
/// identities, place the canonical row last so reverse lookup selects it.
/// Index construction itself does not validate these rules.
pub static KEYWORD_SPECS: &[KeywordSpec] = &[
    // === Keywords: Declarations ===
    KeywordSpec {
        text: "discretio",
        token_kind: Some(TokenKind::Discretio),
        scope: KeywordScope::Contextual(DECLARATION_INTRODUCER),
        category: KeywordKind::Declaration,
    },
    KeywordSpec {
        text: "fixum",
        token_kind: Some(TokenKind::Fixum),
        scope: KeywordScope::Contextual(DECLARATION_INTRODUCER),
        category: KeywordKind::Declaration,
    },
    KeywordSpec {
        text: "functio",
        token_kind: Some(TokenKind::Functio),
        scope: KeywordScope::Contextual(DECLARATION_INTRODUCER),
        category: KeywordKind::Declaration,
    },
    KeywordSpec {
        text: "genus",
        token_kind: Some(TokenKind::Genus),
        scope: KeywordScope::Contextual(DECLARATION_INTRODUCER),
        category: KeywordKind::Declaration,
    },
    KeywordSpec {
        text: "iuncta",
        token_kind: Some(TokenKind::Iuncta),
        scope: KeywordScope::Contextual(TYPE_NAME_OR_CONSTRUCTOR),
        category: KeywordKind::Declaration,
    },
    KeywordSpec {
        text: "implendum",
        token_kind: Some(TokenKind::Implendum),
        scope: KeywordScope::Contextual(DECLARATION_INTRODUCER),
        category: KeywordKind::Declaration,
    },
    KeywordSpec {
        text: "importa",
        token_kind: Some(TokenKind::Importa),
        scope: KeywordScope::Contextual(DECLARATION_INTRODUCER),
        category: KeywordKind::Declaration,
    },
    // `regio` (en `module`) names the file. It is tokenless: the parser
    // claims it as a file-header declaration, while ordinary name uses retain
    // their identifier spelling.
    KeywordSpec {
        text: "regio",
        token_kind: None,
        scope: KeywordScope::Contextual(DECLARATION_INTRODUCER),
        category: KeywordKind::Declaration,
    },
    KeywordSpec {
        text: "modulus",
        token_kind: Some(TokenKind::Modulus),
        scope: KeywordScope::Contextual(TYPE_NAME),
        category: KeywordKind::TypeOperation,
    },
    KeywordSpec {
        text: "ordo",
        token_kind: Some(TokenKind::Ordo),
        scope: KeywordScope::Contextual(DECLARATION_INTRODUCER),
        category: KeywordKind::Declaration,
    },
    KeywordSpec {
        text: "sit",
        token_kind: Some(TokenKind::Sit),
        scope: KeywordScope::Contextual(DECLARATION_INTRODUCER),
        category: KeywordKind::Declaration,
    },
    KeywordSpec {
        text: "typus",
        token_kind: Some(TokenKind::Typus),
        scope: KeywordScope::Contextual(DECLARATION_INTRODUCER),
        category: KeywordKind::Declaration,
    },
    // `schema` introduces a relational heading; `columna` declares one column
    // inside a schema body. Both claim the declaration-introducer slot.
    KeywordSpec {
        text: "columna",
        token_kind: Some(TokenKind::Columna),
        scope: KeywordScope::Contextual(DECLARATION_INTRODUCER),
        category: KeywordKind::Declaration,
    },
    KeywordSpec {
        text: "schema",
        token_kind: Some(TokenKind::Schema),
        scope: KeywordScope::Contextual(DECLARATION_INTRODUCER),
        category: KeywordKind::Declaration,
    },
    KeywordSpec {
        text: "varia",
        token_kind: Some(TokenKind::Varia),
        scope: KeywordScope::Contextual(MUT_CELL),
        category: KeywordKind::Declaration,
    },
    // === Keywords: Modifiers ===
    KeywordSpec {
        text: "ceteri",
        token_kind: Some(TokenKind::Ceteri),
        scope: KeywordScope::Contextual(REST_PATTERN),
        category: KeywordKind::Modifier,
    },
    KeywordSpec {
        text: "errata",
        token_kind: Some(TokenKind::Errata),
        scope: KeywordScope::Contextual(FUNCTION_MODIFIER),
        category: KeywordKind::Modifier,
    },
    KeywordSpec {
        text: "exitus",
        token_kind: Some(TokenKind::Exitus),
        scope: KeywordScope::Contextual(ENTRY_OR_FUNCTION_MODIFIER),
        category: KeywordKind::Modifier,
    },
    KeywordSpec {
        text: "generis",
        token_kind: Some(TokenKind::Generis),
        scope: KeywordScope::Contextual(GENUS_MEMBER_OR_FUNCTION_MODIFIER),
        category: KeywordKind::Modifier,
    },
    KeywordSpec {
        text: "iacit",
        token_kind: Some(TokenKind::Iacit),
        scope: KeywordScope::Contextual(FUNCTION_MODIFIER),
        category: KeywordKind::Modifier,
    },
    KeywordSpec {
        text: "immutata",
        token_kind: Some(TokenKind::Immutata),
        scope: KeywordScope::Contextual(FUNCTION_MODIFIER),
        category: KeywordKind::Modifier,
    },
    KeywordSpec {
        text: "interna",
        token_kind: Some(TokenKind::Interna),
        scope: KeywordScope::Contextual(IMPORT_VISIBILITY_ANNOTATION_OR_MEMBER),
        category: KeywordKind::Modifier,
    },
    KeywordSpec {
        text: "liber",
        token_kind: Some(TokenKind::Liber),
        scope: KeywordScope::Contextual(FUNCTION_MODIFIER),
        category: KeywordKind::Modifier,
    },
    KeywordSpec {
        text: "purus",
        token_kind: Some(TokenKind::Purus),
        scope: KeywordScope::Contextual(FUNCTION_MODIFIER),
        category: KeywordKind::Modifier,
    },
    KeywordSpec {
        text: "magnitudo",
        token_kind: Some(TokenKind::Magnitudo),
        scope: KeywordScope::Contextual(TYPE_PARAMETER),
        category: KeywordKind::Modifier,
    },
    // `signatus` / `insignatus` (en `signed` / `unsigned`) are claimed only in
    // generic parameter lists before an identifier; elsewhere they are names.
    KeywordSpec {
        text: "signatus",
        token_kind: Some(TokenKind::Signatus),
        scope: KeywordScope::Contextual(TYPE_PARAMETER),
        category: KeywordKind::Modifier,
    },
    KeywordSpec {
        text: "insignatus",
        token_kind: Some(TokenKind::Insignatus),
        scope: KeywordScope::Contextual(TYPE_PARAMETER),
        category: KeywordKind::Modifier,
    },
    // `bits` (en and la alike, matching the `b8`..`b64` markers) is claimed only in
    // generic parameter lists before an identifier; elsewhere it is a name.
    KeywordSpec {
        text: "bits",
        token_kind: Some(TokenKind::Bits),
        scope: KeywordScope::Contextual(TYPE_PARAMETER),
        category: KeywordKind::Modifier,
    },
    // `verbum` (en `word`) is claimed only in generic parameter lists before an
    // identifier; elsewhere it is a name.
    KeywordSpec {
        text: "verbum",
        token_kind: Some(TokenKind::Verbum),
        scope: KeywordScope::Contextual(TYPE_PARAMETER),
        category: KeywordKind::Modifier,
    },
    // `pagina` (en `page`) is claimed only in generic parameter lists before an
    // identifier; elsewhere it is a name.
    KeywordSpec {
        text: "pagina",
        token_kind: Some(TokenKind::Pagina),
        scope: KeywordScope::Contextual(TYPE_PARAMETER),
        category: KeywordKind::Modifier,
    },
    KeywordSpec {
        text: "optiones",
        token_kind: Some(TokenKind::Optiones),
        scope: KeywordScope::Contextual(FUNCTION_MODIFIER),
        category: KeywordKind::Modifier,
    },
    KeywordSpec {
        text: "privata",
        token_kind: Some(TokenKind::Privata),
        scope: KeywordScope::Contextual(IMPORT_VISIBILITY_ANNOTATION_OR_MEMBER),
        category: KeywordKind::Modifier,
    },
    KeywordSpec {
        text: "protecta",
        token_kind: Some(TokenKind::Protecta),
        scope: KeywordScope::Contextual(ANNOTATION_NAME),
        category: KeywordKind::Modifier,
    },
    KeywordSpec {
        text: "publica",
        token_kind: Some(TokenKind::Publica),
        scope: KeywordScope::Contextual(IMPORT_VISIBILITY_ANNOTATION_OR_MEMBER),
        category: KeywordKind::Modifier,
    },
    // `visibilitas` names the visibility field of a braced import record
    // (`import { from = "…", visibility = public }`). It is claimed only in that
    // field-name slot and stays an ordinary identifier everywhere else.
    KeywordSpec {
        text: "visibilitas",
        token_kind: None,
        scope: KeywordScope::Contextual(IMPORT_FIELD),
        category: KeywordKind::Modifier,
    },
    KeywordSpec {
        text: "sponte",
        token_kind: Some(TokenKind::Sponte),
        scope: KeywordScope::Contextual(DECLARATION_MARKER),
        category: KeywordKind::Modifier,
    },
    // === Keywords: Control flow ===
    KeywordSpec {
        text: "apud",
        token_kind: Some(TokenKind::Apud),
        scope: KeywordScope::Contextual(CONTROL_FLOW),
        category: KeywordKind::ControlFlow,
    },
    KeywordSpec {
        text: "casu",
        token_kind: Some(TokenKind::Casu),
        scope: KeywordScope::Contextual(CONTROL_FLOW),
        category: KeywordKind::ControlFlow,
    },
    KeywordSpec {
        text: "ceterum",
        token_kind: Some(TokenKind::Ceterum),
        scope: KeywordScope::Contextual(CONTROL_FLOW),
        category: KeywordKind::ControlFlow,
    },
    KeywordSpec {
        text: "custodi",
        token_kind: Some(TokenKind::Custodi),
        scope: KeywordScope::Contextual(CONTROL_FLOW),
        category: KeywordKind::ControlFlow,
    },
    KeywordSpec {
        text: "discerne",
        token_kind: Some(TokenKind::Discerne),
        scope: KeywordScope::Contextual(CONTROL_FLOW),
        category: KeywordKind::ControlFlow,
    },
    KeywordSpec {
        text: "dum",
        token_kind: Some(TokenKind::Dum),
        scope: KeywordScope::Contextual(CONTROL_FLOW),
        category: KeywordKind::ControlFlow,
    },
    KeywordSpec {
        text: "elige",
        token_kind: Some(TokenKind::Elige),
        scope: KeywordScope::Contextual(CONTROL_FLOW),
        category: KeywordKind::ControlFlow,
    },
    KeywordSpec {
        text: "ergo",
        token_kind: Some(TokenKind::Ergo),
        scope: KeywordScope::Contextual(CONTROL_FLOW),
        // Compact statement-body joint only; clausura uses glyph TokenKind::Therefore.
        category: KeywordKind::ControlFlow,
    },
    KeywordSpec {
        text: "fac",
        token_kind: Some(TokenKind::Fac),
        scope: KeywordScope::Contextual(CONTROL_FLOW),
        category: KeywordKind::ControlFlow,
    },
    KeywordSpec {
        text: "itera",
        token_kind: Some(TokenKind::Itera),
        scope: KeywordScope::Contextual(CONTROL_FLOW),
        category: KeywordKind::ControlFlow,
    },
    KeywordSpec {
        text: "secus",
        token_kind: Some(TokenKind::Secus),
        scope: KeywordScope::Contextual(CONTROL_FLOW),
        category: KeywordKind::ControlFlow,
    },
    KeywordSpec {
        text: "si",
        token_kind: Some(TokenKind::Si),
        scope: KeywordScope::Contextual(CONTROL_FLOW),
        category: KeywordKind::ControlFlow,
    },
    KeywordSpec {
        text: "sin",
        token_kind: Some(TokenKind::Sin),
        scope: KeywordScope::Contextual(CONTROL_FLOW),
        category: KeywordKind::ControlFlow,
    },
    // === Keywords: Transfer ===
    KeywordSpec {
        text: "perge",
        token_kind: Some(TokenKind::Perge),
        scope: KeywordScope::Contextual(CONTROL_FLOW),
        category: KeywordKind::Transfer,
    },
    KeywordSpec {
        text: "redde",
        token_kind: Some(TokenKind::Redde),
        scope: KeywordScope::Contextual(CONTROL_FLOW),
        category: KeywordKind::Transfer,
    },
    KeywordSpec {
        text: "rumpe",
        token_kind: Some(TokenKind::Rumpe),
        scope: KeywordScope::Contextual(CONTROL_FLOW),
        category: KeywordKind::Transfer,
    },
    KeywordSpec {
        text: "tacet",
        token_kind: Some(TokenKind::Tacet),
        scope: KeywordScope::Contextual(STATEMENT_INTRODUCER),
        category: KeywordKind::Transfer,
    },
    // === Keywords: Error handling ===
    KeywordSpec {
        text: "adfirma",
        token_kind: Some(TokenKind::Adfirma),
        scope: KeywordScope::Contextual(CONTROL_FLOW),
        category: KeywordKind::ErrorHandling,
    },
    KeywordSpec {
        text: "cape",
        token_kind: Some(TokenKind::Cape),
        scope: KeywordScope::Contextual(CONTROL_FLOW),
        category: KeywordKind::ErrorHandling,
    },
    // `trap` is the capture boundary: an expression keyword that reifies the
    // error channel into a value union. Claimed only in expression-primary
    // position, so the spelling stays available as an ordinary identifier
    // everywhere else.
    KeywordSpec {
        text: "capta",
        token_kind: Some(TokenKind::Trap),
        scope: KeywordScope::Contextual(EXPRESSION_INTRODUCER),
        category: KeywordKind::ErrorHandling,
    },
    KeywordSpec {
        text: "iace",
        token_kind: Some(TokenKind::Iace),
        scope: KeywordScope::Contextual(CONTROL_FLOW),
        category: KeywordKind::ErrorHandling,
    },
    KeywordSpec {
        text: "mori",
        token_kind: Some(TokenKind::Mori),
        scope: KeywordScope::Contextual(CONTROL_FLOW),
        category: KeywordKind::ErrorHandling,
    },
    KeywordSpec {
        text: "requirit",
        token_kind: Some(TokenKind::Requirit),
        scope: KeywordScope::Contextual(CONTROL_FLOW),
        category: KeywordKind::ErrorHandling,
    },
    KeywordSpec {
        text: "reice",
        token_kind: Some(TokenKind::Reice),
        scope: KeywordScope::Contextual(CONTROL_FLOW),
        category: KeywordKind::ErrorHandling,
    },
    // === Keywords: Async ===
    KeywordSpec {
        text: "cede",
        token_kind: Some(TokenKind::Cede),
        scope: KeywordScope::Contextual(CONTROL_FLOW),
        category: KeywordKind::Async,
    },
    KeywordSpec {
        text: "clausura",
        token_kind: Some(TokenKind::Clausura),
        scope: KeywordScope::Contextual(EXPRESSION_INTRODUCER),
        category: KeywordKind::Async,
    },
    // === Contextual callable-posture spellings ===
    // WHY: morphology-driven async/stream posture; claimed in signature slots,
    // not globally reserved.
    KeywordSpec {
        text: "fiet",
        token_kind: Some(TokenKind::Fiet),
        scope: KeywordScope::Contextual(CALLABLE_POSTURE),
        category: KeywordKind::Async,
    },
    KeywordSpec {
        text: "fiunt",
        token_kind: Some(TokenKind::Fiunt),
        scope: KeywordScope::Contextual(CALLABLE_POSTURE),
        category: KeywordKind::Async,
    },
    // === Contextual control-operation spellings ===
    KeywordSpec {
        text: "tacebit",
        token_kind: Some(TokenKind::Tacebit),
        scope: KeywordScope::Contextual(CONTROL_OPERATION),
        category: KeywordKind::Async,
    },
    // === Keywords: Boolean/null ===
    KeywordSpec {
        text: "falsum",
        token_kind: Some(TokenKind::Falsum),
        scope: KeywordScope::Contextual(LITERAL),
        category: KeywordKind::Literal,
    },
    // The null value `nulla` (en `null`) is distinct from the null type
    // `nihil` (en `none`). The value retains the token identity `Nihil`;
    // token names need not match current source spellings.
    KeywordSpec {
        text: "nulla",
        token_kind: Some(TokenKind::Nihil),
        scope: KeywordScope::Contextual(LITERAL),
        category: KeywordKind::Literal,
    },
    KeywordSpec {
        text: "verum",
        token_kind: Some(TokenKind::Verum),
        scope: KeywordScope::Contextual(LITERAL),
        category: KeywordKind::Literal,
    },
    // `nonnumerus` is tokenless so the parser can claim it only in a literal
    // slot; calls and declaration/member names remain ordinary identifiers.
    KeywordSpec {
        text: "nonnumerus",
        token_kind: None,
        scope: KeywordScope::Contextual(LITERAL),
        category: KeywordKind::Literal,
    },
    // `vacua` is a tokenless empty-collection marker. Parser-owned expression
    // claiming and reader-pack spelling lookup use its Latin key directly;
    // absence of a token identity does not make the row inactive.
    KeywordSpec {
        text: "vacua",
        token_kind: None,
        scope: KeywordScope::Contextual(EXPRESSION_INTRODUCER),
        category: KeywordKind::Literal,
    },
    // === Keywords: Reduction operators ===
    // `summa` is an operator only after `reducta via`; `filum` names the
    // optional sum carrier. Both remain tokenless and pack-driven.
    KeywordSpec {
        text: "summa",
        token_kind: None,
        scope: KeywordScope::Contextual(REDUCTION_OPERATOR),
        category: KeywordKind::Misc,
    },
    KeywordSpec {
        text: "filum",
        token_kind: None,
        scope: KeywordScope::Contextual(EXPRESSION_INTRODUCER),
        category: KeywordKind::Misc,
    },
    // `maxima`/`minima` are reduction operators only after `reducta via`.
    KeywordSpec {
        text: "maxima",
        token_kind: None,
        scope: KeywordScope::Contextual(REDUCTION_OPERATOR),
        category: KeywordKind::Misc,
    },
    KeywordSpec {
        text: "minima",
        token_kind: None,
        scope: KeywordScope::Contextual(REDUCTION_OPERATOR),
        category: KeywordKind::Misc,
    },
    // === Keywords: Reduce expression (`reducta via Op ex source`) ===
    // The `reducta` expression begins here; `pro` names the optional grouping key
    // after the source and `apud` clause, and the remaining rows are op words
    // claimed after `via`. All are tokenless: each lexes as an ordinary
    // identifier and is claimed by Latin key only in its grammar slot. The op
    // words `summa`, `maxima`, `minima`, and token-bearing `omnia` have separate rows.
    KeywordSpec {
        text: "reducta",
        token_kind: None,
        scope: KeywordScope::Contextual(REDUCTION_HEAD),
        category: KeywordKind::Misc,
    },
    KeywordSpec {
        text: "cum",
        token_kind: None,
        scope: KeywordScope::Contextual(PAIRING_SEPARATOR),
        category: KeywordKind::Misc,
    },
    KeywordSpec {
        text: "fer",
        token_kind: None,
        scope: KeywordScope::Contextual(CARRIED_REDUCTION_CARRY),
        category: KeywordKind::Misc,
    },
    KeywordSpec {
        text: "siste",
        token_kind: None,
        scope: KeywordScope::Contextual(CARRIED_REDUCTION_STOP),
        category: KeywordKind::Misc,
    },
    KeywordSpec {
        text: "pro",
        token_kind: None,
        scope: KeywordScope::Contextual(REDUCTION_SCAN_GROUP),
        category: KeywordKind::Misc,
    },
    KeywordSpec {
        text: "factum",
        token_kind: None,
        scope: KeywordScope::Contextual(REDUCTION_OPERATOR),
        category: KeywordKind::Misc,
    },
    KeywordSpec {
        text: "numeratio",
        token_kind: None,
        scope: KeywordScope::Contextual(REDUCTION_OPERATOR),
        category: KeywordKind::Misc,
    },
    KeywordSpec {
        text: "quilibet",
        token_kind: None,
        scope: KeywordScope::Contextual(REDUCTION_OPERATOR),
        category: KeywordKind::Misc,
    },
    KeywordSpec {
        text: "argmaxima",
        token_kind: None,
        scope: KeywordScope::Contextual(REDUCTION_OPERATOR),
        category: KeywordKind::Misc,
    },
    KeywordSpec {
        text: "argminima",
        token_kind: None,
        scope: KeywordScope::Contextual(REDUCTION_OPERATOR),
        category: KeywordKind::Misc,
    },
    KeywordSpec {
        text: "prima",
        token_kind: None,
        scope: KeywordScope::Contextual(REDUCTION_OPERATOR),
        category: KeywordKind::Misc,
    },
    // === Keywords: Conversion policy words (`x ↦ T via Policy`, `a ↤ x via Policy`) ===
    // Tokenless and pack-driven: each lexes as an ordinary identifier and is
    // claimed by canonical key only inside `parse_via_clause`.
    KeywordSpec {
        text: "le",
        token_kind: None,
        scope: KeywordScope::Contextual(CONVERSION_POLICY),
        category: KeywordKind::Misc,
    },
    KeywordSpec {
        text: "be",
        token_kind: None,
        scope: KeywordScope::Contextual(CONVERSION_POLICY),
        category: KeywordKind::Misc,
    },
    KeywordSpec {
        text: "hex",
        token_kind: None,
        scope: KeywordScope::Contextual(CONVERSION_POLICY),
        category: KeywordKind::Misc,
    },
    KeywordSpec {
        text: "bin",
        token_kind: None,
        scope: KeywordScope::Contextual(CONVERSION_POLICY),
        category: KeywordKind::Misc,
    },
    KeywordSpec {
        text: "oct",
        token_kind: None,
        scope: KeywordScope::Contextual(CONVERSION_POLICY),
        category: KeywordKind::Misc,
    },
    KeywordSpec {
        text: "code",
        token_kind: None,
        scope: KeywordScope::Contextual(CONVERSION_POLICY),
        category: KeywordKind::Misc,
    },
    KeywordSpec {
        text: "floor",
        token_kind: None,
        scope: KeywordScope::Contextual(CONVERSION_POLICY),
        category: KeywordKind::Misc,
    },
    KeywordSpec {
        text: "ceil",
        token_kind: None,
        scope: KeywordScope::Contextual(CONVERSION_POLICY),
        category: KeywordKind::Misc,
    },
    KeywordSpec {
        text: "trunc",
        token_kind: None,
        scope: KeywordScope::Contextual(CONVERSION_POLICY),
        category: KeywordKind::Misc,
    },
    KeywordSpec {
        text: "half_even",
        token_kind: None,
        scope: KeywordScope::Contextual(CONVERSION_POLICY),
        category: KeywordKind::Misc,
    },
    // Tokenless tensor method policy words remain ordinary identifiers.
    KeywordSpec {
        text: "interleaved",
        token_kind: None,
        scope: KeywordScope::Contextual(TENSOR_METHOD_POLICY),
        category: KeywordKind::Misc,
    },
    KeywordSpec {
        text: "half",
        token_kind: None,
        scope: KeywordScope::Contextual(TENSOR_METHOD_POLICY),
        category: KeywordKind::Misc,
    },
    KeywordSpec {
        text: "full",
        token_kind: None,
        scope: KeywordScope::Contextual(TENSOR_METHOD_POLICY),
        category: KeywordKind::Misc,
    },
    KeywordSpec {
        text: "causal",
        token_kind: None,
        scope: KeywordScope::Contextual(TENSOR_METHOD_POLICY),
        category: KeywordKind::Misc,
    },
    // `singula` right after `vel` makes the coalesce element-wise (ruling
    // 2026-11-16): each none cell becomes the fallback. Tokenless and claimed
    // only in that slot.
    KeywordSpec {
        text: "singula",
        token_kind: None,
        scope: KeywordScope::Contextual(COALESCE_EACH),
        category: KeywordKind::Misc,
    },
    // === Keywords: Sort expression (`ordinata via Dir ex source`) ===
    // `ordinata` heads the expression and `ascendens` / `descendens` name the
    // direction after `via`. All three are tokenless: each lexes as an
    // ordinary identifier and is claimed by Latin key only in its grammar slot.
    KeywordSpec {
        text: "ordinata",
        token_kind: None,
        scope: KeywordScope::Contextual(SORT_HEAD),
        category: KeywordKind::Misc,
    },
    KeywordSpec {
        text: "ascendens",
        token_kind: None,
        scope: KeywordScope::Contextual(SORT_DIRECTION),
        category: KeywordKind::Misc,
    },
    KeywordSpec {
        text: "descendens",
        token_kind: None,
        scope: KeywordScope::Contextual(SORT_DIRECTION),
        category: KeywordKind::Misc,
    },
    // === Keywords: Ordered prefix scan ===
    // The scan mode words are shared as source spellings by all reader packs;
    // they remain contextual in the scan grammar slots.
    KeywordSpec {
        text: "scan",
        token_kind: None,
        scope: KeywordScope::Contextual(SCAN_HEAD),
        category: KeywordKind::Misc,
    },
    KeywordSpec {
        text: "scan_total",
        token_kind: None,
        scope: KeywordScope::Contextual(SCAN_TOTAL),
        category: KeywordKind::Misc,
    },
    KeywordSpec {
        text: "scan_inclusive",
        token_kind: None,
        scope: KeywordScope::Contextual(SCAN_TOTAL_MODE),
        category: KeywordKind::Misc,
    },
    KeywordSpec {
        text: "scan_exclusive",
        token_kind: None,
        scope: KeywordScope::Contextual(SCAN_TOTAL_MODE),
        category: KeywordKind::Misc,
    },
    KeywordSpec {
        text: "scan_order",
        token_kind: None,
        scope: KeywordScope::Contextual(SCAN_ORDER),
        category: KeywordKind::Misc,
    },
    // === Keywords: Logical operators ===
    KeywordSpec {
        text: "aut",
        token_kind: Some(TokenKind::Aut),
        scope: KeywordScope::Contextual(OPERATOR),
        category: KeywordKind::Operator,
    },
    KeywordSpec {
        text: "est",
        token_kind: Some(TokenKind::Est),
        scope: KeywordScope::Contextual(OPERATOR),
        category: KeywordKind::Operator,
    },
    KeywordSpec {
        text: "et",
        token_kind: Some(TokenKind::Et),
        scope: KeywordScope::Contextual(OPERATOR),
        category: KeywordKind::Operator,
    },
    KeywordSpec {
        text: "non",
        token_kind: Some(TokenKind::Non),
        scope: KeywordScope::Contextual(OPERATOR),
        category: KeywordKind::Operator,
    },
    KeywordSpec {
        text: "vel",
        token_kind: Some(TokenKind::Vel),
        scope: KeywordScope::Contextual(OPERATOR),
        category: KeywordKind::Operator,
    },
    // === Keywords: Objects ===
    KeywordSpec {
        text: "ego",
        token_kind: Some(TokenKind::Ego),
        scope: KeywordScope::Contextual(EXPRESSION_INTRODUCER),
        category: KeywordKind::Object,
    },
    KeywordSpec {
        text: "finge",
        token_kind: Some(TokenKind::Finge),
        scope: KeywordScope::Contextual(EXPRESSION_INTRODUCER),
        category: KeywordKind::Object,
    },
    KeywordSpec {
        text: "implet",
        token_kind: Some(TokenKind::Implet),
        scope: KeywordScope::Contextual(GENUS_HEADER),
        category: KeywordKind::Object,
    },
    // === Keywords: Output ===
    KeywordSpec {
        text: "mone",
        token_kind: Some(TokenKind::Mone),
        scope: KeywordScope::Contextual(SCRIBE_STATEMENT),
        category: KeywordKind::Output,
    },
    KeywordSpec {
        text: "nota",
        token_kind: Some(TokenKind::Nota),
        scope: KeywordScope::Contextual(SCRIBE_STATEMENT),
        category: KeywordKind::Output,
    },
    KeywordSpec {
        text: "scribe",
        token_kind: Some(TokenKind::Scribe),
        scope: KeywordScope::Alias { canonical: "nota" },
        category: KeywordKind::Output,
    },
    KeywordSpec {
        text: "vide",
        token_kind: Some(TokenKind::Vide),
        scope: KeywordScope::Contextual(SCRIBE_STATEMENT),
        category: KeywordKind::Output,
    },
    // === Keywords: Entry points ===
    KeywordSpec {
        text: "argumenta",
        token_kind: Some(TokenKind::Argumenta),
        scope: KeywordScope::Contextual(ENTRY_FUNCTION_OR_PARAM_OR_MEMBER),
        category: KeywordKind::EntryPoint,
    },
    KeywordSpec {
        text: "incipit",
        token_kind: Some(TokenKind::Incipit),
        scope: KeywordScope::Contextual(DECLARATION_INTRODUCER),
        category: KeywordKind::EntryPoint,
    },
    // === Keywords: Endpoint ===
    // WHY: the `@ '<route>'` handler annotation owns a registry identity apart
    // from the route-expression word so a reader pack can spell the two ends
    // differently (en spells the annotation `answer` and keeps `call` for the
    // opener). Tokenless (`token_kind: None`) like `commune`: `responsum` is
    // claimed only after `@` (`ANNOTATION_NAME`), so `answer` / `responsum`
    // remain ordinary identifiers in declarations and expressions instead of
    // dispatching as `TokenKind::Ad` route expressions.
    KeywordSpec {
        text: "responsum",
        token_kind: None,
        scope: KeywordScope::Contextual(ANNOTATION_NAME),
        category: KeywordKind::Endpoint,
    },
    KeywordSpec {
        text: "ad",
        token_kind: Some(TokenKind::Ad),
        scope: KeywordScope::Contextual(ROUTE_EXPRESSION),
        category: KeywordKind::Endpoint,
    },
    // === Keywords: Misc ===
    KeywordSpec {
        text: "ab",
        token_kind: Some(TokenKind::Ab),
        scope: KeywordScope::Contextual(ITERATION_MODE),
        category: KeywordKind::Misc,
    },
    KeywordSpec {
        text: "de",
        token_kind: Some(TokenKind::De),
        scope: KeywordScope::Contextual(PARAMETER_MODE),
        category: KeywordKind::Misc,
    },
    KeywordSpec {
        text: "ex",
        token_kind: Some(TokenKind::Ex),
        scope: KeywordScope::Contextual(DECLARATION_INTRODUCER),
        category: KeywordKind::Misc,
    },
    KeywordSpec {
        text: "in",
        token_kind: Some(TokenKind::In),
        scope: KeywordScope::Contextual(MUT_CELL),
        category: KeywordKind::Misc,
    },
    KeywordSpec {
        text: "own",
        token_kind: Some(TokenKind::Own),
        scope: KeywordScope::Contextual(PARAMETER_MODE),
        category: KeywordKind::Misc,
    },
    KeywordSpec {
        text: "copy",
        token_kind: Some(TokenKind::Copy),
        scope: KeywordScope::Contextual(PARAMETER_MODE),
        category: KeywordKind::Misc,
    },
    KeywordSpec {
        text: "axis",
        token_kind: Some(TokenKind::Axis),
        scope: KeywordScope::Contextual(PARAMETER_MODE),
        category: KeywordKind::Misc,
    },
    KeywordSpec {
        text: "lege",
        token_kind: Some(TokenKind::Lege),
        scope: KeywordScope::Contextual(BUILTIN_CALL),
        category: KeywordKind::Misc,
    },
    KeywordSpec {
        text: "lineam",
        token_kind: Some(TokenKind::Lineam),
        scope: KeywordScope::Contextual(BUILTIN_CALL),
        category: KeywordKind::Misc,
    },
    KeywordSpec {
        text: "omnia",
        token_kind: Some(TokenKind::Omnia),
        scope: KeywordScope::Contextual(DECLARATION_MARKER_OR_REDUCTION_OPERATOR),
        category: KeywordKind::Misc,
    },
    KeywordSpec {
        text: "gregatim",
        token_kind: Some(TokenKind::Gregatim),
        scope: KeywordScope::Contextual(FAC_MODIFIER),
        category: KeywordKind::Misc,
    },
    KeywordSpec {
        text: "idonea",
        token_kind: Some(TokenKind::Idonea),
        scope: KeywordScope::Contextual(FAC_MODIFIER),
        category: KeywordKind::Misc,
    },
    KeywordSpec {
        text: "machina",
        token_kind: Some(TokenKind::Machina),
        scope: KeywordScope::Contextual(FAC_MODIFIER),
        category: KeywordKind::Misc,
    },
    KeywordSpec {
        text: "praefixum",
        token_kind: Some(TokenKind::Praefixum),
        scope: KeywordScope::Contextual(EXPRESSION_INTRODUCER),
        category: KeywordKind::Misc,
    },
    // `insere` (en `embed`) is claimed in expression-primary position only
    // when directly followed by a string literal, leaving other uses available
    // as identifiers. Lowering, not keyword lookup, decides whether the use is
    // in an allowed compile-time initializer.
    KeywordSpec {
        text: "insere",
        token_kind: Some(TokenKind::Insere),
        scope: KeywordScope::Contextual(EXPRESSION_INTRODUCER),
        category: KeywordKind::Misc,
    },
    KeywordSpec {
        text: "scriptum",
        token_kind: Some(TokenKind::Scriptum),
        scope: KeywordScope::Contextual(BUILTIN_CALL),
        category: KeywordKind::Misc,
    },
    KeywordSpec {
        text: "sparge",
        token_kind: Some(TokenKind::Sparge),
        scope: KeywordScope::Contextual(SPREAD_EXPRESSION),
        category: KeywordKind::Misc,
    },
    KeywordSpec {
        text: "ut",
        token_kind: Some(TokenKind::Ut),
        scope: KeywordScope::Contextual(ALIAS_MARKER),
        category: KeywordKind::Misc,
    },
    // `via` introduces a same-line convert hint after a `↦` target type
    // (`x ↦ u32 via hex`) and is also claimed by reduction/scan heads. The
    // owner list keeps these uses contextual instead of reserving the word.
    KeywordSpec {
        text: "via",
        token_kind: Some(TokenKind::Via),
        scope: KeywordScope::Contextual(CONVERSION_HINT_REDUCTION_SCAN_HEAD),
        category: KeywordKind::Misc,
    },
    // === Keywords: Ranges ===
    KeywordSpec {
        text: "ante",
        token_kind: Some(TokenKind::Ante),
        scope: KeywordScope::Contextual(RANGE_OPERATOR),
        category: KeywordKind::Range,
    },
    // `before` is a retired range operator (`ante` replaced it). Tokenless: the
    // parser claims it only in range-operator position, to emit the migration
    // diagnostic; everywhere else the spelling is an ordinary identifier.
    KeywordSpec {
        text: "before",
        token_kind: None,
        scope: KeywordScope::Contextual(RETIRED_RANGE_OPERATOR),
        category: KeywordKind::Range,
    },
    // `inter` is a retired membership operator (`∈` replaced it). Tokenless: the
    // parser claims it only in operator position, to emit the migration
    // diagnostic; everywhere else the spelling is an ordinary identifier.
    KeywordSpec {
        text: "inter",
        token_kind: None,
        scope: KeywordScope::Contextual(RETIRED_MEMBERSHIP),
        category: KeywordKind::Range,
    },
    // `intra` is a retired membership operator (`∈` replaced it). Tokenless: the
    // parser claims it only in operator position, to emit the migration
    // diagnostic; everywhere else the spelling is an ordinary identifier.
    KeywordSpec {
        text: "intra",
        token_kind: None,
        scope: KeywordScope::Contextual(RETIRED_MEMBERSHIP),
        category: KeywordKind::Range,
    },
    KeywordSpec {
        text: "per",
        token_kind: Some(TokenKind::Per),
        scope: KeywordScope::Contextual(RANGE_OPERATOR),
        category: KeywordKind::Range,
    },
    // `until` is a retired range operator (`usque` replaced it). Tokenless: the
    // parser claims it only in range-operator position, to emit the migration
    // diagnostic; everywhere else the spelling is an ordinary identifier.
    KeywordSpec {
        text: "until",
        token_kind: None,
        scope: KeywordScope::Contextual(RETIRED_RANGE_OPERATOR),
        category: KeywordKind::Range,
    },
    KeywordSpec {
        text: "usque",
        token_kind: Some(TokenKind::Usque),
        scope: KeywordScope::Contextual(RANGE_OPERATOR),
        category: KeywordKind::Range,
    },
    // === Keywords: Testing ===
    KeywordSpec {
        text: "erratur",
        token_kind: Some(TokenKind::Erratur),
        scope: KeywordScope::TestOwned,
        category: KeywordKind::Testing,
    },
    KeywordSpec {
        text: "fragilis",
        token_kind: Some(TokenKind::Fragilis),
        scope: KeywordScope::TestOwned,
        category: KeywordKind::Testing,
    },
    KeywordSpec {
        text: "futurum",
        token_kind: Some(TokenKind::Futurum),
        scope: KeywordScope::TestOwned,
        category: KeywordKind::Testing,
    },
    KeywordSpec {
        text: "metior",
        token_kind: Some(TokenKind::Metior),
        scope: KeywordScope::Contextual(TEST_ANNOTATION_NAME),
        category: KeywordKind::Testing,
    },
    KeywordSpec {
        text: "omitte",
        token_kind: Some(TokenKind::Omitte),
        scope: KeywordScope::Contextual(TEST_ANNOTATION_NAME),
        category: KeywordKind::Testing,
    },
    KeywordSpec {
        text: "postpara",
        token_kind: Some(TokenKind::Postpara),
        scope: KeywordScope::TestOwned,
        category: KeywordKind::Testing,
    },
    KeywordSpec {
        text: "postparabit",
        token_kind: Some(TokenKind::Postparabit),
        scope: KeywordScope::TestOwned,
        category: KeywordKind::Testing,
    },
    KeywordSpec {
        text: "praepara",
        token_kind: Some(TokenKind::Praepara),
        scope: KeywordScope::TestOwned,
        category: KeywordKind::Testing,
    },
    KeywordSpec {
        text: "praeparabit",
        token_kind: Some(TokenKind::Praeparabit),
        scope: KeywordScope::TestOwned,
        category: KeywordKind::Testing,
    },
    KeywordSpec {
        text: "proba",
        token_kind: Some(TokenKind::Proba),
        scope: KeywordScope::TestOwned,
        category: KeywordKind::Testing,
    },
    KeywordSpec {
        text: "probandum",
        token_kind: Some(TokenKind::Probandum),
        scope: KeywordScope::TestOwned,
        category: KeywordKind::Testing,
    },
    KeywordSpec {
        text: "repete",
        token_kind: Some(TokenKind::Repete),
        scope: KeywordScope::TestOwned,
        category: KeywordKind::Testing,
    },
    KeywordSpec {
        text: "solum",
        token_kind: Some(TokenKind::Solum),
        scope: KeywordScope::Contextual(TEST_ANNOTATION_NAME),
        category: KeywordKind::Testing,
    },
    KeywordSpec {
        text: "solum_in",
        token_kind: Some(TokenKind::SolumIn),
        scope: KeywordScope::TestOwned,
        category: KeywordKind::Testing,
    },
    KeywordSpec {
        text: "tag",
        token_kind: Some(TokenKind::Tag),
        scope: KeywordScope::Contextual(TEST_ANNOTATION_NAME),
        category: KeywordKind::Testing,
    },
    KeywordSpec {
        text: "temporis",
        token_kind: Some(TokenKind::Temporis),
        scope: KeywordScope::TestOwned,
        category: KeywordKind::Testing,
    },
    // `nulla` has only the null-value row above; it is not a separate
    // prefix-predicate keyword identity.
    // === Keywords: Annotation ===
    KeywordSpec {
        text: "brevis",
        token_kind: Some(TokenKind::Brevis),
        scope: KeywordScope::Contextual(ANNOTATION_MODIFIER),
        category: KeywordKind::Annotation,
    },
    // Annotation-contract family word (`@ annotatio { … }` marks a genus as a
    // compile-time annotation contract). Tokenless like `commune`: the parser
    // claims the pack spelling as a raw annotation name and normalizes it to
    // the canonical `annotatio` family, and annotation-owned status seals the
    // Latin spelling out of translated readers (`wrong_locale_annotation`).
    KeywordSpec {
        text: "annotatio",
        token_kind: None,
        scope: KeywordScope::Contextual(ANNOTATION_NAME),
        category: KeywordKind::Annotation,
    },
    // CLI metadata families (`@ versio "1.0"`, `@ imperia mount`). Tokenless
    // like `commune`: the pack spelling is claimed as a raw annotation name
    // and normalized to the canonical family; annotation ownership seals the
    // Latin spelling out of translated readers.
    KeywordSpec {
        text: "versio",
        token_kind: None,
        scope: KeywordScope::Contextual(ANNOTATION_NAME),
        category: KeywordKind::Annotation,
    },
    KeywordSpec {
        text: "imperia",
        token_kind: None,
        scope: KeywordScope::Contextual(ANNOTATION_NAME),
        category: KeywordKind::Annotation,
    },
    KeywordSpec {
        text: "cli",
        token_kind: Some(TokenKind::Cli),
        scope: KeywordScope::Annotation,
        category: KeywordKind::Annotation,
    },
    // Shared-field union annotation. Tokenless (lexes as an identifier): the
    // parser claims both locale spellings as raw annotation names and
    // normalizes them to the `commune` family; the registry row exists so
    // reader packs can carry the localized emit surface (en: `shared`)
    // and re-emission projects it back through `contextual_keyword`.
    KeywordSpec {
        text: "commune",
        token_kind: None,
        scope: KeywordScope::Contextual(ANNOTATION_NAME),
        category: KeywordKind::Annotation,
    },
    KeywordSpec {
        text: "cursor",
        token_kind: Some(TokenKind::Cursor),
        scope: KeywordScope::Annotation,
        category: KeywordKind::Annotation,
    },
    KeywordSpec {
        text: "descriptio",
        token_kind: Some(TokenKind::Descriptio),
        scope: KeywordScope::Contextual(ANNOTATION_MODIFIER),
        category: KeywordKind::Annotation,
    },
    KeywordSpec {
        text: "futura",
        token_kind: Some(TokenKind::Futura),
        scope: KeywordScope::Annotation,
        category: KeywordKind::Annotation,
    },
    KeywordSpec {
        text: "imperium",
        token_kind: Some(TokenKind::Imperium),
        scope: KeywordScope::Annotation,
        category: KeywordKind::Annotation,
    },
    KeywordSpec {
        text: "longum",
        token_kind: Some(TokenKind::Longum),
        scope: KeywordScope::Contextual(ANNOTATION_MODIFIER),
        category: KeywordKind::Annotation,
    },
    // The `@ nucleum` tier words. Claimed only after `@ nucleum` and in a
    // kernel head's signature mode slot, so `relaxed` and `unsafe` stay
    // ordinary identifiers everywhere else.
    KeywordSpec {
        text: "laxus",
        token_kind: Some(TokenKind::Laxus),
        scope: KeywordScope::Contextual(ANNOTATION_MODIFIER_OR_KERNEL_MODE),
        category: KeywordKind::Annotation,
    },
    KeywordSpec {
        text: "intutus",
        token_kind: Some(TokenKind::Intutus),
        scope: KeywordScope::Contextual(ANNOTATION_MODIFIER_OR_KERNEL_MODE),
        category: KeywordKind::Annotation,
    },
    KeywordSpec {
        text: "lane",
        token_kind: Some(TokenKind::Lane),
        scope: KeywordScope::Contextual(ANNOTATION_MODIFIER),
        category: KeywordKind::Annotation,
    },
    KeywordSpec {
        text: "operandus",
        token_kind: Some(TokenKind::Operandus),
        scope: KeywordScope::Annotation,
        category: KeywordKind::Annotation,
    },
    KeywordSpec {
        text: "optio",
        token_kind: Some(TokenKind::Optio),
        scope: KeywordScope::Annotation,
        category: KeywordKind::Annotation,
    },
    KeywordSpec {
        text: "ubique",
        token_kind: Some(TokenKind::Ubique),
        scope: KeywordScope::Contextual(ANNOTATION_MODIFIER),
        category: KeywordKind::Annotation,
    },
    // Compiler-owned annotation families that previously lived only as bare
    // identifiers after `@`. Registered so packs can re-spell them (en: kernel,
    // …) while HIR keeps Latin family ids.
    KeywordSpec {
        text: "conversion",
        token_kind: Some(TokenKind::Conversio),
        scope: KeywordScope::Alias {
            canonical: "conversio",
        },
        category: KeywordKind::Annotation,
    },
    KeywordSpec {
        text: "conversio",
        token_kind: Some(TokenKind::Conversio),
        scope: KeywordScope::Annotation,
        category: KeywordKind::Annotation,
    },
    // `nucleum` is shared by the kernel annotation family and declaration
    // heads. The parser distinguishes a head by the following declaration
    // name; the registry only exposes the two possible owners.
    KeywordSpec {
        text: "nucleum",
        token_kind: Some(TokenKind::Nucleum),
        scope: KeywordScope::Contextual(NUCLEUM_HEAD),
        category: KeywordKind::Annotation,
    },
    KeywordSpec {
        text: "fragment",
        token_kind: Some(TokenKind::Fragment),
        scope: KeywordScope::Contextual(ANNOTATION_NAME_OR_KERNEL_MODE),
        category: KeywordKind::Annotation,
    },
    KeywordSpec {
        text: "nondum",
        token_kind: Some(TokenKind::Nondum),
        scope: KeywordScope::Annotation,
        category: KeywordKind::Annotation,
    },
    KeywordSpec {
        text: "verte",
        token_kind: Some(TokenKind::Verte),
        scope: KeywordScope::Annotation,
        category: KeywordKind::Annotation,
    },
    KeywordSpec {
        text: "nomen",
        token_kind: Some(TokenKind::Nomen),
        scope: KeywordScope::Contextual(ANNOTATION_MODIFIER),
        category: KeywordKind::Annotation,
    },
    KeywordSpec {
        text: "radix",
        token_kind: Some(TokenKind::Radix),
        scope: KeywordScope::Annotation,
        category: KeywordKind::Annotation,
    },
];

/// Borrow all Latin registry rows in deterministic declaration order.
///
/// Includes tokenless, alias, annotation-owned, and test-owned spellings, not
/// just scanner-recorded keyword keys. The slice is process-lifetime immutable
/// data; enumeration neither builds the lookup indexes nor validates the rows.
#[must_use]
pub fn keyword_specs() -> &'static [KeywordSpec] {
    KEYWORD_SPECS
}

/// Borrow all static keyword families in deterministic declaration order.
///
/// Members are Latin registry keys. This returns declarations only; it does not
/// check group structure. No pack data is consulted.
#[must_use]
pub fn keyword_group_specs() -> &'static [KeywordGroupSpec] {
    KEYWORD_GROUP_SPECS
}

/// Lazily build the exact-text index, with expected constant-time lookups thereafter.
///
/// No normalization occurs here. Duplicate texts would silently select the last
/// row; registry tests, rather than this initializer, enforce text uniqueness.
fn keyword_by_text() -> &'static FxHashMap<&'static str, &'static KeywordSpec> {
    static MAP: OnceLock<FxHashMap<&'static str, &'static KeywordSpec>> = OnceLock::new();
    MAP.get_or_init(|| {
        let mut map =
            FxHashMap::with_capacity_and_hasher(KEYWORD_SPECS.len(), handroll::FxBuildHasher);
        for spec in KEYWORD_SPECS {
            map.insert(spec.text, spec);
        }
        map
    })
}

/// Lazily index token-bearing rows by unit-variant discriminant.
///
/// Keyword identities are unit variants, so discriminant equality is sufficient
/// without requiring `TokenKind: Hash`. Payload-bearing non-keyword tokens have
/// no index entry.
///
/// Shared identities select the last row: canonical `conversio` must follow
/// alias `conversion` so reverse lookup does not suggest the alias.
fn keyword_by_kind() -> &'static FxHashMap<mem::Discriminant<TokenKind>, &'static KeywordSpec> {
    static MAP: OnceLock<FxHashMap<mem::Discriminant<TokenKind>, &'static KeywordSpec>> =
        OnceLock::new();
    MAP.get_or_init(|| {
        let mut map =
            FxHashMap::with_capacity_and_hasher(KEYWORD_SPECS.len(), handroll::FxBuildHasher);
        for spec in KEYWORD_SPECS {
            if let Some(kind) = &spec.token_kind {
                map.insert(mem::discriminant(kind), spec);
            }
        }
        map
    })
}

/// Look up a byte-exact Latin registry key, returning immutable process-lifetime metadata.
///
/// `None` means no row, not a tokenless row; tokenless and alias entries are
/// returned normally. No normalization, case folding, locale lookup, or alias
/// redirection occurs. The first query initializes a shared text index.
#[must_use]
pub fn lookup_keyword_spec(text: &str) -> Option<&'static KeywordSpec> {
    keyword_by_text().get(text).copied()
}

/// Return a cloned keyword token identity for an exact Latin registry spelling.
///
/// `None` means either an unknown key or a tokenless row; use
/// [`lookup_keyword_spec`] to distinguish them. Scope is not checked, aliases
/// are not followed, and input is not normalized or localized. This is an
/// identity lookup, not a promise that scanning emits a keyword token.
#[must_use]
pub fn keyword_token_kind(text: &str) -> Option<TokenKind> {
    lookup_keyword_spec(text).and_then(|spec| spec.token_kind.clone())
}

/// Return the registry's preferred Latin spelling for a keyword token identity.
///
/// `None` means no token-bearing row has this discriminant, as with identifiers,
/// punctuation, and literal tokens. Shared identities select the last declared
/// row, so a shared-identity alias does not necessarily round-trip its spelling.
/// No locale projection or alias-chain traversal occurs. The first query
/// initializes a shared discriminant index.
#[must_use]
pub fn keyword_spelling_for_token(kind: &TokenKind) -> Option<&'static str> {
    lookup_keyword_spec_for_token(kind).map(|spec| spec.text)
}

/// Check that each static group is nonempty and names only known registry keys.
///
/// Test-only registry self-check: an empty vector means these structural
/// checks passed, not that a reader pack is complete. Tokenless members are
/// valid. Issues follow group then member declaration order; repeated bad
/// members produce repeated errors. This does not check duplicate
/// groups/members, alias targets, or token identities, and it does not emit
/// diagnostics or load any packs.
#[cfg(test)]
fn validate_keyword_groups() -> Vec<KeywordGroupValidationError> {
    let mut errors = Vec::new();

    for group in KEYWORD_GROUP_SPECS {
        if group.members.is_empty() {
            errors.push(KeywordGroupValidationError::MissingGroupMembers { group: group.id });
            continue;
        }

        for member in group.members {
            if lookup_keyword_spec(member).is_none() {
                let error = KeywordGroupValidationError::UnknownMember {
                    group: group.id,
                    key: member.to_string(),
                };
                errors.push(error);
            }
        }
    }

    errors
}

/// Return the preferred Latin spelling if `kind` is permitted in `owner`'s slot.
///
/// `DeclarationName`, `ParameterName`, `MemberIdentifier`, and `BindingTarget`
/// accept every registered token identity, including test-owned and alias rows.
/// Other owners must occur in a contextual row's owner list, or be
/// `AnnotationName` for an annotation-owned row. Test-owned and alias rows have
/// no specialized-owner exemption; shared identities use the last row's scope.
///
/// `None` means the token has no registry row or that the selected row refuses
/// this owner. The query does not accept arbitrary identifier tokens, follow
/// alias metadata, or validate reader-locale spelling. The parser performs those
/// steps separately before using the returned Latin spelling.
#[must_use]
pub fn keyword_allowed_as_ident(owner: KeywordOwner, kind: &TokenKind) -> Option<&'static str> {
    let spec = lookup_keyword_spec_for_token(kind)?;
    keyword_owner_allows_spec(owner, spec).then_some(spec.text)
}

/// Select the last token-bearing row for this discriminant, if registered.
fn lookup_keyword_spec_for_token(kind: &TokenKind) -> Option<&'static KeywordSpec> {
    keyword_by_kind().get(&mem::discriminant(kind)).copied()
}

/// Identify unrestricted name slots without relaxing grammar-owned type positions.
///
/// This exemption is independent of a spelling's owner list, allowing names
/// such as an output keyword to remain usable in declarations and member access.
fn keyword_owner_is_identifier_like(owner: KeywordOwner) -> bool {
    match owner {
        KeywordOwner::DeclarationName
        | KeywordOwner::ParameterName
        | KeywordOwner::MemberIdentifier
        | KeywordOwner::BindingTarget => true,
        KeywordOwner::EntryModifier
        | KeywordOwner::FunctionModifier
        | KeywordOwner::GenusHeader
        | KeywordOwner::GenusMember
        | KeywordOwner::RestPattern
        | KeywordOwner::SpreadExpression
        | KeywordOwner::AnnotationName
        | KeywordOwner::AnnotationModifier
        | KeywordOwner::ImportVisibility
        | KeywordOwner::ImportField
        | KeywordOwner::TypeParameter
        | KeywordOwner::ParameterMode
        | KeywordOwner::AliasMarker
        | KeywordOwner::IterationMode
        | KeywordOwner::CallablePosture
        | KeywordOwner::ControlOperation
        | KeywordOwner::TypeName
        | KeywordOwner::Constructor
        | KeywordOwner::ScribeStatement
        | KeywordOwner::BuiltinCall
        | KeywordOwner::Literal
        | KeywordOwner::Operator
        | KeywordOwner::DeclarationIntroducer
        | KeywordOwner::ControlFlow
        | KeywordOwner::ExpressionIntroducer
        | KeywordOwner::RangeOperator
        | KeywordOwner::RetiredMembership
        | KeywordOwner::RetiredRangeOperator
        | KeywordOwner::StatementIntroducer
        | KeywordOwner::DeclarationMarker
        | KeywordOwner::FacModifier
        | KeywordOwner::RouteExpression
        | KeywordOwner::ConversionHint
        | KeywordOwner::ConversionPolicy
        | KeywordOwner::TensorMethodPolicy
        | KeywordOwner::ReductionHead
        | KeywordOwner::ReductionOperator
        | KeywordOwner::ReductionGroup
        | KeywordOwner::CoalesceEach
        | KeywordOwner::ScanGroup
        | KeywordOwner::SortHead
        | KeywordOwner::SortDirection
        | KeywordOwner::PairingSeparator
        | KeywordOwner::CarriedReductionCarry
        | KeywordOwner::CarriedReductionStop
        | KeywordOwner::ScanHead
        | KeywordOwner::ScanTotal
        | KeywordOwner::ScanTotalMode
        | KeywordOwner::ScanOrder
        | KeywordOwner::KernelMode => false,
    }
}

/// Apply name-slot exemptions before specialized scope rules; do not follow aliases.
fn keyword_owner_allows_spec(owner: KeywordOwner, spec: &KeywordSpec) -> bool {
    // Name slots accept every keyword spelling. TypeName stays out.
    if keyword_owner_is_identifier_like(owner) {
        return true;
    }
    match spec.scope {
        KeywordScope::Contextual(owners) => owners.contains(&owner),
        KeywordScope::TestOwned | KeywordScope::Alias { .. } => false,
        KeywordScope::Annotation => owner == KeywordOwner::AnnotationName,
    }
}

#[cfg(test)]
#[path = "keywords_test.rs"]
mod tests;
