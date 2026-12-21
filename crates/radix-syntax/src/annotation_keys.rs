//! Typed compiler-owned annotation family and field-key identities.
//!
//! Replaces raw canonicalized Latin string comparisons across `radix-syntax` and
//! `radix-semantic` with exhaustive, pure-English enums backed by
//! [`radix_lexer::KeywordId`] and lexer-owned canonical field spellings.

use radix_lexer::{
    ANNOTATION_FIELD_FORMA, ANNOTATION_FIELD_METHODUS, ANNOTATION_FIELD_RATIO, Interner, KeywordId,
    Symbol,
};

/// Compiler-owned annotation family identities recognized across syntax views and semantic passes.
///
/// Each variant maps deterministically to its canonical Latin/English family key via
/// [`KeywordId`] where the family is a registered keyword row, or its fixed English key
/// otherwise. User-defined `@ annotatio` contracts are not enumerated here and resolve to `None`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize)]
pub enum AnnotationFamily {
    /// `@ annotatio` — user-defined annotation contract declaration marker.
    Annotation,
    /// `@ cli` — CLI root entrypoint metadata.
    Cli,
    /// `@ imperium` — CLI subcommand declaration metadata.
    Command,
    /// `@ optio` — CLI named option metadata.
    Option,
    /// `@ operandus` — CLI positional operand metadata.
    Operand,
    /// `@ futura` — retired async marker retained for syntax/lowering recognition.
    Future,
    /// `@ cursor` — retired stream marker retained for syntax/lowering recognition.
    Stream,
    /// `@ tag` — test tag marker.
    Tag,
    /// `@ solum` — exclusive test marker.
    Only,
    /// `@ omitte` — skipped test marker.
    Skip,
    /// `@ metior` — benchmark measurement marker.
    Measure,
    /// `@ publica` — public visibility tier.
    Public,
    /// `@ protecta` — reserved visibility tier.
    Protected,
    /// `@ privata` — module/owner-private visibility tier.
    Private,
    /// `@ interna` — package-internal visibility tier.
    Internal,
    /// `@ radix` — legacy compiler directive family (deprecated alias of `@ faber`).
    Radix,
    /// `@ faber` — reserved language-owned compiler, policy, and deprecation directive family.
    Faber,
    /// `@ nondum` — availability gate marker.
    Unimplemented,
    /// `@ verte` — target translation/rename directive.
    Translate,
    /// `@ nucleum` — device kernel entry marker.
    Kernel,
    /// `@ conversio` — user-defined conversion registration marker.
    Conversion,
    /// `@ ad` — route handler registration marker.
    Route,
    /// `@ commune` — union shared-field marker (rejected in annotation position).
    Shared,
    /// `@ descriptio` — CLI/declaration description metadata.
    Description,
    /// `@ imperia` — mounted subcommand module metadata.
    Commands,
    /// `@ versio` — CLI version metadata.
    Version,
    /// `@ nomen` — explicit external/JSON name metadata.
    Name,
    /// `@ alias` — CLI command alias metadata.
    Alias,
    /// `@ json` — JSON serialization metadata.
    Json,
    /// `@ contract` — compiler-owned EVM contract profile marker.
    Contract,
    /// `@ shader_contract` — compiler-recognized shader contract family.
    ShaderContract,
    /// `@ purus` — purity metadata family.
    Pure,
    /// `@ meta` — declaration metadata family.
    Meta,
}

impl AnnotationFamily {
    /// Exhaustive list of every compiler-owned annotation family variant.
    pub const ALL: &[Self] = &[
        Self::Annotation,
        Self::Cli,
        Self::Command,
        Self::Option,
        Self::Operand,
        Self::Future,
        Self::Stream,
        Self::Tag,
        Self::Only,
        Self::Skip,
        Self::Measure,
        Self::Public,
        Self::Protected,
        Self::Private,
        Self::Internal,
        Self::Radix,
        Self::Faber,
        Self::Unimplemented,
        Self::Translate,
        Self::Kernel,
        Self::Conversion,
        Self::Route,
        Self::Shared,
        Self::Description,
        Self::Commands,
        Self::Version,
        Self::Name,
        Self::Alias,
        Self::Json,
        Self::Contract,
        Self::ShaderContract,
        Self::Pure,
        Self::Meta,
    ];

    /// Backing [`KeywordId`] for keyword-registered annotation families, or `None` for
    /// families without a registry row.
    #[must_use]
    pub const fn keyword_id(self) -> Option<KeywordId> {
        match self {
            Self::Annotation => Some(KeywordId::Annotatio),
            Self::Cli => Some(KeywordId::Cli),
            Self::Command => Some(KeywordId::Imperium),
            Self::Option => Some(KeywordId::Optio),
            Self::Operand => Some(KeywordId::Operandus),
            Self::Future => Some(KeywordId::Futura),
            Self::Stream => Some(KeywordId::Cursor),
            Self::Tag => Some(KeywordId::Tag),
            Self::Only => Some(KeywordId::Solum),
            Self::Skip => Some(KeywordId::Omitte),
            Self::Measure => Some(KeywordId::Metior),
            Self::Public => Some(KeywordId::Publica),
            Self::Protected => Some(KeywordId::Protecta),
            Self::Private => Some(KeywordId::Privata),
            Self::Internal => Some(KeywordId::Interna),
            Self::Radix => Some(KeywordId::Radix),
            Self::Faber => Some(KeywordId::Faber),
            Self::Unimplemented => Some(KeywordId::Nondum),
            Self::Translate => Some(KeywordId::Verte),
            Self::Kernel => Some(KeywordId::Nucleum),
            Self::Conversion => Some(KeywordId::Conversio),
            Self::Route => Some(KeywordId::Ad),
            Self::Shared => Some(KeywordId::Commune),
            Self::Description => Some(KeywordId::Descriptio),
            Self::Commands => Some(KeywordId::Imperia),
            Self::Version => Some(KeywordId::Versio),
            Self::Name => Some(KeywordId::Nomen),
            Self::Pure => Some(KeywordId::Purus),
            Self::Json => Some(KeywordId::Json),
            Self::Alias => Some(KeywordId::Alias),
            Self::Contract => Some(KeywordId::Contract),
            Self::ShaderContract => Some(KeywordId::ShaderContract),
            Self::Meta => Some(KeywordId::Meta),
        }
    }

    /// Canonical family spelling interned in AST/HIR annotation nodes.
    #[must_use]
    pub const fn canonical_name(self) -> &'static str {
        match self {
            Self::Annotation => KeywordId::Annotatio.canonical_key(),
            Self::Cli => KeywordId::Cli.canonical_key(),
            Self::Command => KeywordId::Imperium.canonical_key(),
            Self::Option => KeywordId::Optio.canonical_key(),
            Self::Operand => KeywordId::Operandus.canonical_key(),
            Self::Future => KeywordId::Futura.canonical_key(),
            Self::Stream => KeywordId::Cursor.canonical_key(),
            Self::Tag => KeywordId::Tag.canonical_key(),
            Self::Only => KeywordId::Solum.canonical_key(),
            Self::Skip => KeywordId::Omitte.canonical_key(),
            Self::Measure => KeywordId::Metior.canonical_key(),
            Self::Public => KeywordId::Publica.canonical_key(),
            Self::Protected => KeywordId::Protecta.canonical_key(),
            Self::Private => KeywordId::Privata.canonical_key(),
            Self::Internal => KeywordId::Interna.canonical_key(),
            Self::Radix => KeywordId::Radix.canonical_key(),
            Self::Faber => KeywordId::Faber.canonical_key(),
            Self::Unimplemented => KeywordId::Nondum.canonical_key(),
            Self::Translate => KeywordId::Verte.canonical_key(),
            Self::Kernel => KeywordId::Nucleum.canonical_key(),
            Self::Conversion => KeywordId::Conversio.canonical_key(),
            Self::Route => KeywordId::Ad.canonical_key(),
            Self::Shared => KeywordId::Commune.canonical_key(),
            Self::Description => KeywordId::Descriptio.canonical_key(),
            Self::Commands => KeywordId::Imperia.canonical_key(),
            Self::Version => KeywordId::Versio.canonical_key(),
            Self::Name => KeywordId::Nomen.canonical_key(),
            Self::Alias => "alias",
            Self::Json => "json",
            Self::Contract => "contract",
            Self::ShaderContract => "shader_contract",
            Self::Pure => KeywordId::Purus.canonical_key(),
            Self::Meta => "meta",
        }
    }

    /// Resolve a canonical annotation family spelling to its typed identity.
    #[must_use]
    pub fn from_canonical_name(name: &str) -> Option<Self> {
        if let Some(id) = KeywordId::from_canonical_key(name) {
            return Self::from_keyword_id(id);
        }
        match name {
            "alias" => Some(Self::Alias),
            "contract" => Some(Self::Contract),
            "shader_contract" => Some(Self::ShaderContract),
            "pure" => Some(Self::Pure),
            "meta" => Some(Self::Meta),
            _ => None,
        }
    }

    /// Map a [`KeywordId`] to the annotation family it names, if any.
    #[must_use]
    pub const fn from_keyword_id(id: KeywordId) -> Option<Self> {
        match id {
            KeywordId::Annotatio => Some(Self::Annotation),
            KeywordId::Cli => Some(Self::Cli),
            KeywordId::Imperium => Some(Self::Command),
            KeywordId::Optio => Some(Self::Option),
            KeywordId::Operandus => Some(Self::Operand),
            KeywordId::Futura => Some(Self::Future),
            KeywordId::Cursor => Some(Self::Stream),
            KeywordId::Tag => Some(Self::Tag),
            KeywordId::Solum => Some(Self::Only),
            KeywordId::Omitte => Some(Self::Skip),
            KeywordId::Metior => Some(Self::Measure),
            KeywordId::Publica => Some(Self::Public),
            KeywordId::Protecta => Some(Self::Protected),
            KeywordId::Privata => Some(Self::Private),
            KeywordId::Interna => Some(Self::Internal),
            KeywordId::Radix => Some(Self::Radix),
            KeywordId::Faber => Some(Self::Faber),
            KeywordId::Nondum => Some(Self::Unimplemented),
            KeywordId::Verte => Some(Self::Translate),
            KeywordId::Nucleum => Some(Self::Kernel),
            KeywordId::Conversio => Some(Self::Conversion),
            KeywordId::Ad => Some(Self::Route),
            KeywordId::Commune => Some(Self::Shared),
            KeywordId::Descriptio => Some(Self::Description),
            KeywordId::Imperia => Some(Self::Commands),
            KeywordId::Versio => Some(Self::Version),
            KeywordId::Nomen => Some(Self::Name),
            KeywordId::Purus => Some(Self::Pure),
            KeywordId::Json => Some(Self::Json),
            KeywordId::Alias => Some(Self::Alias),
            KeywordId::Contract => Some(Self::Contract),
            KeywordId::ShaderContract => Some(Self::ShaderContract),
            KeywordId::Meta => Some(Self::Meta),
            _ => None,
        }
    }

    /// Resolve an interned family symbol to its typed [`AnnotationFamily`].
    ///
    /// # Panics
    /// Panics if `symbol` is out of range in `interner`.
    #[must_use]
    pub fn from_symbol(symbol: Symbol, interner: &Interner) -> Option<Self> {
        Self::from_canonical_name(interner.resolve(symbol))
    }

    /// Canonical `@ <family>` diagnostic label for this family.
    #[must_use]
    pub fn at_label(self) -> String {
        format!("@ {}", self.canonical_name())
    }

    /// Whether this family is the reserved `@ faber` root or its deprecated `@ radix` alias.
    #[must_use]
    pub const fn is_faber_or_radix(self) -> bool {
        matches!(self, Self::Faber | Self::Radix)
    }
}

/// Compiler-owned annotation field-key identities used in braced and lowered annotations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize)]
pub enum AnnotationFieldKey {
    /// `nomen` — program/command/external name.
    Name,
    /// `binding` — CLI option/operand target binding identifier.
    Binding,
    /// `typus` — CLI option/operand type slot.
    Type,
    /// `brevis` — CLI option short flag.
    Short,
    /// `longum` — CLI option long flag.
    Long,
    /// `descriptio` — CLI option/operand help string.
    Description,
    /// `ubique` — CLI global flag.
    Global,
    /// `vel` — CLI default expression.
    Default,
    /// `ceteri` — CLI rest-operand flag.
    Rest,
    /// `target` — availability/translation/contract target slot.
    Target,
    /// `ratio` — `@ nondum` explanation string slot.
    Reason,
    /// `lane` — `@ radix` lane directive slot.
    Lane,
    /// `param` — `@ radix typus` generic parameter slot.
    Param,
    /// `allowed` — `@ radix typus` domain member slot.
    Allowed,
    /// `methodus` — `@ verte` rename string slot.
    Method,
    /// `forma` — `@ verte` template string slot.
    Template,
    /// `route` — `@ ad` route literal slot.
    Route,
    /// `role` — shader contract role slot.
    Role,
    /// `tier` — `@ nucleum` safety tier slot.
    Tier,
    /// `since` (`la`: `ex`) — `@ faber deprecated` introduction version slot.
    Since,
    /// `note` (`la`: `ratio`) — `@ faber deprecated` explanation slot.
    Note,
    /// `replace` (`la`: `pro`) — `@ faber deprecated` replacement hint slot.
    Replace,
    /// `retired` (`la`: `finis`) — `@ faber deprecated` retirement edition slot.
    Retired,
}

impl AnnotationFieldKey {
    /// Exhaustive list of every compiler-owned annotation field key.
    pub const ALL: &[Self] = &[
        Self::Name,
        Self::Binding,
        Self::Type,
        Self::Short,
        Self::Long,
        Self::Description,
        Self::Global,
        Self::Default,
        Self::Rest,
        Self::Target,
        Self::Reason,
        Self::Lane,
        Self::Param,
        Self::Allowed,
        Self::Method,
        Self::Template,
        Self::Route,
        Self::Role,
        Self::Tier,
        Self::Since,
        Self::Note,
        Self::Replace,
        Self::Retired,
    ];

    /// Backing [`KeywordId`] for keyword-registered field keys, or `None` otherwise.
    #[must_use]
    pub const fn keyword_id(self) -> Option<KeywordId> {
        match self {
            Self::Name => Some(KeywordId::Nomen),
            Self::Type => Some(KeywordId::Typus),
            Self::Short => Some(KeywordId::Brevis),
            Self::Long => Some(KeywordId::Longum),
            Self::Description => Some(KeywordId::Descriptio),
            Self::Global => Some(KeywordId::Ubique),
            Self::Default => Some(KeywordId::Vel),
            Self::Rest => Some(KeywordId::Ceteri),
            Self::Lane => Some(KeywordId::Lane),
            Self::Target => Some(KeywordId::Target),
            Self::Binding => Some(KeywordId::Binding),
            Self::Reason => Some(KeywordId::Ratio),
            Self::Param => Some(KeywordId::Param),
            Self::Allowed => Some(KeywordId::Allowed),
            Self::Method => Some(KeywordId::Methodus),
            Self::Template => Some(KeywordId::Template),
            Self::Route => Some(KeywordId::Route),
            Self::Tier => Some(KeywordId::Tier),
            Self::Since => Some(KeywordId::Since),
            Self::Note => Some(KeywordId::Note),
            Self::Replace => Some(KeywordId::Replace),
            Self::Retired => Some(KeywordId::Retired),
            Self::Role => Some(KeywordId::Role),
        }
    }

    /// Canonical field-key spelling interned in AST/HIR annotation fields.
    #[must_use]
    pub const fn canonical_name(self) -> &'static str {
        match self {
            Self::Name => KeywordId::Nomen.canonical_key(),
            Self::Type => KeywordId::Typus.canonical_key(),
            Self::Short => KeywordId::Brevis.canonical_key(),
            Self::Long => KeywordId::Longum.canonical_key(),
            Self::Description => KeywordId::Descriptio.canonical_key(),
            Self::Global => KeywordId::Ubique.canonical_key(),
            Self::Default => KeywordId::Vel.canonical_key(),
            Self::Rest => KeywordId::Ceteri.canonical_key(),
            Self::Lane => KeywordId::Lane.canonical_key(),
            Self::Binding => "binding",
            Self::Target => "target",
            Self::Reason => ANNOTATION_FIELD_RATIO,
            Self::Param => "param",
            Self::Allowed => "allowed",
            Self::Method => ANNOTATION_FIELD_METHODUS,
            Self::Template => ANNOTATION_FIELD_FORMA,
            Self::Route => "route",
            Self::Role => "role",
            Self::Tier => "tier",
            Self::Since => "since",
            Self::Note => "note",
            Self::Replace => "replace",
            Self::Retired => "retired",
        }
    }

    /// Resolve a canonical annotation field-key spelling to its typed identity.
    #[must_use]
    pub fn from_canonical_name(name: &str) -> Option<Self> {
        if let Some(id) = KeywordId::from_canonical_key(name) {
            return match id {
                KeywordId::Nomen => Some(Self::Name),
                KeywordId::Typus => Some(Self::Type),
                KeywordId::Brevis => Some(Self::Short),
                KeywordId::Longum => Some(Self::Long),
                KeywordId::Descriptio => Some(Self::Description),
                KeywordId::Ubique => Some(Self::Global),
                KeywordId::Vel => Some(Self::Default),
                KeywordId::Ceteri => Some(Self::Rest),
                KeywordId::Lane => Some(Self::Lane),
                KeywordId::Target => Some(Self::Target),
                KeywordId::Binding => Some(Self::Binding),
                KeywordId::Ratio => Some(Self::Reason),
                KeywordId::Param => Some(Self::Param),
                KeywordId::Allowed => Some(Self::Allowed),
                KeywordId::Methodus => Some(Self::Method),
                KeywordId::Template => Some(Self::Template),
                KeywordId::Route => Some(Self::Route),
                KeywordId::Role => Some(Self::Role),
                KeywordId::Tier => Some(Self::Tier),
                KeywordId::Since => Some(Self::Since),
                KeywordId::Note => Some(Self::Note),
                KeywordId::Replace => Some(Self::Replace),
                KeywordId::Retired => Some(Self::Retired),
                _ => None,
            };
        }
        None
    }

    /// Resolve an interned field-name symbol to its typed [`AnnotationFieldKey`].
    ///
    /// # Panics
    /// Panics if `symbol` is out of range in `interner`.
    #[must_use]
    pub fn from_symbol(symbol: Symbol, interner: &Interner) -> Option<Self> {
        Self::from_canonical_name(interner.resolve(symbol))
    }
}

#[cfg(test)]
#[path = "annotation_keys_test.rs"]
mod tests;
