use super::*;

/// Access discipline stored in a [`Type::Ref`] wrapper.
///
/// `Immutable`/`Mutable` are the two borrow disciplines; `Own`/`Copy` are
/// acquisition events. The four spell `de`/`ref`, `in`/`mut`, `own`/`penes`,
/// `copy`/`exemplum`; see [`AccessMarker`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SemanticMutability {
    /// Shared, immutable access (`de` / `ref`).
    Immutable,
    /// Exclusive, mutable access (`in` / `mut`).
    Mutable,
    /// Exclusive value (`own` / `penes`).
    Own,
    /// Duplicate-then-own (`copy` / `exemplum`).
    Copy,
}

/// Access-discipline marker fact stored in the type table.
///
/// `ref`/`mut` re-spell the existing `De`/`In` identities. `own`/`copy` are
/// new identities. All four wrap the inner type as [`Type::Ref`] plus the
/// matching [`SemanticMutability`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AccessMarker {
    /// `de` / `ref`.
    Ref,
    /// `in` / `mut`.
    Mut,
    /// `own` / `penes`.
    Own,
    /// `copy` / `exemplum`.
    Copy,
}

impl AccessMarker {
    /// Type-table mutability used to intern this marker as [`Type::Ref`].
    #[must_use]
    pub fn mutability(self) -> SemanticMutability {
        match self {
            Self::Ref => SemanticMutability::Immutable,
            Self::Mut => SemanticMutability::Mutable,
            Self::Own => SemanticMutability::Own,
            Self::Copy => SemanticMutability::Copy,
        }
    }
}

impl SemanticMutability {
    /// Marker identity stored by this [`Type::Ref`] wrapper.
    #[must_use]
    pub fn access_marker(self) -> AccessMarker {
        match self {
            Self::Immutable => AccessMarker::Ref,
            Self::Mutable => AccessMarker::Mut,
            Self::Own => AccessMarker::Own,
            Self::Copy => AccessMarker::Copy,
        }
    }
}

/// Semantic callable contract.
///
/// The signature captures parameter passing modes, return type, optional error
/// type, and async/generator modifiers so backends and analyses can reason
/// about calls without re-reading syntax annotations.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct FuncSig {
    /// Ordered declaration row of generic parameters.
    ///
    /// Sort, constraint, and default travel with each name so no consumer has
    /// to reconstruct the kind from where the name occurs in the signature.
    pub type_params: Vec<GenericParamDescriptor>,
    /// Ordered value parameters.
    pub params: Vec<ParamType>,
    /// Success-channel return type.
    pub ret: TypeId,
    /// Alternate-channel type of a failable callable (`T ⇥ E`); `None` when
    /// the callable cannot fail.
    pub err: Option<TypeId>,
    /// Whether completion is asynchronous (the `fiet`/`fient` postures).
    pub is_async: bool,
    /// Whether the callable produces a stream (the `fiunt`/`fient` postures).
    pub is_generator: bool,
    /// Whether the closure/function type may capture outer bindings (`captura` / `capture`).
    /// Capture-free (`false`) is the default.
    #[serde(default)]
    pub is_capturing: bool,
    /// Whether the callable is effect-free (`purus` / `pure`).
    #[serde(default)]
    pub is_pure: bool,
    /// Whether the callable is author-enforced read-only (`immutata` / `readonly`).
    #[serde(default)]
    pub is_readonly: bool,
    /// Whether the callable is allocation-free (`generis` / `static`).
    #[serde(default)]
    pub is_static: bool,
}

/// A compile-time policy argument, either a policy name or a forwarded parameter.
///
/// This representation is independent of value and type arguments. Name resolution
/// determines which variant applies before specialization.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GenericPolicyArg {
    /// A resolved policy name.
    Policy(LexSymbol),
    /// A reference to an enclosing generic policy parameter.
    Param(LexSymbol),
    /// An unsolved policy inference hole (`via _`). Never falls back to a
    /// default policy: it is solved from context or refused.
    Infer(crate::policy_inference::PolicyVar),
}

impl GenericPolicyArg {
    /// Substitute one parameter without changing concrete or unrelated policies.
    pub fn substitute(self, parameter: LexSymbol, argument: Self) -> Self {
        match self {
            Self::Param(name) if name == parameter => argument,
            _ => self,
        }
    }

    /// Apply a binding vector simultaneously, without rewriting a forwarded argument
    /// using another binding from the same call. The first matching binding wins.
    pub fn substitute_bindings(self, bindings: &[(LexSymbol, Self)]) -> Self {
        match self {
            Self::Param(name) => bindings
                .iter()
                .find_map(|(parameter, argument)| (*parameter == name).then_some(*argument))
                .unwrap_or(self),
            Self::Policy(_) | Self::Infer(_) => self,
        }
    }
}

/// Identity rule a resolved scoped policy domain carries for its members.
///
/// The written domain kind decides how witnesses compare against members: a
/// named enum domain holds authored variant identities that compare
/// literally, while a listed domain `[a, b]` resolves recognized reduction
/// words to their builtin identities at declaration and resolves explicit
/// witnesses through the reader locale pack.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PolicyDomainKind {
    /// `via P ∈ [a, b]` (or an unrestricted flattened row): reduction members
    /// carry builtin identities and witnesses resolve through the reader pack.
    Listed,
    /// `via P ∈ MyEnum`: members are authored enum variant identities and
    /// witnesses compare literally.
    Named,
}

/// Resolved members of a scoped policy parameter's domain.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PolicyDomain {
    /// Bare policy member symbols in declaration order.
    pub members: Vec<LexSymbol>,
    /// Identity rule carried by the domain's members.
    pub kind: PolicyDomainKind,
}

impl PolicyDomain {
    /// A listed domain whose reduction members carry builtin identities.
    #[must_use]
    pub fn listed(members: Vec<LexSymbol>) -> Self {
        Self {
            members,
            kind: PolicyDomainKind::Listed,
        }
    }

    /// A named enum domain whose members are authored variant identities.
    #[must_use]
    pub fn named(members: Vec<LexSymbol>) -> Self {
        Self {
            members,
            kind: PolicyDomainKind::Named,
        }
    }

    /// Whether a concrete policy belongs to this domain.
    pub fn contains(&self, member: LexSymbol) -> bool {
        self.members.contains(&member)
    }

    /// Whether every policy in this domain is admitted by `other`.
    pub fn is_subset_of(&self, other: &Self) -> bool {
        self.members.iter().all(|member| other.contains(*member))
    }
}

/// Declared sort of one generic parameter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GenericParamSort {
    /// Type parameter (`T`, `U`, …).
    Type,
    /// Compile-time size/index parameter (`magnitudo N`).
    Size,
    /// Compile-time policy parameter (`via V`).
    Policy,
}

/// Declaration-time `=` default of one generic parameter.
///
/// The variant always matches the parameter's [`GenericParamSort`]; the parser
/// enforces the pairing at the source spelling.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SemanticGenericParamDefault {
    /// Type default, legal on [`GenericParamSort::Type`] parameters.
    Type(TypeId),
    /// Natural-literal default, legal on [`GenericParamSort::Size`]
    /// parameters.
    Size(u64),
    /// Bare policy-member default, legal on [`GenericParamSort::Policy`]
    /// parameters. Checked against the parameter's domain when it has one.
    PolicyName(LexSymbol),
    /// Compiler-owned policy default, carrying the concrete policy or a
    /// forwarded policy parameter. Used by catalog intrinsic rows whose word
    /// vocabulary is fixed by the row.
    Policy(GenericPolicyArg),
}

/// One ordered generic parameter of a callable contract.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct GenericParamDescriptor {
    /// Declared parameter name.
    pub name: LexSymbol,
    /// Declared sort (type, compile-time size, or policy).
    pub sort: GenericParamSort,
    /// Source-declared admission rule for concrete type arguments.
    pub constraint: TypeParamConstraint,
    /// Declaration-time `=` default; `None` when the parameter has none.
    pub default: Option<SemanticGenericParamDefault>,
    /// Resolved scoped policy domain (`via P ∈ MyEnum` / `via P ∈ [a, b]`),
    /// or `None` when the parameter's policy words are unrestricted.
    #[serde(default)]
    pub domain: Option<PolicyDomain>,
}

/// Admission rule a concrete type argument must satisfy for one generic
/// parameter.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TypeParamConstraint {
    /// Unconstrained: any type argument is admitted.
    Any,
    /// Closed choice: the argument must be one of these types.
    OneOf(Vec<TypeId>),
    /// `T implet C<…> ∩ D<…>`: every witness must nominally declare each
    /// contract with these arguments. Arguments may mention the callable's
    /// own type parameters.
    Implements(Vec<ContractRef>),
    /// `fractus F`: the argument must be a binary float type.
    Float,
    /// `signatus I`: the argument must be a fixed-width signed integer (`i8`..`i64`).
    Signed,
    /// `insignatus U`: the argument must be a fixed-width unsigned integer (`u8`..`u64`).
    Unsigned,
    /// `bits B`: the argument must be a raw-bits width (`b8`..`b64`).
    Bits,
    /// `verbum W` (en `word W`): the argument must be a word-aligned width (`w1`..`w32` / `verba<magnitudo N>`).
    Word,
    /// `pagina P` (en `page P`): the argument must be a page-aligned buffer width (`p1`..`p32` / `paginae<magnitudo N>`).
    Page,
    /// `decimalis D` (en `decimal D`): the argument must be a concrete fixed-point decimal width (`d64`, `decimal[S]`, `decimal[W, S]`).
    Decimal,
}

impl TypeParamConstraint {
    /// Whether this numeric constraint exposes the named width constant.
    ///
    /// Use representative primitive widths so generic member validation shares
    /// the same family/member rules as concrete width constant evaluation.
    #[must_use]
    pub fn supports_width_constant(&self, member: &str) -> bool {
        use crate::numeric_width::{NumericWidth, width_constant};

        let width = match self {
            Self::Signed => NumericWidth::I8,
            Self::Unsigned => NumericWidth::U8,
            Self::Float => NumericWidth::F32,
            _ => return false,
        };
        width_constant(width, member).is_some()
    }
}

/// One contract named by an `implet` clause, with its type arguments.
///
/// A genus header (`genus Persona implet Orderable<Persona>`) and a type
/// parameter bound (`T implet Orderable<T>`) share this shape.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ContractRef {
    /// The contract (`implendum`) declaration the witness must implement.
    pub contract: DefId,
    /// Type arguments of the named contract, in declaration order; empty for
    /// a non-generic contract.
    pub args: Vec<TypeId>,
}

/// How the call binder resolved one generic parameter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GenericBindingSource {
    /// Bound by the caller's explicit generic prefix.
    Explicit,
    /// Solved from value arguments, receiver shapes, or the expected result.
    Inferred,
    /// Still unbound after inference; the declaration's `=` default fired.
    Defaulted,
}

/// Resolved witness of one generic parameter at a checked call.
///
/// The variant matches the parameter's declared [`GenericParamSort`]: type
/// parameters bind a type, size parameters bind an index expression, and policy
/// parameters bind a [`GenericPolicyArg`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GenericWitness {
    Type(TypeId),
    Size(IndexId),
    Policy(GenericPolicyArg),
}

/// One parameter's resolved binding, in declaration order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ResolvedGenericBinding {
    /// The declared parameter name this row binds.
    pub name: LexSymbol,
    /// How the binding was decided.
    pub source: GenericBindingSource,
    /// The resolved value.
    pub witness: GenericWitness,
}

/// Complete ordered resolved generic vector for one checked generic call.
///
/// Recorded by the typecheck binder so downstream specialization never has to
/// repeat inference or guess which defaults fired. Rows accumulate in call
/// checking order; the call expression `HirId` identifies the call site within
/// the source module.
/// The optional call expression `HirId` is recorded for identity-based consumers.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResolvedGenericCall {
    /// Source span of the call site.
    pub call_span: radix_lexer::Span,
    /// Identity of the checked call expression. Rows written before ids were
    /// recorded omit it.
    #[serde(default)]
    pub call_id: Option<HirId>,
    /// Resolved declaration identity when the call was a direct named call.
    /// Older artifact readers may omit this field; the span remains useful for
    /// diagnostics and for callers that do not need instance planning.
    #[serde(default)]
    pub callee: Option<DefId>,
    /// One row per declared generic parameter, in declaration order.
    pub bindings: Vec<ResolvedGenericBinding>,
}

impl ResolvedGenericCall {
    /// Find a named policy witness without conflating a forwarded parameter with a word.
    pub fn policy_argument(
        &self,
        interner: &radix_lexer::Interner,
        parameter: &str,
    ) -> Option<GenericPolicyArg> {
        let binding = self
            .bindings
            .iter()
            .find(|binding| interner.resolve(binding.name) == parameter)?;
        match binding.witness {
            GenericWitness::Policy(policy) => Some(policy),
            _ => None,
        }
    }
}

/// Find the generic binding row recorded for one call expression and optional callee.
///
/// Rows are identified by the call expression `HirId`, never by span: a row written
/// before ids were recorded (`call_id: None`) never matches, and a nested call that
/// merely shares or sits inside the caller's span is not the caller's row. Rows are
/// searched newest first and a differing recorded callee filters the row out.
pub fn find_resolved_generic_call(
    rows: &[ResolvedGenericCall],
    callee: Option<DefId>,
    call_id: HirId,
) -> Option<&ResolvedGenericCall> {
    rows.iter().rev().find(|row| {
        row.call_id == Some(call_id)
            && !(callee.is_some() && row.callee.is_some() && row.callee != callee)
    })
}

/// Type and passing policy for one function parameter.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ParamType {
    /// Declared parameter type.
    pub ty: TypeId,
    /// Passing/ownership mode.
    pub mode: SemanticParamMode,
    /// Whether callers may omit this argument (a `sponte` marker or a default).
    pub optional: bool,
    /// Whether the parameter is a source `sponte` slot: an optional value may be
    /// stored into it. A merely defaulted parameter is omittable but not sponte.
    pub sponte: bool,
}

/// How one parameter is passed, as seen by semantic analysis.
///
/// An unmarked parameter is `Owned`; the explicit markers lower as
/// `de` → `Ref`, `in` → `MutRef`, `ex` → `Move`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SemanticParamMode {
    /// Value parameter: the callee owns its binding.
    Owned,
    /// Shared borrow (`de`).
    Ref,
    /// Mutable borrow (`in`).
    MutRef,
    /// Ownership transfer into the callee (`ex`).
    Move,
}

/// Identity of one inference metavariable.
///
/// Allocated by whichever pass opens the hole (type inference, union holes,
/// marker holes; a source span offset is a common source of the number). The
/// table never interprets the value — it is compared for identity only.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct InferVar(pub u32);

/// Closed-marker family for [`Type::MarkerHole`].
///
/// Width and precision enums stay closed; this names which family the hole
/// belongs to so `modulus<_>` cannot become `saturatus<u8>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MarkerFamily {
    /// The wrapping-word family (`modulus<W>`).
    Wrapping,
    /// The saturating family (`saturatus<W>`).
    Saturating,
    /// The time-precision family (`instans<N>`).
    Instant,
}
