//! AST annotation schemas, application checking, and related declaration-site restrictions.
//!
//! A genus marked `@ annotatio` supplies a user-defined contract schema. After resolution and
//! before HIR lowering, the semantic coordinator collects local schemas, installs imported ones,
//! then validates applications against the merged registry. Inputs must share a resolver and
//! interner: definition IDs and symbols are local to the importing analysis, not portable numbers.
//! Imported schemas arrive as already validated data; this module does not load their source.
//!
//! The output `AnnotationContractMetadata` keeps schemas and resolved scalar payloads together.
//! Application keys are annotation byte-span pairs within one source unit. `lower::annotation`
//! uses the preserved spans to copy resolved identities and values into HIR without rechecking
//! payloads. Omitted optional fields have no value row; declaration defaults are not expanded here.
//! Public record construction and registry insertion do not themselves validate a schema.
//!
//! Collection also checks marker placement and union shared-field name conflicts. Application
//! validation delegates compiler-owned EVM syntax checking to `evm_contract`; other recognized
//! compiler families pass through to their owning checks rather than becoming user schemas.
//! These walks inspect top-level statements and selected immediate declaration members, not an
//! arbitrary recursive traversal of function bodies or all nested annotation lists.
//!
//! Unknown user contracts, unsupported field types, invalid attachments and nonliteral/mismatched
//! payloads accumulate structured `SemanticError` values. Each public fallible phase returns either
//! its complete result or its accumulated errors, not partial accepted rows. Checking continues
//! across statements, although individual invalid applications can stop at the first attachment
//! or name failure. The coordinator retains errors while substituting empty failed-phase results.
//! No HIR mutation, diagnostic rendering, filesystem access or process launch occurs here.
//! Out-of-range symbols can panic in `Interner::resolve`; this is not a validator for foreign
//! or corrupted AST/interner pairings.

use crate::{Resolver, SemanticError, SemanticErrorKind, SymbolKind};
use handroll::{FxHashMap, FxHashSet};
use radix_hir::DefId;
use radix_lexer::{Interner, KeywordId, Span, Symbol};
use radix_syntax::{
    Annotation, AnnotationFamily, AnnotationField, AnnotationFieldKey, AnnotationFieldValue,
    AnnotationKind, BracedAnnotation, ClassDecl, ClassMemberKind, ExprKind, FieldDecl, Literal,
    Program, Stmt, StmtKind, TypeExpr, TypeExprKind,
};
use radix_types::{BuiltinTypeHead, CollectionKind, Primitive};

/// Compiler-owned seed that marks a genus as an annotation contract.
const FAMILY_ANNOTATIO: &str = AnnotationFamily::Annotation.canonical_name();

use radix_diagnostics::DiagnosticId;

// Central-registry diagnostic IDs for SEM018 (AnnotationInvalid) and SEM005 (DefinitionDuplicate).
const ISSUE_MISPLACED: DiagnosticId = DiagnosticId::AnnotatioMisplaced;
const ISSUE_UNKNOWN_TARGET: DiagnosticId = DiagnosticId::SemanticAnnotatioUnknownTarget;
const ISSUE_INVALID_FIELD_TYPE: DiagnosticId = DiagnosticId::AnnotatioInvalidFieldType;
const ISSUE_UNKNOWN_CONTRACT: DiagnosticId = DiagnosticId::AnnotatioUnknownContract;
const ISSUE_NOT_A_CONTRACT: DiagnosticId = DiagnosticId::AnnotatioNotAContract;
const ISSUE_UNKNOWN_FIELD: DiagnosticId = DiagnosticId::AnnotatioUnknownField;
const ISSUE_DUPLICATE_FIELD: DiagnosticId = DiagnosticId::AnnotatioDuplicateField;
const ISSUE_MISSING_FIELD: DiagnosticId = DiagnosticId::AnnotatioMissingField;
const ISSUE_INVALID_PAYLOAD: DiagnosticId = DiagnosticId::AnnotatioInvalidPayload;
const ISSUE_INVALID_ATTACHMENT: DiagnosticId = DiagnosticId::AnnotatioInvalidAttachment;
const ISSUE_METHOD_UNSUPPORTED: DiagnosticId = DiagnosticId::AnnotatioMethodUnsupported;
const ISSUE_INVALID_MARKER: DiagnosticId = DiagnosticId::AnnotatioInvalidMarker;
const ISSUE_DUPLICATE_MARKER: DiagnosticId = DiagnosticId::AnnotatioDuplicateMarker;
const ISSUE_COMMUNE_ON_NON_UNION: DiagnosticId = DiagnosticId::CommuneOnNotUnion;
const ISSUE_DUPLICATE_COMMUNE_FIELD: DiagnosticId = DiagnosticId::DuplicateCommuneField;
const ISSUE_VARIANT_REDECLARES_COMMUNE: DiagnosticId =
    DiagnosticId::UnionVariantRedeclaresSharedField;
const ISSUE_CONVERSION_MISPLACED: DiagnosticId = DiagnosticId::UnionConversionMisplaced;

/// Declaration-site categories accepted by user-defined annotation contracts.
///
/// The schema target must match the application site; these categories do not authorize
/// applications on the contract genus itself or on arbitrary declarations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AnnotationAttachmentTarget {
    /// The contract applies to functions, including struct methods.
    Function,
    /// The contract applies to a genus field declaration, not a union variant/shared field.
    Field,
}

impl AnnotationAttachmentTarget {
    /// Decode a canonical bare attachment target from annotation syntax.
    #[must_use]
    pub fn from_field_value(value: &AnnotationFieldValue, interner: &Interner) -> Option<Self> {
        match value {
            AnnotationFieldValue::Expr(expr) => match &expr.kind {
                ExprKind::Ident(ident) => Self::parse(interner.resolve(ident.name)),
                _ => None,
            },
            AnnotationFieldValue::Type(ty) => match &ty.kind {
                TypeExprKind::Named(name, params) if params.is_empty() => {
                    Self::parse(interner.resolve(name.name))
                }
                _ => None,
            },
        }
    }

    /// Canonical spelling, shared by diagnostics and the `target = …` payload
    /// of the `@ annotatio` marker itself.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Function => KeywordId::Functio.canonical_key(),
            Self::Field => "field",
        }
    }

    /// Parse an exact, case-sensitive `target = …` spelling without interning or localization.
    /// `None` denotes an unknown target; collection turns it into a diagnostic.
    #[must_use]
    pub fn parse(name: &str) -> Option<Self> {
        if KeywordId::from_canonical_key(name) == Some(KeywordId::Functio) {
            return Some(Self::Function);
        }
        match name {
            "field" => Some(Self::Field),
            _ => None,
        }
    }
}

/// Closed scalar payload categories recognized by contract-schema collection.
///
/// Names are matched directly on AST type syntax, not through type-alias resolution. A field
/// may be marked optional independently of its scalar category. Application checking admits
/// the supported literal forms rather than evaluating arbitrary constant expressions or
/// coercing between categories; unsupported schema types fail during collection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContractFieldType {
    /// String-literal payloads.
    Text,
    /// Integer-literal magnitudes checked into a signed 64-bit value, without wrapping.
    Int,
    /// Floating-point literals, including literals retaining their authored text.
    Float,
    /// Boolean payloads, including the `verum`/`falsum` keyword spellings.
    Bool,
}

impl ContractFieldType {
    /// Canonical spelling; also the source type name accepted in a contract
    /// field declaration.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Text => Primitive::String.canonical_name(),
            Self::Int => Primitive::Signed.canonical_name(),
            Self::Float => Primitive::Float.canonical_name(),
            Self::Bool => Primitive::Bool.canonical_name(),
        }
    }

    /// Map a parser-classified built-in type head to a legal contract field payload type.
    #[must_use]
    pub fn from_builtin_head(head: BuiltinTypeHead) -> Option<Self> {
        match head {
            BuiltinTypeHead::Primitive(Primitive::String) => Some(Self::Text),
            BuiltinTypeHead::Primitive(Primitive::Int)
            | BuiltinTypeHead::Signed
            | BuiltinTypeHead::Unsigned => Some(Self::Int),
            BuiltinTypeHead::Primitive(Primitive::Float) => Some(Self::Float),
            BuiltinTypeHead::Primitive(Primitive::Bool) => Some(Self::Bool),
            _ => None,
        }
    }

    /// Parse a source type name; `None` means the name is not a legal
    /// contract field payload type.
    #[must_use]
    pub fn from_type_name(name: &str) -> Option<Self> {
        Self::from_builtin_head(BuiltinTypeHead::from_canonical_name(name)?)
    }
}

fn invalid_annotation(span: Span, id: DiagnosticId) -> SemanticError {
    // One constructor so every annotation diagnostic carries the SEM018 kind
    // and its central-registry DiagnosticId.
    SemanticError::from_id(id, SemanticErrorKind::AnnotationInvalid, span)
}

fn application_key(span: Span) -> (u32, u32) {
    // Applications are keyed by their annotation's exact byte span, which HIR
    // lowering preserves on the lowered annotation node, so a consumer holding
    // either representation can look the resolved application up.
    (span.start, span.end)
}

/// One declared scalar payload field in a contract schema.
///
/// Symbols use the receiving unit's interner. Collection preserves declaration order and
/// records optionality, but not initializer/default values. Imported records must already
/// satisfy the same schema constraints; constructing this public struct does not check them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AnnotationContractField {
    /// Field name as declared in the contract genus.
    pub name: Symbol,
    /// The one scalar payload type this field accepts.
    pub ty: ContractFieldType,
    /// Whether applications may omit the field: declared `sponte`, unioned
    /// with `nihil`, or carrying a default initializer. This also permits explicit `nihil`;
    /// no initializer value is stored or substituted for an omitted field.
    pub optional: bool,
    /// Field-name byte span used for diagnostics; imported schemas may use a default span
    /// when no declaration location is available in this source unit.
    pub span: Span,
}

/// Compile-time annotation schema declared by `@ annotatio` on a genus, or installed on import.
///
/// The definition ID and symbols must belong to the receiving analysis; exported numeric IDs
/// cannot be copied unchanged across modules. The public fields carry data, not a validation token.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AnnotationContract {
    /// The contract genus's definition id; applications reference this id
    /// once resolved.
    pub def_id: DefId,
    /// Contract name — the name an application spells to apply it.
    pub name: Symbol,
    /// Which declaration sites may carry applications of this contract.
    pub target: AnnotationAttachmentTarget,
    /// Payload fields in declaration/import order. Applications supply every required field
    /// and may omit optional ones; an empty schema admits an empty payload.
    pub fields: Vec<AnnotationContractField>,
    /// Span of the genus declaration.
    pub span: Span,
}

/// Registry of local and imported annotation contracts for one compilation unit.
///
/// Two indexes (definition id and name) over one set of contracts; a name
/// lookup goes through the name map to the same entry the id map holds. IDs and names must
/// use the same resolver/interner as application checking. This is an index, not a validator:
/// insertion trusts schema contents and does not diagnose duplicate definitions or spellings.
#[derive(Debug, Clone, Default)]
pub struct AnnotationContractRegistry {
    by_def_id: FxHashMap<DefId, AnnotationContract>,
    by_name: FxHashMap<Symbol, DefId>,
}

impl AnnotationContractRegistry {
    /// An empty registry; every lookup misses.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Index one contract under both its definition id and its name.
    ///
    /// A repeated name remaps that name to the supplied ID; an entry under another ID remains.
    /// A repeated ID replaces that schema without deleting older name mappings to the ID.
    /// Callers must avoid unintended collisions: neither index is checked for consistency with
    /// the resolver, and no fields, symbols or attachment targets are revalidated here.
    pub fn insert(&mut self, contract: AnnotationContract) {
        self.by_name.insert(contract.name, contract.def_id);
        self.by_def_id.insert(contract.def_id, contract);
    }

    /// Borrow the schema for a receiving-unit genus ID, or `None` if it is not registered.
    #[must_use]
    pub fn get(&self, def_id: DefId) -> Option<&AnnotationContract> {
        self.by_def_id.get(&def_id)
    }

    /// Borrow the schema selected by an application-name symbol, or `None` if no entry exists.
    /// Use the registry's interner; an equal numeric symbol from another unit is not detected.
    #[must_use]
    pub fn lookup_name(&self, name: Symbol) -> Option<&AnnotationContract> {
        let def_id = *self.by_name.get(&name)?;
        self.by_def_id.get(&def_id)
    }

    /// Whether any contract is registered under this name.
    #[must_use]
    pub fn contains_name(&self, name: Symbol) -> bool {
        self.by_name.contains_key(&name)
    }

    /// Borrow all schemas in unspecified hash order, including entries displaced by name.
    /// An empty registry yields no entries; insertion order is not preserved.
    pub fn iter(&self) -> impl Iterator<Item = &AnnotationContract> {
        self.by_def_id.values()
    }
}

/// Constant payload representation copied into HIR annotations after validation.
///
/// One variant per [`ContractFieldType`] plus `Nil` for explicit `nihil` on an optional field.
/// Values produced by this module have been checked against their schema; directly constructing
/// a variant does not establish that relationship. No expression evaluation survives in this data.
#[derive(Debug, Clone, PartialEq)]
pub enum ContractPayloadValue {
    /// String-literal symbol in the application unit's interner, not an owned portable string.
    String(Symbol),
    /// Integer literal, already checked into a signed 64-bit range.
    Int(i64),
    /// Parsed floating-point value; original textual spelling is not retained here.
    Float(f64),
    /// Boolean literal, including the `verum`/`falsum` spellings.
    Bool(bool),
    /// `nihil` written explicitly where the schema allows omission.
    Nil,
}

/// One validated field on a resolved application.
#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedContractField {
    /// Field name; always matches a schema field.
    pub name: Symbol,
    /// The checked constant value.
    pub value: ContractPayloadValue,
    /// Span of the `field = value` payload.
    pub span: Span,
}

/// Validated application of a contract to a declaration.
///
/// Produced only when the application named a registered contract, matched
/// the contract's attachment target, and every payload field checked against
/// the schema. That guarantee belongs to the validator's output, not arbitrary public-field
/// construction. `lower::annotation` uses the record without revalidating it.
#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedContractApplication {
    /// The contract genus's definition id.
    pub contract_id: DefId,
    /// The contract (family) name as spelled by the application.
    pub family: Symbol,
    /// Validated fields in source order; omitted optional fields simply have
    /// no row, even when their declaration carried an initializer. Empty means no supplied fields.
    pub fields: Vec<ResolvedContractField>,
    /// Span of the whole annotation; also the key it is filed under in
    /// `AnnotationContractMetadata`'s application map.
    pub span: Span,
}

/// Full annotation-contract analysis result for one unit.
///
/// Carries the schema registry and the validated applications together, so a
/// consumer can interpret an application's fields against the schema that
/// admitted it. Span keys are source-unit-local: combining maps from different files can
/// overwrite unrelated applications at identical offsets. Empty metadata does not certify
/// that checking succeeded, since error recovery also substitutes empty phase results.
#[derive(Debug, Clone, Default)]
pub struct AnnotationContractMetadata {
    /// Declared and imported contracts.
    pub registry: AnnotationContractRegistry,
    /// Applications keyed by annotation span (start, end) — the same span the
    /// lowered HIR annotation retains, so either representation can query.
    pub applications: FxHashMap<(u32, u32), ResolvedContractApplication>,
}

impl AnnotationContractMetadata {
    /// Borrow the accepted application at this exact annotation byte span.
    ///
    /// `None` means no accepted row: the annotation may be compiler-owned, rejected, outside
    /// the inspected sites, or absent. It does not distinguish those cases or certify that
    /// analysis was error-free; consult the semantic result's diagnostics separately.
    #[must_use]
    pub fn application_at(&self, span: Span) -> Option<&ResolvedContractApplication> {
        self.applications.get(&(span.start, span.end))
    }

    /// Borrow all accepted applications in unspecified map order; empty metadata yields none.
    pub fn applications(&self) -> impl Iterator<Item = &ResolvedContractApplication> {
        self.applications.values()
    }
}

/// Collect local contracts and reject misplaced `@ annotatio` markers.
///
/// Walks top-level statements and the immediate member lists selected by each marker check.
/// Registers marked top-level genera using `resolver.lookup`; unresolved names are skipped
/// because resolution owns their diagnostic. Supply the resolver and interner for `program`
/// after resolution, with its errors retained by the caller. This pass does not typecheck
/// genus bodies or recursively inspect function bodies.
///
/// Also checks `@ commune`/`@ conversio` placement and duplicate/redeclared union shared fields.
/// Imported contracts are not installed here: the coordinator adds them before calling
/// [`validate_applications`]. With no local contracts or restrictions violated, success may
/// return an empty registry. Neither AST nor resolver is mutated.
///
/// # Errors
///
/// Returns accumulated [`SemanticError`] values for malformed/duplicate/misplaced markers,
/// unsupported contract field types or methods, and union shared-field name conflicts. The
/// partial registry is discarded inside this function; the error contains diagnostics only.
///
/// # Panics
///
/// Panics if a visited symbol is outside `interner`; all AST symbols must use this unit's interner.
pub fn collect_local_contracts(
    program: &Program,
    resolver: &Resolver,
    interner: &Interner,
) -> Result<AnnotationContractRegistry, Vec<SemanticError>> {
    let mut errors = Vec::new();
    let mut registry = AnnotationContractRegistry::new();

    for stmt in &program.statements {
        collect_declaration_contract(stmt, resolver, interner, &mut registry, &mut errors);
        reject_misplaced_annotatio(stmt, interner, &mut errors);
        reject_misplaced_commune(stmt, interner, &mut errors);
        reject_misplaced_conversion(stmt, &mut errors);
        reject_commune_field_uniqueness(stmt, &mut errors);
    }

    if errors.is_empty() {
        Ok(registry)
    } else {
        Err(errors)
    }
}

/// Validate contract applications against a fully populated registry (local + imports).
///
/// The same walk also runs the compiler-owned EVM contract marker's syntax
/// validation, which shares this AST pass. A failing application contributes
/// errors but does not abort the top-level walk. Functions and genus methods admit function
/// contracts, genus fields admit field contracts, and other inspected declarations admit none.
/// Supply schemas, IDs and symbols remapped into `program`'s resolver/interner, retaining any
/// earlier resolution or collection errors separately. No imports are loaded or schemas inferred.
/// An empty success map means no accepted user applications occurred at inspected sites.
///
/// # Errors
///
/// Returns [`SemanticError`]s for unknown contracts, unknown fields, duplicate
/// fields, missing required fields, invalid attachments and invalid payload values, plus errors
/// from delegated compiler-owned EVM syntax checking. A name or attachment failure skips that
/// application's payload checks. On any error the partial application map is discarded here.
///
/// # Panics
///
/// Panics if a visited AST or schema symbol is outside `interner`.
pub fn validate_applications(
    program: &Program,
    registry: &AnnotationContractRegistry,
    resolver: &Resolver,
    interner: &Interner,
) -> Result<FxHashMap<(u32, u32), ResolvedContractApplication>, Vec<SemanticError>> {
    let mut errors = Vec::new();
    let mut applications = FxHashMap::default();
    errors.extend(crate::evm_contract::validate_syntax(program, interner));
    for stmt in &program.statements {
        validate_stmt_applications(
            stmt,
            registry,
            resolver,
            interner,
            &mut applications,
            &mut errors,
        );
    }
    if errors.is_empty() {
        Ok(applications)
    } else {
        Err(errors)
    }
}

/// Collect contracts and validate applications on the AST (local only).
///
/// Convenience composition of the two phases above with no imported schemas.
/// The pipeline itself composes them separately so imported contracts join the
/// registry between collection and validation; this entry point serves
/// callers (tests, single-file tools) that have no imports to install.
///
/// # Errors
///
/// Returns accumulated [`SemanticError`] values from both phases rather than partial metadata.
/// If collection fails, validation still runs against an empty registry and can report additional
/// unknown-contract errors. Successful metadata contains both schemas and applications, either
/// of which may legitimately be empty.
///
/// # Panics
///
/// Panics on out-of-range symbols as in [`collect_local_contracts`] and [`validate_applications`].
pub fn analyze(
    program: &Program,
    resolver: &Resolver,
    interner: &Interner,
) -> Result<AnnotationContractMetadata, Vec<SemanticError>> {
    let mut errors = Vec::new();
    let registry = match collect_local_contracts(program, resolver, interner) {
        Ok(registry) => registry,
        Err(e) => {
            errors.extend(e);
            AnnotationContractRegistry::new()
        }
    };

    let applications = match validate_applications(program, &registry, resolver, interner) {
        Ok(applications) => applications,
        Err(e) => {
            errors.extend(e);
            FxHashMap::default()
        }
    };

    if errors.is_empty() {
        Ok(AnnotationContractMetadata {
            registry,
            applications,
        })
    } else {
        Err(errors)
    }
}

/// Install an imported contract under a local binding name.
///
/// Consumes already-validated schema fields: the exporting unit validated its
/// own contracts, so importing is an indexing step, not a re-validation. The
/// coordinator calls this using already loaded file interfaces. `def_id`, `name`, and every
/// field symbol must have been remapped into the importing unit's resolver/interner; `span`
/// is a diagnostic anchor and may be default when no importer-local declaration exists.
/// The record is moved into the registry with its existing collision/replacement behavior.
/// No validation, source loading, diagnostic generation or default-value expansion occurs here.
pub fn register_imported_contract(
    registry: &mut AnnotationContractRegistry,
    def_id: DefId,
    name: Symbol,
    target: AnnotationAttachmentTarget,
    fields: Vec<AnnotationContractField>,
    span: Span,
) {
    registry.insert(AnnotationContract {
        def_id,
        name,
        target,
        fields,
        span,
    });
}

/// Register a marked top-level genus after parsing its target; resolution owns a missing name.
/// Field errors accumulate even though a provisional schema is indexed until the phase fails.
fn collect_declaration_contract(
    stmt: &Stmt,
    resolver: &Resolver,
    interner: &Interner,
    registry: &mut AnnotationContractRegistry,
    errors: &mut Vec<SemanticError>,
) {
    let StmtKind::Class(class) = &stmt.kind else {
        return;
    };

    let Some(marker) = find_annotatio_marker(&stmt.annotations, interner, errors) else {
        return;
    };

    let class_name = interner.resolve(class.name.name);
    if is_compiler_owned_family(class_name) {
        errors.push(
            invalid_annotation(class.name.span, ISSUE_INVALID_MARKER).with_arg(
                "detail",
                format!("reserved compiler annotation family '{class_name}'"),
            ),
        );
        return;
    }

    // An unresolved genus name is not this pass's error: the resolver already
    // reported the unknown name, and duplicating it would only add noise.
    let Some(def_id) = resolver.lookup(class.name.name) else {
        return;
    };

    let fields = contract_fields_from_class(class, interner, errors);
    registry.insert(AnnotationContract {
        def_id,
        name: class.name.name,
        target: marker.target,
        fields,
        span: stmt.span,
    });
}

/// Successfully recognized contract role; an omitted target has already become `Function`.
struct AnnotatioMarker {
    target: AnnotationAttachmentTarget,
}

/// Choose the first parseable marker and report later ones without replacing its target.
/// Invalid markers may append errors without supplying a candidate.
fn find_annotatio_marker(
    annotations: &[Annotation],
    interner: &Interner,
    errors: &mut Vec<SemanticError>,
) -> Option<AnnotatioMarker> {
    let mut found = None;
    for annotation in annotations {
        if !is_annotatio_family(annotation, interner) {
            continue;
        }
        // Keep the first recognized marker's target: later markers must diagnose duplication
        // rather than silently changing the schema, even if their own payload would be valid.
        if found.is_some() {
            errors.push(invalid_annotation(annotation.span, ISSUE_DUPLICATE_MARKER));
            continue;
        }
        let Some(target) = parse_annotatio_target(annotation, interner, errors) else {
            continue;
        };
        found = Some(AnnotatioMarker { target });
    }
    found
}

/// Recognize the marker in generic bare/braced syntax before validating its payload.
fn is_annotatio_family(annotation: &Annotation, _interner: &Interner) -> bool {
    match &annotation.kind {
        AnnotationKind::Braced(braced) => braced.family == Some(AnnotationFamily::Annotation),
        AnnotationKind::Statement(stmt) => stmt.family == Some(AnnotationFamily::Annotation),
        _ => false,
    }
}

fn parse_annotatio_target(
    annotation: &Annotation,
    interner: &Interner,
    errors: &mut Vec<SemanticError>,
) -> Option<AnnotationAttachmentTarget> {
    // The bare marker defaults to `functio` and must carry no arguments; the
    // braced form spells its target out field by field.
    match &annotation.kind {
        AnnotationKind::Statement(stmt) if stmt.args.is_empty() => {
            Some(AnnotationAttachmentTarget::Function)
        }
        AnnotationKind::Braced(braced) => {
            Some(parse_braced_annotatio_target(braced, interner, errors))
        }
        AnnotationKind::Statement(_) => {
            errors.push(
                invalid_annotation(annotation.span, ISSUE_INVALID_MARKER).with_arg(
                    "detail",
                    "bare @ annotatio must not take positional arguments",
                ),
            );
            None
        }
        _ => None,
    }
}

fn parse_braced_annotatio_target(
    braced: &BracedAnnotation,
    interner: &Interner,
    errors: &mut Vec<SemanticError>,
) -> AnnotationAttachmentTarget {
    // No fields means the default `functio` target; otherwise `target` is the
    // only legal field. An invalid value reports and falls back to `functio`,
    // which is safe because the error already fails the walk.
    if braced.fields.is_empty() {
        return AnnotationAttachmentTarget::Function;
    }

    let mut target = AnnotationAttachmentTarget::Function;
    let mut saw_target = false;
    for field in &braced.fields {
        if field.key != Some(AnnotationFieldKey::Target) {
            let name = interner.resolve(field.name.name);
            errors.push(
                invalid_annotation(field.span, ISSUE_UNKNOWN_FIELD)
                    .with_arg("field", name)
                    .with_arg("contract", FAMILY_ANNOTATIO),
            );
            continue;
        }
        if saw_target {
            errors.push(
                invalid_annotation(field.span, ISSUE_DUPLICATE_FIELD)
                    .with_arg("field", AnnotationFieldKey::Target.canonical_name()),
            );
            continue;
        }
        saw_target = true;
        match AnnotationAttachmentTarget::from_field_value(&field.value, interner) {
            Some(parsed) => target = parsed,
            None => {
                errors.push(
                    invalid_annotation(field.span, ISSUE_UNKNOWN_TARGET)
                        .with_arg("target", field_value_display(&field.value, interner)),
                );
            }
        }
    }
    target
}

/// Keep names and strings in target diagnostics; complex expressions use a neutral label.
fn field_value_display(value: &AnnotationFieldValue, interner: &Interner) -> String {
    match value {
        AnnotationFieldValue::Expr(expr) => match &expr.kind {
            ExprKind::Ident(ident) => interner.resolve(ident.name).to_owned(),
            ExprKind::Literal(Literal::String(sym)) => interner.resolve(*sym).to_owned(),
            _ => "expression".to_owned(),
        },
        AnnotationFieldValue::Type(_) => "type".to_owned(),
    }
}

/// Preserve field order while collecting schema errors; methods cannot become payload members.
fn contract_fields_from_class(
    class: &ClassDecl,
    interner: &Interner,
    errors: &mut Vec<SemanticError>,
) -> Vec<AnnotationContractField> {
    let mut fields = Vec::new();
    for member in &class.members {
        match &member.kind {
            ClassMemberKind::Field(field) => {
                if let Some(contract_field) = contract_field_from_decl(field, interner, errors) {
                    fields.push(contract_field);
                }
            }
            // A const size supply is a compile-time fact, not payload data;
            // the schema carries only authored instance fields.
            ClassMemberKind::ConstSize { .. } => {}
            ClassMemberKind::Method(method) => {
                // A contract schema is pure data: methods cannot be payload
                // fields, so their presence is an error rather than a skip.
                errors.push(
                    invalid_annotation(method.name.span, ISSUE_METHOD_UNSUPPORTED)
                        .with_arg("method", interner.resolve(method.name.name)),
                );
            }
        }
    }
    fields
}

/// Extract scalar type and omission policy, deliberately discarding any declaration initializer.
fn contract_field_from_decl(
    field: &FieldDecl,
    interner: &Interner,
    errors: &mut Vec<SemanticError>,
) -> Option<AnnotationContractField> {
    let (ty, optional_from_union) = parse_contract_field_type(&field.ty, interner);
    let Some(ty) = ty else {
        errors.push(
            invalid_annotation(field.ty.span, ISSUE_INVALID_FIELD_TYPE)
                .with_arg("field", interner.resolve(field.name.name)),
        );
        return None;
    };
    Some(AnnotationContractField {
        name: field.name.name,
        ty,
        optional: field.sponte || optional_from_union || field.init.is_some(),
        span: field.name.span,
    })
}

fn parse_contract_field_type(
    ty: &TypeExpr,
    _interner: &Interner,
) -> (Option<ContractFieldType>, bool) {
    // Inspect syntax rather than resolving arbitrary data types: a union may contain only one
    // scalar occurrence plus `nihil` members. Presence of any `nihil` marks it optional; repeated
    // `nihil` members are not counted. Generics and nested unions are outside this schema grammar.
    match &ty.kind {
        TypeExprKind::Named(_, params) if params.is_empty() => (
            ty.builtin_head
                .map(BuiltinTypeHead::from_syntax)
                .and_then(ContractFieldType::from_builtin_head),
            false,
        ),
        TypeExprKind::Union(members) => {
            let mut core = None;
            let mut saw_nihil = false;
            for member in members {
                match &member.kind {
                    TypeExprKind::Named(_, params) if params.is_empty() => {
                        let head = member.builtin_head.map(BuiltinTypeHead::from_syntax);
                        if head == Some(BuiltinTypeHead::Primitive(Primitive::None)) {
                            saw_nihil = true;
                        } else if let Some(parsed) =
                            head.and_then(ContractFieldType::from_builtin_head)
                        {
                            if core.is_some() {
                                return (None, false);
                            }
                            core = Some(parsed);
                        } else {
                            return (None, false);
                        }
                    }
                    _ => return (None, false),
                }
            }
            (core, saw_nihil)
        }
        _ => (None, false),
    }
}

/// Recognize only the argument-free statement form, not the union's shared-field syntax.
fn annotation_is_commune(annotation: &Annotation, _interner: &Interner) -> bool {
    matches!(
        &annotation.kind,
        AnnotationKind::Statement(stmt)
            if stmt.args.is_empty() && stmt.family == Some(AnnotationFamily::Shared)
    )
}

/// Reject recognized annotation-form shared-field markers without interpreting union bodies.
fn reject_commune_on_list(
    annotations: &[Annotation],
    interner: &Interner,
    errors: &mut Vec<SemanticError>,
) {
    for annotation in annotations {
        if annotation_is_commune(annotation, interner) {
            errors.push(
                invalid_annotation(annotation.span, ISSUE_COMMUNE_ON_NON_UNION)
                    .with_arg("annotation", AnnotationFamily::Shared.at_label()),
            );
        }
    }
}

fn reject_misplaced_commune(stmt: &Stmt, interner: &Interner, errors: &mut Vec<SemanticError>) {
    // The `@ commune` annotation spelling is never a legal attachment: a
    // union's shared fields are declared in the union's own shared-field
    // block, which the parser builds into `UnionDecl.shared_fields`. Seeing
    // the annotation form anywhere — declarations, functions, genus members,
    // interface methods — is an error.
    reject_commune_on_list(&stmt.annotations, interner, errors);
    match &stmt.kind {
        StmtKind::Func(func) => reject_commune_on_list(&func.annotations, interner, errors),
        StmtKind::Class(class) => {
            for member in &class.members {
                reject_commune_on_list(&member.annotations, interner, errors);
                if let ClassMemberKind::Method(method) = &member.kind {
                    reject_commune_on_list(&method.annotations, interner, errors);
                }
            }
        }
        StmtKind::Interface(iface) => {
            for method in &iface.methods {
                reject_commune_on_list(&method.annotations, interner, errors);
            }
        }
        _ => {}
    }
}

/// Conversion placement uses the parser's dedicated annotation kind rather than name matching.
fn annotation_is_conversion(annotation: &Annotation) -> bool {
    matches!(&annotation.kind, AnnotationKind::Conversion)
}

/// `@ conversio` is legal only on a standalone function declaration prefix
/// (the parser enforces the prefix shape); every other placement fails closed.
fn reject_conversion_on_list(
    annotations: &[Annotation],
    function_site: bool,
    errors: &mut Vec<SemanticError>,
) {
    for annotation in annotations {
        if annotation_is_conversion(annotation) && !function_site {
            errors.push(
                invalid_annotation(annotation.span, ISSUE_CONVERSION_MISPLACED)
                    .with_arg("annotation", AnnotationFamily::Conversion.at_label()),
            );
        }
    }
}

/// Check declaration/member prefixes, allowing conversion only on standalone function sites.
fn reject_misplaced_conversion(stmt: &Stmt, errors: &mut Vec<SemanticError>) {
    let on_function = matches!(stmt.kind, StmtKind::Func(_));
    reject_conversion_on_list(&stmt.annotations, on_function, errors);
    match &stmt.kind {
        StmtKind::Func(func) => reject_conversion_on_list(&func.annotations, true, errors),
        StmtKind::Class(class) => {
            for member in &class.members {
                reject_conversion_on_list(&member.annotations, false, errors);
                if let ClassMemberKind::Method(method) = &member.kind {
                    reject_conversion_on_list(&method.annotations, false, errors);
                }
            }
        }
        StmtKind::Interface(iface) => {
            for method in &iface.methods {
                reject_conversion_on_list(&method.annotations, false, errors);
            }
        }
        _ => {}
    }
}

fn reject_commune_field_uniqueness(stmt: &Stmt, errors: &mut Vec<SemanticError>) {
    // Union shared fields must be unique among themselves, and a variant may
    // not redeclare a name the union already shares — both would make the
    // shared-field layout ambiguous.
    let StmtKind::Union(union) = &stmt.kind else {
        return;
    };
    let mut seen = FxHashSet::default();
    for field in &union.shared_fields {
        if !seen.insert(field.field.name.name) {
            errors.push(SemanticError::from_id(
                ISSUE_DUPLICATE_COMMUNE_FIELD,
                SemanticErrorKind::DefinitionDuplicate,
                field.field.name.span,
            ));
        }
    }
    for variant in &union.variants {
        for field in &variant.fields {
            if seen.contains(&field.name.name) {
                errors.push(SemanticError::from_id(
                    ISSUE_VARIANT_REDECLARES_COMMUNE,
                    SemanticErrorKind::DefinitionDuplicate,
                    field.name.span,
                ));
            }
        }
    }
}

/// Permit a genus's own marker and check the immediate non-genus/member lists handled here.
fn reject_misplaced_annotatio(stmt: &Stmt, interner: &Interner, errors: &mut Vec<SemanticError>) {
    if matches!(stmt.kind, StmtKind::Class(_)) {
        // Allowed on the genus itself; still reject on members below.
        reject_member_annotatio(stmt, interner, errors);
        return;
    }

    reject_annotatio_on_list(
        &stmt.annotations,
        stmt_placement_name(&stmt.kind),
        interner,
        errors,
    );

    if let StmtKind::Func(func) = &stmt.kind {
        reject_annotatio_on_list(
            &func.annotations,
            KeywordId::Functio.canonical_key(),
            interner,
            errors,
        );
    }
}

/// A genus may be a contract; its fields and methods may not themselves declare contracts.
fn reject_member_annotatio(stmt: &Stmt, interner: &Interner, errors: &mut Vec<SemanticError>) {
    let StmtKind::Class(class) = &stmt.kind else {
        return;
    };
    for member in &class.members {
        reject_annotatio_on_list(&member.annotations, "genus member", interner, errors);
        if let ClassMemberKind::Method(method) = &member.kind {
            reject_annotatio_on_list(&method.annotations, "genus method", interner, errors);
        }
    }
}

/// Attach a structured placement label to each forbidden marker in one annotation list.
fn reject_annotatio_on_list(
    annotations: &[Annotation],
    placement: &str,
    interner: &Interner,
    errors: &mut Vec<SemanticError>,
) {
    for annotation in annotations {
        if is_annotatio_family(annotation, interner) {
            errors.push(
                invalid_annotation(annotation.span, ISSUE_MISPLACED)
                    .with_arg("placement", placement),
            );
        }
    }
}

fn stmt_placement_name(kind: &StmtKind) -> &'static str {
    // Canonical placement names used as diagnostic args. They are fixed
    // Latin-English labels, not localized prose: tests match them.
    match kind {
        StmtKind::Func(_) => KeywordId::Functio.canonical_key(),
        StmtKind::Var(_) => "variable",
        StmtKind::Interface(_) => KeywordId::Implendum.canonical_key(),
        StmtKind::TypeAlias(_) => KeywordId::Typus.canonical_key(),
        StmtKind::Enum(_) => KeywordId::Ordo.canonical_key(),
        StmtKind::Union(_) => KeywordId::Discretio.canonical_key(),
        StmtKind::Import(_) => KeywordId::Importa.canonical_key(),
        StmtKind::Class(_) => KeywordId::Genus.canonical_key(),
        _ => "declaration",
    }
}

fn validate_stmt_applications(
    stmt: &Stmt,
    registry: &AnnotationContractRegistry,
    resolver: &Resolver,
    interner: &Interner,
    applications: &mut FxHashMap<(u32, u32), ResolvedContractApplication>,
    errors: &mut Vec<SemanticError>,
) {
    // Site kinds: functions (statement plus function-position annotations) are
    // `functio` sites; genus members split into methods (`functio`) and fields
    // (`field`); every other declaration is a site where no application is
    // legal at all, so anything found there fails closed.
    match &stmt.kind {
        StmtKind::Func(func) => {
            let annotations = stmt.annotations.iter().chain(func.annotations.iter());
            let mut context = AttachmentValidationContext {
                site: AnnotationAttachmentTarget::Function,
                site_allowed: true,
                registry,
                resolver,
                interner,
                applications,
                errors,
            };
            validate_attachment_site(annotations, &mut context);
        }
        StmtKind::Class(class) => {
            // Skip @ annotatio marker; other applications are invalid on genus in v1.
            for annotation in &stmt.annotations {
                if is_annotatio_family(annotation, interner) {
                    continue;
                }
                let mut context = AttachmentValidationContext {
                    site: AnnotationAttachmentTarget::Function,
                    site_allowed: false,
                    registry,
                    resolver,
                    interner,
                    applications,
                    errors,
                };
                try_validate_application(annotation, &mut context);
            }
            for member in &class.members {
                if let ClassMemberKind::Method(method) = &member.kind {
                    let annotations = member.annotations.iter().chain(method.annotations.iter());
                    let mut context = AttachmentValidationContext {
                        site: AnnotationAttachmentTarget::Function,
                        site_allowed: true,
                        registry,
                        resolver,
                        interner,
                        applications,
                        errors,
                    };
                    validate_attachment_site(annotations, &mut context);
                } else {
                    for annotation in &member.annotations {
                        let mut context = AttachmentValidationContext {
                            site: AnnotationAttachmentTarget::Field,
                            site_allowed: true,
                            registry,
                            resolver,
                            interner,
                            applications,
                            errors,
                        };
                        try_validate_application(annotation, &mut context);
                    }
                }
            }
        }
        _ => {
            for annotation in &stmt.annotations {
                let mut context = AttachmentValidationContext {
                    site: AnnotationAttachmentTarget::Function,
                    site_allowed: false,
                    registry,
                    resolver,
                    interner,
                    applications,
                    errors,
                };
                try_validate_application(annotation, &mut context);
            }
        }
    }
}

/// One declaration site's policy and shared outputs, borrowing the same unit's name tables.
/// `site_allowed` distinguishes a forbidden declaration from a mismatched allowed category.
struct AttachmentValidationContext<'a> {
    /// The site kind being validated right now.
    site: AnnotationAttachmentTarget,
    /// Whether any contract application is legal at this site at all;
    /// `false` marks positions where none is — a genus itself admits only its
    /// `@ annotatio` marker, and every other declaration admits none.
    site_allowed: bool,
    registry: &'a AnnotationContractRegistry,
    resolver: &'a Resolver,
    interner: &'a Interner,
    applications: &'a mut FxHashMap<(u32, u32), ResolvedContractApplication>,
    errors: &'a mut Vec<SemanticError>,
}

/// Apply one site's policy to annotations from both statement and function/method prefixes.
fn validate_attachment_site<'a>(
    annotations: impl Iterator<Item = &'a Annotation>,
    context: &mut AttachmentValidationContext<'_>,
) {
    for annotation in annotations {
        try_validate_application(annotation, context);
    }
}

/// Dispatch generic user syntax versus compiler families; record only fully accepted payloads.
/// Statement-form contracts use an empty payload here; their raw argument tokens are not examined.
fn try_validate_application(
    annotation: &Annotation,
    context: &mut AttachmentValidationContext<'_>,
) {
    if crate::evm_contract::is_contract_annotation(annotation, context.interner) {
        // The compiler owns this family. Its class attachment and environment
        // payload are validated separately from user-defined schemas.
        return;
    }
    let AnnotationKind::Braced(braced) = &annotation.kind else {
        // Bare `@ Contract` without braces: allow only when registered and all
        // fields optional. Unknown bare names fail closed (never a silent pass)
        // unless they name a compiler-owned family.
        if let AnnotationKind::Statement(stmt) = &annotation.kind {
            if let Some(contract) = context.registry.lookup_name(stmt.name.name) {
                if !context.site_allowed || contract.target != context.site {
                    context
                        .errors
                        .push(invalid_attachment_error(annotation.span, contract));
                    return;
                }
                if let Some(resolved) = validate_payload(
                    contract,
                    &[],
                    annotation.span,
                    context.interner,
                    context.errors,
                ) {
                    context
                        .applications
                        .insert(application_key(annotation.span), resolved);
                }
            } else {
                let family_name = context.interner.resolve(stmt.name.name);
                if !is_compiler_owned_family(family_name) {
                    let issue = if genus_is_non_contract(
                        context.resolver,
                        context.registry,
                        stmt.name.name,
                    ) {
                        ISSUE_NOT_A_CONTRACT
                    } else {
                        ISSUE_UNKNOWN_CONTRACT
                    };
                    context.errors.push(
                        invalid_annotation(annotation.span, issue).with_arg("name", family_name),
                    );
                }
            }
        }
        // Structured compiler-owned kinds (Cli, Optio, Futura, …) are their own
        // `AnnotationKind` variants and pass through unvalidated.
        return;
    };

    let family_name = context.interner.resolve(braced.name.name);
    if is_compiler_owned_family(family_name) {
        return;
    }

    let Some(contract) = context.registry.lookup_name(braced.name.name) else {
        let issue = if genus_is_non_contract(context.resolver, context.registry, braced.name.name) {
            ISSUE_NOT_A_CONTRACT
        } else {
            ISSUE_UNKNOWN_CONTRACT
        };
        context
            .errors
            .push(invalid_annotation(annotation.span, issue).with_arg("name", family_name));
        return;
    };

    if !context.site_allowed || contract.target != context.site {
        context
            .errors
            .push(invalid_attachment_error(annotation.span, contract));
        return;
    }

    if let Some(resolved) = validate_payload(
        contract,
        &braced.fields,
        annotation.span,
        context.interner,
        context.errors,
    ) {
        context
            .applications
            .insert(application_key(annotation.span), resolved);
    }
}

/// Report the schema's required category without claiming the actual site supports applications.
fn invalid_attachment_error(span: Span, contract: &AnnotationContract) -> SemanticError {
    invalid_annotation(span, ISSUE_INVALID_ATTACHMENT)
        .with_arg("expected", contract.target.as_str())
}

fn is_compiler_owned_family(name: &str) -> bool {
    // The families the compiler itself consumes. Applications naming them are
    // not user contracts: they pass through here unvalidated, and their own
    // modules (CLI, kernel, visibility, shader stages, …) own their checks.
    // The price is drift: a new compiler family must be added here or its
    // applications fail closed as unknown contracts — the safe direction.
    AnnotationFamily::from_canonical_name(name).is_some()
        || BuiltinTypeHead::from_canonical_name(name)
            == Some(BuiltinTypeHead::Collection(CollectionKind::Ledger))
        || matches!(
            name,
            // Formatting metadata families (non-keyword directives).
            "latitudo"
                | "indentum"
                | "ordinatio"
                | "separaGroups"
                | "bracchiae"
                | "methodiSeparatio"
        )
}

fn validate_payload(
    contract: &AnnotationContract,
    fields: &[AnnotationField],
    span: Span,
    interner: &Interner,
    errors: &mut Vec<SemanticError>,
) -> Option<ResolvedContractApplication> {
    // Two sweeps so one application reports every problem it has: first every
    // provided field (duplicates, unknown names, value types), then every
    // schema field for required-but-missing. An application resolves only
    // when both sweeps are clean; a partial resolution is never emitted.
    let mut resolved_fields = Vec::new();
    let mut seen = FxHashMap::default();
    let mut ok = true;

    for field in fields {
        let field_name = field.name.name;
        if seen.insert(field_name, field.span).is_some() {
            errors.push(
                invalid_annotation(field.span, ISSUE_DUPLICATE_FIELD)
                    .with_arg("field", interner.resolve(field_name)),
            );
            ok = false;
            continue;
        }

        let Some(schema_field) = contract.fields.iter().find(|f| f.name == field_name) else {
            errors.push(
                invalid_annotation(field.span, ISSUE_UNKNOWN_FIELD)
                    .with_arg("field", interner.resolve(field_name))
                    .with_arg("contract", interner.resolve(contract.name)),
            );
            ok = false;
            continue;
        };

        match payload_value(&field.value, schema_field, interner) {
            Ok(value) => resolved_fields.push(ResolvedContractField {
                name: field_name,
                value,
                span: field.span,
            }),
            Err(issue) => {
                errors.push(
                    invalid_annotation(field.span, issue)
                        .with_arg("field", interner.resolve(field_name))
                        .with_arg("expected", schema_field.ty.as_str()),
                );
                ok = false;
            }
        }
    }

    for schema_field in &contract.fields {
        if schema_field.optional || seen.contains_key(&schema_field.name) {
            continue;
        }
        errors.push(
            invalid_annotation(span, ISSUE_MISSING_FIELD)
                .with_arg("field", interner.resolve(schema_field.name))
                .with_arg("contract", interner.resolve(contract.name)),
        );
        ok = false;
    }

    if !ok {
        return None;
    }

    Some(ResolvedContractApplication {
        contract_id: contract.def_id,
        family: contract.name,
        fields: resolved_fields,
        span,
    })
}

/// Admit only supported AST literals matching this field, or explicit nil for an optional field.
/// Expressions are not folded: unary signs, arithmetic, type-valued payloads and coercions fail.
fn payload_value(
    value: &AnnotationFieldValue,
    schema: &AnnotationContractField,
    interner: &Interner,
) -> Result<ContractPayloadValue, DiagnosticId> {
    match value {
        AnnotationFieldValue::Type(_) => Err(ISSUE_INVALID_PAYLOAD),
        AnnotationFieldValue::Expr(expr) => match &expr.kind {
            ExprKind::Literal(Literal::String(sym)) if schema.ty == ContractFieldType::Text => {
                Ok(ContractPayloadValue::String(*sym))
            }
            ExprKind::Literal(Literal::Int(n) | Literal::IntText { value: n, .. })
                if schema.ty == ContractFieldType::Int =>
            {
                // Annotation contract integer payloads keep a checked signed
                // contract; out-of-range u64 magnitudes are invalid payloads,
                // never wrapped.
                match i64::try_from(*n) {
                    Ok(n) => Ok(ContractPayloadValue::Int(n)),
                    Err(_) => Err(ISSUE_INVALID_PAYLOAD),
                }
            }
            ExprKind::Literal(Literal::FloatText { value: n, .. })
                if schema.ty == ContractFieldType::Float =>
            {
                Ok(ContractPayloadValue::Float(*n))
            }
            ExprKind::Literal(Literal::Bool(b)) if schema.ty == ContractFieldType::Bool => {
                Ok(ContractPayloadValue::Bool(*b))
            }
            ExprKind::Literal(Literal::Nil) if schema.optional => Ok(ContractPayloadValue::Nil),
            ExprKind::KeywordLiteral(keyword) => match &keyword.literal {
                // Value-literal keywords (`verum`/`falsum`, `nihil`, …)
                // follow the plain-literal checks: only their boolean and
                // `nihil` spellings admit, and only for matching schemas.
                Literal::Bool(b) if schema.ty == ContractFieldType::Bool => {
                    Ok(ContractPayloadValue::Bool(*b))
                }
                Literal::Nil if schema.optional => Ok(ContractPayloadValue::Nil),
                _ => Err(ISSUE_INVALID_PAYLOAD),
            },
            ExprKind::Ident(ident) if schema.ty == ContractFieldType::Bool => {
                // Bare `verum`/`falsum` identifiers denote booleans even
                // though they are identifiers, not literal tokens.
                match KeywordId::from_canonical_key(interner.resolve(ident.name)) {
                    Some(KeywordId::Verum) => Ok(ContractPayloadValue::Bool(true)),
                    Some(KeywordId::Falsum) => Ok(ContractPayloadValue::Bool(false)),
                    _ => Err(ISSUE_INVALID_PAYLOAD),
                }
            }
            _ => Err(ISSUE_INVALID_PAYLOAD),
        },
    }
}

/// Distinguish an ordinary genus name from an unknown contract name for diagnostics.
///
/// Supply the same resolver, registry and interner-local `name` used for application checking.
/// Returns false for any registered name, an unresolved name, or a resolved non-struct symbol;
/// true means the resolver currently classifies the unregistered name as `SymbolKind::Struct`.
/// This predicate does not register a schema, validate payloads or emit a diagnostic.
pub fn genus_is_non_contract(
    resolver: &Resolver,
    registry: &AnnotationContractRegistry,
    name: Symbol,
) -> bool {
    if registry.contains_name(name) {
        return false;
    }
    resolver
        .lookup(name)
        .and_then(|def_id| resolver.get_symbol(def_id))
        .is_some_and(|sym| sym.kind == SymbolKind::Struct)
}
