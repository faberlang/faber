//! Binding lookup, diagnostic construction, and literal typing for HIR typechecking.
//!
//! `collect.rs` and imported metadata populate declaration tables; expression,
//! call, and store checking use the probes here. All `DefId`s, `TypeId`s, and
//! symbols must belong to the current HIR/resolver, type arena, and interner.
//! Type reads generally resolve checker substitutions and aliases; predicates
//! differ deliberately in whether they also peel access markers or options.
//!
//! Scope insertion/pop maintains `binding_shadow` as the nearest-binding index.
//! Type constructors return arena-local identities; compound constructors and
//! applied-field projection may intern new entries. Resolution may compress
//! substitutions even through shared checker references. Lookup misses return
//! `None` without diagnosing; dedicated diagnostic helpers append structured
//! errors, leaving callers responsible for recovery and eventual rejection.
//! A field type or method signature proves only that metadata was found, not
//! that access is permitted, a call is valid, or the target supports it.
//!
//! Literal typing validates payloads, uses available expected types, and returns
//! either a semantic type or the error type. JSON map/ledger failures instead
//! fall back to `json`; later assignment checking decides compatibility. Without
//! an interner, ASCII/octet validation and duplicate-key checks are skipped.
//! There is no I/O. Invalid arena IDs can panic through table indexing; these
//! helpers assume coherent lowered input rather than validating foreign IDs.
//!
//! Ordinary struct/interface extraction does not unwrap options: optional and
//! non-null access must normalize receivers in `access.rs` or `call.rs` first.
//! Enum extraction and union expansion have different, documented option rules.
//! `member_privacy.rs` owns visibility; `json_genus.rs` validates JSON declarations
//! separately from the literal checks here. `infer.rs` owns substitution, and
//! `finalize.rs` writes solved types back to HIR.

#[allow(clippy::wildcard_imports)]
// parent module provides shared imports for typechecking
use super::*;

// Structured issue slugs shared by literal validation and diagnostic presentation.

impl TypeChecker<'_> {
    /// Append a structured error identified by a central [`radix_diagnostics::DiagnosticId`].
    ///
    /// Does not stop checking or render localized text.
    pub fn error_id(
        &mut self,
        kind: SemanticErrorKind,
        id: radix_diagnostics::DiagnosticId,
        span: radix_lexer::Span,
    ) {
        self.error_id_with_args(kind, id, span, &[]);
    }

    /// Append a structured error with owned, named presentation arguments.
    ///
    /// `args` may be empty. Argument names must match the selected diagnostic's
    /// message contract; this helper does not validate names or localize values.
    pub fn error_id_with_args(
        &mut self,
        kind: SemanticErrorKind,
        id: radix_diagnostics::DiagnosticId,
        span: radix_lexer::Span,
        args: &[(&'static str, String)],
    ) {
        let mut error = SemanticError::from_id(id, kind, span);
        for (name, value) in args {
            error = error.with_arg(name, value);
        }
        self.errors.push(error);
    }

    /// Append a mode-mismatch error for an illegal own-binding initializer.
    ///
    /// Attaches the compiler's `copy` suggestion; the caller establishes that
    /// explicit copying is the relevant remedy before choosing this helper.
    pub fn reject_own_bind(
        &mut self,
        id: radix_diagnostics::DiagnosticId,
        span: radix_lexer::Span,
    ) {
        self.errors.push(
            SemanticError::from_id(id, SemanticErrorKind::ModeMismatch, span)
                .with_arg("suggestion", crate::SUGGESTION_COPY),
        );
    }

    /// Append an operand-types error for `id`; the caller handles recovery.
    pub fn invalid_operand_types(
        &mut self,
        id: radix_diagnostics::DiagnosticId,
        span: radix_lexer::Span,
    ) {
        self.error_id(SemanticErrorKind::OperandTypesInvalid, id, span);
    }

    /// Record a runtime type use and reject compiler-only tensor policy markers in it.
    ///
    /// Checks the resolved type recursively through the type table's containment
    /// query, appending a type-mismatch error if a marker occurs. Generic policy
    /// use tracking runs even when no error is found. Explicit intrinsic type
    /// arguments are validated separately, since they need not be runtime values.
    pub fn reject_tensor_edge_policy_value_type(&mut self, ty: TypeId, span: radix_lexer::Span) {
        self.record_tensor_edge_policy_runtime_type_use(ty);
        if self
            .types
            .contains_tensor_edge_policy(self.resolve_inferred_type(ty))
        {
            self.error_id(
                SemanticErrorKind::TypeMismatch,
                radix_diagnostics::DiagnosticId::TensorEdgePolicyMarkerNotRuntimeValue,
                span,
            );
        }
    }

    /// Append an operand-types error with named arguments, allowing an empty slice.
    pub fn invalid_operand_types_with_args(
        &mut self,
        id: radix_diagnostics::DiagnosticId,
        span: radix_lexer::Span,
        args: &[(&'static str, String)],
    ) {
        self.error_id_with_args(SemanticErrorKind::OperandTypesInvalid, id, span, args);
    }

    /// Append a missing-member error; no member lookup is performed here.
    pub fn undefined_member(
        &mut self,
        id: radix_diagnostics::DiagnosticId,
        span: radix_lexer::Span,
    ) {
        self.error_id(SemanticErrorKind::MemberUndefined, id, span);
    }

    /// Append a missing-member error with caller-supplied details; empty arguments are allowed.
    pub fn undefined_member_with_args(
        &mut self,
        id: radix_diagnostics::DiagnosticId,
        span: radix_lexer::Span,
        args: &[(&'static str, String)],
    ) {
        self.error_id_with_args(SemanticErrorKind::MemberUndefined, id, span, args);
    }

    /// Append an availability refusal naming the method or declaration.
    ///
    /// `reason == None` omits the reason argument, while `Some("")` retains an
    /// empty one. The caller has already selected the matching availability row.
    pub fn unavailable_declaration(
        &mut self,
        id: radix_diagnostics::DiagnosticId,
        span: radix_lexer::Span,
        method: impl Into<String>,
        reason: Option<String>,
    ) {
        let mut error = SemanticError::from_id(id, SemanticErrorKind::UnavailableDeclaration, span)
            .with_arg("method", method);
        if let Some(reason) = reason {
            error = error.with_arg("reason", reason);
        }
        self.errors.push(error);
    }

    /// Append an immutable-assignment error at the attempted store.
    pub fn immutable_assignment(
        &mut self,
        id: radix_diagnostics::DiagnosticId,
        span: radix_lexer::Span,
    ) {
        self.error_id(SemanticErrorKind::ImmutableAssignment, id, span);
    }

    /// Append an immutable-assignment error with named details, or none for an empty slice.
    pub fn immutable_assignment_with_args(
        &mut self,
        id: radix_diagnostics::DiagnosticId,
        span: radix_lexer::Span,
        args: &[(&'static str, String)],
    ) {
        self.error_id_with_args(SemanticErrorKind::ImmutableAssignment, id, span, args);
    }

    /// Append a missing-annotation error; inference and recovery remain with the caller.
    pub fn missing_type_annotation(
        &mut self,
        id: radix_diagnostics::DiagnosticId,
        span: radix_lexer::Span,
    ) {
        self.error_id(SemanticErrorKind::TypeAnnotationAbsent, id, span);
    }

    /// Append a conversion-invalid error without choosing a recovery type.
    pub fn invalid_conversion(
        &mut self,
        id: radix_diagnostics::DiagnosticId,
        span: radix_lexer::Span,
    ) {
        self.error_id(SemanticErrorKind::ConversionInvalid, id, span);
    }

    /// Append a conversion-invalid error with static named values; an empty slice is valid.
    pub fn invalid_conversion_with_args(
        &mut self,
        id: radix_diagnostics::DiagnosticId,
        span: radix_lexer::Span,
        args: &[(&'static str, &'static str)],
    ) {
        let mut error = SemanticError::from_id(id, SemanticErrorKind::ConversionInvalid, span);
        for (name, value) in args {
            error = error.with_arg(name, *value);
        }
        self.errors.push(error);
    }

    /// Append a non-callable error without rechecking the callee or its arguments.
    pub fn not_callable(&mut self, id: radix_diagnostics::DiagnosticId, span: radix_lexer::Span) {
        self.error_id(SemanticErrorKind::NonCallable, id, span);
    }

    /// Append an arity-mismatch error without supplying expected/actual counts.
    pub fn wrong_arity(&mut self, id: radix_diagnostics::DiagnosticId, span: radix_lexer::Span) {
        self.error_id(SemanticErrorKind::ArityMismatch, id, span);
    }

    /// Append an arity-mismatch error carrying one named presentation value.
    ///
    /// `name` identifies the diagnostic's expected argument, not a source identifier.
    pub fn wrong_arity_with_arg(
        &mut self,
        id: radix_diagnostics::DiagnosticId,
        span: radix_lexer::Span,
        name: &'static str,
        value: impl Into<String>,
    ) {
        self.errors.push(
            SemanticError::from_id(id, SemanticErrorKind::ArityMismatch, span)
                .with_arg(name, value),
        );
    }

    /// Copy the current binding information for a resolved definition.
    ///
    /// Reads the nearest-binding index, including active flow refinements.
    /// `None` means no visible local binding; it does not imply that the ID is
    /// absent from the resolver's declaration tables.
    pub fn lookup_binding(&self, def_id: DefId) -> Option<BindingInfo> {
        self.scopes.lookup(&def_id)
    }

    /// Whether a name denotes a module namespace, directly or through a local
    /// initialized from one. Namespace paths have an `ignotum` value type, so
    /// callers must use this identity check before treating them dynamically.
    /// Returns false for IDs absent from both alias tracking and module symbols;
    /// no lexical binding or spelling comparison is performed.
    pub fn is_namespace_binding(&self, def_id: DefId) -> bool {
        self.imports.namespace_aliases.contains(&def_id)
            || self
                .resolver
                .get_symbol(def_id)
                .is_some_and(|symbol| symbol.kind == crate::SymbolKind::Module)
    }

    /// Record or replace a parameter/local spelling for later diagnostics.
    ///
    /// The symbol must belong to this checker's interner. This map is not scoped
    /// or cleared by `pop_scope`; lowered binding IDs distinguish declarations.
    pub fn record_binding_name(&mut self, def_id: DefId, name: Symbol) {
        self.binding_names.insert(def_id, name);
    }

    /// Install a nonmutable binding with no proven single-scalar text property.
    ///
    /// Delegates to `insert_binding_with_scalar`; with no active scope it does
    /// nothing. `ty` must be an identity in this checker's type arena.
    pub fn insert_binding(&mut self, def_id: DefId, ty: TypeId) {
        self.insert_binding_with_scalar(def_id, ty, false, false);
    }

    /// Install binding facts in the innermost scope and nearest-binding index.
    ///
    /// `scalar_text` records a proven one-scalar text/ASCII value; `mutable`
    /// records permission to mutate the binding. An existing entry for this ID
    /// in the same scope is replaced. Without an active scope, nothing is added;
    /// callers must push a scope before introducing names. Inserting an existing
    /// outer ID creates a scoped override, used for flow refinement; `pop_scope`
    /// restores the outer facts. Diagnostic names and range facts are separate.
    pub fn insert_binding_with_scalar(
        &mut self,
        def_id: DefId,
        ty: TypeId,
        scalar_text: bool,
        mutable: bool,
    ) {
        self.scopes.insert(
            def_id,
            BindingInfo {
                ty,
                scalar_text,
                mutable,
            },
        );
    }

    /// Whether a bare path names a currently visible mutable binding.
    ///
    /// Returns false for missing bindings and every non-path form, including
    /// field/index projections and non-null assertions; it is not a full place check.
    pub fn path_binding_is_mutable(&self, receiver: &HirExpression) -> bool {
        let HirExpressionKind::Path(def_id) = &receiver.kind else {
            return false;
        };
        self.lookup_binding(*def_id)
            .is_some_and(|binding| binding.mutable)
    }

    /// Push an empty lexical scope without disturbing currently visible bindings.
    ///
    /// Pair with `pop_scope` after checking block, branch, loop, or pattern locals.
    pub fn push_scope(&mut self) {
        self.scopes.push_scope();
    }

    /// Pop a lexical scope and restore each affected ID's nearest outer binding.
    ///
    /// IDs absent from outer scopes are removed from `binding_shadow`. An empty
    /// scope stack is a no-op. This does not clear names, namespace aliases, or
    /// range facts; their owners manage those lifetimes separately.
    pub fn pop_scope(&mut self) {
        self.scopes.pop_scope();
    }

    /// Whether the type belongs to either integer or floating operator categories.
    ///
    /// Uses the predicates below, including their alias/inference resolution and
    /// access-marker peeling. This is a category test, not operator-specific admission.
    pub fn is_numeric(&self, ty: TypeId) -> bool {
        self.is_integer(ty) || self.is_float(ty) || self.is_decimal_param_type(ty)
    }

    /// Recognize integer carriers after resolving aliases/inference and peeling access markers.
    ///
    /// Includes sized `numerus`, policy words, both ranged integer forms, and active
    /// `signed I` / `unsigned U` parameters; does not distinguish decimal widths from
    /// other sized numerics. Raw bits are excluded.
    pub fn is_integer(&self, ty: TypeId) -> bool {
        let (_, payload) = self
            .types
            .peel_access_marker(self.resolve_inferred_type(ty));
        matches!(
            self.types.get(payload),
            Type::Primitive(Primitive::Int | Primitive::Signed | Primitive::Unsigned)
                | Type::SizedNumeric(Primitive::Int, _)
                | Type::ModularWord(_)
                | Type::SaturatingWord(_)
                | Type::RangedInt { .. }
                | Type::WitnessRangedInt { .. }
        ) || self.is_integer_param_type(payload)
    }

    /// Recognize carriers admitted as a range step: whole-number integer carriers.
    ///
    /// Like `is_integer`, but excludes decimal-width sized numerics (`d64` and every
    /// other `is_decimal` width), whose `Int` storage carries a scale and can hold a
    /// fraction; a range stride is a whole number. Policy words, ranged integers, and
    /// active `signed I` / `unsigned U` parameters remain admitted. Raw bits stay out.
    pub(super) fn is_integer_step_carrier(&self, ty: TypeId) -> bool {
        let (_, payload) = self
            .types
            .peel_access_marker(self.resolve_inferred_type(ty));
        !matches!(
            self.types.get(payload),
            Type::SizedNumeric(Primitive::Int, width) if width.is_decimal()
        ) && self.is_integer(payload)
    }

    /// Numeric family of an active rigid generic parameter named `symbol`, if it has one.
    pub(super) fn numeric_param_family(
        &self,
        symbol: Symbol,
    ) -> Option<radix_syntax::NumericParamKind> {
        self.fn_scope.generics.numeric_params.get(&symbol).copied()
    }

    /// Whether `symbol` names an active rigid `float F` parameter.
    pub(super) fn is_float_param_symbol(&self, symbol: Symbol) -> bool {
        self.numeric_param_family(symbol) == Some(radix_syntax::NumericParamKind::Float)
    }

    /// Whether `symbol` names an active rigid `decimal D` parameter.
    pub(super) fn is_decimal_param_symbol(&self, symbol: Symbol) -> bool {
        self.numeric_param_family(symbol) == Some(radix_syntax::NumericParamKind::Decimal)
    }

    /// Recognize `decimal D` parameters through aliases and access markers.
    pub(super) fn is_decimal_param_type(&self, ty: TypeId) -> bool {
        let (_, mut payload) = self
            .types
            .peel_access_marker(self.resolve_inferred_type(ty));
        while let Type::Alias(_, inner) = self.types.get(payload) {
            payload = *inner;
        }
        matches!(
            self.types.get(payload),
            Type::Param(sym) if self.is_decimal_param_symbol(*sym)
        )
    }

    /// Whether `symbol` names an active rigid `signed I` or `unsigned U` parameter.
    pub(super) fn is_integer_param_symbol(&self, symbol: Symbol) -> bool {
        matches!(
            self.numeric_param_family(symbol),
            Some(radix_syntax::NumericParamKind::Signed | radix_syntax::NumericParamKind::Unsigned)
        )
    }

    /// Recognize `signed I` / `unsigned U` parameters through aliases and access markers.
    pub(super) fn is_integer_param_type(&self, ty: TypeId) -> bool {
        let (_, mut payload) = self
            .types
            .peel_access_marker(self.resolve_inferred_type(ty));
        while let Type::Alias(_, inner) = self.types.get(payload) {
            payload = *inner;
        }
        matches!(
            self.types.get(payload),
            Type::Param(sym) if self.is_integer_param_symbol(*sym)
        )
    }

    /// Whether `ty` is an admitted integer index scalar, including an active `signed I` /
    /// `unsigned U` parameter (each instance's width is then judged as a concrete index).
    pub(super) fn is_index_scalar(&self, ty: TypeId) -> bool {
        crate::numeric_width::is_integer_index_scalar(self.types, ty)
            || self.is_integer_param_type(ty)
    }

    /// Whether `ty` is an unsigned integer carrier that the `i64` index gate
    /// excludes: bare `unsigned` (defaulting to `u64`), its symbolic-width
    /// form, or a sized unsigned integer no wider than 64 bits. This never
    /// admits an ordinary unsigned value as an index scalar; callers use it
    /// only for bindings already declared as size witnesses (`let size`),
    /// whose dimension identity lowering establishes independently of the
    /// source carrier. Aliases and access markers are peeled.
    pub(super) fn is_unsigned_integer_carrier(&self, ty: TypeId) -> bool {
        let (_, mut payload) = self
            .types
            .peel_access_marker(self.resolve_inferred_type(ty));
        while let Type::Alias(_, inner) = self.types.get(payload) {
            payload = *inner;
        }
        match self.types.get(payload) {
            Type::Primitive(Primitive::Unsigned) | Type::SymbolicUnsigned { .. } => true,
            Type::SizedNumeric(_, width) => {
                width.is_unsigned_int() && !width.is_wide_int() && !width.is_unbounded()
            }
            _ => false,
        }
    }

    /// Whether `def_id` is a declared size witness whose scalar carrier is an
    /// unsigned integer excluded by the `i64` index gate. Size witnesses are
    /// admitted at shape boundaries on the strength of their declaration;
    /// ordinary bare-`unsigned` bindings are not.
    pub(super) fn is_unsigned_size_witness(&self, def_id: DefId, ty: TypeId) -> bool {
        self.size_witness_locals.contains(&def_id) && self.is_unsigned_integer_carrier(ty)
    }

    /// Recognize an `unsigned U` parameter through aliases and access markers.
    pub(super) fn is_unsigned_param_type(&self, ty: TypeId) -> bool {
        let (_, mut payload) = self
            .types
            .peel_access_marker(self.resolve_inferred_type(ty));
        while let Type::Alias(_, inner) = self.types.get(payload) {
            payload = *inner;
        }
        matches!(
            self.types.get(payload),
            Type::Param(sym)
                if self.numeric_param_family(*sym) == Some(radix_syntax::NumericParamKind::Unsigned)
        )
    }

    /// Recognize `float`-constrained generic type parameters through aliases and access markers.
    pub(super) fn is_float_param_type(&self, ty: TypeId) -> bool {
        let (_, mut payload) = self
            .types
            .peel_access_marker(self.resolve_inferred_type(ty));
        while let Type::Alias(_, inner) = self.types.get(payload) {
            payload = *inner;
        }
        matches!(
            self.types.get(payload),
            Type::Param(sym) if self.is_float_param_symbol(*sym)
        )
    }

    /// Whether `def_id` names an active `space S` witness parameter in scope.
    pub(super) fn is_space_param_def(&self, def_id: DefId) -> bool {
        self.fn_scope.generics.space_params.contains(&def_id)
    }

    /// Whether `symbol` names an active `point P` type parameter in scope.
    pub(super) fn is_point_param_symbol(&self, symbol: Symbol) -> bool {
        self.fn_scope.generics.point_params.contains(&symbol)
    }

    /// Recognize `point P` generic type parameters through aliases and access markers.
    pub(super) fn is_point_param_type(&self, ty: TypeId) -> bool {
        let (_, mut payload) = self
            .types
            .peel_access_marker(self.resolve_inferred_type(ty));
        while let Type::Alias(_, inner) = self.types.get(payload) {
            payload = *inner;
        }
        matches!(
            self.types.get(payload),
            Type::Param(sym) if self.is_point_param_symbol(*sym)
        )
    }

    /// Whether `ty` resolves (through aliases and access markers) to a concrete point
    /// type or an active `point P` parameter.
    pub(super) fn is_point_witness_type(&self, ty: TypeId) -> bool {
        let (_, mut payload) = self
            .types
            .peel_access_marker(self.resolve_inferred_type(ty));
        let mut seen = FxHashSet::default();
        while seen.insert(payload) {
            match self.types.get(payload) {
                Type::Alias(_, inner) => payload = *inner,
                _ => break,
            }
        }
        matches!(self.types.get(payload), Type::Point(_)) || self.is_point_param_type(payload)
    }

    /// Whether `ty` is an admitted numeric element for tensor, vector, or matrix positions.
    pub(super) fn is_tensor_numeric_element(&self, ty: TypeId) -> bool {
        crate::numeric_width::is_tensor_numeric_element(self.types, ty)
            || self.is_float_param_type(ty)
    }

    /// Whether `ty` is an admitted float element for tensor, vector, or matrix math positions.
    pub(super) fn is_tensor_float_element(&self, ty: TypeId) -> bool {
        crate::numeric_width::is_tensor_float_element(self.types, ty)
            || self.is_float_param_type(ty)
    }

    /// Recognize bare/sized `fractus`, policy floats, and `float`-constrained type parameters
    /// through aliases and access markers.
    ///
    /// Optional wrappers are not peeled; this does not assert a finite runtime value.
    pub fn is_float(&self, ty: TypeId) -> bool {
        let (_, payload) = self
            .types
            .peel_access_marker(self.resolve_inferred_type(ty));
        matches!(
            self.types.get(payload),
            Type::Primitive(Primitive::Float)
                | Type::SizedNumeric(Primitive::Float, _)
                | Type::PolicyFloat(_, _)
                | Type::RangedFloat { .. }
        ) || self.is_float_param_type(payload)
    }

    /// Recognize unbounded `textus` through aliases, inference, and access markers.
    ///
    /// Bounded text, ASCII, and optional text return false.
    pub fn is_text(&self, ty: TypeId) -> bool {
        let (_, payload) = self
            .types
            .peel_access_marker(self.resolve_inferred_type(ty));
        matches!(self.types.get(payload), Type::Primitive(Primitive::String))
    }

    /// Recognize bounded or unbounded text/ASCII carriers through aliases and access markers.
    ///
    /// `littera` and optional carriers are outside this cord category.
    pub fn is_cord_text(&self, ty: TypeId) -> bool {
        if self.is_bounded_cord(ty) {
            return true;
        }
        let (_, payload) = self
            .types
            .peel_access_marker(self.resolve_inferred_type(ty));
        matches!(
            self.types.get(payload),
            Type::Primitive(Primitive::String | Primitive::Ascii)
        )
    }

    /// Recognize bounded text or ASCII after alias/inference and access-marker peeling.
    ///
    /// Does not resolve the capacity or prove that it is a concrete literal.
    pub fn is_bounded_cord(&self, ty: TypeId) -> bool {
        let (_, payload) = self
            .types
            .peel_access_marker(self.resolve_inferred_type(ty));
        matches!(
            self.types.get(payload),
            Type::BoundedString { .. } | Type::BoundedAscii { .. }
        )
    }

    /// Recognize bounded Unicode text through aliases, inference, and access markers.
    pub fn is_bounded_text(&self, ty: TypeId) -> bool {
        let (_, payload) = self
            .types
            .peel_access_marker(self.resolve_inferred_type(ty));
        matches!(self.types.get(payload), Type::BoundedString { .. })
    }

    /// Recognize bounded ASCII through aliases, inference, and access markers.
    pub fn is_bounded_ascii(&self, ty: TypeId) -> bool {
        let (_, payload) = self
            .types
            .peel_access_marker(self.resolve_inferred_type(ty));
        matches!(self.types.get(payload), Type::BoundedAscii { .. })
    }

    /// Recognize `bivalens` through aliases, inference, and access markers, but not options.
    pub fn is_bool(&self, ty: TypeId) -> bool {
        let (_, payload) = self
            .types
            .peel_access_marker(self.resolve_inferred_type(ty));
        matches!(self.types.get(payload), Type::Primitive(Primitive::Bool))
    }

    /// Recognize bare or precision-sized instants after alias/inference resolution.
    ///
    /// Unlike the cord/numeric predicates, this does not peel access markers.
    pub fn is_instans(&self, ty: TypeId) -> bool {
        matches!(
            self.types.get(self.resolve_inferred_type(ty)),
            Type::Primitive(Primitive::Instant) | Type::SizedInstant(_)
        )
    }

    /// Return this arena's existing `numerus` identity for the default integer family.
    pub fn number_type(&mut self) -> TypeId {
        self.types.primitive(Primitive::Int)
    }

    /// Return this arena's existing `fractus` identity for the default floating family.
    pub fn float_type(&mut self) -> TypeId {
        self.types.primitive(Primitive::Float)
    }

    /// Return this arena's existing `textus` identity for unbounded Unicode text.
    pub fn text_type(&mut self) -> TypeId {
        self.types.primitive(Primitive::String)
    }

    /// Return this arena's existing `ascii` identity for unbounded ASCII text.
    pub fn ascii_type(&mut self) -> TypeId {
        self.types.primitive(Primitive::Ascii)
    }

    /// Intern and return `ascii[1]` for a one-byte ASCII value.
    ///
    /// Also interns its literal capacity in the index arena.
    pub fn ascii_one_type(&mut self) -> TypeId {
        let capacity = self.types.intern_index(IndexExpr::Literal(1));
        self.types.bounded_ascii(capacity)
    }

    /// Intern and return `string[1]` (`textus[1]`) for a single-scalar string value.
    ///
    /// Also interns its literal capacity in the index arena.
    pub fn string_one_type(&mut self) -> TypeId {
        let capacity = self.types.intern_index(IndexExpr::Literal(1));
        self.types.bounded_textus(capacity)
    }

    /// Intern and return the byte-list carrier `lista<b8>` for octet literals.
    ///
    /// Uses the type table's unmarked byte width rather than recording an authored
    /// raw-bits type use. The returned ID is not a separate octet primitive.
    pub fn bytes_type(&mut self) -> TypeId {
        self.types.octeti_list()
    }

    /// Return this arena's existing `json` identity for the structured JSON value carrier.
    pub fn json_type(&mut self) -> TypeId {
        self.types.primitive(Primitive::Json)
    }

    /// Recognize `textus[1]` (`string[1]`) after alias/inference resolution.
    pub fn is_string_one(&self, ty: TypeId) -> bool {
        matches!(
            self.types.get(self.resolve_inferred_type(ty)),
            Type::BoundedString { capacity }
                if matches!(self.types.get_index(*capacity), IndexExpr::Literal(1))
        )
    }

    /// Recognize bare unbounded ASCII through aliases/inference and access markers.
    pub fn is_ascii(&self, ty: TypeId) -> bool {
        let (_, payload) = self
            .types
            .peel_access_marker(self.resolve_inferred_type(ty));
        matches!(self.types.get(payload), Type::Primitive(Primitive::Ascii))
    }

    /// Return this arena's existing `bivalens` identity for Boolean values.
    pub fn bool_type(&mut self) -> TypeId {
        self.types.primitive(Primitive::Bool)
    }

    /// Return this arena's existing `regex` identity for a regular-expression value.
    pub fn regex_type(&mut self) -> TypeId {
        self.types.primitive(Primitive::Regex)
    }

    /// Return this arena's existing `nihil` identity for the null literal, not statement unit.
    pub fn nil_type(&mut self) -> TypeId {
        self.types.primitive(Primitive::None)
    }

    /// Return this arena's existing `vacuum` identity for statement/unit results.
    ///
    /// Unlike `nihil`, this denotes no value rather than a null value.
    pub fn vacuum_type(&mut self) -> TypeId {
        self.types.primitive(Primitive::Void)
    }

    /// Look up a method contract for a struct or interface receiver.
    ///
    /// Receiver type wrappers are normalized by `*_def_from_type`; this lookup
    /// returns only declared contracts. Fallback collection methods and `ignotum`
    /// escape behavior are handled by call checking. Returns an owned signature,
    /// or `None` for unsupported receivers or missing declaration metadata; no
    /// visibility/availability checks or generic substitution occur here.
    pub fn lookup_method_signature(&self, receiver_ty: TypeId, name: Symbol) -> Option<FuncSig> {
        if let Some(struct_def) = self.struct_def_from_type(receiver_ty)
            && let Some(info) = self.nominals.structs.get(&struct_def)
            && let Some(sig) = info.methods.get(&name)
        {
            return Some(sig.clone());
        }
        if let Some(interface_def) = self.interface_def_from_type(receiver_ty)
            && let Some(methods) = self.contracts.interfaces.get(&interface_def)
            && let Some(method) = methods.get(&name)
        {
            return Some(method.sig.clone());
        }
        None
    }

    /// Look up a nominal field without emitting an access diagnostic.
    ///
    /// Method-call checking uses this probe only after declared method lookup
    /// misses, so a callable field can act as the callee while an explicit
    /// method with the same name keeps precedence. A directly applied generic
    /// receiver projects its type parameters before the call checker inspects the
    /// result; projection itself does not peel reference wrappers, even though
    /// struct identity lookup does. `None` means no underlying struct or no
    /// recorded field, not an access denial. Projection may intern substituted
    /// types; visibility and callability remain the caller's responsibility.
    pub fn lookup_field_type(&mut self, receiver_ty: TypeId, name: Symbol) -> Option<TypeId> {
        let struct_def = self.struct_def_from_type(receiver_ty)?;
        let field = self
            .nominals
            .structs
            .get(&struct_def)?
            .fields
            .get(&name)
            .copied()?;
        Some(self.applied_field_type(receiver_ty, struct_def, field.ty))
    }

    /// Expand a union-like receiver into type identities for its constituents.
    ///
    /// Follows substitutions, aliases, and access references. Unions preserve
    /// stored order; options append `nihil` to the inner expansion (or the inner
    /// type itself). Enums yield synthetic `Struct` identities for variants,
    /// sorted by numeric `DefId`, using `variant_parent` rather than payloads.
    /// These variant types may be interned as a side effect.
    ///
    /// `None` means a non-union-like leaf or exhaustion of this call's eight-step
    /// wrapper walk, not an empty union. `Some(vec![])` is possible for an enum
    /// with no recorded variants or an empty stored union. Optional members are
    /// not deduplicated here, and stored unions are not recursively flattened.
    /// Applied bases are not expanded. The eight-step bound limits each wrapper
    /// walk, not recursion through nested options. Ordinary nominal field lookup
    /// intentionally has a stricter option boundary than this refinement helper.
    pub fn union_members_of(&mut self, ty: TypeId) -> Option<Vec<TypeId>> {
        let mut current = self.resolve_inferred_type(ty);
        for _ in 0..8 {
            match self.types.get(current).clone() {
                Type::Union(members) => return Some(members),
                Type::Ref(_, inner) | Type::Alias(_, inner) => {
                    current = self.resolve_inferred_type(inner);
                }
                Type::Option(inner) => {
                    let mut members = match self.union_members_of(inner) {
                        Some(members) => members,
                        None => vec![inner],
                    };
                    members.push(self.types.primitive(Primitive::None));
                    return Some(members);
                }
                Type::Enum(enum_def) => {
                    let mut variants: Vec<DefId> = self
                        .variants
                        .variant_parent
                        .iter()
                        .filter_map(|(variant, parent)| (*parent == enum_def).then_some(*variant))
                        .collect();
                    variants.sort_unstable_by_key(|variant| variant.0);
                    return Some(
                        variants
                            .into_iter()
                            .map(|variant| self.types.intern(Type::Struct(variant)))
                            .collect(),
                    );
                }
                _ => return None,
            }
        }
        None
    }

    /// Borrow an interface method's full metadata without checking access or availability.
    ///
    /// Uses ordinary interface extraction. `None` means a non-interface receiver,
    /// absent interface metadata, or an absent method; it emits no diagnostic.
    #[must_use]
    pub fn lookup_interface_method_info(
        &self,
        receiver_ty: TypeId,
        name: Symbol,
    ) -> Option<&InterfaceMethodInfo> {
        let interface_def = self.interface_def_from_type(receiver_ty)?;
        self.contracts.interfaces.get(&interface_def)?.get(&name)
    }

    /// Borrow the first unavailability row applying to the current target.
    ///
    /// Unqualified rows always match, even with backend checking deferred.
    /// Qualified rows require backend checking, use the target's accepted
    /// availability spellings, and cannot match without an interner. Empty input
    /// or no match returns `None`; no refusal diagnostic is generated here.
    pub fn nondum_for_target<'b>(
        &self,
        availability: &'b [radix_hir::HirAvailability],
    ) -> Option<&'b radix_hir::HirAvailability> {
        availability.iter().find(|availability| match availability {
            radix_hir::HirAvailability::NotYet { target, .. } => {
                target.is_none_or(|target| self.annotation_target_matches(target))
            }
        })
    }

    /// Resolve a target annotation symbol, returning false without an interner.
    fn annotation_target_matches(&self, target: radix_lexer::Symbol) -> bool {
        let Some(interner) = self.interner else {
            return false;
        };
        self.target_name_matches(interner.resolve(target))
    }

    /// Whether an availability gate's target spelling names the backend this
    /// check runs for, using an exact match against its availability aliases.
    /// Deferred backend checks never match. No parsing, case folding, or
    /// feature-availability check occurs here.
    pub(super) fn target_name_matches(&self, target: &str) -> bool {
        self.config.check_backend
            && self
                .config
                .target
                .availability_spellings()
                .contains(&target)
    }

    /// Extract a struct identity through aliases, inference, references, and applied bases.
    ///
    /// `None` includes optional, union, and non-struct receivers. Applied arguments
    /// are ignored for identity; projecting member types is a separate operation.
    pub fn struct_def_from_type(&self, ty: TypeId) -> Option<DefId> {
        match self.types.get(self.resolve_inferred_type(ty)) {
            Type::Struct(def_id) => Some(*def_id),
            Type::Ref(_, inner) => self.struct_def_from_type(*inner),
            Type::Applied(base, _) => self.struct_def_from_type(*base),
            _ => None,
        }
    }

    /// Extract an enum identity through aliases, inference, options, and applied bases.
    ///
    /// Unlike ordinary struct/interface lookup, this scrutinee helper peels
    /// options, but not reference/access wrappers. Other shapes return `None`.
    pub fn enum_def_from_type(&self, ty: TypeId) -> Option<DefId> {
        match self.types.get(self.resolve_inferred_type(ty)) {
            Type::Enum(def_id) => Some(*def_id),
            Type::Option(inner) => self.enum_def_from_type(*inner),
            Type::Applied(base, _) => self.enum_def_from_type(*base),
            _ => None,
        }
    }

    /// Extract an interface identity through aliases, inference, references, and applied bases.
    ///
    /// `None` includes optional and union receivers or any non-interface leaf.
    /// This returns identity only, without checking that methods were collected.
    pub fn interface_def_from_type(&self, ty: TypeId) -> Option<DefId> {
        match self.types.get(self.resolve_inferred_type(ty)) {
            Type::Interface(def_id) => Some(*def_id),
            Type::Ref(_, inner) => self.interface_def_from_type(*inner),
            Type::Applied(base, _) => self.interface_def_from_type(*base),
            _ => None,
        }
    }

    /// Type a lowered literal using an optional store/argument expectation.
    ///
    /// `expected == None` selects defaults rather than creating an inference
    /// hole. Numeric expectations can select widths, exact integer-to-float
    /// admission, scaled decimal carriers, bits, or policy words. A ranged
    /// integer expectation keeps its range only for an in-range literal; store
    /// checking owns range enforcement otherwise. Large integers require an
    /// unbounded integer slot or an exactly representable float slot.
    ///
    /// ASCII/octet payloads are decoded when an interner is available. Concrete
    /// ASCII capacities are checked, and one-byte ASCII literals can take a
    /// `littera` expectation. JSON objects can take compatible `Map` or `Ledger`
    /// expectations after entry checks; other JSON literals retain `json`.
    /// `nihil` remains the null primitive, leaving nullability to assignment.
    ///
    /// Appends literal diagnostics and normally returns the error type on
    /// failure; incompatible JSON expectations fall back to `json` instead.
    /// Duplicate-key diagnostics do not themselves change the chosen type.
    /// Plain `Float` nodes select a width without a value-range check here;
    /// `FloatText` retains digits for decimal checks and checks finite float
    /// range. Regex payloads are not compiled or validated here. HIR is not
    /// mutated, but called helpers may intern types or resolve inference state.
    pub fn literal_type(
        &mut self,
        lit: &HirLiteral,
        span: radix_lexer::Span,
        expected: Option<TypeId>,
    ) -> TypeId {
        // A float or bits literal stored into an optional (`f32 ∪ none ← 0.0`) takes the
        // member's width, as it does for the plain slot.
        let member = expected.and_then(|slot| self.optional_member(slot));
        // Rational literals keep their original HIR payload: decimal text and
        // arbitrary integer magnitudes must never pass through a float carrier.
        if let Some(slot) = expected {
            if let Some(resolved) = self.rational_slot(slot)
                && matches!(
                    lit,
                    HirLiteral::Int(_)
                        | HirLiteral::IntText { .. }
                        | HirLiteral::BigInt(_)
                        | HirLiteral::FloatText { atom: None, .. }
                )
            {
                return resolved;
            }
        }
        match lit {
            HirLiteral::Int(value) | HirLiteral::IntText { value, .. } => {
                if let Some(slot) = expected
                    && let Some(width) = self.bits_width_of(slot)
                {
                    return self.bits_literal_type(Some(*value), width, slot, span);
                }
                // A literal in a `bits B` or symbolic `bits[W]` slot takes that type;
                // its fit is judged per concrete instance.
                if let Some(slot) = expected
                    && self.is_symbolic_or_param_bits_type(slot)
                {
                    return self.numeric_expected_type(self.resolve_inferred_type(slot));
                }
                if let Some(slot) = member
                    && let Some(width) = self.bits_width_of(slot)
                {
                    return self.bits_literal_type(Some(*value), width, slot, span);
                }
                if let Some(float_ty) = self
                    .expected_float_slot_type(expected)
                    .or_else(|| self.expected_float_slot_type(member))
                {
                    return self.integer_constant_in_float_slot(*value, float_ty, span);
                }
                if let Some(decimal_ty) = self.expected_decimal_slot_type(expected) {
                    return self.integer_constant_in_decimal_slot(*value, decimal_ty, span);
                }
                let literal_ty = match self.expected_number_literal_type(expected) {
                    Some(slot) => slot,
                    None if self.body.posture.is_device_function() => {
                        self.types.sized_numeric(Primitive::Int, NumericWidth::I32)
                    }
                    None => self.number_type(),
                };
                // A literal takes a ranged cell's type only when it lies in the
                // range; otherwise it is the cell's width, and the receiving
                // store applies its own range enforcement.
                let literal_ty = match self.types.ranged_int_parts(literal_ty) {
                    Some((_, _, lo, hi)) if !(lo..=hi).contains(&i128::from(*value)) => {
                        self.types.ranged_int_base_existing(literal_ty)
                    }
                    _ => literal_ty,
                };
                if let Type::ModularWord(width) = self.types.get(literal_ty) {
                    // Literal range follows the declared width: 0..=2^W-1
                    // (unsigned) or 0..=2^(W-1)-1 (signed; a negative literal
                    // is a unary minus over its magnitude).
                    let in_range = width.is_wide_int()
                        || width
                            .integer_range()
                            .is_some_and(|(_, hi)| i128::from(*value) <= hi);
                    if !in_range {
                        self.error_id(
                            SemanticErrorKind::TypeMismatch,
                            radix_diagnostics::DiagnosticId::ModularWordLiteralOutOfRange,
                            span,
                        );
                        return self.error_type;
                    }
                    literal_ty
                } else if self.literal_exceeds_signed_number_domain(literal_ty, *value) {
                    // The lexer now carries a u64 magnitude, so the signed
                    // number cap that used to be lexical lives here: magnitudes
                    // above i64::MAX need a `u64`, a wide integer, or unbounded `inf` target.
                    self.error_id(
                        SemanticErrorKind::TypeMismatch,
                        radix_diagnostics::DiagnosticId::IntLiteralOutOfRange,
                        span,
                    );
                    self.error_type
                } else {
                    literal_ty
                }
            }
            HirLiteral::BigInt(digits) => {
                if let Some(slot) = expected
                    && let Some(width) = self.bits_width_of(slot)
                {
                    return self.bits_big_literal_type(digits, width, slot, span);
                }
                if let Some(slot) = member
                    && let Some(width) = self.bits_width_of(slot)
                {
                    return self.bits_big_literal_type(digits, width, slot, span);
                }
                if let Some(slot) = expected
                    && self.is_symbolic_or_param_bits_type(slot)
                {
                    return self.numeric_expected_type(self.resolve_inferred_type(slot));
                }
                self.big_integer_literal_type(digits, span, expected)
            }
            HirLiteral::Infinity | HirLiteral::NaN | HirLiteral::Float(_) => self
                .expected_float_slot_type(expected)
                .or_else(|| self.expected_float_slot_type(member))
                .unwrap_or_else(|| self.float_type()),
            // Exact digit text, rather than the rounded floating payload,
            // determines whether a decimal-width literal fits its scaled carrier.
            HirLiteral::FloatText { text, value, .. } => {
                if let Some(ty) = self.expected_decimal_literal_type(expected, *text, span) {
                    ty
                } else if let Some(float_ty) = self
                    .expected_float_slot_type(expected)
                    .or_else(|| self.expected_float_slot_type(member))
                {
                    // A written float outside the slot's finite range must
                    // not silently become an infinite value at the chosen width.
                    if self.check_float_literal_range(float_ty, *value, span) {
                        float_ty
                    } else {
                        self.error_type
                    }
                } else {
                    self.float_type()
                }
            }
            HirLiteral::String(sym) => self.check_string_literal(*sym, span, expected, member),
            HirLiteral::Ascii(sym) => self.check_ascii_literal(*sym, span, expected, member),
            HirLiteral::Bytes(sym) => self.check_bytes_literal(*sym, span),
            HirLiteral::JsonValue(value) => self.check_json_value_literal(value, span, expected),
            // Regex engine syntax is target-specific: this phase checks no
            // pattern contents. Dynamic text conversion has its own failable
            // path in `convert.rs`; do not apply that path to literal typing.
            HirLiteral::Regex(..) => self.regex_type(),
            HirLiteral::Bool(_) => self.bool_type(),
            HirLiteral::Nil => self.nil_type(),
        }
    }

    /// Admit an integer magnitude beyond `u64` only in an exact supporting slot.
    ///
    /// An `inf` expectation accepts the digit string; float slots require
    /// successful parsing and exact representability. Decimal expectations emit
    /// `decimal_literal_out_of_range`; other unsupported or absent expectations
    /// emit `number_literal_out_of_range`. Failures return the error type.
    fn big_integer_literal_type(
        &mut self,
        digits: &str,
        span: radix_lexer::Span,
        expected: Option<TypeId>,
    ) -> TypeId {
        if let Some(slot) = self.expected_number_literal_type(expected) {
            if self.is_inf_type(slot) {
                return slot;
            }
            let resolved = self.resolve_inferred_type(slot);
            if let Some(width) = match self.types.get(resolved) {
                Type::SizedNumeric(Primitive::Int, w)
                | Type::ModularWord(w)
                | Type::SaturatingWord(w)
                    if w.is_wide_int() =>
                {
                    Some(*w)
                }
                _ => None,
            } && let Some(value) = radix_types::big_literal::parse_big_literal(digits)
            {
                if width.contains_magnus(&value) {
                    return slot;
                }
                if matches!(self.types.get(resolved), Type::ModularWord(_)) {
                    self.error_id(
                        SemanticErrorKind::TypeMismatch,
                        radix_diagnostics::DiagnosticId::ModularWordLiteralOutOfRange,
                        span,
                    );
                    return self.error_type;
                }
                self.number_literal_out_of_range(span);
                return self.error_type;
            }
        }
        if let Some(float_ty) = self.expected_float_slot_type(expected)
            && let Some(value) = radix_types::big_literal::parse_big_literal(digits)
        {
            return if self.check_float_exact_constant(float_ty, &value, span) {
                float_ty
            } else {
                self.error_type
            };
        }
        if self.expected_decimal_slot_type(expected).is_some() {
            return self.decimal_literal_out_of_range(span);
        }
        self.number_literal_out_of_range(span);
        self.error_type
    }

    /// The member of an optional slot (`T ∪ none`), resolved through inference.
    fn optional_member(&self, slot: TypeId) -> Option<TypeId> {
        let slot = self.resolve_inferred_type(slot);
        match self.types.get(slot) {
            Type::Option(inner) => Some(*inner),
            _ => None,
        }
    }

    /// Resolve an expected bare/sized `fractus` or policy-float slot.
    ///
    /// `None` means absent expectation or another carrier, including access or
    /// option wrappers; it is not a diagnostic. Returns the resolved slot ID.
    pub(super) fn expected_float_slot_type(&self, expected: Option<TypeId>) -> Option<TypeId> {
        let expected = self.resolve_inferred_type(expected?);
        match self.types.get(expected) {
            Type::Primitive(Primitive::Float)
            | Type::SizedNumeric(Primitive::Float, _)
            | Type::PolicyFloat(_, _)
            | Type::RangedFloat { .. } => Some(expected),
            Type::Param(sym) if self.is_float_param_symbol(*sym) => Some(expected),
            _ => None,
        }
    }

    /// Give an integer constant the expected float type only when exactly representable.
    ///
    /// The caller supplies a float slot. The numeric checker reports range or
    /// precision failure; this helper returns the error type on rejection so
    /// an implicit integer literal never silently loses precision.
    fn integer_constant_in_float_slot(
        &mut self,
        value: u64,
        float_ty: TypeId,
        span: radix_lexer::Span,
    ) -> TypeId {
        if self.check_float_integer_constant(float_ty, i128::from(value), span) {
            float_ty
        } else {
            self.error_type
        }
    }

    /// Resolve an expected decimal-width `numerus` slot, or return `None`.
    ///
    /// Missing expectations and all nondecimal or wrapped carriers are ignored
    /// without diagnostics; the result is the resolved rather than authored ID.
    pub(super) fn expected_decimal_slot_type(&self, expected: Option<TypeId>) -> Option<TypeId> {
        let expected = self.resolve_inferred_type(expected?);
        match self.types.get(expected) {
            Type::Primitive(Primitive::Decimal) => Some(expected),
            Type::SizedNumeric(Primitive::Int, width) if width.is_decimal() => Some(expected),
            Type::Param(sym) if self.is_decimal_param_symbol(*sym) => Some(expected),
            _ => None,
        }
    }

    /// Scale an integer constant into a decimal slot without adding a fractional part.
    ///
    /// Checked multiplication must fit the decimal format's signed carrier cap.
    /// Returns the decimal type on success, otherwise emits
    /// `decimal_literal_out_of_range` and returns the error type. The caller is
    /// responsible for selecting a decimal-width slot.
    fn integer_constant_in_decimal_slot(
        &mut self,
        value: u64,
        decimal_ty: TypeId,
        span: radix_lexer::Span,
    ) -> TypeId {
        let format = match self.types.get(decimal_ty) {
            Type::Primitive(Primitive::Decimal) => Some(radix_types::DecimalFormat::D64),
            Type::SizedNumeric(_, width) => width.decimal_format(),
            // A `decimal D` parameter validates literal range per concrete instantiation.
            Type::Param(sym) if self.is_decimal_param_symbol(*sym) => return decimal_ty,
            _ => None,
        };
        let fits = format.is_some_and(|fmt| {
            let (_, carrier_max) = fmt.carrier_range();
            10_i128
                .checked_pow(fmt.scale_u32())
                .and_then(|factor| i128::from(value).checked_mul(factor))
                .is_some_and(|carrier| carrier <= carrier_max)
        });
        if fits {
            decimal_ty
        } else {
            self.decimal_literal_out_of_range(span)
        }
    }

    /// Resolve an expected integer/policy/ranged slot without access or option peeling.
    ///
    /// Decimal widths are excluded because their scaled carrier requires its
    /// own admission path. `None` permits the caller's default integer type.
    pub(super) fn expected_number_literal_type(&self, expected: Option<TypeId>) -> Option<TypeId> {
        let expected = self.resolve_inferred_type(expected?);
        match self.types.get(expected) {
            Type::Primitive(Primitive::Int | Primitive::Signed | Primitive::Unsigned)
            | Type::ModularWord(_)
            | Type::SaturatingWord(_)
            | Type::RangedInt { .. }
            | Type::WitnessRangedInt { .. } => Some(expected),
            Type::SizedNumeric(Primitive::Int, width) if !width.is_decimal() => Some(expected),
            // WHY: an integer constant beside or stored into `signed I` / `unsigned U`
            // takes the parameter's type; whether it fits is judged per instantiation.
            Type::Param(sym) if self.is_integer_param_symbol(*sym) => Some(expected),
            _ => None,
        }
    }

    /// Try exact decimal-digit admission for a decimal-width expectation.
    ///
    /// Returns the resolved slot when its digit text scales into the `d64`
    /// carrier, or `Some(error_type)` after parse/range diagnostics. A negative
    /// scaling shift is rejected rather than rounded. `None` means this path
    /// could not be applied: no decimal expectation, no interner, or unsupported
    /// scale/width metadata. The caller then uses ordinary float typing.
    pub(super) fn expected_decimal_literal_type_signed(
        &mut self,
        expected: Option<TypeId>,
        text: radix_lexer::Symbol,
        negated: bool,
        span: radix_lexer::Span,
    ) -> Option<TypeId> {
        let expected = self.resolve_inferred_type(expected?);
        let format = match self.types.get(expected) {
            Type::Primitive(Primitive::Decimal) => Some(radix_types::DecimalFormat::D64),
            Type::SizedNumeric(Primitive::Int, width) => Some(width.decimal_format()?),
            Type::Param(sym) if self.is_decimal_param_symbol(*sym) => None,
            _ => return None,
        };
        let interner = self.interner?;
        let digits = interner.resolve(text);
        let Some((mantissa, exp10)) = radix_types::numeric_width::decimal_text_to_scaled(digits)
        else {
            self.error_id(
                SemanticErrorKind::TypeMismatch,
                radix_diagnostics::DiagnosticId::DecimalLiteralOutOfRange,
                span,
            );
            return Some(self.error_type);
        };
        let Some(fmt) = format else {
            // `decimal D` parameter: defer exact (W, S) range validation to specialization.
            return Some(expected);
        };
        // The scaled carrier holds mantissa × 10^(exp10 + scale); a negative
        // shift means digits beyond the width's scale (precision loss) and a
        // positive shift that overflows i128 exceeds the carrier domain.
        let scale = i32::from(fmt.scale());
        let Some(shift) = exp10.checked_add(scale) else {
            return Some(self.decimal_literal_out_of_range(span));
        };
        if shift < 0 {
            return Some(self.decimal_literal_out_of_range(span));
        }
        let factor = i128::from(10u32).checked_pow(shift.cast_unsigned());
        let (carrier_min, carrier_max) = fmt.carrier_range();
        let fits = factor
            .and_then(|f| mantissa.checked_mul(f))
            .is_some_and(|carrier| {
                let signed_carrier = if negated { -carrier } else { carrier };
                (carrier_min..=carrier_max).contains(&signed_carrier)
            });
        if !fits {
            return Some(self.decimal_literal_out_of_range(span));
        }
        Some(expected)
    }

    fn expected_decimal_literal_type(
        &mut self,
        expected: Option<TypeId>,
        text: radix_lexer::Symbol,
        span: radix_lexer::Span,
    ) -> Option<TypeId> {
        self.expected_decimal_literal_type_signed(expected, text, false, span)
    }

    /// Emit the decimal range issue and return the checker error sentinel.
    fn decimal_literal_out_of_range(&mut self, span: radix_lexer::Span) -> TypeId {
        self.error_id(
            SemanticErrorKind::TypeMismatch,
            radix_diagnostics::DiagnosticId::DecimalLiteralOutOfRange,
            span,
        );
        self.error_type
    }

    /// Apply the signed-magnitude cap used by ordinary integer literal typing.
    ///
    /// Bare `numerus` and sized numerics other than `u64`/`inf` reject magnitudes
    /// above `i64::MAX`. This is not a complete width-specific range check:
    /// smaller signed/unsigned widths share that cap, and nonnumeric carriers
    /// return false. Other literal/store checks own their additional constraints.
    fn literal_exceeds_signed_number_domain(&self, literal_ty: TypeId, value: u64) -> bool {
        let resolved = self.resolve_inferred_type(literal_ty);
        match self.types.get(resolved) {
            Type::Primitive(Primitive::Int | Primitive::Signed) => value > i64::MAX as u64,
            Type::Primitive(Primitive::Unsigned) => false,
            // `u64` and the unbounded `inf` hold every magnitude the u64 lexer
            // carrier can spell; larger `BigInt` literals use separate exact
            // integer/float admission rather than this magnitude cap.
            Type::SizedNumeric(Primitive::Int, width) => {
                !matches!(width, NumericWidth::U64 | NumericWidth::Inf)
                    && !width.is_wide_int()
                    && value > i64::MAX as u64
            }
            _ => false,
        }
    }

    /// Borrow raw literal text from the matching interner, or `None` when absent.
    ///
    /// The symbol must belong to that interner. Text is not decoded, normalized,
    /// or copied, and its borrow cannot outlive the checker reference.
    ///
    /// # Panics
    /// Panics through interner indexing if a present interner cannot resolve `sym`.
    pub fn interned_literal_payload(&self, sym: Symbol) -> Option<&str> {
        self.interner.map(|interner| interner.resolve(sym))
    }

    /// Check a string literal against an optional bounded `string<size N>` slot.
    ///
    /// Counts decoded Unicode scalars (never UTF-8 bytes). When a concrete
    /// bounded capacity is expected, rejects payloads over capacity with
    /// `textus_literal_too_long` and otherwise retains the bounded carrier type.
    /// Without a concrete bounded expectation (or interner), returns bare
    /// `textus`.
    fn check_string_literal(
        &mut self,
        sym: Symbol,
        span: radix_lexer::Span,
        expected: Option<TypeId>,
        member: Option<TypeId>,
    ) -> TypeId {
        let Some(raw) = self.interned_literal_payload(sym) else {
            return self.text_type();
        };
        let scalar_count = radix_lexer::string_literal::decode_textus_literal(raw)
            .chars()
            .count() as u64;
        let bounded_slot = [expected, member].into_iter().flatten().find_map(|slot| {
            let resolved = self.resolve_inferred_type(slot);
            let (_, payload) = self.types.peel_access_marker(resolved);
            let payload = self.resolve_inferred_type(payload);
            match self.types.get(payload) {
                Type::BoundedString { capacity } => Some((payload, *capacity)),
                _ => None,
            }
        });
        if let Some((slot_ty, capacity)) = bounded_slot {
            let resolved_capacity = self.resolve_index(capacity);
            match self.types.get_index(resolved_capacity).clone() {
                IndexExpr::Literal(capacity) => {
                    if scalar_count > capacity {
                        self.invalid_operand_types_with_args(
                            radix_diagnostics::DiagnosticId::StringLiteralTooLong,
                            span,
                            &[("capacity", capacity.to_string())],
                        );
                        return self.error_type;
                    }
                    if scalar_count < capacity {
                        self.error_id(
                            SemanticErrorKind::TypeMismatch,
                            radix_diagnostics::DiagnosticId::ExpressionTypeMismatch,
                            span,
                        );
                        return self.error_type;
                    }
                    return slot_ty;
                }
                IndexExpr::Infer(_) => {
                    let lit_idx = self.types.intern_index(IndexExpr::Literal(scalar_count));
                    if self
                        .index_infer
                        .unifier(self.types)
                        .unify(resolved_capacity, lit_idx)
                        .is_ok()
                    {
                        return self.types.bounded_textus(lit_idx);
                    }
                }
                _ => {}
            }
        }
        if scalar_count == 1 {
            let explicit_string_slot = [expected, member].into_iter().flatten().any(|slot| {
                let resolved = self.resolve_inferred_type(slot);
                let (_, payload) = self.types.peel_access_marker(resolved);
                let payload = self.resolve_inferred_type(payload);
                matches!(self.types.get(payload), Type::Primitive(Primitive::String))
            });
            if !explicit_string_slot {
                return self.string_one_type();
            }
        }
        self.text_type()
    }

    /// Decode ASCII payloads, retaining a concrete expected capacity when it fits.
    ///
    /// Decode/capacity failures append operand diagnostics and return the error
    /// type. Without an interner, return unbounded ASCII without validation. A
    /// concrete bounded expectation takes precedence over one-scalar typing;
    /// otherwise one byte becomes `littera` when expected, or `ascii<1>`.
    fn check_ascii_literal(
        &mut self,
        sym: Symbol,
        span: radix_lexer::Span,
        expected: Option<TypeId>,
        member: Option<TypeId>,
    ) -> TypeId {
        let Some(raw) = self.interned_literal_payload(sym) else {
            return self.ascii_type();
        };
        match radix_lexer::ascii_literal::decode_ascii_literal(raw) {
            Ok(decoded) => {
                // A bounded expected type is the literal's real carrier
                // contract. Check concrete capacities here so a literal cannot
                // silently widen to bare `ascii` before the assignment check.
                let bounded_slot = [expected, member].into_iter().flatten().find_map(|slot| {
                    let resolved = self.resolve_inferred_type(slot);
                    let (_, payload) = self.types.peel_access_marker(resolved);
                    let payload = self.resolve_inferred_type(payload);
                    match self.types.get(payload) {
                        Type::BoundedAscii { capacity } => Some((payload, *capacity)),
                        _ => None,
                    }
                });
                if let Some((slot_ty, capacity)) = bounded_slot {
                    let resolved_capacity = self.resolve_index(capacity);
                    match self.types.get_index(resolved_capacity).clone() {
                        IndexExpr::Literal(capacity) => {
                            if decoded.len() as u64 > capacity {
                                self.invalid_operand_types_with_args(
                                    radix_diagnostics::DiagnosticId::AsciiLiteralTooLong,
                                    span,
                                    &[("capacity", capacity.to_string())],
                                );
                                return self.error_type;
                            }
                            if (decoded.len() as u64) < capacity {
                                self.error_id(
                                    SemanticErrorKind::TypeMismatch,
                                    radix_diagnostics::DiagnosticId::ExpressionTypeMismatch,
                                    span,
                                );
                                return self.error_type;
                            }
                            // Retaining the concrete carrier lets downstream
                            // consumers distinguish bounded storage from bare ASCII.
                            return slot_ty;
                        }
                        IndexExpr::Infer(_) => {
                            let lit_idx = self
                                .types
                                .intern_index(IndexExpr::Literal(decoded.len() as u64));
                            if self
                                .index_infer
                                .unifier(self.types)
                                .unify(resolved_capacity, lit_idx)
                                .is_ok()
                            {
                                return self.types.bounded_ascii(lit_idx);
                            }
                        }
                        _ => {}
                    }
                }

                // Bare ascii is unbounded: `ascii_literal_too_long` is reserved
                // for `ascii<N>`. One-byte payloads stay `ascii[1]` unless an
                // explicit unbounded `ascii` slot expects them.
                if decoded.len() == 1 {
                    let explicit_ascii_slot =
                        [expected, member].into_iter().flatten().any(|slot| {
                            let resolved = self.resolve_inferred_type(slot);
                            let (_, payload) = self.types.peel_access_marker(resolved);
                            let payload = self.resolve_inferred_type(payload);
                            matches!(self.types.get(payload), Type::Primitive(Primitive::Ascii))
                        });
                    if !explicit_ascii_slot {
                        return self.ascii_one_type();
                    }
                }
                self.ascii_type()
            }
            Err(radix_lexer::ascii_literal::AsciiLiteralError::NonAsciiScalar(ch)) => {
                self.invalid_operand_types_with_args(
                    radix_diagnostics::DiagnosticId::AsciiLiteralNotAsciiScalar,
                    span,
                    &[("character", ch.to_string())],
                );
                self.error_type
            }
            Err(radix_lexer::ascii_literal::AsciiLiteralError::UnescapedControl(ch)) => {
                self.invalid_operand_types_with_args(
                    radix_diagnostics::DiagnosticId::AsciiLiteralUnescapedControl,
                    span,
                    &[("codepoint", format!("{:04X}", ch as u32))],
                );
                self.error_type
            }
            Err(radix_lexer::ascii_literal::AsciiLiteralError::InvalidEscape) => {
                self.invalid_operand_types(
                    radix_diagnostics::DiagnosticId::AsciiLiteralInvalidEscape,
                    span,
                );
                self.error_type
            }
        }
    }

    /// Validate hexadecimal octet text and return the `lista<b8>` carrier.
    ///
    /// Odd digit counts and invalid characters emit operand diagnostics and
    /// return the error type. Without an interner, validation is skipped. This
    /// checks payload syntax only, not a destination capacity or byte encoding.
    fn check_bytes_literal(&mut self, sym: Symbol, span: radix_lexer::Span) -> TypeId {
        let Some(raw) = self.interned_literal_payload(sym) else {
            return self.bytes_type();
        };
        match radix_lexer::byte_literal::decode_hex_bytes(raw) {
            Ok(_) => self.bytes_type(),
            Err(radix_lexer::byte_literal::OctetiLiteralError::InvalidCharacter(ch)) => {
                self.invalid_operand_types_with_args(
                    radix_diagnostics::DiagnosticId::BytesLiteralInvalidCharacter,
                    span,
                    &[("character", ch.to_string())],
                );
                self.error_type
            }
            Err(radix_lexer::byte_literal::OctetiLiteralError::OddDigitCount) => {
                self.invalid_operand_types(
                    radix_diagnostics::DiagnosticId::BytesLiteralOddDigitCount,
                    span,
                );
                self.error_type
            }
        }
    }

    /// Type JSON as its own carrier, or adopt a compatible map/ledger expectation.
    ///
    /// Duplicate keys are checked recursively before expectation dispatch. Only
    /// object literals can adopt `Map` or `Ledger`; keys must accept `textus`,
    /// and each scalar value must be assignable to the declared value type.
    /// Nested objects/arrays require that value type to resolve to bare `valor`.
    /// Empty objects still validate the key type, but have no value entries to check.
    ///
    /// Success preserves the authored expected ID. Inapplicable expectations
    /// fall back silently to `json`; incompatible entries emit diagnostics and
    /// also fall back to `json`, leaving assignment compatibility to the caller.
    /// Duplicate-key errors alone do not prevent returning the expected type.
    fn check_json_value_literal(
        &mut self,
        value: &radix_syntax::JsonValue,
        span: radix_lexer::Span,
        expected: Option<TypeId>,
    ) -> TypeId {
        use radix_syntax::JsonValue;

        // Duplicate-key rejection is independent of the destination carrier:
        // falling back to json must not suppress an error inside a nested value.
        self.reject_duplicate_json_keys(value);

        let Some(expected) = expected else {
            return self.json_type();
        };
        let resolved = self.resolve_inferred_type(expected);
        let (Type::Map(key_ty, value_ty) | Type::Ledger(key_ty, value_ty)) =
            self.types.get(resolved).clone()
        else {
            return self.json_type();
        };

        let JsonValue::Object(members) = value else {
            return self.json_type();
        };

        let text = self.text_type();
        if !self.types.is_assignable(text, key_ty) {
            let key_span = members.first().map_or(span, |member| member.key_span);
            self.error_id(
                SemanticErrorKind::TypeMismatch,
                radix_diagnostics::DiagnosticId::JsonMapKeyMustBeString,
                key_span,
            );
            return self.json_type();
        }

        // A declared scalar value type is not a schema for a nested JSON tree.
        // Only value admits composites; do not infer a recursive map value type.
        let accepts_nested = matches!(
            self.types.get(self.resolve_inferred_type(value_ty)),
            Type::Primitive(Primitive::Value)
        );
        let mut ok = true;
        for member in members {
            let nested = matches!(member.value, JsonValue::Object(_) | JsonValue::Array(_));
            if nested && !accepts_nested {
                self.error_id(
                    SemanticErrorKind::TypeMismatch,
                    radix_diagnostics::DiagnosticId::JsonNestedValueRequiresValor,
                    member.key_span,
                );
                ok = false;
                continue;
            }

            let inferred = self.json_scalar_value_type(&member.value);
            if !(self.types.is_assignable(inferred, value_ty) || nested && accepts_nested) {
                self.error_id(
                    SemanticErrorKind::TypeMismatch,
                    radix_diagnostics::DiagnosticId::JsonValueTypeMismatch,
                    member.key_span,
                );
                ok = false;
            }
        }

        if ok { expected } else { self.json_type() }
    }

    /// Classify a JSON entry for map/ledger assignment without recursive inference.
    ///
    /// Scalars use existing primitive IDs, including `nihil` for null; composite
    /// values use `valor`. Separate checks decide whether nesting is allowed.
    fn json_scalar_value_type(&self, value: &radix_syntax::JsonValue) -> TypeId {
        use radix_syntax::JsonValue;

        match value {
            JsonValue::Int(_) => self.types.primitive(Primitive::Int),
            JsonValue::Float(_) => self.types.primitive(Primitive::Float),
            JsonValue::String(_) => self.types.primitive(Primitive::String),
            JsonValue::Bool(_) => self.types.primitive(Primitive::Bool),
            JsonValue::Null => self.types.primitive(Primitive::None),
            JsonValue::Object(_) | JsonValue::Array(_) => self.types.primitive(Primitive::Value),
        }
    }

    /// Diagnose each repeated key after its first occurrence within each JSON object.
    ///
    /// Key spelling comes from the interner, not symbol identity; each object has
    /// an independent seen set, including objects nested in arrays. Without an
    /// interner, an object's checks and descendants are skipped. The tree remains
    /// unchanged, and every later duplicate points to its own key span.
    fn reject_duplicate_json_keys(&mut self, value: &radix_syntax::JsonValue) {
        match value {
            radix_syntax::JsonValue::Object(members) => {
                let mut seen: handroll::FxHashSet<&str> = handroll::FxHashSet::default();
                let Some(interner) = self.interner else {
                    return;
                };
                for member in members {
                    let key_text = interner.resolve(member.key);
                    if !seen.insert(key_text) {
                        self.invalid_operand_types_with_args(
                            radix_diagnostics::DiagnosticId::JsonDuplicateKey,
                            member.key_span,
                            &[("key", key_text.to_owned())],
                        );
                    }
                }
                for member in members {
                    self.reject_duplicate_json_keys(&member.value);
                }
            }
            radix_syntax::JsonValue::Array(elements) => {
                for element in elements {
                    self.reject_duplicate_json_keys(element);
                }
            }
            radix_syntax::JsonValue::String(_)
            | radix_syntax::JsonValue::Int(_)
            | radix_syntax::JsonValue::Float(_)
            | radix_syntax::JsonValue::Bool(_)
            | radix_syntax::JsonValue::Null => {}
        }
    }
}

// Numeric literal refusals remain distinct so presentation can explain the carrier limit.
