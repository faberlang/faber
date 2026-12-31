//! Logical MIR names, literal identities, and entry-function selection.
//!
//! [`MirNames`] borrows one program, its semantic type arena, and its symbol interner. It caches
//! function spellings and syntactically referenced function IDs; storage/block/value spellings
//! use namespace prefixes and decimal IDs. Callers must keep IDs/arenas coherent and type alias
//! chains acyclic. Invalid visited type IDs or symbols can panic; absence of an entry returns
//! `None`, not a diagnostic. Queries allocate strings/sets but do not mutate MIR or perform I/O.
//!
//! These are logical names, not a universal target identifier validator or collision-free linker
//! namespace. Sanitization is lossy and disambiguation is limited to the rules below. Literal
//! byte identities encode content exactly, whereas symbol-ID suffixes are interner-local.
//! The runner and native entry route use `explicit_entry_function`; `entry_function` also offers
//! a permissive ordinary-function fallback. HIR-to-MIR lowering owns the synthetic entry's
//! construction, and output consumers own target quoting, declaration emission, and execution.

use crate::text::push_fmt;
use crate::visit::{MirVisitor, walk_callee, walk_operand, walk_value};
use crate::{
    MirBlockId, MirCallee, MirConstant, MirExternalFunctionIdentity, MirFunction, MirFunctionId,
    MirLocalId, MirOperand, MirProgram, MirTempId, MirType, MirValue, MirValueId, MirValueKind,
};
use handroll::{FxHashMap, FxHashSet};
use radix_lexer::{Interner, Symbol};
use radix_types::{Primitive, Type, TypeTable};

/// Logical dispatch cursor name used by block-dispatch text emitters.
/// Its value identifies the active MIR block; it is distinct from `l`, `t`, and `v` storage names.
pub const DISPATCH: &str = "p0";

/// Logical loop label for Wasm-style block dispatch, without target label punctuation.
pub const WASM_DISPATCH_LOOP: &str = "dispatch";

/// Reserved spelling assigned to unreferenced synthetic `vacuum` entry candidates.
/// Integer-returning explicit entries use normal function naming instead.
pub const ENTRY_FUNCTION_NAME: &str = "incipit";

/// Stable refusal text used when execution requires an explicit entry but none is present.
/// Consumers use this spelling to distinguish library-shaped MIR from an executable program;
/// selecting an entry and producing the diagnostic remain the consumer's responsibility.
pub const NO_ENTRY_FUNCTION: &str = "no entry function in MIR program";

/// Separate empty content from every nonempty byte sequence in a literal family.
const LITERAL_IDENTITY_EMPTY_SUFFIX: &str = "_0_empty";
/// Preserve an import-name component when sanitization would leave it empty.
const IMPORT_COMPONENT_ANON: &str = "anon";
/// Spell an empty module path explicitly rather than omitting its position in the name.
const EXTERNAL_IMPORT_ROOT_MODULE: &str = "root";

/// Program-scoped function spelling cache and entry-selection context.
///
/// Build with the program's own type table/interner and unique function IDs. Logical names
/// remain tied to those arenas: monomorphization suffixes contain type IDs, not portable type
/// signatures. The cache is immutable after construction; function lookup returns owned text.
/// No global uniqueness guarantee is made across sanitized, generated, and suffixed names.
pub struct MirNames<'a> {
    /// Original program used for collision scans and borrowed entry results.
    program: &'a MirProgram,
    /// Arena for semantic return-type tests, including transparent aliases.
    types: &'a TypeTable,
    /// Arena for authored function-name symbols, including names in unused functions.
    interner: &'a Interner,
    /// One precomputed spelling per ID; a lookup clones the string rather than rescanning.
    function_names: FxHashMap<MirFunctionId, String>,
    /// Syntactically called/taken function IDs; entry candidates must not occur in this set.
    referenced: FxHashSet<MirFunctionId>,
}

impl<'a> MirNames<'a> {
    /// Precompute function references and logical spellings from coherent borrowed inputs.
    ///
    /// Construction scans all functions, not just reachable ones. Collision checks rescan the
    /// program per function, so precomputation can be quadratic in the number of functions;
    /// later `function` queries only perform a map lookup and string clone. Duplicate function
    /// IDs are not rejected and would overwrite cached entries; callers must ensure uniqueness.
    ///
    /// # Panics
    /// Panics on out-of-range visited type IDs or function-name symbols, including names in
    /// unused functions. Return-type alias chains must be acyclic and belong to `types`.
    #[must_use]
    pub fn new(program: &'a MirProgram, types: &'a TypeTable, interner: &'a Interner) -> Self {
        let mut names = Self {
            program,
            types,
            interner,
            function_names: FxHashMap::default(),
            referenced: referenced_functions(program),
        };
        // Precompute all spellings once so `function()` never re-scans the program.
        let function_names = program
            .functions
            .iter()
            .map(|function| (function.id, names.compute_function_name(function)))
            .collect();
        names.function_names = function_names;
        names
    }

    /// Format a function-scoped local ID as `l` followed by its unsigned decimal number.
    /// No declaration lookup or target sigil is included.
    #[must_use]
    pub fn local(id: MirLocalId) -> String {
        format!("l{}", id.0)
    }

    /// Format a function-scoped temporary ID as `t` plus its unsigned decimal number.
    /// The result is a logical name, not a declaration or storage-address expression.
    #[must_use]
    pub fn temp(id: MirTempId) -> String {
        format!("t{}", id.0)
    }

    /// Format a computed-value ID as `v` plus its unsigned decimal number.
    /// Callers must preserve MIR's value scope; formatting alone does not validate a use.
    #[allow(dead_code)] // WHY: symmetric id formatter; LLVM/Wasm backends keep per-function value maps today.
    #[must_use]
    pub fn value(id: MirValueId) -> String {
        format!("v{}", id.0)
    }

    /// Format a function-scoped block ID as `b` plus its unsigned decimal number.
    /// Sparse/reordered IDs are preserved, with no label punctuation or existence check.
    #[must_use]
    pub fn block(id: MirBlockId) -> String {
        format!("b{}", id.0)
    }

    /// Format a program-scoped function ID as `f` plus its unsigned decimal number.
    /// This fallback does not consult source names or check collisions with them.
    #[must_use]
    pub fn function_fallback(id: MirFunctionId) -> String {
        format!("f{}", id.0)
    }

    /// Clone the spelling cached for `function.id`, or return its `f{id}` fallback.
    ///
    /// Only the ID is consulted: an unrelated function with the same ID receives the cached
    /// spelling too. For members of the original program, names use sanitized source symbols
    /// or fallbacks, with reserved-entry and duplicate-base disambiguation. This query performs
    /// no additional collision check and does not re-evaluate the supplied function's fields.
    #[must_use]
    pub fn function(&self, function: &MirFunction) -> String {
        self.function_names
            .get(&function.id)
            .cloned()
            .unwrap_or_else(|| Self::function_fallback(function.id))
    }

    /// Reserve the vacuum-entry spelling first, then disambiguate duplicate logical bases.
    /// Monomorphizations prefer type-ID suffixes; other collisions use the function ID. This is
    /// a base-name rule, not a final all-generated-names uniqueness pass.
    fn compute_function_name(&self, function: &MirFunction) -> String {
        if self.is_entry_function(function) {
            return ENTRY_FUNCTION_NAME.to_owned();
        }
        let base = self.function_base_name(function);
        let entry_uses_base = base == ENTRY_FUNCTION_NAME
            && self
                .program
                .functions
                .iter()
                .any(|other| self.is_entry_function(other));
        let duplicate_user_names = self
            .program
            .functions
            .iter()
            .filter(|other| {
                !self.is_entry_function(other) && self.function_base_name(other) == base
            })
            .count();
        if entry_uses_base || duplicate_user_names > 1 {
            if let Some(name) = self.monomorphized_function_name(function, &base) {
                return name;
            }
            format!("{base}_f{}", function.id.0)
        } else {
            base
        }
    }

    /// Whether a function has the unreferenced synthetic, parameterless `vacuum` entry shape.
    ///
    /// Requires no source definition or name; return aliases are transparent. This is a shape
    /// test, not a lookup by vector position or validation of the body, async/error posture, or
    /// device role. It deliberately excludes integer entries; `explicit_entry_function` checks
    /// those only if no vacuum candidate exists. Pass functions from this context's program.
    ///
    /// # Panics
    /// Panics on an out-of-range visited return type ID. Return aliases must be acyclic.
    #[must_use]
    pub fn is_entry_function(&self, function: &MirFunction) -> bool {
        function.source.is_none()
            && function.name.is_none()
            && function.params.is_empty()
            && self.is_vacuum_ty(function.return_ty)
            && !self.referenced.contains(&function.id)
    }

    /// Select a synthetic entry without falling back to an authored ordinary function.
    ///
    /// Candidates have no source/name/parameters and are absent from the syntactic reference
    /// set. Prefer a `vacuum` return (aliases allowed), otherwise `number` (aliases allowed).
    /// Within the chosen category, the greatest function ID wins, not the last vector element.
    /// Returns a borrowed program member, or `None` when neither category has a candidate.
    /// Body validity and device/async/error posture are not checked here.
    ///
    /// # Panics
    /// Panics on out-of-range visited return type IDs. Return aliases must be acyclic.
    #[must_use]
    pub fn explicit_entry_function(&self) -> Option<&'a MirFunction> {
        let vacuum = self
            .program
            .functions
            .iter()
            .filter(|function| self.is_entry_function(function))
            .max_by_key(|function| function.id.0);
        if vacuum.is_some() {
            return vacuum;
        }
        self.program
            .functions
            .iter()
            .filter(|function| self.is_number_entry_function(function))
            .max_by_key(|function| function.id.0)
    }

    /// Whether the supplied function returns `number`, transparently through aliases.
    ///
    /// Process-entry consumers may interpret that result as an exit status; this query neither
    /// proves entry membership nor exits a process. Other return types yield `false`, and
    /// sized integer types are not treated as the primitive `number` type by this test.
    ///
    /// # Panics
    /// Panics on out-of-range visited return type IDs. Return aliases must be acyclic.
    #[must_use]
    pub fn entry_returns_exit_status(&self, entry: &MirFunction) -> bool {
        self.is_number_ty(entry.return_ty)
    }

    /// Select an explicit entry, otherwise the greatest-ID parameterless primitive-vacuum function.
    ///
    /// The fallback ignores source/name/reference status and compares the semantic ID to the
    /// primitive directly, so alias-to-vacuum ordinary functions do not qualify. `None` means
    /// neither explicit selection nor that fallback found a candidate. Execution routes that
    /// must reject libraries should use `explicit_entry_function` instead.
    ///
    /// # Panics
    /// The explicit-entry search can panic on out-of-range visited return type IDs and requires
    /// acyclic aliases, just as `explicit_entry_function` does.
    #[must_use]
    pub fn entry_function(&self) -> Option<&'a MirFunction> {
        let incipit = self.explicit_entry_function();
        if incipit.is_some() {
            return incipit;
        }
        let vacuum = self.types.primitive(Primitive::Void);
        self.program
            .functions
            .iter()
            .filter(|function| {
                function.params.is_empty() && function.return_ty.semantic_id() == vacuum
            })
            .max_by_key(|function| function.id.0)
    }

    /// Resolve a source symbol through the matching interner before lossy sanitization;
    /// absence of a symbol, not an empty authored spelling, triggers the ID fallback.
    fn function_base_name(&self, function: &MirFunction) -> String {
        function.name.map_or_else(
            || Self::function_fallback(function.id),
            |symbol| sanitize_name(self.interner.resolve(symbol)),
        )
    }

    /// Distinguish repeated instances of one source/base using parameter, normal-return, and
    /// optional error-return semantic IDs. `None` means no repeated source/base was found.
    /// Layouts, parameter modes, and body differences do not participate in this suffix.
    fn monomorphized_function_name(&self, function: &MirFunction, base: &str) -> Option<String> {
        let source = function.source?;
        let same_source_duplicate = self
            .program
            .functions
            .iter()
            .filter(|other| other.source == Some(source) && self.function_base_name(other) == base)
            .count()
            > 1;
        if !same_source_duplicate {
            return None;
        }
        let mut parts = function
            .params
            .iter()
            .map(|param| param.ty.semantic_id().0.to_string())
            .collect::<Vec<_>>();
        parts.push(function.return_ty.semantic_id().0.to_string());
        if let Some(error_ty) = function.error_ty {
            parts.push(error_ty.semantic_id().0.to_string());
        }
        Some(format!("{base}__t{}", parts.join("_")))
    }

    /// Recognize only the primitive unit type and alias chains leading to it.
    /// Access wrappers and other type forms are not normalized for entry selection.
    fn is_vacuum_ty(&self, ty: MirType) -> bool {
        match self.types.get(ty.semantic_id()) {
            Type::Primitive(Primitive::Void) => true,
            Type::Alias(_, target) => self.is_vacuum_ty(MirType::semantic(*target)),
            _ => false,
        }
    }

    /// Keep exit-status entry recognition restricted to primitive `number` through aliases,
    /// rather than admitting every sized or integer-like representation.
    fn is_number_ty(&self, ty: MirType) -> bool {
        match self.types.get(ty.semantic_id()) {
            Type::Primitive(Primitive::Int | Primitive::Signed) => true,
            Type::Alias(_, target) => self.is_number_ty(MirType::semantic(*target)),
            _ => false,
        }
    }

    /// Apply the synthetic-entry shape test with a primitive integer result instead of unit.
    /// This is consulted only after failing to find any vacuum candidate, so a later integer
    /// function cannot displace an existing vacuum entry solely by having a larger ID.
    fn is_number_entry_function(&self, function: &MirFunction) -> bool {
        function.source.is_none()
            && function.name.is_none()
            && function.params.is_empty()
            && self.is_number_ty(function.return_ty)
            && !self.referenced.contains(&function.id)
    }
}

/// Replace each non-ASCII-alphanumeric, non-underscore character with one underscore.
///
/// This is lossy: distinct inputs can collide, leading digits remain, and empty input stays
/// empty. It neither enforces target identifier rules nor normalizes Unicode/escapes; callers
/// needing a valid unique target symbol must supply those policies separately.
#[must_use]
pub fn sanitize_name(name: &str) -> String {
    name.chars()
        .map(|ch| {
            if ch.is_ascii_alphanumeric() || ch == '_' {
                ch
            } else {
                '_'
            }
        })
        .collect()
}

/// Format a local's LLVM-style address-slot reference as `%l{id}.addr`.
/// No declaration existence or ID scope check is performed.
#[must_use]
pub fn llvm_local_slot(id: MirLocalId) -> String {
    format!("%{}.addr", MirNames::local(id))
}

/// Format a temporary's LLVM-style address-slot reference as `%t{id}.addr`.
/// No declaration existence or ID scope check is performed.
#[must_use]
pub fn llvm_temp_slot(id: MirTempId) -> String {
    format!("%{}.addr", MirNames::temp(id))
}

/// Return `_flags_{id}` for a flags symbol, or an empty string when flags are absent.
///
/// Uses the symbol's numeric ID, not its text. The suffix is meaningful only with the owning
/// interner; `Some` of a symbol for empty text is still distinct from `None` here.
pub fn regex_literal_flags_suffix(flags: Option<Symbol>) -> String {
    flags.map_or_else(String::new, |flags| format!("_flags_{}", flags.0))
}

/// Encode octet-buffer content as a logical identity in the `bytes` family.
///
/// Nonempty identities contain the decimal byte length and every byte as underscore-separated
/// two-digit lowercase hex; empty content uses `octeti_0_empty`. This is a lossless content
/// encoding, not a hash, with output size proportional to the input buffer.
#[must_use]
pub fn octeti_literal_identity(bytes: &[u8]) -> String {
    literal_bytes_identity("octeti", bytes)
}

/// Encode a string's exact UTF-8 bytes in the `text` literal family.
///
/// Uses the length/hex encoding of `octeti_literal_identity` with a separate family prefix;
/// empty text yields `text_0_empty`. No Unicode normalization or source escape decoding occurs.
#[must_use]
pub fn text_literal_identity(text: &str) -> String {
    literal_bytes_identity("text", text.as_bytes())
}

/// Encode already-decoded content's UTF-8 bytes in the `ascii` literal family.
///
/// Does not check ASCII membership or decode escapes. Empty content yields `ascii_0_empty`;
/// nonempty content uses the lossless length/hex encoding of `octeti_literal_identity`.
#[must_use]
pub fn ascii_literal_identity(decoded: &str) -> String {
    literal_bytes_identity("ascii", decoded.as_bytes())
}

/// Encode exact regex-pattern UTF-8 bytes in the `regex_pattern` literal family.
///
/// No regex parsing, escape decoding, or normalization is done. Empty content yields
/// `regex_pattern_0_empty`; other content uses `octeti_literal_identity`'s length/hex encoding.
#[must_use]
pub fn regex_pattern_literal_identity(pattern: &str) -> String {
    literal_bytes_identity("regex_pattern", pattern.as_bytes())
}

/// Encode regex-flag text's exact UTF-8 bytes in the `regex_flags` literal family.
///
/// Flag validity/order is not normalized: different byte sequences remain distinct. Empty
/// content yields `regex_flags_0_empty`; other content uses `octeti_literal_identity`'s encoding.
#[must_use]
pub fn regex_flags_literal_identity(flags: &str) -> String {
    literal_bytes_identity("regex_flags", flags.as_bytes())
}

/// Encode every byte rather than hashing it so identities are exact within one family.
/// The explicit empty sentinel keeps absence of bytes visible without a trailing separator.
fn literal_bytes_identity(family: &str, bytes: &[u8]) -> String {
    if bytes.is_empty() {
        return format!("{family}{LITERAL_IDENTITY_EMPTY_SUFFIX}");
    }
    let mut identity = format!("{family}_{}", bytes.len());
    for byte in bytes {
        identity.push('_');
        push_fmt!(identity, "{byte:02x}");
    }
    identity
}

/// Join a qualified external identity into a logical import spelling.
///
/// The form is `external_product_{product}_module_{path}_func_{name}`, with sanitized components
/// joined by underscores, `root` for an empty module path, and `anon` for any empty component.
/// Parameter/return types do not participate. Lossy sanitization and unescaped separators mean
/// this is not an injective encoding; consumers must not infer semantic identity from it alone.
#[must_use]
pub fn external_function_import_name(identity: &MirExternalFunctionIdentity) -> String {
    let mut parts = vec![
        "external".to_owned(),
        "product".to_owned(),
        import_component(&identity.product),
        "module".to_owned(),
    ];
    if identity.module_path.is_empty() {
        parts.push(EXTERNAL_IMPORT_ROOT_MODULE.to_owned());
    } else {
        parts.extend(
            identity
                .module_path
                .iter()
                .map(|part| import_component(part)),
        );
    }
    parts.push("func".to_owned());
    parts.push(import_component(&identity.name));
    parts.join("_")
}

/// Keep missing component text explicit after sanitization, without claiming collision safety.
fn import_component(component: &str) -> String {
    let sanitized = sanitize_name(component);
    if sanitized.is_empty() {
        IMPORT_COMPONENT_ANON.to_owned()
    } else {
        sanitized
    }
}

/// Format a block's LLVM-style reference as `%b{id}`, without checking its existence.
/// The same numeric block ID in another function has the same spelling but a different scope.
#[must_use]
pub fn llvm_block_ref(id: MirBlockId) -> String {
    format!("%{}", MirNames::block(id))
}

/// Collect function IDs directly called or taken as function constants/closure values.
///
/// Walks all stored functions/blocks, including unreachable code, and deduplicates IDs without
/// checking whether they exist in the program. Definition-based callees are not resolved, nor
/// are dynamic value callees analyzed for possible targets. An empty set means no syntactic
/// function-ID references, not that the program has no calls.
///
/// Entry selection excludes this set because synthetic parameterless unit closures can have
/// the same declaration shape as an entry. The exclusion is a selection rule, not a guarantee
/// that every unreferenced function is an entry or that arbitrary MIR never references one.
#[must_use]
pub fn referenced_functions(program: &MirProgram) -> FxHashSet<MirFunctionId> {
    let mut collector = ReferencedFunctions::default();
    collector.visit_program(program);
    collector.functions
}

/// Syntactic collector kept separate from naming so references are known before any entry test.
#[derive(Default)]
struct ReferencedFunctions {
    functions: FxHashSet<MirFunctionId>,
}

impl MirVisitor for ReferencedFunctions {
    // Taking a function as data matters as much as a direct call for excluding closure entries.
    fn visit_operand(&mut self, operand: &MirOperand) {
        if let MirOperand::Constant(MirConstant::Function(id)) = operand {
            self.functions.insert(*id);
        }
        walk_operand(self, operand);
    }

    // Closure construction can be the only direct mention of its synthetic function ID.
    fn visit_value(&mut self, value: &MirValue) {
        if let MirValueKind::Closure(closure) = &value.kind {
            self.functions.insert(closure.function);
        }
        walk_value(self, value);
    }

    // Keep walking dynamic callees for nested function constants without inventing resolution
    // for definition identities or a points-to analysis for value-based calls.
    fn visit_callee(&mut self, callee: &MirCallee) {
        match callee {
            MirCallee::Function(id) => {
                self.functions.insert(*id);
            }
            MirCallee::Closure(closure) => {
                self.functions.insert(closure.function);
            }
            MirCallee::Definition { .. } | MirCallee::Value(_) => {}
        }
        walk_callee(self, callee);
    }
}

/// Return the source spelling of a kernel name, or `kernel{id}` for an unnamed function.
///
/// `interner` must be the arena that owns `function.name`; no membership or name uniqueness check
/// is performed. This human-readable helper is distinct from [`unique_kernel_entry_name`].
///
/// # Panics
///
/// Panics if a present name symbol is out of bounds in `interner`.
#[must_use]
pub fn kernel_entry_name(function: &MirFunction, interner: &Interner) -> String {
    function.name.map_or_else(
        || format!("kernel{}", function.id.0),
        |symbol| interner.resolve(symbol).to_owned(),
    )
}

/// Return the compiler entry spelling `k{id}` for one MIR function.
///
/// Uniqueness relies solely on unique function IDs in the caller's program; the `program` and
/// `interner` parameters are unused. The spelling is deterministic for that ID, not a promise of
/// stable identity across builds. Decomposed subchain entry suffixes are not represented here.
#[must_use]
pub fn unique_kernel_entry_name(
    _program: &MirProgram,
    function: &MirFunction,
    _interner: &Interner,
) -> String {
    format!("k{}", function.id.0)
}

/// Return the compiler entry spelling `k{id}` or `k{id}_{suffix}` when `metadata`
/// carries a `@ faber kernel { suffix = "..." }` symbol suffix for `function`.
///
/// # Panics
///
/// Panics if a present `symbol_suffix` symbol is out of bounds in `interner`.
#[must_use]
pub fn unique_kernel_entry_name_with_metadata(
    program: &MirProgram,
    function: &MirFunction,
    metadata: &crate::device::MirDeviceFunctionMetadataMap,
    interner: &Interner,
) -> String {
    let base = unique_kernel_entry_name(program, function, interner);
    match metadata.get(&function.id).and_then(|row| row.symbol_suffix) {
        Some(suffix) => format!("{base}_{}", interner.resolve(suffix)),
        None => base,
    }
}
